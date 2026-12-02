"""Tests for Program stage-boundary checkpoints, resume, and cooperative time limits."""

import json
import logging
import time
from collections.abc import Callable
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from proto_tools import Mmseqs2ClusteringConfig, Structure, ToolRegistry, run_random_nucleotide_sample
from proto_tools.transforms.masking import MaskingStrategy
from pydantic import PrivateAttr

from proto_language.constraint import ConstraintRegistry, constraint, gc_content_constraint
from proto_language.constraint.sequence_composition.gc_content_constraint import GCContentConfig
from proto_language.core import (
    Constraint,
    ConstraintOutput,
    Construct,
    Optimizer,
    Program,
    Segment,
    Sequence,
    StagePromotionConfig,
)
from proto_language.generator import (
    ESMIF1Generator,
    ESMIF1GeneratorConfig,
    ProteinMPNNGenerator,
    ProteinMPNNGeneratorConfig,
    RandomNucleotideGenerator,
    RandomNucleotideGeneratorConfig,
)
from proto_language.optimizer import (
    ConstraintWeightSchedule,
    GeneticAlgorithmOptimizer,
    GeneticAlgorithmOptimizerConfig,
    MCMCOptimizer,
    MCMCOptimizerConfig,
    RejectionSamplingOptimizer,
    RejectionSamplingOptimizerConfig,
)
from proto_language.utils.base import BaseConfig, BaseOptimizerConfig, ConfigField
from proto_language.utils.program_json import serialize_program
from proto_language.utils.run_info import StageTools, collect_run_info, declared_stage_tools
from proto_language.utils.scheduling import WeightScheduleConfig, linear_decay
from proto_language.utils.serialization import make_json_safe
from tests.helpers.mock_clustering import patch_clustering

# Optimizer class and config per kind; ``steps`` is iterations (samples for rejection sampling).
_STAGES: dict[str, Callable[[int], tuple[type[Optimizer], BaseOptimizerConfig]]] = {
    "mcmc": lambda steps: (MCMCOptimizer, MCMCOptimizerConfig(num_results=2, proposals_per_result=4, num_steps=steps)),
    "ga": lambda steps: (
        GeneticAlgorithmOptimizer,
        GeneticAlgorithmOptimizerConfig(num_results=2, population_size=4, num_generations=steps),
    ),
    "ga-diverse": lambda steps: (
        GeneticAlgorithmOptimizer,
        GeneticAlgorithmOptimizerConfig(
            num_results=2,
            population_size=4,
            num_generations=steps,
            diversity_clustering=Mmseqs2ClusteringConfig(min_seq_id=0.9),
        ),
    ),
    # Pareto ranks in the results' metadata.
    "ga-nsga2": lambda steps: (
        GeneticAlgorithmOptimizer,
        GeneticAlgorithmOptimizerConfig(
            num_results=2, population_size=4, num_generations=steps, survivor_selection="nsga2"
        ),
    ),
    "rejection-sampling": lambda steps: (
        RejectionSamplingOptimizer,
        RejectionSamplingOptimizerConfig(num_results=2, proposal_batch_size=4, num_samples=steps),
    ),
}


def _make_program(
    num_stages: int = 2,
    num_steps: int = 5,
    seed: int = 7,
    promotion: StagePromotionConfig | None = None,
    kind: str = "mcmc",
) -> Program:
    segment = Segment(sequence="A" * 30, sequence_type="dna", label="seg")
    construct = Construct([segment])
    optimizers: list[Optimizer] = []
    for _ in range(num_stages):
        gen = RandomNucleotideGenerator(
            RandomNucleotideGeneratorConfig(masking_strategy=MaskingStrategy(num_mutations=2))
        )
        gen.assign(segment)
        gc = Constraint(inputs=[segment], function=gc_content_constraint, function_config={"min_gc": 60, "max_gc": 80})
        optimizer_class, config = _STAGES[kind](num_steps)
        optimizers.append(optimizer_class(constructs=[construct], generators=[gen], constraints=[gc], config=config))
    return Program(optimizers=optimizers, num_results=2, seed=seed, promotion=promotion)


def _final(program: Program) -> tuple[list[str], list[float]]:
    return [s.sequence for s in program.constructs[0].joined_sequences], list(program.energy_scores)


def _crash() -> None:
    raise RuntimeError("crash")


def _run_until_stage_two_crashes(program: Program, checkpoint_dir: Path) -> None:
    program.optimizers[1].run = _crash  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="crash"):
        program.run(checkpoint_dir=checkpoint_dir)


def test_resume_after_stage_one_reproduces_uninterrupted_run(tmp_path: Path) -> None:
    reference = _make_program()
    reference.run()

    interrupted = _make_program()
    _run_until_stage_two_crashes(interrupted, tmp_path)
    (tmp_path / "stage_old.json").write_text("{}")  # stray files are not checkpoints

    resumed = _make_program()
    resumed.run(checkpoint_dir=tmp_path, resume=True)

    assert resumed.optimizers[0].history == json.loads(json.dumps(interrupted.optimizers[0].history))
    assert _final(resumed) == _final(reference)
    assert resumed.get_stage_results(0)["results"][0]["energy_score"] is not None
    assert len(resumed.extract_results(resumed.energy_scores)["results"]) == 2
    assert sorted(p.name for p in tmp_path.glob("stage_*.json")) == ["stage_1.json", "stage_old.json"]


def test_resume_after_last_stage_exports_same_results(tmp_path: Path) -> None:
    """A requeued job killed after the final checkpoint must export what the finished run did."""
    finished = _make_program()
    finished.run(checkpoint_dir=tmp_path / "ckpt")
    resumed = _make_program()
    resumed.run(checkpoint_dir=tmp_path / "ckpt", resume=True)

    expected, actual = finished.export(tmp_path / "finished"), resumed.export(tmp_path / "resumed")
    files = sorted(p.relative_to(expected) for p in expected.rglob("*") if p.is_file())
    assert files == sorted(p.relative_to(actual) for p in actual.rglob("*") if p.is_file())
    for rel in files:
        assert (actual / rel).read_bytes() == (expected / rel).read_bytes(), rel


def test_resume_restores_infinite_energies_for_promotion(tmp_path: Path) -> None:
    """A rejected (inf) energy is saved as null and must come back as inf so promotion can rank it."""
    promotion = StagePromotionConfig(max_candidates=1)
    _run_until_stage_two_crashes(_make_program(promotion=promotion), tmp_path)
    stage0 = tmp_path / "stage_0.json"
    payload = json.loads(stage0.read_text())
    payload["energy_scores"][0] = None
    stage0.write_text(json.dumps(payload))

    resumed = _make_program(promotion=promotion)
    resumed.run(checkpoint_dir=tmp_path, resume=True)

    assert resumed.optimizers[0].energy_scores[0] == float("inf")
    assert resumed.current_stage == 2


def test_fresh_run_replaces_earlier_checkpoints_after_first_stage(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    (tmp_path / "stage_5.json").write_text("{}")
    crashing = _make_program(num_stages=1)
    crashing.optimizers[0].run = _crash  # type: ignore[method-assign]
    with caplog.at_level(logging.WARNING, logger="proto_language.core.program"), pytest.raises(RuntimeError):
        crashing.run(checkpoint_dir=tmp_path)
    assert any("will be replaced" in r.message and "stage_5.json" in r.message for r in caplog.records)
    assert (tmp_path / "stage_5.json").exists()  # Nothing is deleted before a stage completes.

    _make_program(num_stages=1).run(checkpoint_dir=tmp_path)
    assert sorted(p.name for p in tmp_path.glob("stage_*.json")) == ["stage_0.json"]


@pytest.mark.parametrize(
    ("changed", "message"),
    [
        ({"seed": 8}, r"fingerprint\.seed: checkpoint=7, program=8"),
        ({"num_steps": 6}, r"fingerprint\.stages\[0\]\.config\.num_steps: checkpoint=5, program=6"),
    ],
)
def test_resume_fingerprint_mismatch_names_the_difference(
    tmp_path: Path, changed: dict[str, int], message: str
) -> None:
    _make_program().run(checkpoint_dir=tmp_path)
    with pytest.raises(ValueError, match=message):
        _make_program(**changed).run(checkpoint_dir=tmp_path, resume=True)  # type: ignore[arg-type]


def test_fingerprint_lists_only_non_default_config_fields(tmp_path: Path) -> None:
    """A field left at its default is not fingerprinted, so adding one keeps checkpoints resumable."""
    program = _make_program()
    stage_config = program._checkpoint_fingerprint()["stages"][0]["config"]
    assert "plateau_patience" not in stage_config
    assert stage_config["num_steps"] == 5

    program.run(checkpoint_dir=tmp_path)
    changed = _make_program()
    changed.optimizers[0].config.plateau_patience = 3
    with pytest.raises(ValueError, match=r"stages\[0\]\.config\.plateau_patience: checkpoint='<missing>', program=3"):
        changed.run(checkpoint_dir=tmp_path, resume=True)


@pytest.mark.parametrize("later_hash", ["aaa", "bbb"], ids=["same-code", "changed-code"])
def test_resume_warns_when_code_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, later_hash: str
) -> None:
    """Different code than wrote the checkpoint warns, naming the file, but still resumes."""
    import proto_language.core.program as program_module

    def code(core_hash: str) -> dict[str, dict[str, str]]:
        return {"proto_language": {"core/program.py": core_hash}, "proto_tools": {"__init__.py": "ccc"}}

    monkeypatch.setattr(program_module, "_code_version", lambda: code("aaa"))
    _make_program().run(checkpoint_dir=tmp_path)
    monkeypatch.setattr(program_module, "_code_version", lambda: code(later_hash))
    resumed = _make_program()
    with caplog.at_level(logging.WARNING, logger="proto_language.core.program"):
        resumed.run(checkpoint_dir=tmp_path, resume=True)
    assert resumed.current_stage == 2
    warned = [r.message for r in caplog.records if "different code" in r.message]
    if later_hash == "aaa":
        assert warned == []
    else:
        assert len(warned) == 1 and "1 proto_language file(s) differ: core/program.py" in warned[0]


def test_code_changes_lists_added_removed_and_edited_files() -> None:
    from proto_language.core.program import _code_changes

    saved = {"proto_language": {"a.py": "1", "b.py": "2", "c.py": "3"}}
    current = {"proto_language": {"a.py": "1", "b.py": "9", "d.py": "4"}, "proto_tools": {"x.py": "5"}}
    assert _code_changes(saved, current) == ["3 proto_language file(s) differ: b.py, c.py, d.py"]


def test_code_version_hashes_the_package_sources() -> None:
    from proto_language.core.program import _code_version

    version = _code_version()
    assert set(version) == {"proto_language", "proto_tools"}
    assert "core/program.py" in version["proto_language"]
    assert "__init__.py" in version["proto_tools"]


def test_checkpoint_without_code_version_warns(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    _make_program().run(checkpoint_dir=tmp_path)
    (path,) = tmp_path.glob("stage_*.json")
    payload = json.loads(path.read_text())
    del payload["code_version"]
    path.write_text(json.dumps(payload))
    with caplog.at_level(logging.WARNING, logger="proto_language.core.program"):
        _make_program().run(checkpoint_dir=tmp_path, resume=True)
    assert any("records no code version" in r.message for r in caplog.records)


def test_resume_ignores_run_environment_fields(tmp_path: Path) -> None:
    _make_program().run(checkpoint_dir=tmp_path)
    resumed = _make_program()
    resumed.optimizers[0].config.verbose = True
    resumed.run(checkpoint_dir=tmp_path, resume=True)
    assert resumed.current_stage == 2


_SAMPLER = "random-nucleotide-sample"  # the only tool _make_program's stages call


def _run_info(program: Program, path: Path, stage: int | None = None) -> dict[str, Any]:
    return json.loads((program.export(path, stage=stage) / "run_info.json").read_text())


def test_export_records_the_tools_each_stage_called(tmp_path: Path) -> None:
    program = _make_program()
    program.run()
    stage = StageTools(tools={_SAMPLER: ToolRegistry.get_version(_SAMPLER)}, recorded=True)

    assert _run_info(program, tmp_path / "out") == collect_run_info([stage, stage])
    assert _run_info(program, tmp_path / "first", stage=0)["tools_by_stage"] == [
        {"recorded": True, "tools": stage.tools}
    ]


def test_export_omits_a_declared_tool_the_run_never_called(tmp_path: Path) -> None:
    """Recorded tools are what ran: a constraint declaring a tool it does not call adds nothing."""

    @constraint(
        key="_declares-unused-tool",
        label="Declares an unused tool",
        config=GCContentConfig,
        description="Scores GC content but declares a sampler it never calls.",
        tools_called=["random-protein-sample"],
        supported_sequence_types=["dna"],
    )
    def _declares_unused(
        input_sequences: list[tuple[Sequence, ...]], config: GCContentConfig
    ) -> list[ConstraintOutput]:
        return gc_content_constraint(input_sequences, config)

    try:
        program = _make_program(num_stages=1)
        segment = program.constructs[0].segments[0]
        program.optimizers[0].constraints.append(
            ConstraintRegistry.create(
                key="_declares-unused-tool", segments=[segment], config_dict={"min_gc": 60, "max_gc": 80}
            )
        )
        assert "random-protein-sample" in Program._declared_tools(program.optimizers[0]), "control: it is declared"
        program.run()
        info = _run_info(program, tmp_path / "out")
    finally:
        ConstraintRegistry._registry.pop("_declares-unused-tool", None)
    assert list(info["tools"]) == [_SAMPLER]


def test_resumed_run_keeps_the_tools_recorded_before_the_interruption(tmp_path: Path) -> None:
    _run_until_stage_two_crashes(_make_program(), tmp_path)
    resumed = _make_program()
    resumed.run(checkpoint_dir=tmp_path, resume=True)

    assert [stage["recorded"] for stage in _run_info(resumed, tmp_path / "out")["tools_by_stage"]] == [True, True]


def test_checkpoint_without_tool_calls_falls_back_to_declared_tools(tmp_path: Path) -> None:
    """A checkpoint written before calls were recorded marks its stages ``recorded: false``."""
    _run_until_stage_two_crashes(_make_program(), tmp_path)
    (path,) = tmp_path.glob("stage_*.json")
    payload = json.loads(path.read_text())
    del payload["stage_tool_calls"]
    path.write_text(json.dumps(payload))
    resumed = _make_program()
    resumed.run(checkpoint_dir=tmp_path, resume=True)

    first, second = _run_info(resumed, tmp_path / "out")["tools_by_stage"]
    assert first == {"recorded": False, "tools": declared_stage_tools([_SAMPLER]).tools}
    assert second["recorded"] is True


def test_export_of_a_program_that_never_ran_declares_its_tools(tmp_path: Path) -> None:
    """Optimizers run outside Program record nothing, so every stage falls back to its declared tools."""
    program = _make_program()
    for optimizer in program.optimizers:
        optimizer.run()
    assert [stage["recorded"] for stage in _run_info(program, tmp_path / "out")["tools_by_stage"]] == [False, False]


def test_export_records_the_program_definition(tmp_path: Path) -> None:
    program = _make_program()
    program.run()
    out = program.export(tmp_path / "out")

    data = json.loads((out / "program.json").read_text())
    assert data == serialize_program(program, strict=False)
    assert data["seed"] == 7
    assert [stage["constraints"][0]["key"] for stage in data["optimization_stages"]] == ["gc-content", "gc-content"]


@pytest.mark.parametrize(("kind", "last_time_step"), [("mcmc", 1), ("ga", 1), ("rejection-sampling", 4)])
def test_deadline_stops_after_first_iteration(kind: str, last_time_step: int) -> None:
    """A passed deadline stops after one iteration (for rejection sampling, one batch of 4 proposals)."""
    program = _make_program(num_stages=1, num_steps=1000, kind=kind)
    with pytest.raises(TimeoutError, match="cut stage 1/1 short"):
        program.run(deadline=time.time() - 1)
    history = program.optimizers[0].history
    assert history[-1]["time_step"] == last_time_step
    assert history[-1]["optimizer"]["stop_reason"] == "deadline"


def test_deadline_cut_stage_reruns_on_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A stage the deadline cuts short is not checkpointed, so resume reruns it in full."""
    reference = _make_program()
    reference.run()

    interrupted = _make_program()
    stage_two = interrupted.optimizers[1]  # The deadline passes while stage 2 runs.
    monkeypatch.setattr(stage_two, "_arm_stop", lambda _: setattr(stage_two, "_stop_deadline", time.time() - 1))
    with pytest.raises(TimeoutError, match="cut stage 2/2 short"):
        interrupted.run(checkpoint_dir=tmp_path)
    assert sorted(p.name for p in tmp_path.glob("stage_*.json")) == ["stage_0.json"]

    resumed = _make_program()
    resumed.run(checkpoint_dir=tmp_path, resume=True)
    assert _final(resumed) == _final(reference)
    assert "stop_reason" not in resumed.optimizers[1].history[-1]["optimizer"]


class _SeededConfig(BaseConfig):
    """Config with a seed field, which running a stage fills from the program seed.

    Attributes:
        seed (int | None): Runtime seed.
    """

    seed: int | None = ConfigField(default=None, title="Seed", description="Runtime seed.")


def _g_fraction(input_sequences: list[tuple], config: _SeededConfig) -> list[ConstraintOutput]:
    return [ConstraintOutput(score=1 - seq.sequence.count("G") / len(seq.sequence)) for (seq,) in input_sequences]


def test_same_program_resumes_after_deadline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Seeds a stage writes into constraint configs do not block resuming the same Program object."""
    program = _make_program()
    for opt in program.optimizers:
        opt.constraints[0] = Constraint(
            inputs=opt.constraints[0].inputs, function=_g_fraction, function_config=_SeededConfig()
        )
    stage_two = program.optimizers[1]
    monkeypatch.setattr(stage_two, "_arm_stop", lambda _: setattr(stage_two, "_stop_deadline", time.time() - 1))
    with pytest.raises(TimeoutError):
        program.run(checkpoint_dir=tmp_path)
    assert program.optimizers[0].constraints[0].function_config.seed is not None
    monkeypatch.undo()

    program.run(checkpoint_dir=tmp_path, resume=True)
    assert program.current_stage == 2
    # The rerun stage's history starts over instead of keeping the cut-short attempt's entries.
    assert [h["time_step"] for h in stage_two.history] == list(range(6))
    assert all("stop_reason" not in h["optimizer"] for h in stage_two.history)


def test_deadline_after_final_iteration_is_a_finish(tmp_path: Path) -> None:
    program = _make_program(num_stages=1, num_steps=1)
    program.run(checkpoint_dir=tmp_path, deadline=time.time() - 1)
    assert "stop_reason" not in program.optimizers[0].history[-1]["optimizer"]
    assert (tmp_path / "stage_0.json").exists()


def test_deadline_between_stages_raises_after_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Optimizers that cannot stop early finish the stage; the deadline then stops the run."""
    monkeypatch.setattr(MCMCOptimizer, "_supports_early_stop", False)
    program = _make_program(num_steps=3)
    with pytest.raises(TimeoutError, match="Deadline reached after stage 1/2"):
        program.run(checkpoint_dir=tmp_path, deadline=time.time() - 1)
    history = program.optimizers[0].history
    assert history[-1]["time_step"] == 3
    assert "stop_reason" not in history[-1]["optimizer"]
    assert sorted(p.name for p in tmp_path.glob("stage_*.json")) == ["stage_0.json"]


def _zero_protein_score(input_sequences: list, config: BaseConfig) -> list[ConstraintOutput]:
    return [ConstraintOutput(score=0.0) for _ in input_sequences]


_zero_protein_score._constraint_supported_sequence_types = ["protein"]  # type: ignore[attr-defined]


def _backbone_then_redesign_program(backbones: list[str]) -> Program:
    """Stage 1 attaches one backbone per proposal; stage 2 redesigns each on its attached backbone."""
    segment = Segment(length=5, sequence_type="protein", label="binder")
    construct = Construct([segment])
    attach = ProteinMPNNGenerator(ProteinMPNNGeneratorConfig(structure_inputs=backbones))
    attach.assign(segment)
    redesign = ESMIF1Generator(ESMIF1GeneratorConfig(structure_source="proposal_structure"))
    redesign.assign(segment)
    stages = [
        RejectionSamplingOptimizer(
            constructs=[construct],
            generators=[generator],
            constraints=[Constraint(inputs=[segment], function=_zero_protein_score, function_config=BaseConfig())],
            config=RejectionSamplingOptimizerConfig(num_results=2, num_samples=2, proposal_batch_size=2),
        )
        for generator in (attach, redesign)
    ]
    return Program(optimizers=stages, num_results=2, seed=3)


def test_resume_between_stages_carries_proposal_structures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sample_pdb_content: str
) -> None:
    """A proposal-structure stage resumed from a checkpoint designs on the structures stage 1 attached."""
    shifted = "\n".join(
        f"{line[:30]}{float(line[30:38]) + 9.0:8.3f}{line[38:]}" if line.startswith("ATOM") else line
        for line in sample_pdb_content.splitlines()
    )
    backbones = [sample_pdb_content, shifted + "\n"]
    designed_on: list[list[str]] = []

    def fake_proteinmpnn(*, inputs: Any, config: Any) -> Any:
        design = SimpleNamespace(
            chains=[SimpleNamespace(id="A", sequence="MKVLA")],
            designed=[True],
            metrics=SimpleNamespace(perplexity=1.0, sequence_recovery=0.0),
        )
        return SimpleNamespace(design_sets=[SimpleNamespace(complexes=[design]) for _ in inputs.inputs])

    def fake_esm_if1(*, inputs: Any, config: Any) -> Any:
        designed_on.append([item.structure.structure_pdb for item in inputs.inputs])
        design = SimpleNamespace(
            designed_chains=[SimpleNamespace(id="A", sequence="WWWWW")],
            metrics={"log_likelihood": -1.0, "avg_log_likelihood": -0.2, "perplexity": 1.2},
        )
        return SimpleNamespace(design_sets=[SimpleNamespace(complexes=[design]) for _ in inputs.inputs])

    monkeypatch.setattr(
        import_module("proto_language.generator.proteinmpnn_generator"), "run_proteinmpnn_sample", fake_proteinmpnn
    )
    monkeypatch.setattr(import_module("proto_language.generator.esm_if1_generator"), "run_esm_if1_sample", fake_esm_if1)

    interrupted = _backbone_then_redesign_program(backbones)
    _run_until_stage_two_crashes(interrupted, tmp_path)
    stage_one_pdbs = sorted(
        seq.structure.structure_pdb for seq in interrupted.constructs[0].segments[0].result_sequences
    )
    saved = json.loads((tmp_path / "stage_0.json").read_text())["state"]["segments"][0]["result_sequences"]
    assert all("structure" in seq for seq in saved)  # the checkpoint stores the structures

    resumed = _backbone_then_redesign_program(backbones)
    resumed.run(checkpoint_dir=tmp_path, resume=True)

    expected = sorted(Structure(structure=pdb).structure_pdb for pdb in backbones)
    assert stage_one_pdbs == expected
    assert [sorted(call) for call in designed_on] == [expected]
    assert [seq.sequence for seq in resumed.constructs[0].segments[0].result_sequences] == ["WWWWW", "WWWWW"]


# ---------------------------------------------------------------------------
# Mid-stage checkpoints (checkpoint_interval)
# ---------------------------------------------------------------------------

# Each kind makes one generator call per iteration (a rejection-sampling batch of 4 proposals).
_MID_STAGE_STEPS = {"mcmc": 6, "ga": 6, "ga-diverse": 6, "rejection-sampling": 24}
_PREEMPTED_AT_CALL = 5  # With checkpoint_interval=2, iteration 4 is the stage's last checkpoint.


def _mid_stage_program(kind: str, interval: int | None) -> Program:
    # Promotion reads the previous stage's energies, which a resume into stage 2 must not need.
    program = _make_program(
        kind=kind, num_steps=_MID_STAGE_STEPS[kind], promotion=StagePromotionConfig(max_candidates=1)
    )
    for opt in program.optimizers:
        opt.config.checkpoint_interval = interval
    return program


def _record_tool_calls(
    monkeypatch: pytest.MonkeyPatch, calls: list[tuple[int | None, tuple[str, ...]]], on_call: Callable[[int], None]
) -> None:
    """Record (seed, input sequences) of every generator tool call; ``on_call(n)`` runs before call n."""
    import proto_language.generator.random_nucleotide_generator as module

    def recording(*, inputs: Any, config: Any) -> Any:
        on_call(len(calls) + 1)
        calls.append((config.seed, tuple(str(s) for s in inputs.sequences)))
        return run_random_nucleotide_sample(inputs=inputs, config=config)

    monkeypatch.setattr(module, "run_random_nucleotide_sample", recording)


def _reference_calls(
    monkeypatch: pytest.MonkeyPatch, kind: str
) -> tuple[Program, list[tuple[int | None, tuple[str, ...]]]]:
    calls: list[tuple[int | None, tuple[str, ...]]] = []
    _record_tool_calls(monkeypatch, calls, lambda _n: None)
    reference = _mid_stage_program(kind, None)
    reference.run()
    return reference, calls


def _preempt_stage(
    monkeypatch: pytest.MonkeyPatch, kind: str, stage: int, interval: int | None, checkpoint_dir: Path
) -> list[tuple[int | None, tuple[str, ...]]]:
    """Run until the given stage's 5th generator call raises, as a preemption would; return the calls made."""
    calls: list[tuple[int | None, tuple[str, ...]]] = []
    crash_at = stage * _MID_STAGE_STEPS["mcmc"] + _PREEMPTED_AT_CALL  # every kind makes 6 calls per stage

    def crash(n: int) -> None:
        if n == crash_at:
            raise RuntimeError("preempted")

    _record_tool_calls(monkeypatch, calls, crash)
    with pytest.raises(RuntimeError, match="preempted"):
        _mid_stage_program(kind, interval).run(checkpoint_dir=checkpoint_dir)
    return calls


def _resume_calls(
    monkeypatch: pytest.MonkeyPatch, kind: str, interval: int | None, checkpoint_dir: Path
) -> tuple[Program, list[tuple[int | None, tuple[str, ...]]]]:
    calls: list[tuple[int | None, tuple[str, ...]]] = []
    _record_tool_calls(monkeypatch, calls, lambda _n: None)
    resumed = _mid_stage_program(kind, interval)
    resumed.run(checkpoint_dir=checkpoint_dir, resume=True)
    return resumed, calls


def _json(value: Any) -> Any:
    return json.loads(json.dumps(make_json_safe(value), default=str))


@pytest.mark.parametrize("stage", [0, 1], ids=["first-stage", "second-stage"])
@pytest.mark.parametrize("kind", ["mcmc", "ga", "ga-diverse", "rejection-sampling"])
def test_resume_mid_stage_reproduces_uninterrupted_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, stage: int
) -> None:
    """Preempted during iteration 5 with checkpoints every 2, resume replays the uninterrupted calls from 5 on."""
    clustering_calls = patch_clustering(monkeypatch)
    reference, reference_calls = _reference_calls(monkeypatch, kind)
    assert bool(clustering_calls) is (kind == "ga-diverse")
    interrupted_calls = _preempt_stage(monkeypatch, kind, stage, 2, tmp_path)
    assert sorted(p.name for p in tmp_path.glob("stage_*.json")) == [f"stage_{stage}_iter_4.json"]

    resumed, resumed_calls = _resume_calls(monkeypatch, kind, 2, tmp_path)

    done = stage * _MID_STAGE_STEPS["mcmc"] + 4  # generator calls covered by the checkpoint
    assert interrupted_calls[:done] + resumed_calls == reference_calls
    assert len({seed for seed, _ in reference_calls}) == len(reference_calls)  # each call drew a new seed
    assert _final(resumed) == _final(reference)
    assert [opt.history for opt in resumed.optimizers] == _json([opt.history for opt in reference.optimizers])
    # Every random stream of the stages run after the resume ends where the uninterrupted run's did,
    # including draws no result depends on.
    for ours, theirs in zip(resumed.optimizers[stage:], reference.optimizers[stage:], strict=True):
        assert ours._rng.getstate() == theirs._rng.getstate()
        assert ours.generators[0]._rng.getstate() == theirs.generators[0]._rng.getstate()  # type: ignore[union-attr]
    assert sorted(p.name for p in tmp_path.glob("stage_*.json")) == ["stage_1.json"]
    assert (
        _run_info(resumed, tmp_path / "resumed")["tools_by_stage"]
        == (_run_info(reference, tmp_path / "reference")["tools_by_stage"])
    )


@pytest.mark.parametrize("kind", ["mcmc", "ga"])
def test_mid_stage_resume_keeps_the_weight_schedule(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    """A stage resumed after iteration 4 scores and re-weights iterations 5 and 6 like the uninterrupted run."""
    unscheduled = _STAGES[kind]

    def scheduled(steps: int) -> tuple[type[Optimizer], BaseOptimizerConfig]:
        optimizer_class, config = unscheduled(steps)
        assert isinstance(config, WeightScheduleConfig)
        config.constraint_weight_schedules = [
            ConstraintWeightSchedule(constraint_label="gc_content_constraint", start_weight=0.5, end_weight=3.0)
        ]
        return optimizer_class, config

    monkeypatch.setitem(_STAGES, kind, scheduled)
    reference, reference_calls = _reference_calls(monkeypatch, kind)
    interrupted_calls = _preempt_stage(monkeypatch, kind, 1, 2, tmp_path)
    resumed, resumed_calls = _resume_calls(monkeypatch, kind, 2, tmp_path)

    assert interrupted_calls[: 6 + 4] + resumed_calls == reference_calls
    assert [opt.history for opt in resumed.optimizers] == _json([opt.history for opt in reference.optimizers])
    weight = linear_decay(0.5, 3.0)
    for snapshot in resumed.optimizers[1].history:
        for result in snapshot["results"]:
            record = result["constructs"][0]["segments"][0]["constraints"]["gc_content_constraint"]
            assert record["weight"] == pytest.approx(weight(snapshot["time_step"], 6)), snapshot["time_step"]


def test_mid_stage_resume_keeps_the_calls_made_before_the_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The running stage's calls so far are saved, so a tool called only before the checkpoint stays recorded."""
    _preempt_stage(monkeypatch, "mcmc", 1, 2, tmp_path / "ckpt")
    path = tmp_path / "ckpt" / "stage_1_iter_4.json"
    payload = json.loads(path.read_text())
    earlier, running = payload["stage_tool_calls"]
    assert earlier == running == {_SAMPLER: ToolRegistry.get_version(_SAMPLER)}
    # Stand in for a tool the stage called only before the checkpoint (e.g. during promotion).
    running["random-protein-sample"] = ToolRegistry.get_version("random-protein-sample")
    path.write_text(json.dumps(payload))

    resumed, _ = _resume_calls(monkeypatch, "mcmc", 2, tmp_path / "ckpt")

    first, second = _run_info(resumed, tmp_path / "out")["tools_by_stage"]
    assert first == {"recorded": True, "tools": earlier}
    assert second["recorded"] is True
    assert set(second["tools"]) == {_SAMPLER, "random-protein-sample"}


def test_resume_without_mid_stage_checkpoints_reruns_the_stage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Control: without checkpoint_interval the same preemption reruns stage 2, so the call comparison fails."""
    reference, reference_calls = _reference_calls(monkeypatch, "mcmc")
    interrupted_calls = _preempt_stage(monkeypatch, "mcmc", 1, None, tmp_path)
    assert sorted(p.name for p in tmp_path.glob("stage_*.json")) == ["stage_0.json"]

    resumed, resumed_calls = _resume_calls(monkeypatch, "mcmc", None, tmp_path)

    assert interrupted_calls[: 6 + 4] + resumed_calls != reference_calls
    assert resumed_calls == reference_calls[6:]  # all of stage 2 again
    assert _final(resumed) == _final(reference)


def test_deadline_cut_resumes_from_last_mid_stage_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A deadline that passes during iteration 5 stops after it; resume redoes 5 from the iteration-4 checkpoint."""
    reference, reference_calls = _reference_calls(monkeypatch, "mcmc")
    program = _mid_stage_program("mcmc", 2)
    calls: list[tuple[int | None, tuple[str, ...]]] = []
    stage_two = program.optimizers[1]

    def pass_deadline(n: int) -> None:
        if n == 6 + 5:
            stage_two._stop_deadline = time.time() - 1

    _record_tool_calls(monkeypatch, calls, pass_deadline)
    with pytest.raises(TimeoutError, match="cut stage 2/2 short; resume continues it after iteration 4"):
        program.run(checkpoint_dir=tmp_path, deadline=time.time() + 3600)
    assert stage_two.history[-1]["time_step"] == 5
    assert sorted(p.name for p in tmp_path.glob("stage_*.json")) == ["stage_1_iter_4.json"]

    resumed_calls: list[tuple[int | None, tuple[str, ...]]] = []
    _record_tool_calls(monkeypatch, resumed_calls, lambda _n: None)
    for opt in program.optimizers:  # The same Program resumes; the interval is not part of the fingerprint.
        opt.config.checkpoint_interval = 3
    program.run(checkpoint_dir=tmp_path, resume=True)

    assert calls[: 6 + 4] + resumed_calls == reference_calls
    assert _final(program) == _final(reference)
    assert [h["time_step"] for h in stage_two.history] == list(range(7))
    assert all("stop_reason" not in h["optimizer"] for h in stage_two.history)


def test_mid_stage_resume_keeps_plateau_progress(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The plateau baseline and counter resume too, so the stage stops at the uninterrupted run's step."""

    def build() -> Program:
        program = _make_program(num_stages=1, num_steps=20)
        program.optimizers[0].config.plateau_patience = 2
        program.optimizers[0].config.checkpoint_interval = 2
        return program

    reference = build()
    reference.run()
    assert reference.optimizers[0].history[-1]["optimizer"]["stop_reason"] == "plateau"
    stop_step = reference.optimizers[0].history[-1]["time_step"]
    assert stop_step == 16  # the energy last improves at step 14, which the checkpoint below follows

    calls: list[tuple[int | None, tuple[str, ...]]] = []

    def crash(n: int) -> None:
        if n == 15:
            raise RuntimeError("preempted")

    _record_tool_calls(monkeypatch, calls, crash)
    with pytest.raises(RuntimeError, match="preempted"):
        build().run(checkpoint_dir=tmp_path)
    assert sorted(p.name for p in tmp_path.glob("stage_*.json")) == ["stage_0_iter_14.json"]
    monkeypatch.undo()

    resumed = build()
    resumed.run(checkpoint_dir=tmp_path, resume=True)
    assert resumed.optimizers[0].history[-1]["time_step"] == stop_step
    assert _final(resumed) == _final(reference)


def test_mid_stage_checkpoint_restores_constraint_seed_cursors(tmp_path: Path) -> None:
    """Constraints that advance their seed per evaluation resume at the checkpointed offset."""

    class _CursorConfig(BaseConfig):
        """Config with a per-evaluation seed cursor.

        Attributes:
            seed (int | None): Runtime seed.
        """

        seed: int | None = ConfigField(default=None, title="Seed", description="Runtime seed.")
        _evaluation_seed_offset: int = PrivateAttr(default=0)

    def scored(input_sequences: list[tuple], config: _CursorConfig) -> list[ConstraintOutput]:
        config._evaluation_seed_offset += 1
        return [ConstraintOutput(score=1 - seq.sequence.count("G") / len(seq.sequence)) for (seq,) in input_sequences]

    def build() -> Program:
        program = _mid_stage_program("mcmc", 2)
        for opt in program.optimizers:
            opt.constraints[0] = Constraint(
                inputs=opt.constraints[0].inputs, function=scored, function_config=_CursorConfig()
            )
        return program

    crashing = build()
    stage_two = crashing.optimizers[1]
    real_sample = stage_two.generators[0].sample
    samples = iter(range(1, 100))

    def sample_then_crash() -> None:
        if next(samples) == 5:
            raise RuntimeError("preempted")
        real_sample()

    stage_two.generators[0].sample = sample_then_crash  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="preempted"):
        crashing.run(checkpoint_dir=tmp_path)
    payload = json.loads((tmp_path / "stage_1_iter_4.json").read_text())
    assert payload["in_progress"]["constraints"] == [[5]]  # the initial scoring plus 4 steps

    resumed = build()
    resumed.run(checkpoint_dir=tmp_path, resume=True)
    assert resumed.optimizers[1].constraints[0].function_config._evaluation_seed_offset == 7


def test_checkpoint_interval_refused_with_reason_for_unsupported_optimizer() -> None:
    from proto_language.optimizer import SurrogateOptimizer, SurrogateOptimizerConfig

    def build(interval: int | None) -> SurrogateOptimizer:
        segment = Segment(sequence="A" * 12, sequence_type="dna")
        gen = RandomNucleotideGenerator(RandomNucleotideGeneratorConfig())
        gen.assign(segment)
        gc = Constraint(inputs=[segment], function=gc_content_constraint, function_config={"min_gc": 60, "max_gc": 80})
        config = SurrogateOptimizerConfig(
            num_rounds=2, candidates_per_round=4, evaluations_per_round=2, num_results=1, checkpoint_interval=interval
        )
        return SurrogateOptimizer(constructs=[Construct([segment])], generators=[gen], constraints=[gc], config=config)

    with pytest.raises(ValueError, match=r"SurrogateOptimizer checkpoint_interval=1 is not supported: its scored"):
        build(1)
    program = Program(optimizers=[build(None)], num_results=1, seed=0)
    program.optimizers[0].config.checkpoint_interval = 1  # assigned after construction: refused at run time
    with pytest.raises(ValueError, match="is not supported"):
        program.run()


def test_checkpoint_interval_refused_when_a_generator_cannot_resume(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(RandomNucleotideGenerator, "_mid_stage_checkpoint_refusal", property(lambda self: "global RNG"))
    with pytest.raises(ValueError, match="MCMCOptimizer checkpoint_interval=2 is not supported: global RNG"):
        _mid_stage_program("mcmc", 2).run()
