"""Tests for Program stage-boundary checkpoints, resume, and cooperative time limits."""

import json
import time
from pathlib import Path

import pytest
from proto_tools.transforms.masking import MaskingStrategy

from proto_language.constraint import gc_content_constraint
from proto_language.core import Constraint, Construct, Optimizer, Program, Segment
from proto_language.generator import RandomNucleotideGenerator, RandomNucleotideGeneratorConfig
from proto_language.optimizer import MCMCOptimizer, MCMCOptimizerConfig


def _make_program(num_stages: int = 2, num_steps: int = 5, seed: int = 7) -> Program:
    segment = Segment(sequence="A" * 30, sequence_type="dna", label="seg")
    construct = Construct([segment])
    optimizers: list[Optimizer] = []
    for _ in range(num_stages):
        gen = RandomNucleotideGenerator(
            RandomNucleotideGeneratorConfig(masking_strategy=MaskingStrategy(num_mutations=2))
        )
        gen.assign(segment)
        gc = Constraint(inputs=[segment], function=gc_content_constraint, function_config={"min_gc": 60, "max_gc": 80})
        config = MCMCOptimizerConfig(num_results=2, proposals_per_result=4, num_steps=num_steps)
        optimizers.append(MCMCOptimizer(constructs=[construct], generators=[gen], constraints=[gc], config=config))
    return Program(optimizers=optimizers, num_results=2, seed=seed)


def _final(program: Program) -> tuple[list[str], list[float]]:
    return [s.sequence for s in program.constructs[0].joined_sequences], list(program.energy_scores)


def _crash() -> None:
    raise RuntimeError("crash")


def test_resume_after_stage_one_reproduces_uninterrupted_run(tmp_path: Path) -> None:
    reference = _make_program()
    reference.run()

    interrupted = _make_program()
    interrupted.optimizers[1].run = _crash  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="crash"):
        interrupted.run(checkpoint_dir=tmp_path)

    resumed = _make_program()
    resumed.run(checkpoint_dir=tmp_path, resume=True)

    assert resumed.optimizers[0].history == json.loads(json.dumps(interrupted.optimizers[0].history))
    assert _final(resumed) == _final(reference)
    assert resumed.get_stage_results(0)["results"][0]["energy_score"] is not None
    assert len(resumed.extract_results(resumed.energy_scores)["results"]) == 2
    assert [p.name for p in tmp_path.glob("stage_*.json")] == ["stage_1.json"]


def test_resume_fingerprint_mismatch_raises(tmp_path: Path) -> None:
    _make_program().run(checkpoint_dir=tmp_path)
    with pytest.raises(ValueError, match="does not match"):
        _make_program(seed=8).run(checkpoint_dir=tmp_path, resume=True)


def test_deadline_stops_mcmc_early() -> None:
    program = _make_program(num_stages=1, num_steps=1000)
    program.run(deadline=time.time() - 1)
    history = program.optimizers[0].history
    assert history[-1]["time_step"] == 1
    assert history[-1]["optimizer"]["stop_reason"] == "deadline"


def test_deadline_between_stages_raises_after_checkpoint(tmp_path: Path) -> None:
    program = _make_program()
    with pytest.raises(TimeoutError, match="Deadline reached"):
        program.run(checkpoint_dir=tmp_path, deadline=time.time() - 1)
    assert program.current_stage == 1
    payload = json.loads((tmp_path / "stage_0.json").read_text())
    assert payload["stage"] == 0
    assert payload["histories"][0][-1]["optimizer"]["stop_reason"] == "deadline"
    assert not (tmp_path / "stage_1.json").exists()


def test_deadline_not_armed_for_optimizers_without_early_stop(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(MCMCOptimizer, "_supports_early_stop", False)
    program = _make_program(num_stages=1, num_steps=3)
    program.run(deadline=time.time() - 1)
    history = program.optimizers[0].history
    assert history[-1]["time_step"] == 3
    assert "stop_reason" not in history[-1]["optimizer"]
