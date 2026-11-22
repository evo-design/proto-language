"""Tests for the MAP-Elites optimizer."""

import importlib
import time
from collections.abc import Callable
from typing import Any

import pytest
from pydantic import BaseModel

from proto_language.core import Constraint, ConstraintOutput, Construct, Program, Segment, Sequence
from proto_language.generator import RandomNucleotideGenerator, RandomNucleotideGeneratorConfig
from proto_language.optimizer import MAPElitesOptimizer, MAPElitesOptimizerConfig


class EmptyConfig(BaseModel):
    """Dummy config for test constraints."""


def gc_fraction(input_sequences: list[tuple[Sequence, ...]], config: EmptyConfig) -> list[ConstraintOutput]:
    """Score proposals by GC fraction (descriptor)."""
    del config
    return [ConstraintOutput(score=sum(c in "GC" for c in s.sequence) / len(s.sequence)) for (s,) in input_sequences]


def a_fraction(input_sequences: list[tuple[Sequence, ...]], config: EmptyConfig) -> list[ConstraintOutput]:
    """Score proposals by A fraction (fitness)."""
    del config
    return [ConstraintOutput(score=s.sequence.count("A") / len(s.sequence)) for (s,) in input_sequences]


def t_fraction(input_sequences: list[tuple[Sequence, ...]], config: EmptyConfig) -> list[ConstraintOutput]:
    """Score proposals by T fraction (second descriptor)."""
    del config
    return [ConstraintOutput(score=s.sequence.count("T") / len(s.sequence)) for (s,) in input_sequences]


def c_fraction(input_sequences: list[tuple[Sequence, ...]], config: EmptyConfig) -> list[ConstraintOutput]:
    """Score proposals by C fraction (filter)."""
    del config
    return [ConstraintOutput(score=s.sequence.count("C") / len(s.sequence)) for (s,) in input_sequences]


def raw_score(input_sequences: list[tuple[Sequence, ...]], config: EmptyConfig) -> list[ConstraintOutput]:
    """Return an out-of-range raw score."""
    del config
    return [ConstraintOutput(score=1.5) for _ in input_sequences]


raw_score._constraint_allow_raw_scores = True  # type: ignore[attr-defined]


ScoringFunction = Callable[[list[tuple[Sequence, ...]], EmptyConfig], list[ConstraintOutput]]


def _build(
    descriptors: list[str],
    num_iterations: int = 20,
    gc_weight: float = 1.0,
    extra: tuple[tuple[ScoringFunction, float | None], ...] = (),
    **config: Any,
) -> MAPElitesOptimizer:
    """Build a 12-nt DNA MAP-Elites run; ``extra`` adds (function, threshold) constraints labeled by name."""
    segment = Segment(sequence="ACGTACGTACGT", sequence_type="dna", label="dna")
    generator = RandomNucleotideGenerator(RandomNucleotideGeneratorConfig())
    generator.assign(segment)
    constraints = [
        Constraint(inputs=[segment], function=gc_fraction, function_config=EmptyConfig(), label="gc", weight=gc_weight),
        Constraint(inputs=[segment], function=a_fraction, function_config=EmptyConfig(), label="a"),
    ]
    constraints += [
        Constraint(inputs=[segment], function=fn, function_config=EmptyConfig(), label=fn.__name__, threshold=threshold)
        for fn, threshold in extra
    ]
    optimizer_config = MAPElitesOptimizerConfig(
        num_iterations=num_iterations,
        descriptor_constraints=descriptors,
        bins_per_descriptor=4,
        offspring_per_iteration=8,
        num_results=3,
        seed=0,
        **config,
    )
    return MAPElitesOptimizer(
        constructs=[Construct([segment])], generators=[generator], constraints=constraints, config=optimizer_config
    )


def _run_recording_pool_sizes(opt: MAPElitesOptimizer) -> list[int]:
    """Run ``opt`` and return the proposal pool size seen by each ``score_energy`` call."""
    pool_sizes: list[int] = []
    score_energy = opt.score_energy

    def _record() -> None:
        pool_sizes.append(len(opt.segments[0].proposal_sequences))
        score_energy()

    opt.score_energy = _record  # type: ignore[method-assign]
    opt.run()
    return pool_sizes


def test_archive_fills_cells_and_results_are_distinct() -> None:
    opt = _build(["gc"])
    pool_sizes = _run_recording_pool_sizes(opt)
    # The identical starting pool is scored once; later batches are full.
    assert pool_sizes[0] == 1 and set(pool_sizes[1:]) == {8}
    assert len(opt.archive) > 1
    cells = {min(int(gc_fraction([(s,)], EmptyConfig())[0].score * 4), 3) for s in opt.segments[0].result_sequences}
    assert opt.energy_scores[0] == min(energy for _, energy, _ in opt.archive.values())
    assert len(cells) == 3
    archive = opt.history[-1]["optimizer"]["archive"]
    assert len(archive) == len(opt.archive)
    assert set(archive[0]["descriptor_scores"]) == {"gc"}


def test_duplicate_children_are_scored_once() -> None:
    opt = _build(["gc"], num_iterations=2)
    opt.generators[0].sample = lambda: None  # type: ignore[method-assign]  # children stay copies of the lone elite
    assert _run_recording_pool_sizes(opt) == [1, 1, 1]
    assert len(opt.archive) == 1


@pytest.mark.parametrize(
    ("cells", "expected"),
    [
        # Lowest-energy-K would pick cells 0-2; farthest-point adds the far corner instead.
        ([(0,), (1,), (2,), (3,)], [(0,), (3,)]),
        # In 2-D the diagonal corner is farther than the lower-energy edge corners.
        ([(0, 0), (3, 0), (0, 3), (3, 3)], [(0, 0), (3, 3)]),
    ],
)
def test_selection_spreads_across_descriptor_space(
    cells: list[tuple[int, ...]], expected: list[tuple[int, ...]]
) -> None:
    opt = _build(["gc"], num_iterations=1)
    seq = [Sequence("AAAA", sequence_type="dna")]
    for cell, energy in zip(cells, [0.1, 0.2, 0.3, 0.9], strict=True):
        opt._insert(cell, seq, energy, [0.0])
    assert opt._select_cells(2) == expected


def test_small_archive_returns_distinct_elites(caplog: pytest.LogCaptureFixture) -> None:
    opt = _build(["gc"], num_iterations=1)
    opt._prepare_run()
    opt._insert((0,), [Sequence("AAAA", sequence_type="dna")], 0.1, [0.0])
    opt._insert((2,), [Sequence("GGAA", sequence_type="dna")], 0.2, [0.5])
    opt._write_results()
    opt._save_snapshot(opt.num_steps)
    assert [s.sequence for s in opt.segments[0].result_sequences] == ["AAAA", "GGAA"]
    assert opt.energy_scores == [0.1, 0.2]
    assert "only 2/3 cells" in caplog.text


def test_child_replaces_elite_only_when_better() -> None:
    opt = _build(["gc"], num_iterations=1)
    seq = [Sequence("AAAA", sequence_type="dna")]
    opt._insert((0,), seq, 0.5, [0.0])
    opt._insert((0,), seq, 0.7, [0.0])
    assert opt.archive[(0,)][1] == 0.5
    opt._insert((0,), seq, 0.1, [0.0])
    assert opt.archive[(0,)][1] == 0.1


def test_descriptor_out_of_range_raises() -> None:
    opt = _build(["gc"])
    opt.constraints[0]._function = raw_score
    with pytest.raises(ValueError, match="outside"):
        opt.run()


@pytest.mark.parametrize(
    ("descriptor", "match"),
    [("missing", "Unknown descriptor"), ("c_fraction", "is a filter"), ("raw_score", "returns raw scores")],
)
def test_invalid_descriptor_raises(descriptor: str, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _build([descriptor], extra=((c_fraction, 0.2), (raw_score, None)))


def test_two_descriptor_grid_with_filter() -> None:
    # The start (C fraction 0.25) fails the filter, so the archive is seeded by passing children.
    opt = _build(["gc", "t_fraction"], extra=((t_fraction, None), (c_fraction, 0.2)))
    opt.run()

    def cell_of(seq: Sequence) -> tuple[int, ...]:
        return tuple(min(int(fn([(seq,)], EmptyConfig())[0].score * 4), 3) for fn in (gc_fraction, t_fraction))

    assert len(opt.archive) >= 3
    for cell, ((seq,), _, _) in opt.archive.items():
        assert c_fraction([(seq,)], EmptyConfig())[0].score <= 0.2
        assert cell == cell_of(seq)
    picked = {cell_of(seq) for seq in opt.segments[0].result_sequences}
    assert len(picked) == 3 and min(opt.archive, key=lambda c: (opt.archive[c][1], c)) in picked


def test_all_scorers_as_descriptors_warns(caplog: pytest.LogCaptureFixture) -> None:
    _build(["gc", "a"])
    assert "no scoring constraint outside the descriptors" in caplog.text


def test_descriptors_survive_compiler_grouping(monkeypatch: pytest.MonkeyPatch) -> None:
    compiler = importlib.import_module("proto_language.optimizer.constraint_compiler")

    real = compiler.evaluate_scoring_constraints

    def grouped(*args, **kwargs):  # type: ignore[no-untyped-def]
        return [[sum(col) for col in zip(*real(*args, **kwargs), strict=True)]]  # one unit for all scorers

    monkeypatch.setattr(compiler, "evaluate_scoring_constraints", grouped)
    opt = _build(["gc"])
    opt.run()
    assert len(opt.archive) > 1


def test_zero_weight_descriptor_bins_without_entering_fitness() -> None:
    opt = _build(["gc"], gc_weight=0.0)
    opt.run()
    assert len(opt.archive) > 1
    for (seq,), energy, _ in opt.archive.values():
        assert energy == pytest.approx(seq.sequence.count("A") / len(seq.sequence))


def test_fitness_sums_non_descriptor_scores_exactly() -> None:
    opt = _build(["gc"], num_iterations=1)
    opt._prepare_run()
    opt.segments[0].proposal_sequences = [Sequence("AACTTTTTTTTT", sequence_type="dna")]
    opt._score_and_insert()
    # (1/12 + 2/12) - 1/12 != 2/12 in floats, so energy minus descriptor terms would miss this.
    assert opt.archive[(0,)][1] == 2 / 12


@pytest.mark.parametrize(
    ("config", "deadline", "reason", "last_step"),
    [({}, -1.0, "deadline", 1), ({"plateau_patience": 1, "plateau_min_delta": 1.0}, None, "plateau", 2)],
)
def test_stops_early(config: dict[str, Any], deadline: float | None, reason: str, last_step: int) -> None:
    """A passed deadline stops after the first iteration; no improvement above min_delta stops once patience runs out."""
    opt = _build(["gc"], num_iterations=10, **config)
    program = Program(optimizers=[opt], num_results=3, seed=0)
    if deadline is None:
        program.run()
    else:
        with pytest.raises(TimeoutError):
            program.run(deadline=time.time() + deadline)

    last = opt.history[-1]
    assert (last["time_step"], last["optimizer"]["stop_reason"]) == (last_step, reason)
    assert len(last["optimizer"]["archive"]) == len(opt.archive)
