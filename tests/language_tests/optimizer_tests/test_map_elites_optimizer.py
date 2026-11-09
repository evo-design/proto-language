"""Tests for the MAP-Elites optimizer."""

import pytest
from pydantic import BaseModel

from proto_language.core import Constraint, ConstraintOutput, Construct, Segment, Sequence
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


def raw_score(input_sequences: list[tuple[Sequence, ...]], config: EmptyConfig) -> list[ConstraintOutput]:
    """Return an out-of-range raw score."""
    del config
    return [ConstraintOutput(score=1.5) for _ in input_sequences]


raw_score._constraint_allow_raw_scores = True  # type: ignore[attr-defined]


def _build(descriptors: list[str], num_iterations: int = 20) -> MAPElitesOptimizer:
    segment = Segment(sequence="ACGTACGTACGT", sequence_type="dna", label="dna")
    generator = RandomNucleotideGenerator(RandomNucleotideGeneratorConfig())
    generator.assign(segment)
    constraints = [
        Constraint(inputs=[segment], function=gc_fraction, function_config=EmptyConfig(), label="gc"),
        Constraint(inputs=[segment], function=a_fraction, function_config=EmptyConfig(), label="a"),
    ]
    config = MAPElitesOptimizerConfig(
        num_iterations=num_iterations,
        descriptor_constraints=descriptors,
        bins_per_descriptor=4,
        batch_size=8,
        num_results=3,
        seed=0,
    )
    return MAPElitesOptimizer(
        constructs=[Construct([segment])], generators=[generator], constraints=constraints, config=config
    )


def test_archive_fills_cells_and_results_are_distinct() -> None:
    opt = _build(["gc"])
    opt.run()
    assert len(opt.archive) > 1
    cells = {min(int(gc_fraction([(s,)], EmptyConfig())[0].score * 4), 3) for s in opt.segments[0].result_sequences}
    best = sorted(energy for _, energy in opt.archive.values())[:3]
    assert opt.energy_scores == best
    assert len(cells) == 3


def test_child_replaces_elite_only_when_better() -> None:
    opt = _build(["gc"], num_iterations=1)
    seq = [Sequence("AAAA", sequence_type="dna")]
    opt._insert((0,), seq, 0.5)
    opt._insert((0,), seq, 0.7)
    assert opt.archive[(0,)][1] == 0.5
    opt._insert((0,), seq, 0.1)
    assert opt.archive[(0,)][1] == 0.1


def test_descriptor_out_of_range_raises() -> None:
    opt = _build(["gc"])
    opt.constraints[0]._function = raw_score
    with pytest.raises(ValueError, match="outside"):
        opt.run()


def test_unknown_descriptor_raises() -> None:
    with pytest.raises(ValueError, match="Unknown descriptor"):
        _build(["missing"])
