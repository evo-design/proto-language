"""Minimal tests verifying core behavior of the SurrogateOptimizer."""

import pytest
from proto_tools.transforms.masking import MaskingStrategy
from pydantic import BaseModel, ValidationError

from proto_language.core import Constraint, ConstraintOutput, Construct, Segment, Sequence
from proto_language.generator import RandomNucleotideGenerator, RandomNucleotideGeneratorConfig
from proto_language.optimizer import SurrogateOptimizer, SurrogateOptimizerConfig

CALLS: list[list[str]] = []


class _EmptyConfig(BaseModel):
    """Empty config for the toy constraint."""


def _non_g_constraint(input_sequences: list[tuple[Sequence, ...]], config: _EmptyConfig) -> list[ConstraintOutput]:
    """Toy energy: fraction of non-G bases (lower is better); records scored sequences."""
    CALLS.append([seq.sequence for (seq,) in input_sequences])
    return [
        ConstraintOutput(score=sum(c != "G" for c in seq.sequence) / len(seq.sequence)) for (seq,) in input_sequences
    ]


_non_g_constraint._constraint_supported_sequence_types = ["dna"]  # type: ignore[attr-defined]
_non_g_constraint._constraint_num_input_sequences_per_tuple = 1  # type: ignore[attr-defined]


def test_surrogate_improves_with_limited_evaluations() -> None:
    """Energy improves over rounds while each round scores only evaluations_per_round new candidates."""
    CALLS.clear()
    segment = Segment(sequence="A" * 12, sequence_type="dna")
    gen = RandomNucleotideGenerator(RandomNucleotideGeneratorConfig(masking_strategy=MaskingStrategy(num_mutations=2)))
    gen.assign(segment)
    constraint = Constraint(inputs=[segment], function=_non_g_constraint, function_config=_EmptyConfig())
    config = SurrogateOptimizerConfig(
        num_rounds=6, candidates_per_round=60, evaluations_per_round=5, num_results=2, seed=0
    )
    opt = SurrogateOptimizer(
        constructs=[Construct([segment])], generators=[gen], constraints=[constraint], config=config
    )

    opt.run()

    # Identical starting results are scored once and no sequence is scored twice.
    assert [len(batch) for batch in CALLS] == [1] + [5] * 6
    scored = [s for batch in CALLS for s in batch]
    assert len(scored) == len(set(scored))
    assert len(segment.result_sequences) == 2
    energies = [min(r["energy_score"] for r in snap["results"]) for snap in opt.history[1:]]
    assert energies == sorted(energies, reverse=True)
    assert energies[-1] < energies[0] <= 1


def test_config_validation() -> None:
    """evaluations_per_round must not exceed candidates_per_round."""
    with pytest.raises(ValidationError, match="evaluations_per_round"):
        SurrogateOptimizerConfig(num_rounds=1, candidates_per_round=5, evaluations_per_round=6)


def test_features_align_segments_of_varying_length() -> None:
    """Each segment is one-hot encoded in its own padded block, so later segments stay aligned."""
    seg_a = Segment(sequence="AC", sequence_type="dna")
    seg_b = Segment(sequence="GT", sequence_type="dna")
    gen = RandomNucleotideGenerator(RandomNucleotideGeneratorConfig())
    gen.assign(seg_a)
    constraint = Constraint(inputs=[seg_a], function=_non_g_constraint, function_config=_EmptyConfig())
    opt = SurrogateOptimizer(
        constructs=[Construct([seg_a, seg_b])],
        generators=[gen],
        constraints=[constraint],
        config=SurrogateOptimizerConfig(num_rounds=1, candidates_per_round=2, evaluations_per_round=1),
    )
    features = opt._features([("A", "GT"), ("ACG", "GT")])
    dna_width = 3 * len(seg_a.ordered_vocab())
    assert features.shape == (2, dna_width + 2 * len(seg_b.ordered_vocab()))
    assert (features[0, dna_width:] == features[1, dna_width:]).all()
