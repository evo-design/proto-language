"""Minimal tests verifying core behavior of the SurrogateOptimizer."""

import pytest
from proto_tools.transforms.masking import MaskingStrategy
from pydantic import BaseModel, ValidationError

from proto_language.core import Constraint, ConstraintOutput, Construct, Segment
from proto_language.generator import RandomNucleotideGenerator, RandomNucleotideGeneratorConfig
from proto_language.optimizer import SurrogateOptimizer, SurrogateOptimizerConfig

CALLS: list[int] = []


class _EmptyConfig(BaseModel):
    pass


def _non_g_constraint(input_sequences, config):
    """Toy energy: fraction of non-G bases (lower is better); records batch sizes."""
    CALLS.append(len(input_sequences))
    return [
        ConstraintOutput(score=sum(c != "G" for c in seq.sequence) / len(seq.sequence)) for (seq,) in input_sequences
    ]


_non_g_constraint._constraint_supported_sequence_types = ["dna"]
_non_g_constraint._constraint_num_input_sequences_per_tuple = 1


def test_surrogate_improves_with_limited_evaluations():
    """Energy improves over rounds while each round scores only evaluations_per_round candidates."""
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

    assert CALLS == [2] + [5] * 6
    assert len(segment.result_sequences) == 2
    energies = [min(r["energy_score"] for r in snap["results"]) for snap in opt.history[1:]]
    assert energies == sorted(energies, reverse=True)
    assert energies[-1] < energies[0] <= 1


def test_config_validation():
    """evaluations_per_round must not exceed candidates_per_round."""
    with pytest.raises(ValidationError, match="evaluations_per_round"):
        SurrogateOptimizerConfig(num_rounds=1, candidates_per_round=5, evaluations_per_round=6)
    with pytest.raises(ValidationError):
        SurrogateOptimizerConfig(num_rounds=0)
