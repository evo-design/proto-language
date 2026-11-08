"""Tests for the CMAESOptimizer."""

from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from proto_language.core import Constraint, ConstraintOutput, Construct, Segment
from proto_language.generator import (
    PositionWeightGenerator,
    PositionWeightGeneratorConfig,
    RandomProteinGenerator,
    RandomProteinGeneratorConfig,
)
from proto_language.optimizer import CMAESOptimizer, CMAESOptimizerConfig


class _Cfg(BaseModel):
    """Empty config for mocks."""


def _count_w(input_sequences: list[tuple[Any, ...]], config: BaseModel | None = None) -> list[ConstraintOutput]:
    """Energy = fraction of non-W residues."""
    return [ConstraintOutput(score=1 - s.sequence.count("W") / len(s.sequence)) for (s,) in input_sequences]


_count_w._constraint_config_class = _Cfg  # type: ignore[attr-defined]
_count_w._constraint_supported_sequence_types = ["protein"]  # type: ignore[attr-defined]


def _build(generator: object, **config: object) -> tuple[CMAESOptimizer, Segment]:
    seg = Segment(sequence="A" * 10, sequence_type="protein")
    generator.assign(seg)  # type: ignore[attr-defined]
    constraint = Constraint(inputs=[seg], function=_count_w, function_config=_Cfg(), label="count_w")
    opt = CMAESOptimizer(
        target_segment=seg,
        constructs=[Construct([seg])],
        generators=[generator],  # type: ignore[list-item]
        constraints=[constraint],
        config=CMAESOptimizerConfig(**config),  # type: ignore[arg-type]
    )
    return opt, seg


def test_energy_improves() -> None:
    gen = PositionWeightGenerator(PositionWeightGeneratorConfig(sampling_mode="argmax"))
    opt, seg = _build(gen, num_results=2, num_steps=40, population_size=16, seed=0)
    opt.run()
    assert opt.history[0]["time_step"] == 0
    first = opt.history[0]["results"][0]["energy_score"]
    assert opt.history[-1]["results"][0]["energy_score"] < first
    for seq, energy in zip(seg.result_sequences, opt.energy_scores, strict=True):
        assert seq.logits is not None and seq.logits.shape == (10, len(seg.ordered_vocab()))
        assert energy == pytest.approx(1 - seq.sequence.count("W") / 10)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_steps": 0},
        {"num_steps": 1, "population_size": 1},
        {"num_steps": 1, "sigma0": 0.0},
        {"num_steps": 1, "population_size": 4, "mu": 5},
    ],
)
def test_config_validation(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        CMAESOptimizerConfig(**kwargs)


def test_requires_position_weight_generator() -> None:
    with pytest.raises(ValueError, match="position-weight"):
        _build(RandomProteinGenerator(RandomProteinGeneratorConfig()), num_steps=1)
