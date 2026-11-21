"""Tests for the CMAESOptimizer."""

from typing import Any

import pytest
from pydantic import BaseModel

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


def _build(generator: object, sequence: str = "A" * 10, **config: object) -> tuple[CMAESOptimizer, Segment]:
    seg = Segment(sequence=sequence, sequence_type="protein")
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
    opt, seg = _build(gen, "W" * 5 + "A" * 5, num_results=2, num_steps=40, population_size=16, seed=0)
    pool_sizes: list[int] = []
    score_energy = opt.score_energy

    def _record() -> None:
        pool_sizes.append(len(seg.proposal_sequences))
        score_energy()

    opt.score_energy = _record  # type: ignore[method-assign]
    opt.run()
    # Each distinct decoded sequence is scored once per trajectory, at step 0 and every generation.
    assert pool_sizes[0] == 2
    assert all(size <= 2 * 16 for size in pool_sizes[1:])
    assert opt.history[0]["time_step"] == 0
    first = opt.history[0]["results"][0]["energy_score"]
    assert first == pytest.approx(0.5)
    assert opt.history[-1]["results"][0]["energy_score"] < first
    for seq, energy in zip(seg.result_sequences, opt.energy_scores, strict=True):
        assert seq.logits is not None and seq.logits.shape == (10, len(seg.ordered_vocab()))
        assert energy == pytest.approx(1 - seq.sequence.count("W") / 10)
        # Result logits are the learned mean (PWM): its argmax favours W, not the sampled draw.
        assert (seq.logits.argmax(axis=1) == seg.ordered_vocab().index("W")).sum() > 0


def test_requires_position_weight_generator() -> None:
    with pytest.raises(ValueError, match="position-weight"):
        _build(RandomProteinGenerator(RandomProteinGeneratorConfig()), num_steps=1)


def test_step0_keeps_best_sample_per_trajectory() -> None:
    gen = PositionWeightGenerator(PositionWeightGeneratorConfig(sampling_mode="categorical"))
    opt, _ = _build(gen, num_results=2, num_steps=1, population_size=8, seed=0)
    step0: list[list[float]] = []
    score_energy = opt.score_energy

    def _record() -> None:
        score_energy()
        if not step0:
            step0.extend([list(opt.energy_scores[:8]), list(opt.energy_scores[8:])])

    opt.score_energy = _record  # type: ignore[method-assign]
    opt.run()
    assert [r["energy_score"] for r in opt.history[0]["results"]] == [min(e) for e in step0]


def test_duplicate_samples_scored_once() -> None:
    """With a tiny step size every argmax decode equals the start, so each generation scores one per trajectory."""
    gen = PositionWeightGenerator(PositionWeightGeneratorConfig(sampling_mode="argmax"))
    opt, seg = _build(gen, num_results=2, num_steps=3, population_size=8, sigma0=1e-6, seed=0)
    pool_sizes: list[int] = []
    score_energy = opt.score_energy

    def _record() -> None:
        pool_sizes.append(len(seg.proposal_sequences))
        score_energy()

    opt.score_energy = _record  # type: ignore[method-assign]
    opt.run()
    assert pool_sizes == [2, 2, 2, 2]
