"""Tests for the CMAESOptimizer."""

import logging
import math
import time
from typing import Any

import numpy as np
import pytest
from pydantic import BaseModel

from proto_language.core import Constraint, ConstraintOutput, Construct, Program, Segment, Sequence
from proto_language.generator import (
    PositionWeightGenerator,
    PositionWeightGeneratorConfig,
    RandomProteinGenerator,
    RandomProteinGeneratorConfig,
)
from proto_language.optimizer import CMAESOptimizer, CMAESOptimizerConfig
from proto_language.optimizer.cma_es_optimizer import _recombination


class _Cfg(BaseModel):
    """Empty config for mocks."""


def _count_w(input_sequences: list[tuple[Any, ...]], config: BaseModel | None = None) -> list[ConstraintOutput]:
    """Energy = fraction of non-W residues."""
    return [ConstraintOutput(score=1 - s.sequence.count("W") / len(s.sequence)) for (s,) in input_sequences]


_count_w._constraint_config_class = _Cfg  # type: ignore[attr-defined]
_count_w._constraint_supported_sequence_types = ["protein"]  # type: ignore[attr-defined]


def _w_filter(input_sequences: list[tuple[Any, ...]], config: BaseModel | None = None) -> list[ConstraintOutput]:
    """Reject (score 1) when the tail has no W or the target has more than 3 W."""
    return [
        ConstraintOutput(score=float("W" not in t.sequence or s.sequence.count("W") > 3)) for s, t in input_sequences
    ]


_w_filter._constraint_config_class = _Cfg  # type: ignore[attr-defined]
_w_filter._constraint_supported_sequence_types = ["protein"]  # type: ignore[attr-defined]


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


def test_filters_and_non_target_segment_per_trajectory(caplog: pytest.LogCaptureFixture) -> None:
    """Each trajectory scores with its own tail; one whose samples all fail the filter keeps its distribution.

    Trajectory 0 (tail ``WW``) is capped at 3 W by the filter, so filtered samples must never become
    its result; every sample of trajectory 1 (tail ``AA``) is filtered, so its update is skipped.
    """
    seg = Segment(sequence="WW" + "A" * 8, sequence_type="protein")
    tail = Segment(sequence="WW", sequence_type="protein")
    gen = PositionWeightGenerator(PositionWeightGeneratorConfig(sampling_mode="argmax"))
    gen.assign(seg)
    constraints = [
        Constraint(inputs=[seg], function=_count_w, function_config=_Cfg(), label="count_w"),
        Constraint(inputs=[seg, tail], function=_w_filter, function_config=_Cfg(), label="w_filter", threshold=0.5),
    ]
    lam, num_steps = 8, 20
    opt = CMAESOptimizer(
        target_segment=seg,
        constructs=[Construct([seg, tail])],
        generators=[gen],
        constraints=constraints,
        config=CMAESOptimizerConfig(num_results=2, num_steps=num_steps, population_size=lam, seed=0),
    )
    tail.result_sequences = [Sequence("WW", "protein"), Sequence("AA", "protein")]
    initial_mean = opt._initial_mean(seg.result_sequences[1], 10 * len(seg.ordered_vocab()))
    with caplog.at_level(logging.WARNING, logger="proto_language.optimizer.cma_es_optimizer"):
        opt.run()

    # Non-target proposals are copied per trajectory, not cycled round-robin across results.
    assert [s.sequence for s in tail.proposal_sequences] == ["WW"] * lam + ["AA"] * lam
    # Trajectory 1: every generation is skipped, so its step size and mean never move.
    assert sum("trajectory 1 had no passing samples" in m for m in caplog.messages) == num_steps
    assert not any("trajectory 0" in m for m in caplog.messages)
    assert all(snapshot["optimizer"]["sigma"][1] == 1.0 for snapshot in opt.history)
    np.testing.assert_array_equal(np.ravel(seg.result_sequences[1].logits), initial_mean)
    assert opt.energy_scores[1] == float("inf")
    # Trajectory 0: the filter rejects some samples, yet no rejected sample ever becomes its result.
    assert any(snapshot["optimizer"]["accepted_proposal_count"] < lam for snapshot in opt.history)
    for snapshot in opt.history:
        result = snapshot["results"][0]
        assert result["constructs"][0]["segments"][0]["sequence"].count("W") <= 3
        assert math.isfinite(result["energy_score"])
    assert opt.energy_scores[0] == pytest.approx(0.7)


@pytest.mark.parametrize(
    ("config", "deadline", "reason", "last_step"),
    [({}, -1.0, "deadline", 1), ({"sigma0": 1e-9, "plateau_patience": 1}, None, "plateau", 2)],
)
def test_stops_early(config: dict[str, Any], deadline: float | None, reason: str, last_step: int) -> None:
    """A passed deadline stops after the first generation; a flat energy stops once patience runs out."""
    gen = PositionWeightGenerator(PositionWeightGeneratorConfig(sampling_mode="argmax"))
    opt, _ = _build(gen, num_results=1, num_steps=10, population_size=4, **config)
    program = Program(optimizers=[opt], num_results=1, seed=0)
    if deadline is None:
        program.run()
    else:
        with pytest.raises(TimeoutError):
            program.run(deadline=time.time() + deadline)

    assert (opt.history[-1]["time_step"], opt.history[-1]["optimizer"]["stop_reason"]) == (last_step, reason)


def test_recombination_uses_only_passing_samples() -> None:
    """With mu passing samples the standard weights are kept as-is; with fewer, only passing samples are used."""
    weights = np.array([0.5, 0.3, 0.2])
    inf = float("inf")

    selected, w = _recombination(np.array([3.0, 1.0, inf, 2.0, 0.5, inf]), weights)
    assert selected.tolist() == [4, 1, 3] and w is weights

    selected, w = _recombination(np.array([inf, 1.0, inf, inf, 0.5, inf]), weights)
    assert selected.tolist() == [4, 1]
    np.testing.assert_allclose(w, [0.625, 0.375])

    selected, w = _recombination(np.full(4, inf), weights)
    assert len(selected) == 0 and len(w) == 0
