"""Puffin promoter activity and TSS sharpness constraint.

Dual-mode: the forward scores Puffin predictions; the backward differentiates the activity
component through ``puffin-gradient``. TSS sharpness (a peak fraction) is not differentiable,
so the backward requires ``sharpness_weight=0``, in which case its loss equals the forward score.
"""

import math
from typing import Any, Literal

import numpy as np
from proto_tools import (
    PUFFIN_PADDING,
    TRACK_NAMES,
    PuffinGradientConfig,
    PuffinGradientInput,
    PuffinPredictionConfig,
    PuffinPredictionInput,
    PuffinSignalTerm,
    run_puffin_gradient,
    run_puffin_prediction,
)
from proto_tools.utils import ClippedLinearGoal, MinimizeGoal, compose_terms
from pydantic import field_validator, model_validator

from proto_language.constraint.constraint_registry import InputSlot, constraint
from proto_language.core import ConstraintOutput, GradientConstraintOutput, Sequence
from proto_language.core.sequence import DNA_NUCLEOTIDES
from proto_language.utils import MAX_ENERGY
from proto_language.utils.base import BaseConfig, ConfigField
from proto_language.utils.gradients import fixed_dna_logits


class PuffinPromoterActivityConfig(BaseConfig):
    """Configuration for Puffin promoter activity scoring.

    Attributes:
        left_context (str): Upstream DNA padding supplied to Puffin (default all ``N``). In
            gradient mode the context is always relaxed with the design, so every step needs
            ``soft=1`` or ``hard=1``: schedules that start at ``soft < 1`` with ``hard=0`` (e.g.
            ``germinal_logit_preset``) fail at their first step. ``N`` context further needs
            ``soft=1, hard=0`` (the ``GradientOptimizer`` default); supply A/C/G/T context for
            schedules with ``hard > 0``.
        right_context (str): Downstream DNA padding supplied to Puffin; same gradient-mode caveats.
        track_names (list[str]): Puffin output channels to score.
        score_interval (tuple[int, int] | None): Target-relative interval to score.
        direction (Literal['maximize', 'minimize']): Whether high or low signal is preferred.
        activity_threshold (float): Activity treated as saturating success.
        sharpness_threshold (float): Peak-fraction value treated as saturating success.
        activity_weight (float): Weight for activity loss.
        sharpness_weight (float): Weight for TSS sharpness loss. Sharpness is not
            differentiable, so the backward raises when it is positive: with the default (1.0)
            a ``GradientOptimizer`` run fails at its first step. Set ``sharpness_weight=0`` for
            gradient mode.
        temperature (float): Fallback softmax temperature for direct backward calls.
        puffin_config (PuffinPredictionConfig): Runtime settings for Puffin.
    """

    left_context: str = ConfigField(
        default="N" * PUFFIN_PADDING,
        title="Left Context",
        description="Upstream DNA padding supplied to Puffin.",
    )
    right_context: str = ConfigField(
        default="N" * PUFFIN_PADDING,
        title="Right Context",
        description="Downstream DNA padding supplied to Puffin.",
    )
    track_names: list[str] = ConfigField(
        default=["ENCODE_CAGE+", "ENCODE_RAMPAGE+", "GRO_CAP+", "PRO_CAP+"],
        title="Track Names",
        description="Puffin output channels to average.",
    )
    score_interval: tuple[int, int] | None = ConfigField(
        default=None,
        title="Score Interval",
        description="Optional 0-based half-open interval relative to the target segment.",
    )
    direction: Literal["maximize", "minimize"] = ConfigField(
        default="maximize",
        title="Direction",
        description="Whether high or low Puffin promoter signal is preferred.",
    )
    activity_threshold: float = ConfigField(
        default=2.0,
        gt=0.0,
        title="Activity Threshold",
        description="Mean activity treated as saturating success.",
    )
    sharpness_threshold: float = ConfigField(
        default=0.2,
        gt=0.0,
        title="Sharpness Threshold",
        description="Peak fraction treated as saturating success.",
    )
    activity_weight: float = ConfigField(
        default=1.0,
        ge=0.0,
        title="Activity Weight",
        description="Weight for the activity component.",
    )
    sharpness_weight: float = ConfigField(
        default=1.0,
        ge=0.0,
        title="Sharpness Weight",
        description="Weight for the TSS sharpness component; set 0 for gradient mode (not differentiable).",
    )
    temperature: float = ConfigField(
        default=1.0,
        gt=0.0,
        allow_inf_nan=False,
        title="Gradient Temperature",
        description="Fallback softmax temperature for direct gradient calls; optimizer schedules take precedence.",
    )
    puffin_config: PuffinPredictionConfig = ConfigField(
        default_factory=PuffinPredictionConfig,
        title="Puffin Config",
        description="Runtime settings for Puffin prediction.",
    )

    @field_validator("left_context", "right_context")
    @classmethod
    def _validate_context(cls, sequence: str) -> str:
        normalized = sequence.strip().upper()
        if len(normalized) < PUFFIN_PADDING:
            raise ValueError(f"context must be at least {PUFFIN_PADDING} bp.")
        invalid = sorted(set(normalized) - set("ACGTN"))
        if invalid:
            raise ValueError(f"context contains invalid DNA characters: {invalid}.")
        return normalized

    @field_validator("track_names", mode="before")
    @classmethod
    def _normalize_track_names(cls, names: list[str] | str) -> list[str]:
        if isinstance(names, str):
            names = [names]
        normalized = [name.strip() for name in names if name and name.strip()]
        if not normalized:
            raise ValueError("track_names cannot be empty.")
        invalid = sorted(set(normalized) - set(TRACK_NAMES))
        if invalid:
            raise ValueError(f"unknown Puffin track name(s): {invalid}.")
        return normalized

    @model_validator(mode="after")
    def _validate_weights(self) -> "PuffinPromoterActivityConfig":
        if self.activity_weight == 0.0 and self.sharpness_weight == 0.0:
            raise ValueError("at least one of activity_weight or sharpness_weight must be positive.")
        return self


def _component_goal(threshold: float, direction: str) -> ClippedLinearGoal:
    """Map a raw component to ``[0, 1]``, saturating at ``threshold`` (lower is better)."""
    if direction == "maximize":
        return ClippedLinearGoal(scale=-1.0 / threshold, offset=1.0, floor=0.0, ceiling=1.0)
    return ClippedLinearGoal(scale=1.0 / threshold, floor=0.0, ceiling=1.0)


def _validate_score_interval(config: PuffinPromoterActivityConfig, length: int, idx: int) -> tuple[int, int]:
    """Return the scored interval for a target of ``length`` bp, raising if it does not fit."""
    if config.score_interval is None:
        return 0, length
    start, end = config.score_interval
    if start < 0 or end <= start or end > length:
        raise ValueError(f"score_interval {config.score_interval} is invalid for target {idx}.")
    return start, end


def puffin_promoter_activity_gradient_backward(
    input_sequences: list[tuple[Sequence, ...]],
    *,
    config: PuffinPromoterActivityConfig,
    temperature: float | None = None,
    soft: float = 1.0,
    hard: float = 0.0,
    **kwargs: Any,  # noqa: ARG001
) -> list[GradientConstraintOutput]:
    """Gradient of the Puffin activity score w.r.t. relaxed target logits.

    The per-track mean signals from ``puffin-gradient`` are averaged with ``compose_terms`` and
    the result is passed through the same clipped-linear goal as the forward activity score.
    Fixed contexts are encoded by :func:`fixed_dna_logits`: A/C/G/T as saturated one-hot logits
    and ``N`` as a uniform row, matching Puffin's forward encoding of ``N`` (0.25 per base).

    Args:
        input_sequences (list[tuple[Sequence, ...]]): One single-segment tuple per proposal;
            each segment carries ``L x 4`` DNA logits in ``A,C,G,T`` order.
        config (PuffinPromoterActivityConfig): Validated constraint configuration.
        temperature (float | None): Optimizer-scheduled relaxation temperature; when omitted,
            uses ``config.temperature``.
        soft (float): Optimizer-scheduled soft-sequence mixing coefficient.
        hard (float): Optimizer-scheduled straight-through hard-forward coefficient.
        kwargs (Any): Ignored; absorbs extra keyword arguments from the backward
            calling convention.

    Returns:
        list[GradientConstraintOutput]: One result per proposal with the target's ``(L, 4)``
            gradient and the activity loss in ``[0, 1]`` (lower is better).

    Raises:
        ValueError: If ``sharpness_weight`` is positive, ``soft`` and ``hard`` are both below 1,
            the contexts contain ``N`` (the default) and ``soft < 1`` or ``hard > 0``, logits
            are malformed, or Puffin returns non-finite values.
    """
    if not input_sequences:
        return []
    if config.sharpness_weight > 0.0:
        raise ValueError("Puffin TSS sharpness is not differentiable; set sharpness_weight=0 for gradient mode.")

    # puffin-gradient relaxes its whole input, so the fixed context must survive the relaxation.
    effective_temperature = config.temperature if temperature is None else temperature
    left = fixed_dna_logits(config.left_context[-PUFFIN_PADDING:], soft=soft, hard=hard)
    right = fixed_dna_logits(config.right_context[:PUFFIN_PADDING], soft=soft, hard=hard)
    goal = _component_goal(config.activity_threshold, config.direction)
    n_tracks = len(config.track_names)

    padded: list[list[list[float]]] = []
    intervals: list[tuple[int, int]] = []
    for idx, (seq,) in enumerate(input_sequences):
        logits = np.asarray(seq.logits, dtype=np.float64)
        if seq.ordered_vocab() != list(DNA_NUCLEOTIDES) or logits.shape != (len(seq.sequence), 4):
            raise ValueError(
                f"Puffin requires DNA logits of shape (L, 4) in A,C,G,T order; got {logits.shape} for proposal {idx}."
            )
        intervals.append(_validate_score_interval(config, len(seq.sequence), idx))
        padded.append(np.concatenate([left, logits, right]).tolist())
    if len(set(intervals)) != 1:
        raise ValueError("Puffin gradient requires all proposals to share one score interval.")
    start, end = intervals[0]

    output = run_puffin_gradient(
        PuffinGradientInput(inputs=padded, temperature=effective_temperature),
        PuffinGradientConfig(
            gradient_terms=[
                PuffinSignalTerm(track=name, position_start=start + 1, position_end=end) for name in config.track_names
            ],
            compute_gradient=True,
            device=config.puffin_config.device,
            soft=soft,
            hard=hard,
        ),
    )
    if len(output.results) != len(input_sequences):
        raise ValueError(f"Puffin gradient returned {len(output.results)} results for {len(input_sequences)} inputs.")

    results: list[GradientConstraintOutput] = []
    for idx, ((seq,), result) in enumerate(zip(input_sequences, output.results, strict=True)):
        # Mean signal over tracks, then the forward's clipped-linear activity goal.
        mean = compose_terms(list(result.terms), goals=[MinimizeGoal()] * n_tracks, weights=[1.0 / n_tracks] * n_tracks)
        activity = mean.objective_loss
        if not math.isfinite(activity):
            raise ValueError(f"Puffin returned non-finite activity {activity!r} for proposal {idx}.")
        full_gradient = goal.dloss_dvalue(activity) * np.asarray(mean.gradient, dtype=np.float64)
        loss = goal.loss(activity)
        results.append(
            GradientConstraintOutput(
                gradient=(full_gradient[PUFFIN_PADDING : PUFFIN_PADDING + len(seq.sequence)],),
                loss=loss,
                metrics={
                    "puffin_activity": activity,
                    "puffin_score": loss,
                    "puffin_direction": config.direction,
                    "puffin_tracks": list(config.track_names),
                    "puffin_score_interval": [start, end],
                },
            )
        )
    return results


@constraint(
    key="puffin-promoter-activity",
    label="Puffin Promoter Activity",
    config=PuffinPromoterActivityConfig,
    description="Score promoter activity and TSS sharpness from Puffin predictions.",
    uses_gpu=True,
    tools_called=["puffin-prediction", "puffin-gradient"],
    category="sequence_annotation",
    supported_sequence_types=["dna"],
    input_labels=[InputSlot(label="Sequence", requires_logits=True)],
    backward=puffin_promoter_activity_gradient_backward,
)
def puffin_promoter_activity_constraint(
    input_sequences: list[tuple[Sequence, ...]],
    config: PuffinPromoterActivityConfig,
) -> list[ConstraintOutput]:
    """Score Puffin promoter signal for target DNA segments."""
    if not input_sequences:
        return []

    target_sequences = [sequence.sequence for (sequence,) in input_sequences]
    for idx, target_sequence in enumerate(target_sequences):
        _validate_score_interval(config, len(target_sequence), idx)

    left = config.left_context[-PUFFIN_PADDING:]
    right = config.right_context[:PUFFIN_PADDING]
    full_sequences = [left + target + right for target in target_sequences]
    track_indices = [TRACK_NAMES.index(name) for name in config.track_names]

    output = run_puffin_prediction(
        PuffinPredictionInput(sequences=full_sequences),
        config.puffin_config,
    )

    results: list[ConstraintOutput] = []
    for target_sequence, prediction in zip(target_sequences, output.results, strict=True):
        matrix = np.asarray(prediction.predictions, dtype=float)
        if matrix.ndim != 2 or matrix.shape[1] != len(TRACK_NAMES):
            raise ValueError(f"Unexpected Puffin prediction shape: {matrix.shape}.")
        if matrix.shape[0] != len(target_sequence):
            raise ValueError(
                f"Puffin output length {matrix.shape[0]} does not match target length {len(target_sequence)}."
            )

        start, end = config.score_interval or (0, len(target_sequence))
        values = matrix[start:end, :][:, track_indices]
        if values.size == 0:
            raise ValueError("Puffin score interval produced no values.")

        activity = float(np.mean(values))
        position_signal = np.mean(values, axis=1)
        peak = float(np.max(position_signal))
        peak_position = int(np.argmax(position_signal))
        total_signal = float(np.sum(np.maximum(position_signal, 0.0)))
        sharpness = 0.0 if total_signal <= 0.0 else float(np.max(position_signal) / total_signal)

        activity_score = _component_goal(config.activity_threshold, config.direction).loss(activity)
        sharpness_score = _component_goal(config.sharpness_threshold, config.direction).loss(sharpness)
        total_weight = config.activity_weight + config.sharpness_weight
        score = min(
            MAX_ENERGY,
            (config.activity_weight * activity_score + config.sharpness_weight * sharpness_score) / total_weight,
        )

        results.append(
            ConstraintOutput(
                score=score,
                metadata={
                    "puffin_activity": activity,
                    "puffin_peak": peak,
                    "puffin_peak_position": peak_position,
                    "puffin_tss_sharpness": sharpness,
                    "puffin_activity_score": activity_score,
                    "puffin_sharpness_score": sharpness_score,
                    "puffin_score": score,
                    "puffin_direction": config.direction,
                    "puffin_tracks": list(config.track_names),
                    "puffin_score_interval": [start, end],
                },
            )
        )

    return results
