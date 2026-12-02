"""Borzoi track-activity constraint."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from proto_tools.tools.sequence_scoring.borzoi import (
    BORZOI_CONTEXT,
    BORZOI_OUTPUT,
    BORZOI_OUTPUT_FLANK,
    BORZOI_OUTPUT_RESOLUTION,
    BorzoiActivityTerm,
    BorzoiEnsembleConfig,
    BorzoiGradientCandidate,
    BorzoiGradientConfig,
    BorzoiGradientInput,
    BorzoiInput,
    run_borzoi_ensemble,
    run_borzoi_gradient,
)
from proto_tools.tools.sequence_scoring.shared_data_models import SequenceTargetRange, SequenceWindow
from proto_tools.utils import MinimizeGoal, NucleotideSequenceLogits, compose_terms
from pydantic import field_validator, model_validator

from proto_language.constraint.constraint_registry import InputSlot, constraint
from proto_language.constraint.sequence_annotation.chromatin_accessibility_morse_utils import (
    ActivityDirection,
    ReduceMethod,
    TrackInterval,
    activity_goal,
    activity_signal_for_intervals,
    activity_terms,
    prepare_context_padded_candidate,
    reduce_2d_by_method,
)
from proto_language.core import ConstraintOutput, Sequence
from proto_language.core.constraint import GradientConstraintOutput
from proto_language.utils.base import BaseConfig, ConfigField

_Organism = Literal["human", "mouse"]
_REPLICATES: tuple[Literal["0", "1", "2", "3"], ...] = ("0", "1", "2", "3")  # borzoi-ensemble's replicates


BorzoiTrackInterval = TrackInterval
"""Backward-compatible alias for :class:`TrackInterval`."""


class BorzoiTrackActivityConfig(BaseConfig):
    """Configuration for Borzoi track-activity scoring.

    Attributes:
        organism (_Organism): Borzoi species head to use.
        borzoi_output_tracks (list[int]): Output track IDs to score.
        score_intervals (list[TrackInterval] | None): Target-relative intervals to score.
        direction (ActivityDirection): Whether high or low activity is preferred.
        activity_threshold (float): Activity treated as saturating success.
        borzoi_ensemble_reduce_method (ReduceMethod): How to combine replicate signals; the
            gradient averages replicates, so it requires ``"mean"``.
        device (str): Device for Borzoi inference.
        batch_size (int): Candidate sequences per batch.
        trim_prefix_bp (int): Leading target bases to ignore.
    """

    organism: _Organism = ConfigField(
        default="human",
        title="Organism",
        description="Borzoi species head to use: human or mouse.",
    )
    borzoi_output_tracks: list[int] = ConfigField(
        default=[0],
        title="Borzoi Output Tracks",
        description="Borzoi output track IDs to average before scoring.",
    )
    score_intervals: list[TrackInterval] | None = ConfigField(
        default=None,
        title="Score Intervals",
        description="Optional target-relative intervals to score. If omitted, scores the full target segment.",
    )
    direction: ActivityDirection = ConfigField(
        default="maximize",
        title="Direction",
        description="Whether high activity or low activity is preferred.",
    )
    activity_threshold: float = ConfigField(
        default=200.0,
        title="Activity Threshold",
        description="Activity value treated as saturating success for the objective.",
        gt=0.0,
    )
    borzoi_ensemble_reduce_method: ReduceMethod = ConfigField(
        default="mean",
        title="Borzoi Ensemble Reduce",
        description="How to combine Borzoi replicate signals; gradient mode requires 'mean'.",
    )
    device: str = ConfigField(
        default="cuda",
        title="Device",
        description="CUDA device for Borzoi inference.",
    )
    batch_size: int = ConfigField(
        default=1,
        title="Batch Size",
        description="Candidate sequences per Borzoi model batch.",
        ge=1,
    )
    trim_prefix_bp: int = ConfigField(
        default=0,
        title="Trim Prefix (bp)",
        description="Leading target bases to ignore before Borzoi scoring.",
        ge=0,
    )

    @field_validator("organism", mode="before")
    @classmethod
    def normalize_organism(cls, organism: object) -> object:
        """Normalize the requested organism before literal validation."""
        if isinstance(organism, str):
            return organism.strip().lower()
        return organism

    @model_validator(mode="after")
    def validate_borzoi_settings(self) -> BorzoiTrackActivityConfig:
        """Validate Borzoi activity settings."""
        if not self.borzoi_output_tracks:
            raise ValueError("borzoi_output_tracks must be provided.")
        return self


def _activity_terms(
    config: BorzoiTrackActivityConfig, target_length: int
) -> tuple[list[BorzoiActivityTerm], list[float]]:
    """Return per-track, per-interval terms whose weighted sum is the forward mean activity."""
    keys, weights = activity_terms(
        tracks=config.borzoi_output_tracks,
        intervals=config.score_intervals,
        target_length=target_length,
        output_bins=BORZOI_OUTPUT,
        output_resolution=BORZOI_OUTPUT_RESOLUTION,
        model_name="Borzoi",
    )
    return [BorzoiActivityTerm(track=t, bin_start=b0, bin_end=b1) for t, b0, b1 in keys], weights


def borzoi_track_activity_gradient_backward(
    input_sequences: list[tuple[Sequence, ...]],
    *,
    config: BorzoiTrackActivityConfig,
    temperature: float | None = None,
    soft: float = 1.0,
    hard: float = 0.0,
    **kwargs: Any,  # noqa: ARG001
) -> list[GradientConstraintOutput]:
    """Gradient of the Borzoi track-activity energy w.r.t. relaxed target logits.

    The forward scores the mean of the four ``borzoi-ensemble`` replicates, so each replicate is
    differentiated through ``borzoi-gradient`` and the activities and gradients are averaged.

    Args:
        input_sequences (list[tuple[Sequence, ...]]): Left flank, target, right flank per proposal;
            the target carries ``L x 4`` logits.
        config (BorzoiTrackActivityConfig): Validated constraint configuration.
        temperature (float | None): Optimizer-scheduled softmax temperature; defaults to 1.0.
        soft (float): Optimizer-scheduled soft-sequence mixing coefficient.
        hard (float): Optimizer-scheduled straight-through hard-forward coefficient.
        kwargs (Any): Ignored; absorbs extra backward keyword arguments.

    Returns:
        list[GradientConstraintOutput]: One per proposal; ``loss`` matches the forward score and
            flanks receive zero gradients.

    Raises:
        ValueError: If ``borzoi_ensemble_reduce_method`` is not ``"mean"``.
    """
    if not input_sequences:
        return []
    if config.borzoi_ensemble_reduce_method != "mean":
        raise ValueError("Borzoi gradient mode averages the replicates; set borzoi_ensemble_reduce_method='mean'.")
    goal = activity_goal(config.direction, config.activity_threshold)
    candidates: list[BorzoiGradientCandidate] = []
    groups: dict[int, list[int]] = {}
    for idx, candidate in enumerate(input_sequences):
        target = candidate[1]
        assert target.logits is not None  # noqa: S101 -- the requires_logits input slot guarantees it
        logits = np.asarray(target.logits, dtype=float)[config.trim_prefix_bp :]
        full_sequence, target_start, target_end = prepare_context_padded_candidate(
            candidate,
            trim_prefix_bp=config.trim_prefix_bp,
            output_flank=BORZOI_OUTPUT_FLANK,
            context_length=BORZOI_CONTEXT,
            model_name="Borzoi",
        )
        context_start = target_start - BORZOI_OUTPUT_FLANK
        candidates.append(
            BorzoiGradientCandidate(
                sequence=full_sequence[context_start : context_start + BORZOI_CONTEXT],
                positions=list(range(BORZOI_OUTPUT_FLANK + 1, BORZOI_OUTPUT_FLANK + 1 + len(logits))),
                logits=NucleotideSequenceLogits(logits.tolist()),
            )
        )
        groups.setdefault(target_end - target_start, []).append(idx)
    outputs: dict[int, GradientConstraintOutput] = {}
    for target_length, indices in groups.items():
        terms, weights = _activity_terms(config, target_length)
        gradient_input = BorzoiGradientInput(
            inputs=[candidates[idx] for idx in indices],
            temperature=1.0 if temperature is None else temperature,
        )
        # The forward averages the four replicates of borzoi-ensemble, so differentiate each one.
        per_replicate = [
            run_borzoi_gradient(
                gradient_input,
                BorzoiGradientConfig(
                    gradient_terms=terms,
                    species=config.organism,
                    replicate=replicate,
                    soft=soft,
                    hard=hard,
                    device=config.device,
                ),
            ).results
            for replicate in _REPLICATES
        ]
        for position, idx in enumerate(indices):
            candidate = input_sequences[idx]
            means = [
                compose_terms(list(results[position].terms), goals=[MinimizeGoal()] * len(terms), weights=weights)
                for results in per_replicate
            ]
            activity = float(np.mean([mean.objective_loss for mean in means]))
            replicate_gradient = np.mean([np.asarray(mean.gradient) for mean in means], axis=0)
            target_gradient = np.zeros((len(candidate[1].sequence), 4))
            target_gradient[config.trim_prefix_bp :] = goal.dloss_dvalue(activity) * replicate_gradient
            loss = goal.loss(activity)
            outputs[idx] = GradientConstraintOutput(
                gradient=(
                    np.zeros((len(candidate[0].sequence), 4)),
                    target_gradient,
                    np.zeros((len(candidate[2].sequence), 4)),
                ),
                loss=loss,
                metrics={"borzoi_track_activity": activity, "borzoi_track_activity_score": loss},
            )
    return [outputs[idx] for idx in range(len(input_sequences))]


@constraint(
    key="borzoi-track-activity",
    label="Borzoi Track Activity",
    config=BorzoiTrackActivityConfig,
    description="Score DNA target activity on selected Borzoi output tracks.",
    uses_gpu=True,
    tools_called=["borzoi-ensemble", "borzoi-gradient"],
    category="sequence_annotation",
    supported_sequence_types=["dna"],
    input_labels=["Left Flank", InputSlot(label="Target", requires_logits=True), "Right Flank"],
    backward=borzoi_track_activity_gradient_backward,
)
def borzoi_track_activity_constraint(
    input_sequences: list[tuple[Sequence, ...]],
    config: BorzoiTrackActivityConfig,
) -> list[ConstraintOutput]:
    """Score target proposals for selected Borzoi output tracks."""
    if not input_sequences:
        return []

    prepared_candidates = [
        prepare_context_padded_candidate(
            candidate,
            trim_prefix_bp=config.trim_prefix_bp,
            output_flank=BORZOI_OUTPUT_FLANK,
            context_length=BORZOI_CONTEXT,
            model_name="Borzoi",
        )
        for candidate in input_sequences
    ]

    result = run_borzoi_ensemble(
        BorzoiInput(
            sequences=[
                SequenceWindow(
                    sequence=full_sequence,
                    target_range=SequenceTargetRange(start=target_start, end=target_end),
                )
                for full_sequence, target_start, target_end in prepared_candidates
            ],
        ),
        BorzoiEnsembleConfig(
            output_tracks=config.borzoi_output_tracks,
            species=config.organism,
            avg_output_tracks=True,
            batch_size=config.batch_size,
            device=config.device,
        ),
    )

    goal = activity_goal(config.direction, config.activity_threshold)
    outputs: list[ConstraintOutput] = []
    for (_, target_start, target_end), prediction_result in zip(prepared_candidates, result.results, strict=True):
        preds = np.asarray(prediction_result.predictions, dtype=np.float32)
        if preds.ndim != 3:
            raise ValueError(f"Unexpected Borzoi ensemble prediction shape: {preds.shape}")
        replicate_signals = preds.mean(axis=1)
        signal = reduce_2d_by_method(replicate_signals, axis=0, method=config.borzoi_ensemble_reduce_method)
        activity_signal = activity_signal_for_intervals(
            signal,
            target_start=target_start,
            target_end=target_end,
            output_start=prediction_result.output_start,
            output_resolution=float(prediction_result.output_resolution),
            intervals=config.score_intervals,
            model_name="Borzoi",
        )
        activity = float(np.mean(activity_signal))
        score = goal.loss(activity)
        outputs.append(
            ConstraintOutput(
                score=score,
                metadata={
                    "borzoi_track_activity": activity,
                    "borzoi_track_activity_score": score,
                    "borzoi_track_activity_direction": config.direction,
                    "borzoi_track_activity_threshold": config.activity_threshold,
                    "borzoi_output_tracks": config.borzoi_output_tracks,
                    "borzoi_ensemble_reduce_method": config.borzoi_ensemble_reduce_method,
                    "borzoi_target_bp": target_end - target_start,
                    "borzoi_output_start": prediction_result.output_start,
                    "borzoi_output_resolution": prediction_result.output_resolution,
                },
            )
        )

    return outputs
