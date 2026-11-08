"""Enformer track-activity constraint with a differentiable backward."""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
from proto_tools.tools.sequence_scoring.enformer import (
    ENFORMER_CONTEXT,
    ENFORMER_OUTPUT,
    ENFORMER_OUTPUT_FLANK,
    ENFORMER_OUTPUT_RESOLUTION,
    EnformerActivityTerm,
    EnformerConfig,
    EnformerGradientCandidate,
    EnformerGradientConfig,
    EnformerGradientInput,
    EnformerInput,
    SequenceTargetRange,
    SequenceWindow,
    run_enformer,
    run_enformer_gradient,
)
from proto_tools.utils import ClippedLinearGoal, MinimizeGoal, NucleotideSequenceLogits, compose_terms
from pydantic import field_validator, model_validator

from proto_language.constraint.constraint_registry import constraint
from proto_language.constraint.sequence_annotation.borzoi_track_activity_constraint import (
    BorzoiTrackInterval,
    _activity_signal_for_intervals,
)
from proto_language.constraint.sequence_annotation.chromatin_accessibility_morse_utils import (
    prepare_context_padded_candidate,
)
from proto_language.core import ConstraintOutput, GradientConstraintOutput, InputSlot, Sequence
from proto_language.utils.base import BaseConfig, ConfigField

_Organism = Literal["human", "mouse"]
_Direction = Literal["maximize", "minimize"]
_NUM_TRACKS = {"human": 5313, "mouse": 1643}


class EnformerTrackActivityConfig(BaseConfig):
    """Configuration for Enformer track-activity scoring.

    Attributes:
        organism (_Organism): Enformer species head to use.
        enformer_output_tracks (list[int]): Output track IDs to average before scoring.
        score_intervals (list[BorzoiTrackInterval] | None): Target-relative intervals to score.
        direction (_Direction): Whether high or low activity is preferred.
        activity_threshold (float): Activity treated as saturating success.
        device (str): Device for Enformer inference.
        batch_size (int): Candidate sequences per batch.
        trim_prefix_bp (int): Leading target bases to ignore.
    """

    organism: _Organism = ConfigField(
        default="human", title="Organism", description="Enformer species head to use: human or mouse."
    )
    enformer_output_tracks: list[int] = ConfigField(
        default=[0], title="Enformer Output Tracks", description="Enformer output track IDs to average before scoring."
    )
    score_intervals: list[BorzoiTrackInterval] | None = ConfigField(
        default=None,
        title="Score Intervals",
        description="Optional target-relative intervals to score. If omitted, scores the full target.",
    )
    direction: _Direction = ConfigField(
        default="maximize", title="Direction", description="Whether high activity or low activity is preferred."
    )
    activity_threshold: float = ConfigField(
        default=200.0,
        title="Activity Threshold",
        description="Activity value treated as saturating success for the objective.",
        gt=0.0,
    )
    device: str = ConfigField(default="cuda", title="Device", description="CUDA device for Enformer inference.")
    batch_size: int = ConfigField(
        default=1, title="Batch Size", description="Candidate sequences per Enformer forward batch.", ge=1
    )
    trim_prefix_bp: int = ConfigField(
        default=0, title="Trim Prefix (bp)", description="Leading target bases to ignore before scoring.", ge=0
    )

    @field_validator("organism", mode="before")
    @classmethod
    def normalize_organism(cls, organism: object) -> object:
        """Normalize the requested organism before literal validation."""
        return organism.strip().lower() if isinstance(organism, str) else organism

    @model_validator(mode="after")
    def validate_tracks(self) -> EnformerTrackActivityConfig:
        """Require a non-empty set of tracks valid for the organism head."""
        if not self.enformer_output_tracks:
            raise ValueError("enformer_output_tracks must be provided.")
        bad = [t for t in self.enformer_output_tracks if not 0 <= t < _NUM_TRACKS[self.organism]]
        if bad:
            raise ValueError(
                f"Enformer {self.organism} tracks must be in [0, {_NUM_TRACKS[self.organism]}); got {bad}."
            )
        return self


def _objective_goal(config: EnformerTrackActivityConfig) -> ClippedLinearGoal:
    """Map raw activity to the forward's clipped 0-1 energy (lower is better)."""
    if config.direction == "maximize":
        return ClippedLinearGoal(scale=-1.0 / config.activity_threshold, offset=1.0, floor=0.0, ceiling=1.0)
    return ClippedLinearGoal(scale=1.0 / config.activity_threshold, floor=0.0, ceiling=1.0)


def _prepare(candidate: tuple[Sequence, ...], config: EnformerTrackActivityConfig) -> tuple[str, int, int]:
    return prepare_context_padded_candidate(
        candidate,
        trim_prefix_bp=config.trim_prefix_bp,
        output_flank=ENFORMER_OUTPUT_FLANK,
        context_length=ENFORMER_CONTEXT,
        model_name="Enformer",
    )


def _activity_terms(
    target_length: int, config: EnformerTrackActivityConfig
) -> list[tuple[EnformerActivityTerm, float]]:
    """Return (term, weight) pairs whose weighted sum equals the forward's mean activity."""
    intervals = config.score_intervals or [BorzoiTrackInterval(start_bp=0, end_bp=target_length)]
    bin_counts: dict[tuple[int, int], int] = {}
    for interval in intervals:
        if interval.end_bp > target_length:
            raise ValueError(f"Enformer score interval {interval.start_bp}:{interval.end_bp} exceeds target length.")
        # The output window starts at the target, matching slice_signal's bin overlap rule.
        start = interval.start_bp // ENFORMER_OUTPUT_RESOLUTION
        end = min(ENFORMER_OUTPUT, math.ceil(interval.end_bp / ENFORMER_OUTPUT_RESOLUTION))
        if end > start:
            bin_counts[(start + 1, end)] = bin_counts.get((start + 1, end), 0) + (end - start)
    if not bin_counts:
        raise ValueError("Enformer track activity found no output bins for the configured score intervals.")
    total = sum(bin_counts.values()) * len(config.enformer_output_tracks)
    return [
        (EnformerActivityTerm(track=track, bin_start=bin_start, bin_end=bin_end), count / total)
        for track in config.enformer_output_tracks
        for (bin_start, bin_end), count in bin_counts.items()
    ]


def enformer_track_activity_gradient_backward(
    input_sequences: list[tuple[Sequence, ...]],
    *,
    config: EnformerTrackActivityConfig,
    temperature: float | None = 1.0,
    soft: float = 1.0,
    hard: float = 0.0,
    **kwargs: Any,  # noqa: ARG001
) -> list[GradientConstraintOutput]:
    """Gradient of the forward track-activity score w.r.t. relaxed target logits.

    Args:
        input_sequences (list[tuple[Sequence, ...]]): Left flank, target, right flank per
            proposal; the target carries ``(L, 4)`` logits in A,C,G,T order.
        config (EnformerTrackActivityConfig): Validated constraint configuration.
        temperature (float | None): Optimizer-scheduled relaxation temperature.
        soft (float): Optimizer-scheduled soft-sequence mixing coefficient.
        hard (float): Optimizer-scheduled straight-through hard-forward coefficient.
        kwargs (Any): Ignored; absorbs extra keyword arguments from the backward convention.

    Returns:
        list[GradientConstraintOutput]: One result per proposal; ``loss`` equals the forward
            score and only the target segment receives a non-zero gradient.
    """
    outputs: list[GradientConstraintOutput] = []
    goal = _objective_goal(config)
    for candidate in input_sequences:
        target = candidate[1]
        assert target.logits is not None  # noqa: S101 -- the requires_logits input slot guarantees it
        logits = np.asarray(target.logits, dtype=float)
        full_sequence, target_start, target_end = _prepare(candidate, config)
        context_start = target_start - ENFORMER_OUTPUT_FLANK
        weighted_terms = _activity_terms(target_end - target_start, config)
        result = run_enformer_gradient(
            EnformerGradientInput(
                inputs=[
                    EnformerGradientCandidate(
                        sequence=full_sequence[context_start : context_start + ENFORMER_CONTEXT],
                        positions=[ENFORMER_OUTPUT_FLANK + 1 + i for i in range(target_end - target_start)],
                        logits=NucleotideSequenceLogits(logits[config.trim_prefix_bp :].tolist()),
                    )
                ],
                temperature=temperature,
            ),
            EnformerGradientConfig(
                gradient_terms=[term for term, _ in weighted_terms],
                species=config.organism,
                device=config.device,
                soft=soft,
                hard=hard,
            ),
        ).results[0]
        # Weighted MinimizeGoal terms compose to the mean activity and its gradient.
        mean = compose_terms(
            result.terms, goals=[MinimizeGoal()] * len(weighted_terms), weights=[w for _, w in weighted_terms]
        )
        activity = mean.objective_loss
        gradient = np.zeros_like(logits)
        gradient[config.trim_prefix_bp :] = goal.dloss_dvalue(activity) * np.asarray(mean.gradient)
        outputs.append(
            GradientConstraintOutput(
                gradient=(np.zeros((len(candidate[0]), 4)), gradient, np.zeros((len(candidate[2]), 4))),
                loss=goal.loss(activity),
                metrics={"enformer_track_activity": activity},
            )
        )
    return outputs


@constraint(
    key="enformer-track-activity",
    label="Enformer Track Activity",
    config=EnformerTrackActivityConfig,
    description="Score DNA target activity on selected Enformer output tracks.",
    uses_gpu=True,
    tools_called=["enformer-prediction", "enformer-gradient"],
    category="sequence_annotation",
    supported_sequence_types=["dna"],
    input_labels=["Left Flank", InputSlot(label="Target", requires_logits=True), "Right Flank"],
    backward=enformer_track_activity_gradient_backward,
)
def enformer_track_activity_constraint(
    input_sequences: list[tuple[Sequence, ...]],
    config: EnformerTrackActivityConfig,
) -> list[ConstraintOutput]:
    """Score target proposals for selected Enformer output tracks.

    Args:
        input_sequences (list[tuple[Sequence, ...]]): Left flank, target, right flank per proposal.
        config (EnformerTrackActivityConfig): Validated constraint configuration.

    Returns:
        list[ConstraintOutput]: One result per proposal; ``score`` is in ``[0, 1]``, lower is better.
    """
    if not input_sequences:
        return []
    prepared = [_prepare(candidate, config) for candidate in input_sequences]
    result = run_enformer(
        EnformerInput(
            sequences=[
                SequenceWindow(sequence=seq, target_range=SequenceTargetRange(start=start, end=end))
                for seq, start, end in prepared
            ]
        ),
        EnformerConfig(
            output_tracks=config.enformer_output_tracks,
            species=config.organism,
            batch_size=config.batch_size,
            device=config.device,
        ),
    )
    goal = _objective_goal(config)
    outputs: list[ConstraintOutput] = []
    for (_, target_start, target_end), prediction in zip(prepared, result.results, strict=True):
        signal = np.asarray(prediction.prediction, dtype=np.float32).mean(axis=1)
        activity = float(
            np.mean(
                _activity_signal_for_intervals(
                    signal,
                    target_start=target_start,
                    target_end=target_end,
                    output_start=prediction.output_start,
                    output_resolution=float(prediction.output_resolution),
                    intervals=config.score_intervals,
                )
            )
        )
        score = goal.loss(activity)
        outputs.append(
            ConstraintOutput(
                score=score,
                metadata={
                    "enformer_track_activity": activity,
                    "enformer_track_activity_score": score,
                    "enformer_track_activity_direction": config.direction,
                    "enformer_output_tracks": config.enformer_output_tracks,
                },
            )
        )
    return outputs
