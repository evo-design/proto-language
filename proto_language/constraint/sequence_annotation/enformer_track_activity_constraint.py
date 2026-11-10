"""Enformer track-activity constraint with a differentiable backward.

Takes left-flank, target and right-flank DNA ``Segment`` inputs and scores the
target's mean activity on selected Enformer output tracks as a ``[0, 1]`` energy
(lower is better for ``direction``); the backward mode returns gradients for the target.

Examples:
    >>> from proto_language.core import Constraint, Segment
    >>> left, target, right = (Segment(sequence="ACGT" * 25, sequence_type="dna") for _ in range(3))
    >>> c = Constraint(
    ...     inputs=[left, target, right],
    ...     function=enformer_track_activity_constraint,
    ...     function_config={"organism": "human", "enformer_output_tracks": [0], "direction": "maximize"},
    ... )
    >>> scores = c.evaluate()  # list[float] in [0, 1]; lower = better for the requested direction
"""

from __future__ import annotations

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
from proto_tools.utils import MinimizeGoal, NucleotideSequenceLogits, compose_terms
from pydantic import field_validator, model_validator

from proto_language.constraint.constraint_registry import InputSlot, constraint
from proto_language.constraint.sequence_annotation.chromatin_accessibility_morse_utils import (
    ActivityDirection,
    TrackInterval,
    activity_goal,
    activity_signal_for_intervals,
    activity_terms,
    prepare_context_padded_candidate,
)
from proto_language.core import ConstraintOutput, GradientConstraintOutput, Sequence
from proto_language.utils.base import BaseConfig, ConfigField

_Organism = Literal["human", "mouse"]
_NUM_TRACKS = {"human": 5313, "mouse": 1643}


class EnformerTrackActivityConfig(BaseConfig):
    """Configuration for Enformer track-activity scoring.

    Attributes:
        organism (_Organism): Enformer species head to use.
        enformer_output_tracks (list[int]): Output track IDs to average before scoring.
        score_intervals (list[TrackInterval] | None): Target-relative intervals to score.
        direction (ActivityDirection): Whether high or low activity is preferred.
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
    score_intervals: list[TrackInterval] | None = ConfigField(
        default=None,
        title="Score Intervals",
        description="Optional target-relative intervals to score. If omitted, scores the full target.",
    )
    direction: ActivityDirection = ConfigField(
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


def _prepare(candidate: tuple[Sequence, ...], config: EnformerTrackActivityConfig) -> tuple[str, int, int]:
    return prepare_context_padded_candidate(
        candidate,
        trim_prefix_bp=config.trim_prefix_bp,
        output_flank=ENFORMER_OUTPUT_FLANK,
        context_length=ENFORMER_CONTEXT,
        model_name="Enformer",
    )


def _activity_terms(
    config: EnformerTrackActivityConfig, target_length: int
) -> tuple[list[EnformerActivityTerm], list[float]]:
    """Return per-track, per-interval terms whose weighted sum is the forward mean activity."""
    keys, weights = activity_terms(
        tracks=config.enformer_output_tracks,
        intervals=config.score_intervals,
        target_length=target_length,
        output_bins=ENFORMER_OUTPUT,
        output_resolution=ENFORMER_OUTPUT_RESOLUTION,
        model_name="Enformer",
    )
    return [EnformerActivityTerm(track=t, bin_start=b0, bin_end=b1) for t, b0, b1 in keys], weights


def enformer_track_activity_gradient_backward(
    input_sequences: list[tuple[Sequence, ...]],
    *,
    config: EnformerTrackActivityConfig,
    temperature: float | None = None,
    soft: float = 1.0,
    hard: float = 0.0,
    **kwargs: Any,  # noqa: ARG001
) -> list[GradientConstraintOutput]:
    """Gradient of the forward track-activity score w.r.t. relaxed target logits.

    Args:
        input_sequences (list[tuple[Sequence, ...]]): Left flank, target, right flank per
            proposal; the target carries ``(L, 4)`` logits in A,C,G,T order.
        config (EnformerTrackActivityConfig): Validated constraint configuration.
        temperature (float | None): Optimizer-scheduled softmax temperature; defaults to 1.0.
        soft (float): Optimizer-scheduled soft-sequence mixing coefficient.
        hard (float): Optimizer-scheduled straight-through hard-forward coefficient.
        kwargs (Any): Ignored; absorbs extra keyword arguments from the backward convention.

    Returns:
        list[GradientConstraintOutput]: One result per proposal; ``loss`` equals the forward
            score and only the target segment receives a non-zero gradient.
    """
    goal = activity_goal(config.direction, config.activity_threshold)
    candidates: list[EnformerGradientCandidate] = []
    groups: dict[int, list[int]] = {}
    for idx, candidate in enumerate(input_sequences):
        target = candidate[1]
        assert target.logits is not None  # noqa: S101 -- the requires_logits input slot guarantees it
        logits = np.asarray(target.logits, dtype=float)
        full_sequence, target_start, target_end = _prepare(candidate, config)
        context_start = target_start - ENFORMER_OUTPUT_FLANK
        candidates.append(
            EnformerGradientCandidate(
                sequence=full_sequence[context_start : context_start + ENFORMER_CONTEXT],
                positions=[ENFORMER_OUTPUT_FLANK + 1 + i for i in range(target_end - target_start)],
                logits=NucleotideSequenceLogits(logits[config.trim_prefix_bp :].tolist()),
            )
        )
        groups.setdefault(target_end - target_start, []).append(idx)
    outputs: dict[int, GradientConstraintOutput] = {}
    for target_length, indices in groups.items():
        terms, weights = _activity_terms(config, target_length)
        results = run_enformer_gradient(
            EnformerGradientInput(
                inputs=[candidates[idx] for idx in indices],
                temperature=1.0 if temperature is None else temperature,
            ),
            EnformerGradientConfig(
                gradient_terms=terms,
                species=config.organism,
                device=config.device,
                soft=soft,
                hard=hard,
            ),
        ).results
        for idx, result in zip(indices, results, strict=True):
            candidate = input_sequences[idx]
            # Weighted MinimizeGoal terms compose to the mean activity and its gradient.
            mean = compose_terms(list(result.terms), goals=[MinimizeGoal()] * len(terms), weights=weights)
            activity = mean.objective_loss
            gradient = np.zeros((len(candidate[1].sequence), 4))
            gradient[config.trim_prefix_bp :] = goal.dloss_dvalue(activity) * np.asarray(mean.gradient)
            loss = goal.loss(activity)
            outputs[idx] = GradientConstraintOutput(
                gradient=(np.zeros((len(candidate[0]), 4)), gradient, np.zeros((len(candidate[2]), 4))),
                loss=loss,
                metrics={"enformer_track_activity": activity, "enformer_track_activity_score": loss},
            )
    return [outputs[idx] for idx in range(len(input_sequences))]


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
    goal = activity_goal(config.direction, config.activity_threshold)
    outputs: list[ConstraintOutput] = []
    for (_, target_start, target_end), prediction in zip(prepared, result.results, strict=True):
        signal = np.asarray(prediction.prediction, dtype=np.float32).mean(axis=1)
        activity = float(
            np.mean(
                activity_signal_for_intervals(
                    signal,
                    target_start=target_start,
                    target_end=target_end,
                    output_start=prediction.output_start,
                    output_resolution=float(prediction.output_resolution),
                    intervals=config.score_intervals,
                    model_name="Enformer",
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
