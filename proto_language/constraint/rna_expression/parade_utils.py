"""Shared helpers for the PARADE UTR constraints.

Batches relaxed ``L x 4`` logits for the PARADE gradient tools and composes raw per-cell
activities into one weighted sigmoid objective.

Examples:
    >>> batches = batch_parade_logits(input_sequences, batch_size=8)  # same-length batches
"""

import math
from typing import Any, Literal

import numpy as np
from proto_tools import ParadeGradientResult
from proto_tools.utils import SigmoidGoal, compose_terms

from proto_language.core import Sequence


def batch_parade_logits(
    input_sequences: list[tuple[Sequence, ...]], batch_size: int
) -> list[list[tuple[int, list[list[float]]]]]:
    """Validate PARADE relaxed logits and chunk them into same-length batches.

    Args:
        input_sequences (list[tuple[Sequence, ...]]): One single-segment tuple per proposal;
            each segment carries ``L x 4`` logits in A,C,G,T/U order.
        batch_size (int): Maximum proposals per batch.

    Returns:
        list[list[tuple[int, list[list[float]]]]]: Batches of ``(proposal_idx, logits)``; every
            batch shares one sequence length.

    Raises:
        ValueError: If a segment's logits are not canonical ``(L, 4)`` A,C,G,T/U logits.
    """
    grouped_logits: dict[int, list[tuple[int, list[list[float]]]]] = {}
    for proposal_idx, (seq,) in enumerate(input_sequences):
        logits = seq.logits
        assert logits is not None  # noqa: S101 -- the requires_logits input slot guarantees it
        logits_array = np.asarray(logits, dtype=float)
        expected_vocab = ["A", "C", "G", "T" if seq.sequence_type == "dna" else "U"]
        actual_vocab = seq.ordered_vocab()
        if actual_vocab != expected_vocab or logits_array.ndim != 2 or logits_array.shape != (len(seq.sequence), 4):
            raise ValueError(
                "PARADE requires canonical DNA/RNA logits with shape (L, 4), "
                "where L matches the sequence length, in A,C,G,T/U order; "
                f"got shape {logits_array.shape} with vocabulary {actual_vocab}."
            )
        grouped_logits.setdefault(logits_array.shape[0], []).append((proposal_idx, logits_array.tolist()))

    return [
        same_length_logits[start : start + batch_size]
        for same_length_logits in grouped_logits.values()
        for start in range(0, len(same_length_logits), batch_size)
    ]


def compose_parade_objective(
    result: ParadeGradientResult,
    objectives: list[tuple[str, Literal["max", "min"], float]],
    *,
    sigmoid_center: float,
    sigmoid_scale: float,
    label: str,
    proposal_idx: int,
) -> tuple[float, np.ndarray, dict[str, Any]]:
    """Compose PARADE's raw per-cell activities into one weighted sigmoid objective.

    Each ``(cell, direction, weight)`` contributes ``weight * (1 - sigmoid((a - c) / s))`` for
    ``"max"`` or ``weight * sigmoid((a - c) / s)`` for ``"min"``, the objective the PARADE tool
    computed internally before it began returning raw per-cell activities. The composed gradient
    is the exact chain rule through those raw activity gradients.

    Args:
        result (ParadeGradientResult): One UTR's raw per-cell activity terms, in requested order.
        objectives (list[tuple[str, Literal["max", "min"], float]]): One
            ``(cell, direction, weight)`` per term, parallel to ``result.terms``.
        sigmoid_center (float): Raw activity mapped to a sigmoid of 0.5.
        sigmoid_scale (float): Positive sigmoid width in activity units.
        label (str): Objective name used in error messages, e.g. ``"activity"``.
        proposal_idx (int): Proposal index used in error messages.

    Returns:
        tuple[float, np.ndarray, dict[str, Any]]: The weighted loss, its ``(L, 4)`` gradient, and
            the per-sample metrics: ``loss``, each cell's raw activity, and ``loss_terms``.

    Raises:
        ValueError: If an activity or its gradient is non-finite.
    """
    goals = []
    for (cell, direction, _), answer in zip(objectives, result.terms, strict=True):
        if not math.isfinite(answer.term_value):
            raise ValueError(
                f"PARADE returned non-finite gradient activity {answer.term_value!r} "
                f"for cell {cell}, proposal {proposal_idx}."
            )
        if answer.gradient is None or not np.isfinite(np.asarray(answer.gradient, dtype=np.float64)).all():
            raise ValueError(f"PARADE returned a non-finite {label} gradient for proposal {proposal_idx}.")
        goals.append(
            SigmoidGoal(
                direction="maximize" if direction == "max" else "minimize",
                center=sigmoid_center,
                scale=sigmoid_scale,
            )
        )
    objective = compose_terms(list(result.terms), goals=goals, weights=[weight for _, _, weight in objectives])

    loss_terms = []
    for (cell, direction, weight), answer, contribution in zip(
        objectives, result.terms, objective.contributions, strict=True
    ):
        loss_terms.append(
            {
                "cell_type": cell,
                "direction": direction,
                "weight": weight,
                "raw_score": answer.term_value,
                "scaled_score": (answer.term_value - sigmoid_center) / sigmoid_scale,
                "sigmoid_value": contribution.term_loss if direction == "min" else 1.0 - contribution.term_loss,
                "score": contribution.term_loss,
                "weighted_score": weight * contribution.term_loss,
                "sigmoid_center": sigmoid_center,
                "sigmoid_scale": sigmoid_scale,
            }
        )
    sample_metrics: dict[str, Any] = {
        "loss": objective.objective_loss,
        **{cell: answer.term_value for (cell, _, _), answer in zip(objectives, result.terms, strict=True)},
        "loss_terms": loss_terms,
    }
    return objective.objective_loss, np.asarray(objective.gradient, dtype=np.float64), sample_metrics
