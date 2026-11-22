"""Window concatenated three-segment targets to the SpliceTransformer length.

Also hosts the shared backward pass that differentiates the same window through
``splice-transformer-gradient``.

SpliceTransformer requires a fixed ``TARGET_LENGTH`` (1000 bp) target window, but
some constructs concatenate real gene fragments (e.g. the HSV-TK intron-boundary
flanks) whose combined length exceeds that. This helper extracts a
``TARGET_LENGTH`` window centred on the requested splice positions and remaps
those positions into the window so donor/acceptor indices stay aligned with the
trimmed sequence.

Examples:
    >>> start = splice_target_window_start(1436, [564], [867])  # 215
    >>> remap_positions([564], start)  # [349]
"""

import itertools
import logging
import math
from collections.abc import Callable
from typing import Any, Literal

import numpy as np
from proto_tools import CONTEXT_LENGTH as SPLICE_TRANSFORMER_CONTEXT_LENGTH
from proto_tools import TARGET_LENGTH as SPLICE_TRANSFORMER_TARGET_LENGTH
from proto_tools import (
    SpliceTransformerGradientCandidate,
    SpliceTransformerGradientConfig,
    SpliceTransformerGradientInput,
    SpliceTransformerProbabilityTerm,
    run_splice_transformer_gradient,
)
from proto_tools.utils import ClippedLinearGoal, NucleotideSequenceLogits, compose_terms

from proto_language.core import Sequence
from proto_language.core.constraint import GradientConstraintOutput
from proto_language.utils.gradients import fixed_dna_logits

logger = logging.getLogger(__name__)


def splice_target_window_start(target_length: int, *position_lists: list[int]) -> int:
    """Compute the start offset of the SpliceTransformer target window.

    The window has width ``TARGET_LENGTH`` and is centred on the requested splice
    positions, clamped so it stays within ``[0, target_length]``. When the target
    already matches ``TARGET_LENGTH`` the offset is ``0`` (identity window).

    Args:
        target_length (int): Length of the concatenated target sequence(s).
        position_lists (list[int]): One or more variadic lists of zero-indexed
            positions (e.g. donor and acceptor positions) that must all fall
            inside the returned window.

    Returns:
        int: Zero-indexed start offset of the ``TARGET_LENGTH`` window.

    Raises:
        ValueError: If no positions are supplied, if ``target_length`` is shorter
            than ``TARGET_LENGTH``, or if the positions span more than
            ``TARGET_LENGTH`` and cannot all fit in a single window.
    """
    positions = [pos for position_list in position_lists for pos in position_list]
    if not positions:
        raise ValueError("At least one splice position is required to window the SpliceTransformer target.")

    if target_length < SPLICE_TRANSFORMER_TARGET_LENGTH:
        raise ValueError(
            f"SpliceTransformer target length {target_length} is shorter than the required "
            f"{SPLICE_TRANSFORMER_TARGET_LENGTH} bp; cannot window."
        )
    if target_length == SPLICE_TRANSFORMER_TARGET_LENGTH:
        return 0

    lo, hi = min(positions), max(positions)
    if not (lo >= 0 and hi < target_length):
        raise ValueError(
            f"Splice positions must lie within the target sequence [0, {target_length}); got [{lo}, {hi}]."
        )
    if hi - lo >= SPLICE_TRANSFORMER_TARGET_LENGTH:
        raise ValueError(
            f"Splice positions span {hi - lo + 1} bp, which exceeds the SpliceTransformer "
            f"target window of {SPLICE_TRANSFORMER_TARGET_LENGTH} bp; cannot fit them in one window."
        )

    center = (lo + hi) // 2
    start = center - SPLICE_TRANSFORMER_TARGET_LENGTH // 2
    start = max(0, min(start, target_length - SPLICE_TRANSFORMER_TARGET_LENGTH))

    if lo < start or hi >= start + SPLICE_TRANSFORMER_TARGET_LENGTH:
        raise ValueError(
            f"Could not place a {SPLICE_TRANSFORMER_TARGET_LENGTH} bp window covering positions "
            f"[{lo}, {hi}] within a target of length {target_length}."
        )
    if start:
        logger.debug(
            "Windowing SpliceTransformer target of %d bp to %d bp starting at offset %d.",
            target_length,
            SPLICE_TRANSFORMER_TARGET_LENGTH,
            start,
        )
    return int(start)


def apply_target_window(target_seqs: list[str], start: int) -> list[str]:
    """Slice each target to the ``TARGET_LENGTH`` window beginning at ``start``.

    Args:
        target_seqs (list[str]): Equal-length concatenated target sequences.
        start (int): Zero-indexed window start from :func:`splice_target_window_start`.

    Returns:
        list[str]: Windowed target sequences, each exactly ``TARGET_LENGTH`` bp.
    """
    end = start + SPLICE_TRANSFORMER_TARGET_LENGTH
    return [target_seq[start:end] for target_seq in target_seqs]


def remap_positions(positions: list[int], start: int) -> list[int]:
    """Shift positions into the windowed coordinate frame.

    Args:
        positions (list[int]): Positions in the original target coordinate frame.
        start (int): Zero-indexed window start from :func:`splice_target_window_start`.

    Returns:
        list[int]: Positions relative to the start of the windowed target.
    """
    return [pos - start for pos in positions]


def _segment_logits(seq: Sequence, *, soft: float, hard: float) -> tuple[np.ndarray, bool]:
    """Return a segment's ``(L, 4)`` A,C,G,T logits and whether they came from its fixed sequence.

    Args:
        seq (Sequence): One DNA segment of a proposal.
        soft (float): The tool's soft-sequence mixing coefficient.
        hard (float): The tool's straight-through hard-forward coefficient.

    Returns:
        tuple[np.ndarray, bool]: The segment's own logits (``False``) or
            :func:`~proto_language.utils.gradients.fixed_dna_logits` of ``seq.sequence`` when it
            carries no logits (``True``).

    Raises:
        ValueError: On non-canonical logits, a fixed sequence with bases other than A, C, G, T,
            or a fixed sequence under ``soft < 1`` and ``hard < 1``.
    """
    if seq.logits is None:
        # The forward one-hot encodes N as an all-zero row, which no logits relax to.
        invalid = sorted(set(seq.sequence) - set("ACGT"))
        if invalid:
            raise ValueError(f"SpliceTransformer cannot one-hot encode fixed segment bases {invalid}.")
        return fixed_dna_logits(seq.sequence, soft=soft, hard=hard), True
    logits = np.asarray(seq.logits, dtype=float)
    if seq.ordered_vocab() != ["A", "C", "G", "T"] or logits.shape != (len(seq.sequence), 4):
        raise ValueError(
            "SpliceTransformer requires DNA logits with shape (L, 4) in A,C,G,T order; "
            f"got shape {logits.shape} with vocabulary {seq.ordered_vocab()}."
        )
    return logits, False


#: One differentiable quantity: (channel name, 0-indexed windowed position).
ChannelPosition = tuple[str, int]
#: Maps each requested quantity's probability to its objective weight (weights sum to 1).
TermWeigher = Callable[[dict[ChannelPosition, float]], dict[ChannelPosition, float]]
#: Given the concatenated target length: window start, requested quantities, and their weigher.
WindowPlan = Callable[[int], tuple[int, list[ChannelPosition], TermWeigher, dict[str, Any]]]


def splice_transformer_window_backward(
    input_sequences: list[tuple[Sequence, ...]],
    *,
    left_context: str,
    right_context: str,
    plan: WindowPlan,
    score_key: str,
    direction: Literal["max", "min"],
    temperature: float,
    soft: float,
    hard: float,
    device: str,
) -> list[GradientConstraintOutput]:
    """Differentiate a weighted mean of windowed SpliceTransformer channel probabilities.

    Each proposal's three segment logits are concatenated, windowed to ``TARGET_LENGTH``
    rows, and sent (batched per concatenated length) to ``splice-transformer-gradient`` with one single-position term per
    requested quantity. The loss is ``1 - sum(w * p)`` for ``"max"`` and ``sum(w * p)`` for
    ``"min"``, composed with :func:`compose_terms`, so it equals the forward score on one-hot
    input. Rows outside the window, and segments without logits (fixed, encoded with
    :func:`~proto_language.utils.gradients.fixed_dna_logits`), receive zero gradient.

    Args:
        input_sequences (list[tuple[Sequence, ...]]): One ``(left_flank, intron_core,
            right_flank)`` tuple per proposal; segments with logits carry ``(L, 4)`` A,C,G,T logits.
        left_context (str): 5' flanking context, exactly ``CONTEXT_LENGTH`` bp.
        right_context (str): 3' flanking context, exactly ``CONTEXT_LENGTH`` bp.
        plan (WindowPlan): Window start, quantities, weigher and extra metrics for a target length.
        score_key (str): Metrics key under which the loss is reported.
        direction (Literal['max', 'min']): Whether higher probability lowers the loss.
        temperature (float): Softmax temperature applied to the logits.
        soft (float): Soft-sequence mixing coefficient.
        hard (float): Straight-through hard-forward coefficient.
        device (str): Device for SpliceTransformer inference.

    Returns:
        list[GradientConstraintOutput]: One result per proposal with per-segment gradients.

    Raises:
        ValueError: On wrong context lengths, non-canonical logits, a fixed segment under
            ``soft < 1`` and ``hard < 1``, or non-finite tool output.
    """
    if not input_sequences:
        return []
    if not (len(left_context) == len(right_context) == SPLICE_TRANSFORMER_CONTEXT_LENGTH):
        raise ValueError(
            f"splice-transformer: left/right context must each be {SPLICE_TRANSFORMER_CONTEXT_LENGTH} bp; "
            f"got left={len(left_context)}, right={len(right_context)}"
        )

    goal = (
        ClippedLinearGoal(scale=-1.0, offset=1.0, floor=0.0, ceiling=1.0)
        if direction == "max"
        else ClippedLinearGoal(scale=1.0, floor=0.0, ceiling=1.0)
    )
    targets: list[list[np.ndarray]] = []
    fixed: list[list[bool]] = []
    for segments in input_sequences:
        encoded = [_segment_logits(seq, soft=soft, hard=hard) for seq in segments]
        targets.append([logits for logits, _ in encoded])
        fixed.append([is_fixed for _, is_fixed in encoded])

    # One tool call per concatenated length: the window and requested terms depend only on it.
    by_length: dict[int, list[int]] = {}
    for proposal_idx, blocks in enumerate(targets):
        by_length.setdefault(sum(block.shape[0] for block in blocks), []).append(proposal_idx)

    results: dict[int, GradientConstraintOutput] = {}
    for target_length, proposal_indices in by_length.items():
        window_start, keys, weigh, extra_metrics = plan(target_length)
        window_end = window_start + SPLICE_TRANSFORMER_TARGET_LENGTH
        full_targets = {idx: np.concatenate(targets[idx], axis=0) for idx in proposal_indices}
        output = run_splice_transformer_gradient(
            SpliceTransformerGradientInput(
                inputs=[
                    SpliceTransformerGradientCandidate(
                        left_context=left_context,
                        right_context=right_context,
                        logits=NucleotideSequenceLogits(full_targets[idx][window_start:window_end].tolist()),
                    )
                    for idx in proposal_indices
                ],
                temperature=temperature,
            ),
            SpliceTransformerGradientConfig(
                gradient_terms=[
                    SpliceTransformerProbabilityTerm(channel=channel, position_start=pos + 1, position_end=pos + 1)
                    for channel, pos in keys
                ],
                compute_gradient=True,
                device=device,
                soft=soft,
                hard=hard,
            ),
        )
        if len(output.results) != len(proposal_indices):
            raise ValueError(
                f"SpliceTransformer gradient returned {len(output.results)} results, expected {len(proposal_indices)}."
            )
        for proposal_idx, result in zip(proposal_indices, output.results, strict=True):
            answers = result.terms
            values = {key: answer.term_value for key, answer in zip(keys, answers, strict=True)}
            if not all(math.isfinite(value) for value in values.values()):
                raise ValueError(f"SpliceTransformer returned a non-finite probability for proposal {proposal_idx}.")
            weights = weigh(values)
            objective = compose_terms(
                list(answers), goals=[goal] * len(keys), weights=[weights.get(k, 0.0) for k in keys]
            )
            window_gradient = np.asarray(objective.gradient, dtype=np.float64)
            if window_gradient.shape != (SPLICE_TRANSFORMER_TARGET_LENGTH, 4) or not np.isfinite(window_gradient).all():
                raise ValueError(f"SpliceTransformer returned an invalid gradient for proposal {proposal_idx}.")
            full_gradient = np.zeros_like(full_targets[proposal_idx])
            full_gradient[window_start:window_end] = window_gradient
            bounds = np.cumsum([0] + [block.shape[0] for block in targets[proposal_idx]])
            gradient = tuple(
                np.zeros_like(full_gradient[lo:hi]) if is_fixed else full_gradient[lo:hi]
                for (lo, hi), is_fixed in zip(itertools.pairwise(bounds), fixed[proposal_idx], strict=True)
            )
            results[proposal_idx] = GradientConstraintOutput(
                gradient=gradient,
                loss=objective.objective_loss,
                metrics={score_key: objective.objective_loss, "target_window_start": window_start, **extra_metrics},
            )
    return [results[idx] for idx in range(len(input_sequences))]
