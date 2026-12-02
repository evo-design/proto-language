"""Window concatenated three-segment targets to the SpliceTransformer length.

SpliceTransformer requires a fixed ``TARGET_LENGTH`` (1000 bp) target window, but
some constructs concatenate real gene fragments (e.g. the HSV-TK intron-boundary
flanks) whose combined length exceeds that. This helper extracts a
``TARGET_LENGTH`` window centred on the requested splice positions and remaps
those positions into the window so donor/acceptor indices stay aligned with the
trimmed sequence. Also hosts the shared backward pass that differentiates the
same window through ``splice-transformer-gradient``.

Examples:
    >>> start = splice_target_window_start(1436, [564], [867])  # 215
    >>> remap_positions([564], start)  # [349]
"""

import itertools
import logging
import math
from typing import Literal, NamedTuple

import numpy as np
from proto_tools import CONTEXT_LENGTH as SPLICE_TRANSFORMER_CONTEXT_LENGTH
from proto_tools import TARGET_LENGTH as SPLICE_TRANSFORMER_TARGET_LENGTH
from proto_tools import (
    SpliceTransformerGradientCandidate,
    SpliceTransformerGradientConfig,
    SpliceTransformerGradientInput,
    SpliceTransformerGradientResult,
    SpliceTransformerProbabilityTerm,
    run_splice_transformer_gradient,
)
from proto_tools.utils import ClippedLinearGoal, NucleotideSequenceLogits, compose_terms

from proto_language.constraint.rna_splicing.splice_positions import peak_windows
from proto_language.core import Sequence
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


class SpliceWindowGradient(NamedTuple):
    """One proposal's windowed SpliceTransformer objective and its per-segment gradient.

    Attributes:
        gradient (tuple[np.ndarray, ...]): ``d loss / d logits`` per segment, aligned with the
            input tuple; zero outside the window and on fixed segments.
        loss (float): The objective, equal to the forward score on one-hot input.
        group_probabilities (list[float]): Each site group's mean peak probability, in order.
        window_start (int): Offset of the ``TARGET_LENGTH`` window in the concatenated target.
    """

    gradient: tuple[np.ndarray, ...]
    loss: float
    group_probabilities: list[float]
    window_start: int


#: One requested quantity: (channel name, 0-indexed row of the windowed target).
_ChannelRow = tuple[str, int]


def splice_transformer_window_backward(
    input_sequences: list[tuple[Sequence, ...]],
    *,
    left_context: str,
    right_context: str,
    site_groups: list[tuple[str, list[int]]],
    peak_search_radius: int,
    reduction: Literal["mean", "min"],
    direction: Literal["max", "min"],
    temperature: float,
    soft: float,
    hard: float,
    device: str,
) -> list[SpliceWindowGradient]:
    """Differentiate the windowed site objective that the SpliceTransformer forward scores.

    Each site group is one output channel and the concatenated-target positions scored on it.
    As in the forward, a site scores the peak probability within ``+/- peak_search_radius``
    rows (:func:`peak_windows`; the first such row on ties), a group scores the mean over its
    sites, and groups combine by ``reduction`` (``"min"`` keeps the first group on ties). The
    loss is ``1 - combined`` for ``"max"`` and ``combined`` for ``"min"``, composed with
    :func:`compose_terms`; peak search and ``"min"`` are piecewise linear, so the gradient is a
    subgradient through the active rows and group.

    Proposals are batched per concatenated length, which fixes the window. The tool runs one
    autograd pass per requested term, so with ``peak_search_radius > 0`` a forward-only pass
    (``compute_gradient=False``) first finds each site's peak row and only peak rows are
    differentiated; proposals whose peaks differ go in separate calls. Segments without logits
    are encoded with :func:`~proto_language.utils.gradients.fixed_dna_logits` and get a zero
    gradient.

    Args:
        input_sequences (list[tuple[Sequence, ...]]): One ``(left_flank, intron_core,
            right_flank)`` tuple per proposal; segments with logits carry ``(L, 4)`` A,C,G,T logits.
        left_context (str): 5' flanking context, exactly ``CONTEXT_LENGTH`` bp.
        right_context (str): 3' flanking context, exactly ``CONTEXT_LENGTH`` bp.
        site_groups (list[tuple[str, list[int]]]): ``(channel, positions)`` per group, with
            positions in the concatenated target (negative counts from its end).
        peak_search_radius (int): Rows searched on each side of a site for its peak.
        reduction (Literal['mean', 'min']): How group probabilities combine.
        direction (Literal['max', 'min']): Whether higher probability lowers the loss.
        temperature (float): Softmax temperature applied to the logits.
        soft (float): Soft-sequence mixing coefficient.
        hard (float): Straight-through hard-forward coefficient.
        device (str): Device for SpliceTransformer inference.

    Returns:
        list[SpliceWindowGradient]: One result per proposal, in input order.

    Raises:
        ValueError: On wrong context lengths, positions outside the window, non-canonical
            logits, a fixed segment under ``soft < 1`` and ``hard < 1``, or invalid tool output.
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

    def run(
        proposal_indices: list[int], keys: list[_ChannelRow], window_start: int, *, compute_gradient: bool
    ) -> list[tuple[SpliceTransformerGradientResult, dict[_ChannelRow, float]]]:
        """Request ``keys`` for each proposal; return each result with its probability per key."""
        window = slice(window_start, window_start + SPLICE_TRANSFORMER_TARGET_LENGTH)
        output = run_splice_transformer_gradient(
            SpliceTransformerGradientInput(
                inputs=[
                    SpliceTransformerGradientCandidate(
                        left_context=left_context,
                        right_context=right_context,
                        logits=NucleotideSequenceLogits(np.concatenate(targets[idx], axis=0)[window].tolist()),
                    )
                    for idx in proposal_indices
                ],
                temperature=temperature,
            ),
            SpliceTransformerGradientConfig(
                gradient_terms=[
                    SpliceTransformerProbabilityTerm.model_validate(
                        {"channel": channel, "position_start": row + 1, "position_end": row + 1}
                    )
                    for channel, row in keys
                ],
                compute_gradient=compute_gradient,
                device=device,
                soft=soft,
                hard=hard,
            ),
        )
        if len(output.results) != len(proposal_indices):
            raise ValueError(
                f"SpliceTransformer gradient returned {len(output.results)} results, expected {len(proposal_indices)}."
            )
        answered = []
        for proposal_idx, result in zip(proposal_indices, output.results, strict=True):
            values = {key: answer.term_value for key, answer in zip(keys, result.terms, strict=True)}
            if not all(math.isfinite(value) for value in values.values()):
                raise ValueError(f"SpliceTransformer returned a non-finite probability for proposal {proposal_idx}.")
            answered.append((result, values))
        return answered

    # One tool call per concatenated length (it fixes the window), split further by peak rows.
    by_length: dict[int, list[int]] = {}
    for proposal_idx, blocks in enumerate(targets):
        by_length.setdefault(sum(block.shape[0] for block in blocks), []).append(proposal_idx)

    results: dict[int, SpliceWindowGradient] = {}
    for target_length, proposal_indices in by_length.items():
        window_start = splice_target_window_start(target_length, *(positions for _, positions in site_groups))
        sites = [
            [
                (channel, window)
                for window in peak_windows(
                    remap_positions(positions, window_start), peak_search_radius, SPLICE_TRANSFORMER_TARGET_LENGTH
                )
            ]
            for channel, positions in site_groups
        ]
        # Per group, each site's peak row: the first row attaining the max, as np.max reads it.
        by_peaks: dict[tuple[tuple[_ChannelRow, ...], ...], list[int]] = {}
        if peak_search_radius == 0:
            by_peaks[tuple(tuple((channel, window[0]) for channel, window in group) for group in sites)] = (
                proposal_indices
            )
        else:
            probe_keys = list(dict.fromkeys((ch, row) for group in sites for ch, window in group for row in window))
            for proposal_idx, (_, values) in zip(
                proposal_indices, run(proposal_indices, probe_keys, window_start, compute_gradient=False), strict=True
            ):
                peaks = tuple(
                    tuple((ch, window[int(np.argmax([values[(ch, row)] for row in window]))]) for ch, window in group)
                    for group in sites
                )
                by_peaks.setdefault(peaks, []).append(proposal_idx)

        for peaks, batch in by_peaks.items():
            keys = list(dict.fromkeys(key for group in peaks for key in group))
            for proposal_idx, (result, values) in zip(
                batch, run(batch, keys, window_start, compute_gradient=True), strict=True
            ):
                group_probabilities = [sum(values[key] for key in group) / len(group) for group in peaks]
                if reduction == "min":
                    active = int(np.argmin(group_probabilities))  # first group on ties, like min()
                    shares = [float(index == active) for index in range(len(peaks))]
                else:
                    shares = [1.0 / len(peaks)] * len(peaks)
                weights: dict[_ChannelRow, float] = {}
                for group, share in zip(peaks, shares, strict=True):
                    for key in group:
                        weights[key] = weights.get(key, 0.0) + share / len(group)
                objective = compose_terms(
                    list(result.terms), goals=[goal] * len(keys), weights=[weights[key] for key in keys]
                )
                window_gradient = np.asarray(objective.gradient, dtype=np.float64)
                if (
                    window_gradient.shape != (SPLICE_TRANSFORMER_TARGET_LENGTH, 4)
                    or not np.isfinite(window_gradient).all()
                ):
                    raise ValueError(f"SpliceTransformer returned an invalid gradient for proposal {proposal_idx}.")
                full_gradient = np.zeros((target_length, 4))
                full_gradient[window_start : window_start + SPLICE_TRANSFORMER_TARGET_LENGTH] = window_gradient
                bounds = np.cumsum([0] + [block.shape[0] for block in targets[proposal_idx]])
                gradient = tuple(
                    np.zeros_like(full_gradient[lo:hi]) if is_fixed else full_gradient[lo:hi]
                    for (lo, hi), is_fixed in zip(itertools.pairwise(bounds), fixed[proposal_idx], strict=True)
                )
                results[proposal_idx] = SpliceWindowGradient(
                    gradient=gradient,
                    loss=objective.objective_loss,
                    group_probabilities=group_probabilities,
                    window_start=window_start,
                )
    return [results[idx] for idx in range(len(input_sequences))]
