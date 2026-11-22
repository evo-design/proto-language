"""Gradient math utilities: mergers, norm alignment, gradient normalization, relaxation, fixed-DNA logits.

Mergers expect pre-weighted gradients — the optimizer multiplies by ``Constraint.weight``
before calling ``merge()``. ``relax_logits`` is the shared logit relaxation for
closed-form constraint backwards. :func:`fixed_dna_logits` encodes fixed DNA (context or segments
without logits) for gradient tools that relax their whole input.

Examples:
    >>> fixed_dna_logits("AN", soft=1.0, hard=0.0).tolist()  # [[10000.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]
"""

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Literal

import numpy as np

from proto_language.utils.scoring import softmax

GradientMergerName = Literal["weighted_sum", "pcgrad", "mgda"]


class GradientMerger(ABC):
    """Merge pre-weighted gradients into a single update direction."""

    @abstractmethod
    def merge(self, gradients: list[np.ndarray]) -> np.ndarray:
        """Merge multiple gradients into a single update direction."""

    @staticmethod
    def _prepare_inputs(gradients: list[np.ndarray]) -> np.ndarray:
        """Validate and stack merger inputs."""
        if not gradients:
            raise ValueError("gradients must contain at least one array")

        try:
            stacked = np.stack([np.asarray(gradient, dtype=float) for gradient in gradients])
        except ValueError as exc:
            raise ValueError("all gradients must have the same shape") from exc

        return stacked

    @classmethod
    def _flatten_inputs(cls, gradients: list[np.ndarray]) -> tuple[tuple[int, ...], np.ndarray]:
        """Return flattened gradients plus the original gradient shape."""
        stacked = cls._prepare_inputs(gradients)
        return stacked.shape[1:], stacked.reshape(stacked.shape[0], -1)


class WeightedSumMerger(GradientMerger):
    """Simple sum merger (gradients should be pre-weighted by the caller)."""

    def merge(self, gradients: list[np.ndarray]) -> np.ndarray:
        """Merge gradients via element-wise summation."""
        stacked = self._prepare_inputs(gradients)
        return np.asarray(stacked.sum(axis=0), dtype=float)


class PCGradMerger(GradientMerger):
    """Pairwise-conflict merger using deterministic projection order."""

    def merge(self, gradients: list[np.ndarray]) -> np.ndarray:
        """Merge gradients via pairwise conflict projection."""
        shape, flattened = self._flatten_inputs(gradients)
        projected = []

        for index, gradient in enumerate(flattened):
            current = gradient.copy()
            for other_index, other in enumerate(flattened):
                if index == other_index:
                    continue
                dot_product = float(np.dot(current, other))
                other_norm = float(np.dot(other, other))
                if dot_product < 0 and other_norm > 0:
                    current -= (dot_product / other_norm) * other
            projected.append(current)

        return np.asarray(np.sum(projected, axis=0).reshape(shape), dtype=float)


class MGDAMerger(GradientMerger):
    """Pareto-style gradient merger via Frank-Wolfe on the gradient Gram matrix."""

    def __init__(self, max_iter: int = 250, tolerance: float = 1e-8) -> None:
        """Initialize with Frank-Wolfe iteration limits."""
        self.max_iter = max_iter
        self.tolerance = tolerance

    def merge(self, gradients: list[np.ndarray]) -> np.ndarray:
        """Merge gradients via Pareto-optimal convex combination."""
        shape, flattened = self._flatten_inputs(gradients)
        # An all-zero gradient (e.g. zeroed by align_norms) would be the min-norm point and cancel the rest.
        active = flattened[np.any(flattened != 0, axis=1)]
        if active.shape[0] == 0:
            return np.zeros(shape, dtype=float)
        flattened = active
        if flattened.shape[0] == 1:
            return np.asarray(flattened[0].reshape(shape), dtype=float)

        gram = flattened @ flattened.T
        coefficients = self._solve_simplex_qp(gram)
        return np.asarray((coefficients @ flattened).reshape(shape), dtype=float)

    def _solve_simplex_qp(self, gram: np.ndarray) -> np.ndarray:
        """Solve ``min 0.5 * a^T G a`` over the probability simplex."""
        task_count = gram.shape[0]
        coefficients = np.full(task_count, 1.0 / task_count, dtype=float)

        for _ in range(self.max_iter):
            gradient = gram @ coefficients
            vertex_index = int(np.argmin(gradient))
            vertex = np.zeros(task_count, dtype=float)
            vertex[vertex_index] = 1.0

            direction = vertex - coefficients
            quadratic = float(direction @ gram @ direction)
            if quadratic <= self.tolerance:
                break

            step_size = float(-(direction @ gradient) / quadratic)
            step_size = min(max(step_size, 0.0), 1.0)
            updated = coefficients + (step_size * direction)
            if np.linalg.norm(updated - coefficients, ord=1) <= self.tolerance:
                coefficients = updated
                break
            coefficients = updated

        return coefficients


MERGERS: dict[GradientMergerName, type[GradientMerger]] = {
    "weighted_sum": WeightedSumMerger,
    "pcgrad": PCGradMerger,
    "mgda": MGDAMerger,
}


# =============================================================================
# Pre-merge and post-merge gradient transforms
# =============================================================================


def align_norms(
    grads: list[np.ndarray],
    mode: Literal["none", "unit", "match_first"],
    zero_norm_eps: float = 0.0,
) -> list[np.ndarray]:
    """Align gradient norms before merging.

    Args:
        grads (list[np.ndarray]): Gradients to align.
        mode (Literal["none", "unit", "match_first"]): Alignment strategy.
        zero_norm_eps (float): In ``match_first`` mode, zero out gradients with
            norm below this threshold instead of scaling them up. A reference gradient at or
            below it leaves all gradients unchanged.

    Returns:
        list[np.ndarray]: Norm-aligned gradients.
    """
    if mode == "none" or len(grads) <= 1:
        return grads
    if mode == "unit":
        return [g / (np.linalg.norm(g) + 1e-7) for g in grads]
    if mode == "match_first":
        target_norm = float(np.linalg.norm(grads[0]))
        if target_norm <= zero_norm_eps:
            return grads
        aligned = [grads[0]]
        for g in grads[1:]:
            g_norm = float(np.linalg.norm(g))
            if g_norm < zero_norm_eps:
                aligned.append(np.zeros_like(g))
            else:
                aligned.append(g * (target_norm / (g_norm + 1e-7)))
        return aligned
    raise ValueError(f"Unknown norm_alignment mode: {mode}")


def normalize_gradient(
    gradient: np.ndarray, mode: Literal["unit", "sqrt_length"], zero_thr: float = 1e-7
) -> np.ndarray:
    """Normalize merged gradient before update.

    Args:
        gradient (np.ndarray): Merged gradient array (L, vocab_size).
        mode (Literal["unit", "sqrt_length"]): ``"unit"`` = L2 normalize to magnitude 1.0.
            ``"sqrt_length"`` = Germinal-compatible: ``g * sqrt(eff_L) / ||g||``
            where ``eff_L`` = positions whose squared gradient norm exceeds ``zero_thr``.
        zero_thr (float): A gradient with norm at or below this is returned unchanged; also the
            per-position squared-norm threshold for ``eff_L``.

    Returns:
        np.ndarray: The normalized gradient.
    """
    gn = np.linalg.norm(gradient)
    if gn <= zero_thr:
        return gradient

    if mode == "unit":
        return np.asarray(gradient / gn, dtype=float)

    if mode == "sqrt_length":
        per_position_norm = np.sum(gradient**2, axis=-1)
        eff_l = float(np.sum(per_position_norm > zero_thr))
        return np.asarray(gradient * np.sqrt(eff_l) / (gn + 1e-7), dtype=float)

    raise ValueError(f"Unknown normalize_mode: {mode}")


# =============================================================================
# Logit relaxation for closed-form constraint backwards
# =============================================================================


def relax_logits(
    logits: np.ndarray, temperature: float, soft: float, hard: float
) -> tuple[np.ndarray, np.ndarray, Callable[[np.ndarray], np.ndarray]]:
    """Relax ``(L, V)`` logits the way the gradient constraints do, with its chain rule.

    Follows proto-tools' ``relaxed_sequence``: ``P = softmax(logits / T)``,
    ``U = (1 - soft) * logits + soft * P`` and ``M = (1 - hard) * U + hard * one_hot(argmax(P))``,
    with the straight-through gradient flowing through ``P``.

    Args:
        logits (np.ndarray): ``(L, V)`` logits.
        temperature (float): Softmax temperature ``T``.
        soft (float): Blend from the raw logits (0) to softmax probabilities (1).
        hard (float): Straight-through coefficient; 1 forwards a one-hot.

    Returns:
        tuple[np.ndarray, np.ndarray, Callable[[np.ndarray], np.ndarray]]: The relaxed sequence
            ``M``, the probabilities ``P``, and a function mapping ``d(loss)/dM`` to
            ``d(loss)/d(logits)``.

    Examples:
        >>> relaxed, probs, backward = relax_logits(np.zeros((3, 4)), temperature=1.0, soft=1.0, hard=0.0)
        >>> relaxed[0]  # array([0.25, 0.25, 0.25, 0.25])
        >>> backward(np.ones((3, 4)))[0]  # array([0., 0., 0., 0.]): a uniform shift cancels in the softmax
    """
    probs = softmax(logits / temperature)
    relaxed = (1.0 - soft) * logits + soft * probs
    if hard > 0.0:
        one_hot = np.eye(probs.shape[-1])[probs.argmax(axis=-1)]
        relaxed = (1.0 - hard) * relaxed + hard * one_hot

    def backward(grad_relaxed: np.ndarray) -> np.ndarray:
        # Raw-logit branch plus softmax Jacobian-vector product (soft and straight-through paths).
        softmax_grad = probs * (grad_relaxed - (probs * grad_relaxed).sum(axis=-1, keepdims=True)) / temperature
        grad: np.ndarray = (1.0 - hard) * (1.0 - soft) * grad_relaxed + ((1.0 - hard) * soft + hard) * softmax_grad
        return grad

    return relaxed, probs, backward


# =============================================================================
# Fixed DNA encoding for relaxed gradient inputs
# =============================================================================

#: Logit placed on each fixed base. ``softmax(FIXED_BASE_LOGIT / T)`` is one-hot to float64
#: precision (other bases below ``exp(-40)``) for any temperature ``T <= 250``.
FIXED_BASE_LOGIT = 1.0e4


def fixed_dna_logits(sequence: str, *, soft: float, hard: float) -> np.ndarray:
    """Encode fixed DNA as ``(L, 4)`` A,C,G,T logits that the tool's relaxation reproduces.

    Gradient tools that relax their whole input (proto-tools ``relaxed_sequence``) feed the
    model ``(1 - hard) * ((1 - soft) * logits + soft * softmax(logits / T)) + hard * one_hot(argmax)``.
    A fixed base gets :data:`FIXED_BASE_LOGIT`, so its softmax and argmax are both its one-hot,
    but its raw logits are not: ``soft < 1`` with ``hard < 1`` is rejected. ``N`` gets an
    all-zero row, whose softmax is uniform (0.25 per base), but whose argmax is ``A`` and whose
    raw logits are zero, so ``N`` requires ``soft=1`` and ``hard=0``.
    A tool whose forward encodes ``N`` differently (e.g. as an all-zero input) must reject
    ``N`` before calling this.

    Args:
        sequence (str): Uppercase fixed DNA over ``A``, ``C``, ``G``, ``T`` and ``N``.
        soft (float): The relaxation's soft-sequence mixing coefficient.
        hard (float): The relaxation's straight-through hard-forward coefficient.

    Returns:
        np.ndarray: ``(len(sequence), 4)`` float64 logits in ``A,C,G,T`` order.

    Raises:
        ValueError: On bases outside ``ACGTN``, or a ``soft``/``hard`` setting under which the
            relaxed rows would differ from the fixed sequence's forward encoding.
    """
    invalid = sorted(set(sequence) - set("ACGTN"))
    if invalid:
        raise ValueError(f"fixed DNA has bases outside ACGTN: {invalid}.")
    if sequence and soft < 1.0 and hard < 1.0:
        raise ValueError(
            f"fixed DNA needs soft=1 or hard=1, else its raw logits reach the model; got {soft=}, {hard=}."
        )
    if "N" in sequence and (soft < 1.0 or hard > 0.0):
        raise ValueError(
            f"fixed DNA with N needs soft=1 and hard=0, else N relaxes to A (hard>0) or a scaled row "
            f"(soft<1) instead of uniform; got {soft=}, {hard=}. Use A/C/G/T context or keep soft=1, hard=0."
        )
    logits = np.zeros((len(sequence), 4), dtype=np.float64)
    rows = [row for row, base in enumerate(sequence) if base != "N"]
    logits[rows, ["ACGT".index(sequence[row]) for row in rows]] = FIXED_BASE_LOGIT
    return logits
