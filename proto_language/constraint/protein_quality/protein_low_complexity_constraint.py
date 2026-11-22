"""Differentiable low-complexity constraint over sliding windows.

Hallucinating against a structure objective drifts toward repetitive sequence -- poly-serine
linkers and poly-alanine helices are among the most confidently predicted things a folding model
sees, so they score well on exactly what is being optimized. SEG (NCBI ``segmasker``) is the
usual filter for this, but it is discrete and cannot steer a gradient search. This constraint is
its differentiable stand-in: it penalizes windows whose amino-acid composition carries too little
entropy, which is what SEG measures and what a global composition term misses, since a sequence
can use fifteen amino acids overall and still run eight serines in a row.

Use ``protein-complexity`` (NCBI ``segmasker``) to filter or score finished designs; use this
constraint when the search is gradient-driven, since it has a ``backward`` and SEG does not.

The defaults follow SEG's own window of 12 residues, with an entropy floor that a natural
protein clears comfortably and a repetitive run does not. Both are regime-specific: check them
against the filter a given task applies before relying on them.

Examples:
    >>> from proto_language.core import Sequence
    >>> config = ProteinLowComplexityConfig()
    >>> repetitive = protein_low_complexity_constraint([(Sequence("S" * 40, "protein"),)], config)
    >>> repetitive[0].score > 0  # True
"""

from typing import Any

import numpy as np
from pydantic import model_validator

from proto_language.constraint.constraint_registry import InputSlot, constraint
from proto_language.core import ConstraintOutput, GradientConstraintOutput, Sequence
from proto_language.utils import softmax
from proto_language.utils.base import BaseConfig, ConfigField

#: Entropy is reported against the 20 canonical amino acids, so a window using all of them scores 1.
_LOG_ALPHABET = float(np.log(20.0))
#: Keeps log(0) finite where a window never uses an amino acid.
_EPSILON = 1e-9


class ProteinLowComplexityConfig(BaseConfig):
    """Configuration for the windowed low-complexity constraint.

    Attributes:
        window (int): Residues per window. 12 matches SEG's default window.
        min_entropy (float): Normalized composition entropy a window must reach, in ``[0, 1]``.
            Windows above it are unpenalized; the penalty grows linearly below. Must not exceed
            ``log(min(window, 20)) / log(20)``, the most a window can reach (about 0.83 at 12).
    """

    window: int = ConfigField(
        default=12,
        ge=2,
        title="Window",
        description="Residues per sliding window; 12 matches SEG's default.",
    )
    min_entropy: float = ConfigField(
        default=0.6,
        ge=0.0,
        le=1.0,
        title="Minimum Window Entropy",
        description="Normalized composition entropy each window must reach; below it the penalty grows linearly.",
    )

    @model_validator(mode="after")
    def validate_min_entropy_reachable(self) -> "ProteinLowComplexityConfig":
        """Reject a floor that no window can reach, which would penalize every window."""
        reachable = float(np.log(min(self.window, 20))) / _LOG_ALPHABET
        if self.min_entropy > reachable:
            raise ValueError(
                f"min_entropy ({self.min_entropy}) exceeds the highest entropy a {self.window}-residue "
                f"window can reach ({reachable:.3f})"
            )
        return self


def _window_means(matrix: np.ndarray, window: int) -> np.ndarray:
    """Mean composition of every sliding window: ``(L, V)`` -> ``(W, V)`` via a cumulative sum."""
    padded = np.concatenate([np.zeros((1, matrix.shape[1])), matrix.cumsum(axis=0)], axis=0)
    means: np.ndarray = (padded[window:] - padded[:-window]) / window
    return means


def _penalty(windows: np.ndarray, min_entropy: float) -> tuple[float, np.ndarray]:
    """Mean hinge below ``min_entropy``, and d(penalty)/d(window composition)."""
    safe = np.clip(windows, _EPSILON, None)
    entropy = -(windows * np.log(safe)).sum(axis=-1) / _LOG_ALPHABET
    below = entropy < min_entropy
    penalty = float(np.maximum(0.0, min_entropy - entropy).mean())
    # d(entropy)/d(p) = -(log p + 1) / log(20); the hinge contributes -1 where it is active.
    gradient = np.where(below[:, None], (np.log(safe) + 1.0) / _LOG_ALPHABET, 0.0) / windows.shape[0]
    return penalty, gradient


def _scatter(window_gradient: np.ndarray, length: int, window: int) -> np.ndarray:
    """Spread each window's gradient back over the positions that formed it."""
    out = np.zeros((length, window_gradient.shape[1]))
    for start in range(window_gradient.shape[0]):
        out[start : start + window] += window_gradient[start] / window
    return out


def protein_low_complexity_gradient_backward(
    input_sequences: list[tuple[Sequence, ...]],
    *,
    config: ProteinLowComplexityConfig,
    temperature: float = 1.0,
    soft: float = 1.0,
    hard: float = 0.0,
    **kwargs: Any,  # noqa: ARG001
) -> list[GradientConstraintOutput]:
    """Gradient of the windowed low-complexity penalty with respect to logits.

    The relaxed sequence follows the same convention as the other gradient constraints:
    ``P = softmax(logits / T)``, ``U = (1 - soft) * logits + soft * P``, with the straight-through
    branch mixing in ``one_hot(argmax(P))``. Window composition is the mean of ``U`` over the
    window, so the penalty only bites once the state sharpens -- a diffuse early state looks
    near-uniform and carries no penalty.

    Args:
        input_sequences (list[tuple[Sequence, ...]]): One single-segment tuple per proposal,
            each carrying ``(L, V)`` logits.
        config (ProteinLowComplexityConfig): Constraint configuration.
        temperature (float): Softmax temperature for the relaxation.
        soft (float): Blend from the raw logits (0) to softmax probabilities (1).
        hard (float): Straight-through coefficient; 1 forwards a one-hot.
        kwargs (Any): Ignored; absorbs extra backward keyword arguments.

    Returns:
        list[GradientConstraintOutput]: One per proposal; ``gradient`` is a one-tuple of the
            ``(L, V)`` logit gradient and ``loss`` the mean hinge.
    """
    results = []
    for (seq,) in input_sequences:
        assert seq.logits is not None  # noqa: S101 -- compute_gradient guarantees logits
        logits = np.asarray(seq.logits, dtype=np.float64)
        if logits.shape[0] < config.window:
            results.append(
                GradientConstraintOutput(
                    gradient=(np.zeros_like(logits),), loss=0.0, metrics={"low_complexity_penalty": 0.0}
                )
            )
            continue
        probs = softmax(logits / temperature)
        relaxed = (1.0 - soft) * logits + soft * probs
        if hard > 0.0:
            one_hot = np.eye(probs.shape[-1])[probs.argmax(axis=-1)]
            relaxed = (1.0 - hard) * relaxed + hard * one_hot
        penalty, window_gradient = _penalty(_window_means(relaxed, config.window), config.min_entropy)
        grad_relaxed = _scatter(window_gradient, logits.shape[0], config.window)
        softmax_grad = probs * (grad_relaxed - (probs * grad_relaxed).sum(axis=-1, keepdims=True)) / temperature
        grad = (1.0 - hard) * (1.0 - soft) * grad_relaxed + ((1.0 - hard) * soft + hard) * softmax_grad
        results.append(
            GradientConstraintOutput(gradient=(grad,), loss=penalty, metrics={"low_complexity_penalty": penalty})
        )
    return results


@constraint(
    key="protein-low-complexity",
    label="Protein Low Complexity",
    config=ProteinLowComplexityConfig,
    description="Penalize sliding windows whose amino-acid composition carries too little entropy",
    tools_called=[],
    category="protein_quality",
    supported_sequence_types=["protein"],
    input_labels=[InputSlot(label="Protein", requires_logits=True)],
    backward=protein_low_complexity_gradient_backward,
    backward_config=ProteinLowComplexityConfig,
)
def protein_low_complexity_constraint(
    input_sequences: list[tuple[Sequence, ...]], config: ProteinLowComplexityConfig
) -> list[ConstraintOutput]:
    """Score each protein by how far its least diverse windows fall below ``min_entropy``.

    Args:
        input_sequences (list[tuple[Sequence, ...]]): One single-protein tuple per proposal.
        config (ProteinLowComplexityConfig): Window width and the entropy floor.

    Returns:
        list[ConstraintOutput]: One per proposal. ``score`` is the mean hinge over windows, 0.0
            when every window clears the floor; ``metadata`` carries ``low_complexity_penalty``
            and ``min_window_entropy``.

    Examples:
        >>> from proto_language.core import Sequence
        >>> out = protein_low_complexity_constraint([(Sequence("S" * 40, "protein"),)], ProteinLowComplexityConfig())
        >>> out[0].metadata["min_window_entropy"]  # 0.0: one amino acid carries no entropy
    """
    results = []
    for (seq,) in input_sequences:
        vocabulary = seq.ordered_vocab()
        index = {symbol: i for i, symbol in enumerate(vocabulary)}
        if len(seq.sequence) < config.window:
            results.append(
                ConstraintOutput(score=0.0, metadata={"low_complexity_penalty": 0.0, "min_window_entropy": 1.0})
            )
            continue
        one_hot = np.zeros((len(seq.sequence), len(vocabulary)))
        for position, symbol in enumerate(seq.sequence):
            if symbol in index:
                one_hot[position, index[symbol]] = 1.0
        windows = _window_means(one_hot, config.window)
        penalty, _ = _penalty(windows, config.min_entropy)
        safe = np.clip(windows, _EPSILON, None)
        entropies = -(windows * np.log(safe)).sum(axis=-1) / _LOG_ALPHABET
        results.append(
            ConstraintOutput(
                score=penalty,
                metadata={"low_complexity_penalty": penalty, "min_window_entropy": float(entropies.min())},
            )
        )
    return results
