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

The defaults follow SEG's own: a 12-residue window, and a floor of 0.51, SEG's default trigger
cutoff (``locut`` 2.2) converted to this scale. SEG scores a window by the Shannon entropy of its
composition in bits; this constraint divides the same entropy by ``log2(20)``, so 2.2 bits is
2.2 / 4.32 = 0.509. SEG only triggers at or below ``locut`` and then extends a masked region while
windows stay at or below ``hicut`` (2.5 bits, 0.578 here), so the hinge matches its trigger, not its full masking.
Natural proteins are not uniformly above even this floor: a few windows of some fall below it.

The score is the mean hinge over all windows, so a fixed-length low-complexity run counts for
less as the protein grows: twelve serines placed in a 340-residue protein score about a quarter
of what they score in an 80-residue fragment. Weight the constraint with the design length in
mind, and filter finished designs with ``protein-complexity`` when a single local run must be
ruled out regardless of length.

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
from proto_language.utils import relax_logits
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
            Windows above it are unpenalized; the penalty grows linearly below. The default 0.51
            is SEG's ``locut`` of 2.2 bits divided by ``log2(20)``. Must not exceed
            ``log(min(window, 20)) / log(20)``, the most a window can reach (about 0.83 at 12).
    """

    window: int = ConfigField(
        default=12,
        ge=2,
        title="Window",
        description="Residues per sliding window; 12 matches SEG's default.",
    )
    min_entropy: float = ConfigField(
        default=0.51,
        ge=0.0,
        le=1.0,
        title="Minimum Window Entropy",
        description="Normalized window entropy floor; 0.51 is SEG's locut of 2.2 bits / log2(20).",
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


def _penalty(windows: np.ndarray, min_entropy: float) -> tuple[float, np.ndarray, np.ndarray]:
    """Mean hinge below ``min_entropy``, d(penalty)/d(window composition), and window entropies."""
    safe = np.clip(windows, _EPSILON, None)
    entropy = -(windows * np.log(safe)).sum(axis=-1) / _LOG_ALPHABET
    below = entropy < min_entropy
    penalty = float(np.maximum(0.0, min_entropy - entropy).mean())
    # d(entropy)/d(p) = -(log p + 1) / log(20); the hinge contributes -1 where it is active.
    gradient = np.where(below[:, None], (np.log(safe) + 1.0) / _LOG_ALPHABET, 0.0) / windows.shape[0]
    return penalty, gradient, entropy


def _scatter(window_gradient: np.ndarray, length: int, window: int) -> np.ndarray:
    """Spread each window's gradient back over the positions that formed it.

    Position ``i`` belongs to the windows starting at ``i - window + 1`` through ``i``, so its
    gradient is a difference of the cumulative sum over window starts.
    """
    padded = np.concatenate([np.zeros((1, window_gradient.shape[1])), window_gradient.cumsum(axis=0)], axis=0)
    positions = np.arange(length)
    last_start = np.minimum(positions, window_gradient.shape[0] - 1) + 1
    first_start = np.maximum(positions - window + 1, 0)
    out: np.ndarray = (padded[last_start] - padded[first_start]) / window
    return out


def protein_low_complexity_gradient_backward(
    input_sequences: list[tuple[Sequence, ...]],
    *,
    config: ProteinLowComplexityConfig,
    temperature: float = 1.0,
    hard: float = 0.0,
    **kwargs: Any,  # noqa: ARG001
) -> list[GradientConstraintOutput]:
    """Gradient of the windowed low-complexity penalty with respect to logits.

    The relaxed sequence comes from ``relax_logits``, shared with the other closed-form gradient
    constraints, with ``soft`` fixed at 1: ``M = (1 - hard) * softmax(logits / T) + hard *
    one_hot(argmax)``. Entropy needs a probability distribution, and blending in raw logits
    (``soft < 1``) would not give one, so the composition always comes from the probabilities and
    ``soft`` is ignored. At ``hard=1`` this is the forward's one-hot. Window composition is the
    mean of ``M`` over the window, so the penalty only bites once the state sharpens -- a diffuse
    early state looks near-uniform and carries no penalty.

    Args:
        input_sequences (list[tuple[Sequence, ...]]): One single-segment tuple per proposal,
            each carrying ``(L, V)`` logits.
        config (ProteinLowComplexityConfig): Constraint configuration.
        temperature (float): Softmax temperature for the relaxation.
        hard (float): Straight-through coefficient; 1 forwards a one-hot.
        kwargs (Any): Ignored, including the optimizer's ``soft``: the composition always uses
            softmax probabilities.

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
        # soft is fixed at 1: entropy is only defined on a probability distribution.
        relaxed, _, backward = relax_logits(logits, temperature, 1.0, hard)
        penalty, window_gradient, _ = _penalty(_window_means(relaxed, config.window), config.min_entropy)
        grad = backward(_scatter(window_gradient, logits.shape[0], config.window))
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
            and ``min_window_entropy`` (``None`` for a protein shorter than one window).

    Raises:
        ValueError: If a protein contains a residue outside its vocabulary (e.g. ``X``), which
            would otherwise leave that position out of its windows' composition.

    Examples:
        >>> from proto_language.core import Sequence
        >>> out = protein_low_complexity_constraint([(Sequence("S" * 40, "protein"),)], ProteinLowComplexityConfig())
        >>> out[0].metadata["min_window_entropy"]  # 0.0: one amino acid carries no entropy
    """
    results = []
    for (seq,) in input_sequences:
        vocabulary = seq.ordered_vocab()
        index = {symbol: i for i, symbol in enumerate(vocabulary)}
        unknown = sorted(set(seq.sequence) - index.keys())
        if unknown:
            raise ValueError(f"protein-low-complexity: residues {unknown} are outside the vocabulary {vocabulary}")
        if len(seq.sequence) < config.window:
            results.append(
                ConstraintOutput(score=0.0, metadata={"low_complexity_penalty": 0.0, "min_window_entropy": None})
            )
            continue
        one_hot = np.zeros((len(seq.sequence), len(vocabulary)))
        one_hot[np.arange(len(seq.sequence)), [index[symbol] for symbol in seq.sequence]] = 1.0
        penalty, _, entropies = _penalty(_window_means(one_hot, config.window), config.min_entropy)
        results.append(
            ConstraintOutput(
                score=penalty,
                metadata={"low_complexity_penalty": penalty, "min_window_entropy": float(entropies.min())},
            )
        )
    return results
