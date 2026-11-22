"""Tests for the windowed low-complexity constraint."""

import numpy as np
import pytest

from proto_language import protein_low_complexity_constraint, protein_low_complexity_gradient_backward
from proto_language.constraint.protein_quality.protein_low_complexity_constraint import (
    ProteinLowComplexityConfig,
    _penalty,
    _window_means,
)
from proto_language.core import Sequence
from proto_language.utils import softmax

NATURAL = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKR"


def test_repetitive_windows_are_penalized_and_diverse_ones_are_not() -> None:
    """A local run scores badly even when the sequence as a whole uses many amino acids."""
    config = ProteinLowComplexityConfig()
    # Fifteen distinct residues overall, but a twelve-residue serine run inside it.
    patchy = "ACDEFGHIKLMNPQ" + "S" * 12 + "ACDEFGHIKLMNPQ"
    scores = protein_low_complexity_constraint(
        [(Sequence(NATURAL, "protein"),), (Sequence("S" * 40, "protein"),), (Sequence(patchy, "protein"),)], config
    )
    natural, poly, patch = (s.score for s in scores)
    assert natural == 0.0, "every window of this natural sequence clears SEG's locut"
    assert poly == pytest.approx(config.min_entropy), "one residue carries no entropy, so the hinge is full"
    assert patch > natural, "a local run is caught even with diverse flanks"
    assert scores[1].metadata["min_window_entropy"] == pytest.approx(0.0, abs=1e-9)


def test_the_gradient_matches_a_finite_difference_while_the_state_is_still_soft() -> None:
    """Checked at temperature 1, where the softmax has not saturated and finite differences hold."""
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(30, 20)) * 2
    logits[5:20, 3] += 10  # a low-complexity patch, so the hinge is active
    config = ProteinLowComplexityConfig()
    sequence = Sequence("A" * 30, "protein")
    sequence.logits = logits

    def loss(matrix: np.ndarray) -> float:
        return _penalty(_window_means(softmax(matrix), config.window), config.min_entropy)[0]

    (out,) = protein_low_complexity_gradient_backward([(sequence,)], config=config, temperature=1.0, soft=1.0)
    assert out.loss > 0.0, "the patch must make the hinge active, or this proves nothing"
    base, epsilon = loss(logits), 1e-6
    for position, symbol in ((7, 3), (12, 5), (1, 0)):
        perturbed = logits.copy()
        perturbed[position, symbol] += epsilon
        finite = (loss(perturbed) - base) / epsilon
        assert out.gradient[0][position, symbol] == pytest.approx(finite, rel=1e-3, abs=1e-9)


@pytest.mark.parametrize("hard", [0.0, 1.0])
def test_soft_below_one_does_not_change_the_penalty(hard: float) -> None:
    """Raw logits are not a distribution, so the composition ignores ``soft`` (e.g. a 0-to-1 ramp)."""
    rng = np.random.default_rng(1)
    config = ProteinLowComplexityConfig()
    diverse = Sequence("A" * 40, "protein")
    diverse.logits = rng.normal(size=(40, 20)) * 3
    repetitive = Sequence("A" * 40, "protein")
    repetitive.logits = np.full((40, 20), -3.0)
    repetitive.logits[:, 15] = 3.0

    for sequence in (diverse, repetitive):
        (at_one,) = protein_low_complexity_gradient_backward([(sequence,)], config=config, soft=1.0, hard=hard)
        (at_zero,) = protein_low_complexity_gradient_backward([(sequence,)], config=config, soft=0.0, hard=hard)
        assert 0.0 <= at_zero.loss <= config.min_entropy
        assert at_zero.loss == pytest.approx(at_one.loss)
        np.testing.assert_allclose(at_zero.gradient[0], at_one.gradient[0])


def test_min_entropy_must_be_reachable_by_the_window() -> None:
    """A 12-residue window tops out near 0.83, so a 0.9 floor would penalize every window."""
    with pytest.raises(ValueError, match="highest entropy"):
        ProteinLowComplexityConfig(window=12, min_entropy=0.9)
    assert ProteinLowComplexityConfig(window=20, min_entropy=0.9).min_entropy == 0.9


def test_short_proteins_report_no_window_entropy_and_unknown_residues_raise() -> None:
    """Below one window there is no entropy to report; an ``X`` would silently thin its windows."""
    (short,) = protein_low_complexity_constraint([(Sequence("ACDEF", "protein"),)], ProteinLowComplexityConfig())
    assert short.score == 0.0
    assert short.metadata["min_window_entropy"] is None
    with pytest.raises(ValueError, match="outside the vocabulary"):
        protein_low_complexity_constraint(
            [(Sequence(NATURAL[:20] + "X" + NATURAL[20:], "protein"),)], ProteinLowComplexityConfig()
        )
