"""Tests for the CodonFM perplexity constraint."""

from typing import Any

import numpy as np
import pytest
from proto_tools.tools.masked_models.codonfm.shared_data_models import CODONFM_CODON_VOCAB

from proto_language import (
    CodonFMPerplexityConfig,
    codonfm_perplexity_constraint,
    codonfm_perplexity_gradient_backward,
)
from proto_language.constraint.sequence_scoring.codonfm_perplexity_constraint import _CODON_NT
from proto_language.core import Sequence

_DISPATCH = "proto_tools.tools.masked_models.codonfm.codonfm_gradient.ToolInstance.dispatch"
_CONFIG = CodonFMPerplexityConfig(temperature=1.0, device="cpu")


@pytest.fixture
def fake_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mock the CodonFM worker: constant mean NLL 1.5 and gradient ``1000 * codon + column``."""

    def dispatch(toolkit: str, payload: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        grad = payload["compute_gradient"]
        return {
            "results": [
                {
                    "loss": 1.5,
                    "gradient": [[1000.0 * n + c for c in range(64)] for n in range(len(item))] if grad else None,
                    "metrics": {},
                }
                for item in payload["items"]
            ],
            "vocab": CODONFM_CODON_VOCAB,
        }

    monkeypatch.setattr(_DISPATCH, staticmethod(dispatch))


def _one_hot(seq: str) -> Sequence:
    sequence = Sequence(seq, "dna")
    sequence.logits = np.eye(4)[["ACGT".index(c) for c in seq]] * 10.0
    return sequence


@pytest.mark.usefixtures("fake_dispatch")
def test_forward_score_from_tool_output() -> None:
    (result,) = codonfm_perplexity_constraint([(Sequence("ATGGCC", "dna"),)], config=_CONFIG)
    assert result.score == 1.5
    assert result.metadata["codonfm_perplexity"] == pytest.approx(np.exp(1.5))


@pytest.mark.usefixtures("fake_dispatch")
def test_backward_loss_matches_forward_and_gradient_shape() -> None:
    seq = _one_hot("ATGGCCTAA")
    (forward,) = codonfm_perplexity_constraint([(seq,)], config=_CONFIG)
    (backward,) = codonfm_perplexity_gradient_backward([(seq,)], config=_CONFIG)
    assert backward.loss == pytest.approx(forward.score)
    assert backward.gradient[0].shape == (9, 4)
    expected = np.zeros((3, 3, 4))
    for n in range(3):
        for c, codon in enumerate(CODONFM_CODON_VOCAB):
            for p, nt in enumerate(codon):
                expected[n, p, "ACGT".index(nt)] += 1000.0 * n + c
    np.testing.assert_allclose(backward.gradient[0], expected.reshape(9, 4))

    nt_logits = np.random.default_rng(0).normal(size=(3, 4))
    codon_logits = np.einsum("pk,pck->c", nt_logits, _CODON_NT)
    nt_probs = np.exp(nt_logits) / np.exp(nt_logits).sum(axis=1, keepdims=True)
    np.testing.assert_allclose(
        np.exp(codon_logits) / np.exp(codon_logits).sum(), np.einsum("pck,pk->pc", _CODON_NT, nt_probs).prod(axis=0)
    )


def test_non_codon_length_raises() -> None:
    with pytest.raises(ValueError, match="multiple of 3"):
        codonfm_perplexity_constraint([(Sequence("ATGG", "dna"),)], config=_CONFIG)
    with pytest.raises(ValueError, match="multiple of 3"):
        codonfm_perplexity_gradient_backward([(_one_hot("ATGG"),)], config=_CONFIG)
