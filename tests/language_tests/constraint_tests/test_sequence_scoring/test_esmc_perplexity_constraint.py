"""Tests for the ESM C perplexity constraint."""

from typing import Any, Literal
from unittest.mock import patch

import numpy as np
import pytest

from proto_language import ESMCPerplexityConfig, esmc_perplexity_constraint, esmc_perplexity_gradient_backward
from proto_language.core import Sequence
from proto_language.utils import one_hot_protein_matrix

_DISPATCH = "proto_tools.tools.masked_models.esmc.esmc_gradient.ToolInstance.dispatch"
_VOCAB = list("ACDEFGHIKLMNPQRSTVWY")


def _payload(loss: float, length: int, *, gradient: bool) -> dict[str, Any]:
    """Worker payload as returned by the ESM C backend for one item."""
    item = {"loss": loss, "gradient": [[0.1] * 20] * length if gradient else None, "metrics": {"log_likelihood": -9.0}}
    return {"results": [item], "vocab": _VOCAB}


@pytest.mark.parametrize(("score_mode", "expected"), [("nll", 2.0), ("ppl", np.exp(2.0))])
def test_forward_scores_from_tool_output(score_mode: Literal["nll", "ppl"], expected: float) -> None:
    config = ESMCPerplexityConfig(temperature=1.0, device="cpu", score_mode=score_mode)
    with patch(_DISPATCH, return_value=_payload(2.0, 5, gradient=False)):
        (result,) = esmc_perplexity_constraint([(Sequence("MKTAY", "protein"),)], config=config)

    assert result.score == pytest.approx(expected)
    assert result.metadata["esmc_nll"] == 2.0
    assert result.metadata["esmc_log_likelihood"] == -9.0


@pytest.mark.parametrize(("score_mode", "grad_scale"), [("nll", 1.0), ("ppl", np.exp(2.0))])
def test_backward_loss_matches_forward_on_one_hot(score_mode: Literal["nll", "ppl"], grad_scale: float) -> None:
    config = ESMCPerplexityConfig(temperature=1.0, device="cpu", score_mode=score_mode)
    seq = Sequence("MKTAY", "protein")
    seq.logits = np.array(one_hot_protein_matrix(seq.sequence), dtype=np.float64)
    with patch(_DISPATCH, return_value=_payload(2.0, 5, gradient=False)):
        (forward,) = esmc_perplexity_constraint([(seq,)], config=config)
    with patch(_DISPATCH, return_value=_payload(2.0, 5, gradient=True)):
        (backward,) = esmc_perplexity_gradient_backward([(seq,)], config=config)

    assert backward.loss == pytest.approx(forward.score)
    np.testing.assert_allclose(backward.gradient[0], np.full((5, 20), 0.1 * grad_scale))
