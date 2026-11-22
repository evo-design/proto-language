"""Tests for the ProGen perplexity constraint."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from proto_language import ProGenPerplexityConfig, progen_perplexity_constraint
from proto_language.core import Sequence

_MODULE = "proto_language.constraint.sequence_scoring.progen_perplexity_constraint"


def _scores(avg_ll: float, **extra: object) -> SimpleNamespace:
    return SimpleNamespace(scores=[{"log_likelihood": 5 * avg_ll, "avg_log_likelihood": avg_ll, **extra}])


@patch(f"{_MODULE}.run_progen2_score")
def test_progen2_returns_mean_nll(mock_run: object) -> None:
    mock_run.return_value = _scores(-2.0)

    (result,) = progen_perplexity_constraint(
        [(Sequence("MKTAY", "protein"),)], config=ProGenPerplexityConfig(device="cpu")
    )

    assert mock_run.call_args[0][0].sequences == ["MKTAY"]
    assert result.score == 2.0
    assert result.metadata["progen_log_likelihood"] == -10.0


@patch(f"{_MODULE}.run_progen3_score")
def test_progen3_checkpoint_dispatches_and_drops_per_position_metrics(mock_run: object) -> None:
    mock_run.return_value = _scores(-1.0, log_likelihood_pp=[-1.0] * 5)

    (result,) = progen_perplexity_constraint(
        [(Sequence("MKTAY", "protein"),)],
        config=ProGenPerplexityConfig(model_checkpoint="progen3-112m", score_mode="ppl", device="cpu"),
    )

    assert mock_run.call_args[0][1].model_checkpoint == "progen3-112m"
    assert result.score == pytest.approx(np.exp(1.0))
    assert "log_likelihood_pp" not in result.metadata
