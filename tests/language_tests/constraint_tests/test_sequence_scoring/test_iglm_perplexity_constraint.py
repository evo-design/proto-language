"""Tests for the IgLM perplexity constraint."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from proto_language import IgLMPerplexityConfig, iglm_perplexity_constraint
from proto_language.core import Sequence

_MODULE = "proto_language.constraint.sequence_scoring.iglm_perplexity_constraint"


@patch(f"{_MODULE}.run_iglm_score")
def test_passes_conditioning_and_returns_requested_score(mock_run: object) -> None:
    mock_run.return_value = SimpleNamespace(
        scores=[
            {"log_likelihood": -3.0, "avg_log_likelihood": -0.5},
            {"log_likelihood": -6.0, "avg_log_likelihood": -1.0},
        ]
    )

    results = iglm_perplexity_constraint(
        [(Sequence("EVQLV", "protein"),), (Sequence("DIQMT", "protein"),)],
        config=IgLMPerplexityConfig(chain="light", species="mouse", score_mode="ppl", device="cpu"),
    )

    tool_input = mock_run.call_args[0][0]
    assert tool_input.sequences == ["EVQLV", "DIQMT"]
    assert tool_input.chains == ["light", "light"] and tool_input.species == ["mouse", "mouse"]
    assert [r.score for r in results] == [pytest.approx(np.exp(0.5)), pytest.approx(np.exp(1.0))]
    assert results[1].metadata["iglm_nll"] == 1.0
