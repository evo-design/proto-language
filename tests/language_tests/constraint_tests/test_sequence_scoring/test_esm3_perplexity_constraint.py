"""Tests for the ESM3 perplexity constraint."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from proto_language import ESM3PerplexityConfig, esm3_perplexity_constraint
from proto_language.core import Sequence

_MODULE = "proto_language.constraint.sequence_scoring.esm3_perplexity_constraint"


@pytest.mark.parametrize("score_mode,expected", [("nll", [0.5, 2.0]), ("ppl", [np.exp(0.5), np.exp(2.0)])])
@patch(f"{_MODULE}.run_esm3_score")
def test_scores_masked_mean_nll_per_sequence(mock_run: object, score_mode: str, expected: list[float]) -> None:
    mock_run.return_value = SimpleNamespace(
        scores=[
            {"log_likelihood": -2.5, "avg_log_likelihood": -0.5, "perplexity": np.exp(0.5)},
            {"log_likelihood": -10.0, "avg_log_likelihood": -2.0, "perplexity": np.exp(2.0)},
        ]
    )

    results = esm3_perplexity_constraint(
        [(Sequence("MKTAY", "protein"),), (Sequence("GGGGG", "protein"),)],
        config=ESM3PerplexityConfig(score_mode=score_mode, batch_size=16, device="cpu"),
    )

    tool_input, tool_config = mock_run.call_args[0]
    assert tool_input.sequences == ["MKTAY", "GGGGG"]
    assert (tool_config.model_checkpoint, tool_config.batch_size, tool_config.device) == ("esm3_sm_open_v1", 16, "cpu")
    assert [r.score for r in results] == pytest.approx(expected)
    assert results[1].metadata["esm3_nll"] == 2.0
    assert results[1].metadata["esm3_perplexity"] == pytest.approx(np.exp(2.0))
