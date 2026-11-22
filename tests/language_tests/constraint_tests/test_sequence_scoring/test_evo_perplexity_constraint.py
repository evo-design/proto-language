"""Tests for the Evo perplexity constraint."""

from types import SimpleNamespace
from typing import get_args
from unittest.mock import patch

import numpy as np
import pytest
from proto_tools.tools.causal_models.evo2.evo2_score import EVO2_MODEL_CHECKPOINTS
from pydantic import ValidationError

from proto_language import EvoPerplexityConfig, evo_perplexity_constraint
from proto_language.constraint.sequence_scoring.evo_perplexity_constraint import EVO2_SCORING_CHECKPOINTS
from proto_language.core import Sequence

_MODULE = "proto_language.constraint.sequence_scoring.evo_perplexity_constraint"


def _scores(*avg_lls: float) -> SimpleNamespace:
    return SimpleNamespace(
        scores=[{"log_likelihood": 4 * a, "avg_log_likelihood": a, "perplexity": float(np.exp(-a))} for a in avg_lls]
    )


@patch(f"{_MODULE}.run_evo1_score")
@patch(f"{_MODULE}.run_evo2_score")
def test_evo2_batches_and_returns_mean_nll(mock_evo2: object, mock_evo1: object) -> None:
    mock_evo2.return_value = _scores(-1.0, -2.0)

    results = evo_perplexity_constraint(
        [(Sequence("ACGT", "dna"),), (Sequence("GGCC", "dna"),)], config=EvoPerplexityConfig(device="cpu")
    )

    assert mock_evo2.call_args[0][0].sequences == ["ACGT", "GGCC"]
    mock_evo1.assert_not_called()
    assert [r.score for r in results] == [1.0, 2.0]
    assert results[0].metadata["evo_perplexity"] == pytest.approx(np.exp(1.0))


@patch(f"{_MODULE}.run_evo1_score")
def test_evo1_checkpoint_dispatches_to_evo1_in_ppl_mode(mock_evo1: object) -> None:
    mock_evo1.return_value = _scores(-0.5)

    (result,) = evo_perplexity_constraint(
        [(Sequence("ACGT", "dna"),)],
        config=EvoPerplexityConfig(model_checkpoint="evo-1-8k-base", score_mode="ppl", device="cpu"),
    )

    assert mock_evo1.call_args[0][1].model_name == "evo-1-8k-base"
    assert result.score == pytest.approx(np.exp(0.5))


def test_evo2_checkpoints_are_proto_tools_list_without_40b() -> None:
    supported = {c for c in get_args(EVO2_MODEL_CHECKPOINTS) if "40b" not in c}
    assert set(get_args(EVO2_SCORING_CHECKPOINTS)) == supported
    with pytest.raises(ValidationError):
        EvoPerplexityConfig(model_checkpoint="evo2_40b")
