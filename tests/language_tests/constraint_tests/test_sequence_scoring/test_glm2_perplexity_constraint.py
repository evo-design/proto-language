"""Tests for the gLM2/Minerva perplexity constraint."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from proto_language import GLM2PerplexityConfig, glm2_perplexity_constraint, glm2_perplexity_gradient_backward
from proto_language.core import Sequence

_MODULE = "proto_language.constraint.sequence_scoring.glm2_perplexity_constraint"


def _tool(nll: float, length: int) -> object:
    """Return a fake gradient tool whose gradient is column index per mixed-vocab entry."""

    def run(tool_input: object, tool_config: object) -> SimpleNamespace:
        gradient = None
        if tool_config.compute_gradient:
            gradient = np.tile(np.arange(24, dtype=float), (length + 1, 1)).tolist()
        term = SimpleNamespace(term_value=nll, gradient=gradient)
        return SimpleNamespace(results=[SimpleNamespace(terms=[term], metrics={"avg_log_likelihood": -nll})])

    return run


@pytest.mark.parametrize("use_ste", [True, False])
@patch(f"{_MODULE}.run_glm2_gradient")
def test_backward_loss_matches_forward_on_one_hot_and_slices_protein_gradient(mock_run: object, use_ste: bool) -> None:
    mock_run.side_effect = _tool(1.5, 3)
    seq = Sequence("MKT", "protein")
    seq.logits = np.eye(20)[[10, 8, 16]]
    config = GLM2PerplexityConfig(temperature=1.0, use_ste=use_ste, device="cpu")

    (forward,) = glm2_perplexity_constraint([(seq,)], config=config)
    forward_candidate, forward_config = mock_run.call_args[0]
    forward_candidate = forward_candidate.inputs[0]
    (backward,) = glm2_perplexity_gradient_backward([(seq,)], config=config)
    backward_candidate, backward_config = mock_run.call_args[0]
    backward_candidate = backward_candidate.inputs[0]

    # Forward scoring is always hard one-hot so it matches the discrete score; only the
    # backward pass follows use_ste.
    assert forward_config.hard == 1.0
    assert backward_config.hard == (1.0 if use_ste else 0.0)
    assert forward.score == backward.loss == 1.5
    assert forward_candidate.sequence == backward_candidate.sequence == "+MKT"
    assert forward_candidate.logits.root == backward_candidate.logits.root
    np.testing.assert_array_equal(backward.gradient[0], np.tile(np.arange(20.0), (3, 1)))


@patch(f"{_MODULE}.run_minerva_gradient")
def test_minerva_dna_maps_to_dna_columns_with_ppl_scaling(mock_run: object) -> None:
    mock_run.side_effect = _tool(0.5, 4)
    seq = Sequence("ACGT", "dna")
    seq.logits = np.eye(4)
    config = GLM2PerplexityConfig(
        model_checkpoint="gbrixi/minerva-mlm", temperature=1.0, score_mode="ppl", logit_scale=2.0, device="cpu"
    )

    (result,) = glm2_perplexity_gradient_backward([(seq,)], config=config)

    candidate = mock_run.call_args[0][0].inputs[0]
    assert candidate.sequence == "+acgt"
    assert np.array(candidate.logits.root)[1, 20] == 2.0
    assert result.loss == pytest.approx(np.exp(0.5))
    np.testing.assert_allclose(result.gradient[0][0], np.arange(20.0, 24.0) * 2.0 * np.exp(0.5))


@pytest.mark.parametrize(("sequence", "sequence_type", "invalid"), [("MKX", "protein", "'X'"), ("ACGN", "dna", "'N'")])
@patch(f"{_MODULE}.run_glm2_gradient")
def test_forward_rejects_symbols_outside_the_alphabet(
    mock_run: object, sequence: str, sequence_type: str, invalid: str
) -> None:
    config = GLM2PerplexityConfig(temperature=1.0, device="cpu")

    with pytest.raises(ValueError, match=rf"cannot score {sequence_type} symbols \[{invalid}\]"):
        glm2_perplexity_constraint([(Sequence(sequence, sequence_type),)], config=config)
    mock_run.assert_not_called()


@patch(f"{_MODULE}.run_glm2_gradient")
def test_proposals_share_one_tool_call(mock_run: object) -> None:
    """The whole population goes to the tool in one call; results come back per proposal, in order."""

    def run(tool_input: object, tool_config: object) -> SimpleNamespace:
        results = []
        for candidate in tool_input.inputs:
            length = len(candidate.sequence)  # "+" plus the residues
            term = SimpleNamespace(term_value=float(length), gradient=np.ones((length, 24)).tolist())
            results.append(SimpleNamespace(terms=[term], metrics={}))
        return SimpleNamespace(results=results)

    mock_run.side_effect = run
    seqs = [Sequence("MK", "protein"), Sequence("MKTW", "protein")]
    for seq in seqs:
        seq.logits = np.eye(20)[[0] * len(seq)]
    config = GLM2PerplexityConfig(temperature=1.0, device="cpu")

    forward = glm2_perplexity_constraint([(seq,) for seq in seqs], config=config)
    backward = glm2_perplexity_gradient_backward([(seq,) for seq in seqs], config=config)

    assert mock_run.call_count == 2  # one forward call and one backward call, not one per proposal
    assert [c.sequence for c in mock_run.call_args[0][0].inputs] == ["+MK", "+MKTW"]
    assert [out.score for out in forward] == [out.loss for out in backward] == [3.0, 5.0]
    assert [out.gradient[0].shape for out in backward] == [(2, 20), (4, 20)]
