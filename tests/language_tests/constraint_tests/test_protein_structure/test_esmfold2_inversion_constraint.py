"""Tests for the single-chain ESMFold2 inversion constraint (mocked tool)."""

from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
from proto_tools import ESMFold2ChainTermGradient, ESMFold2InversionGradientOutput, ESMFold2InversionGradientResult
from proto_tools.tools.structure_prediction.esmfold2.inversion_terms import basis_metadata
from proto_tools.utils import PROTEIN_AMINO_ACIDS

from proto_language import ESMFold2InversionConfig, esmfold2_inversion_constraint, esmfold2_inversion_gradient_backward
from proto_language.core import Constraint, Segment, Sequence
from proto_language.utils import one_hot_protein_matrix

_MODULE = "proto_language.constraint.protein_structure.esmfold2_inversion_binder_constraint"
_VALUES = {"intra_contact": 3.0, "globularity": 5.0, "plm_nll": 7.0}


def _fake_tool(inputs: Any, config: Any) -> ESMFold2InversionGradientOutput:
    """Return each term's value and a constant gradient equal to that value."""
    results = []
    for candidate in inputs.inputs:
        (chain,) = candidate.chains
        shape = np.asarray(chain.logits.root).shape
        basis = basis_metadata([chain.logits.root], chain.alphabet, inputs.temperature, config.soft, config.hard)
        terms = [
            ESMFold2ChainTermGradient(
                term=term,
                term_value=_VALUES[term.id],
                gradient=np.full(shape, _VALUES[term.id]).tolist() if config.compute_gradient else None,
                metadata=basis,
            )
            for term in config.gradient_terms
        ]
        results.append(ESMFold2InversionGradientResult(terms=terms, chain_rows={"A": [0, shape[0]]}, metrics={}))
    return ESMFold2InversionGradientOutput(results=results, vocab=list(PROTEIN_AMINO_ACIDS))


def _protein(sequence: str = "ACDEFGHIK") -> Sequence:
    seq = Sequence(sequence, "protein")
    seq.logits = np.asarray(one_hot_protein_matrix(sequence))
    return seq


def test_backward_composes_requested_terms_with_weights() -> None:
    config = ESMFold2InversionConfig(term_weights={"globularity": 2.0, "plm_nll": 0.5})
    with patch(f"{_MODULE}.run_esmfold2_inversion_gradient", side_effect=_fake_tool) as mock_run:
        outputs = esmfold2_inversion_gradient_backward([(_protein(),), (_protein("WYV"),)], config=config)
    _, tool_config = mock_run.call_args[0]
    assert [term.id for term in tool_config.gradient_terms] == ["globularity", "plm_nll"]
    expected = 2.0 * 5.0 + 0.5 * 7.0
    assert [out.loss for out in outputs] == pytest.approx([expected, expected])
    assert [out.gradient[0].shape for out in outputs] == [(9, 20), (3, 20)]
    np.testing.assert_allclose(outputs[0].gradient[0], expected)


def test_forward_equals_backward_loss_on_one_hot() -> None:
    config = ESMFold2InversionConfig()
    segment = Segment(sequence=_protein().sequence, sequence_type="protein")
    segment.proposal_sequences = [_protein()]
    constraint = Constraint(inputs=[segment], function=esmfold2_inversion_constraint, function_config=config)
    with patch(f"{_MODULE}.run_esmfold2_inversion_gradient", side_effect=_fake_tool):
        (forward,) = esmfold2_inversion_constraint([(_protein(),)], config)
        (backward,) = esmfold2_inversion_gradient_backward([(_protein(),)], config=config)
        # Through Constraint.evaluate, which rejects raw scores unless the constraint allows them.
        assert constraint.evaluate() == [pytest.approx(8.0)]
    assert forward.score == pytest.approx(backward.loss) == pytest.approx(8.0)
    assert forward.metadata["globularity"] == 5.0
