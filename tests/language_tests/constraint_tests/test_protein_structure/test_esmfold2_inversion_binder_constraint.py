"""Tests for the ESMFold2 inversion binder constraint (mocked tool)."""

from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
from proto_tools import ESMFold2BinderGradientOutput, ESMFold2BinderGradientResult, ESMFold2BinderTermGradient
from proto_tools.tools.structure_prediction.esmfold2.inversion_terms import basis_metadata
from proto_tools.utils import PROTEIN_AMINO_ACIDS

from proto_language import (
    ESMFold2InversionBinderConfig,
    esmfold2_inversion_binder_constraint,
    esmfold2_inversion_binder_gradient_backward,
)
from proto_language.core import Sequence
from proto_language.utils import one_hot_protein_matrix

_MODULE = "proto_language.constraint.protein_structure.esmfold2_inversion_binder_constraint"
_TARGET = "MKTAYIAKQR"
_VALUES = {"inter_contact": 2.0, "intra_contact": 3.0, "globularity": 5.0, "plm_nll": 7.0}


def _fake_tool(inputs: Any, config: Any) -> ESMFold2BinderGradientOutput:
    """Return each term's value and a constant gradient equal to that value."""
    results = []
    for candidate in inputs.inputs:
        shape = np.asarray(candidate.logits.root).shape
        basis = basis_metadata(
            [candidate.logits.root], candidate.alphabet, inputs.temperature, config.soft, config.hard
        )
        terms = [
            ESMFold2BinderTermGradient(
                term=term,
                term_value=_VALUES[term.id],
                gradient=np.full(shape, _VALUES[term.id]).tolist() if config.compute_gradient else None,
                metadata=basis,
            )
            for term in config.gradient_terms
        ]
        results.append(ESMFold2BinderGradientResult(terms=terms, metrics={}))
    return ESMFold2BinderGradientOutput(results=results, vocab=list(PROTEIN_AMINO_ACIDS))


def _binder(sequence: str = "ACDEFGHIK") -> Sequence:
    seq = Sequence(sequence, "protein")
    seq.logits = np.asarray(one_hot_protein_matrix(sequence))
    return seq


def test_backward_composes_requested_terms_with_weights() -> None:
    config = ESMFold2InversionBinderConfig(target_sequence=_TARGET, term_weights={"inter_contact": 2.0, "plm_nll": 0.5})
    with patch(f"{_MODULE}.run_esmfold2_inversion_binder_gradient", side_effect=_fake_tool) as mock_run:
        outputs = esmfold2_inversion_binder_gradient_backward([(_binder(),), (_binder("WYV"),)], config=config)
    _, tool_config = mock_run.call_args[0]
    assert [term.id for term in tool_config.gradient_terms] == ["inter_contact", "plm_nll"]
    expected = 2.0 * 2.0 + 0.5 * 7.0
    assert [out.loss for out in outputs] == pytest.approx([expected, expected])
    assert [out.gradient[0].shape for out in outputs] == [(9, 20), (3, 20)]
    np.testing.assert_allclose(outputs[0].gradient[0], expected)


def test_forward_equals_backward_loss_on_one_hot() -> None:
    config = ESMFold2InversionBinderConfig(target_sequence=_TARGET)
    with patch(f"{_MODULE}.run_esmfold2_inversion_binder_gradient", side_effect=_fake_tool):
        (forward,) = esmfold2_inversion_binder_constraint([(_binder(),)], config)
        (backward,) = esmfold2_inversion_binder_gradient_backward([(_binder(),)], config=config)
    assert forward.score == pytest.approx(backward.loss) == pytest.approx(10.0)
    assert forward.metadata["globularity"] == 5.0


@pytest.mark.parametrize(
    "kwargs",
    [{"term_weights": {"critic": 1.0}}, {"term_weights": {"epitope": 1.0}}, {"term_weights": {}}],
)
def test_invalid_term_selection_raises(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        ESMFold2InversionBinderConfig(target_sequence=_TARGET, **kwargs)
