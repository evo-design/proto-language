"""Tests for the ESMFold2 inversion constraints: binder, single-chain and distogram iPTM (mocked tools)."""

from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
from proto_tools import (
    ESMFold2BinderGradientConfig,
    ESMFold2BinderGradientOutput,
    ESMFold2BinderGradientResult,
    ESMFold2BinderTermGradient,
    ESMFold2ChainTermGradient,
    ESMFold2InversionGradientOutput,
    ESMFold2InversionGradientResult,
)
from proto_tools.tools.structure_prediction.esmfold2.inversion_terms import basis_metadata
from proto_tools.utils import PROTEIN_AMINO_ACIDS

from proto_language import (
    ESMFold2DistogramIptmConfig,
    ESMFold2InversionBinderConfig,
    ESMFold2InversionConfig,
    esmfold2_distogram_iptm_constraint,
    esmfold2_inversion_binder_constraint,
    esmfold2_inversion_binder_gradient_backward,
    esmfold2_inversion_constraint,
    esmfold2_inversion_gradient_backward,
)
from proto_language.core import Constraint, Segment, Sequence
from proto_language.utils import one_hot_protein_matrix

_MODULE = "proto_language.constraint.protein_structure.esmfold2_inversion_binder_constraint"
_TARGET = "MKTAYIAKQR"
_VALUES = {"inter_contact": 2.0, "intra_contact": 3.0, "globularity": 5.0, "plm_nll": 7.0}
_CHAIN_VALUES = {"intra_contact": 3.0, "globularity": 5.0, "plm_nll": 7.0}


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


def _protein(sequence: str = "ACDEFGHIK") -> Sequence:
    seq = Sequence(sequence, "protein")
    seq.logits = np.asarray(one_hot_protein_matrix(sequence))
    return seq


def test_backward_forwards_the_schedule_and_composes_weighted_terms() -> None:
    config = ESMFold2InversionBinderConfig(
        target_sequence=_TARGET, target_hotspot_ids=["T3"], term_weights={"inter_contact": 2.0, "plm_nll": 0.5}
    )
    with patch(f"{_MODULE}.run_esmfold2_inversion_binder_gradient", side_effect=_fake_tool) as mock_run:
        outputs = esmfold2_inversion_binder_gradient_backward(
            [(_protein(),), (_protein("WYV"),)], config=config, temperature=0.3, soft=0.7, hard=0.2
        )
    tool_input, tool_config = mock_run.call_args[0]
    assert (tool_input.temperature, tool_config.soft, tool_config.hard) == (0.3, 0.7, 0.2)
    assert tool_config.compute_gradient is True
    assert [candidate.target_hotspot_ids for candidate in tool_input.inputs] == [["T3"], ["T3"]]
    assert [term.id for term in tool_config.gradient_terms] == ["inter_contact", "plm_nll"]
    expected = 2.0 * 2.0 + 0.5 * 7.0
    assert [out.loss for out in outputs] == pytest.approx([expected, expected])
    assert [out.gradient[0].shape for out in outputs] == [(9, 20), (3, 20)]
    np.testing.assert_allclose(outputs[0].gradient[0], expected)


def test_forward_scores_the_one_hot_sequence_without_gradients() -> None:
    config = ESMFold2InversionBinderConfig(target_sequence=_TARGET, target_hotspot_ids=["T3"], seed=5)
    with patch(f"{_MODULE}.run_esmfold2_inversion_binder_gradient", side_effect=_fake_tool) as mock_run:
        (forward,) = esmfold2_inversion_binder_constraint([(_protein(),)], config)
    tool_input, tool_config = mock_run.call_args[0]
    assert (tool_config.soft, tool_config.hard, tool_config.compute_gradient) == (1.0, 1.0, False)
    assert tool_input.inputs[0].target_hotspot_ids == ["T3"]
    assert tool_config.seed == 5
    assert tool_config.model_checkpoint == "esmfold2-experimental-fast"
    assert tool_config.plm_passes == ESMFold2BinderGradientConfig().plm_passes
    assert forward.score == pytest.approx(10.0)  # the tool's default terms at weight 1: 2 + 3 + 5
    assert forward.metadata["globularity"] == 5.0


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"term_weights": {"critic": 1.0}}, "unknown ESMFold2 terms"),
        ({"term_weights": {"epitope": 1.0}}, "requires target_hotspot_ids"),
        ({"term_weights": {}}, "at least 1 item"),
        ({"term_weights": {"inter_contact": -1.0}}, "finite and non-negative"),
        ({"term_weights": {"inter_contact": float("nan")}}, "finite and non-negative"),
        ({"term_weights": {"inter_contact": float("inf")}}, "finite and non-negative"),
        ({"model_checkpoint": "esmfold2"}, "inter_contact term needs a distogram"),
        ({"model_checkpoint": "esmfold2-fast"}, "inter_contact term needs a distogram"),
    ],
)
def test_invalid_binder_config_raises(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        ESMFold2InversionBinderConfig(target_sequence=_TARGET, **kwargs)


def test_production_heads_are_accepted_without_interface_terms() -> None:
    binder = ESMFold2InversionBinderConfig(
        target_sequence=_TARGET, model_checkpoint="esmfold2", term_weights={"intra_contact": 1.0, "globularity": 0.0}
    )
    chain = ESMFold2InversionConfig(model_checkpoint="esmfold2-fast")
    assert (binder.model_checkpoint, chain.model_checkpoint) == ("esmfold2", "esmfold2-fast")


def test_program_seed_reaches_the_tool_in_both_modes() -> None:
    config = ESMFold2InversionBinderConfig(target_sequence=_TARGET)
    segment = Segment(sequence=_protein().sequence, sequence_type="protein")
    segment.proposal_sequences = [_protein()]
    constraint = Constraint(
        inputs=[segment],
        function=esmfold2_inversion_binder_constraint,
        function_config=config,
        backward=esmfold2_inversion_binder_gradient_backward,
        backward_config=config.model_copy(),
    )
    constraint._set_program_seed(7)
    with patch(f"{_MODULE}.run_esmfold2_inversion_binder_gradient", side_effect=_fake_tool) as mock_run:
        constraint.evaluate()
        constraint.compute_gradient()
        constraint.compute_gradient()  # the next step draws new dropout and masks
        constraint._set_program_seed(7)  # a new stage replays from the base seed
        constraint.compute_gradient()
    assert [call.args[1].seed for call in mock_run.call_args_list] == [7, 7, 8, 7]
    assert [call.args[1].compute_gradient for call in mock_run.call_args_list] == [False, True, True, True]


def _fake_tool_with_proxy(inputs: Any, config: Any) -> ESMFold2BinderGradientOutput:
    """The fake tool, with the fold's distogram iPTM proxy in each result's metrics."""
    output = _fake_tool(inputs, config)
    for result in output.results:
        result.metrics = {"distogram_iptm_proxy": 0.3}
    return output


def test_forward_metadata_carries_the_distogram_iptm_proxy() -> None:
    config = ESMFold2InversionBinderConfig(target_sequence=_TARGET)
    with patch(f"{_MODULE}.run_esmfold2_inversion_binder_gradient", side_effect=_fake_tool_with_proxy):
        (forward,) = esmfold2_inversion_binder_constraint([(_protein(),)], config)
    assert forward.metadata["distogram_iptm_proxy"] == pytest.approx(0.3)


def test_distogram_iptm_constraint_scores_one_minus_the_proxy_without_gradients() -> None:
    config = ESMFold2DistogramIptmConfig(target_sequence=_TARGET, seed=11)
    with patch(f"{_MODULE}.run_esmfold2_inversion_binder_gradient", side_effect=_fake_tool_with_proxy) as mock_run:
        outputs = esmfold2_distogram_iptm_constraint(
            [(Sequence("ACDEF", "protein"),), (Sequence("WY", "protein"),)], config
        )
    tool_input, tool_config = mock_run.call_args[0]
    assert (tool_config.compute_gradient, tool_config.seed) == (False, 11)
    assert tool_config.model_checkpoint == "esmfold2-experimental-fast"
    assert [candidate.target_sequence for candidate in tool_input.inputs] == [_TARGET, _TARGET]
    assert [out.score for out in outputs] == pytest.approx([0.7, 0.7])
    assert outputs[0].metadata == {"distogram_iptm_proxy": pytest.approx(0.3)}


@pytest.mark.parametrize("checkpoint", ["esmfold2", "esmfold2-fast"])
def test_distogram_iptm_rejects_production_heads(checkpoint: str) -> None:
    with pytest.raises(ValueError, match="distogram iPTM proxy needs a distogram"):
        ESMFold2DistogramIptmConfig(target_sequence=_TARGET, model_checkpoint=checkpoint)


# Single-chain inversion


def _fake_chain_tool(inputs: Any, config: Any) -> ESMFold2InversionGradientOutput:
    """Return each term's value and a constant gradient equal to that value."""
    results = []
    for candidate in inputs.inputs:
        (chain,) = candidate.chains
        shape = np.asarray(chain.logits.root).shape
        basis = basis_metadata([chain.logits.root], chain.alphabet, inputs.temperature, config.soft, config.hard)
        terms = [
            ESMFold2ChainTermGradient(
                term=term,
                term_value=_CHAIN_VALUES[term.id],
                gradient=np.full(shape, _CHAIN_VALUES[term.id]).tolist() if config.compute_gradient else None,
                metadata=basis,
            )
            for term in config.gradient_terms
        ]
        results.append(ESMFold2InversionGradientResult(terms=terms, chain_rows={"A": [0, shape[0]]}, metrics={}))
    return ESMFold2InversionGradientOutput(results=results, vocab=list(PROTEIN_AMINO_ACIDS))


def test_single_chain_backward_forwards_the_schedule_and_composes_weighted_terms() -> None:
    config = ESMFold2InversionConfig(term_weights={"globularity": 2.0, "plm_nll": 0.5}, seed=3)
    with patch(f"{_MODULE}.run_esmfold2_inversion_gradient", side_effect=_fake_chain_tool) as mock_run:
        outputs = esmfold2_inversion_gradient_backward(
            [(_protein(),), (_protein("WYV"),)], config=config, temperature=0.3, soft=0.7, hard=0.2
        )
    tool_input, tool_config = mock_run.call_args[0]
    assert (tool_input.temperature, tool_config.soft, tool_config.hard) == (0.3, 0.7, 0.2)
    assert (tool_config.compute_gradient, tool_config.seed) == (True, 3)
    assert [term.id for term in tool_config.gradient_terms] == ["globularity", "plm_nll"]
    expected = 2.0 * 5.0 + 0.5 * 7.0
    assert [out.loss for out in outputs] == pytest.approx([expected, expected])
    assert [out.gradient[0].shape for out in outputs] == [(9, 20), (3, 20)]
    np.testing.assert_allclose(outputs[0].gradient[0], expected)


def test_single_chain_forward_scores_the_one_hot_sequence_through_constraint() -> None:
    config = ESMFold2InversionConfig()
    segment = Segment(sequence=_protein().sequence, sequence_type="protein")
    segment.proposal_sequences = [_protein()]
    constraint = Constraint(inputs=[segment], function=esmfold2_inversion_constraint, function_config=config)
    with patch(f"{_MODULE}.run_esmfold2_inversion_gradient", side_effect=_fake_chain_tool) as mock_run:
        # Through Constraint.evaluate, which rejects raw scores unless the constraint allows them.
        assert constraint.evaluate() == [pytest.approx(8.0)]  # the tool's default terms at weight 1: 3 + 5
    tool_input, tool_config = mock_run.call_args[0]
    assert (tool_config.soft, tool_config.hard, tool_config.compute_gradient) == (1.0, 1.0, False)
    assert [chain.chain_id for chain in tool_input.inputs[0].chains] == ["A"]
