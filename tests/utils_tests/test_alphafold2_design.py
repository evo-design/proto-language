"""Tests for the AF2 hallucination/fixbb adapter: tool choice, term composition and input checks."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from proto_tools import Structure

from proto_language import AlphaFold2DesignStructureConfig, AlphaFold2FixBBStructureConfig
from proto_language.constraint.protein_structure.structure_constraint_config import PAE_MAXIMUM
from proto_language.core import Segment
from proto_language.utils.alphafold2_design import run_af2_design, validate_af2_design_inputs
from tests.helpers.mock_structure import PDL1_PDB


def _output(values: list[float], gradients: list[np.ndarray]) -> SimpleNamespace:
    structure = Structure(structure=PDL1_PDB.read_text(), structure_format="pdb")
    terms = [SimpleNamespace(term_value=v, gradient=g.tolist()) for v, g in zip(values, gradients, strict=True)]
    return SimpleNamespace(
        results=[SimpleNamespace(terms=terms, metrics={"ptm": 0.5, "iptm": 0.0}, structure=structure)]
    )


def test_hallucination_composes_the_weighted_loss_from_raw_terms() -> None:
    """The tool reports pLDDT as the confidence, so its loss is 1 - value and its gradient is negated."""
    rng = np.random.default_rng(0)
    g_plddt, g_con = rng.normal(size=(6, 20)), rng.normal(size=(6, 20))
    with patch("proto_language.utils.alphafold2_design.run_alphafold2_hallucination_gradient") as tool:
        tool.return_value = _output([0.8, 2.0], [g_plddt, g_con])
        evaluation = run_af2_design(
            np.zeros((6, 20)),
            "alphafold2_hallucination",
            AlphaFold2DesignStructureConfig(seed=3),
            {"plddt": 1.0, "con": 0.5},
            temperature=0.7,
            soft=1.0,
            hard=0.0,
            compute_gradient=True,
        )
    tool_input, tool_config = tool.call_args.args
    assert tool_input.temperature == 0.7, "no logit-scale correction: temperature reaches the tool unchanged"
    assert [term.id for term in tool_config.gradient_terms] == ["plddt", "con"]
    assert (tool_config.gradient_terms[1].num_contacts, tool_config.gradient_terms[1].cutoff) == (None, None)
    assert (tool_config.seed, tool_config.compute_gradient) == (3, True)
    assert evaluation.loss == pytest.approx((1 - 0.8) + 0.5 * 2.0)
    assert evaluation.metrics["loss_plddt"] == pytest.approx(0.2)
    assert evaluation.metrics["ptm"] == 0.5
    assert "iptm" not in evaluation.metrics, "a single chain has no interface to report"
    assert evaluation.gradient is not None
    np.testing.assert_allclose(evaluation.gradient, -g_plddt + 0.5 * g_con)


def test_pae_loss_and_gradient_are_rescaled_to_the_structure_pae_scale() -> None:
    """ColabDesign's pae term divides by 31 A; the loss and its gradient are rescaled to PAE_MAXIMUM."""
    rng = np.random.default_rng(1)
    g_pae = rng.normal(size=(6, 20))
    with patch("proto_language.utils.alphafold2_design.run_alphafold2_hallucination_gradient") as tool:
        tool.return_value = _output([0.4], [g_pae])
        evaluation = run_af2_design(
            np.zeros((6, 20)),
            "alphafold2_hallucination",
            AlphaFold2DesignStructureConfig(seed=3),
            {"pae": 2.0},
            temperature=1.0,
            soft=1.0,
            hard=0.0,
            compute_gradient=True,
        )
    rescale = 31.0 / PAE_MAXIMUM
    assert evaluation.metrics["loss_pae"] == pytest.approx(0.4 * rescale)
    assert evaluation.loss == pytest.approx(2.0 * 0.4 * rescale)
    assert evaluation.gradient is not None
    np.testing.assert_allclose(evaluation.gradient, 2.0 * rescale * g_pae)


def test_fixbb_scores_against_the_reference_chain() -> None:
    """The fixbb tool gets the reference structure and chain; contact settings become con selectors."""
    config = AlphaFold2FixBBStructureConfig(
        reference_pdb=PDL1_PDB.read_text(), reference_chain="B", intra_contact_num=3
    )
    length = len(config.reference_structure().get_chain_sequence("B"))
    with patch("proto_language.utils.alphafold2_design.run_alphafold2_fixbb_gradient") as tool:
        tool.return_value = _output([4.0, 1.5], [np.zeros((length, 20))] * 2)
        evaluation = run_af2_design(
            np.zeros((length, 20)),
            "alphafold2_fixbb",
            config,
            {"dgram_cce": 1.0, "con": 0.0},
            temperature=1.0,
            soft=0.0,
            hard=1.0,
            compute_gradient=False,
        )
    tool_input, tool_config = tool.call_args.args
    (candidate,) = tool_input.inputs
    assert candidate.reference_chain == "B"
    assert candidate.reference_pdb.get_chain_ids() == ["A", "B"]
    assert [(term.id, getattr(term, "num_contacts", None)) for term in tool_config.gradient_terms] == [
        ("dgram_cce", None),
        ("con", 3),
    ]
    assert evaluation.loss == pytest.approx(4.0), "zero-weight terms are reported but not summed"
    assert evaluation.metrics["loss_con"] == pytest.approx(1.5)
    assert evaluation.gradient is None


def test_a_key_outside_the_backend_catalog_is_refused_before_the_tool_runs() -> None:
    """The fixbb protocol has no rg term, so asking for it must fail without a GPU call."""
    config = AlphaFold2FixBBStructureConfig(reference_pdb=PDL1_PDB.read_text(), reference_chain="B")
    with (
        patch("proto_language.utils.alphafold2_design.run_alphafold2_fixbb_gradient") as tool,
        pytest.raises(ValueError, match=r"does not compute \['rg'\]"),
    ):
        run_af2_design(
            np.zeros((118, 20)),
            "alphafold2_fixbb",
            config,
            {"rg": 1.0},
            temperature=1.0,
            soft=1.0,
            hard=0.0,
            compute_gradient=True,
        )
    tool.assert_not_called()


def test_inputs_must_be_one_protein_covering_the_reference_chain() -> None:
    """Single-chain backends refuse extra inputs; fixbb refuses a length that differs from its reference."""
    config = AlphaFold2FixBBStructureConfig(reference_pdb=PDL1_PDB.read_text(), reference_chain="B")
    protein = Segment(length=118, sequence_type="protein")
    validate_af2_design_inputs([protein], "alphafold2_fixbb", config)
    with pytest.raises(ValueError, match="designs a single chain; got 2 inputs"):
        validate_af2_design_inputs([protein, protein], "alphafold2_hallucination", AlphaFold2DesignStructureConfig())
    with pytest.raises(ValueError, match=r"reference chain 'B' \(118 residues\); the designed input has 60"):
        validate_af2_design_inputs([Segment(length=60, sequence_type="protein")], "alphafold2_fixbb", config)
