"""Tests for the AF2 binder adapter's template redesign and design-position loss mapping."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from proto_tools import Structure

from proto_language import AlphaFold2BinderStructureConfig
from proto_language.utils.alphafold2_binder import _af2_binder_terms, _framework_penalty, run_af2_binder
from proto_language.utils.sequence_matrices import one_hot_protein_matrix
from tests.helpers.mock_structure import PDL1_PDB


def _redesign(**update: object) -> AlphaFold2BinderStructureConfig:
    fields: dict[str, object] = {
        "target_pdb": PDL1_PDB.read_text(),
        "target_chains": ["A"],
        "binder_chain": "B",
        "design_positions": [1, 2, 3],
        "framework_contact_offset": 1.0,
        "pae_pair_with_all": True,
        "penalize_design_secondary_structure": True,
        "inter_contact_num": 10,
        "inter_contact_cutoff": 20.0,
        **update,
    }
    return AlphaFold2BinderStructureConfig(**fields)


def _output(values: list[float], length: int, gradients: list[np.ndarray] | None = None) -> SimpleNamespace:
    structure = Structure(structure=PDL1_PDB.read_text(), structure_format="pdb")
    grads = gradients or [np.zeros((length, 20)) for _ in values]
    terms = [SimpleNamespace(term_value=v, gradient=g.tolist()) for v, g in zip(values, grads, strict=True)]
    return SimpleNamespace(results=[SimpleNamespace(terms=terms, metrics={}, structure=structure)])


def test_design_options_select_their_terms() -> None:
    """Designed-position pLDDT, out-of-range helix/strand, and i_con split into designed and framework."""
    config = _redesign()
    (iplddt,) = _af2_binder_terms("iplddt", config, 6)
    assert (iplddt.id, iplddt.positions) == ("plddt", [2, 3, 4])
    (helix,) = _af2_binder_terms("helix", config, 6)
    assert (helix.positions, helix.form) == ([2, 3, 4], "out_of_range")
    (strand,) = _af2_binder_terms("beta_strand", config, 6)
    assert (strand.positions, strand.form, strand.top_k) == ([1, 2, 3, 4, 5], "out_of_range", 1)
    assert _af2_binder_terms("pae", config, 6)[0].pair_with_all is True
    assert _af2_binder_terms("ipae", config, 6)[0].positions == [2, 3, 4]
    assert _af2_binder_terms("dgram_cce", config, 6)[0].positions == [1, 5, 6]
    cdr, framework = _af2_binder_terms("i_con", config, 6)
    assert (cdr.id, cdr.positions, cdr.num_contacts, cdr.cutoff) == ("i_con", [2, 3, 4], 10, 20.0)
    assert (framework.id, framework.framework_positions) == ("fw_i_con", [1, 5, 6])


def test_dgram_cce_needs_a_template() -> None:
    """Distogram CCE compares against the binder template, so de novo design rejects it."""
    with pytest.raises(ValueError, match="binder_chain"):
        _af2_binder_terms("dgram_cce", _redesign(binder_chain=None, design_positions=None), 6)


@pytest.mark.parametrize("fw_i_con", [3.0, 0.5])
def test_framework_penalty_gradient_matches_finite_differences(fw_i_con: float) -> None:
    """The chain rule through i_con**2 / max(fw_i_con - offset, 1e-8), including the floor."""
    rng = np.random.default_rng(0)
    gi, gf = rng.normal(size=(4, 20)), rng.normal(size=(4, 20))
    direction = rng.normal(size=(4, 20))
    _, gradient = _framework_penalty(2.0, fw_i_con, 1.0, gi, gf)
    assert gradient is not None
    step = 1e-6
    i_step, f_step = float((gi * direction).sum()) * step, float((gf * direction).sum()) * step
    up, _ = _framework_penalty(2.0 + i_step, fw_i_con + f_step, 1.0, None, None)
    down, _ = _framework_penalty(2.0 - i_step, fw_i_con - f_step, 1.0, None, None)
    assert float((gradient * direction).sum()) == pytest.approx((up - down) / (2 * step), rel=1e-4)


def test_redesign_composes_the_framework_penalty_and_biases_the_framework() -> None:
    """One redesign call; i_con comes back as the penalty and the framework logits carry the bias."""
    config = _redesign(bias_redesign=10.0)
    template = Structure(structure=PDL1_PDB.read_text(), structure_format="pdb").get_chain_sequence("B")
    length = len(template)
    logits = np.zeros((length, 20))
    with patch("proto_language.utils.alphafold2_binder.run_alphafold2_binder_redesign_gradient") as tool:
        tool.return_value = _output([0.8, 2.0, 3.0], length)
        evaluation = run_af2_binder(
            logits,
            config,
            {"plddt": 1.0, "i_con": 0.5},
            temperature=1.0,
            soft=1.0,
            hard=0.0,
            compute_gradient=True,
        )
    tool_input, tool_config = tool.call_args[0]
    assert [term.id for term in tool_config.gradient_terms] == ["plddt", "i_con", "fw_i_con"]
    assert not isinstance(tool_input.inputs[0].logits, list), "biased logits must be validated, not raw"
    sent = np.asarray(tool_input.inputs[0].logits.root)
    expected = 10.0 * np.asarray(one_hot_protein_matrix(template))
    expected[[1, 2, 3]] = 0.0
    np.testing.assert_allclose(sent, expected)
    assert evaluation.metrics["i_con"] == pytest.approx(2.0**2 / (3.0 - 1.0))
    assert evaluation.loss == pytest.approx((1 - 0.8) + 0.5 * 2.0)
