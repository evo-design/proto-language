"""Tests for the DSSP, PyRosetta SAP and pDockQ2 structure constraints (tools mocked)."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from proto_tools import BFactorType, Structure

from proto_language.constraint.protein_structure.structure_developability_constraint import (
    DSSPSecondaryStructureConstraintConfig,
    PDockQ2ConstraintConfig,
    PyRosettaSAPConstraintConfig,
    dssp_secondary_structure_constraint,
    pdockq2_constraint,
    pyrosetta_sap_constraint,
)
from proto_language.core import Sequence
from proto_language.utils import MIN_ENERGY

_MODULE = "proto_language.constraint.protein_structure.structure_developability_constraint"


def _structure(chain_ids="A"):
    """Build a CA-only structure (two residues per chain) with pLDDT B-factors and a PAE matrix."""
    lines = []
    for c, chain in enumerate(chain_ids):
        for r in range(2):
            atom = 2 * c + r + 1
            x = 3.8 * atom
            lines.append(
                f"ATOM  {atom:5d}  CA  ALA {chain}{r + 1:4d}    {x:8.3f}   0.000   0.000  1.00 90.00           C  "
            )
    n = 2 * len(chain_ids)
    return Structure(
        structure="\n".join([*lines, "END"]),
        structure_format="pdb",
        b_factor_type=BFactorType.PLDDT,
        metrics={"pae": [[0.0] * n for _ in range(n)]},
    )


def _predicted(*structures):
    return SimpleNamespace(structures=list(structures))


def test_dssp_scores_mean_range_deviation():
    config = DSSPSecondaryStructureConstraintConfig(min_helix_pct=60.0, max_loop_pct=40.0)
    proposals = [(Sequence("MKTAYIAK", "protein"),), (Sequence("MKTAYIAK", "protein"),)]
    metrics = [
        SimpleNamespace(helix_pct=70.0, sheet_pct=0.0, loop_pct=30.0, chain_id="A"),
        SimpleNamespace(helix_pct=30.0, sheet_pct=0.0, loop_pct=70.0, chain_id="A"),
    ]
    with (
        patch(f"{_MODULE}.predict_structures", return_value=_predicted(_structure(), _structure())),
        patch(f"{_MODULE}.run_dssp_secondary_structure", return_value=SimpleNamespace(results=metrics)),
    ):
        inside, outside = dssp_secondary_structure_constraint(proposals, config)

    assert inside.score == MIN_ENERGY
    # helix (60-30)/60 = 0.5, loop (70-40)/60 = 0.5 -> mean over 3 terms.
    assert outside.score == pytest.approx(1.0 / 3.0)
    assert outside.metadata["helix_pct"] == 30.0


def test_dssp_rejects_inverted_range_and_af2_binder():
    with pytest.raises(ValueError, match="min_helix_pct"):
        DSSPSecondaryStructureConstraintConfig(min_helix_pct=80.0, max_helix_pct=20.0)
    with pytest.raises(ValueError, match="alphafold2_binder"):
        DSSPSecondaryStructureConstraintConfig(
            structure_tool="alphafold2_binder", alphafold2_binder_config={"target_pdb": "x.pdb"}
        )


@pytest.mark.parametrize("sap,expected", [(10.0, 0.25), (80.0, 1.0)])
def test_sap_clipped_linear_score(sap, expected):
    config = PyRosettaSAPConstraintConfig(max_sap_score=40.0)
    with (
        patch(f"{_MODULE}.predict_structures", return_value=_predicted(_structure())),
        patch(
            f"{_MODULE}.run_pyrosetta_sap",
            return_value=SimpleNamespace(results=[SimpleNamespace(sap_score=sap)]),
        ),
    ):
        [result] = pyrosetta_sap_constraint([(Sequence("MKTAYIAK", "protein"),)], config)

    assert result.score == pytest.approx(expected)
    assert result.metadata["sap_score"] == sap


def test_pdockq2_enables_pae_and_uses_first_chain_as_binder():
    config = PDockQ2ConstraintConfig(structure_tool="boltz2")
    proposals = [(Sequence("MKTAYIAK", "protein"), Sequence("GSGSGSGS", "protein"), Sequence("AAAA", "protein"))]
    with (
        patch(f"{_MODULE}.predict_structures", return_value=_predicted(_structure("ABC"))) as mock_predict,
        patch(
            f"{_MODULE}.run_pdockq2", return_value=SimpleNamespace(metrics=SimpleNamespace(pdockq2=0.7))
        ) as mock_score,
    ):
        [result] = pdockq2_constraint(proposals, config)

    assert mock_predict.call_args[0][2].include_pae_matrix is True
    pdockq2_input = mock_score.call_args[0][0]
    assert pdockq2_input.binder_chain.chain == "A"
    assert list(pdockq2_input.target_chains.chains) == ["B", "C"]
    assert result.score == pytest.approx(0.3)
    assert len(result.structures) == 3


def test_pdockq2_requires_multiple_chains():
    with pytest.raises(ValueError, match="at least two"):
        pdockq2_constraint([(Sequence("MKTAYIAK", "protein"),)], PDockQ2ConstraintConfig())
