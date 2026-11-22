"""Tests for the DSSP, PyRosetta SAP and pDockQ2 structure constraints (scoring tools mocked)."""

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


def _carrier(chain_ids="A"):
    """A proposal 1-tuple whose sequence carries an attached structure."""
    return (Sequence("MKTAYIAK", "protein", structure=_structure(chain_ids)),)


def test_dssp_scores_mean_range_deviation():
    config = DSSPSecondaryStructureConstraintConfig(chain="A", min_helix_pct=60.0, max_loop_pct=40.0)
    metrics = [
        SimpleNamespace(helix_pct=70.0, sheet_pct=0.0, loop_pct=30.0, chain_id="A"),
        SimpleNamespace(helix_pct=30.0, sheet_pct=0.0, loop_pct=70.0, chain_id="A"),
    ]
    with patch(f"{_MODULE}.run_dssp_secondary_structure", return_value=SimpleNamespace(results=metrics)) as mock:
        inside, outside = dssp_secondary_structure_constraint([_carrier(), _carrier()], config)

    assert mock.call_args[0][0].inputs[0].chain.chain == "A"
    assert inside.score == MIN_ENERGY
    # helix (60-30)/60 = 0.5, loop (70-40)/60 = 0.5 -> mean over 3 terms.
    assert outside.score == pytest.approx(1.0 / 3.0)
    assert outside.metadata["helix_pct"] == 30.0


def test_dssp_rejects_inverted_range():
    with pytest.raises(ValueError, match="min_sheet_pct must be <= max_sheet_pct"):
        DSSPSecondaryStructureConstraintConfig(min_sheet_pct=50.0, max_sheet_pct=10.0)


@pytest.mark.parametrize("chain,scored,sap,expected", [(None, "A", 10.0, 0.25), ("B", "B", 80.0, 1.0)])
def test_sap_scores_one_chain_cut_from_attached_complex(chain, scored, sap, expected):
    config = PyRosettaSAPConstraintConfig(chain=chain, max_sap_score=40.0)
    with patch(
        f"{_MODULE}.run_pyrosetta_sap", return_value=SimpleNamespace(results=[SimpleNamespace(sap_score=sap)])
    ) as mock:
        [result] = pyrosetta_sap_constraint([_carrier("AB")], config)

    # PyRosetta sees only the scored chain, so the partner adds no burial context.
    sap_input = mock.call_args[0][0].inputs[0]
    assert sap_input.structure.get_chain_ids() == [scored]
    assert sap_input.chains_to_score is None
    assert result.score == pytest.approx(expected)
    assert result.metadata == {"sap_score": sap, "sap_chain": scored}


@pytest.mark.parametrize(
    "config,binder,targets",
    [
        (PDockQ2ConstraintConfig(), "A", ["B", "C"]),
        (PDockQ2ConstraintConfig(target_chains=["C"]), "A", ["C"]),
        # The default binder skips listed targets instead of colliding with them.
        (PDockQ2ConstraintConfig(target_chains=["A"]), "B", ["A"]),
    ],
)
def test_pdockq2_resolves_binder_and_target_chains(config, binder, targets):
    with patch(
        f"{_MODULE}.run_pdockq2", return_value=SimpleNamespace(metrics=SimpleNamespace(pdockq2=0.7))
    ) as mock_score:
        [result] = pdockq2_constraint([_carrier("ABC")], config)

    pdockq2_input = mock_score.call_args[0][0]
    assert pdockq2_input.binder_chain.chain == binder
    assert list(pdockq2_input.target_chains.chains) == targets
    assert result.score == pytest.approx(0.3)
    assert result.metadata == {"pdockq2": 0.7, "binder_chain": binder, "target_chains": targets}
    assert not result.structures


@pytest.mark.parametrize(
    "chain_ids,config,match",
    [
        ("A", PDockQ2ConstraintConfig(), "at least two"),
        ("AB", PDockQ2ConstraintConfig(target_chains=["A", "B"]), "no chain for the binder"),
    ],
)
def test_pdockq2_rejects_complex_without_binder_and_target(chain_ids, config, match):
    with pytest.raises(ValueError, match=match):
        pdockq2_constraint([_carrier(chain_ids)], config)


@pytest.mark.parametrize(
    "function,config",
    [
        (dssp_secondary_structure_constraint, DSSPSecondaryStructureConstraintConfig()),
        (pyrosetta_sap_constraint, PyRosettaSAPConstraintConfig()),
        (pdockq2_constraint, PDockQ2ConstraintConfig()),
    ],
)
def test_missing_structure_raises(function, config):
    with pytest.raises(ValueError, match="attached Structure"):
        function([(Sequence("MKTAYIAK", "protein"),)], config)
