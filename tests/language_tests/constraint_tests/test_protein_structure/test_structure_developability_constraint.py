"""Tests for the DSSP, PyRosetta SAP/energy and pDockQ2 structure constraints (scoring tools mocked).

``pyrosetta-interface`` shares their attached-structure check, so it joins the stale-structure test.
"""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from proto_tools import BFactorType, PyRosettaEnergyConfig, Structure

from proto_language.constraint.protein_structure.pyrosetta_interface_constraint import (
    PyRosettaInterfaceConfig,
    pyrosetta_interface_constraint,
)
from proto_language.constraint.protein_structure.structure_developability_constraint import (
    DSSPSecondaryStructureConstraintConfig,
    PDockQ2ConstraintConfig,
    PyRosettaEnergyConstraintConfig,
    PyRosettaSAPConstraintConfig,
    dssp_secondary_structure_constraint,
    pdockq2_constraint,
    pyrosetta_energy_constraint,
    pyrosetta_sap_constraint,
)
from proto_language.core import Sequence
from proto_language.utils import MIN_ENERGY

_MODULE = "proto_language.constraint.protein_structure.structure_developability_constraint"


_CHAINS = {"A": "MK", "B": "AY", "C": "GW"}
_THREE_LETTER = {"M": "MET", "K": "LYS", "A": "ALA", "Y": "TYR", "G": "GLY", "W": "TRP"}


def _structure(chain_ids="A"):
    """Build a CA-only structure (chain sequences from ``_CHAINS``) with pLDDT B-factors and a PAE matrix."""
    lines = []
    for chain in chain_ids:
        for r, aa in enumerate(_CHAINS[chain]):
            atom = len(lines) + 1
            lines.append(
                f"ATOM  {atom:5d}  CA  {_THREE_LETTER[aa]} {chain}{r + 1:4d}    {3.8 * atom:8.3f}   0.000   0.000"
                "  1.00 90.00           C  "
            )
    n = len(lines)
    return Structure(
        structure="\n".join([*lines, "END"]),
        structure_format="pdb",
        b_factor_type=BFactorType.PLDDT,
        metrics={"pae": [[0.0] * n for _ in range(n)]},
    )


def _carrier(chain_ids="A", sequence="MK"):
    """A proposal 1-tuple whose sequence carries an attached structure (by default matching chain A)."""
    return (Sequence(sequence, "protein", structure=_structure(chain_ids)),)


def test_dssp_scores_mean_range_deviation():
    config = DSSPSecondaryStructureConstraintConfig(min_helix_pct=60.0, max_loop_pct=40.0)
    metrics = [
        SimpleNamespace(helix_pct=70.0, sheet_pct=0.0, loop_pct=30.0, chain_id="A"),
        SimpleNamespace(helix_pct=30.0, sheet_pct=0.0, loop_pct=70.0, chain_id="A"),
    ]
    with patch(f"{_MODULE}.run_dssp_secondary_structure", return_value=SimpleNamespace(results=metrics)) as mock:
        inside, outside = dssp_secondary_structure_constraint([_carrier("AB", "AY"), _carrier()], config)

    # The default chain is the one matching each input, not the structure's first chain.
    assert [i.chain.chain for i in mock.call_args[0][0].inputs] == ["B", "A"]
    assert inside.score == MIN_ENERGY
    # helix (60-30)/60 = 0.5, loop (70-40)/60 = 0.5 -> mean over 3 terms.
    assert outside.score == pytest.approx(1.0 / 3.0)
    assert outside.metadata["helix_pct"] == 30.0
    with pytest.raises(ValueError, match="min_sheet_pct must be <= max_sheet_pct"):
        DSSPSecondaryStructureConstraintConfig(min_sheet_pct=50.0, max_sheet_pct=10.0)


@pytest.mark.parametrize("chain,scored,sap,expected", [(None, "B", 10.0, 0.25), ("A", "A", 80.0, 1.0)])
def test_sap_scores_one_chain_cut_from_attached_complex(chain, scored, sap, expected):
    config = PyRosettaSAPConstraintConfig(chain=chain, max_sap_score=40.0)
    with patch(
        f"{_MODULE}.run_pyrosetta_sap", return_value=SimpleNamespace(results=[SimpleNamespace(sap_score=sap)])
    ) as mock:
        [result] = pyrosetta_sap_constraint([_carrier("AB", "AY")], config)

    # PyRosetta sees only the scored chain, so the partner adds no burial context.
    sap_input = mock.call_args[0][0].inputs[0]
    assert sap_input.structure.get_chain_ids() == [scored]
    assert sap_input.chains_to_score is None
    assert result.score == pytest.approx(expected)
    assert result.metadata == {"sap_score": sap, "sap_chain": scored}


def test_energy_uses_a_passed_pyrosetta_config_as_given():
    """Only the default config relaxes; a passed one keeps proto-tools' pre_relax_structures=False."""
    explicit = PyRosettaEnergyConstraintConfig(pyrosetta_config=PyRosettaEnergyConfig(scorefxn="beta_nov16"))
    round_trip = PyRosettaEnergyConstraintConfig.model_validate_json(explicit.model_dump_json(exclude_defaults=True))

    assert PyRosettaEnergyConstraintConfig().pyrosetta_config.pre_relax_structures
    assert not explicit.pyrosetta_config.pre_relax_structures
    assert round_trip.pyrosetta_config == explicit.pyrosetta_config


# Two scored residues; per-residue energy against desired -2 with tolerance 4.
@pytest.mark.parametrize(
    "chain,scored,total,expected", [(None, "B", -6.0, 0.0), ("A", "A", -2.0, 0.25), (None, "B", 20.0, 1.0)]
)
def test_energy_scores_per_residue_energy_of_one_chain_cut_from_attached_complex(chain, scored, total, expected):
    config = PyRosettaEnergyConstraintConfig(chain=chain, desired_energy_per_residue=-2.0, tolerance=4.0)
    metrics = SimpleNamespace(total_energy=total, per_residue=[None, None], energy_terms={"fa_rep": 1.0})
    with patch(f"{_MODULE}.run_pyrosetta_energy", return_value=SimpleNamespace(results=[metrics])) as mock:
        [result] = pyrosetta_energy_constraint([_carrier("AB", "AY")], config)

    # PyRosetta scores the whole pose it is given, so only the scored chain is passed, relaxed first.
    energy_input, energy_config = mock.call_args[0]
    assert energy_input.inputs[0].structure.get_chain_ids() == [scored]
    assert energy_config.pre_relax_structures
    assert result.score == pytest.approx(expected)
    assert result.metadata == {
        "pyrosetta_total_energy": total,
        "pyrosetta_energy_per_residue": total / 2,
        "pyrosetta_energy_terms": {"fa_rep": 1.0},
        "pyrosetta_energy_chain": scored,
    }


def test_energy_rejects_a_chain_with_no_scored_residues():
    metrics = SimpleNamespace(total_energy=0.0, per_residue=[], energy_terms={})
    with (
        patch(f"{_MODULE}.run_pyrosetta_energy", return_value=SimpleNamespace(results=[metrics])),
        pytest.raises(ValueError, match="no residues of chain B"),
    ):
        pyrosetta_energy_constraint([_carrier("AB", "AY")], PyRosettaEnergyConstraintConfig())


@pytest.mark.parametrize(
    "config,binder,targets",
    [
        (PDockQ2ConstraintConfig(), "B", ["A", "C"]),
        (PDockQ2ConstraintConfig(target_chains=["C"]), "B", ["C"]),
        (PDockQ2ConstraintConfig(binder_chain="A"), "A", ["B", "C"]),
        # A matching chain listed as a target falls back to the first non-target chain.
        (PDockQ2ConstraintConfig(target_chains=["B"]), "A", ["B"]),
    ],
)
def test_pdockq2_resolves_binder_and_target_chains(config, binder, targets):
    with patch(
        f"{_MODULE}.run_pdockq2", return_value=SimpleNamespace(metrics=SimpleNamespace(pdockq2=0.7))
    ) as mock_score:
        [result] = pdockq2_constraint([_carrier("ABC", "AY")], config)

    pdockq2_input = mock_score.call_args[0][0]
    assert pdockq2_input.binder_chain.chain == binder
    assert list(pdockq2_input.target_chains.chains) == targets
    assert result.score == pytest.approx(0.3)
    assert result.metadata == {"pdockq2": 0.7, "binder_chain": binder, "target_chains": targets}
    assert not result.structures


@pytest.mark.parametrize(
    "config,binder,targets",
    [
        # The binder defaults to the input's own chain however the complex was folded.
        (PyRosettaInterfaceConfig(), "B", ["A", "C"]),
        (PyRosettaInterfaceConfig(target_chains=["C"]), "B", ["C"]),
        (PyRosettaInterfaceConfig(binder_chain="A"), "A", ["B", "C"]),
        (PyRosettaInterfaceConfig(target_chains=["B"]), "A", ["B"]),
    ],
)
def test_pyrosetta_interface_resolves_binder_and_target_chains(config, binder, targets):
    metrics = SimpleNamespace(interface_dG=-5.0, model_dump=lambda mode="json": {"interface_dG": -5.0})
    with patch(
        "proto_language.constraint.protein_structure.pyrosetta_interface_constraint.run_pyrosetta_interface_analyzer",
        return_value=SimpleNamespace(results=[metrics]),
    ) as mock_run:
        [result] = pyrosetta_interface_constraint([_carrier("ABC", "AY")], config)

    [interface_input] = mock_run.call_args[0][0].inputs
    assert interface_input.binder_chain == binder
    assert interface_input.target_chains == targets
    # interface_dG -5 against desired -10 with tolerance 10.
    assert result.score == pytest.approx(0.5)
    assert result.metadata["pyrosetta_interface_binder_chain"] == binder
    assert result.metadata["pyrosetta_interface_target_chains"] == targets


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
        (pyrosetta_energy_constraint, PyRosettaEnergyConstraintConfig()),
        (pdockq2_constraint, PDockQ2ConstraintConfig()),
        (pyrosetta_interface_constraint, PyRosettaInterfaceConfig()),
    ],
)
def test_missing_or_stale_structure_raises(function, config):
    with pytest.raises(ValueError, match="attached Structure"):
        function([(Sequence("MK", "protein"),)], config)
    # A mutated proposal still carrying its parent's fold matches no chain.
    with pytest.raises(ValueError, match="stale or unrelated"):
        function([_carrier("AB", "MW")], config)
