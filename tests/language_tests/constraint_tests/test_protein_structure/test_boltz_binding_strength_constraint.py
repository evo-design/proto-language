"""Tests for Boltz Binding Strength constraint."""

from unittest.mock import patch

import pytest
from proto_tools import BFactorType, StructurePredictionOutput

from proto_language.constraint import ConstraintRegistry
from proto_language.constraint.protein_structure.boltz_binding_strength_constraint import (
    DEFAULT_DESIRED_HIGHER,
    BoltzBindingStrengthConfig,
    boltz_binding_strength_constraint,
)
from proto_language.core import Segment, Sequence
from tests.helpers.mock_structure import MockStructure

mock_protein_protein_ligand_structure = MockStructure(
    structure_format="cif",
    b_factor_type=BFactorType.PLDDT,
    source="boltz2-prediction",
    metrics={
        "confidence_score": 0.7753927111625671,
        "ptm": 0.8913218975067139,
        "iptm": 0.8530166149139404,
        "ligand_iptm": 0.867040753364563,
        "protein_iptm": 0.8485115766525269,
        "avg_plddt": 0.755986750125885,
        "complex_iplddt": 0.7038567662239075,
        "complex_pde": 0.34867003560066223,
        "complex_ipde": 0.5199494361877441,
        "chain_ptm": [0.9603453874588013, 0.9573644995689392, 0.8839606046676636],
        "chain_pair_iptm": [
            [0.9603453874588013, 0.8485115766525269, 0.4917132258415222],
            [0.8294212222099304, 0.9573644995689392, 0.4966408908367157],
            [0.857824444770813, 0.867040753364563, 0.8839606046676636],
        ],
    },
)
mock_protein_protein_ligand_output = StructurePredictionOutput(
    tool_id="boltz2-prediction",
    execution_time=0.0,
    success=True,
    structures=[mock_protein_protein_ligand_structure],
    warnings=[],
    metadata={},
)


mock_protein_protein_structure = MockStructure(
    structure_format="cif",
    b_factor_type=BFactorType.PLDDT,
    source="boltz2-prediction",
    metrics={
        "confidence_score": 0.7753927111625671,
        "ptm": 0.8913218975067139,
        "iptm": 0.8530166149139404,
        "protein_iptm": 0.8485115766525269,
        "avg_plddt": 0.755986750125885,
        "complex_iplddt": 0.7038567662239075,
        "complex_pde": 0.34867003560066223,
        "complex_ipde": 0.5199494361877441,
        "chain_ptm": [0.9603453874588013, 0.9573644995689392],
        "chain_pair_iptm": [
            [0.9603453874588013, 0.8485115766525269],
            [0.8294212222099304, 0.9573644995689392],
        ],
    },
)
mock_protein_protein_output = StructurePredictionOutput(
    tool_id="boltz2-prediction",
    execution_time=0.0,
    success=True,
    structures=[mock_protein_protein_structure],
    warnings=[],
    metadata={},
)

mock_monomer_structure = MockStructure(
    structure_format="cif",
    b_factor_type=BFactorType.PLDDT,
    source="boltz2-prediction",
    metrics={
        "confidence_score": 0.7753927111625671,
        "ptm": 0.8913218975067139,
        "iptm": 0.8530166149139404,
        "protein_iptm": 0.8485115766525269,
        "avg_plddt": 0.755986750125885,
        "complex_iplddt": 0.7038567662239075,
        "complex_pde": 0.34867003560066223,
        "complex_ipde": 0.5199494361877441,
        "chain_ptm": [0.9603453874588013],
        "chain_pair_iptm": [[0.9603453874588013]],
    },
)
mock_monomer_output = StructurePredictionOutput(
    tool_id="boltz2-prediction",
    execution_time=0.0,
    success=True,
    structures=[mock_monomer_structure],
    warnings=[],
    metadata={},
)

# Protein + nucleic-acid chain: no protein-protein interface, so protein_iptm is absent and iptm carries the interface.
mock_protein_nucleic_acid_structure = MockStructure(
    structure_format="cif",
    b_factor_type=BFactorType.PLDDT,
    source="boltz2-prediction",
    metrics={
        "confidence_score": 0.7138,
        "ptm": 0.8421,
        "iptm": 0.8009,
        "avg_plddt": 0.7402,
        "complex_iplddt": 0.6913,
        "complex_pde": 0.4011,
        "complex_ipde": 0.5502,
        "chain_ptm": [0.9512, 0.8804],
        "chain_pair_iptm": [[0.9512, 0.8009], [0.7766, 0.8804]],
    },
)
mock_protein_nucleic_acid_output = StructurePredictionOutput(
    tool_id="boltz2-prediction",
    execution_time=0.0,
    success=True,
    structures=[mock_protein_nucleic_acid_structure],
    warnings=[],
    metadata={},
)


class TestBoltzBindingStrengthConstraint:
    """tests/language_tests/constraint_tests/test_protein_structure/test_boltz_binding_strength_constraint.py.

    Tests for Boltz Binding Strength constraint.
    """

    def test_config_merge_overrides(self):
        """Test config merge overrides default values for dicts and ensures.

        nested configs are set correctly.
        """
        from proto_tools import Boltz2Config

        # Ensures config merge overrides default values
        desired_higher = {
            "iptm": 0.95,
        }

        boltz2_cfg = Boltz2Config(
            recycling_steps=3,
            diffusion_samples=1,
        )
        config = BoltzBindingStrengthConfig(desired_higher=desired_higher, boltz2_config=boltz2_cfg)
        assert config.desired_higher["iptm"] == 0.95
        for key, value in DEFAULT_DESIRED_HIGHER.items():
            if key != "iptm":
                assert config.desired_higher[key] == value
            else:
                assert config.desired_higher[key] == 0.95

        # Ensures nested config is set correctly
        assert config.boltz2_config.recycling_steps == 3
        assert config.boltz2_config.diffusion_samples == 1

    def test_with_protein_protein_ligand_complex(self):
        """Test constraint with protein-protein-ligand complex."""
        protein1 = Segment(sequence="MKTAYIAKQRQISFVK", sequence_type="protein")
        protein2 = Segment(sequence="MVLSEGEWQLVLHVWAK", sequence_type="protein")
        ligand = Segment(sequence="N[C@@H](Cc1ccc(O)cc1)C(=O)O", sequence_type="ligand")
        complex_list = [protein1, protein2, ligand]

        constraint = ConstraintRegistry.create(key="boltz2-binding-strength", segments=complex_list, config_dict={})

        with patch(
            "proto_language.constraint.protein_structure.boltz_binding_strength_constraint.run_boltz2",
            return_value=mock_protein_protein_ligand_output,
        ):
            _ = constraint.evaluate()

    def test_with_protein_protein_complex(self):
        """Test constraint with protein-protein complex."""
        protein1 = Segment(sequence="MKTAYIAKQRQISFVK", sequence_type="protein")
        protein2 = Segment(sequence="MVLSEGEWQLVLHVWAK", sequence_type="protein")
        complex_list = [protein1, protein2]

        constraint = ConstraintRegistry.create(key="boltz2-binding-strength", segments=complex_list, config_dict={})

        with patch(
            "proto_language.constraint.protein_structure.boltz_binding_strength_constraint.run_boltz2",
            return_value=mock_protein_protein_output,
        ):
            _ = constraint.evaluate()

    def test_with_monomer(self):
        """Test constraint with monomer."""
        protein = Segment(sequence="MKTAYIAKQRQISFVK", sequence_type="protein")
        complex_list = [protein]

        constraint = ConstraintRegistry.create(key="boltz2-binding-strength", segments=complex_list, config_dict={})

        with patch(
            "proto_language.constraint.protein_structure.boltz_binding_strength_constraint.run_boltz2",
            return_value=mock_monomer_output,
        ):
            _ = constraint.evaluate()

    @pytest.mark.parametrize(
        ("nucleic_acid_type", "operator_sequence"),
        [
            ("dna", "AATTGTGAGCGGATAACAATT"),  # lac operator O1 (DNA)
            ("rna", "AAUUGUGAGCGGAUAACAAUU"),  # same target as RNA
        ],
    )
    def test_with_protein_nucleic_acid_complex(self, nucleic_acid_type, operator_sequence):
        """Protein + DNA/RNA (e.g. a repressor occupying a DNA operator) scores via the multi-chain iptm branch."""
        repressor = Segment(sequence="MKPVTLYDVAEYAGVSYQTVSRVVNQ", sequence_type="protein")  # LacI HTH domain
        operator = Segment(sequence=operator_sequence, sequence_type=nucleic_acid_type)
        complex_list = [repressor, operator]

        constraint = ConstraintRegistry.create(key="boltz2-binding-strength", segments=complex_list, config_dict={})

        with patch(
            "proto_language.constraint.protein_structure.boltz_binding_strength_constraint.run_boltz2",
            return_value=mock_protein_nucleic_acid_output,
        ):
            scores = constraint.evaluate()

        assert len(scores) == 1
        assert 0.0 <= scores[0] <= 1.0

    def test_missing_conditional_metrics_does_not_crash(self):
        """Conditional complex_* metrics absent from a successful Boltz output must not KeyError (M4)."""
        protein1 = Segment(sequence="MKTAYIAKQRQISFVK", sequence_type="protein")
        protein2 = Segment(sequence="MVLSEGEWQLVLHVWAK", sequence_type="protein")
        complex_list = [protein1, protein2]

        sparse_structure = MockStructure(
            structure_format="cif",
            b_factor_type=BFactorType.PLDDT,
            source="boltz2-prediction",
            # Only the always-present metrics; the conditional complex_* metrics are absent.
            metrics={
                "confidence_score": 0.77,
                "ptm": 0.89,
                "iptm": 0.85,
                "chain_ptm": [0.96, 0.95],
                "chain_pair_iptm": [[0.96, 0.84], [0.82, 0.95]],
            },
        )
        sparse_output = StructurePredictionOutput(
            tool_id="boltz2-prediction",
            execution_time=0.0,
            success=True,
            structures=[sparse_structure],
            warnings=[],
            metadata={},
        )

        constraint = ConstraintRegistry.create(key="boltz2-binding-strength", segments=complex_list, config_dict={})

        with patch(
            "proto_language.constraint.protein_structure.boltz_binding_strength_constraint.run_boltz2",
            return_value=sparse_output,
        ):
            scores = constraint.evaluate()

        assert len(scores) == 1
        assert 0.0 <= scores[0] <= 1.0


# Metric names exactly as the current Boltz-2 worker emits them (proto-tools #690 renamed
# ``complex_plddt`` to ``avg_plddt``, ``chains_ptm`` to ``chain_ptm`` and ``pair_chains_iptm``
# to ``chain_pair_iptm``).
mock_post_rename_monomer_structure = MockStructure(
    structure_format="cif",
    b_factor_type=BFactorType.PLDDT,
    source="boltz2-prediction",
    metrics={
        "confidence_score": 0.7753927111625671,
        "ptm": 0.8913218975067139,
        "iptm": 0.8530166149139404,
        "protein_iptm": 0.8485115766525269,
        "avg_plddt": 0.755986750125885,
        "complex_iplddt": 0.7038567662239075,
        "complex_pde": 0.34867003560066223,
        "complex_ipde": 0.5199494361877441,
        "chain_ptm": [0.9603453874588013],
        "chain_pair_iptm": [[0.9603453874588013]],
    },
)
mock_post_rename_monomer_output = StructurePredictionOutput(
    tool_id="boltz2-prediction",
    execution_time=0.0,
    success=True,
    structures=[mock_post_rename_monomer_structure],
    warnings=[],
    metadata={},
)


def test_plddt_penalty_uses_the_metric_name_boltz2_emits():
    """The pLDDT term scores Boltz-2's ``avg_plddt``, not the retired ``complex_plddt``.

    A metric read under a name the worker no longer emits does not raise; the term is simply
    dropped from the weighted sum, silently changing the score.
    """
    sequence = Sequence("MKTAYIAKQRQISFVK", "protein")

    with patch(
        "proto_language.constraint.protein_structure.boltz_binding_strength_constraint.run_boltz2",
        return_value=mock_post_rename_monomer_output,
    ):
        [result] = boltz_binding_strength_constraint([(sequence,)], BoltzBindingStrengthConfig())

    penalties = result.metadata["boltz2_binding"][0]["penalties"]
    assert "avg_plddt_penalty" in penalties, f"pLDDT term dropped; got {sorted(penalties)}"
