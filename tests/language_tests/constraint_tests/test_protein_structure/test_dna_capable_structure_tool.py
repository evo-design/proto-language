"""tests/language_tests/constraint_tests/test_protein_structure/test_dna_capable_structure_tool.py."""

import pytest
from pydantic import ValidationError

from proto_language.constraint.protein_structure.ipsae_constraint import ProteinDNAIpsaeConfig


def test_protein_only_predictor_rejected_with_a_reason() -> None:
    """A protein-only predictor cannot fold a protein-DNA complex, and the error says so."""
    with pytest.raises(ValidationError, match="folds protein chains only"):
        ProteinDNAIpsaeConfig(structure_tool="esmfold")


@pytest.mark.parametrize("tool", ["esmfold2", "alphafold3", "boltz2", "chai1", "protenix", "opendde"])
def test_nucleic_acid_capable_predictors_accepted(tool: str) -> None:
    """ESMFold2 models nucleic acids, so narrowing must not drop it (it is also what 'auto' picks)."""
    assert ProteinDNAIpsaeConfig(structure_tool=tool).structure_tool == tool
