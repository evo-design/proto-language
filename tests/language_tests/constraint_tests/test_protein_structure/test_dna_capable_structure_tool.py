"""tests/language_tests/constraint_tests/test_protein_structure/test_dna_capable_structure_tool.py."""

from typing import get_args

import pytest
from pydantic import BaseModel, ValidationError

from proto_language.constraint.protein_structure.af3_chain_pair_prot_dna_iptm_constraint import (
    AF3ChainPairProtDNAIPTMConfig,
)
from proto_language.constraint.protein_structure.af3_offtarget_iptm_specificity_constraint import (
    AF3OffTargetIPTMSpecificityConfig,
)
from proto_language.constraint.protein_structure.consensus_specificity_constraint import ConsensusSpecificityConfig
from proto_language.constraint.protein_structure.dbp_design_metrics_constraint import DBPDesignMetricsConfig
from proto_language.constraint.protein_structure.dna_base_contact_quality_constraint import (
    DNABaseContactQualityConfig,
)
from proto_language.constraint.protein_structure.dna_motif_contact_constraint import DNAMotifContactCountConfig
from proto_language.constraint.protein_structure.dna_motif_specificity_constraint import (
    DeepPBSMotifSpecificityConfig,
    NAMPNNMotifSpecificityConfig,
)
from proto_language.constraint.protein_structure.dna_phosphate_contact_constraint import DNAPhosphateContactConfig
from proto_language.constraint.protein_structure.ipsae_constraint import ProteinDNAIpsaeConfig


def test_protein_only_predictor_rejected_with_a_reason() -> None:
    """A protein-only predictor cannot fold a protein-DNA complex, and the error says so."""
    with pytest.raises(ValidationError, match="folds protein chains only"):
        ProteinDNAIpsaeConfig(structure_tool="esmfold")


@pytest.mark.parametrize("tool", ["esmfold2", "alphafold3", "boltz2", "chai1", "protenix", "opendde"])
def test_nucleic_acid_capable_predictors_accepted(tool: str) -> None:
    """ESMFold2 models nucleic acids, so narrowing must not drop it (it is also what 'auto' picks)."""
    assert ProteinDNAIpsaeConfig(structure_tool=tool).structure_tool == tool


@pytest.mark.parametrize(
    ("config_class", "accepts_rf3"),
    [
        (AF3OffTargetIPTMSpecificityConfig, True),
        (ConsensusSpecificityConfig, True),
        (DBPDesignMetricsConfig, True),
        (DNABaseContactQualityConfig, True),
        (DNAMotifContactCountConfig, True),
        (NAMPNNMotifSpecificityConfig, True),
        (DeepPBSMotifSpecificityConfig, True),
        (DNAPhosphateContactConfig, True),
        # RF3 emits neither the per-token PAE matrix ipSAE reads nor a chain_pair_iptm matrix.
        (ProteinDNAIpsaeConfig, False),
        (AF3ChainPairProtDNAIPTMConfig, False),
    ],
)
def test_rf3_offered_only_where_its_outputs_suffice(config_class: type[BaseModel], accepts_rf3: bool) -> None:
    """RF3 folds protein-DNA complexes, so it is offered unless the constraint reads a metric RF3 lacks."""
    assert ("rf3" in get_args(config_class.model_fields["structure_tool"].annotation)) is accepts_rf3
