"""tests/language_tests/constraint_tests/test_protein_structure/test_dna_capable_structure_tool.py."""

from typing import Any

import pytest
from pydantic import ValidationError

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
from proto_language.constraint.protein_structure.structure_constraint_config import (
    PROTEIN_ONLY_STRUCTURE_TOOLS,
    require_nucleic_acid_capable_tool,
)

# Minimal valid kwargs per protein-DNA config, mirroring each constraint's own test module.
_MOTIF_KWARGS: dict[str, Any] = {
    "target_motif": "ACGTAC",
    "off_target_motifs": ["TGCATG"],
    "dna_indices": [0, 1, 2, 3, 4, 5],
}
PROTEIN_DNA_CONFIGS: list[tuple[type, dict[str, Any]]] = [
    (AF3ChainPairProtDNAIPTMConfig, {}),
    (
        AF3OffTargetIPTMSpecificityConfig,
        {
            "target_dna_sequence": "ACGTACGTACGT",
            "target_motif": "GTAC",
            "off_target_motifs": ["AAAA", "TTTT"],
            "dna_indices": [2, 3, 4, 5],
        },
    ),
    (ConsensusSpecificityConfig, _MOTIF_KWARGS),
    (DBPDesignMetricsConfig, {}),
    (DNABaseContactQualityConfig, {}),
    (DNAMotifContactCountConfig, {"dna_indices": [0, 1, 2]}),
    (DNAPhosphateContactConfig, {}),
    (DeepPBSMotifSpecificityConfig, _MOTIF_KWARGS),
    (NAMPNNMotifSpecificityConfig, _MOTIF_KWARGS),
    (ProteinDNAIpsaeConfig, {}),
]
_IDS = [cls.__name__ for cls, _ in PROTEIN_DNA_CONFIGS]


class TestRequireNucleicAcidCapableTool:
    """The shared helper behind every protein-DNA config's predictor check."""

    @pytest.mark.parametrize("tool", sorted(PROTEIN_ONLY_STRUCTURE_TOOLS))
    def test_protein_only_tools_raise(self, tool: str) -> None:
        with pytest.raises(ValueError, match="folds protein chains only"):
            require_nucleic_acid_capable_tool(tool)

    @pytest.mark.parametrize("tool", ["esmfold2", "alphafold3", "boltz2", "chai1", "protenix", "opendde"])
    def test_nucleic_acid_capable_tools_pass(self, tool: str) -> None:
        require_nucleic_acid_capable_tool(tool)  # does not raise


class TestProteinDNAConfigsRejectProteinOnlyPredictors:
    """Every protein-DNA config rejects a protein-only predictor at config time, not mid-run."""

    @pytest.mark.parametrize(("config_cls", "kwargs"), PROTEIN_DNA_CONFIGS, ids=_IDS)
    def test_esmfold_rejected(self, config_cls: type, kwargs: dict[str, Any]) -> None:
        with pytest.raises(ValidationError, match="folds protein chains only"):
            config_cls(**kwargs, structure_tool="esmfold")

    @pytest.mark.parametrize(("config_cls", "kwargs"), PROTEIN_DNA_CONFIGS, ids=_IDS)
    def test_alphafold2_rejected(self, config_cls: type, kwargs: dict[str, Any]) -> None:
        with pytest.raises(ValidationError, match="folds protein chains only"):
            config_cls(**kwargs, structure_tool="alphafold2")

    @pytest.mark.parametrize(("config_cls", "kwargs"), PROTEIN_DNA_CONFIGS, ids=_IDS)
    def test_default_and_dna_capable_tools_accepted(self, config_cls: type, kwargs: dict[str, Any]) -> None:
        assert config_cls(**kwargs).structure_tool == "alphafold3"
        # ESMFold2 folds protein, DNA and RNA complexes, so it must stay selectable here —
        # it is also what structure_tool="auto" resolves to for a protein-DNA batch.
        for tool in ("esmfold2", "boltz2", "chai1", "protenix"):
            assert config_cls(**kwargs, structure_tool=tool).structure_tool == tool
