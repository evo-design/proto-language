"""tests/language_tests/constraint_tests/test_protein_structure/test_dna_capable_structure_tool.py."""

from typing import get_args

import pytest
from proto_tools.tools.structure_prediction.dispatch import SP_TOOL_MAP
from proto_tools.tools.tool_registry import ToolRegistry
from pydantic import BaseModel, ValidationError

from proto_language.constraint import ConstraintRegistry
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
    _NUCLEIC_ACID_REFUSALS,
    StructureBasedConstraintConfig,
)


def test_protein_only_predictor_rejected_with_a_reason() -> None:
    """A protein-only predictor cannot fold a protein-DNA complex, and the error says so."""
    with pytest.raises(ValidationError, match="folds protein chains only"):
        ProteinDNAIpsaeConfig(structure_tool="esmfold")


@pytest.mark.parametrize("tool", ["esmfold2", "alphafold3", "boltz2", "protenix", "mol1", "opendde", "opendde_v2"])
def test_nucleic_acid_capable_predictors_accepted(tool: str) -> None:
    """ESMFold2 models nucleic acids, so narrowing must not drop it (it is also what 'auto' picks)."""
    assert ProteinDNAIpsaeConfig(structure_tool=tool).structure_tool == tool


def test_chai1_rejected_because_its_wrapper_omits_dna() -> None:
    """Chai-1 the model folds DNA, but the proto-tools wrapper does not, so offering it would fail every fold."""
    assert "dna" not in SP_TOOL_MAP["chai1"]["input"].SUPPORTED_ENTITY_TYPES
    with pytest.raises(ValidationError, match="wrapper omits DNA and RNA"):
        ProteinDNAIpsaeConfig(structure_tool="chai1")


def _dna_constraint_configs() -> list[type[StructureBasedConstraintConfig]]:
    """Configs of registered constraints that narrow ``structure_tool`` to nucleic-acid predictors.

    A config counts when it redeclares ``structure_tool`` and keeps the base config's nucleic-acid
    refusal reasons. Configs that narrow for another reason (AF2-binder-only losses, ipTM, an aligned
    PAE matrix) set their own ``_refused_tool_reasons``, and the generic ``structure-*`` constraints
    keep the full predictor list, so neither is collected.
    """
    base = StructureBasedConstraintConfig.model_fields["structure_tool"].annotation
    configs = {
        spec.config_model
        for spec in ConstraintRegistry.list_all()
        if issubclass(spec.config_model, StructureBasedConstraintConfig)
        and spec.config_model.model_fields["structure_tool"].annotation != base
        and spec.config_model._refused_tool_reasons is _NUCLEIC_ACID_REFUSALS
    }
    return sorted(configs, key=lambda config: config.__name__)


_DNA_CONSTRAINT_CONFIGS = _dna_constraint_configs()


def test_dna_constraint_configs_are_collected() -> None:
    """The registry scan finds the narrowed DNA configs, so the predictor check below is not vacuous."""
    assert ProteinDNAIpsaeConfig in _DNA_CONSTRAINT_CONFIGS
    assert len(_DNA_CONSTRAINT_CONFIGS) >= 10


@pytest.mark.parametrize("config_class", _DNA_CONSTRAINT_CONFIGS)
def test_every_offered_predictor_folds_dna(config_class: type[BaseModel]) -> None:
    """Each offered predictor's proto-tools input accepts DNA chains, so no choice fails at fold time."""
    tools = get_args(config_class.model_fields["structure_tool"].annotation)
    assert tools
    no_dna = [tool for tool in tools if "dna" not in SP_TOOL_MAP[tool]["input"].SUPPORTED_ENTITY_TYPES]
    assert not no_dna, f"{config_class.__name__} offers predictors whose input rejects DNA: {no_dna}"


@pytest.mark.parametrize("tool", ["mol1", "opendde_v2"])
def test_new_predictors_offered_by_every_dna_constraint(tool: str) -> None:
    """Mol-1 and OpenDDE-v2 inputs accept DNA and RNA, so every nucleic-acid constraint offers them.

    The chain-pair ipTM constraint is the exception for OpenDDE-v2, checked below.
    """
    assert {"dna", "rna"} <= SP_TOOL_MAP[tool]["input"].SUPPORTED_ENTITY_TYPES
    missing = [
        config.__name__
        for config in _DNA_CONSTRAINT_CONFIGS
        if not (tool == "opendde_v2" and config is AF3ChainPairProtDNAIPTMConfig)
        and tool not in get_args(config.model_fields["structure_tool"].annotation)
    ]
    assert not missing, f"{tool} is not offered by {missing}"


@pytest.mark.parametrize(("tool", "offered"), [("mol1", True), ("opendde_v2", False), ("opendde", False)])
def test_chain_pair_iptm_offered_only_to_predictors_reporting_the_matrix(tool: str, offered: bool) -> None:
    """The chain-pair ipTM constraint reads ``chain_pair_iptm``, which Mol1Metrics reports and OpenDDE's do not."""
    spec = ToolRegistry.get(f"{tool.replace('_', '-')}-prediction").metrics_model.metric_spec
    assert ("chain_pair_iptm" in spec) is offered
    assert (tool in get_args(AF3ChainPairProtDNAIPTMConfig.model_fields["structure_tool"].annotation)) is offered
    if not offered:
        with pytest.raises(ValidationError):
            AF3ChainPairProtDNAIPTMConfig(structure_tool=tool)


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
