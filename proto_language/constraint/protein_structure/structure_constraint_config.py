"""Base configuration classes for structure-based constraints.

This module provides standardized configuration classes for constraints that
use structure prediction tools (ESMFold, ESMFold2, AlphaFold3, Boltz2, Chai1,
Protenix, Mol-1, OpenDDE, OpenDDE-v2, RF3, the general AlphaFold2 multimer predictor, and the
AlphaFold2 binder, hallucination and fixed-backbone design backends).
"""

from collections.abc import Mapping
from typing import Any, ClassVar, Literal, get_args

from proto_tools import (
    AlphaFold2Config,
    AlphaFold3Config,
    Boltz2Config,
    Chai1Config,
    ESMFold2Config,
    ESMFoldConfig,
    Mol1Config,
    OpenDDEConfig,
    OpenDDEV2Config,
    ProtenixConfig,
    RF3Config,
    Structure,
)
from proto_tools.utils import AminoAcid
from pydantic import PrivateAttr, field_validator, model_validator

from proto_language.utils.base import BaseConfig, ConfigField

# Canonical confidence-metric names → tool-native aliases tried as fallbacks
# (e.g. Boltz2's ``complex_plddt``), so scoring stays agnostic to native naming.
_METRIC_ALIASES: dict[str, tuple[str, ...]] = {
    "avg_plddt": ("complex_plddt", "plddt"),
}

AUTO_STRUCTURE_TOOL = "auto"
# What ``structure_tool="auto"`` resolves to when structures are predicted (not differentiated).
AUTO_LIGAND_TOOL = "boltz2"  # any small-molecule ligand chain in the batch
AUTO_DEFAULT_TOOL = "esmfold2"  # proteins, DNA and RNA, alone or in complexes
# What it resolves to in a gradient-compiled check: the predictor with pLDDT/pTM/PAE gradient terms.
AUTO_GRADIENT_TOOL = "esmfold"

#: Largest expected PAE AlphaFold can report, in Angstroms: the centre of its catch-all error bin above
#: 31 A. PAE scores and losses divide by it, so they run from 0 to 1.
PAE_MAXIMUM: float = 31.75

# Predictors whose proto-tools input rejects DNA/RNA chains (per each tool's ``SUPPORTED_ENTITY_TYPES``),
# with the reason a nucleic-acid constraint gives when it refuses one.
_NO_NUCLEIC_ACID_TOOLS: dict[str, str] = {
    "esmfold": "folds protein chains only",
    "alphafold2": "folds protein chains only",
    "alphafold2_binder": "folds protein chains only",
    "alphafold2_hallucination": "folds protein chains only",
    "alphafold2_fixbb": "folds protein chains only",
    "chai1": "folds protein, ligand and glycan chains only (the proto-tools Chai-1 wrapper omits DNA and RNA)",
}

# Why a nucleic-acid constraint that narrows ``structure_tool`` refuses one of the predictors above.
_NUCLEIC_ACID_REFUSALS: dict[str, str] = {
    tool: f"{reason}, and this constraint scores a complex containing nucleic acids"
    for tool, reason in _NO_NUCLEIC_ACID_TOOLS.items()
}

#: The single-chain AF2 design backends: hallucination (no reference) and fixed-backbone (fixbb) design.
AF2_DESIGN_TOOLS: tuple[str, ...] = ("alphafold2_hallucination", "alphafold2_fixbb")

# Predictors the AF2 binder backend's losses and interface metrics cannot come from.
_AF2_BINDER_ONLY_REFUSALS: dict[str, str] = {
    **dict.fromkeys(
        (
            "auto",
            "esmfold",
            "esmfold2",
            "alphafold3",
            "boltz2",
            "chai1",
            "protenix",
            "mol1",
            "opendde",
            "opendde_v2",
            "rf3",
            "alphafold2",
        ),
        "cannot compute this quantity: only the AF2 binder backend (structure_tool='alphafold2_binder') does",
    ),
    **dict.fromkeys(AF2_DESIGN_TOOLS, "designs a single chain with no target, so it has no interface to score"),
}
# AF2 quantities no predictor computes; ``_refused_tool_reasons`` for the configs that also admit design backends.
_AF2_ONLY_REFUSALS: dict[str, str] = dict.fromkeys(
    (
        "auto",
        "esmfold",
        "esmfold2",
        "alphafold3",
        "boltz2",
        "chai1",
        "protenix",
        "mol1",
        "opendde",
        "opendde_v2",
        "rf3",
        "alphafold2",
    ),
    "cannot compute this quantity: only the AF2 design backends do",
)
# The fixbb catalog omits rg, NC and beta_strand (proto-tools alphafold2 README, "AlphaFold2 FixBB Gradient").
_NOT_UNDER_FIXBB_REASON = "does not offer this shape prior: the reference backbone already fixes it"
_NO_REFERENCE_REASON = "has no reference structure, and this quantity compares the prediction against one"


def resolve_structure_tool(structure_tool: str, complexes: list[Any] | None = None) -> str:
    """The predictor to run for ``complexes``: ``structure_tool`` itself unless it is ``"auto"``.

    ``"auto"`` resolves per batch from the chains' entity types: Boltz2 when any chain is a small-molecule
    ligand (ESMFold2's SMILES ligand input has known accuracy issues), otherwise ESMFold2, which folds proteins,
    DNA and RNA and their complexes. One predictor serves the whole batch so its candidates are scored alike.

    Args:
        structure_tool (str): The configured tool name, possibly ``"auto"``.
        complexes (list[Any] | None): The ``Complex`` objects about to be predicted.

    Returns:
        str: A concrete ``predict_structures`` backend name.
    """
    if structure_tool != AUTO_STRUCTURE_TOOL:
        return structure_tool
    for complex_ in complexes or []:
        for chain in getattr(complex_, "chains", None) or []:
            if getattr(chain, "entity_type", None) == "ligand":
                return AUTO_LIGAND_TOOL
    return AUTO_DEFAULT_TOOL


def gradient_structure_tool(structure_tool: str) -> str:
    """The predictor a gradient-compiled check uses: ``"auto"`` becomes ``AUTO_GRADIENT_TOOL``.

    The gradient loss must equal the forward score, so an ``"auto"`` check in a gradient optimizer is both
    scored and differentiated with the predictor that has gradient terms for its metric.
    """
    return AUTO_GRADIENT_TOOL if structure_tool == AUTO_STRUCTURE_TOOL else structure_tool


def resolve_metric(metrics: Mapping[str, Any], canonical: str) -> Any:
    """Resolve a canonical confidence metric from a predictor's raw metrics.

    Tries the canonical key first, then any tool-native aliases, returning the
    first present value (or ``None``). Keeps callers agnostic to per-tool metric
    names — e.g. ESMFold2 emits ``plddt`` where others emit ``avg_plddt``.

    Args:
        metrics (Mapping[str, Any]): Raw per-structure metrics from a predictor.
        canonical (str): Canonical metric name (e.g. ``"avg_plddt"``).

    Returns:
        Any: The resolved metric value, or ``None`` if absent.
    """
    value = metrics.get(canonical)
    if value is not None:
        return value
    for alias in _METRIC_ALIASES.get(canonical, ()):
        value = metrics.get(alias)
        if value is not None:
            return value
    return None


class AlphaFold2BinderStructureConfig(BaseConfig):
    """Configuration for AF2 binder-backed structure constraints.

    Attributes:
        target_pdb (str): Target+binder template PDB content or path.
        binder_input_index (int): Input slot containing the optimizable binder.
        target_input_indices (list[int]): Input slots containing frozen target chains.
        target_chains (list[str]): Target chain IDs in the template PDB.
        binder_chain (str | None): Binder template chain to redesign; None designs the binder de novo.
        target_hotspot (str | None): Comma-separated target hotspot residue IDs.
        design_positions (list[int] | None): Zero-based binder positions being designed; restricts
            ``iplddt``, ``ipae`` and ``i_con`` to them and ``dgram_cce`` to the rest.
        omit_aas (list[AminoAcid] | None): Amino acids omitted during AF2 optimization.
        num_recycles (int): Number of AF2 recycle iterations.
        recycle_mode (Literal["last", "sample", "average", "first"]): Recycle output mode.
        model_num (int): AF2 model parameter set number.
        intra_contact_num (int): Intra-chain contacts per residue.
        intra_contact_cutoff (float): Intra-chain contact cutoff in Angstroms.
        inter_contact_num (int): Inter-chain contacts per residue.
        inter_contact_cutoff (float): Inter-chain contact cutoff in Angstroms.
        framework_contact_offset (float | None): Offset of the framework contact penalty
            ``i_con**2 / max(fw_i_con - offset, 1e-8)``, which replaces ``i_con`` when set.
        bias_redesign (float | None): Logit bias toward the template residue outside
            ``design_positions``.
        pae_pair_with_all (bool): Pair the binder with every residue in ``pae``, not only itself.
        penalize_design_secondary_structure (bool): Make ``helix`` and ``beta_strand`` penalize
            those structures within ``design_positions`` (the whole binder when unset).
        sample_models (bool): Whether to sample AF2 model parameters.
        use_multimer (bool): Whether to use multimer model parameters.
        rm_target_seq (bool): Whether to mask the target template sequence.
        rm_target_sc (bool): Whether to mask target template side chains.
        rm_template_ic (bool): Whether to mask inter-chain template contacts.
        include_pae_matrix (bool): Whether to return the full PAE matrix.
        device (str): Device for AF2 execution.
        seed (int | None): Base seed for deterministic AF2 evaluations.
    """

    target_pdb: str = ConfigField(
        default="",
        title="Target PDB",
        description="Target+binder template PDB content or path.",
    )
    binder_input_index: int = ConfigField(
        default=0,
        title="Binder Input",
        description="Input slot containing the optimizable binder.",
        ge=0,
    )
    target_input_indices: list[int] = ConfigField(
        default_factory=lambda: [1],
        title="Target Inputs",
        description="Input slots containing frozen target chains.",
    )
    target_chains: list[str] = ConfigField(
        default_factory=lambda: ["A"],
        title="Target Chains",
        description="Target chain IDs in the template PDB.",
    )
    binder_chain: str | None = ConfigField(
        default=None,
        title="Binder Chain",
        description="Binder template chain to redesign; None designs the binder de novo (no template).",
    )
    target_hotspot: str | None = ConfigField(
        default=None,
        title="Target Hotspot",
        description="Comma-separated target hotspot residue IDs.",
    )
    design_positions: list[int] | None = ConfigField(
        default=None,
        title="Design Positions",
        description="Zero-based binder positions being designed; restricts interface and template losses.",
    )
    omit_aas: list[AminoAcid] | None = ConfigField(
        default=None,
        title="Omit Amino Acids",
        description="Amino acids omitted during AF2 optimization.",
    )
    num_recycles: int = ConfigField(
        default=3,
        title="Recycle Count",
        description="Number of AF2 recycle iterations.",
        ge=0,
        le=48,
    )
    recycle_mode: Literal["last", "sample", "average", "first"] = ConfigField(
        default="last",
        title="Recycle Mode",
        description="How to combine AF2 recycle iterations: last, sample, average, or first.",
    )
    model_num: int = ConfigField(
        default=1,
        title="Model Number",
        description="AF2 model parameter set number.",
        ge=1,
        le=5,
    )
    intra_contact_num: int = ConfigField(
        default=2,
        title="Intra Contacts",
        description="Intra-chain contacts per residue.",
        ge=1,
    )
    intra_contact_cutoff: float = ConfigField(
        default=14.0,
        title="Intra Cutoff (Å)",
        description="Intra-chain contact distance cutoff in Ångströms.",
        gt=0.0,
    )
    inter_contact_num: int = ConfigField(
        default=1,
        title="Inter Contacts",
        description="Inter-chain contacts per residue.",
        ge=1,
    )
    inter_contact_cutoff: float = ConfigField(
        default=21.6875,
        title="Inter Cutoff (Å)",
        description="Inter-chain contact distance cutoff in Ångströms.",
        gt=0.0,
    )
    framework_contact_offset: float | None = ConfigField(
        default=None,
        title="Framework Offset",
        description="Offset of the framework contact penalty that replaces i_con; None keeps i_con.",
        gt=0.0,
    )
    bias_redesign: float | None = ConfigField(
        default=None,
        title="Bias Redesign",
        description="Logit bias toward the template binder residue at positions outside design_positions.",
        gt=0.0,
    )
    pae_pair_with_all: bool = ConfigField(
        default=False,
        title="PAE With All",
        description="Pair the binder with every residue in pae, not only itself.",
    )
    penalize_design_secondary_structure: bool = ConfigField(
        default=False,
        title="Penalize Design SS",
        description="Make helix and beta_strand penalize those structures within design_positions.",
    )
    sample_models: bool = ConfigField(
        default=False,
        title="Sample Models",
        description="Whether to sample AF2 model parameters.",
    )
    use_multimer: bool = ConfigField(
        default=True,
        title="Use Multimer",
        description="Whether to use multimer model parameters.",
    )
    rm_target_seq: bool = ConfigField(
        default=True,
        title="Mask Target Seq",
        description="Whether to mask the target template sequence.",
    )
    rm_target_sc: bool = ConfigField(
        default=False,
        title="Mask Target Side Chains",
        description="Whether to mask target template side chains.",
    )
    rm_template_ic: bool = ConfigField(
        default=True,
        title="Mask Template Contacts",
        description="Whether to mask inter-chain template contacts.",
    )
    include_pae_matrix: bool = ConfigField(
        default=False,
        title="Include PAE",
        description="Whether to return the full PAE matrix.",
    )
    device: str = ConfigField(
        default="cuda",
        title="Device",
        description="Device for AF2 execution.",
    )
    seed: int | None = ConfigField(
        default=None,
        title="Seed",
        description="Base seed for deterministic AF2 evaluations.",
        ge=0,
    )
    _evaluation_seed_offset: int = PrivateAttr(default=0)

    @field_validator("target_chains", mode="before")
    @classmethod
    def _normalize_target_chains(cls, value: Any) -> list[str]:
        """Accept comma-separated chain IDs or explicit lists."""
        raw_chain_ids = [value] if isinstance(value, str) else value
        if not isinstance(raw_chain_ids, (list, tuple)) or not all(isinstance(c, str) for c in raw_chain_ids):
            raise ValueError("target_chains must be a string or list of strings.")
        chains = [chain.strip() for raw in raw_chain_ids for chain in raw.split(",") if chain.strip()]
        if not chains:
            raise ValueError("target_chains must contain at least one chain ID.")
        return chains

    @field_validator("target_input_indices", mode="before")
    @classmethod
    def _normalize_target_input_indices(cls, value: Any) -> list[int]:
        """Accept comma-separated indices or explicit integer lists."""
        if isinstance(value, str):
            value = [chunk.strip() for chunk in value.split(",") if chunk.strip()]
        elif isinstance(value, int):
            value = [value]
        if not isinstance(value, (list, tuple)):
            raise ValueError("target_input_indices must be an int or list of ints.")
        try:
            indices = [int(v) for v in value]
        except (TypeError, ValueError) as exc:
            raise ValueError("target_input_indices must contain integers.") from exc
        if not indices:
            raise ValueError("target_input_indices must contain at least one index.")
        if any(i < 0 for i in indices):
            raise ValueError("target_input_indices must be non-negative.")
        return indices

    @model_validator(mode="after")
    def _validate_roles(self) -> "AlphaFold2BinderStructureConfig":
        """Validate static role configuration."""
        if len(set(self.target_input_indices)) != len(self.target_input_indices):
            raise ValueError("target_input_indices cannot contain duplicates.")
        if self.binder_input_index in self.target_input_indices:
            raise ValueError("binder_input_index cannot also be a target input.")
        if len(self.target_chains) != len(self.target_input_indices) and len(self.target_input_indices) != 1:
            raise ValueError(
                "target_chains must map to target_input_indices one-to-one, or all target chains "
                "may share a single target input slot (de-novo concatenated target)."
            )
        if self.bias_redesign is not None and self.binder_chain is None:
            raise ValueError("bias_redesign biases toward a template binder; set binder_chain.")
        return self

    @classmethod
    def germinal_vhh_preset(
        cls, target_pdb: str, binder_chain: str = "H", target_chains: list[str] | str = "A"
    ) -> "AlphaFold2BinderStructureConfig":
        """Create the AF2 binder config for Germinal's VHH redesign.

        Args:
            target_pdb (str): Target+binder template PDB content or path.
            binder_chain (str): Binder chain ID in the template PDB.
            target_chains (list[str] | str): Target chain ID list or comma string.
        """
        chains = cls._normalize_target_chains(target_chains)
        return cls(
            target_pdb=target_pdb,
            binder_chain=binder_chain,
            target_chains=chains,
            target_input_indices=list(range(1, 1 + len(chains))),
            omit_aas=["C"],
            bias_redesign=10.0,
            inter_contact_num=10,
            inter_contact_cutoff=20.0,
            framework_contact_offset=1.0,
            pae_pair_with_all=True,
            penalize_design_secondary_structure=True,
            sample_models=True,
        )


class AlphaFold2DesignStructureConfig(BaseConfig):
    """Configuration for the single-chain AF2 design backends; used as is for hallucination.

    Hallucination folds the designed chain alone, with no target and no reference backbone. The
    fixed-backbone backend adds the reference in :class:`AlphaFold2FixBBStructureConfig`.

    Attributes:
        omit_aas (list[AminoAcid] | None): Amino acids the softmax branch never picks.
        num_recycles (int): Number of AF2 recycle iterations.
        recycle_mode (Literal["last", "sample", "average", "first"]): Recycle output mode.
        model_num (int): AF2 model parameter set number.
        sample_models (bool): Whether to sample AF2 model parameters.
        dropout (bool): Keep ColabDesign's dropout on; False makes the terms deterministic per seed.
        intra_contact_num (int | None): Contacts per residue in ``con``; None keeps ColabDesign's default.
        intra_contact_cutoff (float | None): ``con`` cutoff in Angstroms; None keeps ColabDesign's default.
        include_pae_matrix (bool): Whether to return the full PAE matrix.
        device (str): Device for AF2 execution.
        seed (int | None): Base seed for deterministic AF2 evaluations.
    """

    omit_aas: list[AminoAcid] | None = ConfigField(
        default=None,
        title="Omit Amino Acids",
        description="Amino acids the softmax never picks at designed positions.",
    )
    num_recycles: int = ConfigField(
        default=3, title="Recycle Count", description="Number of AF2 recycle iterations.", ge=0, le=48
    )
    recycle_mode: Literal["last", "sample", "average", "first"] = ConfigField(
        default="last",
        title="Recycle Mode",
        description="How to combine AF2 recycle iterations: last, sample, average, or first.",
    )
    model_num: int = ConfigField(
        default=1, title="Model Number", description="AF2 model parameter set number.", ge=1, le=5
    )
    sample_models: bool = ConfigField(
        default=False, title="Sample Models", description="Whether to sample AF2 model parameters."
    )
    dropout: bool = ConfigField(
        default=True,
        title="Dropout",
        description="Keep ColabDesign dropout on; False makes terms deterministic per seed.",
    )
    intra_contact_num: int | None = ConfigField(
        default=None,
        title="Intra Contacts",
        description="Contacts per residue in con; None keeps ColabDesign's default.",
        ge=1,
    )
    intra_contact_cutoff: float | None = ConfigField(
        default=None,
        title="Intra Cutoff (Å)",
        description="Contact cutoff of con in Ångströms; None keeps ColabDesign's default.",
        gt=0.0,
    )
    include_pae_matrix: bool = ConfigField(
        default=False, title="Include PAE", description="Whether to return the full PAE matrix."
    )
    device: str = ConfigField(default="cuda", title="Device", description="Device for AF2 execution.")
    seed: int | None = ConfigField(
        default=None, title="Seed", description="Base seed for deterministic AF2 evaluations.", ge=0
    )
    _evaluation_seed_offset: int = PrivateAttr(default=0)


class AlphaFold2FixBBStructureConfig(AlphaFold2DesignStructureConfig):
    """Configuration for the AF2 fixed-backbone design backend: a sequence for a reference chain.

    The designed chain is the whole of ``reference_chain``, so the designed segment must have one
    residue per residue of that chain. As a gradient objective fixbb is experimental: from a random
    start it settles far from the native, so prefer ProteinMPNN/LigandMPNN for design and use its
    distogram CCE as a forward score.

    Attributes:
        reference_pdb (str): Reference PDB content or path holding the backbone to reproduce.
        reference_chain (str): Chain of ``reference_pdb`` whose backbone the sequence should fold into.
        omit_aas (list[AminoAcid] | None): Inherited; see :class:`AlphaFold2DesignStructureConfig`.
        num_recycles (int): Inherited; see :class:`AlphaFold2DesignStructureConfig`.
        recycle_mode (Literal["last", "sample", "average", "first"]): Inherited.
        model_num (int): Inherited; see :class:`AlphaFold2DesignStructureConfig`.
        sample_models (bool): Inherited; see :class:`AlphaFold2DesignStructureConfig`.
        dropout (bool): Inherited; see :class:`AlphaFold2DesignStructureConfig`.
        intra_contact_num (int | None): Inherited; see :class:`AlphaFold2DesignStructureConfig`.
        intra_contact_cutoff (float | None): Inherited; see :class:`AlphaFold2DesignStructureConfig`.
        include_pae_matrix (bool): Inherited; see :class:`AlphaFold2DesignStructureConfig`.
        device (str): Inherited; see :class:`AlphaFold2DesignStructureConfig`.
        seed (int | None): Inherited; see :class:`AlphaFold2DesignStructureConfig`.
    """

    reference_pdb: str = ConfigField(
        default="",
        title="Reference PDB",
        description="Reference PDB content or path holding the backbone to reproduce.",
    )
    reference_chain: str = ConfigField(
        default="A",
        title="Reference Chain",
        description="Chain of reference_pdb whose backbone the sequence should fold into.",
    )

    def reference_structure(self) -> Structure:
        """Parse ``reference_pdb`` and check that it holds ``reference_chain``.

        Returns:
            Structure: The reference structure.

        Raises:
            ValueError: If ``reference_pdb`` is empty or lacks ``reference_chain``.
        """
        if not self.reference_pdb:
            raise ValueError("alphafold2_fixbb_config.reference_pdb must be a non-empty PDB string or file path.")
        structure = Structure(structure=self.reference_pdb)  # path or content
        chains = structure.get_chain_ids()
        if self.reference_chain not in chains:
            raise ValueError(
                f"alphafold2_fixbb_config.reference_chain={self.reference_chain!r} is not a chain of "
                f"reference_pdb (available: {sorted(chains)})."
            )
        return structure


# Configs ``predict_structures`` dispatches; the AF2 design backends run through their own path.
PredictorConfig = (
    ESMFoldConfig
    | ESMFold2Config
    | AlphaFold3Config
    | Boltz2Config
    | Chai1Config
    | ProtenixConfig
    | Mol1Config
    | OpenDDEConfig
    | OpenDDEV2Config
    | RF3Config
    | AlphaFold2Config
)
StructureToolConfig = PredictorConfig | AlphaFold2BinderStructureConfig | AlphaFold2DesignStructureConfig


def predictor_config(tool_config: StructureToolConfig) -> PredictorConfig:
    """Narrow a structure tool config to one ``predict_structures`` accepts.

    Args:
        tool_config (StructureToolConfig): The active tool's configuration.

    Returns:
        PredictorConfig: ``tool_config`` itself.

    Raises:
        ValueError: If ``tool_config`` is an AF2 design backend's, which ``predict_structures`` cannot run.
    """
    if isinstance(tool_config, AlphaFold2BinderStructureConfig):
        raise ValueError("alphafold2_binder is not a predict_structures backend; it runs through the AF2 binder path.")
    if isinstance(tool_config, AlphaFold2DesignStructureConfig):
        raise ValueError("AF2 hallucination and fixbb are not predict_structures backends; they run their own path.")
    return tool_config


class StructureBasedConstraintConfig(BaseConfig):
    """Base configuration for constraints using structure prediction tools.

    This base class standardizes how structure prediction tools and their
    configurations are specified across all structure-based constraints.
    Each tool has its own dedicated config field.

    Subclasses can optionally restrict which tools are supported by overriding
    the structure_tool field with a narrower Literal type.

    Attributes:
        structure_tool (Literal['auto', 'esmfold', 'esmfold2', 'alphafold3', 'boltz2', 'chai1', 'protenix', 'mol1', 'opendde', 'opendde_v2', 'rf3', 'alphafold2', 'alphafold2_binder', 'alphafold2_hallucination', 'alphafold2_fixbb']): Tool to use for structure prediction. Supported options:
            - "esmfold": ESMFold (Meta AI)
            - "esmfold2": ESMFold2 (Biohub) — all-atom, complex-capable
            - "alphafold3": AlphaFold 3 (Google DeepMind)
            - "boltz2": Boltz2 (MIT)
            - "chai1": Chai-1 (Chai Discovery)
            - "protenix": Protenix (ByteDance)
            - "mol1": Mol-1 (Molence Bio)
            - "opendde": OpenDDE
            - "opendde_v2": OpenDDE-v2
            - "rf3": RoseTTAFold3 (IPD)
            - "alphafold2": AlphaFold2 general multimer structure predictor (forward-only)
            - "alphafold2_binder": AlphaFold2 binder-design backend (target + binder)
            - "alphafold2_hallucination": AlphaFold2 single-chain hallucination backend (no reference)
            - "alphafold2_fixbb": AlphaFold2 fixed-backbone design backend (sequence for a reference chain)
            - "auto": chosen from the chains being predicted: Boltz2 when any chain is a
              small-molecule ligand, otherwise ESMFold2 (proteins, DNA, RNA). In a
              gradient-compiled check, ESMFold, whose pLDDT/pTM/PAE gradients match the score.
            Default is "auto".

        esmfold_config (ESMFoldConfig): Configuration for ESMFold structure prediction.
            Used when ``structure_tool == "esmfold"``.

        esmfold2_config (ESMFold2Config): Configuration for ESMFold2 structure prediction.
            Used when ``structure_tool == "esmfold2"``.

        alphafold3_config (AlphaFold3Config): Configuration for AlphaFold3 structure prediction.
            Used when ``structure_tool == "alphafold3"``.

        boltz2_config (Boltz2Config): Configuration for Boltz2 structure prediction.
            Used when ``structure_tool == "boltz2"``.

        chai1_config (Chai1Config): Configuration for Chai1 structure prediction.
            Used when ``structure_tool == "chai1"``.

        protenix_config (ProtenixConfig): Configuration for Protenix structure prediction.
            Used when ``structure_tool == "protenix"``.

        mol1_config (Mol1Config): Configuration for Mol-1 structure prediction.
            Used when ``structure_tool == "mol1"``.

        opendde_config (OpenDDEConfig): Configuration for OpenDDE structure prediction.
            Used when ``structure_tool == "opendde"``.

        opendde_v2_config (OpenDDEV2Config): Configuration for OpenDDE-v2 structure prediction.
            Used when ``structure_tool == "opendde_v2"``.

        rf3_config (RF3Config): Configuration for RF3 structure prediction.
            Used when ``structure_tool == "rf3"``.

        alphafold2_config (AlphaFold2Config): Configuration for the general AlphaFold2
            multimer structure predictor. Used when ``structure_tool == "alphafold2"``.

        alphafold2_binder_config (AlphaFold2BinderStructureConfig): Configuration
            for the AF2 binder-design backend. Used when
            ``structure_tool == "alphafold2_binder"``.

        alphafold2_hallucination_config (AlphaFold2DesignStructureConfig): Configuration for the AF2
            hallucination backend. Used when ``structure_tool == "alphafold2_hallucination"``.

        alphafold2_fixbb_config (AlphaFold2FixBBStructureConfig): Configuration for the AF2
            fixed-backbone backend, including its reference. Used when ``structure_tool == "alphafold2_fixbb"``.

    Example:
        >>> config = MyConstraintConfig(structure_tool="esmfold", esmfold_config=ESMFoldConfig(device="cuda"))
        >>>
        >>> config = MyConstraintConfig(structure_tool="alphafold3", alphafold3_config={"seeds": [0, 1]})
    """

    structure_tool: Literal[
        "auto",
        "esmfold",
        "esmfold2",
        "alphafold3",
        "boltz2",
        "chai1",
        "protenix",
        "mol1",
        "opendde",
        "opendde_v2",
        "rf3",
        "alphafold2",
        "alphafold2_binder",
        "alphafold2_hallucination",
        "alphafold2_fixbb",
    ] = ConfigField(
        title="Structure Prediction Tool",
        default="auto",
        description="Predictor; auto picks by chain types (boltz2 with ligands, else esmfold2).",
    )

    esmfold_config: ESMFoldConfig = ConfigField(
        default_factory=ESMFoldConfig,
        title="ESMFold Configuration",
        description="Configuration for ESMFold structure prediction.",
    )
    esmfold2_config: ESMFold2Config = ConfigField(
        default_factory=ESMFold2Config,
        title="ESMFold2 Configuration",
        description="Configuration for ESMFold2 structure prediction.",
    )
    alphafold3_config: AlphaFold3Config = ConfigField(
        default_factory=AlphaFold3Config,
        title="AlphaFold3 Configuration",
        description="Configuration for AlphaFold3 structure prediction.",
    )
    boltz2_config: Boltz2Config = ConfigField(
        default_factory=Boltz2Config,
        title="Boltz2 Configuration",
        description="Configuration for Boltz2 structure prediction.",
    )
    chai1_config: Chai1Config = ConfigField(
        default_factory=Chai1Config,
        title="Chai1 Configuration",
        description="Configuration for Chai1 structure prediction.",
    )
    protenix_config: ProtenixConfig = ConfigField(
        default_factory=ProtenixConfig,
        title="Protenix Configuration",
        description="Configuration for Protenix structure prediction.",
    )
    mol1_config: Mol1Config = ConfigField(
        default_factory=Mol1Config,
        title="Mol-1 Configuration",
        description="Configuration for Mol-1 structure prediction.",
    )
    opendde_config: OpenDDEConfig = ConfigField(
        default_factory=OpenDDEConfig,
        title="OpenDDE Configuration",
        description="Configuration for OpenDDE structure prediction.",
    )
    opendde_v2_config: OpenDDEV2Config = ConfigField(
        default_factory=OpenDDEV2Config,
        title="OpenDDE-v2 Configuration",
        description="Configuration for OpenDDE-v2 structure prediction.",
    )
    rf3_config: RF3Config = ConfigField(
        default_factory=RF3Config,
        title="RF3 Configuration",
        description="Configuration for RF3 structure prediction.",
    )
    alphafold2_config: AlphaFold2Config = ConfigField(
        default_factory=AlphaFold2Config,
        title="AlphaFold2 Configuration",
        description="Configuration for the general AlphaFold2 multimer structure predictor.",
    )
    alphafold2_binder_config: AlphaFold2BinderStructureConfig = ConfigField(
        default_factory=AlphaFold2BinderStructureConfig,
        title="AF2 Binder Config",
        description="Configuration for the AF2 binder-design backend.",
    )
    alphafold2_hallucination_config: AlphaFold2DesignStructureConfig = ConfigField(
        default_factory=AlphaFold2DesignStructureConfig,
        title="AF2 Hallucination Config",
        description="Configuration for the AF2 single-chain hallucination backend.",
    )
    alphafold2_fixbb_config: AlphaFold2FixBBStructureConfig = ConfigField(
        default_factory=AlphaFold2FixBBStructureConfig,
        title="AF2 FixBB Config",
        description="Configuration for the AF2 fixed-backbone design backend.",
    )

    #: Why a subclass that narrows ``structure_tool`` refuses each predictor it leaves out. The default
    #: suits the nucleic-acid constraints; a subclass narrowing for another reason sets its own.
    _refused_tool_reasons: ClassVar[dict[str, str]] = _NUCLEIC_ACID_REFUSALS

    @field_validator("structure_tool", mode="before")
    @classmethod
    def _explain_refused_tool(cls, value: Any) -> Any:
        """Say why a predictor is refused, where a subclass narrows the choices."""
        allowed = get_args(cls.model_fields["structure_tool"].annotation)
        reason = cls._refused_tool_reasons.get(value) if isinstance(value, str) else None
        if reason is not None and allowed and value not in allowed:
            raise ValueError(f"{value!r} {reason}. Use one of: {', '.join(allowed)}.")
        return value

    @property
    def tool_config(self) -> StructureToolConfig:
        """Return the active tool configuration based on structure_tool.

        For ``"auto"`` this is the ESMFold2 configuration (what protein and nucleic-acid batches use); call
        ``config_for_tool(resolve_structure_tool(...))`` when the batch may contain ligands.
        """
        return self.config_for_tool(
            AUTO_DEFAULT_TOOL if self.structure_tool == AUTO_STRUCTURE_TOOL else self.structure_tool
        )

    def config_for_tool(self, tool: str) -> StructureToolConfig:
        """Return the configuration for a concrete tool name.

        Args:
            tool (str): A concrete predictor name (not ``"auto"``).
        """
        configs: dict[str, StructureToolConfig] = {
            "esmfold": self.esmfold_config,
            "esmfold2": self.esmfold2_config,
            "alphafold3": self.alphafold3_config,
            "boltz2": self.boltz2_config,
            "chai1": self.chai1_config,
            "protenix": self.protenix_config,
            "mol1": self.mol1_config,
            "opendde": self.opendde_config,
            "opendde_v2": self.opendde_v2_config,
            "rf3": self.rf3_config,
            "alphafold2": self.alphafold2_config,
            "alphafold2_binder": self.alphafold2_binder_config,
            "alphafold2_hallucination": self.alphafold2_hallucination_config,
            "alphafold2_fixbb": self.alphafold2_fixbb_config,
        }
        return configs[tool]

    @model_validator(mode="after")
    def _validate_active_tool(self) -> "StructureBasedConstraintConfig":
        """Validate selected tool config only when the tool is active."""
        if self.structure_tool == "alphafold2_binder" and not self.alphafold2_binder_config.target_pdb:
            raise ValueError("alphafold2_binder_config.target_pdb must be a non-empty PDB string or file path.")
        if self.structure_tool == "alphafold2_fixbb":
            self.alphafold2_fixbb_config.reference_structure()
        return self


class AF2BinderStructureConstraintConfig(StructureBasedConstraintConfig):
    """Configuration for constraints only the AF2 binder backend can evaluate.

    The geometry losses (contact, interface contact, radius of gyration, helix, beta strand, distogram
    cross-entropy, termini distance) and the interface-local confidence metrics (ipLDDT, iPAE) come from
    the AF2 binder backend alone, so ``structure_tool`` admits only ``"alphafold2_binder"``. Any other
    predictor is refused when the config is built, not when the constraint first runs.

    Attributes:
        structure_tool (Literal['alphafold2_binder']): The AF2 binder backend, the only source of these
            quantities. Defaults to it, so ``alphafold2_binder_config.target_pdb`` must be set.
        esmfold_config (ESMFoldConfig): Inherited; unused.
        esmfold2_config (ESMFold2Config): Inherited; unused.
        alphafold3_config (AlphaFold3Config): Inherited; unused.
        boltz2_config (Boltz2Config): Inherited; unused.
        chai1_config (Chai1Config): Inherited; unused.
        protenix_config (ProtenixConfig): Inherited; unused.
        mol1_config (Mol1Config): Inherited; unused.
        opendde_config (OpenDDEConfig): Inherited; unused.
        opendde_v2_config (OpenDDEV2Config): Inherited; unused.
        rf3_config (RF3Config): Inherited; unused.
        alphafold2_config (AlphaFold2Config): Inherited; unused.
        alphafold2_binder_config (AlphaFold2BinderStructureConfig): AF2 binder backend configuration
            (target PDB, binder/target inputs, model settings).
        alphafold2_hallucination_config (AlphaFold2DesignStructureConfig): Inherited; unused (refused).
        alphafold2_fixbb_config (AlphaFold2FixBBStructureConfig): Inherited; unused (refused).
    """

    _refused_tool_reasons: ClassVar[dict[str, str]] = _AF2_BINDER_ONLY_REFUSALS

    structure_tool: Literal["alphafold2_binder"] = ConfigField(
        title="Structure Prediction Tool",
        default="alphafold2_binder",
        description="The AF2 binder backend, the only source of these losses and interface metrics.",
    )


class AF2StructureConstraintConfig(StructureBasedConstraintConfig):
    """Configuration for AF2 losses every AF2 design backend computes (intra-chain contact, helix).

    The binder, hallucination and fixed-backbone backends all offer these quantities for the designed
    chain; no ``predict_structures`` predictor does.

    Attributes:
        structure_tool (Literal['alphafold2_binder', 'alphafold2_hallucination', 'alphafold2_fixbb']): AF2
            design backend computing the loss. Defaults to the binder backend.
        esmfold_config (ESMFoldConfig): Inherited; unused.
        esmfold2_config (ESMFold2Config): Inherited; unused.
        alphafold3_config (AlphaFold3Config): Inherited; unused.
        boltz2_config (Boltz2Config): Inherited; unused.
        chai1_config (Chai1Config): Inherited; unused.
        protenix_config (ProtenixConfig): Inherited; unused.
        mol1_config (Mol1Config): Inherited; unused.
        opendde_config (OpenDDEConfig): Inherited; unused.
        opendde_v2_config (OpenDDEV2Config): Inherited; unused.
        rf3_config (RF3Config): Inherited; unused.
        alphafold2_config (AlphaFold2Config): Inherited; unused.
        alphafold2_binder_config (AlphaFold2BinderStructureConfig): Binder backend configuration.
        alphafold2_hallucination_config (AlphaFold2DesignStructureConfig): Hallucination backend configuration.
        alphafold2_fixbb_config (AlphaFold2FixBBStructureConfig): Fixed-backbone backend configuration.
    """

    _refused_tool_reasons: ClassVar[dict[str, str]] = _AF2_ONLY_REFUSALS

    structure_tool: Literal["alphafold2_binder", "alphafold2_hallucination", "alphafold2_fixbb"] = ConfigField(
        title="Structure Prediction Tool",
        default="alphafold2_binder",
        description="AF2 design backend computing the loss: binder, hallucination, or fixbb.",
    )


class AF2DeNovoStructureConstraintConfig(StructureBasedConstraintConfig):
    """Configuration for AF2 shape priors with no reference (radius of gyration, termini, beta strand).

    The binder and hallucination backends offer them; the fixed-backbone backend does not, since its
    reference backbone already fixes the shape (proto-tools AlphaFold2 README, fixbb usage tips).

    Attributes:
        structure_tool (Literal['alphafold2_binder', 'alphafold2_hallucination']): AF2 backend computing the
            loss. Defaults to the binder backend.
        esmfold_config (ESMFoldConfig): Inherited; unused.
        esmfold2_config (ESMFold2Config): Inherited; unused.
        alphafold3_config (AlphaFold3Config): Inherited; unused.
        boltz2_config (Boltz2Config): Inherited; unused.
        chai1_config (Chai1Config): Inherited; unused.
        protenix_config (ProtenixConfig): Inherited; unused.
        mol1_config (Mol1Config): Inherited; unused.
        opendde_config (OpenDDEConfig): Inherited; unused.
        opendde_v2_config (OpenDDEV2Config): Inherited; unused.
        rf3_config (RF3Config): Inherited; unused.
        alphafold2_config (AlphaFold2Config): Inherited; unused.
        alphafold2_binder_config (AlphaFold2BinderStructureConfig): Binder backend configuration.
        alphafold2_hallucination_config (AlphaFold2DesignStructureConfig): Hallucination backend configuration.
        alphafold2_fixbb_config (AlphaFold2FixBBStructureConfig): Inherited; unused (fixbb is refused).
    """

    _refused_tool_reasons: ClassVar[dict[str, str]] = {
        **_AF2_ONLY_REFUSALS,
        "alphafold2_fixbb": _NOT_UNDER_FIXBB_REASON,
    }

    structure_tool: Literal["alphafold2_binder", "alphafold2_hallucination"] = ConfigField(
        title="Structure Prediction Tool",
        default="alphafold2_binder",
        description="AF2 backend computing the loss: binder or hallucination (fixbb omits it).",
    )


class AF2ReferenceStructureConstraintConfig(StructureBasedConstraintConfig):
    """Configuration for AF2 losses against a reference structure (distogram cross-entropy).

    The binder backend compares against its template binder chain, the fixed-backbone backend against
    its reference chain; hallucination has no reference.

    Attributes:
        structure_tool (Literal['alphafold2_binder', 'alphafold2_fixbb']): AF2 backend computing the loss.
            Defaults to the binder backend.
        esmfold_config (ESMFoldConfig): Inherited; unused.
        esmfold2_config (ESMFold2Config): Inherited; unused.
        alphafold3_config (AlphaFold3Config): Inherited; unused.
        boltz2_config (Boltz2Config): Inherited; unused.
        chai1_config (Chai1Config): Inherited; unused.
        protenix_config (ProtenixConfig): Inherited; unused.
        mol1_config (Mol1Config): Inherited; unused.
        opendde_config (OpenDDEConfig): Inherited; unused.
        opendde_v2_config (OpenDDEV2Config): Inherited; unused.
        rf3_config (RF3Config): Inherited; unused.
        alphafold2_config (AlphaFold2Config): Inherited; unused.
        alphafold2_binder_config (AlphaFold2BinderStructureConfig): Binder backend configuration.
        alphafold2_hallucination_config (AlphaFold2DesignStructureConfig): Inherited; unused (refused).
        alphafold2_fixbb_config (AlphaFold2FixBBStructureConfig): Fixed-backbone backend configuration.
    """

    _refused_tool_reasons: ClassVar[dict[str, str]] = {
        **_AF2_ONLY_REFUSALS,
        "alphafold2_hallucination": _NO_REFERENCE_REASON,
    }

    structure_tool: Literal["alphafold2_binder", "alphafold2_fixbb"] = ConfigField(
        title="Structure Prediction Tool",
        default="alphafold2_binder",
        description="AF2 backend computing the loss: binder (template) or fixbb (reference).",
    )
