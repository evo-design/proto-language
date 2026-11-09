"""Structure-derived developability constraints.

Each constraint folds the proposal tuple as one complex with the configured
``StructureBasedConstraintConfig`` predictor, then scores the predicted
structure with a proto-tools structure-scoring tool. Scores lie in ``[0, 1]``
(lower is better) and the predicted ``Structure`` attaches to slot 0.

Constraints:
- dssp-secondary-structure: DSSP helix/sheet/loop percentages vs. target ranges.
- pyrosetta-sap: PyRosetta Spatial Aggregation Propensity (solubility proxy).
- pdockq2: pDockQ2 interface quality of a multi-chain complex.

Examples:
    Keep a designed protein mostly helical:

    >>> from proto_language.core import Constraint, Segment
    >>> protein = Segment(length=80, sequence_type="protein")
    >>> dssp = Constraint(
    ...     inputs=[protein],
    ...     function=dssp_secondary_structure_constraint,
    ...     function_config={"min_helix_pct": 60.0},
    ... )  # Constraint
"""

from typing import Any, Literal

from proto_tools import Complex, Structure, predict_structures
from proto_tools.entities.structures.selection import ChainSelection, SingleChainSelection
from proto_tools.tools.structure_scoring.dssp.dssp import (
    DSSPSecondaryStructureConfig,
    DSSPSecondaryStructureInput,
    DSSPStructureInput,
    run_dssp_secondary_structure,
)
from proto_tools.tools.structure_scoring.pdockq2.pdockq2 import PDockQ2Config, PDockQ2Input, run_pdockq2
from proto_tools.tools.structure_scoring.pyrosetta.pyrosetta_sap import (
    PyRosettaSAPConfig,
    PyRosettaSAPInput,
    run_pyrosetta_sap,
)
from proto_tools.tools.structure_scoring.pyrosetta.shared_data_models import ScoringStructureInput
from pydantic import model_validator

from proto_language.constraint.constraint_registry import constraint
from proto_language.constraint.protein_structure.structure_constraint_config import (
    StructureBasedConstraintConfig,
)
from proto_language.core import ConstraintOutput, Sequence
from proto_language.utils import MAX_ENERGY, MIN_ENERGY, calculate_percentage_range_deviation
from proto_language.utils.base import ConfigField

_PREDICTION_TOOLS = [
    "esmfold-prediction",
    "esmfold2-prediction",
    "alphafold3-prediction",
    "boltz2-prediction",
    "chai1-prediction",
    "protenix-prediction",
    "alphafold2-prediction",
]


def _predict(
    input_sequences: list[tuple[Sequence, ...]],
    config: StructureBasedConstraintConfig,
    tool_config: Any = None,
) -> list[Structure]:
    """Fold each proposal tuple as one complex with the configured predictor."""
    complexes = [
        Complex(chains=[{"sequence": seq.sequence, "entity_type": seq.sequence_type} for seq in proposal])
        for proposal in input_sequences
    ]
    output = predict_structures(complexes, config.structure_tool, tool_config or config.tool_config, msas=None)
    if len(output.structures) != len(input_sequences):
        raise RuntimeError(f"Expected {len(input_sequences)} predictions, got {len(output.structures)}.")
    return list(output.structures)


def _output(score: float, metadata: dict[str, Any], structure: Structure, n_segments: int) -> ConstraintOutput:
    """Build a result carrying the predicted complex on slot 0."""
    metadata.update({"pdb_output": structure.structure_pdb})
    return ConstraintOutput(score=score, metadata=metadata, structures=(structure,) + (None,) * (n_segments - 1))


# ============================================================================
# dssp-secondary-structure
# ============================================================================


class DSSPSecondaryStructureConstraintConfig(StructureBasedConstraintConfig):
    """Config for the DSSP secondary-structure composition constraint.

    Percentages are DSSP helix (H/G/I), sheet (E) and loop (other) fractions of
    the first input chain, on a 0-100 scale.

    Attributes:
        min_helix_pct (float): Minimum acceptable helix percentage.
        max_helix_pct (float): Maximum acceptable helix percentage.
        min_sheet_pct (float): Minimum acceptable sheet percentage.
        max_sheet_pct (float): Maximum acceptable sheet percentage.
        min_loop_pct (float): Minimum acceptable loop percentage.
        max_loop_pct (float): Maximum acceptable loop percentage.
        structure_tool (Literal['esmfold', 'esmfold2', 'alphafold3', 'boltz2', 'chai1', 'protenix', 'alphafold2']): Structure predictor.
        esmfold_config (ESMFoldConfig): ESMFold config (used when structure_tool="esmfold").
        esmfold2_config (ESMFold2Config): ESMFold2 config (used when structure_tool="esmfold2").
        alphafold3_config (AlphaFold3Config): AlphaFold3 config (used when structure_tool="alphafold3").
        boltz2_config (Boltz2Config): Boltz2 config (used when structure_tool="boltz2").
        chai1_config (Chai1Config): Chai1 config (used when structure_tool="chai1").
        protenix_config (ProtenixConfig): Protenix config (used when structure_tool="protenix").
        alphafold2_config (AlphaFold2Config): AlphaFold2 config (used when structure_tool="alphafold2").
        alphafold2_binder_config (AlphaFold2BinderStructureConfig): Unused; alphafold2_binder is not supported.
    """

    min_helix_pct: float = ConfigField(default=0.0, ge=0, le=100, title="Min Helix %", description="Min helix %.")
    max_helix_pct: float = ConfigField(default=100.0, ge=0, le=100, title="Max Helix %", description="Max helix %.")
    min_sheet_pct: float = ConfigField(default=0.0, ge=0, le=100, title="Min Sheet %", description="Min sheet %.")
    max_sheet_pct: float = ConfigField(default=100.0, ge=0, le=100, title="Max Sheet %", description="Max sheet %.")
    min_loop_pct: float = ConfigField(default=0.0, ge=0, le=100, title="Min Loop %", description="Min loop %.")
    max_loop_pct: float = ConfigField(default=100.0, ge=0, le=100, title="Max Loop %", description="Max loop %.")

    structure_tool: Literal["esmfold", "esmfold2", "alphafold3", "boltz2", "chai1", "protenix", "alphafold2"] = (
        ConfigField(
            title="Structure Prediction Tool",
            default="esmfold",
            description="Predictor: esmfold/esmfold2/alphafold3/boltz2/chai1/protenix/alphafold2.",
        )
    )

    @model_validator(mode="after")
    def _validate_ranges(self) -> "DSSPSecondaryStructureConstraintConfig":
        """Ensure each min/max range is ordered."""
        for name in ("helix", "sheet", "loop"):
            if getattr(self, f"min_{name}_pct") > getattr(self, f"max_{name}_pct"):
                raise ValueError(f"min_{name}_pct must be <= max_{name}_pct")
        return self


@constraint(
    key="dssp-secondary-structure",
    label="DSSP Secondary Structure",
    config=DSSPSecondaryStructureConstraintConfig,
    description="Keep predicted helix/sheet/loop percentages (DSSP) within target ranges",
    uses_gpu=True,
    tools_called=[*_PREDICTION_TOOLS, "dssp-secondary-structure"],
    category="protein_structure",
    supported_sequence_types=["protein"],
    input_labels=None,
)
def dssp_secondary_structure_constraint(
    input_sequences: list[tuple[Sequence, ...]],
    config: DSSPSecondaryStructureConstraintConfig,
) -> list[ConstraintOutput]:
    """Score predicted secondary-structure composition against target ranges.

    The score is the mean of the helix, sheet and loop range deviations, each
    computed like ``gc-content`` (0 inside the range, linear outside, capped at 1).

    Args:
        input_sequences (list[tuple[Sequence, ...]]): Per-proposal tuples; the
            first chain is analysed.
        config (DSSPSecondaryStructureConstraintConfig): Target ranges and predictor.

    Returns:
        list[ConstraintOutput]: Per-proposal score in ``[0, 1]`` with
            ``helix_pct`` / ``sheet_pct`` / ``loop_pct`` / ``pdb_output`` metadata.

    Examples:
        >>> from proto_language.core import Constraint, Segment
        >>> protein = Segment(length=80, sequence_type="protein")
        >>> dssp = Constraint(
        ...     inputs=[protein],
        ...     function=dssp_secondary_structure_constraint,
        ...     function_config={"min_helix_pct": 60.0, "max_loop_pct": 30.0},
        ... )
    """
    if not input_sequences:
        return []
    structures = _predict(input_sequences, config)
    output = run_dssp_secondary_structure(
        DSSPSecondaryStructureInput(inputs=[DSSPStructureInput(structure=s) for s in structures]),
        DSSPSecondaryStructureConfig(),
    )
    results: list[ConstraintOutput] = []
    for metrics, structure, proposal in zip(output.results, structures, input_sequences, strict=True):
        pcts = {name: float(getattr(metrics, f"{name}_pct")) for name in ("helix", "sheet", "loop")}
        deviations = [
            calculate_percentage_range_deviation(
                pct, getattr(config, f"min_{name}_pct"), getattr(config, f"max_{name}_pct")
            )
            for name, pct in pcts.items()
        ]
        metadata: dict[str, Any] = {f"{name}_pct": pct for name, pct in pcts.items()}
        metadata.update({"dssp_chain": metrics.chain_id, "structure_tool": config.structure_tool})
        results.append(_output(sum(deviations) / len(deviations), metadata, structure, len(proposal)))
    return results


# ============================================================================
# pyrosetta-sap
# ============================================================================


class PyRosettaSAPConstraintConfig(StructureBasedConstraintConfig):
    """Config for the PyRosetta SAP (aggregation propensity) constraint.

    Attributes:
        max_sap_score (float): SAP score mapped to the worst score 1.0; the score is
            ``min(1, sap / max_sap_score)``. SAP is size-dependent, so tune per design length.
        pyrosetta_config (PyRosettaSAPConfig): PyRosetta SAP runtime settings.
        structure_tool (Literal['esmfold', 'esmfold2', 'alphafold3', 'boltz2', 'chai1', 'protenix', 'alphafold2']): Structure predictor.
        esmfold_config (ESMFoldConfig): ESMFold config (used when structure_tool="esmfold").
        esmfold2_config (ESMFold2Config): ESMFold2 config (used when structure_tool="esmfold2").
        alphafold3_config (AlphaFold3Config): AlphaFold3 config (used when structure_tool="alphafold3").
        boltz2_config (Boltz2Config): Boltz2 config (used when structure_tool="boltz2").
        chai1_config (Chai1Config): Chai1 config (used when structure_tool="chai1").
        protenix_config (ProtenixConfig): Protenix config (used when structure_tool="protenix").
        alphafold2_config (AlphaFold2Config): AlphaFold2 config (used when structure_tool="alphafold2").
        alphafold2_binder_config (AlphaFold2BinderStructureConfig): Unused; alphafold2_binder is not supported.
    """

    max_sap_score: float = ConfigField(
        default=50.0,
        gt=0.0,
        title="Max SAP Score",
        description="SAP score mapped to the worst score 1.0 (score = min(1, sap / max_sap_score)).",
    )
    pyrosetta_config: PyRosettaSAPConfig = ConfigField(
        default_factory=PyRosettaSAPConfig,
        title="PyRosetta Config",
        description="PyRosetta SAP configuration.",
    )
    structure_tool: Literal["esmfold", "esmfold2", "alphafold3", "boltz2", "chai1", "protenix", "alphafold2"] = (
        ConfigField(
            title="Structure Prediction Tool",
            default="esmfold",
            description="Predictor: esmfold/esmfold2/alphafold3/boltz2/chai1/protenix/alphafold2.",
        )
    )


@constraint(
    key="pyrosetta-sap",
    label="PyRosetta SAP",
    config=PyRosettaSAPConstraintConfig,
    description="Penalize surface aggregation propensity (SAP) of the predicted structure",
    uses_gpu=True,
    tools_called=[*_PREDICTION_TOOLS, "pyrosetta-sap"],
    category="protein_structure",
    supported_sequence_types=["protein"],
    input_labels=None,
)
def pyrosetta_sap_constraint(
    input_sequences: list[tuple[Sequence, ...]],
    config: PyRosettaSAPConstraintConfig,
) -> list[ConstraintOutput]:
    """Score the predicted structure's SAP score (lower is more soluble).

    SAP is summed over every chain of the folded complex and mapped to
    ``min(1, sap / max_sap_score)``, mirroring ``protein-globularity``.

    Args:
        input_sequences (list[tuple[Sequence, ...]]): Per-proposal tuples folded as one complex.
        config (PyRosettaSAPConstraintConfig): SAP normalization and predictor.

    Returns:
        list[ConstraintOutput]: Per-proposal score in ``[0, 1]`` with
            ``sap_score`` / ``pdb_output`` metadata.

    Examples:
        >>> from proto_language.core import Constraint, Segment
        >>> protein = Segment(length=80, sequence_type="protein")
        >>> sap = Constraint(
        ...     inputs=[protein],
        ...     function=pyrosetta_sap_constraint,
        ...     function_config={"max_sap_score": 40.0},
        ... )
    """
    if not input_sequences:
        return []
    structures = _predict(input_sequences, config)
    output = run_pyrosetta_sap(
        PyRosettaSAPInput(inputs=[ScoringStructureInput(structure=s) for s in structures]),
        config.pyrosetta_config,
    )
    results: list[ConstraintOutput] = []
    for metrics, structure, proposal in zip(output.results, structures, input_sequences, strict=True):
        sap = float(metrics.sap_score)
        score = min(MAX_ENERGY, max(MIN_ENERGY, sap / config.max_sap_score))
        metadata: dict[str, Any] = {"sap_score": sap, "structure_tool": config.structure_tool}
        results.append(_output(score, metadata, structure, len(proposal)))
    return results


# ============================================================================
# pdockq2
# ============================================================================


class PDockQ2ConstraintConfig(StructureBasedConstraintConfig):
    """Config for the pDockQ2 interface-quality constraint.

    Attributes:
        distance_cutoff (float): CA-CA distance cutoff (Å) for interface contacts.
        structure_tool (Literal['esmfold2', 'alphafold3', 'boltz2', 'chai1', 'protenix', 'alphafold2']): Structure
            predictor. ESMFold is excluded: its multimer PAE includes the chain linker.
        esmfold_config (ESMFoldConfig): Unused; ESMFold is not supported.
        esmfold2_config (ESMFold2Config): ESMFold2 config (used when structure_tool="esmfold2").
        alphafold3_config (AlphaFold3Config): AlphaFold3 config (used when structure_tool="alphafold3").
        boltz2_config (Boltz2Config): Boltz2 config (used when structure_tool="boltz2").
        chai1_config (Chai1Config): Chai1 config (used when structure_tool="chai1").
        protenix_config (ProtenixConfig): Protenix config (used when structure_tool="protenix").
        alphafold2_config (AlphaFold2Config): AlphaFold2 config (used when structure_tool="alphafold2").
        alphafold2_binder_config (AlphaFold2BinderStructureConfig): Unused; alphafold2_binder is not supported.
    """

    distance_cutoff: float = ConfigField(
        default=8.0,
        gt=0.0,
        title="Distance Cutoff (Å)",
        description="CA-CA distance cutoff (Å) for interface contacts; 8.0 matches the published calibration.",
    )
    structure_tool: Literal["esmfold2", "alphafold3", "boltz2", "chai1", "protenix", "alphafold2"] = ConfigField(
        title="Structure Prediction Tool",
        default="boltz2",
        description="Complex predictor: esmfold2/alphafold3/boltz2/chai1/protenix/alphafold2.",
    )


@constraint(
    key="pdockq2",
    label="pDockQ2 Interface",
    config=PDockQ2ConstraintConfig,
    description="Reward confident predicted interfaces in multi-chain complexes (pDockQ2)",
    uses_gpu=True,
    tools_called=[*(t for t in _PREDICTION_TOOLS if t != "esmfold-prediction"), "pdockq2"],
    category="protein_structure",
    supported_sequence_types=["protein"],
    input_labels=None,
)
def pdockq2_constraint(
    input_sequences: list[tuple[Sequence, ...]],
    config: PDockQ2ConstraintConfig,
) -> list[ConstraintOutput]:
    """Score predicted interface quality with pDockQ2 (score = 1 - pDockQ2).

    The first input chain is the binder and the remaining chains are targets.
    The predictor's PAE matrix is enabled automatically; every supported
    predictor emits it with per-residue pLDDT B-factors.

    Args:
        input_sequences (list[tuple[Sequence, ...]]): Per-proposal tuples with at
            least two chains.
        config (PDockQ2ConstraintConfig): Contact cutoff and predictor.

    Returns:
        list[ConstraintOutput]: Per-proposal score in ``[0, 1]`` with ``pdockq2``
            / ``binder_chain`` / ``target_chains`` / ``pdb_output`` metadata.

    Raises:
        ValueError: If a proposal has fewer than two chains.

    Examples:
        >>> from proto_language.core import Constraint, Segment
        >>> binder = Segment(length=60, sequence_type="protein")
        >>> target = Segment(sequence="MKTAYIAKQRQISFVKSHFSRQ", sequence_type="protein")
        >>> interface = Constraint(
        ...     inputs=[binder, target],
        ...     function=pdockq2_constraint,
        ...     function_config={"structure_tool": "boltz2"},
        ... )
    """
    if not input_sequences:
        return []
    if any(len(proposal) < 2 for proposal in input_sequences):
        raise ValueError("pdockq2 requires at least two input chains (binder first, then targets).")
    tool_config = config.tool_config.model_copy(update={"include_pae_matrix": True})
    structures = _predict(input_sequences, config, tool_config)
    pdockq2_config = PDockQ2Config(distance_cutoff=config.distance_cutoff)
    results: list[ConstraintOutput] = []
    for structure, proposal in zip(structures, input_sequences, strict=True):
        chain_ids = structure.get_chain_ids()
        binder, targets = chain_ids[0], list(chain_ids[1:])
        output = run_pdockq2(
            PDockQ2Input(
                structure=structure,
                binder_chain=SingleChainSelection(chain=binder),
                target_chains=ChainSelection(chains=targets),
            ),
            pdockq2_config,
        )
        pdockq2 = float(output.metrics.pdockq2)
        metadata: dict[str, Any] = {
            "pdockq2": pdockq2,
            "binder_chain": binder,
            "target_chains": targets,
            "structure_tool": config.structure_tool,
        }
        results.append(_output(min(MAX_ENERGY, max(MIN_ENERGY, 1.0 - pdockq2)), metadata, structure, len(proposal)))
    return results
