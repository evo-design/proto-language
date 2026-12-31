"""Generic structure prediction confidence constraints.

Normalizes confidence metrics to be between 0 and 1, inclusive, where lower is
better (more confident). AlphaFold2 binder-backed outputs are adapted to the
same predictor-style metric names as the other structure predictors, while
ColabDesign objective values are preserved separately in ``loss_*`` metadata.

Constraints:
- structure-plddt: Average predicted LDDT score
- structure-ptm: Predicted TM-score
- structure-iptm: Interface predicted TM-score (multimer)
- structure-pae: Average predicted aligned error
- structure-composite: Composite of all four above from a single prediction call.
- structure-iplddt: Interface predicted LDDT score
- structure-ipae: Interface predicted aligned error
"""

from dataclasses import dataclass
from logging import getLogger
from typing import Any, ClassVar, Literal

from proto_tools import Complex, Structure, predict_structures
from proto_tools.tools.structure_prediction.shared_data_models import ComplexMSAs

from proto_language.constraint.constraint_registry import constraint
from proto_language.constraint.protein_structure.structure_constraint_config import (
    AF2_DESIGN_TOOLS,
    PAE_MAXIMUM,
    AF2BinderStructureConstraintConfig,
    StructureBasedConstraintConfig,
    predictor_config,
    resolve_metric,
    resolve_structure_tool,
)
from proto_language.core import ConstraintOutput, Sequence
from proto_language.utils import MAX_ENERGY
from proto_language.utils.alphafold2_binder import (
    af2_binder_confidence_output_metadata,
    evaluate_af2_binder_confidence_predictions,
)
from proto_language.utils.alphafold2_design import (
    AF2_DESIGN_CONFIDENCE_LOSS_BY_METRIC,
    af2_design_constraint_output_metadata,
    evaluate_af2_design_predictions,
)
from proto_language.utils.base import ConfigField

logger = getLogger(__name__)


# ============================================================================
# Constants
# ============================================================================

TOOL_AVAILABLE_METRICS: dict[str, set[str]] = {
    "esmfold": {"avg_plddt", "ptm", "avg_pae"},
    "esmfold2": {"avg_plddt", "ptm", "iptm", "avg_pae"},
    "alphafold3": {"avg_plddt", "ptm", "iptm", "avg_pae"},
    "boltz2": {"avg_plddt", "ptm", "iptm", "avg_pae"},
    "chai1": {"avg_plddt", "ptm", "iptm", "avg_pae"},
    "protenix": {"avg_plddt", "ptm", "iptm", "avg_pae"},
    "mol1": {"avg_plddt", "ptm", "iptm", "avg_pae"},
    "opendde": {"avg_plddt", "ptm", "iptm", "avg_pae"},
    "opendde_v2": {"avg_plddt", "ptm", "iptm", "avg_pae"},
    "rf3": {"avg_plddt", "ptm", "iptm", "avg_pae"},
    "alphafold2": {"avg_plddt", "ptm", "iptm", "avg_pae"},
    "alphafold2_binder": {"avg_plddt", "ptm", "iptm", "avg_pae", "iplddt", "ipae"},
    # A single designed chain: the tools report iptm as 0.0, which is not an interface score.
    "alphafold2_hallucination": {"avg_plddt", "ptm", "avg_pae"},
    "alphafold2_fixbb": {"avg_plddt", "ptm", "avg_pae"},
    "auto": {"avg_plddt", "ptm", "iptm", "avg_pae"},  # what ESMFold2 and Boltz2 both report
}
COMPOSITE_REQUIRED_METRICS: frozenset[str] = frozenset({"avg_plddt", "iptm", "ptm", "avg_pae"})
COMPOSITE_SUPPORTED_TOOLS: frozenset[str] = frozenset(
    {
        "auto",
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
    }
)

# Predictors that report ``avg_pae`` only with ``include_pae_matrix=True`` (OpenDDEMetrics, OpenDDEV2Metrics and
# Mol1Metrics in proto-tools), so the PAE constraints turn it on for them.
_PAE_ON_REQUEST_TOOLS: frozenset[str] = frozenset({"mol1", "opendde", "opendde_v2"})

_NO_IPTM_REASON = "reports no ipTM: it folds a complex as one chain joined by a linker, and scores pTM only"
_SINGLE_CHAIN_REASON = "designs a single chain, so it reports no ipTM"


class StructureIPTMConfig(StructureBasedConstraintConfig):
    """Configuration for ``structure-iptm``: every predictor that reports ipTM.

    ESMFold is refused when the config is built, since it reports no ipTM.

    Attributes:
        structure_tool (Literal['auto', 'esmfold2', 'alphafold3', 'boltz2', 'chai1', 'protenix', 'mol1', 'opendde', 'opendde_v2', 'rf3', 'alphafold2', 'alphafold2_binder']): Predictor reporting ipTM; "auto" resolves as on the base config.
        esmfold_config (ESMFoldConfig): Inherited; unused (ESMFold is refused).
        esmfold2_config (ESMFold2Config): ESMFold2 config (used when structure_tool="esmfold2" or "auto").
        alphafold3_config (AlphaFold3Config): AlphaFold3 config (used when structure_tool="alphafold3").
        boltz2_config (Boltz2Config): Boltz2 config (used when structure_tool="boltz2", or "auto" with ligands).
        chai1_config (Chai1Config): Chai1 config (used when structure_tool="chai1").
        protenix_config (ProtenixConfig): Protenix config (used when structure_tool="protenix").
        mol1_config (Mol1Config): Mol-1 config (used when structure_tool="mol1").
        opendde_config (OpenDDEConfig): OpenDDE config (used when structure_tool="opendde").
        opendde_v2_config (OpenDDEV2Config): OpenDDE-v2 config (used when structure_tool="opendde_v2").
        rf3_config (RF3Config): RF3 config (used when structure_tool="rf3").
        alphafold2_config (AlphaFold2Config): AlphaFold2 multimer config (used when structure_tool="alphafold2").
        alphafold2_binder_config (AlphaFold2BinderStructureConfig): AF2 binder backend config (used when
            structure_tool="alphafold2_binder").
        alphafold2_hallucination_config (AlphaFold2DesignStructureConfig): Inherited; unused (the AF2 design backends are refused).
        alphafold2_fixbb_config (AlphaFold2FixBBStructureConfig): Inherited; unused (the AF2 design backends are refused).
    """

    _refused_tool_reasons: ClassVar[dict[str, str]] = {
        "esmfold": _NO_IPTM_REASON,
        **dict.fromkeys(AF2_DESIGN_TOOLS, _SINGLE_CHAIN_REASON),
    }

    structure_tool: Literal[
        "auto",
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
    ] = ConfigField(
        title="Structure Prediction Tool",
        default="auto",
        description="Predictor that reports ipTM; ESMFold is refused because it reports none.",
    )


class StructureCompositeConfig(StructureBasedConstraintConfig):
    """Configuration for ``structure-composite``: predictors reporting pLDDT, pTM, ipTM and PAE in one call.

    ESMFold (no ipTM) and the AF2 binder backend (whose interface TM is a differentiable objective, not
    this forward confidence metric) are refused when the config is built.

    Attributes:
        structure_tool (Literal['auto', 'esmfold2', 'alphafold3', 'boltz2', 'chai1', 'protenix', 'mol1', 'opendde', 'opendde_v2', 'rf3', 'alphafold2']): Predictor reporting all four metrics; "auto" resolves as on the base config.
        esmfold_config (ESMFoldConfig): Inherited; unused (ESMFold is refused).
        esmfold2_config (ESMFold2Config): ESMFold2 config (used when structure_tool="esmfold2" or "auto").
        alphafold3_config (AlphaFold3Config): AlphaFold3 config (used when structure_tool="alphafold3").
        boltz2_config (Boltz2Config): Boltz2 config (used when structure_tool="boltz2", or "auto" with ligands).
        chai1_config (Chai1Config): Chai1 config (used when structure_tool="chai1").
        protenix_config (ProtenixConfig): Protenix config (used when structure_tool="protenix").
        mol1_config (Mol1Config): Mol-1 config (used when structure_tool="mol1").
        opendde_config (OpenDDEConfig): OpenDDE config (used when structure_tool="opendde").
        opendde_v2_config (OpenDDEV2Config): OpenDDE-v2 config (used when structure_tool="opendde_v2").
        rf3_config (RF3Config): RF3 config (used when structure_tool="rf3").
        alphafold2_config (AlphaFold2Config): AlphaFold2 multimer config (used when structure_tool="alphafold2").
        alphafold2_binder_config (AlphaFold2BinderStructureConfig): Inherited; unused (the AF2 binder
            backend is refused).
        alphafold2_hallucination_config (AlphaFold2DesignStructureConfig): Inherited; unused (the AF2 design backends are refused).
        alphafold2_fixbb_config (AlphaFold2FixBBStructureConfig): Inherited; unused (the AF2 design backends are refused).
    """

    _refused_tool_reasons: ClassVar[dict[str, str]] = {
        "esmfold": _NO_IPTM_REASON,
        "alphafold2_binder": "exposes interface TM as a differentiable objective, not the forward ipTM used here",
        **dict.fromkeys(AF2_DESIGN_TOOLS, _SINGLE_CHAIN_REASON),
    }

    structure_tool: Literal[
        "auto",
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
    ] = ConfigField(
        title="Structure Prediction Tool",
        default="auto",
        description="Predictor reporting pLDDT, pTM, ipTM and PAE; ESMFold and AF2 binder are refused.",
    )


@dataclass(frozen=True)
class _StructureConfidenceRecord:
    """One confidence prediction with complex-level metrics and structures.

    Most predictors return a ``Structure`` whose metrics and full-complex
    coordinates are enough. AF2 binder needs one extra carrier because its
    adapter returns canonical metrics, the full complex for metadata/PDB
    output, and optional per-input chain structures. Keeping those fields
    together prevents each public confidence constraint from branching on AF2 binder.
    """

    metrics: dict[str, Any]
    complex_structure: Structure
    per_input_structures: tuple[Structure | None, ...] | None = None
    structure_tool: str | None = None  # the predictor that ran (``"auto"`` resolved), for metadata
    metadata: dict[str, Any] | None = None  # complete AF2 design-backend metadata, used as is


# ============================================================================
# Constraints
# ============================================================================


def _predict_confidence_records(
    proposals: list[tuple[Sequence, ...]],
    config: StructureBasedConstraintConfig,
    target_metric: str,
    precomputed_msas: list[ComplexMSAs] | None = None,
    *,
    needs_pae: bool = False,
) -> list[_StructureConfidenceRecord]:
    """Run the configured confidence predictor once and return canonical records.

    Standard structure predictors flow through ``predict_structures`` and
    return a ``Structure`` per proposal. AF2 binder uses the binder /
    ColabDesign API, so this adapter converts its richer output into the same
    private record shape before metric extraction and scoring happen.

    ``precomputed_msas`` (one :class:`ComplexMSAs` per proposal) is forwarded to
    ``predict_structures``; chains omitted from a bundle's ``per_chain`` stay
    single-sequence. The AF2 binder path has its own MSA handling and rejects it.
    ``needs_pae`` turns on ``include_pae_matrix`` for the predictors that omit ``avg_pae`` without it
    (``_PAE_ON_REQUEST_TOOLS``).
    """
    if config.structure_tool == "alphafold2_binder":
        if precomputed_msas is not None:
            raise ValueError("precomputed_msas is not supported for the 'alphafold2_binder' tool.")
        predictions = evaluate_af2_binder_confidence_predictions(
            proposals,
            config,
            target_metric=target_metric,
        )
        return [
            _StructureConfidenceRecord(
                metrics=prediction.metrics,
                complex_structure=prediction.structure,
                per_input_structures=prediction.structures,
            )
            for prediction in predictions
        ]

    if config.structure_tool in AF2_DESIGN_TOOLS:
        if precomputed_msas is not None:
            raise ValueError(f"precomputed_msas is not supported for the {config.structure_tool!r} tool.")
        loss_key = AF2_DESIGN_CONFIDENCE_LOSS_BY_METRIC.get(target_metric)
        evaluations = evaluate_af2_design_predictions(
            proposals, config, loss_weights={loss_key: 1.0} if loss_key is not None else {}
        )
        return [
            _StructureConfidenceRecord(
                metrics=evaluation.metrics,
                complex_structure=evaluation.structure,
                structure_tool=config.structure_tool,
                metadata=af2_design_constraint_output_metadata(
                    evaluation,
                    structure_tool=config.structure_tool,
                    loss_key=loss_key or "plddt",
                    output_loss=evaluation.loss,
                ),
            )
            for evaluation in evaluations
        ]

    complexes = []
    for proposal_tuple in proposals:
        chains = [{"sequence": seq.sequence, "entity_type": seq.sequence_type} for seq in proposal_tuple]
        complexes.append(Complex.model_validate({"chains": chains}))

    tool = resolve_structure_tool(config.structure_tool, complexes)
    tool_config = predictor_config(config.config_for_tool(tool))
    if needs_pae and tool in _PAE_ON_REQUEST_TOOLS:
        tool_config = tool_config.model_copy(update={"include_pae_matrix": True})
    output = predict_structures(complexes, tool, tool_config, msas=precomputed_msas)
    return [
        _StructureConfidenceRecord(
            metrics=dict(structure.metrics.items()), complex_structure=structure, structure_tool=tool
        )
        for structure in output.structures
    ]


def _structure_confidence(
    proposals: list[tuple[Sequence, ...]],
    config: StructureBasedConstraintConfig,
    target_metric: str,
) -> list[tuple[float | None, _StructureConfidenceRecord | None]]:
    """Core helper for structure confidence constraints.

    Runs the configured structure predictor on all proposals and returns the
    requested canonical metric plus the predicted ``Structure`` per proposal,
    without mutating inputs. Callers assemble a ``ConstraintOutput`` from these
    values.

    Args:
        proposals (list[tuple[Sequence, ...]]): Per-proposal sequence tuples.
        config (StructureBasedConstraintConfig): Tool and tool-specific parameters.
        target_metric (str): Metric to extract from structure predictions.

    Returns:
        list[tuple[float | None, _StructureConfidenceRecord | None]]: ``(metric,
            record)`` per proposal. ``metric`` is ``None`` when the predictor
            omits it.

    Raises:
        ValueError: If target_metric is not available for the specified tool.
    """
    available = TOOL_AVAILABLE_METRICS.get(config.structure_tool, set())
    if target_metric not in available:
        raise ValueError(
            f"Metric '{target_metric}' is not available for tool '{config.structure_tool}'. "
            f"Available metrics: {', '.join(sorted(available))}"
        )

    records = _predict_confidence_records(proposals, config, target_metric, needs_pae=target_metric == "avg_pae")

    outcomes: list[tuple[float | None, _StructureConfidenceRecord | None]] = []
    for record, _proposal_tuple in zip(records, proposals, strict=True):
        metric_value = resolve_metric(record.metrics, target_metric)

        if metric_value is None:
            logger.warning("Metric %r not found in structure output, returning worst score.", target_metric)
            outcomes.append((None, None))
            continue

        outcomes.append((metric_value, record))

    return outcomes


def _assemble_result(
    metric: float | None,
    record: _StructureConfidenceRecord | None,
    target_metric: str,
    score: float,
    structure_tool: str,
    n_segments: int,
) -> ConstraintOutput:
    """Build a full-tuple structure result.

    Metadata describes the predicted input tuple/complex and is broadcast by
    default; the predicted Structure attaches to slot 0 as the canonical carrier.
    """
    if record is None:
        return ConstraintOutput(score=score)
    if record.metadata is not None:
        metadata = {**record.metadata, target_metric: metric, "loss": score}
    elif structure_tool == "alphafold2_binder":
        metadata = af2_binder_confidence_output_metadata(
            record.metrics,
            output_loss=score,
            output_structure=record.complex_structure,
            target_metric=target_metric,
        )
    else:
        metadata = {
            target_metric: metric,
            "pdb_output": record.complex_structure.structure_pdb,
            "structure_tool": record.structure_tool or structure_tool,
        }
    structures = record.per_input_structures or ((record.complex_structure,) + (None,) * (n_segments - 1))
    return ConstraintOutput(score=score, metadata=metadata, structures=structures)


@constraint(
    key="structure-plddt",
    label="Structure pLDDT Score",
    config=StructureBasedConstraintConfig,
    description="Evaluate structure quality using predicted LDDT score",
    uses_gpu=True,
    tools_called=[
        "esmfold-prediction",
        "esmfold2-prediction",
        "alphafold3-prediction",
        "boltz2-prediction",
        "chai1-prediction",
        "protenix-prediction",
        "mol1-prediction",
        "opendde-prediction",
        "opendde-v2-prediction",
        "rf3-prediction",
        "alphafold2-prediction",
        "alphafold2-binder-gradient",
        "alphafold2-binder-redesign-gradient",
        "alphafold2-hallucination-gradient",
        "alphafold2-fixbb-gradient",
    ],
    category="protein_structure",
    supported_sequence_types=["protein", "rna", "dna", "ligand"],
    input_labels=None,
)
def structure_plddt_constraint(
    input_sequences: list[tuple[Sequence, ...]], config: StructureBasedConstraintConfig
) -> list[ConstraintOutput]:
    """Evaluate structure quality using predicted LDDT (pLDDT) score.

    pLDDT (predicted Local Distance Difference Test) measures per-residue
    confidence in the predicted structure. Values range from 0.0 to 100.0
    (sometimes, these are normalized from 0.0 to 1.0) where higher values
    indicate more reliable predictions.

    This constraint returns 1.0 - **normalized** pLDDT, so lower scores
    indicate better predicted structure quality.

    Note that for Boltz2, this is based on the ``"avg_plddt"`` score, which the
    wrapper derives from the complex pLDDT the package returns natively.

    **Supported tools**: ESMFold, ESMFold2, AlphaFold3, Boltz2, Chai1, Protenix, OpenDDE, RF3, AlphaFold2, AlphaFold2
    binder, AlphaFold2 hallucination and fixbb (single chain)

    Args:
        input_sequences (list[tuple[Sequence, ...]]): Per-proposal tuples of input sequences.
        config (StructureBasedConstraintConfig): Constraint configuration controlling evaluation parameters.

    Returns:
        list[ConstraintOutput]: Per-proposal score and ``avg_plddt`` / ``pdb_output``
            / ``structure_tool`` metadata for the predicted full input tuple;
            predicted Structure attaches to slot 0.

    Example:
        Programming a homo-trimer with ESMFold:

        >>> from proto_language.core import Segment
        >>> protomer = Segment(length=10, sequence_type="protein")
        >>> esmfold_plddt = Constraint(
        ...     inputs=[protomer, protomer, protomer],
        ...     function=structure_plddt_constraint,
        ...     function_config={"structure_tool": "esmfold"},
        ... )
    """
    outcomes = _structure_confidence(input_sequences, config, "avg_plddt")
    results: list[ConstraintOutput] = []
    for (metric, record), proposal_tuple in zip(outcomes, input_sequences, strict=True):
        if metric is None:
            results.append(
                ConstraintOutput(
                    score=MAX_ENERGY,
                    metadata={"structure_plddt_error": f"avg_plddt missing from {config.structure_tool} output"},
                )
            )
            continue
        normalized = metric / 100.0 if metric > 1.0 else metric
        results.append(
            _assemble_result(metric, record, "avg_plddt", 1.0 - normalized, config.structure_tool, len(proposal_tuple))
        )
    return results


@constraint(
    key="structure-ptm",
    label="Structure pTM Score",
    config=StructureBasedConstraintConfig,
    description="Evaluate structure quality using predicted TM score",
    uses_gpu=True,
    tools_called=[
        "esmfold-prediction",
        "esmfold2-prediction",
        "alphafold3-prediction",
        "boltz2-prediction",
        "chai1-prediction",
        "protenix-prediction",
        "mol1-prediction",
        "opendde-prediction",
        "opendde-v2-prediction",
        "rf3-prediction",
        "alphafold2-prediction",
        "alphafold2-binder-gradient",
        "alphafold2-binder-redesign-gradient",
        "alphafold2-hallucination-gradient",
        "alphafold2-fixbb-gradient",
    ],
    category="protein_structure",
    supported_sequence_types=["protein", "rna", "dna", "ligand"],
    input_labels=None,
)
def structure_ptm_constraint(
    input_sequences: list[tuple[Sequence, ...]], config: StructureBasedConstraintConfig
) -> list[ConstraintOutput]:
    """Evaluate structure quality using predicted TM-score (pTM).

    pTM (predicted Template Modeling score) measures overall structural
    accuracy of the predicted model. Values range from 0.0 to 1.0, where
    higher values indicate better global fold quality.

    This constraint returns ``1.0 - ptm``, so lower scores indicate
    better predicted structure quality.

    **Supported tools**: ESMFold, ESMFold2, AlphaFold3, Boltz2, Chai1, Protenix, OpenDDE, RF3, AlphaFold2, AlphaFold2
    binder, AlphaFold2 hallucination and fixbb (single chain)

    Args:
        input_sequences (list[tuple[Sequence, ...]]): Per-proposal tuples of input sequences.
        config (StructureBasedConstraintConfig): Constraint configuration controlling evaluation parameters.

    Returns:
        list[ConstraintOutput]: Per-proposal score and ``ptm`` / ``pdb_output`` /
            ``structure_tool`` metadata; predicted Structure attaches to slot 0.

    Example:
        Programming a homo-dimer with ESMFold:

        >>> from proto_language.core import Segment
        >>> protomer = Segment(length=20, sequence_type="protein")
        >>> esmfold_plddt = Constraint(
        ...     inputs=[protomer, protomer],
        ...     function=structure_ptm_constraint,
        ...     function_config={"structure_tool": "esmfold"},
        ... )
    """
    outcomes = _structure_confidence(input_sequences, config, "ptm")
    results: list[ConstraintOutput] = []
    for (metric, record), proposal_tuple in zip(outcomes, input_sequences, strict=True):
        if metric is None:
            results.append(
                ConstraintOutput(
                    score=MAX_ENERGY,
                    metadata={"structure_ptm_error": f"ptm missing from {config.structure_tool} output"},
                )
            )
            continue
        results.append(
            _assemble_result(metric, record, "ptm", 1.0 - metric, config.structure_tool, len(proposal_tuple))
        )
    return results


@constraint(
    key="structure-iptm",
    label="Structure ipTM Score",
    config=StructureIPTMConfig,
    description="Evaluate interface quality using predicted interface TM score",
    uses_gpu=True,
    tools_called=[
        "esmfold2-prediction",
        "alphafold3-prediction",
        "boltz2-prediction",
        "chai1-prediction",
        "protenix-prediction",
        "mol1-prediction",
        "opendde-prediction",
        "opendde-v2-prediction",
        "rf3-prediction",
        "alphafold2-prediction",
        "alphafold2-binder-gradient",
        "alphafold2-binder-redesign-gradient",
    ],
    category="protein_structure",
    supported_sequence_types=["protein", "rna", "dna", "ligand"],
    input_labels=None,
)
def structure_iptm_constraint(
    input_sequences: list[tuple[Sequence, ...]], config: StructureBasedConstraintConfig
) -> list[ConstraintOutput]:
    """Evaluate interface quality using predicted interface TM-score (ipTM).

    ipTM (interface predicted TM-score) specifically measures the quality
    of predicted inter-chain interfaces in multimeric complexes. Values
    range from 0.0 to 1.0, where higher values indicate better interface
    predictions.

    This constraint returns ``1.0 - iptm``, so lower scores indicate
    better predicted interface quality.

    **Supported tools**: ESMFold2, AlphaFold3, Boltz2, Chai1, Protenix, OpenDDE, RF3, AlphaFold2, AlphaFold2 binder (NOT ESMFold v1)

    Args:
        input_sequences (list[tuple[Sequence, ...]]): Per-proposal tuples of input sequences.
        config (StructureBasedConstraintConfig): Constraint configuration controlling evaluation parameters.

    Returns:
        list[ConstraintOutput]: Per-proposal score and ``iptm`` / ``pdb_output`` /
            ``structure_tool`` metadata; predicted Structure attaches to slot 0.

    Examples:
        Programming a protein-protein binder with AF3:

        >>> from proto_language.core import Segment
        >>> target = Segment(length=200, sequence_type="protein")
        >>> binder = Segment(length=80, sequence_type="protein")
        >>> af3_iptm = Constraint(
        ...     inputs=[target, binder],
        ...     function=structure_iptm_constraint,
        ...     function_config={
        ...         "structure_tool": "alphafold3",
        ...         "alphafold3_config": {"seeds": [0, 1], "use_msa": True},
        ...     },
        ... )

        Programming a protein-DNA binder with Boltz2:

        >>> from proto_language.core import Segment
        >>> protein = Segment(length=100, sequence_type="protein")
        >>> aptamer = Segment(length=20, sequence_type="dna")
        >>> boltz_iptm = Constraint(
        ...     inputs=[protein, aptamer],
        ...     function=structure_iptm_constraint,
        ...     function_config={
        ...         "structure_tool": "boltz2",
        ...         "boltz2_config": {"use_msa_server": True},
        ...     },
        ... )
    """
    outcomes = _structure_confidence(input_sequences, config, "iptm")
    results: list[ConstraintOutput] = []
    for (metric, record), proposal_tuple in zip(outcomes, input_sequences, strict=True):
        if metric is None:
            results.append(
                ConstraintOutput(
                    score=MAX_ENERGY,
                    metadata={"structure_iptm_error": f"iptm missing from {config.structure_tool} output"},
                )
            )
            continue
        results.append(
            _assemble_result(metric, record, "iptm", 1.0 - metric, config.structure_tool, len(proposal_tuple))
        )
    return results


@constraint(
    key="structure-pae",
    label="Structure pAE Score",
    config=StructureBasedConstraintConfig,
    description="Evaluate structure quality using predicted aligned error",
    uses_gpu=True,
    tools_called=[
        "esmfold-prediction",
        "esmfold2-prediction",
        "alphafold3-prediction",
        "boltz2-prediction",
        "chai1-prediction",
        "protenix-prediction",
        "mol1-prediction",
        "opendde-prediction",
        "opendde-v2-prediction",
        "rf3-prediction",
        "alphafold2-prediction",
        "alphafold2-binder-gradient",
        "alphafold2-binder-redesign-gradient",
        "alphafold2-hallucination-gradient",
        "alphafold2-fixbb-gradient",
    ],
    category="protein_structure",
    supported_sequence_types=["protein", "rna", "dna", "ligand"],
    input_labels=None,
)
def structure_pae_constraint(
    input_sequences: list[tuple[Sequence, ...]], config: StructureBasedConstraintConfig
) -> list[ConstraintOutput]:
    """Evaluate structure quality using predicted aligned error (pAE).

    pAE (predicted Aligned Error) measures the expected positional error
    between residue pairs. pAE values are from 0 to 31.75 Angstroms. Unlike
    most confidence metrics, lower pAE values (closer to 0) are better.
    The average pAE takes the mean of the pairwise matrix.

    This constraint transforms pAE as the normalized mean PAE, i.e., it:
        1. Computes the average of the entire pairwise pAE matrix.
        2. Normalizes by 31.75 Angstroms (the AlphaFold maximum value used
           by all major structure predictors).
        3. Returns that value without flipping the sign, as lower is better.

    **Supported tools**: ESMFold, ESMFold2, AlphaFold3, Boltz2, Chai1, Protenix, OpenDDE, RF3, AlphaFold2, AlphaFold2
    binder, AlphaFold2 hallucination and fixbb (single chain)

    Args:
        input_sequences (list[tuple[Sequence, ...]]): Per-proposal tuples of input sequences.
        config (StructureBasedConstraintConfig): Constraint configuration controlling evaluation parameters.

    Returns:
        list[ConstraintOutput]: Per-proposal score and ``avg_pae`` / ``pdb_output`` /
            ``structure_tool`` metadata; predicted Structure attaches to slot 0.

    Examples:
        Programming a protein-protein binder with AF3:

        >>> from proto_language.core import Segment
        >>> target = Segment(length=200, sequence_type="protein")
        >>> binder = Segment(length=80, sequence_type="protein")
        >>> af3_pae = Constraint(
        ...     inputs=[target, binder],
        ...     function=structure_pae_constraint,
        ...     function_config={
        ...         "structure_tool": "alphafold3",
        ...         "alphafold3_config": {"seeds": [0, 1], "use_msa": True},
        ...     },
        ... )
    """
    outcomes = _structure_confidence(input_sequences, config, "avg_pae")
    results: list[ConstraintOutput] = []
    for (metric, record), proposal_tuple in zip(outcomes, input_sequences, strict=True):
        if metric is None:
            results.append(
                ConstraintOutput(
                    score=MAX_ENERGY,
                    metadata={"structure_pae_error": f"avg_pae missing from {config.structure_tool} output"},
                )
            )
            continue
        score = min(metric / PAE_MAXIMUM, 1.0)
        results.append(_assemble_result(metric, record, "avg_pae", score, config.structure_tool, len(proposal_tuple)))
    return results


@constraint(
    key="structure-iplddt",
    label="Structure Interface pLDDT",
    config=AF2BinderStructureConstraintConfig,
    description="Evaluate AF2 binder pLDDT over design_positions (requires design_positions).",
    uses_gpu=True,
    tools_called=["alphafold2-binder-redesign-gradient", "alphafold2-binder-gradient"],
    category="protein_structure",
    supported_sequence_types=["protein"],
    input_labels=None,
)
def structure_iplddt_constraint(
    input_sequences: list[tuple[Sequence, ...]], config: StructureBasedConstraintConfig
) -> list[ConstraintOutput]:
    """Evaluate AF2 binder interface pLDDT confidence.

    This reads the predictor-style ``iplddt`` metric exposed through the AF2
    binder adapter and returns ``1.0 - iplddt`` so lower scores indicate
    better interface-local confidence. The underlying ColabDesign objective is
    still preserved separately as ``loss_iplddt`` metadata.

    Args:
        input_sequences (list[tuple[Sequence, ...]]): Per-proposal input tuples.
        config (StructureBasedConstraintConfig): AF2 binder structure config.

    Returns:
        list[ConstraintOutput]: Per-proposal interface pLDDT confidence scores.
    """
    outcomes = _structure_confidence(input_sequences, config, "iplddt")
    results: list[ConstraintOutput] = []
    for (metric, record), proposal_tuple in zip(outcomes, input_sequences, strict=True):
        if metric is None:
            results.append(
                ConstraintOutput(
                    score=MAX_ENERGY,
                    metadata={"structure_iplddt_error": f"iplddt missing from {config.structure_tool} output"},
                )
            )
            continue
        normalized = metric / 100.0 if metric > 1.0 else metric
        results.append(
            _assemble_result(
                metric,
                record,
                "iplddt",
                1.0 - normalized,
                config.structure_tool,
                len(proposal_tuple),
            )
        )
    return results


@constraint(
    key="structure-ipae",
    label="Structure Interface pAE",
    config=AF2BinderStructureConstraintConfig,
    description="Evaluate AF2 binder interface PAE confidence.",
    uses_gpu=True,
    tools_called=["alphafold2-binder-gradient", "alphafold2-binder-redesign-gradient"],
    category="protein_structure",
    supported_sequence_types=["protein"],
    input_labels=None,
)
def structure_ipae_constraint(
    input_sequences: list[tuple[Sequence, ...]], config: StructureBasedConstraintConfig
) -> list[ConstraintOutput]:
    """Evaluate AF2 binder interface PAE confidence.

    This reads the predictor-style ``ipae`` metric exposed through the AF2
    binder adapter and returns normalized interface PAE, so lower scores
    indicate better interface-local confidence. The adapter rescales
    ColabDesign's ``i_pae`` term from 31 A to ``PAE_MAXIMUM``, so the
    ``loss_ipae`` metadata equals this score.

    Args:
        input_sequences (list[tuple[Sequence, ...]]): Per-proposal input tuples.
        config (StructureBasedConstraintConfig): AF2 binder structure config.

    Returns:
        list[ConstraintOutput]: Per-proposal interface PAE confidence scores.
    """
    outcomes = _structure_confidence(input_sequences, config, "ipae")
    results: list[ConstraintOutput] = []
    for (metric, record), proposal_tuple in zip(outcomes, input_sequences, strict=True):
        if metric is None:
            results.append(
                ConstraintOutput(
                    score=MAX_ENERGY,
                    metadata={"structure_ipae_error": f"ipae missing from {config.structure_tool} output"},
                )
            )
            continue
        score = min(metric / PAE_MAXIMUM, 1.0)
        results.append(
            _assemble_result(
                metric,
                record,
                "ipae",
                score,
                config.structure_tool,
                len(proposal_tuple),
            )
        )
    return results


@constraint(
    key="structure-composite",
    label="Structure Composite Confidence",
    config=StructureCompositeConfig,
    description="Score structure quality using a composite of plddt/iptm/ptm/pae from a single prediction call",
    uses_gpu=True,
    tools_called=[
        "esmfold2-prediction",
        "alphafold3-prediction",
        "boltz2-prediction",
        "chai1-prediction",
        "protenix-prediction",
        "mol1-prediction",
        "opendde-prediction",
        "opendde-v2-prediction",
        "rf3-prediction",
        "alphafold2-prediction",
    ],
    category="protein_structure",
    supported_sequence_types=["protein", "rna", "dna", "ligand"],
    input_labels=None,
)
def structure_composite_constraint(
    input_sequences: list[tuple[Sequence, ...]],
    config: StructureBasedConstraintConfig,
    precomputed_msas: list[ComplexMSAs] | None = None,
) -> list[ConstraintOutput]:
    """Evaluate structure quality using a composite of all confidence metrics from one prediction call.

    Runs ``predict_structures`` once per batch and combines ``avg_plddt``,
    ``iptm``, ``ptm``, and ``avg_pae`` into a single scalar in ``[0, 1]`` where
    lower is better (more confident). All four raw metrics plus the resulting
    structure are also exposed via ``metadata`` / ``structures`` so callers can
    threshold on individual metrics post-hoc (e.g., Germinal's final-filter
    gates in ``examples/germinal/configs/vhh_pdl1.yaml``) without re-running the predictor.

    The composite is the equal-weighted mean of normalized deviations:
    ``(1 - plddt_norm + 1 - iptm + 1 - ptm + pae / PAE_MAXIMUM) / 4``.

    Versus stacking ``structure-plddt`` + ``structure-iptm`` + ``structure-ptm``
    + ``structure-pae`` as four separate constraints, this is 4x cheaper
    (one ``predict_structures`` call instead of four) and exposes all metrics
    for post-hoc threshold labeling.

    **Supported tools**: ESMFold2, AlphaFold3, Boltz2, Chai1, Protenix, OpenDDE, RF3, AlphaFold2 (NOT ESMFold v1 —
    it does not produce ``iptm`` and cannot handle multi-chain complexes, whereas
    ESMFold2 does both; NOT AF2 binder because its interface TM value is exposed
    as a differentiable objective rather than the same forward confidence metric
    used here).

    Args:
        input_sequences (list[tuple[Sequence, ...]]): Per-proposal tuples of input sequences.
        config (StructureBasedConstraintConfig): Constraint configuration controlling evaluation parameters.
        precomputed_msas (list[ComplexMSAs] | None): Optional pre-computed MSAs, one per proposal
            (parallel to ``input_sequences``). Chains omitted from a bundle's ``per_chain`` stay
            single-sequence, so a caller can condition only a fixed subset of chains (e.g. the
            target of a binder/target cofold) and skip the per-call MSA search.

    Returns:
        list[ConstraintOutput]: Per-proposal composite score in ``[0, 1]`` (lower
            is better). Metadata carries the four normalized components
            (``composite_avg_plddt``, ``composite_iptm``, ``composite_ptm``,
            ``composite_avg_pae``) plus ``pdb_output`` and ``structure_tool`` for
            the predicted full input tuple; the predicted Structure attaches to
            slot 0.

    Note:
        Metadata values are **all normalized to ``[0, 1]``** so downstream
        threshold code is tool-agnostic (unlike sibling single-metric
        constraints, which store raw values and require the caller to know
        the tool's scale):

        - ``composite_avg_plddt``: Normalized pLDDT in ``[0, 1]`` (divided by
          100 for alphafold3).
        - ``composite_iptm``: ipTM in ``[0, 1]``.
        - ``composite_ptm``: pTM in ``[0, 1]``.
        - ``composite_avg_pae``: Normalized PAE in ``[0, 1]`` (raw Angstroms
          divided by ``PAE_MAXIMUM = 31.75``, clamped at 1).
        - ``pdb_output``: Stored PDB file handle.
        - ``structure_tool``: Tool name used for prediction.

    Examples:
        Ranking binder candidates by composite structure quality with Chai-1:

        >>> from proto_language.core import Segment
        >>> binder = Segment(length=80, sequence_type="protein")
        >>> target = Segment(sequence="MKTL...", sequence_type="protein")
        >>> chai1_composite = Constraint(
        ...     inputs=[binder, target],
        ...     function=structure_composite_constraint,
        ...     function_config={"structure_tool": "chai1"},
        ... )
    """
    available = TOOL_AVAILABLE_METRICS.get(config.structure_tool, set())
    if not COMPOSITE_REQUIRED_METRICS.issubset(available):
        missing = sorted(COMPOSITE_REQUIRED_METRICS - available)
        raise ValueError(
            f"structure-composite requires a tool producing all of "
            f"{sorted(COMPOSITE_REQUIRED_METRICS)}; '{config.structure_tool}' is missing {missing}."
        )
    if config.structure_tool not in COMPOSITE_SUPPORTED_TOOLS:
        raise ValueError(
            f"structure-composite requires one of {sorted(COMPOSITE_SUPPORTED_TOOLS)}; got {config.structure_tool!r}."
        )

    records = _predict_confidence_records(
        input_sequences, config, "avg_plddt", precomputed_msas=precomputed_msas, needs_pae=True
    )

    results: list[ConstraintOutput] = []
    for record, proposal_tuple in zip(records, input_sequences, strict=True):
        m = record.metrics
        plddt_raw = resolve_metric(m, "avg_plddt")
        iptm = m.get("iptm")
        ptm = m.get("ptm")
        pae = resolve_metric(m, "avg_pae")

        if plddt_raw is None or iptm is None or ptm is None or pae is None:
            err_msg = (
                f"missing composite metrics from {config.structure_tool}: "
                f"plddt={plddt_raw}, iptm={iptm}, ptm={ptm}, pae={pae}"
            )
            logger.warning("structure-composite: %s", err_msg)
            results.append(ConstraintOutput(score=MAX_ENERGY, metadata={"structure_composite_error": err_msg}))
            continue

        plddt_norm = plddt_raw / 100.0 if plddt_raw > 1.0 else plddt_raw
        pae_norm = min(pae / PAE_MAXIMUM, 1.0)

        score = ((1.0 - plddt_norm) + (1.0 - iptm) + (1.0 - ptm) + pae_norm) / 4.0

        n = len(proposal_tuple)
        results.append(
            ConstraintOutput(
                score=score,
                metadata={
                    "composite_avg_plddt": plddt_norm,
                    "composite_iptm": iptm,
                    "composite_ptm": ptm,
                    "composite_avg_pae": pae_norm,
                    "pdb_output": record.complex_structure.structure_pdb,
                    "structure_tool": config.structure_tool,
                },
                structures=record.per_input_structures or ((record.complex_structure,) + (None,) * (n - 1)),
            )
        )

    return results
