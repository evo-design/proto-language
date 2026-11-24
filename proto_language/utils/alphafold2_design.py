"""AF2 single-chain design adapter shared by structure constraints and the compiler.

The AF2 hallucination and fixed-backbone (fixbb) backends reach proto-language through
proto-tools' ``alphafold2-hallucination-gradient`` and ``alphafold2-fixbb-gradient`` tools, which
fold one designed chain and return one raw value and gradient per requested ColabDesign quantity.
Hallucination folds the chain alone; fixbb also compares it with a reference backbone. This file
owns the tool-boundary translation: which public loss keys each backend computes, how a weighted
set of them becomes one tool call, and the forward (one-hot) evaluation the discrete constraints
use. It mirrors ``utils/alphafold2_binder.py`` for the binder backend.

Examples:
    >>> "dgram_cce" in AF2_DESIGN_LOSS_TERMS["alphafold2_fixbb"]  # True
"""

from collections.abc import Callable
from typing import Any

import numpy as np
from proto_tools import Structure
from proto_tools.tools.structure_prediction.alphafold2 import (
    AlphaFold2BetaStrandTerm,
    AlphaFold2ContactTerm,
    AlphaFold2DgramCCETerm,
    AlphaFold2FixBBGradientCandidate,
    AlphaFold2FixBBGradientConfig,
    AlphaFold2FixBBGradientInput,
    AlphaFold2HallucinationGradientConfig,
    AlphaFold2HallucinationGradientInput,
    AlphaFold2HelixTerm,
    AlphaFold2PaeTerm,
    AlphaFold2PlddtTerm,
    AlphaFold2RgTerm,
    AlphaFold2Term,
    AlphaFold2TerminiDistanceTerm,
    run_alphafold2_fixbb_gradient,
    run_alphafold2_hallucination_gradient,
)
from proto_tools.utils import ProteinSequenceLogits
from pydantic import BaseModel, ConfigDict

from proto_language.constraint.protein_structure.structure_constraint_config import (
    AF2_DESIGN_TOOLS,
    PAE_MAXIMUM,
    AlphaFold2DesignStructureConfig,
    AlphaFold2FixBBStructureConfig,
    StructureBasedConstraintConfig,
)
from proto_language.core import ConstraintOutput, Segment, Sequence
from proto_language.utils.alphafold2_binder import AF2_BINDER_PAE_MAXIMUM
from proto_language.utils.sequence_matrices import one_hot_protein_matrix

#: Public loss keys each design backend computes, from each tool's term catalog (proto-tools
#: ``alphafold2_hallucination_gradient.py`` and ``alphafold2_fixbb_gradient.py``). ``exp_res``,
#: ``fape`` and ``rmsd`` have no public constraint and are not exposed.
AF2_DESIGN_LOSS_TERMS: dict[str, frozenset[str]] = {
    "alphafold2_hallucination": frozenset({"plddt", "pae", "con", "helix", "beta_strand", "rg", "NC"}),
    "alphafold2_fixbb": frozenset({"plddt", "pae", "con", "helix", "dgram_cce"}),
}

#: The tool reports pLDDT as the confidence; the public loss is ``1 - pLDDT``.
_CONFIDENCE_LOSS_KEYS: frozenset[str] = frozenset({"plddt"})
# ColabDesign's pae term divides by 31 A; rescaled to PAE_MAXIMUM, as the binder adapter does, so the
# gradient objective equals the score structure-pae reports.
_PAE_RESCALE: float = AF2_BINDER_PAE_MAXIMUM / PAE_MAXIMUM

#: The objective each confidence metric needs, so a forward call reports its loss beside the metric.
AF2_DESIGN_CONFIDENCE_LOSS_BY_METRIC: dict[str, str | None] = {"avg_plddt": "plddt", "avg_pae": "pae", "ptm": None}

_TERMS: dict[str, Callable[[], AlphaFold2Term]] = {
    "plddt": AlphaFold2PlddtTerm,
    "pae": AlphaFold2PaeTerm,
    "helix": AlphaFold2HelixTerm,
    "beta_strand": AlphaFold2BetaStrandTerm,
    "rg": AlphaFold2RgTerm,
    "NC": AlphaFold2TerminiDistanceTerm,
    "dgram_cce": AlphaFold2DgramCCETerm,
}


class AF2DesignEvaluation(BaseModel):
    """One AF2 design call composed into the weighted loss.

    Attributes:
        loss (float): Weighted sum of the requested losses.
        gradient (np.ndarray | None): Gradient of ``loss`` with respect to the logits, when requested.
        metrics (dict[str, Any]): Tool metrics plus each requested loss as ``loss_<key>``.
        structure (Structure): Predicted structure of the designed chain.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    loss: float
    gradient: np.ndarray | None
    metrics: dict[str, Any]
    structure: Structure


def af2_design_config(config: StructureBasedConstraintConfig) -> AlphaFold2DesignStructureConfig:
    """Return the active design backend's configuration.

    Args:
        config (StructureBasedConstraintConfig): Structure config naming a design backend.

    Returns:
        AlphaFold2DesignStructureConfig: The hallucination or fixbb configuration.

    Raises:
        ValueError: If ``config.structure_tool`` is not an AF2 design backend.
    """
    if config.structure_tool == "alphafold2_hallucination":
        return config.alphafold2_hallucination_config
    if config.structure_tool == "alphafold2_fixbb":
        return config.alphafold2_fixbb_config
    raise ValueError(
        f"structure_tool={config.structure_tool!r} is not one of the AF2 design backends {AF2_DESIGN_TOOLS}."
    )


def _design_term(loss_key: str, design: AlphaFold2DesignStructureConfig) -> AlphaFold2Term:
    """Return the tool term computing one public loss key; contact settings become ``con`` selectors."""
    if loss_key == "con":
        return AlphaFold2ContactTerm(num_contacts=design.intra_contact_num, cutoff=design.intra_contact_cutoff)
    return _TERMS[loss_key]()


def validate_af2_design_inputs(
    proposal_tuple: tuple[Sequence, ...] | list[Segment], structure_tool: str, config: AlphaFold2DesignStructureConfig
) -> None:
    """Require one protein input and, for fixbb, one residue per reference-chain residue.

    Args:
        proposal_tuple (tuple[Sequence, ...] | list[Segment]): One proposal's sequences, or the constraint's segments.
        structure_tool (str): The design backend.
        config (AlphaFold2DesignStructureConfig): Its configuration.

    Raises:
        ValueError: If there is not exactly one input, or a fixbb input's length differs from the reference chain.
        TypeError: If the input is not a protein.
    """
    if len(proposal_tuple) != 1:
        raise ValueError(f"structure_tool={structure_tool!r} designs a single chain; got {len(proposal_tuple)} inputs.")
    (item,) = proposal_tuple
    if item.sequence_type != "protein":
        raise TypeError(f"structure_tool={structure_tool!r} folds protein chains only; got {item.sequence_type!r}.")
    if isinstance(config, AlphaFold2FixBBStructureConfig):
        reference_length = len(config.reference_structure().get_chain_sequence(config.reference_chain))
        length = item.sequence_length if isinstance(item, Segment) else len(item)
        if length != reference_length:
            raise ValueError(
                f"structure_tool='alphafold2_fixbb' designs reference chain {config.reference_chain!r} "
                f"({reference_length} residues); the designed input has {length}."
            )


def next_af2_design_seed(config: AlphaFold2DesignStructureConfig) -> int | None:
    """Derive deterministic per-evaluation AF2 seeds, as ``next_af2_binder_seed`` does for the binder."""
    if config.seed is None:
        return None
    seed = config.seed + config._evaluation_seed_offset
    config._evaluation_seed_offset += 1
    return seed


def run_af2_design(
    logits: np.ndarray,
    structure_tool: str,
    config: AlphaFold2DesignStructureConfig,
    loss_weights: dict[str, float],
    *,
    temperature: float,
    soft: float,
    hard: float,
    compute_gradient: bool,
) -> AF2DesignEvaluation:
    """Run one AF2 design gradient tool and compose its terms into the weighted loss.

    ``alphafold2_hallucination`` calls ``alphafold2-hallucination-gradient`` on the logits alone;
    ``alphafold2_fixbb`` calls ``alphafold2-fixbb-gradient`` against ``reference_chain`` of
    ``reference_pdb``. Each requested key's loss is the tool's term value, except ``plddt``, which
    the tool reports as the confidence and which is returned as ``1 - pLDDT`` (with the gradient
    negated), and ``pae``, which is rescaled from ColabDesign's 31 A to ``PAE_MAXIMUM`` so it
    matches the structure-pae score. ``temperature`` is passed unchanged: unlike the binder
    adapter there is no earlier tool whose logit scale must be matched.

    Args:
        logits (np.ndarray): Designed-chain ``(L, 20)`` logits in ``PROTEIN_AMINO_ACIDS`` order.
        structure_tool (str): ``"alphafold2_hallucination"`` or ``"alphafold2_fixbb"``.
        config (AlphaFold2DesignStructureConfig): The backend's configuration.
        loss_weights (dict[str, float]): Weight per public loss key; zero-weight keys are still
            evaluated so their losses reach the metrics. Empty requests pLDDT for a metric-only call.
        temperature (float): Softmax temperature.
        soft (float): ColabDesign soft coefficient.
        hard (float): ColabDesign hard coefficient.
        compute_gradient (bool): Whether to differentiate the weighted loss.

    Returns:
        AF2DesignEvaluation: Weighted loss, its gradient when requested, metrics, and structure.

    Raises:
        ValueError: If a key is not computed by ``structure_tool``.
        TypeError: If ``structure_tool`` is fixbb but ``config`` has no reference.
        RuntimeError: If the tool reports failure or omits a requested gradient.
    """
    if structure_tool not in AF2_DESIGN_LOSS_TERMS:
        raise ValueError(f"structure_tool={structure_tool!r} is not one of the AF2 design backends {AF2_DESIGN_TOOLS}.")
    # The tool needs one term; a metric-only call (no weights) still reports pLDDT's loss.
    keys = list(loss_weights) or ["plddt"]
    unsupported = sorted(set(keys) - AF2_DESIGN_LOSS_TERMS[structure_tool])
    if unsupported:
        raise ValueError(
            f"structure_tool={structure_tool!r} does not compute {unsupported}; "
            f"it computes {sorted(AF2_DESIGN_LOSS_TERMS[structure_tool])}."
        )
    matrix = np.array(logits, dtype=np.float64)
    terms = [_design_term(key, config) for key in keys]
    shared: dict[str, Any] = {
        "gradient_terms": terms,
        "include_pae_matrix": config.include_pae_matrix,
        "num_recycles": config.num_recycles,
        "recycle_mode": config.recycle_mode,
        "model_num": config.model_num,
        "sample_models": config.sample_models,
        "dropout": config.dropout,
        "excluded_amino_acids": config.omit_aas,
        "device": config.device,
        "seed": next_af2_design_seed(config),
        "soft": soft,
        "hard": hard,
        "compute_gradient": compute_gradient,
    }
    output: Any
    if structure_tool == "alphafold2_fixbb":
        if not isinstance(config, AlphaFold2FixBBStructureConfig):
            raise TypeError("structure_tool='alphafold2_fixbb' needs an AlphaFold2FixBBStructureConfig.")
        candidate = AlphaFold2FixBBGradientCandidate(
            logits=ProteinSequenceLogits(matrix.tolist()),
            reference_pdb=config.reference_structure(),
            reference_chain=config.reference_chain,
        )
        output = run_alphafold2_fixbb_gradient(
            AlphaFold2FixBBGradientInput(inputs=[candidate], temperature=temperature),
            AlphaFold2FixBBGradientConfig(**shared),
        )
    else:
        output = run_alphafold2_hallucination_gradient(
            AlphaFold2HallucinationGradientInput(
                inputs=[ProteinSequenceLogits(matrix.tolist())], temperature=temperature
            ),
            AlphaFold2HallucinationGradientConfig(**shared),
        )
    if getattr(output, "success", None) is False:
        detail = "\n".join(str(error).strip() for error in output.errors or [] if str(error).strip())
        raise RuntimeError(f"AF2 {structure_tool} gradient failed: {detail or 'tool returned success=False'}")
    (result,) = output.results
    if len(result.terms) != len(terms):
        raise RuntimeError(f"AF2 {structure_tool} returned {len(result.terms)} terms for {len(terms)} requested.")
    if compute_gradient and any(term.gradient is None for term in result.terms):
        raise RuntimeError(f"AF2 {structure_tool} compute_gradient=True must return a gradient for every term.")

    # One designed chain has no interface, so the iptm the tool reports for it (0.0) is not an interface score.
    metrics = {key: value for key, value in result.metrics.items() if key != "iptm"}
    loss = 0.0
    gradient = np.zeros_like(matrix) if compute_gradient else None
    for key, returned in zip(keys, result.terms, strict=True):
        term_grad = None if returned.gradient is None else np.asarray(returned.gradient, dtype=np.float64)
        if key in _CONFIDENCE_LOSS_KEYS:
            term_loss, term_grad = 1.0 - returned.term_value, None if term_grad is None else -term_grad
        elif key == "pae":
            term_loss, term_grad = (
                returned.term_value * _PAE_RESCALE,
                None if term_grad is None else term_grad * _PAE_RESCALE,
            )
        else:
            term_loss = returned.term_value
        metrics[f"loss_{key}"] = term_loss
        weight = loss_weights.get(key, 0.0)
        loss += weight * term_loss
        if gradient is not None and term_grad is not None:
            gradient += weight * term_grad
    return AF2DesignEvaluation(loss=loss, gradient=gradient, metrics=metrics, structure=result.structure)


def evaluate_af2_design_predictions(
    proposals: list[tuple[Sequence, ...]],
    config: StructureBasedConstraintConfig,
    *,
    loss_weights: dict[str, float],
) -> list[AF2DesignEvaluation]:
    """Forward-evaluate each proposal's one-hot sequence with the active design backend.

    Args:
        proposals (list[tuple[Sequence, ...]]): Per-proposal input tuples, each holding one protein.
        config (StructureBasedConstraintConfig): Structure config naming a design backend.
        loss_weights (dict[str, float]): Weight per public loss key.

    Returns:
        list[AF2DesignEvaluation]: One evaluation per proposal, without gradients.
    """
    design = af2_design_config(config)
    evaluations = []
    for proposal_tuple in proposals:
        validate_af2_design_inputs(proposal_tuple, config.structure_tool, design)
        (designed,) = proposal_tuple
        evaluations.append(
            run_af2_design(
                np.asarray(one_hot_protein_matrix(designed.sequence)),
                config.structure_tool,
                design,
                loss_weights,
                temperature=1.0,
                soft=0.0,
                hard=1.0,
                compute_gradient=False,
            )
        )
    return evaluations


def af2_design_constraint_output_metadata(
    evaluation: AF2DesignEvaluation, *, structure_tool: str, loss_key: str, output_loss: float
) -> dict[str, Any]:
    """Build metadata for one design-backed constraint result.

    Args:
        evaluation (AF2DesignEvaluation): The call the result came from.
        structure_tool (str): The design backend.
        loss_key (str): The public loss key this constraint reads.
        output_loss (float): This constraint's own loss.

    Returns:
        dict[str, Any]: Tool metrics, ``loss_*`` values, the PDB and the backend name.
    """
    return {
        **evaluation.metrics,
        "af2_loss_key": loss_key,
        "loss": output_loss,
        "pdb_output": evaluation.structure.structure_pdb,
        "structure_tool": structure_tool,
    }


def evaluate_af2_design_loss_constraint(
    proposals: list[tuple[Sequence, ...]], config: StructureBasedConstraintConfig, loss_key: str
) -> list[ConstraintOutput]:
    """Forward-score one design-backend loss for each proposal.

    Args:
        proposals (list[tuple[Sequence, ...]]): Per-proposal input tuples, each holding one protein.
        config (StructureBasedConstraintConfig): Structure config naming a design backend.
        loss_key (str): Public loss key to score.

    Returns:
        list[ConstraintOutput]: Raw loss scores, with metadata and the predicted structure.
    """
    return [
        ConstraintOutput(
            score=evaluation.loss,
            metadata=af2_design_constraint_output_metadata(
                evaluation, structure_tool=config.structure_tool, loss_key=loss_key, output_loss=evaluation.loss
            ),
            structures=(evaluation.structure,),
        )
        for evaluation in evaluate_af2_design_predictions(proposals, config, loss_weights={loss_key: 1.0})
    ]
