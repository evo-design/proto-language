"""AF2 binder adapter utilities shared by constraints and the compiler.

The AF2 binder backend currently reaches proto-language through the ColabDesign
binder tool API, not the predictor-style structure API used by the general
AlphaFold2 predictor, ESMFold, AF3, Boltz, and Chai. This file owns the
tool-boundary translation: canonical
loss names, predictor-like metric aliases, per-input structure splitting, and
forward AF2 binder calls.

TODO: Consider moving some of this adapter logic into
proto-tools if the AF2 binder interface grows a predictor-shaped API.
"""

import string
from typing import Any

import numpy as np
from proto_tools import Structure
from proto_tools.tools.structure_prediction.alphafold2 import (
    AlphaFold2BetaStrandTerm,
    AlphaFold2BinderGradientCandidate,
    AlphaFold2BinderGradientConfig,
    AlphaFold2BinderGradientInput,
    AlphaFold2ContactTerm,
    AlphaFold2HelixTerm,
    AlphaFold2InterfaceContactTerm,
    AlphaFold2InterfacePaeTerm,
    AlphaFold2InterfacePtmTerm,
    AlphaFold2PaeTerm,
    AlphaFold2PlddtTerm,
    AlphaFold2RgTerm,
    AlphaFold2Term,
    AlphaFold2TerminiDistanceTerm,
    run_alphafold2_binder_gradient,
)
from pydantic import BaseModel, ConfigDict

from proto_language.constraint.protein_structure.structure_constraint_config import (
    AlphaFold2BinderStructureConfig,
    StructureBasedConstraintConfig,
)
from proto_language.core import ConstraintOutput, Sequence
from proto_language.utils.sequence_matrices import one_hot_protein_matrix

AF2_BINDER_LOSS_TERMS: frozenset[str] = frozenset(
    {
        "plddt",
        "iplddt",
        "pae",
        "ipae",
        "con",
        "i_con",
        "rg",
        "iptm",
        "helix",
        "beta_strand",
        "dgram_cce",
        "NC",
    }
)
AF2_BINDER_TOOL_LOSS_ALIASES: dict[str, str] = {
    "iplddt": "i_plddt",
    "ipae": "i_pae",
    "iptm": "i_ptm",
}
AF2_BINDER_CANONICAL_LOSS_ALIASES: dict[str, str] = {
    tool_key: canonical_key for canonical_key, tool_key in AF2_BINDER_TOOL_LOSS_ALIASES.items()
}
# ColabDesign's AF2 binder PAE/iPAE scale (max_error_bin); distinct from the
# generic predictor's 31.75 Angstrom constant in structure_confidence_constraint.py.
AF2_BINDER_PAE_MAXIMUM: float = 31.0
AF2_BINDER_TOOL_OBJECTIVE_KEYS: frozenset[str] = frozenset(
    {
        "plddt",
        "i_plddt",
        "pae",
        "i_pae",
        "con",
        "i_con",
        "rg",
        "i_ptm",
        "helix",
        "beta_strand",
        "dgram_cce",
        "NC",
    }
)
AF2_BINDER_CONFIDENCE_LOSS_BY_METRIC: dict[str, str | None] = {
    "avg_plddt": "plddt",
    # No ColabDesign pTM loss key; ptm comes from a metric-only prediction (empty loss_weights).
    "ptm": None,
    "iptm": "iptm",
    "avg_pae": "pae",
    "iplddt": "iplddt",
    "ipae": "ipae",
}


class AF2BinderPrediction(BaseModel):
    """Forward AF2 binder result in proto-language canonical terms."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    loss: float
    metrics: dict[str, Any]
    structure: Structure
    structures: tuple[Structure | None, ...]


class AF2BinderEvaluation(BaseModel):
    """One AF2 binder call composed back into the weighted ColabDesign objective."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    loss: float
    gradient: np.ndarray | None
    metrics: dict[str, Any]
    structure: Structure


#: Loss keys ColabDesign reports as ``1 - confidence``; the tool reports the confidence itself.
_CONFIDENCE_LOSS_KEYS: frozenset[str] = frozenset({"plddt", "iptm"})

#: Germinal fields that need the AF2 template-redesign gradient tool, with their inactive values.
_TEMPLATE_REDESIGN_DEFAULTS: dict[str, Any] = {
    "binder_chain": None,
    "backend": "base",
    "bias_redesign": None,
    "design_positions": None,
    "framework_contact_offset": 1.0,
}


def _af2_binder_term(loss_key: str, config: AlphaFold2BinderStructureConfig) -> AlphaFold2Term:
    """Return the alphafold2-binder-gradient term computing one ColabDesign loss key."""
    defaults = AlphaFold2BinderStructureConfig.model_fields
    if loss_key == "con":
        changed = config.intra_contact_num != defaults["intra_contact_num"].default or (
            config.intra_contact_cutoff != defaults["intra_contact_cutoff"].default
        )
        return (
            AlphaFold2ContactTerm(num_contacts=config.intra_contact_num, cutoff=config.intra_contact_cutoff)
            if changed
            else AlphaFold2ContactTerm()
        )
    if loss_key == "i_con":
        changed = config.inter_contact_num != defaults["inter_contact_num"].default or (
            config.inter_contact_cutoff != defaults["inter_contact_cutoff"].default
        )
        return (
            AlphaFold2InterfaceContactTerm(num_contacts=config.inter_contact_num, cutoff=config.inter_contact_cutoff)
            if changed
            else AlphaFold2InterfaceContactTerm()
        )
    terms: dict[str, type[AlphaFold2Term]] = {
        "plddt": AlphaFold2PlddtTerm,
        "pae": AlphaFold2PaeTerm,
        "ipae": AlphaFold2InterfacePaeTerm,
        "iptm": AlphaFold2InterfacePtmTerm,
        "rg": AlphaFold2RgTerm,
        "helix": AlphaFold2HelixTerm,
        "beta_strand": AlphaFold2BetaStrandTerm,
        "NC": AlphaFold2TerminiDistanceTerm,
    }
    if loss_key == "dgram_cce":
        raise ValueError(
            "AF2 binder loss key 'dgram_cce' is supervised against a binder template; it is offered by "
            "alphafold2-binder-redesign-gradient, which this constraint does not use yet (Germinal port)."
        )
    if loss_key not in terms:
        raise ValueError(
            f"AF2 binder loss key {loss_key!r} has no term on the AF2 gradient tools; interface pLDDT "
            "would be 'plddt' restricted to interface positions, which this constraint does not expose yet."
            if loss_key == "iplddt"
            else f"AF2 binder loss key {loss_key!r} has no alphafold2-binder-gradient term."
        )
    return terms[loss_key]()


def run_af2_binder(
    binder_logits: np.ndarray,
    config: AlphaFold2BinderStructureConfig,
    loss_weights: dict[str, float],
    *,
    temperature: float,
    soft: float,
    hard: float,
    compute_gradient: bool,
) -> AF2BinderEvaluation:
    """Run alphafold2-binder-gradient and compose its terms into the weighted ColabDesign loss.

    The tool returns one raw value and gradient per term; this restores the previous contract of
    one weighted loss, its gradient, and ColabDesign-convention per-term losses in the metrics
    (``1 - confidence`` for pLDDT and ipTM). Three adjustments keep results equal to the
    previous ``alphafold2-gradient`` tool:

    - ``temperature`` is halved: that tool left ColabDesign's logit scale at 2.0, which this
      tool pins to 1.0, and ``softmax(2x / T)`` equals ``softmax(x / (T / 2))``.
    - ``omit_aas`` is passed as the tool's ``excluded_amino_acids``, the same softmax-only bias
      as ColabDesign's ``rm_aa``, so the raw branch used at ``soft < 1`` sees the logits as given.
    - Contact settings map to term selectors and are only sent when they differ from
      ColabDesign's defaults.

    Args:
        binder_logits (np.ndarray): Binder ``(L, 20)`` logits in ``PROTEIN_AMINO_ACIDS`` order.
        config (AlphaFold2BinderStructureConfig): AF2 binder configuration.
        loss_weights (dict[str, float]): Weight per ColabDesign loss key; zero-weight keys are
            still evaluated so their per-term losses reach the metrics.
        temperature (float): Softmax temperature on the previous tool's scale.
        soft (float): ColabDesign soft coefficient.
        hard (float): ColabDesign hard coefficient.
        compute_gradient (bool): Whether to differentiate the weighted loss.

    Returns:
        AF2BinderEvaluation: Weighted loss, its gradient when requested, metrics, and structure.

    Raises:
        ValueError: If ``config`` asks for template-based redesign or a loss key has no term.
        RuntimeError: If the tool reports failure or omits a requested gradient.
    """
    redesign = [name for name, off in _TEMPLATE_REDESIGN_DEFAULTS.items() if getattr(config, name) != off]
    if redesign:
        raise ValueError(
            f"AF2 binder settings {redesign} need template-based binder redesign, which "
            "alphafold2-binder-gradient does not perform; it returns with the AF2 template-redesign "
            "gradient tool in a follow-up. Set binder_chain=None for de novo design."
        )
    # The tool needs one term; a metric-only call (no weights) still reports pLDDT's loss.
    keys = list(loss_weights) or ["plddt"]
    logits = np.array(binder_logits, dtype=np.float64)
    output = run_alphafold2_binder_gradient(
        AlphaFold2BinderGradientInput(
            inputs=[
                AlphaFold2BinderGradientCandidate(
                    logits=logits.tolist(),
                    target_pdb=config.target_pdb,  # coerced from path or content
                    target_chain=",".join(config.target_chains),
                    target_hotspot=config.target_hotspot,
                )
            ],
            temperature=temperature / 2,
        ),
        AlphaFold2BinderGradientConfig(
            gradient_terms=[_af2_binder_term(key, config) for key in keys],
            include_pae_matrix=config.include_pae_matrix,
            num_recycles=config.num_recycles,
            recycle_mode=config.recycle_mode,
            model_num=config.model_num,
            sample_models=config.sample_models,
            use_multimer=config.use_multimer,
            rm_target_seq=config.rm_target_seq,
            rm_target_sc=config.rm_target_sc,
            rm_template_ic=config.rm_template_ic,
            excluded_amino_acids=config.omit_aas,
            device=config.device,
            seed=next_af2_binder_seed(config),
            soft=soft,
            hard=hard,
            compute_gradient=compute_gradient,
        ),
    )
    if getattr(output, "success", None) is False:
        detail = "\n".join(str(error).strip() for error in output.errors or [] if str(error).strip())
        raise RuntimeError(f"AF2 binder gradient failed: {detail or 'tool returned success=False'}")
    (result,) = output.results
    metrics = dict(result.metrics)
    loss = 0.0
    gradient = np.zeros_like(logits) if compute_gradient else None
    for key, term in zip(keys, result.terms, strict=True):
        sign = -1.0 if key in _CONFIDENCE_LOSS_KEYS else 1.0
        term_loss = 1.0 - term.term_value if sign < 0 else term.term_value
        metrics[AF2_BINDER_TOOL_LOSS_ALIASES.get(key, key)] = term_loss
        weight = loss_weights.get(key, 0.0)
        loss += weight * term_loss
        if gradient is not None:
            if term.gradient is None:
                raise RuntimeError("AF2 binder compute_gradient=True must return a gradient for every term.")
            gradient += weight * sign * np.asarray(term.gradient, dtype=np.float64)
    return AF2BinderEvaluation(loss=loss, gradient=gradient, metrics=metrics, structure=result.structure)


def next_af2_binder_seed(config: AlphaFold2BinderStructureConfig) -> int | None:
    """Derive deterministic per-evaluation AF2 seeds without replaying one RNG state."""
    if config.seed is None:
        return None
    seed = config.seed + config._evaluation_seed_offset
    config._evaluation_seed_offset += 1
    return seed


def validate_af2_binder_inputs(
    proposal_tuple: tuple[Sequence, ...],
    config: AlphaFold2BinderStructureConfig,
) -> None:
    """Validate AF2 binder role indices and protein-only inputs."""
    n_inputs = len(proposal_tuple)
    all_indices = [config.binder_input_index, *config.target_input_indices]
    out_of_bounds = [idx for idx in all_indices if idx >= n_inputs]
    if out_of_bounds:
        raise ValueError(f"AF2 binder input indices {out_of_bounds} out of bounds for {n_inputs} input(s).")
    for idx in all_indices:
        if proposal_tuple[idx].sequence_type != "protein":
            raise TypeError(
                f"AF2 binder structure constraints support protein inputs only; "
                f"input {idx} has type {proposal_tuple[idx].sequence_type!r}."
            )


def af2_binder_confidence_loss_weights(target_metric: str) -> dict[str, float]:
    """Return the AF2 objective weights needed to expose one confidence metric."""
    if target_metric not in AF2_BINDER_CONFIDENCE_LOSS_BY_METRIC:
        return {}
    loss_key = AF2_BINDER_CONFIDENCE_LOSS_BY_METRIC[target_metric]
    return {loss_key: 1.0} if loss_key is not None else {}


def canonical_af2_binder_metrics(output_metrics: dict[str, Any]) -> dict[str, Any]:
    """Return AF2 outputs as predictor-like metrics plus objective terms.

    Predictor-style confidence values use the same names as other structure
    tools (``avg_plddt``, ``iptm``, ``avg_pae``, ``iplddt``, ``ipae``).
    ColabDesign objective terms are kept separately as ``loss_*`` keys, e.g.
    ``loss_ipae`` for the tool's ``i_pae`` objective. When a predictor-style
    value is not reported directly but can be inferred from an AF2 objective,
    this adapter derives it without dropping the original ``loss_*`` value.
    """
    metrics: dict[str, Any] = {}
    for key, value in output_metrics.items():
        if key.startswith("loss_"):
            loss_key = key.removeprefix("loss_")
            canonical_key = "loss_" + AF2_BINDER_CANONICAL_LOSS_ALIASES.get(loss_key, loss_key)
        elif key in AF2_BINDER_TOOL_OBJECTIVE_KEYS:
            canonical_key = "loss_" + AF2_BINDER_CANONICAL_LOSS_ALIASES.get(key, key)
        else:
            canonical_key = AF2_BINDER_CANONICAL_LOSS_ALIASES.get(key, key)
        metrics[canonical_key] = value

    loss_plddt = _metric_float(metrics, "loss_plddt")
    if "avg_plddt" not in metrics and loss_plddt is not None:
        metrics["avg_plddt"] = _confidence_from_loss(loss_plddt)

    loss_iptm = _metric_float(metrics, "loss_iptm")
    if "iptm" not in metrics and loss_iptm is not None:
        metrics["iptm"] = _confidence_from_loss(loss_iptm)

    loss_pae = _metric_float(metrics, "loss_pae")
    if "avg_pae" not in metrics and loss_pae is not None:
        metrics["avg_pae"] = loss_pae * AF2_BINDER_PAE_MAXIMUM

    loss_iplddt = _metric_float(metrics, "loss_iplddt")
    if "iplddt" not in metrics and loss_iplddt is not None:
        metrics["iplddt"] = _confidence_from_loss(loss_iplddt)

    loss_ipae = _metric_float(metrics, "loss_ipae")
    if "ipae" not in metrics and loss_ipae is not None:
        metrics["ipae"] = loss_ipae * AF2_BINDER_PAE_MAXIMUM

    return metrics


def af2_binder_structures(
    output_structure: Structure, config: AlphaFold2BinderStructureConfig, n_inputs: int
) -> tuple[Structure | None, ...]:
    """Return per-input structures from an AF2 binder complex.

    Output chains are positional (targets A..N-1; de-novo binder next: N=1 -> "B", N=2 -> "C"),
    not the source-PDB ``target_chains`` ids. An explicit ``binder_chain`` (redesign) is used as-is.
    """
    structures: list[Structure | None] = [None] * n_inputs
    n_targets = len(config.target_chains)
    binder_chain = config.binder_chain if config.binder_chain is not None else string.ascii_uppercase[n_targets]
    structures[config.binder_input_index] = output_structure.select_chain(binder_chain)
    target_letters = [string.ascii_uppercase[position] for position in range(n_targets)]
    if len(config.target_input_indices) == n_targets:
        # One target input slot per chain (Germinal, single-chain de novo).
        for position, input_idx in enumerate(config.target_input_indices):
            structures[input_idx] = output_structure.select_chain(target_letters[position])
    else:
        # One slot holding all target chains (de-novo BindCraft concatenated target).
        structures[config.target_input_indices[0]] = output_structure.select_chains(target_letters)
    return tuple(structures)


def af2_binder_constraint_output_metadata(
    output_metrics: dict[str, Any],
    *,
    output_loss: float,
    output_structure: Structure,
    loss_key: str,
    group_loss: float | None = None,
) -> dict[str, Any]:
    """Build metadata for an AF2 binder-backed structure constraint result."""
    metrics = canonical_af2_binder_metrics(output_metrics)
    metadata = {
        **metrics,
        "af2_loss_key": loss_key,
        "loss": output_loss,
        "pdb_output": output_structure.structure_pdb,
        "structure_tool": "alphafold2_binder",
    }
    if group_loss is not None:
        metadata["af2_group_loss"] = group_loss
    return metadata


def af2_binder_confidence_output_metadata(
    output_metrics: dict[str, Any],
    *,
    output_loss: float,
    output_structure: Structure,
    target_metric: str,
) -> dict[str, Any]:
    """Build metadata for an AF2 binder-backed confidence constraint result."""
    loss_key = AF2_BINDER_CONFIDENCE_LOSS_BY_METRIC.get(target_metric)
    if loss_key is not None:
        return af2_binder_constraint_output_metadata(
            output_metrics,
            output_loss=output_loss,
            output_structure=output_structure,
            loss_key=loss_key,
        )

    metrics = canonical_af2_binder_metrics(output_metrics)
    return {
        **metrics,
        "loss": output_loss,
        "pdb_output": output_structure.structure_pdb,
        "structure_tool": "alphafold2_binder",
    }


def evaluate_af2_binder_predictions(
    proposals: list[tuple[Sequence, ...]],
    config: StructureBasedConstraintConfig,
    *,
    loss_weights: dict[str, float],
) -> list[AF2BinderPrediction]:
    """Run forward AF2 binder predictions and return canonical metrics.

    This is the forward-only adapter shared by confidence constraints and
    raw AF2 objective constraints. Public constraints should stay expressed in
    biological terms; this helper owns the current proto-tools binder protocol
    call shape, canonical loss-key translation, and per-chain structure split.
    """
    af2_config = config.alphafold2_binder_config
    predictions: list[AF2BinderPrediction] = []
    for proposal_tuple in proposals:
        validate_af2_binder_inputs(proposal_tuple, af2_config)
        binder_seq = proposal_tuple[af2_config.binder_input_index]
        evaluation = run_af2_binder(
            np.asarray(one_hot_protein_matrix(binder_seq.sequence)),
            af2_config,
            loss_weights,
            temperature=1.0,
            soft=0.0,
            hard=1.0,
            compute_gradient=False,
        )
        predictions.append(
            AF2BinderPrediction(
                loss=evaluation.loss,
                metrics=canonical_af2_binder_metrics(evaluation.metrics),
                structure=evaluation.structure,
                structures=af2_binder_structures(evaluation.structure, af2_config, len(proposal_tuple)),
            )
        )
    return predictions


def evaluate_af2_binder_confidence_predictions(
    proposals: list[tuple[Sequence, ...]],
    config: StructureBasedConstraintConfig,
    *,
    target_metric: str,
) -> list[AF2BinderPrediction]:
    """Run AF2 binder with the objective needed for a confidence metric."""
    return evaluate_af2_binder_predictions(
        proposals,
        config,
        loss_weights=af2_binder_confidence_loss_weights(target_metric),
    )


def evaluate_af2_binder_loss_constraint(
    proposals: list[tuple[Sequence, ...]],
    config: StructureBasedConstraintConfig,
    loss_key: str,
) -> list[ConstraintOutput]:
    """Forward-score one AF2 binder loss term for each proposal."""
    if loss_key not in AF2_BINDER_LOSS_TERMS:
        raise ValueError(f"AF2 binder loss key {loss_key!r} is not supported.")

    return [
        ConstraintOutput(
            score=prediction.loss,
            metadata=af2_binder_constraint_output_metadata(
                prediction.metrics,
                output_loss=prediction.loss,
                output_structure=prediction.structure,
                loss_key=loss_key,
            ),
            structures=prediction.structures,
        )
        for prediction in evaluate_af2_binder_predictions(proposals, config, loss_weights={loss_key: 1.0})
    ]


def _metric_float(metrics: dict[str, Any], key: str) -> float | None:
    value = metrics.get(key)
    if isinstance(value, int | float):
        return float(value)
    return None


def _confidence_from_loss(loss: float) -> float:
    return min(max(1.0 - loss, 0.0), 1.0)
