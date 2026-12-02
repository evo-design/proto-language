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
from collections.abc import Callable
from typing import Any

import numpy as np
from proto_tools import Structure
from proto_tools.tools.structure_prediction.alphafold2 import (
    AlphaFold2BetaStrandTerm,
    AlphaFold2BinderGradientCandidate,
    AlphaFold2BinderGradientConfig,
    AlphaFold2BinderGradientInput,
    AlphaFold2BinderRedesignGradientCandidate,
    AlphaFold2BinderRedesignGradientConfig,
    AlphaFold2BinderRedesignGradientInput,
    AlphaFold2ContactTerm,
    AlphaFold2DgramCCETerm,
    AlphaFold2FrameworkContactTerm,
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
    run_alphafold2_binder_redesign_gradient,
)
from pydantic import BaseModel, ConfigDict

from proto_language.constraint.protein_structure.structure_constraint_config import (
    PAE_MAXIMUM,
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
# ColabDesign's pae/i_pae terms divide by its max_error_bin (31 A), but AF2's expected PAE reaches
# PAE_MAXIMUM (31.75 A). The adapter rescales those terms to PAE_MAXIMUM, so the gradient objective
# equals the score structure-pae and structure-ipae report.
AF2_BINDER_PAE_MAXIMUM: float = 31.0
_PAE_RESCALE: float = AF2_BINDER_PAE_MAXIMUM / PAE_MAXIMUM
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
_CONFIDENCE_LOSS_KEYS: frozenset[str] = frozenset({"plddt", "iplddt", "iptm"})

#: Floor on the framework-penalty denominator.
_FRAMEWORK_PENALTY_FLOOR: float = 1e-8


def _design_positions(config: AlphaFold2BinderStructureConfig, binder_len: int) -> list[int] | None:
    """Return ``design_positions`` 1-indexed, or ``None`` when unset."""
    if config.design_positions is None:
        return None
    out_of_range = [p for p in config.design_positions if not 0 <= p < binder_len]
    if out_of_range:
        raise ValueError(f"AF2 binder design_positions {out_of_range} fall outside the {binder_len}-residue binder.")
    return sorted({p + 1 for p in config.design_positions})


def _af2_binder_terms(loss_key: str, config: AlphaFold2BinderStructureConfig, binder_len: int) -> list[AlphaFold2Term]:
    """Return the AF2 gradient-tool terms that compute one ColabDesign loss key.

    ``design_positions`` restricts ``iplddt``, ``ipae`` and ``i_con`` to the designed residues and
    ``dgram_cce`` to the rest. ``framework_contact_offset`` replaces ``i_con`` with the framework
    contact penalty, which also needs ``fw_i_con``. ``pae_pair_with_all`` and
    ``penalize_design_secondary_structure`` select the ``pae`` and ``helix``/``beta_strand``
    variants; strands are scored over the neighbours of the designed positions.
    """
    if loss_key == "dgram_cce" and config.binder_chain is None:
        raise ValueError(
            "AF2 binder loss key 'dgram_cce' measures agreement with a binder template; set binder_chain "
            "to the template chain being redesigned."
        )
    designed = _design_positions(config, binder_len)
    framework = None if designed is None else [q for q in range(1, binder_len + 1) if q not in designed] or None
    if loss_key == "iplddt":
        if designed is None:
            raise ValueError("AF2 binder loss key 'iplddt' is pLDDT over the designed positions; set design_positions.")
        return [AlphaFold2PlddtTerm(positions=designed)]
    if loss_key == "ipae":
        return [AlphaFold2InterfacePaeTerm(positions=designed)]
    if loss_key == "pae" and config.pae_pair_with_all:
        return [AlphaFold2PaeTerm(pair_with_all=True)]
    if loss_key == "dgram_cce":
        return [AlphaFold2DgramCCETerm(positions=framework)]
    if config.penalize_design_secondary_structure and loss_key in ("helix", "beta_strand"):
        positions = designed or list(range(1, binder_len + 1))
        if loss_key == "helix":
            return [AlphaFold2HelixTerm(positions=positions, form="out_of_range")]
        neighbours = sorted({q for p in positions for q in (p - 1, p + 1) if 1 <= q <= binder_len})
        return [AlphaFold2BetaStrandTerm(positions=neighbours, form="out_of_range", top_k=max(len(positions) // 3, 1))]
    defaults = AlphaFold2BinderStructureConfig.model_fields
    if loss_key == "con":
        changed = config.intra_contact_num != defaults["intra_contact_num"].default or (
            config.intra_contact_cutoff != defaults["intra_contact_cutoff"].default
        )
        return [
            AlphaFold2ContactTerm(num_contacts=config.intra_contact_num, cutoff=config.intra_contact_cutoff)
            if changed
            else AlphaFold2ContactTerm()
        ]
    if loss_key == "i_con":
        changed = config.inter_contact_num != defaults["inter_contact_num"].default or (
            config.inter_contact_cutoff != defaults["inter_contact_cutoff"].default
        )
        contacts = {"num_contacts": config.inter_contact_num, "cutoff": config.inter_contact_cutoff} if changed else {}
        interface = AlphaFold2InterfaceContactTerm.model_validate({"positions": designed, **contacts})
        if config.framework_contact_offset is None:
            return [interface]
        framework_positions = list(range(1, binder_len + 1)) if designed is None else framework
        if not framework_positions:
            return [interface]
        framework_term = AlphaFold2FrameworkContactTerm.model_validate(
            {"framework_positions": framework_positions, **contacts}
        )
        return [interface, framework_term]
    terms: dict[str, Callable[[], AlphaFold2Term]] = {
        "plddt": AlphaFold2PlddtTerm,
        "pae": AlphaFold2PaeTerm,
        "ipae": AlphaFold2InterfacePaeTerm,
        "iptm": AlphaFold2InterfacePtmTerm,
        "rg": AlphaFold2RgTerm,
        "helix": AlphaFold2HelixTerm,
        "beta_strand": AlphaFold2BetaStrandTerm,
        "NC": AlphaFold2TerminiDistanceTerm,
    }
    if loss_key not in terms:
        raise ValueError(f"AF2 binder loss key {loss_key!r} has no AF2 gradient-tool term.")
    return [terms[loss_key]()]


def _framework_penalty(
    i_con: float, fw_i_con: float, offset: float, i_con_grad: np.ndarray | None, fw_grad: np.ndarray | None
) -> tuple[float, np.ndarray | None]:
    """The framework contact penalty ``i_con**2 / max(fw_i_con - offset, 1e-8)`` and its gradient."""
    denominator = fw_i_con - offset
    floored = denominator <= _FRAMEWORK_PENALTY_FLOOR
    denominator = _FRAMEWORK_PENALTY_FLOOR if floored else denominator
    value = i_con**2 / denominator
    if i_con_grad is None or fw_grad is None:
        return value, None
    gradient = (2.0 * i_con / denominator) * i_con_grad
    if not floored:
        gradient = gradient - (i_con**2 / denominator**2) * fw_grad
    return value, gradient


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
    """Run the AF2 binder gradient tool and compose its terms into the weighted ColabDesign loss.

    De novo design (``binder_chain=None``) calls ``alphafold2-binder-gradient``; template
    redesign calls ``alphafold2-binder-redesign-gradient``, where ``bias_redesign`` biases the
    logits outside ``design_positions`` toward the template binder. See :func:`_af2_binder_terms`
    for how the config selects each loss key's terms.

    The tool returns one raw value and gradient per term; this restores the previous contract of
    one weighted loss, its gradient, and ColabDesign-convention per-term losses in the metrics
    (``1 - confidence`` for pLDDT and ipTM), except that ``pae``/``ipae`` are rescaled from
    ColabDesign's 31 A to ``PAE_MAXIMUM`` so they match the structure-pae/ipae scores. Three
    adjustments keep results equal to the previous ``alphafold2-gradient`` tool:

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
        ValueError: If a loss key has no term for this configuration, or ``bias_redesign``'s
            template chain does not match the binder length.
        RuntimeError: If the tool reports failure or omits a requested gradient.
    """
    # The tool needs one term; a metric-only call (no weights) still reports pLDDT's loss.
    keys = list(loss_weights) or ["plddt"]
    logits = np.array(binder_logits, dtype=np.float64)
    binder_len = len(logits)
    term_groups = [_af2_binder_terms(key, config, binder_len) for key in keys]
    terms = [term for group in term_groups for term in group]
    shared: dict[str, Any] = {
        "gradient_terms": terms,
        "include_pae_matrix": config.include_pae_matrix,
        "num_recycles": config.num_recycles,
        "recycle_mode": config.recycle_mode,
        "model_num": config.model_num,
        "sample_models": config.sample_models,
        "use_multimer": config.use_multimer,
        "rm_target_seq": config.rm_target_seq,
        "rm_target_sc": config.rm_target_sc,
        "excluded_amino_acids": config.omit_aas,
        "device": config.device,
        "seed": next_af2_binder_seed(config),
        "soft": soft,
        "hard": hard,
        "compute_gradient": compute_gradient,
    }
    output: Any
    if config.binder_chain is None:
        output = run_alphafold2_binder_gradient(
            AlphaFold2BinderGradientInput(
                inputs=[
                    AlphaFold2BinderGradientCandidate(
                        logits=logits.tolist(),
                        target_pdb=Structure(structure=config.target_pdb),  # path or content
                        target_chain=",".join(config.target_chains),
                        target_hotspot=config.target_hotspot,
                    )
                ],
                temperature=temperature / 2,
            ),
            AlphaFold2BinderGradientConfig(rm_template_ic=config.rm_template_ic, **shared),
        )
    else:
        if not config.rm_template_ic:
            raise ValueError(
                "AF2 binder redesign always masks inter-chain template contacts; rm_template_ic=False "
                "has no effect with binder_chain set."
            )
        candidate = AlphaFold2BinderRedesignGradientCandidate(
            logits=logits.tolist(),
            template_pdb=Structure(structure=config.target_pdb),  # path or content
            target_chain=",".join(config.target_chains),
            binder_chain=config.binder_chain,
            target_hotspot=config.target_hotspot,
        )
        if config.bias_redesign is not None:
            # With ColabDesign's logit scale pinned to 1, a bias on the logits is the same offset as
            # ColabDesign's own bias and leaves the gradient unchanged.
            template = candidate.template_pdb.get_chain_sequence(config.binder_chain)
            if len(template) != binder_len:
                raise ValueError(
                    f"AF2 binder template chain {config.binder_chain!r} has {len(template)} residues; "
                    f"the binder has {binder_len}."
                )
            designed = set(_design_positions(config, binder_len) or range(1, binder_len + 1))
            bias = config.bias_redesign * np.asarray(one_hot_protein_matrix(template), dtype=np.float64)
            for position in designed:
                bias[position - 1] = 0.0
            # Rebuilt rather than model_copy'd, so the biased logits are validated like the originals.
            candidate = AlphaFold2BinderRedesignGradientCandidate(
                **{**candidate.model_dump(exclude={"logits", "template_pdb"}), "template_pdb": candidate.template_pdb},
                logits=(logits + bias).tolist(),
            )
        output = run_alphafold2_binder_redesign_gradient(
            AlphaFold2BinderRedesignGradientInput(inputs=[candidate], temperature=temperature / 2),
            AlphaFold2BinderRedesignGradientConfig(**shared),
        )
    if getattr(output, "success", None) is False:
        detail = "\n".join(str(error).strip() for error in output.errors or [] if str(error).strip())
        raise RuntimeError(f"AF2 binder gradient failed: {detail or 'tool returned success=False'}")
    (result,) = output.results
    if len(result.terms) != len(terms):
        raise RuntimeError(f"AF2 binder gradient returned {len(result.terms)} terms for {len(terms)} requested.")
    if compute_gradient and any(term.gradient is None for term in result.terms):
        raise RuntimeError("AF2 binder compute_gradient=True must return a gradient for every term.")
    metrics = dict(result.metrics)
    loss = 0.0
    gradient = np.zeros_like(logits) if compute_gradient else None
    returned = iter(result.terms)
    for key, group in zip(keys, term_groups, strict=True):
        values = [next(returned) for _ in group]
        grads = [np.asarray(v.gradient, dtype=np.float64) if v.gradient is not None else None for v in values]
        term_grad: np.ndarray | None
        if len(values) == 2:  # framework contact penalty
            assert config.framework_contact_offset is not None  # noqa: S101 -- mypy type narrowing
            metrics["fw_i_con"] = values[1].term_value
            term_loss, term_grad = _framework_penalty(
                values[0].term_value, values[1].term_value, config.framework_contact_offset, grads[0], grads[1]
            )
        elif key in _CONFIDENCE_LOSS_KEYS:
            term_loss, term_grad = 1.0 - values[0].term_value, None if grads[0] is None else -grads[0]
        elif key in ("pae", "ipae"):
            term_loss = values[0].term_value * _PAE_RESCALE
            term_grad = None if grads[0] is None else grads[0] * _PAE_RESCALE
        else:
            term_loss, term_grad = values[0].term_value, grads[0]
        metrics[AF2_BINDER_TOOL_LOSS_ALIASES.get(key, key)] = term_loss
        weight = loss_weights.get(key, 0.0)
        loss += weight * term_loss
        if gradient is not None and term_grad is not None:
            gradient += weight * term_grad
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
        metrics["avg_pae"] = loss_pae * PAE_MAXIMUM

    loss_iplddt = _metric_float(metrics, "loss_iplddt")
    if "iplddt" not in metrics and loss_iplddt is not None:
        metrics["iplddt"] = _confidence_from_loss(loss_iplddt)

    loss_ipae = _metric_float(metrics, "loss_ipae")
    if "ipae" not in metrics and loss_ipae is not None:
        metrics["ipae"] = loss_ipae * PAE_MAXIMUM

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
