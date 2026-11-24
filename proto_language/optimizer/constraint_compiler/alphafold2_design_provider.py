"""AF2 single-chain design adapter for the private constraint compiler.

The AF2 hallucination and fixed-backbone (fixbb) backends fold one designed chain and return one
raw value and gradient per requested ColabDesign quantity, which
``utils.alphafold2_design.run_af2_design`` composes into a weighted loss. This module maps the
public structure constraints to those loss keys, checks that a constraint can be a differentiable
objective on the optimizer's target segment, groups compatible constraints into one tool call per
proposal, and writes per-constraint metadata. It mirrors ``alphafold2_binder_provider.py``.

Examples:
    >>> AF2_DESIGN_LOSS_BY_FUNCTION[structure_plddt_constraint]  # 'plddt'
"""

from __future__ import annotations

import json
import logging
from typing import Any

import numpy as np
from pydantic import ValidationError

from proto_language.constraint.protein_structure.structure_confidence_constraint import (
    structure_pae_constraint,
    structure_plddt_constraint,
)
from proto_language.constraint.protein_structure.structure_constraint_config import (
    AF2_DESIGN_TOOLS,
    AlphaFold2FixBBStructureConfig,
    StructureBasedConstraintConfig,
)
from proto_language.constraint.protein_structure.structure_geometry_constraint import (
    structure_beta_strand_constraint,
    structure_contact_constraint,
    structure_distogram_cce_constraint,
    structure_helix_constraint,
    structure_radius_gyration_constraint,
    structure_termini_distance_constraint,
)
from proto_language.core import Constraint, Segment
from proto_language.optimizer.constraint_compiler.alphafold2_binder_provider import _target_pdb_group_identity
from proto_language.optimizer.constraint_compiler.base import (
    CompiledConstraint,
    EffectiveWeight,
    GradientProvider,
    GradientProviderOutput,
    _sum_weights_by_objective_key,
)
from proto_language.utils import one_hot_protein_matrix
from proto_language.utils.alphafold2_design import (
    AF2_DESIGN_LOSS_TERMS,
    AF2DesignEvaluation,
    af2_design_config,
    af2_design_constraint_output_metadata,
    run_af2_design,
    validate_af2_design_inputs,
)

logger = logging.getLogger(__name__)

# Compiler-private mapping from public constraints to design-backend loss keys. Which keys a given
# backend computes is ``AF2_DESIGN_LOSS_TERMS``; the constraint configs refuse the others.
AF2_DESIGN_LOSS_BY_FUNCTION = {
    structure_plddt_constraint: "plddt",
    structure_pae_constraint: "pae",
    structure_contact_constraint: "con",
    structure_helix_constraint: "helix",
    structure_beta_strand_constraint: "beta_strand",
    structure_radius_gyration_constraint: "rg",
    structure_termini_distance_constraint: "NC",
    structure_distogram_cce_constraint: "dgram_cce",
}


class AF2DesignGradientProvider(GradientProvider):
    """Grouped AF2 hallucination or fixbb provider for several public structure terms.

    Constraints that share the target segment, backend and backend config are aggregated into one
    weighted tool call per proposal, like the AF2 binder provider.

    Examples:
        >>> config = StructureBasedConstraintConfig(structure_tool="alphafold2_hallucination")
        >>> segment = Segment(length=60, sequence_type="protein")
        >>> AF2DesignGradientProvider(
        ...     constraints=[], config=config, target_segment=segment
        ... ).label  # 'af2_hallucination[]'
    """

    def __init__(
        self,
        *,
        constraints: list[CompiledConstraint],
        config: StructureBasedConstraintConfig,
        target_segment: Segment,
    ):
        """Create a grouped AF2 design gradient provider.

        Args:
            constraints (list[CompiledConstraint]): Compiled public constraints in the weighted loss;
                may start empty and be filled by ``add_gradient_constraint``.
            config (StructureBasedConstraintConfig): Structure config naming the design backend,
                shared by every constraint in the group.
            target_segment (Segment): The designed segment, the single input of every constraint.
        """
        self.constraints = constraints
        self.config = config
        self.target_segment = target_segment
        self.label = _provider_label(config.structure_tool, constraints)

    def compute(
        self,
        *,
        temperature: float,
        soft: float,
        hard: float,
        step: int,
        effective_weight: EffectiveWeight,
    ) -> GradientProviderOutput:
        """Run one design-backend gradient call per proposal and compose the weighted loss.

        Args:
            temperature (float): Relaxed-sequence softmax temperature.
            soft (float): Soft sequence coefficient for the differentiable call.
            hard (float): Hard sequence coefficient for the differentiable call.
            step (int): Optimizer step used to evaluate scheduled constraint weights.
            effective_weight (EffectiveWeight): Callback returning each public constraint's
                current scalar weight.

        Returns:
            GradientProviderOutput: Proposal-aligned grouped gradients and grouped weighted losses.

        Raises:
            RuntimeError: If a proposal has no logits.
        """
        loss_weights = _sum_weights_by_objective_key(
            (compiled.objective_key, effective_weight(compiled.constraint, step)) for compiled in self.constraints
        )
        design = af2_design_config(self.config)
        gradients: list[np.ndarray] = []
        losses: list[float] = []
        for proposal_idx, designed in enumerate(self.target_segment.proposal_sequences):
            if designed.logits is None:
                raise RuntimeError(f"{self.label} proposal {proposal_idx}: designed input is missing logits.")
            if all(weight == 0.0 for weight in loss_weights.values()):
                gradients.append(np.zeros_like(designed.logits, dtype=np.float64))
                losses.append(0.0)
                continue
            evaluation = run_af2_design(
                designed.logits,
                self.config.structure_tool,
                design,
                loss_weights,
                temperature=temperature,
                soft=soft,
                hard=hard,
                compute_gradient=True,
            )
            assert evaluation.gradient is not None  # noqa: S101 -- compute_gradient=True guarantees it
            gradients.append(evaluation.gradient)
            losses.append(evaluation.loss)
            _write_group_metadata(self.constraints, self.config.structure_tool, proposal_idx, evaluation)
            designed.structure = evaluation.structure
        return GradientProviderOutput(label=self.label, gradients=gradients, losses=losses)


def config_for_constraint(constraint: Constraint, *, strict: bool = False) -> StructureBasedConstraintConfig | None:
    """Parse a constraint's structure config; ``strict`` re-raises parse errors instead of returning None.

    Args:
        constraint (Constraint): Constraint whose ``function_config`` should be a structure config.
        strict (bool): If True, re-raise parse errors.

    Returns:
        StructureBasedConstraintConfig | None: Parsed structure config, or ``None``.
    """
    config = constraint.function_config
    if isinstance(config, StructureBasedConstraintConfig):
        return config
    if isinstance(config, dict):
        try:
            return StructureBasedConstraintConfig(**config)
        except (TypeError, ValidationError):
            if strict:
                raise
    return None


def objective_key_for_constraint(constraint: Constraint) -> str | None:
    """Return the design-backend loss key for ``constraint``, or ``None`` when it does not use one.

    The key comes from the constraint function object, and only when the constraint's
    ``structure_tool`` is a design backend that computes it.

    Args:
        constraint (Constraint): Public constraint to inspect.

    Returns:
        str | None: Loss key for a design-backed constraint, otherwise ``None``.
    """
    if constraint.function is None:
        return None
    key = AF2_DESIGN_LOSS_BY_FUNCTION.get(constraint.function)
    config = config_for_constraint(constraint)
    if key is None or config is None or config.structure_tool not in AF2_DESIGN_TOOLS:
        return None
    return key if key in AF2_DESIGN_LOSS_TERMS[config.structure_tool] else None


def unsupported_gradient_reason(constraint: Constraint) -> str | None:
    """Return a targeted error for design-backed constraints that have no gradient.

    Args:
        constraint (Constraint): Constraint that failed objective-key lookup.

    Returns:
        str | None: User-facing explanation, or ``None`` when the constraint does not use a design backend.
    """
    config = config_for_constraint(constraint)
    if config is None or config.structure_tool not in AF2_DESIGN_TOOLS:
        return None
    supported = sorted(AF2_DESIGN_LOSS_TERMS[config.structure_tool])
    return (
        f"Constraint '{constraint.label}' with structure_tool={config.structure_tool!r} is forward-only; "
        f"that backend differentiates the losses {supported} (structure-ptm reads a metric, not a loss)."
    )


def validate_gradient_constraint(
    constraint: Constraint, target_segment: Segment, config: StructureBasedConstraintConfig
) -> None:
    """Validate that a constraint can be a design-backend gradient objective.

    The constraint's single input must be the optimizer's target segment, a protein (for fixbb one
    residue per reference-chain residue), and the constraint must not be a filter.

    Args:
        constraint (Constraint): Public constraint being compiled.
        target_segment (Segment): Segment whose logits the gradient optimizer will update.
        config (StructureBasedConstraintConfig): Parsed structure config naming a design backend.

    Raises:
        ValueError: If the constraint is a filter, has more than one input, its input is not the
            target segment, or a fixbb input's length differs from the reference chain.
        TypeError: If the input is not a protein.
    """
    if constraint.threshold is not None:
        raise ValueError(f"Constraint '{constraint.label}' is a filter; filters are not differentiable objectives.")
    validate_af2_design_inputs(constraint.inputs, config.structure_tool, af2_design_config(config))
    if constraint.inputs[0] is not target_segment:
        raise ValueError(
            f"Constraint '{constraint.label}' designs its single input; GradientOptimizer target_segment must be it."
        )


def group_key(constraint: Constraint, config: StructureBasedConstraintConfig) -> tuple[Any, ...]:
    """Build the identity key deciding which constraints share one design-backend call.

    Constraints group when they design the same segment object with the same backend and backend
    config. Seeds are excluded, since grouped objectives share one stochastic evaluation; a fixbb
    reference file is keyed by content, so equivalent paths group together.

    Args:
        constraint (Constraint): Constraint being considered for grouping.
        config (StructureBasedConstraintConfig): Parsed structure config naming a design backend.

    Returns:
        tuple[Any, ...]: Hashable key of the input identity, backend and serialized backend config.
    """
    design = af2_design_config(config)
    payload = design.model_dump(mode="json", exclude={"seed", "reference_pdb"})
    reference = (
        _target_pdb_group_identity(design.reference_pdb) if isinstance(design, AlphaFold2FixBBStructureConfig) else None
    )
    return (id(constraint.inputs[0]), config.structure_tool, reference, json.dumps(payload, sort_keys=True))


def add_gradient_constraint(provider: AF2DesignGradientProvider, compiled: CompiledConstraint) -> None:
    """Attach one compiled public constraint to an existing design provider.

    Args:
        provider (AF2DesignGradientProvider): Provider to mutate.
        compiled (CompiledConstraint): Compiled public constraint to append.
    """
    provider.constraints.append(compiled)
    provider.label = _provider_label(provider.config.structure_tool, provider.constraints)


def can_group_scoring_constraint(constraint: Constraint, objective_key: str | None) -> bool:
    """Return whether ``constraint`` can join a grouped design-backend forward call.

    Filters keep their direct evaluation path, so pass/fail semantics are unchanged.

    Args:
        constraint (Constraint): Public scoring constraint being considered.
        objective_key (str | None): Loss key from ``objective_key_for_constraint``.

    Returns:
        bool: Whether the constraint is eligible for grouped forward scoring.
    """
    return objective_key is not None and constraint.threshold is None


def evaluate_scoring_group(compiled_constraints: list[CompiledConstraint], mask: list[bool]) -> list[float]:
    """Forward-evaluate a compatible group of design-backed scoring constraints.

    Each evaluated proposal's one-hot sequence gets one tool call returning the weighted sum of the
    requested losses, the same objective the gradient provider differentiates. Skipped proposals
    keep ``NaN``.

    Args:
        compiled_constraints (list[CompiledConstraint]): Non-empty group sharing input and config.
        mask (list[bool]): Proposal-level evaluation mask; ``False`` entries are skipped.

    Returns:
        list[float]: Proposal-aligned weighted grouped scores.

    Raises:
        ValueError: If the group's first constraint no longer has a parseable structure config.
    """
    first = compiled_constraints[0].constraint
    config = config_for_constraint(first, strict=True)
    if config is None:
        raise ValueError(f"Constraint '{first.label}' must use StructureBasedConstraintConfig.")
    design = af2_design_config(config)
    loss_weights = _sum_weights_by_objective_key(
        (compiled.objective_key, compiled.constraint.weight) for compiled in compiled_constraints
    )
    segment = first.inputs[0]
    scores = [float("nan")] * segment.num_proposals
    for proposal_idx, should_eval in enumerate(mask):
        if not should_eval:
            continue
        designed = segment.proposal_sequences[proposal_idx]
        validate_af2_design_inputs((designed,), config.structure_tool, design)
        evaluation = run_af2_design(
            np.asarray(one_hot_protein_matrix(designed.sequence)),
            config.structure_tool,
            design,
            loss_weights,
            temperature=1.0,
            soft=0.0,
            hard=1.0,
            compute_gradient=False,
        )
        scores[proposal_idx] = evaluation.loss
        _write_group_metadata(compiled_constraints, config.structure_tool, proposal_idx, evaluation)
        designed.structure = evaluation.structure
    return scores


def _write_group_metadata(
    compiled_constraints: list[CompiledConstraint],
    structure_tool: str,
    proposal_idx: int,
    evaluation: AF2DesignEvaluation,
) -> None:
    """Write each public constraint's own loss and the shared call's metrics to its metadata."""
    for compiled in compiled_constraints:
        score = float(evaluation.metrics[f"loss_{compiled.objective_key}"])
        metadata = af2_design_constraint_output_metadata(
            evaluation, structure_tool=structure_tool, loss_key=compiled.objective_key, output_loss=score
        )
        metadata["af2_group_loss"] = evaluation.loss
        compiled.constraint._write_constraint_metadata(proposal_idx, score, metadata)


def _provider_label(structure_tool: str, constraints: list[CompiledConstraint]) -> str:
    """Return the grouped provider label shown in optimizer traces."""
    backend = structure_tool.removeprefix("alphafold2_")
    return f"af2_{backend}[" + ",".join(c.constraint.label for c in constraints) + "]"
