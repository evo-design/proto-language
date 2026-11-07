"""Hallucinate a protein binder against a fixed target with ESMFold2 inversion terms.

Wraps the ``esmfold2-inversion-binder-gradient`` tool, which folds the fixed target with the
designed binder and returns one raw value and gradient per requested term (inter-contact,
epitope, intra-contact, globularity, pseudo-perplexity). The constraint composes the selected
terms into one weighted loss with ``compose_terms``; every term is minimized. The forward mode
runs the same tool on the one-hot binder without gradients, so its score equals the backward loss.

Examples:
    >>> from proto_language.core import Constraint, Segment
    >>> binder = Segment(length=60, sequence_type="protein")
    >>> c = Constraint(
    ...     inputs=[binder],
    ...     function=esmfold2_inversion_binder_constraint,
    ...     function_config={"target_sequence": "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ"},
    ... )
    >>> scores = c.evaluate()  # list[float], one per proposal; lower = better binder
"""

import logging
from typing import Any, Literal

import numpy as np
from proto_tools import (
    ESMFold2BinderCandidate,
    ESMFold2BinderGradientConfig,
    ESMFold2BinderGradientInput,
    run_esmfold2_inversion_binder_gradient,
)
from proto_tools.utils import PROTEIN_AMINO_ACIDS, ProteinSequenceLogits, compose_terms
from pydantic import model_validator

from proto_language.constraint.constraint_registry import InputSlot, constraint
from proto_language.core import ConstraintOutput, Sequence
from proto_language.core.constraint import GradientConstraintOutput
from proto_language.utils import one_hot_protein_matrix
from proto_language.utils.base import BaseConfig, ConfigField

logger = logging.getLogger(__name__)


class ESMFold2InversionBinderConfig(BaseConfig):
    """Configuration for the ESMFold2 inversion binder constraint.

    Attributes:
        target_sequence (str): Fixed target chain in canonical one-letter amino acids.
        target_hotspot_ids (list[str] | None): Target residues to contact, such as ``"L15"``.
            Required when ``term_weights`` includes ``"epitope"``.
        term_weights (dict[str, float]): Weight per tool term to compose; keys must be in
            the tool's catalog (``inter_contact``, ``epitope``, ``intra_contact``,
            ``globularity``, ``plm_nll``).
        epitope_contact_distance (float): Distance in angstroms defining a hotspot contact.
        model_checkpoint (Literal["esmfold2", "esmfold2-fast"]): ESMFold2 variant.
        plm_passes (int): Mask draws for the pseudo-perplexity term.
        temperature (float): Fallback softmax temperature; optimizer schedules take precedence.
        device (str): Device used for ESMFold2 inference.
    """

    target_sequence: str = ConfigField(
        title="Target Sequence",
        description="Fixed target chain in canonical one-letter amino acids.",
    )
    target_hotspot_ids: list[str] | None = ConfigField(
        default=None,
        title="Target Hotspots",
        description="Target residues to contact, residue letter plus 1-indexed position (L15).",
    )
    term_weights: dict[str, float] = ConfigField(
        default_factory=lambda: {"inter_contact": 1.0, "intra_contact": 1.0, "globularity": 1.0},
        min_length=1,
        title="Term Weights",
        description="Weight per tool term: inter_contact, epitope, intra_contact, globularity, plm_nll.",
    )
    epitope_contact_distance: float = ConfigField(
        default=12.0,
        gt=0,
        title="Epitope Contact Distance",
        description="Distance in angstroms defining a hotspot-binder contact.",
    )
    model_checkpoint: Literal["esmfold2", "esmfold2-fast"] = ConfigField(
        default="esmfold2",
        title="Model Checkpoint",
        description="ESMFold2 variant to fold with.",
    )
    plm_passes: int = ConfigField(
        default=1,
        ge=1,
        title="PLM Passes",
        description="Mask draws for the pseudo-perplexity term.",
    )
    temperature: float = ConfigField(
        default=1.0,
        gt=0,
        title="Gradient Temperature",
        description="Fallback softmax temperature; optimizer schedules take precedence.",
    )
    device: str = ConfigField(
        default="cuda",
        title="Device",
        description="Device used for ESMFold2 inference.",
    )

    @model_validator(mode="after")
    def validate_terms(self) -> "ESMFold2InversionBinderConfig":
        """Reject unknown terms and an epitope term without hotspots."""
        unknown = sorted(set(self.term_weights) - set(ESMFold2BinderGradientConfig.TERMS))
        if unknown:
            raise ValueError(
                f"unknown ESMFold2 binder terms {unknown}; choose from {list(ESMFold2BinderGradientConfig.TERMS)}"
            )
        if "epitope" in self.term_weights and not self.target_hotspot_ids:
            raise ValueError("the epitope term requires target_hotspot_ids")
        return self


def _run_and_compose(
    matrices: list[tuple[list[list[float]], str]],
    config: ESMFold2InversionBinderConfig,
    *,
    temperature: float,
    soft: float,
    hard: float,
    compute_gradient: bool,
) -> list[GradientConstraintOutput]:
    """Run the binder tool on ``(logits, alphabet)`` pairs and compose the weighted terms."""
    names = list(config.term_weights)
    output = run_esmfold2_inversion_binder_gradient(
        ESMFold2BinderGradientInput(
            inputs=[
                ESMFold2BinderCandidate(
                    logits=ProteinSequenceLogits(logits),
                    target_sequence=config.target_sequence,
                    target_hotspot_ids=config.target_hotspot_ids,
                    alphabet=alphabet,
                )
                for logits, alphabet in matrices
            ],
            temperature=temperature,
        ),
        ESMFold2BinderGradientConfig(
            gradient_terms=names,
            epitope_contact_distance=config.epitope_contact_distance,
            model_checkpoint=config.model_checkpoint,
            plm_passes=config.plm_passes,
            compute_gradient=compute_gradient,
            soft=soft,
            hard=hard,
            device=config.device,
        ),
    )
    results = []
    for (logits, _), result in zip(matrices, output.results, strict=True):
        by_name = {answer.term.id: answer for answer in result.terms}
        terms = [by_name[name] for name in names]
        metrics: dict[str, Any] = {name: answer.term_value for name, answer in zip(names, terms, strict=True)}
        if compute_gradient:
            objective = compose_terms(terms, weights=[config.term_weights[name] for name in names])
            loss, gradient = objective.objective_loss, np.asarray(objective.gradient, dtype=np.float64)
        else:
            loss = sum(config.term_weights[name] * metrics[name] for name in names)
            gradient = np.zeros((len(logits), len(logits[0])))
        results.append(
            GradientConstraintOutput(gradient=(gradient,), loss=float(loss), metrics={"loss": loss, **metrics})
        )
    return results


def esmfold2_inversion_binder_gradient_backward(
    input_sequences: list[tuple[Sequence, ...]],
    *,
    config: ESMFold2InversionBinderConfig,
    temperature: float | None = None,
    soft: float = 1.0,
    hard: float = 0.0,
    **kwargs: Any,  # noqa: ARG001
) -> list[GradientConstraintOutput]:
    """Gradient of the composed ESMFold2 binder objective w.r.t. relaxed binder logits.

    Args:
        input_sequences (list[tuple[Sequence, ...]]): One binder-segment tuple per proposal,
            each carrying ``(L, 20)`` logits.
        config (ESMFold2InversionBinderConfig): Validated constraint configuration.
        temperature (float | None): Optimizer-scheduled temperature; defaults to the config's.
        soft (float): Optimizer-scheduled soft-sequence mixing coefficient.
        hard (float): Optimizer-scheduled straight-through coefficient.
        kwargs (Any): Ignored; absorbs extra backward keyword arguments.

    Returns:
        list[GradientConstraintOutput]: One per proposal; ``loss`` is the weighted term sum and
            ``gradient`` a one-tuple of the binder's ``(L, 20)`` gradient.
    """
    matrices = []
    for (seq,) in input_sequences:
        assert seq.logits is not None  # noqa: S101 -- the requires_logits input slot guarantees it
        matrices.append((np.asarray(seq.logits, dtype=float).tolist(), "".join(seq.ordered_vocab())))
    if not matrices:
        return []
    return _run_and_compose(
        matrices,
        config,
        temperature=config.temperature if temperature is None else temperature,
        soft=soft,
        hard=hard,
        compute_gradient=True,
    )


@constraint(
    key="esmfold2-inversion-binder",
    label="ESMFold2 Inversion Binder",
    config=ESMFold2InversionBinderConfig,
    description="Hallucinate a binder against a fixed target from composed ESMFold2 inversion terms.",
    uses_gpu=True,
    tools_called=["esmfold2-inversion-binder-gradient"],
    category="protein_structure",
    supported_sequence_types=["protein"],
    input_labels=[InputSlot(label="Binder", requires_logits=True)],
    backward=esmfold2_inversion_binder_gradient_backward,
    backward_config=ESMFold2InversionBinderConfig,
)
def esmfold2_inversion_binder_constraint(
    input_sequences: list[tuple[Sequence, ...]],
    config: ESMFold2InversionBinderConfig,
) -> list[ConstraintOutput]:
    """Score discrete binders with the same weighted ESMFold2 term composition as backward.

    Args:
        input_sequences (list[tuple[Sequence, ...]]): One binder-segment tuple per proposal.
        config (ESMFold2InversionBinderConfig): Validated constraint configuration.

    Returns:
        list[ConstraintOutput]: One per proposal; ``score`` is the weighted term sum (lower is
            better) and ``metadata`` carries each raw term value.
    """
    if not input_sequences:
        return []
    matrices = [(one_hot_protein_matrix(seq.sequence), PROTEIN_AMINO_ACIDS) for (seq,) in input_sequences]
    outputs = _run_and_compose(
        matrices, config, temperature=config.temperature, soft=1.0, hard=1.0, compute_gradient=False
    )
    return [ConstraintOutput(score=out.loss, metadata=out.metrics) for out in outputs]
