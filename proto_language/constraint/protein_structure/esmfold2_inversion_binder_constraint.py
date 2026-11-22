"""ESMFold2 inversion constraints: binder and single-chain hallucination, and a distogram iPTM score.

This module hosts three constraints. ``esmfold2-inversion-binder`` designs a chain against a
fixed target and ``esmfold2-inversion`` designs a single chain alone; both are dual-mode and
score discrete sequences with the same weighted term sum their backward differentiates.
``esmfold2-distogram-iptm`` scores discrete binders by the distogram interface-confidence proxy.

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

from collections.abc import Callable
from typing import Any, ClassVar, TypeVar

import numpy as np
from proto_tools import (
    ESMFold2BinderCandidate,
    ESMFold2BinderGradientConfig,
    ESMFold2BinderGradientInput,
    ESMFold2Chain,
    ESMFold2Checkpoint,
    ESMFold2ComplexCandidate,
    ESMFold2InversionGradientConfig,
    ESMFold2InversionGradientInput,
    run_esmfold2_inversion_binder_gradient,
    run_esmfold2_inversion_gradient,
)
from proto_tools.utils import PROTEIN_AMINO_ACIDS, GradientResult, ProteinSequenceLogits, compose_terms
from pydantic import model_validator

from proto_language.constraint.constraint_registry import InputSlot, constraint
from proto_language.core import ConstraintOutput, Sequence
from proto_language.core.constraint import GradientConstraintOutput
from proto_language.utils import one_hot_protein_matrix
from proto_language.utils.base import BaseConfig, ConfigField

_TOOL_FIELDS = ESMFold2BinderGradientConfig.model_fields

#: ``(logits, alphabet)`` per candidate.
_Matrices = list[tuple[list[list[float]], str]]


def _default_weights(
    tool_config: type[ESMFold2BinderGradientConfig | ESMFold2InversionGradientConfig],
) -> dict[str, float]:
    """Weight 1 for each of the tool's default terms."""
    terms = tool_config.model_fields["gradient_terms"].get_default(call_default_factory=True)
    return {term.id: 1.0 for term in terms}


class _ESMFold2ModelConfig(BaseConfig):
    """ESMFold2 model settings shared by every constraint in this module.

    Attributes:
        model_checkpoint (ESMFold2Checkpoint): ESMFold2 variant to fold with. Prefer an
            ``experimental`` checkpoint for contact and interface terms: its distogram reaches
            52 angstroms rather than 22, so a contact cutoff still masks most of the range.
        device (str): Device used for ESMFold2 inference.
    """

    model_checkpoint: ESMFold2Checkpoint = ConfigField(
        default="esmfold2",
        title="Model Checkpoint",
        description="ESMFold2 variant; prefer an 'experimental' checkpoint for contact and interface terms.",
    )
    device: str = ConfigField(
        default="cuda",
        title="Device",
        description="Device used for ESMFold2 inference.",
    )


class _ESMFold2InversionBaseConfig(_ESMFold2ModelConfig):
    """Settings shared by the ESMFold2 inversion constraints.

    Attributes:
        term_weights (dict[str, float]): Weight per tool term to compose.
        plm_passes (int): Mask draws for the pseudo-perplexity term.
        temperature (float): Fallback softmax temperature; optimizer schedules take precedence.
        lm_dropout (float): Inference-time dropout over the language-model pair representation.
            Raising it diversifies trajectories across repeated runs; experimental checkpoints
            only, 0 disables it.
    """

    TOOL_TERMS: ClassVar[tuple[str, ...]] = ()

    term_weights: dict[str, float] = ConfigField(
        min_length=1,
        title="Term Weights",
        description="Weight per tool term to compose.",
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
    lm_dropout: float = ConfigField(
        default=0.0,
        ge=0.0,
        lt=1.0,
        title="Pair Representation Dropout",
        description="Pair-representation dropout to diversify runs; experimental checkpoints only, 0 disables.",
    )

    @model_validator(mode="after")
    def validate_term_names(self) -> "_ESMFold2InversionBaseConfig":
        """Reject terms outside the tool's catalog."""
        unknown = sorted(set(self.term_weights) - set(self.TOOL_TERMS))
        if unknown:
            raise ValueError(f"unknown ESMFold2 terms {unknown}; choose from {list(self.TOOL_TERMS)}")
        return self


class ESMFold2InversionBinderConfig(_ESMFold2InversionBaseConfig):
    """Configuration for the ESMFold2 inversion binder constraint.

    Attributes:
        target_sequence (str): Fixed target chain in canonical one-letter amino acids.
        target_hotspot_ids (list[str] | None): Target residues to contact, such as ``"L15"``.
            Required when ``term_weights`` includes ``"epitope"``.
        term_weights (dict[str, float]): Weight per tool term to compose; keys must be in the
            tool's catalog (``inter_contact``, ``epitope``, ``intra_contact``, ``globularity``,
            ``plm_nll``). Defaults to the tool's default terms at weight 1.
        epitope_contact_distance (float): Distance in angstroms defining a hotspot contact.
        model_checkpoint (ESMFold2Checkpoint): ESMFold2 variant to fold with; prefer an
            experimental head for contact and interface terms.
        plm_passes (int): Mask draws for the pseudo-perplexity term.
        temperature (float): Fallback softmax temperature; optimizer schedules take precedence.
        lm_dropout (float): Inference-time pair-representation dropout; experimental only.
    """

    TOOL_TERMS: ClassVar[tuple[str, ...]] = tuple(ESMFold2BinderGradientConfig.TERMS)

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
        default_factory=lambda: _default_weights(ESMFold2BinderGradientConfig),
        min_length=1,
        title="Term Weights",
        description="Weight per tool term: inter_contact, epitope, intra_contact, globularity, plm_nll.",
    )
    epitope_contact_distance: float = ConfigField(
        default=_TOOL_FIELDS["epitope_contact_distance"].default,
        gt=0,
        title="Epitope Contact Distance",
        description="Distance in angstroms defining a hotspot-binder contact.",
    )

    @model_validator(mode="after")
    def validate_epitope(self) -> "ESMFold2InversionBinderConfig":
        """Reject an epitope term without hotspots."""
        if "epitope" in self.term_weights and not self.target_hotspot_ids:
            raise ValueError("the epitope term requires target_hotspot_ids")
        return self


class ESMFold2InversionConfig(_ESMFold2InversionBaseConfig):
    """Configuration for the single-chain ESMFold2 inversion constraint.

    Attributes:
        term_weights (dict[str, float]): Weight per tool term to compose; keys must be in the
            tool's catalog (``intra_contact``, ``globularity``, ``plm_nll``). Defaults to the
            tool's default terms at weight 1.
        model_checkpoint (ESMFold2Checkpoint): ESMFold2 variant to fold with; prefer an
            experimental head for contact and interface terms.
        plm_passes (int): Mask draws for the pseudo-perplexity term.
        temperature (float): Fallback softmax temperature; optimizer schedules take precedence.
        lm_dropout (float): Inference-time pair-representation dropout; experimental only.
    """

    TOOL_TERMS: ClassVar[tuple[str, ...]] = tuple(ESMFold2InversionGradientConfig.TERMS)

    term_weights: dict[str, float] = ConfigField(
        default_factory=lambda: _default_weights(ESMFold2InversionGradientConfig),
        min_length=1,
        title="Term Weights",
        description="Weight per tool term: intra_contact, globularity, plm_nll.",
    )


_ConfigT = TypeVar("_ConfigT", bound=_ESMFold2InversionBaseConfig)
#: Runs one inversion tool: ``(matrices, config, temperature, shared tool settings) -> results``.
_Runner = Callable[[_Matrices, _ConfigT, float, dict[str, Any]], list[GradientResult]]


def _run_binder(
    matrices: _Matrices, config: ESMFold2InversionBinderConfig, temperature: float, settings: dict[str, Any]
) -> list[GradientResult]:
    """Run the binder tool, each binder folded against ``config.target_sequence``."""
    candidates = [
        ESMFold2BinderCandidate(
            logits=ProteinSequenceLogits(logits),
            target_sequence=config.target_sequence,
            target_hotspot_ids=config.target_hotspot_ids,
            alphabet=alphabet,
        )
        for logits, alphabet in matrices
    ]
    output = run_esmfold2_inversion_binder_gradient(
        ESMFold2BinderGradientInput(inputs=candidates, temperature=temperature),
        ESMFold2BinderGradientConfig(**settings, epitope_contact_distance=config.epitope_contact_distance),
    )
    return list(output.results)


def _run_chain(
    matrices: _Matrices, config: ESMFold2InversionConfig, temperature: float, settings: dict[str, Any]
) -> list[GradientResult]:
    """Run the single-chain tool, each candidate one chain ``A``; ``config`` adds no settings."""
    del config
    candidates = [
        ESMFold2ComplexCandidate(
            chains=[ESMFold2Chain(chain_id="A", logits=ProteinSequenceLogits(logits), alphabet=alphabet)]
        )
        for logits, alphabet in matrices
    ]
    output = run_esmfold2_inversion_gradient(
        ESMFold2InversionGradientInput(inputs=candidates, temperature=temperature),
        ESMFold2InversionGradientConfig(**settings),
    )
    return list(output.results)


def _run_and_compose(
    matrices: _Matrices,
    config: _ConfigT,
    run: _Runner[_ConfigT],
    *,
    temperature: float,
    soft: float,
    hard: float,
    compute_gradient: bool,
) -> list[tuple[float, dict[str, Any], np.ndarray | None]]:
    """Run ``run`` on ``(logits, alphabet)`` pairs; return ``(loss, term values, gradient)`` each."""
    names = list(config.term_weights)
    settings = {
        "gradient_terms": names,
        "model_checkpoint": config.model_checkpoint,
        "lm_dropout": config.lm_dropout,
        "plm_passes": config.plm_passes,
        "compute_gradient": compute_gradient,
        "soft": soft,
        "hard": hard,
        "device": config.device,
    }
    composed: list[tuple[float, dict[str, Any], np.ndarray | None]] = []
    for result in run(matrices, config, temperature, settings):
        by_name = {answer.term.id: answer for answer in result.terms}
        terms = [by_name[name] for name in names]
        metrics: dict[str, Any] = {name: answer.term_value for name, answer in zip(names, terms, strict=True)}
        proxy = (result.metrics or {}).get("distogram_iptm_proxy")
        if proxy is not None:  # the interface confidence of the same fold, for ranking and logs
            metrics["distogram_iptm_proxy"] = float(proxy)
        if compute_gradient:
            objective = compose_terms(terms, weights=[config.term_weights[name] for name in names])
            composed.append((objective.objective_loss, metrics, np.asarray(objective.gradient, dtype=np.float64)))
        else:
            composed.append((float(sum(config.term_weights[name] * metrics[name] for name in names)), metrics, None))
    return composed


def _forward(
    input_sequences: list[tuple[Sequence, ...]], config: _ConfigT, run: _Runner[_ConfigT]
) -> list[ConstraintOutput]:
    """Shared forward: weighted term sum on the one-hot discrete sequence."""
    if not input_sequences:
        return []
    matrices = [(one_hot_protein_matrix(seq.sequence), PROTEIN_AMINO_ACIDS) for (seq,) in input_sequences]
    outputs = _run_and_compose(
        matrices, config, run, temperature=config.temperature, soft=1.0, hard=1.0, compute_gradient=False
    )
    return [ConstraintOutput(score=loss, metadata=metrics) for loss, metrics, _ in outputs]


def _backward(
    input_sequences: list[tuple[Sequence, ...]],
    config: _ConfigT,
    run: _Runner[_ConfigT],
    temperature: float | None,
    soft: float,
    hard: float,
) -> list[GradientConstraintOutput]:
    """Shared backward: weighted term loss and gradient per single-segment proposal."""
    matrices = []
    for (seq,) in input_sequences:
        assert seq.logits is not None  # noqa: S101 -- the requires_logits input slot guarantees it
        matrices.append((np.asarray(seq.logits, dtype=float).tolist(), "".join(seq.ordered_vocab())))
    if not matrices:
        return []
    outputs = _run_and_compose(
        matrices,
        config,
        run,
        temperature=config.temperature if temperature is None else temperature,
        soft=soft,
        hard=hard,
        compute_gradient=True,
    )
    results = []
    for loss, metrics, gradient in outputs:
        assert gradient is not None  # noqa: S101 -- compute_gradient=True guarantees it
        results.append(GradientConstraintOutput(gradient=(gradient,), loss=loss, metrics=metrics))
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
    return _backward(input_sequences, config, _run_binder, temperature, soft, hard)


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
            better) and ``metadata`` carries each raw term value and, when the complex was
            folded, ``distogram_iptm_proxy``.
    """
    return _forward(input_sequences, config, _run_binder)


def esmfold2_inversion_gradient_backward(
    input_sequences: list[tuple[Sequence, ...]],
    *,
    config: ESMFold2InversionConfig,
    temperature: float | None = None,
    soft: float = 1.0,
    hard: float = 0.0,
    **kwargs: Any,  # noqa: ARG001
) -> list[GradientConstraintOutput]:
    """Gradient of the composed single-chain ESMFold2 objective w.r.t. relaxed logits.

    Args:
        input_sequences (list[tuple[Sequence, ...]]): One protein-segment tuple per proposal,
            each carrying ``(L, 20)`` logits.
        config (ESMFold2InversionConfig): Validated constraint configuration.
        temperature (float | None): Optimizer-scheduled temperature; defaults to the config's.
        soft (float): Optimizer-scheduled soft-sequence mixing coefficient.
        hard (float): Optimizer-scheduled straight-through coefficient.
        kwargs (Any): Ignored; absorbs extra backward keyword arguments.

    Returns:
        list[GradientConstraintOutput]: One per proposal; ``loss`` is the weighted term sum and
            ``gradient`` a one-tuple of the ``(L, 20)`` gradient.
    """
    return _backward(input_sequences, config, _run_chain, temperature, soft, hard)


@constraint(
    key="esmfold2-inversion",
    label="ESMFold2 Inversion",
    config=ESMFold2InversionConfig,
    description="Hallucinate a single protein chain from composed ESMFold2 inversion terms.",
    uses_gpu=True,
    tools_called=["esmfold2-inversion-gradient"],
    category="protein_structure",
    supported_sequence_types=["protein"],
    input_labels=[InputSlot(label="Protein", requires_logits=True)],
    backward=esmfold2_inversion_gradient_backward,
    backward_config=ESMFold2InversionConfig,
)
def esmfold2_inversion_constraint(
    input_sequences: list[tuple[Sequence, ...]],
    config: ESMFold2InversionConfig,
) -> list[ConstraintOutput]:
    """Score discrete single chains with the same weighted ESMFold2 term composition as backward.

    Args:
        input_sequences (list[tuple[Sequence, ...]]): One protein-segment tuple per proposal.
        config (ESMFold2InversionConfig): Validated constraint configuration.

    Returns:
        list[ConstraintOutput]: One per proposal; ``score`` is the weighted term sum (lower is
            better) and ``metadata`` carries each raw term value.

    Examples:
        >>> config = ESMFold2InversionConfig(term_weights={"intra_contact": 1.0, "globularity": 0.5})
        >>> out = esmfold2_inversion_constraint([(Sequence("MKTAYIAKQRQISFVKSHFSRQLE", "protein"),)], config)
        >>> out[0].score  # intra_contact + 0.5 * globularity, each raw value also in metadata
    """
    return _forward(input_sequences, config, _run_chain)


class ESMFold2DistogramIptmConfig(_ESMFold2ModelConfig):
    """Configuration for the ESMFold2 distogram iPTM proxy constraint.

    Attributes:
        target_sequence (str): Fixed target chain in canonical one-letter amino acids.
        model_checkpoint (ESMFold2Checkpoint): ESMFold2 variant to fold with; prefer an
            experimental head for contact and interface terms.
    """

    target_sequence: str = ConfigField(
        title="Target Sequence",
        description="Fixed target chain in canonical one-letter amino acids.",
    )


@constraint(
    key="esmfold2-distogram-iptm",
    label="ESMFold2 Distogram iPTM Proxy",
    config=ESMFold2DistogramIptmConfig,
    description="Interface confidence of a binder-target complex read off the ESMFold2 distogram (1 - proxy).",
    uses_gpu=True,
    tools_called=["esmfold2-inversion-binder-gradient"],
    category="protein_structure",
    supported_sequence_types=["protein"],
    input_labels=[InputSlot(label="Binder")],
)
def esmfold2_distogram_iptm_constraint(
    input_sequences: list[tuple[Sequence, ...]],
    config: ESMFold2DistogramIptmConfig,
) -> list[ConstraintOutput]:
    """Score discrete binders by the distogram interface-confidence proxy of their complex.

    The proxy averages, over the ``binder_length`` sharpest binder-target pairs, how confidently
    the distogram places the pair within 22 A, mapped to ``[0, 1]``. It needs only the
    distogram, so it is cheaper than a full structure prediction and can rank designs alongside
    a predicted iPTM.

    Args:
        input_sequences (list[tuple[Sequence, ...]]): One binder-segment tuple per proposal.
        config (ESMFold2DistogramIptmConfig): Validated constraint configuration.

    Returns:
        list[ConstraintOutput]: One per proposal; ``score`` is ``1 - proxy`` (lower is better)
            and ``metadata`` carries ``distogram_iptm_proxy``.

    Examples:
        >>> from proto_language.core import Sequence
        >>> config = ESMFold2DistogramIptmConfig(target_sequence="MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ")
        >>> out = esmfold2_distogram_iptm_constraint([(Sequence("MKTAYIAKQRQISFVKSHFSRQLE", "protein"),)], config)
        >>> 0.0 <= out[0].score <= 1.0  # True
    """
    if not input_sequences:
        return []
    output = run_esmfold2_inversion_binder_gradient(
        ESMFold2BinderGradientInput(
            inputs=[
                ESMFold2BinderCandidate(
                    logits=ProteinSequenceLogits(one_hot_protein_matrix(seq.sequence)),
                    target_sequence=config.target_sequence,
                    alphabet=PROTEIN_AMINO_ACIDS,
                )
                for (seq,) in input_sequences
            ],
            temperature=1.0,
        ),
        ESMFold2BinderGradientConfig(
            gradient_terms=["inter_contact"],  # any structure term folds the complex; its value is not used
            model_checkpoint=config.model_checkpoint,
            compute_gradient=False,
            soft=1.0,
            hard=1.0,
            device=config.device,
        ),
    )
    results = []
    for result in output.results:
        proxy = float((result.metrics or {})["distogram_iptm_proxy"])
        results.append(ConstraintOutput(score=1.0 - proxy, metadata={"distogram_iptm_proxy": proxy}))
    return results


for _raw_fn in (esmfold2_inversion_binder_constraint, esmfold2_inversion_constraint):
    _raw_fn._constraint_allow_raw_scores = True  # type: ignore[attr-defined]
