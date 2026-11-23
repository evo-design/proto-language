"""Score predicted chromatin accessibility or TF binding with Cherimoya models.

Wraps ``cherimoya-score`` (forward) and ``cherimoya-gradient`` (backward) to drive a DNA
segment, placed in fixed context to fill Cherimoya's 2,114 bp input, toward high or low
predicted read counts for one or more ENCODE experiments. Each model's ln(reads + 1) is
mapped to ``[0, 1]`` by a sigmoid centred on ``sigmoid_center`` and the per-model energies
are averaged; ``direction="max"`` rewards high signal and ``direction="min"`` low signal.

Examples:
    >>> from proto_language.core import Constraint, Segment
    >>> seg = Segment(length=200, sequence_type="dna")
    >>> c = Constraint(
    ...     inputs=[seg],
    ...     function=cherimoya_activity_constraint,
    ...     function_config={"context_left": "A" * 957, "context_right": "A" * 957},
    ... )
    >>> scores = c.evaluate()  # list[float], one per proposal; lower = more K562 accessibility
"""

import logging
import math
from typing import Any, Literal

import numpy as np
from proto_tools import (
    CHERIMOYA_CONTEXT,
    DEFAULT_CHERIMOYA_MODEL,
    CherimoyaCollectionKey,
    CherimoyaFold,
    CherimoyaGradientConfig,
    CherimoyaGradientInput,
    CherimoyaLogCountsTerm,
    CherimoyaLogTargetCountsTerm,
    CherimoyaScoreConfig,
    CherimoyaScoreInput,
    run_cherimoya_gradient,
    run_cherimoya_score,
)
from proto_tools.tools.sequence_scoring.shared_data_models import SequenceWindow, validate_dna_sequence
from proto_tools.utils import SigmoidGoal, compose_terms
from pydantic import field_validator, model_validator

from proto_language.constraint.constraint_registry import InputSlot, constraint
from proto_language.core import ConstraintOutput, GradientConstraintOutput, Sequence
from proto_language.core.sequence import DNA_NUCLEOTIDES
from proto_language.utils import MAX_ENERGY, MIN_ENERGY
from proto_language.utils.base import BaseConfig, ConfigField

logger = logging.getLogger(__name__)


class CherimoyaActivityConfig(BaseConfig):
    """Configuration for the Cherimoya accessibility/binding activity constraint.

    Attributes:
        collection (CherimoyaCollectionKey): ``"catv1"`` (DNase/ATAC) or ``"batv1"`` (ChIP-seq).
        models (list[str]): ENCODE experiment accessions to score; energies are averaged.
        folds (list[CherimoyaFold]): Cross-validation folds averaged per model.
        quantity (Literal['log_counts', 'log_target_counts']): ``"log_counts"`` over the
            1,000 bp output window, or ``"log_target_counts"`` inside the target span.
        target_start (int | None): Target span start relative to the segment (``log_target_counts``).
        target_end (int | None): Target span end relative to the segment (``log_target_counts``).
        context_left (str): Fixed DNA before the segment.
        context_right (str): Fixed DNA after the segment; contexts plus segment total 2,114 bp.
        direction (Literal['max', 'min']): ``"max"`` rewards high signal, ``"min"`` low signal.
        sigmoid_center (float): ln(reads + 1) mapped to energy 0.5. The default 4.5 is the median
            fold-0 ``log_counts`` of the default model (ENCSR000EOT) over hg38 cCREs, i.e. over the
            full 1,000 bp output window; ``log_target_counts`` over a shorter span holds fewer
            reads, so lower the centre (e.g. to the starting sequence's value) for that quantity.
        sigmoid_scale (float): Positive width of the sigmoid in ln(reads + 1) units.
        reverse_complement_average (bool): Average forward and reverse-complement predictions.
        temperature (float): Fallback softmax temperature for direct backward calls.
        device (str): Device used for Cherimoya inference.
        batch_size (int): Sequences per Cherimoya forward or gradient call.
    """

    collection: CherimoyaCollectionKey = ConfigField(
        default="catv1",
        title="Collection",
        description="Model collection: 'catv1' (DNase/ATAC accessibility) or 'batv1' (ChIP-seq).",
    )
    models: list[str] = ConfigField(
        default=[DEFAULT_CHERIMOYA_MODEL],
        min_length=1,
        title="Models",
        description="ENCODE experiment accessions to score; per-model energies are averaged.",
    )
    folds: list[CherimoyaFold] = ConfigField(
        default=[0],
        min_length=1,
        title="Folds",
        description="Cross-validation folds averaged for each model.",
    )
    quantity: Literal["log_counts", "log_target_counts"] = ConfigField(
        default="log_counts",
        title="Quantity",
        description="ln(reads + 1) over the output window, or inside the target span.",
    )
    target_start: int | None = ConfigField(
        default=None,
        ge=0,
        title="Target Start",
        description="Target span start relative to the segment; None is its start.",
    )
    target_end: int | None = ConfigField(
        default=None,
        ge=1,
        title="Target End",
        description="Target span end relative to the segment; None is its end.",
    )
    context_left: str = ConfigField(
        default="",
        title="Left Context",
        description="Fixed DNA before the segment; contexts plus segment must total 2,114 bp.",
    )
    context_right: str = ConfigField(
        default="",
        title="Right Context",
        description="Fixed DNA after the segment; contexts plus segment must total 2,114 bp.",
    )
    direction: Literal["max", "min"] = ConfigField(
        default="max",
        title="Direction",
        description="Whether to maximize ('max') or minimize ('min') the predicted signal.",
    )
    sigmoid_center: float = ConfigField(
        default=4.5,
        allow_inf_nan=False,
        title="Sigmoid Center",
        description="ln(reads + 1) at energy 0.5; 4.5 is ENCSR000EOT's 1 kb median, too high for short spans",
    )
    sigmoid_scale: float = ConfigField(
        default=1.0,
        gt=0.0,
        allow_inf_nan=False,
        title="Sigmoid Scale",
        description="Positive width of the sigmoid in ln(reads + 1) units; larger is gentler.",
    )
    reverse_complement_average: bool = ConfigField(
        default=False,
        title="Reverse-Complement Average",
        description="Average forward and reverse-complement predictions (twice the compute).",
    )
    temperature: float = ConfigField(
        default=1.0,
        gt=0.0,
        allow_inf_nan=False,
        title="Gradient Temperature",
        description="Fallback softmax temperature for direct gradient calls; optimizer schedules take precedence.",
    )
    device: str = ConfigField(
        default="cuda",
        title="Device",
        description="Device used for Cherimoya inference.",
    )
    batch_size: int = ConfigField(
        default=64,
        ge=1,
        title="Batch Size",
        description="Sequences per Cherimoya forward or gradient call.",
    )

    @field_validator("context_left", "context_right")
    @classmethod
    def validate_context(cls, value: str) -> str:
        """Validate and uppercase fixed context DNA."""
        return validate_dna_sequence(value) if value else value

    @model_validator(mode="after")
    def validate_against_tool(self) -> "CherimoyaActivityConfig":
        """Validate models, folds, contexts and target span via the gradient tool config."""
        if len(set(self.models)) != len(self.models):
            raise ValueError("models must be unique")
        _gradient_config(self, soft=1.0, hard=0.0)
        return self


def _gradient_config(config: CherimoyaActivityConfig, *, soft: float, hard: float) -> CherimoyaGradientConfig:
    """Build the ``cherimoya-gradient`` config requesting one term per model."""
    term_class = CherimoyaLogCountsTerm if config.quantity == "log_counts" else CherimoyaLogTargetCountsTerm
    return CherimoyaGradientConfig(
        collection=config.collection,
        gradient_terms=[term_class(model=model, folds=list(config.folds)) for model in config.models],
        context_left=config.context_left,
        context_right=config.context_right,
        target_start=config.target_start,
        target_end=config.target_end,
        reverse_complement_average=config.reverse_complement_average,
        compute_gradient=True,
        device=config.device,
        soft=soft,
        hard=hard,
    )


def _goal(config: CherimoyaActivityConfig) -> SigmoidGoal:
    """Return the per-model sigmoid goal shared by forward and backward."""
    return SigmoidGoal(
        direction="maximize" if config.direction == "max" else "minimize",
        center=config.sigmoid_center,
        scale=config.sigmoid_scale,
    )


def _check_length(config: CherimoyaActivityConfig, length: int) -> None:
    """Raise unless contexts plus a segment of ``length`` bp fill Cherimoya's input."""
    total = len(config.context_left) + length + len(config.context_right)
    if total != CHERIMOYA_CONTEXT:
        raise ValueError(
            f"context_left ({len(config.context_left)}) + segment ({length}) + context_right "
            f"({len(config.context_right)}) is {total} bp; Cherimoya needs {CHERIMOYA_CONTEXT}."
        )


def cherimoya_activity_gradient_backward(
    input_sequences: list[tuple[Sequence, ...]],
    *,
    config: CherimoyaActivityConfig,
    temperature: float | None = None,
    soft: float = 1.0,
    hard: float = 0.0,
    **kwargs: Any,  # noqa: ARG001
) -> list[GradientConstraintOutput]:
    """Gradient of the Cherimoya activity energy w.r.t. relaxed segment logits.

    Per-model ln(reads + 1) terms from ``cherimoya-gradient`` are composed with the forward's
    sigmoid goal and equal ``1 / len(models)`` weights, so the loss equals the forward score.

    Args:
        input_sequences (list[tuple[Sequence, ...]]): One single-segment tuple per proposal;
            each segment carries ``L x 4`` DNA logits in ``A,C,G,T`` order.
        config (CherimoyaActivityConfig): Validated constraint configuration.
        temperature (float | None): Optimizer-scheduled relaxation temperature; when omitted,
            uses ``config.temperature``.
        soft (float): Optimizer-scheduled soft-sequence mixing coefficient.
        hard (float): Optimizer-scheduled straight-through hard-forward coefficient.
        kwargs (Any): Ignored; absorbs extra keyword arguments from the backward
            calling convention.

    Returns:
        list[GradientConstraintOutput]: One result per proposal with the segment's ``(L, 4)``
            gradient and the mean sigmoid energy in ``[0, 1]`` (lower is better).

    Raises:
        ValueError: If logits are malformed, the input length is wrong, or the tool returns
            a mismatched number of results.
    """
    if not input_sequences:
        return []

    effective_temperature = config.temperature if temperature is None else temperature
    logits_list: list[np.ndarray] = []
    for idx, (seq,) in enumerate(input_sequences):
        logits = np.asarray(seq.logits, dtype=np.float64)
        if seq.ordered_vocab() != list(DNA_NUCLEOTIDES) or logits.shape != (len(seq.sequence), 4):
            raise ValueError(
                f"Cherimoya requires DNA logits of shape (L, 4) in A,C,G,T order; got {logits.shape} "
                f"for proposal {idx}."
            )
        _check_length(config, len(seq.sequence))
        logits_list.append(logits)

    tool_config = _gradient_config(config, soft=soft, hard=hard)
    n_models = len(config.models)
    goal = _goal(config)
    results: list[GradientConstraintOutput] = []
    for start in range(0, len(logits_list), config.batch_size):
        batch = logits_list[start : start + config.batch_size]
        output = run_cherimoya_gradient(
            CherimoyaGradientInput(inputs=[item.tolist() for item in batch], temperature=effective_temperature),
            tool_config,
        )
        if len(output.results) != len(batch):
            raise ValueError(f"Cherimoya gradient returned {len(output.results)} results for {len(batch)} inputs.")
        for result in output.results:
            objective = compose_terms(list(result.terms), goals=[goal] * n_models, weights=[1.0 / n_models] * n_models)
            signals = {answer.term.model: answer.term_value for answer in result.terms}
            results.append(
                GradientConstraintOutput(
                    gradient=(np.asarray(objective.gradient, dtype=np.float64),),
                    loss=objective.objective_loss,
                    metrics={
                        "cherimoya_signal": signals,
                        "cherimoya_quantity": config.quantity,
                        "cherimoya_direction": config.direction,
                        "cherimoya_score": objective.objective_loss,
                    },
                )
            )
    return results


@constraint(
    key="cherimoya-activity",
    label="Cherimoya Activity",
    config=CherimoyaActivityConfig,
    description="Drive DNA toward high or low Cherimoya-predicted accessibility or TF binding.",
    uses_gpu=True,
    tools_called=["cherimoya-score", "cherimoya-gradient"],
    category="sequence_annotation",
    supported_sequence_types=["dna"],
    input_labels=[InputSlot(label="Sequence", requires_logits=True)],
    backward=cherimoya_activity_gradient_backward,
)
def cherimoya_activity_constraint(
    input_sequences: list[tuple[Sequence, ...]],
    config: CherimoyaActivityConfig,
) -> list[ConstraintOutput]:
    """Score DNA proposals by Cherimoya-predicted read counts.

    Args:
        input_sequences (list[tuple[Sequence, ...]]): One single-segment tuple per proposal.
        config (CherimoyaActivityConfig): Validated constraint configuration.

    Returns:
        list[ConstraintOutput]: One result per proposal. ``score`` is the mean per-model
            sigmoid energy in ``[0.0, 1.0]`` (lower is better in the requested direction);
            ``metadata`` carries each model's raw ln(reads + 1).

    Raises:
        ValueError: If the input length is wrong or the tool returns a mismatched number of
            results or a missing or non-finite signal.
    """
    if not input_sequences:
        return []

    windows: list[dict[str, Any]] = []
    for (seq,) in input_sequences:
        length = len(seq.sequence)
        _check_length(config, length)
        window: dict[str, Any] = {"sequence": config.context_left + seq.sequence + config.context_right}
        if config.quantity == "log_target_counts":
            offset = len(config.context_left)
            window["target_range"] = {
                "start": offset + (config.target_start or 0),
                "end": offset + (config.target_end or length),
            }
        windows.append(window)

    output = run_cherimoya_score(
        CherimoyaScoreInput(sequences=[SequenceWindow.model_validate(window) for window in windows]),
        CherimoyaScoreConfig(
            collection=config.collection,
            models=list(config.models),
            folds=list(config.folds),
            reverse_complement_average=config.reverse_complement_average,
            batch_size=config.batch_size,
            device=config.device,
        ),
    )

    if len(output.results) != len(windows):
        raise ValueError(f"Cherimoya returned {len(output.results)} results for {len(windows)} inputs.")
    goal = _goal(config)
    results: list[ConstraintOutput] = []
    for result in output.results:
        signals: dict[str, float] = {}
        for entry in result.scores:
            if config.quantity == "log_counts":
                value = float(entry["log_counts"])
            else:
                target_counts = entry.get("target_counts")
                if target_counts is None:
                    raise ValueError(f"Cherimoya returned no target_counts for model {entry.model}.")
                value = math.log1p(float(target_counts))
            if not math.isfinite(value):
                raise ValueError(f"Cherimoya returned non-finite {config.quantity} {value!r} for {entry.model}.")
            signals[entry.model] = value
        score = sum(goal.loss(value) for value in signals.values()) / len(signals)
        results.append(
            ConstraintOutput(
                score=min(MAX_ENERGY, max(MIN_ENERGY, score)),
                metadata={
                    "cherimoya_signal": signals,
                    "cherimoya_quantity": config.quantity,
                    "cherimoya_direction": config.direction,
                    "cherimoya_score": score,
                },
            )
        )
    return results
