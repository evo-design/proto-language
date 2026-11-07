"""Score 3' UTR mRNA stability with the PARADE predictor.

Wraps the ``parade-stability`` tool to drive a 3' UTR segment toward high (or low)
predicted mRNA stability (the RNA/gDNA log-ratio). The raw log-ratio is mapped to a
``[0, 1]`` energy through a sigmoid centred on ``sigmoid_center``; ``direction="max"``
rewards high stability and ``direction="min"`` rewards low stability. The gradient
(backward) mode optimizes the same sigmoid objective through ``parade-stability-gradient``.
PARADE trained
this model on 186-nt 3' UTRs, so score near that length.

Examples:
    >>> from proto_language.core import Constraint, Segment
    >>> seg = Segment(length=186, sequence_type="dna")
    >>> c = Constraint(
    ...     inputs=[seg],
    ...     function=parade_utr_stability_constraint,
    ...     function_config={"direction": "max"},
    ... )
    >>> scores = c.evaluate()  # list[float], one per proposal; lower = more stable
"""

import logging
import math
from typing import Any, Literal

import numpy as np
from proto_tools import (
    ParadeStabilityConfig,
    ParadeStabilityGradientConfig,
    ParadeStabilityGradientInput,
    ParadeStabilityInput,
    run_parade_stability,
    run_parade_stability_gradient,
)
from proto_tools.utils import SigmoidGoal, compose_terms

from proto_language.constraint.constraint_registry import InputSlot, constraint
from proto_language.core import ConstraintOutput, Sequence
from proto_language.core.constraint import GradientConstraintOutput
from proto_language.utils import MAX_ENERGY, MIN_ENERGY, sigmoid_score
from proto_language.utils.base import BaseConfig, ConfigField

logger = logging.getLogger(__name__)

_MIN_FLOAT32_NORMAL = 1.1754943508222875e-38


class ParadeUTRStabilityConfig(BaseConfig):
    """Configuration for the PARADE 3' UTR mRNA-stability constraint.

    Attributes:
        direction (Literal['max', 'min']): ``"max"`` rewards high predicted stability,
            ``"min"`` rewards low stability.
        sigmoid_center (float): Raw log-ratio mapped to energy 0.5.
        sigmoid_scale (float): Positive width of the sigmoid transform in log-ratio units.
        temperature (float): Softmax temperature for the gradient (backward) mode, which
            relaxes logits before PARADE for direct backward calls. GradientOptimizer's
            scheduled temperature takes precedence. Ignored by the forward mode.
        device (str): Device used for PARADE inference.
        batch_size (int): Number of sequences per PARADE GPU batch.
    """

    direction: Literal["max", "min"] = ConfigField(
        default="max",
        title="Direction",
        description="Whether to maximize ('max') or minimize ('min') predicted mRNA stability.",
    )
    sigmoid_center: float = ConfigField(
        default=0.0,
        allow_inf_nan=False,
        title="Sigmoid Center",
        description="Raw PARADE log-ratio mapped to energy 0.5.",
    )
    sigmoid_scale: float = ConfigField(
        default=1.0,
        ge=_MIN_FLOAT32_NORMAL,
        allow_inf_nan=False,
        title="Sigmoid Scale",
        description="Positive float32-safe width of the sigmoid transform; larger is gentler.",
    )
    temperature: float = ConfigField(
        default=1.0,
        ge=_MIN_FLOAT32_NORMAL,
        allow_inf_nan=False,
        title="Gradient Temperature",
        description="Fallback softmax temperature for direct gradient calls; optimizer schedules take precedence.",
    )
    device: str = ConfigField(
        default="cuda",
        title="Device",
        description="Device used for PARADE inference.",
    )
    batch_size: int = ConfigField(
        default=1,
        ge=1,
        title="Batch Size",
        description="Number of sequences scored per PARADE GPU batch.",
    )


def parade_utr_stability_gradient_backward(
    input_sequences: list[tuple[Sequence, ...]],
    *,
    config: ParadeUTRStabilityConfig,
    temperature: float | None = None,
    soft: float = 1.0,
    hard: float = 0.0,
    **kwargs: Any,  # noqa: ARG001
) -> list[GradientConstraintOutput]:
    """Gradient of the PARADE stability objective w.r.t. relaxed 3' UTR logits.

    Args:
        input_sequences (list[tuple[Sequence, ...]]): One single-segment tuple per proposal;
            each segment carries ``L x 4`` optimizer logits in A,C,G,T/U order.
        config (ParadeUTRStabilityConfig): Validated constraint configuration.
        temperature (float | None): Optimizer-scheduled relaxation temperature. When
            omitted for a direct call, uses ``config.temperature``.
        soft (float): Optimizer-scheduled soft-sequence mixing coefficient.
        hard (float): Optimizer-scheduled straight-through hard-forward coefficient.
        kwargs (Any): Ignored; absorbs extra keyword arguments from the backward
            calling convention.

    Returns:
        list[GradientConstraintOutput]: One result per proposal. ``gradient`` is a one-tuple
            of the segment's ``(L, 4)`` gradient; ``loss`` equals the forward score (lower is
            better in the requested direction).
    """
    if not input_sequences:
        return []

    effective_temperature = config.temperature if temperature is None else temperature
    grouped_logits: dict[int, list[tuple[int, list[list[float]]]]] = {}
    for proposal_idx, (seq,) in enumerate(input_sequences):
        assert seq.logits is not None  # noqa: S101 -- the requires_logits input slot guarantees it
        logits_array = np.asarray(seq.logits, dtype=float)
        expected_vocab = ["A", "C", "G", "T" if seq.sequence_type == "dna" else "U"]
        if seq.ordered_vocab() != expected_vocab or logits_array.shape != (len(seq.sequence), 4):
            raise ValueError(
                "PARADE requires canonical DNA/RNA logits with shape (L, 4) in A,C,G,T/U order; "
                f"got shape {logits_array.shape} with vocabulary {seq.ordered_vocab()}."
            )
        grouped_logits.setdefault(logits_array.shape[0], []).append((proposal_idx, logits_array.tolist()))

    goal = SigmoidGoal(
        direction="maximize" if config.direction == "max" else "minimize",
        center=config.sigmoid_center,
        scale=config.sigmoid_scale,
    )
    results: list[GradientConstraintOutput | None] = [None] * len(input_sequences)
    for same_length_logits in grouped_logits.values():
        for start in range(0, len(same_length_logits), config.batch_size):
            batch = same_length_logits[start : start + config.batch_size]
            output = run_parade_stability_gradient(
                ParadeStabilityGradientInput(
                    inputs=[proposal_logits for _, proposal_logits in batch], temperature=effective_temperature
                ),
                ParadeStabilityGradientConfig(compute_gradient=True, device=config.device, soft=soft, hard=hard),
            )
            if len(output.results) != len(batch):
                raise ValueError(
                    f"PARADE stability gradient returned {len(output.results)} results for {len(batch)} inputs."
                )
            for (proposal_idx, proposal_logits), result in zip(batch, output.results, strict=True):
                (term,) = result.terms
                log_ratio = term.term_value
                if not math.isfinite(log_ratio) or not np.isfinite(np.asarray(term.gradient, dtype=float)).all():
                    raise ValueError(f"PARADE returned a non-finite stability gradient for proposal {proposal_idx}.")
                objective = compose_terms([term], goals=[goal])
                gradient_array = np.asarray(objective.gradient, dtype=np.float64)
                if gradient_array.shape != (len(proposal_logits), 4):
                    raise ValueError(
                        f"PARADE returned a stability gradient with shape {gradient_array.shape} "
                        f"for proposal {proposal_idx}; expected {(len(proposal_logits), 4)}."
                    )
                results[proposal_idx] = GradientConstraintOutput(
                    gradient=(gradient_array,),
                    loss=objective.objective_loss,
                    metrics={"direction": config.direction, "log_ratio": log_ratio, "loss": objective.objective_loss},
                )

    assert all(result is not None for result in results)  # noqa: S101 -- every prepared proposal is assigned above
    return [result for result in results if result is not None]


@constraint(
    key="parade-utr-stability",
    label="PARADE 3' UTR stability",
    config=ParadeUTRStabilityConfig,
    description="Drive a 3' UTR toward high or low predicted mRNA stability using the PARADE model.",
    uses_gpu=True,
    tools_called=["parade-stability", "parade-stability-gradient"],
    category="rna_expression",
    supported_sequence_types=["dna", "rna"],
    input_labels=[InputSlot(label="Sequence", requires_logits=True)],
    backward=parade_utr_stability_gradient_backward,
    backward_config=ParadeUTRStabilityConfig,
)
def parade_utr_stability_constraint(
    input_sequences: list[tuple[Sequence, ...]],
    config: ParadeUTRStabilityConfig,
) -> list[ConstraintOutput]:
    """Score 3' UTR proposals by predicted mRNA stability.

    Args:
        input_sequences (list[tuple[Sequence, ...]]): One single-segment tuple per proposal.
        config (ParadeUTRStabilityConfig): Validated constraint configuration.

    Returns:
        list[ConstraintOutput]: One result per proposal. ``score`` is in ``[0.0, 1.0]``
            (lower is better in the requested direction); ``metadata`` carries the raw
            ``log_ratio``.
    """
    if not input_sequences:
        return []

    sequences = [seq.sequence for (seq,) in input_sequences]
    output = run_parade_stability(
        ParadeStabilityInput(sequences=sequences),
        ParadeStabilityConfig(device=config.device, batch_size=config.batch_size),
    )

    results: list[ConstraintOutput] = []
    for result in output.results:
        log_ratio = result.log_ratio
        if not math.isfinite(log_ratio):
            raise ValueError(f"PARADE returned non-finite stability log-ratio {log_ratio!r}.")
        # "max": high stability -> low energy; "min": the reverse.
        sigmoid = sigmoid_score(log_ratio, config.sigmoid_center, slope=1.0 / config.sigmoid_scale)
        score = (1.0 - sigmoid) if config.direction == "max" else sigmoid
        results.append(
            ConstraintOutput(
                score=min(MAX_ENERGY, max(MIN_ENERGY, score)),
                metadata={"direction": config.direction, "log_ratio": log_ratio},
            )
        )
    return results
