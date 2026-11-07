"""ESM C protein perplexity constraint (dual-mode: discrete scoring + gradient).

Takes one protein ``Segment`` and scores it by ESM C masked pseudo-log-likelihood,
mirroring ``esm2-perplexity``: the default score is mean negative log-likelihood
(lower is more natural), perplexity ``exp(mean_nll)`` is reported in metadata,
and ``score_mode="ppl"`` makes forward and gradient modes use perplexity instead.
"""

from typing import Any, Literal

import numpy as np
from proto_tools.tools.masked_models.esmc.esmc_embeddings import ESMC_MODEL_CHECKPOINTS
from proto_tools.tools.masked_models.esmc.esmc_gradient import (
    ESMCGradientConfig,
    ESMCGradientInput,
    run_esmc_gradient,
)
from proto_tools.utils import compose_terms

from proto_language.constraint.constraint_registry import InputSlot, constraint
from proto_language.core import ConstraintOutput, Sequence
from proto_language.core.constraint import GradientConstraintOutput
from proto_language.utils import one_hot_protein_matrix
from proto_language.utils.base import BaseConfig, ConfigField


class ESMCPerplexityConfig(BaseConfig):
    """Configuration for ESM C perplexity scoring (forward + gradient).

    Attributes:
        model_checkpoint (ESMC_MODEL_CHECKPOINTS): ESM C checkpoint to use.
        temperature (float): Softmax temperature for ESM C. Required, no default.
        use_ste (bool): Hard one-hot forward pass with soft-probability gradients.
        device (str): Device for ESM C execution, for example ``"cuda"``.
        batch_size (int | None): Masked positions per ESM C forward pass. ``None``
            selects the proto-tools backend default.
        score_mode (Literal["nll", "ppl"]): ``"nll"`` returns raw mean NLL; ``"ppl"``
            returns perplexity and scales gradients by ``exp(NLL)``.
    """

    model_checkpoint: ESMC_MODEL_CHECKPOINTS = ConfigField(
        default="esmc_300m",
        title="Model Checkpoint",
        description="ESM C model checkpoint to use",
    )
    temperature: float = ConfigField(
        title="ESM C Temperature",
        gt=0.0,
        description="Softmax temperature for ESM C (fixed for this constraint).",
    )
    use_ste: bool = ConfigField(
        default=True,
        title="Straight-Through Estimator",
        description="Hard one-hot forward pass with soft-probability gradients.",
    )
    device: str = ConfigField(
        default="cuda",
        title="Device",
        description="Device for ESM C execution, e.g. 'cuda' or 'cuda:0'.",
    )
    batch_size: int | None = ConfigField(
        default=None,
        title="PLL Batch Size",
        description="AA positions per ESM C forward pass. Lower if OOM, higher for throughput.",
        gt=0,
    )
    score_mode: Literal["nll", "ppl"] = ConfigField(
        default="nll",
        title="Score Mode",
        description="Return raw mean NLL by default, or ESM C perplexity when set to 'ppl'.",
    )


def _run(logits: list[list[float]], config: ESMCPerplexityConfig, *, compute_gradient: bool) -> Any:
    """Run ESM C masked PLL on one relaxed ``(L, 20)`` state and return its result."""
    (result,) = run_esmc_gradient(
        ESMCGradientInput(inputs=[logits], temperature=config.temperature),
        ESMCGradientConfig(
            model_checkpoint=config.model_checkpoint,
            hard=1.0 if config.use_ste else 0.0,
            compute_gradient=compute_gradient,
            batch_size=config.batch_size,
            device=config.device,
        ),
    ).results
    return result


def _esmc_metadata(nll: float, metrics: dict[str, Any], config: ESMCPerplexityConfig) -> dict[str, Any]:
    """Return normalized ESM C metadata while preserving backend metrics."""
    return {
        **metrics,
        "esmc_log_likelihood": metrics.get("log_likelihood"),
        "esmc_avg_log_likelihood": metrics.get("avg_log_likelihood"),
        "esmc_nll": nll,
        "esmc_perplexity": float(np.exp(nll)),
        "esmc_score_mode": config.score_mode,
        "esmc_model_checkpoint": config.model_checkpoint,
    }


def esmc_perplexity_gradient_backward(
    input_sequences: list[tuple[Sequence, ...]],
    *,
    config: ESMCPerplexityConfig,
    **kwargs: Any,  # noqa: ARG001
) -> list[GradientConstraintOutput]:
    """Compute ESM C mean-NLL (or perplexity) gradients via ``compose_terms``."""
    results: list[GradientConstraintOutput] = []
    for (binder_seq,) in input_sequences:
        assert binder_seq.logits is not None  # noqa: S101 -- input slot validation guarantees logits
        result = _run(binder_seq.logits.tolist(), config, compute_gradient=True)
        # Default goal for the masked-PLL term is minimize, so loss == mean NLL.
        objective = compose_terms(result)
        nll = objective.objective_loss
        grad = np.array(objective.gradient, dtype=np.float64)
        score = nll
        if config.score_mode == "ppl":
            score = float(np.exp(nll))
            if not np.isfinite(score):
                raise ValueError(f"ESM C perplexity is non-finite (mean NLL={nll}); cannot scale gradient.")
            grad = grad * score
        results.append(
            GradientConstraintOutput(gradient=(grad,), loss=score, metrics=_esmc_metadata(nll, result.metrics, config))
        )
    return results


@constraint(
    key="esmc-perplexity",
    label="ESM C Perplexity",
    config=ESMCPerplexityConfig,
    description="Score protein naturalness by ESM C mean NLL and report perplexity.",
    tools_called=["esmc-gradient"],
    uses_gpu=True,
    category="sequence_scoring",
    supported_sequence_types=["protein"],
    input_labels=[InputSlot(label="Sequence", requires_logits=True)],
    backward=esmc_perplexity_gradient_backward,
    backward_config=ESMCPerplexityConfig,
)
def esmc_perplexity_constraint(
    input_sequences: list[tuple[Sequence, ...]],
    *,
    config: ESMCPerplexityConfig,
) -> list[ConstraintOutput]:
    """Forward ESM C protein scoring via masked pseudo-log-likelihood."""
    results: list[ConstraintOutput] = []
    for (binder_seq,) in input_sequences:
        result = _run(one_hot_protein_matrix(binder_seq.sequence), config, compute_gradient=False)
        nll = result.terms[0].term_value
        score = nll if config.score_mode == "nll" else float(np.exp(nll))
        results.append(ConstraintOutput(score=score, metadata=_esmc_metadata(nll, result.metrics, config)))
    return results


# Intentional exception: semigreedy ranking can use the raw LM objective directly.
esmc_perplexity_constraint._constraint_allow_raw_scores = True  # type: ignore[attr-defined]
