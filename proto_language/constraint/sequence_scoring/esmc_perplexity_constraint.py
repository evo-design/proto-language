"""ESM C protein perplexity constraint (dual-mode: discrete scoring + gradient).

Takes one protein ``Segment`` and scores it by ESM C masked pseudo-log-likelihood.
The default score is mean negative log-likelihood (lower is more natural), perplexity
``exp(mean_nll)`` is reported in metadata, and ``score_mode="ppl"`` makes forward and
gradient modes use perplexity instead.

Examples:
    >>> from proto_language.core import Constraint, Segment
    >>> seg = Segment(sequence="MKTAYIAKQR", sequence_type="protein")
    >>> c = Constraint(
    ...     inputs=[seg],
    ...     function=esmc_perplexity_constraint,
    ...     function_config={"model_checkpoint": "esmc_300m", "temperature": 1.0},
    ... )
    >>> scores = c.evaluate()  # list[float]; mean NLL, lower = more natural
"""

from typing import Any, Literal

import numpy as np
from proto_tools.tools.masked_models.esmc.esmc_embeddings import ESMC_MODEL_CHECKPOINTS
from proto_tools.tools.masked_models.esmc.esmc_gradient import (
    ESMCGradientConfig,
    ESMCGradientInput,
    run_esmc_gradient,
)
from proto_tools.utils import ProteinSequenceLogits

from proto_language.constraint.constraint_registry import InputSlot, constraint
from proto_language.constraint.sequence_scoring.language_model_score_utils import (
    lm_metadata,
    lm_score,
    scale_lm_gradient,
)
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


def _run_esmc(logits: list[list[list[float]]], config: ESMCPerplexityConfig, *, compute_gradient: bool) -> Any:
    """Run ESM C masked PLL on relaxed ``(L, 20)`` states and return per-input results."""
    return run_esmc_gradient(
        ESMCGradientInput(inputs=[ProteinSequenceLogits(m) for m in logits], temperature=config.temperature),
        ESMCGradientConfig(
            model_checkpoint=config.model_checkpoint,
            hard=1.0 if config.use_ste else 0.0,
            compute_gradient=compute_gradient,
            batch_size=config.batch_size,
            device=config.device,
        ),
    ).results


def _esmc_metadata(nll: float, metrics: dict[str, Any], config: ESMCPerplexityConfig) -> dict[str, Any]:
    """Return normalized ESM C metadata while preserving backend metrics."""
    return lm_metadata("esmc", nll, metrics, score_mode=config.score_mode, model_checkpoint=config.model_checkpoint)


def esmc_perplexity_gradient_backward(
    input_sequences: list[tuple[Sequence, ...]],
    *,
    config: ESMCPerplexityConfig,
    **kwargs: Any,  # noqa: ARG001
) -> list[GradientConstraintOutput]:
    """Compute ESM C mean-NLL (or perplexity) gradients."""
    if not input_sequences:
        return []
    logits: list[list[list[float]]] = []
    for (binder_seq,) in input_sequences:
        assert binder_seq.logits is not None  # noqa: S101 -- input slot validation guarantees logits
        logits.append(binder_seq.logits.tolist())
    results: list[GradientConstraintOutput] = []
    for result in _run_esmc(logits, config, compute_gradient=True):
        (term,) = result.terms
        assert term.gradient is not None  # noqa: S101 -- compute_gradient=True guarantees it
        nll = term.term_value
        score = lm_score(nll, config.score_mode)
        grad = scale_lm_gradient(np.array(term.gradient, dtype=np.float64), nll, config.score_mode, "ESM C")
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
    if not input_sequences:
        return []
    results: list[ConstraintOutput] = []
    one_hots = [one_hot_protein_matrix(binder_seq.sequence) for (binder_seq,) in input_sequences]
    for result in _run_esmc(one_hots, config, compute_gradient=False):
        nll = result.terms[0].term_value
        score = lm_score(nll, config.score_mode)
        results.append(ConstraintOutput(score=score, metadata=_esmc_metadata(nll, result.metrics, config)))
    return results


# Intentional exception: semigreedy ranking can use the raw LM objective directly.
esmc_perplexity_constraint._constraint_allow_raw_scores = True  # type: ignore[attr-defined]
