"""Shared score/metadata helpers for language-model naturalness constraints.

Language-model constraints score a sequence by mean negative log-likelihood
(NLL, lower is more natural) and report perplexity ``exp(NLL)``. These helpers
apply the ``score_mode`` choice, build prefixed metadata, scale gradients for
perplexity mode, and convert scoring metrics that carry ``avg_log_likelihood``
(causal-LM scorers and ``esm3-score``) into constraint outputs.

Examples:
    >>> lm_score(0.0, "ppl")  # 1.0
"""

from collections.abc import Iterable, Mapping
from typing import Any, Literal

import numpy as np
from proto_tools.utils.tool_io import Metrics

from proto_language.core import ConstraintOutput
from proto_language.utils.base import BaseConfig, ConfigField

ScoreMode = Literal["nll", "ppl"]


class CausalLMPerplexityConfig(BaseConfig):
    """Options shared by causal-LM perplexity constraints.

    Attributes:
        score_mode (Literal["nll", "ppl"]): Return mean NLL or perplexity as the score.
        batch_size (int): Sequences per model forward pass.
        device (str): Device for model execution, for example ``"cuda"``.
    """

    score_mode: Literal["nll", "ppl"] = ConfigField(
        default="nll",
        title="Score Mode",
        description="Return raw mean NLL by default, or perplexity when set to 'ppl'.",
    )
    batch_size: int = ConfigField(
        default=8,
        ge=1,
        title="Batch Size",
        description="Sequences per model forward pass; lower if OOM.",
    )
    device: str = ConfigField(
        default="cuda",
        title="Device",
        description="Device for model execution, e.g. 'cuda' or 'cuda:0'.",
    )


def lm_score(nll: float, score_mode: ScoreMode) -> float:
    """Return the score for a mean NLL under ``score_mode``.

    Args:
        nll (float): Mean negative log-likelihood.
        score_mode (ScoreMode): ``"nll"`` or ``"ppl"``.

    Returns:
        float: ``nll`` or ``exp(nll)``.
    """
    return nll if score_mode == "nll" else float(np.exp(nll))


def lm_metadata(
    prefix: str,
    nll: float,
    metrics: Mapping[str, Any],
    *,
    score_mode: ScoreMode,
    model_checkpoint: str,
) -> dict[str, Any]:
    """Return backend metrics plus ``{prefix}_``-namespaced NLL/perplexity metadata.

    Args:
        prefix (str): Metadata key prefix, e.g. ``"evo"``.
        nll (float): Mean negative log-likelihood.
        metrics (Mapping[str, Any]): Backend metrics, preserved as-is.
        score_mode (ScoreMode): Score mode recorded in metadata.
        model_checkpoint (str): Checkpoint recorded in metadata.

    Returns:
        dict[str, Any]: Merged metadata.
    """
    return {
        **metrics,
        f"{prefix}_log_likelihood": metrics.get("log_likelihood"),
        f"{prefix}_avg_log_likelihood": metrics.get("avg_log_likelihood"),
        f"{prefix}_loss": nll,
        f"{prefix}_nll": nll,
        f"{prefix}_perplexity": float(np.exp(nll)),
        f"{prefix}_score_mode": score_mode,
        f"{prefix}_model_checkpoint": model_checkpoint,
    }


def scale_lm_gradient(grad: np.ndarray, nll: float, score_mode: ScoreMode, model_label: str) -> np.ndarray:
    """Apply the chain rule for ``score_mode="ppl"``: ``d exp(NLL) = exp(NLL) d NLL``.

    Args:
        grad (np.ndarray): Gradient of mean NLL.
        nll (float): Mean negative log-likelihood.
        score_mode (ScoreMode): ``"nll"`` returns ``grad`` unchanged.
        model_label (str): Model name used in error messages.

    Returns:
        np.ndarray: Gradient of the selected score.

    Raises:
        ValueError: If perplexity is non-finite in ``"ppl"`` mode.
    """
    if score_mode == "nll":
        return grad
    perplexity = float(np.exp(nll))
    if not np.isfinite(perplexity):
        raise ValueError(
            f"{model_label} perplexity {perplexity} is non-finite (mean NLL={nll}); "
            "cannot scale gradient for score_mode='ppl'."
        )
    return grad * perplexity


def causal_lm_outputs(
    scores: Iterable[Metrics],
    *,
    prefix: str,
    score_mode: ScoreMode,
    model_checkpoint: str,
) -> list[ConstraintOutput]:
    """Convert LM scoring metrics (``avg_log_likelihood`` per sequence) into outputs.

    Args:
        scores (Iterable[Metrics]): Per-sequence scoring metrics from a proto-tools scorer.
        prefix (str): Metadata key prefix.
        score_mode (ScoreMode): ``"nll"`` or ``"ppl"``.
        model_checkpoint (str): Checkpoint recorded in metadata.

    Returns:
        list[ConstraintOutput]: One output per score, with mean NLL ``= -avg_log_likelihood``.
    """
    outputs: list[ConstraintOutput] = []
    for metrics in scores:
        scalar_metrics = {k: v for k, v in metrics.items() if not k.endswith("_pp")}
        avg_log_likelihood = scalar_metrics["avg_log_likelihood"]
        assert not isinstance(avg_log_likelihood, list)  # noqa: S101 -- a per-sequence scalar metric
        nll = -float(avg_log_likelihood)
        outputs.append(
            ConstraintOutput(
                score=lm_score(nll, score_mode),
                metadata=lm_metadata(
                    prefix, nll, scalar_metrics, score_mode=score_mode, model_checkpoint=model_checkpoint
                ),
            )
        )
    return outputs
