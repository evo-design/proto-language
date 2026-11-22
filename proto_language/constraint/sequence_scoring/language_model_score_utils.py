"""Shared score/metadata helpers for language-model naturalness constraints.

Language-model constraints score a sequence by mean negative log-likelihood
(NLL, lower is more natural) and report perplexity ``exp(NLL)``. These helpers
apply the ``score_mode`` choice, build prefixed metadata, and scale gradients
for perplexity mode.

Examples:
    >>> lm_score(0.0, "ppl")  # 1.0
"""

from collections.abc import Mapping
from typing import Any, Literal

import numpy as np

ScoreMode = Literal["nll", "ppl"]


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
