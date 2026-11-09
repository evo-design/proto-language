"""Shared mean-NLL / perplexity scoring for masked-LM perplexity constraints.

Used by ``esm2-perplexity`` and ``esmc-perplexity``: selects the ``score_mode``
score, scales gradients by ``exp(NLL)`` for perplexity, and builds metadata.

Examples:
    >>> masked_lm_score(0.0, "ppl")  # 1.0
"""

from typing import Any, Literal

import numpy as np

ScoreMode = Literal["nll", "ppl"]


def masked_lm_score(nll: float, score_mode: ScoreMode) -> float:
    """Return mean NLL, or perplexity ``exp(nll)`` when ``score_mode="ppl"``.

    Args:
        nll (float): Mean negative log-likelihood.
        score_mode (ScoreMode): ``"nll"`` or ``"ppl"``.

    Returns:
        float: The selected score.
    """
    return nll if score_mode == "nll" else float(np.exp(nll))


def masked_lm_gradient(nll: float, grad: np.ndarray, score_mode: ScoreMode, *, model: str) -> tuple[float, np.ndarray]:
    """Return the score and its gradient given the mean-NLL gradient.

    Args:
        nll (float): Mean negative log-likelihood.
        grad (np.ndarray): Gradient of ``nll``.
        score_mode (ScoreMode): ``"nll"`` or ``"ppl"``; ``"ppl"`` scales by ``exp(nll)``.
        model (str): Model name for error messages.

    Returns:
        tuple[float, np.ndarray]: Score and its gradient.

    Raises:
        ValueError: If ``score_mode="ppl"`` and perplexity is non-finite.
    """
    if score_mode == "nll":
        return nll, grad
    perplexity = float(np.exp(nll))
    if not np.isfinite(perplexity):
        raise ValueError(
            f"{model} perplexity {perplexity} is non-finite (mean NLL={nll}); "
            "cannot scale gradient for score_mode='ppl'."
        )
    return perplexity, grad * perplexity


def masked_lm_metadata(
    prefix: str, nll: float, metrics: dict[str, Any], *, score_mode: ScoreMode, model_checkpoint: str
) -> dict[str, Any]:
    """Return ``prefix``-namespaced NLL/perplexity metadata, preserving backend metrics.

    Args:
        prefix (str): Metadata key prefix, for example ``"esm2"``.
        nll (float): Mean negative log-likelihood.
        metrics (dict[str, Any]): Backend metrics to preserve.
        score_mode (ScoreMode): Configured score mode.
        model_checkpoint (str): Configured model checkpoint.

    Returns:
        dict[str, Any]: Metadata dictionary.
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
