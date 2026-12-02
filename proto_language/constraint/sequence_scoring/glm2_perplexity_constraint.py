"""gLM2/Minerva perplexity constraint (dual-mode: discrete scoring + gradient).

Takes one protein or DNA ``Segment`` and scores it by masked pseudo-log-likelihood
under gLM2 or Minerva-MLM (initialized from gLM2, same mixed protein/DNA
representation); ``model_checkpoint`` selects the backend. The segment is encoded
as a single ``+``-strand element (uppercase protein or lowercase DNA), and its
``(L, 20)`` or ``(L, 4)`` logits are embedded into the model's ``(L + 1, 24)``
mixed vocabulary with a zero strand-marker row. Only that single element is
encoded: multi-element genomic context (neighbouring genes, intergenic DNA,
minus-strand elements) is not passed to the model. The score is mean NLL (lower
is more natural); ``score_mode="ppl"`` returns perplexity instead. Metadata keys
are ``glm2_``-prefixed for both backends; ``glm2_model_checkpoint`` records which
checkpoint (gLM2 or Minerva) produced them.

Examples:
    >>> from proto_language.core import Constraint, Segment
    >>> seg = Segment(sequence="MKTAYIAKQR", sequence_type="protein")
    >>> c = Constraint(
    ...     inputs=[seg],
    ...     function=glm2_perplexity_constraint,
    ...     function_config={"model_checkpoint": "tattabio/gLM2_650M", "temperature": 1.0},
    ... )
    >>> scores = c.evaluate()  # list[float]; mean NLL, lower = more natural
"""

from typing import Any, Literal

import numpy as np
from proto_tools.tools.masked_models.glm2 import GLM2GradientConfig, run_glm2_gradient
from proto_tools.tools.masked_models.glm2.config import GLM2Config
from proto_tools.tools.masked_models.minerva import MinervaGradientConfig, run_minerva_gradient
from proto_tools.tools.masked_models.mixed_data_models import (
    MixedSequenceGradientCandidate,
    MixedSequenceGradientInput,
)

from proto_language.constraint.constraint_registry import InputSlot, constraint
from proto_language.constraint.sequence_scoring.language_model_score_utils import (
    lm_metadata,
    lm_score,
    scale_lm_gradient,
)
from proto_language.core import ConstraintOutput, Sequence
from proto_language.core.constraint import GradientConstraintOutput
from proto_language.core.sequence import DNA_NUCLEOTIDES, PROTEIN_AMINO_ACIDS
from proto_language.utils.base import BaseConfig, ConfigField

# Column offset and alphabet of each sequence type within ACDEFGHIKLMNPQRSTVWYacgt.
_MIXED_WIDTH = 24
_TYPE_LAYOUT = {"protein": (0, PROTEIN_AMINO_ACIDS), "dna": (20, DNA_NUCLEOTIDES)}


class GLM2PerplexityConfig(BaseConfig):
    """Configuration for gLM2/Minerva perplexity scoring (forward + gradient).

    Attributes:
        model_checkpoint (Literal["tattabio/gLM2_150M", "tattabio/gLM2_650M", "gbrixi/minerva-mlm",
            "gbrixi/minerva-mlm-8k"]): gLM2 or Minerva-MLM checkpoint.
        temperature (float): Softmax temperature applied to logits. Required, no default.
        use_ste (bool): Use straight-through estimation in the gradient pass: a
            hard one-hot forward pass with gradients through soft probabilities.
            Discrete forward scoring always uses the hard one-hot.
        device (str): Device for model execution, for example ``"cuda"``.
        batch_size (int | None): Masked PLL variants per forward pass. ``None``
            selects the proto-tools backend default.
        score_mode (Literal["nll", "ppl"]): Return mean NLL or perplexity as score/loss.
        logit_scale (float): Multiplier applied to raw optimizer logits; gradients
            are scaled back by the same factor.
    """

    model_checkpoint: Literal[
        "tattabio/gLM2_150M", "tattabio/gLM2_650M", "gbrixi/minerva-mlm", "gbrixi/minerva-mlm-8k"
    ] = ConfigField(
        default="tattabio/gLM2_650M",
        title="Model Checkpoint",
        description="gLM2 ('tattabio/...') or Minerva-MLM ('gbrixi/...') checkpoint",
    )
    temperature: float = ConfigField(
        title="Temperature",
        gt=0.0,
        description="Softmax temperature applied to logits (fixed for this constraint).",
    )
    use_ste: bool = ConfigField(
        default=True,
        title="Straight-Through Estimator",
        description="Hard one-hot forward pass with soft-probability gradients.",
    )
    device: str = ConfigField(
        default="cuda",
        title="Device",
        description="Device for model execution, e.g. 'cuda' or 'cuda:0'.",
    )
    batch_size: int | None = ConfigField(
        default=None,
        ge=1,
        title="PLL Batch Size",
        description="Masked PLL variants per forward pass; lower if OOM.",
    )
    score_mode: Literal["nll", "ppl"] = ConfigField(
        default="nll",
        title="Score Mode",
        description="Return raw mean NLL by default, or perplexity when set to 'ppl'.",
    )
    logit_scale: float = ConfigField(
        default=1.0,
        gt=0.0,
        title="Logit Scale",
        description="Pre-scale raw logits; gradients are scaled back by the same factor.",
    )


def _run_mixed_gradient(
    items: list[tuple[Sequence, np.ndarray]], config: GLM2PerplexityConfig, *, compute_gradient: bool
) -> list[tuple[float, np.ndarray | None, dict[str, Any]]]:
    """Embed each ``matrix`` in the mixed vocabulary, run the gradient tool once, and slice gradients back.

    All proposals go in one tool call; proto-tools splits it into worker chunks of at most
    ``max_chunk_size`` candidates, so GPU memory stays bounded by the chunk, not the batch.
    """
    candidates = []
    for seq, matrix in items:
        offset, alphabet = _TYPE_LAYOUT[seq.sequence_type]
        if matrix.shape != (len(seq), len(alphabet)):
            raise ValueError(
                f"expected ({len(seq)}, {len(alphabet)}) logits for {seq.sequence_type}, got {matrix.shape}"
            )
        mixed = np.zeros((len(seq) + 1, _MIXED_WIDTH), dtype=np.float64)
        mixed[1:, offset : offset + len(alphabet)] = matrix
        template = "+" + (seq.sequence.upper() if seq.sequence_type == "protein" else seq.sequence.lower())
        candidates.append(MixedSequenceGradientCandidate(sequence=template, logits=mixed.tolist()))
    tool_input = MixedSequenceGradientInput(inputs=candidates, temperature=config.temperature)
    options = {
        "model_checkpoint": config.model_checkpoint,
        # Forward scoring always uses the hard one-hot so it matches the discrete score.
        "hard": 1.0 if config.use_ste or not compute_gradient else 0.0,
        "compute_gradient": compute_gradient,
        "device": config.device,
    }
    if config.batch_size is not None:
        options["batch_size"] = config.batch_size
    if config.model_checkpoint in GLM2Config.context_limits:
        output = run_glm2_gradient(tool_input, GLM2GradientConfig.model_validate(options))
    else:
        output = run_minerva_gradient(tool_input, MinervaGradientConfig.model_validate(options))
    if len(output.results) != len(items):
        raise ValueError(f"gLM2 returned {len(output.results)} results for {len(items)} inputs.")
    runs: list[tuple[float, np.ndarray | None, dict[str, Any]]] = []
    for (seq, _), result in zip(items, output.results, strict=True):
        offset, alphabet = _TYPE_LAYOUT[seq.sequence_type]
        (term,) = result.terms
        grad = None
        if compute_gradient:
            assert term.gradient is not None  # noqa: S101 -- compute_gradient=True guarantees it
            grad = np.array(term.gradient, dtype=np.float64)[1:, offset : offset + len(alphabet)]
        runs.append((term.term_value, grad, result.metrics))
    return runs


def glm2_perplexity_gradient_backward(
    input_sequences: list[tuple[Sequence, ...]],
    *,
    config: GLM2PerplexityConfig,
    **kwargs: Any,  # noqa: ARG001
) -> list[GradientConstraintOutput]:
    """Compute gLM2/Minerva mean-NLL gradients with perplexity metadata.

    Args:
        input_sequences (list[tuple[Sequence, ...]]): Per-proposal inputs carrying logits.
        config (GLM2PerplexityConfig): Scoring configuration.
        kwargs (Any): Optimizer-supplied values ignored here.

    Returns:
        list[GradientConstraintOutput]: Per-proposal loss, gradient, and metrics.
    """
    if not input_sequences:
        return []
    items = []
    for (seq,) in input_sequences:
        assert seq.logits is not None  # noqa: S101 -- input slot validation guarantees logits
        items.append((seq, config.logit_scale * np.asarray(seq.logits, dtype=np.float64)))
    results: list[GradientConstraintOutput] = []
    for nll, grad, metrics in _run_mixed_gradient(items, config, compute_gradient=True):
        assert grad is not None  # noqa: S101 -- compute_gradient=True guarantees it
        score = lm_score(nll, config.score_mode)
        results.append(
            GradientConstraintOutput(
                gradient=(scale_lm_gradient(grad * config.logit_scale, nll, config.score_mode, "gLM2"),),
                loss=score,
                metrics=lm_metadata(
                    "glm2", nll, metrics, score_mode=config.score_mode, model_checkpoint=config.model_checkpoint
                ),
            )
        )
    return results


@constraint(
    key="glm2-perplexity",
    label="gLM2 Perplexity",
    config=GLM2PerplexityConfig,
    description="Score protein or DNA naturalness by gLM2/Minerva masked mean NLL.",
    tools_called=["glm2-gradient", "minerva-gradient"],
    uses_gpu=True,
    category="sequence_scoring",
    supported_sequence_types=["protein", "dna"],
    input_labels=[InputSlot(label="Sequence", requires_logits=True)],
    backward=glm2_perplexity_gradient_backward,
    backward_config=GLM2PerplexityConfig,
)
def glm2_perplexity_constraint(
    input_sequences: list[tuple[Sequence, ...]],
    *,
    config: GLM2PerplexityConfig,
) -> list[ConstraintOutput]:
    """Forward gLM2/Minerva scoring of the one-hot sequence via masked pseudo-log-likelihood.

    Args:
        input_sequences (list[tuple[Sequence, ...]]): Per-proposal protein or DNA inputs.
        config (GLM2PerplexityConfig): Scoring configuration.

    Returns:
        list[ConstraintOutput]: Per-proposal scores with NLL and perplexity metadata.
    """
    if not input_sequences:
        return []
    items = []
    for (seq,) in input_sequences:
        _, alphabet = _TYPE_LAYOUT[seq.sequence_type]
        if invalid := set(seq.sequence.upper()) - set(alphabet):
            raise ValueError(f"glm2-perplexity cannot score {seq.sequence_type} symbols {sorted(invalid)}")
        items.append((seq, np.eye(len(alphabet))[[alphabet.index(c) for c in seq.sequence.upper()]]))
    results: list[ConstraintOutput] = []
    for nll, _, metrics in _run_mixed_gradient(items, config, compute_gradient=False):
        score = lm_score(nll, config.score_mode)
        results.append(
            ConstraintOutput(
                score=score,
                metadata=lm_metadata(
                    "glm2", nll, metrics, score_mode=config.score_mode, model_checkpoint=config.model_checkpoint
                ),
            )
        )
    return results


# Intentional exception: semigreedy ranking can use the raw LM objective directly.
glm2_perplexity_constraint._constraint_allow_raw_scores = True  # type: ignore[attr-defined]
