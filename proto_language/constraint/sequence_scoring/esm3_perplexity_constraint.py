"""ESM3 protein perplexity constraint (forward-only).

Takes one protein ``Segment`` and scores it by ESM3 masked pseudo-log-likelihood:
each position is masked in turn and scored as ``log P(x_i | x_{-i})``. The score is
mean negative log-likelihood over the standard amino acids (lower is more natural);
``score_mode="ppl"`` returns pseudo-perplexity ``exp(mean_nll)`` instead.

Examples:
    >>> from proto_language.core import Constraint, Segment
    >>> seg = Segment(sequence="MKTAYIAKQR", sequence_type="protein")
    >>> c = Constraint(
    ...     inputs=[seg],
    ...     function=esm3_perplexity_constraint,
    ...     function_config={"model_checkpoint": "esm3_sm_open_v1"},
    ... )
    >>> scores = c.evaluate()  # list[float]; mean NLL, lower = more natural
"""

from typing import Literal

from proto_tools.tools.masked_models.esm3.esm3_score import (
    ESM3_MODEL_CHECKPOINTS,
    ESM3ScoringConfig,
    ESM3ScoringInput,
    run_esm3_score,
)

from proto_language.constraint.constraint_registry import InputSlot, constraint
from proto_language.constraint.sequence_scoring.language_model_score_utils import causal_lm_outputs
from proto_language.core import ConstraintOutput, Sequence
from proto_language.utils.base import BaseConfig, ConfigField


class ESM3PerplexityConfig(BaseConfig):
    """Configuration for ESM3 masked pseudo-perplexity scoring.

    Attributes:
        model_checkpoint (ESM3_MODEL_CHECKPOINTS): ESM3 weights variant.
        score_mode (Literal["nll", "ppl"]): Return mean NLL or pseudo-perplexity as the score.
        batch_size (int): Masked variants (one per residue) per ESM3 forward pass, pooled
            across all sequences in the batch.
        device (str): Device for ESM3 execution, for example ``"cuda"``.
    """

    model_checkpoint: ESM3_MODEL_CHECKPOINTS = ConfigField(
        default="esm3_sm_open_v1",
        title="Model Checkpoint",
        description="ESM3 weights variant",
    )
    score_mode: Literal["nll", "ppl"] = ConfigField(
        default="nll",
        title="Score Mode",
        description="Return raw mean NLL by default, or pseudo-perplexity when set to 'ppl'.",
    )
    batch_size: int = ConfigField(
        default=8,
        ge=1,
        title="Batch Size",
        description="Masked variants per ESM3 forward pass, pooled across sequences; lower if OOM.",
    )
    device: str = ConfigField(
        default="cuda",
        title="Device",
        description="Device for ESM3 execution, e.g. 'cuda' or 'cuda:0'.",
    )


@constraint(
    key="esm3-perplexity",
    label="ESM3 Perplexity",
    config=ESM3PerplexityConfig,
    description="Score protein naturalness by ESM3 masked mean NLL and report pseudo-perplexity.",
    tools_called=["esm3-score"],
    uses_gpu=True,
    category="sequence_scoring",
    supported_sequence_types=["protein"],
    input_labels=[InputSlot(label="Sequence")],
)
def esm3_perplexity_constraint(
    input_sequences: list[tuple[Sequence, ...]],
    *,
    config: ESM3PerplexityConfig,
) -> list[ConstraintOutput]:
    """Score protein sequences by ESM3 masked mean NLL.

    Ambiguous residues (``X``, ``B``, ``Z``, ...) are excluded from the mean by ``esm3-score``.

    Args:
        input_sequences (list[tuple[Sequence, ...]]): Per-proposal protein inputs.
        config (ESM3PerplexityConfig): Checkpoint, batching, and score-mode settings.

    Returns:
        list[ConstraintOutput]: Per-proposal scores with NLL and perplexity metadata.
    """
    if not input_sequences:
        return []
    scores = run_esm3_score(
        ESM3ScoringInput(sequences=[seq.sequence for (seq,) in input_sequences]),
        ESM3ScoringConfig(model_checkpoint=config.model_checkpoint, batch_size=config.batch_size, device=config.device),
    ).scores
    return causal_lm_outputs(
        scores, prefix="esm3", score_mode=config.score_mode, model_checkpoint=config.model_checkpoint
    )


# Intentional exception: scores are the raw LM objective.
esm3_perplexity_constraint._constraint_allow_raw_scores = True  # type: ignore[attr-defined]
