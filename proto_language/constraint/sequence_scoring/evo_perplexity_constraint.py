"""Evo DNA perplexity constraint (forward-only).

Takes one DNA ``Segment`` and scores it by Evo 1 or Evo 2 autoregressive
likelihood. Both families are byte-level causal DNA models with identical
inputs, so one key covers them and ``model_checkpoint`` selects the backend.
The score is mean negative log-likelihood (lower is more natural);
``score_mode="ppl"`` returns perplexity ``exp(NLL)`` instead.

Examples:
    >>> from proto_language.core import Constraint, Segment
    >>> seg = Segment(sequence="ATGC" * 10, sequence_type="dna")
    >>> c = Constraint(
    ...     inputs=[seg],
    ...     function=evo_perplexity_constraint,
    ...     function_config={"model_checkpoint": "evo2_7b"},
    ... )
    >>> scores = c.evaluate()  # list[float]; mean NLL, lower = more natural
"""

from typing import get_args

from proto_tools.tools.causal_models.evo1 import (
    EVO1_MODEL_CHECKPOINTS,
    Evo1ScoringConfig,
    Evo1ScoringInput,
    run_evo1_score,
)
from proto_tools.tools.causal_models.evo2.evo2_score import (
    EVO2_MODEL_CHECKPOINTS,
    Evo2ScoringConfig,
    Evo2ScoringInput,
    run_evo2_score,
)
from pydantic import field_validator

from proto_language.constraint.constraint_registry import InputSlot, constraint
from proto_language.constraint.sequence_scoring.language_model_score_utils import (
    CausalLMPerplexityConfig,
    causal_lm_outputs,
)
from proto_language.core import ConstraintOutput, Sequence
from proto_language.utils.base import ConfigField


class EvoPerplexityConfig(CausalLMPerplexityConfig):
    """Configuration for Evo DNA perplexity scoring.

    Attributes:
        model_checkpoint (EVO1_MODEL_CHECKPOINTS | EVO2_MODEL_CHECKPOINTS): Evo 1 or
            Evo 2 checkpoint; the family is inferred from the name.
        score_mode (Literal["nll", "ppl"]): Return mean NLL or perplexity as the score.
        batch_size (int): Sequences per model forward pass.
        device (str): Device for model execution, for example ``"cuda"``.
    """

    model_checkpoint: EVO1_MODEL_CHECKPOINTS | EVO2_MODEL_CHECKPOINTS = ConfigField(
        default="evo2_7b",
        title="Model Checkpoint",
        description="Evo 1 ('evo-1...') or Evo 2 ('evo2_...') checkpoint",
    )

    @field_validator("model_checkpoint")
    @classmethod
    def _reject_40b(cls, value: str) -> str:
        """Evo 2 40B checkpoints are not supported by the proto-tools wrapper."""
        if "40b" in value:
            raise ValueError(f"{value} is not supported by evo2-score; use a 20b, 7b, or 1b variant.")
        return value


@constraint(
    key="evo-perplexity",
    label="Evo Perplexity",
    config=EvoPerplexityConfig,
    description="Score DNA naturalness by Evo 1/Evo 2 mean NLL and report perplexity.",
    tools_called=["evo1-score", "evo2-score"],
    uses_gpu=True,
    category="sequence_scoring",
    supported_sequence_types=["dna"],
    input_labels=[InputSlot(label="Sequence")],
)
def evo_perplexity_constraint(
    input_sequences: list[tuple[Sequence, ...]],
    *,
    config: EvoPerplexityConfig,
) -> list[ConstraintOutput]:
    """Score DNA sequences by Evo autoregressive mean NLL.

    Args:
        input_sequences (list[tuple[Sequence, ...]]): Per-proposal DNA inputs.
        config (EvoPerplexityConfig): Checkpoint and score-mode settings.

    Returns:
        list[ConstraintOutput]: Per-proposal scores with NLL and perplexity metadata.
    """
    if not input_sequences:
        return []
    sequences = [seq.sequence.upper() for (seq,) in input_sequences]
    if config.model_checkpoint in get_args(EVO1_MODEL_CHECKPOINTS):
        scores = run_evo1_score(
            Evo1ScoringInput(sequences=sequences),
            Evo1ScoringConfig(model_name=config.model_checkpoint, batch_size=config.batch_size, device=config.device),
        ).scores
    else:
        scores = run_evo2_score(
            Evo2ScoringInput(sequences=sequences),
            Evo2ScoringConfig(
                model_checkpoint=config.model_checkpoint, batch_size=config.batch_size, device=config.device
            ),
        ).scores
    return causal_lm_outputs(
        scores, prefix="evo", score_mode=config.score_mode, model_checkpoint=config.model_checkpoint
    )


# Intentional exception: scores are the raw LM objective.
evo_perplexity_constraint._constraint_allow_raw_scores = True  # type: ignore[attr-defined]
