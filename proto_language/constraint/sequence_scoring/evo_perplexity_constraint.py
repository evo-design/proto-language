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

from typing import Literal, get_args

from proto_tools.tools.causal_models.evo1 import (
    EVO1_MODEL_CHECKPOINTS,
    Evo1ScoringConfig,
    Evo1ScoringInput,
    run_evo1_score,
)
from proto_tools.tools.causal_models.evo2.evo2_score import (
    Evo2ScoringConfig,
    Evo2ScoringInput,
    run_evo2_score,
)
from typing_extensions import TypeIs

from proto_language.constraint.constraint_registry import InputSlot, constraint
from proto_language.constraint.sequence_scoring.language_model_score_utils import (
    CausalLMPerplexityConfig,
    causal_lm_outputs,
)
from proto_language.core import ConstraintOutput, Sequence
from proto_language.utils.base import ConfigField

# proto-tools' EVO2_MODEL_CHECKPOINTS minus the 40B variants, which Evo2ScoringConfig
# rejects at tool-config construction; narrowing here rejects them at config time.
EVO2_SCORING_CHECKPOINTS = Literal[
    "evo2_7b",
    "evo2_20b",
    "evo2_7b_base",
    "evo2_1b_base",
    "evo2_7b_262k",
    "evo2_7b_microviridae",
]


def _is_evo1_checkpoint(checkpoint: str) -> TypeIs[EVO1_MODEL_CHECKPOINTS]:
    """Return whether ``checkpoint`` names an Evo 1 model (otherwise it is an Evo 2 scoring checkpoint).

    Args:
        checkpoint (str): A validated ``EvoPerplexityConfig.model_checkpoint``.

    Returns:
        TypeIs[EVO1_MODEL_CHECKPOINTS]: True for an Evo 1 checkpoint.
    """
    return checkpoint in get_args(EVO1_MODEL_CHECKPOINTS)


class EvoPerplexityConfig(CausalLMPerplexityConfig):
    """Configuration for Evo DNA perplexity scoring.

    Attributes:
        model_checkpoint (EVO1_MODEL_CHECKPOINTS | EVO2_SCORING_CHECKPOINTS): Evo 1 or
            Evo 2 checkpoint; the family is inferred from the name. Evo 2 40B
            checkpoints are not offered because evo2-score does not support them.
        score_mode (Literal["nll", "ppl"]): Return mean NLL or perplexity as the score.
        batch_size (int): Sequences per Evo 1 forward pass. Evo 2 ignores it (vLLM
            schedules sequences itself), but rejection sampling still uses it to infer
            its proposal batch size when ``proposal_batch_size`` is unset.
        device (str): Device for model execution, for example ``"cuda"``.
    """

    model_checkpoint: EVO1_MODEL_CHECKPOINTS | EVO2_SCORING_CHECKPOINTS = ConfigField(
        default="evo2_7b",
        title="Model Checkpoint",
        description="Evo 1 ('evo-1...') or Evo 2 ('evo2_...') checkpoint",
    )
    batch_size: int = ConfigField(
        default=8,
        ge=1,
        title="Batch Size",
        description="Evo 1 sequences per forward pass; Evo 2 ignores it. Sets inferred proposal batch size.",
    )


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
    if _is_evo1_checkpoint(config.model_checkpoint):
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
