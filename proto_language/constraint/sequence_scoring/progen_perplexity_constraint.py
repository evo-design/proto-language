"""ProGen protein perplexity constraint (forward-only).

Takes one protein ``Segment`` and scores it by ProGen2 or ProGen3 autoregressive
likelihood; ``model_checkpoint`` selects the backend. ProGen2 scores N→C only;
ProGen3 averages N→C and C→N log-likelihoods. The score is mean negative
log-likelihood (lower is more natural); ``score_mode="ppl"`` returns perplexity.

Examples:
    >>> from proto_language.core import Constraint, Segment
    >>> seg = Segment(sequence="MKTAYIAKQR", sequence_type="protein")
    >>> c = Constraint(
    ...     inputs=[seg],
    ...     function=progen_perplexity_constraint,
    ...     function_config={"model_checkpoint": "progen2-large"},
    ... )
    >>> scores = c.evaluate()  # list[float]; mean NLL, lower = more natural
"""

from typing import get_args

from proto_tools.tools.causal_models.progen2.progen2_score import (
    PROGEN2_MODEL_CHECKPOINTS,
    ProGen2ScoringConfig,
    ProGen2ScoringInput,
    run_progen2_score,
)
from proto_tools.tools.causal_models.progen3.progen3_score import (
    PROGEN3_MODEL_CHECKPOINTS,
    ProGen3ScoringConfig,
    ProGen3ScoringInput,
    run_progen3_score,
)
from typing_extensions import TypeIs

from proto_language.constraint.constraint_registry import InputSlot, constraint
from proto_language.constraint.sequence_scoring.language_model_score_utils import (
    CausalLMPerplexityConfig,
    causal_lm_outputs,
)
from proto_language.core import ConstraintOutput, Sequence
from proto_language.utils.base import ConfigField


def _is_progen2_checkpoint(checkpoint: str) -> TypeIs[PROGEN2_MODEL_CHECKPOINTS]:
    """Return whether ``checkpoint`` names a ProGen2 model (otherwise it is a ProGen3 checkpoint).

    Args:
        checkpoint (str): A validated ``ProGenPerplexityConfig.model_checkpoint``.

    Returns:
        TypeIs[PROGEN2_MODEL_CHECKPOINTS]: True for a ProGen2 checkpoint.
    """
    return checkpoint in get_args(PROGEN2_MODEL_CHECKPOINTS)


class ProGenPerplexityConfig(CausalLMPerplexityConfig):
    """Configuration for ProGen protein perplexity scoring.

    Attributes:
        model_checkpoint (PROGEN2_MODEL_CHECKPOINTS | PROGEN3_MODEL_CHECKPOINTS):
            ProGen2 or ProGen3 checkpoint; the family is inferred from the name.
        score_mode (Literal["nll", "ppl"]): Return mean NLL or perplexity as the score.
        batch_size (int): Sequences per model forward pass.
        device (str): Device for model execution, for example ``"cuda"``.
    """

    model_checkpoint: PROGEN2_MODEL_CHECKPOINTS | PROGEN3_MODEL_CHECKPOINTS = ConfigField(
        default="progen2-large",
        title="Model Checkpoint",
        description="ProGen2 ('progen2-...') or ProGen3 ('progen3-...', bidirectional) checkpoint",
    )


@constraint(
    key="progen-perplexity",
    label="ProGen Perplexity",
    config=ProGenPerplexityConfig,
    description="Score protein naturalness by ProGen2/ProGen3 mean NLL and report perplexity.",
    tools_called=["progen2-score", "progen3-score"],
    uses_gpu=True,
    category="sequence_scoring",
    supported_sequence_types=["protein"],
    input_labels=[InputSlot(label="Sequence")],
)
def progen_perplexity_constraint(
    input_sequences: list[tuple[Sequence, ...]],
    *,
    config: ProGenPerplexityConfig,
) -> list[ConstraintOutput]:
    """Score protein sequences by ProGen autoregressive mean NLL.

    Args:
        input_sequences (list[tuple[Sequence, ...]]): Per-proposal protein inputs.
        config (ProGenPerplexityConfig): Checkpoint and score-mode settings.

    Returns:
        list[ConstraintOutput]: Per-proposal scores with NLL and perplexity metadata.
    """
    if not input_sequences:
        return []
    sequences = [seq.sequence for (seq,) in input_sequences]
    if _is_progen2_checkpoint(config.model_checkpoint):
        scores = run_progen2_score(
            ProGen2ScoringInput(sequences=sequences),
            ProGen2ScoringConfig(
                model_checkpoint=config.model_checkpoint, batch_size=config.batch_size, device=config.device
            ),
        ).scores
    else:
        scores = run_progen3_score(
            ProGen3ScoringInput(sequences=sequences),
            ProGen3ScoringConfig(
                model_checkpoint=config.model_checkpoint, batch_size=config.batch_size, device=config.device
            ),
        ).scores
    return causal_lm_outputs(
        scores, prefix="progen", score_mode=config.score_mode, model_checkpoint=config.model_checkpoint
    )


# Intentional exception: scores are the raw LM objective.
progen_perplexity_constraint._constraint_allow_raw_scores = True  # type: ignore[attr-defined]
