"""IgLM antibody perplexity constraint (forward-only).

Takes one antibody chain ``Segment`` and scores it by IgLM autoregressive
likelihood conditioned on chain-type and species tokens. The score is mean
negative log-likelihood over the chain plus IgLM's terminal token (lower is
more antibody-like); ``score_mode="ppl"`` returns perplexity instead. Scores
under different conditioning are not comparable.

Examples:
    >>> from proto_language.core import Constraint, Segment
    >>> seg = Segment(sequence="EVQLVESGGGLVQPGG", sequence_type="protein")
    >>> c = Constraint(
    ...     inputs=[seg],
    ...     function=iglm_perplexity_constraint,
    ...     function_config={"chain": "heavy", "species": "human"},
    ... )
    >>> scores = c.evaluate()  # list[float]; mean NLL, lower = more antibody-like
"""

from proto_tools.tools.causal_models.iglm.iglm_score import (
    IgLMScoringConfig,
    IgLMScoringInput,
    run_iglm_score,
)
from proto_tools.tools.causal_models.iglm.shared_data_models import (
    IGLM_MODEL_CHECKPOINTS,
    IgLMChain,
    IgLMSpecies,
)

from proto_language.constraint.constraint_registry import InputSlot, constraint
from proto_language.constraint.sequence_scoring.language_model_score_utils import (
    CausalLMPerplexityConfig,
    causal_lm_outputs,
)
from proto_language.core import ConstraintOutput, Sequence
from proto_language.utils.base import ConfigField


class IgLMPerplexityConfig(CausalLMPerplexityConfig):
    """Configuration for IgLM antibody perplexity scoring.

    Attributes:
        model_checkpoint (IGLM_MODEL_CHECKPOINTS): IgLM weights variant.
        chain (IgLMChain): Chain-type conditioning token.
        species (IgLMSpecies): Species-of-origin conditioning token.
        score_mode (Literal["nll", "ppl"]): Return mean NLL or perplexity as the score.
        batch_size (int): Sequences per model forward pass.
        device (str): Device for model execution, for example ``"cuda"``.
    """

    model_checkpoint: IGLM_MODEL_CHECKPOINTS = ConfigField(
        default="IgLM",
        title="Model Checkpoint",
        description="IgLM weights variant; 'IgLM' is 13M parameters, 'IgLM-S' is 1.4M",
    )
    chain: IgLMChain = ConfigField(
        default="heavy",
        title="Chain",
        description="Chain-type conditioning token for IgLM.",
    )
    species: IgLMSpecies = ConfigField(
        default="human",
        title="Species",
        description="Species-of-origin conditioning token for IgLM.",
    )


@constraint(
    key="iglm-perplexity",
    label="IgLM Perplexity",
    config=IgLMPerplexityConfig,
    description="Score antibody naturalness by IgLM mean NLL under chain/species conditioning.",
    tools_called=["iglm-score"],
    uses_gpu=True,
    category="sequence_scoring",
    supported_sequence_types=["protein"],
    input_labels=[InputSlot(label="Sequence")],
)
def iglm_perplexity_constraint(
    input_sequences: list[tuple[Sequence, ...]],
    *,
    config: IgLMPerplexityConfig,
) -> list[ConstraintOutput]:
    """Score antibody chains by IgLM conditional mean NLL.

    Args:
        input_sequences (list[tuple[Sequence, ...]]): Per-proposal antibody chain inputs.
        config (IgLMPerplexityConfig): Checkpoint, conditioning, and score-mode settings.

    Returns:
        list[ConstraintOutput]: Per-proposal scores with NLL and perplexity metadata.
    """
    if not input_sequences:
        return []
    scores = run_iglm_score(
        IgLMScoringInput(
            sequences=[seq.sequence for (seq,) in input_sequences],
            chains=[config.chain],
            species=[config.species],
        ),
        IgLMScoringConfig(model_checkpoint=config.model_checkpoint, batch_size=config.batch_size, device=config.device),
    ).scores
    return causal_lm_outputs(
        scores, prefix="iglm", score_mode=config.score_mode, model_checkpoint=config.model_checkpoint
    )


# Intentional exception: scores are the raw LM objective.
iglm_perplexity_constraint._constraint_allow_raw_scores = True  # type: ignore[attr-defined]
