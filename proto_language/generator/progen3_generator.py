"""ProGen3 generator for protein sequence generation.

Provides ``ProGen3Generator``, an autoregressive (prompt) generator that extends each
prompt with the ProGen3 mixture-of-experts protein language model through
``progen3-sample``. ProGen3 generates in either direction: ``"forward"`` grows the
prompt toward the C-terminus, ``"reverse"`` treats the prompt as a C-terminal fragment
and grows it toward the N-terminus. Prompts are plain residues; the tool adds the
direction token. Score the output with the ``progen-perplexity`` constraint on a
``progen3-...`` checkpoint.

Examples:
    >>> from proto_language.core import Segment
    >>> from proto_language.generator import ProGen3Generator, ProGen3GeneratorConfig
    >>> gen = ProGen3Generator(ProGen3GeneratorConfig(prompts="MKTL", model_checkpoint="progen3-112m"))
    >>> gen.assign(Segment(length=60, sequence_type="protein"))
    >>> gen.input_type.value  # 'prompt'
"""

import logging
from typing import Any, final

from proto_tools.tools.causal_models.progen3.progen3_sample import (
    PROGEN3_DIRECTION,
    PROGEN3_MODEL_CHECKPOINTS,
    ProGen3SampleConfig,
    ProGen3SampleInput,
    run_progen3_sample,
)
from pydantic import field_validator, model_validator

from proto_language.core import Generator, GeneratorInputType
from proto_language.generator.generator_registry import generator
from proto_language.utils.base import BaseConfig, ConfigField

logger = logging.getLogger(__name__)


class ProGen3GeneratorConfig(BaseConfig):
    """Configuration object for ProGen3Generator.

    Sampling defaults follow ``ProGen3SampleConfig`` in proto-tools
    (``proto_tools/tools/causal_models/progen3/progen3_sample.py``). The number of new
    residues is derived from the assigned segment's length, as for ``ProGen2Generator``.

    Attributes:
        prompts (list[str]): Prompt sequence(s), given N→C as plain amino acids. A single
            string is converted to a one-element list; all prompts must have the same
            length. An empty string generates unconditionally. Do not add ProGen2's ``1``/``2``
            tokens: the tool prepends ProGen3's direction token itself.
        model_checkpoint (PROGEN3_MODEL_CHECKPOINTS): ProGen3 checkpoint, from
            ``"progen3-112m"`` (fastest) to ``"progen3-3b"``. Default: ``"progen3-762m"``.
        direction (PROGEN3_DIRECTION): ``"forward"`` extends the prompt toward the
            C-terminus; ``"reverse"`` treats it as a C-terminal fragment and extends it toward
            the N-terminus. Output is always returned N→C. Default: ``"forward"``.
        local_path (str | None): Local weights directory overriding the default download.
        device (str): GPU device to run ProGen3 on, e.g. ``"cuda"`` or ``"cuda:0"``. ProGen3
            cannot run on CPU.
        temperature (float): Softmax temperature; lower is more deterministic. Default: 0.2.
        top_p (float): Nucleus sampling cutoff in (0, 1]. Default: 0.95.
        min_new_tokens (int): Fewest new residues before ProGen3 may stop. Set it to the
            segment length minus the prompt length to force full-length output. Default: 1.
        prepend_prompt (bool): Whether the prompt is part of the returned sequence. When
            ``True`` the generator asks for ``segment_length - prompt_length`` new residues;
            when ``False``, for ``segment_length``. Default: ``True``.
        batch_size (int): Same-length prompts per GPU forward pass. Default: ``1``.
        verbose (bool): Whether the tool logs generation progress.

    Note:
        ProGen3 may emit its end token before the segment is full, so outputs can be shorter
        than the segment (the generator base class logs a warning when they are); raise
        ``min_new_tokens`` to prevent that. A generation that runs out of budget is trimmed to
        it, since ``progen3-sample`` can return up to two residues more than ``max_new_tokens``.
    """

    prompts: list[str] = ConfigField(
        title="Prompts",
        description="Prompt sequences (plain residues, N to C) for protein generation",
    )
    model_checkpoint: PROGEN3_MODEL_CHECKPOINTS = ConfigField(
        default="progen3-762m",
        title="Model Checkpoint",
        description="ProGen3 model variant to load (e.g. progen3-762m).",
    )
    direction: PROGEN3_DIRECTION = ConfigField(
        default="forward",
        title="Direction",
        description="'forward' extends the prompt toward the C-terminus; 'reverse' toward the N-terminus.",
    )

    # Advanced parameters
    local_path: str | None = ConfigField(
        default=None,
        title="Local Model Path",
        description="Path to local model weights",
    )
    device: str = ConfigField(
        default="cuda",
        title="Device",
        description="GPU device to run ProGen3 on (e.g. 'cuda' or 'cuda:0').",
    )
    temperature: float = ConfigField(
        default=0.2,
        gt=0.0,
        title="Temperature",
        description="Sharpness of sampling. Below 1 favors high-probability tokens; above 1 increases diversity.",
    )
    top_p: float = ConfigField(
        default=0.95,
        gt=0.0,
        le=1.0,
        title="Top-p",
        description="Nucleus sampling cumulative probability cutoff. 1.0 disables nucleus sampling.",
    )
    min_new_tokens: int = ConfigField(
        default=1,
        ge=1,
        title="Min New Tokens",
        description="Fewest new residues before ProGen3 may stop; raise it to force full-length output.",
    )
    prepend_prompt: bool = ConfigField(
        default=True,
        title="Prepend Prompt",
        description="Whether to prepend prompt to generation",
    )
    batch_size: int = ConfigField(
        default=1,
        ge=1,
        title="Batch Size",
        description="Number of sequences to process simultaneously on GPU",
    )
    verbose: bool = ConfigField(
        default=False,
        title="Verbose",
        description="Whether to print verbose output",
    )

    @field_validator("prompts", mode="before")
    @classmethod
    def normalize_prompts(cls, v: Any) -> Any:
        """Convert single string to list for consistent internal handling."""
        return [v] if isinstance(v, str) else v

    @field_validator("prompts")
    @classmethod
    def reject_direction_tokens(cls, v: list[str]) -> list[str]:
        """Reject ProGen2-style ``1``/``2`` tokens, which the ProGen3 tool adds itself."""
        for prompt in v:
            if "1" in prompt or "2" in prompt:
                raise ValueError(
                    f"ProGen3 prompts are plain residues; {prompt!r} contains a '1'/'2' token. "
                    "progen3-sample prepends the direction token itself, so drop it."
                )
        return v

    @model_validator(mode="after")
    def validate_prompts_length(self) -> "ProGen3GeneratorConfig":
        """Validate that all prompts have the same length."""
        if len({len(seq) for seq in self.prompts}) != 1:
            raise ValueError(f"All prompts must have same length, got: {[len(seq) for seq in self.prompts]}")
        return self


@generator(
    key="progen3",
    label="ProGen3 Protein Language Model",
    config=ProGen3GeneratorConfig,
    description="ProGen3 bidirectional autoregressive protein language model for protein sequence generation",
    uses_gpu=True,
    tools_called=["progen3-sample"],
    supported_sequence_types=["protein"],
)
@final
class ProGen3Generator(Generator):
    """Protein sequence generator using the ProGen3 autoregressive language model.

    Each proposal gets one prompt (a single prompt is replicated across proposals) and is
    overwritten with ProGen3's continuation. The new-residue budget fills the segment:
    ``segment_length - prompt_length`` when the prompt is kept, else ``segment_length``.
    ``BeamSearchOptimizer`` accepts it with ``direction="forward"``: beam search appends each
    step's residues to the C-terminal end of the beam, which reverse generation does not grow.

    Attributes:
        prompts (list[str]): Plain-residue prompts, N→C.
        model_checkpoint (str): ProGen3 checkpoint name.
        direction (str): ``"forward"`` or ``"reverse"`` generation.
        temperature (float): Sampling temperature.
        top_p (float): Nucleus sampling cutoff.
        min_new_tokens (int): Fewest new residues before stopping is allowed.
        prepend_prompt (bool): Whether the prompt is kept in the output.
        batch_size (int): Same-length prompts per GPU forward pass.

    Examples:
        >>> from proto_language.core import Segment
        >>> from proto_language.generator import ProGen3Generator, ProGen3GeneratorConfig
        >>> gen = ProGen3Generator(ProGen3GeneratorConfig(prompts="RYTE", direction="reverse"))
        >>> segment = Segment(length=80, sequence_type="protein")
        >>> gen.assign(segment)
        >>> gen.sample()  # up to 76 residues grown N-terminal of RYTE, returned N→C
    """

    input_type = GeneratorInputType.PROMPT

    def __init__(self, config: ProGen3GeneratorConfig) -> None:
        """Initialize ProGen3 generator from config.

        Args:
            config (ProGen3GeneratorConfig): Generator configuration.
        """
        super().__init__()
        self.config = config
        self.prompts = config.prompts
        self.model_checkpoint = config.model_checkpoint
        self.direction = config.direction
        self.local_path = config.local_path
        self.device = config.device
        self.temperature = config.temperature
        self.top_p = config.top_p
        self.min_new_tokens = config.min_new_tokens
        self.prepend_prompt = config.prepend_prompt
        self.batch_size = config.batch_size
        self.verbose = config.verbose

    def _sample(
        self,
        prompts: list[str] | None = None,
        prepend_prompt: bool | None = None,
        max_new_tokens: int | None = None,
        old_kv_cache: None = None,
    ) -> None:
        """Generate protein sequences using the ProGen3 tool.

        The overrides are what ``CyclingOptimizer`` (``prompts``) and ``BeamSearchOptimizer``
        (all four) pass; a direct ``sample()`` call uses the config.

        Args:
            prompts (list[str] | None): Optional prompts overriding ``self.prompts``, one per proposal.
            prepend_prompt (bool | None): Optional prepend_prompt override.
            max_new_tokens (int | None): Optional new-residue count; derived from segment length if None.
            old_kv_cache (None): Must be None; ProGen3 does not support KV caching.

        Raises:
            ValueError: If a KV cache is passed, the prompt leaves no room in the segment, or
                ``min_new_tokens`` exceeds the new-residue budget.
        """
        if old_kv_cache is not None:
            raise ValueError("ProGen3Generator does not support KV caching; use use_kv_caching=False")
        self._validate_generator()
        sampling_prompts = prompts if prompts is not None else self._replicate_prompts(self.prompts)
        prepend_prompt = prepend_prompt if prepend_prompt is not None else self.prepend_prompt
        if max_new_tokens is None:
            max_new_tokens = self._compute_max_new_tokens(len(sampling_prompts[0]), prepend_prompt)
        if self.min_new_tokens > max_new_tokens:
            raise ValueError(
                f"min_new_tokens ({self.min_new_tokens}) exceeds the {max_new_tokens} new residues "
                f"this call generates (segment length {self.segment.sequence_length})."
            )

        output = run_progen3_sample(
            ProGen3SampleInput(prompts=sampling_prompts),
            ProGen3SampleConfig(
                model_checkpoint=self.model_checkpoint,
                local_path=self.local_path,
                direction=self.direction,
                device=self.device,
                temperature=self.temperature,
                top_p=self.top_p,
                max_new_tokens=max_new_tokens,
                min_new_tokens=self.min_new_tokens,
                prepend_prompt=prepend_prompt,
                batch_size=self.batch_size,
                verbose=self.verbose,
                seed=self._next_seed(),
            ),
        )

        # progen3-sample lets generation run max_new_tokens + 2 tokens to leave room for ProGen3's
        # two terminators; a generation that never terminates comes back with up to 2 extra residues
        # (``_generate_batch`` in its standalone), so trim each to the budget at its growing end.
        limit = max_new_tokens + (len(sampling_prompts[0]) if prepend_prompt else 0)
        trimmed = 0
        for proposal, generated in zip(self.segment.proposal_sequences, output.sequences, strict=True):
            if len(generated) <= limit:
                proposal.sequence = generated
                continue
            trimmed += 1
            proposal.sequence = generated[:limit] if self.direction == "forward" else generated[-limit:]
        if trimmed:
            logger.debug("ProGen3Generator: trimmed %d sequence(s) that ran past %d residues", trimmed, limit)

    def _replicate_prompts(self, prompts: list[str]) -> list[str]:
        """Match prompt count to proposal count, replicating single prompts."""
        num_proposals = len(self.segment.proposal_sequences)
        if len(prompts) == num_proposals:
            return prompts
        if len(prompts) == 1:
            return prompts * num_proposals
        raise ValueError(f"Expected 1 or {num_proposals} prompts, got {len(prompts)}")

    def _compute_max_new_tokens(self, prompt_length: int, prepend_prompt: bool) -> int:
        """New residues that fill the segment: ``segment_length - prompt_length`` when prepending, else the length."""
        segment_length = self.segment.sequence_length
        if prepend_prompt:
            if prompt_length >= segment_length:
                raise ValueError(
                    f"Prompt length ({prompt_length}) must be less than segment length ({segment_length}) "
                    "when prepend_prompt=True"
                )
            return segment_length - prompt_length
        return segment_length
