"""IgLM generators for antibody chain generation and span re-design.

Provides two generators over the IgLM antibody language model, both conditioned on a
chain-type token (heavy/light) and a species token:

- ``IgLMGenerator`` (``iglm``, prompt input) continues an N-terminal prefix into a full
  chain through ``iglm-sample``.
- ``IgLMInfillGenerator`` (``iglm-infill``, starting-sequence input) re-designs one span
  of an existing chain, typically a CDR loop, through ``iglm-infill``.

They are separate generators because the two tools consume different inputs (a prompt
versus a parent sequence and span), which map to different ``GeneratorInputType`` values
that the program validator checks per generator class. IgLM picks each chain's length
itself, ending at its own terminator, and the span IgLM writes need not keep the
original span's length. Score the output with the ``iglm-perplexity`` constraint under
the same chain and species.

Examples:
    >>> from proto_language.core import Segment
    >>> from proto_language.generator import IgLMGenerator, IgLMGeneratorConfig
    >>> gen = IgLMGenerator(IgLMGeneratorConfig(prompts="EVQ", chain="heavy", species="human"))
    >>> gen.assign(Segment(length=110, sequence_type="protein"))
    >>> gen.input_type.value  # 'prompt'
"""

from collections.abc import Iterable
from typing import Any, final

from proto_tools.tools.causal_models.iglm import (
    IGLM_MODEL_CHECKPOINTS,
    IgLMChain,
    IgLMInfillConfig,
    IgLMInfillInput,
    IgLMSampleConfig,
    IgLMSampleInput,
    IgLMSpan,
    IgLMSpecies,
    run_iglm_infill,
    run_iglm_sample,
)
from proto_tools.tools.causal_models.iglm.shared_data_models import IGLM_DEFAULT_MAX_LENGTH, IGLM_MAX_CONTEXT
from pydantic import field_validator

from proto_language.core import Generator, GeneratorInputType, Segment
from proto_language.generator.generator_registry import generator
from proto_language.utils.base import BaseConfig, ConfigField


class _IgLMGenerationFields(BaseConfig):
    """Fields shared by the IgLM generator configs.

    Defaults follow ``IgLMGenerationConfig`` in proto-tools
    (``proto_tools/tools/causal_models/iglm/shared_data_models.py``), except ``batch_size``,
    which starts at 1 as for every proto-language generator.

    Attributes:
        model_checkpoint (IGLM_MODEL_CHECKPOINTS): ``"IgLM"`` (13M parameters, the paper's
            model) or ``"IgLM-S"`` (1.4M parameters).
        chain (IgLMChain): Chain-type conditioning token, ``"heavy"`` or ``"light"``.
        species (IgLMSpecies): Species-of-origin conditioning token.
        temperature (float): Softmax temperature; lower is more conservative.
        top_p (float): Nucleus sampling cutoff in (0, 1].
        max_length (int): IgLM token budget per generation, counting its conditioning and
            format tokens (at most 512). A candidate that runs out of budget is discarded,
            so too small a value fails with IgLM's "yielded only N of M" error.
        batch_size (int): Candidate sequences IgLM draws per forward pass. The generators ask
            for one sequence per proposal, so IgLM draws at most two per pass and raising this
            only helps when candidates are rejected.
        device (str): Device to run IgLM on, e.g. ``"cuda"`` or ``"cuda:0"``.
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

    # Advanced parameters
    temperature: float = ConfigField(
        default=1.0,
        gt=0.0,
        title="Temperature",
        description="Sharpness of sampling. Below 1 favors high-probability residues; above 1 adds diversity.",
    )
    top_p: float = ConfigField(
        default=1.0,
        gt=0.0,
        le=1.0,
        title="Top-p",
        description="Nucleus sampling cumulative probability cutoff. 1.0 disables nucleus sampling.",
    )
    max_length: int = ConfigField(
        default=IGLM_DEFAULT_MAX_LENGTH,
        ge=1,
        le=IGLM_MAX_CONTEXT,
        title="Max Length",
        description="IgLM token budget per generation, including conditioning and format tokens.",
    )
    batch_size: int = ConfigField(
        default=1,
        ge=1,
        title="Batch Size",
        description="Candidate sequences IgLM draws per GPU forward pass",
    )
    device: str = ConfigField(
        default="cuda",
        title="Device",
        description="GPU device to run IgLM on (e.g. 'cuda' or 'cuda:0').",
    )


class IgLMGeneratorConfig(_IgLMGenerationFields):
    """Configuration object for IgLMGenerator.

    Attributes:
        prompts (list[str]): N-terminal prefix(es) to continue. A single string is converted
            to a one-element list. The default ``[""]`` generates from the chain and species
            tokens alone.
        prepend_prompt (bool): Whether the prompt is part of the returned sequence.
        model_checkpoint (IGLM_MODEL_CHECKPOINTS): IgLM weights variant.
        chain (IgLMChain): Chain-type conditioning token.
        species (IgLMSpecies): Species-of-origin conditioning token.
        temperature (float): Softmax temperature.
        top_p (float): Nucleus sampling cutoff.
        max_length (int): IgLM token budget per generation.
        batch_size (int): Candidate sequences per forward pass.
        device (str): Device to run IgLM on.
    """

    prompts: list[str] = ConfigField(
        default_factory=lambda: [""],
        title="Prompts",
        description="N-terminal prefixes to continue; an empty string generates from conditioning alone",
    )
    prepend_prompt: bool = ConfigField(
        default=True,
        title="Prepend Prompt",
        description="Whether to prepend prompt to generation",
    )

    @field_validator("prompts", mode="before")
    @classmethod
    def normalize_prompts(cls, v: Any) -> Any:
        """Convert single string to list for consistent internal handling."""
        return [v] if isinstance(v, str) else v


class IgLMInfillGeneratorConfig(_IgLMGenerationFields):
    """Configuration object for IgLMInfillGenerator.

    Attributes:
        span (IgLMSpan): Residues to re-design, 1-indexed and inclusive at both ends, in the
            coordinates of the segment's starting sequence (``IgLMSpan(start=99, end=106)``
            covers residues 99-106).
        model_checkpoint (IGLM_MODEL_CHECKPOINTS): IgLM weights variant.
        chain (IgLMChain): Chain-type conditioning token.
        species (IgLMSpecies): Species-of-origin conditioning token.
        temperature (float): Softmax temperature.
        top_p (float): Nucleus sampling cutoff.
        max_length (int): IgLM token budget per generation, including the masked parent.
        batch_size (int): Candidate sequences per forward pass.
        device (str): Device to run IgLM on.
    """

    span: IgLMSpan = ConfigField(
        title="Span",
        description="Residues to re-design (1-indexed, inclusive) in the segment's starting sequence",
    )


def _replicate(values: list[str], count: int) -> list[str]:
    """Match a value list to ``count`` proposals, replicating a single value."""
    if len(values) == count:
        return values
    if len(values) == 1:
        return values * count
    raise ValueError(f"Expected 1 or {count} prompts, got {len(values)}")


@generator(
    key="iglm",
    label="IgLM Antibody Language Model",
    config=IgLMGeneratorConfig,
    description="IgLM antibody language model for full-length chain generation from a prompt",
    uses_gpu=True,
    tools_called=["iglm-sample"],
    supported_sequence_types=["protein"],
)
@final
class IgLMGenerator(Generator):
    """Antibody chain generator using IgLM full-length sampling.

    Each proposal gets one prompt (a single prompt is replicated across proposals) and is
    overwritten with one IgLM chain continuing it under the configured chain and species
    tokens. IgLM chooses the chain length; the segment's length is not a budget, only the
    length below which the generator base class warns that a chain came out short.

    Attributes:
        prompts (list[str]): N-terminal prefixes.
        prepend_prompt (bool): Whether the prompt is kept in the output.
        model_checkpoint (str): IgLM weights variant.
        chain (str): Chain-type conditioning token.
        species (str): Species-of-origin conditioning token.
        temperature (float): Sampling temperature.
        top_p (float): Nucleus sampling cutoff.
        max_length (int): IgLM token budget per generation.
        batch_size (int): Candidate sequences per forward pass.

    Examples:
        >>> from proto_language.core import Segment
        >>> from proto_language.generator import IgLMGenerator, IgLMGeneratorConfig
        >>> gen = IgLMGenerator(IgLMGeneratorConfig(prompts="QVQ", chain="heavy", species="camel"))
        >>> segment = Segment(length=110, sequence_type="protein")
        >>> gen.assign(segment)
        >>> gen.sample()  # one camel heavy chain starting QVQ per proposal
    """

    input_type = GeneratorInputType.PROMPT

    def __init__(self, config: IgLMGeneratorConfig) -> None:
        """Initialize the IgLM generator from config.

        Args:
            config (IgLMGeneratorConfig): Generator configuration.
        """
        super().__init__()
        self.config = config
        self.prompts = config.prompts
        self.prepend_prompt = config.prepend_prompt
        self.model_checkpoint = config.model_checkpoint
        self.chain = config.chain
        self.species = config.species
        self.temperature = config.temperature
        self.top_p = config.top_p
        self.max_length = config.max_length
        self.batch_size = config.batch_size
        self.device = config.device

    def _sample(self, prompts: list[str] | None = None) -> None:
        """Generate one antibody chain per proposal with IgLM.

        Args:
            prompts (list[str] | None): Optional prompts overriding ``self.prompts``, one per
                proposal (supplied by ``CyclingOptimizer``).
        """
        self._validate_generator()
        sampling_prompts = (
            prompts if prompts is not None else _replicate(self.prompts, len(self.segment.proposal_sequences))
        )

        output = run_iglm_sample(
            IgLMSampleInput(prompts=sampling_prompts, chains=[self.chain], species=[self.species]),
            IgLMSampleConfig(
                model_checkpoint=self.model_checkpoint,
                num_sequences_per_input=1,
                temperature=self.temperature,
                top_p=self.top_p,
                max_length=self.max_length,
                prepend_prompt=self.prepend_prompt,
                batch_size=self.batch_size,
                device=self.device,
                verbose=False,
                seed=self._next_seed(),
            ),
        )

        for proposal, bundle in zip(self.segment.proposal_sequences, output.results, strict=True):
            (proposal.sequence,) = bundle.sequences


@generator(
    key="iglm-infill",
    label="IgLM Antibody Span Re-design",
    config=IgLMInfillGeneratorConfig,
    description="IgLM antibody language model for re-designing one span (e.g. a CDR) of an existing chain",
    uses_gpu=True,
    tools_called=["iglm-infill"],
    supported_sequence_types=["protein"],
)
@final
class IgLMInfillGenerator(Generator):
    """Antibody span re-design generator using IgLM infilling.

    Replaces the configured span of every proposal with residues IgLM writes conditioned
    on the rest of the chain and the chain and species tokens. IgLM picks the new span's
    length, so proposals can grow or shrink. The span is given in the coordinates of the
    segment's starting sequence and is tracked across calls: everything after the span is
    preserved, so its current end is ``len(proposal) - (segment_length - span.end)``. That
    holds as long as the starting sequences have the segment's length and no other
    generator on the segment changes their length.

    Per-proposal diagnostics go to ``proposal._generator_metadata["iglm-infill"]``:
    ``infilled_residues`` (what IgLM wrote) and ``span`` (``(start, end)``, 1-indexed and
    inclusive, where it now sits).

    Attributes:
        span (IgLMSpan): Span to re-design, in the starting sequence's coordinates.
        model_checkpoint (str): IgLM weights variant.
        chain (str): Chain-type conditioning token.
        species (str): Species-of-origin conditioning token.
        temperature (float): Sampling temperature.
        top_p (float): Nucleus sampling cutoff.
        max_length (int): IgLM token budget per generation.
        batch_size (int): Candidate sequences per forward pass.

    Examples:
        >>> from proto_language.core import Segment
        >>> from proto_language.generator import IgLMInfillGenerator, IgLMInfillGeneratorConfig
        >>> heavy = (  # 1JPT heavy chain; residues 99-106 are its CDR H3 (DTAAYFDY)
        ...     "EVQLVESGGGLVQPGGSLRLSCAASGFNIKEYYMHWVRQAPGKGLEWVGLIDPEQGNTIYDPKFQDRATIS"
        ...     "ADNSKNTAYLQMNSLRAEDTAVYYCARDTAAYFDYWGQGTLVTVS"
        ... )
        >>> gen = IgLMInfillGenerator(IgLMInfillGeneratorConfig(span={"start": 99, "end": 106}))
        >>> gen.assign(Segment(sequence=heavy, sequence_type="protein"))
        >>> gen.sample()  # CDR H3 re-designed in every proposal; framework kept
    """

    input_type = GeneratorInputType.STARTING_SEQUENCE

    def __init__(self, config: IgLMInfillGeneratorConfig) -> None:
        """Initialize the IgLM infill generator from config.

        Args:
            config (IgLMInfillGeneratorConfig): Generator configuration.
        """
        super().__init__()
        self.config = config
        self.span = config.span
        self.model_checkpoint = config.model_checkpoint
        self.chain = config.chain
        self.species = config.species
        self.temperature = config.temperature
        self.top_p = config.top_p
        self.max_length = config.max_length
        self.batch_size = config.batch_size
        self.device = config.device

    def assign(self, segments: Segment | Iterable[Segment]) -> None:
        """Assign the segment and check the span fits inside it.

        Args:
            segments (Segment | Iterable[Segment]): Segment (or tied segments) to re-design.

        Raises:
            ValueError: If the span ends past the segment's length.
        """
        super().assign(segments)
        if self.span.end > self.segment.sequence_length:
            raise ValueError(
                f"iglm-infill span {self.span.start}-{self.span.end} ends past segment "
                f"{self.segment.label or 'unlabeled'!r} (length {self.segment.sequence_length})."
            )

    def _sample(self) -> None:
        """Re-design the span of every proposal with IgLM.

        Raises:
            ValueError: If a proposal is too short to hold the span's flanks, which means
                another generator changed the segment's length.
        """
        self._validate_generator()
        suffix_length = self.segment.sequence_length - self.span.end
        sequences = [proposal.sequence for proposal in self.segment.proposal_sequences]
        spans = []
        for index, sequence in enumerate(sequences):
            current_end = len(sequence) - suffix_length
            if current_end < self.span.start:
                raise ValueError(
                    f"iglm-infill: proposal {index} has length {len(sequence)}, too short for a span starting "
                    f"at {self.span.start} followed by the {suffix_length} preserved residues; only this "
                    "generator may change the segment's length."
                )
            spans.append(IgLMSpan(start=self.span.start, end=current_end))

        output = run_iglm_infill(
            IgLMInfillInput(sequences=sequences, spans=spans, chains=[self.chain], species=[self.species]),
            IgLMInfillConfig(
                model_checkpoint=self.model_checkpoint,
                num_sequences_per_input=1,
                temperature=self.temperature,
                top_p=self.top_p,
                max_length=self.max_length,
                batch_size=self.batch_size,
                device=self.device,
                verbose=False,
                seed=self._next_seed(),
            ),
        )

        key = self._spec.key
        for proposal, bundle in zip(self.segment.proposal_sequences, output.results, strict=True):
            (proposal.sequence,) = bundle.sequences
            (residues,) = bundle.infilled_residues
            (new_span,) = bundle.spans
            proposal._generator_metadata[key] = {
                "infilled_residues": residues,
                "span": (new_span.start, new_span.end),
            }
