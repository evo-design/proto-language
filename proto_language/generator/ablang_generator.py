"""AbLang generator for antibody sequence mutation via masked-residue resampling.

Provides ``AbLangGenerator``, a starting-sequence (mutation) generator that masks a subset
of positions in an existing antibody sequence and refills them from the AbLang antibody
masked language model through ``ablang-sample``. Length is preserved. As in the
``ablang-perplexity`` constraint, the whole segment is a heavy-only chain (VHH /
nanobody) unless ``heavy_slice`` and ``light_slice`` mark VH and VL inside it, in which
case both are refilled together by the paired AbLang2 model and residues outside the
slices (e.g. an scFv linker) are never masked.

Examples:
    >>> from proto_language.core import Segment
    >>> from proto_language.generator import AbLangGenerator, AbLangGeneratorConfig
    >>> from proto_tools.transforms.masking import RandomMaskingStrategy
    >>> gen = AbLangGenerator(AbLangGeneratorConfig(masking_strategy=RandomMaskingStrategy(num_mutations=3)))
    >>> gen.assign(Segment(sequence="EVQLVESGGGLVQPGGSLRLSCAAS", sequence_type="protein"))
    >>> gen.input_type.value  # 'starting_sequence'
"""

from collections.abc import Iterable
from typing import final

from proto_tools.entities.antibody import Antibody
from proto_tools.tools.masked_models.ablang import (
    AbLangSampleConfig,
    AbLangSampleInput,
    run_ablang_sample,
)
from proto_tools.transforms.masking import RandomMaskingStrategy
from proto_tools.utils import AminoAcid
from pydantic import model_validator

from proto_language.core import Generator, GeneratorInputType, Segment
from proto_language.generator.generator_registry import generator
from proto_language.utils.base import BaseConfig, ConfigField


class AbLangGeneratorConfig(BaseConfig):
    """Configuration object for AbLangGenerator.

    Sampling defaults follow ``AbLangSampleConfig`` in proto-tools
    (``proto_tools/tools/masked_models/ablang/ablang_sample.py``). AbLang picks its
    checkpoint from the chains it receives: heavy-only input runs ``ablang1-heavy`` and
    paired input runs ``ablang2-paired``.

    Attributes:
        masking_strategy (RandomMaskingStrategy): Which positions to resample, counted over
            the segment. ``num_mutations`` sets an exact count, ``mask_fraction`` a fraction
            (default: random 30%), and ``fixed_positions`` (1-indexed) pins residues that must
            survive. Positions are chosen uniformly: ``ablang-sample`` has no model-scored
            masking.
        temperature (float): Softmax temperature for the refilled residues. ``0`` is greedy
            argmax (AbLang's ``restore``); ``1`` samples the unscaled distribution. Default: 1.0.
        heavy_slice (tuple[int, int] | None): Half-open ``(start, end)`` of VH within the
            segment; set together with ``light_slice`` for paired (scFv) sampling, the same
            values as ``ablang-perplexity``'s. Leave both ``None`` for heavy-only input.
        light_slice (tuple[int, int] | None): Half-open ``(start, end)`` of VL within the
            segment; set together with ``heavy_slice``.
        excluded_amino_acids (list[AminoAcid] | None): Residues never sampled at masked
            positions (e.g. ``["C"]``).
        device (str): GPU device to run AbLang on, e.g. ``"cuda"`` or ``"cuda:0"``.
        batch_size (int): Sequences per AbLang forward pass. Default: ``1``.
    """

    masking_strategy: RandomMaskingStrategy = ConfigField(
        default_factory=RandomMaskingStrategy,
        title="Masking Strategy",
        description="Which positions to resample (random selection). Default: random 30%.",
    )
    temperature: float = ConfigField(
        default=1.0,
        ge=0.0,
        title="Temperature",
        description="Sampling temperature for refilled residues; 0 is greedy argmax.",
    )
    heavy_slice: tuple[int, int] | None = ConfigField(
        default=None,
        title="Heavy Chain Slice",
        description="VH region (start, end) within the segment; set with light_slice for paired sampling.",
    )
    light_slice: tuple[int, int] | None = ConfigField(
        default=None,
        title="Light Chain Slice",
        description="VL region (start, end) within the segment; set with heavy_slice for paired sampling.",
    )
    excluded_amino_acids: list[AminoAcid] | None = ConfigField(
        default=None,
        title="Excluded Amino Acids",
        description="Single-letter codes never sampled at masked positions (e.g. ['C'] to forbid cysteine).",
        examples=[["C"]],
    )

    # Advanced parameters
    device: str = ConfigField(
        default="cuda",
        title="Device",
        description="GPU device to run AbLang on (e.g. 'cuda' or 'cuda:0').",
    )
    batch_size: int = ConfigField(
        default=1,
        ge=1,
        title="Batch Size",
        description="Number of sequences to process simultaneously on GPU",
    )

    @model_validator(mode="after")
    def _validate_slices(self) -> "AbLangGeneratorConfig":
        """Slices must be both set or both omitted, non-empty, and non-overlapping."""
        heavy, light = self.heavy_slice, self.light_slice
        if (heavy is None) != (light is None):
            raise ValueError("heavy_slice and light_slice must be set together (both None for heavy-only input).")
        if heavy is None or light is None:
            return self
        for name, (start, end) in (("heavy_slice", heavy), ("light_slice", light)):
            if start < 0 or end <= start:
                raise ValueError(f"{name}={(start, end)} must be a non-empty range with start >= 0 and end > start.")
        if heavy[0] < light[1] and light[0] < heavy[1]:
            raise ValueError(f"heavy_slice {heavy} overlaps light_slice {light}.")
        return self


@generator(
    key="ablang",
    label="AbLang Antibody Language Model",
    config=AbLangGeneratorConfig,
    description="AbLang antibody masked language model for local antibody sequence mutation/refinement",
    uses_gpu=True,
    tools_called=["ablang-sample"],
    supported_sequence_types=["protein"],
)
@final
class AbLangGenerator(Generator):
    """Antibody sequence mutation generator using the AbLang masked language model.

    Masks positions of every proposal with the masking strategy and refills them from
    AbLang. The generator applies the mask itself, because ``ablang-sample`` takes
    pre-masked sequences (``_`` at positions to restore) rather than a strategy; it uses one
    seed per call for both the mask and the tool, as ESM2's sampling tool does internally.

    Attributes:
        masking_strategy (RandomMaskingStrategy): Strategy for selecting positions to resample.
        temperature (float): Sampling temperature; 0 is greedy.
        heavy_slice (tuple[int, int] | None): VH region for paired sampling.
        light_slice (tuple[int, int] | None): VL region for paired sampling.
        excluded_amino_acids (list[str] | None): Residues never sampled.
        batch_size (int): Sequences per AbLang forward pass.

    Examples:
        >>> from proto_language.core import Segment
        >>> from proto_language.generator import AbLangGenerator, AbLangGeneratorConfig
        >>> from proto_tools.transforms.masking import RandomMaskingStrategy
        >>> heavy = (  # 1JPT heavy chain
        ...     "EVQLVESGGGLVQPGGSLRLSCAASGFNIKEYYMHWVRQAPGKGLEWVGLIDPEQGNTIYDPKFQDRATIS"
        ...     "ADNSKNTAYLQMNSLRAEDTAVYYCARDTAAYFDYWGQGTLVTVS"
        ... )
        >>> gen = AbLangGenerator(AbLangGeneratorConfig(masking_strategy=RandomMaskingStrategy(num_mutations=5)))
        >>> gen.assign(Segment(sequence=heavy, sequence_type="protein"))
        >>> gen.sample()  # 5 random positions refilled by AbLang's heavy-chain model
    """

    input_type = GeneratorInputType.STARTING_SEQUENCE

    def __init__(self, config: AbLangGeneratorConfig) -> None:
        """Initialize the AbLang generator from config.

        Args:
            config (AbLangGeneratorConfig): Generator configuration.
        """
        super().__init__()
        self.config = config
        self.masking_strategy = config.masking_strategy
        self.temperature = config.temperature
        self.heavy_slice = config.heavy_slice
        self.light_slice = config.light_slice
        self.excluded_amino_acids = config.excluded_amino_acids
        self.device = config.device
        self.batch_size = config.batch_size

    def assign(self, segments: Segment | Iterable[Segment]) -> None:
        """Assign the segment and, in paired mode, pin every residue outside VH and VL.

        Args:
            segments (Segment | Iterable[Segment]): Segment (or tied segments) to mutate.

        Raises:
            ValueError: If a slice ends past the segment's length.
        """
        super().assign(segments)
        if self.heavy_slice is None or self.light_slice is None:
            return
        length = self.segment.sequence_length
        if max(self.heavy_slice[1], self.light_slice[1]) > length:
            raise ValueError(
                f"slices (heavy={self.heavy_slice}, light={self.light_slice}) extend past segment "
                f"{self.segment.label or 'unlabeled'!r} (length {length})."
            )
        in_chains = set(range(*self.heavy_slice)) | set(range(*self.light_slice))
        outside = {index + 1 for index in range(length) if index not in in_chains}
        fixed = sorted(set(self.config.masking_strategy.fixed_positions or ()) | outside)
        self.masking_strategy = self.config.masking_strategy.model_copy(update={"fixed_positions": fixed or None})

    def _sample(self) -> None:
        """Mask and refill every proposal sequence in the assigned segment.

        Raises:
            ValueError: If AbLang returns a chain whose length differs from its input.
        """
        self._validate_generator()
        seed = self._next_seed()
        sequences = [proposal.sequence for proposal in self.segment.proposal_sequences]
        masked = self.masking_strategy.mask(sequences, seed=seed)
        if self.heavy_slice is None or self.light_slice is None:
            antibodies = [Antibody(heavy_chain=sequence) for sequence in masked]
        else:
            antibodies = [
                Antibody(heavy_chain=sequence[slice(*self.heavy_slice)], light_chain=sequence[slice(*self.light_slice)])
                for sequence in masked
            ]

        output = run_ablang_sample(
            AbLangSampleInput(antibodies=antibodies),
            AbLangSampleConfig(
                temperature=self.temperature,
                excluded_amino_acids=self.excluded_amino_acids,
                device=self.device,
                batch_size=self.batch_size,
                verbose=False,
                seed=seed,
            ),
        )

        for proposal, original, restored in zip(
            self.segment.proposal_sequences, sequences, output.sequences, strict=True
        ):
            proposal.sequence = self._splice(original, restored)

    def _splice(self, original: str, restored: str) -> str:
        """Write AbLang's restored chain(s) back over the proposal's chain region(s)."""
        if self.heavy_slice is None or self.light_slice is None:
            chains = [(slice(0, len(original)), restored)]
        else:
            heavy, light = restored.split("|")
            chains = [(slice(*self.heavy_slice), heavy), (slice(*self.light_slice), light)]
        residues = list(original)
        for region, chain in chains:
            expected = len(residues[region])
            if len(chain) != expected:
                raise ValueError(
                    f"ablang-sample returned a {len(chain)}-residue chain for a {expected}-residue input; "
                    "the generator only supports length-preserving restoration."
                )
            residues[region] = chain
        return "".join(residues)
