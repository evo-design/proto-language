"""De novo monomer design and motif scaffolding by chaining RFdiffusion3 and ProteinMPNN.

Two generators share one pipeline. Each ``sample()`` call diffuses single-chain backbones
with RFdiffusion3, then designs each backbone's sequence with ProteinMPNN and writes the
sequence and backbone onto the assigned segment's proposals:

- ``rfdiffusion-mpnn-monomer`` (``RFdiffusionMPNNMonomerGenerator``) diffuses unconditional
  backbones of the segment's length (RFdiffusion3 ``length``).
- ``rfdiffusion-mpnn-motif-scaffold`` (``RFdiffusionMPNNMotifScaffoldGenerator``) keeps the
  motif residues a contig names from an input structure (fixed coordinates and sequence,
  RFdiffusion3's defaults for contig residues), diffuses the designed segments around them,
  and holds the motif residues fixed while ProteinMPNN designs the rest.

Both are de-novo generators over a length-only segment, so they declare
``input_type = STARTING_SEQUENCE`` with ``allows_empty_starting_sequence = True`` (registry
category ``mutation``), like the binder and homo-oligomer RFdiffusion3 generators.

Examples:
    >>> from proto_language.generator import (
    ...     RFdiffusionMPNNMotifScaffoldGenerator,
    ...     RFdiffusionMPNNMotifScaffoldGeneratorConfig,
    ... )
    >>> gen = RFdiffusionMPNNMotifScaffoldGenerator(
    ...     RFdiffusionMPNNMotifScaffoldGeneratorConfig(motif_structure="motif.pdb", contig="20,A36-55,25")
    ... )
    >>> gen.input_type.value  # 'starting_sequence'
"""

import re
from collections.abc import Iterable
from math import ceil
from typing import Any, final

from proto_tools import (
    InverseFoldingInput,
    InverseFoldingStructureInput,
    ProteinMPNNSampleConfig,
    RFdiffusion3Config,
    RFdiffusion3DesignSpec,
    RFdiffusion3Input,
    Structure,
    run_proteinmpnn_sample,
    run_rfdiffusion3,
)
from proto_tools.entities.structures import ChainSelection, ResidueSelection
from pydantic import field_validator

from proto_language.core import Generator, GeneratorInputType, Segment
from proto_language.generator.generator_registry import generator
from proto_language.utils.base import BaseConfig, ConfigField

# Contig segments (RFdiffusion3 grammar): an input-structure range such as "A36-55" or "A40",
# or a designed length such as "20" or "20-20".
_MOTIF_SEGMENT = re.compile(r"^([A-Za-z])(\d+)(?:-(\d+))?$")
_DESIGNED_SEGMENT = re.compile(r"^(\d+)(?:-(\d+))?$")


class RFdiffusionMPNNMonomerGeneratorConfig(BaseConfig):
    """Configuration object for RFdiffusionMPNNMonomerGenerator.

    The monomer length is the assigned segment's length. The generator sets ``n_batches``
    and ``seed`` on ``rfdiffusion3_config`` and ``seed`` on ``proteinmpnn_config``, and reads
    ``num_sequences_per_structure`` as the number of sequences designed per backbone.

    Attributes:
        rfdiffusion3_config (RFdiffusion3Config): Advanced RFdiffusion3 backbone settings
            (``n_batches`` and ``seed`` are managed by the generator).
        proteinmpnn_config (ProteinMPNNSampleConfig): Advanced ProteinMPNN settings;
            ``num_sequences_per_structure`` is the per-backbone count.
    """

    rfdiffusion3_config: RFdiffusion3Config = ConfigField(
        default_factory=RFdiffusion3Config,
        title="RFdiffusion3 Config",
        description="Advanced RFdiffusion3 backbone-generation configuration.",
    )
    proteinmpnn_config: ProteinMPNNSampleConfig = ConfigField(
        default_factory=ProteinMPNNSampleConfig,
        title="ProteinMPNN Config",
        description="Advanced ProteinMPNN sequence-design configuration.",
    )


class RFdiffusionMPNNMotifScaffoldGeneratorConfig(RFdiffusionMPNNMonomerGeneratorConfig):
    """Configuration object for RFdiffusionMPNNMotifScaffoldGenerator.

    ``contig`` lays out the single designed chain from N- to C-terminus: input-structure
    ranges (``"A36-55"``) are the motif, kept at their input coordinates and residue
    identities, and bare integers (``"20"``) are designed segments. Designed lengths must be
    fixed (``"20"`` or ``"20-20"``), because the contig's total length must equal the
    assigned segment's length; a range such as ``"10-30"`` is rejected.

    Attributes:
        motif_structure (Structure | str): Structure holding the motif residues (file path,
            PDB/CIF content, or ``Structure``). Contig ranges use its residue numbers.
        contig (str): Comma-separated single-chain contig, e.g. ``"20,A36-55,25"``.
        rfdiffusion3_config (RFdiffusion3Config): Advanced RFdiffusion3 backbone settings
            (``n_batches`` and ``seed`` are managed by the generator).
        proteinmpnn_config (ProteinMPNNSampleConfig): Advanced ProteinMPNN settings;
            ``num_sequences_per_structure`` is the per-backbone count.
    """

    motif_structure: Structure | str = ConfigField(
        title="Motif Structure",
        description="Structure holding the motif (file path, PDB/CIF content, or Structure).",
    )
    contig: str = ConfigField(
        title="Contig",
        description="Single-chain contig of motif ranges and fixed designed lengths, e.g. '20,A36-55,25'.",
    )

    @field_validator("contig", mode="after")
    @classmethod
    def _validate_contig(cls, v: str) -> str:
        """Normalize whitespace and require fixed-length segments and at least one motif range."""
        _parse_contig(v)
        return ",".join(token.strip() for token in v.split(","))


def _parse_contig(contig: str) -> list[tuple[str | None, int, int]]:
    """Split a single-chain contig into ``(chain, start, end)`` motif and ``(None, n, n)`` designed segments.

    Args:
        contig (str): Comma-separated contig, e.g. ``"20,A36-55,25"``.

    Returns:
        list[tuple[str | None, int, int]]: One entry per segment, in contig order.

    Raises:
        ValueError: If a segment is malformed, a designed length is a range, a motif range
            runs backwards, the contig contains a chain break, or it names no motif residues.
    """
    if "/" in contig:
        raise ValueError(f"contig {contig!r} has a chain break; motif scaffolding designs a single chain.")
    segments: list[tuple[str | None, int, int]] = []
    for raw in contig.split(","):
        token = raw.strip()
        if motif := _MOTIF_SEGMENT.match(token):
            start = int(motif.group(2))
            end = int(motif.group(3) or start)
            if end < start:
                raise ValueError(f"contig motif range {token!r} runs backwards.")
            segments.append((motif.group(1), start, end))
        elif designed := _DESIGNED_SEGMENT.match(token):
            low, high = int(designed.group(1)), int(designed.group(2) or designed.group(1))
            if low != high or low < 1:
                raise ValueError(
                    f"contig designed segment {token!r} must be one positive length: the total contig "
                    "length must equal the assigned segment's length."
                )
            segments.append((None, low, low))
        else:
            raise ValueError(f"contig segment {token!r} is neither a motif range ('A36-55') nor a length ('20').")
    if not any(chain is not None for chain, _, _ in segments):
        raise ValueError(f"contig {contig!r} names no motif residues; use rfdiffusion-mpnn-monomer instead.")
    return segments


class _RFdiffusionMPNNMonomerBase(Generator):
    """Shared RFdiffusion3 -> ProteinMPNN pipeline for single-chain designs.

    Subclasses choose the RFdiffusion3 spec and the positions held fixed through
    ``_design_spec`` and ``_motif``.

    Attributes:
        batch_size (int): Number of sequences to generate per batch (always 1; the backbone
            count is derived from the proposal count and ``num_sequences_per_structure``).

    Examples:
        >>> issubclass(RFdiffusionMPNNMonomerGenerator, _RFdiffusionMPNNMonomerBase)  # True
    """

    input_type = GeneratorInputType.STARTING_SEQUENCE
    allows_empty_starting_sequence = True
    batch_size: int = 1

    def __init__(self, config: RFdiffusionMPNNMonomerGeneratorConfig) -> None:
        """Initialize the generator.

        Args:
            config (RFdiffusionMPNNMonomerGeneratorConfig): Configuration object containing
                all generator parameters.
        """
        super().__init__()
        self.config = config
        self.rfdiffusion3_config = config.rfdiffusion3_config
        self.proteinmpnn_config = config.proteinmpnn_config

    def _design_spec(self, length: int) -> RFdiffusion3DesignSpec:
        """Return the RFdiffusion3 spec for one design of ``length`` residues.

        Args:
            length (int): Length of the designed chain (the segment length).

        Returns:
            RFdiffusion3DesignSpec: The spec sent to RFdiffusion3.
        """
        raise NotImplementedError

    def _motif(self) -> dict[int, str]:
        """Return the fixed residues of the designed chain as ``{1-indexed position: residue}``.

        Returns:
            dict[int, str]: Positions ProteinMPNN must keep and the residue each holds.
        """
        return {}

    def _preserve_structure_after_sample(self) -> bool:
        """Keep the RFdiffusion3 backbone written onto each proposal."""
        return True

    def _sample(self) -> None:
        """Diffuse backbones, design their sequences, and write them onto the proposals.

        Raises:
            RuntimeError: If a backbone is not one chain of the segment's length, if a motif
                residue is not where the contig puts it, or if the pipeline yields fewer
                designs than the number of proposals.
        """
        segment = self.segment
        length = segment.sequence_length
        num_proposals = segment.num_proposals
        # De novo: seed placeholders so the STARTING_SEQUENCE validator passes on a
        # length-only segment; the real sequence is designed below.
        if not any(seq.sequence for seq in segment.proposal_sequences):
            for seq in segment.proposal_sequences:
                seq.set_placeholder(length)
        self._validate_generator()

        spec = self._design_spec(length)
        motif = self._motif()

        # One ProteinMPNN run per backbone; n_batches fans out enough backbones within diffusion_batch_size.
        num_backbones = ceil(num_proposals / self.proteinmpnn_config.num_sequences_per_structure)
        n_batches = ceil(num_backbones / self.rfdiffusion3_config.diffusion_batch_size)
        rfd_config = self.rfdiffusion3_config.model_copy(update={"n_batches": n_batches, "seed": self._next_seed()})
        rfd_output = run_rfdiffusion3(inputs=RFdiffusion3Input(design_specs=[spec]), config=rfd_config)
        backbones = list(rfd_output.designed_structures[0])[:num_backbones]

        structure_inputs = [self._structure_input(backbone.structure, length, motif) for backbone in backbones]
        mpnn_config = self.proteinmpnn_config.model_copy(update={"seed": self._next_seed()})
        mpnn_output = run_proteinmpnn_sample(inputs=InverseFoldingInput(inputs=structure_inputs), config=mpnn_config)

        designs = [
            (backbone, design)
            for backbone, design_set in zip(backbones, mpnn_output.design_sets, strict=True)
            for design in design_set.complexes
        ]
        if len(designs) < num_proposals:
            raise RuntimeError(
                f"Monomer design produced {len(designs)} sequences, fewer than the {num_proposals} requested."
            )

        key = self._spec.key
        for proposal, (backbone, design) in zip(segment.proposal_sequences, designs[:num_proposals], strict=True):
            proposal.sequence = design.chains[0].sequence
            proposal.structure = backbone.structure
            metadata: dict[str, Any] = {
                "perplexity": design.metrics.get("perplexity"),
                "sequence_recovery": design.metrics.get("sequence_recovery"),
            }
            if motif:
                metadata["contig"] = spec.contig
                metadata["motif_positions"] = sorted(motif)
            proposal._generator_metadata[key] = metadata

    @staticmethod
    def _structure_input(backbone: Structure, length: int, motif: dict[int, str]) -> InverseFoldingStructureInput:
        """Check one RFdiffusion3 backbone and wrap it for ProteinMPNN with the motif fixed.

        Args:
            backbone (Structure): RFdiffusion3 backbone.
            length (int): Expected chain length (the segment length).
            motif (dict[int, str]): Fixed positions and residues, empty for a free design.

        Returns:
            InverseFoldingStructureInput: The backbone, its one chain, and the fixed positions.

        Raises:
            RuntimeError: If the backbone is not one chain of ``length`` residues, or a motif
                residue is not where the contig puts it.
        """
        chain_ids = backbone.get_chain_ids()
        if len(chain_ids) != 1:
            raise RuntimeError(f"RFdiffusion3 monomer backbone has {len(chain_ids)} chains {chain_ids}, expected 1.")
        (chain_id,) = chain_ids
        sequence = backbone.get_chain_sequence(chain_id)
        if len(sequence) != length:
            raise RuntimeError(f"RFdiffusion3 backbone has {len(sequence)} residues, expected the segment's {length}.")
        # RFdiffusion3 keeps contig residues' identities, so a mismatch means the motif moved.
        moved = {pos: (res, sequence[pos - 1]) for pos, res in motif.items() if sequence[pos - 1] != res}
        if moved:
            raise RuntimeError(f"RFdiffusion3 backbone does not hold the motif where the contig puts it: {moved}.")
        return InverseFoldingStructureInput(
            structure=backbone,
            chains_to_redesign=ChainSelection.model_validate([chain_id]),
            fixed_positions=ResidueSelection.model_validate({chain_id: sorted(motif)}) if motif else None,
        )


@generator(
    key="rfdiffusion-mpnn-monomer",
    label="RFdiffusion3 + ProteinMPNN Monomer Design",
    config=RFdiffusionMPNNMonomerGeneratorConfig,
    description="De novo monomer design: unconditional RFdiffusion3 backbones + ProteinMPNN sequences",
    uses_gpu=True,
    tools_called=["rfdiffusion3-design", "proteinmpnn-sample"],
    supported_sequence_types=["protein"],
)
@final
class RFdiffusionMPNNMonomerGenerator(_RFdiffusionMPNNMonomerBase):
    """De-novo monomer generator chaining unconditional RFdiffusion3 and ProteinMPNN.

    Each proposal gets a ProteinMPNN sequence and its RFdiffusion3 backbone as
    ``proposal.structure`` (whose residues carry RFdiffusion3's co-designed sequence, not
    the ProteinMPNN one, so structure-prediction constraints should re-fold
    ``proposal.sequence``).

    Attributes:
        batch_size (int): Number of sequences to generate per batch (always 1).

    Example:
        >>> from proto_language.core import Segment
        >>> gen = RFdiffusionMPNNMonomerGenerator(RFdiffusionMPNNMonomerGeneratorConfig())
        >>> gen.assign(Segment(length=70, sequence_type="protein"))
        >>> gen.sample()  # each proposal gets a 70-residue designed sequence and backbone
    """

    def _design_spec(self, length: int) -> RFdiffusion3DesignSpec:
        """Return an unconditional RFdiffusion3 spec of the segment's length.

        Args:
            length (int): Length of the designed chain (the segment length).

        Returns:
            RFdiffusion3DesignSpec: A ``length``-only spec.
        """
        return RFdiffusion3DesignSpec(length=str(length))


@generator(
    key="rfdiffusion-mpnn-motif-scaffold",
    label="RFdiffusion3 + ProteinMPNN Motif Scaffolding",
    config=RFdiffusionMPNNMotifScaffoldGeneratorConfig,
    description="Motif scaffolding: RFdiffusion3 backbones around a fixed motif + motif-fixed ProteinMPNN",
    uses_gpu=True,
    tools_called=["rfdiffusion3-design", "proteinmpnn-sample"],
    supported_sequence_types=["protein"],
)
@final
class RFdiffusionMPNNMotifScaffoldGenerator(_RFdiffusionMPNNMonomerBase):
    """Motif-scaffolding generator chaining motif-conditioned RFdiffusion3 and ProteinMPNN.

    RFdiffusion3 keeps the contig's motif residues at their input coordinates and residue
    identities and diffuses the designed segments; ProteinMPNN then designs every other
    position with the motif positions fixed. The motif's 1-indexed positions in the designed
    chain follow from the contig and are recorded in the proposal's generator metadata
    (``motif_positions``). The contig's total length must equal the segment length.

    Attributes:
        batch_size (int): Number of sequences to generate per batch (always 1).

    Example:
        >>> from proto_language.core import Segment
        >>> gen = RFdiffusionMPNNMotifScaffoldGenerator(
        ...     RFdiffusionMPNNMotifScaffoldGeneratorConfig(motif_structure="motif.pdb", contig="20,A36-55,25")
        ... )
        >>> gen.assign(Segment(length=65, sequence_type="protein"))  # 20 + 20 motif + 25
        >>> gen.sample()  # positions 21-40 keep the motif's residues
    """

    def __init__(self, config: RFdiffusionMPNNMotifScaffoldGeneratorConfig) -> None:
        """Initialize the motif-scaffolding generator.

        Args:
            config (RFdiffusionMPNNMotifScaffoldGeneratorConfig): Configuration object
                containing all generator parameters.
        """
        super().__init__(config)
        self.contig = config.contig
        # A staged upload, path, or content string arrives as str; materialize once.
        motif_structure = config.motif_structure
        self.motif_structure = (
            motif_structure if isinstance(motif_structure, Structure) else Structure(structure=motif_structure)
        )
        self._motif_residues = self._resolve_motif()

    def _resolve_motif(self) -> dict[int, str]:
        """Map each motif residue to its position in the designed chain.

        Returns:
            dict[int, str]: ``{1-indexed design position: one-letter residue}``.

        Raises:
            ValueError: If a motif chain or residue is missing from ``motif_structure``, or a
                motif residue is not a standard amino acid.
        """
        motif: dict[int, str] = {}
        offset = 0
        for chain_id, start, end in _parse_contig(self.contig):
            if chain_id is None:
                offset += start
                continue
            if chain_id not in self.motif_structure.get_chain_ids():
                raise ValueError(f"contig chain {chain_id!r} not found in motif_structure.")
            residue_numbers = self.motif_structure.get_chain_positions(chain_id)
            chain_sequence = self.motif_structure.get_chain_sequence(chain_id)
            for residue_number in range(start, end + 1):
                if residue_number not in residue_numbers:
                    raise ValueError(f"motif residue {chain_id}{residue_number} not found in motif_structure.")
                residue = chain_sequence[residue_numbers.index(residue_number)]
                if residue == "X":
                    raise ValueError(f"motif residue {chain_id}{residue_number} is not a standard amino acid.")
                offset += 1
                motif[offset] = residue
        return motif

    @property
    def design_length(self) -> int:
        """Total designed-chain length the contig encodes."""
        return sum(end - start + 1 if chain else start for chain, start, end in _parse_contig(self.contig))

    def assign(self, segments: Segment | Iterable[Segment]) -> None:
        """Assign the designed segment, whose length must equal the contig's total length.

        Args:
            segments (Segment | Iterable[Segment]): The segment (or tied segments) to design.

        Raises:
            ValueError: If the segment length differs from the contig's total length.
        """
        super().assign(segments)
        if self.segment.sequence_length != self.design_length:
            raise ValueError(
                f"contig {self.contig!r} encodes {self.design_length} residues but the segment has "
                f"{self.segment.sequence_length}."
            )

    def _design_spec(self, length: int) -> RFdiffusion3DesignSpec:  # noqa: ARG002 -- length is the contig's
        """Return the motif-conditioned RFdiffusion3 spec.

        Args:
            length (int): Length of the designed chain (checked against the contig at assign).

        Returns:
            RFdiffusion3DesignSpec: The input structure and contig.
        """
        return RFdiffusion3DesignSpec(input_structure=self.motif_structure, contig=self.contig)

    def _motif(self) -> dict[int, str]:
        """Return the motif residues by their designed-chain position.

        Returns:
            dict[int, str]: Positions ProteinMPNN must keep and the residue each holds.
        """
        return self._motif_residues
