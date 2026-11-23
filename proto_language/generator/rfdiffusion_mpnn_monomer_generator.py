"""De novo monomer design and motif scaffolding by chaining RFdiffusion3 and an inverse-folding model.

Two generators share one pipeline. Each ``sample()`` call diffuses single-chain backbones,
then designs each backbone's sequence with the selected inverse-folding model
(``inverse_folding``) and writes the sequence and backbone onto the assigned segment's
proposals:

- ``rfdiffusion-mpnn-monomer`` (``RFdiffusionMPNNMonomerGenerator``) diffuses unconditional
  RFdiffusion3 backbones of the segment's length (RFdiffusion3 ``length``).
- ``rfdiffusion-mpnn-motif-scaffold`` (``RFdiffusionMPNNMotifScaffoldGenerator``) keeps the
  motif residues a contig names from an input structure (fixed coordinates and sequence),
  diffuses the designed segments around them, and holds the motif residues fixed while the
  inverse-folding model designs the rest. ``backbone_model="rfd4"`` diffuses the scaffold
  with RFD4-Proteina instead of RFdiffusion3.

The inverse-folding model is ``"proteinmpnn"`` (the default), ``"ligandmpnn"``,
``"esm-if1"`` (``esm-if1-sample``, whose default weights are ProteinDPO) or ``"caliby"``
(``caliby-sample``). Each one's knobs live in its own nested config (``proteinmpnn_config``,
``ligandmpnn_config``, ``esm_if1_config``, ``caliby_config``); only the selected one is used.
Every model holds the motif positions fixed through its ``fixed_positions`` input, and the
generator raises if a designed sequence comes back without the motif residues.

Both are de-novo generators over a length-only segment, so they declare
``input_type = STARTING_SEQUENCE`` with ``allows_empty_starting_sequence = True`` (registry
category ``mutation``), like the binder and homo-oligomer RFdiffusion3 generators.

Examples:
    >>> from proto_language.generator import (
    ...     RFdiffusionMPNNMotifScaffoldGenerator,
    ...     RFdiffusionMPNNMotifScaffoldGeneratorConfig,
    ... )
    >>> gen = RFdiffusionMPNNMotifScaffoldGenerator(
    ...     RFdiffusionMPNNMotifScaffoldGeneratorConfig(
    ...         motif_structure="motif.pdb", contig="20,A36-55,25", inverse_folding="esm-if1"
    ...     )
    ... )
    >>> gen.input_type.value  # 'starting_sequence'
"""

import re
from collections.abc import Iterable
from math import ceil
from typing import Any, Literal, final

from proto_tools import (
    CalibySampleConfig,
    CalibySampleInput,
    CalibyStructureInput,
    ESMIF1SampleConfig,
    InverseFoldingInput,
    InverseFoldingStructureInput,
    LigandMPNNSampleConfig,
    ProteinMPNNSampleConfig,
    RFD4DesignConfig,
    RFD4DesignSpec,
    RFD4Input,
    RFdiffusion3Config,
    RFdiffusion3DesignSpec,
    RFdiffusion3Input,
    Structure,
    run_caliby_sample,
    run_esm_if1_sample,
    run_ligandmpnn_sample,
    run_proteinmpnn_sample,
    run_rfd4_design,
    run_rfdiffusion3,
)
from proto_tools.entities.structures import ChainSelection, ResidueSelection
from pydantic import field_validator, model_validator

from proto_language.core import Generator, GeneratorInputType, Segment
from proto_language.generator.generator_registry import generator
from proto_language.utils.base import BaseConfig, ConfigField

# Contig segments (RFdiffusion3 grammar): an input-structure range such as "A36-55" or "A40",
# or a designed length such as "20" or "20-20".
_MOTIF_SEGMENT = re.compile(r"^([A-Za-z])(\d+)(?:-(\d+))?$")
_DESIGNED_SEGMENT = re.compile(r"^(\d+)(?:-(\d+))?$")

InverseFoldingModel = Literal["proteinmpnn", "ligandmpnn", "esm-if1", "caliby"]
BackboneModel = Literal["rfdiffusion3", "rfd4"]
InverseFoldingToolConfig = ProteinMPNNSampleConfig | LigandMPNNSampleConfig | ESMIF1SampleConfig | CalibySampleConfig


class RFdiffusionMPNNMonomerGeneratorConfig(BaseConfig):
    """Configuration object for RFdiffusionMPNNMonomerGenerator.

    The monomer length is the assigned segment's length. ``inverse_folding`` selects the
    model that designs each backbone's sequence; only its nested config is used, and it
    defaults to the tool's defaults when omitted. The generator sets ``n_batches`` and
    ``seed`` on ``rfdiffusion3_config`` and ``seed`` on the inverse-folding config, and reads
    the inverse-folding config's ``num_sequences_per_structure`` as the number of sequences
    designed per backbone.

    Attributes:
        inverse_folding (InverseFoldingModel): Sequence-design model: ``"proteinmpnn"``
            (default), ``"ligandmpnn"``, ``"esm-if1"`` (ProteinDPO weights by default) or
            ``"caliby"``.
        rfdiffusion3_config (RFdiffusion3Config): Advanced RFdiffusion3 backbone settings
            (``n_batches`` and ``seed`` are managed by the generator).
        proteinmpnn_config (ProteinMPNNSampleConfig | None): Advanced ProteinMPNN settings;
            used when ``inverse_folding="proteinmpnn"``.
        ligandmpnn_config (LigandMPNNSampleConfig | None): Advanced LigandMPNN settings;
            used when ``inverse_folding="ligandmpnn"``.
        esm_if1_config (ESMIF1SampleConfig | None): Advanced ESM-IF1 settings, including
            ``weights_variant``; used when ``inverse_folding="esm-if1"``.
        caliby_config (CalibySampleConfig | None): Advanced Caliby settings; used when
            ``inverse_folding="caliby"``.
    """

    inverse_folding: InverseFoldingModel = ConfigField(
        default="proteinmpnn",
        title="Inverse Folding Model",
        description="Sequence-design model: 'proteinmpnn', 'ligandmpnn', 'esm-if1' or 'caliby'.",
    )
    rfdiffusion3_config: RFdiffusion3Config = ConfigField(
        default_factory=RFdiffusion3Config,
        title="RFdiffusion3 Config",
        description="Advanced RFdiffusion3 backbone-generation configuration.",
    )
    proteinmpnn_config: ProteinMPNNSampleConfig | None = ConfigField(
        default=None,
        title="ProteinMPNN Config",
        description="Advanced ProteinMPNN settings; used when inverse_folding='proteinmpnn'.",
    )
    ligandmpnn_config: LigandMPNNSampleConfig | None = ConfigField(
        default=None,
        title="LigandMPNN Config",
        description="Advanced LigandMPNN settings; used when inverse_folding='ligandmpnn'.",
    )
    esm_if1_config: ESMIF1SampleConfig | None = ConfigField(
        default=None,
        title="ESM-IF1 Config",
        description="Advanced ESM-IF1/ProteinDPO settings; used when inverse_folding='esm-if1'.",
    )
    caliby_config: CalibySampleConfig | None = ConfigField(
        default=None,
        title="Caliby Config",
        description="Advanced Caliby settings; used when inverse_folding='caliby'.",
    )

    @model_validator(mode="after")
    def _default_inverse_folding_config(self) -> "RFdiffusionMPNNMonomerGeneratorConfig":
        """Default the selected inverse-folding config when omitted."""
        if self.inverse_folding == "proteinmpnn" and self.proteinmpnn_config is None:
            self.proteinmpnn_config = ProteinMPNNSampleConfig()
        elif self.inverse_folding == "ligandmpnn" and self.ligandmpnn_config is None:
            self.ligandmpnn_config = LigandMPNNSampleConfig()
        elif self.inverse_folding == "esm-if1" and self.esm_if1_config is None:
            self.esm_if1_config = ESMIF1SampleConfig()
        elif self.inverse_folding == "caliby" and self.caliby_config is None:
            self.caliby_config = CalibySampleConfig()
        return self

    @property
    def inverse_folding_config(self) -> InverseFoldingToolConfig:
        """The nested config of the selected inverse-folding model."""
        selected = {
            "proteinmpnn": self.proteinmpnn_config,
            "ligandmpnn": self.ligandmpnn_config,
            "esm-if1": self.esm_if1_config,
            "caliby": self.caliby_config,
        }[self.inverse_folding]
        assert selected is not None  # noqa: S101 -- guaranteed by _default_inverse_folding_config
        return selected


class RFdiffusionMPNNMotifScaffoldGeneratorConfig(RFdiffusionMPNNMonomerGeneratorConfig):
    """Configuration object for RFdiffusionMPNNMotifScaffoldGenerator.

    ``contig`` lays out the single designed chain from N- to C-terminus: input-structure
    ranges (``"A36-55"``) are the motif, kept at their input coordinates and residue
    identities, and bare integers (``"20"``) are designed segments. Designed lengths must be
    fixed (``"20"`` or ``"20-20"``), because the contig's total length must equal the
    assigned segment's length; a range such as ``"10-30"`` is rejected. The selected
    inverse-folding model holds the motif positions fixed.

    Attributes:
        motif_structure (Structure | str): Structure holding the motif residues (file path,
            PDB/CIF content, or ``Structure``). Contig ranges use its residue numbers.
        contig (str): Comma-separated single-chain contig, e.g. ``"20,A36-55,25"``.
        backbone_model (BackboneModel): Which model diffuses the scaffold:
            ``"rfdiffusion3"`` (default) or ``"rfd4"`` (RFD4-Proteina, given the motif's
            coordinates and sequence; its co-designed sequence is redesigned). ``"rfd4"``
            refuses ``inverse_folding="ligandmpnn"``, which cannot read its NaN B-factors.
        rfd4_config (RFD4DesignConfig | None): Advanced RFD4 settings; used when
            ``backbone_model="rfd4"`` (``num_replicates`` and ``seed`` are managed by the
            generator).
        inverse_folding (InverseFoldingModel): Sequence-design model: ``"proteinmpnn"``
            (default), ``"ligandmpnn"``, ``"esm-if1"`` or ``"caliby"``.
        rfdiffusion3_config (RFdiffusion3Config): Advanced RFdiffusion3 backbone settings
            (``n_batches`` and ``seed`` are managed by the generator).
        proteinmpnn_config (ProteinMPNNSampleConfig | None): Advanced ProteinMPNN settings;
            used when ``inverse_folding="proteinmpnn"``.
        ligandmpnn_config (LigandMPNNSampleConfig | None): Advanced LigandMPNN settings;
            used when ``inverse_folding="ligandmpnn"``.
        esm_if1_config (ESMIF1SampleConfig | None): Advanced ESM-IF1 settings; used when
            ``inverse_folding="esm-if1"``.
        caliby_config (CalibySampleConfig | None): Advanced Caliby settings; used when
            ``inverse_folding="caliby"``.
    """

    motif_structure: Structure | str = ConfigField(
        title="Motif Structure",
        description="Structure holding the motif (file path, PDB/CIF content, or Structure).",
    )
    contig: str = ConfigField(
        title="Contig",
        description="Single-chain contig of motif ranges and fixed designed lengths, e.g. '20,A36-55,25'.",
    )
    backbone_model: BackboneModel = ConfigField(
        default="rfdiffusion3",
        title="Backbone Model",
        description="Backbone-generation model: 'rfdiffusion3' or 'rfd4' (RFD4-Proteina).",
    )
    rfd4_config: RFD4DesignConfig | None = ConfigField(
        default=None,
        title="RFD4 Config",
        description="Advanced RFD4-Proteina settings; used when backbone_model='rfd4'.",
    )

    @field_validator("contig", mode="after")
    @classmethod
    def _validate_contig(cls, v: str) -> str:
        """Normalize whitespace and require fixed-length segments and at least one motif range."""
        _parse_contig(v)
        return ",".join(token.strip() for token in v.split(","))

    @model_validator(mode="after")
    def _default_rfd4_config(self) -> "RFdiffusionMPNNMotifScaffoldGeneratorConfig":
        """Default the RFD4 config when ``backbone_model="rfd4"``, and refuse LigandMPNN with it."""
        if self.backbone_model != "rfd4":
            return self
        if self.inverse_folding == "ligandmpnn":
            raise ValueError(
                "inverse_folding='ligandmpnn' cannot redesign backbone_model='rfd4' backbones: rfd4-design "
                "writes NaN B-factors for designed residues, which ligandmpnn-sample cannot write back to PDB. "
                "Use 'proteinmpnn', 'esm-if1' or 'caliby' with RFD4, or backbone_model='rfdiffusion3'."
            )
        if self.rfd4_config is None:
            self.rfd4_config = RFD4DesignConfig()
        return self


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
    """Shared backbone -> inverse-folding pipeline for single-chain designs.

    Subclasses choose the RFdiffusion3 spec and the positions held fixed through
    ``_design_spec`` and ``_motif``, and may swap the backbone model by overriding ``_diffuse``.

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
        self.inverse_folding = config.inverse_folding
        self.rfdiffusion3_config = config.rfdiffusion3_config
        self.if_config: InverseFoldingToolConfig = config.inverse_folding_config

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
            dict[int, str]: Positions the inverse-folding model must keep and their residues.
        """
        return {}

    def _contig(self) -> str | None:
        """Return the contig recorded in proposal metadata, or ``None`` for a free design."""
        return None

    def _preserve_structure_after_sample(self) -> bool:
        """Keep the diffused backbone written onto each proposal."""
        return True

    def _diffuse(self, length: int, num_backbones: int) -> list[Structure]:
        """Diffuse RFdiffusion3 backbones for one design of ``length`` residues.

        Args:
            length (int): Length of the designed chain (the segment length).
            num_backbones (int): Number of backbones wanted.

        Returns:
            list[Structure]: At most ``num_backbones`` backbones.
        """
        # n_batches fans out enough backbones within diffusion_batch_size.
        n_batches = ceil(num_backbones / self.rfdiffusion3_config.diffusion_batch_size)
        rfd_config = self.rfdiffusion3_config.model_copy(update={"n_batches": n_batches, "seed": self._next_seed()})
        rfd_output = run_rfdiffusion3(
            inputs=RFdiffusion3Input(design_specs=[self._design_spec(length)]), config=rfd_config
        )
        return [design.structure for design in list(rfd_output.designed_structures[0])[:num_backbones]]

    def _sample(self) -> None:
        """Diffuse backbones, design their sequences, and write them onto the proposals.

        Raises:
            RuntimeError: If a backbone is not one chain of the segment's length, if a motif
                residue is not where the contig puts it, if a designed sequence lost a motif
                residue, or if the pipeline yields fewer designs than the number of proposals.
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

        motif = self._motif()
        # One inverse-folding run per backbone, num_sequences_per_structure sequences each.
        num_backbones = ceil(num_proposals / self.if_config.num_sequences_per_structure)
        backbones = self._diffuse(length, num_backbones)

        structure_inputs = [self._structure_input(backbone, length, motif) for backbone in backbones]
        design_sets = self._inverse_fold(structure_inputs)

        designs = [
            (backbone, design)
            for backbone, design_set in zip(backbones, design_sets, strict=True)
            for design in design_set.complexes
        ]
        if len(designs) < num_proposals:
            raise RuntimeError(
                f"Monomer design produced {len(designs)} sequences, fewer than the {num_proposals} requested."
            )

        key = self._spec.key
        contig = self._contig()
        for proposal, (backbone, design) in zip(segment.proposal_sequences, designs[:num_proposals], strict=True):
            sequence = design.chains[0].sequence
            # Not every tool verifies its fixed positions (caliby-sample does not), so check here.
            lost = {pos: (res, sequence[pos - 1 : pos]) for pos, res in motif.items() if sequence[pos - 1 : pos] != res}
            if lost:
                raise RuntimeError(f"{self.inverse_folding} did not keep the fixed motif residues: {lost}.")
            proposal.sequence = sequence
            proposal.structure = backbone
            metadata: dict[str, Any] = {
                "perplexity": design.metrics.get("perplexity"),
                "sequence_recovery": design.metrics.get("sequence_recovery"),
            }
            if motif:
                metadata["contig"] = contig
                metadata["motif_positions"] = sorted(motif)
            proposal._generator_metadata[key] = metadata

    def _inverse_fold(self, structure_inputs: list[InverseFoldingStructureInput]) -> list[Any]:
        """Design sequences for every backbone with the selected inverse-folding model.

        Args:
            structure_inputs (list[InverseFoldingStructureInput]): One input per backbone,
                carrying its chain to redesign and its fixed positions.

        Returns:
            list[Any]: One design set per backbone, in input order.
        """
        config = self.if_config.model_copy(update={"seed": self._next_seed()})
        if isinstance(config, CalibySampleConfig):
            caliby_inputs = [
                CalibyStructureInput(
                    structure=inp.structure,
                    chains_to_redesign=inp.chains_to_redesign,
                    fixed_positions=inp.fixed_positions,
                )
                for inp in structure_inputs
            ]
            return list(run_caliby_sample(inputs=CalibySampleInput(inputs=caliby_inputs), config=config).design_sets)
        inputs = InverseFoldingInput(inputs=structure_inputs)
        if isinstance(config, ESMIF1SampleConfig):
            return list(run_esm_if1_sample(inputs=inputs, config=config).design_sets)
        if isinstance(config, LigandMPNNSampleConfig):
            return list(run_ligandmpnn_sample(inputs=inputs, config=config).design_sets)
        return list(run_proteinmpnn_sample(inputs=inputs, config=config).design_sets)

    @staticmethod
    def _structure_input(backbone: Structure, length: int, motif: dict[int, str]) -> InverseFoldingStructureInput:
        """Check one backbone and wrap it for inverse folding with the motif fixed.

        Args:
            backbone (Structure): Diffused backbone.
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
            raise RuntimeError(f"Monomer backbone has {len(chain_ids)} chains {chain_ids}, expected 1.")
        (chain_id,) = chain_ids
        sequence = backbone.get_chain_sequence(chain_id)
        if len(sequence) != length:
            raise RuntimeError(f"Backbone has {len(sequence)} residues, expected the segment's {length}.")
        # The backbone model keeps the motif residues' identities, so a mismatch means the motif moved.
        moved = {pos: (res, sequence[pos - 1]) for pos, res in motif.items() if sequence[pos - 1] != res}
        if moved:
            raise RuntimeError(f"Backbone does not hold the motif where the contig puts it: {moved}.")
        return InverseFoldingStructureInput(
            structure=backbone,
            chains_to_redesign=ChainSelection.model_validate([chain_id]),
            fixed_positions=ResidueSelection.model_validate({chain_id: sorted(motif)}) if motif else None,
        )


@generator(
    key="rfdiffusion-mpnn-monomer",
    label="RFdiffusion3 + Inverse Folding Monomer Design",
    config=RFdiffusionMPNNMonomerGeneratorConfig,
    description="De novo monomers: RFdiffusion3 backbones + ProteinMPNN/LigandMPNN/ESM-IF1/Caliby sequences",
    uses_gpu=True,
    tools_called=["rfdiffusion3-design", "proteinmpnn-sample", "ligandmpnn-sample", "esm-if1-sample", "caliby-sample"],
    supported_sequence_types=["protein"],
)
@final
class RFdiffusionMPNNMonomerGenerator(_RFdiffusionMPNNMonomerBase):
    """De-novo monomer generator chaining unconditional RFdiffusion3 and an inverse-folding model.

    Each proposal gets a sequence from the selected inverse-folding model and its
    RFdiffusion3 backbone as ``proposal.structure`` (whose residues carry RFdiffusion3's
    co-designed sequence, not the designed one, so structure-prediction constraints should
    re-fold ``proposal.sequence``).

    Attributes:
        batch_size (int): Number of sequences to generate per batch (always 1).

    Example:
        >>> from proto_language.core import Segment
        >>> gen = RFdiffusionMPNNMonomerGenerator(RFdiffusionMPNNMonomerGeneratorConfig(inverse_folding="caliby"))
        >>> gen.assign(Segment(length=70, sequence_type="protein"))
        >>> gen.sample()  # each proposal gets a 70-residue Caliby sequence and its backbone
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
    label="RFdiffusion + Inverse Folding Motif Scaffolding",
    config=RFdiffusionMPNNMotifScaffoldGeneratorConfig,
    description="Motif scaffolding: RFdiffusion3/RFD4 backbones around a fixed motif + motif-fixed inverse folding",
    uses_gpu=True,
    tools_called=[
        "rfdiffusion3-design",
        "rfd4-design",
        "proteinmpnn-sample",
        "ligandmpnn-sample",
        "esm-if1-sample",
        "caliby-sample",
    ],
    supported_sequence_types=["protein"],
)
@final
class RFdiffusionMPNNMotifScaffoldGenerator(_RFdiffusionMPNNMonomerBase):
    """Motif-scaffolding generator chaining a motif-conditioned backbone model and inverse folding.

    The backbone model keeps the contig's motif residues at their input coordinates and
    residue identities and diffuses the designed segments: RFdiffusion3 does so for contig
    residues by default, and with ``backbone_model="rfd4"`` the generator gives RFD4-Proteina
    the motif's coordinates (``fixed_coordinates``) and sequence (``known_sequence``), which
    an RFD4 contig alone does not. The selected inverse-folding model then designs every
    other position with the motif positions fixed. The motif's 1-indexed positions in the
    designed chain follow from the contig and are recorded in the proposal's generator
    metadata (``motif_positions``). The contig's total length must equal the segment length.

    Attributes:
        batch_size (int): Number of sequences to generate per batch (always 1).

    Example:
        >>> from proto_language.core import Segment
        >>> gen = RFdiffusionMPNNMotifScaffoldGenerator(
        ...     RFdiffusionMPNNMotifScaffoldGeneratorConfig(
        ...         motif_structure="motif.pdb", contig="20,A36-55,25", backbone_model="rfd4"
        ...     )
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
        self.backbone_model = config.backbone_model
        self.rfd4_config = config.rfd4_config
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

    def _rfd4_spec(self) -> RFD4DesignSpec:
        """Return the RFD4 spec that keeps the motif's coordinates and sequence.

        An RFD4 contig only places the motif residues in the chain; ``fixed_coordinates``
        gives the model their coordinates and ``known_sequence`` their identities. The
        selections use the motif structure's author numbering, which proto-tools translates
        to the label numbering RFD4 resolves.

        Returns:
            RFD4DesignSpec: The motif structure, contig, and motif conditions.
        """
        selections = [
            f"sel('{chain_id}/*/[{start}-{end}]')"
            for chain_id, start, end in _parse_contig(self.contig)
            if chain_id is not None
        ]
        return RFD4DesignSpec(
            input_structure=self.motif_structure,
            contig=self.contig,
            fixed_coordinates=selections,
            known_sequence=selections,
        )

    def _diffuse(self, length: int, num_backbones: int) -> list[Structure]:
        """Diffuse motif scaffolds with the selected backbone model.

        Args:
            length (int): Length of the designed chain (the segment length).
            num_backbones (int): Number of backbones wanted.

        Returns:
            list[Structure]: At most ``num_backbones`` backbones.
        """
        if self.backbone_model != "rfd4":
            return super()._diffuse(length, num_backbones)
        assert self.rfd4_config is not None  # noqa: S101 -- guaranteed by _default_rfd4_config
        rfd4_output = run_rfd4_design(
            inputs=RFD4Input(design_specs=[self._rfd4_spec()]),
            config=self.rfd4_config.model_copy(update={"num_replicates": num_backbones, "seed": self._next_seed()}),
        )
        return [design.structure for design in list(rfd4_output.designed_structures[0])[:num_backbones]]

    def _motif(self) -> dict[int, str]:
        """Return the motif residues by their designed-chain position.

        Returns:
            dict[int, str]: Positions the inverse-folding model must keep and their residues.
        """
        return self._motif_residues

    def _contig(self) -> str:
        """Return the contig recorded in proposal metadata."""
        return self.contig
