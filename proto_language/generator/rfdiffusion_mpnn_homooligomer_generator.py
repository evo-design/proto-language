"""De novo symmetric homo-oligomer design by chaining RFdiffusion3 and ProteinMPNN.

Each ``sample()`` call diffuses symmetric backbones with RFdiffusion3 (``symmetry`` group,
per-protomer length from the segment), then designs one tied protomer sequence per backbone
with ProteinMPNN's homooligomer sampler. The generator is assigned the tied protomer
segments, one per subunit, and writes the protomer sequence and symmetric assembly onto them.

Examples:
    >>> from proto_language.generator import (
    ...     RFdiffusionMPNNHomooligomerGenerator,
    ...     RFdiffusionMPNNHomooligomerGeneratorConfig,
    ... )
    >>> gen = RFdiffusionMPNNHomooligomerGenerator(RFdiffusionMPNNHomooligomerGeneratorConfig(symmetry="C3"))
    >>> gen.symmetry_order  # 3
"""

import re
from collections.abc import Iterable
from math import ceil
from typing import final

from proto_tools import (
    ProteinMPNNHomooligomerSampleConfig,
    ProteinMPNNHomooligomerSampleInput,
    ProteinMPNNHomooligomerStructureInput,
    RFdiffusion3Config,
    RFdiffusion3DesignSpec,
    RFdiffusion3Input,
    run_proteinmpnn_sample_homooligomer,
    run_rfdiffusion3,
)
from pydantic import field_validator, model_validator

from proto_language.core import Generator, GeneratorInputType, Segment
from proto_language.generator.generator_registry import generator
from proto_language.utils.base import BaseConfig, ConfigField

_SYMMETRY_PATTERN = re.compile(r"^([CD])(\d+)$")


class RFdiffusionMPNNHomooligomerGeneratorConfig(BaseConfig):
    """Configuration object for RFdiffusionMPNNHomooligomerGenerator.

    The generator sets ``sampler_kind``, ``n_batches`` and ``seed`` on ``rfdiffusion3_config``
    and ``seed`` on ``proteinmpnn_config``.

    Attributes:
        symmetry (str): Cyclic or dihedral point group id, e.g. ``"C3"`` or ``"D2"``.
        rfdiffusion3_config (RFdiffusion3Config): Advanced RFdiffusion3 backbone settings.
        proteinmpnn_config (ProteinMPNNHomooligomerSampleConfig): Advanced ProteinMPNN
            homooligomer settings; ``num_sequences_per_structure`` is the per-backbone count.
    """

    symmetry: str = ConfigField(
        title="Symmetry",
        description="Point group id: 'Cn' (n subunits) or 'Dn' (2n subunits), e.g. 'C3'.",
    )
    rfdiffusion3_config: RFdiffusion3Config = ConfigField(
        default_factory=RFdiffusion3Config,
        title="RFdiffusion3 Config",
        description="Advanced RFdiffusion3 backbone-generation configuration.",
    )
    proteinmpnn_config: ProteinMPNNHomooligomerSampleConfig = ConfigField(
        default_factory=ProteinMPNNHomooligomerSampleConfig,
        title="ProteinMPNN Config",
        description="Advanced ProteinMPNN homooligomer sequence-design configuration.",
    )

    @field_validator("symmetry", mode="after")
    @classmethod
    def _validate_symmetry(cls, v: str) -> str:
        """Normalize to upper case and require a Cn (n >= 2) or Dn (n >= 2) group."""
        v = v.strip().upper()
        match = _SYMMETRY_PATTERN.match(v)
        if match is None or int(match.group(2)) < 2:
            raise ValueError(f"symmetry must be 'Cn' or 'Dn' with n >= 2 (e.g. 'C3'); got {v!r}.")
        return v

    @model_validator(mode="after")
    def _validate_symmetry_sampler(self) -> "RFdiffusionMPNNHomooligomerGeneratorConfig":
        """Require ``gamma_0 > 0.5``, which RFdiffusion3's symmetry sampler needs.

        The generator switches ``sampler_kind`` to ``"symmetry"`` with ``model_copy``, which
        skips the tool config's own validation, so the rule is checked here instead.
        """
        if self.rfdiffusion3_config.gamma_0 <= 0.5:
            raise ValueError(
                f"rfdiffusion3_config.gamma_0 must be > 0.5 for the symmetry sampler; got {self.rfdiffusion3_config.gamma_0}."
            )
        return self


@generator(
    key="rfdiffusion-mpnn-homooligomer",
    label="RFdiffusion3 + ProteinMPNN Homo-oligomer Design",
    config=RFdiffusionMPNNHomooligomerGeneratorConfig,
    description="De novo symmetric homo-oligomer design: RFdiffusion3 backbones + tied ProteinMPNN",
    uses_gpu=True,
    tools_called=["rfdiffusion3-design", "proteinmpnn-sample-homooligomer"],
    supported_sequence_types=["protein"],
)
@final
class RFdiffusionMPNNHomooligomerGenerator(Generator):
    """De-novo symmetric homo-oligomer generator chaining RFdiffusion3 and ProteinMPNN.

    Assign one tied protein segment per subunit (as many as the symmetry order). Each proposal
    gets the tied protomer sequence and the RFdiffusion3 assembly as ``proposal.structure``.

    Attributes:
        batch_size (int): Number of sequences to generate per batch (always 1).

    Example:
        >>> from proto_language.core import Segment
        >>> protomers = [Segment(length=80, sequence_type="protein") for _ in range(3)]
        >>> gen = RFdiffusionMPNNHomooligomerGenerator(RFdiffusionMPNNHomooligomerGeneratorConfig(symmetry="C3"))
        >>> gen.assign(protomers)
        >>> gen.sample()  # every protomer receives the same designed sequence
    """

    input_type = GeneratorInputType.STARTING_SEQUENCE
    allows_empty_starting_sequence = True
    batch_size: int = 1

    def __init__(self, config: RFdiffusionMPNNHomooligomerGeneratorConfig) -> None:
        """Initialize the homo-oligomer generator.

        Args:
            config (RFdiffusionMPNNHomooligomerGeneratorConfig): Configuration object
                containing all generator parameters.
        """
        super().__init__()
        self.config = config
        self.symmetry = config.symmetry
        self.rfdiffusion3_config = config.rfdiffusion3_config
        self.proteinmpnn_config = config.proteinmpnn_config

    @property
    def symmetry_order(self) -> int:
        """Number of subunits: ``n`` for ``Cn``, ``2n`` for ``Dn``."""
        match = _SYMMETRY_PATTERN.match(self.symmetry)
        assert match is not None  # noqa: S101 -- guaranteed by _validate_symmetry
        n = int(match.group(2))
        return n if match.group(1) == "C" else 2 * n

    def assign(self, segments: Segment | Iterable[Segment]) -> None:
        """Assign the tied protomer segments, one per subunit.

        Args:
            segments (Segment | Iterable[Segment]): Tied protomer segments.

        Raises:
            ValueError: If the segment count differs from the symmetry order.
        """
        normalized = (segments,) if isinstance(segments, Segment) else tuple(segments)
        if len(normalized) != self.symmetry_order:
            raise ValueError(
                f"symmetry {self.symmetry!r} has {self.symmetry_order} subunits but "
                f"{len(normalized)} tied segment(s) were assigned."
            )
        super().assign(normalized)

    def _preserve_structure_after_sample(self) -> bool:
        """Keep the RFdiffusion3 assembly written onto each proposal."""
        return True

    def _sample(self) -> None:
        """Design symmetric assemblies and write the protomer sequence onto each proposal.

        Raises:
            RuntimeError: If a backbone's chain count differs from the symmetry order, or the
                pipeline yields fewer designs than the number of proposals.
        """
        segment = self.segment
        num_proposals = segment.num_proposals
        # De novo: protomers may be length-only segments. Seed placeholders so the
        # STARTING_SEQUENCE validator passes; the real sequence is designed below.
        if not any(seq.sequence for seq in segment.proposal_sequences):
            for seq in segment.proposal_sequences:
                seq.set_placeholder(segment.sequence_length)
        self._validate_generator()

        # One ProteinMPNN run per backbone; n_batches fans out enough backbones within diffusion_batch_size.
        num_backbones = ceil(num_proposals / self.proteinmpnn_config.num_sequences_per_structure)
        n_batches = ceil(num_backbones / self.rfdiffusion3_config.diffusion_batch_size)
        rfd_config = self.rfdiffusion3_config.model_copy(
            update={"sampler_kind": "symmetry", "n_batches": n_batches, "seed": self._next_seed()}
        )
        rfd_output = run_rfdiffusion3(
            inputs=RFdiffusion3Input(
                design_specs=[RFdiffusion3DesignSpec(length=str(segment.sequence_length), symmetry=self.symmetry)]
            ),
            config=rfd_config,
        )
        backbones = list(rfd_output.designed_structures[0])[:num_backbones]

        # De novo backbones carry no fixed positions, so every chain is a protomer as-is.
        structure_inputs = []
        for backbone in backbones:
            chain_ids = backbone.structure.get_chain_ids()
            if len(chain_ids) != self.symmetry_order:
                raise RuntimeError(
                    f"RFdiffusion3 {self.symmetry} backbone has {len(chain_ids)} chains {chain_ids}, "
                    f"expected one per subunit ({self.symmetry_order})."
                )
            structure_inputs.append(
                ProteinMPNNHomooligomerStructureInput(structure=backbone.structure, protomer_chains=chain_ids)
            )
        mpnn_config = self.proteinmpnn_config.model_copy(update={"seed": self._next_seed()})
        mpnn_output = run_proteinmpnn_sample_homooligomer(
            inputs=ProteinMPNNHomooligomerSampleInput(inputs=structure_inputs), config=mpnn_config
        )

        designs = [
            (backbone, design)
            for backbone, design_set in zip(backbones, mpnn_output.design_sets, strict=True)
            for design in design_set.complexes
        ]
        if len(designs) < num_proposals:
            raise RuntimeError(
                f"Homo-oligomer design produced {len(designs)} sequences, fewer than the {num_proposals} requested."
            )

        key = self._spec.key
        for proposal, (backbone, design) in zip(segment.proposal_sequences, designs[:num_proposals], strict=True):
            proposal.sequence = design.chains[0].sequence
            proposal.structure = backbone.structure
            proposal._generator_metadata[key] = {
                "perplexity": design.metrics.get("perplexity"),
                "sequence_recovery": design.metrics.get("sequence_recovery"),
                "symmetry": self.symmetry,
            }
