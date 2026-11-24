"""Where structure-input (inverse-folding) generators take their structures from.

Every ``input_type = STRUCTURE`` generator config inherits ``StructureSourceConfig``, whose
``structure_source`` field mirrors the score constraints' vocabulary
(``mpnn-sequence-probability``, ``esm-if1-sequence-probability``, ``caliby-potts-energy``):
``"configured_structure_inputs"`` (the default) designs on ``config.structure_inputs`` or on the
structures a ``CyclingOptimizer`` passes to ``_sample(structure_inputs=...)``;
``"proposal_structure"`` designs each proposal on the structure attached to it
(``Sequence.structure``), e.g. the backbones an earlier RFdiffusion stage wrote. In that mode
the redesigned chain is ``output_chain_id``, or the structure's only protein chain, and every
other chain stays fixed as context; ``resolve_structure_inputs`` builds one structure input
per proposal and raises when a proposal has no structure or the chain does not match the
segment.

Examples:
    >>> from proto_language.generator import ESMIF1GeneratorConfig
    >>> config = ESMIF1GeneratorConfig(structure_source="proposal_structure", output_chain_id="B")
    >>> config.structure_inputs is None  # True
"""

from typing import Any, Literal, Self

from proto_tools import InverseFoldingStructureInput, Structure
from proto_tools.entities.structures import ChainSelection, ResidueSelection
from pydantic import field_validator, model_validator

from proto_language.core import Generator
from proto_language.core.sequence import PROTEIN_AMINO_ACIDS
from proto_language.utils.base import BaseConfig, ConfigField

StructureSource = Literal["configured_structure_inputs", "proposal_structure"]


class StructureSourceConfig(BaseConfig):
    """Shared ``structure_source`` field of structure-input generator configs.

    Subclasses declare their own ``structure_inputs``; with
    ``structure_source="proposal_structure"`` it must stay unset, since the structures (and
    the chain selection) come from the proposals rather than from a file.

    Attributes:
        structure_source (StructureSource): ``"configured_structure_inputs"`` designs on
            ``structure_inputs`` (or on structures a ``CyclingOptimizer`` passes);
            ``"proposal_structure"`` designs each proposal on its attached structure.
        proposal_fixed_positions (list[int] | None): With ``"proposal_structure"``, segment
            positions (1-indexed) whose residues are kept as they are in each proposal's
            structure, e.g. a motif's positions after motif scaffolding. That is the structure's
            residue, not ``proposal.sequence``: on an RFdiffusion backbone it is the backbone
            model's co-designed residue everywhere except the motif. With configured inputs,
            set ``fixed_positions`` on each structure input instead.
    """

    structure_source: StructureSource = ConfigField(
        default="configured_structure_inputs",
        title="Structure Source",
        description="Design on configured structure_inputs or on each proposal's attached structure.",
    )
    proposal_fixed_positions: list[int] | None = ConfigField(
        default=None,
        title="Proposal Fixed Positions",
        description="Segment positions (1-indexed) whose residue in the proposal's structure is kept.",
    )

    @field_validator("proposal_fixed_positions", mode="after")
    @classmethod
    def check_proposal_fixed_positions(cls, v: list[int] | None) -> list[int] | None:
        """Require positive positions; return them sorted and deduplicated (``None`` for an empty list)."""
        if v is None:
            return None
        if any(position < 1 for position in v):
            raise ValueError(f"proposal_fixed_positions are 1-indexed segment positions; got {sorted(v)}.")
        return sorted(set(v)) or None

    @model_validator(mode="after")
    def check_structure_source(self) -> Self:
        """Forbid ``structure_inputs`` when the structures come from the proposals."""
        if self.structure_source == "proposal_structure" and getattr(self, "structure_inputs", None) is not None:
            raise ValueError(
                "structure_source='proposal_structure' designs on each proposal's attached structure; "
                "leave structure_inputs unset (set output_chain_id to pick the chain)."
            )
        if self.structure_source == "configured_structure_inputs" and self.proposal_fixed_positions is not None:
            raise ValueError(
                "proposal_fixed_positions applies to structure_source='proposal_structure'; with "
                "structure_inputs, set fixed_positions on each structure input instead."
            )
        return self


def resolve_structure_inputs(generator: Generator, structure_inputs: Any, tie_protein_chains: bool = False) -> Any:
    """Return the structure inputs a structure-input generator samples from.

    Reads ``structure_source``, ``structure_inputs`` and ``output_chain_id`` from
    ``generator.config``, and normalizes inputs with that config's ``normalize_structure_inputs``.
    ``output_chain_id`` names the chain redesigned in each proposal's structure; unset, it is
    inferred when the structure has one protein chain. ``proposal_fixed_positions`` become each
    input's ``fixed_positions`` on every redesigned chain (segment position ``i`` is chain
    position ``i``, since the chain must match the segment length).

    Args:
        generator (Generator): The sampling generator.
        structure_inputs (Any): Structures passed to ``_sample()`` (e.g. by ``CyclingOptimizer``),
            or ``None``.
        tie_protein_chains (bool): Redesign every protein chain of each proposal's structure as
            tied protomers (``proteinmpnn-homooligomer``) instead of one chain.

    Returns:
        Any: With ``structure_source="proposal_structure"``, one normalized input per proposal
            built from its attached structure. Otherwise the normalized ``structure_inputs``
            when given, else ``config.structure_inputs`` (``None`` if neither is set; the caller raises).

    Raises:
        ValueError: If ``structure_inputs`` is passed in proposal-structure mode, a proposal
            has no structure or its structure has no chain matching the segment, or a fixed
            position is past the segment or not a standard amino acid in the structure.
    """
    config = getattr(generator, "config", None)
    assert isinstance(config, StructureSourceConfig)  # noqa: S101 -- every STRUCTURE generator config inherits it
    # Each subclass declares its own typed structure_inputs, output_chain_id and normalize_structure_inputs.
    fields: Any = config
    if config.structure_source == "configured_structure_inputs":
        return (
            fields.normalize_structure_inputs(structure_inputs)
            if structure_inputs is not None
            else fields.structure_inputs
        )
    name = generator.__class__.__name__
    if structure_inputs is not None:
        raise ValueError(
            f"{name} has structure_source='proposal_structure' but was passed structure_inputs at sample time "
            f"(e.g. by a CyclingOptimizer); use structure_source='configured_structure_inputs' there."
        )
    segment = generator.segment
    return fields.normalize_structure_inputs(
        [
            _proposal_input(
                name,
                segment.label or "unlabeled",
                segment.sequence_length,
                index,
                proposal.structure,
                fields.output_chain_id,
                tie_protein_chains,
                config.proposal_fixed_positions,
            )
            for index, proposal in enumerate(segment.proposal_sequences)
        ]
    )


def _proposal_input(
    name: str,
    segment_label: str,
    segment_length: int,
    index: int,
    structure: Structure | None,
    output_chain_id: str | None,
    tie_protein_chains: bool,
    fixed_positions: list[int] | None = None,
) -> InverseFoldingStructureInput:
    """Build the structure input that redesigns one proposal's chain on its attached structure."""
    where = f"{name} structure_source='proposal_structure': proposal {index} on segment {segment_label!r}"
    if structure is None:
        raise ValueError(
            f"{where} has no attached structure. Attach structures in an earlier stage (e.g. a backbone "
            f"generator such as rfdiffusion-mpnn-binder) or configure structure_inputs instead."
        )
    protein_chains = [chain for chain, kind in structure.get_chain_types().items() if kind == "protein"]
    if output_chain_id is not None:
        if output_chain_id not in protein_chains:
            raise ValueError(
                f"{where}: output_chain_id {output_chain_id!r} is not a protein chain of its structure "
                f"(protein chains {protein_chains})."
            )
        chain = output_chain_id
    elif len(protein_chains) == 1 or (tie_protein_chains and protein_chains):
        chain = protein_chains[0]
    else:
        raise ValueError(
            f"{where}: its structure has protein chains {protein_chains}; set output_chain_id to the chain "
            f"this segment designs."
        )
    redesign = protein_chains if tie_protein_chains else [chain]
    for chain_id in redesign:
        chain_length = len(structure.get_chain_sequence(chain_id))
        if chain_length != segment_length:
            raise ValueError(
                f"{where}: structure chain {chain_id!r} has {chain_length} residues but the segment has "
                f"length {segment_length}."
            )
    fixed = None
    if fixed_positions:
        if fixed_positions[-1] > segment_length:
            raise ValueError(
                f"{where}: proposal_fixed_positions {fixed_positions} run past the segment length {segment_length}."
            )
        for chain_id in redesign:
            residues = structure.get_chain_sequence(chain_id)
            unknown = [p for p in fixed_positions if residues[p - 1] not in PROTEIN_AMINO_ACIDS]
            if unknown:
                raise ValueError(
                    f"{where}: chain {chain_id!r} has no standard amino acid at fixed positions {unknown}, so there "
                    f"is no residue to keep."
                )
        fixed = ResidueSelection.model_validate(dict.fromkeys(redesign, fixed_positions))
    return InverseFoldingStructureInput(
        structure=structure, chains_to_redesign=ChainSelection.model_validate(redesign), fixed_positions=fixed
    )


def check_fixed_positions_kept(generator: Generator, sampling_inputs: Any, sequences: list[str]) -> None:
    """Raise if a designed sequence changed a residue ``proposal_fixed_positions`` holds fixed.

    The inverse-folding tools hold ``fixed_positions`` themselves, but not every one checks that
    it did (``caliby-sample`` does not), so the proposal-structure path checks the result.

    Args:
        generator (Generator): The sampling generator.
        sampling_inputs (Any): The inputs ``resolve_structure_inputs`` returned, one per proposal.
        sequences (list[str]): The designed sequences about to be written, in proposal order.

    Raises:
        RuntimeError: If a sequence differs from its structure at a fixed position.
    """
    config = getattr(generator, "config", None)
    assert isinstance(config, StructureSourceConfig)  # noqa: S101 -- every STRUCTURE generator config inherits it
    if config.structure_source != "proposal_structure" or not config.proposal_fixed_positions:
        return
    for index, (struct_input, sequence) in enumerate(zip(sampling_inputs, sequences, strict=True)):
        assert struct_input.fixed_positions is not None  # noqa: S101 -- _proposal_input sets it with fixed positions
        chain_id, positions = next(iter(struct_input.fixed_positions.chains.items()))
        expected = struct_input.structure.get_chain_sequence(chain_id)
        changed = [p for p in positions if sequence[p - 1] != expected[p - 1]]
        if changed:
            raise RuntimeError(
                f"{generator.__class__.__name__}: proposal {index}'s designed sequence changed fixed positions "
                f"{changed} (expected {''.join(expected[p - 1] for p in changed)}, got "
                f"{''.join(sequence[p - 1] for p in changed)})."
            )
