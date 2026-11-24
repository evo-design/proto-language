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
from proto_tools.entities.structures import ChainSelection
from pydantic import model_validator

from proto_language.core import Generator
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
    """

    structure_source: StructureSource = ConfigField(
        default="configured_structure_inputs",
        title="Structure Source",
        description="Design on configured structure_inputs or on each proposal's attached structure.",
    )

    @model_validator(mode="after")
    def check_structure_source(self) -> Self:
        """Forbid ``structure_inputs`` when the structures come from the proposals."""
        if self.structure_source == "proposal_structure" and getattr(self, "structure_inputs", None) is not None:
            raise ValueError(
                "structure_source='proposal_structure' designs on each proposal's attached structure; "
                "leave structure_inputs unset (set output_chain_id to pick the chain)."
            )
        return self


def resolve_structure_inputs(generator: Generator, structure_inputs: Any, tie_protein_chains: bool = False) -> Any:
    """Return the structure inputs a structure-input generator samples from.

    Reads ``structure_source``, ``structure_inputs`` and ``output_chain_id`` from
    ``generator.config``, and normalizes inputs with that config's ``normalize_structure_inputs``.
    ``output_chain_id`` names the chain redesigned in each proposal's structure; unset, it is
    inferred when the structure has one protein chain.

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
        ValueError: If ``structure_inputs`` is passed in proposal-structure mode, or a proposal
            has no structure or its structure has no chain matching the segment.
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
    return InverseFoldingStructureInput(structure=structure, chains_to_redesign=ChainSelection.model_validate(redesign))
