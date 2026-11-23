"""Reusable structure preparation helpers for structure-scoring constraints."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

from proto_tools import (
    FAMPNNPackConfig,
    FAMPNNPackInput,
    FAMPNNStructureInput,
    InverseFoldingInput,
    InverseFoldingStructureInput,
    LigandMPNNSampleConfig,
    Structure,
    run_fampnn_pack,
    run_ligandmpnn_sample,
)
from proto_tools.entities.structures import ChainSelection, ResidueSelection
from proto_tools.entities.structures.utils import _serialize_gemmi

from proto_language.core import Sequence
from proto_language.utils.base import BaseConfig, ConfigField

AA_THREE_LETTER = {
    "A": "ALA",
    "C": "CYS",
    "D": "ASP",
    "E": "GLU",
    "F": "PHE",
    "G": "GLY",
    "H": "HIS",
    "I": "ILE",
    "K": "LYS",
    "L": "LEU",
    "M": "MET",
    "N": "ASN",
    "P": "PRO",
    "Q": "GLN",
    "R": "ARG",
    "S": "SER",
    "T": "THR",
    "V": "VAL",
    "W": "TRP",
    "Y": "TYR",
    "X": "GLY",
}
BACKBONE_ATOMS = frozenset({"N", "CA", "C", "O", "OXT"})


class StructurePreparationConfig(BaseConfig):
    """Generic structure preparation for sequence-dependent structure scorers."""

    mode: Literal[
        "proposal_structure",
        "configured_structure",
        "fampnn_pack_from_scaffold",
        "fampnn_pack_from_proposal",
        "ligandmpnn_pack_from_scaffold",
        "ligandmpnn_pack_from_proposal",
    ] = ConfigField(
        default="proposal_structure",
        title="Preparation Mode",
        description="How to obtain a structure for each proposal before scoring.",
    )
    configured_structure: Structure | None = ConfigField(
        default=None,
        title="Configured Structure",
        description="Static structure used when mode is configured_structure.",
    )
    scaffold_structure: Structure | None = ConfigField(
        default=None,
        title="Scaffold Structure",
        description="Backbone structure used when threading proposal sequences before scaffold-based packing.",
    )
    chain_ids: list[str] | None = ConfigField(
        default=None,
        title="Chain IDs",
        description="Scaffold chain IDs aligned to the input sequence tuple for sequence threading.",
    )
    fixed_positions: ResidueSelection | None = ConfigField(
        default=None,
        title="Fixed Positions",
        description="Optional fixed positions forwarded to scaffold-based packers that support them.",
    )
    fixed_sidechain_positions: ResidueSelection | None = ConfigField(
        default=None,
        title="Fixed Sidechain Positions",
        description="Optional fixed sidechain positions forwarded to scaffold-based packers that support them.",
    )
    fampnn_pack_config: FAMPNNPackConfig = ConfigField(
        default_factory=FAMPNNPackConfig,
        title="FAMPNN Pack Config",
        description="FAMPNN sidechain packing configuration for threaded scaffold structures.",
    )
    ligandmpnn_pack_config: LigandMPNNSampleConfig = ConfigField(
        default_factory=LigandMPNNSampleConfig,
        title="LigandMPNN Pack Config",
        description="LigandMPNN sampling configuration used to emit fixed-sequence packed structures.",
    )


def prepare_structures_for_proposals(
    input_sequences: list[tuple[Sequence, ...]],
    config: StructurePreparationConfig,
) -> list[Structure]:
    """Return one prepared structure per proposal tuple."""
    if config.mode == "proposal_structure":
        return [_proposal_structure(seq_tuple) for seq_tuple in input_sequences]

    if config.mode == "configured_structure":
        if config.configured_structure is None:
            raise ValueError("structure_preparation.configured_structure is required for configured_structure mode.")
        return [config.configured_structure for _ in input_sequences]

    if config.mode == "fampnn_pack_from_scaffold":
        fampnn_scaffold = config.scaffold_structure
        if fampnn_scaffold is None:
            raise ValueError("structure_preparation.scaffold_structure is required for fampnn_pack_from_scaffold mode.")
        return _fampnn_pack(input_sequences, config, lambda _seq_tuple: fampnn_scaffold)

    if config.mode == "fampnn_pack_from_proposal":
        return _fampnn_pack(input_sequences, config, _proposal_structure)

    if config.mode == "ligandmpnn_pack_from_scaffold":
        ligandmpnn_scaffold = config.scaffold_structure
        if ligandmpnn_scaffold is None:
            raise ValueError(
                "structure_preparation.scaffold_structure is required for ligandmpnn_pack_from_scaffold mode."
            )
        return _ligandmpnn_pack(input_sequences, config, lambda _seq_tuple: ligandmpnn_scaffold)

    if config.mode == "ligandmpnn_pack_from_proposal":
        return _ligandmpnn_pack(input_sequences, config, _proposal_structure)

    raise ValueError(f"Unknown structure preparation mode: {config.mode!r}")


def _proposal_structure(seq_tuple: tuple[Sequence, ...]) -> Structure:
    for seq in seq_tuple:
        if seq.structure is not None:
            return seq.structure
    raise ValueError("No proposal sequence has an attached structure.")


def _resolve_chain_sequence_map(
    seq_tuple: tuple[Sequence, ...],
    config: StructurePreparationConfig,
    scaffold: Structure,
) -> dict[str, str]:
    chain_ids = config.chain_ids
    if chain_ids is None:
        available = scaffold.get_chain_ids()
        if len(available) != len(seq_tuple):
            raise ValueError(
                "structure_preparation.chain_ids is required when the scaffold chain count does not match "
                f"the number of input sequences ({len(available)} chains vs {len(seq_tuple)} sequences)."
            )
        chain_ids = available
    if len(chain_ids) != len(seq_tuple):
        raise ValueError(f"structure_preparation.chain_ids has {len(chain_ids)} entries, expected {len(seq_tuple)}.")
    return {chain_id: seq.sequence for chain_id, seq in zip(chain_ids, seq_tuple, strict=True)}


def thread_sequences_onto_structure(scaffold: Structure, chain_sequences: dict[str, str]) -> Structure:
    """Return a PDB structure with ``chain_sequences`` threaded onto scaffold backbones."""
    struct = scaffold.gemmi_struct.clone()
    seen = set()
    for model in struct:
        for chain in model:
            sequence = chain_sequences.get(chain.name)
            if sequence is None:
                continue
            residues = [residue for residue in chain if _is_protein_residue(residue)]
            if len(sequence) != len(residues):
                raise ValueError(
                    f"Cannot thread sequence of length {len(sequence)} onto chain {chain.name!r} "
                    f"with {len(residues)} protein residues."
                )
            seen.add(chain.name)
            for residue, aa in zip(residues, sequence, strict=True):
                residue.name = AA_THREE_LETTER.get(aa.upper(), "GLY")
                _strip_sidechain_atoms(residue)

    missing = set(chain_sequences) - seen
    if missing:
        raise ValueError(f"Scaffold missing chain(s) requested for threading: {sorted(missing)}")

    return Structure(
        structure=_serialize_gemmi(struct, "pdb", source_format=scaffold.structure_format or "pdb"),
        structure_format="pdb",
        source="sequence-threaded-scaffold",
    )


def _fampnn_pack(
    input_sequences: list[tuple[Sequence, ...]],
    config: StructurePreparationConfig,
    scaffold_for: Callable[[tuple[Sequence, ...]], Structure],
) -> list[Structure]:
    threaded_inputs: list[FAMPNNStructureInput] = []
    for seq_tuple in input_sequences:
        scaffold = scaffold_for(seq_tuple)
        chain_map = _resolve_chain_sequence_map(seq_tuple, config, scaffold)
        threaded_inputs.append(
            FAMPNNStructureInput(
                structure=thread_sequences_onto_structure(scaffold, chain_map),
                fixed_positions=config.fixed_positions,
                fixed_sidechain_positions=config.fixed_sidechain_positions,
            )
        )
    packed = run_fampnn_pack(
        inputs=FAMPNNPackInput(inputs=threaded_inputs),
        config=config.fampnn_pack_config,
    )

    structures: list[Structure] = []
    for packed_structures in packed.packed_structures:
        if not packed_structures:
            raise ValueError(f"{config.mode} did not return a packed structure for a proposal.")
        # FAMPNN can generate multiple packing samples; structure preparation returns
        # one structure per proposal, preserving the previous first-sample behavior.
        structures.append(packed_structures[0])
    return structures


def _ligandmpnn_pack(
    input_sequences: list[tuple[Sequence, ...]],
    config: StructurePreparationConfig,
    scaffold_for: Callable[[tuple[Sequence, ...]], Structure],
) -> list[Structure]:
    chain_maps: list[dict[str, str]] = []
    threaded_inputs: list[InverseFoldingStructureInput] = []
    for seq_tuple in input_sequences:
        scaffold = scaffold_for(seq_tuple)
        chain_map = _resolve_chain_sequence_map(seq_tuple, config, scaffold)
        chain_maps.append(chain_map)
        threaded_inputs.append(
            InverseFoldingStructureInput(
                structure=thread_sequences_onto_structure(scaffold, chain_map),
                chains_to_redesign=ChainSelection.model_validate(list(chain_map)),
                fixed_positions=_all_threaded_positions(scaffold, chain_map),
            )
        )
    pack_config = config.ligandmpnn_pack_config.model_copy(
        update={
            "num_sequences_per_structure": 1,
            "batch_size": 1,
        }
    )
    packed = run_ligandmpnn_sample(
        inputs=InverseFoldingInput(inputs=threaded_inputs),
        config=pack_config,
    )

    structures: list[Structure] = []
    for design_set, chain_map in zip(packed.design_sets, chain_maps, strict=True):
        if len(design_set.complexes) != 1:
            raise ValueError(
                f"{config.mode} expected one packed structure per proposal, got {len(design_set.complexes)}."
            )
        design = design_set.complexes[0]
        for chain in design.chains:
            expected = chain_map.get(chain.id)
            if expected is not None and str(chain.sequence) != expected:
                raise ValueError(
                    f"LigandMPNN packing changed fixed chain {chain.id!r}: expected {expected}, got {chain.sequence}."
                )
        if design.structure is None:
            raise ValueError("LigandMPNN sampling did not return a packed structure.")
        structures.append(design.structure)
    return structures


def _all_threaded_positions(scaffold: Structure, chain_sequences: dict[str, str]) -> ResidueSelection:
    fixed = {}
    for chain_id in scaffold.get_chain_ids():
        positions = list(range(1, len(scaffold.get_chain_positions(chain_id)) + 1))
        sequence = chain_sequences.get(chain_id)
        if sequence is not None and len(positions) != len(sequence):
            raise ValueError(
                f"Cannot fix chain {chain_id!r}: scaffold has {len(positions)} positions but sequence has "
                f"{len(sequence)} residues."
            )
        fixed[chain_id] = positions
    return ResidueSelection(chains=fixed)


def _is_protein_residue(residue: Any) -> bool:
    return any(atom.name.strip() == "CA" for atom in residue)


def _strip_sidechain_atoms(residue: Any) -> None:
    for idx in range(len(residue) - 1, -1, -1):
        atom = residue[idx]
        if atom.name.strip() not in BACKBONE_ATOMS:
            del residue[idx]
