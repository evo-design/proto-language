"""Protein-DNA and protein-protein ipSAE interface constraints.

Scores interface confidence with ipSAE (Dunbrack 2025), a PAE-derived
interface-quality metric that is more selective than overall ipTM: it restricts to
residue pairs whose predicted aligned error is below a cutoff and rewards a tight,
low-error binder-target interface rather than an inflated whole-complex score.

Both constraints fold each candidate into one complex with the structure tool's
PAE matrix enabled, run the ``ipsae-scoring`` tool with one binder chain against
the target chain(s), and map the binder-target ipSAE in ``[0, 1]`` (higher is
better) to a cost where lower is better.

- ``protein-dna-ipsae`` folds the protein chain(s) (duplicated to
  ``num_protein_copies``) plus the DNA chain(s) (optionally appending the reverse
  complement when a single DNA strand is supplied), with the first protein chain
  as the binder and the DNA chain(s) as targets.
- ``protein-protein-ipsae`` folds the first input as the binder chain and every
  other input as a target chain. ipSAE is asymmetric, so it reads both directions
  from the tool's per-chain-pair rows and scores the one ``ipsae_direction`` picks.

Constraints:
- protein-dna-ipsae: Binder protein vs. target DNA ipSAE interface scoring.
- protein-protein-ipsae: Binder protein vs. target protein ipSAE interface scoring.

Examples:
    Reward strong protein-DNA interface confidence for a homodimer with AF3:

    >>> from proto_language.core import Constraint, Segment
    >>> protomer = Segment(length=120, sequence_type="protein")
    >>> operator = Segment(length=20, sequence_type="dna")
    >>> ipsae = Constraint(
    ...     inputs=[protomer, operator],
    ...     function=protein_dna_ipsae_constraint,
    ...     function_config={"structure_tool": "alphafold3", "num_protein_copies": 2},
    ... )

    Reward a confident binder-target interface with Boltz-2:

    >>> binder = Segment(length=80, sequence_type="protein")
    >>> target = Segment(length=90, sequence_type="protein")
    >>> ipsae = Constraint(
    ...     inputs=[binder, target],
    ...     function=protein_protein_ipsae_constraint,
    ...     function_config={"structure_tool": "boltz2"},
    ... )
"""

from collections.abc import Sequence as SequenceABC
from logging import getLogger
from typing import Any, ClassVar, Literal

import numpy as np
from proto_tools import (
    Complex,
    IPSAEScoringConfig,
    IPSAEScoringInput,
    predict_structures,
    run_ipsae_scoring,
)
from proto_tools.entities.structures.selection import ChainSelection, SingleChainSelection
from pydantic import field_validator

from proto_language.constraint.constraint_registry import constraint
from proto_language.constraint.protein_structure.structure_constraint_config import (
    PredictorConfig,
    StructureBasedConstraintConfig,
    predictor_config,
    resolve_structure_tool,
)
from proto_language.core import ConstraintOutput, Sequence
from proto_language.utils import MAX_ENERGY, MIN_ENERGY
from proto_language.utils.base import ConfigField

logger = getLogger(__name__)

_DNA_COMPLEMENT = str.maketrans("ACGT", "TGCA")


def _reverse_complement(seq: str) -> str:
    """Return the reverse complement of a DNA sequence (ACGT alphabet)."""
    return seq.upper().translate(_DNA_COMPLEMENT)[::-1]


class ProteinDNAIpsaeConfig(StructureBasedConstraintConfig):
    """Config for the protein-DNA ipSAE interface constraint.

    Runs a structure prediction for the protein-DNA complex (with the PAE matrix
    enabled) and scores the binder protein vs. target DNA interface with ipSAE
    (Dunbrack 2025). ipSAE restricts to residue pairs with predicted aligned
    error below ``pae_cutoff`` (and CA-CA distance below ``distance_cutoff``),
    yielding a value in ``[0, 1]`` (higher = better) that is compared against
    ``desired_ipsae`` to produce a cost in ``[0, 1]`` (lower = better).

    Attributes:
        num_protein_copies (int): Number of protein monomer copies in the
            complex (2 = homodimer, 1 = monomer). If the input already contains
            this many protein chains, no duplication is performed.
        desired_ipsae (float): Target binder-target ipSAE. The score is 0.0
            (best) once this value is reached.
        include_reverse_complement (bool): If True, append the reverse-complement
            DNA strand when the input has only one DNA sequence.
        pae_cutoff (float): PAE threshold (Å) for interface residue detection,
            forwarded to the ipSAE tool.
        distance_cutoff (float): CA-CA distance cutoff (Å) for contact detection,
            forwarded to the ipSAE tool.
        structure_tool (Literal['esmfold2', 'alphafold3', 'boltz2', 'protenix', 'mol1', 'opendde', 'opendde_v2']): Structure-prediction tool; defaults to a DNA-capable predictor (alphafold3).
        esmfold_config (ESMFoldConfig): Unused; ESMFold is protein-only.
        esmfold2_config (ESMFold2Config): ESMFold2 config (used when structure_tool="esmfold2").
        alphafold3_config (AlphaFold3Config): AlphaFold3 config (used when structure_tool="alphafold3").
        boltz2_config (Boltz2Config): Boltz2 config (used when structure_tool="boltz2").
        chai1_config (Chai1Config): Inherited; unused (the Chai-1 wrapper does not fold DNA).
        protenix_config (ProtenixConfig): Protenix config (used when structure_tool="protenix").
        alphafold2_config (AlphaFold2Config): Unused; AlphaFold2 is protein-only.
        alphafold2_binder_config (AlphaFold2BinderStructureConfig): Unused; AF2 binder is protein-only.
        alphafold2_hallucination_config (AlphaFold2DesignStructureConfig): Unused; the AF2 design backends are protein-only.
        alphafold2_fixbb_config (AlphaFold2FixBBStructureConfig): Unused; the AF2 design backends are protein-only.
        mol1_config (Mol1Config): Mol-1 config (used when structure_tool="mol1").
        opendde_config (OpenDDEConfig): OpenDDE config (used when structure_tool="opendde").
        opendde_v2_config (OpenDDEV2Config): OpenDDE-v2 config (used when structure_tool="opendde_v2").
        rf3_config (RF3Config): Inherited; unused (RF3 emits no PAE matrix).
    """

    num_protein_copies: int = ConfigField(
        title="Protein Copies",
        default=2,
        ge=1,
        description="Protein monomer copies in the complex (2=homodimer, 1=monomer); reuses input chains first.",
    )
    desired_ipsae: float = ConfigField(
        title="Desired Prot-DNA ipSAE",
        default=0.5,
        gt=0.0,
        description="Target binder-target ipSAE in [0,1]. Score is 0 when achieved.",
    )
    include_reverse_complement: bool = ConfigField(
        title="Include Rev Complement",
        default=True,
        description="Add the reverse-complement DNA strand when the input has only one DNA sequence.",
    )
    pae_cutoff: float = ConfigField(
        title="PAE Cutoff",
        default=10.0,
        gt=0.0,
        description="PAE threshold (Angstrom) for ipSAE interface residue detection.",
    )
    distance_cutoff: float = ConfigField(
        title="Distance Cutoff",
        default=10.0,
        gt=0.0,
        description="CA-CA distance cutoff (Angstrom) for ipSAE contact detection.",
    )
    structure_tool: Literal["esmfold2", "alphafold3", "boltz2", "protenix", "mol1", "opendde", "opendde_v2"] = (
        ConfigField(
            title="Structure Prediction Tool",
            default="alphafold3",
            description="Protein-DNA predictor; must model nucleic acids, e.g. esmfold2/alphafold3/boltz2/opendde.",
        )
    )

    @field_validator("num_protein_copies")
    @classmethod
    def _validate_copies(cls, value: int) -> int:
        """Ensure at least one protein copy is requested."""
        if value < 1:
            raise ValueError("num_protein_copies must be >= 1")
        return value


def _build_chain_layout(
    candidate: tuple[Sequence, ...],
    config: ProteinDNAIpsaeConfig,
    cand_idx: int,
) -> tuple[list[dict[str, str]], list[int], list[int]]:
    """Build the prediction chain list and protein/DNA chain-index layout.

    Protein chains are duplicated up to ``num_protein_copies`` and the reverse
    complement DNA strand is appended when a single DNA strand is supplied and
    ``include_reverse_complement`` is set, mirroring the chain-pair ipTM
    constraint so chain IDs line up with the predicted structure.

    Args:
        candidate (tuple[Sequence, ...]): One candidate's input sequences.
        config (ProteinDNAIpsaeConfig): Validated constraint config.
        cand_idx (int): Candidate index, used only for error messages.

    Returns:
        tuple[list[dict[str, str]], list[int], list[int]]: The chain dicts to
            fold, the protein chain indices, and the DNA chain indices.

    Raises:
        ValueError: If the candidate lacks a protein or a DNA sequence.
    """
    proteins = [seq for seq in candidate if seq.sequence_type == "protein"]
    dnas = [seq for seq in candidate if seq.sequence_type == "dna"]

    if not proteins:
        raise ValueError(f"Candidate {cand_idx}: ipSAE constraint requires at least one protein sequence.")
    if not dnas:
        raise ValueError(f"Candidate {cand_idx}: ipSAE constraint requires at least one DNA sequence.")

    chains: list[dict[str, str]] = []
    protein_indices: list[int] = []
    dna_indices: list[int] = []
    chain_idx = 0

    # Add protein chains, duplicating to reach num_protein_copies.
    protein_seqs = [p.sequence for p in proteins]
    while len(protein_seqs) < config.num_protein_copies:
        protein_seqs.append(proteins[0].sequence)

    for pseq in protein_seqs:
        chains.append({"sequence": pseq, "entity_type": "protein"})
        protein_indices.append(chain_idx)
        chain_idx += 1

    # Add DNA chains, optionally adding the reverse complement strand.
    dna_seqs = [d.sequence for d in dnas]
    if len(dna_seqs) == 1 and config.include_reverse_complement:
        dna_seqs.append(_reverse_complement(dna_seqs[0]))

    for dseq in dna_seqs:
        chains.append({"sequence": dseq, "entity_type": "dna"})
        dna_indices.append(chain_idx)
        chain_idx += 1

    return chains, protein_indices, dna_indices


def _tool_config_with_pae(config: StructureBasedConstraintConfig, tool: str | None = None) -> PredictorConfig:
    """Return a tool config with the PAE matrix enabled when supported.

    ipSAE needs ``structure.metrics['pae']``, which predictors only emit when
    ``include_pae_matrix=True`` — and every predictor defaults it off, so this
    copies the tool config and flips the field on when present.

    Args:
        config (StructureBasedConstraintConfig): Validated constraint config.
        tool (str | None): Concrete predictor whose config to use; ``None`` uses the
            active tool config.

    Returns:
        PredictorConfig: The tool config, with ``include_pae_matrix=True`` if the field
            exists on it; otherwise the unmodified tool config.
    """
    tool_config = predictor_config(config.tool_config if tool is None else config.config_for_tool(tool))
    if "include_pae_matrix" in type(tool_config).model_fields:
        return tool_config.model_copy(update={"include_pae_matrix": True})
    return tool_config


def _ipsae_score(ipsae: float, desired_ipsae: float) -> float:
    """Map a binder-target ipSAE in ``[0, 1]`` to a cost in ``[0, 1]``.

    Returns ``MIN_ENERGY`` (best) once ``ipsae >= desired_ipsae`` and
    ``MAX_ENERGY`` (worst) when ipSAE is 0, linearly interpolating between.

    Args:
        ipsae (float): Binder-target ipSAE from the ipSAE tool (higher = better).
        desired_ipsae (float): Target ipSAE at which the cost reaches 0.

    Returns:
        float: Clipped cost in ``[MIN_ENERGY, MAX_ENERGY]`` (lower = better).
    """
    return float(np.clip((desired_ipsae - ipsae) / desired_ipsae, MIN_ENERGY, MAX_ENERGY))


@constraint(
    key="protein-dna-ipsae",
    label="Protein-DNA ipSAE",
    config=ProteinDNAIpsaeConfig,
    description=(
        "Score protein-DNA interface confidence with ipSAE (Dunbrack 2025), folding the protein-DNA "
        "complex and scoring the binder protein vs. target DNA interface."
    ),
    uses_gpu=True,
    tools_called=[
        "esmfold2-prediction",
        "alphafold3-prediction",
        "boltz2-prediction",
        "protenix-prediction",
        "mol1-prediction",
        "opendde-prediction",
        "opendde-v2-prediction",
        "ipsae-scoring",
    ],
    category="protein_structure",
    supported_sequence_types=["protein", "dna"],
    input_labels=None,
)
def protein_dna_ipsae_constraint(
    input_sequences: list[tuple[Sequence, ...]],
    config: ProteinDNAIpsaeConfig,
) -> list[ConstraintOutput]:
    """Score protein-DNA interface confidence with ipSAE.

    For each candidate complex:

    1. Separate protein and DNA sequences from the input tuple.
    2. Build a complex with ``num_protein_copies`` protein chains and all DNA
       chains (optionally appending the reverse complement of a single strand).
    3. Run the configured structure predictor with the PAE matrix enabled and
       read ``structure.metrics['pae']``.
    4. Run ``ipsae-scoring`` with the first protein chain as the binder and the
       DNA chain(s) as the targets, reading the binder-target ipSAE.
    5. Score: 0.0 (best) when ipSAE >= ``desired_ipsae``, 1.0 (worst) when 0.

    A fold returned without the requested PAE matrix is a backend failure and
    raises, as in ``protein-protein-ipsae``.

    **Supported tools**: any DNA-capable ``StructureBasedConstraintConfig``
    predictor that emits the per-residue PAE matrix (AlphaFold3 / Boltz2 /
    Protenix); ``include_pae_matrix`` is enabled automatically here.

    Args:
        input_sequences (list[tuple[Sequence, ...]]): Per-proposal tuples of
            protein and DNA input sequences.
        config (ProteinDNAIpsaeConfig): Validated constraint config.

    Returns:
        list[ConstraintOutput]: Per-proposal score in ``[0, 1]`` (lower is
            better) with ``ipsae`` / ``desired_ipsae`` / ``binder_chain`` /
            ``target_chains`` / ``structure_tool`` / ``pdb_output`` metadata and
            the predicted Structure on slot 0.

    Raises:
        ValueError: If a candidate lacks a protein or a DNA sequence.
        RuntimeError: If the predictor returns the wrong number of structures, or a
            structure without the requested PAE matrix.

    Examples:
        Programming a protein-DNA operator complex with AlphaFold3:

        >>> from proto_language.core import Constraint, Segment
        >>> protomer = Segment(length=120, sequence_type="protein")
        >>> operator = Segment(length=20, sequence_type="dna")
        >>> ipsae = Constraint(
        ...     inputs=[protomer, operator],
        ...     function=protein_dna_ipsae_constraint,
        ...     function_config={"structure_tool": "alphafold3", "num_protein_copies": 2},
        ... )
    """
    if not input_sequences:
        return []

    complexes: list[Complex] = []
    layouts: list[tuple[list[int], list[int]]] = []
    for cand_idx, candidate in enumerate(input_sequences):
        chains, protein_indices, dna_indices = _build_chain_layout(candidate, config, cand_idx)
        complexes.append(Complex.model_validate({"chains": chains}))
        layouts.append((protein_indices, dna_indices))

    output = predict_structures(complexes, config.structure_tool, _tool_config_with_pae(config), msas=None)
    if len(output.structures) != len(input_sequences):
        raise RuntimeError(f"ipSAE: expected {len(input_sequences)} predictions, got {len(output.structures)}.")

    results: list[ConstraintOutput] = []
    for cand_idx, (structure_obj, candidate_tuple) in enumerate(zip(output.structures, input_sequences, strict=True)):
        protein_indices, dna_indices = layouts[cand_idx]
        n_segments = len(candidate_tuple)

        chain_ids = structure_obj.get_chain_ids()
        binder = chain_ids[protein_indices[0]]
        targets = [chain_ids[i] for i in dna_indices]

        if structure_obj.metrics.get("pae") is None:
            raise RuntimeError(
                f"Candidate {cand_idx}: {config.structure_tool} returned no PAE matrix although it was requested."
            )

        ipsae_out = run_ipsae_scoring(
            IPSAEScoringInput(
                structure=structure_obj,
                binder_chain=SingleChainSelection(chain=binder),
                target_chains=ChainSelection(chains=targets),
            ),
            IPSAEScoringConfig(
                pae_cutoff=config.pae_cutoff,
                distance_cutoff=config.distance_cutoff,
                device="cpu",
            ),
        )
        if ipsae_out.metrics.primary_value is None:
            logger.warning(
                "Candidate %d: ipSAE tool returned no primary value; returning worst ipSAE score.",
                cand_idx,
            )
            results.append(ConstraintOutput(score=MAX_ENERGY, metadata={"ipsae_error": "ipsae value unavailable"}))
            continue

        ipsae = float(ipsae_out.metrics.primary_value)
        score = _ipsae_score(ipsae, config.desired_ipsae)

        metadata: dict[str, object] = {
            "ipsae": ipsae,
            "desired_ipsae": config.desired_ipsae,
            "binder_chain": binder,
            "target_chains": targets,
            "structure_tool": config.structure_tool,
            "pdb_output": structure_obj.structure_pdb,
        }
        results.append(
            ConstraintOutput(
                score=score,
                metadata=metadata,
                structures=(structure_obj,) + (None,) * (n_segments - 1),
            )
        )

    return results


# ============================================================================
# protein-protein-ipsae
# ============================================================================

# Predictors refused for protein-protein ipSAE, with the reason; every other choice emits
# a per-residue PAE matrix for protein complexes when ``include_pae_matrix=True``.
_NO_ALIGNED_PAE_TOOLS: dict[str, str] = {
    "esmfold": "its multi-chain PAE matrix includes the inter-chain linker, so it does not align with the residues",
    "alphafold2_binder": "it is a template-based binder backend, not a predict_structures predictor",
    "alphafold2_hallucination": "it designs a single chain, so there is no chain pair",
    "alphafold2_fixbb": "it designs a single chain, so there is no chain pair",
    "rf3": "it emits no per-token PAE matrix (RF3Config rejects include_pae_matrix)",
}


class ProteinProteinIpsaeConfig(StructureBasedConstraintConfig):
    """Config for the protein-protein ipSAE interface constraint.

    Folds the binder (first input) with the target chain(s) (every other input),
    with the PAE matrix enabled, and scores the binder-target interface with ipSAE
    (Dunbrack 2025). ipSAE is asymmetric: ``binder_to_target`` aligns on each binder
    residue and averages over target residues whose PAE is below ``pae_cutoff``
    (the IPSAE ``asym`` row binder, target); ``target_to_binder`` is the reverse.
    ``max`` is the ipsae-scoring tool's headline value; ``min`` requires both
    directions to be confident. With several target chains the best-scoring target
    is used. The value in ``[0, 1]`` (higher = better) is compared against
    ``desired_ipsae`` to produce a cost in ``[0, 1]`` (lower = better).

    Attributes:
        desired_ipsae (float): Target binder-target ipSAE. The score is 0.0
            (best) once this value is reached.
        ipsae_direction (Literal['max', 'min', 'binder_to_target', 'target_to_binder']): Which ipSAE
            direction drives the score.
        pae_cutoff (float): PAE threshold (Å) for interface residue detection,
            forwarded to the ipSAE tool.
        distance_cutoff (float): CA-CA distance cutoff (Å) for contact detection,
            forwarded to the ipSAE tool.
        structure_tool (Literal['auto', 'esmfold2', 'alphafold3', 'boltz2', 'chai1', 'protenix', 'mol1', 'opendde', 'opendde_v2', 'alphafold2']): Structure-prediction tool; must emit a per-residue PAE matrix (auto resolves to esmfold2).
        esmfold_config (ESMFoldConfig): Unused; ESMFold's multi-chain PAE matrix includes its linker.
        esmfold2_config (ESMFold2Config): ESMFold2 config (used when structure_tool="esmfold2" or "auto").
        alphafold3_config (AlphaFold3Config): AlphaFold3 config (used when structure_tool="alphafold3").
        boltz2_config (Boltz2Config): Boltz2 config (used when structure_tool="boltz2").
        chai1_config (Chai1Config): Chai1 config (used when structure_tool="chai1").
        protenix_config (ProtenixConfig): Protenix config (used when structure_tool="protenix").
        mol1_config (Mol1Config): Mol-1 config (used when structure_tool="mol1").
        opendde_config (OpenDDEConfig): OpenDDE config (used when structure_tool="opendde").
        opendde_v2_config (OpenDDEV2Config): OpenDDE-v2 config (used when structure_tool="opendde_v2").
        alphafold2_config (AlphaFold2Config): AlphaFold2 multimer config (used when structure_tool="alphafold2").
        alphafold2_binder_config (AlphaFold2BinderStructureConfig): Unused; the AF2 binder backend is refused.
        alphafold2_hallucination_config (AlphaFold2DesignStructureConfig): Unused; the AF2 design backends are refused.
        alphafold2_fixbb_config (AlphaFold2FixBBStructureConfig): Unused; the AF2 design backends are refused.
        rf3_config (RF3Config): Unused; RF3 emits no PAE matrix.
    """

    desired_ipsae: float = ConfigField(
        title="Desired ipSAE",
        default=0.5,
        gt=0.0,
        le=1.0,
        description="Target binder-target ipSAE in (0,1]. Score is 0 when achieved.",
    )
    ipsae_direction: Literal["max", "min", "binder_to_target", "target_to_binder"] = ConfigField(
        title="ipSAE Direction",
        default="max",
        description="ipSAE direction to score: max/min of both, binder_to_target, or target_to_binder.",
    )
    pae_cutoff: float = ConfigField(
        title="PAE Cutoff",
        default=10.0,
        gt=0.0,
        description="PAE threshold (Angstrom) for ipSAE interface residue detection.",
    )
    distance_cutoff: float = ConfigField(
        title="Distance Cutoff",
        default=10.0,
        gt=0.0,
        description="CA-CA distance cutoff (Angstrom) for ipSAE contact detection.",
    )
    structure_tool: Literal[
        "auto", "esmfold2", "alphafold3", "boltz2", "chai1", "protenix", "mol1", "opendde", "opendde_v2", "alphafold2"
    ] = ConfigField(
        title="Structure Prediction Tool",
        default="auto",
        description="Complex predictor that emits a per-residue PAE matrix; auto uses esmfold2.",
    )

    _refused_tool_reasons: ClassVar[dict[str, str]] = {
        tool: f"cannot score protein-protein ipSAE: {reason}" for tool, reason in _NO_ALIGNED_PAE_TOOLS.items()
    }


def _directional_ipsae(
    chain_pair_results: SequenceABC[Any],
    binder: str,
    targets: list[str],
) -> dict[str, dict[str, float]]:
    """Read both ipSAE directions per target chain from the tool's ``asym`` rows.

    The IPSAE ``asym`` row ``(chain1, chain2)`` holds ipSAE aligned on ``chain1``
    residues and scored over ``chain2`` residues, so ``(binder, target)`` is
    binder-to-target and ``(target, binder)`` is target-to-binder.

    Args:
        chain_pair_results (SequenceABC[Any]): The tool's ``ChainPairScores`` rows.
        binder (str): Binder chain ID.
        targets (list[str]): Target chain IDs.

    Returns:
        dict[str, dict[str, float]]: Per target chain, its ``binder_to_target``,
            ``target_to_binder``, ``max`` and ``min`` ipSAE.

    Raises:
        RuntimeError: If the tool output lacks a directional row for a binder-target pair.
    """
    asym = {(row.chain1, row.chain2): float(row.ipsae) for row in chain_pair_results if row.pair_type == "asym"}
    per_target: dict[str, dict[str, float]] = {}
    for target in targets:
        if (binder, target) not in asym or (target, binder) not in asym:
            raise RuntimeError(
                f"ipsae: no asym rows for binder {binder!r} and target {target!r}; got pairs {sorted(asym)}."
            )
        forward, reverse = asym[(binder, target)], asym[(target, binder)]
        per_target[target] = {
            "binder_to_target": forward,
            "target_to_binder": reverse,
            "max": max(forward, reverse),
            "min": min(forward, reverse),
        }
    return per_target


@constraint(
    key="protein-protein-ipsae",
    label="Protein-Protein ipSAE",
    config=ProteinProteinIpsaeConfig,
    description=(
        "Score protein-protein interface confidence with ipSAE (Dunbrack 2025), folding the binder "
        "(first input) with the target chain(s) and scoring the binder-target interface."
    ),
    uses_gpu=True,
    tools_called=[
        "esmfold2-prediction",
        "alphafold3-prediction",
        "boltz2-prediction",
        "chai1-prediction",
        "protenix-prediction",
        "mol1-prediction",
        "opendde-prediction",
        "opendde-v2-prediction",
        "alphafold2-prediction",
        "ipsae-scoring",
    ],
    category="protein_structure",
    supported_sequence_types=["protein"],
    input_labels=None,
)
def protein_protein_ipsae_constraint(
    input_sequences: list[tuple[Sequence, ...]],
    config: ProteinProteinIpsaeConfig,
) -> list[ConstraintOutput]:
    """Score protein-protein interface confidence with ipSAE.

    For each candidate:

    1. Fold the first input (binder) and every other input (one target chain each)
       as one complex with the configured predictor, PAE matrix enabled.
    2. Run ``ipsae-scoring`` with the binder chain against the target chains.
    3. Read both ipSAE directions per target from the tool's ``asym`` rows, take the
       ``ipsae_direction`` value, and keep the best target chain.
    4. Score: 0.0 (best) when ipSAE >= ``desired_ipsae``, 1.0 (worst) when 0.

    **Supported tools**: ESMFold2 (``auto``), AlphaFold3, Boltz2, Chai1, Protenix,
    OpenDDE, AlphaFold2 multimer; ``include_pae_matrix`` is enabled automatically.

    Args:
        input_sequences (list[tuple[Sequence, ...]]): Per-proposal tuples of the
            binder followed by one or more target protein sequences.
        config (ProteinProteinIpsaeConfig): Validated constraint config.

    Returns:
        list[ConstraintOutput]: Per-proposal score in ``[0, 1]`` (lower is better)
            with ``ipsae`` / ``ipsae_direction`` / ``ipsae_binder_to_target`` /
            ``ipsae_target_to_binder`` / ``desired_ipsae`` / ``binder_chain`` /
            ``target_chains`` / ``ipsae_target_chain`` / ``structure_tool`` /
            ``pdb_output`` metadata and the predicted Structure on slot 0.

    Raises:
        ValueError: If a proposal has fewer than two inputs.
        RuntimeError: If the predictor returns the wrong number of structures or
            chains or no PAE matrix, or the ipSAE output lacks or contradicts the
            directional rows.

    Examples:
        Scoring a designed binder against a fixed target with Boltz-2:

        >>> from proto_language.core import Constraint, Segment
        >>> binder = Segment(length=80, sequence_type="protein")
        >>> target = Segment(length=90, sequence_type="protein")
        >>> ipsae = Constraint(
        ...     inputs=[binder, target],
        ...     function=protein_protein_ipsae_constraint,
        ...     function_config={"structure_tool": "boltz2", "ipsae_direction": "min"},
        ... )
    """
    if not input_sequences:
        return []
    for cand_idx, candidate in enumerate(input_sequences):
        if len(candidate) < 2:
            raise ValueError(
                f"Candidate {cand_idx}: protein-protein-ipsae needs a binder and at least one target input, "
                f"got {len(candidate)} input(s)."
            )

    complexes = [
        Complex.model_validate({"chains": [{"sequence": seq.sequence, "entity_type": "protein"} for seq in candidate]})
        for candidate in input_sequences
    ]
    tool = resolve_structure_tool(config.structure_tool, complexes)
    output = predict_structures(complexes, tool, _tool_config_with_pae(config, tool), msas=None)
    if len(output.structures) != len(input_sequences):
        raise RuntimeError(f"ipSAE: expected {len(input_sequences)} predictions, got {len(output.structures)}.")

    scoring_config = IPSAEScoringConfig(pae_cutoff=config.pae_cutoff, distance_cutoff=config.distance_cutoff)
    results: list[ConstraintOutput] = []
    for cand_idx, (structure_obj, candidate) in enumerate(zip(output.structures, input_sequences, strict=True)):
        chain_ids = structure_obj.get_chain_ids()
        if len(chain_ids) != len(candidate):
            raise RuntimeError(
                f"Candidate {cand_idx}: {tool} returned chains {chain_ids} for {len(candidate)} input chains."
            )
        if structure_obj.metrics.get("pae") is None:
            raise RuntimeError(f"Candidate {cand_idx}: {tool} returned no PAE matrix although it was requested.")
        binder, targets = chain_ids[0], list(chain_ids[1:])

        ipsae_out = run_ipsae_scoring(
            IPSAEScoringInput(
                structure=structure_obj,
                binder_chain=SingleChainSelection(chain=binder),
                target_chains=ChainSelection(chains=targets),
            ),
            scoring_config,
        )
        per_target = _directional_ipsae(ipsae_out.metrics.chain_pair_results, binder, targets)
        headline = float(ipsae_out.metrics.ipsae)
        best_max = max(values["max"] for values in per_target.values())
        if abs(best_max - headline) > 1e-6:
            raise RuntimeError(
                f"Candidate {cand_idx}: ipsae asym rows give max {best_max:.6f} but the tool reports {headline:.6f}."
            )

        best_target = max(targets, key=lambda target: per_target[target][config.ipsae_direction])
        ipsae = per_target[best_target][config.ipsae_direction]
        metadata: dict[str, object] = {
            "ipsae": ipsae,
            "ipsae_direction": config.ipsae_direction,
            "ipsae_binder_to_target": per_target[best_target]["binder_to_target"],
            "ipsae_target_to_binder": per_target[best_target]["target_to_binder"],
            "desired_ipsae": config.desired_ipsae,
            "binder_chain": binder,
            "target_chains": targets,
            "ipsae_target_chain": best_target,
            "structure_tool": tool,
            "pdb_output": structure_obj.structure_pdb,
        }
        results.append(
            ConstraintOutput(
                score=_ipsae_score(ipsae, config.desired_ipsae),
                metadata=metadata,
                structures=(structure_obj,) + (None,) * (len(candidate) - 1),
            )
        )

    return results
