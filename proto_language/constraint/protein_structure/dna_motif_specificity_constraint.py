"""DNA motif specificity constraints powered by NA-MPNN and DeepPBS.

These constraints score how preferentially a designed protein reads its target
DNA motif over a set of off-target motifs. A protein-DNA complex is predicted
(or reused) for each candidate, a per-position base-preference matrix (PPM) is
predicted by NA-MPNN or DeepPBS, and the target motif's specificity advantage
over the best off-target is scored. The score is 0.0 when the target beats every
off-target by at least ``desired_margin`` and rises to 1.0 as the advantage
vanishes.

Examples:
    >>> # cfg = NAMPNNMotifSpecificityConfig(
    >>> #     target_motif="TACGATATATCGTG", off_target_motifs=["GTATTATATAAGAC"],
    >>> #     dna_indices=list(range(10, 24)), structure_tool="alphafold3")
    >>> # na_mpnn_motif_specificity_constraint([(protein_seq, dna_seq)], cfg)
"""

import logging
from collections.abc import Callable
from collections.abc import Sequence as TypingSequence
from typing import Any, Literal

import numpy as np
from proto_tools import (
    DeepPBSSpecificityConfig,
    DeepPBSSpecificityInput,
    NAMPNNSpecificityConfig,
    NAMPNNSpecificityInput,
    run_deeppbs_specificity,
    run_na_mpnn_specificity,
)
from pydantic import field_validator, model_validator

from proto_language.constraint.constraint_registry import constraint
from proto_language.constraint.protein_structure.dna_binding_structure_helper import resolve_structure_paths
from proto_language.constraint.protein_structure.structure_constraint_config import StructureBasedConstraintConfig
from proto_language.core import ConstraintOutput, Sequence
from proto_language.utils import MAX_ENERGY
from proto_language.utils.base import ConfigField

logger = logging.getLogger(__name__)

DNA_ORDER = "ACGT"
DNA_TO_INT = {base: idx for idx, base in enumerate(DNA_ORDER)}
MIN_PROB = 1e-8


class _BaseDNAMotifSpecificityConfig(StructureBasedConstraintConfig):
    """Shared configuration for DNA motif specificity constraints.

    Attributes:
        target_motif (str): Target DNA motif in the A/C/G/T alphabet.
        off_target_motifs (list[str]): Off-target motifs (same length as the target)
            used to compute the specificity margin.
        dna_indices (list[int]): 0-based DNA positions mapped to motif positions
            (required and used only when scoring_mode='cross_entropy').
        desired_margin (float): Specificity advantage at which the term is satisfied
            (cross-entropy margin in cross_entropy mode; log-prob scale in sliding_logprob mode).
            The default (1.0) suits the default sliding_logprob mode; for cross_entropy, where
            the advantage is bounded in [0, 1], set a smaller value (e.g. ~0.2).
        dna_chain_label (int): Index of the DNA chain the motif is read on, counting the
            candidate's DNA chains in order (0 is the first DNA chain, even behind a protein
            chain); ``dna_indices`` index that strand's bases.
        scoring_mode (Literal['cross_entropy', 'sliding_logprob']): Motif scoring mode
            (fixed-index cross-entropy or sliding-window log-prob).
        structure_tool (Literal['esmfold2', 'alphafold3', 'boltz2', 'protenix', 'mol1', 'opendde', 'opendde_v2', 'rf3']): Structure-prediction tool (must be DNA-capable).
        esmfold_config (ESMFoldConfig): Unused; ESMFold is protein-only.
        esmfold2_config (ESMFold2Config): ESMFold2 config (used when structure_tool="esmfold2").
        alphafold3_config (AlphaFold3Config): AlphaFold3 config (used when structure_tool="alphafold3").
        boltz2_config (Boltz2Config): Boltz2 config (used when structure_tool="boltz2").
        chai1_config (Chai1Config): Inherited; unused (the Chai-1 wrapper does not fold DNA).
        protenix_config (ProtenixConfig): Protenix config (used when structure_tool="protenix").
        rf3_config (RF3Config): RF3 config (used when structure_tool="rf3").
        alphafold2_config (AlphaFold2Config): Unused; AlphaFold2 is protein-only.
        alphafold2_binder_config (AlphaFold2BinderStructureConfig): Unused; AF2 binder is protein-only.
        alphafold2_hallucination_config (AlphaFold2DesignStructureConfig): Unused; the AF2 design backends are protein-only.
        alphafold2_fixbb_config (AlphaFold2FixBBStructureConfig): Unused; the AF2 design backends are protein-only.
    """

    target_motif: str = ConfigField(
        title="Target Motif",
        description="Target DNA motif in A/C/G/T alphabet.",
    )
    off_target_motifs: list[str] = ConfigField(
        title="Off-target Motifs",
        description="Off-target motifs used for the specificity margin.",
    )
    dna_indices: list[int] = ConfigField(
        title="DNA Indices",
        default_factory=list,
        description="0-based DNA indices mapped to motif positions (required only when scoring_mode='cross_entropy').",
    )
    desired_margin: float = ConfigField(
        title="Desired Margin",
        default=1.0,
        gt=0.0,
        description="Specificity advantage satisfying the term; scale follows scoring_mode (CE or log-prob).",
    )
    dna_chain_label: int = ConfigField(
        title="DNA Chain Label",
        default=0,
        ge=0,
        description="Index of the DNA chain the motif is read on, among the DNA chains in order (0 = first).",
    )
    scoring_mode: Literal["cross_entropy", "sliding_logprob"] = ConfigField(
        title="Scoring Mode",
        default="sliding_logprob",
        description="Motif scoring: fixed-index cross_entropy or sliding-window log-prob.",
    )
    structure_tool: Literal["esmfold2", "alphafold3", "boltz2", "protenix", "mol1", "opendde", "opendde_v2", "rf3"] = (
        ConfigField(
            title="Structure Prediction Tool",
            default="alphafold3",
            description="Protein-DNA predictor; must model nucleic acids, e.g. esmfold2/alphafold3/boltz2/opendde.",
        )
    )

    @field_validator("target_motif", mode="before")
    @classmethod
    def normalize_target_motif(cls, value: str) -> str:
        """Normalize and validate the target motif string."""
        if not isinstance(value, str):
            raise TypeError("target_motif must be a string")
        normalized = value.strip().upper()
        if not normalized:
            raise ValueError("target_motif cannot be empty")
        if any(base not in DNA_TO_INT for base in normalized):
            raise ValueError("target_motif must only contain A, C, G, T")
        return normalized

    @field_validator("off_target_motifs", mode="before")
    @classmethod
    def normalize_off_targets(cls, value: TypingSequence[str]) -> list[str]:
        """Normalize and validate the off-target motif strings."""
        if not isinstance(value, (list, tuple)):
            raise TypeError("off_target_motifs must be a list of motif strings")
        normalized = [str(item).strip().upper() for item in value]
        if not normalized:
            raise ValueError("off_target_motifs must contain at least one motif")
        for motif in normalized:
            if not motif:
                raise ValueError("off_target_motifs cannot contain empty motifs")
            if any(base not in DNA_TO_INT for base in motif):
                raise ValueError("off_target_motifs entries must only contain A, C, G, T")
        return normalized

    @field_validator("dna_indices")
    @classmethod
    def validate_dna_indices(cls, value: list[int]) -> list[int]:
        """Validate explicit DNA indices (presence is checked per scoring_mode)."""
        if any(idx < 0 for idx in value):
            raise ValueError("dna_indices must be non-negative")
        if len(set(value)) != len(value):
            raise ValueError("dna_indices must be unique")
        return value

    @model_validator(mode="after")
    def validate_lengths(self) -> "_BaseDNAMotifSpecificityConfig":
        """Enforce motif-length consistency (dna_indices only required for cross_entropy)."""
        motif_len = len(self.target_motif)
        for motif in self.off_target_motifs:
            if len(motif) != motif_len:
                raise ValueError("All off_target_motifs must match target_motif length")
        if self.scoring_mode == "cross_entropy":
            if not self.dna_indices:
                raise ValueError("dna_indices is required when scoring_mode='cross_entropy'")
            if len(self.dna_indices) != motif_len:
                raise ValueError("target_motif length must match dna_indices length")
        return self


class NAMPNNMotifSpecificityConfig(_BaseDNAMotifSpecificityConfig):
    """Config for the na-mpnn-motif-specificity constraint.

    Attributes:
        target_motif (str): Target DNA motif in the A/C/G/T alphabet.
        off_target_motifs (list[str]): Off-target motifs (same length as the target).
        dna_indices (list[int]): 0-based DNA positions mapped to motif positions
            (required and used only when scoring_mode='cross_entropy').
        desired_margin (float): Specificity advantage at which the term is satisfied
            (cross-entropy margin in cross_entropy mode; log-prob scale in sliding_logprob mode).
            The default (1.0) suits the default sliding_logprob mode; for cross_entropy, where
            the advantage is bounded in [0, 1], set a smaller value (e.g. ~0.2).
        dna_chain_label (int): Index of the DNA chain the motif is read on, among the DNA chains (0 = first).
        scoring_mode (Literal['cross_entropy', 'sliding_logprob']): Fixed-index cross-entropy or sliding log-prob.
        na_mpnn_config (NAMPNNSpecificityConfig): Tool config for na-mpnn-specificity predictions.
        structure_tool (Literal['esmfold2', 'alphafold3', 'boltz2', 'protenix', 'mol1', 'opendde', 'opendde_v2', 'rf3']): Structure-prediction tool (must be DNA-capable).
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
        rf3_config (RF3Config): RF3 config (used when structure_tool="rf3").
    """

    na_mpnn_config: NAMPNNSpecificityConfig = ConfigField(
        title="NA-MPNN Config",
        default_factory=NAMPNNSpecificityConfig,
        description="Tool config for na-mpnn-specificity predictions.",
    )


class DeepPBSMotifSpecificityConfig(_BaseDNAMotifSpecificityConfig):
    """Config for the deeppbs-motif-specificity constraint.

    Attributes:
        target_motif (str): Target DNA motif in the A/C/G/T alphabet.
        off_target_motifs (list[str]): Off-target motifs (same length as the target).
        dna_indices (list[int]): 0-based DNA positions mapped to motif positions
            (required and used only when scoring_mode='cross_entropy').
        desired_margin (float): Specificity advantage at which the term is satisfied
            (cross-entropy margin in cross_entropy mode; log-prob scale in sliding_logprob mode).
            The default (1.0) suits the default sliding_logprob mode; for cross_entropy, where
            the advantage is bounded in [0, 1], set a smaller value (e.g. ~0.2).
        dna_chain_label (int): Index of the DNA chain the motif is read on, among the DNA chains (0 = first).
        scoring_mode (Literal['cross_entropy', 'sliding_logprob']): Fixed-index cross-entropy or sliding log-prob.
        deeppbs_config (DeepPBSSpecificityConfig): Tool config for deeppbs-specificity predictions.
        structure_tool (Literal['esmfold2', 'alphafold3', 'boltz2', 'protenix', 'mol1', 'opendde', 'opendde_v2', 'rf3']): Structure-prediction tool (must be DNA-capable).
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
        rf3_config (RF3Config): RF3 config (used when structure_tool="rf3").
    """

    deeppbs_config: DeepPBSSpecificityConfig = ConfigField(
        title="DeepPBS Config",
        default_factory=DeepPBSSpecificityConfig,
        description="Tool config for deeppbs-specificity predictions.",
    )


def _normalized_cross_entropy(ppm: np.ndarray, motif: str, dna_indices: list[int]) -> float:
    """Compute normalized cross entropy for a motif on the selected DNA indices."""
    probs = [
        float(np.clip(ppm[idx, DNA_TO_INT[base]], MIN_PROB, 1.0)) for base, idx in zip(motif, dna_indices, strict=True)
    ]
    ce = -float(np.mean(np.log(probs)))
    return ce / float(np.log(4.0))


def _slide_best_logprob(ppm: np.ndarray, motif: str) -> float:
    """Best average per-position log-prob of ``motif`` over all sliding offsets.

    Slides ``motif`` across the rows of ``ppm`` (the selected DNA chain). At each
    offset the score is ``sum(log(max(ppm[s + j, base], MIN_PROB))) / len(motif)``
    and the maximum over offsets is returned (best-window match).

    Args:
        ppm (np.ndarray): Row-normalized base-preference matrix (L x 4, A/C/G/T order).
        motif (str): DNA motif in the A/C/G/T alphabet.

    Returns:
        float: Best average log-prob over offsets, or ``-inf`` if the motif is empty
            or longer than the available rows.
    """
    mlen = len(motif)
    if mlen == 0 or ppm.shape[0] < mlen:
        return float("-inf")
    best = float("-inf")
    for start in range(ppm.shape[0] - mlen + 1):
        total = sum(
            float(np.log(max(float(ppm[start + j, DNA_TO_INT[base]]), MIN_PROB)))
            for j, base in enumerate(motif)
            if base in DNA_TO_INT
        )
        avg = total / mlen
        if avg > best:
            best = avg
    return best


def sliding_logprob_advantage(
    ppm: np.ndarray, target_motif: str, off_target_motifs: TypingSequence[str]
) -> dict[str, float]:
    """Sliding-window specificity advantage of a target over off-targets.

    Computes the best sliding-window average log-prob for the target motif and each
    off-target, then the specificity advantage ``target_best_lp - best_off_target_lp``.
    A positive advantage means the target reads more favorably than the best off-target.

    Args:
        ppm (np.ndarray): Row-normalized base-preference matrix (L x 4, A/C/G/T order).
        target_motif (str): Target DNA motif.
        off_target_motifs (TypingSequence[str]): Off-target DNA motifs.

    Returns:
        dict[str, float]: Keys ``target_lp``, ``best_off_lp``, and ``advantage``.
    """
    target_lp = _slide_best_logprob(ppm, target_motif)
    off_lps = [_slide_best_logprob(ppm, motif) for motif in off_target_motifs]
    best_off_lp = max(off_lps) if off_lps else float("-inf")
    return {"target_lp": target_lp, "best_off_lp": best_off_lp, "advantage": target_lp - best_off_lp}


def sliding_logprob_score(advantage: float, desired_margin: float) -> float:
    """Map a sliding-logprob specificity advantage to a [0, 1] score (0 = best).

    Log-prob margins are not on the [0, 1] cross-entropy scale, so the advantage is
    squashed via ``0.5 - 0.5 * tanh(advantage / desired_margin)``: a positive margin
    (target reads better) drives the score toward 0 (best), a negative margin toward 1.
    ``desired_margin`` is the advantage at which the term is roughly half-satisfied.

    Args:
        advantage (float): ``target_best_lp - best_off_target_lp``.
        desired_margin (float): Advantage at which the term is ~half-satisfied.

    Returns:
        float: Score in [0, 1] where lower is better.
    """
    return float(np.clip(0.5 - 0.5 * np.tanh(advantage / desired_margin), 0.0, 1.0))


def _to_ppm_matrix(predicted_ppm: list[list[float]]) -> np.ndarray:
    """Validate and row-normalize a predicted PPM matrix (L x 4, A/C/G/T order)."""
    matrix = np.asarray(predicted_ppm, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("predicted_ppm must be a 2D matrix")
    if matrix.shape[1] != 4:
        raise ValueError("predicted_ppm must have shape (L, 4) in A/C/G/T order")
    matrix = np.clip(matrix, MIN_PROB, np.inf)
    row_sum = matrix.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0.0] = 1.0
    return np.asarray(matrix / row_sum, dtype=np.float64)


def _strand_rows(chain_rows: np.ndarray, true_sequence: list[int], strand: str) -> dict[int, int] | str:
    """Map each ``strand`` position NA-MPNN kept to its PPM row.

    NA-MPNN can drop terminal nucleotides, so a chain's rows read a contiguous stretch of its
    strand, located by the structure's own bases. A stretch found nowhere, or twice, is an error.
    """
    read = "".join("ACGT"[true_sequence[row]] for row in chain_rows)
    start = strand.find(read)
    if not read or start < 0 or strand.find(read, start + 1) >= 0:
        return f"the bases NA-MPNN read ({read!r}) are not one stretch of the strand {strand!r}"
    return {start + offset: int(row) for offset, row in enumerate(chain_rows)}


def _selected_strand_rows(
    chain_labels: np.ndarray, true_sequence: list[int], strands: list[str], dna_chain_label: int
) -> dict[int, int] | str:
    """Map each position of DNA chain ``dna_chain_label`` that the tool kept to its PPM row.

    The tool returns DNA rows only, labelled by chain order in the complex (a protein first
    shifts them), so the DNA chains are counted in order: ``dna_chain_label`` 0 is the first.

    Args:
        chain_labels (np.ndarray): Chain label per PPM row.
        true_sequence (list[int]): The structure's base per PPM row, as A/C/G/T indices.
        strands (list[str]): The candidate's DNA strands, in complex order.
        dna_chain_label (int): Index of the selected strand in ``strands``.

    Returns:
        dict[int, int] | str: Strand position to PPM row, or why the rows cannot be located.
    """
    chains = np.unique(chain_labels)
    if len(chains) != len(strands):
        return f"the tool read {len(chains)} DNA chains for {len(strands)} DNA inputs"
    rows = np.flatnonzero(chain_labels == chains[dna_chain_label])
    return _strand_rows(rows, true_sequence, strands[dna_chain_label])


def _dna_strands(candidate: tuple[Sequence, ...], dna_chain_label: int, motif_len: int) -> list[str]:
    """The candidate's DNA strands in order, checked against ``dna_chain_label`` and the motif length.

    Args:
        candidate (tuple[Sequence, ...]): One candidate's chains, in complex order.
        dna_chain_label (int): Index of the selected DNA chain among the DNA chains.
        motif_len (int): Length of the target motif.

    Returns:
        list[str]: The upper-cased DNA strands.

    Raises:
        ValueError: If the candidate has no DNA chain ``dna_chain_label``, or it is shorter
            than the motif; either is wrong for the whole config.
    """
    strands = [seq.sequence.upper() for seq in candidate if seq.sequence_type == "dna"]
    if dna_chain_label >= len(strands):
        raise ValueError(f"dna_chain_label={dna_chain_label} but the candidate has {len(strands)} DNA chains")
    if len(strands[dna_chain_label]) < motif_len:
        raise ValueError(
            f"target_motif is longer than the {len(strands[dna_chain_label])} bases of DNA chain {dna_chain_label}"
        )
    return strands


def _motif_rows(
    result: Any, strands: list[str], dna_chain_label: int, motif_len: int, dna_indices: list[int] | None = None
) -> list[int] | str:
    """PPM rows the motif is scored on: those at ``dna_indices`` when given, else the whole strand.

    Args:
        result (Any): One specificity tool result (NA-MPNN or DeepPBS).
        strands (list[str]): The candidate's DNA strands, in complex order.
        dna_chain_label (int): Index of the selected strand in ``strands``.
        motif_len (int): Length of the target motif.
        dna_indices (list[int] | None): Strand positions to read, for fixed-index scoring.

    Returns:
        list[int] | str: The PPM rows in strand order, or why this prediction's rows cannot be read.

    Raises:
        RuntimeError: If the result lacks a chain label or true base per PPM row.
    """
    chain_labels = np.asarray(result.chain_labels, dtype=np.int64)
    n_rows = len(result.predicted_ppm)
    if chain_labels.shape[0] != n_rows or len(result.true_sequence) != n_rows:
        raise RuntimeError(f"{result.source_method} returned no chain label or true base per PPM row")
    rows = _selected_strand_rows(chain_labels, list(result.true_sequence), strands, dna_chain_label)
    if isinstance(rows, str):
        return rows
    if dna_indices is not None:
        if any(i not in rows for i in dna_indices):
            return "the tool dropped a row at dna_indices"
        return [rows[i] for i in dna_indices]
    if len(rows) < motif_len:
        return f"the tool kept {len(rows)} rows of DNA chain {dna_chain_label}, fewer than the motif"
    return list(rows.values())


def _evaluate_motif_specificity(
    input_sequences: list[tuple[Sequence, ...]],
    config: _BaseDNAMotifSpecificityConfig,
    run_specificity: Callable[[list[str]], Any],
    source_method: str,
) -> list[ConstraintOutput]:
    """Shared implementation for NA-MPNN and DeepPBS motif specificity constraints.

    Structure resolution, the specificity tool call, and the prediction-count
    check are batch-level, so their failures raise, as does a config that does not
    fit the candidate's DNA chains. A prediction whose rows for the selected strand
    cannot be located soft-fails with ``readout_error``.
    """
    if not input_sequences:
        return []

    pdb_paths = resolve_structure_paths(
        input_sequences,
        structure_tool=config.structure_tool,
        tool_config=config.tool_config,
    )

    tool_output = run_specificity(pdb_paths)
    results = list(tool_output.results)
    if len(results) != len(input_sequences):
        raise RuntimeError("Specificity tool returned a mismatched number of predictions.")

    outputs: list[ConstraintOutput] = []
    for candidate, result, pdb_path in zip(input_sequences, results, pdb_paths, strict=True):
        ppm = _to_ppm_matrix(result.predicted_ppm)
        strands = _dna_strands(candidate, config.dna_chain_label, len(config.target_motif))
        dna_indices = config.dna_indices if config.scoring_mode == "cross_entropy" else None
        strand = strands[config.dna_chain_label]
        if dna_indices and max(dna_indices) >= len(strand):
            raise ValueError(f"dna_indices reach past the {len(strand)} bases of DNA chain {config.dna_chain_label}")

        metadata: dict[str, object] = {
            "pdb_path": pdb_path,
            "source_method": source_method,
            "scoring_mode": config.scoring_mode,
            "desired_margin": config.desired_margin,
            "target_motif": config.target_motif,
            "off_target_motifs": list(config.off_target_motifs),
            "output_npz_path": getattr(result, "output_npz_path", None),
            "dna_chain_label": int(config.dna_chain_label),
        }

        rows = _motif_rows(result, strands, config.dna_chain_label, len(config.target_motif), dna_indices)
        if isinstance(rows, str):
            # Rows this one prediction dropped or misplaced cannot be read at the configured
            # positions, so the candidate soft-fails rather than reading the wrong rows.
            logger.warning("%s readout for %s: %s", source_method, pdb_path, rows)
            metadata["readout_error"] = rows
            outputs.append(ConstraintOutput(score=MAX_ENERGY, metadata=metadata))
            continue

        if config.scoring_mode == "sliding_logprob":
            # Sliding-window scoring over the rows of the selected DNA chain.
            adv = sliding_logprob_advantage(ppm[rows], config.target_motif, config.off_target_motifs)
            advantage = adv["advantage"]
            score = sliding_logprob_score(advantage, config.desired_margin)
            metadata.update(
                {
                    "target_lp": adv["target_lp"],
                    "best_off_lp": adv["best_off_lp"],
                    "advantage": advantage,
                }
            )
            if hasattr(result, "used_fallback"):
                metadata["deeppbs_used_fallback"] = bool(result.used_fallback)
            if getattr(result, "fallback_reason", None):
                metadata["deeppbs_fallback_reason"] = str(result.fallback_reason)
            outputs.append(ConstraintOutput(score=score, metadata=metadata))
            continue

        # cross_entropy: ``rows`` are the PPM rows at dna_indices of the selected strand.
        target_ce = _normalized_cross_entropy(ppm, config.target_motif, rows)
        off_target_ces = [_normalized_cross_entropy(ppm, motif, rows) for motif in config.off_target_motifs]
        best_off_ce = min(off_target_ces)
        advantage = best_off_ce - target_ce
        score = float(np.clip((config.desired_margin - advantage) / config.desired_margin, 0.0, 1.0))

        metadata.update(
            {
                "target_ce": target_ce,
                "best_off_ce": best_off_ce,
                "advantage": advantage,
                "dna_indices": list(config.dna_indices),
            }
        )
        if hasattr(result, "used_fallback"):
            metadata["deeppbs_used_fallback"] = bool(result.used_fallback)
        if getattr(result, "fallback_reason", None):
            metadata["deeppbs_fallback_reason"] = str(result.fallback_reason)

        outputs.append(ConstraintOutput(score=score, metadata=metadata))

    return outputs


@constraint(
    key="na-mpnn-motif-specificity",
    label="NA-MPNN Motif Specificity",
    config=NAMPNNMotifSpecificityConfig,
    description="Score DNA motif specificity using NA-MPNN predictions",
    uses_gpu=True,
    tools_called=[
        "esmfold2-prediction",
        "alphafold3-prediction",
        "boltz2-prediction",
        "protenix-prediction",
        "mol1-prediction",
        "opendde-prediction",
        "opendde-v2-prediction",
        "rf3-prediction",
        "na-mpnn-specificity",
    ],
    category="protein_structure",
    supported_sequence_types=["protein", "dna"],
    input_labels=None,
)
def na_mpnn_motif_specificity_constraint(
    input_sequences: list[tuple[Sequence, ...]],
    config: NAMPNNMotifSpecificityConfig,
) -> list[ConstraintOutput]:
    """Specificity score from NA-MPNN predicted base-preference matrices.

    Predicts (or reuses) a protein-DNA complex for each candidate, predicts a
    per-position base PPM with NA-MPNN, and scores the specificity advantage of the
    target motif over the best off-target relative to ``desired_margin`` (using the
    configured ``scoring_mode``).

    Args:
        input_sequences (list[tuple[Sequence, ...]]): Per-candidate tuples (protein +
            DNA chains) folded into a complex.
        config (NAMPNNMotifSpecificityConfig): Constraint configuration.

    Returns:
        list[ConstraintOutput]: One result per candidate; score 0.0 (best) when the
            target beats every off-target by ``desired_margin``, 1.0 (worst) otherwise.
            Metadata carries the target/off-target scores and advantage.
    """

    def _run(pdb_paths: list[str]) -> object:
        return run_na_mpnn_specificity(NAMPNNSpecificityInput(pdb_paths=pdb_paths), config.na_mpnn_config)

    return _evaluate_motif_specificity(
        input_sequences=input_sequences,
        config=config,
        run_specificity=_run,
        source_method="na_mpnn",
    )


@constraint(
    key="deeppbs-motif-specificity",
    label="DeepPBS Motif Specificity",
    config=DeepPBSMotifSpecificityConfig,
    description="Score DNA motif specificity using DeepPBS predictions",
    uses_gpu=True,
    tools_called=[
        "esmfold2-prediction",
        "alphafold3-prediction",
        "boltz2-prediction",
        "protenix-prediction",
        "mol1-prediction",
        "opendde-prediction",
        "opendde-v2-prediction",
        "rf3-prediction",
        "deeppbs-specificity",
    ],
    category="protein_structure",
    supported_sequence_types=["protein", "dna"],
    input_labels=None,
)
def deeppbs_motif_specificity_constraint(
    input_sequences: list[tuple[Sequence, ...]],
    config: DeepPBSMotifSpecificityConfig,
) -> list[ConstraintOutput]:
    """Specificity score from DeepPBS predicted base-preference matrices.

    Same scoring as the NA-MPNN constraint, but with DeepPBS predictions. A failed
    DeepPBS call raises, as for NA-MPNN.

    Args:
        input_sequences (list[tuple[Sequence, ...]]): Per-candidate tuples (protein +
            DNA chains) folded into a complex.
        config (DeepPBSMotifSpecificityConfig): Constraint configuration.

    Returns:
        list[ConstraintOutput]: One result per candidate; score 0.0 (best) when the
            target beats every off-target by ``desired_margin``, 1.0 (worst) otherwise.
    """

    def _run(pdb_paths: list[str]) -> object:
        return run_deeppbs_specificity(DeepPBSSpecificityInput(pdb_paths=pdb_paths), config.deeppbs_config)

    return _evaluate_motif_specificity(
        input_sequences=input_sequences,
        config=config,
        run_specificity=_run,
        source_method="deeppbs",
    )
