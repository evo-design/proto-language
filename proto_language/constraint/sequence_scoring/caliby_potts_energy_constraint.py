"""Caliby Potts-energy constraint for structure-conditioned sequence objectives.

Provides ``caliby_potts_energy_constraint``, which scores each proposal with proto-tools'
``caliby-score``. That tool scores the sequence a structure already carries, so the proposal
is threaded onto its chain of the backbone first (sidechains of that chain are stripped). The
Potts energy is unnormalized, not a log-likelihood: lower is more favorable, and values are
comparable only under one checkpoint. With ``conformers``, the energy is averaged over the
ensemble.

Examples:
    >>> config = CalibyPottsEnergyConfig(structure_inputs="/path/to/backbone.pdb")
    >>> config.score_mode  # 'avg_potts_energy'
"""

from typing import Any, Literal

from proto_tools import (
    CalibyScoreConfig,
    CalibyScoreInput,
    CalibyScoreStructureInput,
    Structure,
    run_caliby_score,
)
from proto_tools.tools.inverse_folding.caliby.caliby_sample import DESIGN_CHECKPOINTS, validate_checkpoint
from pydantic import field_validator, model_validator

from proto_language.constraint.constraint_registry import constraint
from proto_language.constraint.protein_structure.structure_preparation import thread_sequences_onto_structure
from proto_language.core import ConstraintOutput, Sequence
from proto_language.utils.base import BaseConfig, ConfigField

CalibyPottsEnergyScoreMode = Literal["avg_potts_energy", "potts_energy"]
CalibyStructureSource = Literal["configured_structure_inputs", "proposal_structure"]


class CalibyPottsEnergyConfig(BaseConfig):
    """Configuration for Caliby Potts-energy scoring.

    Attributes:
        model_checkpoint (str): Bundled Caliby design checkpoint or a ``.ckpt`` path. Energies
            from different checkpoints are not comparable.
        structure_source (CalibyStructureSource): Thread proposals onto the configured
            structures or onto the structure attached to each proposal.
        structure_inputs (list[CalibyScoreStructureInput] | None): One structure for every
            proposal, or one per proposal, each with optional ``conformers``. Must be unset
            with ``structure_source="proposal_structure"``.
        output_chain_id (str | None): Chain whose sequence the proposal supplies; inferred
            when the structure has one protein chain.
        score_mode (CalibyPottsEnergyScoreMode): ``"avg_potts_energy"`` (default) divides the
            energy by the number of scored residues across all protein chains, so structures of
            different sizes compare; ``"potts_energy"`` is the summed energy. Both are raw and
            lower is better.
        conformer_batch_size (int): Conformers per forward pass when scoring an ensemble.
        device (str): Device for Caliby scoring, e.g. ``"cuda"``.
        verbose (bool): Whether to print scoring progress.
    """

    model_checkpoint: str = ConfigField(
        default="caliby",
        title="Model Checkpoint",
        description="Bundled Caliby design checkpoint name, or a path to a custom .ckpt file.",
    )
    structure_source: CalibyStructureSource = ConfigField(
        default="configured_structure_inputs",
        title="Structure Source",
        description="Thread proposals onto configured structure_inputs or each proposal's structure.",
    )
    structure_inputs: list[CalibyScoreStructureInput] | None = ConfigField(
        default=None,
        title="Structure Inputs",
        description="Structures (with optional conformers) to thread proposals onto.",
    )
    output_chain_id: str | None = ConfigField(
        default=None,
        title="Output Chain",
        description="Structure chain whose sequence the proposal supplies; inferred when unambiguous.",
    )
    score_mode: CalibyPottsEnergyScoreMode = ConfigField(
        default="avg_potts_energy",
        title="Score Mode",
        description="Per-residue (avg_potts_energy) or summed (potts_energy) Potts energy; lower is better.",
    )
    conformer_batch_size: int = ConfigField(
        default=4,
        ge=1,
        title="Conformer Batch Size",
        description="Conformers per forward pass when scoring against an ensemble.",
    )
    device: str = ConfigField(
        default="cuda",
        title="Device",
        description="Device for Caliby scoring.",
    )
    verbose: bool = ConfigField(
        default=False,
        title="Verbose",
        description="Whether to print Caliby scoring progress.",
    )

    @field_validator("model_checkpoint")
    @classmethod
    def validate_model_checkpoint(cls, value: str) -> str:
        """Reject packer and unknown checkpoints at config time, as ``CalibyScoreConfig`` does."""
        return validate_checkpoint(value, DESIGN_CHECKPOINTS, "scoring")

    @field_validator("structure_inputs", mode="before")
    @classmethod
    def normalize_structure_inputs(cls, value: Any) -> Any:
        """Convert a path, PDB string, ``Structure`` or dict to ``CalibyScoreStructureInput``."""
        if value is None:
            return None
        if not isinstance(value, list):
            value = [value]
        normalized: list[CalibyScoreStructureInput] = []
        for item in value:
            if isinstance(item, CalibyScoreStructureInput):
                normalized.append(item)
            elif isinstance(item, (str, Structure)):
                normalized.append(CalibyScoreStructureInput(structure=Structure.model_validate(item)))
            elif isinstance(item, dict):
                normalized.append(CalibyScoreStructureInput(**item))
            else:
                raise ValueError(f"Unsupported structure_inputs item type: {type(item)}")
        return normalized

    @model_validator(mode="after")
    def check_structure_source(self) -> "CalibyPottsEnergyConfig":
        """Require structure_inputs for configured structures and forbid them for proposal structures."""
        if self.structure_source == "configured_structure_inputs" and self.structure_inputs is None:
            raise ValueError(
                "caliby-potts-energy requires structure_inputs unless structure_source='proposal_structure'."
            )
        if self.structure_source == "proposal_structure" and self.structure_inputs is not None:
            raise ValueError("caliby-potts-energy structure_source='proposal_structure' takes no structure_inputs.")
        return self


@constraint(
    key="caliby-potts-energy",
    label="Caliby Potts Energy",
    config=CalibyPottsEnergyConfig,
    description="Score a sequence threaded onto a backbone by its Caliby Potts energy (lower is better).",
    uses_gpu=True,
    tools_called=["caliby-score"],
    category="sequence_scoring",
    supported_sequence_types=["protein"],
)
def caliby_potts_energy_constraint(
    input_sequences: list[tuple[Sequence, ...]],
    config: CalibyPottsEnergyConfig,
) -> list[ConstraintOutput]:
    """Score proposals by Caliby Potts energy on their backbone; lower is better.

    Args:
        input_sequences (list[tuple[Sequence, ...]]): One single-sequence tuple per proposal;
            each sequence covers the full scored chain.
        config (CalibyPottsEnergyConfig): Validated configuration.

    Returns:
        list[ConstraintOutput]: One output per proposal. ``score`` is the raw energy chosen by
            ``score_mode``; metadata carries both energies and the scored chain.

    Raises:
        ValueError: If structures are missing or mispaired, the output chain is ambiguous,
            or a sequence length differs from the chain's.
    """
    scaffolds = _paired_scaffolds(input_sequences, config)
    score_inputs: list[CalibyScoreStructureInput] = []
    chains: list[str] = []
    for (sequence,), scaffold in zip(input_sequences, scaffolds, strict=True):
        chain_id = _resolve_output_chain(scaffold.structure, config.output_chain_id)
        chains.append(chain_id)
        threaded = thread_sequences_onto_structure(scaffold.structure, {chain_id: sequence.sequence})
        score_inputs.append(CalibyScoreStructureInput(structure=threaded, conformers=scaffold.conformers))
    if not score_inputs:
        return []

    # One call for the batch: a tool failure invalidates every proposal (notes/error-handling.md).
    output = run_caliby_score(
        inputs=CalibyScoreInput(inputs=score_inputs),
        config=CalibyScoreConfig(
            model_checkpoint=config.model_checkpoint,
            batch_size=config.conformer_batch_size,
            device=config.device,
            verbose=config.verbose,
        ),
    )
    if len(output.scores) != len(score_inputs):
        raise ValueError(f"caliby-score returned {len(output.scores)} scores for {len(score_inputs)} proposals.")

    results: list[ConstraintOutput] = []
    for (sequence,), chain_id, score_input, metrics in zip(
        input_sequences, chains, score_inputs, output.scores, strict=True
    ):
        potts_energy = float(metrics["potts_energy"])
        avg_potts_energy = float(metrics["avg_potts_energy"])
        _check_scored_sequence(metrics.sequence, sequence.sequence, chain_id, score_input.structure)
        results.append(
            ConstraintOutput(
                score=potts_energy if config.score_mode == "potts_energy" else avg_potts_energy,
                metadata={
                    "model_checkpoint": config.model_checkpoint,
                    "structure_source": config.structure_source,
                    "output_chain_id": chain_id,
                    "potts_energy": potts_energy,
                    "avg_potts_energy": avg_potts_energy,
                    "num_conformers": len(score_input.conformers),
                    "score_mode": config.score_mode,
                },
            )
        )
    return results


def _paired_scaffolds(
    input_sequences: list[tuple[Sequence, ...]],
    config: CalibyPottsEnergyConfig,
) -> list[CalibyScoreStructureInput]:
    """Return one scaffold (structure plus conformers) per proposal."""
    num_sequences = len(input_sequences)
    if config.structure_source == "proposal_structure":
        scaffolds = []
        for (sequence,) in input_sequences:
            if sequence.structure is None:
                raise ValueError(
                    "caliby-potts-energy structure_source='proposal_structure' requires attached structures."
                )
            scaffolds.append(CalibyScoreStructureInput(structure=sequence.structure))
        return scaffolds

    structure_inputs = config.structure_inputs
    assert structure_inputs is not None  # noqa: S101 -- check_structure_source guarantees it
    if len(structure_inputs) == 1:
        return [structure_inputs[0]] * num_sequences
    if len(structure_inputs) != num_sequences:
        raise ValueError(
            f"Number of structure_inputs ({len(structure_inputs)}) must be 1 or match proposals ({num_sequences})."
        )
    return list(structure_inputs)


def _resolve_output_chain(structure: Structure, output_chain_id: str | None) -> str:
    """Return the chain the proposal supplies, inferring it when the structure has one protein chain."""
    protein_chains = [cid for cid, kind in structure.get_chain_types().items() if kind == "protein"]
    if output_chain_id is None:
        if len(protein_chains) != 1:
            raise ValueError(
                f"output_chain_id is required when the structure has several protein chains ({protein_chains})."
            )
        return protein_chains[0]
    if output_chain_id not in protein_chains:
        raise ValueError(f"output_chain_id {output_chain_id!r} not found in protein chains {protein_chains}.")
    return output_chain_id


def _check_scored_sequence(scored: str, proposal: str, chain_id: str, threaded: Structure) -> None:
    """Raise unless Caliby scored the proposal residues on the threaded chain.

    ``caliby-score`` returns the sequence it read, chains joined by ``':'`` in alphabetical
    chain order; a mismatch means a residue was dropped or renamed on the way in.
    """
    protein_chains = sorted(cid for cid, kind in threaded.get_chain_types().items() if kind == "protein")
    parts = scored.split(":")
    if len(parts) == len(protein_chains):
        scored_chain = parts[protein_chains.index(chain_id)]
        if scored_chain == proposal:
            return
    raise ValueError(
        f"caliby-score read sequence {scored!r}, which does not contain the proposal on chain {chain_id!r}; "
        "a residue was dropped or renamed when threading onto the structure."
    )


caliby_potts_energy_constraint._constraint_allow_raw_scores = True  # type: ignore[attr-defined]
