"""ESM-IF1 / ProteinDPO sequence probability constraint for structure-conditioned objectives.

Provides ``esm_if1_sequence_probability_constraint``, which scores how well each proposal
fits a backbone with proto-tools' ``esm-if1-score``. The proposal is one chain of the
structure; every other chain conditions the score through its coordinates. The tool reports
the mean per-residue natural-log likelihood of that chain (``<= 0``, higher is better), from
which the constraint returns a lower-is-better probability loss, mean NLL, or perplexity.

Examples:
    >>> config = ESMIF1SequenceProbabilityConfig(structure_inputs="/path/to/backbone.pdb")
    >>> config.score_mode  # 'probability_loss'
"""

from typing import Any, Literal

import numpy as np
from proto_tools import (
    ESMIF1SampleConfig,
    ESMIF1ScoringConfig,
    ESMIF1ScoringInput,
    ESMIF1ScoringPair,
    InverseFoldingStructureInput,
    Structure,
    run_esm_if1_score,
)
from proto_tools.entities.structures import SingleChainSelection
from pydantic import field_validator

from proto_language.constraint.constraint_registry import constraint
from proto_language.core import ConstraintOutput, Sequence
from proto_language.generator.esm_if1_generator import ESMIF1WeightsVariant
from proto_language.utils.base import BaseConfig, ConfigField

ESMIF1ScoreMode = Literal["probability_loss", "nll", "perplexity"]
ESMIF1StructureSource = Literal["configured_structure_inputs", "proposal_structure"]


class ESMIF1SequenceProbabilityConfig(BaseConfig):
    """Configuration for ESM-IF1 / ProteinDPO sequence-probability scoring.

    Attributes:
        weights_variant (ESMIF1WeightsVariant): ``"protein_dpo"`` (default, as in proto-tools)
            scores under the stability-aligned fine-tune; ``"esmif"`` under original ESM-IF1.
        structure_source (ESMIF1StructureSource): Score against the configured structures or
            the structure attached to each proposal.
        structure_inputs (list[InverseFoldingStructureInput] | None): One structure for every
            proposal, or one per proposal. ``chains_to_redesign`` may name the scored chain.
            With ``structure_source="proposal_structure"`` these are optional chain-selection
            templates. ``fixed_positions`` is rejected: ESM-IF1 scores every residue it reads.
        output_chain_id (str | None): Chain whose sequence the proposal supplies; inferred
            when the structure or its ``chains_to_redesign`` has exactly one chain.
        score_mode (ESMIF1ScoreMode): Lower-is-better objective. ``"probability_loss"`` is
            ``1 - exp(avg_log_likelihood)`` in [0, 1); ``"nll"`` is ``-avg_log_likelihood``;
            ``"perplexity"`` is ``exp(nll)``.
        device (str): Device for ESM-IF1 scoring, e.g. ``"cuda"``.
        verbose (bool): Whether to print scoring progress.
    """

    weights_variant: ESMIF1WeightsVariant = ConfigField(
        default=ESMIF1ScoringConfig.model_fields["weights_variant"].default,
        title="Weights Variant",
        description="'protein_dpo' (stability-aligned, default) or 'esmif' (original ESM-IF1).",
    )
    structure_source: ESMIF1StructureSource = ConfigField(
        default="configured_structure_inputs",
        title="Structure Source",
        description="Score against configured structure_inputs or each proposal's attached structure.",
    )
    structure_inputs: list[InverseFoldingStructureInput] | None = ConfigField(
        default=None,
        title="Structure Inputs",
        description="Structures to score against; optional when using proposal structures.",
    )
    output_chain_id: str | None = ConfigField(
        default=None,
        title="Output Chain",
        description="Structure chain whose sequence the proposal supplies; inferred when unambiguous.",
    )
    score_mode: ESMIF1ScoreMode = ConfigField(
        default="probability_loss",
        title="Score Mode",
        description="Return 1-exp(avg_log_likelihood), mean NLL, or perplexity (all lower is better).",
    )
    device: str = ConfigField(
        default="cuda",
        title="Device",
        description="Device for ESM-IF1 scoring.",
    )
    verbose: bool = ConfigField(
        default=False,
        title="Verbose",
        description="Whether to print ESM-IF1 scoring progress.",
    )

    @field_validator("structure_inputs", mode="before")
    @classmethod
    def normalize_structure_inputs(cls, value: Any) -> Any:
        """Convert flexible formats to ``InverseFoldingStructureInput`` and reject fixed positions."""
        if value is None:
            return None
        if not isinstance(value, list):
            value = [value]
        normalized: list[InverseFoldingStructureInput] = []
        for item in value:
            if isinstance(item, InverseFoldingStructureInput):
                struct_input = item
            elif isinstance(item, (str, Structure)):
                struct_input = InverseFoldingStructureInput(structure=Structure.model_validate(item))
            elif isinstance(item, dict):
                struct_input = InverseFoldingStructureInput(**item)
            else:
                raise ValueError(f"Unsupported structure_inputs item type: {type(item)}")
            if struct_input.fixed_positions is not None:
                raise ValueError(
                    "esm-if1-sequence-probability scores every residue of the chain, so fixed_positions "
                    "would have no effect; remove it from structure_inputs."
                )
            normalized.append(struct_input)
        return normalized


@constraint(
    key="esm-if1-sequence-probability",
    label="ESM-IF1 Sequence Probability",
    config=ESMIF1SequenceProbabilityConfig,
    description="Score sequence compatibility with a backbone under ESM-IF1 or ProteinDPO.",
    uses_gpu=True,
    tools_called=["esm-if1-score"],
    category="sequence_scoring",
    supported_sequence_types=["protein"],
)
def esm_if1_sequence_probability_constraint(
    input_sequences: list[tuple[Sequence, ...]],
    config: ESMIF1SequenceProbabilityConfig,
) -> list[ConstraintOutput]:
    """Score proposals by ESM-IF1 likelihood given a structure; lower is better.

    Args:
        input_sequences (list[tuple[Sequence, ...]]): One single-sequence tuple per proposal;
            each sequence covers the full scored chain.
        config (ESMIF1SequenceProbabilityConfig): Validated configuration.

    Returns:
        list[ConstraintOutput]: One output per proposal. ``score`` follows ``score_mode``;
            metadata carries the ESM-IF1 average log-likelihood, NLL, perplexity and the
            number of residues scored.

    Raises:
        ValueError: If structures are missing or mispaired, the output chain is ambiguous,
            or a sequence length differs from the chain's.
    """
    structure_inputs = _paired_structure_inputs(input_sequences, config)
    pairs: list[ESMIF1ScoringPair] = []
    chains: list[str] = []
    for (sequence,), struct_input in zip(input_sequences, structure_inputs, strict=True):
        chain_id = _resolve_output_chain(struct_input, config.output_chain_id)
        chains.append(chain_id)
        pairs.append(
            ESMIF1ScoringPair(
                sequence=_model_visible_sequence(struct_input, chain_id, sequence.sequence),
                structure=struct_input.structure,
                target_chain=SingleChainSelection(chain=chain_id),
            )
        )
    if not pairs:
        return []

    # One call for the batch: a tool failure invalidates every proposal (notes/error-handling.md).
    output = run_esm_if1_score(
        inputs=ESMIF1ScoringInput(sequence_structure_pairs=pairs),
        config=ESMIF1ScoringConfig(
            weights_variant=config.weights_variant,
            device=config.device,
            verbose=config.verbose,
        ),
    )
    if len(output.scores) != len(pairs):
        raise ValueError(f"esm-if1-score returned {len(output.scores)} scores for {len(pairs)} proposals.")

    results: list[ConstraintOutput] = []
    for pair, chain_id, metrics in zip(pairs, chains, output.scores, strict=True):
        avg_log_likelihood = float(metrics["avg_log_likelihood"])
        nll = -avg_log_likelihood
        perplexity = float(metrics["perplexity"])
        probability = float(np.exp(avg_log_likelihood))
        if config.score_mode == "nll":
            score = nll
        elif config.score_mode == "perplexity":
            score = perplexity
        else:
            score = 1.0 - probability
        results.append(
            ConstraintOutput(
                score=score,
                metadata={
                    "weights_variant": config.weights_variant,
                    "structure_source": config.structure_source,
                    "output_chain_id": chain_id,
                    "esm_if1_probability": probability,
                    "esm_if1_avg_log_likelihood": avg_log_likelihood,
                    "esm_if1_nll": nll,
                    "esm_if1_perplexity": perplexity,
                    "scored_length": len(pair.sequence),
                    "score_mode": config.score_mode,
                },
            )
        )
    return results


def _paired_structure_inputs(
    input_sequences: list[tuple[Sequence, ...]],
    config: ESMIF1SequenceProbabilityConfig,
) -> list[InverseFoldingStructureInput]:
    """Return one structure input per proposal from the configured source."""
    num_sequences = len(input_sequences)
    templates: list[InverseFoldingStructureInput | None]
    if config.structure_inputs is None:
        templates = [None] * num_sequences
    elif len(config.structure_inputs) == 1:
        templates = [config.structure_inputs[0]] * num_sequences
    elif len(config.structure_inputs) == num_sequences:
        templates = list(config.structure_inputs)
    else:
        raise ValueError(
            f"Number of structure_inputs ({len(config.structure_inputs)}) must be 1 or match proposals "
            f"({num_sequences})."
        )

    if config.structure_source == "configured_structure_inputs":
        paired = [template for template in templates if template is not None]
        if len(paired) != num_sequences:
            raise ValueError(
                "esm-if1-sequence-probability requires structure_inputs unless structure_source='proposal_structure'."
            )
        return paired

    paired = []
    for (sequence,), template in zip(input_sequences, templates, strict=True):
        if sequence.structure is None:
            raise ValueError(
                "esm-if1-sequence-probability structure_source='proposal_structure' requires attached structures."
            )
        paired.append(
            InverseFoldingStructureInput(
                structure=sequence.structure,
                chains_to_redesign=template.chains_to_redesign if template is not None else None,
            )
        )
    return paired


def _resolve_output_chain(struct_input: InverseFoldingStructureInput, output_chain_id: str | None) -> str:
    """Return the chain the proposal supplies, inferring it when only one chain is possible."""
    chain_ids = struct_input.structure.get_chain_ids()
    redesign_ids = struct_input.chain_ids_to_redesign
    if output_chain_id is None:
        if len(redesign_ids) == 1:
            output_chain_id = redesign_ids[0]
        elif len(chain_ids) == 1:
            output_chain_id = chain_ids[0]
        else:
            raise ValueError("output_chain_id is required when scoring a multi-chain structure.")
    if output_chain_id not in chain_ids:
        raise ValueError(f"output_chain_id {output_chain_id!r} not found in structure chains {chain_ids}.")
    return output_chain_id


def _model_visible_sequence(struct_input: InverseFoldingStructureInput, chain_id: str, sequence: str) -> str:
    """Drop the residues ESM-IF1's parser skips, as ``esm-if1-score`` expects.

    The proposal covers the whole chain (as ``esm-if1`` designs it); ESM-IF1 reads only
    residues biotite can name that carry a backbone atom, so the others are removed.
    """
    expected = len(struct_input.structure.get_chain_sequence(chain_id))
    if len(sequence) != expected:
        raise ValueError(
            f"Sequence length {len(sequence)} does not match structure chain {chain_id!r} length {expected}."
        )
    readable = ESMIF1SampleConfig().readable_positions(struct_input)[chain_id]
    return "".join(sequence[position - 1] for position in readable)


esm_if1_sequence_probability_constraint._constraint_allow_raw_scores = True  # type: ignore[attr-defined]
