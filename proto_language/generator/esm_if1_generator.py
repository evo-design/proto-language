"""ESM-IF1 / ProteinDPO generator for structure-conditioned protein sequence design.

Provides ``ESMIF1Generator``, an inverse-folding generator that calls proto-tools'
``esm-if1-sample`` to design one chain of an input backbone, with every other chain kept
as structural context. ``weights_variant`` picks the original ESM-IF1 weights (``"esmif"``)
or the stability-aligned ProteinDPO fine-tune (``"protein_dpo"``, the tool's default).

Examples:
    >>> from proto_language.core import Segment
    >>> from proto_language.generator import ESMIF1Generator, ESMIF1GeneratorConfig
    >>> gen = ESMIF1Generator(ESMIF1GeneratorConfig(structure_inputs="/path/to/backbone.pdb"))
    >>> gen.assign(Segment(length=100, sequence_type="protein"))
    >>> gen.input_type.value  # 'structure'
"""

from typing import Any, Literal, final

from proto_tools import (
    ESMIF1SampleConfig,
    ESMIF1SampleInput,
    InverseFoldingStructureInput,
    Structure,
    run_esm_if1_sample,
)
from pydantic import field_validator, model_validator

from proto_language.core import Generator, GeneratorInputType
from proto_language.generator.generator_registry import generator
from proto_language.generator.structure_source import (
    StructureSourceConfig,
    check_fixed_positions_kept,
    resolve_structure_inputs,
)
from proto_language.utils.base import ConfigField

ESMIF1WeightsVariant = Literal["esmif", "protein_dpo"]


class ESMIF1GeneratorConfig(StructureSourceConfig):
    """Configuration object for ESMIF1Generator.

    ESM-IF1 is an autoregressive inverse-folding transformer over a geometric backbone
    encoder. It redesigns exactly one chain per structure; other chains condition the design
    through their coordinates only.

    Attributes:
        weights_variant (ESMIF1WeightsVariant): Model weights. ``"protein_dpo"`` (default, as in
            proto-tools) is ESM-IF1 fine-tuned with DPO on experimental stability data;
            ``"esmif"`` is the original ESM-IF1 model.
        structure_source (StructureSource): ``"configured_structure_inputs"`` (default) designs on
            ``structure_inputs``; ``"proposal_structure"`` designs each proposal on its attached
            structure (e.g. backbones from an earlier RFdiffusion stage). ``structure_inputs``
            must then be unset.
        proposal_fixed_positions (list[int] | None): With ``"proposal_structure"``, segment
            positions (1-indexed) kept as they are in each proposal's structure.
        structure_inputs (list[InverseFoldingStructureInput] | None): Structure(s) to design
            against. Each must name exactly one chain to redesign: set ``chains_to_redesign``
            on multi-chain structures. ``fixed_positions`` (1-indexed, per chain) keep native
            residues. Accepts a path, PDB string, ``Structure``, dict, or a list of these.
            Optional so ``CyclingOptimizer`` can pass structures at sample time.
        output_chain_id (str | None): With ``structure_source="proposal_structure"``, the chain of
            each proposal's structure to redesign (other chains are context); inferred when it
            has one protein chain. Leave unset with ``structure_inputs``, whose
            ``chains_to_redesign`` names the chain.
        temperature (float): Sampling temperature. The tool's default of ``1.0`` follows
            ESM-IF1's reference inference and is more diverse than the MPNN generators'
            ``0.1``; lower it toward ``0.1`` for near-greedy designs.
        batch_size (int): Sequences per worker dispatch when one structure yields every
            proposal; ESM-IF1 still decodes them one at a time. Forced to ``1`` when each
            proposal has its own structure.
        device (str): Device for model inference, e.g. ``"cuda"`` or ``"cuda:0"``.
        verbose (bool): Whether to print status messages during execution.

    Examples:
        >>> config = ESMIF1GeneratorConfig(
        ...     structure_inputs={"structure": "/path/to/complex.pdb", "chains_to_redesign": ["A"]},
        ...     weights_variant="esmif",
        ...     temperature=0.1,
        ... )
    """

    weights_variant: ESMIF1WeightsVariant = ConfigField(
        default=ESMIF1SampleConfig.model_fields["weights_variant"].default,
        title="Weights Variant",
        description="'protein_dpo' (stability-aligned, default) or 'esmif' (original ESM-IF1).",
    )
    structure_inputs: list[InverseFoldingStructureInput] | None = ConfigField(
        default=None,
        title="Structure Inputs",
        description="Structure(s) with one chain to redesign and optional fixed_positions.",
    )
    output_chain_id: str | None = ConfigField(
        default=None,
        title="Output Chain",
        description="Chain of each proposal's structure to redesign (structure_source='proposal_structure').",
    )
    temperature: float = ConfigField(
        default=1.0,
        ge=0.0,
        title="Temperature",
        description="Sampling temperature; ESM-IF1's reference default is 1.0, lower is greedier.",
    )
    batch_size: int = ConfigField(
        default=1,
        ge=1,
        title="Batch Size",
        description="Sequences per worker dispatch when sampling many designs from one structure.",
    )
    device: str = ConfigField(
        default="cuda",
        title="Device",
        description="GPU device for inference (e.g. 'cuda' or 'cuda:0').",
    )
    verbose: bool = ConfigField(
        default=False,
        title="Verbose",
        description="Whether to print status messages during execution.",
    )

    @field_validator("structure_inputs", mode="before")
    @classmethod
    def normalize_structure_inputs(cls, v: Any) -> Any:
        """Convert flexible formats to ``InverseFoldingStructureInput`` and require one design chain."""
        if v is None:
            return None
        if not isinstance(v, list):
            v = [v]
        result: list[InverseFoldingStructureInput] = []
        for item in v:
            if isinstance(item, InverseFoldingStructureInput):
                struct_input = item
            elif isinstance(item, (str, Structure)):
                struct_input = InverseFoldingStructureInput(structure=Structure.model_validate(item))
            elif isinstance(item, dict):
                struct_input = InverseFoldingStructureInput(**item)
            else:
                raise ValueError(f"Unsupported structure_inputs item type: {type(item)}")
            # esm-if1-sample designs chain_ids_to_redesign[0] only, so a longer list would be ignored silently.
            redesign = struct_input.chain_ids_to_redesign
            if len(redesign) != 1:
                raise ValueError(
                    f"ESM-IF1 redesigns exactly one chain per structure, got chains {redesign}; "
                    "set chains_to_redesign to the one chain to design."
                )
            result.append(struct_input)
        return result

    @model_validator(mode="after")
    def check_output_chain_id(self) -> "ESMIF1GeneratorConfig":
        """Reject ``output_chain_id`` with configured inputs, whose ``chains_to_redesign`` names the chain."""
        if self.output_chain_id is not None and self.structure_source == "configured_structure_inputs":
            raise ValueError(
                "ESM-IF1 output_chain_id applies to structure_source='proposal_structure'; with "
                "structure_inputs, set chains_to_redesign instead."
            )
        return self


@generator(
    key="esm-if1",
    label="ESM-IF1 Inverse Folding",
    config=ESMIF1GeneratorConfig,
    description="ESM-IF1 or ProteinDPO structure-conditioned design of one chain in its structural context",
    uses_gpu=True,
    tools_called=["esm-if1-sample"],
    supported_sequence_types=["protein"],
)
@final
class ESMIF1Generator(Generator):
    """Protein sequence generator using the ESM-IF1 / ProteinDPO inverse folding model.

    Designs the single chain named by each structure input. One structure yields every
    proposal; ``N`` structures yield one proposal each (``N`` must equal the proposal count).
    Each proposal carries the generating structure and, under
    ``_generator_metadata["esm-if1"]``, the design's log-likelihoods and perplexity.

    Attributes:
        batch_size (int): Sequences per worker dispatch for single-structure sampling.

    Examples:
        >>> gen = ESMIF1Generator(ESMIF1GeneratorConfig(structure_inputs="/path/to/backbone.pdb"))
        >>> gen.assign(Segment(length=100, sequence_type="protein"))
        >>> gen.sample()  # Each proposal is one designed chain, e.g. "MKV..."
    """

    input_type = GeneratorInputType.STRUCTURE

    def __init__(self, config: ESMIF1GeneratorConfig) -> None:
        """Initialize the ESM-IF1 generator.

        Args:
            config (ESMIF1GeneratorConfig): Generator configuration.
        """
        super().__init__()
        self.config = config
        self.structure_inputs = config.structure_inputs
        self.output_chain_id = config.output_chain_id
        self.batch_size = config.batch_size

    def _sample(self, structure_inputs: list[InverseFoldingStructureInput] | None = None) -> None:
        """Design sequences with ESM-IF1 and write them to the proposals in place.

        Args:
            structure_inputs (list[InverseFoldingStructureInput] | None): Structures to use
                instead of the configured ones (e.g. from ``CyclingOptimizer``). Accepts the
                same formats as the config field. With ``structure_source="proposal_structure"``
                each proposal's attached structure is used instead.

        Raises:
            ValueError: If no structure inputs are available, their count is neither 1
                nor the number of proposals, or a proposal structure is missing or does not
                match the segment.
        """
        self._validate_generator()
        num_proposals = self.segment.num_proposals
        sampling_inputs: list[InverseFoldingStructureInput] | None = resolve_structure_inputs(self, structure_inputs)
        if sampling_inputs is None:
            raise ValueError(
                "No structure_inputs provided. Either pass structure_inputs to sample() or configure "
                "structure_inputs in the generator config."
            )

        if len(sampling_inputs) == 1:
            num_seqs, batch_size = num_proposals, self.batch_size
        elif len(sampling_inputs) == num_proposals:
            num_seqs, batch_size = 1, 1
        else:
            raise ValueError(
                f"Number of structure_inputs ({len(sampling_inputs)}) must either be 1 or match "
                f"num_proposals ({num_proposals})"
            )

        result = run_esm_if1_sample(
            inputs=ESMIF1SampleInput(inputs=sampling_inputs),
            config=ESMIF1SampleConfig(
                weights_variant=self.config.weights_variant,
                num_sequences_per_structure=num_seqs,
                batch_size=batch_size,
                temperature=self.config.temperature,
                seed=self._next_seed(),
                device=self.config.device,
                verbose=self.config.verbose,
            ),
        )

        designs: list[tuple[str, dict[str, Any], Structure]] = []
        for design_set, struct_input in zip(result.design_sets, sampling_inputs, strict=True):
            for design in design_set.complexes:
                (designed_chain,) = design.designed_chains
                metrics = design.metrics
                designs.append(
                    (
                        str(designed_chain.sequence),
                        {
                            "log_likelihood": float(metrics["log_likelihood"]),
                            "avg_log_likelihood": float(metrics["avg_log_likelihood"]),
                            "perplexity": float(metrics["perplexity"]),
                        },
                        struct_input.structure,
                    )
                )

        check_fixed_positions_kept(self, sampling_inputs, [design[0] for design in designs])
        key = self._spec.key
        for proposal, (sequence, metadata, structure) in zip(self.segment.proposal_sequences, designs, strict=True):
            proposal.sequence = sequence
            proposal.structure = structure
            proposal._generator_metadata[key] = metadata
