"""ProteinMPNN Generator for structure-conditioned protein sequence design."""

from typing import Any, ClassVar, Literal, final

from proto_tools import (
    Chain,
    Fragment,
    InverseFoldingInput,
    InverseFoldingStructureInput,
    ProteinMPNNDesign,
    ProteinMPNNHomooligomerSampleConfig,
    ProteinMPNNHomooligomerSampleInput,
    ProteinMPNNHomooligomerStructureInput,
    ProteinMPNNSampleConfig,
    Structure,
    run_proteinmpnn_sample,
    run_proteinmpnn_sample_homooligomer,
)
from proto_tools.entities.structures import ChainSelection
from pydantic import field_validator, model_validator

from proto_language.core import Generator, GeneratorInputType
from proto_language.generator.generator_registry import generator
from proto_language.generator.structure_source import (
    StructureSourceConfig,
    check_fixed_positions_kept,
    resolve_structure_inputs,
)
from proto_language.utils.base import ConfigField


class ProteinMPNNGeneratorConfig(StructureSourceConfig):
    """Configuration object for ProteinMPNNGenerator.

    This class defines configuration parameters for the ProteinMPNN generator, which
    uses the ProteinMPNN inverse folding model to design protein sequences conditioned
    on a given 3D backbone structure.

    ProteinMPNN is a message-passing neural network that predicts amino acid sequences
    likely to fold into a specified protein backbone structure. It excels at redesigning
    existing proteins while maintaining structural compatibility.

    Attributes:
        model_choice (Literal["proteinmpnn", "v_48_002", "v_48_010", "v_48_030", "abmpnn", "soluble"]): Model
            weights. ``"proteinmpnn"`` is the general-purpose ``v_48_020`` model (0.20 Å training
            backbone noise); ``"v_48_002"`` / ``"v_48_010"`` / ``"v_48_030"`` are the same
            architecture trained at 0.02 / 0.10 / 0.30 Å noise (more noise, more diverse designs).
            ``"abmpnn"`` is antibody-optimized; ``"soluble"`` is soluble-protein-trained.
        structure_source (StructureSource): ``"configured_structure_inputs"`` (default) designs on
            ``structure_inputs``; ``"proposal_structure"`` designs each proposal on its attached
            structure (e.g. backbones from an earlier RFdiffusion stage), redesigning only
            ``output_chain_id`` (inferred for one-protein-chain structures) with the other
            chains fixed as context. ``structure_inputs`` must then be unset.
        proposal_fixed_positions (list[int] | None): With ``"proposal_structure"``, segment
            positions (1-indexed) kept as they are in each proposal's structure.
        structure_inputs (list[InverseFoldingStructureInput] | None): Structure(s) with per-structure
            design constraints. Each ``InverseFoldingStructureInput`` bundles a structure with optional
            ``chains_to_redesign`` and ``fixed_positions`` specific to that structure.

            This field is optional (defaults to ``None``) primarily to support ``CyclingOptimizer``
            workflows, where the structure is provided dynamically from a previous step (e.g.,
            structure prediction) rather than being specified upfront in the config.

            **InverseFoldingStructureInput fields:**

            - ``structure``: File path, PDB content string, or ``Structure`` object
            - ``chains_to_redesign``: Optional chains to redesign (e.g., ``["A", "B"]``).
              If None, all chains in the structure are redesigned.
            - ``fixed_positions``: Optional per-chain residue positions to keep fixed
              (e.g., ``{"A": [1, 2, 3]}``, 1-indexed)

            **Accepts flexible input formats:**

            - A single string (file path or PDB content) - auto-converted to ``InverseFoldingStructureInput``
            - A single ``InverseFoldingStructureInput`` object
            - A list of strings or ``InverseFoldingStructureInput`` objects
            - A list of dicts with ``structure``, ``chains_to_redesign``, ``fixed_positions`` keys

            These fields do not tie chains to a shared sequence; for symmetric homo-oligomers, use
            the ``proteinmpnn-homooligomer`` generator, or tie ``Segment``s on the generator and add
            ``protein_symmetry_ring_constraint``.
        output_chain_id (str | None): For multi-chain sampling, write only this
            chain's generated sequence to the assigned segment. If unset, preserve
            ProteinMPNN's full output sequence. With ``structure_source="proposal_structure"``
            it is the one chain redesigned in each proposal's structure.

        temperature (float): Controls randomness in amino acid sampling from the
            model's predicted probability distribution:

            - ``< 0.1``: Nearly deterministic, strongly favors most likely residues
            - ``0.1``: Low diversity, high confidence predictions (default)
            - ``0.5``: Moderate diversity
            - ``1.0``: High diversity, samples proportionally to probabilities

            Lower temperatures produce more consensus-like sequences; higher
            temperatures explore more sequence diversity. Must be in range [0, 1].
            Default: ``0.1``.

        excluded_amino_acids (list[str] | None): List of amino acids to exclude
            from designed sequences, specified as single-letter codes. Common uses:

            - ``["C"]``: Exclude cysteine to avoid disulfide complications
            - ``["M"]``: Exclude methionine to simplify expression
            - ``["C", "M", "W"]``: Exclude multiple residues

            Default: ``None`` (all amino acids allowed).

        batch_size (int): Number of sequences to process simultaneously on GPU.
            Larger batches improve throughput but use more GPU memory; reduce
            if encountering out-of-memory errors. Default: ``1``.

        device (str): GPU device for model inference, e.g. ``"cuda"`` or
            ``"cuda:0"``. Default: ``"cuda"``.

        verbose (bool): Whether to print status messages during model loading
            and sequence generation. Default: ``False``.

    Example:
        Simple usage with just a file path:

        >>> config = ProteinMPNNGeneratorConfig(
        ...     structure_inputs="/path/to/backbone.pdb",
        ...     temperature=0.1,
        ... )

        With per-structure chain selection and fixed positions:

        >>> from proto_tools import InverseFoldingStructureInput
        >>> config = ProteinMPNNGeneratorConfig(
        ...     structure_inputs=InverseFoldingStructureInput(
        ...         structure="/path/to/backbone.pdb",
        ...         chains_to_redesign=["A"],  # Only design chain A
        ...         fixed_positions={"A": [1, 2, 3]},  # Keep positions 1-3 fixed
        ...     ),
        ...     temperature=0.1,
        ... )

        Multiple structures with different constraints:

        >>> config = ProteinMPNNGeneratorConfig(
        ...     structure_inputs=[
        ...         InverseFoldingStructureInput(
        ...             structure="/path/to/struct1.pdb",
        ...             chains_to_redesign=["A"],
        ...             fixed_positions={"A": [1, 2, 3]},
        ...         ),
        ...         InverseFoldingStructureInput(
        ...             structure="/path/to/struct2.pdb",
        ...             chains_to_redesign=["A", "B"],
        ...         ),
        ...     ],
        ...     temperature=0.1,
        ... )
    """

    model_choice: Literal["proteinmpnn", "v_48_002", "v_48_010", "v_48_030", "abmpnn", "soluble"] = ConfigField(
        default="proteinmpnn",
        title="ProteinMPNN Weights",
        description="Weights: proteinmpnn (=v_48_020), v_48_{002,010,030} noise variants, abmpnn, soluble.",
    )

    # Structure parameters - bundles structure, chains_to_redesign, and fixed_positions per structure.
    structure_inputs: list[InverseFoldingStructureInput] | None = ConfigField(
        default=None,
        title="Structure Inputs",
        description="Structure(s) with optional chains_to_redesign and fixed_positions constraints.",
    )
    output_chain_id: str | None = ConfigField(
        default=None,
        title="Output Chain",
        description="When sampling a multi-chain structure, write only this chain's sequence to the target segment.",
    )

    # Optional parameters.
    temperature: float = ConfigField(
        default=0.1,
        ge=0.0,
        le=1.0,
        title="Temperature",
        description="Randomness of sampling (0-1). Near 0 is deterministic; near 1 is proportional to model probs.",
    )
    excluded_amino_acids: list[str] | None = ConfigField(
        default=None,
        title="Excluded Amino Acids",
        description="Single-letter amino-acid codes to forbid in the designed sequence (e.g. 'C' to avoid disulfides).",
    )
    batch_size: int = ConfigField(
        default=1,
        ge=1,
        title="Batch Size",
        description="Number of sequences to process simultaneously on GPU",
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
        """Convert various input formats to List[InverseFoldingStructureInput]."""
        if v is None:
            return None

        if not isinstance(v, list):
            v = [v]

        result = []
        for item in v:
            if isinstance(item, InverseFoldingStructureInput):
                result.append(item)
            elif isinstance(item, (str, Structure)):
                # Simple path/content/object -> InverseFoldingStructureInput with no constraints
                result.append(InverseFoldingStructureInput(structure=Structure.model_validate(item)))
            elif isinstance(item, dict):
                # Dict -> InverseFoldingStructureInput
                result.append(InverseFoldingStructureInput(**item))
            else:
                raise ValueError(f"Unsupported structure_inputs item type: {type(item)}")
        return result


class ProteinMPNNHomooligomerGeneratorConfig(ProteinMPNNGeneratorConfig):
    """Configuration object for ProteinMPNNHomooligomerGenerator.

    Same fields as ``ProteinMPNNGeneratorConfig``. The redesigned chains of each structure are
    protomers (at least two, equal length) tied to one shared sequence, so their
    ``fixed_positions`` must be identical; mismatches fail at config time.

    Attributes:
        model_choice (Literal["proteinmpnn", "v_48_002", "v_48_010", "v_48_030", "abmpnn", "soluble"]): Model
            weights.
        structure_source (StructureSource): ``"configured_structure_inputs"`` (default) or
            ``"proposal_structure"``, which ties every protein chain of each proposal's attached
            structure as protomers (each must match the segment length).
        proposal_fixed_positions (list[int] | None): With ``"proposal_structure"``, segment
            positions (1-indexed) kept as they are in each proposal's structure, on every protomer.
        structure_inputs (list[InverseFoldingStructureInput] | None): Structure(s) whose redesigned
            chains are the protomers to tie.
        output_chain_id (str | None): Write only this protomer chain's sequence to the segment
            (with ``"proposal_structure"``, the first protomer when unset).
        temperature (float): Sampling temperature in [0, 1].
        excluded_amino_acids (list[str] | None): Amino acids to forbid.
        batch_size (int): Sequences per GPU batch.
        device (str): GPU device for inference.
        verbose (bool): Whether to print status messages.
    """

    @model_validator(mode="after")
    def check_protomer_fixed_positions(self) -> "ProteinMPNNHomooligomerGeneratorConfig":
        """Reject structure inputs whose protomer chains have different fixed positions."""
        for struct_input in self.structure_inputs or []:
            _to_homooligomer_input(struct_input)
        return self


def _to_homooligomer_input(struct_input: InverseFoldingStructureInput) -> ProteinMPNNHomooligomerStructureInput:
    """Convert a per-chain structure input to a per-protomer homooligomer input."""
    chains = struct_input.chain_ids_to_redesign
    fixed = struct_input.fixed_positions.chains if struct_input.fixed_positions is not None else {}
    per_chain = {tuple(sorted(fixed.get(c, []))) for c in chains}
    if len(per_chain) > 1:
        raise ValueError(f"homooligomer requires identical fixed_positions across chains {chains}; got {fixed}")
    protomer_fixed = list(per_chain.pop()) or None if per_chain else None
    return ProteinMPNNHomooligomerStructureInput(
        structure=struct_input.structure,
        protomer_chains=ChainSelection.model_validate(chains),
        protomer_fixed_positions=protomer_fixed,
    )


class _ProteinMPNNBase(Generator):
    """Shared sampling logic for the ProteinMPNN generators.

    Subclasses choose the tool call via ``_run_tool``.

    Examples:
        >>> issubclass(ProteinMPNNGenerator, _ProteinMPNNBase)  # True
    """

    input_type = GeneratorInputType.STRUCTURE
    # Whether "proposal_structure" ties every protein chain of a proposal's structure as protomers.
    _ties_protein_chains: ClassVar[bool] = False

    def __init__(self, config: ProteinMPNNGeneratorConfig) -> None:
        """Initialize the ProteinMPNN generator with structure and sampling configuration.

        Args:
            config (ProteinMPNNGeneratorConfig): Configuration object containing all generator parameters.
        """
        super().__init__()
        self.config = config

        self.model_choice = config.model_choice
        self.structure_inputs = config.structure_inputs
        self.output_chain_id = config.output_chain_id
        self.temperature = config.temperature
        self.excluded_amino_acids = config.excluded_amino_acids
        self.batch_size = config.batch_size
        self.device = config.device
        self.verbose = config.verbose

    def _run_tool(self, structure_inputs: list[InverseFoldingStructureInput], tool_kwargs: dict[str, Any]) -> Any:
        """Run the ProteinMPNN sampling tool.

        Args:
            structure_inputs (list[InverseFoldingStructureInput]): Structures to sample from.
            tool_kwargs (dict[str, Any]): Shared tool config fields.

        Returns:
            Any: Tool output with ``design_sets``.
        """
        raise NotImplementedError

    def _sample(self, structure_inputs: list[InverseFoldingStructureInput] | None = None) -> None:
        """Generate protein sequences using ProteinMPNN and update proposal sequences.

        Args:
            structure_inputs (list[InverseFoldingStructureInput] | None): Optional structure inputs to use instead of config.
                Accepts flexible formats (same as config): single structure, list of structures,
                ``Structure`` objects, file paths, or ``InverseFoldingStructureInput`` objects.
                If provided, generates one sequence per structure. If None, uses
                config structure_inputs (single structure generates num_proposals
                sequences, multiple structures generate one sequence each), or with
                ``structure_source="proposal_structure"`` each proposal's attached structure.

        Raises:
            ValueError: If no structure_inputs provided and none configured, or a proposal
                structure is missing or does not match the segment.
        """
        self._validate_generator()
        num_proposals = self.segment.num_proposals

        sampling_structure_inputs: list[InverseFoldingStructureInput] | None = resolve_structure_inputs(
            self, structure_inputs, tie_protein_chains=self._ties_protein_chains
        )

        if sampling_structure_inputs is None:
            raise ValueError(
                "No structure_inputs provided. Either pass structure_inputs to sample() or configure structure_inputs in the generator config."
            )

        generated_sequences: list[str] = []
        perplexities: list[float] = []
        sequence_recoveries: list[float] = []

        if len(sampling_structure_inputs) == 1:
            # Single structure: generate num_proposals sequences in chunks of batch_size
            num_seqs = num_proposals
            bs = self.batch_size
        else:
            # N structures: one sequence per structure
            if len(sampling_structure_inputs) != num_proposals:
                raise ValueError(
                    f"Number of structure_inputs ({len(sampling_structure_inputs)}) must either be 1 or match num_proposals ({num_proposals})"
                )
            num_seqs = 1
            bs = 1

        tool_kwargs: dict[str, Any] = {
            "num_sequences_per_structure": num_seqs,
            "batch_size": bs,
            "temperature": self.temperature,
            "excluded_amino_acids": self.excluded_amino_acids,
            "seed": self._next_seed(),
            "model_choice": self.model_choice,
            "device": self.device,
            "verbose": self.verbose,
        }

        result = self._run_tool(sampling_structure_inputs, tool_kwargs)
        full_sequences: list[str] = []
        for design_set, struct_input in zip(result.design_sets, sampling_structure_inputs, strict=True):
            for design in design_set.complexes:
                designed_seqs = [
                    chain.sequence
                    for chain, was_designed in zip(design.chains, design.designed, strict=True)
                    if was_designed
                ]
                full_sequences.append("/".join(designed_seqs))
                generated_sequences.append(self._select_output_sequence(design, struct_input))
                perplexities.append(design.metrics.perplexity)
                sequence_recoveries.append(design.metrics.sequence_recovery)

        check_fixed_positions_kept(self, sampling_structure_inputs, generated_sequences)
        key = self._spec.key
        for proposal, sequence, full_sequence, perplexity, recovery in zip(
            self.segment.proposal_sequences,
            generated_sequences,
            full_sequences,
            perplexities,
            sequence_recoveries,
            strict=True,
        ):
            proposal.sequence = sequence
            proposal._generator_metadata[key] = {
                "perplexity": perplexity,
                "sequence_recovery": recovery,
                "full_sequence": full_sequence,
            }

        # Write the generating structure onto each proposal sequence
        if len(sampling_structure_inputs) == 1:
            for proposal in self.segment.proposal_sequences:
                proposal.structure = sampling_structure_inputs[0].structure
        else:
            for proposal, struct_input in zip(self.segment.proposal_sequences, sampling_structure_inputs, strict=True):
                proposal.structure = struct_input.structure

    def _select_output_sequence(self, design: ProteinMPNNDesign, struct_input: InverseFoldingStructureInput) -> str:
        """Return the configured output chain's sequence from a ProteinMPNN design."""
        designed_chains: list[Chain] = []
        for chain, was_designed in zip(design.chains, design.designed, strict=True):
            if was_designed:
                assert not isinstance(chain, Fragment)  # noqa: S101 -- DesignedComplex never marks a ligand designed
                designed_chains.append(chain)
        chain_ids_to_redesign: list[str] = struct_input.chain_ids_to_redesign
        output_chain_id = self.output_chain_id
        if output_chain_id is None and self.config.structure_source == "proposal_structure":
            # The segment holds one chain; tied protomers share one sequence, so the first stands for all.
            output_chain_id = chain_ids_to_redesign[0]
        if output_chain_id is None:
            return "/".join(chain.sequence for chain in designed_chains)
        if output_chain_id not in chain_ids_to_redesign:
            raise ValueError(
                f"output_chain_id {output_chain_id!r} not found in chain_ids_to_redesign {chain_ids_to_redesign}"
            )
        for chain in designed_chains:
            if chain.id == output_chain_id:
                return chain.sequence
        raise ValueError(
            f"output_chain_id {output_chain_id!r} not found among designed chains "
            f"{[chain.id for chain in designed_chains]} (chain_ids_to_redesign={chain_ids_to_redesign})"
        )


@generator(
    key="proteinmpnn",
    label="ProteinMPNN Inverse Folding",
    config=ProteinMPNNGeneratorConfig,
    description="ProteinMPNN structure-conditioned protein sequence design",
    uses_gpu=True,
    tools_called=["proteinmpnn-sample"],
    supported_sequence_types=["protein"],
)
@final
class ProteinMPNNGenerator(_ProteinMPNNBase):
    """Protein sequence generator using ProteinMPNN inverse folding model.

    This generator uses ProteinMPNN to design protein sequences that are predicted
    to fold into a given 3D backbone structure. Unlike mutation-based generators
    that refine existing sequences, ProteinMPNN generates sequences directly from
    structural information.

    ProteinMPNN is particularly effective for:

    - Redesigning existing proteins while maintaining fold
    - Designing sequences for computationally generated backbones
    - Creating sequence diversity for experimental screening
    - Stabilizing protein structures through sequence optimization

    Attributes:
        batch_size (int): Number of sequences to generate per batch.

    Example:
        >>> from proto_language.generator import ProteinMPNNGenerator, ProteinMPNNGeneratorConfig
        >>> from proto_language.core import Segment
        >>> config = ProteinMPNNGeneratorConfig(
        ...     structure_inputs="/path/to/backbone.pdb",
        ...     temperature=0.1,
        ... )
        >>> gen = ProteinMPNNGenerator(config)
        >>> segment = Segment(length=100, sequence_type="protein")
        >>> gen.assign(segment)
        >>> gen.sample()  # Generates num_proposals sequences from the backbone
    """

    def _run_tool(self, structure_inputs: list[InverseFoldingStructureInput], tool_kwargs: dict[str, Any]) -> Any:
        """Run the standard ProteinMPNN sampler.

        Args:
            structure_inputs (list[InverseFoldingStructureInput]): Structures to sample from.
            tool_kwargs (dict[str, Any]): Shared tool config fields.

        Returns:
            Any: Tool output with ``design_sets``.
        """
        return run_proteinmpnn_sample(
            inputs=InverseFoldingInput(inputs=structure_inputs),
            config=ProteinMPNNSampleConfig(**tool_kwargs),
        )


@generator(
    key="proteinmpnn-homooligomer",
    label="ProteinMPNN Homooligomer",
    config=ProteinMPNNHomooligomerGeneratorConfig,
    description="ProteinMPNN design with one shared sequence tied across homo-oligomer protomers",
    uses_gpu=True,
    tools_called=["proteinmpnn-sample-homooligomer"],
    supported_sequence_types=["protein"],
)
@final
class ProteinMPNNHomooligomerGenerator(_ProteinMPNNBase):
    """ProteinMPNN generator that ties all redesigned chains to one protomer sequence.

    With ``structure_source="proposal_structure"`` every protein chain of each proposal's
    attached structure (e.g. an ``rfdiffusion-mpnn-homooligomer`` assembly) is a protomer.

    Example:
        >>> config = ProteinMPNNHomooligomerGeneratorConfig(
        ...     structure_inputs={"structure": "/path/to/dimer.pdb", "chains_to_redesign": ["A", "B"]},
        ... )
        >>> gen = ProteinMPNNHomooligomerGenerator(config)
        >>> gen.assign(Segment(length=100, sequence_type="protein"))
        >>> gen.sample()  # Each proposal is the shared protomer sequence, e.g. "MKV.../MKV..."
    """

    _ties_protein_chains = True

    def _run_tool(self, structure_inputs: list[InverseFoldingStructureInput], tool_kwargs: dict[str, Any]) -> Any:
        """Run ProteinMPNN's homooligomer sampler.

        Args:
            structure_inputs (list[InverseFoldingStructureInput]): Structures whose redesigned chains are protomers.
            tool_kwargs (dict[str, Any]): Shared tool config fields.

        Returns:
            Any: Tool output with ``design_sets``.
        """
        return run_proteinmpnn_sample_homooligomer(
            inputs=ProteinMPNNHomooligomerSampleInput(inputs=[_to_homooligomer_input(s) for s in structure_inputs]),
            config=ProteinMPNNHomooligomerSampleConfig(**tool_kwargs),
        )
