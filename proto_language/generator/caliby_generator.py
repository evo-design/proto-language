"""Caliby generator for Potts-model, structure-conditioned protein sequence design.

Provides ``CalibyGenerator``, an inverse-folding generator that calls proto-tools'
``caliby-sample``. Caliby turns backbone geometry into an explicit Potts energy and samples
sequences from it by Monte Carlo; giving a structure input ``conformers`` averages that energy
over an ensemble, so the design is conditioned on several backbones at once.

Examples:
    >>> from proto_language.core import Segment
    >>> from proto_language.generator import CalibyGenerator, CalibyGeneratorConfig
    >>> gen = CalibyGenerator(CalibyGeneratorConfig(structure_inputs="/path/to/backbone.pdb"))
    >>> gen.assign(Segment(length=100, sequence_type="protein"))
    >>> gen.input_type.value  # 'structure'
"""

from typing import Any, final

from proto_tools import (
    CalibyDesign,
    CalibySampleConfig,
    CalibySampleInput,
    CalibyStructureInput,
    Chain,
    Fragment,
    InverseFoldingStructureInput,
    Structure,
    run_caliby_sample,
)
from proto_tools.tools.inverse_folding.caliby.caliby_sample import DESIGN_CHECKPOINTS, validate_checkpoint
from proto_tools.utils import AminoAcid
from pydantic import field_validator

from proto_language.core import Generator, GeneratorInputType
from proto_language.generator.generator_registry import generator
from proto_language.generator.structure_source import (
    StructureSourceConfig,
    check_fixed_positions_kept,
    resolve_structure_inputs,
)
from proto_language.utils.base import ConfigField


class CalibyGeneratorConfig(StructureSourceConfig):
    """Configuration object for CalibyGenerator.

    Defaults follow ``CalibySampleConfig`` in proto-tools. Designs are backbone-only: the
    structure attached to each proposal carries the designed residues on the input backbone,
    without sidechains (run ``caliby-pack`` to place them).

    Attributes:
        model_checkpoint (str): Bundled design checkpoint (``"caliby"``, ``"soluble_caliby"``,
            ``"soluble_caliby_v1"``, ``"caliby_distill"``, ``"soluble_caliby_distill"``) or a
            path to a ``.ckpt`` file. ``soluble_caliby_v1`` also saw interfaces in training.
        structure_source (StructureSource): ``"configured_structure_inputs"`` (default) designs on
            ``structure_inputs``; ``"proposal_structure"`` designs each proposal on its attached
            structure (no conformers), redesigning only ``output_chain_id`` (inferred for
            one-protein-chain structures). ``structure_inputs`` must then be unset.
        proposal_fixed_positions (list[int] | None): With ``"proposal_structure"``, segment
            positions (1-indexed) kept as they are in each proposal's structure.
        structure_inputs (list[CalibyStructureInput] | None): Structure(s) to design against.
            Each may add ``conformers`` (ensemble-conditioned design), ``chains_to_redesign``,
            ``fixed_positions`` (1-indexed ordinals), ``symmetric_chains`` and
            ``pinned_residues``. Accepts a path, PDB string, ``Structure``, dict,
            ``InverseFoldingStructureInput``, or a list of these. Optional so
            ``CyclingOptimizer`` can pass structures at sample time.
        output_chain_id (str | None): For multi-chain designs, write only this chain's
            sequence to the segment. If unset, designed chains are joined with ``"/"``. With
            ``"proposal_structure"``, the one chain redesigned.
        temperature (float): Final Potts sampling temperature; sampling anneals from 1.0
            down to it. Raise toward 0.1-0.2 for more diverse sequences.
        potts_sweeps (int): Monte Carlo sweeps per designed sequence.
        excluded_amino_acids (list[AminoAcid] | None): One-letter codes never placed at a
            designed position.
        use_primary_res_type (bool): Take residue identities from the primary conformer
            rather than each conformer's own (ensemble design only).
        conformer_batch_size (int): Conformers per forward pass for ensemble-conditioned
            design (the tool's ``batch_size``). Designs themselves are not batched: they are
            sampled one after another from one set of Potts parameters.
        device (str): Device for model inference, e.g. ``"cuda"`` or ``"cuda:0"``.
        verbose (bool): Whether to print status messages during execution.

    Examples:
        >>> config = CalibyGeneratorConfig(
        ...     structure_inputs={"structure": "/path/to/complex.pdb", "chains_to_redesign": ["A"]},
        ...     output_chain_id="A",
        ...     temperature=0.1,
        ... )
    """

    model_checkpoint: str = ConfigField(
        default="caliby",
        title="Model Checkpoint",
        description="Bundled Caliby design checkpoint name, or a path to a custom .ckpt file.",
    )
    structure_inputs: list[CalibyStructureInput] | None = ConfigField(
        default=None,
        title="Structure Inputs",
        description="Structure(s) with optional conformers, chains_to_redesign and position constraints.",
    )
    output_chain_id: str | None = ConfigField(
        default=None,
        title="Output Chain",
        description="When designing several chains, write only this chain's sequence to the segment.",
    )
    temperature: float = ConfigField(
        default=0.01,
        gt=0.0,
        title="Temperature",
        description="Final Potts sampling temperature (annealed from 1.0); higher is more diverse.",
    )
    potts_sweeps: int = ConfigField(
        default=500,
        ge=1,
        title="Potts Sweeps",
        description="Monte Carlo sweeps per designed sequence; more converges closer to the optimum.",
    )
    excluded_amino_acids: list[AminoAcid] | None = ConfigField(
        default=None,
        title="Excluded Amino Acids",
        description="One-letter codes never placed at a designed position (e.g. 'C').",
    )
    use_primary_res_type: bool = ConfigField(
        default=True,
        title="Use Primary Residue Types",
        description="Take residue identities from the primary conformer (ensemble design only).",
    )
    conformer_batch_size: int = ConfigField(
        default=4,
        ge=1,
        title="Conformer Batch Size",
        description="Conformers per forward pass in ensemble-conditioned design; lower on GPU OOM.",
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

    @field_validator("model_checkpoint")
    @classmethod
    def validate_model_checkpoint(cls, value: str) -> str:
        """Reject packer and unknown checkpoints at config time, as ``CalibySampleConfig`` does."""
        return validate_checkpoint(value, DESIGN_CHECKPOINTS, "design")

    @field_validator("structure_inputs", mode="before")
    @classmethod
    def normalize_structure_inputs(cls, v: Any) -> Any:
        """Convert flexible formats, including generic inverse-folding inputs, to ``CalibyStructureInput``."""
        if v is None:
            return None
        if not isinstance(v, list):
            v = [v]
        result: list[CalibyStructureInput] = []
        for item in v:
            if isinstance(item, CalibyStructureInput):
                result.append(item)
            elif isinstance(item, InverseFoldingStructureInput):
                # e.g. from the cycling optimizer's protein-hunter pipeline; keep its chain selections.
                result.append(CalibyStructureInput(**dict(item)))
            elif isinstance(item, (str, Structure)):
                result.append(CalibyStructureInput(structure=Structure.model_validate(item)))
            elif isinstance(item, dict):
                result.append(CalibyStructureInput(**item))
            else:
                raise ValueError(f"Unsupported structure_inputs item type: {type(item)}")
        return result


@generator(
    key="caliby",
    label="Caliby Inverse Folding",
    config=CalibyGeneratorConfig,
    description="Caliby Potts-model structure-conditioned protein design, optionally over a conformer ensemble",
    uses_gpu=True,
    tools_called=["caliby-sample"],
    supported_sequence_types=["protein"],
)
@final
class CalibyGenerator(Generator):
    """Protein sequence generator using Caliby's Potts-model inverse folding.

    One structure yields every proposal; ``N`` structures yield one proposal each (``N`` must
    equal the proposal count). Each proposal carries Caliby's designed backbone (designed
    residues, no sidechains) and, under ``_generator_metadata["caliby"]``, the design's Potts
    energy (lower is more favorable), per-residue energy and native sequence recovery.

    Examples:
        >>> gen = CalibyGenerator(CalibyGeneratorConfig(structure_inputs="/path/to/backbone.pdb"))
        >>> gen.assign(Segment(length=100, sequence_type="protein"))
        >>> gen.sample()  # Each proposal is a designed sequence, e.g. "MKV..."
    """

    input_type = GeneratorInputType.STRUCTURE

    def __init__(self, config: CalibyGeneratorConfig) -> None:
        """Initialize the Caliby generator.

        Args:
            config (CalibyGeneratorConfig): Generator configuration.
        """
        super().__init__()
        self.config = config
        self.structure_inputs = config.structure_inputs
        self.output_chain_id = config.output_chain_id

    def _sample(self, structure_inputs: list[CalibyStructureInput] | None = None) -> None:
        """Design sequences with Caliby and write them to the proposals in place.

        Args:
            structure_inputs (list[CalibyStructureInput] | None): Structures to use instead of
                the configured ones (e.g. from ``CyclingOptimizer``). Accepts the same formats
                as the config field. With ``structure_source="proposal_structure"`` each
                proposal's attached structure is used instead.

        Raises:
            ValueError: If no structure inputs are available, their count is neither 1 nor
                the number of proposals, ``output_chain_id`` names no designed chain, or a
                proposal structure is missing or does not match the segment.
        """
        self._validate_generator()
        num_proposals = self.segment.num_proposals
        sampling_inputs: list[CalibyStructureInput] | None = resolve_structure_inputs(self, structure_inputs)
        if sampling_inputs is None:
            raise ValueError(
                "No structure_inputs provided. Either pass structure_inputs to sample() or configure "
                "structure_inputs in the generator config."
            )

        if len(sampling_inputs) == 1:
            num_seqs = num_proposals
        elif len(sampling_inputs) == num_proposals:
            num_seqs = 1
        else:
            raise ValueError(
                f"Number of structure_inputs ({len(sampling_inputs)}) must either be 1 or match "
                f"num_proposals ({num_proposals})"
            )

        result = run_caliby_sample(
            inputs=CalibySampleInput(inputs=sampling_inputs),
            config=CalibySampleConfig(
                model_checkpoint=self.config.model_checkpoint,
                num_sequences_per_structure=num_seqs,
                batch_size=self.config.conformer_batch_size,
                temperature=self.config.temperature,
                potts_sweeps=self.config.potts_sweeps,
                excluded_amino_acids=self.config.excluded_amino_acids,
                use_primary_res_type=self.config.use_primary_res_type,
                seed=self._next_seed(),
                device=self.config.device,
                verbose=self.config.verbose,
            ),
        )

        designs: list[tuple[str, dict[str, Any], Structure]] = []
        for design_set, struct_input in zip(result.design_sets, sampling_inputs, strict=True):
            for design in design_set.complexes:
                designed = self._designed_chains(design)
                metrics = design.metrics
                designs.append(
                    (
                        self._select_output_sequence(designed, struct_input),
                        {
                            "potts_energy": float(metrics["potts_energy"]),
                            "avg_potts_energy": float(metrics["avg_potts_energy"]),
                            "sequence_recovery": float(metrics["sequence_recovery"]),
                            "full_sequence": "/".join(str(chain.sequence) for chain in designed),
                        },
                        design.structure,
                    )
                )

        check_fixed_positions_kept(self, sampling_inputs, [design[0] for design in designs])
        key = self._spec.key
        for proposal, (sequence, metadata, structure) in zip(self.segment.proposal_sequences, designs, strict=True):
            proposal.sequence = sequence
            proposal.structure = structure
            proposal._generator_metadata[key] = metadata

    @staticmethod
    def _designed_chains(design: CalibyDesign) -> list[Chain]:
        """Return the chains Caliby redesigned, in input chain order."""
        designed: list[Chain] = []
        for chain, was_designed in zip(design.chains, design.designed, strict=True):
            if was_designed:
                assert not isinstance(chain, Fragment)  # noqa: S101 -- DesignedComplex never marks a ligand designed
                designed.append(chain)
        return designed

    def _select_output_sequence(self, designed: list[Chain], struct_input: CalibyStructureInput) -> str:
        """Return the configured output chain's sequence, or every designed chain joined by ``"/"``."""
        if self.output_chain_id is None:
            return "/".join(str(chain.sequence) for chain in designed)
        for chain in designed:
            if chain.id == self.output_chain_id:
                return str(chain.sequence)
        raise ValueError(
            f"output_chain_id {self.output_chain_id!r} not found among designed chains "
            f"{[chain.id for chain in designed]} (chain_ids_to_redesign={struct_input.chain_ids_to_redesign})"
        )
