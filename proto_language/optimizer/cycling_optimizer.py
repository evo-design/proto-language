"""Cycling optimizer: alternate a conditioning function with a generator.

Provides the ``cycling`` optimization strategy (registered via ``@optimizer``). Each cycle feeds the
current ``result_sequences`` to a user-defined conditioning function, passes that conditioning data
into the generator's ``sample()``, then either keeps every proposal (no constraints) or accepts only
proposals passing the filter constraints. Repeating drives feedback loops such as Protein Hunter
(structure prediction -> inverse folding hallucination), reachable in JSON via the registered
``protein-hunter`` pipeline or programmatically via a Python ``conditioning_fn``. Targets a single
segment; with ``protein_hunter.fold_construct`` the pipeline folds the target's whole construct as one complex.

Examples:
    >>> from proto_tools import Chain, Complex, predict_structures
    >>> from proto_language.core import Construct, Program, Segment, Sequence
    >>> from proto_language.generator import ProteinMPNNGenerator, ProteinMPNNGeneratorConfig
    >>> from proto_language.optimizer import CyclingOptimizer, CyclingOptimizerConfig
    >>> protein = Segment(sequence="X" * 100, sequence_type="protein", label="designed_protein")
    >>> gen = ProteinMPNNGenerator(ProteinMPNNGeneratorConfig(temperature=0.1, excluded_amino_acids=["C"]))
    >>> gen.assign(protein)
    >>> def structure_conditioning_fn(sequences: list[Sequence]) -> list:
    ...     complexes = [
    ...         Complex(chains=[Chain(sequence=seq.sequence, entity_type=seq.sequence_type)]) for seq in sequences
    ...     ]
    ...     return predict_structures(complexes, "boltz2", {}).structures  # condition each cycle on folds
    >>> optimizer = CyclingOptimizer(
    ...     target_segment=protein,
    ...     constructs=[Construct([protein])],
    ...     generators=[gen],
    ...     constraints=[],
    ...     config=CyclingOptimizerConfig(num_steps=5, num_results=2),
    ...     conditioning_fn=structure_conditioning_fn,
    ... )
    >>> Program(optimizers=[optimizer], num_results=2).run()  # runs the cycles
"""

import copy
import logging
import random
from collections.abc import Callable
from typing import Any, Literal, final, get_args

from proto_tools.utils.tool_io import MissingAssetError
from pydantic import model_validator

from proto_language.core import (
    Constraint,
    Construct,
    Generator,
    GeneratorInputType,
    Optimizer,
    Segment,
    Sequence,
)
from proto_language.generator import ProteinMPNNHomooligomerGenerator
from proto_language.optimizer.optimizer_registry import optimizer
from proto_language.utils.base import BaseConfig, ConfigField, PlateauStopConfig

logger = logging.getLogger(__name__)

# =============================================================================
# Predefined Pipelines
# =============================================================================

# AlphaFold2 excluded: deterministic in our codepath (use_msa=False, dropout=False)
# would break cycling diversity. See proto-tools/notes/seeding.md.
CyclingStructureTool = Literal["boltz2", "chai1", "alphafold3"]


class ProteinHunterPipelineConfig(BaseConfig):
    """Configuration for the protein-hunter pipeline.

    The protein-hunter pipeline implements iterative structure prediction -> inverse folding
    cycles for de novo protein design (hallucination).

    Attributes:
        structure_tool (CyclingStructureTool): Structure prediction tool to use. One of "boltz2", "chai1", "alphafold3".
        fold_construct (bool): Fold the target's construct as one multi-chain complex and redesign
            only the target chain (every tied chain with ``proteinmpnn-homooligomer``). Every
            construct segment becomes its own chain, so a construct meant as one chain (e.g. binder
            + linker + tag) would fold as several; use it for constructs whose segments are separate
            molecules. A generator's ``output_chain_id``, if set, must name the target's chain label
            (``"A"`` for the first construct segment, ``"B"`` next, ...); ``proteinmpnn-homooligomer``
            requires it, naming any tied chain. The target must belong to exactly one construct.
            Each proposal's attached ``structure``, and so each result's, is then the whole complex:
            the predicted fold, or with ``fampnn`` its full-atom redesign of it. Constraints that read
            attached structures therefore score the complex unless they select chains (e.g.
            ``binder_chain``/``target_chains``).
    """

    structure_tool: CyclingStructureTool = ConfigField(
        default="boltz2",
        title="Structure Tool",
        description="Structure prediction tool: 'boltz2', 'chai1', or 'alphafold3'.",
    )
    fold_construct: bool = ConfigField(
        default=False,
        title="Fold Construct",
        description="Fold the construct as one complex; redesign the target chain (all tied chains for homo-oligomers).",
    )


def _create_protein_hunter_conditioning_fn(
    config: "CyclingOptimizerConfig",
    target_segment: Segment | None = None,
    generator: Generator | None = None,
    construct: Construct | None = None,
) -> Callable[..., Any]:
    """Create protein hunter conditioning function (structure prediction -> inverse folding).

    The Protein Hunter algorithm predicts 3D structures from current sequences,
    then uses those structures to condition inverse folding for the next iteration.
    With ``protein_hunter.fold_construct``, each proposal is folded with every segment of
    ``construct`` as one chain (tied segments carry the proposal, others their result sequence)
    and only the target chain is redesigned; a ``proteinmpnn-homooligomer`` generator redesigns
    every tied chain as one protomer instead.

    Args:
        config (CyclingOptimizerConfig): Constraint configuration controlling evaluation parameters.
        target_segment (Segment | None): Segment being optimized; required with ``fold_construct``.
        generator (Generator | None): Target generator whose segments are tied; required with ``fold_construct``.
        construct (Construct | None): The one construct containing the target; required with ``fold_construct``.

    Returns:
        Callable[..., Any]: Conditioning function; it raises ``ValueError`` when called if a
            fixed partner segment of ``construct`` has no sequence.

    Raises:
        ValueError: If ``fold_construct`` is set without a target, generator and single construct, or the
            generator's ``output_chain_id`` is not a chain being redesigned (it is required with
            ``proteinmpnn-homooligomer``).
    """
    from proto_tools import Chain, Complex, InverseFoldingStructureInput, predict_structures
    from proto_tools.entities.complex import chain_label
    from proto_tools.entities.structures import ChainSelection

    segments: tuple[Segment, ...] = ()
    tied: tuple[Segment, ...] = ()
    redesign: list[str] = []
    if config.protein_hunter is not None and config.protein_hunter.fold_construct:
        if target_segment is None or generator is None or construct is None:
            raise ValueError(
                "fold_construct needs the target segment, its generator and exactly one construct holding it."
            )
        segments = construct.segments
        tied = generator.segments
        if isinstance(generator, ProteinMPNNHomooligomerGenerator):
            # Tied protomers are designed jointly; the tool needs every protomer chain.
            redesign = [chain_label(j) for j, seg in enumerate(segments) if seg in tied]
            if generator.output_chain_id not in redesign:
                # Unset, ProteinMPNN would join every designed chain with "/" into one sequence.
                raise ValueError(
                    f"fold_construct with proteinmpnn-homooligomer redesigns chains {redesign}; set the "
                    f"generator's output_chain_id to one of them, got {generator.output_chain_id!r}."
                )
        else:
            redesign = [chain_label(segments.index(target_segment))]
            output_chain_id = getattr(generator, "output_chain_id", None)
            if output_chain_id is not None and output_chain_id not in redesign:
                # Caught here rather than at the first sample, which runs after a fold.
                raise ValueError(
                    f"fold_construct redesigns the target as chain {redesign[0]!r}; the generator's "
                    f"output_chain_id must be unset or {redesign[0]!r}, got {output_chain_id!r}."
                )

    structure_tool = config.protein_hunter.structure_tool if config.protein_hunter else "boltz2"

    def _make_rng() -> random.Random | None:
        if config.seed is None:
            return None
        return random.Random(config.seed)  # noqa: S311 -- non-cryptographic

    # Mutable RNG container so `_reset_seed_state` can swap it; advances one seed per cycle.
    state = {"rng": _make_rng()}

    def conditioning_fn(sequences: list[Sequence]) -> list[Any]:
        # Hallucinated sequences have no homologs, so skip ColabFold MSA search.
        tool_config: dict[str, Any] = {"use_msa": False}
        rng = state["rng"]
        if rng is not None:
            tool_config["seed"] = rng.randint(0, 2**31 - 1)
        if segments:
            for seg in segments:
                if seg not in tied and any(not s.sequence for s in seg.result_sequences):
                    raise ValueError(f"fold_construct requires a sequence for partner segment {seg.label!r}.")
            complexes = [
                Complex(
                    chains=[
                        Chain(
                            id=chain_label(j),
                            sequence=seq.sequence if seg in tied else seg.result_sequences[i].sequence,
                            entity_type=seg.sequence_type,
                        )
                        for j, seg in enumerate(segments)
                    ]
                )
                for i, seq in enumerate(sequences)
            ]
        else:
            complexes = [
                Complex(chains=[Chain(sequence=seq.sequence, entity_type=seq.sequence_type)]) for seq in sequences
            ]
        structures = predict_structures(complexes, structure_tool, tool_config).structures
        for seq, structure in zip(sequences, structures, strict=True):
            seq.structure = structure
        if segments:
            return [
                InverseFoldingStructureInput(structure=s, chains_to_redesign=ChainSelection.model_validate(redesign))
                for s in structures
            ]
        return structures

    def _reset_seed_state() -> None:
        state["rng"] = _make_rng()

    conditioning_fn._reset_seed_state = _reset_seed_state  # type: ignore[attr-defined]
    return conditioning_fn


# Pipeline registry: factory + required generator input_type. Each factory is called as
# ``factory(config, target_segment, generator, construct)``.
CYCLING_PIPELINES: dict[str, dict[str, Any]] = {
    "protein-hunter": {
        "factory": _create_protein_hunter_conditioning_fn,
        "required_input_type": GeneratorInputType.STRUCTURE,
    },
}


# =============================================================================
# Predefined Pipeline Helpers
# =============================================================================


def _build_pipeline_conditioning_fn(
    config: "CyclingOptimizerConfig", target_segment: Segment, generator: Generator, constructs: list[Construct]
) -> Callable[..., Any]:
    """Build a conditioning_fn from a registered pipeline; validate the generator's input_type."""
    assert config.pipeline is not None  # noqa: S101 -- mypy type narrowing; caller checks
    spec = CYCLING_PIPELINES[config.pipeline]
    required_input_type: GeneratorInputType = spec["required_input_type"]
    if generator.input_type != required_input_type:
        raise ValueError(
            f"Pipeline '{config.pipeline}' requires a generator with input_type={required_input_type!r}, "
            f"got {generator.input_type!r}."
        )
    # Ambiguous when the target sits in several constructs; a pipeline that needs one then raises.
    holding = [c for c in constructs if target_segment in c.segments]
    construct = holding[0] if len(holding) == 1 else None
    return spec["factory"](config, target_segment, generator, construct)  # type: ignore[no-any-return]


# =============================================================================
# Config
# =============================================================================


class CyclingOptimizerConfig(PlateauStopConfig):
    """Configuration for CyclingOptimizer.

    This optimizer cycles between a conditioning function and a generator.
    On each cycle, the conditioning function receives the current proposal sequences,
    produces conditioning data, which is then passed to the generator's sample() method.

    The conditioning function can be provided either:
    1. Directly via the ``conditioning_fn`` parameter (programmatic use)
    2. Via the ``pipeline`` field using a predefined pipeline (API/JSON use)

    Attributes:
        num_steps (int): Number of conditioning -> generation cycles to run.
            Each cycle calls the conditioning function, then the generator.
            Must be >= 1.

        num_results (int | None): Number of independent proposal trajectories
            to maintain. Each proposal is processed independently through the
            conditioning function and generator. Overrides program-level ``num_results``
            if set.

        pipeline (Literal['protein-hunter'] | None): Predefined conditioning pipeline.
            - ``"protein-hunter"``: Structure prediction -> inverse folding cycle.
              Requires an inverse_folding generator.

        protein_hunter (ProteinHunterPipelineConfig | None): Configuration for protein-hunter pipeline.
            Only used when ``pipeline="protein-hunter"``.

        verbose (bool): Whether to print progress information. Default: ``False``.
        tracking_interval (int): Number of steps between progress snapshots.
        track_proposals (bool): Whether to record proposal sequences alongside accepted results.
        checkpoint_interval (int | None): Must stay None; this optimizer refuses mid-stage checkpoints.

        plateau_patience (int | None): Non-improving cycles before stopping (the first sets the baseline); None disables it.
            Constraints here are filters, so the best energy is ``inf`` until a trajectory first
            passes and 0 from then on: the stage stops at cycle ``plateau_patience`` if none has
            passed by then, else ``plateau_patience`` cycles after the first pass (after
            ``plateau_patience + 1`` cycles without constraints, where every energy is 0).

        plateau_min_delta (float): Minimum decrease of the best energy that counts as improvement.

    Note:
        - Pipeline-specific constraints:
          - ``protein-hunter`` requires an inverse_folding generator
        - Constraints are optional but if provided must be filter constraints
          (must have ``threshold`` set)

    Example:
        >>> from proto_language.optimizer.cycling_optimizer import (
        ...     CyclingOptimizerConfig,
        ...     ProteinHunterPipelineConfig,
        ... )
        >>> config = CyclingOptimizerConfig(
        ...     num_steps=5,
        ...     num_results=4,
        ...     pipeline="protein-hunter",
        ...     protein_hunter=ProteinHunterPipelineConfig(structure_tool="boltz2"),
        ... )
    """

    # Required parameters
    num_steps: int = ConfigField(
        ge=1,
        title="Number of Steps",
        description="Number of conditioning-then-generation cycles to run.",
    )
    num_results: int | None = ConfigField(
        default=None,
        ge=1,
        title="Design Candidates",
        description="Candidate design trajectories for this optimizer. Overrides program-level count.",
    )
    pipeline: Literal["protein-hunter"] | None = ConfigField(
        default=None,
        title="Pipeline",
        description="Predefined conditioning pipeline. 'protein-hunter' uses structure prediction -> inverse folding.",
    )
    protein_hunter: ProteinHunterPipelineConfig | None = ConfigField(
        default=None,
        title="Protein Hunter Config",
        description="Configuration for protein-hunter pipeline. Only used when pipeline='protein-hunter'.",
    )

    @model_validator(mode="after")
    def validate_pipeline_config(self) -> "CyclingOptimizerConfig":
        """Auto-create pipeline-specific sub-config when omitted."""
        if self.pipeline == "protein-hunter" and self.protein_hunter is None:
            self.protein_hunter = ProteinHunterPipelineConfig()
        return self


@optimizer(
    key="cycling",
    label="Cycling Optimizer",
    config=CyclingOptimizerConfig,
    description="Alternates a conditioning step with a generation step each cycle to drive feedback loops such as Protein Hunter (structure prediction -> inverse folding), keeping proposals that pass the filter constraints.",
    # The protein-hunter pipeline folds each cycle with its structure_tool (CyclingStructureTool).
    tools_called=[f"{tool}-prediction" for tool in get_args(CyclingStructureTool)],
    targets_single_segment=True,
)
@final
class CyclingOptimizer(Optimizer):
    """Cycling optimizer for iterative sequence refinement.

    A generalized optimizer that cycles between a user-defined conditioning function
    and a generator:

    1. Call conditioning function with current sequences (from result_sequences)
    2. Pass conditioning output to generator's sample() method (into proposal_sequences)
    3. Accept passing proposals into result_sequences (failed stay unchanged)
    4. Repeat for num_steps
    5. With a ``pipeline``, refold the final results once more (one extra fold per run) so each
       ``.structure`` matches its sequence; a custom ``conditioning_fn`` leaves results as generated.
       The refold folds what the cycles fold (the whole complex with ``fold_construct``), reaches
       tied segments, and runs before the last snapshot whenever the loop ends: after the last
       cycle or at an early stop. On a deadline stop that fold runs past the deadline, so the
       partial results a caller can still export match their structures.

    This enables flexible optimization patterns such as:
    - Protein Hunter: Structure prediction -> inverse folding cycles
    - Evo2 with feedback: Constraint-guided prompt modification -> generation cycles

    Attributes:
        target_segment: The segment being optimized.
        generator: The generator to use for sequence generation. Its ``_sample()`` must
            accept the conditioning data as its first non-self positional argument.
        conditioning_fn: User-defined function that produces conditioning data.
        num_steps: Number of cycles to run.
        num_results: Number of independent proposal trajectories.

    Example:
        >>> def my_conditioning_fn(sequences):
        ...     return [process(seq) for seq in sequences]
        >>> optimizer = CyclingOptimizer(
        ...     target_segment=segment,
        ...     constructs=[construct],
        ...     generators=[generator],
        ...     constraints=[],
        ...     config=CyclingOptimizerConfig(num_steps=5, num_results=4),
        ...     conditioning_fn=my_conditioning_fn,
        ... )
        >>> optimizer.run()

    Note:
        - Constraints are optional; if provided, must be filter constraints
          (have ``threshold`` set) - only passing proposals update result_sequences
    """

    config_class = CyclingOptimizerConfig
    config: CyclingOptimizerConfig
    _mid_stage_checkpoint_refusal = "its pipelines keep per-cycle structures and a fold-seed RNG inside run()"
    _supports_early_stop = True
    _require_non_empty_constraints = False

    def __init__(
        self,
        target_segment: Segment,
        constructs: list[Construct],
        generators: list[Generator],
        constraints: list[Constraint],
        config: CyclingOptimizerConfig,
        conditioning_fn: Callable[[list[Sequence]], list[Any]] | None = None,
        custom_logging: Callable[[int, tuple[Segment, ...]], None] | None = None,
        clear_tool_cache: int | bool | list[str] = 100 * 1024 * 1024,
    ) -> None:
        """Initialize the Cycling Optimizer.

        Args:
            target_segment (Segment): The specific Segment to optimize. Must belong to one
                of the constructs.
            constructs (list[Construct]): List of Construct objects. The target_segment must belong
                to one of these.
            generators (list[Generator]): List containing exactly one Generator.
            constraints (list[Constraint]): List of Constraint objects for filtering. Can be empty.
                If provided, all constraints must have ``threshold`` set (filter mode).
            config (CyclingOptimizerConfig): Configuration object with algorithm parameters.
            conditioning_fn (Callable[[list[Sequence]], list[Any]] | None): User-defined function that produces conditioning data.
                Signature: ``(sequences: List[Sequence]) -> List[Any]``. Returns one conditioning item per proposal.
                Mutually exclusive with ``config.pipeline`` — use one or the other.
            custom_logging (Callable[[int, tuple[Segment, ...]], None] | None): Optional callback called at tracked steps (governed by ``tracking_interval``)
                with signature ``(step: int, segments: tuple[Segment, ...]) -> None``.
            clear_tool_cache (int | bool | list[str]): Cache management setting. (int) byte threshold,
                (bool) clear all, or (List[str]) specific tool names.

        Raises:
            ValueError: If generators list doesn't contain exactly one generator,
                target_segment is not in constructs, constraints don't have thresholds set,
                both conditioning_fn and pipeline are provided, or neither is provided,
                or num_results cannot be determined.
        """
        if len(generators) != 1:
            raise ValueError(f"CyclingOptimizer requires exactly one generator, got {len(generators)}.")
        generator = generators[0]

        self.config = config

        # Mutex: exactly one of pipeline / conditioning_fn must be set.
        if (config.pipeline is None) == (conditioning_fn is None):
            raise ValueError(
                f"Specify exactly one of 'conditioning_fn' or 'pipeline'. "
                f"Available pipelines: {list(CYCLING_PIPELINES.keys())}"
            )
        if conditioning_fn is None:
            conditioning_fn = _build_pipeline_conditioning_fn(config, target_segment, generator, constructs)

        # Store for validation before super().__init__
        self.target_segment: Segment = target_segment
        self.generator: Generator = generator
        self.conditioning_fn = conditioning_fn
        self.pipeline: str | None = config.pipeline
        self.protein_hunter: ProteinHunterPipelineConfig | None = config.protein_hunter

        super().__init__(
            constructs=constructs,
            generators=[generator],
            constraints=constraints,
            num_results=config.num_results,
            clear_tool_cache=clear_tool_cache,
            custom_logging=custom_logging,
            verbose=config.verbose,
            tracking_interval=config.tracking_interval,
            track_proposals=config.track_proposals,
            seed=config.seed,
        )

        self.num_steps: int = config.num_steps

    def _reset_seed_state(self) -> None:
        # Base resets optimizer/generator/constraint RNGs; also reset the conditioning_fn's RNG if it exposes a hook.
        super()._reset_seed_state()
        reset = getattr(self.conditioning_fn, "_reset_seed_state", None)
        if callable(reset):
            reset()

    def run(self) -> None:
        """Execute the cycling optimization loop."""
        self._prepare_run()

        logger.info(
            f"CyclingOptimizer: {self.num_steps} steps, {self.num_proposals} proposals, "
            f"pipeline={self.pipeline!r}, "
            f"{len(self.constraints)} constraints (filter only)"
        )

        self._save_progress_snapshot(
            time_step=0,
            optimizer_metadata={
                "type": "cycling",
                "num_steps": self.num_steps,
                "num_results": self.num_results,
                "num_proposals": self.num_proposals,
                "pipeline": self.pipeline,
                "proposal_count": len(self._proposal_outcomes),
                "accepted_proposal_count": self._proposal_outcomes.count("accepted"),
            },
        )

        for step in range(1, self.num_steps + 1):
            # 1. Condition from current best (result_sequences)
            current_sequences = list(self.target_segment.result_sequences)
            conditioning_data = self.conditioning_fn(current_sequences)

            if len(conditioning_data) != self.num_proposals:
                raise ValueError(
                    f"conditioning_fn returned {len(conditioning_data)} items, expected {self.num_proposals}."
                )

            # 2. Generate proposals — ``conditioning_data`` binds to the generator's first ``_sample()`` kwarg.
            #    MissingAssetError carve-out preserves the proto-tools skip hook.
            try:
                self.generator.sample(conditioning_data)
            except MissingAssetError:
                raise
            except Exception as exc:
                raise RuntimeError(f"CyclingOptimizer step {step}/{self.num_steps} failed") from exc

            # 3. Evaluate and accept/reject
            if self.constraints:
                prev_energies = list(self.energy_scores)
                self.score_energy()
                for i in range(self.num_proposals):
                    # accept
                    if self._proposal_outcomes[i] == "accepted":
                        for seg in self.generator.segments:
                            seg.result_sequences[i] = copy.deepcopy(seg.proposal_sequences[i])
                    else:  # reject
                        self.energy_scores[i] = prev_energies[i]
            else:
                for seg in self.generator.segments:
                    seg.result_sequences = [copy.deepcopy(seq) for seq in seg.proposal_sequences]
                self.energy_scores = [0] * self.num_proposals
                self._proposal_outcomes = ["accepted"] * self.num_proposals
                self._proposal_energy_scores = [0] * self.num_proposals

            stop = step < self.num_steps and self._should_stop()  # The last step is a full finish
            if (step == self.num_steps or stop) and self.pipeline is not None:
                self._refold_results()
            if step % self.tracking_interval == 0 or step == self.num_steps or stop:
                self._save_progress_snapshot(
                    time_step=step,
                    optimizer_metadata={
                        "type": "cycling",
                        "num_steps": self.num_steps,
                        "num_results": self.num_results,
                        "num_proposals": self.num_proposals,
                        "pipeline": self.pipeline,
                        "proposal_count": len(self._proposal_outcomes),
                        "accepted_proposal_count": self._proposal_outcomes.count("accepted"),
                    },
                )
                self._log_step_progress(step)
            if stop:
                break

    def _refold_results(self) -> None:
        """Refold the target's results so each ``.structure`` matches its sequence; copy it to tied segments.

        Accepted proposals carry the fold of the previous cycle's sequence. The pipeline's
        conditioning function folds what each cycle folds (with ``fold_construct``, the whole
        construct) and sets each target result's ``.structure``; tied results take the target's.
        """
        self.conditioning_fn(list(self.target_segment.result_sequences))
        for seg in self.generator.segments:
            if seg is not self.target_segment:
                for tied, target in zip(seg.result_sequences, self.target_segment.result_sequences, strict=True):
                    # Accepted results mirror the target; a never-accepted one keeps a differing start.
                    if tied.sequence == target.sequence:
                        tied.structure = target.structure

    def _validate_optimizer(self) -> None:
        """Validate target segment membership, callable conditioning_fn, and filter-only constraints."""
        super()._validate_optimizer()
        self._validate_target_segment(self.target_segment)

        if not callable(self.conditioning_fn):
            raise TypeError(f"conditioning_fn must be callable, got {type(self.conditioning_fn)}")

        for i, constraint in enumerate(self.constraints):
            if constraint.threshold is None:
                raise ValueError(
                    f"CyclingOptimizer only supports filter constraints. "
                    f"Constraint {i} ('{constraint.label}') has no threshold set."
                )

    def _log_step_progress(self, step: int) -> None:
        """Log step progress as a multi-line INFO block."""
        logger.info(f"Step {step}/{self.num_steps}")
        filter_summary = self._format_filter_summary()
        if filter_summary is not None:
            logger.info(f"  filters: {filter_summary}")
        for line in self._format_scoring_lines():
            logger.info(f"  {line}")
        logger.info(f"  energy:  {self._format_energy_summary()}")
        num_accepted = self._proposal_outcomes.count("accepted")
        logger.info(f"  accepted {num_accepted}/{self.num_proposals} proposals")
        logger.debug(f"  result_seq[0]: {self.target_segment.result_sequences[0].sequence}")
        if self.custom_logging:
            self.custom_logging(step, self.segments)
