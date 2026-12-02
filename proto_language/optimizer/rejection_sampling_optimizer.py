"""Rejection Sampling Optimizer that samples independent proposals and returns the best constructs.

Provides the ``rejection-sampling`` optimization strategy. Each internal proposal batch
starts fresh from the captured result state (the prior-stage results, or the original
sequences on the first stage), runs every generator, and scores the
proposals with the constraints into one energy per proposal; no state is carried between
batches. The optimizer maintains a running top-``num_results`` set ordered by lowest energy,
generating up to ``num_samples`` proposals total and optionally stopping early once every
retained candidate beats ``energy_threshold``. Use it as a stateless, embarrassingly parallel
baseline when many cheap independent draws beat a guided walk.

Examples:
    >>> from proto_language.constraint import gc_content_constraint
    >>> from proto_language.core import Constraint, Construct, Program, Segment
    >>> from proto_language.generator import RandomNucleotideGenerator, RandomNucleotideGeneratorConfig
    >>> from proto_language.optimizer import RejectionSamplingOptimizer, RejectionSamplingOptimizerConfig
    >>> seg = Segment(length=20, sequence_type="dna")
    >>> gen = RandomNucleotideGenerator(RandomNucleotideGeneratorConfig())
    >>> gen.assign(seg)
    >>> gc = Constraint(inputs=[seg], function=gc_content_constraint, function_config={"min_gc": 80, "max_gc": 90})
    >>> optimizer = RejectionSamplingOptimizer(
    ...     constructs=[Construct([seg])],
    ...     generators=[gen],
    ...     constraints=[gc],
    ...     config=RejectionSamplingOptimizerConfig(num_samples=100, num_results=1),
    ... )
    >>> Program(optimizers=[optimizer], num_results=1).run()
"""

import bisect
import copy
import logging
import math
from collections.abc import Callable
from typing import Any, Literal, final

from proto_tools import Mmseqs2ClusteringConfig
from pydantic import model_validator

from proto_language.core import (
    Constraint,
    Construct,
    Generator,
    Optimizer,
    Sequence,
)
from proto_language.optimizer.optimizer_registry import optimizer
from proto_language.utils.base import ConfigField, PlateauStopConfig
from proto_language.utils.io import build_proposal_results
from proto_language.utils.pareto import extract_objective_vectors, nsga2_ranked_indices, nsga2_select_survivors
from proto_language.utils.serialization import decode_floats, encode_floats

logger = logging.getLogger(__name__)

# Passed threshold filters but did not enter the retained top-k at evaluation time.
DID_NOT_ENTER_TOP_K = "did_not_enter_top_k"


def _finite_number(value: Any) -> float | None:
    """Return value as finite float, else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    score = float(value)
    return score if math.isfinite(score) else None


def _proposal_snapshot_score(proposal: dict[str, Any]) -> tuple[float | None, str]:
    """Choose the scalar score recorded for a proposal progress snapshot."""
    rejected_by = proposal.get("rejected_by")
    if proposal.get("accepted") or rejected_by == DID_NOT_ENTER_TOP_K:
        score = _finite_number(proposal.get("energy_score"))
        return (score, "energy_score") if score is not None else (None, "none")

    if rejected_by:
        for construct in proposal.get("constructs", []) or []:
            for segment in construct.get("segments", []) or []:
                constraints = segment.get("constraints", {}) or {}
                constraint = constraints.get(rejected_by)
                if isinstance(constraint, dict):
                    score = _finite_number(constraint.get("score"))
                    if score is not None:
                        return score, "failed_filter_score"
    return None, "none"


def _proposal_filter_metadata(proposal: dict[str, Any]) -> tuple[str, str | None]:
    """Return whether the proposal passed threshold filters and the failing filter if any."""
    rejected_by = proposal.get("rejected_by")
    if rejected_by and rejected_by != DID_NOT_ENTER_TOP_K:
        return "failed", str(rejected_by)
    return "passed", None


class RejectionSamplingOptimizerConfig(PlateauStopConfig):
    """Configuration object for RejectionSamplingOptimizer.

    The Rejection Sampling optimizer generates or receives proposal sequences
    and keeps only the best ``num_results`` by lowest energy score. It processes
    generated proposals in internal batches and reports each proposal as the
    semantic iteration.

    Attributes:
        num_samples (int): Maximum number of generated samples. In
            ``existing_results`` mode, caps upstream candidates scored.

        num_results (int | None): Number of top sequences to keep and return (lowest
            energy scores). Overrides program-level ``num_results`` if set.

        proposal_source (Literal["generated", "existing_results"] | None): Whether to
            generate new proposals or score existing upstream results. If ``None``,
            derived from whether the optimizer has generators.

        proposal_batch_size (int | None): Number of proposal sequences to
            generate and evaluate per internal batch. If ``None``, inferred
            from the largest positive ``batch_size`` on generators and
            constraints, capped at ``num_samples``.

        energy_threshold (float | None): If set, enables early stopping. The
            optimizer stops before reaching ``num_samples`` if all top-``num_results``
            best proposals have energy below this threshold. Default: ``None``
            (no early stopping).

        survivor_selection (Literal["energy", "nsga2"]): Retain candidates by scalar
            energy or by NSGA-II Pareto rank over scoring constraints. ``"nsga2"``
            is incompatible with ``energy_threshold``.

        unique_results (bool): Keep at most one copy of each candidate (compared by its sequence in
            every segment) in the results. A proposal identical to a retained result does not enter
            the top-k, so fewer than ``num_results`` are returned when too few distinct candidates pass.

        diversity_clustering (Mmseqs2ClusteringConfig | None): After each proposal batch, cluster the
            retained results plus the batch's accepted proposals with ``mmseqs2-clustering`` over the
            segments that vary and keep the best of each cluster (by energy, or NSGA-II rank), filling
            any remaining slots with the next best. Set ``min_seq_id`` to the identity at which results
            count as near-duplicates (the wrapper default 0.6 groups whole families). One MMseqs2 call
            per batch, so prefer a large ``proposal_batch_size``. None (default) disables it.

        verbose (bool): Print progress information. Default: ``False``.
        tracking_interval (int): Number of steps between progress snapshots.
        track_proposals (bool): Whether to record proposal sequences alongside accepted results.
        checkpoint_interval (int | None): With ``Program.run(checkpoint_dir=...)``, also checkpoint
            every N proposal batches, so a resume continues the stage from there. None: completed stages only.

        plateau_patience (int | None): Non-improving iterations before stopping (the first sets the baseline); None disables it.
            Here an iteration is one proposal batch (``proposal_batch_size`` proposals).

        plateau_min_delta (float): Minimum decrease of the best energy that counts as improvement.

    Note:
        If filter constraints reject many proposals (returning inf/nan energies),
        the optimizer may return fewer than ``num_results`` valid results.

    """

    # Required parameters
    num_samples: int = ConfigField(
        ge=1,
        title="Number of Samples",
        description="Generated proposal count; in existing-results mode, candidate cap.",
    )
    num_results: int | None = ConfigField(
        default=None,
        ge=1,
        title="Design Candidates",
        description="Number of top-scoring candidate designs to retain (lowest energy first). Overrides program count.",
    )
    proposal_source: Literal["generated", "existing_results"] | None = ConfigField(
        default=None,
        title="Proposal Source",
        description="Derived from the generator list when unset: generated if generators are present.",
    )

    # Advanced parameters
    proposal_batch_size: int | None = ConfigField(
        default=None,
        ge=1,
        title="Proposal Batch Size",
        description="Proposals scored per internal batch. Inferred from component batch sizes if omitted.",
    )
    energy_threshold: float | None = ConfigField(
        default=None,
        ge=0.0,
        title="Energy Threshold",
        description="Optional early-stop (lower energy = better); stops once every retained candidate is below this.",
    )

    survivor_selection: Literal["energy", "nsga2"] = ConfigField(
        default="energy",
        title="Survivor Selection",
        description="Retain candidates by scalar energy or NSGA-II Pareto rank over scoring constraints.",
    )
    unique_results: bool = ConfigField(
        default=False,
        title="Unique Results",
        description="Keep one copy of each candidate (all segments compared) in the results; may return fewer.",
    )
    diversity_clustering: Mmseqs2ClusteringConfig | None = ConfigField(
        default=None,
        title="Diversity Clustering",
        description="MMseqs2 clustering; results keep the best of each cluster first. None disables it.",
    )

    @model_validator(mode="after")
    def validate_params(self) -> "RejectionSamplingOptimizerConfig":
        """Validate parameter relationships."""
        if self.survivor_selection == "nsga2" and self.energy_threshold is not None:
            raise ValueError("energy_threshold is not supported with survivor_selection='nsga2'.")
        if self.num_results is not None and self.num_results > self.num_samples:
            raise ValueError(
                f"num_results ({self.num_results}) cannot exceed num_samples ({self.num_samples}). Cannot keep more sequences than scored."
            )
        return self


@optimizer(
    key="rejection-sampling",
    label="Rejection Sampling Optimizer",
    config=RejectionSamplingOptimizerConfig,
    description="Draws many independent candidates from the generators, scores each against the constraints, and keeps the lowest-energy designs. Stateless and fully parallel, with no iterative refinement between samples.",
    tools_called=["mmseqs2-clustering"],
)
@final
class RejectionSamplingOptimizer(Optimizer):
    """Rejection Sampling optimizer for sequence optimization through extensive sampling.

    Generates many proposal sequences and keeps only the best ``num_results`` by
    lowest energy score. Unlike iterative optimizers (MCMC, beam search), each
    proposal batch starts fresh from the captured result state (the prior-stage
    results, or the original sequences on the first stage). There is no state
    carried between rounds.

    Each proposal batch:
    1. Resets proposals to the captured result state
    2. Applies all generators sequentially
    3. Evaluates proposals with constraints
    4. Updates the sorted results list if any proposals are better than the current worst
    5. Reports each proposal as its own history iteration

    If ``energy_threshold`` is set, the optimizer stops early once all best
    proposals have energy below the threshold.

    Attributes:
        num_samples: Maximum samples to generate.
        num_results: Number of top sequences to keep.
        proposal_batch_size: Proposals generated and evaluated per internal batch.
        energy_threshold: Early stopping threshold.

    Note:
        If filter constraints reject many proposals, the optimizer may return
        fewer than ``num_results`` valid results.

    Example:
        >>> config = RejectionSamplingOptimizerConfig(num_samples=100, num_results=10)
        >>> optimizer = RejectionSamplingOptimizer(
        ...     constructs=constructs, generators=[mutation_gen], constraints=[gc_constraint], config=config
        ... )
        >>> optimizer.run()
        >>> best_sequences = optimizer.constructs[0].segments[0].result_sequences

        With early stopping:

        >>> config = RejectionSamplingOptimizerConfig(
        ...     num_samples=1000,
        ...     num_results=10,
        ...     energy_threshold=0.5,  # Stop when all top-10 have energy < 0.5
        ... )
    """

    # Class attribute required by OptimizerRegistry
    config_class = RejectionSamplingOptimizerConfig
    _require_non_empty_generators = False
    _allow_unpopulated_constraint_inputs_without_generators = True
    config: RejectionSamplingOptimizerConfig
    _supports_early_stop = True
    _mid_stage_checkpoint_refusal = None  # An iteration is one proposal batch

    def __init__(
        self,
        constructs: list[Construct],
        generators: list[Generator],
        constraints: list[Constraint],
        config: RejectionSamplingOptimizerConfig,
        custom_logging: Callable[..., Any] | None = None,
        clear_tool_cache: int | bool | list[str] = 100 * 1024 * 1024,
    ) -> None:
        """Initialize the Rejection Sampling Optimizer.

        Args:
            constructs (list[Construct]): List of Construct objects to optimize.
            generators (list[Generator]): List of Generator objects for sequence modification.
            constraints (list[Constraint]): List of Constraint objects for evaluation.
            config (RejectionSamplingOptimizerConfig): Configuration object containing algorithm parameters.
            custom_logging (Callable[..., Any] | None): Optional callback called at tracked proposals (governed by ``tracking_interval``).
            clear_tool_cache (int | bool | list[str]): (int) Maximum size of cache in bytes, defaults to 100 MB.
                              (bool) Whether to clear the tool cache on each iteration.
                              (List[str]) Restrict clearing cache to a list of tool names.

        Raises:
            ValueError: If any validation checks fail or num_results cannot be determined.
        """
        self.config = config
        if config.proposal_source is None:
            config.proposal_source = "generated" if generators else "existing_results"
        if config.proposal_source == "generated":
            proposal_batch_size = self._resolve_proposal_batch_size(
                generators=generators,
                constraints=constraints,
                num_samples=config.num_samples,
                configured=config.proposal_batch_size,
            )
        else:
            proposal_batch_size = config.proposal_batch_size or config.num_samples
        self.config.proposal_batch_size = proposal_batch_size

        super().__init__(
            constructs=constructs,
            generators=generators,
            constraints=constraints,
            num_proposals=proposal_batch_size,
            num_results=config.num_results,
            clear_tool_cache=clear_tool_cache,
            custom_logging=custom_logging,
            verbose=config.verbose,
            tracking_interval=config.tracking_interval,
            track_proposals=config.track_proposals,
            seed=config.seed,
        )
        self.proposal_batch_size: int = proposal_batch_size
        self.energy_threshold: float | None = config.energy_threshold

        self.num_samples: int = config.num_samples

        # Override base class num_steps for progress tracking
        self.num_steps = self.num_samples
        self._last_saved_proposal_number: int | None = None
        # Sorted list of energies for result_sequences (ascending order,
        # parallel to result_sequences; index i matches segment.result_sequences[i])
        self._result_energies: list[float] = []
        # Per-scoring-constraint objectives parallel to _result_energies (nsga2 only)
        self._result_objectives: list[list[float]] = []

    @staticmethod
    def _read_batch_size(value: Any) -> int | None:
        """Read a positive ``batch_size`` from an object or config dict."""
        value = value.get("batch_size") if isinstance(value, dict) else getattr(value, "batch_size", None)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            return None
        return int(value)

    @classmethod
    def _resolve_proposal_batch_size(
        cls,
        *,
        generators: list[Generator],
        constraints: list[Constraint],
        num_samples: int,
        configured: int | None,
    ) -> int:
        """Resolve the internal proposal batch size."""
        if configured is not None:
            return min(configured, num_samples)

        discovered: list[int] = []
        for generator in generators:
            value = cls._read_batch_size(generator)
            if value is not None:
                discovered.append(value)

        for constraint in constraints:
            for config in (constraint.function_config, constraint.backward_config):
                value = cls._read_batch_size(config)
                if value is not None:
                    discovered.append(value)

        return min(max(discovered, default=1), num_samples)

    def _validate_optimizer(self) -> None:
        """Validate rejection-sampling mode-specific generator requirements."""
        super()._validate_optimizer()
        if self.config.proposal_source == "generated" and not self.generators:
            raise ValueError(
                "RejectionSamplingOptimizer requires at least one generator when proposal_source is 'generated'."
            )
        if self.config.proposal_source == "existing_results" and self.generators:
            raise ValueError(
                "RejectionSamplingOptimizer with proposal_source='existing_results' scores existing sequences and does not accept generators."
            )
        if self.config.survivor_selection == "nsga2" and all(c.threshold is not None for c in self.constraints):
            raise ValueError("RejectionSamplingOptimizer survivor_selection='nsga2' requires scoring constraints.")

    def _initialize_sequence_pools(self) -> None:
        """Initialize proposal pools, preserving all upstream candidates when requested."""
        if self.config.proposal_source != "existing_results":
            super()._initialize_sequence_pools()
            return

        assert self.num_results is not None  # noqa: S101 -- mypy type narrowing

        sources: list[list[Sequence]] = []
        for segment in self.segments:
            source = segment.result_sequences or [segment.original_sequence]
            sources.append(source)

        source_len = len(sources[0])
        for segment, source in zip(self.segments, sources, strict=True):
            if len(source) != source_len:
                raise RuntimeError(
                    f"RejectionSamplingOptimizer handoff mismatch: segment '{segment.label or 'unlabeled'}' has "
                    f"{len(source)} candidate(s), expected {source_len}."
                )

        candidate_count = min(source_len, self.config.num_samples)

        if candidate_count < 1:
            raise RuntimeError("RejectionSamplingOptimizer has no existing result candidates to score.")

        optimizer_name = self.__class__.__name__
        if source_len > candidate_count:
            logger.info(
                f"Handoff to {optimizer_name}: scoring the first {candidate_count}/{source_len} upstream candidates "
                f"before retaining the top {self.num_results}."
            )
        elif source_len > self.num_results:
            logger.info(
                f"Handoff to {optimizer_name}: scoring all {source_len} upstream candidates before retaining "
                f"the top {self.num_results}."
            )
        elif source_len < self.num_results:
            logger.warning(
                f"Handoff to {optimizer_name}: only {source_len}/{self.num_results} upstream candidates are "
                "available; scoring will return fewer results."
            )
        else:
            logger.info(f"Handoff to {optimizer_name}: scoring {source_len} upstream candidate(s).")

        for segment, source in zip(self.segments, sources, strict=True):
            selected = source[:candidate_count]
            segment.proposal_sequences = [copy.deepcopy(seq) for seq in selected]
            segment.result_sequences = [copy.deepcopy(seq) for seq in selected]

        self.num_samples = candidate_count
        self.num_steps = candidate_count
        self.num_proposals = candidate_count
        self.proposal_batch_size = candidate_count  # Not written to config: the user's config stays as given
        self.energy_scores = [float("inf")] * candidate_count

    def _insert_into_results(self, pos: int, proposal_idx: int, energy: float) -> None:
        """Insert a proposal into the sorted results at the given position."""
        self._result_energies.insert(pos, energy)
        for segment in self.segments:
            segment.result_sequences.insert(pos, copy.deepcopy(segment.proposal_sequences[proposal_idx]))

    def _repeats_a_result(self, proposal_idx: int) -> bool:
        """Whether the proposal has the same sequence in every segment as a retained result."""
        [key] = self._candidate_keys([[segment.proposal_sequences[proposal_idx]] for segment in self.segments])
        return key in set(self._candidate_keys([segment.result_sequences for segment in self.segments]))

    def _remove_worst_result(self) -> None:
        """Remove the worst (last) entry from the sorted results."""
        self._result_energies.pop()
        for segment in self.segments:
            segment.result_sequences.pop()

    def _update_results_by_batch(self, batch_size: int) -> None:
        """Retain the top ``num_results`` of current results plus accepted proposals.

        Used by NSGA-II selection and by ``diversity_clustering``; energy selection without
        clustering keeps its results by sorted insertion instead. With clustering, candidates are
        ranked by NSGA-II rank or energy and the best of each cluster is kept first.
        """
        assert self.num_results is not None  # noqa: S101 -- mypy type narrowing
        accepted = [i for i in range(batch_size) if self._proposal_outcomes[i] == "accepted"]
        if self.config.unique_results:
            # Results are already distinct, so drop accepted proposals that repeat a result or each other.
            candidates = [
                [*segment.result_sequences, *(segment.proposal_sequences[i] for i in accepted)]
                for segment in self.segments
            ]
            kept = set(self._first_distinct(candidates, list(range(len(candidates[0])))))
            for pool_idx, proposal_idx in enumerate(accepted, start=len(self._result_energies)):
                if pool_idx not in kept:
                    self._proposal_outcomes[proposal_idx] = DID_NOT_ENTER_TOP_K
            accepted = [i for i in accepted if self._proposal_outcomes[i] == "accepted"]
        pools = [
            [*segment.result_sequences, *(copy.deepcopy(segment.proposal_sequences[i]) for i in accepted)]
            for segment in self.segments
        ]
        energies = [*self._result_energies, *(self.energy_scores[i] for i in accepted)]
        nsga2 = self.config.survivor_selection == "nsga2"
        objectives: list[list[float]] = []
        if nsga2:
            accepted_population = [[segment.proposal_sequences[i] for i in accepted] for segment in self.segments]
            objectives = [
                *self._result_objectives,
                *extract_objective_vectors(
                    accepted_population, list(self.segments), self.constraints, "RejectionSamplingOptimizer"
                ),
            ]
        if self.config.diversity_clustering is not None:
            order = (
                nsga2_ranked_indices(objectives, energies)
                if nsga2
                else sorted(range(len(energies)), key=energies.__getitem__)
            )
            ranked = self._best_per_cluster(pools, order, energies, self.num_results, self.config.diversity_clustering)
        else:
            assert nsga2  # noqa: S101 -- energy selection without clustering never calls this
            survivors = set(nsga2_select_survivors(objectives, self.num_results))
            ranked = [idx for idx in nsga2_ranked_indices(objectives, energies) if idx in survivors]
        kept = set(ranked)
        for pool_idx, proposal_idx in enumerate(accepted, start=len(self._result_energies)):
            if pool_idx not in kept:
                self._proposal_outcomes[proposal_idx] = DID_NOT_ENTER_TOP_K
        self._result_energies = [energies[i] for i in ranked]
        self._result_objectives = [objectives[i] for i in ranked] if nsga2 else []
        for segment, pool in zip(self.segments, pools, strict=True):
            segment.result_sequences = [pool[i] for i in ranked]

    def _run_proposal_batch(self, batch_num: int, first_proposal_number: int, batch_size: int) -> int:
        """Execute a single proposal batch and return the last processed proposal number.

        1. Reset proposal sequences to the captured result state (fresh each batch).
        2. Run all generators sequentially on the proposals.
        3. Score proposals with constraints (sets ``_proposal_outcomes``).
        4. Update the sorted results list and classify outcomes.
        5. Save one progress snapshot per tracked proposal.

        Args:
            batch_num (int): The 1-indexed internal batch number.
            first_proposal_number (int): The 1-indexed proposal number for batch index 0.
            batch_size (int): Number of proposals to generate in this batch.
        """
        assert self._initial_state is not None  # noqa: S101 -- mypy type narrowing
        assert self.num_results is not None  # noqa: S101 -- mypy type narrowing
        # 1. Reset proposal sequences to their initial state
        for seg_idx, segment in enumerate(self.segments):
            source = self._initial_state["segments"][seg_idx]["result"]
            segment.proposal_sequences = [
                Sequence.from_dict(source[(first_proposal_number - 1 + i) % len(source)]) for i in range(batch_size)
            ]

        # 2. Run all generators sequentially
        for generator in self.generators:
            generator.sample()

        # 3. Score proposals with constraints
        self.score_energy()

        # 4. Update the sorted results list and classify outcomes
        use_energy = self.config.survivor_selection == "energy" and self.config.diversity_clustering is None
        if not use_energy:
            self._update_results_by_batch(batch_size)
        last_proposal_number = first_proposal_number - 1
        for proposal_idx in range(batch_size):
            proposal_number = first_proposal_number + proposal_idx
            if use_energy and self._proposal_outcomes[proposal_idx] == "accepted":
                energy = self.energy_scores[proposal_idx]
                if self.config.unique_results and self._repeats_a_result(proposal_idx):
                    self._proposal_outcomes[proposal_idx] = DID_NOT_ENTER_TOP_K
                elif len(self._result_energies) < self.num_results:
                    pos = bisect.bisect_left(self._result_energies, energy)
                    self._insert_into_results(pos, proposal_idx, energy)
                elif energy < self._result_energies[-1]:
                    self._remove_worst_result()
                    pos = bisect.bisect_left(self._result_energies, energy)
                    self._insert_into_results(pos, proposal_idx, energy)
                else:
                    self._proposal_outcomes[proposal_idx] = DID_NOT_ENTER_TOP_K

            if self._should_save_proposal(proposal_number):
                self._save_proposal_snapshot(proposal_number, batch_num, proposal_idx)
            last_proposal_number = proposal_number

        return last_proposal_number

    def _capture_initial_state(self) -> None:
        """Capture state and clear optimizer-specific state for fresh run."""
        super()._capture_initial_state()
        self._result_energies = []
        self.energy_scores = []
        self._result_objectives = []
        self._last_saved_proposal_number = None
        # Builds result_sequences dynamically via sorted insertion
        for segment in self.segments:
            segment.result_sequences = []

    def _extra_mid_stage_state(self) -> dict[str, Any]:
        """The sorted result energies (and NSGA-II objectives) parallel to ``result_sequences``."""
        return {
            "result_energies": encode_floats(self._result_energies),
            "result_objectives": [encode_floats(v) for v in self._result_objectives],
            "last_saved_proposal_number": self._last_saved_proposal_number,
        }

    def _restore_extra_mid_stage_state(self, state: dict[str, Any]) -> None:
        """Restore the result bookkeeping saved by ``_extra_mid_stage_state``."""
        self._result_energies = decode_floats(state["result_energies"])
        self._result_objectives = [decode_floats(v) for v in state["result_objectives"]]
        self._last_saved_proposal_number = state["last_saved_proposal_number"]

    def _restore_initial_state(self) -> None:
        """Restore to captured state and reset optimizer-specific state."""
        super()._restore_initial_state()
        self._result_energies = []
        self.energy_scores = []
        self._result_objectives = []
        self._last_saved_proposal_number = None
        # Builds result_sequences dynamically via sorted insertion
        for segment in self.segments:
            segment.result_sequences = []

    def run(self) -> None:
        """Execute Rejection Sampling optimization through multiple sampling rounds.

        The mode is determined by whether ``energy_threshold`` is set:
        - **Standard mode** (no threshold): Generate ``num_samples`` proposals.
        - **Threshold mode** (threshold set): Stop early when threshold is met,
          or when ``num_samples`` is reached.

        Each proposal batch:
        - Resets all proposal_sequences to the captured result state (prior-stage results,
          or the original sequences on the first stage)
        - Runs each generator sequentially across segments (generators batch across proposals)
        - Evaluates all proposals with constraints
        - Updates the best results in result_sequences (in-place)
        """
        self._prepare_run()
        assert self.num_results is not None  # noqa: S101 -- mypy type narrowing
        assert self._initial_state is not None  # noqa: S101 -- mypy type narrowing

        if self.config.proposal_source == "existing_results":
            candidate_count = len(self.segments[0].proposal_sequences) if self.segments else 0
            if candidate_count == 0:
                raise RuntimeError("RejectionSamplingOptimizer has no existing result candidates to score.")
            n_filter = sum(1 for c in self.constraints if c.threshold is not None)
            n_score = len(self.constraints) - n_filter
            logger.info(
                f"RejectionSamplingOptimizer: scoring {candidate_count} existing candidate(s), "
                f"retaining up to {self.num_results}, {len(self.constraints)} constraints "
                f"({n_filter} filter, {n_score} scoring)"
            )
            self._run_proposal_batch(batch_num=1, first_proposal_number=1, batch_size=candidate_count)
            self.energy_scores = list(self._result_energies)
            if len(self._result_energies) < self.num_results:
                logger.warning(
                    f"Rejection Sampling optimizer completed with only {len(self._result_energies)}/{self.num_results} valid proposals."
                )
            return

        # Deferred validation: num_results vs num_samples (num_results may have been set via Program)
        if self.num_results > self.num_samples:
            raise ValueError(
                f"num_results ({self.num_results}) cannot exceed num_samples ({self.num_samples}). "
                "Cannot keep more sequences than generated."
            )

        n_filter = sum(1 for c in self.constraints if c.threshold is not None)
        n_score = len(self.constraints) - n_filter
        mode_str = f"threshold={self.energy_threshold:.4f}" if self.energy_threshold is not None else "standard mode"
        logger.info(
            f"RejectionSamplingOptimizer: up to {self.num_samples} samples, "
            f"batch={self.proposal_batch_size}, {mode_str}, "
            f"{len(self.constraints)} constraints ({n_filter} filter, {n_score} scoring)"
        )

        # Starts empty (builds results dynamically); no initial snapshot

        proposals_generated = 0
        threshold_met = False
        threshold_mode = self.energy_threshold is not None

        batch_num = 1
        last_batch_num = 0
        if self._resume_state is not None:
            # Every batch before the last is full, so the completed batches fix the proposal count.
            last_batch_num = self._restore_mid_stage_state()
            batch_num = last_batch_num + 1
            proposals_generated = last_batch_num * self.proposal_batch_size
        while proposals_generated < self.num_samples:
            batch_size = min(self.proposal_batch_size, self.num_samples - proposals_generated)
            last_batch_num = batch_num
            last_proposal_number = self._run_proposal_batch(
                batch_num,
                proposals_generated + 1,
                batch_size,
            )
            proposals_generated = last_proposal_number

            # Threshold mode: stop early when all results are below threshold
            if (
                threshold_mode
                and len(self._result_energies) == self.num_results
                and self.energy_threshold is not None
                and self._result_energies[-1] < self.energy_threshold
            ):
                threshold_met = True
                logger.info(
                    f"Threshold met! Worst in top-{self.num_results}: "
                    f"{self._result_energies[-1]:.6f} < {self.energy_threshold:.6f}"
                )
                if self._last_saved_proposal_number != proposals_generated:
                    self._save_proposal_snapshot(proposals_generated, batch_num, batch_size - 1)
                break
            if proposals_generated < self.num_samples and self._should_stop():  # The last batch is a full finish
                break
            self._maybe_checkpoint(batch_num, last=proposals_generated >= self.num_samples)

            batch_num += 1

        if not threshold_met and self._last_saved_proposal_number != proposals_generated:
            self._save_proposal_snapshot(proposals_generated, last_batch_num, batch_size - 1)
        if self._stop_reason is not None:
            # Proposal snapshots bypass _save_progress_snapshot, so record the early stop on the last one.
            self.history[-1]["optimizer"]["stop_reason"] = self._stop_reason

        if not threshold_met and len(self._result_energies) < self.num_results:
            logger.warning(
                f"Rejection Sampling optimizer completed with only {len(self._result_energies)}/{self.num_results} valid proposals. Filter constraints may be too restrictive or num_samples may not be high enough."
            )

        # Handoff: set energy_scores to the sorted result energies.
        # May be fewer than k if filter constraints rejected too many proposals.
        self.energy_scores = list(self._result_energies)

        # Log statistics
        self._log_optimization_summary(threshold_mode, threshold_met, proposals_generated)

    def _should_save_proposal(self, proposal_number: int) -> bool:
        """Return whether the proposal should be stored as a history timepoint."""
        return proposal_number % self.tracking_interval == 0 or proposal_number == self.num_samples

    def _save_proposal_snapshot(self, proposal_number: int, batch_num: int, batch_proposal_idx: int) -> None:
        """Save a progress snapshot for one proposal sample.

        Proposal rows serialize one sampled candidate, not the sorted result state
        expected by the base progress snapshot helper.
        """
        proposals = build_proposal_results(self.constructs, self._proposal_outcomes, self._proposal_energy_scores)
        proposal = {**proposals[batch_proposal_idx], "proposal_idx": proposal_number - 1}
        score, score_source = _proposal_snapshot_score(proposal)
        filter_status, failed_filter = _proposal_filter_metadata(proposal)
        metadata: dict[str, Any] = {
            "type": "rejection-sampling",
            "proposal_source": self.config.proposal_source,
            "iteration_kind": "proposal",
            "proposal_number": proposal_number,
            "proposal_idx": proposal_number - 1,
            "batch_number": batch_num,
            "batch_proposal_idx": batch_proposal_idx,
            "num_samples": self.num_samples,
            "proposal_batch_size": self.proposal_batch_size,
            "num_results": self.num_results,
            "result_count": len(self._result_energies),
            "energy_threshold": self.energy_threshold,
            "proposal_count": 1,
            "filter_status": filter_status,
            "failed_filter": failed_filter,
            "score_source": score_source,
        }
        result = {
            "results": [
                {
                    "result_idx": 0,
                    "energy_score": score,
                    "constructs": proposal.get("constructs", []),
                }
            ],
            "best_result_idx": 0,
            "time_step": proposal_number,
            "optimizer": metadata,
        }
        if self.track_proposals:
            result["proposal_results"] = [proposal]
        self.history.append(result)
        self._last_saved_proposal_number = proposal_number
        self._log_proposal_progress(proposal_number)

    def _log_proposal_progress(self, proposal_number: int) -> None:
        """Log proposal progress as a multi-line INFO block."""
        progress_pct = (proposal_number / self.num_samples) * 100
        logger.info(f"Proposal {proposal_number}/{self.num_samples} ({progress_pct:.0f}%)")
        filter_summary = self._format_filter_summary()
        if filter_summary is not None:
            logger.info(f"  filters: {filter_summary}")
        for line in self._format_scoring_lines():
            logger.info(f"  {line}")
        if self._result_energies:
            best = self._result_energies[0]
            worst = self._result_energies[-1]
            logger.info(f"  energy:  best={best:.4f} worst={worst:.4f}")
        else:
            logger.info("  energy:  n/a (no accepted proposals)")
        logger.info(f"  results {len(self._result_energies)}/{self.num_results}")

        if self.custom_logging:
            self.custom_logging(proposal_number, self.segments)

    def _log_optimization_summary(self, threshold_mode: bool, threshold_met: bool, proposals_generated: int) -> None:
        """Log optimization statistics and results at DEBUG."""
        mode_str = "threshold" if threshold_mode else "standard"
        logger.debug(f"Optimization complete ({mode_str} mode):")
        logger.debug(f"  Total samples generated: {proposals_generated}")
        logger.debug(f"  Proposal batch size: {self.proposal_batch_size}")
        logger.debug(f"  Results kept: {self.num_results}")

        if threshold_mode:
            logger.debug("Threshold mode:")
            logger.debug(f"  Target threshold: {self.energy_threshold:.6f}")
            logger.debug(f"  Num samples (max): {self.num_samples}")
            if threshold_met:
                logger.debug("  Status: Threshold met (early stop)")
            else:
                logger.debug("  Status: Num samples reached without meeting threshold")

        if self.energy_scores:
            best_energy = self.energy_scores[0]
            worst_in_results = self.energy_scores[-1]

            logger.debug(f"Top-{self.num_results} statistics:")
            logger.debug(f"  Best energy:  {best_energy:.6f}")
            if len(self.energy_scores) > 1:
                logger.debug(f"  Worst in results: {worst_in_results:.6f}")

            if self.num_results is not None and self.num_results <= 20:
                logger.debug(f"Top-{self.num_results} constructs:")
                for i, energy in enumerate(self.energy_scores):
                    logger.debug(f"  Rank {i + 1}: Energy={energy:.6f}")
            logger.debug(
                f"Rejection Sampling optimization complete. Returned {len(self.energy_scores)} best constructs."
            )
