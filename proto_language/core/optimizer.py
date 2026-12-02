"""Abstract base class for the search strategy that drives the optimization loop.

An ``Optimizer`` is the orchestrator of a single optimization stage: it owns the
``constructs`` under design and coordinates ``generators`` and ``constraints`` across
the propose-score-refine cycle. Each iteration it asks its generators for proposal
``Sequence`` objects on the target ``Segment`` pool, calls ``score_energy`` to evaluate
every ``Constraint`` (filters first, then weighted scorers) into one energy score per
proposal, then selects survivors that become each segment's ``result_sequences`` and seed
the next iteration. ``Optimizer`` is abstract — ``__init__`` and ``run`` are abstract — so
concrete strategies (MCMC, beam search, gradient, rejection sampling, cycling) subclass it
and register via the ``@optimizer`` decorator; this base supplies the shared scoring,
seed-derivation (``derive_seeds`` fans a parent seed out to per-generator/per-constraint
streams for reproducible runs), and export machinery. ``Program`` runs a list of optimizers
as ordered stages, reusing the same construct objects by identity.

Examples:
    Wire a concrete optimizer (the ABC is never instantiated directly) and run it:

    >>> from proto_language.core import Constraint, Construct, Program, Segment
    >>> from proto_language.generator import RandomNucleotideGenerator, RandomNucleotideGeneratorConfig
    >>> from proto_language.optimizer import MCMCOptimizer, MCMCOptimizerConfig
    >>> from proto_language.constraint import gc_content_constraint
    >>> seg = Segment(length=20, sequence_type="dna")
    >>> gen = RandomNucleotideGenerator(RandomNucleotideGeneratorConfig())
    >>> gen.assign(seg)
    >>> gc = Constraint(inputs=[seg], function=gc_content_constraint, function_config={"min_gc": 80, "max_gc": 90})
    >>> optimizer = MCMCOptimizer(
    ...     constructs=[Construct([seg])],
    ...     generators=[gen],
    ...     constraints=[gc],
    ...     config=MCMCOptimizerConfig(num_results=1, proposals_per_result=20, num_steps=10),
    ... )
    >>> program = Program(optimizers=[optimizer], num_results=1)
    >>> program.run()
    >>> len(optimizer.segments)  # 1
"""

import copy
import logging
import math
import random
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from numpy.random import SeedSequence
from proto_tools import Mmseqs2ClusteringConfig, Mmseqs2ClusteringInput, run_mmseqs2_clustering
from proto_tools.utils.tool_cache import ToolCache, _program_tool_cache

from proto_language.core.constraint import Constraint
from proto_language.core.construct import Construct
from proto_language.core.generator import Generator
from proto_language.core.segment import Segment
from proto_language.core.sequence import Sequence
from proto_language.utils.base import BaseOptimizerConfig, PlateauStopConfig
from proto_language.utils.io import (
    build_proposal_results,
    build_results,
    flatten_table,
    to_fasta,
    write_results_folder,
)
from proto_language.utils.scheduling import SCHEDULES, Schedule, WeightScheduleConfig
from proto_language.utils.serialization import (
    decode_floats,
    encode_floats,
    random_state_from_json,
    random_state_to_json,
)

logger = logging.getLogger(__name__)


def derive_seeds(parent_seed: int, count: int) -> list[int]:
    """Derive deterministic child seeds from a parent seed."""
    return [int(child.generate_state(1)[0]) for child in SeedSequence(parent_seed).spawn(count)]


class Optimizer(ABC):
    """Base class for optimization algorithms.

    Coordinates multiple generators and constraints to search for optimal
    biological sequences through iterative optimization. Unlike generators
    which modify sequences directly, optimizers orchestrate the search process
    by coordinating generators, evaluating constraints, and making decisions
    about which sequences to keep.

    Pool Initialization:
        ``_initialize_sequence_pools()`` runs via ``_resolve_num_results()``,
        called during ``__init__()`` only when ``num_results`` is set on the
        config; otherwise resolution (and pool initialization) is deferred until
        ``Program.__init__()`` flows the program-level ``num_results`` to the
        optimizer. It is also called by ``Program.run_stage()`` before each
        subsequent optimizer. It reads from ``result_sequences`` (from previous
        optimizer) or ``original_sequence`` and initializes both pools by cycling
        through source to preserve diversity.

    Filter Constraints:
        Constraints with a threshold parameter act as binary filters that accept or reject
        proposals before scoring. Rejected proposals receive infinite penalty scores
        and skip all subsequent constraint evaluations, improving performance when
        constraints are computationally expensive.

        Filter evaluation order:
        1. All filter constraints (those with threshold set) are evaluated first
        2. Proposals must pass ALL filters (AND logic)
        3. Only accepted proposals are evaluated by scoring constraints
        4. Rejected proposals receive filter_penalty score (default: inf)

    Examples:
        Use a concrete subclass (never instantiate ``Optimizer`` directly):
        >>> from proto_language.constraint import gc_content_constraint
        >>> from proto_language.core import Constraint, Construct, Program, Segment
        >>> from proto_language.generator import RandomNucleotideGenerator, RandomNucleotideGeneratorConfig
        >>> from proto_language.optimizer import MCMCOptimizer, MCMCOptimizerConfig
        >>> seg = Segment(length=20, sequence_type="dna")
        >>> gen = RandomNucleotideGenerator(RandomNucleotideGeneratorConfig())
        >>> gen.assign(seg)
        >>> gc = Constraint(inputs=[seg], function=gc_content_constraint, function_config={"min_gc": 80, "max_gc": 90})
        >>> optimizer = MCMCOptimizer(
        ...     constructs=[Construct([seg])],
        ...     generators=[gen],
        ...     constraints=[gc],
        ...     config=MCMCOptimizerConfig(num_results=1, proposals_per_result=20, num_steps=10),
        ... )
        >>> len(optimizer.segments)  # 1
    """

    _require_non_empty_generators: bool = True
    _require_non_empty_constraints: bool = True
    _allow_unpopulated_constraint_inputs_without_generators: bool = False
    _supports_early_stop: bool = False  # Opt-in once run() checks _should_stop(); else deadline is between stages
    # Why config.checkpoint_interval is refused; None once run() calls _maybe_checkpoint and resumes from
    # _restore_mid_stage_state (see notes/filesystem.md, Checkpoints).
    _mid_stage_checkpoint_refusal: str | None = "it does not implement mid-stage checkpoint state"
    config: BaseOptimizerConfig

    @abstractmethod
    def __init__(
        self,
        constructs: list[Construct],
        generators: list[Generator],
        constraints: list[Constraint],
        num_results: int | None,
        tracking_interval: int,
        track_proposals: bool,
        verbose: bool,
        proposals_per_result: int = 1,
        num_proposals: int | None = None,
        clear_tool_cache: int | bool | list[str] = 100 * 1024 * 1024,
        custom_logging: Callable[..., Any] | None = None,
        seed: int | None = None,
    ) -> None:
        """Initialize the Optimizer with dual-pool semantics.

        Args:
            constructs (list[Construct]): List of Construct objects to optimize.
            generators (list[Generator]): List of Generator objects for sequence modification.
            constraints (list[Constraint]): List of Constraint objects for evaluation.
            num_results (int | None): Number of sequences to select and maintain as results.
                May be None to defer resolution to Program(num_results=N).
            tracking_interval (int): Save history snapshot and log progress every N steps.
                Step 0 (initial) and the final step are always saved.
            track_proposals (bool): Include per-proposal results in history snapshots.
            verbose (bool): Whether to print detailed progress information.
            proposals_per_result (int): Number of proposals per result sequence.
                Used to compute num_proposals when deferred.
            num_proposals (int | None): Number of proposals to generate per iteration.
                Computed as ``num_results * proposals_per_result`` when None.
            clear_tool_cache (int | bool | list[str]): Maximum size of cache in bytes, defaults to 100 MB.
                If bool, whether to clear the tool cache on each iteration.
                If list[str], restrict clearing to specific tool names.
            custom_logging (Callable[..., Any] | None): Optional callback with signature ``(step: int, segments: tuple) -> None``.
                Called at tracked steps only (governed by ``tracking_interval``).
            seed (int | None): Random seed for reproducible optimization. When set,
                the optimizer's internal RNG, generator seeds, and constraint
                config seeds are derived deterministically. A program-level seed
                overrides this by writing ``config.seed``.
        """
        self.constructs = constructs
        self.generators = generators
        self.constraints = constraints
        self.num_results = num_results
        self.tracking_interval = tracking_interval
        self.track_proposals = track_proposals
        self.verbose = verbose
        self._proposals_per_result = proposals_per_result
        self.num_proposals = num_proposals
        self.clear_tool_cache = clear_tool_cache
        self.custom_logging = custom_logging
        self.energy_scores: list[float] = []
        self.history: list[dict[str, Any]] = []
        self._initial_state: dict[str, Any] | None = None  # Captured on first run() for restart
        self._labels_deduplicated: bool = False
        self._stop_deadline: float | None = None  # time.time() seconds, armed by Program
        self._stop_reason: Literal["deadline", "plateau"] | None = None  # Set by _should_stop
        self._plateau_best = math.inf  # Best (lowest) min energy this stage
        self._plateau_wait = 0  # Completed iterations since the last improvement
        self._checkpoint_hook: Callable[[int], None] | None = None  # Armed by Program.run for mid-stage checkpoints
        self._resume_state: dict[str, Any] | None = None  # Mid-stage state run() continues from, set on resume

        # Per-proposal tracking (set by score_energy / optimizer-specific logic)
        self._proposal_outcomes: list[str] = []
        self._proposal_energy_scores: list[float] = []

        # Per-constraint snapshots from the most recent score_energy() call, used by progress logs
        self._last_filter_pass_counts: dict[str, tuple[int, int]] = {}
        self._last_constraint_scores: dict[str, list[float]] = {}

        # Default value for progress tracking (can be overridden by subclasses)
        self.num_steps: int = 1

        self.seed = seed
        self._rng = random.Random()  # noqa: S311 -- non-cryptographic

        # Create program-scoped tool cache
        self.tool_cache = ToolCache()
        _program_tool_cache.set(self.tool_cache)

        self._validate_optimizer()
        for generator in self.generators:
            generator._bind_constraints(self.constraints)
        # After validation, which deduplicates the constraint labels the schedules are keyed by.
        self._weight_schedules: dict[str, Schedule] = self._resolve_weight_schedules()

        if self.num_results is not None:
            self._resolve_num_results(self.num_results)
        self._check_checkpoint_interval()

        logger.debug(
            f"Optimizer initialized: {self.__class__.__name__}, proposals={num_proposals}, results={num_results}"
        )

    @property
    def segments(self) -> tuple[Segment, ...]:
        """All segments from all constructs being optimized."""
        return tuple(seg for construct in self.constructs for seg in construct.segments)

    @property
    def constraint_weights(self) -> list[float]:
        """Get all constraint weights."""
        return [constraint.weight for constraint in self.constraints]

    @property
    def seed(self) -> int | None:
        """Effective optimizer seed."""
        return self.config.seed

    @seed.setter
    def seed(self, value: int | None) -> None:
        """Set the effective optimizer seed."""
        if value is not None and value < 0:
            raise ValueError(f"seed must be non-negative, got {value}")
        self.config.seed = value

    @abstractmethod
    def run(self) -> None:
        """Subclasses should implement this method to run the optimization process.

        Implementations should modify generator outputs in-place.
        """
        raise NotImplementedError("Subclasses must implement the run method.")

    def score_energy(
        self,
        operation: Literal["add", "multiply"] = "add",
        filter_penalty: float = float("inf"),
    ) -> None:
        """Compute energy scores by combining all constraint evaluation scores on the proposal sequences.

        Filter constraints are evaluated first. Rejected proposals skip subsequent
        constraint evaluations for performance. Sets ``_proposal_outcomes`` with
        "accepted" for passing proposals or the rejecting constraint's label.

        Evaluation order:
            1. Filter constraints (with threshold) evaluated first
            2. Proposals must pass ALL filters (AND logic)
            3. Scoring constraints (without threshold) only evaluate proposals that passed all filters
            4. Rejected proposals receive filter_penalty without further evaluation

        Args:
            operation (Literal['add', 'multiply']): How to combine scores: 'add' (sum) or 'multiply' (product)
            filter_penalty (float): Score for rejected proposals (default: inf)

        Raises:
            ValueError: If optimizer is not properly initialized or operation is not 'add' or 'multiply'.
        """
        self._validate_optimizer()
        if operation not in ("add", "multiply"):
            raise ValueError(f"Optimizer aggregation operation must be 'add' or 'multiply', got {operation!r}")

        num_sequences = len(self.segments[0].proposal_sequences) if self.segments else 0
        passed = [True] * num_sequences

        # Separate constraints into filters and scoring constraints
        filters = [c for c in self.constraints if c.threshold is not None]
        scorers = [c for c in self.constraints if c.threshold is None]

        op = "Σ" if operation == "add" else "Π"
        logger.debug(
            f"Energy Scoring: {len(filters)} filters, {len(scorers)} scoring | "
            f"Formula: energy = {op}(weight_i x constraint_score_i)"
        )

        # Pass 1: Evaluate filter constraints first to skip expensive scoring on rejected proposals.
        self._proposal_outcomes = ["accepted"] * num_sequences
        self._last_filter_pass_counts = {}
        for idx, constraint in enumerate(filters):
            logger.debug(f"Filter {idx + 1}: {constraint.label}")
            n_evaluated = sum(passed)
            results = constraint.evaluate(mask=passed, verbose=self.verbose)
            n_passed = sum(1 for p, r in zip(passed, results, strict=True) if p and r)
            self._last_filter_pass_counts[constraint.label] = (n_passed, n_evaluated)
            for i, (p, r) in enumerate(zip(passed, results, strict=True)):
                if p and not r:
                    self._proposal_outcomes[i] = constraint.label
            passed = [p and bool(r) for p, r in zip(passed, results, strict=True)]

        # Pass 2: Score passing proposals (skip rejected proposals for performance)
        if operation == "add":
            # The compiler groups backend-compatible scoring constraints, e.g. many
            # AF2 binder terms over the same proposal become one weighted model call.
            from proto_language.optimizer.constraint_compiler import evaluate_scoring_constraints

            for idx, constraint in enumerate(scorers):
                logger.debug(f"Constraint {idx + 1}: {constraint.label}")
            all_scores = evaluate_scoring_constraints(scorers, mask=passed, verbose=self.verbose)
        else:
            all_scores = []
            for idx, constraint in enumerate(scorers):
                logger.debug(f"Constraint {idx + 1}: {constraint.label}")
                scores: list[float] = []
                for score in constraint.evaluate(mask=passed, verbose=self.verbose):
                    if isinstance(score, bool):
                        raise TypeError(f"Scoring constraint '{constraint.label}' returned boolean score {score!r}.")
                    scores.append(float(score))
                all_scores.append(scores)

        # Compiler may group scorers into fewer scoring units (e.g. AF2 binder terms),
        # so per-constraint mapping only works in the 1:1 case.
        self._last_constraint_scores = (
            {scorer.label: scores for scorer, scores in zip(scorers, all_scores, strict=True)}
            if len(all_scores) == len(scorers)
            else {}
        )

        # Warn if no scoring constraints exist (all are filters)
        if not all_scores:
            identity = "0.0" if operation == "add" else "1.0"
            logger.warning(
                f"All constraints are filters (have threshold set). "
                f"Passing proposals will receive energy score {identity} since there are no scoring constraints."
            )

        # Aggregate scores across all scoring constraints into a single energy score per proposal.
        # NaN propagates through sum/prod operations, resulting in NaN if any constraint is unevaluated.
        if operation == "add":
            self.energy_scores = [sum(s[i] for s in all_scores) for i in range(num_sequences)]
        else:
            self.energy_scores = [math.prod(s[i] for s in all_scores) for i in range(num_sequences)]

        # Check for inconsistent state
        if len(self.energy_scores) != num_sequences:
            raise RuntimeError(
                f"Inconsistent state: {len(self.energy_scores)} energy scores for {num_sequences} proposals"
            )

        # NaN signals "not evaluated" and propagates through arithmetic, making bugs visible
        for i, score in enumerate(self.energy_scores):
            if self._proposal_outcomes[i] == "accepted" and math.isnan(score):
                raise RuntimeError(f"Inconsistent state: proposal {i} passed all filters but has NaN score.")

        # Apply filter_penalty to rejected proposals
        self.energy_scores = [
            score if self._proposal_outcomes[i] == "accepted" else filter_penalty
            for i, score in enumerate(self.energy_scores)
        ]

        logger.debug("Final Energy Scores:")
        for i, score in enumerate(self.energy_scores):
            outcome = self._proposal_outcomes[i]
            if outcome == "accepted":
                logger.debug(f"  Proposal {i}: {score:.4f} [ACCEPTED]")
            else:
                logger.debug(f"  Proposal {i}: {score:.4f} [REJECTED by {outcome}]")

        # Snapshot proposal energies before optimizers truncate/swap energy_scores
        self._proposal_energy_scores = list(self.energy_scores)

        self._clear_tool_cache()

    def _resolve_weight_schedules(self) -> dict[str, Schedule]:
        """Build the per-label weight schedules from ``config.constraint_weight_schedules``.

        Returns:
            dict[str, Schedule]: Schedule per scheduled constraint label; empty when the config
                has no schedules (or no ``constraint_weight_schedules`` field).

        Raises:
            ValueError: If a label names no constraint of this optimizer, or names a filter
                constraint, which has no weight.
        """
        if not isinstance(self.config, WeightScheduleConfig):
            return {}
        by_label = {c.label: c for c in self.constraints}
        schedules: dict[str, Schedule] = {}
        for entry in self.config.constraint_weight_schedules or []:
            constraint = by_label.get(entry.constraint_label)
            if constraint is None:
                raise ValueError(
                    f"{self.__class__.__name__} constraint_weight_schedules label {entry.constraint_label!r} "
                    f"names no constraint; available: {sorted(by_label)}"
                )
            if constraint.threshold is not None:
                raise ValueError(
                    f"{self.__class__.__name__} constraint_weight_schedules label {entry.constraint_label!r} "
                    "names a filter constraint, which has no weight"
                )
            schedules[entry.constraint_label] = SCHEDULES[entry.schedule](entry.start_weight, entry.end_weight)
        return schedules

    def _effective_weight(self, constraint: Constraint, step: int) -> float:
        """Return the weight for *constraint* at *step*, using any configured schedule."""
        schedule = self._weight_schedules.get(constraint.label)
        return schedule(step, self.num_steps) if schedule else constraint.weight

    @contextmanager
    def _scheduled_weights(self, step: int) -> Iterator[None]:
        """Run with each scheduled constraint's weight at ``step``; restore the static weights after.

        Wrap a step's proposal generation and scoring in one block, so generators that read
        constraint weights, ``Constraint.evaluate``, the compiled scoring groups and the
        per-constraint metadata all use that step's weight. Keep snapshots and checkpoints outside
        it: the checkpoint fingerprint records the static weights.

        Args:
            step (int): Step whose scheduled weights apply.
        """
        scheduled = [c for c in self.constraints if c.label in self._weight_schedules]
        static = [c._weight for c in scheduled]
        for constraint in scheduled:
            constraint._weight = self._effective_weight(constraint, step)
        try:
            yield
        finally:
            for constraint, weight in zip(scheduled, static, strict=True):
                constraint._weight = weight

    def _reweight_energies(self, population: list[list[Sequence]], energies: list[float], step: int) -> list[float]:
        """Shift energies scored at earlier steps to the weights scheduled for ``step``.

        Candidates an optimizer keeps across steps were scored under an earlier step's weights.
        Each scheduled term is recomputed from the raw ``score`` and the ``weight`` recorded in the
        candidate's constraint metadata, without re-evaluating anything. That is exact because every
        scorer sums ``weight x score`` terms: ``Constraint.evaluate`` and the compiled scoring groups
        (AF2 binder/design losses are weighted sums of the per-term losses written to metadata).
        The metadata's ``weight`` and ``weighted_score`` are updated, so the next shift and the
        exported metadata start from the step's weight. Non-finite (filter-rejected or unscored)
        energies are left as they are.

        Args:
            population (list[list[Sequence]]): Candidates per segment, parallel to ``self.segments``.
            energies (list[float]): One energy per candidate.
            step (int): Step whose weights the energies should reflect.

        Returns:
            list[float]: The shifted energies; ``energies`` itself when nothing is scheduled.

        Raises:
            RuntimeError: If a finite-energy candidate has no metadata for a scheduled constraint.
        """
        if not self._weight_schedules:
            return energies
        scheduled = [c for c in self.constraints if c.label in self._weight_schedules]
        shifted = list(energies)
        for i, energy in enumerate(energies):
            if not math.isfinite(energy):
                continue
            for constraint in scheduled:
                records = [
                    record
                    for segment, pool in zip(self.segments, population, strict=True)
                    if any(segment is s for s in constraint.inputs)
                    and (record := pool[i]._constraints_metadata.get(constraint.label)) is not None
                ]
                if not records:
                    raise RuntimeError(
                        f"{self.__class__.__name__}: candidate {i} has energy {energy} but no metadata for "
                        f"scheduled constraint {constraint.label!r}, so its energy cannot follow the schedule."
                    )
                weight = self._effective_weight(constraint, step)
                shifted[i] += (weight - float(records[0]["weight"])) * float(records[0]["score"])
                for record in records:
                    record["weight"] = weight
                    record["weighted_score"] = float(record["score"]) * weight
        return shifted

    def _score_distinct_proposals(self, group_size: int | None = None) -> None:
        """Score each distinct proposal once, then copy its results to the duplicates.

        Proposals are keyed by their sequences across all segments. With ``group_size``,
        the pool is split into consecutive groups of that size (e.g. one per trajectory)
        and duplicates are only shared within a group; ``None`` treats the whole pool as
        one group. ``score_energy`` runs on the distinct proposals only and the full pool is
        restored afterwards. ``energy_scores``, ``_proposal_energy_scores`` and
        ``_proposal_outcomes`` are expanded back to the full pool's order, and each duplicate
        receives a deep copy of its representative's constraint metadata and shares its
        structure. Duplicates keep their own logits, which may differ from the
        representative's (e.g. CMA-ES samples). ``_last_constraint_scores`` and
        ``_last_filter_pass_counts`` are recounted over the full pool too, so the filter and
        scoring summaries describe every proposal.

        Args:
            group_size (int | None): Size of the consecutive groups within which duplicates
                are shared, or ``None`` for the whole pool.

        Examples:
            >>> optimizer._score_distinct_proposals(group_size=population_size)
            >>> len(optimizer.energy_scores) == len(segment.proposal_sequences)  # True
        """
        pools = [segment.proposal_sequences for segment in self.segments]
        keys = [(i // group_size if group_size else 0, *key) for i, key in enumerate(self._candidate_keys(pools))]
        first: dict[tuple[Any, ...], int] = {}
        unique: list[int] = []
        for i, key in enumerate(keys):
            if key not in first:
                first[key] = len(unique)
                unique.append(i)
        for segment, pool in zip(self.segments, pools, strict=True):
            segment.proposal_sequences = [pool[i] for i in unique]
        try:
            self.score_energy()
        finally:
            for segment, pool in zip(self.segments, pools, strict=True):
                segment.proposal_sequences = pool
        idx = [first[key] for key in keys]
        for pool in pools:
            for i, j in enumerate(idx):
                representative = pool[unique[j]]
                if pool[i] is not representative:
                    pool[i]._constraints_metadata = copy.deepcopy(representative._constraints_metadata)
                    pool[i].structure = representative.structure
        self.energy_scores = [self.energy_scores[j] for j in idx]
        self._proposal_energy_scores = list(self.energy_scores)
        self._proposal_outcomes = [self._proposal_outcomes[j] for j in idx]
        self._last_constraint_scores = {
            label: [scores[j] for j in idx] for label, scores in self._last_constraint_scores.items()
        }
        # Filters run in order and an outcome names the first filter that rejected it.
        remaining = len(idx)
        for label in self._last_filter_pass_counts:
            rejected = self._proposal_outcomes.count(label)
            self._last_filter_pass_counts[label] = (remaining - rejected, remaining)
            remaining -= rejected

    @staticmethod
    def _candidate_keys(pools: list[list[Sequence]]) -> list[tuple[str, ...]]:
        """Key each candidate by its sequence in every segment, the identity ``unique_results`` compares.

        Two candidates are duplicates only when every segment matches, as in
        ``_score_distinct_proposals`` and stage promotion's ``min_hamming`` (where fixed
        segments never tell candidates apart).

        Args:
            pools (list[list[Sequence]]): One candidate pool per segment, parallel to ``segments``.

        Returns:
            list[tuple[str, ...]]: One key per candidate.

        Examples:
            >>> Optimizer._candidate_keys([[Sequence("AC"), Sequence("AC")], [Sequence("G"), Sequence("T")]])
            >>> # [('AC', 'G'), ('AC', 'T')]
        """
        return list(zip(*([seq.sequence for seq in pool] for pool in pools), strict=True))

    @staticmethod
    def _varying_keys(pools: list[list[Sequence]]) -> list[tuple[str, ...]]:
        """Key each candidate by its sequence in every segment that varies across ``pools``.

        Fixed segments never tell candidates apart, so they are left out (stage promotion's
        ``min_hamming`` and ``diversity_clustering`` compare these keys). A key keeps one entry per
        segment, so ``("AB", "C")`` and ``("A", "BC")`` stay distinct.

        Args:
            pools (list[list[Sequence]]): One candidate pool per segment, parallel to ``segments``.

        Returns:
            list[tuple[str, ...]]: One key per candidate; all ``()`` when no segment varies.

        Examples:
            >>> Optimizer._varying_keys([[Sequence("AC"), Sequence("AC")], [Sequence("G"), Sequence("T")]])
            >>> # [('G',), ('T',)]
        """
        varying = [pool for pool in pools if len({seq.sequence for seq in pool}) > 1]
        return [tuple(pool[idx].sequence for pool in varying) for idx in range(len(pools[0]))]

    @classmethod
    def _first_distinct(cls, pools: list[list[Sequence]], order: list[int]) -> list[int]:
        """Walk ``order`` and keep each candidate whose key no earlier kept candidate shares.

        Args:
            pools (list[list[Sequence]]): One candidate pool per segment, parallel to ``segments``.
            order (list[int]): Candidate indices, best first.

        Returns:
            list[int]: The kept indices, in ``order``'s order.

        Examples:
            >>> Optimizer._first_distinct([[Sequence("A"), Sequence("A"), Sequence("C")]], [0, 1, 2])  # [0, 2]
        """
        keys = cls._candidate_keys(pools)
        seen: set[tuple[str, ...]] = set()
        kept: list[int] = []
        for idx in order:
            if keys[idx] not in seen:
                seen.add(keys[idx])
                kept.append(idx)
        return kept

    @staticmethod
    def _best_per_cluster(
        pools: list[list[Sequence]],
        order: list[int],
        energies: list[float],
        limit: int,
        clustering: Mmseqs2ClusteringConfig,
    ) -> list[int]:
        """Pick up to ``limit`` candidates from ``order``: the best of each MMseqs2 cluster, then the next best.

        This is the ``diversity_clustering`` selection of the rejection-sampling, genetic-algorithm
        and surrogate optimizers. Candidates are keyed by ``_varying_keys`` and each distinct key is
        clustered by ``mmseqs2-clustering`` as its segments' sequences joined. The first candidate
        of each cluster in ``order`` is kept; when there are fewer clusters than ``limit``, the
        remaining candidates fill the free slots in ``order``'s order, so near-duplicates return
        only when too few clusters exist. Candidates with a non-finite energy (filter failures) are
        not clustered: they fill only the slots the finite ones leave, so a lone failure never takes
        a valid candidate's place. Set ``clustering.min_seq_id`` to the identity at which results
        count as near-duplicates; the wrapper default 0.6 groups whole families.

        Args:
            pools (list[list[Sequence]]): One candidate pool per segment, parallel to ``segments``.
            order (list[int]): Candidate indices, best first.
            energies (list[float]): Energy of every candidate, indexed like ``pools``.
            limit (int): Maximum number of candidates kept.
            clustering (Mmseqs2ClusteringConfig): Settings for ``mmseqs2-clustering`` (``min_seq_id``,
                ``coverage``, ...).

        Returns:
            list[int]: The kept indices, in ``order``'s order.

        Raises:
            ValueError: If the varying segments mix sequence types or hold a ligand.

        Examples:
            >>> pools = [[Sequence(s, "protein") for s in ["MKTAYIAK", "MKTAYIAR", "WWPPGGHH"]]]
            >>> energies = [0.1, 0.2, 0.3]
            >>> Optimizer._best_per_cluster(
            ...     pools, [0, 1, 2], energies, 2, Mmseqs2ClusteringConfig(min_seq_id=0.8)
            ... )  # [0, 2]
        """
        varying = [pool for pool in pools if len({seq.sequence for seq in pool}) > 1]
        types = {pool[0].sequence_type for pool in varying}
        if len(types) > 1 or "ligand" in types:
            raise ValueError(
                f"diversity_clustering needs one dna, rna or protein sequence type over varying segments: {sorted(types)}"
            )
        keys = Optimizer._varying_keys(pools)
        feasible = [idx for idx in order if math.isfinite(energies[idx])]
        infeasible = [idx for idx in order if not math.isfinite(energies[idx])]
        distinct = list(dict.fromkeys(keys[idx] for idx in feasible))
        cluster_of = dict.fromkeys(distinct, "")
        if len(distinct) > 1:
            inputs = Mmseqs2ClusteringInput(input_sequences=["".join(key) for key in distinct])
            output = run_mmseqs2_clustering(inputs, clustering)
            cluster_of.update(zip(distinct, (result.cluster_id for result in output.results), strict=True))
        seen: set[str] = set()
        best: list[int] = []
        rest: list[int] = []
        for idx in feasible:
            cluster = cluster_of[keys[idx]]
            (rest if cluster in seen else best).append(idx)
            seen.add(cluster)
        logger.debug(f"diversity_clustering: {len(feasible)} finite candidates in {len(seen)} clusters")
        kept = set((best + rest + infeasible)[:limit])
        return [idx for idx in order if idx in kept]

    def _format_filter_summary(self) -> str | None:
        """Format filter pass/fail summary from the last score_energy call."""
        if not self._last_filter_pass_counts:
            return None
        # Filters run sequentially, so the last filter's survivors are those that
        # passed all of them; summing per-filter counts would double-count.
        counts = list(self._last_filter_pass_counts.values())
        total_passed = counts[-1][0]
        total_evaluated = self.num_proposals or 0
        rejections = [
            f"{label} x{evaluated - passed}"
            for label, (passed, evaluated) in self._last_filter_pass_counts.items()
            if evaluated > passed
        ]
        rej_str = f" (rejected: {', '.join(rejections)})" if rejections else ""
        return f"{total_passed}/{total_evaluated}{rej_str}"

    def _format_scoring_lines(self) -> list[str]:
        """Per-constraint mean weighted contribution to energy + % share, one line each."""
        if not self._last_constraint_scores:
            return []
        # _last_constraint_scores already holds weight * raw_score, so its mean is
        # the weighted contribution; re-applying the weight would double-count.
        contribs: list[tuple[str, float]] = []
        for label, scores in self._last_constraint_scores.items():
            finite = [s for s in scores if math.isfinite(s)]
            if finite:
                contribs.append((label, float(np.mean(finite))))
        if not contribs:
            return []
        total = sum(abs(c) for _, c in contribs)
        width = max(len(label) for label, _ in contribs)
        lines = ["scoring (mean weighted contribution):"]
        for label, contrib in sorted(contribs, key=lambda x: -abs(x[1])):
            pct = (abs(contrib) / total * 100) if total > 0 else 0.0
            lines.append(f"  {label:<{width}}  {contrib:>8.4f}  {pct:>4.1f}%")
        return lines

    def _format_energy_summary(self) -> str:
        """Format aggregate energy stats from the current energy_scores."""
        finite = [s for s in self.energy_scores if math.isfinite(s)]
        if not finite:
            return "n/a (no accepted proposals)"
        std = float(np.std(finite)) if len(finite) > 1 else 0.0
        return f"best={min(finite):.4f} mean={float(np.mean(finite)):.4f} worst={max(finite):.4f} std={std:.4f}"

    def _clear_tool_cache(self) -> None:
        """Clear tool cache based on configuration.

        Config Behavior:
        - int: Clear cache if size (in bytes) exceeds this threshold.
        - bool (True): Clear entire cache.
        - List[str]: Clear specific tools in list.
        """
        if not self.clear_tool_cache:
            return

        # Case 1: Byte threshold (int).
        if isinstance(self.clear_tool_cache, int) and not isinstance(self.clear_tool_cache, bool):
            threshold_bytes = self.clear_tool_cache

            if self.tool_cache.current_size > threshold_bytes:
                self.tool_cache.prune(threshold_bytes)

        # Case 2: Clear all (bool).
        elif isinstance(self.clear_tool_cache, bool):
            self.tool_cache.clear()

        # Case 3: Clear all for specific tools (List[str]).
        elif isinstance(self.clear_tool_cache, list):
            for tool in self.clear_tool_cache:
                self.tool_cache.clear(tool)

        else:
            raise ValueError(f"Invalid type of clear_tool_cache: {type(self.clear_tool_cache)}")

    def _validate_optimizer(self) -> None:
        """Validate optimizer configuration before execution.

        Checks:
            1. Non-empty lists: Constructs, generators, and constraints must be provided.
            2. Type validation: All objects must have correct types.
            3. Structure validation: Constructs have segments, generators/constraints are assigned.
            4. No duplicate instances: Each generator/constraint instance can only appear once.
            5. Unique constraint labels: Required for metadata namespacing.
            6. Valid constraint inputs: Constraints can only reference populated segments.
            7. Component compatibility: Optimizer/generator/constraint declarative
               dependencies hold (via ``_validate_component_compatibility()``).

        Raises:
            ValueError: If user inputs are invalid (empty lists, duplicates, etc.).
            TypeError: If objects have incorrect types.
            RuntimeError: If state is invalid (unassigned segments, invalid references).
        """
        # 1. Non-empty lists
        if not self.constructs:
            raise ValueError(
                "Optimizer requires at least one Construct (got empty list); each construct holds the segments to optimize"
            )
        if self._require_non_empty_generators and not self.generators:
            raise ValueError(
                "Optimizer requires at least one Generator (got empty list); generators propose new sequences for assigned segments"
            )
        if self._require_non_empty_constraints and not self.constraints:
            raise ValueError("Optimizer requires at least one Constraint (got empty list)")

        # 2. Type validation
        for i, construct in enumerate(self.constructs):
            if not isinstance(construct, Construct):
                raise TypeError(
                    f"Construct at index {i} has type {type(construct).__name__!r}, expected Construct subclass"
                )
        for i, generator in enumerate(self.generators):
            if not isinstance(generator, Generator):
                raise TypeError(
                    f"Generator at index {i} has type {type(generator).__name__!r}, expected Generator subclass"
                )
        for i, constraint in enumerate(self.constraints):
            if not isinstance(constraint, Constraint):
                raise TypeError(
                    f"Constraint at index {i} has type {type(constraint).__name__!r}, expected Constraint subclass"
                )

        # 3. Structure validation
        for i, construct in enumerate(self.constructs):
            if not construct.segments:
                raise ValueError(f"Construct at index {i} has no segments; each construct must contain >=1 Segment")

        assigned_segments: set[Segment] = set()
        for i, gen in enumerate(self.generators):
            if not gen.is_assigned:
                raise RuntimeError(
                    f"Generator at index {i} ({gen.__class__.__name__}) has no segment assigned; call generator.assign(segment) before optimizer init"
                )
            assigned_segments.update(gen.segments)

        for i, con in enumerate(self.constraints):
            if not con.inputs:
                raise RuntimeError(
                    f"Constraint at index {i} ({con.label!r}) has no input segments; pass segments via Constraint(inputs=[...])"
                )

        # 4. No duplicate instances
        seen_gen_ids: set[int] = set()
        for gen in self.generators:
            if id(gen) in seen_gen_ids:
                raise ValueError(
                    f"Generator '{gen.__class__.__name__}' appears multiple times. Each instance can only be used once."
                )
            seen_gen_ids.add(id(gen))

        seen_con_ids: set[int] = set()
        for con in self.constraints:
            if id(con) in seen_con_ids:
                raise ValueError(
                    f"Constraint '{con.label}' appears multiple times. Each instance can only be used once."
                )
            seen_con_ids.add(id(con))

        # 5. Ensure unique constraint labels per segment (required for metadata namespacing)
        self._deduplicate_constraint_labels()

        # 6. Valid constraint inputs
        # Constraints can only reference segments that have sequences or a generator assigned.
        allow_unpopulated_score_only_inputs = (
            not self.generators and self._allow_unpopulated_constraint_inputs_without_generators
        )
        for constraint in self.constraints:
            for segment in constraint.inputs:
                if (
                    not segment.populated_sequences
                    and segment not in assigned_segments
                    and not allow_unpopulated_score_only_inputs
                ):
                    raise RuntimeError(
                        f"Constraint '{constraint.label}' references segment '{segment.label or 'unlabeled'}' "
                        "which has no populated sequence and no generator assigned."
                    )

        # 7. Constraint → Generator dependencies
        self._validate_component_compatibility()

    def _validate_component_compatibility(self) -> None:
        """Validate declarative component dependencies via registries.

        Skips unregistered components (ad-hoc ``Constraint(function=...)`` or test mocks).
        """
        from proto_language.constraint.constraint_registry import ConstraintRegistry
        from proto_language.generator.generator_registry import GeneratorRegistry
        from proto_language.optimizer.optimizer_registry import OptimizerRegistry, constraint_incompatibility

        opt_key = OptimizerRegistry.find_key(self)
        opt = OptimizerRegistry.get(opt_key) if opt_key else None
        opt_label = opt.label if opt else self.__class__.__name__
        gen_keys = {k for gen in self.generators if (k := GeneratorRegistry.find_key(gen)) is not None}

        # A. Optimizer → Constraint compatibility (mode and required generators)
        if opt:
            for con in self.constraints:
                con_key = ConstraintRegistry.find_key(con)
                if not con_key:
                    continue
                if reason := constraint_incompatibility(opt, ConstraintRegistry.get(con_key)):
                    raise ValueError(f"Constraint '{con.label}' {reason}")

        # B. Optimizer → Generator key compatibility
        if opt and opt.compatible_generators is not None:
            for key in gen_keys:
                if key not in opt.compatible_generators:
                    raise ValueError(
                        f"Generator '{key}' is not compatible with {opt_label}. "
                        f"Compatible generators: {', '.join(opt.compatible_generators)}"
                    )

        # C. Constraint → Generator key dependency
        for con in self.constraints:
            con_key = ConstraintRegistry.find_key(con)
            spec = ConstraintRegistry.get(con_key) if con_key else None
            if not spec or not spec.requires_generators:
                continue
            missing = [r for r in spec.requires_generators if r not in gen_keys]
            if missing:
                raise ValueError(
                    f"Constraint '{con.label}' requires a {', '.join(missing)} generator in the same optimization stage"
                )

    def _deduplicate_constraint_labels(self) -> None:
        """Ensure unique constraint labels per segment for metadata namespacing.

        Only runs once to prevent label accumulation on repeated validation
        calls (e.g. constraint_1_1_1...). Extracted as a standalone method so
        subclasses with custom ``_validate_optimizer()`` can call it directly.
        """
        if not self._labels_deduplicated:
            segment_label_counts: dict[tuple[str, int], int] = {}  # (base_label, segment_id) -> count
            for constraint in self.constraints:
                # Capture label before any renaming so multi-segment constraints
                # use a stable key across all their segments.
                base_label = constraint.label
                # Aliased inputs are allowed (Constraint warns); dedup so homo-oligomer-style
                # `[seg, seg, seg]` doesn't accumulate `_1`, `_2` suffixes against itself.
                seen_segments_for_constraint: set[int] = set()
                for segment in constraint.inputs:
                    seg_id = id(segment)
                    if seg_id in seen_segments_for_constraint:
                        continue  # Skip duplicate segments within same constraint
                    seen_segments_for_constraint.add(seg_id)

                    key = (base_label, seg_id)
                    if key in segment_label_counts:
                        # Collision detected, append counter to this constraint label
                        segment_label_counts[key] += 1
                        constraint.label = f"{base_label}_{segment_label_counts[key]}"
                    else:
                        segment_label_counts[key] = 0
            self._labels_deduplicated = True

    def _validate_target_segment(self, target_segment: Segment) -> None:
        """Validate target_segment is in constructs and that the generator/constraints respect it.

        Single-target optimizers run a single generator over ``target_segment``.
        That generator may be tied across additional segments (e.g. symmetric
        protomers), in which case ``target_segment`` must appear in its
        ``segments`` and the tied segments evolve in lockstep.

        Checks:
            1. ``target_segment`` belongs to one of the provided constructs.
            2. Exactly one generator is configured.
            3. The generator's assigned segments include ``target_segment``.
            4. All constraints include ``target_segment`` in their inputs.

        Args:
            target_segment ('Segment'): Segment targeted for optimization.
        """
        if target_segment not in self.segments:
            raise ValueError(
                f"target_segment '{target_segment.label or 'unlabeled'}' is not in any of the provided constructs"
            )

        if len(self.generators) != 1:
            raise ValueError(f"Single-target optimizer requires exactly one generator, got {len(self.generators)}.")

        gen = self.generators[0]
        if target_segment not in gen.segments:
            assigned_labels = [s.label or "unlabeled" for s in gen.segments]
            raise ValueError(
                f"Generator {gen.__class__.__name__} must target "
                f"'{target_segment.label or 'unlabeled'}'; currently targets {assigned_labels}."
            )

        for i, con in enumerate(self.constraints):
            if target_segment not in con.inputs:
                raise ValueError(
                    f"Constraint {i} ('{con.label}') does not include the target segment "
                    f"'{target_segment.label or 'unlabeled'}' in its inputs"
                )

    def _seeded_logits_segments(self) -> list[Segment]:
        """Segments whose proposals this optimizer populates with logits during its run.

        Used by ``Program`` to validate the logits handoff: logits-reading generators in this
        and later stages may target these segments. Override in optimizers that write logits.

        Returns:
            list[Segment]: Segments seeded with logits (empty by default).
        """
        return []

    def _sync_proposal_pools(self, target_segment: Segment) -> None:
        """Sync non-target segment proposal pools to match target_segment's pool size.

        Maintains the invariant that all segments have equal num_proposals.
        Non-target segments are populated by cycling through their result_sequences.

        Called after an optimizer resizes target_segment.proposal_sequences
        (e.g., BeamSearch expanding to N*K for batch scoring).

        Args:
            target_segment ('Segment'): The segment whose proposal pool was just resized.
                All other segments will be synced to match its size.
        """
        target_size = len(target_segment.proposal_sequences)
        for segment in self.segments:
            if segment is target_segment:
                continue
            source = segment.result_sequences or [segment.original_sequence]
            segment.proposal_sequences = [copy.deepcopy(source[i % len(source)]) for i in range(target_size)]

    def _initialize_sequence_pools(self) -> None:
        """Initialize sequence pools from previous optimizer's results or original sequence.

        Source priority:
        1. ``segment.result_sequences`` (if populated) - from previous optimizer
        2. ``[segment.original_sequence]`` (if first optimizer) - falls back to original

        Both ``result_sequences`` and ``proposal_sequences`` are initialized by cycling
        through source to preserve diversity when pool sizes differ.

        Example: source=[A,B,C], num_results=5 → [A,B,C,A,B]
        """
        # Determine source length from first segment (all segments have same length)
        source_len = len(self.segments[0].result_sequences or [self.segments[0].original_sequence])

        assert self.num_results is not None  # noqa: S101 -- mypy type narrowing
        assert self.num_proposals is not None  # noqa: S101 -- mypy type narrowing

        # Log truncation or expansion with optimizer name for context
        optimizer_name = self.__class__.__name__
        if source_len > self.num_results:
            logger.info(
                f"Handoff to {optimizer_name}: Truncating {source_len} sequences from result of previous optimizer to {self.num_results} "
                f"sequences as starting sequences for current optimizer (keeping first {self.num_results})"
            )
        elif source_len < self.num_results:
            logger.warning(
                f"Handoff to {optimizer_name}: Expanding sequences from {source_len} sequences from previous optimizer to {self.num_results} "
                f"sequences by cycling through the existing {source_len} sequences and duplicating until {self.num_results} starting sequences for this optimizer are populated."
            )
        else:
            logger.info(
                f"Handoff to {optimizer_name}: Starting sequences for current optimizer are populated by {source_len} sequences from previous optimizer."
            )

        for segment in self.segments:
            # Source: previous optimizer's results or original sequence
            source = segment.result_sequences or [segment.original_sequence]

            # Result pool: cycle through source to preserve diversity
            segment.result_sequences = [copy.deepcopy(source[i % len(source)]) for i in range(self.num_results)]

            # Proposal pool: cycle through source to preserve diversity
            segment.proposal_sequences = [copy.deepcopy(source[i % len(source)]) for i in range(self.num_proposals)]

    def _resolve_num_results(self, num_results: int) -> None:
        """Resolve num_results and initialize sequence pools.

        Called in two cases:
        1. During __init__ when config.num_results is set directly.
        2. By Program.__init__ to flow program-level num_results to optimizers
           whose config.num_results was left as None.

        Args:
            num_results (int): Requested number of result sequences.
        """
        if num_results < 1:
            raise ValueError(f"num_results must be >= 1 (number of result sequences to keep), got {num_results}")
        self.num_results = num_results
        config: Any = self.config
        config.num_results = num_results
        if self.num_proposals is None:
            self.num_proposals = num_results * self._proposals_per_result
        if self.num_proposals < 1:
            raise ValueError(
                f"num_proposals must be >= 1 (= num_results * proposals_per_result), got {self.num_proposals}"
            )
        self.energy_scores = [float("inf")] * self.num_proposals
        self._initialize_sequence_pools()

    def _reset_seed_state(self) -> None:
        """Reset optimizer, generator, and constraint RNG streams."""
        seed = self.seed
        self._rng = random.Random(seed)  # noqa: S311 -- non-cryptographic
        if seed is None:
            for generator in self.generators:
                generator._set_program_seed(None)
            for constraint in self.constraints:
                constraint._set_program_seed(None)
            return

        child_seeds = iter(derive_seeds(seed, len(self.generators) + len(self.constraints)))
        for generator in self.generators:
            generator._set_program_seed(next(child_seeds))
        for constraint in self.constraints:
            constraint._set_program_seed(next(child_seeds))

    def _prepare_run(self) -> None:
        """Call at start of run(). Validates state, captures on first run, restores on subsequent."""
        if self.num_results is None:
            raise RuntimeError(
                "num_results must be set. Set it via the optimizer config or use Program(num_results=...)."
            )
        self._reset_seed_state()
        self._plateau_best, self._plateau_wait = math.inf, 0  # Plateau tracking is per run
        self._stop_reason = None
        if self._initial_state is None:
            self._capture_initial_state()
        else:
            self._restore_initial_state()

    def _capture_initial_state(self) -> None:
        """Capture current segment and optimizer state via serialization.

        Serializes with full fidelity (``include_logits=True``,
        ``include_structure=True``) so that a restart restores logits and
        structure on the rehydrated sequences instead of dropping them.
        """
        self._initial_state = {
            "segments": [
                {
                    "result": [
                        seq.to_dict(include_logits=True, include_structure=True) for seq in seg.result_sequences
                    ],
                    "proposals": [
                        seq.to_dict(include_logits=True, include_structure=True) for seq in seg.proposal_sequences
                    ],
                }
                for seg in self.segments
            ],
            "energy_scores": self.energy_scores.copy(),
        }

    def _restore_initial_state(self) -> None:
        """Restore to captured state via deserialization."""
        assert self._initial_state is not None  # noqa: S101 -- mypy type narrowing
        for i, seg in enumerate(self.segments):
            state = self._initial_state["segments"][i]
            seg.result_sequences = [Sequence.from_dict(s) for s in state["result"]]
            seg.proposal_sequences = [Sequence.from_dict(s) for s in state["proposals"]]
        self.energy_scores = self._initial_state["energy_scores"].copy()
        self._proposal_outcomes = []
        self._proposal_energy_scores = []
        self._labels_deduplicated = False
        self.history = []

    def _arm_stop(self, deadline: float | None) -> None:
        """Arm the cooperative stop checked by ``_should_stop``.

        Args:
            deadline (float | None): Absolute wall-clock deadline (``time.time()`` seconds).
        """
        self._stop_deadline = deadline

    def _should_stop(self) -> bool:
        """Return True once the armed deadline passes or the energy plateaus.

        Loops call this after each completed iteration except the last (a stage that ran
        all its iterations finished, even past the deadline) and, when it returns True,
        save a final snapshot and break; ``_save_progress_snapshot`` then records the reason
        as ``stop_reason`` in that snapshot's ``optimizer`` metadata. The first call
        sets the plateau baseline, so ``plateau_patience=n`` stops after ``n + 1`` calls
        when the energy never improves.

        Returns:
            bool: Whether the current stage should stop early.
        """
        plateau = self.config if isinstance(self.config, PlateauStopConfig) else None
        patience = None if plateau is None else plateau.plateau_patience
        if plateau is not None and patience is not None and self.energy_scores:
            best = min(self.energy_scores)
            if best < self._plateau_best - plateau.plateau_min_delta:
                self._plateau_best, self._plateau_wait = best, 0
            else:
                self._plateau_wait += 1
        if self._stop_deadline is not None and time.time() >= self._stop_deadline:
            self._stop_reason = "deadline"
            return True
        if patience is not None and self._plateau_wait >= patience:
            self._stop_reason = "plateau"
            return True
        return False

    def _check_checkpoint_interval(self) -> None:
        """Refuse ``config.checkpoint_interval`` when this stage cannot resume mid-stage.

        Called at construction and again by ``Program.run``, since the config field can be
        assigned later.

        Raises:
            ValueError: If an interval is set and the optimizer or one of its generators keeps
                run state a mid-stage checkpoint cannot restore; the message gives the reason.
        """
        interval = self.config.checkpoint_interval
        if interval is None:
            return
        reasons = [self._mid_stage_checkpoint_refusal] if self._mid_stage_checkpoint_refusal else []
        reasons += [r for g in self.generators if (r := g._mid_stage_checkpoint_refusal) is not None]
        if reasons:
            raise ValueError(
                f"{self.__class__.__name__} checkpoint_interval={interval} is not supported: {'; '.join(reasons)}. "
                "Leave checkpoint_interval unset to checkpoint only completed stages."
            )

    def _maybe_checkpoint(self, iteration: int, *, last: bool) -> None:
        """Write a mid-stage checkpoint after a completed iteration when one is due.

        Loops call this at the end of each iteration that did not stop the stage (after its
        snapshot and the ``_should_stop()`` check). The final iteration is skipped, since the
        stage-boundary checkpoint follows it.

        Args:
            iteration (int): Number of completed iterations (1-indexed).
            last (bool): Whether this was the stage's final iteration.
        """
        interval = self.config.checkpoint_interval
        if self._checkpoint_hook is None or interval is None or last or iteration % interval:
            return
        self._checkpoint_hook(iteration)

    def _mid_stage_state(self, iteration: int) -> dict[str, Any]:
        """Capture everything a resumed run needs to continue this stage after ``iteration``.

        Covers the stage-start state (``_initial_state``), both sequence pools with their
        metadata, logits and structures, energies, history, the optimizer RNG, every
        generator's seed stream, every constraint's seed cursors, plateau counters, and the
        optimizer-specific extras from ``_extra_mid_stage_state``. Non-finite floats are kept.

        Args:
            iteration (int): Completed iterations the state reflects.

        Returns:
            dict[str, Any]: JSON-safe state for ``_load_mid_stage_state``.
        """
        assert self._initial_state is not None  # noqa: S101 -- captured by _prepare_run
        initial = {**self._initial_state, "energy_scores": encode_floats(self._initial_state["energy_scores"])}
        return {
            "iteration": iteration,
            "initial_state": initial,
            "segments": [
                {
                    "result": [s.to_dict(include_logits=True, include_structure=True) for s in seg.result_sequences],
                    "proposals": [
                        s.to_dict(include_logits=True, include_structure=True) for s in seg.proposal_sequences
                    ],
                }
                for seg in self.segments
            ],
            "energy_scores": encode_floats(self.energy_scores),
            "proposal_outcomes": list(self._proposal_outcomes),
            "proposal_energy_scores": encode_floats(self._proposal_energy_scores),
            "num_proposals": self.num_proposals,
            "history": self.history,
            "rng": random_state_to_json(self._rng),
            "plateau": {"best": encode_floats([self._plateau_best])[0], "wait": self._plateau_wait},
            "generators": [g._seed_stream_state() for g in self.generators],
            "constraints": [c._seed_cursor_state() for c in self.constraints],
            "optimizer": self._extra_mid_stage_state(),
        }

    def _load_mid_stage_state(self, state: dict[str, Any]) -> None:
        """Arm a resume from ``_mid_stage_state`` output: the next ``run()`` continues after it.

        Args:
            state (dict[str, Any]): Saved mid-stage state.

        Raises:
            ValueError: If this optimizer does not support mid-stage checkpoints.
        """
        if self._mid_stage_checkpoint_refusal is not None:
            raise ValueError(f"{self.__class__.__name__} cannot resume mid-stage: {self._mid_stage_checkpoint_refusal}")
        initial = state["initial_state"]
        self._initial_state = {**initial, "energy_scores": decode_floats(initial["energy_scores"])}
        self._resume_state = state

    def _restore_mid_stage_state(self) -> int:
        """Restore the armed mid-stage state after ``_prepare_run`` and consume it.

        ``_prepare_run`` has already reset the seed streams and restored the stage-start
        pools; this moves every stream and pool to where the checkpointed run left them.

        Returns:
            int: Completed iterations; the loop continues at the next one.
        """
        state = self._resume_state
        assert state is not None  # noqa: S101 -- callers check _resume_state
        self._resume_state = None
        for segment, pools in zip(self.segments, state["segments"], strict=True):
            segment.result_sequences = [Sequence.from_dict(d) for d in pools["result"]]
            segment.proposal_sequences = [Sequence.from_dict(d) for d in pools["proposals"]]
        self.energy_scores = decode_floats(state["energy_scores"])
        self._proposal_outcomes = list(state["proposal_outcomes"])
        self._proposal_energy_scores = decode_floats(state["proposal_energy_scores"])
        self.num_proposals = state["num_proposals"]
        self.history = list(state["history"])
        rng = random_state_from_json(state["rng"])
        assert rng is not None  # noqa: S101 -- the optimizer RNG always exists
        self._rng = rng
        self._plateau_best = float(state["plateau"]["best"])
        self._plateau_wait = state["plateau"]["wait"]
        for generator, stream in zip(self.generators, state["generators"], strict=True):
            generator._restore_seed_stream_state(stream)
        for constraint, offsets in zip(self.constraints, state["constraints"], strict=True):
            constraint._restore_seed_cursor_state(offsets)
        self._restore_extra_mid_stage_state(state["optimizer"])
        iteration = int(state["iteration"])
        logger.info(f"{self.__class__.__name__}: resuming after iteration {iteration} from a mid-stage checkpoint")
        return iteration

    def _extra_mid_stage_state(self) -> dict[str, Any]:
        """Optimizer-specific run state for a mid-stage checkpoint, beyond the shared state.

        Returns:
            dict[str, Any]: JSON-safe state (empty by default).
        """
        return {}

    def _restore_extra_mid_stage_state(self, state: dict[str, Any]) -> None:
        """Restore ``_extra_mid_stage_state`` output.

        Args:
            state (dict[str, Any]): Saved optimizer-specific state.
        """
        del state

    def _save_progress_snapshot(
        self,
        time_step: int,
        *,
        optimizer_metadata: dict[str, Any],
    ) -> None:
        """Save current optimization state to history.

        Validates internal consistency: all segments have the same number of
        ``result_sequences`` and ``energy_scores`` matches that count.
        Allows partial snapshots (e.g. Rejection Sampling mid-run with fewer than num_results result sequences).

        Args:
            time_step (int): Current optimization time step index.
            optimizer_metadata (dict[str, Any]): Timepoint-level optimizer data; ``stop_reason``
                is added once ``_should_stop`` has returned True.
        """
        expected_len = len(self.segments[0].result_sequences)
        for segment in self.segments:
            if len(segment.result_sequences) != expected_len:
                raise RuntimeError(
                    f"result_sequences length mismatch: segment '{segment.label or 'unlabeled'}' has {len(segment.result_sequences)}, expected {expected_len}"
                )
        if len(self.energy_scores) != expected_len:
            raise RuntimeError(
                f"energy_scores has length {len(self.energy_scores)}, expected {expected_len} (matching result_sequences)"
            )

        result = build_results(self.constructs, self.energy_scores)
        result["time_step"] = time_step
        result["optimizer"] = optimizer_metadata
        if self._stop_reason is not None:
            result["optimizer"] = {**optimizer_metadata, "stop_reason": self._stop_reason}

        if self.track_proposals and self._proposal_outcomes:
            result["proposal_results"] = build_proposal_results(
                self.constructs, self._proposal_outcomes, self._proposal_energy_scores
            )

        self.history.append(result)

    # =========================================================================
    # Export
    # =========================================================================

    def export(
        self,
        path: Path | str | None = None,
        *,
        format: Literal["csv", "tsv", "json", "xlsx"] = "csv",
        segments: set[str] | None = None,
        result_indices: set[int] | None = None,
        constraints: set[str] | None = None,
        include_proposals: bool = False,
        project: str | None = None,
    ) -> Path:
        """Export results to *path* as a folder: 4 tables + FASTA + ``assets/``.

        When *path* is ``None``, names the folder per the unified convention
        (``{project}__{YYYY-MM-DD_HHMMSS}``) under CWD.

        ``assets/`` holds materialized PDB/CIF and logits payloads, plus CSV
        sidecars for row-shaped nested metadata referenced from the parent table
        cells.

        Args:
            path (Path | str | None): Output directory; ``None`` uses the convention.
            format (Literal['csv', 'tsv', 'json', 'xlsx']): Table format.
            segments (set[str] | None): Only include these segment labels.
            result_indices (set[int] | None): Only include these result indices.
            constraints (set[str] | None): Only include these constraint labels (constraints table only).
            include_proposals (bool): Include proposal rows (optimization table only).
            project (str | None): Folder name source when *path* is ``None``.
        """
        return write_results_folder(
            results=build_results(self.constructs, self.energy_scores),
            history=self.history,
            path=path,
            format=format,
            include_proposals=include_proposals,
            segments=segments,
            result_indices=result_indices,
            constraints=constraints,
            project=project,
        )

    def to_dataframe(
        self,
        table: Literal["sequences", "constraints", "constructs", "optimization"] = "sequences",
        segments: set[str] | None = None,
        constraints: set[str] | None = None,
        result_indices: set[int] | None = None,
        include_proposals: bool = False,
    ) -> pd.DataFrame:
        """Get a result table as a pandas DataFrame.

        Accepts the same filter arguments as :meth:`export`.

        Args:
            table (Literal['sequences', 'constraints', 'constructs', 'optimization']): Result
                table to return. Row grains: 'sequences' (result, construct, segment),
                'constraints' (+ constraint), 'constructs' (result, construct),
                'optimization' (timepoint, result).
            segments (set[str] | None): Subset of segment labels to include, or None for all.
            constraints (set[str] | None): Subset of constraint labels to include, or None for all.
            result_indices (set[int] | None): Indices of specific results to include, or None for all.
            include_proposals (bool): Whether to include proposal sequences alongside accepted results.
        """
        return pd.DataFrame(
            flatten_table(
                table,
                build_results(self.constructs, self.energy_scores),
                self.history,
                segments=segments,
                result_indices=result_indices,
                constraints=constraints,
                include_proposals=include_proposals,
            )
        )

    def to_fasta(
        self,
        path: Path | str | None = None,
        segments: set[str] | None = None,
        result_indices: set[int] | None = None,
        header_format: str = "{construct}_{segment}_result{result_idx}",
    ) -> str:
        """Export sequences in FASTA format.

        Args:
            path (Path | str | None): Output file path. If None, returns string only.
            header_format (str): Format string for headers. Available fields:
                construct, segment, result_idx, energy_score, sequence_type.
            segments (set[str] | None): Subset of segment IDs to include, or None for all.
            result_indices (set[int] | None): Indices of specific results to include, or None for all.

        Returns:
            str: FASTA-formatted string.
        """
        return to_fasta(
            build_results(self.constructs, self.energy_scores),
            segments=segments,
            result_indices=result_indices,
            header_format=header_format,
            output=Path(path) if path else None,
        )
