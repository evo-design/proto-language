"""Genetic algorithm optimizer for discrete sequence design.

This module implements a general population-based optimizer for discrete
segments. It initializes a population from existing proposals, combines parents
by crossover, applies configured starting-sequence generators as mutation
operators, and keeps low-energy candidates according to the replacement policy.

Examples:
    >>> config = GeneticAlgorithmOptimizerConfig(num_generations=10, population_size=32)
    >>> config.crossover_strategy
    'single_point'
"""

from __future__ import annotations

import copy
import logging
import math
from collections.abc import Callable
from typing import Any, Literal, final

import numpy as np
from proto_tools import Mmseqs2ClusteringConfig
from pydantic import model_validator

from proto_language.core import Constraint, Construct, Generator, GeneratorInputType, Optimizer, Segment, Sequence
from proto_language.optimizer.optimizer_registry import optimizer
from proto_language.utils.base import ConfigField
from proto_language.utils.pareto import (
    crowding_distance,
    energy_sort_key,
    extract_objective_vectors,
    metadata_sequence_for_constraint,
    non_dominated_sort,
    nsga2_ranked_indices,
    nsga2_select_survivors,
)
from proto_language.utils.scheduling import WeightScheduleConfig
from proto_language.utils.serialization import decode_floats, encode_floats

logger = logging.getLogger(__name__)


class GeneticAlgorithmOptimizerConfig(WeightScheduleConfig):
    """Configuration for a general genetic algorithm optimizer.

    Attributes:
        num_generations (int): Number of generations to run after population initialization.
        num_results (int | None): Number of final candidates to return; overrides program count.
        population_size (int): Number of candidates maintained in each population.
        offspring_per_generation (int | None): Number of offspring scored per generation.
        elite_fraction (float): Fraction of top parents copied before child selection.
        crossover_rate (float): Probability that a child recombines two parents.
        crossover_strategy (Literal["single_point", "two_point", "uniform"]): Recombination operator.
        parent_selection (Literal["tournament", "rank", "roulette"]): Strategy for choosing parents.
        parent_pair_selection (Literal["independent", "shared_tournament"]): Whether parent pairs are selected
            by independent parent draws or by one tournament that returns the winner and runner-up.
        tournament_size (int): Number of candidates sampled for tournament parent selection.
        tournament_win_probability (float): Probability that tournament selection accepts the best candidate
            before considering the next candidate.
        require_distinct_parents (bool): Resample parent pairs until they use different population indices.
        offspring_pairing (Literal["single", "reciprocal"]): Whether each parent pair creates one child or two
            reciprocal children with the same crossover mask.
        replacement (Literal["elitist", "generational"]): Policy for forming the next population.
        survivor_selection (Literal["energy", "nsga2", "nsga2-constrained"]): Survivor selection criterion.
            ``"nsga2-constrained"`` is NSGA-II with constrained domination: filter-passing candidates rank
            first, failing ones by total filter threshold miss (sum of ``max(0, score - threshold)``).
            Under either NSGA-II mode each result's ``metadata["genetic_algorithm"]`` records its
            ``pareto_rank`` (its front in the current population, 1 = non-dominated) and
            ``crowding_distance`` within that front (infinite at a front's ends, exported as null);
            ``"energy"`` removes both from results carried in from an earlier NSGA-II stage.
        crossover_positions (dict[str, list[int]] | None):
            Optional zero-based crossover positions, keyed by segment label.
        crossover_excluded_positions (dict[str, list[int]] | None):
            Optional zero-based positions excluded from crossover, keyed by segment label.
        crossover_allow_empty_region (bool): Whether two-point crossover may draw identical cut points.
        preserve_parent_structure_after_crossover (bool): Keep parent structures on crossed-over children.
        unique_results (bool): Return at most one copy of each population member (compared by its sequence
            in every segment), so fewer than ``num_results`` when the population has too few distinct ones.
            The population itself is unchanged.
        diversity_clustering (Mmseqs2ClusteringConfig | None): Keep the best of each MMseqs2 cluster
            of the ranked population first in the results, as in ``Optimizer._best_per_cluster``. One
            MMseqs2 call per generation; the population itself is unchanged. None (default) disables it.
        tracking_interval (int): Number of generations between saved progress snapshots.
        track_proposals (bool): Whether to store proposal sequences alongside accepted results.
        checkpoint_interval (int | None): With ``Program.run(checkpoint_dir=...)``, also checkpoint
            every N generations, so a resume continues the stage from there. None: completed stages only.
        plateau_patience (int | None): Non-improving iterations before stopping (the first sets the baseline); None disables it.
        plateau_min_delta (float): Minimum decrease of the best energy that counts as improvement.
        constraint_weight_schedules (list[ConstraintWeightSchedule] | None): Per-label weight schedules
            that override ``Constraint.weight`` each generation; the initial population is generation 0.
            Requires ``survivor_selection="energy"``.
    """

    num_generations: int = ConfigField(
        ge=1,
        title="Generations",
        description="Number of genetic algorithm generations.",
    )
    num_results: int | None = ConfigField(
        default=None,
        ge=1,
        title="Design Candidates",
        description="Number of top-scoring candidates to retain as final results. Overrides program count.",
    )
    population_size: int = ConfigField(
        default=32,
        ge=2,
        title="Population Size",
        description="Number of candidates maintained in the population.",
    )
    offspring_per_generation: int | None = ConfigField(
        default=None,
        ge=1,
        title="Offspring Per Generation",
        description="Number of children scored per generation. Defaults to population_size.",
    )
    elite_fraction: float = ConfigField(
        default=0.1,
        ge=0.0,
        le=1.0,
        title="Elite Fraction",
        description="Fraction of the best parents copied into the next generation before selecting children.",
    )
    crossover_rate: float = ConfigField(
        default=0.8,
        ge=0.0,
        le=1.0,
        title="Crossover Rate",
        description="Probability that an offspring recombines two parents instead of copying one parent.",
    )
    crossover_strategy: Literal["single_point", "two_point", "uniform"] = ConfigField(
        default="single_point",
        title="Crossover Strategy",
        description="Crossover operator used for equal-length parent sequences.",
    )
    parent_selection: Literal["tournament", "rank", "roulette"] = ConfigField(
        default="tournament",
        title="Parent Selection",
        description="Parent selection strategy.",
    )
    parent_pair_selection: Literal["independent", "shared_tournament"] = ConfigField(
        default="independent",
        title="Parent Pair Selection",
        description=("Use independent parent draws or one shared tournament that returns the winner and runner-up."),
    )
    tournament_size: int = ConfigField(
        default=3,
        ge=2,
        title="Tournament Size",
        description="Number of candidates sampled for tournament parent selection.",
    )
    tournament_win_probability: float = ConfigField(
        default=1.0,
        ge=0.0,
        le=1.0,
        title="Tournament Win Probability",
        description="Probability of accepting the current best tournament candidate before considering the next.",
    )
    require_distinct_parents: bool = ConfigField(
        default=False,
        title="Require Distinct Parents",
        description="If true, resample parent pairs until they use different population indices.",
    )
    offspring_pairing: Literal["single", "reciprocal"] = ConfigField(
        default="single",
        title="Offspring Pairing",
        description="Single creates one child per parent pair; reciprocal creates two children with swapped parents.",
    )
    replacement: Literal["elitist", "generational"] = ConfigField(
        default="elitist",
        title="Replacement",
        description="Elitist keeps the best parents and children; generational keeps elites plus top children.",
    )
    survivor_selection: Literal["energy", "nsga2", "nsga2-constrained"] = ConfigField(
        default="energy",
        title="Survivor Selection",
        description="Scalar energy, NSGA-II Pareto rank over scoring constraints, or NSGA-II with constrained domination.",
    )
    crossover_positions: dict[str, list[int]] | None = ConfigField(
        default=None,
        title="Crossover Positions",
        description="Zero-based per-segment sequence positions eligible for crossover.",
    )
    crossover_excluded_positions: dict[str, list[int]] | None = ConfigField(
        default=None,
        title="Crossover Excluded Positions",
        description="Zero-based per-segment sequence positions ineligible for crossover.",
    )
    crossover_allow_empty_region: bool = ConfigField(
        default=False,
        title="Allow Empty Crossover Region",
        description="If true, two-point crossover may select identical cut points and swap no residues.",
    )
    preserve_parent_structure_after_crossover: bool = ConfigField(
        default=False,
        title="Preserve Crossover Structure",
        description="Keep parent structures on crossed-over children so downstream generators can use them.",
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
    def validate_params(self) -> GeneticAlgorithmOptimizerConfig:
        """Fill derived defaults and validate population/result sizes."""
        if self.offspring_per_generation is None:
            self.offspring_per_generation = self.population_size
        if self.num_results is not None and self.num_results > self.population_size:
            raise ValueError("num_results cannot exceed population_size.")
        if self.parent_pair_selection == "shared_tournament" and self.parent_selection != "tournament":
            raise ValueError("parent_pair_selection='shared_tournament' requires parent_selection='tournament'.")
        if self.constraint_weight_schedules and self.survivor_selection != "energy":
            # Dominance and crowding are unchanged by a positive per-objective weight.
            raise ValueError("constraint_weight_schedules requires survivor_selection='energy'.")
        return self


@optimizer(
    key="genetic-algorithm",
    label="Genetic Algorithm Optimizer",
    config=GeneticAlgorithmOptimizerConfig,
    description="Maintains a population of discrete sequences, generates offspring by crossover and mutation, scores them with constraints, and keeps the lowest-energy candidates.",
    required_constraint_mode="discrete",
    tools_called=["mmseqs2-clustering"],
)
@final
class GeneticAlgorithmOptimizer(Optimizer):
    """Population-based genetic algorithm optimizer.

    With ``constraint_weight_schedules``, generation ``g`` scores its offspring at the weights
    scheduled for ``g`` after shifting the parents' energies to those weights from their recorded
    per-constraint scores, so parent selection and survivor selection compare parents and children
    under one set of weights.

    Examples:
        >>> config = GeneticAlgorithmOptimizerConfig(num_generations=5, population_size=16)
        >>> optimizer_config_key = config.parent_selection
        >>> optimizer_config_key
        'tournament'
    """

    config_class = GeneticAlgorithmOptimizerConfig
    _require_non_empty_generators = False
    config: GeneticAlgorithmOptimizerConfig
    _supports_early_stop = True
    _mid_stage_checkpoint_refusal = None

    def __init__(
        self,
        constructs: list[Construct],
        generators: list[Generator],
        constraints: list[Constraint],
        config: GeneticAlgorithmOptimizerConfig,
        custom_logging: Callable[..., Any] | None = None,
        clear_tool_cache: int | bool | list[str] = 100 * 1024 * 1024,
    ) -> None:
        """Initialize a population-based discrete optimizer."""
        self.config = config
        self.population_size = config.population_size
        self.offspring_per_generation = config.offspring_per_generation or config.population_size
        super().__init__(
            constructs=constructs,
            generators=generators,
            constraints=constraints,
            num_results=config.num_results,
            num_proposals=config.population_size,
            clear_tool_cache=clear_tool_cache,
            custom_logging=custom_logging,
            verbose=config.verbose,
            tracking_interval=config.tracking_interval,
            track_proposals=config.track_proposals,
            seed=config.seed,
        )
        self.num_steps = config.num_generations
        self._population_energies: list[float] = []
        self._population_objectives: list[list[float]] = []
        self._population_violations: list[float] | None = None
        self._population_nsga2_ranks: list[float] = []
        self._population_nsga2_crowding: list[float] = []

    def _validate_optimizer(self) -> None:
        """Validate GA configuration after base optimizer checks."""
        super()._validate_optimizer()
        self._validate_mutation_generators()
        self._validate_crossover_positions()

    def _resolve_num_results(self, num_results: int) -> None:
        if num_results > self.config.population_size:
            raise ValueError(
                f"num_results ({num_results}) cannot exceed population_size ({self.config.population_size})."
            )
        super()._resolve_num_results(num_results)

    def _initialize_sequence_pools(self) -> None:
        """Initialize GA pools while preserving upstream population diversity.

        The base handoff initializes ``result_sequences`` to ``num_results`` and
        would truncate an upstream initialization stage before GA can seed its
        full population. GA instead uses all available upstream results to seed
        ``proposal_sequences`` up to ``population_size``.
        """
        assert self.num_results is not None  # noqa: S101 -- mypy type narrowing
        assert self.num_proposals is not None  # noqa: S101 -- mypy type narrowing

        sources = [segment.result_sequences or [segment.original_sequence] for segment in self.segments]
        source_len = len(sources[0])
        for segment, source in zip(self.segments, sources, strict=True):
            if len(source) != source_len:
                raise RuntimeError(
                    f"GeneticAlgorithmOptimizer handoff mismatch: segment '{segment.label or 'unlabeled'}' has "
                    f"{len(source)} candidate(s), expected {source_len}."
                )

        optimizer_name = self.__class__.__name__
        if source_len > self.population_size:
            logger.info(
                f"Handoff to {optimizer_name}: truncating {source_len} upstream candidates to "
                f"population_size={self.population_size}."
            )
        elif source_len < self.population_size:
            logger.warning(
                f"Handoff to {optimizer_name}: expanding {source_len} upstream candidate(s) to "
                f"population_size={self.population_size} by cycling."
            )
        else:
            logger.info(f"Handoff to {optimizer_name}: seeding population from {source_len} upstream candidate(s).")

        for segment, source in zip(self.segments, sources, strict=True):
            segment.result_sequences = [copy.deepcopy(source[i % source_len]) for i in range(self.num_results)]
            segment.proposal_sequences = [copy.deepcopy(source[i % source_len]) for i in range(self.population_size)]

    def run(self) -> None:
        """Run the genetic algorithm optimization loop."""
        self._prepare_run()
        if self.num_results is None:
            raise RuntimeError("num_results must be resolved before GeneticAlgorithmOptimizer.run().")

        n_filter = sum(1 for c in self.constraints if c.threshold is not None)
        n_score = len(self.constraints) - n_filter
        logger.info(
            "GeneticAlgorithmOptimizer: %d generations, population=%d, offspring=%d, %d constraints (%d filter, %d scoring)",
            self.num_steps,
            self.population_size,
            self.offspring_per_generation,
            len(self.constraints),
            n_filter,
            n_score,
        )

        if self._resume_state is not None:
            start = self._restore_mid_stage_state() + 1
        else:
            start = 1
            with self._scheduled_weights(0):
                self._initialize_population()
            self._write_results_from_population()
            self._save_ga_snapshot(0)

        for generation in range(start, self.num_steps + 1):
            # The step runs at its scheduled weights; the checkpoint fingerprint records the static ones
            with self._scheduled_weights(generation):
                parent_sequences = self._copy_current_population()
                parent_energies = self._reweight_energies(parent_sequences, self._population_energies, generation)
                offspring = self._make_offspring(parent_sequences, parent_energies, generation)
                self._set_proposal_population(offspring)
                self._score_current_proposals()
                child_sequences = self._copy_current_population()
                child_energies = list(self.energy_scores)
                self._select_next_population(parent_sequences, parent_energies, child_sequences, child_energies)
                self._write_results_from_population()
            stop = generation < self.num_steps and self._should_stop()  # The last generation is a full finish
            if generation % self.tracking_interval == 0 or generation == self.num_steps or stop:
                self._save_ga_snapshot(generation)
                self._log_ga_progress(generation)
            if stop:
                break
            self._maybe_checkpoint(generation, last=generation == self.num_steps)

    def _extra_mid_stage_state(self) -> dict[str, Any]:
        """Population energies and NSGA-II state; the population itself is the proposal pool."""
        violations = self._population_violations
        return {
            "population_energies": encode_floats(self._population_energies),
            "population_objectives": [encode_floats(v) for v in self._population_objectives],
            "population_violations": None if violations is None else encode_floats(violations),
            "population_nsga2_ranks": encode_floats(self._population_nsga2_ranks),
            "population_nsga2_crowding": encode_floats(self._population_nsga2_crowding),
        }

    def _restore_extra_mid_stage_state(self, state: dict[str, Any]) -> None:
        """Restore the population state saved by ``_extra_mid_stage_state``."""
        violations = state["population_violations"]
        self._population_energies = decode_floats(state["population_energies"])
        self._population_objectives = [decode_floats(v) for v in state["population_objectives"]]
        self._population_violations = None if violations is None else decode_floats(violations)
        self._population_nsga2_ranks = decode_floats(state["population_nsga2_ranks"])
        self._population_nsga2_crowding = decode_floats(state["population_nsga2_crowding"])

    def _initialize_population(self) -> None:
        for segment in self.segments:
            source = segment.proposal_sequences or segment.result_sequences or [segment.original_sequence]
            segment.proposal_sequences = [copy.deepcopy(source[i % len(source)]) for i in range(self.population_size)]

        self._score_current_proposals()
        self._population_energies = list(self.energy_scores)
        if self.config.survivor_selection != "energy":
            population = self._copy_current_population()
            self._population_objectives = self._objective_vectors(population)
            self._population_violations = self._extract_violations(population)
            self._update_nsga2_population_state()

    def _score_current_proposals(self) -> None:
        proposal_count = len(self.segments[0].proposal_sequences)
        for segment in self.segments:
            if len(segment.proposal_sequences) != proposal_count:
                raise RuntimeError("All segments must have the same proposal population size.")
        if not all(seq.sequence for segment in self.segments for seq in segment.proposal_sequences):
            raise RuntimeError("GeneticAlgorithmOptimizer cannot score empty proposal sequences.")
        self.num_proposals = proposal_count
        self.score_energy()

    def _copy_current_population(self) -> list[list[Sequence]]:
        return [[copy.deepcopy(seq) for seq in segment.proposal_sequences] for segment in self.segments]

    def _set_proposal_population(self, population: list[list[Sequence]]) -> None:
        for segment, sequences in zip(self.segments, population, strict=True):
            segment.proposal_sequences = [copy.deepcopy(seq) for seq in sequences]
        self.num_proposals = len(population[0]) if population else 0

    def _make_offspring(
        self,
        parent_sequences: list[list[Sequence]],
        parent_energies: list[float],
        generation: int,
    ) -> list[list[Sequence]]:
        offspring_by_segment: list[list[Sequence]] = [[] for _ in self.segments]
        variable_segment_ids = self._variable_segment_ids()
        crossover_positions = self._crossover_positions_by_segment()
        while len(offspring_by_segment[0]) < self.offspring_per_generation:
            p1, p2 = self._select_parent_pair(parent_energies)
            for seg_idx, segment in enumerate(self.segments):
                children: tuple[Sequence, ...]
                if id(segment) in variable_segment_ids:
                    children = self._crossover_children(
                        parent_sequences[seg_idx][p1],
                        parent_sequences[seg_idx][p2],
                        mutable_indices=crossover_positions.get(id(segment)),
                    )
                else:
                    children = (
                        copy.deepcopy(parent_sequences[seg_idx][p1]),
                        copy.deepcopy(parent_sequences[seg_idx][p2]),
                    )
                if self.config.offspring_pairing == "single":
                    children = children[:1]
                for child in children:
                    if len(offspring_by_segment[seg_idx]) >= self.offspring_per_generation:
                        break
                    child._metadata.setdefault("genetic_algorithm", {})
                    child._metadata["genetic_algorithm"].update(
                        {"generation": generation, "parents": [p1, p2], "optimizer": "genetic-algorithm"}
                    )
                    offspring_by_segment[seg_idx].append(child)
        return self._mutate_offspring(offspring_by_segment)

    def _select_parent_pair(self, energies: list[float]) -> tuple[int, int]:
        if self.config.parent_pair_selection == "shared_tournament":
            return self._select_shared_tournament_parent_pair(energies)

        p1 = self._select_parent(energies)
        p2 = self._select_parent(energies)
        if not self.config.require_distinct_parents or len(energies) < 2:
            return p1, p2

        for _ in range(max(10, len(energies) * 2)):
            if p2 != p1:
                return p1, p2
            p2 = self._select_parent(energies)
        alternatives = [idx for idx in range(len(energies)) if idx != p1]
        return p1, self._rng.choice(alternatives)

    def _select_shared_tournament_parent_pair(self, energies: list[float]) -> tuple[int, int]:
        """Select a winner and runner-up from one tournament candidate set."""
        if len(energies) < 2:
            return 0, 0

        k = min(self.config.tournament_size, len(energies))
        participants = self._rng.sample(range(len(energies)), k)
        best: int | None = None
        second_best: int | None = None
        for participant in participants:
            if best is None or (
                self._parent_candidate_is_better(participant, best, energies)
                and self._rng.random() <= self.config.tournament_win_probability
            ):
                second_best = best
                best = participant
            elif second_best is None or (
                self._parent_candidate_is_better(participant, second_best, energies)
                and self._rng.random() <= self.config.tournament_win_probability
            ):
                second_best = participant

        if best is None:
            best = self._rng.randrange(len(energies))
        if second_best is None or (self.config.require_distinct_parents and second_best == best):
            alternatives = [idx for idx in range(len(energies)) if idx != best]
            second_best = self._rng.choice(alternatives) if alternatives else best
        return best, second_best

    def _parent_candidate_is_better(self, candidate: int, incumbent: int, energies: list[float]) -> bool:
        """Return whether candidate should outrank incumbent for parent selection."""
        if self.config.survivor_selection != "energy" and self._population_nsga2_ranks:
            candidate_key = (
                self._population_nsga2_ranks[candidate],
                -self._population_nsga2_crowding[candidate],
                energy_sort_key(energies[candidate]),
            )
            incumbent_key = (
                self._population_nsga2_ranks[incumbent],
                -self._population_nsga2_crowding[incumbent],
                energy_sort_key(energies[incumbent]),
            )
            return candidate_key < incumbent_key
        return energy_sort_key(energies[candidate]) < energy_sort_key(energies[incumbent])

    def _select_parent(self, energies: list[float]) -> int:
        if self.config.survivor_selection != "energy" and self._population_nsga2_ranks:
            return self._select_nsga2_parent()
        if self.config.parent_selection == "tournament":
            k = min(self.config.tournament_size, len(energies))
            candidates = self._rng.sample(range(len(energies)), k)
            ranked = sorted(candidates, key=lambda idx: energy_sort_key(energies[idx]))
            return self._stochastic_tournament_pick(ranked)
        if self.config.parent_selection == "rank":
            ranked = sorted(range(len(energies)), key=lambda idx: energy_sort_key(energies[idx]))
            weights = list(range(len(ranked), 0, -1))
            return self._rng.choices(ranked, weights=weights, k=1)[0]
        finite = [energy for energy in energies if math.isfinite(energy)]
        if not finite:
            return self._rng.randrange(len(energies))
        worst = max(finite)
        roulette_weights = [(worst - energy + 1e-8) if math.isfinite(energy) else 1e-12 for energy in energies]
        return self._rng.choices(range(len(energies)), weights=roulette_weights, k=1)[0]

    def _select_nsga2_parent(self) -> int:
        """Select a parent by Pareto rank, then crowding distance."""
        k = min(self.config.tournament_size, len(self._population_nsga2_ranks))
        candidates = self._rng.sample(range(len(self._population_nsga2_ranks)), k)
        ranked = sorted(
            candidates,
            key=lambda idx: (
                self._population_nsga2_ranks[idx],
                -self._population_nsga2_crowding[idx],
                energy_sort_key(self._population_energies[idx]),
            ),
        )
        return self._stochastic_tournament_pick(ranked)

    def _stochastic_tournament_pick(self, ranked_candidates: list[int]) -> int:
        """Pick from candidates ordered best-to-worst using tournament_win_probability."""
        for idx in ranked_candidates[:-1]:
            if self._rng.random() <= self.config.tournament_win_probability:
                return idx
        return ranked_candidates[-1]

    def _crossover_children(
        self,
        parent_a: Sequence,
        parent_b: Sequence,
        mutable_indices: set[int] | None = None,
    ) -> tuple[Sequence, Sequence]:
        child_a = copy.deepcopy(parent_a)
        child_b = copy.deepcopy(parent_b)
        seq_a = parent_a.sequence
        seq_b = parent_b.sequence
        if parent_a.sequence_type == "ligand" or len(seq_a) != len(seq_b) or len(seq_a) < 2:
            return child_a, child_b
        if mutable_indices is not None:
            mutable_indices = {idx for idx in mutable_indices if 0 <= idx < len(seq_a)}
            if not mutable_indices:
                return child_a, child_b
        if self.config.crossover_rate <= 0.0:
            return child_a, child_b
        if self.config.crossover_rate < 1.0 and self._rng.random() >= self.config.crossover_rate:
            return child_a, child_b
        if self.config.crossover_strategy == "uniform":
            use_b = [
                self._can_crossover_index(i, mutable_indices) and self._rng.random() >= 0.5 for i in range(len(seq_a))
            ]
            child_a.sequence = "".join(b if swap else a for swap, a, b in zip(use_b, seq_a, seq_b, strict=True))
            child_b.sequence = "".join(a if swap else b for swap, a, b in zip(use_b, seq_a, seq_b, strict=True))
        elif self.config.crossover_strategy == "two_point":
            if self.config.crossover_allow_empty_region:
                left, right = sorted((self._rng.randint(0, len(seq_a)), self._rng.randint(0, len(seq_a))))
            else:
                left = self._rng.randint(0, len(seq_a) - 2)
                right = self._rng.randint(left + 1, len(seq_a))
            child_a.sequence = "".join(
                b if left <= i < right and self._can_crossover_index(i, mutable_indices) else a
                for i, (a, b) in enumerate(zip(seq_a, seq_b, strict=True))
            )
            child_b.sequence = "".join(
                a if left <= i < right and self._can_crossover_index(i, mutable_indices) else b
                for i, (a, b) in enumerate(zip(seq_a, seq_b, strict=True))
            )
        else:
            point = self._rng.randint(1, len(seq_a) - 1)
            child_a.sequence = "".join(
                b if i >= point and self._can_crossover_index(i, mutable_indices) else a
                for i, (a, b) in enumerate(zip(seq_a, seq_b, strict=True))
            )
            child_b.sequence = "".join(
                a if i >= point and self._can_crossover_index(i, mutable_indices) else b
                for i, (a, b) in enumerate(zip(seq_a, seq_b, strict=True))
            )
        self._mark_crossover_changed(child_a)
        self._mark_crossover_changed(child_b)
        return child_a, child_b

    def _mark_crossover_changed(self, child: Sequence) -> None:
        if not self.config.preserve_parent_structure_after_crossover:
            child.structure = None
        child.logits = None

    @staticmethod
    def _can_crossover_index(idx: int, mutable_indices: set[int] | None) -> bool:
        return mutable_indices is None or idx in mutable_indices

    def _mutate_offspring(self, offspring_by_segment: list[list[Sequence]]) -> list[list[Sequence]]:
        mutation_generators = self._mutation_generators()
        if mutation_generators:
            return self._run_generators_on_population(mutation_generators, offspring_by_segment)
        return offspring_by_segment

    def _run_generators_on_population(
        self,
        generators: list[Generator],
        population: list[list[Sequence]],
    ) -> list[list[Sequence]]:
        original_population = self._copy_current_population()
        original_num_proposals = self.num_proposals
        try:
            self._set_proposal_population(population)
            for generator in generators:
                generator.sample()
            return self._copy_current_population()
        finally:
            self._set_proposal_population(original_population)
            self.num_proposals = original_num_proposals

    def _mutation_generators(self) -> list[Generator]:
        return list(self.generators)

    def _validate_mutation_generators(self) -> None:
        """Validate that GA only uses one mutation generator per mutable segment."""
        generator_by_segment: dict[int, Generator] = {}
        for generator in self.generators:
            if generator.input_type != GeneratorInputType.STARTING_SEQUENCE:
                raise ValueError(
                    "GeneticAlgorithmOptimizer only accepts STARTING_SEQUENCE mutation generators. "
                    f"Move {generator.__class__.__name__} to a prior optimizer stage."
                )
            for segment in generator.segments:
                previous = generator_by_segment.get(id(segment))
                if previous is not None:
                    label = segment.label or "unlabeled"
                    raise ValueError(
                        f"GeneticAlgorithmOptimizer received multiple mutation generators for segment {label!r}: "
                        f"{previous.__class__.__name__} and {generator.__class__.__name__}. "
                        "Use at most one mutation generator per segment."
                    )
                generator_by_segment[id(segment)] = generator

    def _variable_segment_ids(self) -> set[int]:
        return {id(segment) for generator in self.generators for segment in generator.segments}

    def _crossover_positions_by_segment(self) -> dict[int, set[int] | None]:
        positions_by_segment: dict[int, set[int] | None] = {
            id(segment): None for generator in self.generators for segment in generator.segments
        }
        if self.config.crossover_positions is None:
            if self.config.crossover_excluded_positions is None:
                return positions_by_segment
            segment_by_label = self._unique_segment_by_label()
            for label, positions in self.config.crossover_excluded_positions.items():
                segment = segment_by_label[label]
                excluded = self._resolve_crossover_indices(segment, positions)
                positions_by_segment[id(segment)] = set(range(segment.sequence_length)) - excluded
            return positions_by_segment

        segment_by_label = self._unique_segment_by_label()
        for label, positions in self.config.crossover_positions.items():
            segment = segment_by_label[label]
            included = self._resolve_crossover_indices(segment, positions)
            if self.config.crossover_excluded_positions and label in self.config.crossover_excluded_positions:
                included -= self._resolve_crossover_indices(segment, self.config.crossover_excluded_positions[label])
            positions_by_segment[id(segment)] = included
        return positions_by_segment

    def _validate_crossover_positions(self) -> None:
        if self.config.crossover_positions is None and self.config.crossover_excluded_positions is None:
            return

        segment_by_label = self._unique_segment_by_label()
        configured_labels = set(self.config.crossover_positions or {}) | set(
            self.config.crossover_excluded_positions or {}
        )
        unknown_labels = sorted(configured_labels - set(segment_by_label))
        if unknown_labels:
            available = sorted(segment_by_label)
            field_name = (
                "crossover_positions"
                if self.config.crossover_positions and set(self.config.crossover_positions) & set(unknown_labels)
                else "crossover_excluded_positions"
            )
            raise ValueError(
                f"{field_name} contains unknown segment labels {unknown_labels}. Available segment labels: {available}."
            )
        for label, positions in (self.config.crossover_positions or {}).items():
            self._resolve_crossover_indices(segment_by_label[label], positions)
        for label, positions in (self.config.crossover_excluded_positions or {}).items():
            self._resolve_crossover_indices(segment_by_label[label], positions)

    def _unique_segment_by_label(self) -> dict[str, Segment]:
        labels: dict[str, Segment] = {}
        duplicates: set[str] = set()
        for segment in self.segments:
            label = segment.label or "unlabeled"
            if label in labels:
                duplicates.add(label)
            else:
                labels[label] = segment
        if duplicates:
            raise ValueError(
                f"crossover_positions requires globally unique segment labels; duplicates: {sorted(duplicates)}."
            )
        return labels

    @staticmethod
    def _resolve_crossover_indices(segment: Segment, positions: list[int]) -> set[int]:
        indices = set(positions)
        out_of_bounds = sorted(idx for idx in indices if idx < 0 or idx >= segment.sequence_length)
        if out_of_bounds:
            raise ValueError(
                f"crossover_positions for segment {segment.label or 'unlabeled'!r} contains "
                f"out-of-bounds indices {out_of_bounds} for length {segment.sequence_length}."
            )
        return indices

    def _select_next_population(
        self,
        parent_sequences: list[list[Sequence]],
        parent_energies: list[float],
        child_sequences: list[list[Sequence]],
        child_energies: list[float],
    ) -> None:
        if self.config.survivor_selection != "energy":
            self._select_next_population_nsga2(parent_sequences, parent_energies, child_sequences, child_energies)
            return

        if self.config.replacement == "generational":
            elite_count = min(self.population_size, round(self.config.elite_fraction * self.population_size))
            parent_ranked = sorted(range(len(parent_energies)), key=lambda idx: energy_sort_key(parent_energies[idx]))
            child_ranked = sorted(range(len(child_energies)), key=lambda idx: energy_sort_key(child_energies[idx]))
            selected = [("parent", idx) for idx in parent_ranked[:elite_count]]
            selected.extend(("child", idx) for idx in child_ranked[: self.population_size - len(selected)])
            if len(selected) < self.population_size:
                selected_parent_ids = {idx for source, idx in selected if source == "parent"}
                selected.extend(("parent", idx) for idx in parent_ranked if idx not in selected_parent_ids)
                selected = selected[: self.population_size]
        else:
            combined = [("parent", idx, energy) for idx, energy in enumerate(parent_energies)]
            combined.extend(("child", idx, energy) for idx, energy in enumerate(child_energies))
            selected = [
                (source, idx)
                for source, idx, _ in sorted(combined, key=lambda item: energy_sort_key(item[2]))[
                    : self.population_size
                ]
            ]

        next_by_segment: list[list[Sequence]] = [[] for _ in self.segments]
        next_energies: list[float] = []
        for source, idx in selected:
            sequences = parent_sequences if source == "parent" else child_sequences
            energies = parent_energies if source == "parent" else child_energies
            for seg_idx in range(len(self.segments)):
                next_by_segment[seg_idx].append(copy.deepcopy(sequences[seg_idx][idx]))
            next_energies.append(float(energies[idx]))

        self._set_proposal_population(next_by_segment)
        self._population_energies = next_energies
        self._proposal_outcomes = ["accepted"] * len(next_energies)
        self._proposal_energy_scores = list(next_energies)

    def _select_next_population_nsga2(
        self,
        parent_sequences: list[list[Sequence]],
        parent_energies: list[float],
        child_sequences: list[list[Sequence]],
        child_energies: list[float],
    ) -> None:
        """Select the next population with NSGA-II non-dominated sorting."""
        combined_by_segment = [
            [copy.deepcopy(seq) for seq in parent_segment + child_segment]
            for parent_segment, child_segment in zip(parent_sequences, child_sequences, strict=True)
        ]
        combined_energies = [float(energy) for energy in parent_energies + child_energies]
        objective_vectors = self._objective_vectors(combined_by_segment)
        violations = self._extract_violations(combined_by_segment)
        selected_indices = nsga2_select_survivors(objective_vectors, self.population_size, violations)

        next_by_segment: list[list[Sequence]] = [[] for _ in self.segments]
        next_energies: list[float] = []
        next_objectives: list[list[float]] = []
        for idx in selected_indices:
            for seg_idx in range(len(self.segments)):
                next_by_segment[seg_idx].append(copy.deepcopy(combined_by_segment[seg_idx][idx]))
            next_energies.append(combined_energies[idx])
            next_objectives.append(list(objective_vectors[idx]))

        self._set_proposal_population(next_by_segment)
        self._population_energies = next_energies
        self._population_objectives = next_objectives
        self._population_violations = None if violations is None else [violations[idx] for idx in selected_indices]
        self._update_nsga2_population_state()
        self._proposal_outcomes = ["accepted"] * len(next_energies)
        self._proposal_energy_scores = list(next_energies)

    def _objective_vectors(self, population: list[list[Sequence]]) -> list[list[float]]:
        return extract_objective_vectors(population, list(self.segments), self.constraints, "GeneticAlgorithmOptimizer")

    def _extract_violations(self, population: list[list[Sequence]]) -> list[float] | None:
        """Return per-proposal total filter threshold miss, or None unless using nsga2-constrained."""
        if self.config.survivor_selection != "nsga2-constrained" or not population:
            return None
        violations: list[float] = []
        for proposal_idx in range(len(population[0])):
            total = 0.0
            for constraint in self.constraints:
                if constraint.threshold is None:
                    continue
                sequence = metadata_sequence_for_constraint(population, list(self.segments), constraint, proposal_idx)
                score = sequence._constraints_metadata.get(constraint.label, {}).get("score")
                # Unevaluated or non-finite filters count as maximally infeasible.
                miss = (
                    math.inf
                    if score is None or not math.isfinite(float(score))
                    else float(score) - constraint.threshold
                )
                total += max(0.0, miss)
            violations.append(total)
        return violations

    def _update_nsga2_population_state(self) -> None:
        fronts = non_dominated_sort(self._population_objectives, self._population_violations)
        rank_by_index: dict[int, int] = {}
        crowding_by_index: dict[int, float] = {}
        for rank, front in enumerate(fronts):
            rank_by_index.update(dict.fromkeys(front, rank))
            crowding_by_index.update(crowding_distance(self._population_objectives, front))
        self._population_nsga2_ranks = [
            rank_by_index.get(idx, math.inf) for idx in range(len(self._population_objectives))
        ]
        self._population_nsga2_crowding = [
            crowding_by_index.get(idx, 0.0) for idx in range(len(self._population_objectives))
        ]

    def _write_results_from_population(self) -> None:
        if self.num_results is None:
            raise RuntimeError("num_results must be resolved before writing GA results.")
        nsga2 = self.config.survivor_selection != "energy" and bool(self._population_objectives)
        if nsga2:
            ranked = nsga2_ranked_indices(
                self._population_objectives, self._population_energies, self._population_violations
            )
        else:
            ranked = sorted(
                range(len(self._population_energies)), key=lambda idx: energy_sort_key(self._population_energies[idx])
            )
        population = [segment.proposal_sequences for segment in self.segments]
        if self.config.unique_results:
            ranked = self._first_distinct(population, ranked)
        if self.config.diversity_clustering is not None:
            selected = self._best_per_cluster(
                population, ranked, self._population_energies, self.num_results, self.config.diversity_clustering
            )
        else:
            selected = ranked[: self.num_results]
        for segment in self.segments:
            segment.result_sequences = [copy.deepcopy(segment.proposal_sequences[idx]) for idx in selected]
            for seq, idx in zip(segment.result_sequences, selected, strict=True):
                if nsga2:
                    seq._metadata.setdefault("genetic_algorithm", {}).update(
                        pareto_rank=int(self._population_nsga2_ranks[idx]) + 1,
                        crowding_distance=self._population_nsga2_crowding[idx],
                    )
                else:
                    # Drop a rank inherited from an earlier NSGA-II stage, which this population's ranking no longer backs.
                    for key in ("pareto_rank", "crowding_distance"):
                        seq._metadata.get("genetic_algorithm", {}).pop(key, None)
        self.energy_scores = [float(self._population_energies[idx]) for idx in selected]

    def _save_ga_snapshot(self, generation: int) -> None:
        self._save_progress_snapshot(
            time_step=generation,
            optimizer_metadata={
                "type": "genetic-algorithm",
                "generation": generation,
                "num_generations": self.num_steps,
                "population_size": self.population_size,
                "offspring_per_generation": self.offspring_per_generation,
                "num_results": self.num_results,
                "survivor_selection": self.config.survivor_selection,
                "best_population_energy": min(self._population_energies) if self._population_energies else None,
                "mean_population_energy": float(np.mean(self._population_energies))
                if self._population_energies
                else None,
            },
        )

    def _log_ga_progress(self, generation: int) -> None:
        logger.info("Generation %d/%d", generation, self.num_steps)
        filter_summary = self._format_filter_summary()
        if filter_summary is not None:
            logger.info("  filters: %s", filter_summary)
        logger.info("  energy:  %s", self._format_energy_summary())
        if self.custom_logging:
            self.custom_logging(generation, self.segments)
