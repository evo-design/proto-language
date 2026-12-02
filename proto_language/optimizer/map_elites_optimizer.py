"""MAP-Elites quality-diversity optimizer for diverse design panels.

Provides the ``map-elites`` optimization strategy. One or two scoring constraints are
named as descriptors; their normalized scores are binned into a grid of cells and do
not count toward fitness. Fitness is the sum of the remaining scoring constraints'
weighted scores, and filters still reject; a descriptor may carry weight 0. Each iteration
mutates randomly chosen elites with the stage's generators and keeps, per cell, the
lowest-energy candidate. The run returns up to ``num_results`` distinct elites chosen by
farthest-point sampling over cell coordinates (starting from the best elite), so the
panel spans descriptor space; the final snapshot's ``optimizer_metadata["archive"]`` holds the full archive.

Two energies coexist: per-proposal energies (``energy_scores`` during scoring and the
history's proposal records) are the full weighted sum including descriptor terms, while
archive, result and snapshot energies are fitness, which excludes them.

Examples:
    >>> config = MAPElitesOptimizerConfig(num_iterations=10, descriptor_constraints=["gc"])
    >>> config.bins_per_descriptor  # 10
"""

import copy
import logging
import math
from collections.abc import Callable
from typing import Any, final

from proto_language.core import Constraint, Construct, Generator, Optimizer, Sequence
from proto_language.optimizer.optimizer_registry import optimizer
from proto_language.utils.base import ConfigField
from proto_language.utils.pareto import metadata_sequence_for_constraint
from proto_language.utils.scheduling import WeightScheduleConfig

logger = logging.getLogger(__name__)


class MAPElitesOptimizerConfig(WeightScheduleConfig):
    """Configuration for the MAP-Elites optimizer.

    Attributes:
        num_iterations (int): Number of mutate-score-insert iterations.
        descriptor_constraints (list[str]): One or two scoring constraint labels defining the grid.
        bins_per_descriptor (int): Number of bins per descriptor over the [0, 1] score range.
        offspring_per_iteration (int): Number of children mutated from random elites per iteration.
        num_results (int | None): Number of elites to return (fewer if the archive is smaller);
            overrides program count.
        tracking_interval (int): Number of steps between progress snapshots.
        track_proposals (bool): Whether to record proposal sequences alongside accepted results.
        checkpoint_interval (int | None): Must stay None; this optimizer refuses mid-stage checkpoints.
        plateau_patience (int | None): Non-improving iterations before stopping (the first sets the baseline); None disables it.
        plateau_min_delta (float): Minimum decrease of the best energy that counts as improvement.
        constraint_weight_schedules (list[ConstraintWeightSchedule] | None): Per-label weight schedules for
            fitness constraints, overriding ``Constraint.weight`` each iteration; the seeding pool is step 0.
    """

    num_iterations: int = ConfigField(
        ge=1,
        title="Iterations",
        description="Number of mutate-score-insert iterations.",
    )
    descriptor_constraints: list[str] = ConfigField(
        min_length=1,
        max_length=2,
        title="Descriptor Constraints",
        description="One or two scoring constraint labels whose scores define the grid; excluded from fitness.",
    )
    bins_per_descriptor: int = ConfigField(
        default=10,
        ge=1,
        title="Bins Per Descriptor",
        description="Number of bins per descriptor over the [0, 1] score range.",
    )
    offspring_per_iteration: int = ConfigField(
        default=16,
        ge=1,
        title="Offspring Per Iteration",
        description="Children mutated from randomly chosen elites per iteration.",
    )
    num_results: int | None = ConfigField(
        default=None,
        ge=1,
        title="Design Candidates",
        description="Number of elites (one per cell, spread over the grid) to return. Overrides program count.",
    )


Cell = tuple[int, ...]
Elite = tuple[list[Sequence], float, list[float]]


@optimizer(
    key="map-elites",
    label="MAP-Elites Optimizer",
    config=MAPElitesOptimizerConfig,
    description="Quality-diversity search: bins designs by one or two descriptor constraint scores and keeps the lowest-energy design per cell, returning a diverse panel of elites instead of near-duplicates.",
    required_constraint_mode="discrete",
)
@final
class MAPElitesOptimizer(Optimizer):
    """MAP-Elites optimizer keeping one lowest-energy elite per descriptor cell.

    Results are ``num_results`` elites spread over the grid by deterministic farthest-point
    sampling on cell coordinates, seeded with the best elite and ordered by energy. If the
    archive has fewer cells, only the distinct elites are returned (with a warning), as
    rejection sampling does; the next stage cycles them to fill its pool. The plateau stop
    tracks the best elite's fitness, so new cells filled without a better elite do not
    reset ``plateau_patience``.

    With ``constraint_weight_schedules`` (fitness constraints only; a descriptor does not count
    toward fitness), iteration ``t`` scores its offspring at the weights scheduled for ``t`` after
    shifting every elite's fitness to those weights from its recorded per-constraint scores, so
    each cell compares its elite and a newcomer under one set of weights.

    Attributes:
        num_steps: Number of iterations.
        archive: Mapping from descriptor cell to (per-segment sequences, fitness energy,
            normalized descriptor scores).

    Examples:
        >>> config = MAPElitesOptimizerConfig(num_iterations=50, descriptor_constraints=["gc"], num_results=4)
        >>> opt = MAPElitesOptimizer(constructs=[construct], generators=[gen], constraints=[gc, fold], config=config)
        >>> opt.run()
    """

    config_class = MAPElitesOptimizerConfig
    config: MAPElitesOptimizerConfig
    _mid_stage_checkpoint_refusal = "its descriptor archive is not serialized"
    _supports_early_stop = True

    def __init__(
        self,
        constructs: list[Construct],
        generators: list[Generator],
        constraints: list[Constraint],
        config: MAPElitesOptimizerConfig,
        custom_logging: Callable[..., Any] | None = None,
        clear_tool_cache: int | bool | list[str] = 100 * 1024 * 1024,
    ) -> None:
        """Initialize the MAP-Elites optimizer and validate descriptor labels.

        Args:
            constructs (list[Construct]): Constructs to optimize.
            generators (list[Generator]): Mutation generators applied to selected elites.
            constraints (list[Constraint]): Filter and scoring constraints, including descriptors.
            config (MAPElitesOptimizerConfig): Algorithm parameters.
            custom_logging (Callable[..., Any] | None): Optional callback called at tracked steps.
            clear_tool_cache (int | bool | list[str]): Tool cache size limit, clear flag, or tool names.

        Raises:
            ValueError: If a descriptor label is unknown, names a filter, or names a constraint
                that returns raw (not [0, 1]) scores, such as a perplexity constraint.
        """
        self.config = config
        super().__init__(
            constructs=constructs,
            generators=generators,
            constraints=constraints,
            num_results=config.num_results,
            num_proposals=config.offspring_per_iteration,
            clear_tool_cache=clear_tool_cache,
            custom_logging=custom_logging,
            verbose=config.verbose,
            tracking_interval=config.tracking_interval,
            track_proposals=config.track_proposals,
            seed=config.seed,
        )
        self.num_steps = config.num_iterations
        by_label = {c.label: c for c in self.constraints}
        self._descriptors: list[Constraint] = []
        for label in config.descriptor_constraints:
            if label not in by_label:
                raise ValueError(f"Unknown descriptor constraint {label!r}; available: {sorted(by_label)}")
            if by_label[label].threshold is not None:
                raise ValueError(
                    f"Descriptor constraint {label!r} is a filter; descriptors must be scoring constraints"
                )
            if getattr(by_label[label].function, "_constraint_allow_raw_scores", False):
                # Raw scores (e.g. perplexity NLL) are not bounded to [0, 1], so they cannot be binned.
                raise ValueError(
                    f"Descriptor constraint {label!r} returns raw scores; descriptors must score in [0, 1]"
                )
            self._descriptors.append(by_label[label])
        if scheduled := sorted(set(self._weight_schedules) & set(config.descriptor_constraints)):
            raise ValueError(f"Descriptor constraints {scheduled} do not count toward fitness; do not schedule them")
        self._fitness_constraints = [
            c for c in self.constraints if c.threshold is None and c.label not in config.descriptor_constraints
        ]
        if not self._fitness_constraints:
            logger.warning(
                "MAP-Elites has no scoring constraint outside the descriptors; every elite has fitness 0, "
                "so each cell keeps its first design."
            )
        self.archive: dict[Cell, Elite] = {}

    def run(self) -> None:
        """Seed the archive from the starting pool, then iterate mutate-score-insert."""
        self._prepare_run()
        self.archive = {}
        # Skip scoring a length-only (empty) starting pool.
        if all(seq.sequence for segment in self.segments for seq in segment.proposal_sequences):
            with self._scheduled_weights(0):
                self._score_and_insert()
        self._write_results()
        self._save_snapshot(0)
        for step in range(1, self.num_steps + 1):
            with self._scheduled_weights(step):
                self._reweight_archive(step)
                if self.archive:
                    elites = list(self.archive.values())
                    parents = [self._rng.choice(elites) for _ in range(self.config.offspring_per_iteration)]
                    for seg_idx, segment in enumerate(self.segments):
                        segment.proposal_sequences = [copy.deepcopy(seqs[seg_idx]) for seqs, _, _ in parents]
                self._rng.choice(self.generators).sample()
                self._score_and_insert()
                self._write_results()
            stop = step < self.num_steps and self._should_stop()  # The last iteration is a full finish
            if step % self.tracking_interval == 0 or step == self.num_steps or stop:
                self._save_snapshot(step)
                logger.info(
                    f"Iteration {step}/{self.num_steps}: {len(self.archive)} cells, energy {self._format_energy_summary()}"
                )
                if self.custom_logging:
                    self.custom_logging(step, self.segments)
            if stop:
                break

    def _reweight_archive(self, step: int) -> None:
        """Shift every elite's fitness to the constraint weights scheduled for ``step``.

        Args:
            step (int): Iteration whose weights the fitness should reflect.
        """
        if not self._weight_schedules or not self.archive:
            return
        cells = list(self.archive)
        population = [[self.archive[c][0][seg_idx] for c in cells] for seg_idx in range(len(self.segments))]
        fitness = self._reweight_energies(population, [self.archive[c][1] for c in cells], step)
        for cell, energy in zip(cells, fitness, strict=True):
            sequences, _, scores = self.archive[cell]
            self.archive[cell] = (sequences, energy, scores)

    def _score_and_insert(self) -> None:
        """Score the proposal pool and place each accepted proposal in its descriptor cell.

        Each distinct proposal is scored once and its results are copied to its duplicates.
        Descriptor and fitness scores are read from each proposal's constraint metadata,
        which is written even when the compiler groups scorers into one backend call.
        Fitness sums the weighted scores of the non-descriptor scoring constraints, at the
        scheduled weights when called inside ``_scheduled_weights``.

        Raises:
            ValueError: If a descriptor score falls outside [0, 1].
        """
        self._score_distinct_proposals()
        bins = self.config.bins_per_descriptor
        population = [s.proposal_sequences for s in self.segments]
        segments = list(self.segments)

        def score_of(constraint: Constraint, i: int) -> Any:
            sequence = metadata_sequence_for_constraint(population, segments, constraint, i)
            return sequence._constraints_metadata[constraint.label]["score"]

        for i, outcome in enumerate(self._proposal_outcomes):
            if outcome != "accepted":
                continue
            cell: list[int] = []
            scores: list[float] = []
            for constraint in self._descriptors:
                score = score_of(constraint, i)
                if score is None or not 0.0 <= score <= 1.0:
                    raise ValueError(f"Descriptor {constraint.label!r} score {score} is outside [0, 1]")
                scores.append(score)
                cell.append(min(int(score * bins), bins - 1))
            fitness = sum(score_of(c, i) * c.weight for c in self._fitness_constraints)
            sequences = [copy.deepcopy(pool[i]) for pool in population]
            self._insert(tuple(cell), sequences, float(fitness), scores)

    def _insert(self, cell: Cell, sequences: list[Sequence], fitness: float, descriptor_scores: list[float]) -> None:
        """Place a candidate in ``cell`` if the cell is empty or its elite has higher energy.

        Args:
            cell (Cell): Descriptor bin indices.
            sequences (list[Sequence]): Candidate sequences, one per segment.
            fitness (float): Candidate energy excluding descriptor constraints.
            descriptor_scores (list[float]): Normalized descriptor scores, one per descriptor.
        """
        if not math.isnan(fitness) and (cell not in self.archive or self.archive[cell][1] > fitness):
            self.archive[cell] = (sequences, fitness, descriptor_scores)

    def _select_cells(self, k: int) -> list[Cell]:
        """Pick ``k`` archive cells by farthest-point sampling, seeded with the best elite.

        Each pick maximizes the minimum squared distance to already-picked cells; ties go to
        lower energy, then lower cell index, so selection is deterministic.

        Args:
            k (int): Number of cells to pick; must not exceed the archive size.

        Returns:
            list[Cell]: Picked cells, sorted by elite energy.
        """
        ranked = sorted(self.archive, key=lambda c: (self.archive[c][1], c))
        picked = [ranked[0]]
        min_dist = {c: sum((a - b) ** 2 for a, b in zip(c, ranked[0], strict=True)) for c in ranked[1:]}
        while len(picked) < k:
            nxt = max(min_dist, key=lambda c: min_dist[c])  # max() keeps the first (best-ranked) tie
            picked.append(nxt)
            del min_dist[nxt]
            for c in min_dist:
                min_dist[c] = min(min_dist[c], sum((a - b) ** 2 for a, b in zip(c, nxt, strict=True)))
        return sorted(picked, key=lambda c: (self.archive[c][1], c))

    def _write_results(self) -> None:
        """Write the selected elites to results, or ``inf`` energies while the archive is empty."""
        assert self.num_results is not None  # noqa: S101 -- mypy type narrowing
        if self.archive:
            cells = self._select_cells(min(self.num_results, len(self.archive)))
            for seg_idx, segment in enumerate(self.segments):
                segment.result_sequences = [copy.deepcopy(self.archive[c][0][seg_idx]) for c in cells]
            self.energy_scores = [self.archive[c][1] for c in cells]
        else:
            self.energy_scores = [float("inf")] * self.num_results

    def _save_snapshot(self, step: int) -> None:
        """Save a snapshot of the written results, with the full archive on the final step or an early stop."""
        assert self.num_results is not None  # noqa: S101 -- mypy type narrowing
        metadata: dict[str, Any] = {
            "type": "map-elites",
            "num_iterations": self.num_steps,
            "num_cells": len(self.archive),
        }
        if step == self.num_steps or self._stop_reason is not None:
            if self.archive and len(self.archive) < self.num_results:
                logger.warning(
                    f"MAP-Elites archive has only {len(self.archive)}/{self.num_results} cells; "
                    "returning the distinct elites only."
                )
            labels = [d.label for d in self._descriptors]
            metadata["archive"] = [
                {
                    "cell": list(cell),
                    "sequences": [seq.sequence for seq in seqs],
                    "energy": energy,
                    "descriptor_scores": dict(zip(labels, scores, strict=True)),
                }
                for cell, (seqs, energy, scores) in sorted(self.archive.items())
            ]
        self._save_progress_snapshot(time_step=step, optimizer_metadata=metadata)
