"""MAP-Elites quality-diversity optimizer for diverse design panels.

Provides the ``map-elites`` optimization strategy. One or two scoring constraints are
named as descriptors; their normalized scores are binned into a grid of cells and do
not count toward fitness. Fitness is the summed energy of the remaining scoring
constraints, and filters still reject. Each iteration mutates randomly chosen elites
with the stage's generators and keeps, per cell, the lowest-energy candidate. The run
returns the best elites across cells, so the panel spans different descriptor regions.

Examples:
    >>> config = MAPElitesOptimizerConfig(num_iterations=10, descriptor_constraints=["gc"])
    >>> config.bins_per_descriptor
    10
"""

import copy
import logging
import math
from collections.abc import Callable
from typing import Any, final

from proto_language.core import Constraint, Construct, Generator, Optimizer, Sequence
from proto_language.optimizer.optimizer_registry import optimizer
from proto_language.utils.base import BaseOptimizerConfig, ConfigField

logger = logging.getLogger(__name__)


class MAPElitesOptimizerConfig(BaseOptimizerConfig):
    """Configuration for the MAP-Elites optimizer.

    Attributes:
        num_iterations (int): Number of mutate-score-insert iterations.
        descriptor_constraints (list[str]): One or two scoring constraint labels defining the grid.
        bins_per_descriptor (int): Number of bins per descriptor over the [0, 1] score range.
        batch_size (int): Number of children mutated from random elites per iteration.
        num_results (int | None): Number of elites to return; overrides program count.
        tracking_interval (int): Number of steps between progress snapshots.
        track_proposals (bool): Whether to record proposal sequences alongside accepted results.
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
    batch_size: int = ConfigField(
        default=16,
        ge=1,
        title="Batch Size",
        description="Children mutated from randomly chosen elites per iteration.",
    )
    num_results: int | None = ConfigField(
        default=None,
        ge=1,
        title="Design Candidates",
        description="Number of best elites (one per cell) to return. Overrides program count.",
    )


Cell = tuple[int, ...]
Elite = tuple[list[Sequence], float]


@optimizer(
    key="map-elites",
    label="MAP-Elites Optimizer",
    config=MAPElitesOptimizerConfig,
    description="Quality-diversity search: bins designs by one or two descriptor constraint scores and keeps the lowest-energy design per cell, returning a diverse panel of elites instead of near-duplicates.",
)
@final
class MAPElitesOptimizer(Optimizer):
    """MAP-Elites optimizer keeping one lowest-energy elite per descriptor cell.

    Attributes:
        num_steps: Number of iterations.
        archive: Mapping from descriptor cell to (per-segment sequences, fitness energy).

    Examples:
        >>> config = MAPElitesOptimizerConfig(num_iterations=50, descriptor_constraints=["gc"], num_results=4)
        >>> opt = MAPElitesOptimizer(constructs=[construct], generators=[gen], constraints=[gc, fold], config=config)
        >>> opt.run()
    """

    config_class = MAPElitesOptimizerConfig
    config: MAPElitesOptimizerConfig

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
            ValueError: If a descriptor label is unknown, names a filter, or has zero weight.
        """
        self.config = config
        super().__init__(
            constructs=constructs,
            generators=generators,
            constraints=constraints,
            num_results=config.num_results,
            num_proposals=config.batch_size,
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
            if by_label[label].weight == 0:
                raise ValueError(f"Descriptor constraint {label!r} must have a nonzero weight")
            self._descriptors.append(by_label[label])
        self.archive: dict[Cell, Elite] = {}

    def run(self) -> None:
        """Seed the archive from the starting pool, then iterate mutate-score-insert."""
        self._prepare_run()
        self.archive = {}
        # Skip scoring a length-only (empty) starting pool.
        if all(seq.sequence for segment in self.segments for seq in segment.proposal_sequences):
            self._score_and_insert()
        self._save_snapshot(0)
        for step in range(1, self.num_steps + 1):
            if self.archive:
                elites = list(self.archive.values())
                parents = [self._rng.choice(elites) for _ in range(self.config.batch_size)]
                for seg_idx, segment in enumerate(self.segments):
                    segment.proposal_sequences = [copy.deepcopy(seqs[seg_idx]) for seqs, _ in parents]
            self._rng.choice(self.generators).sample()
            self._score_and_insert()
            if step % self.tracking_interval == 0 or step == self.num_steps:
                self._save_snapshot(step)
                logger.info(
                    f"Iteration {step}/{self.num_steps}: {len(self.archive)} cells, energy {self._format_energy_summary()}"
                )
                if self.custom_logging:
                    self.custom_logging(step, self.segments)

    def _score_and_insert(self) -> None:
        """Score the proposal pool and place each accepted proposal in its descriptor cell.

        Raises:
            RuntimeError: If descriptor scores are unavailable (scorers were grouped by the compiler).
            ValueError: If a descriptor score falls outside [0, 1].
        """
        self.score_energy()
        weighted_scores = []
        for constraint in self._descriptors:
            if constraint.label not in self._last_constraint_scores:
                raise RuntimeError(f"No per-constraint scores for descriptor {constraint.label!r}")
            weighted_scores.append(self._last_constraint_scores[constraint.label])
        bins = self.config.bins_per_descriptor
        for i, outcome in enumerate(self._proposal_outcomes):
            if outcome != "accepted":
                continue
            cell: list[int] = []
            fitness = self.energy_scores[i]
            for constraint, weighted in zip(self._descriptors, weighted_scores, strict=True):
                fitness -= weighted[i]
                score = weighted[i] / constraint.weight
                # Tolerance absorbs rounding from undoing the weight.
                if not -1e-9 <= score <= 1 + 1e-9:
                    raise ValueError(f"Descriptor {constraint.label!r} score {score} is outside [0, 1]")
                cell.append(min(int(max(score, 0.0) * bins), bins - 1))
            self._insert(tuple(cell), [copy.deepcopy(s.proposal_sequences[i]) for s in self.segments], fitness)

    def _insert(self, cell: Cell, sequences: list[Sequence], fitness: float) -> None:
        """Place a candidate in ``cell`` if the cell is empty or its elite has higher energy.

        Args:
            cell (Cell): Descriptor bin indices.
            sequences (list[Sequence]): Candidate sequences, one per segment.
            fitness (float): Candidate energy excluding descriptor constraints.
        """
        if not math.isnan(fitness) and (cell not in self.archive or self.archive[cell][1] > fitness):
            self.archive[cell] = (sequences, fitness)

    def _save_snapshot(self, step: int) -> None:
        """Write the best elites (best energy first, padded by cycling) to results and snapshot."""
        assert self.num_results is not None  # noqa: S101 -- mypy type narrowing
        elites = sorted(self.archive.values(), key=lambda e: e[1])
        if elites:
            picked = [elites[i % len(elites)] for i in range(self.num_results)]
            for seg_idx, segment in enumerate(self.segments):
                segment.result_sequences = [copy.deepcopy(seqs[seg_idx]) for seqs, _ in picked]
            self.energy_scores = [energy for _, energy in picked]
        else:
            self.energy_scores = [float("inf")] * self.num_results
        self._save_progress_snapshot(
            time_step=step,
            optimizer_metadata={"type": "map-elites", "num_iterations": self.num_steps, "num_cells": len(self.archive)},
        )
