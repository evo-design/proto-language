"""Surrogate-assisted optimizer that spends real constraint calls only on promising candidates.

Provides the ``surrogate`` optimization strategy for expensive scorers. Each round the
generators propose ``candidates_per_round`` candidates from the current results, a cheap
surrogate (a bootstrapped ensemble of ridge regressions on per-segment one-hot features)
predicts each candidate's energy with uncertainty, and only the ``evaluations_per_round``
not-yet-scored candidates with the lowest lower confidence bound (``mean - beta * std``,
exact ties broken at random) are scored with the real constraints. The surrogate is refit on
all scored data, including the starting results. Filter-rejected candidates train it with a
target ``INFEASIBLE_MARGIN`` finite-energy ranges above the worst finite energy, so it learns to
avoid infeasible regions whatever the energy scale. Without any finite energy yet, a round
scores a random subset. The top ``num_results`` by real energy are kept, with ties going to the
current results, so a rejected (``inf``-energy) candidate never replaces a current result:
rejected or unscored starting results stay, per the worst-score contract, until passing
candidates displace them.

Examples:
    >>> from proto_language.constraint import gc_content_constraint
    >>> from proto_language.core import Constraint, Construct, Program, Segment
    >>> from proto_language.generator import RandomNucleotideGenerator, RandomNucleotideGeneratorConfig
    >>> from proto_language.optimizer import SurrogateOptimizer, SurrogateOptimizerConfig
    >>> seg = Segment(length=20, sequence_type="dna")
    >>> gen = RandomNucleotideGenerator(RandomNucleotideGeneratorConfig())
    >>> gen.assign(seg)
    >>> gc = Constraint(inputs=[seg], function=gc_content_constraint, function_config={"min_gc": 80, "max_gc": 90})
    >>> optimizer = SurrogateOptimizer(
    ...     constructs=[Construct([seg])],
    ...     generators=[gen],
    ...     constraints=[gc],
    ...     config=SurrogateOptimizerConfig(num_rounds=5, candidates_per_round=200, evaluations_per_round=10),
    ... )
    >>> Program(optimizers=[optimizer], num_results=1).run()
"""

import copy
import logging
import math
from collections.abc import Callable
from typing import Any, final

import numpy as np
from proto_tools import Mmseqs2ClusteringConfig
from pydantic import model_validator

from proto_language.core import Constraint, Construct, Generator, Optimizer
from proto_language.optimizer.optimizer_registry import optimizer
from proto_language.utils.base import ConfigField, PlateauStopConfig
from proto_language.utils.sequence_matrices import one_hot_matrix

logger = logging.getLogger(__name__)

ENSEMBLE_SIZE = 5
"""Number of bootstrapped ridge models used to estimate surrogate uncertainty."""
RIDGE_ALPHA = 1.0
"""L2 regularization strength of each ridge model in the surrogate."""
INFEASIBLE_MARGIN = 1.0
"""Training target of filter-rejected candidates above the worst finite energy, in finite-energy ranges."""


def _ensemble_predict(
    x_train: np.ndarray, y_train: np.ndarray, x_query: np.ndarray, size: int, alpha: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Fit a bootstrapped ridge ensemble (dual closed form) and return prediction mean and std."""
    preds = []
    for _ in range(size):
        idx = rng.integers(0, len(y_train), len(y_train))
        x, y = x_train[idx], y_train[idx]
        offset = y.mean()
        dual = np.linalg.solve(x @ x.T + alpha * np.eye(len(y)), y - offset)
        preds.append(x_query @ (x.T @ dual) + offset)
    stacked = np.stack(preds)
    return stacked.mean(axis=0), stacked.std(axis=0)


class SurrogateOptimizerConfig(PlateauStopConfig):
    """Configuration object for SurrogateOptimizer.

    Attributes:
        num_rounds (int): Number of propose-predict-score rounds.
        candidates_per_round (int): Candidates proposed by the generators each round.
        evaluations_per_round (int): Maximum new candidates scored with the real constraints each round.
        num_results (int | None): Number of best sequences kept. Overrides program-level
            ``num_results`` if set.
        beta (float): Exploration weight in the lower confidence bound ``mean - beta * std``.
        unique_results (bool): Keep at most one copy of each candidate (compared by its sequence in every
            segment) among the results, so fewer than ``num_results`` when too few distinct ones exist.
        diversity_clustering (Mmseqs2ClusteringConfig | None): Each round, cluster the current results
            plus the newly scored candidates with ``mmseqs2-clustering`` over the segments that vary and
            keep the best of each cluster, filling any remaining slots with the next best. Set
            ``min_seq_id`` to the identity at which results count as near-duplicates (the wrapper
            default 0.6 groups whole families). None (default) disables it.
        tracking_interval (int): Number of steps between progress snapshots.
        track_proposals (bool): Whether to record proposal sequences alongside accepted results.
        checkpoint_interval (int | None): Must stay None; this optimizer refuses mid-stage checkpoints.
        plateau_patience (int | None): Non-improving iterations before stopping (the first sets the baseline); None disables it.
        plateau_min_delta (float): Minimum decrease of the best energy that counts as improvement.
    """

    num_rounds: int = ConfigField(
        ge=1,
        title="Number of Rounds",
        description="Propose-predict-score rounds; each scores up to evaluations_per_round candidates.",
    )
    candidates_per_round: int = ConfigField(
        default=100,
        ge=1,
        title="Candidates Per Round",
        description="Candidates proposed by the generators each round and ranked by the surrogate.",
    )
    evaluations_per_round: int = ConfigField(
        default=10,
        ge=1,
        title="Evaluations Per Round",
        description="Maximum new candidates scored with the real constraints each round; must be <= candidates.",
    )
    num_results: int | None = ConfigField(
        default=None,
        ge=1,
        title="Design Candidates",
        description="Number of best sequences kept by real energy. Overrides program count.",
    )
    beta: float = ConfigField(
        default=1.0,
        ge=0.0,
        title="Exploration Weight",
        description="Weight on surrogate std in the lower confidence bound mean - beta * std.",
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
    def validate_cross_field_constraints(self) -> "SurrogateOptimizerConfig":
        """Validate cross-field constraints."""
        if self.evaluations_per_round > self.candidates_per_round:
            raise ValueError(
                f"evaluations_per_round ({self.evaluations_per_round}) must be <= "
                f"candidates_per_round ({self.candidates_per_round})"
            )
        return self


@optimizer(
    key="surrogate",
    label="Surrogate Optimizer",
    config=SurrogateOptimizerConfig,
    description="Surrogate-assisted search for expensive scorers: generators propose a large candidate pool each round, a bootstrapped ridge-regression ensemble ranks candidates by lower confidence bound, and only the most promising few are scored with the real constraints.",
    required_constraint_mode="discrete",
    tools_called=["mmseqs2-clustering"],
)
@final
class SurrogateOptimizer(Optimizer):
    """Surrogate-assisted optimizer that limits real constraint evaluations per round.

    Attributes:
        num_rounds: Number of propose-predict-score rounds.
        evaluations_per_round: Maximum new candidates scored with the real constraints each round.

    Examples:
        >>> config = SurrogateOptimizerConfig(num_rounds=10, candidates_per_round=500, evaluations_per_round=20)
        >>> opt = SurrogateOptimizer(constructs=[construct], generators=[gen], constraints=[c], config=config)
        >>> opt.run()
    """

    _supports_early_stop = True

    config_class = SurrogateOptimizerConfig
    config: SurrogateOptimizerConfig
    _mid_stage_checkpoint_refusal = "its scored training set and NumPy RNG live inside run()"

    def __init__(
        self,
        constructs: list[Construct],
        generators: list[Generator],
        constraints: list[Constraint],
        config: SurrogateOptimizerConfig,
        custom_logging: Callable[..., Any] | None = None,
        clear_tool_cache: int | bool | list[str] = 100 * 1024 * 1024,
    ) -> None:
        """Initialize the Surrogate Optimizer.

        Args:
            constructs (list[Construct]): List of Construct objects to optimize.
            generators (list[Generator]): List of Generator objects that propose candidates.
            constraints (list[Constraint]): List of Constraint objects for evaluation.
            config (SurrogateOptimizerConfig): Configuration object containing algorithm parameters.
            custom_logging (Callable[..., Any] | None): Optional callback called at tracked rounds.
            clear_tool_cache (int | bool | list[str]): (int) Maximum size of cache in bytes, defaults to 100 MB.
                              (bool) Whether to clear the tool cache on each iteration.
                              (List[str]) Restrict clearing cache to a list of tool names.
        """
        self.config = config
        super().__init__(
            constructs=constructs,
            generators=generators,
            constraints=constraints,
            num_results=config.num_results,
            num_proposals=config.candidates_per_round,
            clear_tool_cache=clear_tool_cache,
            custom_logging=custom_logging,
            verbose=config.verbose,
            tracking_interval=config.tracking_interval,
            track_proposals=config.track_proposals,
            seed=config.seed,
        )
        self.num_rounds: int = config.num_rounds
        self.evaluations_per_round: int = config.evaluations_per_round
        # Per-segment one-hot cache keyed by sequence string, so each design is encoded once per run.
        self._one_hot_cache: list[dict[str, np.ndarray]] = [{} for _ in self.segments]

    def run(self) -> None:
        """Run surrogate-assisted rounds, updating ``result_sequences`` with the best scored candidates."""
        self._prepare_run()
        assert self.num_results is not None  # noqa: S101 -- mypy type narrowing
        assert self.num_proposals is not None  # noqa: S101 -- mypy type narrowing
        np_rng = np.random.default_rng(self.seed)
        self._one_hot_cache = [{} for _ in self.segments]
        scored_seqs: list[tuple[str, ...]] = []
        scored_energies: list[float] = []
        result_energies = [float("inf")] * self.num_results
        # Score the starting results once so handed-over designs keep their real energy.
        if all(seq.sequence for segment in self.segments for seq in segment.result_sequences):
            for segment in self.segments:
                segment.proposal_sequences = copy.deepcopy(segment.result_sequences)
            self._score_distinct_proposals()
            # The scored copies carry this stage's constraint metadata (shared with duplicates).
            for segment in self.segments:
                segment.result_sequences = list(segment.proposal_sequences)
            result_energies = list(self.energy_scores)
            energy_of = dict(zip(self._proposal_strings(), result_energies, strict=True))
            scored_seqs, scored_energies = list(energy_of), list(energy_of.values())
        self.energy_scores = list(result_energies)
        self._save_progress_snapshot(time_step=0, optimizer_metadata=self._metadata(0))

        for round_idx in range(1, self.num_rounds + 1):
            for segment in self.segments:
                results = segment.result_sequences
                segment.proposal_sequences = [
                    copy.deepcopy(results[i % len(results)]) for i in range(self.num_proposals)
                ]
            for generator in self.generators:
                generator.sample()

            candidates = self._proposal_strings()
            seen = set(scored_seqs)
            novel: list[int] = []
            for i, c in enumerate(candidates):
                if c not in seen:
                    seen.add(c)
                    novel.append(i)
            finite = [e for e in scored_energies if math.isfinite(e)]
            chosen: list[int] = []
            if not novel:
                pass
            elif finite:
                # Scaling by the range keeps the ranking unchanged when energies are shifted or rescaled. With
                # a single distinct finite energy the ranking does not depend on the offset, so any value works.
                span = max(finite) - min(finite)
                infeasible = max(finite) + INFEASIBLE_MARGIN * (span if span > 0 else 1.0)
                targets = np.array([e if math.isfinite(e) else infeasible for e in scored_energies])
                features = self._features(scored_seqs + [candidates[i] for i in novel])
                mean, std = _ensemble_predict(
                    features[: len(scored_seqs)],
                    targets,
                    features[len(scored_seqs) :],
                    ENSEMBLE_SIZE,
                    RIDGE_ALPHA,
                    np_rng,
                )
                # Primary key LCB; a random secondary key breaks exact ties (e.g. a collapsed ensemble).
                ranked = np.lexsort((np_rng.random(len(novel)), mean - self.config.beta * std))
                chosen = [novel[j] for j in ranked[: self.evaluations_per_round]]
            else:
                chosen = list(np_rng.choice(novel, min(self.evaluations_per_round, len(novel)), replace=False))

            for segment in self.segments:
                segment.proposal_sequences = [segment.proposal_sequences[i] for i in chosen]
            if chosen:
                self.score_energy()
            else:
                self.energy_scores, self._proposal_outcomes = [], []
            scored_seqs.extend(candidates[i] for i in chosen)
            scored_energies.extend(self.energy_scores)

            # Keep the best num_results across current results and newly scored candidates.
            num_current = len(result_energies)
            pool_energies = result_energies + self.energy_scores
            order = sorted(range(len(pool_energies)), key=lambda i: pool_energies[i])
            merged = [segment.result_sequences + segment.proposal_sequences for segment in self.segments]
            if self.config.unique_results:
                order = self._first_distinct(merged, order)
            if self.config.diversity_clustering is not None:
                order = self._best_per_cluster(
                    merged, order, pool_energies, self.num_results, self.config.diversity_clustering
                )
            else:
                order = order[: self.num_results]
            for segment, pool in zip(self.segments, merged, strict=True):
                segment.result_sequences = [copy.deepcopy(pool[i]) for i in order]
            result_energies = [pool_energies[i] for i in order]
            self.energy_scores = list(result_energies)

            stop = round_idx < self.num_rounds and self._should_stop()  # The last round is a full finish
            if round_idx % self.tracking_interval == 0 or round_idx == self.num_rounds or stop:
                self._save_progress_snapshot(time_step=round_idx, optimizer_metadata=self._metadata(round_idx))
                logger.info(
                    f"Round {round_idx}/{self.num_rounds}: {len(chosen)} scored, "
                    f"{sum(1 for i in order if i >= num_current)} new results, energy: {self._format_energy_summary()}"
                )
                if self.custom_logging:
                    self.custom_logging(round_idx, self.segments)
            if stop:
                break

    def _proposal_strings(self) -> list[tuple[str, ...]]:
        """Return each proposal's sequence strings, one per segment."""
        return list(zip(*([p.sequence for p in s.proposal_sequences] for s in self.segments), strict=True))

    def _features(self, designs: list[tuple[str, ...]]) -> np.ndarray:
        """One-hot encode each segment over its vocab, padded to a shared per-segment width, and concatenate."""
        blocks = []
        for seg_idx, segment in enumerate(self.segments):
            vocab = segment.ordered_vocab()
            cache = self._one_hot_cache[seg_idx]
            width = max([segment.sequence_length, *(len(d[seg_idx]) for d in designs)])
            block = np.zeros((len(designs), width, len(vocab)))
            for row, design in enumerate(designs):
                seq = design[seg_idx]
                if seq not in cache:
                    cache[seq] = one_hot_matrix(seq, vocab)
                block[row, : len(seq)] = cache[seq]
            blocks.append(block.reshape(len(designs), -1))
        return np.concatenate(blocks, axis=1)

    def _metadata(self, round_idx: int) -> dict[str, Any]:
        """Build snapshot metadata for a round."""
        return {
            "type": "surrogate",
            "round": round_idx,
            "num_rounds": self.num_rounds,
            "num_results": self.num_results,
            "evaluations_per_round": self.evaluations_per_round,
        }
