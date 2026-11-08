"""Surrogate-assisted optimizer that spends real constraint calls only on promising candidates.

Provides the ``surrogate`` optimization strategy for expensive scorers. Each round the
generators propose ``candidates_per_round`` candidates from the current results, a cheap
surrogate (a bootstrapped ensemble of ridge regressions on one-hot features of the joined
segment sequences) predicts each candidate's energy with uncertainty, and only the
``evaluations_per_round`` candidates with the lowest lower confidence bound
(``mean - beta * std``) are scored with the real constraints. The surrogate is refit on
all scored data (including the starting results, scored once up front) and the top ``num_results`` by real energy are kept. The first round has
no surrogate data if the starting results could not be scored, so it scores a random subset.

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
from pydantic import model_validator

from proto_language.core import Constraint, Construct, Generator, Optimizer
from proto_language.optimizer.optimizer_registry import optimizer
from proto_language.utils.base import BaseOptimizerConfig, ConfigField

logger = logging.getLogger(__name__)


def _one_hot(sequences: list[str], vocab: dict[str, int], length: int) -> np.ndarray:
    """Flattened one-hot features; positions past a sequence's end stay zero."""
    features = np.zeros((len(sequences), length, len(vocab)))
    for row, seq in enumerate(sequences):
        for pos, char in enumerate(seq[:length]):
            features[row, pos, vocab[char]] = 1.0
    return features.reshape(len(sequences), -1)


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


class SurrogateOptimizerConfig(BaseOptimizerConfig):
    """Configuration object for SurrogateOptimizer.

    Attributes:
        num_rounds (int): Number of propose-predict-score rounds.
        candidates_per_round (int): Candidates proposed by the generators each round.
        evaluations_per_round (int): Candidates scored with the real constraints each round.
        num_results (int | None): Number of best sequences kept. Overrides program-level
            ``num_results`` if set.
        beta (float): Exploration weight in the lower confidence bound ``mean - beta * std``.
        ensemble_size (int): Number of bootstrapped ridge models in the surrogate.
        ridge_alpha (float): L2 regularization strength of each ridge model.
        tracking_interval (int): Number of steps between progress snapshots.
        track_proposals (bool): Whether to record proposal sequences alongside accepted results.
    """

    num_rounds: int = ConfigField(
        ge=1,
        title="Number of Rounds",
        description="Propose-predict-score rounds; each scores evaluations_per_round candidates.",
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
        description="Candidates scored with the real constraints each round; must be <= candidates.",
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
    ensemble_size: int = ConfigField(
        default=5,
        ge=2,
        title="Ensemble Size",
        description="Number of bootstrapped ridge models used to estimate surrogate uncertainty.",
    )
    ridge_alpha: float = ConfigField(
        default=1.0,
        gt=0.0,
        title="Ridge Alpha",
        description="L2 regularization strength of each ridge model in the surrogate.",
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
)
@final
class SurrogateOptimizer(Optimizer):
    """Surrogate-assisted optimizer that limits real constraint evaluations per round.

    Attributes:
        num_rounds: Number of propose-predict-score rounds.
        evaluations_per_round: Candidates scored with the real constraints each round.

    Example:
        >>> config = SurrogateOptimizerConfig(num_rounds=10, candidates_per_round=500, evaluations_per_round=20)
        >>> opt = SurrogateOptimizer(constructs=[construct], generators=[gen], constraints=[c], config=config)
        >>> opt.run()
    """

    config_class = SurrogateOptimizerConfig
    config: SurrogateOptimizerConfig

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

    def run(self) -> None:
        """Run surrogate-assisted rounds, updating ``result_sequences`` with the best scored candidates."""
        self._prepare_run()
        assert self.num_results is not None  # noqa: S101 -- mypy type narrowing
        assert self.num_proposals is not None  # noqa: S101 -- mypy type narrowing
        np_rng = np.random.default_rng(self._rng.getrandbits(64))
        scored_seqs: list[str] = []
        scored_energies: list[float] = []
        result_energies = [float("inf")] * self.num_results
        # Score the starting results once so handed-over designs keep their real energy.
        if all(seq.sequence for segment in self.segments for seq in segment.result_sequences):
            for segment in self.segments:
                segment.proposal_sequences = segment.result_sequences
            self.score_energy()
            scored_seqs = self._joined_proposals()
            scored_energies = list(self.energy_scores)
            result_energies = list(self.energy_scores)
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

            candidates = self._joined_proposals()
            finite = [i for i, e in enumerate(scored_energies) if math.isfinite(e)]
            if finite:
                train = [scored_seqs[i] for i in finite]
                vocab = {c: i for i, c in enumerate(sorted(set("".join(train + candidates))))}
                length = max(len(s) for s in train + candidates)
                mean, std = _ensemble_predict(
                    _one_hot(train, vocab, length),
                    np.array([scored_energies[i] for i in finite]),
                    _one_hot(candidates, vocab, length),
                    self.config.ensemble_size,
                    self.config.ridge_alpha,
                    np_rng,
                )
                chosen = np.argsort(mean - self.config.beta * std, kind="stable")[: self.evaluations_per_round]
            else:
                chosen = np_rng.choice(self.num_proposals, self.evaluations_per_round, replace=False)

            for segment in self.segments:
                segment.proposal_sequences = [segment.proposal_sequences[i] for i in chosen]
            self.score_energy()
            scored_seqs.extend(candidates[i] for i in chosen)
            scored_energies.extend(self.energy_scores)

            # Keep the best num_results across current results and newly scored candidates.
            pool_energies = result_energies + self.energy_scores
            order = sorted(range(len(pool_energies)), key=lambda i: pool_energies[i])[: self.num_results]
            for segment in self.segments:
                merged = segment.result_sequences + segment.proposal_sequences
                segment.result_sequences = [copy.deepcopy(merged[i]) for i in order]
            result_energies = [pool_energies[i] for i in order]
            self.energy_scores = list(result_energies)

            if round_idx % self.tracking_interval == 0 or round_idx == self.num_rounds:
                self._save_progress_snapshot(time_step=round_idx, optimizer_metadata=self._metadata(round_idx))
                logger.info(
                    f"Round {round_idx}/{self.num_rounds}: {len(chosen)} scored, "
                    f"{sum(1 for i in order if i >= self.num_results)} new results, energy: {self._format_energy_summary()}"
                )
                if self.custom_logging:
                    self.custom_logging(round_idx, self.segments)

    def _joined_proposals(self) -> list[str]:
        """Return each proposal's segment sequences concatenated across all segments."""
        return [
            "".join(seqs)
            for seqs in zip(*([p.sequence for p in s.proposal_sequences] for s in self.segments), strict=True)
        ]

    def _metadata(self, round_idx: int) -> dict[str, Any]:
        """Build snapshot metadata for a round."""
        return {
            "type": "surrogate",
            "round": round_idx,
            "num_rounds": self.num_rounds,
            "num_results": self.num_results,
            "evaluations_per_round": self.evaluations_per_round,
        }
