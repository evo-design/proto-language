"""Separable CMA-ES optimizer for gradient-free logit search.

Provides ``CMAESOptimizer`` (registered under key ``"cma-es"``) and its
``CMAESOptimizerConfig``. The strategy treats the target ``Segment``'s ``(L, |vocab|)``
logits as a continuous search variable and runs separable (diagonal) CMA-ES on it:
each step samples ``population_size`` logit matrices per trajectory, decodes them through
the ``PositionWeightGenerator`` into discrete proposals, scores them with the stage's
(discrete) constraints, and updates the search distribution. Use it when the objective
has no gradient.

Examples:
    >>> CMAESOptimizerConfig(num_steps=20).population_size  # 16
"""

import copy
import logging
import math
from collections.abc import Callable
from typing import Any, final

import numpy as np

from proto_language.core import Constraint, Construct, Generator, Optimizer, Segment, Sequence
from proto_language.generator import PositionWeightGenerator
from proto_language.optimizer.optimizer_registry import optimizer
from proto_language.utils.base import ConfigField
from proto_language.utils.scheduling import WeightScheduleConfig
from proto_language.utils.sequence_matrices import (
    SequenceLogitBiasConfig,
    build_sequence_logit_bias_matrix_from_sequence,
)

logger = logging.getLogger(__name__)


def _recombination(energies: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pick the samples that update a trajectory and their recombination weights.

    The best ``len(weights)`` samples by energy are recombined with ``weights``. Samples that
    failed a filter have infinite energy; when fewer than ``len(weights)`` passed, only the
    passing ones are recombined, with the leading weights renormalized, so failed samples do
    not pull the mean toward rejected regions. With enough passing samples this is the
    standard selection.

    Args:
        energies (np.ndarray): One trajectory's sample energies, ``(lambda,)``.
        weights (np.ndarray): Recombination weights for the best ``mu`` samples, summing to 1.

    Returns:
        tuple[np.ndarray, np.ndarray]: Indices of the selected samples, best first, and their
            weights (summing to 1). Both are empty when no sample passed.
    """
    order = np.argsort(energies, kind="stable")
    selected = order[: min(len(weights), int(np.isfinite(energies).sum()))]
    if len(selected) == len(weights):
        return selected, weights  # Not renormalized, so the standard update is reproduced exactly
    if not len(selected):
        return selected, weights[:0]
    return selected, weights[: len(selected)] / weights[: len(selected)].sum()


class CMAESOptimizerConfig(WeightScheduleConfig):
    """Configuration for separable CMA-ES logit search.

    Attributes:
        num_steps (int): Number of CMA-ES generations.
        num_results (int | None): Independent trajectories; each yields its best decoded sequence.
        population_size (int): Logit samples per trajectory per generation (lambda).
        sigma0 (float): Initial global step size in logit units.
        tracking_interval (int): Number of steps between progress snapshots.
        track_proposals (bool): Whether to record proposal sequences alongside accepted results.
        checkpoint_interval (int | None): Must stay None; this optimizer refuses mid-stage checkpoints.
        plateau_patience (int | None): Non-improving iterations before stopping (the first sets the baseline); None disables it.
        plateau_min_delta (float): Minimum decrease of the best energy that counts as improvement.
        constraint_weight_schedules (list[ConstraintWeightSchedule] | None): Per-label weight schedules
            that override ``Constraint.weight`` each generation; the starting mean is scored at step 0.

    Note:
        The search dimension is ``n = L * |vocab|`` (about 4000 for a 200-residue protein),
        so with the default population the covariance and step-size learning rates are small
        and the search moves slowly. It suits short segments or modest budgets of expensive
        scorers; raise ``population_size`` for longer segments.
    """

    num_steps: int = ConfigField(
        ge=1,
        title="Number of Generations",
        description="Number of CMA-ES generations; each samples, scores, and updates the search distribution.",
    )
    num_results: int | None = ConfigField(
        default=None,
        ge=1,
        title="Design Candidates",
        description="Independent CMA-ES trajectories; each yields one candidate. Overrides program count.",
    )
    population_size: int = ConfigField(
        default=16,
        ge=2,
        title="Population Size",
        description="Logit samples per trajectory per generation (lambda).",
    )
    sigma0: float = ConfigField(
        default=1.0,
        gt=0.0,
        title="Initial Step Size",
        description="Initial global step size (standard deviation) in logit units.",
    )


@optimizer(
    key="cma-es",
    label="CMA-ES Optimizer",
    config=CMAESOptimizerConfig,
    description="Gradient-free evolution strategy: samples per-position residue logits from an adaptive diagonal Gaussian, decodes and scores each sample with the constraints, and moves the distribution toward the lowest-energy samples (separable CMA-ES).",
    compatible_generators=["position-weight"],
    required_constraint_mode="discrete",
    targets_single_segment=True,
)
@final
class CMAESOptimizer(Optimizer):
    """Separable (diagonal) CMA-ES over a single segment's logits.

    Each trajectory adapts a Gaussian mean, diagonal covariance and step size over the
    flattened ``(L, |vocab|)`` logits, starting from the target's logits (else its one-hot, else zeros).
    Samples are decoded by the ``PositionWeightGenerator`` and scored with ``score_energy``;
    the best half of each generation's passing samples updates the distribution. Results are each
    trajectory's best decoded sequence and energy, with the trajectory's current mean as
    ``logits``: the learned position-weight matrix, reusable by a later stage.

    With ``constraint_weight_schedules``, generation ``t`` scores its samples at the weights
    scheduled for ``t``; each generation's ranking uses one set of weights, and each trajectory's
    best-so-far energy is shifted to those weights from its recorded per-constraint scores before
    the generation's best is compared with it.

    Reference: Ros & Hansen (2008), "A Simple Modification in CMA-ES Achieving Linear
    Time and Space Complexity", PPSN X.

    Attributes:
        config (CMAESOptimizerConfig): Optimizer configuration.

    Examples:
        >>> optimizer = CMAESOptimizer(
        ...     target_segment=seg,
        ...     constructs=[Construct([seg])],
        ...     generators=[PositionWeightGenerator(PositionWeightGeneratorConfig())],
        ...     constraints=[gc],
        ...     config=CMAESOptimizerConfig(num_results=2, num_steps=50),
        ... )
        >>> optimizer.run()
    """

    _supports_early_stop = True

    config_class = CMAESOptimizerConfig
    config: CMAESOptimizerConfig
    _mid_stage_checkpoint_refusal = "its CMA mean, covariance, step sizes and NumPy RNG live inside run()"

    def __init__(
        self,
        target_segment: Segment,
        constructs: list[Construct],
        generators: list[Generator],
        constraints: list[Constraint],
        config: CMAESOptimizerConfig,
        custom_logging: Callable[..., Any] | None = None,
        clear_tool_cache: int | bool | list[str] = 100 * 1024 * 1024,
    ) -> None:
        """Initialize the CMA-ES optimizer.

        Args:
            target_segment (Segment): The Segment whose logits are searched.
            constructs (list[Construct]): Constructs to optimize.
            generators (list[Generator]): Must contain exactly one PositionWeightGenerator.
            constraints (list[Constraint]): Discrete constraints scored on decoded proposals.
            config (CMAESOptimizerConfig): Configuration.
            custom_logging (Callable[..., Any] | None): Optional callback called at tracked steps.
            clear_tool_cache (int | bool | list[str]): (int) Maximum size of cache in bytes, defaults to 100 MB.
                              (bool) Whether to clear the tool cache on each iteration.
                              (List[str]) Restrict clearing cache to a list of tool names.

        Raises:
            ValueError: If the generator count/type is wrong or validation fails.
        """
        if len(generators) != 1:
            raise ValueError(f"CMAESOptimizer requires exactly one generator, got {len(generators)}.")
        self.config = config
        self.target_segment: Segment = target_segment
        self.generator: Generator = generators[0]
        super().__init__(
            constructs=constructs,
            generators=generators,
            constraints=constraints,
            num_results=config.num_results,
            proposals_per_result=config.population_size,
            clear_tool_cache=clear_tool_cache,
            custom_logging=custom_logging,
            verbose=config.verbose,
            tracking_interval=config.tracking_interval,
            track_proposals=config.track_proposals,
            seed=config.seed,
        )
        self.num_steps = config.num_steps
        self._target_index = next(i for i, segment in enumerate(self.segments) if segment is target_segment)

    def _seeded_logits_segments(self) -> list[Segment]:
        """Each generation writes sampled logits onto the target segment's proposals.

        Returns:
            list[Segment]: The target segment.
        """
        return [self.target_segment]

    def _validate_optimizer(self) -> None:
        """Extend base validation with target-segment and generator checks."""
        super()._validate_optimizer()
        self._validate_target_segment(self.target_segment)
        if not isinstance(self.generator, PositionWeightGenerator):
            raise ValueError(
                f"CMAESOptimizer requires a PositionWeightGenerator, got {self.generator.__class__.__name__}."
            )

    def run(self) -> None:
        """Execute separable CMA-ES for ``num_steps`` generations."""
        self._prepare_run()
        assert self.num_results is not None  # noqa: S101 -- mypy type narrowing
        assert self.num_proposals is not None  # noqa: S101 -- mypy type narrowing
        K, lam = self.num_results, self.config.population_size
        mu = lam // 2
        target = self.target_segment
        shape = (target.sequence_length, len(target.ordered_vocab()))
        n = shape[0] * shape[1]
        logger.info(f"CMAESOptimizer: {self.config.num_steps} steps, {K} trajectories x {lam} samples, n={n}")

        # Strategy parameters (Hansen 2016 defaults; sep-CMA c_1/c_mu scaling).
        w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
        w /= w.sum()
        mu_eff = 1.0 / float(np.sum(w**2))
        c_s = (mu_eff + 2) / (n + mu_eff + 5)
        d_s = 1 + 2 * max(0.0, math.sqrt((mu_eff - 1) / (n + 1)) - 1) + c_s
        c_c = (4 + mu_eff / n) / (n + 4 + 2 * mu_eff / n)
        c_1 = min(1.0, 2 / ((n + 1.3) ** 2 + mu_eff) * (n + 2) / 3)
        c_mu = min(1 - c_1, 2 * (mu_eff - 2 + 1 / mu_eff) / ((n + 2) ** 2 + mu_eff) * (n + 2) / 3)
        chi_n = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n**2))

        rng = np.random.default_rng(self.seed)
        mean = np.stack([self._initial_mean(seq, n) for seq in target.result_sequences])
        cov = np.ones((K, n))
        sigma = np.full(K, self.config.sigma0)
        p_s, p_c = np.zeros((K, n)), np.zeros((K, n))
        # Non-target segments: each trajectory's lam proposals copy its result.
        for seg in self.segments:
            if seg is not target:
                seg.proposal_sequences = [copy.deepcopy(seg.result_sequences[i // lam]) for i in range(K * lam)]

        # Step 0: decode and score each trajectory's starting mean.
        for i, seq in enumerate(target.proposal_sequences):
            seq.logits = mean[i // lam].reshape(shape).copy()
        with self._scheduled_weights(0):
            self.generator.sample()
            self._score_distinct_proposals(group_size=lam)
        # Logits are shared within a trajectory, but sampling may decode them differently; keep the best.
        energies0 = np.asarray(self.energy_scores, dtype=np.float64).reshape(K, lam)
        best_idx = [k * lam + int(np.argmin(energies0[k])) for k in range(K)]
        best_energies = [float(self.energy_scores[i]) for i in best_idx]
        # Every segment's copy is kept, since constraint metadata lands on each input's proposal.
        best = [self._proposal_row(i) for i in best_idx]
        self._snapshot(0, best, best_energies, mean.reshape(K, *shape), sigma)

        for step in range(1, self.config.num_steps + 1):
            with self._scheduled_weights(step):
                best_energies = self._reweight_energies(
                    [[row[s] for row in best] for s in range(len(self.segments))], best_energies, step
                )
                z = rng.standard_normal((K, lam, n))
                y = np.sqrt(cov)[:, None, :] * z
                x = mean[:, None, :] + sigma[:, None, None] * y
                for i, seq in enumerate(target.proposal_sequences):
                    seq.logits = x[i // lam, i % lam].reshape(shape)
                self.generator.sample()
                # Argmax decoding often maps nearby samples to the same sequence; score each once.
                self._score_distinct_proposals(group_size=lam)
            energies = np.asarray(self.energy_scores, dtype=np.float64).reshape(K, lam)

            for k in range(K):
                selected, w_k = _recombination(energies[k], w)
                if not len(selected):
                    # Every sample failed a filter, so there is no ranking to learn from; keep the distribution.
                    logger.warning(
                        f"CMAESOptimizer step {step}: trajectory {k} had no passing samples; skipping update"
                    )
                    continue
                if energies[k, selected[0]] < best_energies[k]:
                    best_energies[k] = float(energies[k, selected[0]])
                    best[k] = self._proposal_row(k * lam + int(selected[0]))
                # Equals mu_eff unless fewer than mu samples passed and the weights were renormalized.
                mu_eff_k = 1.0 / float(np.sum(w_k**2))
                y_w = w_k @ y[k, selected]
                mean[k] += sigma[k] * y_w
                p_s[k] = (1 - c_s) * p_s[k] + math.sqrt(c_s * (2 - c_s) * mu_eff_k) * y_w / np.sqrt(cov[k])
                ps_norm = float(np.linalg.norm(p_s[k]))
                h_s = ps_norm / math.sqrt(1 - (1 - c_s) ** (2 * step)) < (1.4 + 2 / (n + 1)) * chi_n
                p_c[k] = (1 - c_c) * p_c[k] + h_s * math.sqrt(c_c * (2 - c_c) * mu_eff_k) * y_w
                # (1 - h_s) term compensates the variance lost when p_c's update is stalled (Hansen 2016).
                delta_h = (1 - h_s) * c_c * (2 - c_c)
                cov[k] = (
                    (1 + c_1 * delta_h - c_1 - c_mu) * cov[k] + c_1 * p_c[k] ** 2 + c_mu * (w_k @ y[k, selected] ** 2)
                )
                sigma[k] *= math.exp(c_s / d_s * (ps_norm / chi_n - 1))

            stop = step < self.config.num_steps and self._should_stop()  # The last generation is a full finish
            if step % self.tracking_interval == 0 or step == self.config.num_steps or stop:
                self._snapshot(step, best, best_energies, mean.reshape(K, *shape), sigma)
                logger.info(f"CMAESOptimizer step {step}: best energy {min(best_energies):.4f}")
            if stop:
                break

    def _proposal_row(self, index: int) -> list[Sequence]:
        """Copy proposal ``index`` of every segment, in ``self.segments`` order."""
        return [copy.deepcopy(segment.proposal_sequences[index]) for segment in self.segments]

    @staticmethod
    def _initial_mean(seq: Sequence, n: int) -> np.ndarray:
        """Start from the sequence's logits, else its unit-scaled one-hot, else zeros."""
        if seq.logits is not None:
            return np.asarray(seq.logits, dtype=np.float64).ravel()
        if not seq.sequence:
            return np.zeros(n)
        bias = build_sequence_logit_bias_matrix_from_sequence(
            SequenceLogitBiasConfig(reference_sequence=seq.sequence, reference_bias=1.0), seq
        )
        assert bias is not None  # noqa: S101 -- non-empty reference always yields a bias
        return bias.ravel()

    def _snapshot(
        self, step: int, best: list[list[Sequence]], best_energies: list[float], mean: np.ndarray, sigma: np.ndarray
    ) -> None:
        """Sync best-so-far target sequences to results, carrying each trajectory's mean as logits, and snapshot.

        The mean is serialized with the results (``_logits``), so the history records it next to ``sigma``.
        """
        results = [copy.deepcopy(row[self._target_index]) for row in best]
        for seq, mu_k in zip(results, mean, strict=True):
            seq.logits = mu_k.copy()
        self.target_segment.result_sequences = results
        self.energy_scores = list(best_energies)
        self._save_progress_snapshot(
            time_step=step,
            optimizer_metadata={
                "type": "cma-es",
                "num_steps": self.config.num_steps,
                "num_results": self.num_results,
                "population_size": self.config.population_size,
                "sigma": sigma.tolist(),
                "proposal_count": len(self._proposal_outcomes),
                "accepted_proposal_count": self._proposal_outcomes.count("accepted"),
            },
        )
