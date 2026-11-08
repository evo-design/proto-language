"""Separable CMA-ES optimizer for gradient-free logit search.

Provides ``CMAESOptimizer`` (registered under key ``"cma-es"``) and its
``CMAESOptimizerConfig``. The strategy treats the target ``Segment``'s ``(L, |vocab|)``
logits as a continuous search variable and runs separable (diagonal) CMA-ES on it:
each step samples ``population_size`` logit matrices per trajectory, decodes them through
the ``PositionWeightGenerator`` into discrete proposals, scores them with the stage's
(discrete) constraints, and updates the search distribution. Use it when the objective
has no gradient.

Examples:
    >>> from proto_language.constraint import gc_content_constraint
    >>> from proto_language.core import Constraint, Construct, Program, Segment
    >>> from proto_language.generator import PositionWeightGenerator, PositionWeightGeneratorConfig
    >>> from proto_language.optimizer import CMAESOptimizer, CMAESOptimizerConfig
    >>> seg = Segment(sequence="A" * 20, sequence_type="dna")
    >>> gen = PositionWeightGenerator(PositionWeightGeneratorConfig(sampling_mode="argmax"))
    >>> gen.assign(seg)
    >>> gc = Constraint(inputs=[seg], function=gc_content_constraint, function_config={"min_gc": 80, "max_gc": 90})
    >>> optimizer = CMAESOptimizer(
    ...     target_segment=seg,
    ...     constructs=[Construct([seg])],
    ...     generators=[gen],
    ...     constraints=[gc],
    ...     config=CMAESOptimizerConfig(num_results=1, num_steps=20, population_size=16),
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

from proto_language.core import Constraint, Construct, Generator, Optimizer, Segment, Sequence
from proto_language.generator import PositionWeightGenerator
from proto_language.optimizer.optimizer_registry import optimizer
from proto_language.utils.base import BaseOptimizerConfig, ConfigField

logger = logging.getLogger(__name__)


class CMAESOptimizerConfig(BaseOptimizerConfig):
    """Configuration for separable CMA-ES logit search.

    Attributes:
        num_steps (int): Number of CMA-ES generations.
        num_results (int | None): Independent trajectories; each yields its best decoded sequence.
        population_size (int): Logit samples per trajectory per generation (lambda).
        mu (int | None): Parents used for recombination; defaults to ``population_size // 2``.
        tracking_interval (int): Number of steps between progress snapshots.
        track_proposals (bool): Whether to record proposal sequences alongside accepted results.
        sigma0 (float): Initial global step size in logit units.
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
    mu: int | None = ConfigField(
        default=None,
        ge=1,
        title="Parents",
        description="Best samples recombined into the new mean; defaults to population_size // 2.",
    )
    sigma0: float = ConfigField(
        default=1.0,
        gt=0.0,
        title="Initial Step Size",
        description="Initial global step size (standard deviation) in logit units.",
    )

    @model_validator(mode="after")
    def _check_mu(self) -> "CMAESOptimizerConfig":
        if self.mu is not None and self.mu > self.population_size:
            raise ValueError(f"mu ({self.mu}) must be <= population_size ({self.population_size})")
        return self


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
    """Separable CMA-ES (Ros & Hansen, 2008) over a single segment's logits.

    Each of ``num_results`` trajectories keeps a mean ``m``, diagonal covariance ``C``,
    step size ``sigma`` and evolution paths ``p_s``/``p_c`` over the flattened logits
    (``n = L * |vocab|``); ``m`` starts from the target's logits (zeros if unset). Per
    generation it samples ``x_i = m + sigma * sqrt(C) * z_i`` (``z_i ~ N(0, I)``), decodes
    each with the ``PositionWeightGenerator``, scores with ``score_energy`` (filters give
    ``inf``) and, with ``y_w = sum_i w_i y_i`` over the best ``mu`` (``y_i = (x_i - m) / sigma``):

    - ``m += sigma * y_w``
    - ``p_s = (1 - c_s) p_s + sqrt(c_s (2 - c_s) mu_eff) * y_w / sqrt(C)``
    - ``sigma *= exp(c_s / d_s * (|p_s| / E|N(0, I)| - 1))``
    - ``p_c = (1 - c_c) p_c + h_s sqrt(c_c (2 - c_c) mu_eff) * y_w``
    - ``C = (1 - c_1 - c_mu) C + c_1 p_c^2 + c_mu sum_i w_i y_i^2``

    with ``c_1``/``c_mu`` scaled by ``(n + 2) / 3`` for the separable variant. Results are each
    trajectory's best decoded sequence (with its sampled logits) and energy.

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

    config_class = CMAESOptimizerConfig
    config: CMAESOptimizerConfig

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
        mu = self.config.mu or lam // 2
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
        mean = np.stack(
            [
                np.zeros(n) if (lg := seq.logits) is None else np.asarray(lg, dtype=np.float64).ravel()
                for seq in target.result_sequences
            ]
        )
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
        self.generator.sample()
        self.score_energy()
        best_energies = [float(self.energy_scores[k * lam]) for k in range(K)]
        best = [copy.deepcopy(target.proposal_sequences[k * lam]) for k in range(K)]
        self._snapshot(0, best, best_energies, sigma)

        for step in range(1, self.config.num_steps + 1):
            z = rng.standard_normal((K, lam, n))
            y = np.sqrt(cov)[:, None, :] * z
            x = mean[:, None, :] + sigma[:, None, None] * y
            for i, seq in enumerate(target.proposal_sequences):
                seq.logits = x[i // lam, i % lam].reshape(shape)
            self.generator.sample()
            self.score_energy()
            energies = np.asarray(self.energy_scores, dtype=np.float64).reshape(K, lam)

            for k in range(K):
                order = np.argsort(energies[k], kind="stable")
                if energies[k, order[0]] < best_energies[k]:
                    best_energies[k] = float(energies[k, order[0]])
                    best[k] = copy.deepcopy(target.proposal_sequences[k * lam + order[0]])
                y_w = w @ y[k, order[:mu]]
                mean[k] += sigma[k] * y_w
                p_s[k] = (1 - c_s) * p_s[k] + math.sqrt(c_s * (2 - c_s) * mu_eff) * y_w / np.sqrt(cov[k])
                ps_norm = float(np.linalg.norm(p_s[k]))
                h_s = ps_norm / math.sqrt(1 - (1 - c_s) ** (2 * step)) < (1.4 + 2 / (n + 1)) * chi_n
                p_c[k] = (1 - c_c) * p_c[k] + h_s * math.sqrt(c_c * (2 - c_c) * mu_eff) * y_w
                cov[k] = (1 - c_1 - c_mu) * cov[k] + c_1 * p_c[k] ** 2 + c_mu * (w @ y[k, order[:mu]] ** 2)
                sigma[k] *= math.exp(c_s / d_s * (ps_norm / chi_n - 1))

            if step % self.tracking_interval == 0 or step == self.config.num_steps:
                self._snapshot(step, best, best_energies, sigma)
                logger.info(f"CMAESOptimizer step {step}: best energy {min(best_energies):.4f}")
            self._clear_tool_cache()

    def _snapshot(self, step: int, best: list[Sequence], best_energies: list[float], sigma: np.ndarray) -> None:
        """Sync best-so-far sequences to results and save a progress snapshot."""
        self.target_segment.result_sequences = [copy.deepcopy(seq) for seq in best]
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
