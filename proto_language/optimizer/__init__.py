"""Optimizer registry and all registered optimization strategies."""

# Registry and base infrastructure
from proto_language.optimizer.beam_search_optimizer import (
    BeamSearchOptimizer,
    BeamSearchOptimizerConfig,
    BeamState,
)
from proto_language.optimizer.cma_es_optimizer import CMAESOptimizer, CMAESOptimizerConfig
from proto_language.optimizer.cycling_optimizer import CyclingOptimizer, CyclingOptimizerConfig
from proto_language.optimizer.genetic_algorithm_optimizer import (
    GeneticAlgorithmOptimizer,
    GeneticAlgorithmOptimizerConfig,
)

# Optimizers
from proto_language.optimizer.gradient_optimizer import GradientOptimizer, GradientOptimizerConfig
from proto_language.optimizer.map_elites_optimizer import MAPElitesOptimizer, MAPElitesOptimizerConfig
from proto_language.optimizer.mcmc_optimizer import MCMCOptimizer, MCMCOptimizerConfig
from proto_language.optimizer.optimizer_registry import OptimizerRegistry, OptimizerSpec, optimizer
from proto_language.optimizer.rejection_sampling_optimizer import (
    RejectionSamplingOptimizer,
    RejectionSamplingOptimizerConfig,
)
from proto_language.optimizer.surrogate_optimizer import SurrogateOptimizer, SurrogateOptimizerConfig
from proto_language.utils.base import BaseOptimizerConfig
from proto_language.utils.scheduling import ConstraintWeightSchedule

__all__ = [
    # Registry and base
    "BaseOptimizerConfig",
    "OptimizerRegistry",
    "OptimizerSpec",
    "optimizer",
    # MCMC Optimizer
    "MCMCOptimizer",
    "MCMCOptimizerConfig",
    # Genetic Algorithm Optimizer
    "GeneticAlgorithmOptimizer",
    "GeneticAlgorithmOptimizerConfig",
    # MAP-Elites Optimizer
    "MAPElitesOptimizer",
    "MAPElitesOptimizerConfig",
    # Beam Search Optimizer (single-segment)
    "BeamSearchOptimizer",
    "BeamSearchOptimizerConfig",
    "BeamState",
    # Rejection Sampling Optimizer
    "RejectionSamplingOptimizer",
    "RejectionSamplingOptimizerConfig",
    # Surrogate Optimizer
    "SurrogateOptimizer",
    "SurrogateOptimizerConfig",
    # Cycling Optimizer
    "CyclingOptimizer",
    "CyclingOptimizerConfig",
    # Gradient Optimizer
    "GradientOptimizer",
    "GradientOptimizerConfig",
    # Per-constraint weight schedules (gradient, MCMC, genetic algorithm, CMA-ES, MAP-Elites)
    "ConstraintWeightSchedule",
    # CMA-ES Optimizer
    "CMAESOptimizer",
    "CMAESOptimizerConfig",
]
