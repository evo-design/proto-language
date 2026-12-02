"""Scheduling utilities for optimizer temperature annealing, progress tracking, and constraint weights.

``ConstraintWeightSchedule`` and ``WeightScheduleConfig`` let a constraint's weight ramp across
the steps of an iterative optimizer (gradient, MCMC, genetic algorithm, CMA-ES, MAP-Elites); the
``Optimizer`` base applies them when it scores.

Examples:
    >>> linear_decay(0.0, 1.0)(5, 10)  # 0.5
"""

import math
from collections.abc import Callable
from typing import Literal

from pydantic import model_validator

from proto_language.utils.base import BaseConfig, ConfigField, PlateauStopConfig

Schedule = Callable[[int, int], float]
"""Callable that maps ``(step, total_steps)`` to a scalar value."""

Scheduler = Literal["constant", "cosine", "exponential", "hinge", "linear", "quadratic"]


def progress(step: int, total_steps: int) -> float:
    """Return clamped optimization progress in the unit interval."""
    for name, value in (("step", step), ("total_steps", total_steps)):
        if value < 0:
            raise ValueError(f"{name} must be >= 0, got {value}")
    return 1.0 if total_steps == 0 else min(step / total_steps, 1.0)


def _with_progress(transform: Callable[[float], float]) -> Schedule:
    """Build a schedule from a progress-space transform."""

    def schedule(step: int, total_steps: int) -> float:
        return float(transform(progress(step, total_steps)))

    return schedule


def constant_schedule(start: float, end: float = 0.0) -> Schedule:  # noqa: ARG001
    """Return a schedule that always emits *start* (ignores *end*)."""
    if not math.isfinite(start):
        raise ValueError(f"start must be finite, got {start}")
    return _with_progress(lambda _: start)


def linear_decay(start: float, end: float) -> Schedule:
    """Return a linearly interpolated schedule from *start* to *end*."""
    delta = end - start
    return _with_progress(lambda t: start + (delta * t))


def cosine_anneal(start: float, end: float) -> Schedule:
    """Return a cosine-annealed schedule from *start* to *end*."""
    amplitude = 0.5 * (start - end)
    return _with_progress(lambda t: end + amplitude * (1.0 + math.cos(math.pi * t)))


def exponential_decay(start: float, end: float) -> Schedule:
    """Return an exponentially interpolated schedule from *start* to *end*."""
    for name, value in (("start", start), ("end", end)):
        if value <= 0:
            raise ValueError(f"{name} must be > 0 for exponential decay, got {value}")
    ratio = end / start
    return _with_progress(lambda t: start * (ratio**t))


def hinge_schedule(start: float, end: float) -> Schedule:
    """Return a hinge schedule: ``max(end * t, start)`` — flat at *start* then linear to *end*."""
    return _with_progress(lambda t: max(end * t, start))


def quadratic_decay(start: float, end: float) -> Schedule:
    """Return a quadratically decaying schedule: ``end + (start - end) * (1 - t)²``."""
    return _with_progress(lambda t: end + (start - end) * (1.0 - t) ** 2)


SCHEDULES: dict[Scheduler, Callable[[float, float], Schedule]] = {
    "constant": constant_schedule,
    "cosine": cosine_anneal,
    "exponential": exponential_decay,
    "hinge": hinge_schedule,
    "linear": linear_decay,
    "quadratic": quadratic_decay,
}


class ConstraintWeightSchedule(BaseConfig):
    """Per-step weight schedule keyed by ``Constraint.label``; overrides the static weight.

    Note:
        ``schedule="exponential"`` requires both ``start_weight`` and ``end_weight`` to be ``> 0``.
        ``schedule="constant"`` uses ``start_weight`` only — ``end_weight`` is ignored.
        The weight at ``step`` is ``schedule(step, num_steps)`` with ``progress = step / num_steps``,
        so step ``num_steps`` is exactly ``end``. Gradient steps start at 1, so its first step evaluates
        to ``start + (end - start) / num_steps`` (not exactly ``start``); MCMC, the genetic algorithm,
        CMA-ES and MAP-Elites score their starting state as step 0, at exactly ``start``.

    Attributes:
        constraint_label (str): Label of the target constraint.
        start_weight (float): Weight at step 0.
        end_weight (float): Weight at final step (ignored when ``schedule="constant"``).
        schedule (Scheduler): Interpolation between start and end.
    """

    constraint_label: str = ConfigField(
        min_length=1,
        title="Constraint Label",
        description="Label of the constraint whose weight this schedule overrides.",
    )
    start_weight: float = ConfigField(
        title="Start Weight",
        ge=0.0,
        description="Target weight near the first step; interpolating schedules reach this exactly only at step zero.",
    )
    end_weight: float = ConfigField(
        title="End Weight",
        ge=0.0,
        description="Weight reached exactly at the final step. Ignored when the schedule is 'constant'.",
    )
    schedule: Scheduler = ConfigField(
        default="linear",
        title="Schedule",
        description="Interpolation schedule between start_weight and end_weight.",
    )

    @model_validator(mode="after")
    def _check_schedule_endpoints(self) -> "ConstraintWeightSchedule":
        if self.schedule == "exponential" and min(self.start_weight, self.end_weight) <= 0.0:
            raise ValueError("schedule='exponential' requires start_weight > 0 and end_weight > 0.")
        if self.schedule == "hinge" and self.start_weight >= self.end_weight:
            raise ValueError("schedule='hinge' requires start_weight < end_weight.")
        return self


class WeightScheduleConfig(PlateauStopConfig):
    """Iterative optimizer config with per-constraint weight schedules.

    Each schedule replaces its constraint's static weight with ``schedule(step, num_steps)`` while
    the optimizer scores step ``step``. Optimizers that keep candidates across steps (an MCMC chain's
    current state, genetic-algorithm parents, the CMA-ES best so far, MAP-Elites elites) shift those
    candidates' energies to the current step's weights before comparing them with new proposals, so
    every comparison uses one set of weights. ``plateau_patience`` is refused with a schedule whose
    weight changes across steps: the plateau stop compares best energies recorded at different
    steps, which such a schedule moves even when no candidate improves.

    Attributes:
        seed (int | None): Random seed for reproducible optimization, generator,
            and constraint tool streams.
        tracking_interval (int): Save history and log progress every N steps.
        track_proposals (bool): Save granular per-proposal results in history snapshots.
        verbose (bool): Emit per-step debug information through the logger.
        checkpoint_interval (int | None): With ``Program.run(checkpoint_dir=...)``, also
            checkpoint the running stage every N iterations.
        plateau_patience (int | None): Non-improving iterations before stopping; None disables it.
        plateau_min_delta (float): Minimum decrease of the best energy that counts as improvement.
        constraint_weight_schedules (list[ConstraintWeightSchedule] | None): Per-label
            weight schedules that override ``Constraint.weight`` each step.
    """

    constraint_weight_schedules: list[ConstraintWeightSchedule] | None = ConfigField(
        default=None,
        title="Constraint Weight Schedules",
        description="Per-constraint weight schedules that override the constraint's static weight at each step.",
    )

    @model_validator(mode="after")
    def _check_plateau_with_schedules(self) -> "WeightScheduleConfig":
        ramped = [
            s.constraint_label
            for s in self.constraint_weight_schedules or []
            if s.schedule != "constant" and s.start_weight != s.end_weight
        ]
        if self.plateau_patience is not None and ramped:
            raise ValueError(
                f"plateau_patience cannot be combined with the weight schedules for {ramped}: their weight "
                "changes across steps, so best energies from different steps are not comparable."
            )
        return self
