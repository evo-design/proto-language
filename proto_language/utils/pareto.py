"""Pareto ranking for multi-objective selection: NSGA-II non-dominated sort and crowding distance."""

import math

import numpy as np

from proto_language.core import Constraint, Segment, Sequence


def energy_sort_key(energy: float) -> tuple[int, float]:
    """Return a sort key ordering finite energies ascending before non-finite ones."""
    return (0, energy) if math.isfinite(energy) else (1, float("inf"))


def dominates(objective_a: list[float], objective_b: list[float]) -> bool:
    """Return whether objective_a Pareto-dominates objective_b for minimization."""
    strictly_better = False
    for a_value, b_value in zip(objective_a, objective_b, strict=True):
        if a_value > b_value:
            return False
        strictly_better = strictly_better or a_value < b_value
    return strictly_better


def constrained_dominates(
    objective_a: list[float], objective_b: list[float], violation_a: float, violation_b: float
) -> bool:
    """Return whether a constrained-dominates b (Deb): feasibility, then lower violation, then Pareto."""
    if violation_a <= 0 and violation_b <= 0:
        return dominates(objective_a, objective_b)
    return violation_a < violation_b


def non_dominated_sort(objective_vectors: list[list[float]], violations: list[float] | None = None) -> list[list[int]]:
    """Partition objective vectors into Pareto fronts with lower values preferred.

    Args:
        objective_vectors (list[list[float]]): Lower-is-better objectives per candidate.
        violations (list[float] | None): Optional total constraint violation per candidate
            (0 = feasible); enables Deb constrained domination. None uses plain Pareto dominance.

    Returns:
        list[list[int]]: Candidate indices grouped by front, best first.
    """
    n = len(objective_vectors)
    if n == 0:
        return []
    objectives = np.asarray(objective_vectors, dtype=float).reshape(n, -1)
    violation = np.zeros(n) if violations is None else np.asarray(violations, dtype=float)

    # dominates[i, j]: i constrained-dominates j. ~any(>) rather than all(<=) keeps NaN semantics.
    a, b = objectives[:, None, :], objectives[None, :, :]
    pareto = ~(a > b).any(axis=2) & (a < b).any(axis=2)
    feasible = violation <= 0
    dominates_matrix = np.where(feasible[:, None] & feasible[None, :], pareto, violation[:, None] < violation[None, :])

    counts = dominates_matrix.sum(axis=0)
    remaining = np.ones(n, dtype=bool)
    front = np.flatnonzero(counts == 0)
    fronts: list[list[int]] = []
    while front.size:
        fronts.append(front.tolist())
        remaining[front] = False
        sub = dominates_matrix[front]
        counts = counts - sub.sum(axis=0)
        nxt = np.flatnonzero(remaining & (counts == 0))
        # Order like sequential peeling: by position of the last dominator in this front, then index.
        last_dominator = front.size - 1 - np.argmax(sub[::-1, nxt], axis=0)
        front = nxt[np.lexsort((nxt, last_dominator))]
    return fronts


def crowding_distance(objective_vectors: list[list[float]], front: list[int]) -> dict[int, float]:
    """Compute NSGA-II crowding distance for one Pareto front."""
    if len(front) <= 2:
        return {idx: float("inf") for idx in front}

    distances = dict.fromkeys(front, 0.0)
    num_objectives = len(objective_vectors[0]) if objective_vectors else 0
    for objective_idx in range(num_objectives):
        sorted_front = sorted(front, key=lambda idx: objective_vectors[idx][objective_idx])
        distances[sorted_front[0]] = float("inf")
        distances[sorted_front[-1]] = float("inf")
        objective_min = objective_vectors[sorted_front[0]][objective_idx]
        objective_max = objective_vectors[sorted_front[-1]][objective_idx]
        objective_range = objective_max - objective_min
        if objective_range == 0:
            continue
        for left, idx, right in zip(sorted_front[:-2], sorted_front[1:-1], sorted_front[2:], strict=True):
            if math.isinf(distances[idx]):
                continue
            distances[idx] += (
                objective_vectors[right][objective_idx] - objective_vectors[left][objective_idx]
            ) / objective_range
    return distances


def nsga2_select_survivors(
    objective_vectors: list[list[float]], population_size: int, violations: list[float] | None = None
) -> list[int]:
    """Select survivor indices by non-dominated sort and crowding distance.

    Args:
        objective_vectors (list[list[float]]): Lower-is-better objectives per candidate.
        population_size (int): Number of survivors to keep.
        violations (list[float] | None): Optional per-candidate violation for constrained domination.

    Returns:
        list[int]: Selected candidate indices.
    """
    selected: list[int] = []
    for front in non_dominated_sort(objective_vectors, violations):
        remaining = population_size - len(selected)
        if remaining <= 0:
            break
        if len(front) <= remaining:
            selected.extend(front)
            continue
        distances = crowding_distance(objective_vectors, front)
        selected.extend(sorted(front, key=lambda idx: distances[idx], reverse=True)[:remaining])
        break
    return selected


def nsga2_ranked_indices(
    objective_vectors: list[list[float]], energies: list[float], violations: list[float] | None = None
) -> list[int]:
    """Return all indices ordered by Pareto front, crowding distance, then scalar energy.

    Args:
        objective_vectors (list[list[float]]): Lower-is-better objectives per candidate.
        energies (list[float]): Scalar energies used as the final tie-breaker.
        violations (list[float] | None): Optional per-candidate violation for constrained domination.

    Returns:
        list[int]: All candidate indices, best first.
    """
    ranked: list[int] = []
    for front in non_dominated_sort(objective_vectors, violations):
        distances = crowding_distance(objective_vectors, front)
        ranked.extend(
            sorted(
                front,
                key=lambda idx: (
                    -distances[idx],
                    energy_sort_key(energies[idx]),
                ),
            )
        )
    return ranked


def metadata_sequence_for_constraint(
    population: list[list[Sequence]], segments: list[Segment], constraint: Constraint, proposal_idx: int
) -> Sequence:
    """Return the proposal sequence carrying a constraint's metadata.

    Args:
        population (list[list[Sequence]]): Proposals per segment, parallel to ``segments``.
        segments (list[Segment]): Optimizer segments.
        constraint (Constraint): Constraint whose metadata is needed.
        proposal_idx (int): Proposal index within each segment's list.

    Returns:
        Sequence: The proposal for the first constraint input found in ``segments``.

    Raises:
        ValueError: If no constraint input is among ``segments``.
    """
    for constraint_segment in constraint.inputs:
        for seg_idx, segment in enumerate(segments):
            if segment is constraint_segment:
                return population[seg_idx][proposal_idx]
    raise ValueError(f"Constraint {constraint.label!r} has no input among the optimizer segments.")


def extract_objective_vectors(
    population: list[list[Sequence]], segments: list[Segment], constraints: list[Constraint], owner: str
) -> list[list[float]]:
    """Extract lower-is-better objective vectors over scoring (threshold-free) constraints.

    Args:
        population (list[list[Sequence]]): Proposals per segment, parallel to ``segments``.
        segments (list[Segment]): Optimizer segments.
        constraints (list[Constraint]): Optimizer constraints; only scoring constraints are used.
        owner (str): Optimizer name used in error messages.

    Returns:
        list[list[float]]: One objective vector per proposal.

    Raises:
        ValueError: If there are no scoring constraints, or metadata is missing, fallback, or non-finite.
    """
    scoring_constraints = [constraint for constraint in constraints if constraint.threshold is None]
    if not scoring_constraints:
        raise ValueError(f"{owner} NSGA-II survivor selection requires scoring constraints.")
    if not population:
        return []

    objective_vectors: list[list[float]] = []
    for proposal_idx in range(len(population[0])):
        objective_vector: list[float] = []
        for constraint in scoring_constraints:
            sequence = metadata_sequence_for_constraint(population, segments, constraint, proposal_idx)
            metadata = sequence._constraints_metadata.get(constraint.label)
            if metadata is None:
                raise ValueError(
                    f"{owner} NSGA-II survivor selection requires per-constraint metadata, "
                    f"but proposal {proposal_idx} is missing metadata for constraint {constraint.label!r}."
                )
            data = metadata.get("data", {})
            if data.get("fallback_used", metadata.get("fallback_used", False)):
                backend = data.get("structure_tool", metadata.get("structure_tool", "unknown"))
                raise ValueError(
                    f"{owner} NSGA-II survivor selection requires true per-objective scores, "
                    f"but constraint {constraint.label!r} returned fallback metadata from {backend}."
                )
            score = metadata.get("weighted_score", metadata.get("score"))
            if score is None:
                raise ValueError(f"Constraint metadata for {constraint.label!r} does not contain score information.")
            score_float = float(score)
            if not math.isfinite(score_float):
                raise ValueError(
                    f"Constraint {constraint.label!r} has non-finite NSGA-II objective {score_float} "
                    f"for proposal {proposal_idx}."
                )
            objective_vector.append(score_float)
        objective_vectors.append(objective_vector)
    return objective_vectors
