"""Pareto ranking for multi-objective selection: NSGA-II non-dominated sort and crowding distance."""

import math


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
    if violations is None:
        violations = [0.0] * n

    domination_counts = [0] * n
    dominated_by: list[list[int]] = [[] for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if constrained_dominates(objective_vectors[i], objective_vectors[j], violations[i], violations[j]):
                dominated_by[i].append(j)
                domination_counts[j] += 1
            elif constrained_dominates(objective_vectors[j], objective_vectors[i], violations[j], violations[i]):
                dominated_by[j].append(i)
                domination_counts[i] += 1

    fronts: list[list[int]] = []
    current_front = [idx for idx, count in enumerate(domination_counts) if count == 0]
    while current_front:
        fronts.append(current_front)
        next_front = []
        for idx in current_front:
            for dominated_idx in dominated_by[idx]:
                domination_counts[dominated_idx] -= 1
                if domination_counts[dominated_idx] == 0:
                    next_front.append(dominated_idx)
        current_front = next_front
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
