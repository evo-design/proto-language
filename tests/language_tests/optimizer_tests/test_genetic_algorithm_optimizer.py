"""Tests for the generic genetic algorithm optimizer."""

from contextlib import nullcontext

import numpy as np
import pytest
from proto_tools import Mmseqs2ClusteringConfig
from pydantic import BaseModel

from proto_language.core import (
    Constraint,
    ConstraintOutput,
    Construct,
    Generator,
    GeneratorInputType,
    Program,
    Segment,
    Sequence,
)
from proto_language.generator import ESM2Generator, ESM2GeneratorConfig
from proto_language.optimizer import GeneticAlgorithmOptimizer, GeneticAlgorithmOptimizerConfig
from proto_language.utils.pareto import (
    constrained_dominates,
    crowding_distance,
    dominates,
    non_dominated_sort,
    nsga2_select_survivors,
)
from tests.helpers.mock_clustering import patch_clustering


class TargetAConfig(BaseModel):
    """Dummy config for a deterministic test constraint."""


class StructureGenerator(Generator):
    """Minimal inverse-folding test double."""

    input_type = GeneratorInputType.STRUCTURE

    def __init__(self) -> None:
        super().__init__()

    def assign(self, segments: Segment | tuple[Segment, ...]) -> None:
        self._assigned_segments = (segments,) if isinstance(segments, Segment) else tuple(segments)

    def _sample(self, *args, **kwargs) -> None:
        return None


def target_a_constraint(
    input_sequences: list[tuple[Sequence, ...]],
    config: TargetAConfig,
) -> list[ConstraintOutput]:
    """Score DNA proposals by the fraction of positions that are not A."""
    del config
    results = []
    for (sequence,) in input_sequences:
        score = 1.0 - (sequence.sequence.count("A") / len(sequence.sequence))
        results.append(ConstraintOutput(score=score, metadata={"a_count": sequence.sequence.count("A")}))
    return results


def test_genetic_algorithm_without_generators_keeps_sequences_constant() -> None:
    segment = Segment(sequence="CCCCCCCCCCCC", sequence_type="dna", label="dna")
    construct = Construct([segment], label="construct")
    constraint = Constraint(
        inputs=[segment],
        function=target_a_constraint,
        function_config=TargetAConfig(),
    )
    optimizer = GeneticAlgorithmOptimizer(
        constructs=[construct],
        generators=[],
        constraints=[constraint],
        config=GeneticAlgorithmOptimizerConfig(
            num_generations=3,
            population_size=8,
            offspring_per_generation=8,
            num_results=2,
            crossover_rate=0.8,
            seed=123,
            tracking_interval=1,
            track_proposals=True,
        ),
    )

    Program(optimizers=[optimizer], num_results=2, compute=nullcontext()).run()

    assert len(segment.result_sequences) == 2
    assert {sequence.sequence for sequence in segment.result_sequences} == {"CCCCCCCCCCCC"}
    assert optimizer.energy_scores == sorted(optimizer.energy_scores)
    assert optimizer.energy_scores == [1.0, 1.0]
    assert optimizer.history[-1]["optimizer"]["type"] == "genetic-algorithm"
    assert optimizer.history[-1]["optimizer"]["generation"] == 3


def test_genetic_algorithm_rejects_more_results_than_population() -> None:
    try:
        GeneticAlgorithmOptimizerConfig(num_generations=1, population_size=2, num_results=3)
    except ValueError as exc:
        assert "num_results cannot exceed population_size" in str(exc)
    else:
        raise AssertionError("Expected validation error")


def test_genetic_algorithm_rejects_shared_tournament_with_non_tournament_selection() -> None:
    try:
        GeneticAlgorithmOptimizerConfig(
            num_generations=1,
            population_size=2,
            parent_selection="rank",
            parent_pair_selection="shared_tournament",
        )
    except ValueError as exc:
        assert "requires parent_selection='tournament'" in str(exc)
    else:
        raise AssertionError("Expected validation error")


def test_genetic_algorithm_rejects_non_mutation_generators() -> None:
    segment = Segment(sequence="CCCC", sequence_type="protein", label="protein")
    generator = StructureGenerator()
    generator.assign(segment)

    with pytest.raises(ValueError, match="only accepts STARTING_SEQUENCE"):
        GeneticAlgorithmOptimizer(
            constructs=[Construct([segment], label="construct")],
            generators=[generator],
            constraints=[
                Constraint(
                    inputs=[segment],
                    function=target_a_constraint,
                    function_config=TargetAConfig(),
                )
            ],
            config=GeneticAlgorithmOptimizerConfig(
                num_generations=1,
                population_size=2,
                num_results=1,
            ),
        )


def test_genetic_algorithm_rejects_multiple_mutation_generators_for_segment() -> None:
    segment = Segment(sequence="CCCC", sequence_type="protein", label="protein")
    first = ESM2Generator(ESM2GeneratorConfig())
    second = ESM2Generator(ESM2GeneratorConfig())
    first.assign(segment)
    second.assign(segment)

    with pytest.raises(ValueError, match="multiple mutation generators for segment 'protein'"):
        GeneticAlgorithmOptimizer(
            constructs=[Construct([segment], label="construct")],
            generators=[first, second],
            constraints=[
                Constraint(
                    inputs=[segment],
                    function=target_a_constraint,
                    function_config=TargetAConfig(),
                )
            ],
            config=GeneticAlgorithmOptimizerConfig(
                num_generations=1,
                population_size=2,
                num_results=1,
            ),
        )


def test_genetic_algorithm_preserves_upstream_population_for_proposals() -> None:
    segment = Segment(sequence="AAAA", sequence_type="protein", label="protein")
    segment.result_sequences = [
        Sequence("AAAA", "protein"),
        Sequence("CCCC", "protein"),
        Sequence("GGGG", "protein"),
        Sequence("TTTT", "protein"),
    ]

    GeneticAlgorithmOptimizer(
        constructs=[Construct([segment], label="construct")],
        generators=[],
        constraints=[
            Constraint(
                inputs=[segment],
                function=target_a_constraint,
                function_config=TargetAConfig(),
            )
        ],
        config=GeneticAlgorithmOptimizerConfig(
            num_generations=1,
            population_size=4,
            num_results=2,
        ),
    )

    assert [sequence.sequence for sequence in segment.result_sequences] == ["AAAA", "CCCC"]
    assert [sequence.sequence for sequence in segment.proposal_sequences] == ["AAAA", "CCCC", "GGGG", "TTTT"]


def test_genetic_algorithm_shared_tournament_returns_winner_and_runner_up() -> None:
    segment = Segment(sequence="CCCC", sequence_type="protein", label="protein")
    optimizer = GeneticAlgorithmOptimizer(
        constructs=[Construct([segment], label="construct")],
        generators=[],
        constraints=[
            Constraint(
                inputs=[segment],
                function=target_a_constraint,
                function_config=TargetAConfig(),
            )
        ],
        config=GeneticAlgorithmOptimizerConfig(
            num_generations=1,
            population_size=2,
            parent_pair_selection="shared_tournament",
            survivor_selection="nsga2",
            tournament_size=2,
            tournament_win_probability=1.0,
            seed=0,
        ),
    )
    optimizer._population_energies = [1.0, 2.0]
    optimizer._population_nsga2_ranks = [0, 1]
    optimizer._population_nsga2_crowding = [float("inf"), float("inf")]

    assert optimizer._select_parent_pair([1.0, 2.0]) == (0, 1)


def test_generational_replacement_backfills_when_offspring_are_few() -> None:
    segment = Segment(sequence="CCCCCCCC", sequence_type="dna", label="dna")
    construct = Construct([segment], label="construct")
    constraint = Constraint(
        inputs=[segment],
        function=target_a_constraint,
        function_config=TargetAConfig(),
    )
    optimizer = GeneticAlgorithmOptimizer(
        constructs=[construct],
        generators=[],
        constraints=[constraint],
        config=GeneticAlgorithmOptimizerConfig(
            num_generations=1,
            population_size=6,
            offspring_per_generation=1,
            num_results=2,
            replacement="generational",
            elite_fraction=0.0,
            seed=123,
        ),
    )

    Program(optimizers=[optimizer], num_results=2, compute=nullcontext()).run()

    assert len(segment.proposal_sequences) == 6
    assert len(optimizer._population_energies) == 6


def test_genetic_algorithm_mutates_offspring_only_by_default(monkeypatch) -> None:
    calls = []

    def fake_esm2_sample(self: ESM2Generator) -> None:
        calls.append([sequence.sequence for sequence in self.segment.proposal_sequences])
        for sequence in self.segment.proposal_sequences:
            sequence.sequence = "A" * len(sequence.sequence)

    monkeypatch.setattr(ESM2Generator, "_sample", fake_esm2_sample)

    segment = Segment(sequence="CCCC", sequence_type="protein", label="protein")
    generator = ESM2Generator(ESM2GeneratorConfig())
    generator.assign(segment)
    optimizer = GeneticAlgorithmOptimizer(
        constructs=[Construct([segment], label="construct")],
        generators=[generator],
        constraints=[
            Constraint(
                inputs=[segment],
                function=target_a_constraint,
                function_config=TargetAConfig(),
            )
        ],
        config=GeneticAlgorithmOptimizerConfig(
            num_generations=1,
            population_size=4,
            offspring_per_generation=2,
            num_results=1,
            seed=123,
        ),
    )

    Program(optimizers=[optimizer], num_results=1, compute=nullcontext()).run()

    assert calls == [["CCCC", "CCCC"]]
    assert segment.result_sequences[0].sequence == "AAAA"


def test_genetic_algorithm_does_not_crossover_fixed_segments(monkeypatch) -> None:
    def fake_esm2_sample(self: ESM2Generator) -> None:
        for sequence in self.segment.proposal_sequences:
            sequence.sequence = "AAAA"

    monkeypatch.setattr(ESM2Generator, "_sample", fake_esm2_sample)

    variable = Segment(sequence="CCCC", sequence_type="protein", label="variable")
    fixed = Segment(sequence="CCCC", sequence_type="protein", label="fixed_context")
    generator = ESM2Generator(ESM2GeneratorConfig())
    generator.assign(variable)
    optimizer = GeneticAlgorithmOptimizer(
        constructs=[Construct([variable, fixed], label="construct")],
        generators=[generator],
        constraints=[
            Constraint(
                inputs=[variable],
                function=target_a_constraint,
                function_config=TargetAConfig(),
            )
        ],
        config=GeneticAlgorithmOptimizerConfig(
            num_generations=1,
            population_size=2,
            offspring_per_generation=1,
            num_results=1,
            crossover_rate=1.0,
            seed=123,
        ),
    )
    parent_choices = iter([0, 1])
    optimizer._select_parent = lambda _energies: next(parent_choices)  # type: ignore[method-assign]

    offspring = optimizer._make_offspring(
        parent_sequences=[
            [Sequence("CCCC", "protein"), Sequence("GGGG", "protein")],
            [Sequence("CCCC", "protein"), Sequence("GGGG", "protein")],
        ],
        parent_energies=[0.0, 0.0],
        generation=1,
    )

    assert offspring[0][0].sequence == "AAAA"
    assert offspring[1][0].sequence == "CCCC"


def test_genetic_algorithm_restricts_crossover_to_configured_positions(monkeypatch) -> None:
    def noop_esm2_sample(self: ESM2Generator) -> None:
        return None

    monkeypatch.setattr(ESM2Generator, "_sample", noop_esm2_sample)

    segment = Segment(sequence="AAAAAA", sequence_type="protein", label="protein")
    generator = ESM2Generator(ESM2GeneratorConfig())
    generator.assign(segment)

    optimizer = GeneticAlgorithmOptimizer(
        constructs=[Construct([segment], label="construct")],
        generators=[generator],
        constraints=[
            Constraint(
                inputs=[segment],
                function=target_a_constraint,
                function_config=TargetAConfig(),
            )
        ],
        config=GeneticAlgorithmOptimizerConfig(
            num_generations=1,
            population_size=2,
            offspring_per_generation=1,
            num_results=1,
            crossover_rate=1.0,
            crossover_strategy="uniform",
            crossover_positions={"protein": [2, 3]},
            seed=123,
        ),
    )

    assert optimizer._crossover_positions_by_segment()[id(segment)] == {2, 3}

    child = optimizer._crossover_children(
        Sequence("AAAAAA", "protein"),
        Sequence("CCCCCC", "protein"),
        mutable_indices={2, 3},
    )[0]

    assert child.sequence[:2] == "AA"
    assert child.sequence[4:] == "AA"


def test_genetic_algorithm_rejects_unknown_crossover_position_segment(monkeypatch) -> None:
    def noop_esm2_sample(self: ESM2Generator) -> None:
        return None

    monkeypatch.setattr(ESM2Generator, "_sample", noop_esm2_sample)

    segment = Segment(sequence="AAAAAA", sequence_type="protein", label="protein")
    generator = ESM2Generator(ESM2GeneratorConfig())
    generator.assign(segment)

    try:
        GeneticAlgorithmOptimizer(
            constructs=[Construct([segment], label="construct")],
            generators=[generator],
            constraints=[
                Constraint(
                    inputs=[segment],
                    function=target_a_constraint,
                    function_config=TargetAConfig(),
                )
            ],
            config=GeneticAlgorithmOptimizerConfig(
                num_generations=1,
                population_size=2,
                offspring_per_generation=1,
                num_results=1,
                crossover_positions={"missing": [0]},
                seed=123,
            ),
        )
    except ValueError as exc:
        assert "crossover_positions contains unknown segment labels" in str(exc)
    else:
        raise AssertionError("Expected validation error")


def test_genetic_algorithm_rejects_out_of_bounds_crossover_positions(monkeypatch) -> None:
    def noop_esm2_sample(self: ESM2Generator) -> None:
        return None

    monkeypatch.setattr(ESM2Generator, "_sample", noop_esm2_sample)

    segment = Segment(sequence="AAAAAA", sequence_type="protein", label="protein")
    generator = ESM2Generator(ESM2GeneratorConfig())
    generator.assign(segment)

    try:
        GeneticAlgorithmOptimizer(
            constructs=[Construct([segment], label="construct")],
            generators=[generator],
            constraints=[
                Constraint(
                    inputs=[segment],
                    function=target_a_constraint,
                    function_config=TargetAConfig(),
                )
            ],
            config=GeneticAlgorithmOptimizerConfig(
                num_generations=1,
                population_size=2,
                offspring_per_generation=1,
                num_results=1,
                crossover_positions={"protein": [-1, 6]},
                seed=123,
            ),
        )
    except ValueError as exc:
        assert "crossover_positions for segment 'protein' contains out-of-bounds indices" in str(exc)
    else:
        raise AssertionError("Expected validation error")


def test_nsga2_helper_functions_rank_pareto_fronts() -> None:
    assert dominates([0.1, 0.2], [0.2, 0.3])
    assert dominates([0.1, 0.2], [0.1, 0.3])
    assert not dominates([0.1, 0.4], [0.2, 0.3])
    assert not dominates([0.1, 0.2], [0.1, 0.2])

    objectives = [
        [0.1, 0.8],
        [0.8, 0.1],
        [0.5, 0.5],
        [0.9, 0.9],
    ]
    fronts = non_dominated_sort(objectives)
    assert set(fronts[0]) == {0, 1, 2}
    assert fronts[1] == [3]

    distances = crowding_distance(objectives, fronts[0])
    assert distances[0] == float("inf")
    assert distances[1] == float("inf")
    assert distances[2] > 0.0

    survivors = nsga2_select_survivors(objectives, population_size=2)
    assert set(survivors).issubset({0, 1, 2})


def test_constrained_dominance_ranks_feasible_then_lower_violation() -> None:
    objectives = [[0.1, 0.1], [0.9, 0.9], [0.5, 0.5], [0.2, 0.8]]
    # Infeasible 0 loses to feasible 1 despite better objectives; 2 beats 3 on lower violation.
    fronts = non_dominated_sort(objectives, [2.0, 0.0, 0.5, 1.0])
    assert fronts == [[1], [2], [3], [0]]
    assert nsga2_select_survivors(objectives, 2, [2.0, 0.0, 0.5, 1.0]) == [1, 2]


def _reference_non_dominated_sort(objectives: list[list[float]], violations: list[float]) -> list[list[int]]:
    """Original pure-Python non-dominated sort, kept as the equivalence oracle."""
    n = len(objectives)
    counts = [0] * n
    dominated_by: list[list[int]] = [[] for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if constrained_dominates(objectives[i], objectives[j], violations[i], violations[j]):
                dominated_by[i].append(j)
                counts[j] += 1
            elif constrained_dominates(objectives[j], objectives[i], violations[j], violations[i]):
                dominated_by[j].append(i)
                counts[i] += 1
    fronts, front = [], [idx for idx, count in enumerate(counts) if count == 0]
    while front:
        fronts.append(front)
        nxt = []
        for idx in front:
            for dominated_idx in dominated_by[idx]:
                counts[dominated_idx] -= 1
                if counts[dominated_idx] == 0:
                    nxt.append(dominated_idx)
        front = nxt
    return fronts


def test_non_dominated_sort_matches_reference_on_ties_and_non_finite() -> None:
    rng = np.random.default_rng(0)
    values = [0.0, 0.5, 1.0, float("inf"), float("nan")]
    for _ in range(50):
        n, m = int(rng.integers(1, 41)), int(rng.integers(1, 4))
        objectives = rng.choice(values, size=(n, m)).tolist()
        violations = rng.choice([0.0, 0.0, 0.5, 1.0, float("inf"), float("nan")], size=n).tolist()
        assert non_dominated_sort(objectives, violations) == _reference_non_dominated_sort(objectives, violations)
        assert non_dominated_sort(objectives) == _reference_non_dominated_sort(objectives, [0.0] * n)


def test_genetic_algorithm_constrained_dominance_changes_survivors() -> None:
    segment = Segment(sequence="CCCC", sequence_type="dna", label="dna")
    construct = Construct([segment], label="construct")
    scorer = Constraint(inputs=[segment], function=target_a_constraint, function_config=TargetAConfig())
    gate = Constraint(inputs=[segment], function=target_a_constraint, function_config=TargetAConfig(), threshold=0.5)

    def survivors(constrained: bool) -> list[str]:
        optimizer = GeneticAlgorithmOptimizer(
            constructs=[construct],
            generators=[],
            constraints=[scorer, gate],
            config=GeneticAlgorithmOptimizerConfig(
                num_generations=1,
                population_size=2,
                survivor_selection="nsga2-constrained" if constrained else "nsga2",
            ),
        )
        population = []
        # "good" scores best but misses the filter; "ok" and the worse "bad" pass it.
        for name, objective, filter_score in [("good", 0.1, 0.9), ("bad", 0.8, 0.2), ("ok", 0.6, 0.2)]:
            sequence = Sequence(name, sequence_type="dna")
            sequence._constraints_metadata = {scorer.label: {"score": objective}, gate.label: {"score": filter_score}}
            population.append(sequence)
        optimizer._select_next_population_nsga2([population[:2]], [0.1, 0.8], [population[2:]], [0.6])
        return sorted(sequence.sequence for sequence in segment.proposal_sequences)

    assert survivors(False) == ["good", "ok"]
    assert survivors(True) == ["bad", "ok"]


@pytest.mark.parametrize(
    ("unique_results", "first_results", "final_results"),
    [(False, ["AAAA", "AAAA", "AAAA"], ["AAAA", "AAAA", "AAAA"]), (True, ["AAAA", "CCCC"], ["AAAA"])],
)
def test_genetic_algorithm_unique_results_returns_distinct_population_members(
    unique_results: bool, first_results: list[str], final_results: list[str]
) -> None:
    """Results skip population duplicates, returning fewer when too few distinct members exist."""
    segment = Segment(sequence="AAAA", sequence_type="dna", label="dna")
    segment.result_sequences = [Sequence(s, "dna") for s in ["AAAA", "AAAA", "CCCC", "GGGG"]]
    constraint = Constraint(inputs=[segment], function=target_a_constraint, function_config=TargetAConfig())
    config = GeneticAlgorithmOptimizerConfig(
        num_generations=1, population_size=4, num_results=3, crossover_rate=0.0, unique_results=unique_results, seed=0
    )
    optimizer = GeneticAlgorithmOptimizer(
        constructs=[Construct([segment])], generators=[], constraints=[constraint], config=config
    )

    Program(optimizers=[optimizer], num_results=3, compute=nullcontext()).run()

    initial = [result["constructs"][0]["segments"][0]["sequence"] for result in optimizer.history[0]["results"]]
    assert initial == first_results
    assert [sequence.sequence for sequence in segment.result_sequences] == final_results
    assert len(optimizer.energy_scores) == len(final_results)


@pytest.mark.parametrize(
    ("clustering", "first_results"),
    [(None, ["AAAA", "AAAT"]), (Mmseqs2ClusteringConfig(min_seq_id=0.7), ["AAAA", "CCCC"])],
    ids=["off", "on"],
)
def test_genetic_algorithm_diversity_clustering_keeps_best_per_cluster(
    monkeypatch: pytest.MonkeyPatch, clustering: Mmseqs2ClusteringConfig | None, first_results: list[str]
) -> None:
    """AAAT clusters with the better AAAA, so diversity frees its result slot for CCCC; off it stays."""
    calls = patch_clustering(monkeypatch)
    segment = Segment(sequence="AAAA", sequence_type="dna", label="dna")
    constraint = Constraint(inputs=[segment], function=target_a_constraint, function_config=TargetAConfig())
    config = GeneticAlgorithmOptimizerConfig(
        num_generations=1, population_size=4, num_results=2, crossover_rate=0.0, diversity_clustering=clustering
    )
    assert GeneticAlgorithmOptimizerConfig(num_generations=1, population_size=4).diversity_clustering is None
    optimizer = GeneticAlgorithmOptimizer(
        constructs=[Construct([segment])], generators=[], constraints=[constraint], config=config
    )
    program = Program(optimizers=[optimizer], num_results=2, compute=nullcontext())
    # Seed the population with four candidates, as a previous stage's results would.
    segment.result_sequences = [Sequence(s, "dna") for s in ["AAAA", "AAAT", "CCCC", "GGGG"]]

    program.run()

    initial = [result["constructs"][0]["segments"][0]["sequence"] for result in optimizer.history[0]["results"]]
    assert initial == first_results
    assert bool(calls) is (clustering is not None)


def c_fraction_constraint(input_sequences: list[tuple[Sequence, ...]], config: TargetAConfig) -> list[ConstraintOutput]:
    """Score DNA proposals by their fraction of C, as a filter."""
    del config
    return [ConstraintOutput(score=seq.sequence.count("C") / len(seq.sequence)) for (seq,) in input_sequences]


c_fraction_constraint._constraint_supported_sequence_types = ["dna"]  # type: ignore[attr-defined]


def test_genetic_algorithm_diversity_clustering_keeps_filter_failures_last(monkeypatch: pytest.MonkeyPatch) -> None:
    """CCCC fails the C filter: diversity must keep the valid AATT over it, not promote its lone cluster."""
    patch_clustering(monkeypatch)
    segment = Segment(sequence="AAAA", sequence_type="dna", label="dna")
    constraints = [
        Constraint(inputs=[segment], function=target_a_constraint, function_config=TargetAConfig(), label="a"),
        Constraint(
            inputs=[segment],
            function=c_fraction_constraint,
            function_config=TargetAConfig(),
            threshold=0.5,
            label="c_filter",
        ),
    ]
    config = GeneticAlgorithmOptimizerConfig(
        num_generations=1,
        population_size=4,
        num_results=3,
        crossover_rate=0.0,
        diversity_clustering=Mmseqs2ClusteringConfig(min_seq_id=0.5),
    )
    optimizer = GeneticAlgorithmOptimizer(
        constructs=[Construct([segment])], generators=[], constraints=constraints, config=config
    )
    program = Program(optimizers=[optimizer], num_results=3, compute=nullcontext())
    segment.result_sequences = [Sequence(s, "dna") for s in ["AAAA", "AAAT", "AATT", "CCCC"]]

    program.run()

    initial = [result["constructs"][0]["segments"][0]["sequence"] for result in optimizer.history[0]["results"]]
    assert initial == ["AAAA", "AAAT", "AATT"]


def non_c_constraint(input_sequences: list[tuple[Sequence, ...]], config: TargetAConfig) -> list[ConstraintOutput]:
    """Score DNA proposals by the fraction of positions that are not C."""
    del config
    return [ConstraintOutput(score=1.0 - seq.sequence.count("C") / len(seq.sequence)) for (seq,) in input_sequences]


@pytest.mark.parametrize("survivor_selection", ["energy", "nsga2", "nsga2-constrained"])
def test_genetic_algorithm_records_pareto_rank_and_crowding(survivor_selection: str) -> None:
    """AAAA, CCCC and AACC trade A for C (front 1, ends infinitely crowded); GGGG is dominated by all three."""
    segment = Segment(sequence="AAAA", sequence_type="dna", label="dna")
    segment.result_sequences = [Sequence(s, "dna") for s in ["GGGG", "AACC", "AAAA", "CCCC"]]
    for seq in segment.result_sequences:
        # A rank carried in from an earlier NSGA-II stage; energy selection must drop it.
        seq._metadata["genetic_algorithm"] = {"pareto_rank": 9, "crowding_distance": 0.5}
    constraints = [
        Constraint(inputs=[segment], function=target_a_constraint, function_config=TargetAConfig()),
        Constraint(inputs=[segment], function=non_c_constraint, function_config=TargetAConfig()),
    ]
    config = GeneticAlgorithmOptimizerConfig(
        num_generations=1, population_size=4, num_results=4, crossover_rate=0.0, survivor_selection=survivor_selection
    )
    optimizer = GeneticAlgorithmOptimizer(
        constructs=[Construct([segment])], generators=[], constraints=constraints, config=config
    )

    Program(optimizers=[optimizer], num_results=4, compute=nullcontext()).run()

    segments = [result["constructs"][0]["segments"][0] for result in optimizer.history[0]["results"]]
    recorded = {s["sequence"]: s["metadata"].get("genetic_algorithm", {}) for s in segments}
    if survivor_selection == "energy":
        assert all("pareto_rank" not in metadata for metadata in recorded.values())
        return
    # Infinite crowding distances export as null.
    assert recorded == {
        "AAAA": {"pareto_rank": 1, "crowding_distance": None},
        "CCCC": {"pareto_rank": 1, "crowding_distance": None},
        "AACC": {"pareto_rank": 1, "crowding_distance": 2.0},
        "GGGG": {"pareto_rank": 2, "crowding_distance": None},
    }
    assert segment.result_sequences[0]._metadata["genetic_algorithm"]["pareto_rank"] >= 1
