"""Per-constraint weight schedules on the MCMC, genetic-algorithm, CMA-ES and MAP-Elites optimizers."""

from typing import Any

import pytest
from pydantic import BaseModel

from proto_language.core import (
    Constraint,
    ConstraintOutput,
    Construct,
    Generator,
    GeneratorInputType,
    Optimizer,
    Segment,
    Sequence,
)
from proto_language.generator import (
    PositionWeightGenerator,
    PositionWeightGeneratorConfig,
    RandomNucleotideGenerator,
    RandomNucleotideGeneratorConfig,
)
from proto_language.optimizer import (
    CMAESOptimizer,
    CMAESOptimizerConfig,
    ConstraintWeightSchedule,
    GeneticAlgorithmOptimizer,
    GeneticAlgorithmOptimizerConfig,
    MAPElitesOptimizer,
    MAPElitesOptimizerConfig,
    MCMCOptimizer,
    MCMCOptimizerConfig,
)
from proto_language.utils.scheduling import linear_decay

KINDS = ["mcmc", "genetic-algorithm", "cma-es", "map-elites"]
_SCHEDULE = ConstraintWeightSchedule(constraint_label="a", start_weight=0.5, end_weight=4.0)
_WEIGHT = linear_decay(0.5, 4.0)


class EmptyConfig(BaseModel):
    """Empty config for the mock constraints."""


def a_fraction(input_sequences: list[tuple[Sequence, ...]], config: EmptyConfig) -> list[ConstraintOutput]:
    """Score proposals by their fraction of A (lower is better)."""
    del config
    return [ConstraintOutput(score=s.sequence.count("A") / len(s.sequence)) for (s,) in input_sequences]


def pair_a_fraction(input_sequences: list[tuple[Sequence, ...]], config: EmptyConfig) -> list[ConstraintOutput]:
    """Score proposal pairs by the fraction of A over both segments."""
    del config
    return [ConstraintOutput(score=(a.sequence + b.sequence).count("A") / 24) for a, b in input_sequences]


def gc_fraction(input_sequences: list[tuple[Sequence, ...]], config: EmptyConfig) -> list[ConstraintOutput]:
    """Score proposals by their GC fraction (MAP-Elites descriptor)."""
    del config
    return [ConstraintOutput(score=sum(c in "GC" for c in s.sequence) / len(s.sequence)) for (s,) in input_sequences]


def never_passes(input_sequences: list[tuple[Sequence, ...]], config: EmptyConfig) -> list[ConstraintOutput]:
    """Filter that is never met by a threshold of 0."""
    del config
    return [ConstraintOutput(score=1.0) for _ in input_sequences]


for _fn in (a_fraction, pair_a_fraction, gc_fraction, never_passes):
    _fn._constraint_supported_sequence_types = ["dna", "protein"]  # type: ignore[attr-defined]


def _build(
    kind: str, schedules: list[ConstraintWeightSchedule], num_steps: int = 8, two_segments: bool = False
) -> Optimizer:
    """Build a small seeded run of ``kind`` whose scoring constraint ``a`` is the fraction of A.

    With ``two_segments``, a second, unmutated 12-residue segment follows the target and ``a``
    reads both.
    """
    if kind == "cma-es":
        segment = Segment(sequence="A" * 12, sequence_type="protein", label="target")
        partner = Segment(sequence="ACDEFGHIKLMN", sequence_type="protein", label="partner")
        generator: Generator = PositionWeightGenerator(PositionWeightGeneratorConfig(sampling_mode="categorical"))
    else:
        segment = Segment(sequence="ACGTACGTACGT", sequence_type="dna", label="target")
        partner = Segment(sequence="AACCGGTTAACC", sequence_type="dna", label="partner")
        generator = RandomNucleotideGenerator(RandomNucleotideGeneratorConfig())
    generator.assign(segment)
    segments = [segment, partner] if two_segments else [segment]
    function = pair_a_fraction if two_segments else a_fraction
    constraints = [Constraint(inputs=segments, function=function, function_config=EmptyConfig(), label="a")]
    common: dict[str, Any] = {"num_results": 2, "seed": 0, "constraint_weight_schedules": schedules}
    args: dict[str, Any] = {"constructs": [Construct(segments)], "generators": [generator], "constraints": constraints}
    if kind == "mcmc":
        return MCMCOptimizer(**args, config=MCMCOptimizerConfig(num_steps=num_steps, proposals_per_result=3, **common))
    if kind == "genetic-algorithm":
        config = GeneticAlgorithmOptimizerConfig(num_generations=num_steps, population_size=4, **common)
        return GeneticAlgorithmOptimizer(**args, config=config)
    if kind == "cma-es":
        config_cma = CMAESOptimizerConfig(num_steps=num_steps, population_size=4, **common)
        return CMAESOptimizer(target_segment=segment, **args, config=config_cma)
    constraints.append(Constraint(inputs=[segment], function=gc_fraction, function_config=EmptyConfig(), label="gc"))
    config_me = MAPElitesOptimizerConfig(
        num_iterations=num_steps,
        descriptor_constraints=["gc"],
        bins_per_descriptor=4,
        offspring_per_iteration=4,
        **common,
    )
    return MAPElitesOptimizer(**args, config=config_me)


@pytest.mark.parametrize("kind", KINDS)
def test_results_follow_the_schedule_each_step(kind: str) -> None:
    """Every snapshot's results carry the step's scheduled weight, including results kept from earlier steps."""
    opt = _build(kind, [_SCHEDULE])
    opt.run()

    seen: set[float] = set()
    for snapshot in opt.history:
        weight = _WEIGHT(snapshot["time_step"], opt.num_steps)
        for result in snapshot["results"]:
            record = result["constructs"][0]["segments"][0]["constraints"]["a"]
            assert record["weight"] == pytest.approx(weight), snapshot["time_step"]
            assert result["energy_score"] == pytest.approx(weight * record["score"]), snapshot["time_step"]
            seen.add(record["weight"])
    assert len(seen) == opt.num_steps + 1  # one weight per step, 0.5 at step 0 up to 4.0 at the last
    assert opt.constraints[0].weight == 1.0  # the static weight is restored after scoring


@pytest.mark.parametrize("kind", KINDS)
def test_a_constraint_over_two_segments_follows_the_schedule(kind: str) -> None:
    """Each input segment's record carries the step's weight, and the energy counts the term once."""
    opt = _build(kind, [_SCHEDULE], two_segments=True)
    opt.run()

    for snapshot in opt.history:
        weight = _WEIGHT(snapshot["time_step"], opt.num_steps)
        for result in snapshot["results"]:
            # CMA-ES syncs only its target segment's results, so only the target carries the record there.
            segments = result["constructs"][0]["segments"]
            records = [segment["constraints"]["a"] for segment in segments if "a" in segment["constraints"]]
            assert len(records) == (1 if kind == "cma-es" else 2), snapshot["time_step"]
            for record in records:
                assert record["weight"] == pytest.approx(weight), snapshot["time_step"]
                assert result["energy_score"] == pytest.approx(weight * record["score"]), snapshot["time_step"]


@pytest.mark.parametrize("kind", KINDS)
def test_plateau_patience_is_refused_with_a_ramp(kind: str) -> None:
    """A ramp moves the best energy on its own, so the plateau stop would compare different objectives."""
    with pytest.raises(ValueError, match=r"plateau_patience cannot be combined with the weight schedules for \['a'\]"):
        _build(kind, [_SCHEDULE]).config.plateau_patience = 3
    # Controls: no schedule, a constant schedule and an equal-endpoint ramp keep the weight fixed and are accepted.
    flat = [
        ConstraintWeightSchedule(constraint_label="a", start_weight=2.0, end_weight=0.0, schedule="constant"),
        ConstraintWeightSchedule(constraint_label="a", start_weight=2.0, end_weight=2.0),
    ]
    for schedules in ([], [flat[0]], [flat[1]]):
        _build(kind, schedules).config.plateau_patience = 3


def test_mcmc_plateau_stop_still_runs_without_a_schedule() -> None:
    """Control for the refusal above: the same flat-energy run stops on the plateau when unscheduled."""
    opt = _build("mcmc", [], num_steps=30)
    opt.config.plateau_patience = 1
    opt.config.plateau_min_delta = 1.0  # No step can lower an A-fraction energy by more than 1
    opt.run()
    assert opt.history[-1]["optimizer"]["stop_reason"] == "plateau"
    assert opt.history[-1]["time_step"] == 2


@pytest.mark.parametrize("selection", ["nsga2", "nsga2-constrained"])
def test_genetic_algorithm_refuses_a_schedule_with_nsga2(selection: str) -> None:
    """Scaling one objective by a positive weight leaves NSGA-II dominance and crowding unchanged."""
    with pytest.raises(ValueError, match="constraint_weight_schedules requires survivor_selection='energy'"):
        GeneticAlgorithmOptimizerConfig(
            num_generations=4, survivor_selection=selection, constraint_weight_schedules=[_SCHEDULE]
        )
    # Controls: NSGA-II without a schedule, and a schedule with energy selection, are accepted.
    GeneticAlgorithmOptimizerConfig(num_generations=4, survivor_selection=selection)
    GeneticAlgorithmOptimizerConfig(
        num_generations=4, survivor_selection="energy", constraint_weight_schedules=[_SCHEDULE]
    )


@pytest.mark.parametrize("kind", KINDS)
def test_unknown_label_is_refused(kind: str) -> None:
    missing = ConstraintWeightSchedule(constraint_label="missing", start_weight=0.0, end_weight=1.0)
    with pytest.raises(ValueError, match=r"label 'missing' names no constraint; available: \['a'"):
        _build(kind, [missing])


def test_filter_label_is_refused() -> None:
    segment = Segment(sequence="ACGT", sequence_type="dna")
    generator = RandomNucleotideGenerator(RandomNucleotideGeneratorConfig())
    generator.assign(segment)
    gate = Constraint(inputs=[segment], function=never_passes, function_config=EmptyConfig(), label="gate", threshold=0)
    schedule = ConstraintWeightSchedule(constraint_label="gate", start_weight=0.0, end_weight=1.0)
    with pytest.raises(ValueError, match="names a filter constraint"):
        MCMCOptimizer(
            constructs=[Construct([segment])],
            generators=[generator],
            constraints=[gate],
            config=MCMCOptimizerConfig(num_steps=2, constraint_weight_schedules=[schedule]),
        )


def test_map_elites_refuses_a_descriptor_schedule() -> None:
    schedule = ConstraintWeightSchedule(constraint_label="gc", start_weight=0.0, end_weight=1.0)
    with pytest.raises(ValueError, match=r"Descriptor constraints \['gc'\] do not count toward fitness"):
        _build("map-elites", [_SCHEDULE, schedule])


class MockMutationGenerator(Generator):
    """Write ``AAAAAAWWWWWW`` into every proposal (registry key mapped by the conftest fixture)."""

    input_type = GeneratorInputType.STARTING_SEQUENCE

    def __init__(self) -> None:
        super().__init__()

    def _sample(self) -> None:
        for proposal in self.segment.proposal_sequences:
            proposal.sequence = "A" * 6 + "W" * 6


def test_mcmc_accepts_by_the_current_steps_weights() -> None:
    """An improvement is accepted although its energy exceeds the current state's energy from the previous step."""
    segment = Segment(sequence="A" * 12, sequence_type="protein")
    generator = MockMutationGenerator()
    generator.assign(segment)
    a = Constraint(inputs=[segment], function=a_fraction, function_config=EmptyConfig(), label="a")
    schedule = ConstraintWeightSchedule(constraint_label="a", start_weight=1e-3, end_weight=1e3, schedule="exponential")
    opt = MCMCOptimizer(
        constructs=[Construct([segment])],
        generators=[generator],
        constraints=[a],
        config=MCMCOptimizerConfig(
            num_results=1,
            num_steps=4,
            max_temperature=1e-9,
            min_temperature=1e-10,
            constraint_weight_schedules=[schedule],
        ),
    )
    opt.run()

    w0, w1 = opt._effective_weight(a, 0), opt._effective_weight(a, 1)
    assert opt.history[0]["results"][0]["energy_score"] == pytest.approx(w0 * 1.0)
    # Control: against the step-0 energy the half-A proposal looks worse and would be rejected.
    assert w1 * 0.5 > w0 * 1.0
    assert opt._compute_mcmc_alpha(w0 * 1.0, w1 * 0.5, 1) == 0.0
    assert opt.history[1]["results"][0]["constructs"][0]["segments"][0]["sequence"] == "A" * 6 + "W" * 6
    assert opt.history[1]["results"][0]["energy_score"] == pytest.approx(w1 * 0.5)
