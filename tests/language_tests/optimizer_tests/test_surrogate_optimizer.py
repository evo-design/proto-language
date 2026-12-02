"""Minimal tests verifying core behavior of the SurrogateOptimizer."""

import time
from typing import Any

import numpy as np
import pytest
from proto_tools import Mmseqs2ClusteringConfig
from proto_tools.transforms.masking import MaskingStrategy
from pydantic import BaseModel, ValidationError

from proto_language.core import Constraint, ConstraintOutput, Construct, Program, Segment, Sequence
from proto_language.generator import RandomNucleotideGenerator, RandomNucleotideGeneratorConfig
from proto_language.optimizer import SurrogateOptimizer, SurrogateOptimizerConfig
from tests.helpers.mock_clustering import patch_clustering

CALLS: list[list[str]] = []


class _EmptyConfig(BaseModel):
    """Empty config for the toy constraint."""


def _non_g_constraint(input_sequences: list[tuple[Sequence, ...]], config: _EmptyConfig) -> list[ConstraintOutput]:
    """Toy energy: fraction of non-G bases (lower is better); records scored sequences."""
    CALLS.append([seq.sequence for (seq,) in input_sequences])
    return [
        ConstraintOutput(score=sum(c != "G" for c in seq.sequence) / len(seq.sequence)) for (seq,) in input_sequences
    ]


_non_g_constraint._constraint_supported_sequence_types = ["dna"]  # type: ignore[attr-defined]
_non_g_constraint._constraint_num_input_sequences_per_tuple = 1  # type: ignore[attr-defined]


def test_surrogate_improves_with_limited_evaluations() -> None:
    """Energy improves over rounds while each round scores only evaluations_per_round new candidates."""
    CALLS.clear()
    segment = Segment(sequence="A" * 12, sequence_type="dna")
    gen = RandomNucleotideGenerator(RandomNucleotideGeneratorConfig(masking_strategy=MaskingStrategy(num_mutations=2)))
    gen.assign(segment)
    constraint = Constraint(inputs=[segment], function=_non_g_constraint, function_config=_EmptyConfig())
    config = SurrogateOptimizerConfig(
        num_rounds=6, candidates_per_round=60, evaluations_per_round=5, num_results=2, seed=0
    )
    opt = SurrogateOptimizer(
        constructs=[Construct([segment])], generators=[gen], constraints=[constraint], config=config
    )

    opt.run()

    # Identical starting results are scored once and all carry that call's metadata; no sequence is scored twice.
    assert [len(batch) for batch in CALLS] == [1] + [5] * 6
    assert all(r["constructs"][0]["segments"][0]["constraints"] for r in opt.history[0]["results"])
    scored = [s for batch in CALLS for s in batch]
    assert len(scored) == len(set(scored))
    assert len(segment.result_sequences) == 2
    energies = [min(r["energy_score"] for r in snap["results"]) for snap in opt.history[1:]]
    assert energies == sorted(energies, reverse=True)
    assert energies[-1] < energies[0] <= 1


def test_config_validation() -> None:
    """evaluations_per_round must not exceed candidates_per_round."""
    with pytest.raises(ValidationError, match="evaluations_per_round"):
        SurrogateOptimizerConfig(num_rounds=1, candidates_per_round=5, evaluations_per_round=6)


def test_features_align_segments_of_varying_length() -> None:
    """Each segment is one-hot encoded in its own padded block, so later segments stay aligned."""
    seg_a = Segment(sequence="AC", sequence_type="dna")
    seg_b = Segment(sequence="GT", sequence_type="dna")
    gen = RandomNucleotideGenerator(RandomNucleotideGeneratorConfig())
    gen.assign(seg_a)
    constraint = Constraint(inputs=[seg_a], function=_non_g_constraint, function_config=_EmptyConfig())
    opt = SurrogateOptimizer(
        constructs=[Construct([seg_a, seg_b])],
        generators=[gen],
        constraints=[constraint],
        config=SurrogateOptimizerConfig(num_rounds=1, candidates_per_round=2, evaluations_per_round=1),
    )
    features = opt._features([("A", "GT"), ("ACG", "GT")])
    dna_width = 3 * len(seg_a.ordered_vocab())
    assert features.shape == (2, dna_width + 2 * len(seg_b.ordered_vocab()))
    assert (features[0, dna_width:] == features[1, dna_width:]).all()


def _t_fraction_constraint(input_sequences: list[tuple[Sequence, ...]], config: _EmptyConfig) -> list[ConstraintOutput]:
    """Toy filter score: fraction of T bases."""
    return [ConstraintOutput(score=seq.sequence.count("T") / len(seq.sequence)) for (seq,) in input_sequences]


_t_fraction_constraint._constraint_supported_sequence_types = ["dna"]  # type: ignore[attr-defined]
_t_fraction_constraint._constraint_num_input_sequences_per_tuple = 1  # type: ignore[attr-defined]


def _build(
    seed: int = 0, num_rounds: int = 2, filtered: bool = True, sequence: str = "A" * 12, **config: Any
) -> tuple[SurrogateOptimizer, Segment]:
    segment = Segment(sequence=sequence, sequence_type="dna")
    gen = RandomNucleotideGenerator(RandomNucleotideGeneratorConfig(masking_strategy=MaskingStrategy(num_mutations=2)))
    gen.assign(segment)
    constraints = [Constraint(inputs=[segment], function=_non_g_constraint, function_config=_EmptyConfig())]
    if filtered:
        constraints.append(
            Constraint(inputs=[segment], function=_t_fraction_constraint, function_config=_EmptyConfig(), threshold=0.0)
        )
    opt_config = SurrogateOptimizerConfig(
        num_rounds=num_rounds, candidates_per_round=60, evaluations_per_round=5, num_results=1, seed=seed, **config
    )
    return SurrogateOptimizer(
        constructs=[Construct([segment])], generators=[gen], constraints=constraints, config=opt_config
    ), segment


def test_rejected_candidates_train_with_infeasible_target(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rejected candidates train with a target INFEASIBLE_MARGIN finite-energy ranges above the worst finite energy."""
    from proto_language.optimizer import surrogate_optimizer

    targets: list[list[float]] = []
    real_predict = surrogate_optimizer._ensemble_predict

    def _record(x_train, y_train, *args):  # type: ignore[no-untyped-def]
        targets.append(list(y_train))
        return real_predict(x_train, y_train, *args)

    monkeypatch.setattr(surrogate_optimizer, "_ensemble_predict", _record)
    opt, _ = _build(num_rounds=4)
    opt.run()

    last = targets[-1]
    finite = [t for t in last if t < max(last)]
    assert max(last) == max(finite) + surrogate_optimizer.INFEASIBLE_MARGIN * (max(finite) - min(finite))


def test_lcb_ties_are_broken_at_random(monkeypatch: pytest.MonkeyPatch) -> None:
    """With a collapsed ensemble every candidate ties, so the scored subset is not just the first novel ones.

    No filter runs, so every chosen candidate reaches the recording scorer.
    """
    from proto_language.optimizer import surrogate_optimizer

    monkeypatch.setattr(
        surrogate_optimizer, "_ensemble_predict", lambda x_train, y_train, x_query, *a: (np.zeros(len(x_query)),) * 2
    )
    CALLS.clear()
    opt, _ = _build(num_rounds=1, filtered=False)
    rounds: list[list[tuple[str, ...]]] = []
    proposal_strings = opt._proposal_strings

    def _record() -> list[tuple[str, ...]]:
        rounds.append(proposal_strings())
        return rounds[-1]

    opt._proposal_strings = _record  # type: ignore[method-assign]
    opt.run()

    starts, candidates = rounds
    first_novel = [c[0] for c in dict.fromkeys(c for c in candidates if c not in set(starts))][:5]
    scored = [s for batch in CALLS[1:] for s in batch]
    assert sorted(scored) != sorted(first_novel)


@pytest.mark.parametrize(
    ("config", "deadline", "reason", "last_round"),
    [({}, -1.0, "deadline", 1), ({"plateau_patience": 1}, None, "plateau", 2)],
)
def test_stops_early(config: dict[str, Any], deadline: float | None, reason: str, last_round: int) -> None:
    """A passed deadline stops after round 1, an all-G start (energy 0) once patience runs out; both snapshot."""
    opt, _ = _build(num_rounds=10, sequence="G" * 12, tracking_interval=10, **config)
    program = Program(optimizers=[opt], num_results=1, seed=0)
    if deadline is None:
        program.run()
    else:
        with pytest.raises(TimeoutError):
            program.run(deadline=time.time() + deadline)

    assert (opt.history[-1]["time_step"], opt.history[-1]["optimizer"]["stop_reason"]) == (last_round, reason)


@pytest.mark.parametrize("unique_results", [False, True])
def test_unique_results_replaces_duplicate_results(unique_results: bool) -> None:
    """Starting copies of the optimum stay as duplicates unless unique_results frees their slots."""
    segment = Segment(sequence="G" * 12, sequence_type="dna")
    gen = RandomNucleotideGenerator(RandomNucleotideGeneratorConfig(masking_strategy=MaskingStrategy(num_mutations=2)))
    gen.assign(segment)
    constraint = Constraint(inputs=[segment], function=_non_g_constraint, function_config=_EmptyConfig())
    config = SurrogateOptimizerConfig(
        num_rounds=1, candidates_per_round=20, evaluations_per_round=5, num_results=3, unique_results=unique_results
    )
    opt = SurrogateOptimizer(
        constructs=[Construct([segment])], generators=[gen], constraints=[constraint], config=config
    )

    Program(optimizers=[opt], num_results=3, seed=0).run()

    sequences = [seq.sequence for seq in segment.result_sequences]
    assert sequences[0] == "G" * 12
    assert len(set(sequences)) == (3 if unique_results else 1)
    assert opt.energy_scores == sorted(opt.energy_scores)


@pytest.mark.parametrize("clustering", [None, Mmseqs2ClusteringConfig(min_seq_id=0.9)], ids=["off", "on"])
def test_diversity_clustering_keeps_best_per_cluster(
    monkeypatch: pytest.MonkeyPatch, clustering: Mmseqs2ClusteringConfig | None
) -> None:
    """Starting copies of the optimum share one cluster, so diversity keeps one and fills from other clusters."""
    calls = patch_clustering(monkeypatch)
    segment = Segment(sequence="G" * 12, sequence_type="dna")
    gen = RandomNucleotideGenerator(RandomNucleotideGeneratorConfig(masking_strategy=MaskingStrategy(num_mutations=2)))
    gen.assign(segment)
    constraint = Constraint(inputs=[segment], function=_non_g_constraint, function_config=_EmptyConfig())
    config = SurrogateOptimizerConfig(
        num_rounds=1, candidates_per_round=20, evaluations_per_round=5, num_results=3, diversity_clustering=clustering
    )
    assert SurrogateOptimizerConfig(num_rounds=1).diversity_clustering is None
    opt = SurrogateOptimizer(
        constructs=[Construct([segment])], generators=[gen], constraints=[constraint], config=config
    )

    Program(optimizers=[opt], num_results=3, seed=0).run()

    sequences = [seq.sequence for seq in segment.result_sequences]
    assert sequences.count("G" * 12) == (3 if clustering is None else 1)
    assert opt.energy_scores == sorted(opt.energy_scores)
    assert bool(calls) is (clustering is not None)
