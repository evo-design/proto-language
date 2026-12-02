"""Tests for GradientGuidedMutationGenerator."""

import numpy as np
import pytest
from proto_tools.transforms.masking import MaskingStrategy
from pydantic import BaseModel, ValidationError

from proto_language.core import Constraint, GradientConstraintOutput, Segment
from proto_language.generator import GradientGuidedMutationGenerator, GradientGuidedMutationGeneratorConfig


class _Cfg(BaseModel):
    pass


def _linear_constraint(segment: Segment, weights: np.ndarray) -> Constraint:
    """Analytic energy ``sum(weights * logits)`` whose gradient is ``weights``."""

    def backward(input_sequences, *, config, **kwargs):
        return [
            GradientConstraintOutput(gradient=(weights.copy(),), loss=float((weights * seq.logits).sum()))
            for (seq,) in input_sequences
        ]

    return Constraint(inputs=[segment], backward=backward, backward_config=_Cfg(), label="linear")


def _make(
    num_mutations: int = 1,
    fixed_positions: list[int] | None = None,
    scale: float = 1.0,
    relative_temperature: float = 0.01,
    weights: np.ndarray | None = None,
):
    seg = Segment(sequence="AAAAA", sequence_type="protein")
    if weights is None:
        weights = np.zeros((5, len(seg.ordered_vocab())))
        weights[2, seg.ordered_vocab().index("W")] = -10.0 * scale  # best substitution: A3W
        weights[0, seg.ordered_vocab().index("C")] = -5.0 * scale
    strategy = MaskingStrategy(num_mutations=num_mutations, fixed_positions=fixed_positions)
    cfg = GradientGuidedMutationGeneratorConfig(masking_strategy=strategy, relative_temperature=relative_temperature)
    gen = GradientGuidedMutationGenerator(cfg)
    gen.assign(seg)
    gen._bind_constraints([_linear_constraint(seg, weights)])
    return seg, gen


def test_prefers_largest_estimated_energy_drop() -> None:
    seg, gen = _make()
    gen.sample()
    assert seg.proposal_sequences[0].sequence == "AAWAA"
    assert seg.proposal_sequences[0].logits is None


def test_temperature_is_relative_to_the_estimate_spread() -> None:
    # Bounded [0, 1] energies give per-substitution estimates near 1e-3, which an absolute temperature
    # of 0.1 would flatten to a near-uniform draw; relative to their spread, 0.1 still picks the best.
    seg, gen = _make(scale=1e-4, relative_temperature=0.1)
    for _ in range(20):
        seg.proposal_sequences[0].sequence = "AAAAA"
        gen.sample()
        assert seg.proposal_sequences[0].sequence == "AAWAA"


def test_rounding_level_spread_draws_uniformly() -> None:
    # A gradient constant along each position estimates every substitution as no change; a 1e-12
    # perturbation at A3W is float32 rounding next to 5.0, so it must not decide the draw.
    seg = Segment(sequence="AAAAA", sequence_type="protein")
    weights = np.full((5, len(seg.ordered_vocab())), 5.0)
    weights[2, seg.ordered_vocab().index("W")] -= 1e-12
    seg, gen = _make(weights=weights)
    draws = []
    for _ in range(200):
        seg.proposal_sequences[0].sequence = "AAAAA"
        gen.sample()
        draws.append(seg.proposal_sequences[0].sequence)
    assert draws.count("AAWAA") < 20  # uniform gives ~2 of 200; greedy on the noise gives 200
    assert len(set(draws)) > 50


def test_old_temperature_field_is_rejected() -> None:
    # The field was renamed when its units changed, so a config written for raw units fails loudly.
    with pytest.raises(ValidationError, match="temperature"):
        GradientGuidedMutationGeneratorConfig(temperature=0.01)


def test_fixed_positions_never_mutated() -> None:
    seg, gen = _make(num_mutations=2, fixed_positions=[3])
    for _ in range(20):
        seg.proposal_sequences[0].sequence = "AAAAA"
        gen.sample()
        seq = seg.proposal_sequences[0].sequence
        assert seq[2] == "A"
        assert seq[0] == "C" and sum(a != "A" for a in seq) == 2


def test_no_differentiable_constraint_explains_missing_backward() -> None:
    from proto_language.constraint import parade_utr_activity_constraint

    seg = Segment(sequence="ACGT" * 5, sequence_type="dna")
    gen = GradientGuidedMutationGenerator(GradientGuidedMutationGeneratorConfig())
    gen.assign(seg)
    gen._bind_constraints(
        [Constraint(inputs=[seg], function=parade_utr_activity_constraint, function_config={"device": "cpu"})]
    )
    with pytest.raises(RuntimeError, match=r"ConstraintRegistry.create\('parade-utr-activity'"):
        gen.sample()
