"""Unit tests for the Borzoi track activity constraint."""

from types import SimpleNamespace

import numpy as np
import pytest
from proto_tools.tools.sequence_scoring.borzoi import BORZOI_CONTEXT, BORZOI_OUTPUT_FLANK, BorzoiTermGradient
from proto_tools.utils import GradientMetadata

from proto_language import borzoi_track_activity_constraint, borzoi_track_activity_gradient_backward
from proto_language.constraint import BorzoiTrackActivityConfig, BorzoiTrackInterval
from proto_language.core import Sequence


def test_borzoi_track_activity_batches_ensemble_predictions(monkeypatch):
    config = BorzoiTrackActivityConfig(
        borzoi_output_tracks=[2, 4],
        score_intervals=[BorzoiTrackInterval(start_bp=0, end_bp=2)],
        activity_threshold=10.0,
        batch_size=3,
    )
    captured = {}

    def fake_run_borzoi_ensemble(tool_input, tool_config):
        captured["tool_input"] = tool_input
        captured["tool_config"] = tool_config
        return SimpleNamespace(
            results=[
                SimpleNamespace(
                    predictions=np.full((4, 2, BORZOI_CONTEXT), 5.0, dtype=np.float32),
                    output_resolution=1.0,
                    output_start=0,
                )
            ]
        )

    monkeypatch.setitem(borzoi_track_activity_constraint.__globals__, "run_borzoi_ensemble", fake_run_borzoi_ensemble)

    (output,) = borzoi_track_activity_constraint(
        [(Sequence("AA", "dna"), Sequence("CG", "dna"), Sequence("TT", "dna"))],
        config,
    )

    assert len(captured["tool_input"].sequences[0].sequence) == BORZOI_CONTEXT
    assert captured["tool_input"].sequences[0].target_range.start == BORZOI_OUTPUT_FLANK
    assert captured["tool_input"].sequences[0].target_range.end == BORZOI_OUTPUT_FLANK + 2
    assert captured["tool_config"].batch_size == 3
    assert captured["tool_config"].output_tracks == [2, 4]
    assert output.score == 0.5
    assert output.metadata["borzoi_track_activity"] == 5.0


def test_borzoi_track_activity_minimize_direction(monkeypatch):
    config = BorzoiTrackActivityConfig(direction="minimize", activity_threshold=20.0)

    def fake_run_borzoi_ensemble(tool_input, tool_config):
        return SimpleNamespace(
            results=[
                SimpleNamespace(
                    predictions=np.full((4, 1, BORZOI_CONTEXT), 5.0, dtype=np.float32),
                    output_resolution=1.0,
                    output_start=0,
                )
            ]
        )

    monkeypatch.setitem(borzoi_track_activity_constraint.__globals__, "run_borzoi_ensemble", fake_run_borzoi_ensemble)

    (output,) = borzoi_track_activity_constraint(
        [(Sequence("AA", "dna"), Sequence("CG", "dna"), Sequence("TT", "dna"))],
        config,
    )

    assert output.score == 0.25


def test_borzoi_track_activity_rejects_out_of_range_interval(monkeypatch):
    config = BorzoiTrackActivityConfig(score_intervals=[BorzoiTrackInterval(start_bp=0, end_bp=3)])

    def fake_run_borzoi_ensemble(tool_input, tool_config):
        return SimpleNamespace(
            results=[
                SimpleNamespace(
                    predictions=np.ones((4, 1, BORZOI_CONTEXT), dtype=np.float32),
                    output_resolution=1.0,
                    output_start=0,
                )
            ]
        )

    monkeypatch.setitem(borzoi_track_activity_constraint.__globals__, "run_borzoi_ensemble", fake_run_borzoi_ensemble)

    with pytest.raises(ValueError, match="exceeds target length"):
        borzoi_track_activity_constraint(
            [(Sequence("AA", "dna"), Sequence("CG", "dna"), Sequence("TT", "dna"))],
            config,
        )


@pytest.mark.parametrize("direction", ["maximize", "minimize"])
def test_borzoi_track_activity_backward_matches_forward(monkeypatch, direction):
    config = BorzoiTrackActivityConfig(
        borzoi_output_tracks=[2, 4], direction=direction, activity_threshold=10.0, trim_prefix_bp=2
    )
    activities = {2: 3.0, 4: 5.0}
    pattern = np.arange(1, 4)[:, None] * np.array([1.0, 2.0, 3.0, 4.0])  # position-distinct

    def fake_run_borzoi_ensemble(tool_input, tool_config):
        preds = np.stack([np.full(BORZOI_CONTEXT, activities[t], dtype=np.float32) for t in tool_config.output_tracks])
        return SimpleNamespace(
            results=[SimpleNamespace(predictions=preds[None], output_resolution=32, output_start=BORZOI_OUTPUT_FLANK)]
        )

    calls = []

    def fake_run_borzoi_gradient(tool_input, tool_config):
        calls.append(len(tool_input.inputs))
        results = []
        for item in tool_input.inputs:
            basis = GradientMetadata.from_input(
                item.logits.root, vocab=list("ACGT"), temperature=1.0, positions=item.positions
            )
            factor = float(np.argmax(item.logits.root[0]) + 1)  # swapped candidates change the result
            terms = [
                BorzoiTermGradient(
                    term=term,
                    term_value=activities[term.track],
                    gradient=(factor * pattern).tolist(),
                    metadata=basis,
                )
                for term in tool_config.gradient_terms
            ]
            results.append(SimpleNamespace(terms=terms))
        return SimpleNamespace(results=results)

    globals_ = borzoi_track_activity_constraint.__globals__
    monkeypatch.setitem(globals_, "run_borzoi_ensemble", fake_run_borzoi_ensemble)
    monkeypatch.setitem(globals_, "run_borzoi_gradient", fake_run_borzoi_gradient)

    target = Sequence("ACGTA", "dna")
    target.logits = np.eye(4)[[0, 1, 2, 3, 0]]
    candidate = (Sequence("AA", "dna"), target, Sequence("TT", "dna"))
    other_target = Sequence("TTTTT", "dna")
    other_target.logits = np.eye(4)[[3, 3, 3, 3, 3]]
    other = (Sequence("AA", "dna"), other_target, Sequence("TT", "dna"))
    (forward,) = borzoi_track_activity_constraint([candidate], config)
    batched = borzoi_track_activity_gradient_backward([candidate, other], config=config)
    assert calls == [2] * 4  # one call per replicate
    singles = [borzoi_track_activity_gradient_backward([c], config=config)[0] for c in (candidate, other)]
    for got, want in zip(batched, singles, strict=True):
        assert got.loss == pytest.approx(want.loss)
        np.testing.assert_allclose(got.gradient[1], want.gradient[1])
    assert not np.allclose(singles[0].gradient[1], singles[1].gradient[1])
    backward = batched[0]

    assert backward.loss == pytest.approx(forward.score)
    flank_left, target_grad, flank_right = backward.gradient
    np.testing.assert_array_equal(flank_left, np.zeros((2, 4)))
    np.testing.assert_array_equal(flank_right, np.zeros((2, 4)))
    np.testing.assert_array_equal(target_grad[:2], np.zeros((2, 4)))
    scale = target_grad[2, 0]
    assert np.sign(scale) == (-1.0 if direction == "maximize" else 1.0)
    np.testing.assert_allclose(target_grad[2:], scale * pattern)


def test_borzoi_track_activity_backward_averages_replicates_like_forward(monkeypatch):
    config = BorzoiTrackActivityConfig(activity_threshold=100.0)
    replicate_activity = {"0": 10.0, "1": 20.0, "2": 30.0, "3": 60.0}
    pattern = np.arange(1, 3)[:, None] * np.array([1.0, 2.0, 3.0, 4.0])

    def fake_run_borzoi_ensemble(tool_input, tool_config):
        preds = np.stack(
            [np.full((1, BORZOI_CONTEXT), value, dtype=np.float32) for value in replicate_activity.values()]
        )
        return SimpleNamespace(
            results=[SimpleNamespace(predictions=preds, output_resolution=32, output_start=BORZOI_OUTPUT_FLANK)]
        )

    def fake_run_borzoi_gradient(tool_input, tool_config):
        value = replicate_activity[tool_config.replicate]
        (item,) = tool_input.inputs
        basis = GradientMetadata.from_input(
            item.logits.root, vocab=list("ACGT"), temperature=1.0, positions=item.positions
        )
        terms = [
            BorzoiTermGradient(term=term, term_value=value, gradient=(value * pattern).tolist(), metadata=basis)
            for term in tool_config.gradient_terms
        ]
        return SimpleNamespace(results=[SimpleNamespace(terms=terms)])

    globals_ = borzoi_track_activity_constraint.__globals__
    monkeypatch.setitem(globals_, "run_borzoi_ensemble", fake_run_borzoi_ensemble)
    monkeypatch.setitem(globals_, "run_borzoi_gradient", fake_run_borzoi_gradient)

    target = Sequence("AC", "dna")
    target.logits = np.eye(4)[[0, 1]]
    candidate = (Sequence("AA", "dna"), target, Sequence("TT", "dna"))
    (forward,) = borzoi_track_activity_constraint([candidate], config)
    (backward,) = borzoi_track_activity_gradient_backward([candidate], config=config)

    assert forward.metadata["borzoi_track_activity"] == pytest.approx(30.0)
    assert backward.loss == pytest.approx(forward.score)
    np.testing.assert_allclose(backward.gradient[1], -(30.0 / 100.0) * pattern)


def test_borzoi_track_activity_backward_requires_mean_reduce():
    target = Sequence("AC", "dna")
    target.logits = np.eye(4)[[0, 1]]
    config = BorzoiTrackActivityConfig(borzoi_ensemble_reduce_method="min")
    with pytest.raises(ValueError, match="borzoi_ensemble_reduce_method='mean'"):
        borzoi_track_activity_gradient_backward([(Sequence("AA", "dna"), target, Sequence("TT", "dna"))], config=config)
