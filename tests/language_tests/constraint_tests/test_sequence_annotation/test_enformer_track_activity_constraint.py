"""Unit tests for the Enformer track activity constraint."""

from types import SimpleNamespace

import numpy as np
import pytest
from proto_tools.tools.sequence_scoring.enformer import ENFORMER_OUTPUT, EnformerTermGradient

from proto_language import enformer_track_activity_constraint, enformer_track_activity_gradient_backward
from proto_language.constraint import EnformerTrackActivityConfig, TrackInterval
from proto_language.core import Sequence

# Per-bin activity is the bin index; track 3 is twice track 1.
_BINS = np.arange(ENFORMER_OUTPUT, dtype=float)
_TRACK_SCALE = {1: 1.0, 3: 2.0}


def _config(**overrides: int) -> EnformerTrackActivityConfig:
    return EnformerTrackActivityConfig(
        **overrides,
        enformer_output_tracks=[1, 3],
        score_intervals=[TrackInterval(start_bp=0, end_bp=256), TrackInterval(start_bp=384, end_bp=400)],
        activity_threshold=10.0,
    )


def _candidate(target: str) -> tuple[Sequence, ...]:
    onehot = np.eye(4)[["ACGT".index(base) for base in target]]
    return (Sequence("AA", "dna"), Sequence(target, "dna", logits=onehot), Sequence("TT", "dna"))


def _fake_run_enformer(tool_input, tool_config):
    preds = np.stack([_BINS * _TRACK_SCALE[t] for t in tool_config.output_tracks], axis=1)
    return SimpleNamespace(
        results=[
            SimpleNamespace(prediction=preds.tolist(), output_start=w.target_range.start, output_resolution=128)
            for w in tool_input.sequences
        ]
    )


def _pattern(n: int) -> np.ndarray:
    """Position-distinct gradient so offset or packing errors change the result."""
    return np.arange(1, n + 1)[:, None] * np.array([1.0, 2.0, 3.0, 4.0])


def _fake_run_enformer_gradient(tool_input, tool_config):
    results = []
    for candidate in tool_input.inputs:
        # Scale by the first relaxed base so swapped candidates change the result.
        factor = float(np.argmax(candidate.logits.root[0]) + 1)
        terms = [
            EnformerTermGradient(
                term=term,
                term_value=float(_BINS[term.bin_start - 1 : term.bin_end].mean() * _TRACK_SCALE[term.track]),
                gradient=(factor * _pattern(len(candidate.positions))).tolist(),
                metadata={
                    "vocab": ["A", "C", "G", "T"],
                    "coordinate_space": "logits",
                    "length": len(candidate.positions),
                    "input_fingerprint": "x",
                },
            )
            for term in tool_config.gradient_terms
        ]
        results.append(SimpleNamespace(terms=terms))
    return SimpleNamespace(results=results)


def test_forward_scores_configured_tracks_and_intervals(monkeypatch):
    monkeypatch.setitem(enformer_track_activity_constraint.__globals__, "run_enformer", _fake_run_enformer)
    (output,) = enformer_track_activity_constraint([_candidate("ACGT" * 100)], _config())
    # Bins 0, 1, 3 averaged, then tracks scaled 1x and 2x: mean(4/3, 8/3) = 2.
    assert output.metadata["enformer_track_activity"] == pytest.approx(2.0)
    assert output.score == pytest.approx(0.8)


def test_backward_loss_matches_forward_score(monkeypatch):
    calls = []

    def counting_gradient(tool_input, tool_config):
        calls.append(len(tool_input.inputs))
        return _fake_run_enformer_gradient(tool_input, tool_config)

    monkeypatch.setitem(enformer_track_activity_constraint.__globals__, "run_enformer", _fake_run_enformer)
    monkeypatch.setitem(
        enformer_track_activity_gradient_backward.__globals__, "run_enformer_gradient", counting_gradient
    )
    candidate, other = _candidate("ACGT" * 102), _candidate("TGCA" * 102)
    config = _config(trim_prefix_bp=8)
    (forward,) = enformer_track_activity_constraint([candidate], config)
    batched = enformer_track_activity_gradient_backward([candidate, other], config=config)
    assert calls == [2]
    singles = [enformer_track_activity_gradient_backward([c], config=config)[0] for c in (candidate, other)]
    for got, want in zip(batched, singles, strict=True):
        assert got.loss == pytest.approx(want.loss)
        np.testing.assert_allclose(got.gradient[1], want.gradient[1])
    assert not np.allclose(singles[0].gradient[1], singles[1].gradient[1])

    backward = batched[0]
    assert backward.loss == pytest.approx(forward.score)
    flank_left, target, flank_right = backward.gradient
    np.testing.assert_array_equal(flank_left, np.zeros((2, 4)))
    np.testing.assert_array_equal(flank_right, np.zeros((2, 4)))
    np.testing.assert_array_equal(target[:8], np.zeros((8, 4)))
    scale = target[8, 0]
    assert scale < 0
    np.testing.assert_allclose(target[8:], scale * _pattern(400))


def test_invalid_track_raises():
    with pytest.raises(ValueError, match="tracks must be in"):
        EnformerTrackActivityConfig(organism="mouse", enformer_output_tracks=[1643])
