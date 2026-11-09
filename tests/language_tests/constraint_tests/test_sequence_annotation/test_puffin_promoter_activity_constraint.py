"""Tests for the Puffin promoter activity constraint's gradient backward."""

from types import SimpleNamespace

import numpy as np
import pytest
from proto_tools.tools.sequence_scoring.puffin.puffin_gradient import (
    PuffinGradientOutput,
    PuffinGradientResult,
    PuffinSignalTerm,
    PuffinTermGradient,
)
from proto_tools.tools.sequence_scoring.puffin.puffin_prediction import PUFFIN_PADDING, TRACK_NAMES
from proto_tools.utils import GradientMetadata

from proto_language import (
    PuffinPromoterActivityConfig,
    puffin_promoter_activity_constraint,
    puffin_promoter_activity_gradient_backward,
)
from proto_language.core import Sequence

_TRACKS = ["ENCODE_CAGE+", "GRO_CAP+"]
_TARGET = "ACGTACGTAC"


def _config(**overrides: object) -> PuffinPromoterActivityConfig:
    fields = {
        "left_context": "A" * PUFFIN_PADDING,
        "right_context": "T" * PUFFIN_PADDING,
        "track_names": _TRACKS,
        "score_interval": (2, 6),
        "activity_threshold": 4.0,
        "sharpness_weight": 0.0,
        **overrides,
    }
    return PuffinPromoterActivityConfig(**fields)  # type: ignore[arg-type]


def _one_hot_sequence(sequence: str) -> Sequence:
    seq = Sequence(sequence, "dna")
    seq.logits = np.array([np.eye(4)["ACGT".index(base)] for base in sequence])
    return seq


@pytest.mark.parametrize("direction", ["maximize", "minimize"])
def test_backward_loss_matches_forward_on_one_hot(monkeypatch: pytest.MonkeyPatch, direction: str) -> None:
    config = _config(direction=direction)
    predictions = np.zeros((len(_TARGET), len(TRACK_NAMES)))
    predictions[:, TRACK_NAMES.index("ENCODE_CAGE+")] = np.arange(len(_TARGET), dtype=float)
    predictions[:, TRACK_NAMES.index("GRO_CAP+")] = 1.0
    track_means = {name: float(predictions[2:6, TRACK_NAMES.index(name)].mean()) for name in _TRACKS}
    raw_gradients = {"ENCODE_CAGE+": 1.0, "GRO_CAP+": 3.0}
    captured: dict[str, object] = {}

    def fake_predict(tool_input: object, tool_config: object) -> SimpleNamespace:
        return SimpleNamespace(results=[SimpleNamespace(predictions=predictions.tolist())])

    def fake_gradient(tool_input, tool_config):  # type: ignore[no-untyped-def]
        captured["terms"] = tool_config.gradient_terms
        (matrix,) = tool_input.inputs
        length = len(matrix.root)
        captured["length"] = length
        metadata = GradientMetadata.from_input(matrix.root, vocab=list("ACGT"), temperature=1.0, soft=1.0, hard=0.0)
        terms = [
            PuffinTermGradient(
                term=term,
                term_value=track_means[term.track],
                gradient=np.full((length, 4), raw_gradients[term.track]).tolist(),
                metadata=metadata,
            )
            for term in tool_config.gradient_terms
        ]
        return PuffinGradientOutput(results=[PuffinGradientResult(terms=terms, metrics={})], vocab=list("ACGT"))

    module_globals = puffin_promoter_activity_constraint.__globals__
    monkeypatch.setitem(module_globals, "run_puffin_prediction", fake_predict)
    monkeypatch.setitem(module_globals, "run_puffin_gradient", fake_gradient)

    (forward,) = puffin_promoter_activity_constraint([(Sequence(_TARGET, "dna"),)], config)
    (backward,) = puffin_promoter_activity_gradient_backward([(_one_hot_sequence(_TARGET),)], config=config)

    assert backward.loss == pytest.approx(forward.score)
    assert captured["length"] == len(_TARGET) + 2 * PUFFIN_PADDING
    assert captured["terms"] == [PuffinSignalTerm(track=name, position_start=3, position_end=6) for name in _TRACKS]
    (gradient,) = backward.gradient
    assert gradient.shape == (len(_TARGET), 4)
    # Unclamped clipped-linear slope (+-1/threshold) times the mean raw gradient (1 + 3) / 2.
    sign = -1.0 if direction == "maximize" else 1.0
    np.testing.assert_allclose(gradient, sign / 4.0 * 2.0)


@pytest.mark.parametrize(
    ("overrides", "kwargs", "match"),
    [({"sharpness_weight": 1.0}, {}, "sharpness_weight=0"), ({}, {"soft": 0.5}, "soft=1 or hard=1")],
)
def test_backward_rejects_unsupported_settings(
    overrides: dict[str, float], kwargs: dict[str, float], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        puffin_promoter_activity_gradient_backward(
            [(_one_hot_sequence(_TARGET),)], config=_config(**overrides), **kwargs
        )
