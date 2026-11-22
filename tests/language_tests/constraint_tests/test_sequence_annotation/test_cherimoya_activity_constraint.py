"""Tests for the Cherimoya activity constraint (forward scoring + gradient backward)."""

import math
from types import SimpleNamespace

import numpy as np
import pytest
from proto_tools.tools.sequence_scoring.cherimoya.cherimoya_gradient import CherimoyaGradientOutput
from proto_tools.tools.sequence_scoring.cherimoya.shared_data_models import CherimoyaScoreMetrics

from proto_language import (
    CherimoyaActivityConfig,
    cherimoya_activity_constraint,
    cherimoya_activity_gradient_backward,
)
from proto_language.core import Sequence
from proto_language.utils import sigmoid_score

_MODELS = ["ENCSR000EOT", "ENCSR000EMT"]
_TARGET = "ACGTACGTAC"
_CONTEXT = "A" * ((2114 - len(_TARGET)) // 2)


def _config(**overrides: object) -> CherimoyaActivityConfig:
    fields = {"models": _MODELS, "context_left": _CONTEXT, "context_right": _CONTEXT, **overrides}
    return CherimoyaActivityConfig(**fields)  # type: ignore[arg-type]


def _one_hot_sequence(sequence: str) -> Sequence:
    seq = Sequence(sequence, "dna")
    seq.logits = np.array([np.eye(4)["ACGT".index(base)] for base in sequence])
    return seq


def _patch(monkeypatch: pytest.MonkeyPatch, signals: dict[str, float], captured: dict[str, object]) -> None:
    def fake_score(tool_input, tool_config):  # type: ignore[no-untyped-def]
        captured["score_input"] = tool_input.sequences
        scores = [
            {"model": model, "log_counts": value, "target_counts": math.expm1(value)}
            for model, value in signals.items()
        ]
        return SimpleNamespace(
            results=[SimpleNamespace(scores=[CherimoyaScoreMetrics.model_validate(s) for s in scores])]
        )

    def fake_gradient(tool_input, tool_config):  # type: ignore[no-untyped-def]
        captured["terms"] = tool_config.gradient_terms
        batch = len(tool_input.inputs)
        length = len(tool_input.inputs[0].root)
        payload = {
            "terms": [
                {
                    "id": term.id,
                    "model": term.model,
                    "folds": list(term.folds),
                    "values": [signals[term.model]] * batch,
                    "gradients": [np.full((length, 4), float(i + 1)).tolist() for _ in range(batch)],
                }
                for i, term in enumerate(tool_config.gradient_terms)
            ],
            "metrics": {"batch_size": batch},
            "vocab": list("ACGT"),
        }
        matrices = [item.root for item in tool_input.inputs]
        return CherimoyaGradientOutput.from_batch(payload, [], matrices=matrices, temperature=1.0)

    module_globals = cherimoya_activity_constraint.__globals__
    monkeypatch.setitem(module_globals, "run_cherimoya_score", fake_score)
    monkeypatch.setitem(module_globals, "run_cherimoya_gradient", fake_gradient)


def test_forward_averages_per_model_sigmoid_energies(monkeypatch: pytest.MonkeyPatch) -> None:
    signals = {"ENCSR000EOT": 6.0, "ENCSR000EMT": 3.0}
    captured: dict[str, object] = {}
    _patch(monkeypatch, signals, captured)

    (output,) = cherimoya_activity_constraint([(Sequence(_TARGET, "dna"),)], _config())

    expected = sum(1.0 - sigmoid_score(v, 4.5, slope=1.0) for v in signals.values()) / 2
    assert output.score == pytest.approx(expected)
    assert output.metadata["cherimoya_signal"] == signals
    (window,) = captured["score_input"]  # type: ignore[misc]
    assert len(window.sequence) == 2114


def test_forward_rejects_mismatched_result_count(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch(monkeypatch, {"ENCSR000EOT": 6.0, "ENCSR000EMT": 3.0}, {})  # fake returns one result
    two = [(Sequence(_TARGET, "dna"),), (Sequence(_TARGET, "dna"),)]
    with pytest.raises(ValueError, match="1 results for 2 inputs"):
        cherimoya_activity_constraint(two, _config())


@pytest.mark.parametrize(
    ("direction", "quantity", "overrides"),
    [("max", "log_counts", {}), ("min", "log_target_counts", {"target_start": 2, "target_end": 8})],
)
def test_backward_loss_matches_forward_on_one_hot(
    monkeypatch: pytest.MonkeyPatch, direction: str, quantity: str, overrides: dict[str, int]
) -> None:
    signals = {"ENCSR000EOT": 5.0, "ENCSR000EMT": 2.0}
    captured: dict[str, object] = {}
    _patch(monkeypatch, signals, captured)
    config = _config(direction=direction, quantity=quantity, **overrides)

    (forward,) = cherimoya_activity_constraint([(Sequence(_TARGET, "dna"),)], config)
    (backward,) = cherimoya_activity_gradient_backward([(_one_hot_sequence(_TARGET),)], config=config)

    assert backward.loss == pytest.approx(forward.score)
    assert [term.id for term in captured["terms"]] == [quantity, quantity]  # type: ignore[attr-defined]
    (gradient,) = backward.gradient
    assert gradient.shape == (len(_TARGET), 4)
    # Chain rule: mean over models of dsigmoid-goal/dvalue times each term's raw gradient (1, 2).
    sign = -1.0 if direction == "max" else 1.0
    slopes = [sigmoid_score(v, 4.5, slope=1.0) * (1 - sigmoid_score(v, 4.5, slope=1.0)) for v in signals.values()]
    np.testing.assert_allclose(gradient, sign * (slopes[0] * 1.0 + slopes[1] * 2.0) / 2)
