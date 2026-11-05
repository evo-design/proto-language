"""Tests for the PARADE UTR cell-type-specificity constraint (forward + gradient)."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from proto_tools import ParadeGradientOutput

from proto_language import (
    ParadeUTRSpecificityConfig,
    parade_utr_specificity_constraint,
    parade_utr_specificity_gradient_backward,
)
from proto_language.constraint.constraint_registry import ConstraintRegistry, InputSlot
from proto_language.core import Constraint, Segment, Sequence
from proto_language.utils import sigmoid_score

_MODULE = "proto_language.constraint.rna_expression.parade_utr_specificity_constraint"


def _seq(sequence: str, logits: np.ndarray | None = None) -> Sequence:
    seq = Sequence(sequence, "dna")
    if logits is not None:
        seq.logits = logits
    return seq


def _gradient_output(
    gradient: list, on_activities: list[float], off_activities: list[float], gradient_scale: float = 1.0
) -> ParadeGradientOutput:
    """Build a ParadeGradientOutput with raw c2 (on) and c6 (off) terms per sample (gradient is B x L x 4)."""
    payload = {
        "terms": [
            {"cell_type": "c2", "values": on_activities, "gradients": gradient},
            {
                "cell_type": "c6",
                "values": off_activities,
                "gradients": [(gradient_scale * np.asarray(item)).tolist() for item in gradient],
            },
        ],
        "metrics": {"batch_size": len(gradient)},
        "vocab": ["A", "C", "G", "T"],
    }
    matrices = [np.zeros((len(item), 4)).tolist() for item in gradient]
    return ParadeGradientOutput.from_batch(payload, matrices=matrices, temperature=1.0)


def _specificity_loss(on_activity: float, off_activity: float) -> float:
    """Default-config loss: ``0.5 * (1 - sigmoid(on - 2)) + 0.5 * sigmoid(off - 2)``."""
    return 0.5 * (1.0 - sigmoid_score(on_activity, 2.0, slope=1.0)) + 0.5 * sigmoid_score(off_activity, 2.0, slope=1.0)


class TestForward:
    @pytest.mark.parametrize(
        ("on_activity", "off_activity"),
        [(5.0, 1.0), (1.0, 5.0), (2.0, 2.0)],
    )
    def test_parametrized_scoring_formula(self, on_activity: float, off_activity: float) -> None:
        config = ParadeUTRSpecificityConfig(device="cpu")
        with patch(f"{_MODULE}.run_parade_activity") as mock_run:
            mock_run.return_value = SimpleNamespace(
                results=[SimpleNamespace(scores={"c2": on_activity, "c6": off_activity})]
            )
            (result,) = parade_utr_specificity_constraint([(_seq("ACGT"),)], config)
        expected = 0.5 * (
            (1.0 - sigmoid_score(on_activity, config.sigmoid_center, slope=1.0 / config.sigmoid_scale))
            + sigmoid_score(off_activity, config.sigmoid_center, slope=1.0 / config.sigmoid_scale)
        )
        assert result.score == pytest.approx(expected)

    def test_high_on_minus_off_gives_low_energy(self) -> None:
        with patch(f"{_MODULE}.run_parade_activity") as mock_run:
            mock_run.return_value = SimpleNamespace(results=[SimpleNamespace(scores={"c2": 5.0, "c6": 1.0})])
            (result,) = parade_utr_specificity_constraint(
                [(_seq("ACGT" * 12 + "AC"),)],
                ParadeUTRSpecificityConfig(construct_type="utr5", on_target="c2", off_target="c6", device="cpu"),
            )
        expected = 0.5 * ((1.0 - sigmoid_score(5.0, 2.0, slope=1.0)) + sigmoid_score(1.0, 2.0, slope=1.0))
        assert result.score == pytest.approx(expected)
        assert result.metadata["on_activity"] == 5.0
        assert result.metadata["off_activity"] == 1.0
        assert result.metadata["specificity"] == 4.0
        # forward requests both cell codes from the tool
        _, tool_config = mock_run.call_args[0]
        assert tool_config.cell_types == ["c2", "c6"]

    def test_negative_gap_gives_high_energy(self) -> None:
        with patch(f"{_MODULE}.run_parade_activity") as mock_run:
            mock_run.return_value = SimpleNamespace(results=[SimpleNamespace(scores={"c2": 1.0, "c6": 5.0})])
            (result,) = parade_utr_specificity_constraint(
                [(_seq("ACGTACGT"),)],
                ParadeUTRSpecificityConfig(on_target="c2", off_target="c6", device="cpu"),
            )
        assert result.score > 0.8  # off > on -> high (bad) energy

    def test_extreme_activities_are_numerically_stable(self) -> None:
        with patch(f"{_MODULE}.run_parade_activity") as mock_run:
            mock_run.return_value = SimpleNamespace(results=[SimpleNamespace(scores={"c2": -1000.0, "c6": 1000.0})])
            (result,) = parade_utr_specificity_constraint(
                [(_seq("ACGT"),)],
                ParadeUTRSpecificityConfig(sigmoid_scale=0.001, device="cpu"),
            )
        assert result.score == 1.0

    def test_rejects_nonfinite_tool_activity(self) -> None:
        with patch(f"{_MODULE}.run_parade_activity") as mock_run:
            mock_run.return_value = SimpleNamespace(results=[SimpleNamespace(scores={"c2": float("nan"), "c6": 1.0})])
            with pytest.raises(ValueError, match="non-finite specificity activities"):
                parade_utr_specificity_constraint([(_seq("ACGT"),)], ParadeUTRSpecificityConfig(device="cpu"))

    def test_rejects_overflowed_specificity_difference(self) -> None:
        with patch(f"{_MODULE}.run_parade_activity") as mock_run:
            mock_run.return_value = SimpleNamespace(results=[SimpleNamespace(scores={"c2": 1e308, "c6": -1e308})])
            with pytest.raises(ValueError, match="specificity difference is non-finite"):
                parade_utr_specificity_constraint([(_seq("ACGT"),)], ParadeUTRSpecificityConfig(device="cpu"))

    def test_empty_input_returns_empty(self) -> None:
        assert parade_utr_specificity_constraint([], ParadeUTRSpecificityConfig()) == []

    def test_evaluate_propagates_metadata(self) -> None:
        segment = Segment(sequence="ACGT", sequence_type="dna")
        constraint = Constraint(
            inputs=[segment],
            function=parade_utr_specificity_constraint,
            function_config=ParadeUTRSpecificityConfig(device="cpu"),
        )
        with patch(f"{_MODULE}.run_parade_activity") as mock_run:
            mock_run.return_value = SimpleNamespace(results=[SimpleNamespace(scores={"c2": 4.0, "c6": 1.0})])
            constraint.evaluate()
        data = segment.proposal_sequences[0]._constraints_metadata["parade_utr_specificity_constraint"]["data"]
        assert data["specificity"] == 3.0

    def test_rna_evaluate_propagates_metadata(self) -> None:
        segment = Segment(sequence="ACGU", sequence_type="rna")
        constraint = Constraint(
            inputs=[segment],
            function=parade_utr_specificity_constraint,
            function_config=ParadeUTRSpecificityConfig(device="cpu"),
        )
        with patch(f"{_MODULE}.run_parade_activity") as mock_run:
            mock_run.return_value = SimpleNamespace(results=[SimpleNamespace(scores={"c2": 4.0, "c6": 1.0})])
            constraint.evaluate()
        data = segment.proposal_sequences[0]._constraints_metadata["parade_utr_specificity_constraint"]["data"]
        assert data["specificity"] == 3.0


class TestBackward:
    def test_two_loss_terms_on_max_off_min(self) -> None:
        grad_LxC = [[0.05, -0.05, 0.1, -0.1]] * 4
        with patch(f"{_MODULE}.run_parade_gradient") as mock_run:
            mock_run.return_value = _gradient_output([grad_LxC], [3.0], [1.0], gradient_scale=2.0)
            (result,) = parade_utr_specificity_gradient_backward(
                [(_seq("ACGT", np.ones((4, 4)) / 4.0),)],
                config=ParadeUTRSpecificityConfig(
                    construct_type="utr5", on_target="c2", off_target="c6", temperature=0.9, device="cpu"
                ),
            )
        tool_input, tool_config = mock_run.call_args[0]
        assert tool_input.temperature == 0.9
        assert tool_config.compute_gradient is True
        assert [term.cell_type for term in tool_config.gradient_terms] == ["c2", "c6"]
        # 0.5 * d(1 - sigmoid)/d(on) * grad_on + 0.5 * d(sigmoid)/d(off) * grad_off
        p_on, p_off = sigmoid_score(3.0, 2.0, slope=1.0), sigmoid_score(1.0, 2.0, slope=1.0)
        expected = 0.5 * (-p_on * (1.0 - p_on) + 2.0 * p_off * (1.0 - p_off)) * np.asarray(grad_LxC)
        assert len(result.gradient) == 1 and result.gradient[0].shape == (4, 4)
        np.testing.assert_allclose(result.gradient[0], expected)
        assert result.loss == pytest.approx(_specificity_loss(3.0, 1.0))
        assert [(term["cell_type"], term["direction"], term["weight"]) for term in result.metrics["loss_terms"]] == [
            ("c2", "max", 0.5),
            ("c6", "min", 0.5),
        ]
        assert result.metrics["on_target"] == "c2" and result.metrics["off_target"] == "c6"

    def test_optimizer_relaxation_is_forwarded(self) -> None:
        grad = [[[0.0, 0.0, 0.0, 0.0]] * 4]
        with patch(f"{_MODULE}.run_parade_gradient") as mock_run:
            mock_run.return_value = _gradient_output(grad, [3.0], [1.0])
            parade_utr_specificity_gradient_backward(
                [(_seq("ACGT", np.zeros((4, 4))),)],
                config=ParadeUTRSpecificityConfig(device="cpu"),
                temperature=0.6,
                soft=0.2,
                hard=0.7,
            )
        tool_input, tool_config = mock_run.call_args.args
        assert tool_input.temperature == 0.6
        assert tool_config.soft == 0.2 and tool_config.hard == 0.7

    def test_batches_and_preserves_per_proposal_losses(self) -> None:
        gradients = [
            [[0.1, 0.0, 0.0, 0.0]] * 4,
            [[0.0, 0.1, 0.0, 0.0]] * 4,
        ]
        with patch(f"{_MODULE}.run_parade_gradient") as mock_run:
            mock_run.return_value = _gradient_output(gradients, [1.0, 4.0], [3.0, 1.0])
            results = parade_utr_specificity_gradient_backward(
                [(_seq("ACGT", np.zeros((4, 4))),), (_seq("TGCA", np.zeros((4, 4))),)],
                config=ParadeUTRSpecificityConfig(batch_size=2, device="cpu"),
            )
        assert mock_run.call_count == 1
        assert [result.loss for result in results] == pytest.approx(
            [_specificity_loss(1.0, 3.0), _specificity_loss(4.0, 1.0)]
        )
        assert [result.metrics["c2"] for result in results] == [1.0, 4.0]

    def test_reports_activities_and_loss_terms(self) -> None:
        with patch(f"{_MODULE}.run_parade_gradient") as mock_run:
            mock_run.return_value = _gradient_output([[[0.0, 0.0, 0.0, 0.0]] * 4], [4.0], [1.5])
            (result,) = parade_utr_specificity_gradient_backward(
                [(_seq("ACGT", np.zeros((4, 4))),)],
                config=ParadeUTRSpecificityConfig(device="cpu"),
            )
        assert result.metrics["on_activity"] == result.metrics["c2"] == 4.0
        assert result.metrics["off_activity"] == result.metrics["c6"] == 1.5
        assert result.metrics["specificity"] == 2.5
        assert sum(term["weighted_score"] for term in result.metrics["loss_terms"]) == pytest.approx(result.loss)
        assert result.metrics["loss"] == result.metrics["parade_loss"] == result.loss

    def test_mixed_length_grouping_preserves_order(self) -> None:
        with patch(f"{_MODULE}.run_parade_gradient") as mock_run:
            mock_run.side_effect = [
                _gradient_output([[[0.0] * 4] * 4, [[0.0] * 4] * 4], [4.0, 2.0], [1.0, 1.0]),
                _gradient_output([[[0.0] * 4] * 5], [3.0], [1.0]),
            ]
            results = parade_utr_specificity_gradient_backward(
                [
                    (_seq("ACGT", np.zeros((4, 4))),),
                    (_seq("ACGTA", np.zeros((5, 4))),),
                    (_seq("TGCA", np.zeros((4, 4))),),
                ],
                config=ParadeUTRSpecificityConfig(batch_size=2, device="cpu"),
            )
        assert mock_run.call_count == 2
        assert [result.loss for result in results] == pytest.approx(
            [_specificity_loss(4.0, 1.0), _specificity_loss(3.0, 1.0), _specificity_loss(2.0, 1.0)]
        )
        assert [result.gradient[0].shape for result in results] == [(4, 4), (5, 4), (4, 4)]

    def test_rejects_noncanonical_vocabulary(self) -> None:
        seq = Sequence("ACGN", "dna", valid_chars={"A", "C", "G", "N"})
        seq.logits = np.zeros((4, 4))
        with pytest.raises(ValueError, match="canonical DNA/RNA logits"):
            parade_utr_specificity_gradient_backward([(seq,)], config=ParadeUTRSpecificityConfig(device="cpu"))

    def test_rejects_logit_length_mismatch(self) -> None:
        with pytest.raises(ValueError, match="L matches the sequence length"):
            parade_utr_specificity_gradient_backward(
                [(_seq("ACGT", np.zeros((5, 4))),)], config=ParadeUTRSpecificityConfig(device="cpu")
            )

    def test_rejects_gradient_shape_mismatch(self) -> None:
        with patch(f"{_MODULE}.run_parade_gradient") as mock_run:
            mock_run.return_value = _gradient_output([[[0.0, 0.0, 0.0, 0.0]] * 3], [3.0], [1.0])
            with pytest.raises(ValueError, match=r"specificity gradient with shape \(3, 4\).+expected \(4, 4\)"):
                parade_utr_specificity_gradient_backward(
                    [(_seq("ACGT", np.zeros((4, 4))),)], config=ParadeUTRSpecificityConfig(device="cpu")
                )

    @pytest.mark.parametrize("result_count", [0, 2])
    def test_rejects_gradient_output_cardinality_mismatch(self, result_count: int) -> None:
        with patch(f"{_MODULE}.run_parade_gradient") as mock_run:
            mock_run.return_value = _gradient_output(
                [[[0.0] * 4] * 4] * result_count, [3.0] * result_count, [1.0] * result_count
            )
            with pytest.raises(ValueError, match="gradient output cardinality mismatch"):
                parade_utr_specificity_gradient_backward(
                    [(_seq("ACGT", np.zeros((4, 4))),)], config=ParadeUTRSpecificityConfig(device="cpu")
                )

    def test_accepts_rna_logits_in_acgu_order(self) -> None:
        sequence = Sequence("ACGU", "rna")
        sequence.logits = np.zeros((4, 4))
        with patch(f"{_MODULE}.run_parade_gradient") as mock_run:
            mock_run.return_value = _gradient_output([[[0.0, 0.0, 0.0, 0.0]] * 4], [3.0], [1.0])
            (result,) = parade_utr_specificity_gradient_backward(
                [(sequence,)], config=ParadeUTRSpecificityConfig(device="cpu")
            )
        assert [matrix.root for matrix in mock_run.call_args.args[0].inputs] == [np.zeros((4, 4)).tolist()]
        assert result.gradient[0].shape == (4, 4)

    def test_rejects_subnormal_scheduled_temperature(self) -> None:
        with pytest.raises(ValueError, match="gradient temperature"):
            parade_utr_specificity_gradient_backward(
                [(_seq("ACGT", np.zeros((4, 4))),)],
                config=ParadeUTRSpecificityConfig(device="cpu"),
                temperature=5e-324,
            )

    @pytest.mark.parametrize(
        ("gradient_value", "on_activity", "off_activity", "message"),
        [
            (float("inf"), 3.0, 1.0, "non-finite specificity gradient"),
            (0.0, float("nan"), 1.0, "non-finite gradient activity"),
            (0.0, 1e308, -1e308, "non-finite gradient specificity activities"),
        ],
    )
    def test_rejects_nonfinite_gradient_outputs(
        self, gradient_value: float, on_activity: float, off_activity: float, message: str
    ) -> None:
        with patch(f"{_MODULE}.run_parade_gradient") as mock_run:
            mock_run.return_value = _gradient_output(
                [[[gradient_value, 0.0, 0.0, 0.0]] * 4], [on_activity], [off_activity]
            )
            with pytest.raises(ValueError, match=message):
                parade_utr_specificity_gradient_backward(
                    [(_seq("ACGT", np.zeros((4, 4))),)],
                    config=ParadeUTRSpecificityConfig(device="cpu"),
                )

    def test_empty_input_returns_empty(self) -> None:
        assert parade_utr_specificity_gradient_backward([], config=ParadeUTRSpecificityConfig()) == []


class TestConfigAndRegistry:
    def test_rejects_identical_targets(self) -> None:
        with pytest.raises(ValueError, match="must differ"):
            ParadeUTRSpecificityConfig(on_target="c2", off_target="c2")

    def test_rejects_offpanel_target(self) -> None:
        with pytest.raises(ValueError, match="not in the utr5 panel"):
            ParadeUTRSpecificityConfig(construct_type="utr5", on_target="c13", off_target="c2")

    @pytest.mark.parametrize("field", ["sigmoid_center", "sigmoid_scale", "temperature"])
    def test_rejects_nonfinite_gradient_config(self, field: str) -> None:
        with pytest.raises(ValueError):
            ParadeUTRSpecificityConfig(**{field: float("nan")})

    def test_rejects_protein_input(self) -> None:
        segment = Segment(sequence="MKT", sequence_type="protein")
        with pytest.raises(TypeError, match="does not support sequence type 'protein'"):
            Constraint(
                inputs=[segment],
                function=parade_utr_specificity_constraint,
                function_config=ParadeUTRSpecificityConfig(),
            )

    def test_registers_dual_mode_with_one_logits_slot(self) -> None:
        spec = ConstraintRegistry.get("parade-utr-specificity")
        assert spec.mode == "dual"
        assert spec.function is parade_utr_specificity_constraint
        assert spec.backward is parade_utr_specificity_gradient_backward
        assert spec.input_labels == [InputSlot(label="Sequence", requires_logits=True)]


@pytest.mark.uses_gpu
@pytest.mark.slow
def test_real_model_forward_backward_consistency() -> None:
    """Forward sequence scoring and hard-forward gradient mode share one specificity objective."""
    sequence = "ACGT" * 12 + "AC"
    config = ParadeUTRSpecificityConfig(construct_type="utr5", on_target="c2", off_target="c6", device="cuda")
    (forward,) = parade_utr_specificity_constraint([(Sequence(sequence, "dna"),)], config)

    gradient_sequence = Sequence(sequence, "dna")
    logits = np.full((len(sequence), 4), -20.0)
    nucleotide_index = {base: idx for idx, base in enumerate("ACGT")}
    for position, base in enumerate(sequence):
        logits[position, nucleotide_index[base]] = 20.0
    gradient_sequence.logits = logits
    (backward,) = parade_utr_specificity_gradient_backward(
        [(gradient_sequence,)], config=config, temperature=1.0, soft=1.0, hard=1.0
    )

    # The two paths run the model separately, so they agree to float32 noise rather than exactly.
    assert forward.score == pytest.approx(backward.loss, rel=1e-4, abs=1e-6)
    assert backward.metrics["on_activity"] == pytest.approx(forward.metadata["on_activity"], rel=1e-4)
    assert backward.metrics["off_activity"] == pytest.approx(forward.metadata["off_activity"], rel=1e-4)
    assert np.isfinite(backward.gradient[0]).all()
    assert np.any(backward.gradient[0] != 0.0)
