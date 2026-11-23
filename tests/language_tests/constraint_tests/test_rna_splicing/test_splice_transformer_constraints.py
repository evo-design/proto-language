"""Tests for splice transformer constraints.

Both constraints accept three-part input tuples (left_flank, intron_core,
right_flank) and concatenate them into a single target sequence for scoring.
"""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from proto_tools import CONTEXT_LENGTH as SPLICE_TRANSFORMER_CONTEXT_LENGTH
from proto_tools import TARGET_LENGTH as SPLICE_TRANSFORMER_TARGET_LENGTH
from proto_tools import (
    SpliceTransformerConfig,
    SpliceTransformerGradientOutput,
    SpliceTransformerGradientResult,
    SpliceTransformerTermGradient,
)
from proto_tools.tools.rna_splicing.splice_transformer.splice_transformer_gradient import SPLICE_CHANNEL_INDEX
from proto_tools.utils import GradientMetadata

from proto_language.constraint import ConstraintRegistry
from proto_language.constraint.rna_splicing.splice_transformer_intron_boundary import (
    SpliceTransformerIntronBoundaryConfig,
    splice_transformer_intron_boundary,
    splice_transformer_intron_boundary_gradient_backward,
)
from proto_language.constraint.rna_splicing.splice_transformer_specificity import (
    SpliceTransformerSpecificityConfig,
    splice_transformer_specificity,
    splice_transformer_specificity_gradient_backward,
)
from proto_language.core import Segment, Sequence
from proto_language.utils.gradients import FIXED_BASE_LOGIT

# --- Registration ---


def test_boundary_registered():
    spec = ConstraintRegistry.get("splice-transformer-intron-boundary")
    assert [getattr(slot, "label", slot) for slot in spec.input_labels] == ["Left Flank", "Intron Core", "Right Flank"]
    assert [getattr(slot, "requires_logits", False) for slot in spec.input_labels] == [False, True, False]
    assert spec.key == "splice-transformer-intron-boundary"


def test_specificity_registered():
    spec = ConstraintRegistry.get("splice-transformer-specificity")
    assert [getattr(slot, "label", slot) for slot in spec.input_labels] == ["Left Flank", "Intron Core", "Right Flank"]
    assert [getattr(slot, "requires_logits", False) for slot in spec.input_labels] == [False, True, False]
    assert spec.key == "splice-transformer-specificity"


# --- Wrong sequence type ---


def test_boundary_wrong_sequence_type():
    with pytest.raises(TypeError, match="does not support sequence type"):
        ConstraintRegistry.create(
            key="splice-transformer-intron-boundary",
            segments=[
                Segment(sequence="MKTAY", sequence_type="protein"),
                Segment(sequence="ACDEF", sequence_type="protein"),
                Segment(sequence="GHIKL", sequence_type="protein"),
            ],
            config_dict={
                "left_context": "A" * SPLICE_TRANSFORMER_CONTEXT_LENGTH,
                "right_context": "A" * SPLICE_TRANSFORMER_CONTEXT_LENGTH,
                "donor_pos": [10],
                "acceptor_pos": [20],
            },
        )


def test_specificity_wrong_sequence_type():
    with pytest.raises(TypeError, match="does not support sequence type"):
        ConstraintRegistry.create(
            key="splice-transformer-specificity",
            segments=[
                Segment(sequence="MKTAY", sequence_type="protein"),
                Segment(sequence="ACDEF", sequence_type="protein"),
                Segment(sequence="GHIKL", sequence_type="protein"),
            ],
            config_dict={
                "left_context": "A" * SPLICE_TRANSFORMER_CONTEXT_LENGTH,
                "right_context": "A" * SPLICE_TRANSFORMER_CONTEXT_LENGTH,
                "splice_pos": [10],
                "tissue": "BRAIN",
                "direction": "max",
            },
        )


# --- Scoring ---


@pytest.mark.slow
@pytest.mark.uses_env
def test_splice_transformer_tissue_specificity():
    """Test that tissue specificity can be computed correctly."""
    left_flank = Sequence("A" * 200, sequence_type="dna")
    intron_core = Sequence("A" * 600, sequence_type="dna")
    right_flank = Sequence("A" * 200, sequence_type="dna")

    specificity_config = SpliceTransformerSpecificityConfig(
        left_context="A" * SPLICE_TRANSFORMER_CONTEXT_LENGTH,
        right_context="A" * SPLICE_TRANSFORMER_CONTEXT_LENGTH,
        splice_pos=[0, 100, -1],
        tissue="BRAIN",
        direction="max",
        splice_transformer_config=SpliceTransformerConfig(device="cpu"),
    )

    results = splice_transformer_specificity([(left_flank, intron_core, right_flank)], specificity_config)

    assert len(results) == 1
    assert 0.0 <= results[0].score <= 1.0, "Score must be between 0 and 1, inclusive"


@pytest.mark.uses_gpu
def test_splice_transformer_all_tissues():
    """Test that average tissue specificity can be computed correctly."""
    left_flank = Sequence("A" * 200, sequence_type="dna")
    intron_core = Sequence("A" * 600, sequence_type="dna")
    right_flank = Sequence("A" * 200, sequence_type="dna")

    specificity_config = SpliceTransformerSpecificityConfig(
        left_context="A" * SPLICE_TRANSFORMER_CONTEXT_LENGTH,
        right_context="A" * SPLICE_TRANSFORMER_CONTEXT_LENGTH,
        splice_pos=50,
        tissue="AVERAGE",
        direction="min",
        splice_transformer_config=SpliceTransformerConfig(device="cuda"),
    )

    results = splice_transformer_specificity([(left_flank, intron_core, right_flank)], specificity_config)

    assert len(results) == 1
    assert 0.0 <= results[0].score <= 1.0, "Score must be between 0 and 1, inclusive"


@pytest.mark.slow
@pytest.mark.uses_env
def test_splice_transformer_intron_boundary_cpu():
    """Test that intron boundary computation can be computed correctly."""
    left_flank = Sequence("A" * 200, sequence_type="dna")
    intron_core = Sequence("A" * 600, sequence_type="dna")
    right_flank = Sequence("A" * 200, sequence_type="dna")

    boundary_config = SpliceTransformerIntronBoundaryConfig(
        left_context="A" * SPLICE_TRANSFORMER_CONTEXT_LENGTH,
        right_context="A" * SPLICE_TRANSFORMER_CONTEXT_LENGTH,
        donor_pos=[0, 100, -1],
        acceptor_pos=[0, 100, -1],
        splice_transformer_config=SpliceTransformerConfig(device="cpu"),
    )

    results = splice_transformer_intron_boundary([(left_flank, intron_core, right_flank)], boundary_config)

    assert len(results) == 1
    assert 0.0 <= results[0].score <= 1.0, "Score must be between 0 and 1, inclusive"


@pytest.mark.uses_gpu
def test_splice_transformer_intron_boundary_gpu():
    """Test that intron boundary computation can be computed correctly."""
    left_flank = Sequence("A" * 200, sequence_type="dna")
    intron_core = Sequence("A" * 600, sequence_type="dna")
    right_flank = Sequence("A" * 200, sequence_type="dna")

    boundary_config = SpliceTransformerIntronBoundaryConfig(
        left_context="A" * SPLICE_TRANSFORMER_CONTEXT_LENGTH,
        right_context="A" * SPLICE_TRANSFORMER_CONTEXT_LENGTH,
        donor_pos=50,
        acceptor_pos=60,
        splice_transformer_config=SpliceTransformerConfig(device="cuda"),
    )

    results = splice_transformer_intron_boundary([(left_flank, intron_core, right_flank)], boundary_config)

    assert len(results) == 1
    assert 0.0 <= results[0].score <= 1.0, "Score must be between 0 and 1, inclusive"


# --- Metadata propagation ---


@pytest.mark.slow
@pytest.mark.uses_env
def test_boundary_metadata_propagation():
    """Metadata should be carried on each ConstraintOutput."""
    left_flank = Sequence("A" * 200, sequence_type="dna")
    intron_core = Sequence("C" * 600, sequence_type="dna")
    right_flank = Sequence("G" * 200, sequence_type="dna")

    config = SpliceTransformerIntronBoundaryConfig(
        left_context="T" * SPLICE_TRANSFORMER_CONTEXT_LENGTH,
        right_context="T" * SPLICE_TRANSFORMER_CONTEXT_LENGTH,
        donor_pos=[199],
        acceptor_pos=[800],
        splice_transformer_config=SpliceTransformerConfig(device="cpu"),
    )

    results = splice_transformer_intron_boundary([(left_flank, intron_core, right_flank)], config)

    assert "donor_score" in results[0].metadata
    assert "acceptor_score" in results[0].metadata
    assert "total_splice_score" in results[0].metadata


@pytest.mark.slow
@pytest.mark.uses_env
def test_specificity_metadata_propagation():
    """Metadata should be carried on each ConstraintOutput."""
    left_flank = Sequence("A" * 200, sequence_type="dna")
    intron_core = Sequence("C" * 600, sequence_type="dna")
    right_flank = Sequence("G" * 200, sequence_type="dna")

    config = SpliceTransformerSpecificityConfig(
        left_context="T" * SPLICE_TRANSFORMER_CONTEXT_LENGTH,
        right_context="T" * SPLICE_TRANSFORMER_CONTEXT_LENGTH,
        splice_pos=[199, 800],
        tissue="BRAIN",
        direction="max",
        splice_transformer_config=SpliceTransformerConfig(device="cpu"),
    )

    results = splice_transformer_specificity([(left_flank, intron_core, right_flank)], config)

    assert "specificity_direction_BRAIN" in results[0].metadata
    assert "specificity_score_BRAIN" in results[0].metadata


# --- Batched inference ---


def test_splice_transformer_specificity_batches():
    left_a = Sequence("A" * 200, sequence_type="dna")
    intron_a = Sequence("A" * 600, sequence_type="dna")
    right_a = Sequence("A" * 200, sequence_type="dna")
    left_b = Sequence("C" * 200, sequence_type="dna")
    intron_b = Sequence("C" * 600, sequence_type="dna")
    right_b = Sequence("C" * 200, sequence_type="dna")

    predictions = np.zeros((2, SPLICE_TRANSFORMER_TARGET_LENGTH, 18), dtype=float)
    brain_channel = 6  # SPLICE_TISSUE_CHANNEL_INDEX["BRAIN"]
    predictions[0, 10, brain_channel] = 0.2
    predictions[0, 20, brain_channel] = 0.4
    predictions[1, 10, brain_channel] = 0.8
    predictions[1, 20, brain_channel] = 0.6

    specificity_config = SpliceTransformerSpecificityConfig(
        left_context="A" * SPLICE_TRANSFORMER_CONTEXT_LENGTH,
        right_context="A" * SPLICE_TRANSFORMER_CONTEXT_LENGTH,
        splice_pos=[10, 20],
        tissue="BRAIN",
        direction="max",
        splice_transformer_config=SpliceTransformerConfig(device="cpu"),
    )

    with patch(
        "proto_language.constraint.rna_splicing.splice_transformer_specificity.run_splice_transformer",
        return_value=SimpleNamespace(prediction=predictions.tolist()),
    ) as mock_run:
        results = splice_transformer_specificity(
            [(left_a, intron_a, right_a), (left_b, intron_b, right_b)],
            specificity_config,
        )

    assert [r.score for r in results] == pytest.approx([0.7, 0.3], abs=1e-6)
    mock_run.assert_called_once()
    call_input = mock_run.call_args[0][0]
    assert len(call_input.target_seqs) == 2


def test_specificity_enforces_4000bp_context():
    """Specificity must reject contexts that are not exactly 4000 bp, like intron-boundary."""
    left_flank = Sequence("A" * 200, sequence_type="dna")
    intron_core = Sequence("A" * 600, sequence_type="dna")
    right_flank = Sequence("A" * 200, sequence_type="dna")

    config = SpliceTransformerSpecificityConfig(
        left_context="A" * 100,  # too short (matched but != 4000 bp)
        right_context="A" * 100,
        splice_pos=[10],
        tissue="BRAIN",
        direction="max",
    )

    with pytest.raises(ValueError, match=f"must each be {SPLICE_TRANSFORMER_CONTEXT_LENGTH} bp"):
        splice_transformer_specificity([(left_flank, intron_core, right_flank)], config)


@pytest.mark.parametrize("splice_pos", [1000, -1001])
def test_specificity_rejects_positions_outside_target(splice_pos):
    """Forward and backward both raise ValueError (not numpy's IndexError) before any model call."""
    segments = tuple(Sequence(seq, sequence_type="dna") for seq in ("A" * 200, "A" * 600, "A" * 200))
    config = SpliceTransformerSpecificityConfig(
        left_context="A" * SPLICE_TRANSFORMER_CONTEXT_LENGTH,
        right_context="A" * SPLICE_TRANSFORMER_CONTEXT_LENGTH,
        splice_pos=splice_pos,
        tissue="BRAIN",
    )
    predictions = np.zeros((1, SPLICE_TRANSFORMER_TARGET_LENGTH, 18)).tolist()
    module = "proto_language.constraint.rna_splicing"
    with (
        patch(
            f"{module}.splice_transformer_specificity.run_splice_transformer",
            return_value=SimpleNamespace(prediction=predictions),
        ) as forward_run,
        patch(f"{module}.splice_transformer_target.run_splice_transformer_gradient") as backward_run,
    ):
        with pytest.raises(ValueError, match="outside the target"):
            splice_transformer_specificity([segments], config)
        with pytest.raises(ValueError, match="outside the target"):
            splice_transformer_specificity_gradient_backward([segments], config=config)
    forward_run.assert_not_called()
    backward_run.assert_not_called()


def test_splice_transformer_intron_boundary_batches():
    left_a = Sequence("A" * 200, sequence_type="dna")
    intron_a = Sequence("A" * 600, sequence_type="dna")
    right_a = Sequence("A" * 200, sequence_type="dna")
    left_b = Sequence("C" * 200, sequence_type="dna")
    intron_b = Sequence("C" * 600, sequence_type="dna")
    right_b = Sequence("C" * 200, sequence_type="dna")

    predictions = np.zeros((2, SPLICE_TRANSFORMER_TARGET_LENGTH, 18), dtype=float)
    predictions[0, 50, 2] = 0.9  # donor
    predictions[0, 60, 1] = 0.5  # acceptor
    predictions[1, 50, 2] = 0.2
    predictions[1, 60, 1] = 0.4

    boundary_config = SpliceTransformerIntronBoundaryConfig(
        left_context="A" * SPLICE_TRANSFORMER_CONTEXT_LENGTH,
        right_context="A" * SPLICE_TRANSFORMER_CONTEXT_LENGTH,
        donor_pos=[50],
        acceptor_pos=[60],
        splice_transformer_config=SpliceTransformerConfig(device="cpu"),
    )

    with patch(
        "proto_language.constraint.rna_splicing.splice_transformer_intron_boundary.run_splice_transformer",
        return_value=SimpleNamespace(prediction=predictions.tolist()),
    ) as mock_run:
        results = splice_transformer_intron_boundary(
            [(left_a, intron_a, right_a), (left_b, intron_b, right_b)],
            boundary_config,
        )

    assert [r.score for r in results] == pytest.approx([0.3, 0.7], abs=1e-6)
    mock_run.assert_called_once()
    call_input = mock_run.call_args[0][0]
    assert len(call_input.target_seqs) == 2


@pytest.mark.parametrize("field", ["donor_pos", "acceptor_pos"])
def test_boundary_requires_a_site_of_each_kind(field):
    """An empty site list is rejected up front instead of averaging to a NaN score."""
    positions = {"donor_pos": [50], "acceptor_pos": [60], field: []}
    with pytest.raises(ValueError, match=field):
        SpliceTransformerIntronBoundaryConfig(
            left_context="A" * SPLICE_TRANSFORMER_CONTEXT_LENGTH,
            right_context="A" * SPLICE_TRANSFORMER_CONTEXT_LENGTH,
            **positions,
        )


# --- Backward (gradient) mode ---

_TARGET_MODULE = "proto_language.constraint.rna_splicing.splice_transformer_target"
_DONOR, _ACCEPTOR, _BRAIN = (SPLICE_CHANNEL_INDEX[name] for name in ("DONOR", "ACCEPTOR", "BRAIN"))
_CONTEXTS = {
    "left_context": "A" * SPLICE_TRANSFORMER_CONTEXT_LENGTH,
    "right_context": "A" * SPLICE_TRANSFORMER_CONTEXT_LENGTH,
}


def _term_gradient(channel: int, row: int) -> np.ndarray:
    """Deterministic distinct (TARGET_LENGTH, 4) raw gradient per (channel, row) term."""
    grad = np.zeros((SPLICE_TRANSFORMER_TARGET_LENGTH, 4))
    grad[row, channel % 4] = 1.0 + channel
    return grad


def _fake_gradient_tool(probs: np.ndarray):
    """Answer each single-row term with ``probs`` and, when asked for gradients, _term_gradient."""

    def run(tool_input, tool_config):
        results = []
        for candidate in tool_input.inputs:
            metadata = GradientMetadata.from_input(
                candidate.logits.root, vocab=["A", "C", "G", "T"], temperature=tool_input.temperature
            )
            terms = []
            for term in tool_config.gradient_terms:
                assert term.position_start == term.position_end
                channel, row = SPLICE_CHANNEL_INDEX[term.channel], term.position_start - 1
                gradient = _term_gradient(channel, row).tolist() if tool_config.compute_gradient else None
                terms.append(
                    SpliceTransformerTermGradient(
                        term=term, term_value=float(probs[row, channel]), gradient=gradient, metadata=metadata
                    )
                )
            results.append(SpliceTransformerGradientResult(terms=terms, metrics={"target_length": 1000}))
        return SpliceTransformerGradientOutput(results=results, vocab=["A", "C", "G", "T"])

    return run


def _one_hot_segments(rng: np.random.Generator, lengths: tuple[int, ...]) -> tuple[Sequence, ...]:
    segments = []
    for length in lengths:
        idx = rng.integers(0, 4, size=length)
        seq = Sequence("".join("ACGT"[i] for i in idx), sequence_type="dna")
        seq.logits = np.eye(4)[idx]
        segments.append(seq)
    return tuple(segments)


def _forward_and_backward(forward, backward, segments, config, probs):
    """Run forward on ``probs`` and backward on the fake tool; check the loss and metrics mirror forward."""
    with patch(
        f"{forward.__module__}.run_splice_transformer", return_value=SimpleNamespace(prediction=[probs.tolist()])
    ):
        (forward_result,) = forward([segments], config)
    with patch(f"{_TARGET_MODULE}.run_splice_transformer_gradient", side_effect=_fake_gradient_tool(probs)) as mock_run:
        (backward_result,) = backward([segments], config=config, temperature=0.5, hard=1.0)
    assert backward_result.loss == pytest.approx(forward_result.score, abs=1e-9)
    assert backward_result.metrics.keys() == forward_result.metadata.keys()
    for key, value in backward_result.metrics.items():
        assert value == (
            pytest.approx(forward_result.metadata[key]) if isinstance(value, float) else forward_result.metadata[key]
        )
    assert [g.shape for g in backward_result.gradient] == [(len(seq.sequence), 4) for seq in segments]
    return backward_result, [call.args for call in mock_run.call_args_list]


@pytest.mark.parametrize(("tissue", "direction"), [("AVERAGE", "max"), ("BRAIN", "min")])
def test_specificity_backward_matches_forward(tissue, direction):
    rng = np.random.default_rng(0)
    probs = rng.uniform(size=(SPLICE_TRANSFORMER_TARGET_LENGTH, 18))
    segments = _one_hot_segments(rng, (300, 700, 200))  # 1200 bp, windowed
    config = SpliceTransformerSpecificityConfig(
        **_CONTEXTS, splice_pos=[400, 650, 400], tissue=tissue, direction=direction
    )
    result, calls = _forward_and_backward(
        splice_transformer_specificity, splice_transformer_specificity_gradient_backward, segments, config, probs
    )
    ((tool_input, tool_config),) = calls
    channels = range(3, 18) if tissue == "AVERAGE" else [_BRAIN]
    assert tool_input.temperature == 0.5 and tool_config.hard == 1.0
    assert len(tool_config.gradient_terms) == 2 * len(channels)
    # d(mean)/dp = w per occurrence: position 400 counted twice, 650 once, tissues averaged.
    start = result.metrics["target_window_start"]
    sign = -1.0 if direction == "max" else 1.0
    expected = np.zeros((1200, 4))
    expected[start : start + 1000] = (
        sign
        * sum(2 * _term_gradient(c, 400 - start) + _term_gradient(c, 650 - start) for c in channels)
        / (3 * len(channels))
    )
    np.testing.assert_allclose(np.concatenate(result.gradient), expected)


@pytest.mark.parametrize(
    ("reduction", "donor_pos", "acceptor_pos"),
    [("mean", [199, 205], [800]), ("min", [199, 205], [800]), ("min", [199, 205], [-200])],
    ids=["mean", "min", "negative-position"],
)
def test_boundary_backward_matches_forward_and_differentiates_only_peaks(reduction, donor_pos, acceptor_pos):
    rng = np.random.default_rng(1)
    probs = rng.uniform(size=(SPLICE_TRANSFORMER_TARGET_LENGTH, 18))
    segments = _one_hot_segments(rng, (200, 600, 200))  # exactly 1000 bp, so -200 is row 800
    config = SpliceTransformerIntronBoundaryConfig(
        **_CONTEXTS, donor_pos=donor_pos, acceptor_pos=acceptor_pos, reduction=reduction, peak_search_radius=2
    )
    result, calls = _forward_and_backward(
        splice_transformer_intron_boundary,
        splice_transformer_intron_boundary_gradient_backward,
        segments,
        config,
        probs,
    )
    peaks = [
        [(channel, pos - 2 + int(np.argmax(probs[pos - 2 : pos + 3, channel]))) for pos in positions]
        for channel, positions in ((_DONOR, [199, 205]), (_ACCEPTOR, [800]))
    ]
    # A forward-only pass over all 15 window rows, then gradients for the 3 peak rows only.
    assert [(cfg.compute_gradient, len(cfg.gradient_terms)) for _, cfg in calls] == [(False, 15), (True, 3)]
    means = [np.mean([probs[row, channel] for channel, row in group]) for group in peaks]
    shares = [0.5, 0.5] if reduction == "mean" else [float(means[0] <= means[1]), float(means[0] > means[1])]
    expected = -sum(
        share / len(group) * _term_gradient(*key) for group, share in zip(peaks, shares, strict=True) for key in group
    )
    np.testing.assert_allclose(np.concatenate(result.gradient), expected)
    if reduction == "min":
        weaker = int(means[1] < means[0])
        assert not np.concatenate(result.gradient)[[row for _, row in peaks[1 - weaker]]].any()


def test_backward_batches_equal_length_proposals():
    rng = np.random.default_rng(2)
    config = SpliceTransformerSpecificityConfig(**_CONTEXTS, splice_pos=[400], tissue="BRAIN")
    proposals = [_one_hot_segments(rng, lengths) for lengths in [(300, 700, 200), (300, 700, 200), (200, 600, 200)]]
    probs = rng.uniform(size=(SPLICE_TRANSFORMER_TARGET_LENGTH, 18))
    with patch(f"{_TARGET_MODULE}.run_splice_transformer_gradient", side_effect=_fake_gradient_tool(probs)) as mock_run:
        results = splice_transformer_specificity_gradient_backward(proposals, config=config)
    assert [len(call.args[0].inputs) for call in mock_run.call_args_list] == [2, 1]
    assert [len(r.gradient) for r in results] == [3, 3, 3]


def test_backward_treats_flanks_without_logits_as_fixed():
    """Only the intron core needs logits; fixed flanks go in as saturated one-hot and get zero gradient."""
    rng = np.random.default_rng(3)
    config = SpliceTransformerSpecificityConfig(**_CONTEXTS, splice_pos=[250, 400], tissue="BRAIN")
    designed = _one_hot_segments(rng, (300, 700, 200))
    fixed_flanks = (
        Sequence(designed[0].sequence, sequence_type="dna"),
        designed[1],
        Sequence(designed[2].sequence, sequence_type="dna"),
    )
    probs = rng.uniform(size=(SPLICE_TRANSFORMER_TARGET_LENGTH, 18))
    with patch(f"{_TARGET_MODULE}.run_splice_transformer_gradient", side_effect=_fake_gradient_tool(probs)) as mock_run:
        designed_result, fixed_result = splice_transformer_specificity_gradient_backward(
            [designed, fixed_flanks], config=config
        )
    window_start = fixed_result.metrics["target_window_start"]
    sent = np.asarray(mock_run.call_args[0][0].inputs[1].logits.root)
    assert np.array_equal(sent[: 300 - window_start].argmax(axis=1), designed[0].logits[window_start:].argmax(axis=1))
    assert sent[0].max() == FIXED_BASE_LOGIT
    assert fixed_result.loss == pytest.approx(designed_result.loss)
    assert not fixed_result.gradient[0].any() and not fixed_result.gradient[2].any()
    np.testing.assert_allclose(fixed_result.gradient[1], designed_result.gradient[1])
    assert designed_result.gradient[0].any()


@pytest.mark.parametrize(
    ("flank", "soft", "hard", "match"),
    [("A" * 300, 0.5, 0.0, "soft=1 or hard=1"), ("N" * 300, 1.0, 0.0, "cannot one-hot encode")],
    ids=["raw-logits", "n-base"],
)
def test_backward_rejects_fixed_segments_it_cannot_reproduce(flank, soft, hard, match):
    """Raw logits (soft < 1, hard < 1) or N (all-zero in forward) cannot stand in for a fixed segment."""
    config = SpliceTransformerSpecificityConfig(**_CONTEXTS, splice_pos=[400], tissue="BRAIN")
    _, core, right = _one_hot_segments(np.random.default_rng(4), (300, 700, 200))
    with (
        patch(
            f"{_TARGET_MODULE}.run_splice_transformer_gradient", side_effect=_fake_gradient_tool(np.zeros((1000, 18)))
        ),
        pytest.raises(ValueError, match=match),
    ):
        splice_transformer_specificity_gradient_backward(
            [(Sequence(flank, sequence_type="dna"), core, right)], config=config, soft=soft, hard=hard
        )
