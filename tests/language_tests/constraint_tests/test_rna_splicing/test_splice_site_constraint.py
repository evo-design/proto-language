"""Tests for the multi-tool splice-site constraint (mocked predictors)."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from proto_tools import PANGOLIN_FLANK, SPLICEAI2_FLANK

from proto_language.constraint.rna_splicing.splice_site import SpliceSiteConfig, splice_site_constraint
from proto_language.core import Sequence

MODULE = "proto_language.constraint.rna_splicing.splice_site"
TARGET_LEN = 20


def _inputs(n: int = 1) -> list[tuple[Sequence, ...]]:
    return [(Sequence(sequence="A" * 8, sequence_type="dna"), Sequence(sequence="C" * 12, sequence_type="dna"))] * n


def _spliceai_out(seqs: list[str], donor_idx: int, acceptor_idx: int, p: float) -> SimpleNamespace:
    preds = []
    for seq in seqs:
        arr = np.zeros((len(seq), 3))
        arr[:, 0] = 1.0
        arr[donor_idx] = [1 - p, 0.0, p]
        arr[acceptor_idx] = [1 - p, p, 0.0]
        preds.append(arr.tolist())
    return SimpleNamespace(predictions=preds)


def test_spliceai_presence_scores_context_offset_sites():
    """Context shifts tool coordinates; strong sites at the target positions score near 0."""
    config = SpliceSiteConfig(
        splice_tool="spliceai", donor_pos=[3], acceptor_pos=[15], left_context="g" * 5, right_context="T" * 4
    )

    def fake(inputs, cfg):
        assert all(len(s) == 5 + TARGET_LEN + 4 for s in inputs.sequences)
        return _spliceai_out(inputs.sequences, donor_idx=5 + 3, acceptor_idx=5 + 15, p=0.9)

    with patch(f"{MODULE}.run_spliceai_predict", side_effect=fake):
        results = splice_site_constraint(_inputs(2), config)

    assert len(results) == 2
    assert results[0].score == pytest.approx(0.1)
    assert results[0].metadata["donor_probs"] == pytest.approx([0.9])


def test_spliceai_absence_with_worst_site_reduction():
    config = SpliceSiteConfig(
        splice_tool="spliceai", donor_pos=[3], acceptor_pos=[10], direction="min", reduction="worst"
    )
    fake = lambda inputs, cfg: _spliceai_out(inputs.sequences, donor_idx=3, acceptor_idx=0, p=0.7)  # noqa: E731
    with patch(f"{MODULE}.run_spliceai_predict", side_effect=fake):
        (result,) = splice_site_constraint(_inputs(), config)
    # Donor site has p=0.7 (bad for absence); acceptor at 10 has p=0.
    assert result.score == pytest.approx(0.7)


def _spliceai2_out(seqs: list[str], donor: float, acceptor: float) -> SimpleNamespace:
    return SimpleNamespace(
        results=[
            SimpleNamespace(donor_probabilities=[donor] * len(s), acceptor_probabilities=[acceptor] * len(s))
            for s in seqs
        ]
    )


def test_spliceai2_mean_reduction_uses_separate_channels():
    config = SpliceSiteConfig(splice_tool="spliceai2", donor_pos=[2], acceptor_pos=[12])
    fake = lambda inputs, cfg: _spliceai2_out(inputs.sequences, donor=0.8, acceptor=0.4)  # noqa: E731
    with patch(f"{MODULE}.run_spliceai2_predict", side_effect=fake):
        (result,) = splice_site_constraint(_inputs(), config)
    assert result.score == pytest.approx(1 - (0.8 + 0.4) / 2)
    assert result.metadata["acceptor_probs"] == pytest.approx([0.4])


@pytest.mark.parametrize(("flank", "warns"), [(100, True), (SPLICEAI2_FLANK, False)])
def test_spliceai2_warns_when_context_is_short(caplog, flank, warns):
    """Real but short flanks still leave SpliceAI2 reading unknown padding."""
    SpliceSiteConfig(splice_tool="spliceai2", donor_pos=[2], left_context="A" * flank, right_context="C" * flank)
    assert ("spliceai2 reads" in caplog.text) is warns


def test_spliceai2_peak_search_radius():
    config = SpliceSiteConfig(splice_tool="spliceai2", donor_pos=[5], peak_search_radius=1)

    def fake(inputs, cfg):
        donor = [0.0] * len(inputs.sequences[0])
        donor[6] = 1.0  # off-by-one peak
        return SimpleNamespace(
            results=[SimpleNamespace(donor_probabilities=donor, acceptor_probabilities=[0.0] * len(donor))]
        )

    with patch(f"{MODULE}.run_spliceai2_predict", side_effect=fake):
        (result,) = splice_site_constraint(_inputs(), config)
    assert result.score == pytest.approx(0.0)


def test_pangolin_pads_context_and_averages_tissues():
    config = SpliceSiteConfig(splice_tool="pangolin", donor_pos=[4], left_context="A" * 100)

    def fake(inputs, cfg):
        (seq,) = inputs.sequences
        assert len(seq) == PANGOLIN_FLANK + TARGET_LEN + PANGOLIN_FLANK
        assert seq.startswith("N" * (PANGOLIN_FLANK - 100))
        scores = np.zeros((len(seq) - 2 * PANGOLIN_FLANK, 2))
        scores[4] = [0.2, 0.6]
        return SimpleNamespace(results=[SimpleNamespace(scores=scores.tolist())])

    with patch(f"{MODULE}.run_pangolin_predict", side_effect=fake):
        (result,) = splice_site_constraint(_inputs(), config)
    assert result.score == pytest.approx(1 - 0.4)


def test_pangolin_long_left_context_offsets_target():
    """Left context beyond PANGOLIN_FLANK is scored too, so the target starts after it."""
    extra = 7
    config = SpliceSiteConfig(splice_tool="pangolin", acceptor_pos=[-1], left_context="A" * (PANGOLIN_FLANK + extra))

    def fake(inputs, cfg):
        (seq,) = inputs.sequences
        assert len(seq) == PANGOLIN_FLANK + extra + TARGET_LEN + PANGOLIN_FLANK
        scores = np.zeros((extra + TARGET_LEN, 1))
        scores[extra + TARGET_LEN - 1] = 0.9
        return SimpleNamespace(results=[SimpleNamespace(scores=scores.tolist())])

    with patch(f"{MODULE}.run_pangolin_predict", side_effect=fake):
        (result,) = splice_site_constraint(_inputs(), config)
    assert result.score == pytest.approx(0.1)


def test_pangolin_position_outside_target_raises():
    config = SpliceSiteConfig(splice_tool="pangolin", acceptor_pos=[TARGET_LEN])
    with patch(f"{MODULE}.run_pangolin_predict") as mock_run, pytest.raises(ValueError, match="outside the target"):
        splice_site_constraint(_inputs(), config)
    mock_run.assert_not_called()
