"""Tests for the protein isoelectric point constraint."""

import pytest
from Bio.SeqUtils.ProtParam import ProteinAnalysis

from proto_language import protein_isoelectric_point_constraint
from proto_language.constraint.protein_quality.protein_isoelectric_point_constraint import (
    ProteinIsoelectricPointConfig,
)
from proto_language.core import Sequence

ACIDIC = "DEDEDEAAGS"
BASIC = "KKRRKKAAGS"


def test_acidic_protein_passes_a_max_pi_of_six_and_basic_one_is_penalized() -> None:
    config = ProteinIsoelectricPointConfig(max_pi=6.0)
    acidic, basic = protein_isoelectric_point_constraint(
        [(Sequence(ACIDIC, "protein"),), (Sequence(BASIC, "protein"),)], config
    )
    assert acidic.score == 0.0
    expected = ProteinAnalysis(BASIC).isoelectric_point()
    assert basic.metadata["isoelectric_point"] == pytest.approx(expected)
    assert basic.score == pytest.approx((expected - 6.0) / 6.0)


def test_min_pi_penalizes_acidic_proteins() -> None:
    (out,) = protein_isoelectric_point_constraint(
        [(Sequence(ACIDIC, "protein"),)], ProteinIsoelectricPointConfig(min_pi=7.0)
    )
    assert out.score > 0.0


def test_defaults_accept_everything() -> None:
    outs = protein_isoelectric_point_constraint(
        [(Sequence(ACIDIC, "protein"),), (Sequence(BASIC, "protein"),)], ProteinIsoelectricPointConfig()
    )
    assert [o.score for o in outs] == [0.0, 0.0]


def test_inverted_range_is_rejected() -> None:
    with pytest.raises(ValueError):
        ProteinIsoelectricPointConfig(min_pi=8.0, max_pi=6.0)
