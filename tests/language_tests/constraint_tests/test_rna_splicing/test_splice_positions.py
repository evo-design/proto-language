"""Tests for the shared splice-position helpers."""

import pytest

from proto_language.constraint.rna_splicing.splice_positions import peak_windows


def test_peak_windows_resolve_negatives_and_clip_to_target():
    assert peak_windows([0, 5, -1], radius=1, length=10) == [[0, 1], [4, 5, 6], [8, 9]]


@pytest.mark.parametrize("pos", [10, -11])
def test_peak_windows_reject_positions_outside_target(pos):
    with pytest.raises(ValueError, match="outside the target of length 10"):
        peak_windows([pos], radius=2, length=10)
