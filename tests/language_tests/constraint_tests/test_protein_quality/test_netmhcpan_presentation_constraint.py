"""Tests for the netMHCpan MHC class I presentation constraint with the tool mocked."""

from unittest.mock import patch

import pytest
from proto_tools import NetMHCpanBinding, NetMHCpanProteinOutput, ProteinScan

from proto_language.constraint import ConstraintRegistry
from proto_language.core import Segment

_PATCH = "proto_language.constraint.protein_quality.netmhcpan_presentation_constraint.run_netmhcpan_protein"


def _binding(position: int, rank: float, binder_class: str) -> NetMHCpanBinding:
    return NetMHCpanBinding(
        allele="HLA-A02:01",
        peptide="NLVPMVATV",
        position=position,
        core="NLVPMVATV",
        icore="NLVPMVATV",
        score_el=0.5,
        rank_el=rank,
        binder_class=binder_class,  # type: ignore[arg-type]
    )


def _output(num_scans: int = 1) -> NetMHCpanProteinOutput:
    bindings = [_binding(1, 0.1, "strong"), _binding(2, 1.0, "weak"), _binding(3, 30.0, "non-binder")]
    scan = ProteinScan(
        sequence_length=11,
        num_windows=3,
        bindings=bindings,
        strong_binder_count=1,
        weak_binder_count=1,
        strong_binder_fraction=1 / 3,
        best_rank=0.1,
        binding_propensity=0.4,
        strong_binders_per_100_residues=9.09,
    )
    return NetMHCpanProteinOutput(
        tool_id="netmhcpan-protein", execution_time=0.0, success=True, results=[scan] * num_scans
    )


class TestNetMHCpanPresentationConstraint:
    """Score, metadata and failure behavior of ``netmhcpan-presentation``."""

    @pytest.mark.parametrize(
        ("metric", "expected"),
        [("binding_propensity", 0.4), ("strong_binder_fraction", 1 / 3)],
    )
    def test_score_is_the_selected_netmhcpan_summary(self, metric: str, expected: float) -> None:
        """The score is the chosen per-protein summary; metadata lists the strong binders."""
        segment = Segment(sequence="MNLVPMVATVK", sequence_type="protein")
        config = {"metric": metric, "netmhcpan_config": {"alleles": ["HLA-A*02:01", "HLA-B07:02"]}}
        constraint = ConstraintRegistry.create("netmhcpan-presentation", segments=[segment], config_dict=config)
        with patch(_PATCH, return_value=_output()) as mock_run:
            scores = constraint.evaluate()

        assert scores[0] == pytest.approx(expected)
        call = mock_run.call_args.kwargs
        assert call["inputs"].sequences == ["MNLVPMVATVK"]
        assert call["config"].alleles == ["HLA-A02:01", "HLA-B07:02"]
        data = segment.proposal_sequences[0]._constraints_metadata["netmhcpan_presentation_constraint"]["data"]
        assert data["strong_binder_count"] == 1
        assert data["num_windows"] == 3
        assert data["strong_binders"] == [
            {"peptide": "NLVPMVATV", "position": 1, "allele": "HLA-A02:01", "rank_el": 0.1}
        ]

    def test_missing_install_error_propagates(self) -> None:
        """An unprovisioned netMHCpan raises instead of reading as a clean protein."""
        segment = Segment(sequence="MNLVPMVATVK", sequence_type="protein")
        constraint = ConstraintRegistry.create("netmhcpan-presentation", segments=[segment], config_dict={})
        with (
            patch(_PATCH, side_effect=RuntimeError("netMHCpan was not found. It is license-gated")),
            pytest.raises(RuntimeError, match="netMHCpan was not found"),
        ):
            constraint.evaluate()

    def test_scan_count_mismatch_raises(self) -> None:
        """A scan count that disagrees with the proposal count is a tool error."""
        segment = Segment(sequence="MNLVPMVATVK", sequence_type="protein")
        constraint = ConstraintRegistry.create("netmhcpan-presentation", segments=[segment], config_dict={})
        with patch(_PATCH, return_value=_output(num_scans=2)), pytest.raises(ValueError, match="2 scans for 1"):
            constraint.evaluate()

    def test_rejects_dna(self) -> None:
        """Only proteins are scanned."""
        segment = Segment(sequence="ATGCATGCATGC", sequence_type="dna")
        with pytest.raises(TypeError, match="does not support sequence type"):
            ConstraintRegistry.create("netmhcpan-presentation", segments=[segment], config_dict={})

    def test_rejects_unknown_metric(self) -> None:
        """Only the two documented netMHCpan summaries can be scored."""
        segment = Segment(sequence="MNLVPMVATVK", sequence_type="protein")
        with pytest.raises(ValueError, match="metric"):
            ConstraintRegistry.create("netmhcpan-presentation", segments=[segment], config_dict={"metric": "best_rank"})
