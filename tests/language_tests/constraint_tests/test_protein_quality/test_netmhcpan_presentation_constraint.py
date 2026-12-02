"""Tests for the netMHCpan MHC class I presentation constraint with the tool mocked."""

from unittest.mock import patch

import pytest
from proto_tools import NetMHCpanBinding, NetMHCpanProteinOutput, ProteinScan
from proto_tools.utils.tool_io import MissingAssetError

from proto_language.constraint import ConstraintRegistry
from proto_language.constraint.protein_quality.netmhcpan_presentation_constraint import (
    NetMHCpanPresentationConfig,
    netmhcpan_presentation_constraint,
)
from proto_language.core import Segment, Sequence
from proto_language.utils import MAX_ENERGY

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
        assert data["best_rank"] == pytest.approx(0.1)
        assert data["num_windows"] == 3
        assert data["strong_binders"] == [
            {"peptide": "NLVPMVATV", "position": 1, "allele": "HLA-A02:01", "rank_el": 0.1}
        ]

    def test_missing_install_error_propagates(self) -> None:
        """An unprovisioned netMHCpan raises instead of reading as a clean protein."""
        segment = Segment(sequence="MNLVPMVATVK", sequence_type="protein")
        constraint = ConstraintRegistry.create("netmhcpan-presentation", segments=[segment], config_dict={})
        with (
            patch(_PATCH, side_effect=MissingAssetError("netmhcpan", "install")),
            pytest.raises(MissingAssetError, match="netmhcpan: install not provisioned"),
        ):
            constraint.evaluate()

    def test_non_standard_residue_scores_worst_and_the_rest_are_scanned(self) -> None:
        """A proposal netMHCpan cannot score soft-fails; the clean proposals still go to the tool in one call."""
        batch = [(Sequence("MNLVPMVATVK", "protein"),), (Sequence("MNLVXMVATVK", "protein"),)]
        with patch(_PATCH, return_value=_output()) as mock_run:
            out = netmhcpan_presentation_constraint(batch, NetMHCpanPresentationConfig())

        mock_run.assert_called_once()
        assert mock_run.call_args.kwargs["inputs"].sequences == ["MNLVPMVATVK"]
        assert out[0].score == pytest.approx(0.4)
        assert out[1].score == MAX_ENERGY
        assert "['X']" in out[1].metadata["netmhcpan_presentation_error"]

    def test_all_non_standard_proposals_skip_the_tool(self) -> None:
        """With nothing scoreable, netMHCpan is not called."""
        with patch(_PATCH) as mock_run:
            out = netmhcpan_presentation_constraint([(Sequence("MBLV", "protein"),)], NetMHCpanPresentationConfig())

        mock_run.assert_not_called()
        assert out[0].score == MAX_ENERGY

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
