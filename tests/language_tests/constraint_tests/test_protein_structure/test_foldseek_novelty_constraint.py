"""Tests for the Foldseek structure-novelty constraint."""

from unittest.mock import patch

import pytest
from proto_tools import FoldseekSearchOutput, StructurePredictionOutput
from proto_tools.tools.structure_alignment.foldseek.foldseek_search import FoldseekHit, FoldseekHitMetrics

from proto_language.constraint.protein_structure.foldseek_novelty_constraint import (
    FoldseekNoveltyConfig,
    foldseek_novelty_constraint,
)
from proto_language.core import Sequence
from tests.helpers.mock_structure import MockStructure

_MODULE = "proto_language.constraint.protein_structure.foldseek_novelty_constraint"


def _hit(target_id: str, query_tm: float, evalue: float = 1e-3) -> FoldseekHit:
    return FoldseekHit(
        database="local_db",
        target_id=target_id,
        sequence_identity=0.3,
        alignment_length=50,
        mismatches=0,
        gap_openings=0,
        query_start=1,
        query_end=50,
        target_start=1,
        target_end=50,
        evalue=evalue,
        bit_score=40.0,
        metrics=FoldseekHitMetrics(alignment_tm_score=0.9, query_tm_score=query_tm, target_tm_score=0.6),
    )


@pytest.mark.parametrize(
    ("config", "hits", "expected_score"),
    [
        (FoldseekNoveltyConfig(), [], 0.0),  # no hits: novel
        (FoldseekNoveltyConfig(), [_hit("a", 0.6, 1e-2)], 0.0),  # no hit at or below max_evalue
        (FoldseekNoveltyConfig(), [_hit("a", 0.6, 1e-2), _hit("b", 0.8, 1e-8)], 1.0),  # significant hit
        (
            FoldseekNoveltyConfig(metric="tm_score", foldseek_config={"search_mode": "local", "local_db": "/dbs/pdb"}),
            [_hit("a", 0.6), _hit("b", 0.8)],
            0.6,  # top query TM 0.8 -> (80 - 50) / 50
        ),
    ],
)
def test_foldseek_novelty_scores_closest_hit(config, hits, expected_score):
    """Folds the proposal, runs Foldseek with the given search mode and scores the closest hit."""
    structure = MockStructure()
    prediction = StructurePredictionOutput(structures=[structure])
    search = FoldseekSearchOutput(ticket_id="", hits=hits, num_hits=len(hits), databases_queried=["db"], result_url="")
    with (
        patch(f"{_MODULE}.predict_structures", return_value=prediction),
        patch(f"{_MODULE}.run_foldseek_search", return_value=search) as mock_search,
    ):
        (out,) = foldseek_novelty_constraint([(Sequence("MKTAYIAKQRQISFVK", "protein"),)], config)

    assert mock_search.call_args.args[1] is config.foldseek_config
    assert out.score == pytest.approx(expected_score)
    assert out.structures == (structure,)


def test_foldseek_novelty_rejects_prediction_count_mismatch():
    """A predictor that drops a structure raises instead of misaligning hits with proposals."""
    prediction = StructurePredictionOutput(structures=[MockStructure()])
    seqs = [(Sequence("MKTAYIAKQRQISFVK", "protein"),), (Sequence("MKTAYIAKQRQISFVA", "protein"),)]
    with (
        patch(f"{_MODULE}.predict_structures", return_value=prediction),
        pytest.raises(RuntimeError, match="expected 2 predictions, got 1"),
    ):
        foldseek_novelty_constraint(seqs, FoldseekNoveltyConfig())
