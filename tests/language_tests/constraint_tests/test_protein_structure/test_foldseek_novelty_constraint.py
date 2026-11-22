"""Tests for the Foldseek structure-novelty constraint."""

from unittest.mock import patch

import pytest
from proto_tools import FoldseekSearchOutput
from proto_tools.tools.structure_alignment.foldseek.foldseek_search import FoldseekHit, FoldseekHitMetrics

from proto_language.constraint.protein_structure.foldseek_novelty_constraint import (
    FoldseekNoveltyConfig,
    foldseek_novelty_constraint,
)
from proto_language.core import Sequence
from tests.helpers.mock_structure import MockStructure

_MODULE = "proto_language.constraint.protein_structure.foldseek_novelty_constraint"


def _hit(target_id: str, query_tm: float | None, evalue: float = 1e-3) -> FoldseekHit:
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
        metrics=None
        if query_tm is None
        else FoldseekHitMetrics(alignment_tm_score=0.9, query_tm_score=query_tm, target_tm_score=0.6),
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
    """Searches the attached structure with the given search mode and scores the closest hit."""
    structure = MockStructure()
    search = FoldseekSearchOutput(ticket_id="", hits=hits, num_hits=len(hits), databases_queried=["db"], result_url="")
    with patch(f"{_MODULE}.run_foldseek_search", return_value=search) as mock_search:
        (out,) = foldseek_novelty_constraint([(Sequence("MKTAYIAKQRQISFVK", "protein", structure=structure),)], config)

    assert mock_search.call_args.args[0].structure is structure
    assert mock_search.call_args.args[1] is config.foldseek_config
    assert out.score == pytest.approx(expected_score)


def test_foldseek_novelty_requires_attached_structure():
    """A proposal without an attached structure raises instead of being folded here."""
    with pytest.raises(ValueError, match="attached Structure"):
        foldseek_novelty_constraint([(Sequence("MKTAYIAKQRQISFVK", "protein"),)], FoldseekNoveltyConfig())


def test_foldseek_novelty_tm_score_rejects_hits_without_tm_scores():
    """In tm_score mode, hits that carry no TM-scores raise instead of scoring as novel."""
    config = FoldseekNoveltyConfig(metric="tm_score", foldseek_config={"search_mode": "local", "local_db": "/dbs/pdb"})
    hits = [_hit("a", None)]
    search = FoldseekSearchOutput(ticket_id="", hits=hits, num_hits=1, databases_queried=["db"], result_url="")
    proposal = Sequence("MKTAYIAKQRQISFVK", "protein", structure=MockStructure())
    with patch(f"{_MODULE}.run_foldseek_search", return_value=search), pytest.raises(ValueError, match="TM-scores"):
        foldseek_novelty_constraint([(proposal,)], config)
