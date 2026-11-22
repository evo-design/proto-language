"""Tests for the BLAST sequence-novelty constraint."""

from unittest.mock import patch

import pytest
from proto_tools import BlastSearchOutput
from proto_tools.tools.sequence_alignment.blast.blast_search import BlastHit

from proto_language.constraint.sequence_alignment.blast_novelty_constraint import (
    BlastNoveltyConfig,
    blast_novelty_constraint,
)
from proto_language.core import Sequence

_PATCH = "proto_language.constraint.sequence_alignment.blast_novelty_constraint.run_blast_search"
_QUERY = "MKTAYIAKQRQISFVKSHFSRQ"  # 22 aa
_DNA_QUERY = "ATGAAAACCGCGTATATTGCGAAACAGCGCCAGATTAGCTTTGTGAAAAGCCATTTTAGCCGCCAG"  # 66 nt


def _hit(sseqid: str, pident: float, qstart: int, qend: int) -> BlastHit:
    length = abs(qend - qstart) + 1
    return BlastHit(
        qseqid="q",
        sseqid=sseqid,
        pident=pident,
        length=length,
        mismatch=0,
        gapopen=0,
        qstart=qstart,
        qend=qend,
        sstart=1,
        send=length,
        evalue=1e-5,
        bitscore=50.0,
    )


@pytest.mark.parametrize(
    ("query", "program", "hits", "expected_score", "expected_identity"),
    [
        (_QUERY, "blastp", [], 0.0, 0.0),  # no hits: novel
        # Short 100% hit is dropped by coverage; 85% full-length hit -> (85 - 70) / 30.
        (_QUERY, "blastp", [_hit("short", 100.0, 1, 5), _hit("full", 85.0, 1, 22)], 0.5, 85.0),
        # blastx minus-frame HSP reports qstart > qend; it still spans the whole 66 nt query.
        (_DNA_QUERY, "blastx", [_hit("minus", 85.0, 66, 1)], 0.5, 85.0),
    ],
)
def test_blast_novelty_scores_top_covered_identity(query, program, hits, expected_score, expected_identity):
    """Score rises linearly above max_identity using only hits passing the coverage filter."""
    sequence_type = "dna" if program == "blastx" else "protein"
    config = BlastNoveltyConfig(blast_config={"program": program, "database": "swissprot"})
    with patch(_PATCH, return_value=BlastSearchOutput(hits=hits)) as mock_run:
        (out,) = blast_novelty_constraint([(Sequence(query, sequence_type),)], config)
    assert mock_run.call_args.args[0].query == query
    assert out.score == pytest.approx(expected_score)
    assert out.metadata["top_identity"] == expected_identity


def test_blast_novelty_rejects_program_type_mismatch():
    """A nucleotide BLAST program cannot search a protein query."""
    with pytest.raises(ValueError, match="blastn"):
        blast_novelty_constraint([(Sequence(_QUERY, "protein"),)], BlastNoveltyConfig())
