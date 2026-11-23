"""Tests for the BLAST sequence-novelty constraint."""

from pathlib import Path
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


def _hit(sseqid: str, pident: float, qstart: int, qend: int, qseqid: str = "proposal_0") -> BlastHit:
    length = abs(qend - qstart) + 1
    return BlastHit(
        qseqid=qseqid,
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


def _run(sequences, config, hits):
    """Run the constraint against a mocked BLAST; return outputs and each submitted query."""
    submitted = []

    def fake_search(inputs, _config):
        query = Path(inputs.query)
        submitted.append(query.read_text() if query.is_file() else inputs.query)
        return BlastSearchOutput(hits=hits)

    with patch(_PATCH, side_effect=fake_search):
        outs = blast_novelty_constraint([(seq,) for seq in sequences], config)
    return outs, submitted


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
    (out,), submitted = _run([Sequence(query, sequence_type)], config, hits)
    assert submitted == [f">proposal_0\n{query}\n"]
    assert out.score == pytest.approx(expected_score)
    assert out.metadata["top_identity"] == expected_identity


def test_blast_novelty_submits_batch_once_and_routes_hits():
    """All proposals go to BLAST in one multi-record query (one call); hits return by qseqid."""
    queries = [_QUERY, "MSTNPKPQRKTKRNTNRRPQDVKFPGG"]
    hits = [_hit("second", 95.0, 1, 27, qseqid="proposal_1"), _hit("first", 40.0, 1, 22, qseqid="proposal_0")]
    config = BlastNoveltyConfig(blast_config={"program": "blastp", "database": "swissprot"})
    outs, submitted = _run([Sequence(q, "protein") for q in queries], config, hits)
    assert submitted == [f">proposal_0\n{queries[0]}\n>proposal_1\n{queries[1]}\n"]
    # The same batch reuses the same query path, so the path-keyed tool cache can hit.
    paths = []
    with patch(_PATCH, side_effect=lambda inputs, _cfg: paths.append(inputs.query) or BlastSearchOutput(hits=hits)):
        for _ in range(2):
            blast_novelty_constraint([(Sequence(q, "protein"),) for q in queries], config)
    assert paths[0] == paths[1]
    assert [out.metadata["top_hit_id"] for out in outs] == ["first", "second"]
    assert [out.score for out in outs] == pytest.approx([0.0, 25.0 / 30.0])


def test_blast_novelty_rejects_hits_for_unsubmitted_queries():
    """A hit whose qseqid matches no submitted proposal raises instead of being dropped."""
    config = BlastNoveltyConfig(blast_config={"program": "blastp", "database": "swissprot"})
    output = BlastSearchOutput(hits=[_hit("x", 90.0, 1, 22, qseqid="query")])
    with patch(_PATCH, return_value=output), pytest.raises(ValueError, match="not submitted"):
        blast_novelty_constraint([(Sequence(_QUERY, "protein"),)], config)


def test_blast_novelty_rejects_program_type_mismatch():
    """A nucleotide BLAST program cannot search a protein query."""
    with pytest.raises(ValueError, match="blastn"):
        blast_novelty_constraint([(Sequence(_QUERY, "protein"),)], BlastNoveltyConfig())
