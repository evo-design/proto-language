"""Tests for the online and local BLAST sequence-novelty constraints."""

from pathlib import Path
from unittest.mock import patch

import pytest
from proto_tools import BlastSearchConfig, BlastSearchOutput, LocalBlastSearchConfig
from proto_tools.tools.sequence_alignment import BlastHit
from pydantic import ValidationError

from proto_language.constraint import ConstraintRegistry
from proto_language.constraint.sequence_alignment.blast_novelty_constraint import (
    BlastNoveltyConfig,
    LocalBlastNoveltyConfig,
    blast_novelty_constraint,
    local_blast_novelty_constraint,
)
from proto_language.core import Segment, Sequence

_MODULE = "proto_language.constraint.sequence_alignment.blast_novelty_constraint"
_QUERY = "MKTAYIAKQRQISFVKSHFSRQ"  # 22 aa
_DNA_QUERY = "ATGAAAACCGCGTATATTGCGAAACAGCGCCAGATTAGCTTTGTGAAAAGCCATTTTAGCCGCCAG"  # 66 nt

# (constraint function, its config class, the tool runner it must call, a database it accepts)
_ONLINE = (blast_novelty_constraint, BlastNoveltyConfig, "run_blast_search", "swissprot")
_LOCAL = (local_blast_novelty_constraint, LocalBlastNoveltyConfig, "run_local_blast_search", "/db/reference")
_KINDS = pytest.mark.parametrize("kind", [_ONLINE, _LOCAL], ids=["online", "local"])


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


def _config(kind, program="blastp"):
    _, config_cls, _, database = kind
    return config_cls(blast_config={"program": program, "database": database})


def _run(kind, sequences, config, hits):
    """Run the constraint against a mocked BLAST tool; return outputs and each submitted query."""
    function, _, runner, _ = kind
    submitted = []

    def fake_search(inputs, _config):
        query = Path(inputs.query)
        submitted.append(query.read_text() if query.is_file() else inputs.query)
        return BlastSearchOutput(hits=hits)

    with patch(f"{_MODULE}.{runner}", side_effect=fake_search):
        outs = function([(seq,) for seq in sequences], config)
    return outs, submitted


@_KINDS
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
def test_blast_novelty_scores_top_covered_identity(kind, query, program, hits, expected_score, expected_identity):
    """Score rises linearly above max_identity using only hits passing the coverage filter."""
    sequence_type = "dna" if program == "blastx" else "protein"
    (out,), submitted = _run(kind, [Sequence(query, sequence_type)], _config(kind, program), hits)
    assert submitted == [f">proposal_0\n{query}\n"]
    assert out.score == pytest.approx(expected_score)
    assert out.metadata["top_identity"] == expected_identity


@_KINDS
def test_blast_novelty_submits_batch_once_and_routes_hits(kind):
    """All proposals go to BLAST in one multi-record query (one call); hits return by qseqid."""
    function, _, runner, _ = kind
    queries = [_QUERY, "MSTNPKPQRKTKRNTNRRPQDVKFPGG"]
    hits = [_hit("second", 95.0, 1, 27, qseqid="proposal_1"), _hit("first", 40.0, 1, 22, qseqid="proposal_0")]
    config = _config(kind)
    outs, submitted = _run(kind, [Sequence(q, "protein") for q in queries], config, hits)
    assert submitted == [f">proposal_0\n{queries[0]}\n>proposal_1\n{queries[1]}\n"]
    # The same batch reuses the same query path, so the path-keyed tool cache can hit.
    paths = []

    def record_path(inputs, _config):
        paths.append(inputs.query)
        return BlastSearchOutput(hits=hits)

    with patch(f"{_MODULE}.{runner}", side_effect=record_path):
        for _ in range(2):
            function([(Sequence(q, "protein"),) for q in queries], config)
    assert paths[0] == paths[1]
    assert [out.metadata["top_hit_id"] for out in outs] == ["first", "second"]
    assert [out.score for out in outs] == pytest.approx([0.0, 25.0 / 30.0])


@_KINDS
def test_blast_novelty_rejects_hits_for_unsubmitted_queries(kind):
    """A hit whose qseqid matches no submitted proposal raises instead of being dropped."""
    with pytest.raises(ValueError, match="not submitted"):
        _run(kind, [Sequence(_QUERY, "protein")], _config(kind), [_hit("x", 90.0, 1, 22, qseqid="query")])


@_KINDS
def test_blast_novelty_rejects_program_type_mismatch(kind):
    """A nucleotide BLAST program cannot search a protein query."""
    function = kind[0]
    with pytest.raises(ValueError, match="blastn"):
        function([(Sequence(_QUERY, "protein"),)], _config(kind, "blastn"))


@_KINDS
def test_blast_novelty_calls_its_own_tool(kind):
    """Each constraint runs its own BLAST tool with its config and never the other one."""
    function, _, runner, _ = kind
    other = "run_local_blast_search" if runner == "run_blast_search" else "run_blast_search"
    config = _config(kind)
    with (
        patch(f"{_MODULE}.{runner}", return_value=BlastSearchOutput(hits=[])) as called,
        patch(f"{_MODULE}.{other}") as not_called,
    ):
        function([(Sequence(_QUERY, "protein"),)], config)
    called.assert_called_once()
    assert called.call_args.args[1] is config.blast_config
    not_called.assert_not_called()


def test_blast_novelty_registrations_name_their_tools():
    """The registry records which BLAST tool each constraint calls and which config it takes."""
    online, local = ConstraintRegistry.get("blast-novelty"), ConstraintRegistry.get("local-blast-novelty")
    assert online.tools_called == ["blast-search"]
    assert local.tools_called == ["local-blast-search"]
    assert isinstance(BlastNoveltyConfig().blast_config, BlastSearchConfig)
    assert LocalBlastNoveltyConfig.model_fields["blast_config"].annotation is LocalBlastSearchConfig


@pytest.mark.parametrize(
    "blast_config",
    [
        {"program": "blastp", "search_mode": "local", "local_db": "/db/reference"},
        {"program": "blastp", "database": "/db/reference"},
        {"program": "blastp", "database": "swissprot", "task": "blastp-short"},
    ],
    ids=["search_mode", "local_path", "task"],
)
def test_blast_novelty_rejects_local_mode_config(blast_config):
    """An old local-mode config on the online constraint fails validation instead of searching NCBI."""
    protein = Segment(length=22, sequence_type="protein")
    with pytest.raises(ValueError, match="'blast-novelty' config invalid — blast_config"):
        ConstraintRegistry.create("blast-novelty", segments=[protein], config_dict={"blast_config": blast_config})


def test_local_blast_novelty_requires_database():
    """The local constraint has no default database to search."""
    with pytest.raises(ValidationError, match="database is required"):
        LocalBlastNoveltyConfig(blast_config={"program": "blastp"})
    with pytest.raises(ValidationError, match="blast_config"):
        LocalBlastNoveltyConfig()
