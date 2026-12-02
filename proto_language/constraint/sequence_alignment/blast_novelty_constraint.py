"""Sequence novelty constraints: penalize BLAST identity to known sequences above a ceiling.

This module hosts two constraints that differ only in where they search, mirroring the
proto-tools BLAST tools. ``blast-novelty`` searches an NCBI database (``blast_config.database``,
e.g. ``nt``/``nr``/``swissprot``) online with ``blast-search``; the service is slow and
rate-limited, so each batch is one submission rather than one per proposal.
``local-blast-novelty`` searches a BLAST+ database on disk (``blast_config.database`` is its path
stem; build one with ``blast-create-db``) with ``local-blast-search``.

Both search the proposals of one batch together, as one multi-record FASTA query whose hits are
routed back to proposals by ``qseqid``. Hits covering less than ``min_query_coverage`` of the query
are ignored; coverage is measured per HSP (one local alignment), so a subject matched by several
short HSPs does not add them up. The score is 0.0 while the top remaining percent identity is at or
below ``max_identity`` and rises linearly to 1.0 at 100% identity
(``calculate_percentage_range_deviation``). No qualifying hits scores 0.0.

``blast_config.evalue`` is unset by default, so BLAST's default cutoff of 10 applies. An identical
match to a short peptide can have an E-value above 10 and go unreported, which reads as novel: raise
``blast_config.evalue`` for short peptides, and for ``local-blast-novelty`` also consider
``task="blastp-short"``.

Use ``blast-novelty`` to check novelty against public NCBI databases without a local copy, and
``local-blast-novelty`` for your own reference set or a local copy of one, or for DNA queries. For
proteins against your own reference set, ``protein-max-identity`` (MMseqs2) is faster;
``mmseqs-gene-similarity`` covers local gene databases.

Examples:
    Keep a designed protein below 60% identity to Swiss-Prot:
    >>> from proto_language.constraint import ConstraintRegistry
    >>> from proto_language.core import Segment
    >>> protein = Segment(length=100, sequence_type="protein")
    >>> c = ConstraintRegistry.create(
    ...     "blast-novelty",
    ...     segments=[protein],
    ...     config_dict={"max_identity": 60.0, "blast_config": {"program": "blastp", "database": "swissprot"}},
    ... )
    >>> c.config.min_query_coverage  # 0.5
"""

import hashlib
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from proto_tools import (
    BlastSearchConfig,
    BlastSearchInput,
    LocalBlastSearchConfig,
    run_blast_search,
    run_local_blast_search,
)
from proto_tools.tools.sequence_alignment import BlastHit
from proto_tools.utils import BaseToolOutput

from proto_language.constraint.constraint_registry import constraint
from proto_language.core import ConstraintOutput, Sequence
from proto_language.utils import calculate_percentage_range_deviation
from proto_language.utils.base import BaseConfig, ConfigField

# BLAST programs whose query is nucleotide vs. protein.
_PROGRAM_QUERY_TYPE = {"blastn": "dna", "blastx": "dna", "tblastx": "dna", "blastp": "protein", "tblastn": "protein"}


class _BlastNoveltyBaseConfig(BaseConfig):
    """Identity ceiling and coverage filter shared by the BLAST novelty constraints.

    Attributes:
        max_identity (float): Percent identity (0-100) to the closest qualifying hit above
            which the proposal is penalized.
        min_query_coverage (float): Minimum fraction of the query a single HSP must span
            to count (filters short local matches; HSPs of one subject are not summed).
    """

    max_identity: float = ConfigField(
        default=70.0,
        ge=0.0,
        lt=100.0,
        title="Max Percent Identity",
        description="Percent identity (0-100) to the closest hit above which proposals are penalized.",
    )
    min_query_coverage: float = ConfigField(
        default=0.5,
        ge=0.0,
        le=1.0,
        title="Min Query Coverage",
        description="Minimum fraction of the query one HSP must span to count (HSPs are not summed).",
    )


class BlastNoveltyConfig(_BlastNoveltyBaseConfig):
    """Configuration for the online BLAST sequence-novelty constraint.

    Attributes:
        max_identity (float): Percent identity (0-100) to the closest qualifying hit above
            which the proposal is penalized.
        min_query_coverage (float): Minimum fraction of the query a single HSP must span
            to count (filters short local matches; HSPs of one subject are not summed).
        blast_config (BlastSearchConfig): NCBI BLAST settings; ``program`` must match the
            input type (blastn/blastx/tblastx for DNA, blastp/tblastn for protein). Its
            ``evalue`` defaults to BLAST's 10; raise it for short peptides (see module docs).
    """

    blast_config: BlastSearchConfig = ConfigField(
        default_factory=BlastSearchConfig,
        title="BLAST Config",
        description="NCBI BLAST search settings (program and NCBI database).",
    )


class LocalBlastNoveltyConfig(_BlastNoveltyBaseConfig):
    """Configuration for the local BLAST+ sequence-novelty constraint.

    Attributes:
        max_identity (float): Percent identity (0-100) to the closest qualifying hit above
            which the proposal is penalized.
        min_query_coverage (float): Minimum fraction of the query a single HSP must span
            to count (filters short local matches; HSPs of one subject are not summed).
        blast_config (LocalBlastSearchConfig): BLAST+ settings; ``database`` is the local
            database path stem and ``program`` must match the input type (blastn/blastx/tblastx
            for DNA, blastp/tblastn for protein). Its ``evalue`` defaults to BLAST's 10; for
            short peptides raise it and consider ``task="blastp-short"`` (see module docs).
    """

    blast_config: LocalBlastSearchConfig = ConfigField(
        title="Local BLAST Config",
        description="BLAST+ search settings; `database` is the path stem of a local BLAST database.",
    )


@constraint(
    key="blast-novelty",
    label="BLAST Sequence Novelty",
    config=BlastNoveltyConfig,
    description="Penalize percent identity to the closest NCBI BLAST hit (online) above a novelty ceiling.",
    tools_called=["blast-search"],
    category="sequence_alignment",
    supported_sequence_types=["dna", "protein"],
)
def blast_novelty_constraint(
    input_sequences: list[tuple[Sequence, ...]], config: BlastNoveltyConfig
) -> list[ConstraintOutput]:
    """Score proposals by their top online BLAST identity relative to ``max_identity``.

    Args:
        input_sequences (list[tuple[Sequence, ...]]): Per-proposal tuples holding one DNA or
            protein sequence.
        config (BlastNoveltyConfig): Identity ceiling, coverage filter and NCBI BLAST settings.

    Returns:
        list[ConstraintOutput]: Score in ``[0, 1]`` (0 = novel). ``metadata`` carries
            ``top_identity`` (top qualifying percent identity, 0.0 if none), ``top_hit_id``
            and ``num_hits`` (qualifying hits).

    Raises:
        ValueError: If ``blast_config.program`` does not match a proposal's sequence type, or
            BLAST returns a hit for a query that was not submitted.
    """
    return _score_novelty(input_sequences, config, lambda query: run_blast_search(query, config.blast_config))


@constraint(
    key="local-blast-novelty",
    label="Local BLAST Sequence Novelty",
    config=LocalBlastNoveltyConfig,
    description="Penalize percent identity to the closest hit in a local BLAST+ database above a novelty ceiling.",
    tools_called=["local-blast-search"],
    category="sequence_alignment",
    supported_sequence_types=["dna", "protein"],
)
def local_blast_novelty_constraint(
    input_sequences: list[tuple[Sequence, ...]], config: LocalBlastNoveltyConfig
) -> list[ConstraintOutput]:
    """Score proposals by their top local BLAST+ identity relative to ``max_identity``.

    Args:
        input_sequences (list[tuple[Sequence, ...]]): Per-proposal tuples holding one DNA or
            protein sequence.
        config (LocalBlastNoveltyConfig): Identity ceiling, coverage filter and BLAST+ settings.

    Returns:
        list[ConstraintOutput]: Score in ``[0, 1]`` (0 = novel). ``metadata`` carries
            ``top_identity`` (top qualifying percent identity, 0.0 if none), ``top_hit_id``
            and ``num_hits`` (qualifying hits).

    Raises:
        ValueError: If ``blast_config.program`` does not match a proposal's sequence type, or
            BLAST returns a hit for a query that was not submitted.
    """
    return _score_novelty(input_sequences, config, lambda query: run_local_blast_search(query, config.blast_config))


def _score_novelty(
    input_sequences: list[tuple[Sequence, ...]],
    config: BlastNoveltyConfig | LocalBlastNoveltyConfig,
    search: Callable[[BlastSearchInput], BaseToolOutput],
) -> list[ConstraintOutput]:
    """Search a batch as one FASTA query, route hits by ``qseqid`` and score the top covered identity.

    Args:
        input_sequences (list[tuple[Sequence, ...]]): Per-proposal tuples holding one sequence.
        config (BlastNoveltyConfig | LocalBlastNoveltyConfig): Identity ceiling, coverage filter
            and the BLAST settings whose ``program`` must match each proposal's sequence type.
        search (Callable[[BlastSearchInput], BaseToolOutput]): Runs the BLAST tool on the query.

    Returns:
        list[ConstraintOutput]: One scored output per proposal.

    Raises:
        ValueError: If ``blast_config.program`` does not match a proposal's sequence type, or BLAST returns
            a hit for a query that was not submitted.
    """
    program = config.blast_config.program
    for (seq,) in input_sequences:
        if _PROGRAM_QUERY_TYPE[program] != seq.sequence_type:
            raise ValueError(f"blast_config.program={program!r} cannot search a {seq.sequence_type} query.")
    if not input_sequences:
        return []

    # One multi-record query per batch: the online NCBI service is rate-limited per submission.
    query_ids = [f"proposal_{i}" for i in range(len(input_sequences))]
    fasta = "".join(
        f">{query_id}\n{seq.sequence}\n" for query_id, (seq,) in zip(query_ids, input_sequences, strict=True)
    )
    # The tool cache keys on the query path: a content-addressed file in a fixed directory lets an
    # identical batch hit it, and a path is only ever reused for the same content.
    query_path = (
        Path(tempfile.gettempdir())
        / "proto_language_blast_novelty"
        / f"{hashlib.sha256(fasta.encode()).hexdigest()}.fasta"
    )
    query_path.parent.mkdir(parents=True, exist_ok=True)
    if not query_path.exists():
        query_path.write_text(fasta)
    output = search(BlastSearchInput(query=query_path))

    hits_by_query: dict[str, list[BlastHit]] = {query_id: [] for query_id in query_ids}
    for hit in output.hits:
        if hit.qseqid not in hits_by_query:
            raise ValueError(f"BLAST returned a hit for query {hit.qseqid!r}, which was not submitted.")
        hits_by_query[hit.qseqid].append(hit)

    results: list[ConstraintOutput] = []
    for query_id, (seq,) in zip(query_ids, input_sequences, strict=True):
        query_len = len(seq.sequence)
        hits = [
            hit
            for hit in hits_by_query[query_id]
            if (abs(hit.qend - hit.qstart) + 1) / query_len >= config.min_query_coverage
        ]
        top = max(hits, key=lambda hit: hit.pident, default=None)
        identity = top.pident if top is not None else 0.0
        metadata: dict[str, Any] = {
            "top_identity": identity,
            "top_hit_id": top.sseqid if top is not None else None,
            "num_hits": len(hits),
        }
        score = calculate_percentage_range_deviation(identity, 0.0, config.max_identity)
        results.append(ConstraintOutput(score=score, metadata=metadata))
    return results
