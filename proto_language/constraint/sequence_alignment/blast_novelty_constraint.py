"""Sequence novelty constraint: penalize BLAST identity to known sequences above a ceiling.

Each proposal is searched with the proto-tools ``blast-search`` tool, either online against an NCBI
database (``blast_config.database``, e.g. ``nt``/``nr``; slow and rate-limited) or locally against a
BLAST+ database stem (``search_mode="local"``, ``local_db``). Hits covering less than
``min_query_coverage`` of the query are ignored; coverage is measured per HSP (one local alignment),
so a subject matched by several short HSPs does not add them up. The score is 0.0 while the top
remaining percent identity is at or below ``max_identity`` and rises linearly to 1.0 at 100% identity
(``calculate_percentage_range_deviation``). No qualifying hits scores 0.0.

Use it to check novelty against public NCBI databases (``nr``, ``nt``, Swiss-Prot) without a local
copy, or for DNA queries. For proteins against your own reference set, ``protein-max-identity``
(MMseqs2) is faster; ``mmseqs-gene-similarity`` covers local gene databases.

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

from typing import Any

from proto_tools import BlastSearchConfig, BlastSearchInput, run_blast_search

from proto_language.constraint.constraint_registry import constraint
from proto_language.core import ConstraintOutput, Sequence
from proto_language.utils import calculate_percentage_range_deviation
from proto_language.utils.base import BaseConfig, ConfigField

# BLAST programs whose query is nucleotide vs. protein.
_PROGRAM_QUERY_TYPE = {"blastn": "dna", "blastx": "dna", "tblastx": "dna", "blastp": "protein", "tblastn": "protein"}


class BlastNoveltyConfig(BaseConfig):
    """Configuration for the BLAST sequence-novelty constraint.

    Attributes:
        max_identity (float): Percent identity (0-100) to the closest qualifying hit above
            which the proposal is penalized.
        min_query_coverage (float): Minimum fraction of the query a single HSP must span
            to count (filters short local matches; HSPs of one subject are not summed).
        blast_config (BlastSearchConfig): BLAST search settings; ``program`` must match the
            input type (blastn/blastx/tblastx for DNA, blastp/tblastn for protein).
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
    blast_config: BlastSearchConfig = ConfigField(
        default_factory=BlastSearchConfig,
        title="BLAST Config",
        description="BLAST search settings (online NCBI database or local BLAST+ database).",
    )


@constraint(
    key="blast-novelty",
    label="BLAST Sequence Novelty",
    config=BlastNoveltyConfig,
    description="Penalize percent identity to the closest BLAST hit (online NCBI or local database) above a novelty ceiling.",
    tools_called=["blast-search"],
    category="sequence_alignment",
    supported_sequence_types=["dna", "protein"],
)
def blast_novelty_constraint(
    input_sequences: list[tuple[Sequence, ...]], config: BlastNoveltyConfig
) -> list[ConstraintOutput]:
    """Score proposals by their top BLAST identity relative to ``max_identity``.

    Args:
        input_sequences (list[tuple[Sequence, ...]]): Per-proposal tuples holding one DNA or
            protein sequence.
        config (BlastNoveltyConfig): Identity ceiling, coverage filter and BLAST settings.

    Returns:
        list[ConstraintOutput]: Score in ``[0, 1]`` (0 = novel). ``metadata`` carries
            ``top_identity`` (top qualifying percent identity, 0.0 if none), ``top_hit_id``
            and ``num_hits`` (qualifying hits).

    Raises:
        ValueError: If ``blast_config.program`` does not match a proposal's sequence type.
    """
    program = config.blast_config.program
    results: list[ConstraintOutput] = []
    for (seq,) in input_sequences:
        if _PROGRAM_QUERY_TYPE[program] != seq.sequence_type:
            raise ValueError(f"blast_config.program={program!r} cannot search a {seq.sequence_type} query.")
        output = run_blast_search(BlastSearchInput(query=seq.sequence), config.blast_config)
        query_len = len(seq.sequence)
        hits = [hit for hit in output.hits if (abs(hit.qend - hit.qstart) + 1) / query_len >= config.min_query_coverage]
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
