"""Structure novelty constraint: penalize significant Foldseek hits (e-value or TM-score) to known structures.

The ``Structure`` attached to each protein proposal is searched with the proto-tools
``foldseek-search`` tool, either on the public Foldseek server (``foldseek_config.search_mode="remote"``,
default) or a local database (``"local"``). Nothing is folded here: attach the structure upstream, like
``pyrosetta-interface``, by listing a structure-predicting constraint (e.g. ``structure-plddt`` on the
protein alone) before this one in the same stage. The whole attached structure is searched, so attach a
single-chain fold to test one chain. Filters run before scorers, so when this constraint is a
filter the structure-predicting constraint must be a filter too (or run in an earlier stage).
A missing structure raises.

- ``metric="tm_score"`` (local only; the server returns no TM-scores): 0.0 while the top
  query-normalized TM-score is at or below ``max_tm_score``, rising linearly to 1.0 at TM 1.0.
  Hits without TM-scores raise (local Foldseek output always carries them).
- ``metric="evalue"``: 1.0 if any hit has an e-value at or below ``max_evalue``, else 0.0.
  Filtered here because the public server ignores ``foldseek_config.evalue``. This 0/1 step gives an
  optimizer no gradient toward novelty, so it suits a filter (``threshold``) better than a weighted
  score; use ``tm_score`` with a local database for a graded penalty.

No hits scores 0.0.

Examples:
    Penalize significant hits on the public Foldseek server:
    >>> from proto_language.constraint import ConstraintRegistry
    >>> from proto_language.core import Segment
    >>> protein = Segment(length=100, sequence_type="protein")
    >>> fold = ConstraintRegistry.create("structure-plddt", segments=[protein], config_dict={})
    >>> c = ConstraintRegistry.create("foldseek-novelty", segments=[protein])  # listed after ``fold``
    >>> c.config.metric  # 'evalue'
"""

from typing import Any, Literal

from proto_tools import FoldseekSearchConfig, FoldseekSearchInput, run_foldseek_search
from pydantic import model_validator

from proto_language.constraint.constraint_registry import InputSlot, constraint
from proto_language.core import ConstraintOutput, Sequence
from proto_language.utils import calculate_percentage_range_deviation
from proto_language.utils.base import BaseConfig, ConfigField


class FoldseekNoveltyConfig(BaseConfig):
    """Configuration for the Foldseek structure-novelty constraint.

    Attributes:
        metric (Literal['evalue', 'tm_score']): Hit statistic to score. ``evalue`` (default, works
            on the public server) is a 0/1 step best used as a filter; ``tm_score`` is graded but
            needs local search.
        max_tm_score (float): Query-normalized TM-score to the closest hit above which the
            proposal is penalized.
        max_evalue (float): E-value at or below which a hit counts as a known homolog (evalue metric).
        foldseek_config (FoldseekSearchConfig): Foldseek settings, including ``search_mode``
            (remote server or local) and ``local_db``.
    """

    metric: Literal["evalue", "tm_score"] = ConfigField(
        default="evalue",
        title="Metric",
        description="evalue: 0/1 step (best as a filter); tm_score: graded, requires local search.",
    )
    max_tm_score: float = ConfigField(
        default=0.5,
        ge=0.0,
        lt=1.0,
        title="Max TM-score",
        description="Query-normalized TM-score to the closest hit above which proposals are penalized.",
    )
    max_evalue: float = ConfigField(
        default=1e-3,
        gt=0.0,
        title="Max E-value",
        description="E-value at or below which a hit counts as a known homolog (evalue metric).",
    )
    foldseek_config: FoldseekSearchConfig = ConfigField(
        default_factory=FoldseekSearchConfig,
        title="Foldseek Config",
        description="Foldseek settings: search_mode (remote server or local) and local_db.",
    )

    @model_validator(mode="after")
    def _tm_score_needs_local(self) -> "FoldseekNoveltyConfig":
        if self.metric == "tm_score" and self.foldseek_config.search_mode != "local":
            raise ValueError(
                "metric='tm_score' needs foldseek_config.search_mode='local'; the server has no TM-scores."
            )
        return self


@constraint(
    key="foldseek-novelty",
    label="Foldseek Structure Novelty",
    config=FoldseekNoveltyConfig,
    description="Penalize Foldseek similarity (e-value or TM-score) of an attached structure to known structures.",
    uses_gpu=False,
    tools_called=["foldseek-search"],
    category="protein_structure",
    supported_sequence_types=["protein"],
    input_labels=[InputSlot(label="Structure Carrier", requires_structure=True)],
)
def foldseek_novelty_constraint(
    input_sequences: list[tuple[Sequence, ...]], config: FoldseekNoveltyConfig
) -> list[ConstraintOutput]:
    """Score proteins by their closest Foldseek hit (best e-value or top query TM-score).

    Args:
        input_sequences (list[tuple[Sequence, ...]]): Per-proposal 1-tuples whose protein carries an
            attached ``Structure``.
        config (FoldseekNoveltyConfig): Metric thresholds and Foldseek search settings.

    Returns:
        list[ConstraintOutput]: Score in ``[0, 1]`` (0 = novel fold). ``metadata`` carries ``best_evalue`` (None if no hits),
            ``top_tm_score`` (top query TM-score, None unless local), ``top_hit_id`` and ``num_hits``.

    Raises:
        ValueError: If a proposal has no attached structure, or ``metric="tm_score"`` and the
            search returns hits without TM-scores.
    """
    results: list[ConstraintOutput] = []
    for (seq,) in input_sequences:
        structure = seq.structure
        if structure is None:
            raise ValueError("foldseek-novelty requires the input sequence to carry an attached Structure.")
        hits = run_foldseek_search(FoldseekSearchInput(structure=structure), config.foldseek_config).hits
        best = min(hits, key=lambda hit: hit.evalue, default=None)
        tm_scores = [(hit.metrics["query_tm_score"], hit.target_id) for hit in hits if hit.metrics is not None]
        top_tm, top_tm_id = max(tm_scores, default=(None, None))
        if config.metric == "tm_score":
            if hits and top_tm is None:
                raise ValueError("foldseek-novelty metric='tm_score' got Foldseek hits without TM-scores.")
            top_id = top_tm_id
            score = calculate_percentage_range_deviation(100.0 * (top_tm or 0.0), 0.0, 100.0 * config.max_tm_score)
        else:
            top_id = best.target_id if best else None
            score = 1.0 if best and best.evalue <= config.max_evalue else 0.0
        metadata: dict[str, Any] = {
            "best_evalue": best.evalue if best else None,
            "top_tm_score": top_tm,
            "top_hit_id": top_id,
            "num_hits": len(hits),
        }
        results.append(ConstraintOutput(score=score, metadata=metadata))
    return results
