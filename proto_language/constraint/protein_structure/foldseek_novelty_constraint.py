"""Structure novelty constraint: penalize Foldseek TM-score to known structures above a ceiling.

Each protein proposal is folded with the configured structure predictor (``predict_structures``) and
searched with the proto-tools ``foldseek-search`` tool, either on the public Foldseek server
(``foldseek_config.search_mode="remote"``, default) or a local database (``"local"``).

- ``metric="tm_score"`` (local only; the server returns no TM-scores): 0.0 while the top
  query-normalized TM-score is at or below ``max_tm_score``, rising linearly to 1.0 at TM 1.0.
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
    >>> c = ConstraintRegistry.create("foldseek-novelty", segments=[protein])
    >>> c.config.metric  # 'evalue'
"""

from typing import Any, Literal

from proto_tools import Complex, FoldseekSearchConfig, FoldseekSearchInput, predict_structures, run_foldseek_search
from pydantic import model_validator

from proto_language.constraint.constraint_registry import constraint
from proto_language.constraint.protein_structure.structure_constraint_config import StructureBasedConstraintConfig
from proto_language.core import ConstraintOutput, Sequence
from proto_language.utils import calculate_percentage_range_deviation
from proto_language.utils.base import ConfigField


class FoldseekNoveltyConfig(StructureBasedConstraintConfig):
    """Configuration for the Foldseek structure-novelty constraint.

    Inherits per-tool predictor configs (``esmfold_config``, ``esmfold2_config``,
    ``alphafold3_config``, ``boltz2_config``, ``chai1_config``, ``protenix_config``,
    ``alphafold2_config``, ``alphafold2_binder_config``, ``opendde_config``) from
    ``StructureBasedConstraintConfig``.

    Attributes:
        structure_tool (Literal['esmfold', 'esmfold2', 'alphafold3', 'boltz2', 'chai1', 'protenix', 'alphafold2']):
            Structure predictor used to fold each proposal.
        metric (Literal['evalue', 'tm_score']): Hit statistic to score. ``evalue`` (default, works
            on the public server) is a 0/1 step best used as a filter; ``tm_score`` is graded but
            needs local search.
        max_tm_score (float): Query-normalized TM-score to the closest hit above which the
            proposal is penalized.
        max_evalue (float): E-value at or below which a hit counts as a known homolog (evalue metric).
        foldseek_config (FoldseekSearchConfig): Foldseek settings, including ``search_mode``
            (remote server or local) and ``local_db``.
    """

    structure_tool: Literal["esmfold", "esmfold2", "alphafold3", "boltz2", "chai1", "protenix", "alphafold2"] = (
        ConfigField(
            title="Structure Prediction Tool",
            default="esmfold",
            description="Predictor: esmfold/esmfold2/alphafold3/boltz2/chai1/protenix/alphafold2.",
        )
    )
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
    description="Fold proteins and penalize Foldseek similarity (e-value or TM-score) to known structures.",
    uses_gpu=True,
    tools_called=[
        "esmfold-prediction",
        "esmfold2-prediction",
        "alphafold3-prediction",
        "boltz2-prediction",
        "chai1-prediction",
        "protenix-prediction",
        "alphafold2-prediction",
        "foldseek-search",
    ],
    category="protein_structure",
    supported_sequence_types=["protein"],
)
def foldseek_novelty_constraint(
    input_sequences: list[tuple[Sequence, ...]], config: FoldseekNoveltyConfig
) -> list[ConstraintOutput]:
    """Score proteins by their closest Foldseek hit (best e-value or top query TM-score).

    Args:
        input_sequences (list[tuple[Sequence, ...]]): Per-proposal tuples holding one protein.
        config (FoldseekNoveltyConfig): Metric thresholds, Foldseek search and predictor settings.

    Returns:
        list[ConstraintOutput]: Score in ``[0, 1]`` (0 = novel fold). The predicted structure is
            attached to the input. ``metadata`` carries ``best_evalue`` (None if no hits),
            ``top_tm_score`` (top query TM-score, None unless local), ``top_hit_id`` and ``num_hits``.

    Raises:
        RuntimeError: If the structure predictor returns a different number of structures than inputs.
    """
    complexes = [Complex(chains=[{"sequence": seq.sequence, "entity_type": "protein"}]) for (seq,) in input_sequences]
    prediction = predict_structures(complexes, config.structure_tool, config.tool_config)
    if len(prediction.structures) != len(input_sequences):
        raise RuntimeError(
            f"Foldseek novelty: expected {len(input_sequences)} predictions, got {len(prediction.structures)}."
        )
    results: list[ConstraintOutput] = []
    for structure in prediction.structures:
        hits = run_foldseek_search(FoldseekSearchInput(structure=structure), config.foldseek_config).hits
        best = min(hits, key=lambda hit: hit.evalue, default=None)
        tm_scores = [(hit.metrics["query_tm_score"], hit.target_id) for hit in hits if hit.metrics is not None]
        top_tm, top_tm_id = max(tm_scores, default=(None, None))
        if config.metric == "tm_score":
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
        results.append(ConstraintOutput(score=score, metadata=metadata, structures=(structure,)))
    return results
