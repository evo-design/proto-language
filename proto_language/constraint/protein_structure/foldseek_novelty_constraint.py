"""Structure novelty constraint: penalize Foldseek TM-score to known structures above a ceiling.

Each protein proposal is folded with the configured structure predictor (``predict_structures``) and
searched with the proto-tools ``foldseek-search`` tool against a local Foldseek database
(``foldseek_db``). Local search is required because the public Foldseek server returns
no TM-scores. The score is 0.0 while the top query-normalized TM-score is at or below
``max_tm_score`` and rises linearly to 1.0 at TM-score 1.0 (``calculate_percentage_range_deviation``
on TM x 100). No hits scores 0.0.

Examples:
    Keep a designed fold below TM 0.5 to a local PDB Foldseek database:
    >>> from proto_language.constraint import ConstraintRegistry
    >>> from proto_language.core import Segment
    >>> protein = Segment(length=100, sequence_type="protein")
    >>> c = ConstraintRegistry.create(
    ...     "foldseek-novelty",
    ...     segments=[protein],
    ...     config_dict={"foldseek_db": "/dbs/pdb"},
    ... )
    >>> c.config.max_tm_score  # 0.5
"""

from typing import Any, Literal

from proto_tools import Complex, FoldseekSearchConfig, FoldseekSearchInput, predict_structures, run_foldseek_search

from proto_language.constraint.constraint_registry import constraint
from proto_language.constraint.protein_structure.structure_constraint_config import StructureBasedConstraintConfig
from proto_language.core import ConstraintOutput, Sequence
from proto_language.utils import calculate_percentage_range_deviation
from proto_language.utils.base import ConfigField


class FoldseekNoveltyConfig(StructureBasedConstraintConfig):
    """Configuration for the Foldseek structure-novelty constraint.

    Inherits per-tool predictor configs (``esmfold_config``, ``esmfold2_config``,
    ``alphafold3_config``, ``boltz2_config``, ``chai1_config``, ``protenix_config``,
    ``alphafold2_config``, ``alphafold2_binder_config``) from ``StructureBasedConstraintConfig``.

    Attributes:
        structure_tool (Literal['esmfold', 'esmfold2', 'alphafold3', 'boltz2', 'chai1', 'protenix', 'alphafold2']):
            Structure predictor used to fold each proposal.
        max_tm_score (float): Query-normalized TM-score to the closest hit above which the
            proposal is penalized.
        foldseek_db (str): Path to a local Foldseek database (or directory of PDB files).
        foldseek_config (FoldseekSearchConfig): Advanced Foldseek settings; ``search_mode`` and
            ``local_db`` are overridden to search ``foldseek_db`` locally.
    """

    structure_tool: Literal["esmfold", "esmfold2", "alphafold3", "boltz2", "chai1", "protenix", "alphafold2"] = (
        ConfigField(
            title="Structure Prediction Tool",
            default="esmfold",
            description="Predictor: esmfold/esmfold2/alphafold3/boltz2/chai1/protenix/alphafold2.",
        )
    )
    max_tm_score: float = ConfigField(
        default=0.5,
        ge=0.0,
        lt=1.0,
        title="Max TM-score",
        description="Query-normalized TM-score to the closest hit above which proposals are penalized.",
    )
    foldseek_db: str = ConfigField(
        title="Foldseek Database",
        description="Path to a local Foldseek database (or directory of PDB files) to search.",
    )
    foldseek_config: FoldseekSearchConfig = ConfigField(
        default_factory=FoldseekSearchConfig,
        title="Foldseek Config",
        description="Advanced Foldseek settings; search_mode/local_db are set from foldseek_db.",
    )


@constraint(
    key="foldseek-novelty",
    label="Foldseek Structure Novelty",
    config=FoldseekNoveltyConfig,
    description="Fold proteins and penalize Foldseek TM-score to the closest known structure above a ceiling.",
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
    """Score proteins by their top Foldseek query TM-score relative to ``max_tm_score``.

    Args:
        input_sequences (list[tuple[Sequence, ...]]): Per-proposal tuples holding one protein.
        config (FoldseekNoveltyConfig): TM-score ceiling, Foldseek database and predictor settings.

    Returns:
        list[ConstraintOutput]: Score in ``[0, 1]`` (0 = novel fold). The predicted structure is
            attached to the input. ``metadata`` carries ``max_tm_score`` (top query TM-score,
            0.0 if none), ``top_hit_id`` and ``num_hits``.
    """
    complexes = [Complex(chains=[{"sequence": seq.sequence, "entity_type": "protein"}]) for (seq,) in input_sequences]
    prediction = predict_structures(complexes, config.structure_tool, config.tool_config)
    foldseek_config = config.foldseek_config.model_copy(update={"search_mode": "local", "local_db": config.foldseek_db})

    results: list[ConstraintOutput] = []
    for structure in prediction.structures:
        output = run_foldseek_search(FoldseekSearchInput(structure=structure), foldseek_config)
        scored = [(hit.metrics["query_tm_score"], hit.target_id) for hit in output.hits if hit.metrics is not None]
        tm_score, top_id = max(scored, default=(0.0, None))
        metadata: dict[str, Any] = {"max_tm_score": tm_score, "top_hit_id": top_id, "num_hits": len(output.hits)}
        score = calculate_percentage_range_deviation(100.0 * tm_score, 0.0, 100.0 * config.max_tm_score)
        results.append(ConstraintOutput(score=score, metadata=metadata, structures=(structure,)))
    return results
