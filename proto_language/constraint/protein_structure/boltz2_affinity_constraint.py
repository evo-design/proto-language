"""Boltz-2 small-molecule binding-affinity constraint.

Folds each protein(s) + ligand complex with the proto-tools ``boltz2-affinity`` tool and scores the
predicted binding. ``metric="probability"`` scores ``1 - affinity_probability_binary`` (the binder
probability); ``metric="affinity"`` linearly penalizes the predicted ``affinity_pred_value``
(log10 IC50 in μM) above ``target_affinity``, reaching 1.0 at ``target_affinity + affinity_tolerance``.
Each complex needs at least one protein and exactly one ligand (SMILES) segment.
Use this for the affinity head; ``boltz2-binding-strength`` instead scores Boltz-2 structure
confidence (ipTM, pLDDT, PDE) and also covers protein-protein and protein-nucleic-acid complexes.

Examples:
    Score a designed protein against a fixed ligand by binder probability:
    >>> from proto_language.constraint import ConstraintRegistry
    >>> from proto_language.core import Segment
    >>> protein = Segment(length=80, sequence_type="protein")
    >>> ligand = Segment(sequence="N[C@@H](Cc1ccc(O)cc1)C(=O)O", sequence_type="ligand")
    >>> c = ConstraintRegistry.create("boltz2-affinity", segments=[protein, ligand], config_dict={})
    >>> c.config.metric  # "probability"
"""

from typing import Literal

from proto_tools import Boltz2AffinityConfig, Boltz2AffinityInput, Complex, run_boltz2_affinity

from proto_language.constraint.constraint_registry import constraint
from proto_language.core import ConstraintOutput, Sequence
from proto_language.utils import MAX_ENERGY, MIN_ENERGY
from proto_language.utils.base import BaseConfig, ConfigField


class Boltz2AffinityConstraintConfig(BaseConfig):
    """Configuration for the Boltz-2 binding-affinity constraint.

    Attributes:
        metric (Literal['probability', 'affinity']): ``"probability"`` scores
            ``1 - affinity_probability_binary``; ``"affinity"`` scores the predicted
            log10 IC50 (μM) against ``target_affinity``/``affinity_tolerance``. Boltz-2's authors
            recommend the binder probability for separating binders from non-binders (hit
            discovery) and the affinity value for ranking compounds already known to bind
            (hit-to-lead and lead optimization).
        target_affinity (float): log10 IC50 (μM) at or below which the affinity score is 0.0
            (e.g. -1.0 = 100 nM). Used when ``metric="affinity"``.
        affinity_tolerance (float): log10 units above ``target_affinity`` at which the
            affinity score reaches 1.0. Used when ``metric="affinity"``.
        boltz2_affinity_config (Boltz2AffinityConfig): Boltz-2 affinity tool configuration.
    """

    metric: Literal["probability", "affinity"] = ConfigField(
        default="probability",
        title="Metric",
        description="'probability' (1 - binder probability) or 'affinity' (log10 IC50 μM vs target).",
    )
    target_affinity: float = ConfigField(
        default=-1.0,
        title="Target Affinity (log10 IC50 μM)",
        description="log10 IC50 (μM) at or below which the affinity score is 0 (-1.0 = 100 nM).",
    )
    affinity_tolerance: float = ConfigField(
        default=3.0,
        gt=0.0,
        title="Affinity Tolerance (log10)",
        description="log10 units above target_affinity at which the affinity score reaches 1.0.",
    )
    boltz2_affinity_config: Boltz2AffinityConfig = ConfigField(
        default_factory=Boltz2AffinityConfig,
        title="Boltz-2 Affinity Config",
        description="Boltz-2 affinity tool configuration.",
    )


@constraint(
    key="boltz2-affinity",
    label="Boltz-2 Binding Affinity",
    config=Boltz2AffinityConstraintConfig,
    description="Score protein-ligand binding via Boltz-2 binder probability or predicted log10 IC50.",
    uses_gpu=True,
    tools_called=["boltz2-affinity"],
    category="protein_structure",
    supported_sequence_types=["protein", "ligand"],
    input_labels=None,
)
def boltz2_affinity_constraint(
    input_sequences: list[tuple[Sequence, ...]], config: Boltz2AffinityConstraintConfig
) -> list[ConstraintOutput]:
    """Score protein-ligand complexes with Boltz-2 affinity predictions.

    Args:
        input_sequences (list[tuple[Sequence, ...]]): Per-proposal complexes; each tuple holds
            one or more protein chains and exactly one ligand (SMILES) chain.
        config (Boltz2AffinityConstraintConfig): Metric selection, affinity target/tolerance
            and Boltz-2 affinity settings.

    Returns:
        list[ConstraintOutput]: Per-complex score in ``[0.0, 1.0]`` (0 = strong predicted
            binder). The predicted pose is attached to the first slot. ``metadata`` carries
            ``affinity_pred_value`` (log10 IC50 μM) and ``affinity_probability_binary``.
    """
    if not input_sequences:
        return []
    complexes = [
        Complex.model_validate({"chains": [{"sequence": s.sequence, "entity_type": s.sequence_type} for s in seqs]})
        for seqs in input_sequences
    ]
    outputs = run_boltz2_affinity(inputs=Boltz2AffinityInput(complexes=complexes), config=config.boltz2_affinity_config)

    results: list[ConstraintOutput] = []
    for seqs, structure in zip(input_sequences, outputs.structures, strict=True):
        affinity = float(structure.metrics["affinity_pred_value"])
        probability = float(structure.metrics["affinity_probability_binary"])
        if config.metric == "probability":
            raw = 1.0 - probability
        else:
            raw = (affinity - config.target_affinity) / config.affinity_tolerance
        results.append(
            ConstraintOutput(
                score=min(MAX_ENERGY, max(MIN_ENERGY, raw)),
                metadata={"affinity_pred_value": affinity, "affinity_probability_binary": probability},
                structures=(structure,) + (None,) * (len(seqs) - 1),
            )
        )
    return results
