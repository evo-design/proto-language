"""AF2-backed structural geometry objectives.

These constraints expose geometric and fold-shaping objectives that can be used
for design, filtering, or ranking. They are separate from structure confidence
metrics: contact, compactness, secondary-structure, distogram, and
termini-distance losses describe desired structural features rather than
prediction confidence. Each is computed by the AF2 binder backend and, where
its protocol offers the quantity, by the single-chain hallucination and
fixed-backbone (fixbb) backends.
"""

from proto_language.constraint.constraint_registry import constraint
from proto_language.constraint.protein_structure.structure_constraint_config import (
    AF2_DESIGN_TOOLS,
    AF2BinderStructureConstraintConfig,
    AF2DeNovoStructureConstraintConfig,
    AF2ReferenceStructureConstraintConfig,
    AF2StructureConstraintConfig,
    StructureBasedConstraintConfig,
)
from proto_language.core import ConstraintOutput, Sequence
from proto_language.utils.alphafold2_binder import (
    evaluate_af2_binder_loss_constraint,
)
from proto_language.utils.alphafold2_design import evaluate_af2_design_loss_constraint


def _evaluate_af2_loss(
    input_sequences: list[tuple[Sequence, ...]], config: StructureBasedConstraintConfig, key: str, loss_key: str
) -> list[ConstraintOutput]:
    """Score one AF2 loss with the configured backend: binder, hallucination or fixbb."""
    if config.structure_tool in AF2_DESIGN_TOOLS:
        return evaluate_af2_design_loss_constraint(input_sequences, config, loss_key)
    if config.structure_tool != "alphafold2_binder":
        raise ValueError(f"{key} requires an AF2 design structure_tool, not {config.structure_tool!r}.")
    return evaluate_af2_binder_loss_constraint(input_sequences, config, loss_key)


@constraint(
    key="structure-contact",
    label="Structure Contact Loss",
    config=AF2StructureConstraintConfig,
    description="Evaluate AF2 intra-chain contact loss.",
    uses_gpu=True,
    tools_called=[
        "alphafold2-binder-gradient",
        "alphafold2-binder-redesign-gradient",
        "alphafold2-hallucination-gradient",
        "alphafold2-fixbb-gradient",
    ],
    category="protein_structure",
    supported_sequence_types=["protein"],
    input_labels=None,
)
def structure_contact_constraint(
    input_sequences: list[tuple[Sequence, ...]], config: StructureBasedConstraintConfig
) -> list[ConstraintOutput]:
    """Evaluate the AF2 intra-chain contact loss with the configured AF2 backend.

    Args:
        input_sequences (list[tuple[Sequence, ...]]): Per-proposal input tuples.
        config (StructureBasedConstraintConfig): AF2 structure config naming the backend.

    Returns:
        list[ConstraintOutput]: Raw AF2 ``con`` loss outputs.
    """
    return _evaluate_af2_loss(input_sequences, config, "structure-contact", "con")


@constraint(
    key="structure-interface-contact",
    label="Structure Interface Contact",
    config=AF2BinderStructureConstraintConfig,
    description="Evaluate AF2 interface contact loss.",
    uses_gpu=True,
    tools_called=["alphafold2-binder-gradient", "alphafold2-binder-redesign-gradient"],
    category="protein_structure",
    supported_sequence_types=["protein"],
    input_labels=None,
)
def structure_interface_contact_constraint(
    input_sequences: list[tuple[Sequence, ...]], config: StructureBasedConstraintConfig
) -> list[ConstraintOutput]:
    """Evaluate AF2 binder interface contact loss.

    Args:
        input_sequences (list[tuple[Sequence, ...]]): Per-proposal input tuples.
        config (StructureBasedConstraintConfig): AF2 binder structure config.

    Returns:
        list[ConstraintOutput]: Raw AF2 ``i_con`` loss outputs.
    """
    if config.structure_tool != "alphafold2_binder":
        raise ValueError("structure-interface-contact requires structure_tool='alphafold2_binder'.")
    return evaluate_af2_binder_loss_constraint(input_sequences, config, "i_con")


@constraint(
    key="structure-radius-gyration",
    label="Structure Radius Gyration",
    config=AF2DeNovoStructureConstraintConfig,
    description="Evaluate AF2 radius-of-gyration loss.",
    uses_gpu=True,
    tools_called=[
        "alphafold2-binder-gradient",
        "alphafold2-binder-redesign-gradient",
        "alphafold2-hallucination-gradient",
    ],
    category="protein_structure",
    supported_sequence_types=["protein"],
    input_labels=None,
)
def structure_radius_gyration_constraint(
    input_sequences: list[tuple[Sequence, ...]], config: StructureBasedConstraintConfig
) -> list[ConstraintOutput]:
    """Evaluate the AF2 radius-of-gyration loss with the configured AF2 backend.

    Args:
        input_sequences (list[tuple[Sequence, ...]]): Per-proposal input tuples.
        config (StructureBasedConstraintConfig): AF2 structure config naming the backend.

    Returns:
        list[ConstraintOutput]: Raw AF2 ``rg`` loss outputs.
    """
    return _evaluate_af2_loss(input_sequences, config, "structure-radius-gyration", "rg")


@constraint(
    key="structure-helix",
    label="Structure Helix Loss",
    config=AF2StructureConstraintConfig,
    description="Evaluate AF2 helical-content loss.",
    uses_gpu=True,
    tools_called=[
        "alphafold2-binder-gradient",
        "alphafold2-binder-redesign-gradient",
        "alphafold2-hallucination-gradient",
        "alphafold2-fixbb-gradient",
    ],
    category="protein_structure",
    supported_sequence_types=["protein"],
    input_labels=None,
)
def structure_helix_constraint(
    input_sequences: list[tuple[Sequence, ...]], config: StructureBasedConstraintConfig
) -> list[ConstraintOutput]:
    """Evaluate the AF2 helical-content loss with the configured AF2 backend.

    Args:
        input_sequences (list[tuple[Sequence, ...]]): Per-proposal input tuples.
        config (StructureBasedConstraintConfig): AF2 structure config naming the backend.

    Returns:
        list[ConstraintOutput]: Raw AF2 ``helix`` loss outputs.
    """
    return _evaluate_af2_loss(input_sequences, config, "structure-helix", "helix")


@constraint(
    key="structure-beta-strand",
    label="Structure Beta Strand",
    config=AF2DeNovoStructureConstraintConfig,
    description="Evaluate AF2 beta-strand-content loss.",
    uses_gpu=True,
    tools_called=[
        "alphafold2-binder-gradient",
        "alphafold2-binder-redesign-gradient",
        "alphafold2-hallucination-gradient",
    ],
    category="protein_structure",
    supported_sequence_types=["protein"],
    input_labels=None,
)
def structure_beta_strand_constraint(
    input_sequences: list[tuple[Sequence, ...]], config: StructureBasedConstraintConfig
) -> list[ConstraintOutput]:
    """Evaluate the AF2 beta-strand-content loss with the configured AF2 backend.

    Args:
        input_sequences (list[tuple[Sequence, ...]]): Per-proposal input tuples.
        config (StructureBasedConstraintConfig): AF2 structure config naming the backend.

    Returns:
        list[ConstraintOutput]: Raw AF2 ``beta_strand`` loss outputs.
    """
    return _evaluate_af2_loss(input_sequences, config, "structure-beta-strand", "beta_strand")


@constraint(
    key="structure-distogram-cce",
    label="Structure Distogram CCE",
    config=AF2ReferenceStructureConstraintConfig,
    description="Evaluate AF2 distogram CCE against the binder template (binder_chain) or fixbb reference.",
    uses_gpu=True,
    tools_called=["alphafold2-binder-redesign-gradient", "alphafold2-fixbb-gradient"],
    category="protein_structure",
    supported_sequence_types=["protein"],
    input_labels=None,
)
def structure_distogram_cce_constraint(
    input_sequences: list[tuple[Sequence, ...]], config: StructureBasedConstraintConfig
) -> list[ConstraintOutput]:
    """Evaluate the AF2 distogram cross-entropy loss with the configured AF2 backend.

    Args:
        input_sequences (list[tuple[Sequence, ...]]): Per-proposal input tuples.
        config (StructureBasedConstraintConfig): AF2 structure config naming the backend.

    Returns:
        list[ConstraintOutput]: Raw AF2 ``dgram_cce`` loss outputs.
    """
    return _evaluate_af2_loss(input_sequences, config, "structure-distogram-cce", "dgram_cce")


@constraint(
    key="structure-termini-distance",
    label="Structure Termini Distance",
    config=AF2DeNovoStructureConstraintConfig,
    description="Evaluate AF2 N-to-C termini distance loss.",
    uses_gpu=True,
    tools_called=[
        "alphafold2-binder-gradient",
        "alphafold2-binder-redesign-gradient",
        "alphafold2-hallucination-gradient",
    ],
    category="protein_structure",
    supported_sequence_types=["protein"],
    input_labels=None,
)
def structure_termini_distance_constraint(
    input_sequences: list[tuple[Sequence, ...]], config: StructureBasedConstraintConfig
) -> list[ConstraintOutput]:
    """Evaluate the AF2 N-to-C termini distance loss with the configured AF2 backend.

    Args:
        input_sequences (list[tuple[Sequence, ...]]): Per-proposal input tuples.
        config (StructureBasedConstraintConfig): AF2 structure config naming the backend.

    Returns:
        list[ConstraintOutput]: Raw AF2 ``NC`` loss outputs.
    """
    return _evaluate_af2_loss(input_sequences, config, "structure-termini-distance", "NC")


_AF2_BINDER_RAW_SCORE_FUNCTIONS = (
    structure_contact_constraint,
    structure_interface_contact_constraint,
    structure_radius_gyration_constraint,
    structure_helix_constraint,
    structure_beta_strand_constraint,
    structure_distogram_cce_constraint,
    structure_termini_distance_constraint,
)

for _af2_fn in _AF2_BINDER_RAW_SCORE_FUNCTIONS:
    _af2_fn._constraint_allow_raw_scores = True  # type: ignore[attr-defined]
