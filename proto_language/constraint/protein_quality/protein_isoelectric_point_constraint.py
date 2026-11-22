"""Protein isoelectric point constraint.

Scores how far a protein's predicted isoelectric point (pI) sits outside an acceptable range.
pI is a cheap developability filter: binder campaigns often keep minibinders acidic (for
example pI below 6) so they stay soluble and do not stick to negatively charged surfaces.
The pI comes from Biopython's ``ProteinAnalysis``.

Examples:
    >>> from proto_language.core import Sequence
    >>> config = ProteinIsoelectricPointConfig(max_pi=6.0)
    >>> protein_isoelectric_point_constraint([(Sequence("DEDEKAAG", "protein"),)], config)[0].score  # 0.0
"""

from Bio.SeqUtils.ProtParam import ProteinAnalysis
from pydantic import model_validator

from proto_language.constraint.constraint_registry import constraint
from proto_language.core import ConstraintOutput, Sequence
from proto_language.utils import calculate_range_deviation
from proto_language.utils.base import BaseConfig, ConfigField

#: pI is bounded by the pKa range Biopython models; the defaults leave a side unconstrained.
_PI_FLOOR = 0.0
_PI_CEILING = 14.0


class ProteinIsoelectricPointConfig(BaseConfig):
    """Configuration for the protein isoelectric point constraint.

    Attributes:
        min_pi (float): Lowest acceptable pI. Defaults to 0, i.e. no lower bound.
        max_pi (float): Highest acceptable pI. Defaults to 14, i.e. no upper bound; set 6.0 to
            keep minibinders acidic.
    """

    min_pi: float = ConfigField(
        default=_PI_FLOOR,
        ge=_PI_FLOOR,
        le=_PI_CEILING,
        title="Min pI",
        description="Lowest acceptable isoelectric point (0 = no lower bound).",
    )
    max_pi: float = ConfigField(
        default=_PI_CEILING,
        ge=_PI_FLOOR,
        le=_PI_CEILING,
        title="Max pI",
        description="Highest acceptable isoelectric point (14 = no upper bound), e.g. 6.0 for acidic minibinders.",
        examples=[6.0],
    )

    @model_validator(mode="after")
    def validate_pi_range(self) -> "ProteinIsoelectricPointConfig":
        """Ensure min_pi <= max_pi."""
        if self.min_pi > self.max_pi:
            raise ValueError(f"min_pi ({self.min_pi}) must be <= max_pi ({self.max_pi})")
        return self


def isoelectric_point(sequence: str) -> float:
    """Predicted isoelectric point of a protein sequence (Biopython ``ProteinAnalysis``).

    Args:
        sequence (str): Protein sequence in one-letter amino acids.

    Returns:
        float: The predicted pI.
    """
    # Biopython ships without type annotations.
    return float(ProteinAnalysis(sequence.upper()).isoelectric_point())  # type: ignore[no-untyped-call]


@constraint(
    key="protein-isoelectric-point",
    label="Protein Isoelectric Point",
    config=ProteinIsoelectricPointConfig,
    description="Penalize proteins whose predicted isoelectric point falls outside an acceptable range",
    tools_called=[],
    category="protein_quality",
    supported_sequence_types=["protein"],
)
def protein_isoelectric_point_constraint(
    input_sequences: list[tuple[Sequence, ...]], config: ProteinIsoelectricPointConfig
) -> list[ConstraintOutput]:
    """Score each protein's predicted isoelectric point against ``[min_pi, max_pi]``.

    Args:
        input_sequences (list[tuple[Sequence, ...]]): One single-protein tuple per proposal.
        config (ProteinIsoelectricPointConfig): The acceptable pI range.

    Returns:
        list[ConstraintOutput]: One per proposal. ``score`` is 0.0 inside the range and grows
            linearly with the relative distance outside it; ``metadata`` carries
            ``isoelectric_point``.

    Examples:
        >>> from proto_language.core import Sequence
        >>> config = ProteinIsoelectricPointConfig(max_pi=6.0)
        >>> out = protein_isoelectric_point_constraint([(Sequence("KKKRRRAG", "protein"),)], config)
        >>> out[0].score > 0  # True: a basic peptide
    """
    results = []
    for (seq,) in input_sequences:
        value = isoelectric_point(seq.sequence)
        results.append(
            ConstraintOutput(
                score=calculate_range_deviation(value, config.min_pi, config.max_pi, epsilon=1e-9),
                metadata={"isoelectric_point": value},
            )
        )
    return results
