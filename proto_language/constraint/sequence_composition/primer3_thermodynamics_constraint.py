"""Primer3 oligo thermodynamics constraint (Tm, hairpin and homodimer stability).

Scores DNA oligos with the proto-tools ``primer3-thermodynamics`` tool. Three penalties in ``[0, 1]``
are averaged: Tm outside ``[tm_min, tm_max]`` (linear, capped at 1.0 at ``tm_tolerance`` °C outside), and
hairpin / homodimer ΔG below ``hairpin_dg_min`` / ``homodimer_dg_min`` (linear, 1.0 at
``dg_tolerance`` kcal/mol more stable than the threshold).

Each proposal is scored as a single oligo: forward/reverse heterodimers are not checked. Oligos must
be plain ACGT; any other base (e.g. ``N``) makes the tool raise for the whole batch. Oligos must also
be at most ``PRIMER3_MAX_OLIGO_LENGTH`` (60) nt, Primer3's limit for hairpin and homodimer ΔG; a longer
proposal raises before the tool is called.

Examples:
    Keep a 20-nt primer at Tm 58-62 °C without stable hairpins or self-dimers:
    >>> from proto_language.constraint import ConstraintRegistry
    >>> from proto_language.core import Segment
    >>> primer = Segment(sequence="ACCCACTCCTCCACCTTTGA", sequence_type="dna")
    >>> c = ConstraintRegistry.create(
    ...     "primer3-thermodynamics", segments=[primer], config_dict={"tm_min": 58.0, "tm_max": 62.0}
    ... )
    >>> c.config.hairpin_dg_min  # -2.0
"""

from proto_tools import (
    Primer3Oligo,
    Primer3ThermodynamicsConfig,
    Primer3ThermodynamicsInput,
    run_primer3_thermodynamics,
)
from pydantic import model_validator

from proto_language.constraint.constraint_registry import constraint
from proto_language.core import ConstraintOutput, Sequence
from proto_language.utils.base import BaseConfig, ConfigField

#: Longest oligo Primer3 computes hairpin and homodimer ΔG for (its thermodynamic alignment limit).
PRIMER3_MAX_OLIGO_LENGTH = 60


class Primer3ThermodynamicsConstraintConfig(BaseConfig):
    """Configuration for the Primer3 thermodynamics constraint.

    Attributes:
        tm_min (float): Minimum acceptable melting temperature (°C).
        tm_max (float): Maximum acceptable melting temperature (°C).
        tm_tolerance (float): °C outside ``[tm_min, tm_max]`` at which the Tm penalty reaches 1.0.
        hairpin_dg_min (float): Hairpin ΔG (kcal/mol) below which the oligo is penalized. The
            default -2.0 is a heuristic with no cited source; tune it for the assay.
        homodimer_dg_min (float): Homodimer ΔG (kcal/mol) below which the oligo is penalized.
            The default -6.0 is a heuristic with no cited source; tune it for the assay.
        dg_tolerance (float): kcal/mol below a ΔG threshold at which that penalty reaches 1.0.
        primer3_config (Primer3ThermodynamicsConfig): Ionic and oligo conditions for Primer3.
    """

    tm_min: float = ConfigField(default=55.0, title="Min Tm (°C)", description="Minimum acceptable Tm (°C).")
    tm_max: float = ConfigField(default=65.0, title="Max Tm (°C)", description="Maximum acceptable Tm (°C).")
    tm_tolerance: float = ConfigField(
        default=10.0,
        gt=0.0,
        title="Tm Tolerance (°C)",
        description="°C outside [tm_min, tm_max] at which the Tm penalty reaches 1.0.",
    )
    hairpin_dg_min: float = ConfigField(
        default=-2.0,
        title="Min Hairpin ΔG (kcal/mol)",
        description="Hairpin ΔG (kcal/mol) below which the oligo is penalized; heuristic default.",
    )
    homodimer_dg_min: float = ConfigField(
        default=-6.0,
        title="Min Homodimer ΔG (kcal/mol)",
        description="Homodimer ΔG (kcal/mol) below which the oligo is penalized; heuristic default.",
    )
    dg_tolerance: float = ConfigField(
        default=5.0,
        gt=0.0,
        title="ΔG Tolerance (kcal/mol)",
        description="kcal/mol below a ΔG threshold at which that penalty reaches 1.0.",
    )
    primer3_config: Primer3ThermodynamicsConfig = ConfigField(
        default_factory=Primer3ThermodynamicsConfig,
        title="Primer3 Config",
        description="Ionic and oligo conditions for Primer3.",
    )

    @model_validator(mode="after")
    def _validate_tm_range(self) -> "Primer3ThermodynamicsConstraintConfig":
        if self.tm_min > self.tm_max:
            raise ValueError(f"tm_min ({self.tm_min}) must be <= tm_max ({self.tm_max}).")
        return self


def _linear_penalty(excess: float, tolerance: float) -> float:
    """Map a threshold violation to ``[0, 1]``, reaching 1.0 at ``tolerance``."""
    return min(1.0, max(0.0, excess) / tolerance)


@constraint(
    key="primer3-thermodynamics",
    label="Primer3 Thermodynamics",
    config=Primer3ThermodynamicsConstraintConfig,
    description="Penalize DNA oligo Tm outside a range and stable hairpins/homodimers via Primer3.",
    tools_called=["primer3-thermodynamics"],
    category="sequence_composition",
    supported_sequence_types=["dna"],
)
def primer3_thermodynamics_constraint(
    input_sequences: list[tuple[Sequence, ...]], config: Primer3ThermodynamicsConstraintConfig
) -> list[ConstraintOutput]:
    """Score DNA oligos on Tm range and hairpin/homodimer stability.

    Args:
        input_sequences (list[tuple[Sequence, ...]]): Per-proposal tuples holding one DNA oligo.
        config (Primer3ThermodynamicsConstraintConfig): Tm range, ΔG thresholds, tolerances and
            Primer3 conditions.

    Returns:
        list[ConstraintOutput]: Mean of the Tm, hairpin and homodimer penalties in ``[0, 1]``
            (0 = all within thresholds). ``metadata`` carries ``tm``, ``hairpin_dg``,
            ``homodimer_dg`` and the per-term penalties.

    Raises:
        ValueError: If an oligo is longer than ``PRIMER3_MAX_OLIGO_LENGTH`` nt, contains a base
            other than A, C, G or T (raised by the Primer3 tool), or the tool returns a result
            count that does not match the inputs.
    """
    if not input_sequences:
        return []
    oligos = [seq.sequence for (seq,) in input_sequences]
    too_long = [(idx, len(oligo)) for idx, oligo in enumerate(oligos) if len(oligo) > PRIMER3_MAX_OLIGO_LENGTH]
    if too_long:
        raise ValueError(
            f"primer3-thermodynamics scores oligos of at most {PRIMER3_MAX_OLIGO_LENGTH} nt (Primer3's hairpin/"
            f"homodimer limit); got (proposal, length) {too_long[:5]}."
        )

    output = run_primer3_thermodynamics(
        Primer3ThermodynamicsInput(oligos=[Primer3Oligo(sequence=oligo) for oligo in oligos]), config.primer3_config
    )
    if len(output.results) != len(oligos):
        raise ValueError(f"Primer3 returned {len(output.results)} results for {len(oligos)} oligos.")

    results: list[ConstraintOutput] = []
    for res in output.results:
        tm_dev = max(config.tm_min - res.tm, res.tm - config.tm_max, 0.0)
        penalties = {
            "tm_penalty": _linear_penalty(tm_dev, config.tm_tolerance),
            "hairpin_penalty": _linear_penalty(config.hairpin_dg_min - res.hairpin_dg, config.dg_tolerance),
            "homodimer_penalty": _linear_penalty(config.homodimer_dg_min - res.homodimer_dg, config.dg_tolerance),
        }
        results.append(
            ConstraintOutput(
                score=sum(penalties.values()) / len(penalties),
                metadata={"tm": res.tm, "hairpin_dg": res.hairpin_dg, "homodimer_dg": res.homodimer_dg, **penalties},
            )
        )
    return results
