"""Tests for the Primer3 thermodynamics constraint."""

from unittest.mock import patch

import pytest
from proto_tools import Primer3OligoResult, Primer3ThermodynamicsOutput

from proto_language.constraint.sequence_composition.primer3_thermodynamics_constraint import (
    Primer3ThermodynamicsConstraintConfig,
    primer3_thermodynamics_constraint,
)
from proto_language.core import Sequence

_PATCH = "proto_language.constraint.sequence_composition.primer3_thermodynamics_constraint.run_primer3_thermodynamics"


def _result(tm: float, hairpin_dg: float, homodimer_dg: float) -> Primer3OligoResult:
    return Primer3OligoResult(
        oligo_id="oligo_0",
        length=20,
        tm=tm,
        hairpin_dg=hairpin_dg,
        homodimer_dg=homodimer_dg,
        gc_content=0.5,
        gc_clamp=True,
        hairpin_structure_found=hairpin_dg < 0,
        homodimer_structure_found=homodimer_dg < 0,
    )


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        (_result(tm=60.0, hairpin_dg=0.0, homodimer_dg=-3.0), 0.0),  # all within thresholds
        (_result(tm=50.0, hairpin_dg=-4.5, homodimer_dg=-16.0), (0.5 + 0.5 + 1.0) / 3),  # Tm 5 °C low, clipped dimer
    ],
)
def test_primer3_thermodynamics_scoring(result, expected):
    """Score averages the linear Tm, hairpin and homodimer penalties."""
    output = Primer3ThermodynamicsOutput(results=[result])
    with patch(_PATCH, return_value=output) as mock_run:
        (out,) = primer3_thermodynamics_constraint(
            [(Sequence("ACCCACTCCTCCACCTTTGA", "dna"),)], Primer3ThermodynamicsConstraintConfig()
        )
    assert mock_run.call_args.args[0].oligos[0].sequence == "ACCCACTCCTCCACCTTTGA"
    assert out.score == pytest.approx(expected)
    assert out.metadata["tm"] == result.tm
