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


def test_primer3_thermodynamics_scoring():
    """One batched tool call; score averages the capped linear Tm, hairpin and homodimer penalties."""
    results = [
        _result(tm=60.0, hairpin_dg=0.0, homodimer_dg=-3.0),  # all within thresholds
        _result(tm=50.0, hairpin_dg=-4.5, homodimer_dg=-16.0),  # Tm 5 °C low, clipped dimer
        _result(tm=70.0, hairpin_dg=-1.0, homodimer_dg=-6.0),  # Tm 5 °C high
    ]
    oligos = ["ACCCACTCCTCCACCTTTGA", "GGGGCCCCGGGGCCCCGGGG", "ATATATATATATATATATAT"]
    with patch(_PATCH, return_value=Primer3ThermodynamicsOutput(results=results)) as mock_run:
        outs = primer3_thermodynamics_constraint(
            [(Sequence(o, "dna"),) for o in oligos], Primer3ThermodynamicsConstraintConfig()
        )
    mock_run.assert_called_once()
    assert [o.sequence for o in mock_run.call_args.args[0].oligos] == oligos
    assert [out.score for out in outs] == pytest.approx([0.0, (0.5 + 0.5 + 1.0) / 3, 0.5 / 3])
    assert [out.metadata["tm"] for out in outs] == [60.0, 50.0, 70.0]
