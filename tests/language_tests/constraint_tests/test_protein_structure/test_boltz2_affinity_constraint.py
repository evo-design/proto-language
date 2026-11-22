"""Tests for the Boltz-2 affinity constraint."""

from unittest.mock import patch

import pytest
from proto_tools import BFactorType, StructurePredictionOutput

from proto_language.constraint import ConstraintRegistry
from proto_language.core import Segment
from tests.helpers.mock_structure import MockStructure

_PATCH = "proto_language.constraint.protein_structure.boltz2_affinity_constraint.run_boltz2_affinity"


def _mock_output(affinity: float, probability: float) -> StructurePredictionOutput:
    structure = MockStructure(
        structure_format="cif",
        b_factor_type=BFactorType.PLDDT,
        source="boltz2-affinity",
        metrics={"affinity_pred_value": affinity, "affinity_probability_binary": probability},
    )
    return StructurePredictionOutput(
        tool_id="boltz2-affinity", execution_time=0.0, success=True, structures=[structure], warnings=[], metadata={}
    )


def _segments() -> list[Segment]:
    return [
        Segment(sequence="MKTAYIAKQRQISFVK", sequence_type="protein"),
        Segment(sequence="N[C@@H](Cc1ccc(O)cc1)C(=O)O", sequence_type="ligand"),
    ]


@pytest.mark.parametrize(
    ("config_dict", "expected"),
    [
        ({}, 0.2),  # 1 - probability
        ({"metric": "affinity", "target_affinity": -1.0, "affinity_tolerance": 2.0}, 0.75),  # (0.5 + 1) / 2
        ({"metric": "affinity", "target_affinity": 1.0}, 0.0),  # below target clips to 0
    ],
)
def test_boltz2_affinity_score_transform(config_dict, expected):
    """Score follows the documented probability / affinity transforms."""
    segments = _segments()
    constraint = ConstraintRegistry.create(key="boltz2-affinity", segments=segments, config_dict=config_dict)
    with patch(_PATCH, return_value=_mock_output(affinity=0.5, probability=0.8)) as mock_run:
        constraint.evaluate()

    complexes = mock_run.call_args.kwargs["inputs"].complexes
    assert complexes[0].entity_types == ["protein", "ligand"]
    proposal = segments[0].proposal_sequences[0]
    entry = proposal._constraints_metadata["boltz2_affinity_constraint"]
    assert entry["score"] == pytest.approx(expected)
    assert entry["data"]["affinity_pred_value"] == pytest.approx(0.5)
    assert proposal.structure is not None


def test_boltz2_affinity_rejects_unsupported_sequence_type():
    """A DNA input is rejected when the constraint is created."""
    segments = [Segment(sequence="ACGTACGT", sequence_type="dna"), _segments()[1]]
    with pytest.raises(TypeError, match="does not support sequence type 'dna'"):
        ConstraintRegistry.create(key="boltz2-affinity", segments=segments, config_dict={})


def test_boltz2_affinity_rejects_complex_without_ligand():
    """A protein-only complex fails input validation before the tool runs."""
    constraint = ConstraintRegistry.create(key="boltz2-affinity", segments=_segments()[:1], config_dict={})
    with patch(_PATCH) as mock_run, pytest.raises(ValueError, match="exactly one"):
        constraint.evaluate()
    mock_run.assert_not_called()
