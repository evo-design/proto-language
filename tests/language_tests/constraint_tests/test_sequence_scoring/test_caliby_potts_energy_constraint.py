"""Tests for the Caliby Potts-energy constraint."""

from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from proto_tools import CalibyScoreOutput, CalibyScoringMetrics, Structure
from pydantic import ValidationError

from proto_language.constraint.sequence_scoring.caliby_potts_energy_constraint import (
    CalibyPottsEnergyConfig,
    caliby_potts_energy_constraint,
)
from proto_language.core import Sequence

GPU_PDB_FILE = Path(__file__).parents[3] / "dummy_data" / "test_structure_similarity.pdb"
MODULE = "proto_language.constraint.sequence_scoring.caliby_potts_energy_constraint"


def _two_chain_pdb(sample_pdb_content: str) -> str:
    chain_b = "\n".join(
        f"{line[:21]}B{line[22:]}" if line.startswith("ATOM") else line
        for line in sample_pdb_content.splitlines()
        if line != "END"
    )
    return sample_pdb_content.replace("END\n", "") + chain_b + "\nEND\n"


def _fake_scorer(calls: list[Any], read_sequence: str | None = None) -> Any:
    """Echo the threaded structure's sequence back, as caliby-score reads it."""

    def fake_run_caliby_score(*, inputs: Any, config: Any) -> Any:
        calls.append((inputs, config))
        scores = []
        for inp in inputs.inputs:
            structure = inp.structure
            sequence = read_sequence or ":".join(
                structure.get_chain_sequence(cid) for cid in sorted(structure.get_chain_ids())
            )
            length = len(sequence.replace(":", ""))
            scores.append(CalibyScoringMetrics(potts_energy=-2.0 * length, avg_potts_energy=-2.0, sequence=sequence))
        return CalibyScoreOutput(scores=scores)

    return fake_run_caliby_score


@pytest.mark.parametrize(("score_mode", "expected"), [("avg_potts_energy", -2.0), ("potts_energy", -10.0)])
def test_threads_proposal_and_returns_raw_energy(
    monkeypatch: pytest.MonkeyPatch, sample_pdb_content: str, score_mode: str, expected: float
) -> None:
    """caliby-score reads the sequence from the structure, so the proposal is threaded onto it."""
    calls: list[Any] = []
    monkeypatch.setattr(import_module(MODULE), "run_caliby_score", _fake_scorer(calls))
    config = CalibyPottsEnergyConfig(
        structure_inputs={"structure": sample_pdb_content, "conformers": [sample_pdb_content]},
        score_mode=score_mode,
        model_checkpoint="soluble_caliby",
        conformer_batch_size=2,
        device="cpu",
    )

    outputs = caliby_potts_energy_constraint([(Sequence("WWWWW", sequence_type="protein"),)], config=config)

    (inputs, tool_config), *_ = calls
    assert inputs.inputs[0].structure.get_chain_sequence("A") == "WWWWW"
    assert len(inputs.inputs[0].conformers) == 1
    assert tool_config.model_checkpoint == "soluble_caliby"
    assert tool_config.batch_size == 2
    assert outputs[0].score == expected
    assert outputs[0].metadata["potts_energy"] == -10.0
    assert outputs[0].metadata["avg_potts_energy"] == -2.0
    assert outputs[0].metadata["num_conformers"] == 1


def test_multi_chain_threads_only_output_chain(monkeypatch: pytest.MonkeyPatch, sample_pdb_content: str) -> None:
    calls: list[Any] = []
    monkeypatch.setattr(import_module(MODULE), "run_caliby_score", _fake_scorer(calls))
    two_chain = _two_chain_pdb(sample_pdb_content)
    proposal = [(Sequence("WWWWW", sequence_type="protein"),)]

    with pytest.raises(ValueError, match="output_chain_id is required"):
        caliby_potts_energy_constraint(proposal, config=CalibyPottsEnergyConfig(structure_inputs=two_chain))

    caliby_potts_energy_constraint(
        proposal, config=CalibyPottsEnergyConfig(structure_inputs=two_chain, output_chain_id="B")
    )
    threaded = calls[0][0].inputs[0].structure
    assert threaded.get_chain_sequence("A") == "AGSVL"
    assert threaded.get_chain_sequence("B") == "WWWWW"


def test_raises_when_scored_sequence_differs(monkeypatch: pytest.MonkeyPatch, sample_pdb_content: str) -> None:
    """A residue lost or renamed on the way into Caliby must not pass as the proposal's energy."""
    monkeypatch.setattr(import_module(MODULE), "run_caliby_score", _fake_scorer([], read_sequence="WWGWW"))

    with pytest.raises(ValueError, match="does not contain the proposal"):
        caliby_potts_energy_constraint(
            [(Sequence("WWWWW", sequence_type="protein"),)],
            config=CalibyPottsEnergyConfig(structure_inputs=sample_pdb_content),
        )


def test_proposal_structure_source(monkeypatch: pytest.MonkeyPatch, sample_pdb_content: str) -> None:
    calls: list[Any] = []
    monkeypatch.setattr(import_module(MODULE), "run_caliby_score", _fake_scorer(calls))
    config = CalibyPottsEnergyConfig(structure_source="proposal_structure")
    proposal = Sequence("WWWWW", sequence_type="protein")

    with pytest.raises(ValueError, match="requires attached structures"):
        caliby_potts_energy_constraint([(proposal,)], config=config)

    proposal.structure = Structure(structure=sample_pdb_content)
    caliby_potts_energy_constraint([(proposal,)], config=config)
    assert calls[0][0].inputs[0].structure.get_chain_sequence("A") == "WWWWW"


def test_rejects_length_mismatch(sample_pdb_content: str) -> None:
    with pytest.raises(ValueError, match="Cannot thread sequence of length 3"):
        caliby_potts_energy_constraint(
            [(Sequence("AGS", sequence_type="protein"),)],
            config=CalibyPottsEnergyConfig(structure_inputs=sample_pdb_content),
        )


def test_config_validation(sample_pdb_content: str) -> None:
    with pytest.raises(ValidationError, match="requires structure_inputs"):
        CalibyPottsEnergyConfig()
    with pytest.raises(ValidationError, match="takes no structure_inputs"):
        CalibyPottsEnergyConfig(structure_source="proposal_structure", structure_inputs=sample_pdb_content)
    with pytest.raises(ValidationError, match="not a Caliby scoring checkpoint"):
        CalibyPottsEnergyConfig(structure_inputs=sample_pdb_content, model_checkpoint="caliby_packer_010")


@pytest.mark.uses_gpu
def test_native_scores_better_than_shuffled() -> None:
    """Real Caliby: the fixture's native sequence has a lower Potts energy than a shuffle of it."""
    structure = Structure.from_file(str(GPU_PDB_FILE))
    native = structure.get_chain_sequence("A")
    shuffled = "".join(np.random.default_rng(0).permutation(list(native)))
    outputs = caliby_potts_energy_constraint(
        [(Sequence(native, sequence_type="protein"),), (Sequence(shuffled, sequence_type="protein"),)],
        config=CalibyPottsEnergyConfig(structure_inputs=structure),
    )

    assert outputs[0].score < outputs[1].score
