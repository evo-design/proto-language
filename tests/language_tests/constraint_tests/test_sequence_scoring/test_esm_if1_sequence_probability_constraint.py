"""Tests for the ESM-IF1 sequence probability constraint."""

from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from proto_tools import InverseFoldingStructureInput, Structure
from proto_tools.tools.inverse_folding.shared_data_models import (
    InverseFoldingScoringMetrics,
    InverseFoldingScoringOutput,
)
from pydantic import ValidationError

from proto_language.constraint.sequence_scoring.esm_if1_sequence_probability_constraint import (
    ESMIF1SequenceProbabilityConfig,
    esm_if1_sequence_probability_constraint,
)
from proto_language.core import Sequence

GPU_PDB_FILE = Path(__file__).parents[3] / "dummy_data" / "test_structure_similarity.pdb"
MODULE = "proto_language.constraint.sequence_scoring.esm_if1_sequence_probability_constraint"


def _two_chain_pdb(sample_pdb_content: str) -> str:
    chain_b = "\n".join(
        f"{line[:21]}B{line[22:]}" if line.startswith("ATOM") else line
        for line in sample_pdb_content.splitlines()
        if line != "END"
    )
    return sample_pdb_content.replace("END\n", "") + chain_b + "\nEND\n"


def _fake_scorer(calls: list[Any], avg_log_likelihood: float = -0.5) -> Any:
    def fake_run_esm_if1_score(*, inputs: Any, config: Any) -> Any:
        calls.append((inputs, config))
        metrics = InverseFoldingScoringMetrics(
            log_likelihood=avg_log_likelihood * 5,
            avg_log_likelihood=avg_log_likelihood,
            perplexity=float(np.exp(-avg_log_likelihood)),
        )
        return InverseFoldingScoringOutput(scores=[metrics for _ in inputs.sequence_structure_pairs])

    return fake_run_esm_if1_score


@pytest.mark.parametrize(
    ("score_mode", "expected"),
    [
        ("probability_loss", 1.0 - np.exp(-0.5)),
        ("nll", 0.5),
        ("perplexity", np.exp(0.5)),
    ],
)
def test_score_modes_from_avg_log_likelihood(
    monkeypatch: pytest.MonkeyPatch, sample_pdb_content: str, score_mode: str, expected: float
) -> None:
    """Every mode is lower-is-better and derived from the tool's mean log-likelihood."""
    calls: list[Any] = []
    monkeypatch.setattr(import_module(MODULE), "run_esm_if1_score", _fake_scorer(calls))
    config = ESMIF1SequenceProbabilityConfig(
        structure_inputs=sample_pdb_content, score_mode=score_mode, weights_variant="esmif", device="cpu"
    )

    outputs = esm_if1_sequence_probability_constraint(
        [(Sequence("AGSVL", sequence_type="protein"),), (Sequence("WWWWW", sequence_type="protein"),)],
        config=config,
    )

    (inputs, tool_config), *_ = calls
    assert len(calls) == 1
    assert [pair.sequence for pair in inputs.sequence_structure_pairs] == ["AGSVL", "WWWWW"]
    assert inputs.sequence_structure_pairs[0].target_chain.chain == "A"
    assert tool_config.weights_variant == "esmif"
    assert [o.score for o in outputs] == pytest.approx([expected, expected])
    assert outputs[0].metadata["esm_if1_avg_log_likelihood"] == -0.5
    assert outputs[0].metadata["esm_if1_probability"] == pytest.approx(np.exp(-0.5))
    assert outputs[0].metadata["scored_length"] == 5


def test_drops_residues_esm_if1_cannot_read(monkeypatch: pytest.MonkeyPatch, sample_pdb_content: str) -> None:
    """A residue biotite cannot name (SEP) is removed before scoring, as esm-if1-score requires."""
    calls: list[Any] = []
    monkeypatch.setattr(import_module(MODULE), "run_esm_if1_score", _fake_scorer(calls))
    phospho = sample_pdb_content.replace("SER A   3", "SEP A   3")

    outputs = esm_if1_sequence_probability_constraint(
        [(Sequence("AGWVL", sequence_type="protein"),)],
        config=ESMIF1SequenceProbabilityConfig(structure_inputs=phospho, device="cpu"),
    )

    assert calls[0][0].sequence_structure_pairs[0].sequence == "AGVL"
    assert outputs[0].metadata["scored_length"] == 4


def test_multi_chain_structure_needs_output_chain(monkeypatch: pytest.MonkeyPatch, sample_pdb_content: str) -> None:
    calls: list[Any] = []
    monkeypatch.setattr(import_module(MODULE), "run_esm_if1_score", _fake_scorer(calls))
    two_chain = _two_chain_pdb(sample_pdb_content)
    proposal = [(Sequence("WWWWW", sequence_type="protein"),)]

    with pytest.raises(ValueError, match="output_chain_id is required"):
        esm_if1_sequence_probability_constraint(
            proposal, config=ESMIF1SequenceProbabilityConfig(structure_inputs=two_chain, device="cpu")
        )

    outputs = esm_if1_sequence_probability_constraint(
        proposal,
        config=ESMIF1SequenceProbabilityConfig(
            structure_inputs=InverseFoldingStructureInput(structure=two_chain, chains_to_redesign=["B"]), device="cpu"
        ),
    )
    assert calls[0][0].sequence_structure_pairs[0].target_chain.chain == "B"
    assert outputs[0].metadata["output_chain_id"] == "B"


def test_proposal_structure_source(monkeypatch: pytest.MonkeyPatch, sample_pdb_content: str) -> None:
    calls: list[Any] = []
    monkeypatch.setattr(import_module(MODULE), "run_esm_if1_score", _fake_scorer(calls))
    config = ESMIF1SequenceProbabilityConfig(structure_source="proposal_structure", device="cpu")
    proposal = Sequence("WWWWW", sequence_type="protein")

    with pytest.raises(ValueError, match="requires attached structures"):
        esm_if1_sequence_probability_constraint([(proposal,)], config=config)

    proposal.structure = Structure(structure=sample_pdb_content)
    esm_if1_sequence_probability_constraint([(proposal,)], config=config)
    assert calls[0][0].sequence_structure_pairs[0].structure is proposal.structure


def test_rejects_length_mismatch(sample_pdb_content: str) -> None:
    with pytest.raises(ValueError, match="does not match structure chain 'A' length 5"):
        esm_if1_sequence_probability_constraint(
            [(Sequence("AGS", sequence_type="protein"),)],
            config=ESMIF1SequenceProbabilityConfig(structure_inputs=sample_pdb_content, device="cpu"),
        )


def test_config_validation(sample_pdb_content: str) -> None:
    with pytest.raises(ValidationError, match="fixed_positions"):
        ESMIF1SequenceProbabilityConfig(
            structure_inputs={"structure": sample_pdb_content, "fixed_positions": {"A": [1]}}
        )
    with pytest.raises(ValidationError):
        ESMIF1SequenceProbabilityConfig(score_mode="ppl")
    with pytest.raises(ValueError, match="requires structure_inputs"):
        esm_if1_sequence_probability_constraint(
            [(Sequence("AGSVL", sequence_type="protein"),)], config=ESMIF1SequenceProbabilityConfig(device="cpu")
        )


@pytest.mark.uses_gpu
def test_native_scores_better_than_shuffled() -> None:
    """Real ESM-IF1: the native sequence of the fixture is more likely than a shuffle of it."""
    structure = Structure.from_file(str(GPU_PDB_FILE))
    native = structure.get_chain_sequence("A")
    shuffled = "".join(np.random.default_rng(0).permutation(list(native)))
    outputs = esm_if1_sequence_probability_constraint(
        [(Sequence(native, sequence_type="protein"),), (Sequence(shuffled, sequence_type="protein"),)],
        config=ESMIF1SequenceProbabilityConfig(structure_inputs=structure, score_mode="nll"),
    )

    assert outputs[0].score < outputs[1].score
