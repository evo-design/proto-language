"""Tests for the Caliby Potts-model generator."""

import copy
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from proto_tools import CalibyStructureInput, InverseFoldingStructureInput, Structure
from pydantic import ValidationError

from proto_language.core import Segment
from proto_language.generator import CalibyGenerator, CalibyGeneratorConfig

GPU_PDB_FILE = Path(__file__).parents[2] / "dummy_data" / "test_structure_similarity.pdb"


def _two_chain_pdb(sample_pdb_content: str) -> str:
    chain_b = "\n".join(
        f"{line[:21]}B{line[22:]}" if line.startswith("ATOM") else line
        for line in sample_pdb_content.splitlines()
        if line != "END"
    )
    return sample_pdb_content.replace("END\n", "") + chain_b + "\nEND\n"


def _design(chains: dict[str, str], structure: Structure) -> Any:
    return SimpleNamespace(
        chains=[SimpleNamespace(id=cid, sequence=seq) for cid, seq in chains.items()],
        designed=[True] * len(chains),
        metrics={"potts_energy": -50.0, "avg_potts_energy": -10.0, "sequence_recovery": 0.4},
        structure=structure,
    )


class TestCalibyGeneratorUnit:
    """Mocked Caliby generator behavior (no GPU)."""

    def test_maps_config_and_writes_designs(self, monkeypatch: pytest.MonkeyPatch, sample_pdb_content: str) -> None:
        """Config fields reach CalibySampleConfig; proposals get the designed backbone and metadata."""
        designed = Structure(structure=sample_pdb_content)
        calls: list[Any] = []

        def fake_run_caliby_sample(*, inputs: Any, config: Any) -> Any:
            calls.append((inputs, config))
            designs = [_design({"A": seq}, designed) for seq in ["WWWWW", "YYYYY"]]
            return SimpleNamespace(design_sets=[SimpleNamespace(complexes=designs)])

        module = import_module("proto_language.generator.caliby_generator")
        monkeypatch.setattr(module, "run_caliby_sample", fake_run_caliby_sample)
        generator = CalibyGenerator(
            CalibyGeneratorConfig(
                structure_inputs=sample_pdb_content,
                model_checkpoint="soluble_caliby",
                temperature=0.2,
                potts_sweeps=50,
                excluded_amino_acids=["C"],
                conformer_batch_size=2,
            )
        )
        segment = Segment(sequence="AGSVL", sequence_type="protein")
        generator.assign(segment)
        segment.proposal_sequences = [copy.deepcopy(segment.original_sequence) for _ in range(2)]
        generator._set_program_seed(3)

        generator.sample()

        (inputs, config), *_ = calls
        assert len(calls) == 1
        assert isinstance(inputs.inputs[0], CalibyStructureInput)
        assert config.model_checkpoint == "soluble_caliby"
        assert config.num_sequences_per_structure == 2
        assert config.batch_size == 2
        assert config.temperature == 0.2
        assert config.potts_sweeps == 50
        assert config.excluded_amino_acids == ["C"]
        assert config.seed is not None
        assert [p.sequence for p in segment.proposal_sequences] == ["WWWWW", "YYYYY"]
        assert all(p.structure is designed for p in segment.proposal_sequences)
        assert segment.proposal_sequences[0]._generator_metadata["caliby"] == {
            "potts_energy": -50.0,
            "avg_potts_energy": -10.0,
            "sequence_recovery": 0.4,
            "full_sequence": "WWWWW",
        }

    def test_output_chain_id_selects_one_designed_chain(
        self, monkeypatch: pytest.MonkeyPatch, sample_pdb_content: str
    ) -> None:
        designed = Structure(structure=sample_pdb_content)

        def fake_run_caliby_sample(*, inputs: Any, config: Any) -> Any:
            assert config.num_sequences_per_structure == 1
            return SimpleNamespace(
                design_sets=[SimpleNamespace(complexes=[_design({"A": "AAAAA", "B": "CCCCC"}, designed)])]
            )

        module = import_module("proto_language.generator.caliby_generator")
        monkeypatch.setattr(module, "run_caliby_sample", fake_run_caliby_sample)
        two_chain = _two_chain_pdb(sample_pdb_content)

        generator = CalibyGenerator(CalibyGeneratorConfig(structure_inputs=two_chain, output_chain_id="B"))
        segment = Segment(sequence="AGSVL", sequence_type="protein")
        generator.assign(segment)
        generator.sample()
        assert segment.proposal_sequences[0].sequence == "CCCCC"
        assert segment.proposal_sequences[0]._generator_metadata["caliby"]["full_sequence"] == "AAAAA/CCCCC"

        missing = CalibyGenerator(CalibyGeneratorConfig(structure_inputs=two_chain, output_chain_id="Z"))
        missing.assign(Segment(sequence="AGSVL", sequence_type="protein"))
        with pytest.raises(ValueError, match="output_chain_id 'Z' not found"):
            missing.sample()

    def test_one_structure_per_proposal(self, monkeypatch: pytest.MonkeyPatch, sample_pdb_content: str) -> None:
        structures = [Structure(structure=sample_pdb_content), Structure(structure=sample_pdb_content)]

        def fake_run_caliby_sample(*, inputs: Any, config: Any) -> Any:
            assert config.num_sequences_per_structure == 1
            return SimpleNamespace(
                design_sets=[SimpleNamespace(complexes=[_design({"A": "WWWWW"}, s)]) for s in structures]
            )

        module = import_module("proto_language.generator.caliby_generator")
        monkeypatch.setattr(module, "run_caliby_sample", fake_run_caliby_sample)
        generator = CalibyGenerator(CalibyGeneratorConfig())
        segment = Segment(sequence="AGSVL", sequence_type="protein")
        generator.assign(segment)
        segment.proposal_sequences = [copy.deepcopy(segment.original_sequence) for _ in range(2)]

        generator.sample(structure_inputs=structures)

        assert [p.structure for p in segment.proposal_sequences] == structures

    def test_generic_structure_inputs_keep_chain_selections(self, sample_pdb_content: str) -> None:
        """Inputs from the cycling pipeline convert to CalibyStructureInput with their selections."""
        generic = InverseFoldingStructureInput(
            structure=sample_pdb_content, chains_to_redesign=["A"], fixed_positions={"A": [1]}
        )
        (converted,) = CalibyGeneratorConfig.normalize_structure_inputs([generic])

        assert isinstance(converted, CalibyStructureInput)
        assert converted.chain_ids_to_redesign == ["A"]
        assert converted.fixed_positions == generic.fixed_positions

    def test_rejects_packer_checkpoint(self) -> None:
        with pytest.raises(ValidationError, match="not a Caliby design checkpoint"):
            CalibyGeneratorConfig(model_checkpoint="caliby_packer_010")

    @pytest.mark.parametrize("sequence_type", ["dna", "rna"])
    def test_rejects_non_protein_segment(self, sample_pdb_content: str, sequence_type: str) -> None:
        generator = CalibyGenerator(CalibyGeneratorConfig(structure_inputs=sample_pdb_content))

        with pytest.raises(ValueError, match="does not support sequence type"):
            generator.assign(Segment(length=5, sequence_type=sequence_type))


@pytest.mark.uses_gpu
class TestCalibyGeneratorGPU:
    """Real Caliby sampling (requires GPU)."""

    def test_samples_full_length_sequences(self) -> None:
        structure = Structure.from_file(str(GPU_PDB_FILE))
        native = structure.get_chain_sequence("A")
        generator = CalibyGenerator(CalibyGeneratorConfig(structure_inputs=structure, potts_sweeps=50))
        segment = Segment(length=len(native), sequence_type="protein")
        generator.assign(segment)
        segment.proposal_sequences = [copy.deepcopy(segment.original_sequence) for _ in range(2)]

        generator.sample()

        for proposal in segment.proposal_sequences:
            assert len(proposal.sequence) == len(native)
            assert proposal.structure is not None
            assert proposal.structure.get_chain_sequence("A") == proposal.sequence
