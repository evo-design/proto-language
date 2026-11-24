"""Tests for the ESM-IF1 / ProteinDPO generator."""

import copy
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from proto_tools import InverseFoldingStructureInput, Structure
from pydantic import ValidationError

from proto_language.core import Segment
from proto_language.generator import ESMIF1Generator, ESMIF1GeneratorConfig

GPU_PDB_FILE = Path(__file__).parents[2] / "dummy_data" / "test_structure_similarity.pdb"


def _two_chain_pdb(sample_pdb_content: str) -> str:
    chain_b = "\n".join(
        f"{line[:21]}B{line[22:]}" if line.startswith("ATOM") else line
        for line in sample_pdb_content.splitlines()
        if line != "END"
    )
    return sample_pdb_content.replace("END\n", "") + chain_b + "\nEND\n"


def _fake_sampler(calls: list[Any], sequences: list[str]) -> Any:
    def fake_run_esm_if1_sample(*, inputs: Any, config: Any) -> Any:
        calls.append((inputs, config))
        per_structure = config.num_sequences_per_structure
        design_sets = []
        for index, _ in enumerate(inputs.inputs):
            chunk = sequences[index * per_structure : (index + 1) * per_structure]
            design_sets.append(
                SimpleNamespace(
                    complexes=[
                        SimpleNamespace(
                            designed_chains=[SimpleNamespace(id="A", sequence=seq)],
                            metrics={"log_likelihood": -5.0, "avg_log_likelihood": -1.0, "perplexity": 2.718},
                        )
                        for seq in chunk
                    ]
                )
            )
        return SimpleNamespace(design_sets=design_sets)

    return fake_run_esm_if1_sample


class TestESMIF1GeneratorUnit:
    """Mocked ESM-IF1 generator behavior (no GPU)."""

    def test_one_structure_fills_every_proposal(self, monkeypatch: pytest.MonkeyPatch, sample_pdb_content: str) -> None:
        """One structure requests num_proposals designs and writes sequence, structure and metadata."""
        calls: list[Any] = []
        module = import_module("proto_language.generator.esm_if1_generator")
        monkeypatch.setattr(module, "run_esm_if1_sample", _fake_sampler(calls, ["WWWWW", "YYYYY", "FFFFF"]))
        generator = ESMIF1Generator(
            ESMIF1GeneratorConfig(
                structure_inputs=sample_pdb_content, weights_variant="esmif", temperature=0.2, batch_size=2
            )
        )
        segment = Segment(sequence="AGSVL", sequence_type="protein")
        generator.assign(segment)
        segment.proposal_sequences = [copy.deepcopy(segment.original_sequence) for _ in range(3)]
        generator._set_program_seed(11)

        generator.sample()

        (inputs, config), *_ = calls
        assert len(calls) == 1
        assert config.weights_variant == "esmif"
        assert config.num_sequences_per_structure == 3
        assert config.batch_size == 2
        assert config.temperature == 0.2
        assert config.seed is not None
        assert [p.sequence for p in segment.proposal_sequences] == ["WWWWW", "YYYYY", "FFFFF"]
        assert all(p.structure is inputs.inputs[0].structure for p in segment.proposal_sequences)
        assert segment.proposal_sequences[0]._generator_metadata["esm-if1"] == {
            "log_likelihood": -5.0,
            "avg_log_likelihood": -1.0,
            "perplexity": 2.718,
        }

    def test_one_structure_per_proposal_forces_single_designs(
        self, monkeypatch: pytest.MonkeyPatch, sample_pdb_content: str
    ) -> None:
        """N structures (e.g. from CyclingOptimizer) request one design each with batch_size 1."""
        calls: list[Any] = []
        module = import_module("proto_language.generator.esm_if1_generator")
        monkeypatch.setattr(module, "run_esm_if1_sample", _fake_sampler(calls, ["WWWWW", "YYYYY"]))
        generator = ESMIF1Generator(ESMIF1GeneratorConfig(batch_size=4))
        segment = Segment(sequence="AGSVL", sequence_type="protein")
        generator.assign(segment)
        segment.proposal_sequences = [copy.deepcopy(segment.original_sequence) for _ in range(2)]
        structures = [Structure(structure=sample_pdb_content), Structure(structure=sample_pdb_content)]

        generator.sample(structure_inputs=structures)

        (_, config), *_ = calls
        assert config.num_sequences_per_structure == 1
        assert config.batch_size == 1
        assert [p.structure for p in segment.proposal_sequences] == structures

    def test_structure_count_must_match_proposals(self, sample_pdb_content: str) -> None:
        generator = ESMIF1Generator(ESMIF1GeneratorConfig(structure_inputs=[sample_pdb_content, sample_pdb_content]))
        segment = Segment(sequence="AGSVL", sequence_type="protein")
        generator.assign(segment)

        with pytest.raises(ValueError, match="must either be 1 or match num_proposals"):
            generator.sample()

    def test_requires_exactly_one_design_chain(self, sample_pdb_content: str) -> None:
        """ESM-IF1 designs one chain, so a multi-chain structure must name it."""
        two_chain = _two_chain_pdb(sample_pdb_content)
        with pytest.raises(ValidationError, match="exactly one chain"):
            ESMIF1GeneratorConfig(structure_inputs=two_chain)

        config = ESMIF1GeneratorConfig(
            structure_inputs=InverseFoldingStructureInput(structure=two_chain, chains_to_redesign=["B"])
        )
        assert config.structure_inputs is not None
        assert config.structure_inputs[0].chain_ids_to_redesign == ["B"]

    def test_no_structure_raises(self) -> None:
        generator = ESMIF1Generator(ESMIF1GeneratorConfig())
        generator.assign(Segment(sequence="AGSVL", sequence_type="protein"))

        with pytest.raises(ValueError, match="No structure_inputs"):
            generator.sample()

    @pytest.mark.parametrize("sequence_type", ["dna", "rna"])
    def test_rejects_non_protein_segment(self, sample_pdb_content: str, sequence_type: str) -> None:
        generator = ESMIF1Generator(ESMIF1GeneratorConfig(structure_inputs=sample_pdb_content))

        with pytest.raises(ValueError, match="does not support sequence type"):
            generator.assign(Segment(length=5, sequence_type=sequence_type))


@pytest.mark.uses_gpu
class TestESMIF1GeneratorGPU:
    """Real ESM-IF1 sampling (requires GPU)."""

    @pytest.mark.parametrize("weights_variant", ["esmif", "protein_dpo"])
    def test_samples_full_length_sequences(self, weights_variant: str) -> None:
        structure = Structure.from_file(str(GPU_PDB_FILE))
        native = structure.get_chain_sequence("A")
        generator = ESMIF1Generator(
            ESMIF1GeneratorConfig(structure_inputs=structure, weights_variant=weights_variant, batch_size=2)
        )
        segment = Segment(length=len(native), sequence_type="protein")
        generator.assign(segment)
        segment.proposal_sequences = [copy.deepcopy(segment.original_sequence) for _ in range(2)]

        generator.sample()

        for proposal in segment.proposal_sequences:
            assert len(proposal.sequence) == len(native)
            assert proposal._generator_metadata["esm-if1"]["avg_log_likelihood"] <= 0.0
