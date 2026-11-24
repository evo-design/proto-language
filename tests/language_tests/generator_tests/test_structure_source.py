"""Tests for ``structure_source="proposal_structure"`` on every structure-input generator."""

import copy
from importlib import import_module
from types import SimpleNamespace
from typing import Any

import pytest
from proto_tools import Structure
from pydantic import ValidationError

from proto_language.core import Segment
from proto_language.generator import (
    CalibyGenerator,
    CalibyGeneratorConfig,
    ESMIF1Generator,
    ESMIF1GeneratorConfig,
    FAMPNNGenerator,
    FAMPNNGeneratorConfig,
    LigandMPNNGenerator,
    LigandMPNNGeneratorConfig,
    ProteinMPNNGenerator,
    ProteinMPNNGeneratorConfig,
    ProteinMPNNHomooligomerGenerator,
    ProteinMPNNHomooligomerGeneratorConfig,
)

# (generator class, config class, module holding the tool runner, runner name, ties protein chains)
_GENERATORS = [
    (ProteinMPNNGenerator, ProteinMPNNGeneratorConfig, "proteinmpnn_generator", "run_proteinmpnn_sample", False),
    (
        ProteinMPNNHomooligomerGenerator,
        ProteinMPNNHomooligomerGeneratorConfig,
        "proteinmpnn_generator",
        "run_proteinmpnn_sample_homooligomer",
        True,
    ),
    (LigandMPNNGenerator, LigandMPNNGeneratorConfig, "ligandmpnn_generator", "run_ligandmpnn_sample", False),
    (FAMPNNGenerator, FAMPNNGeneratorConfig, "fampnn_generator", "run_fampnn_sample", False),
    (ESMIF1Generator, ESMIF1GeneratorConfig, "esm_if1_generator", "run_esm_if1_sample", False),
    (CalibyGenerator, CalibyGeneratorConfig, "caliby_generator", "run_caliby_sample", False),
]
_IDS = [cls.__name__ for cls, *_ in _GENERATORS]


class _Metrics(dict):
    """Metrics readable both as attributes (ProteinMPNN, FAMPNN) and as a mapping (the others)."""

    __getattr__ = dict.__getitem__


_METRICS = {
    "perplexity": 2.0,
    "sequence_recovery": 0.5,
    "log_likelihood": -5.0,
    "avg_log_likelihood": -1.0,
    "potts_energy": -10.0,
    "avg_potts_energy": -2.0,
    "avg_psce": 0.1,
}


def _two_chain_pdb(pdb: str) -> str:
    """Append a copy of chain A as chain B."""
    chain_b = "\n".join(
        f"{line[:21]}B{line[22:]}" if line.startswith("ATOM") else line for line in pdb.splitlines() if line != "END"
    )
    return pdb.replace("END\n", "") + chain_b + "\nEND\n"


def _shifted_pdb(pdb: str, dx: float) -> str:
    """Translate every atom along x, giving a distinguishable copy of the same backbone."""
    lines = [
        f"{line[:30]}{float(line[30:38]) + dx:8.3f}{line[38:]}" if line.startswith("ATOM") else line
        for line in pdb.splitlines()
    ]
    return "\n".join(lines) + "\n"


def _fake_runner(calls: list[Any]) -> Any:
    """Return a tool runner that records its inputs and designs one 'W' chain per redesigned chain."""

    def run(*, inputs: Any, config: Any) -> Any:
        calls.append((inputs, config))
        design_sets = []
        for item in inputs.inputs:
            redesign = (
                list(item.protomer_chains.chains) if hasattr(item, "protomer_chains") else item.chain_ids_to_redesign
            )
            chain_ids = item.structure.get_chain_ids()
            chains = [SimpleNamespace(id=c, sequence=("W" if c in redesign else "A") * 5) for c in chain_ids]
            designed = [c in redesign for c in chain_ids]
            design = SimpleNamespace(
                chains=chains,
                designed=designed,
                designed_chains=[chain for chain, flag in zip(chains, designed, strict=True) if flag],
                metrics=_Metrics(_METRICS),
                structure=item.structure,
            )
            design_sets.append(SimpleNamespace(complexes=[design] * config.num_sequences_per_structure))
        return SimpleNamespace(design_sets=design_sets)

    return run


def _patch_runner(monkeypatch: pytest.MonkeyPatch, module: str, runner: str) -> list[Any]:
    calls: list[Any] = []
    monkeypatch.setattr(import_module(f"proto_language.generator.{module}"), runner, _fake_runner(calls))
    return calls


def _segment_with_structures(structures: list[Structure | None]) -> Segment:
    segment = Segment(sequence="AGSVL", sequence_type="protein", label="binder")
    segment.proposal_sequences = [copy.deepcopy(segment.original_sequence) for _ in structures]
    for proposal, structure in zip(segment.proposal_sequences, structures, strict=True):
        proposal.structure = structure
    return segment


class TestProposalStructureSource:
    """Each proposal is redesigned on its own attached structure, through the shared helper."""

    @pytest.mark.parametrize(("generator_cls", "config_cls", "module", "runner", "ties"), _GENERATORS, ids=_IDS)
    def test_designs_each_proposal_on_its_attached_structure(
        self, monkeypatch: pytest.MonkeyPatch, sample_pdb_content: str, generator_cls, config_cls, module, runner, ties
    ) -> None:
        """One input per proposal, built from that proposal's structure, redesigning the configured chain."""
        calls = _patch_runner(monkeypatch, module, runner)
        dimer = _two_chain_pdb(sample_pdb_content)
        structures = [Structure(structure=dimer), Structure(structure=_shifted_pdb(dimer, 7.0))]
        # The homooligomer ties both chains, so it needs no chain id; the others redesign chain B.
        output_chain = None if ties else "B"
        generator = generator_cls(config_cls(structure_source="proposal_structure", output_chain_id=output_chain))
        segment = _segment_with_structures(structures)
        generator.assign(segment)

        generator.sample()

        ((inputs, config),) = calls
        assert config.num_sequences_per_structure == 1
        assert [item.structure.structure_pdb for item in inputs.inputs] == [s.structure_pdb for s in structures]
        redesigned = [
            list(item.protomer_chains.chains) if ties else item.chain_ids_to_redesign for item in inputs.inputs
        ]
        assert redesigned == ([["A", "B"]] * 2 if ties else [["B"]] * 2)
        # Only the segment's chain is written back, and each proposal keeps its own backbone.
        assert [p.sequence for p in segment.proposal_sequences] == ["WWWWW", "WWWWW"]
        assert [p.structure.structure_pdb for p in segment.proposal_sequences] == [s.structure_pdb for s in structures]

    @pytest.mark.parametrize(("generator_cls", "config_cls", "module", "runner", "ties"), _GENERATORS, ids=_IDS)
    def test_proposal_without_structure_raises(
        self, monkeypatch: pytest.MonkeyPatch, sample_pdb_content: str, generator_cls, config_cls, module, runner, ties
    ) -> None:
        """A proposal with no attached structure raises before any tool call; no fallback."""
        calls = _patch_runner(monkeypatch, module, runner)
        generator = generator_cls(config_cls(structure_source="proposal_structure"))
        generator.assign(_segment_with_structures([Structure(structure=sample_pdb_content), None]))

        with pytest.raises(ValueError, match="proposal 1 on segment 'binder' has no attached structure"):
            generator.sample()
        assert calls == []

    @pytest.mark.parametrize(("generator_cls", "config_cls", "module", "runner", "ties"), _GENERATORS, ids=_IDS)
    def test_structure_inputs_rejected_with_proposal_structure(
        self, sample_pdb_content: str, generator_cls, config_cls, module, runner, ties
    ) -> None:
        """Configured structures and proposal structures are mutually exclusive at config time."""
        with pytest.raises(ValidationError, match="leave structure_inputs unset"):
            config_cls(structure_source="proposal_structure", structure_inputs=sample_pdb_content)

    def test_single_protein_chain_is_inferred(self, monkeypatch: pytest.MonkeyPatch, sample_pdb_content: str) -> None:
        """Without output_chain_id, a one-protein-chain structure redesigns that chain."""
        calls = _patch_runner(monkeypatch, "esm_if1_generator", "run_esm_if1_sample")
        generator = ESMIF1Generator(ESMIF1GeneratorConfig(structure_source="proposal_structure"))
        generator.assign(_segment_with_structures([Structure(structure=sample_pdb_content)]))

        generator.sample()

        ((inputs, _),) = calls
        assert inputs.inputs[0].chain_ids_to_redesign == ["A"]

    @pytest.mark.parametrize(
        ("output_chain_id", "segment_sequence", "message"),
        [
            (None, "AGSVL", r"protein chains \['A', 'B'\]; set output_chain_id"),
            ("C", "AGSVL", r"output_chain_id 'C' is not a protein chain"),
            ("B", "AGSVLA", "chain 'B' has 5 residues but the segment has length 6"),
        ],
        ids=["ambiguous-chain", "unknown-chain", "length-mismatch"],
    )
    def test_chain_that_does_not_match_the_segment_raises(
        self,
        monkeypatch: pytest.MonkeyPatch,
        sample_pdb_content: str,
        output_chain_id: str | None,
        segment_sequence: str,
        message: str,
    ) -> None:
        """The redesigned chain must be unambiguous, exist, and have the segment's length."""
        calls = _patch_runner(monkeypatch, "proteinmpnn_generator", "run_proteinmpnn_sample")
        generator = ProteinMPNNGenerator(
            ProteinMPNNGeneratorConfig(structure_source="proposal_structure", output_chain_id=output_chain_id)
        )
        segment = Segment(sequence=segment_sequence, sequence_type="protein", label="binder")
        segment.proposal_sequences[0].structure = Structure(structure=_two_chain_pdb(sample_pdb_content))
        generator.assign(segment)

        with pytest.raises(ValueError, match=message):
            generator.sample()
        assert calls == []

    def test_sample_time_structure_inputs_raise(self, sample_pdb_content: str) -> None:
        """Structures passed to sample() (as CyclingOptimizer does) conflict with proposal structures."""
        generator = ProteinMPNNGenerator(ProteinMPNNGeneratorConfig(structure_source="proposal_structure"))
        generator.assign(_segment_with_structures([Structure(structure=sample_pdb_content)]))

        with pytest.raises(ValueError, match="was passed structure_inputs at sample time"):
            generator.sample(sample_pdb_content)

    @pytest.mark.parametrize("config_cls", [ESMIF1GeneratorConfig, LigandMPNNGeneratorConfig])
    def test_output_chain_id_requires_proposal_structure(self, sample_pdb_content: str, config_cls) -> None:
        """ESM-IF1 and LigandMPNN select configured chains with chains_to_redesign, not output_chain_id."""
        with pytest.raises(ValidationError, match="set chains_to_redesign instead"):
            config_cls(structure_inputs=sample_pdb_content, output_chain_id="A")
