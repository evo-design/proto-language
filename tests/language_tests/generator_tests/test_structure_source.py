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


def _fixed_positions(item: Any, chain_id: str) -> list[int]:
    """The 1-indexed positions a tool input holds fixed on ``chain_id`` (homooligomer: every protomer)."""
    if hasattr(item, "protomer_chains"):
        return list(item.protomer_fixed_positions or [])
    return list(item.fixed_positions.chains.get(chain_id, [])) if item.fixed_positions is not None else []


def _fake_runner(calls: list[Any], *, keep_fixed: bool = False) -> Any:
    """Return a tool runner that records its inputs and designs one 'W' chain per redesigned chain.

    With ``keep_fixed`` it keeps the structure's residues at the input's fixed positions, as the
    real tools do; without, it ignores them, like a tool that drops the constraint.
    """

    def designed_chain(item: Any, chain_id: str) -> str:
        sequence = ["W"] * 5
        if keep_fixed:
            native = item.structure.get_chain_sequence(chain_id)
            for position in _fixed_positions(item, chain_id):
                sequence[position - 1] = native[position - 1]
        return "".join(sequence)

    def run(*, inputs: Any, config: Any) -> Any:
        calls.append((inputs, config))
        design_sets = []
        for item in inputs.inputs:
            redesign = (
                list(item.protomer_chains.chains) if hasattr(item, "protomer_chains") else item.chain_ids_to_redesign
            )
            chain_ids = item.structure.get_chain_ids()
            chains = [
                SimpleNamespace(id=c, sequence=designed_chain(item, c) if c in redesign else "A" * 5) for c in chain_ids
            ]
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


def _patch_runner(monkeypatch: pytest.MonkeyPatch, module: str, runner: str, *, keep_fixed: bool = False) -> list[Any]:
    calls: list[Any] = []
    monkeypatch.setattr(
        import_module(f"proto_language.generator.{module}"), runner, _fake_runner(calls, keep_fixed=keep_fixed)
    )
    return calls


def _renumbered_pdb(pdb: str, offset: int) -> str:
    """Shift every residue number by ``offset``, so author numbering no longer starts at 1."""
    lines = [
        f"{line[:22]}{int(line[22:26]) + offset:4d}{line[26:]}" if line.startswith("ATOM") else line
        for line in pdb.splitlines()
    ]
    return "\n".join(lines) + "\n"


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


class TestProposalFixedPositions:
    """``proposal_fixed_positions`` keeps segment positions as they are in each proposal's structure."""

    @pytest.mark.parametrize(("generator_cls", "config_cls", "module", "runner", "ties"), _GENERATORS, ids=_IDS)
    def test_fixed_positions_reach_every_redesigned_chain_and_are_kept(
        self, monkeypatch: pytest.MonkeyPatch, sample_pdb_content: str, generator_cls, config_cls, module, runner, ties
    ) -> None:
        """Segment positions are chain positions, not author residue numbers (here 11-15)."""
        calls = _patch_runner(monkeypatch, module, runner, keep_fixed=True)
        dimer = _two_chain_pdb(_renumbered_pdb(sample_pdb_content, 10))
        output_chain = None if ties else "B"
        generator = generator_cls(
            config_cls(
                structure_source="proposal_structure", output_chain_id=output_chain, proposal_fixed_positions=[4, 2]
            )
        )
        segment = _segment_with_structures([Structure(structure=dimer)] * 2)
        generator.assign(segment)

        generator.sample()

        ((inputs, _),) = calls
        for item in inputs.inputs:
            for chain_id in ["A", "B"] if ties else ["B"]:
                assert _fixed_positions(item, chain_id) == [2, 4]
        # Chain sequence AGSVL: positions 2 and 4 keep G and V.
        assert [p.sequence for p in segment.proposal_sequences] == ["WGWVW", "WGWVW"]

    @pytest.mark.parametrize(("generator_cls", "config_cls", "module", "runner", "ties"), _GENERATORS, ids=_IDS)
    def test_a_tool_that_drops_fixed_positions_raises(
        self, monkeypatch: pytest.MonkeyPatch, sample_pdb_content: str, generator_cls, config_cls, module, runner, ties
    ) -> None:
        """The generator checks the designs, since not every tool checks that it held them."""
        _patch_runner(monkeypatch, module, runner, keep_fixed=False)
        generator = generator_cls(
            config_cls(
                structure_source="proposal_structure",
                output_chain_id=None if ties else "B",
                proposal_fixed_positions=[2],
            )
        )
        segment = _segment_with_structures([Structure(structure=_two_chain_pdb(sample_pdb_content))])
        generator.assign(segment)

        with pytest.raises(RuntimeError, match=r"changed fixed positions \[2\] \(expected G, got W\)"):
            generator.sample()
        assert segment.proposal_sequences[0].sequence == "AGSVL", "nothing is written when the check fails"

    @pytest.mark.parametrize(
        ("pdb_edit", "positions", "message"),
        [
            (None, [6], r"run past the segment length 5"),
            ("UNK", [2], r"no standard amino acid at fixed positions \[2\]"),
        ],
        ids=["past-segment", "non-standard-residue"],
    )
    def test_positions_without_a_residue_to_keep_raise(
        self, monkeypatch: pytest.MonkeyPatch, sample_pdb_content: str, pdb_edit, positions, message
    ) -> None:
        """Raised before any tool call."""
        calls = _patch_runner(monkeypatch, "proteinmpnn_generator", "run_proteinmpnn_sample")
        pdb = sample_pdb_content.replace("GLY A   2", "UNK A   2") if pdb_edit else sample_pdb_content
        generator = ProteinMPNNGenerator(
            ProteinMPNNGeneratorConfig(structure_source="proposal_structure", proposal_fixed_positions=positions)
        )
        generator.assign(_segment_with_structures([Structure(structure=pdb)]))

        with pytest.raises(ValueError, match=message):
            generator.sample()
        assert calls == []

    def test_config_requires_proposal_structure_and_positive_positions(self, sample_pdb_content: str) -> None:
        """Configured inputs carry their own fixed_positions; positions are 1-indexed, sorted and unique."""
        with pytest.raises(ValidationError, match="set fixed_positions on each structure input instead"):
            ProteinMPNNGeneratorConfig(structure_inputs=sample_pdb_content, proposal_fixed_positions=[1])
        with pytest.raises(ValidationError, match="1-indexed segment positions"):
            ProteinMPNNGeneratorConfig(structure_source="proposal_structure", proposal_fixed_positions=[0, 2])
        config = ProteinMPNNGeneratorConfig(structure_source="proposal_structure", proposal_fixed_positions=[3, 1, 3])
        assert config.proposal_fixed_positions == [1, 3]
