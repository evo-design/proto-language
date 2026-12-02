"""tests/language_tests/generator_tests/test_rfdiffusion_mpnn_homooligomer_generator.py."""

import copy
from importlib import import_module
from types import SimpleNamespace
from typing import Any

import pytest
from proto_tools import ProteinMPNNHomooligomerSampleConfig, RFdiffusion3Config, Structure

from proto_language.core import Segment
from proto_language.generator import (
    RFdiffusionMPNNHomooligomerGenerator,
    RFdiffusionMPNNHomooligomerGeneratorConfig,
)

KEY = "rfdiffusion-mpnn-homooligomer"


def _trimer_pdb(base_pdb: str, chains: str = "ABC") -> str:
    """Copies of ``base_pdb`` relabeled to ``chains`` (one copy per chain)."""
    return (
        "\n".join(
            (line[:21] + cid + line[22:]) if line.startswith("ATOM") else line
            for cid in chains
            for line in base_pdb.splitlines()
            if line not in ("END", "")
        )
        + "\nEND\n"
    )


def _patch_tools(
    monkeypatch: pytest.MonkeyPatch, captured: dict[str, Any], assembly: Structure, n_backbones: int | None = None
) -> None:
    """Fake RFdiffusion3 and ProteinMPNN with distinct designs per backbone.

    RFdiffusion3 returns ``n_batches * diffusion_batch_size`` copies of ``assembly`` (or
    ``n_backbones``); ProteinMPNN returns ``num_sequences_per_structure`` designs per backbone.
    """

    def fake_rfd(*, inputs, config):
        captured["rfd"] = (inputs, config)
        n = n_backbones if n_backbones is not None else config.n_batches * config.diffusion_batch_size
        return SimpleNamespace(designed_structures=[[SimpleNamespace(structure=assembly) for _ in range(n)]])

    def fake_mpnn(*, inputs, config):
        captured["mpnn"] = inputs
        design_sets = []
        for b in range(len(inputs.inputs)):
            designs = []
            for k in range(config.num_sequences_per_structure):
                chains = [SimpleNamespace(id=cid, sequence=f"MKV{b}{k}") for cid in assembly.get_chain_ids()]
                designs.append(SimpleNamespace(chains=chains, metrics={"perplexity": 2.0, "sequence_recovery": 0.3}))
            design_sets.append(SimpleNamespace(complexes=designs))
        return SimpleNamespace(design_sets=design_sets)

    module = import_module("proto_language.generator.rfdiffusion_mpnn_homooligomer_generator")
    monkeypatch.setattr(module, "run_rfdiffusion3", fake_rfd)
    monkeypatch.setattr(module, "run_proteinmpnn_sample_homooligomer", fake_mpnn)


def _protomers(num_proposals: int = 1) -> list[Segment]:
    """Three length-only protein segments with ``num_proposals`` empty proposals each."""
    protomers = [Segment(length=5, sequence_type="protein") for _ in range(3)]
    for segment in protomers:
        segment.proposal_sequences = [copy.deepcopy(segment.original_sequence) for _ in range(num_proposals)]
    return protomers


def test_c3_sample_ties_protomers(monkeypatch: pytest.MonkeyPatch, sample_pdb_content: str) -> None:
    captured: dict[str, Any] = {}
    trimer = Structure(structure=_trimer_pdb(sample_pdb_content))
    _patch_tools(monkeypatch, captured, trimer)

    protomers = _protomers()
    gen = RFdiffusionMPNNHomooligomerGenerator(RFdiffusionMPNNHomooligomerGeneratorConfig(symmetry="c3"))
    gen.assign(protomers)
    gen.sample()

    rfd_inputs, rfd_config = captured["rfd"]
    spec = rfd_inputs.design_specs[0]
    assert spec.symmetry == {"id": "C3"}
    assert spec.length == "5"
    assert rfd_config.sampler_kind == "symmetry"
    assert captured["mpnn"].inputs[0].protomer_chain_ids == ["A", "B", "C"]
    for segment in protomers:
        (proposal,) = segment.proposal_sequences
        assert proposal.sequence == "MKV00"
        assert proposal.structure is trimer
        assert proposal._generator_metadata[KEY]["symmetry"] == "C3"


def test_backbone_count_follows_proposals_and_sequences_per_backbone(
    monkeypatch: pytest.MonkeyPatch, sample_pdb_content: str
) -> None:
    captured: dict[str, Any] = {}
    _patch_tools(monkeypatch, captured, Structure(structure=_trimer_pdb(sample_pdb_content)))
    config = RFdiffusionMPNNHomooligomerGeneratorConfig(
        symmetry="C3",
        rfdiffusion3_config=RFdiffusion3Config(diffusion_batch_size=1),
        proteinmpnn_config=ProteinMPNNHomooligomerSampleConfig(num_sequences_per_structure=2),
    )
    gen = RFdiffusionMPNNHomooligomerGenerator(config)
    protomers = _protomers(num_proposals=3)
    gen.assign(protomers)
    gen.sample()

    # ceil(3 / 2) = 2 backbones (2 batches of 1) x 2 sequences = 4 designs, truncated to the 3 proposals.
    assert captured["rfd"][1].n_batches == 2
    assert len(captured["mpnn"].inputs) == 2
    for segment in protomers:
        assert [p.sequence for p in segment.proposal_sequences] == ["MKV00", "MKV01", "MKV10"]


@pytest.mark.parametrize(
    ("n_backbones", "chains", "match"), [(1, "ABC", "fewer than"), (None, "AB", "expected one per subunit")]
)
def test_bad_tool_output_raises(
    monkeypatch: pytest.MonkeyPatch, sample_pdb_content: str, n_backbones: int | None, chains: str, match: str
) -> None:
    """Too few designs, or a backbone without one chain per subunit, raise instead of misassigning."""
    assembly = Structure(structure=_trimer_pdb(sample_pdb_content, chains))
    _patch_tools(monkeypatch, {}, assembly, n_backbones=n_backbones)
    gen = RFdiffusionMPNNHomooligomerGenerator(RFdiffusionMPNNHomooligomerGeneratorConfig(symmetry="C3"))
    gen.assign(_protomers(num_proposals=3))
    with pytest.raises(RuntimeError, match=match):
        gen.sample()


@pytest.mark.parametrize(("symmetry", "n_segments"), [("C3", 2), ("D2", 2)])
def test_assign_rejects_segment_count_mismatch(symmetry: str, n_segments: int) -> None:
    gen = RFdiffusionMPNNHomooligomerGenerator(RFdiffusionMPNNHomooligomerGeneratorConfig(symmetry=symmetry))
    with pytest.raises(ValueError, match="subunits"):
        gen.assign([Segment(length=5, sequence_type="protein") for _ in range(n_segments)])


def test_config_rejects_gamma_0_the_symmetry_sampler_cannot_use() -> None:
    with pytest.raises(ValueError, match="gamma_0"):
        RFdiffusionMPNNHomooligomerGeneratorConfig(symmetry="C3", rfdiffusion3_config=RFdiffusion3Config(gamma_0=0.5))
