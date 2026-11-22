"""tests/language_tests/generator_tests/test_rfdiffusion_mpnn_homooligomer_generator.py."""

from importlib import import_module
from types import SimpleNamespace
from typing import Any

import pytest
from proto_tools import RFdiffusion3Config, Structure

from proto_language.core import Segment
from proto_language.generator import (
    RFdiffusionMPNNHomooligomerGenerator,
    RFdiffusionMPNNHomooligomerGeneratorConfig,
)

KEY = "rfdiffusion-mpnn-homooligomer"


def _trimer_pdb(base_pdb: str) -> str:
    """Copies of ``base_pdb`` relabeled to chains A, B, C."""
    return (
        "\n".join(
            (line[:21] + cid + line[22:]) if line.startswith("ATOM") else line
            for cid in "ABC"
            for line in base_pdb.splitlines()
            if line not in ("END", "")
        )
        + "\nEND\n"
    )


def test_c3_sample_ties_protomers(monkeypatch: pytest.MonkeyPatch, sample_pdb_content: str) -> None:
    captured: dict[str, Any] = {}
    trimer = Structure(structure=_trimer_pdb(sample_pdb_content))

    def fake_rfd(*, inputs, config):
        captured["rfd"] = (inputs, config)
        return SimpleNamespace(designed_structures=[[SimpleNamespace(structure=trimer)]])

    def fake_mpnn(*, inputs, config):
        captured["mpnn"] = inputs
        chains = [SimpleNamespace(id=cid, sequence="MKVLE") for cid in "ABC"]
        design = SimpleNamespace(chains=chains, metrics={"perplexity": 2.0, "sequence_recovery": 0.3})
        return SimpleNamespace(design_sets=[SimpleNamespace(complexes=[design])])

    module = import_module("proto_language.generator.rfdiffusion_mpnn_homooligomer_generator")
    monkeypatch.setattr(module, "run_rfdiffusion3", fake_rfd)
    monkeypatch.setattr(module, "run_proteinmpnn_sample_homooligomer", fake_mpnn)

    protomers = [Segment(length=5, sequence_type="protein") for _ in range(3)]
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
        assert proposal.sequence == "MKVLE"
        assert proposal.structure is trimer
        assert proposal._generator_metadata[KEY]["symmetry"] == "C3"


@pytest.mark.parametrize(("symmetry", "n_segments"), [("C3", 2), ("D2", 2)])
def test_assign_rejects_segment_count_mismatch(symmetry: str, n_segments: int) -> None:
    gen = RFdiffusionMPNNHomooligomerGenerator(RFdiffusionMPNNHomooligomerGeneratorConfig(symmetry=symmetry))
    with pytest.raises(ValueError, match="subunits"):
        gen.assign([Segment(length=5, sequence_type="protein") for _ in range(n_segments)])


def test_config_rejects_gamma_0_the_symmetry_sampler_cannot_use() -> None:
    with pytest.raises(ValueError, match="gamma_0"):
        RFdiffusionMPNNHomooligomerGeneratorConfig(symmetry="C3", rfdiffusion3_config=RFdiffusion3Config(gamma_0=0.5))
