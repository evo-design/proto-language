"""tests/language_tests/generator_tests/test_rfdiffusion_mpnn_monomer_generator.py."""

import copy
from importlib import import_module
from types import SimpleNamespace
from typing import Any

import pytest
from proto_tools import (
    CalibySampleConfig,
    CalibyStructureInput,
    ESMIF1SampleConfig,
    LigandMPNNSampleConfig,
    ProteinMPNNSampleConfig,
    RFD4DesignConfig,
    RFdiffusion3Config,
    Structure,
)

from proto_language.core import Segment
from proto_language.generator import (
    RFdiffusionMPNNMonomerGenerator,
    RFdiffusionMPNNMonomerGeneratorConfig,
    RFdiffusionMPNNMotifScaffoldGenerator,
    RFdiffusionMPNNMotifScaffoldGeneratorConfig,
)

_THREE = {"A": "ALA", "G": "GLY", "K": "LYS", "V": "VAL", "W": "TRP", "Y": "TYR", "X": "UNK"}
# Motif source: chain A numbered 11-18; the contig "2,A13-15,3" places A13-15 ("WYK") at 3-5.
_MOTIF_SOURCE = "GGWYKVGG"
_CONTIG = "2,A13-15,3"
_MOTIF = {3: "W", 4: "Y", 5: "K"}


def _chain_pdb(sequence: str, chain_id: str = "A", first: int = 1) -> str:
    """Backbone-only PDB of ``sequence`` on one chain, residues numbered from ``first``."""
    lines = []
    for i, aa in enumerate(sequence):
        for j, atom in enumerate(("N", "CA", "C", "O")):
            serial = 4 * i + j + 1
            lines.append(
                f"ATOM  {serial:5d}  {atom:<3} {_THREE[aa]} {chain_id}{first + i:4d}    "
                f"{3.8 * i + 0.5 * j:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00  0.00           {atom[0]}"
            )
    return "\n".join(lines) + "\nEND\n"


_IF_TOOLS = {
    "proteinmpnn": ("run_proteinmpnn_sample", "proteinmpnn-sample"),
    "ligandmpnn": ("run_ligandmpnn_sample", "ligandmpnn-sample"),
    "esm-if1": ("run_esm_if1_sample", "esm-if1-sample"),
    "caliby": ("run_caliby_sample", "caliby-sample"),
}


def _fake_design(inp: Any, b: int, k: int, keep_fixed: bool) -> SimpleNamespace:
    """A design whose free positions spell ``MKV<b><k>`` (padded) and whose fixed positions keep the backbone's."""
    native = inp.structure.get_chain_sequence("A")
    sequence = list(f"MKV{b}{k}".ljust(len(native), "A")[: len(native)])
    if keep_fixed and inp.fixed_positions is not None:
        for pos in inp.fixed_positions.chains["A"]:
            sequence[pos - 1] = native[pos - 1]
    return SimpleNamespace(
        chains=[SimpleNamespace(id="A", sequence="".join(sequence))],
        metrics={"perplexity": 2.0, "sequence_recovery": 0.3},
    )


def _patch_tools(
    monkeypatch: pytest.MonkeyPatch,
    captured: dict[str, Any],
    backbone: Structure,
    n_backbones: int | None = None,
    keep_fixed: bool = True,
) -> None:
    """Fake RFdiffusion3/RFD4 (copies of ``backbone``) and every inverse-folding tool (distinct designs)."""

    def fake_rfd(*, inputs, config):
        captured["rfd"] = (inputs, config)
        n = n_backbones if n_backbones is not None else config.n_batches * config.diffusion_batch_size
        return SimpleNamespace(designed_structures=[[SimpleNamespace(structure=backbone) for _ in range(n)]])

    def fake_rfd4(*, inputs, config):
        captured["rfd4"] = (inputs, config)
        n = n_backbones if n_backbones is not None else config.num_replicates
        return SimpleNamespace(designed_structures=[[SimpleNamespace(structure=backbone) for _ in range(n)]])

    def fake_if(tool_key: str):
        def run(*, inputs, config):
            captured["if"] = (tool_key, inputs, config)
            design_sets = [
                SimpleNamespace(
                    complexes=[_fake_design(inp, b, k, keep_fixed) for k in range(config.num_sequences_per_structure)]
                )
                for b, inp in enumerate(inputs.inputs)
            ]
            return SimpleNamespace(design_sets=design_sets)

        return run

    module = import_module("proto_language.generator.rfdiffusion_mpnn_monomer_generator")
    monkeypatch.setattr(module, "run_rfdiffusion3", fake_rfd)
    monkeypatch.setattr(module, "run_rfd4_design", fake_rfd4)
    for function_name, tool_key in _IF_TOOLS.values():
        monkeypatch.setattr(module, function_name, fake_if(tool_key))


def _segment(length: int, num_proposals: int = 1) -> Segment:
    """A length-only protein segment with ``num_proposals`` empty proposals."""
    segment = Segment(length=length, sequence_type="protein")
    segment.proposal_sequences = [copy.deepcopy(segment.original_sequence) for _ in range(num_proposals)]
    return segment


def _motif_generator(**config: Any) -> RFdiffusionMPNNMotifScaffoldGenerator:
    return RFdiffusionMPNNMotifScaffoldGenerator(
        RFdiffusionMPNNMotifScaffoldGeneratorConfig(
            motif_structure=_chain_pdb(_MOTIF_SOURCE, first=11), contig=_CONTIG, **config
        )
    )


def test_monomer_diffuses_the_segment_length_and_redesigns_every_position(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}
    backbone = Structure(structure=_chain_pdb("GGGGGGGG"))
    _patch_tools(monkeypatch, captured, backbone)
    config = RFdiffusionMPNNMonomerGeneratorConfig(
        rfdiffusion3_config=RFdiffusion3Config(diffusion_batch_size=1),
        proteinmpnn_config=ProteinMPNNSampleConfig(num_sequences_per_structure=2),
    )
    gen = RFdiffusionMPNNMonomerGenerator(config)
    segment = _segment(8, num_proposals=3)
    gen.assign(segment)
    gen.sample()

    rfd_inputs, rfd_config = captured["rfd"]
    (spec,) = rfd_inputs.design_specs
    assert spec.length == "8"
    assert spec.input_structure is None
    # ceil(3 / 2) = 2 backbones (2 batches of 1) x 2 sequences, truncated to the 3 proposals.
    assert rfd_config.n_batches == 2
    tool_key, if_inputs, _ = captured["if"]
    assert tool_key == "proteinmpnn-sample"
    assert [inp.fixed_positions for inp in if_inputs.inputs] == [None, None]
    assert [p.sequence for p in segment.proposal_sequences] == ["MKV00AAA", "MKV01AAA", "MKV10AAA"]
    assert all(p.structure is backbone for p in segment.proposal_sequences)
    assert segment.proposal_sequences[0]._generator_metadata["rfdiffusion-mpnn-monomer"] == {
        "perplexity": 2.0,
        "sequence_recovery": 0.3,
    }


def test_motif_scaffold_fixes_the_motif_positions_the_contig_places(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}
    backbone = Structure(structure=_chain_pdb("GGWYKGGG"))
    _patch_tools(monkeypatch, captured, backbone)
    gen = _motif_generator()
    segment = _segment(8)
    gen.assign(segment)
    gen.sample()

    (spec,) = captured["rfd"][0].design_specs
    assert spec.contig == _CONTIG
    assert spec.input_structure is not None
    (mpnn_input,) = captured["if"][1].inputs
    assert mpnn_input.fixed_positions.chains == {"A": sorted(_MOTIF)}
    assert segment.proposal_sequences[0].sequence == "MKWYKAAA"
    metadata = segment.proposal_sequences[0]._generator_metadata["rfdiffusion-mpnn-motif-scaffold"]
    assert metadata["motif_positions"] == [3, 4, 5]
    assert metadata["contig"] == _CONTIG


@pytest.mark.parametrize(
    ("backbone_pdb", "n_backbones", "match"),
    [
        (_chain_pdb("GGGGGGGG"), None, "does not hold the motif"),
        (_chain_pdb("GGWYKGG"), None, "expected the segment's 8"),
        (_chain_pdb("GGWY", "A").replace("END\n", "") + _chain_pdb("KGGG", "B", first=5), None, "expected 1"),
        (_chain_pdb("GGWYKGGG"), 0, "fewer than"),
    ],
    ids=["motif-moved", "wrong-length", "two-chains", "too-few-designs"],
)
def test_bad_backbones_raise(
    monkeypatch: pytest.MonkeyPatch, backbone_pdb: str, n_backbones: int | None, match: str
) -> None:
    """A backbone that lost the motif, has the wrong shape, or too few designs raises instead of misassigning."""
    _patch_tools(monkeypatch, {}, Structure(structure=backbone_pdb), n_backbones=n_backbones)
    gen = _motif_generator()
    gen.assign(_segment(8))
    with pytest.raises(RuntimeError, match=match):
        gen.sample()


@pytest.mark.parametrize(
    ("contig", "match"),
    [
        ("2-6,A13-15,3", "must be one positive length"),
        ("2,A13-15,/0,3", "chain break"),
        ("2,3", "names no motif residues"),
        ("2,A15-13,3", "runs backwards"),
        ("2,AB13,3", "neither a motif range"),
        ("2,A13-14,A14-15,2", "repeats a residue"),
    ],
)
def test_config_rejects_contigs_it_cannot_place(contig: str, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        RFdiffusionMPNNMotifScaffoldGeneratorConfig(motif_structure=_chain_pdb(_MOTIF_SOURCE, first=11), contig=contig)


@pytest.mark.parametrize(
    ("source", "contig", "match"),
    [
        (_MOTIF_SOURCE, "2,A17-20,3", "A19 not found"),
        (_MOTIF_SOURCE, "2,B13-15,3", "chain 'B'"),
        ("GGWXKVGG", _CONTIG, "A14 is not a standard amino acid"),
    ],
)
def test_motif_residues_must_exist_in_the_structure(source: str, contig: str, match: str) -> None:
    config = RFdiffusionMPNNMotifScaffoldGeneratorConfig(motif_structure=_chain_pdb(source, first=11), contig=contig)
    with pytest.raises(ValueError, match=match):
        RFdiffusionMPNNMotifScaffoldGenerator(config)


def test_assign_rejects_a_segment_the_contig_does_not_fill() -> None:
    with pytest.raises(ValueError, match="encodes 8 residues but the segment has 9"):
        _motif_generator().assign(_segment(9))


def test_proteinmpnn_is_the_default_and_only_its_config_is_built() -> None:
    config = RFdiffusionMPNNMonomerGeneratorConfig()
    assert config.inverse_folding == "proteinmpnn"
    assert isinstance(config.proteinmpnn_config, ProteinMPNNSampleConfig)
    assert config.ligandmpnn_config is None and config.esm_if1_config is None and config.caliby_config is None


@pytest.mark.parametrize(
    ("model", "config_field", "config_class"),
    [
        ("ligandmpnn", "ligandmpnn_config", LigandMPNNSampleConfig),
        ("esm-if1", "esm_if1_config", ESMIF1SampleConfig),
        ("caliby", "caliby_config", CalibySampleConfig),
    ],
)
def test_selected_inverse_folding_config_is_defaulted(model: str, config_field: str, config_class: type) -> None:
    config = RFdiffusionMPNNMonomerGeneratorConfig(inverse_folding=model)
    assert isinstance(getattr(config, config_field), config_class)
    assert config.proteinmpnn_config is None


@pytest.mark.parametrize("model", list(_IF_TOOLS))
def test_each_inverse_folding_model_keeps_the_motif(monkeypatch: pytest.MonkeyPatch, model: str) -> None:
    """Every model is dispatched with the motif positions fixed, and is a declared ``tools_called`` entry."""
    captured: dict[str, Any] = {}
    _patch_tools(monkeypatch, captured, Structure(structure=_chain_pdb("GGWYKGGG")))
    gen = _motif_generator(inverse_folding=model)
    gen._set_program_seed(0)
    segment = _segment(8)
    gen.assign(segment)
    gen.sample()

    tool_key, if_inputs, if_config = captured["if"]
    assert tool_key == _IF_TOOLS[model][1]
    assert tool_key in gen._spec.tools_called
    (if_input,) = if_inputs.inputs
    # Caliby takes its own input type; the others share InverseFoldingStructureInput.
    assert isinstance(if_input, CalibyStructureInput) == (model == "caliby")
    assert if_input.fixed_positions.chains == {"A": sorted(_MOTIF)}
    assert if_config.seed is not None
    assert segment.proposal_sequences[0].sequence[2:5] == "WYK"


def test_a_design_that_drops_the_motif_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """A tool that ignores the fixed positions must not slip a motif-less sequence onto a proposal."""
    _patch_tools(monkeypatch, {}, Structure(structure=_chain_pdb("GGWYKGGG")), keep_fixed=False)
    gen = _motif_generator(inverse_folding="caliby")
    gen.assign(_segment(8))
    with pytest.raises(RuntimeError, match="caliby did not keep the fixed motif residues"):
        gen.sample()


def test_rfd4_backbone_gets_the_motif_coordinates_and_sequence(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}
    _patch_tools(monkeypatch, captured, Structure(structure=_chain_pdb("GGWYKGGG")))
    gen = _motif_generator(
        backbone_model="rfd4", proteinmpnn_config=ProteinMPNNSampleConfig(num_sequences_per_structure=2)
    )
    gen._set_program_seed(0)
    segment = _segment(8, num_proposals=3)
    gen.assign(segment)
    gen.sample()

    assert "rfd" not in captured
    rfd4_inputs, rfd4_config = captured["rfd4"]
    (spec,) = rfd4_inputs.design_specs
    assert spec.contig == _CONTIG
    assert spec.fixed_coordinates == ["sel('A/*/[13-15]')"]
    assert spec.known_sequence == ["sel('A/*/[13-15]')"]
    assert rfd4_config.num_replicates == 2  # ceil(3 proposals / 2 sequences per backbone)
    assert rfd4_config.seed is not None
    assert "rfd4-design" in gen._spec.tools_called
    assert captured["if"][1].inputs[0].fixed_positions.chains == {"A": sorted(_MOTIF)}
    assert [p.sequence[2:5] for p in segment.proposal_sequences] == ["WYK"] * 3


def test_rfd4_config_is_defaulted_only_for_rfd4() -> None:
    motif = _chain_pdb(_MOTIF_SOURCE, first=11)
    assert RFdiffusionMPNNMotifScaffoldGeneratorConfig(motif_structure=motif, contig=_CONTIG).rfd4_config is None
    config = RFdiffusionMPNNMotifScaffoldGeneratorConfig(motif_structure=motif, contig=_CONTIG, backbone_model="rfd4")
    assert isinstance(config.rfd4_config, RFD4DesignConfig)
    assert "backbone_model" not in RFdiffusionMPNNMonomerGeneratorConfig.model_fields


def test_rfd4_refuses_ligandmpnn_at_config_time() -> None:
    """ligandmpnn-sample cannot read rfd4-design's NaN B-factors, so the pairing fails on construction."""
    with pytest.raises(ValueError, match="NaN B-factors"):
        RFdiffusionMPNNMotifScaffoldGeneratorConfig(
            motif_structure=_chain_pdb(_MOTIF_SOURCE, first=11),
            contig=_CONTIG,
            backbone_model="rfd4",
            inverse_folding="ligandmpnn",
        )
    # LigandMPNN stays available with RFdiffusion3 backbones.
    RFdiffusionMPNNMotifScaffoldGeneratorConfig(
        motif_structure=_chain_pdb(_MOTIF_SOURCE, first=11), contig=_CONTIG, inverse_folding="ligandmpnn"
    )
