"""tests/language_tests/generator_tests/test_rfdiffusion_mpnn_binder_generator.py."""

import copy
from importlib import import_module
from types import SimpleNamespace
from typing import Any

import pytest
from proto_tools import (
    CalibySampleConfig,
    ESMIF1SampleConfig,
    LigandMPNNSampleConfig,
    ProteinMPNNSampleConfig,
    Structure,
)

from proto_language.core import Segment
from proto_language.generator import (
    RFdiffusionMPNNBinderGenerator,
    RFdiffusionMPNNBinderGeneratorConfig,
    RFdiffusionMPNNMonomerGeneratorConfig,
)

KEY = "rfdiffusion-mpnn-binder"
_BINDER_AAS = "ACDEFGHIKLMNPQRSTVWY"
_PROTEINMPNN_METRICS = {"perplexity": 2.5, "sequence_recovery": 0.4}
_LIGANDMPNN_METRICS = {"sequence_recovery": 0.4, "ligand_interface_sequence_recovery": 0.6}
_ESM_IF1_METRICS = {"log_likelihood": -40.0, "sequence_recovery": 0.35}
_CALIBY_METRICS = {"potts_energy": -12.0, "sequence_recovery": 0.45}


def _relabel_chain(pdb: str, chain_id: str) -> str:
    """Return the ATOM records of ``pdb`` with their chain column set to ``chain_id``."""
    return "\n".join(
        (line[:21] + chain_id + line[22:]) if line.startswith("ATOM") else line
        for line in pdb.splitlines()
        if line not in ("END", "")
    )


def _multi_chain_pdb(base_pdb: str, chain_ids: list[str]) -> str:
    """Build a PDB whose chains are copies of ``base_pdb`` relabeled to ``chain_ids``."""
    return "\n".join(_relabel_chain(base_pdb, cid) for cid in chain_ids) + "\nEND\n"


def _make_rfd_mock(
    captured: dict[str, Any], *, output_chain_ids: list[str], base_pdb: str, n_backbones: int | None = None
):
    """Fake ``run_rfdiffusion3`` returning one bundle of multi-chain backbones."""

    def fake_rfd(*, inputs, config):
        captured["rfd_inputs"] = inputs
        captured["rfd_config"] = config
        count = n_backbones if n_backbones is not None else config.n_batches * config.diffusion_batch_size
        backbones = [
            SimpleNamespace(structure=Structure(structure=_multi_chain_pdb(base_pdb, output_chain_ids)))
            for _ in range(count)
        ]
        return SimpleNamespace(designed_structures=[backbones])

    return fake_rfd


def _make_if_mock(captured: dict[str, Any], *, tool_name: str, metrics: dict[str, float]):
    """Fake an inverse-folding sample run designing a distinct binder per backbone/sequence.

    Records which tool was dispatched and attaches ``metrics`` (a dict, like the real
    ``Metrics`` mapping) to each design.
    """

    def fake_if(*, inputs, config):
        captured["if_inputs"] = inputs
        captured["if_config"] = config
        captured["if_tool"] = tool_name
        counter = 0
        design_sets = []
        for struct_input in inputs.inputs:
            chain_ids = struct_input.structure.get_chain_ids()
            binder_id = struct_input.chain_ids_to_redesign[0]
            complexes = []
            for _ in range(config.num_sequences_per_structure):
                binder_seq = _BINDER_AAS[counter % len(_BINDER_AAS)] * 5
                counter += 1
                chains = [
                    SimpleNamespace(id=cid, sequence=binder_seq if cid == binder_id else "AGSVL") for cid in chain_ids
                ]
                complexes.append(
                    SimpleNamespace(
                        chains=chains,
                        designed=[cid == binder_id for cid in chain_ids],
                        metrics=dict(metrics),
                    )
                )
            design_sets.append(SimpleNamespace(complexes=complexes))
        return SimpleNamespace(design_sets=design_sets)

    return fake_if


def _patch_tools(
    monkeypatch: pytest.MonkeyPatch,
    captured: dict[str, Any],
    *,
    output_chain_ids: list[str],
    base_pdb: str,
    n_backbones: int | None = None,
) -> None:
    """Patch RFdiffusion3 and every inverse-folding runner; only the selected one is called."""
    module = import_module("proto_language.generator.rfdiffusion_mpnn_binder_generator")
    monkeypatch.setattr(
        module,
        "run_rfdiffusion3",
        _make_rfd_mock(captured, output_chain_ids=output_chain_ids, base_pdb=base_pdb, n_backbones=n_backbones),
    )
    shared = import_module("proto_language.generator.rfdiffusion_inverse_folding")
    for runner, tool_name, metrics in [
        ("run_proteinmpnn_sample", "proteinmpnn", _PROTEINMPNN_METRICS),
        ("run_ligandmpnn_sample", "ligandmpnn", _LIGANDMPNN_METRICS),
        ("run_esm_if1_sample", "esm-if1", _ESM_IF1_METRICS),
        ("run_caliby_sample", "caliby", _CALIBY_METRICS),
    ]:
        monkeypatch.setattr(shared, runner, _make_if_mock(captured, tool_name=tool_name, metrics=metrics))


def _patch_rfd4(monkeypatch: pytest.MonkeyPatch, base_pdb: str, output_chain_ids: list[str]) -> dict[str, Any]:
    """Patch ``run_rfd4_design`` (and the inverse-folding runners); return the capture dict."""
    captured: dict[str, Any] = {}
    _patch_tools(monkeypatch, captured, output_chain_ids=output_chain_ids, base_pdb=base_pdb)
    module = import_module("proto_language.generator.rfdiffusion_mpnn_binder_generator")
    backbone = Structure(structure=_multi_chain_pdb(base_pdb, output_chain_ids))

    def fake_rfd4(*, inputs, config):
        captured["rfd4_inputs"], captured["rfd4_config"] = inputs, config
        return SimpleNamespace(designed_structures=[[SimpleNamespace(structure=backbone)] * config.num_replicates])

    monkeypatch.setattr(module, "run_rfd4_design", fake_rfd4)
    return captured


def _binder_segment(length: int = 5, num_proposals: int = 1) -> Segment:
    """Length-only protein segment with the requested number of empty proposals."""
    segment = Segment(length=length, sequence_type="protein")
    if num_proposals > 1:
        segment.proposal_sequences = [copy.deepcopy(segment.original_sequence) for _ in range(num_proposals)]
    return segment


class TestRFdiffusionMPNNBinderGeneratorConfig:
    """Config-level construction and validation (no tool calls)."""

    def test_init_stores_config(self, sample_pdb_content: str) -> None:
        config = RFdiffusionMPNNBinderGeneratorConfig(
            target_structure=sample_pdb_content,
            target_chains=["A"],
            hotspots=["A3"],
            proteinmpnn_config=ProteinMPNNSampleConfig(temperature=0.2, num_sequences_per_structure=2),
        )
        gen = RFdiffusionMPNNBinderGenerator(config)
        assert gen.target_chains == ["A"]
        assert gen.hotspots == ["A3"]
        assert gen.inverse_folding == "proteinmpnn"
        # The active inverse-folding config is the proteinmpnn one for the default model.
        assert gen.if_config.temperature == 0.2
        assert gen.if_config.num_sequences_per_structure == 2

    def test_proteinmpnn_config_defaulted_by_default(self, sample_pdb_content: str) -> None:
        config = RFdiffusionMPNNBinderGeneratorConfig(target_structure=sample_pdb_content)
        assert isinstance(config.proteinmpnn_config, ProteinMPNNSampleConfig)
        assert config.ligandmpnn_config is None

    def test_ligandmpnn_config_defaulted_when_selected(self, sample_pdb_content: str) -> None:
        config = RFdiffusionMPNNBinderGeneratorConfig(target_structure=sample_pdb_content, inverse_folding="ligandmpnn")
        assert isinstance(config.ligandmpnn_config, LigandMPNNSampleConfig)
        assert config.proteinmpnn_config is None
        gen = RFdiffusionMPNNBinderGenerator(config)
        assert isinstance(gen.if_config, LigandMPNNSampleConfig)

    def test_accepts_deferred_upload_reference(self) -> None:
        # An upload reference isn't valid PDB; Structure | str keeps it as a string (staged at run time).
        config = RFdiffusionMPNNBinderGeneratorConfig(target_structure="user_upload:asset_deadbeef")
        gen = RFdiffusionMPNNBinderGenerator(config)
        assert gen.target_structure == "user_upload:asset_deadbeef"

    def test_bad_hotspot_format_rejected(self, sample_pdb_content: str) -> None:
        with pytest.raises(ValueError, match="Hotspots must be"):
            RFdiffusionMPNNBinderGeneratorConfig(target_structure=sample_pdb_content, hotspots=["3"])

    def test_hotspot_chain_not_in_target_rejected(self, sample_pdb_content: str) -> None:
        with pytest.raises(ValueError, match="not in target_chains"):
            RFdiffusionMPNNBinderGeneratorConfig(
                target_structure=sample_pdb_content, target_chains=["A"], hotspots=["B3"]
            )

    def test_contig_override_not_accepted(self, sample_pdb_content: str) -> None:
        # The contig is always auto-built (binder last) so the binder is reliably the last
        # output chain; an explicit override could put the binder first and silently redesign
        # the target, so it is rejected.
        with pytest.raises(ValueError, match="contig"):
            RFdiffusionMPNNBinderGeneratorConfig(target_structure=sample_pdb_content, contig="50-120,/0,A17-131")


class TestRFdiffusionMPNNBinderGeneratorAssign:
    """Segment-assignment validation."""

    @pytest.mark.parametrize("sequence_type", ["dna", "rna"])
    def test_rejects_non_protein_segment(self, sample_pdb_content: str, sequence_type: str) -> None:
        gen = RFdiffusionMPNNBinderGenerator(RFdiffusionMPNNBinderGeneratorConfig(target_structure=sample_pdb_content))
        with pytest.raises(ValueError, match="does not support sequence type"):
            gen.assign(Segment(length=50, sequence_type=sequence_type))

    def test_rejects_ligand_segment(self, sample_pdb_content: str) -> None:
        gen = RFdiffusionMPNNBinderGenerator(RFdiffusionMPNNBinderGeneratorConfig(target_structure=sample_pdb_content))
        with pytest.raises(ValueError, match="Cannot assign generator to ligand segment"):
            gen.assign(Segment(sequence="CCC", sequence_type="ligand"))


class TestRFdiffusionMPNNBinderGeneratorSample:
    """End-to-end sampling behavior with both tools mocked."""

    def test_contig_auto_build_single_target(self, monkeypatch, sample_pdb_content: str) -> None:
        captured: dict[str, Any] = {}
        _patch_tools(monkeypatch, captured, output_chain_ids=["A", "B"], base_pdb=sample_pdb_content)
        gen = RFdiffusionMPNNBinderGenerator(
            RFdiffusionMPNNBinderGeneratorConfig(target_structure=sample_pdb_content, target_chains=["A"])
        )
        gen.assign(_binder_segment(length=5))
        gen.sample()
        assert captured["rfd_inputs"].design_specs[0].contig == "A1-5,/0,5"

    def test_contig_auto_build_multi_target(self, monkeypatch, sample_pdb_content: str) -> None:
        captured: dict[str, Any] = {}
        target_pdb = _multi_chain_pdb(sample_pdb_content, ["A", "B"])
        _patch_tools(monkeypatch, captured, output_chain_ids=["A", "B", "C"], base_pdb=sample_pdb_content)
        gen = RFdiffusionMPNNBinderGenerator(
            RFdiffusionMPNNBinderGeneratorConfig(target_structure=target_pdb, target_chains=["A", "B"])
        )
        gen.assign(_binder_segment(length=5))
        gen.sample()
        assert captured["rfd_inputs"].design_specs[0].contig == "A1-5,/0,B1-5,/0,5"
        assert captured["if_inputs"].inputs[0].chain_ids_to_redesign == ["C"]

    def test_binder_chain_is_last_and_only_redesigned(self, monkeypatch, sample_pdb_content: str) -> None:
        captured: dict[str, Any] = {}
        _patch_tools(monkeypatch, captured, output_chain_ids=["A", "B"], base_pdb=sample_pdb_content)
        gen = RFdiffusionMPNNBinderGenerator(RFdiffusionMPNNBinderGeneratorConfig(target_structure=sample_pdb_content))
        segment = _binder_segment(length=5)
        gen.assign(segment)
        gen.sample()
        assert captured["if_inputs"].inputs[0].chain_ids_to_redesign == ["B"]
        assert segment.proposal_sequences[0].sequence != "AGSVL"
        assert len(segment.proposal_sequences[0].sequence) == 5

    def test_proteinmpnn_is_default_model(self, monkeypatch, sample_pdb_content: str) -> None:
        captured: dict[str, Any] = {}
        _patch_tools(monkeypatch, captured, output_chain_ids=["A", "B"], base_pdb=sample_pdb_content)
        gen = RFdiffusionMPNNBinderGenerator(RFdiffusionMPNNBinderGeneratorConfig(target_structure=sample_pdb_content))
        segment = _binder_segment(length=5)
        gen.assign(segment)
        gen.sample()
        assert captured["if_tool"] == "proteinmpnn"
        assert isinstance(captured["if_config"], ProteinMPNNSampleConfig)
        metadata = segment.proposal_sequences[0]._generator_metadata[KEY]
        assert metadata["perplexity"] == 2.5
        assert metadata["ligand_interface_sequence_recovery"] is None

    def test_ligandmpnn_path_dispatches_and_flows_ligand_metrics(self, monkeypatch, sample_pdb_content: str) -> None:
        captured: dict[str, Any] = {}
        _patch_tools(monkeypatch, captured, output_chain_ids=["A", "B"], base_pdb=sample_pdb_content)
        gen = RFdiffusionMPNNBinderGenerator(
            RFdiffusionMPNNBinderGeneratorConfig(target_structure=sample_pdb_content, inverse_folding="ligandmpnn")
        )
        segment = _binder_segment(length=5)
        gen.assign(segment)
        gen.sample()
        # LigandMPNN is dispatched (not ProteinMPNN) and the binder chain is held to redesign.
        assert captured["if_tool"] == "ligandmpnn"
        assert isinstance(captured["if_config"], LigandMPNNSampleConfig)
        assert captured["if_inputs"].inputs[0].chain_ids_to_redesign == ["B"]
        metadata = segment.proposal_sequences[0]._generator_metadata[KEY]
        assert metadata["sequence_recovery"] == 0.4
        assert metadata["ligand_interface_sequence_recovery"] == 0.6
        assert metadata["perplexity"] is None

    @pytest.mark.parametrize(
        ("model", "config_cls", "recovery"),
        [("esm-if1", ESMIF1SampleConfig, 0.35), ("caliby", CalibySampleConfig, 0.45)],
    )
    def test_esm_if1_and_caliby_design_the_binder_chain(
        self, monkeypatch, sample_pdb_content: str, model: str, config_cls: type, recovery: float
    ) -> None:
        """The binder offers the monomer generators' other two models through the shared dispatch."""
        captured: dict[str, Any] = {}
        _patch_tools(monkeypatch, captured, output_chain_ids=["A", "B"], base_pdb=sample_pdb_content)
        gen = RFdiffusionMPNNBinderGenerator(
            RFdiffusionMPNNBinderGeneratorConfig(target_structure=sample_pdb_content, inverse_folding=model)
        )
        gen._set_program_seed(3)
        segment = _binder_segment(length=5, num_proposals=2)
        gen.assign(segment)
        gen.sample()
        assert captured["if_tool"] == model
        assert isinstance(captured["if_config"], config_cls)
        assert captured["if_config"].seed is not None
        assert [item.chain_ids_to_redesign for item in captured["if_inputs"].inputs] == [["B"]] * 2
        assert [p.sequence for p in segment.proposal_sequences] == ["AAAAA", "CCCCC"]
        assert segment.proposal_sequences[0]._generator_metadata[KEY]["sequence_recovery"] == recovery
        assert f"{model}-sample" in gen._spec.tools_called

    def test_binder_and_monomer_offer_the_same_inverse_folding_models(self) -> None:
        binder = RFdiffusionMPNNBinderGeneratorConfig.model_fields["inverse_folding"].annotation
        monomer = RFdiffusionMPNNMonomerGeneratorConfig.model_fields["inverse_folding"].annotation
        assert binder == monomer

    def test_ligandmpnn_non_protein_target_contig_and_dispatch(self, monkeypatch, sample_pdb_content: str) -> None:
        # The headline capability: a non-protein target chain (chain B stands in for DNA) is held
        # fixed via the auto-built contig and conditions the binder; LigandMPNN is dispatched and
        # only the appended binder chain (C) is redesigned.
        captured: dict[str, Any] = {}
        target_pdb = _multi_chain_pdb(sample_pdb_content, ["A", "B"])
        _patch_tools(monkeypatch, captured, output_chain_ids=["A", "B", "C"], base_pdb=sample_pdb_content)
        gen = RFdiffusionMPNNBinderGenerator(
            RFdiffusionMPNNBinderGeneratorConfig(
                target_structure=target_pdb, target_chains=["A", "B"], inverse_folding="ligandmpnn"
            )
        )
        gen.assign(_binder_segment(length=5))
        gen.sample()
        assert captured["if_tool"] == "ligandmpnn"
        assert captured["rfd_inputs"].design_specs[0].contig == "A1-5,/0,B1-5,/0,5"
        assert captured["if_inputs"].inputs[0].chain_ids_to_redesign == ["C"]

    def test_hotspots_forwarded_and_center_origin(self, monkeypatch, sample_pdb_content: str) -> None:
        captured: dict[str, Any] = {}
        _patch_tools(monkeypatch, captured, output_chain_ids=["A", "B"], base_pdb=sample_pdb_content)
        gen = RFdiffusionMPNNBinderGenerator(
            RFdiffusionMPNNBinderGeneratorConfig(target_structure=sample_pdb_content, hotspots=["A3", "A5"])
        )
        gen.assign(_binder_segment(length=5))
        gen.sample()
        spec = captured["rfd_inputs"].design_specs[0]
        assert spec.select_hotspots == "A3,A5"
        # Origin strategy is derived from hotspots, not configured: hotspots -> centered on epitope.
        assert spec.infer_ori_strategy == "hotspots"

    def test_no_hotspots_leaves_origin_unset(self, monkeypatch, sample_pdb_content: str) -> None:
        captured: dict[str, Any] = {}
        _patch_tools(monkeypatch, captured, output_chain_ids=["A", "B"], base_pdb=sample_pdb_content)
        gen = RFdiffusionMPNNBinderGenerator(RFdiffusionMPNNBinderGeneratorConfig(target_structure=sample_pdb_content))
        gen.assign(_binder_segment(length=5))
        gen.sample()
        spec = captured["rfd_inputs"].design_specs[0]
        assert spec.select_hotspots is None
        assert spec.infer_ori_strategy is None

    def test_num_proposals_drives_backbone_count(self, monkeypatch, sample_pdb_content: str) -> None:
        captured: dict[str, Any] = {}
        _patch_tools(monkeypatch, captured, output_chain_ids=["A", "B"], base_pdb=sample_pdb_content)
        gen = RFdiffusionMPNNBinderGenerator(RFdiffusionMPNNBinderGeneratorConfig(target_structure=sample_pdb_content))
        segment = _binder_segment(length=5, num_proposals=3)
        gen.assign(segment)
        gen.sample()
        # 3 proposals / 1 seq-per-backbone -> 3 backbones designed by the inverse-folding model.
        assert len(captured["if_inputs"].inputs) == 3
        assert captured["if_config"].num_sequences_per_structure == 1
        assert len({seq.sequence for seq in segment.proposal_sequences}) == 3

    def test_sequences_per_backbone_truncates_to_num_proposals(self, monkeypatch, sample_pdb_content: str) -> None:
        captured: dict[str, Any] = {}
        _patch_tools(monkeypatch, captured, output_chain_ids=["A", "B"], base_pdb=sample_pdb_content)
        gen = RFdiffusionMPNNBinderGenerator(
            RFdiffusionMPNNBinderGeneratorConfig(
                target_structure=sample_pdb_content,
                proteinmpnn_config=ProteinMPNNSampleConfig(num_sequences_per_structure=2),
            )
        )
        segment = _binder_segment(length=5, num_proposals=3)
        gen.assign(segment)
        gen.sample()
        # ceil(3 / 2) = 2 backbones x 2 seqs = 4 designs, truncated to the 3 proposals.
        assert len(captured["if_inputs"].inputs) == 2
        assert captured["if_config"].num_sequences_per_structure == 2
        assert all(len(seq.sequence) == 5 for seq in segment.proposal_sequences)
        assert segment.num_proposals == 3

    def test_structure_preserved_after_sample(self, monkeypatch, sample_pdb_content: str) -> None:
        captured: dict[str, Any] = {}
        _patch_tools(monkeypatch, captured, output_chain_ids=["A", "B"], base_pdb=sample_pdb_content)
        gen = RFdiffusionMPNNBinderGenerator(RFdiffusionMPNNBinderGeneratorConfig(target_structure=sample_pdb_content))
        segment = _binder_segment(length=5)
        gen.assign(segment)
        gen.sample()
        proposal = segment.proposal_sequences[0]
        assert proposal.structure is not None
        assert proposal.structure.get_chain_ids() == ["A", "B"]

    def test_metadata_written(self, monkeypatch, sample_pdb_content: str) -> None:
        captured: dict[str, Any] = {}
        _patch_tools(monkeypatch, captured, output_chain_ids=["A", "B"], base_pdb=sample_pdb_content)
        gen = RFdiffusionMPNNBinderGenerator(RFdiffusionMPNNBinderGeneratorConfig(target_structure=sample_pdb_content))
        segment = _binder_segment(length=5)
        gen.assign(segment)
        gen.sample()
        metadata = segment.proposal_sequences[0]._generator_metadata[KEY]
        assert metadata["perplexity"] == 2.5
        assert metadata["sequence_recovery"] == 0.4
        assert metadata["contig"] == "A1-5,/0,5"
        assert metadata["full_complex_sequence"] == f"AGSVL/{segment.proposal_sequences[0].sequence}"

    def test_de_novo_empty_segment_runs(self, monkeypatch, sample_pdb_content: str) -> None:
        captured: dict[str, Any] = {}
        _patch_tools(monkeypatch, captured, output_chain_ids=["A", "B"], base_pdb=sample_pdb_content)
        gen = RFdiffusionMPNNBinderGenerator(RFdiffusionMPNNBinderGeneratorConfig(target_structure=sample_pdb_content))
        segment = _binder_segment(length=5)
        assert not segment.proposals_populated
        gen.assign(segment)
        gen.sample()
        sequence = segment.proposal_sequences[0].sequence
        assert len(sequence) == 5
        assert sequence != "XXXXX"

    def test_no_backbones_raises(self, monkeypatch, sample_pdb_content: str) -> None:
        captured: dict[str, Any] = {}
        _patch_tools(monkeypatch, captured, output_chain_ids=["A", "B"], base_pdb=sample_pdb_content, n_backbones=0)
        gen = RFdiffusionMPNNBinderGenerator(RFdiffusionMPNNBinderGeneratorConfig(target_structure=sample_pdb_content))
        gen.assign(_binder_segment(length=5))
        with pytest.raises(RuntimeError, match="no binder backbones"):
            gen.sample()

    @pytest.mark.parametrize("model", ["proteinmpnn", "ligandmpnn", "esm-if1", "caliby"])
    def test_fewer_designs_than_requested_raises(self, monkeypatch, sample_pdb_content: str, model: str) -> None:
        """The error names the selected model's real config field (``esm_if1_config``, not ``esm-if1_config``)."""
        captured: dict[str, Any] = {}
        _patch_tools(monkeypatch, captured, output_chain_ids=["A", "B"], base_pdb=sample_pdb_content, n_backbones=1)
        gen = RFdiffusionMPNNBinderGenerator(
            RFdiffusionMPNNBinderGeneratorConfig(target_structure=sample_pdb_content, inverse_folding=model)
        )
        gen.assign(_binder_segment(length=5, num_proposals=3))
        config_field = f"{model.replace('-', '_')}_config"
        assert config_field in RFdiffusionMPNNBinderGeneratorConfig.model_fields
        with pytest.raises(RuntimeError, match=rf"fewer than .* Raise {config_field}\.num_sequences_per_structure"):
            gen.sample()

    def test_seed_advances_across_tools(self, monkeypatch, sample_pdb_content: str) -> None:
        captured: dict[str, Any] = {}
        _patch_tools(monkeypatch, captured, output_chain_ids=["A", "B"], base_pdb=sample_pdb_content)
        gen = RFdiffusionMPNNBinderGenerator(RFdiffusionMPNNBinderGeneratorConfig(target_structure=sample_pdb_content))
        gen._set_program_seed(123)
        gen.assign(_binder_segment(length=5))
        gen.sample()
        rfd_seed = captured["rfd_config"].seed
        if_seed = captured["if_config"].seed
        assert isinstance(rfd_seed, int)
        assert isinstance(if_seed, int)
        assert rfd_seed != if_seed


class TestRFD4Backend:
    """``backbone_model="rfd4"`` swaps the backbone tool; the MPNN step is shared."""

    def test_rfd4_spec_and_backbones_reach_mpnn(self, monkeypatch, sample_pdb_content: str) -> None:
        captured: dict[str, Any] = {}
        _patch_tools(monkeypatch, captured, output_chain_ids=["A", "B"], base_pdb=sample_pdb_content)
        module = import_module("proto_language.generator.rfdiffusion_mpnn_binder_generator")
        monkeypatch.setattr(module, "run_rfdiffusion3", lambda **_: pytest.fail("RFdiffusion3 must not run"))
        backbone = Structure(structure=_multi_chain_pdb(sample_pdb_content, ["A", "B"]))

        def fake_rfd4(*, inputs, config):
            captured["rfd4_inputs"], captured["rfd4_config"] = inputs, config
            designs = [SimpleNamespace(structure=backbone) for _ in range(config.num_replicates)]
            return SimpleNamespace(designed_structures=[designs])

        monkeypatch.setattr(module, "run_rfd4_design", fake_rfd4)
        gen = RFdiffusionMPNNBinderGenerator(
            RFdiffusionMPNNBinderGeneratorConfig(
                target_structure=sample_pdb_content,
                hotspots=["A3"],
                backbone_model="rfd4",
                proteinmpnn_config=ProteinMPNNSampleConfig(num_sequences_per_structure=2),
            )
        )
        gen.assign(_binder_segment(length=5, num_proposals=3))
        gen.sample()

        spec = captured["rfd4_inputs"].design_specs[0]
        assert spec.contig.endswith(",/0,5")
        assert spec.hotspots == ["sel('A/*/3')"]
        assert captured["rfd4_config"].num_replicates == 2
        assert captured["if_tool"] == "proteinmpnn"
        if_inputs = captured["if_inputs"].inputs
        assert len(if_inputs) == 2
        assert all(i.structure is backbone and i.chain_ids_to_redesign == ["B"] for i in if_inputs)
        assert len({p.sequence for p in gen.segment.proposal_sequences}) == 3

    @pytest.mark.parametrize(
        ("target_chains", "output_chain_ids"),
        [(["A"], ["A", "B"]), (["A", "B"], ["A", "B", "C"])],
    )
    def test_rfd4_spec_conditions_target_geometry_and_sequence(
        self, monkeypatch, sample_pdb_content: str, target_chains: list[str], output_chain_ids: list[str]
    ) -> None:
        # An RFD4 contig only places the target residues; without conditions RFD4 generates the
        # target's coordinates and sequence from scratch. Upstream's binder default gives it the
        # target backbone as one rigid group (shared by every target chain) and the target sequence.
        captured = _patch_rfd4(monkeypatch, sample_pdb_content, output_chain_ids)
        gen = RFdiffusionMPNNBinderGenerator(
            RFdiffusionMPNNBinderGeneratorConfig(
                target_structure=_multi_chain_pdb(sample_pdb_content, target_chains),
                target_chains=target_chains,
                backbone_model="rfd4",
            )
        )
        gen.assign(_binder_segment(length=5))
        gen.sample()

        spec = captured["rfd4_inputs"].design_specs[0]
        assert spec.rigid_groups == {
            1: [f"sel('{chain}/*/*/[N,CA,C,O]') and not has_nan_coord()" for chain in target_chains]
        }
        assert spec.known_sequence == [f"sel('{chain}')" for chain in target_chains]
        assert spec.fixed_coordinates is None
        assert spec.hotspots is None

    def test_rfd4_rejects_non_protein_target_chain(self, monkeypatch, sample_pdb_content: str) -> None:
        # The rigid group selects protein backbone atoms, so a DNA chain would be left free.
        _patch_rfd4(monkeypatch, sample_pdb_content, ["A", "B", "C"])
        protein = "\n".join(line for line in sample_pdb_content.splitlines() if line.startswith("ATOM"))
        dna = "\n".join(
            [
                "ATOM    901  P    DA B   1      10.000   0.000   0.000  1.00 90.00           P  ",
                "ATOM    902  P    DT B   2      13.800   0.000   0.000  1.00 90.00           P  ",
            ]
        )
        gen = RFdiffusionMPNNBinderGenerator(
            RFdiffusionMPNNBinderGeneratorConfig(
                target_structure=f"{protein}\n{dna}\nEND\n", target_chains=["A", "B"], backbone_model="rfd4"
            )
        )
        gen.assign(_binder_segment(length=5))
        with pytest.raises(ValueError, match="protein target chains only"):
            gen.sample()
