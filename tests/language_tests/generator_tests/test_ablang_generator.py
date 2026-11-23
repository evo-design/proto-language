"""Tests for the AbLang antibody masked-LM generator (tool calls mocked)."""

import copy
from importlib import import_module
from types import SimpleNamespace

import pytest
from proto_tools.transforms.masking import RandomMaskingStrategy

from proto_language.core import GeneratorInputType, Segment
from proto_language.generator import AbLangGenerator, AbLangGeneratorConfig
from proto_language.generator.generator_registry import GeneratorRegistry

_MODULE = import_module("proto_language.generator.ablang_generator")
# VH/VL from proto-tools tests/masked_models_tests/test_ablang.py (VH_SEQ, VL_SEQ).
_VH = "AVKLVQAGGGVVQPGRSLRLSCIASGFTFSNYGMHWVRQAPGKGLEWVAVIWYNGSRTYYGDSVKGRFTISRDNSKRTLYMQMNSLRTEDTAVYYCARDPDILTAFSFDYWGQGVLVTVSS"
_VL = "SYELTQPPSVSVSPGQTARITCSANALPNQYAYWYQQKPGRAPVMVIYKDTQRPSGIPQRFSSSTSGTTVTLTISGVQAEDEADYYCQAWDNSASIFGGGTKLTVLG"
_LINKER = "GGGGS" * 3
_SCFV = _VH + _LINKER + _VL
_HEAVY_SLICE = (0, len(_VH))
_LIGHT_SLICE = (len(_VH) + len(_LINKER), len(_SCFV))


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list:
    """Fake ablang-sample that restores every '_' as 'W', joining paired chains with '|'."""
    recorded: list = []

    def fake_run(inputs, config):
        recorded.append(SimpleNamespace(inputs=inputs, config=config))
        restored = []
        for antibody in inputs.antibodies:
            chains = [c.replace("_", "W") for c in (antibody.heavy_chain, antibody.light_chain) if c is not None]
            restored.append("|".join(chains))
        return SimpleNamespace(sequences=restored)

    monkeypatch.setattr(_MODULE, "run_ablang_sample", fake_run)
    return recorded


def _segment(sequence: str, num_proposals: int = 1) -> Segment:
    segment = Segment(sequence=sequence, sequence_type="protein")
    segment.proposal_sequences = [copy.deepcopy(segment.original_sequence) for _ in range(num_proposals)]
    return segment


class TestHeavyOnly:
    def test_masks_then_refills_each_proposal(self, calls: list) -> None:
        gen = AbLangGenerator(
            AbLangGeneratorConfig(masking_strategy=RandomMaskingStrategy(num_mutations=4), temperature=0.5)
        )
        segment = _segment(_VH, num_proposals=3)
        gen.assign(segment)
        gen.sample()

        (call,) = calls
        assert len(call.inputs.antibodies) == 3
        for antibody in call.inputs.antibodies:
            assert antibody.light_chain is None
            assert antibody.heavy_chain.count("_") == 4
        assert call.config.temperature == 0.5
        for proposal, antibody in zip(segment.proposal_sequences, call.inputs.antibodies, strict=True):
            assert len(proposal.sequence) == len(_VH)
            assert proposal.sequence == antibody.heavy_chain.replace("_", "W")

    def test_one_seed_drives_both_mask_and_tool(self, calls: list) -> None:
        def masked_inputs(program_seed: int) -> tuple:
            gen = AbLangGenerator(AbLangGeneratorConfig(masking_strategy=RandomMaskingStrategy(num_mutations=10)))
            gen.assign(_segment(_VH))
            gen._set_program_seed(program_seed)
            gen.sample()
            return calls[-1].inputs.antibodies[0].heavy_chain, calls[-1].config.seed

        first, again, other = masked_inputs(1), masked_inputs(1), masked_inputs(2)
        assert first == again
        assert first[1] is not None
        assert first[0] != other[0]

    def test_length_changing_restore_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(_MODULE, "run_ablang_sample", lambda inputs, config: SimpleNamespace(sequences=["EVQ"]))
        gen = AbLangGenerator(AbLangGeneratorConfig())
        gen.assign(_segment(_VH))
        with pytest.raises(ValueError, match="length-preserving"):
            gen.sample()


class TestPaired:
    def _generator(self, **strategy) -> AbLangGenerator:
        return AbLangGenerator(
            AbLangGeneratorConfig(
                masking_strategy=RandomMaskingStrategy(**strategy),
                heavy_slice=_HEAVY_SLICE,
                light_slice=_LIGHT_SLICE,
            )
        )

    def test_samples_vh_and_vl_together_and_never_masks_the_linker(self, calls: list) -> None:
        # As many mutations as chain residues: every one must land in VH or VL, none in the linker.
        gen = self._generator(num_mutations=len(_VH) + len(_VL))
        segment = _segment(_SCFV)
        gen.assign(segment)
        gen.sample()

        (antibody,) = calls[0].inputs.antibodies
        assert antibody.heavy_chain == "_" * len(_VH)
        assert antibody.light_chain == "_" * len(_VL)
        assert segment.proposal_sequences[0].sequence == "W" * len(_VH) + _LINKER + "W" * len(_VL)

    def test_user_fixed_positions_survive_the_linker_pin(self, calls: list) -> None:
        gen = self._generator(mask_fraction=1.0, fixed_positions=[1, len(_SCFV)])
        segment = _segment(_SCFV)
        gen.assign(segment)
        gen.sample()

        result = segment.proposal_sequences[0].sequence
        assert result[0] == _VH[0]
        assert result[-1] == _VL[-1]
        assert result[_HEAVY_SLICE[1] : _LIGHT_SLICE[0]] == _LINKER

    def test_slice_past_segment_end_raises_on_assign(self) -> None:
        gen = self._generator()
        with pytest.raises(ValueError, match="extend past segment"):
            gen.assign(Segment(sequence=_VH, sequence_type="protein"))

    def test_slices_must_be_set_together(self) -> None:
        with pytest.raises(ValueError, match="must be set together"):
            AbLangGeneratorConfig(heavy_slice=(0, 10))

    def test_overlapping_slices_rejected(self) -> None:
        with pytest.raises(ValueError, match="overlaps"):
            AbLangGeneratorConfig(heavy_slice=(0, 10), light_slice=(5, 20))


class TestRegistry:
    def test_registration(self) -> None:
        spec = GeneratorRegistry.get("ablang")
        assert spec.generator_class is AbLangGenerator
        assert spec.tools_called == ["ablang-sample"]
        assert AbLangGenerator.input_type == GeneratorInputType.STARTING_SEQUENCE

    def test_rejects_dna_segment(self) -> None:
        gen = AbLangGenerator(AbLangGeneratorConfig())
        with pytest.raises(ValueError, match="does not support sequence type"):
            gen.assign(Segment(sequence="ATGC", sequence_type="dna"))


@pytest.mark.uses_gpu
def test_ablang_refills_heavy_chain() -> None:
    gen = AbLangGenerator(AbLangGeneratorConfig(masking_strategy=RandomMaskingStrategy(num_mutations=5)))
    segment = _segment(_VH, num_proposals=2)
    gen.assign(segment)
    gen.sample()
    for proposal in segment.proposal_sequences:
        assert len(proposal.sequence) == len(_VH)
        assert sum(a != b for a, b in zip(proposal.sequence, _VH, strict=True)) <= 5
