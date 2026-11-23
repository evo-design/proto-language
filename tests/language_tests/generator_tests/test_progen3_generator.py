"""Tests for the ProGen3 autoregressive protein generator (tool calls mocked)."""

import copy
from importlib import import_module
from types import SimpleNamespace

import pytest

from proto_language.core import GeneratorInputType, Segment
from proto_language.generator import ProGen3Generator, ProGen3GeneratorConfig
from proto_language.generator.generator_registry import GeneratorRegistry

_MODULE = import_module("proto_language.generator.progen3_generator")


@pytest.fixture
def captured(monkeypatch: pytest.MonkeyPatch) -> list:
    """Replace progen3-sample with a fake that records its calls and pads each prompt with 'A'."""
    calls: list = []

    def fake_run(inputs, config):
        calls.append(SimpleNamespace(inputs=inputs, config=config))
        return SimpleNamespace(sequences=[prompt + "A" * config.max_new_tokens for prompt in inputs.prompts])

    monkeypatch.setattr(_MODULE, "run_progen3_sample", fake_run)
    return calls


def _segment(length: int, num_proposals: int = 1) -> Segment:
    segment = Segment(length=length, sequence_type="protein")
    segment.proposal_sequences = [copy.deepcopy(segment.original_sequence) for _ in range(num_proposals)]
    return segment


class TestSample:
    def test_fills_segment_and_forwards_config(self, captured: list) -> None:
        gen = ProGen3Generator(
            ProGen3GeneratorConfig(prompts="MKTL", direction="reverse", min_new_tokens=5, temperature=0.7)
        )
        segment = _segment(length=20, num_proposals=3)
        gen.assign(segment)
        gen.sample()

        (call,) = captured
        assert call.inputs.prompts == ["MKTL"] * 3  # one prompt replicated per proposal
        assert call.config.max_new_tokens == 16  # segment length minus prompt length
        assert call.config.min_new_tokens == 5
        assert call.config.direction == "reverse"
        assert call.config.temperature == 0.7
        assert call.config.model_checkpoint == "progen3-762m"
        assert [p.sequence for p in segment.proposal_sequences] == ["MKTL" + "A" * 16] * 3

    @pytest.mark.parametrize(
        ("direction", "prepend_prompt", "returned", "expected"),
        [
            ("forward", True, "MKTL" + "A" * 6 + "WW", "MKTL" + "A" * 6),
            ("reverse", True, "WW" + "A" * 6 + "MKTL", "A" * 6 + "MKTL"),
            ("forward", False, "A" * 10 + "WW", "A" * 10),
            ("reverse", False, "WW" + "A" * 10, "A" * 10),
        ],
    )
    def test_trims_the_two_terminator_slots_from_an_unterminated_generation(
        self, monkeypatch: pytest.MonkeyPatch, direction: str, prepend_prompt: bool, returned: str, expected: str
    ) -> None:
        """progen3-sample can return max_new_tokens + 2 residues; the far (growing) end is cut."""
        monkeypatch.setattr(_MODULE, "run_progen3_sample", lambda inputs, config: SimpleNamespace(sequences=[returned]))
        gen = ProGen3Generator(
            ProGen3GeneratorConfig(prompts="MKTL", direction=direction, prepend_prompt=prepend_prompt)
        )
        segment = _segment(length=10)
        gen.assign(segment)
        gen.sample()
        assert segment.proposal_sequences[0].sequence == expected

    def test_without_prepend_prompt_generates_the_whole_segment(self, captured: list) -> None:
        gen = ProGen3Generator(ProGen3GeneratorConfig(prompts="MKTL", prepend_prompt=False))
        gen.assign(_segment(length=20))
        gen.sample()
        assert captured[0].config.max_new_tokens == 20
        assert captured[0].config.prepend_prompt is False

    def test_cycling_prompts_override_config(self, captured: list) -> None:
        gen = ProGen3Generator(ProGen3GeneratorConfig(prompts="MKTL"))
        gen.assign(_segment(length=10, num_proposals=2))
        gen.sample(["GGG", "PPP"])
        assert captured[0].inputs.prompts == ["GGG", "PPP"]
        assert captured[0].config.max_new_tokens == 7

    def test_beam_search_overrides_replace_the_segment_budget(self, captured: list) -> None:
        gen = ProGen3Generator(ProGen3GeneratorConfig(prompts="MKTL"))
        gen.assign(_segment(length=40, num_proposals=2))
        gen.sample(prompts=["MKTLAAAA", "MKTLCCCC"], prepend_prompt=False, max_new_tokens=10, old_kv_cache=None)
        assert captured[0].config.max_new_tokens == 10
        assert captured[0].config.prepend_prompt is False

    def test_kv_cache_is_refused(self, captured: list) -> None:
        gen = ProGen3Generator(ProGen3GeneratorConfig(prompts="MKTL"))
        gen.assign(_segment(length=40))
        with pytest.raises(ValueError, match="does not support KV caching"):
            gen.sample(old_kv_cache=object())

    def test_seed_follows_program_seed(self, captured: list) -> None:
        def seeds_for(program_seed: int) -> list:
            gen = ProGen3Generator(ProGen3GeneratorConfig(prompts="MKTL"))
            gen.assign(_segment(length=10))
            gen._set_program_seed(program_seed)
            gen.sample()
            gen.sample()
            return [call.config.seed for call in captured[-2:]]

        first, again, other = seeds_for(1), seeds_for(1), seeds_for(2)
        assert first == again
        assert first[0] != first[1]  # each call draws the next seed
        assert first != other

    def test_min_new_tokens_beyond_budget_raises(self, captured: list) -> None:
        gen = ProGen3Generator(ProGen3GeneratorConfig(prompts="MKTL", min_new_tokens=17))
        gen.assign(_segment(length=20))
        with pytest.raises(ValueError, match=r"min_new_tokens \(17\) exceeds the 16 new residues"):
            gen.sample()
        assert not captured

    def test_prompt_filling_segment_raises(self, captured: list) -> None:
        gen = ProGen3Generator(ProGen3GeneratorConfig(prompts="MKTL"))
        gen.assign(_segment(length=4))
        with pytest.raises(ValueError, match=r"Prompt length.*must be less than.*segment length"):
            gen.sample()

    def test_prompt_count_mismatch_raises(self, captured: list) -> None:
        gen = ProGen3Generator(ProGen3GeneratorConfig(prompts=["MKTL", "EVQL", "AAAA"]))
        gen.assign(_segment(length=20, num_proposals=2))
        with pytest.raises(ValueError, match="Expected 1 or 2 prompts"):
            gen.sample()


class TestConfigAndRegistry:
    @pytest.mark.parametrize("prompt", ["1MKTL", "MKTL2"])
    def test_rejects_progen2_direction_tokens(self, prompt: str) -> None:
        with pytest.raises(ValueError, match="plain residues"):
            ProGen3GeneratorConfig(prompts=prompt)

    def test_rejects_different_length_prompts(self) -> None:
        with pytest.raises(ValueError, match="same length"):
            ProGen3GeneratorConfig(prompts=["MKTL", "MK"])

    def test_registration(self) -> None:
        spec = GeneratorRegistry.get("progen3")
        assert spec.generator_class is ProGen3Generator
        assert spec.tools_called == ["progen3-sample"]
        assert ProGen3Generator.input_type == GeneratorInputType.PROMPT

    @pytest.mark.parametrize("seq_type", ["dna", "rna"])
    def test_rejects_non_protein_segment(self, seq_type: str) -> None:
        gen = ProGen3Generator(ProGen3GeneratorConfig(prompts="MKTL"))
        with pytest.raises(ValueError, match="does not support sequence type"):
            gen.assign(Segment(length=20, sequence_type=seq_type))


@pytest.mark.uses_gpu
def test_progen3_samples_protein() -> None:
    gen = ProGen3Generator(ProGen3GeneratorConfig(prompts="MKTL", model_checkpoint="progen3-112m"))
    segment = _segment(length=40, num_proposals=2)
    gen.assign(segment)
    gen.sample()
    for proposal in segment.proposal_sequences:
        assert proposal.sequence.startswith("MKTL")
        assert 4 < len(proposal.sequence) <= 40
