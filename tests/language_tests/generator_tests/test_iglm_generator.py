"""Tests for the IgLM antibody generators: full-length sampling and span infilling (tool calls mocked)."""

import copy
from importlib import import_module
from types import SimpleNamespace

import pytest

from proto_language.core import GeneratorInputType, Segment
from proto_language.generator import (
    IgLMGenerator,
    IgLMGeneratorConfig,
    IgLMInfillGenerator,
    IgLMInfillGeneratorConfig,
)
from proto_language.generator.generator_registry import GeneratorRegistry

_MODULE = import_module("proto_language.generator.iglm_generator")
# 1JPT heavy chain; residues 99-106 are its CDR H3 (DTAAYFDY). Source: proto-tools iglm_infill.example_input.
_HEAVY = (
    "EVQLVESGGGLVQPGGSLRLSCAASGFNIKEYYMHWVRQAPGKGLEWVGLIDPEQGNTIYDPKFQDRATIS"
    "ADNSKNTAYLQMNSLRAEDTAVYYCARDTAAYFDYWGQGTLVTVS"
)
_PREFIX, _SUFFIX = _HEAVY[:98], _HEAVY[106:]


def _segment(num_proposals: int, **kwargs) -> Segment:
    segment = Segment(sequence_type="protein", **kwargs)
    segment.proposal_sequences = [copy.deepcopy(segment.original_sequence) for _ in range(num_proposals)]
    return segment


class TestIgLMGenerator:
    def test_one_chain_per_proposal_under_the_configured_conditioning(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls: list = []

        def fake_run(inputs, config):
            calls.append(SimpleNamespace(inputs=inputs, config=config))
            return SimpleNamespace(
                results=[SimpleNamespace(sequences=[f"{p}LVESG{i}"]) for i, p in enumerate(inputs.prompts)]
            )

        monkeypatch.setattr(_MODULE, "run_iglm_sample", fake_run)
        gen = IgLMGenerator(IgLMGeneratorConfig(prompts="QVQ", chain="heavy", species="camel", temperature=0.8))
        segment = _segment(num_proposals=3, length=110)
        gen.assign(segment)
        gen.sample()

        (call,) = calls
        assert call.inputs.prompts == ["QVQ"] * 3
        assert call.inputs.chains == ["heavy"] * 3
        assert call.inputs.species == ["camel"] * 3
        assert call.config.num_sequences_per_input == 1
        assert call.config.temperature == 0.8
        assert call.config.max_length == 150  # proto-tools IGLM_DEFAULT_MAX_LENGTH
        assert [p.sequence for p in segment.proposal_sequences] == ["QVQLVESG0", "QVQLVESG1", "QVQLVESG2"]

    def test_default_prompt_generates_from_conditioning_alone(self) -> None:
        assert IgLMGeneratorConfig().prompts == [""]

    def test_registration(self) -> None:
        spec = GeneratorRegistry.get("iglm")
        assert spec.generator_class is IgLMGenerator
        assert spec.tools_called == ["iglm-sample"]
        assert IgLMGenerator.input_type == GeneratorInputType.PROMPT


@pytest.fixture
def infill_calls(monkeypatch: pytest.MonkeyPatch) -> list:
    """Fake iglm-infill that writes one more residue than the span it is given ('W' * (len + 1))."""
    calls: list = []

    def fake_run(inputs, config):
        calls.append(SimpleNamespace(inputs=inputs, config=config))
        results = []
        for sequence, span in zip(inputs.sequences, inputs.spans, strict=True):
            written = "W" * (span.end - span.start + 2)
            results.append(
                SimpleNamespace(
                    sequences=[sequence[: span.start - 1] + written + sequence[span.end :]],
                    infilled_residues=[written],
                    spans=[SimpleNamespace(start=span.start, end=span.start + len(written) - 1)],
                )
            )
        return SimpleNamespace(results=results)

    monkeypatch.setattr(_MODULE, "run_iglm_infill", fake_run)
    return calls


def _infill_generator() -> IgLMInfillGenerator:
    return IgLMInfillGenerator(IgLMInfillGeneratorConfig(span={"start": 99, "end": 106}, species="mouse"))


class TestIgLMInfillGenerator:
    def test_redesigns_the_span_and_records_where_it_sits(self, infill_calls: list) -> None:
        gen = _infill_generator()
        segment = _segment(num_proposals=2, sequence=_HEAVY)
        gen.assign(segment)
        gen.sample()

        (call,) = infill_calls
        assert [(s.start, s.end) for s in call.inputs.spans] == [(99, 106)] * 2
        assert call.inputs.species == ["mouse"] * 2
        assert call.config.num_sequences_per_input == 1
        for proposal in segment.proposal_sequences:
            assert proposal.sequence == _PREFIX + "W" * 9 + _SUFFIX
            assert proposal._generator_metadata["iglm-infill"] == {"infilled_residues": "W" * 9, "span": (99, 107)}

    def test_span_follows_a_proposal_whose_length_changed(self, infill_calls: list) -> None:
        """The second call must re-design the 9 residues written last time, not residues 99-106."""
        gen = _infill_generator()
        segment = _segment(num_proposals=1, sequence=_HEAVY)
        gen.assign(segment)
        gen.sample()
        gen.sample()

        assert (infill_calls[1].inputs.spans[0].start, infill_calls[1].inputs.spans[0].end) == (99, 107)
        assert segment.proposal_sequences[0].sequence == _PREFIX + "W" * 10 + _SUFFIX

    def test_span_past_segment_end_raises_on_assign(self) -> None:
        gen = IgLMInfillGenerator(IgLMInfillGeneratorConfig(span={"start": 5, "end": 30}))
        with pytest.raises(ValueError, match="ends past segment"):
            gen.assign(Segment(sequence="EVQLVESGGG", sequence_type="protein"))

    def test_proposal_too_short_for_the_flanks_raises(self, infill_calls: list) -> None:
        gen = _infill_generator()
        segment = _segment(num_proposals=1, sequence=_HEAVY)
        gen.assign(segment)
        segment.proposal_sequences[0].sequence = _HEAVY[:100]  # shortened by something else
        with pytest.raises(ValueError, match="too short for a span starting at 99"):
            gen.sample()
        assert not infill_calls

    def test_span_order_is_validated(self) -> None:
        with pytest.raises(ValueError, match="must be >= start"):
            IgLMInfillGeneratorConfig(span={"start": 10, "end": 5})

    def test_registration(self) -> None:
        spec = GeneratorRegistry.get("iglm-infill")
        assert spec.generator_class is IgLMInfillGenerator
        assert spec.tools_called == ["iglm-infill"]
        assert IgLMInfillGenerator.input_type == GeneratorInputType.STARTING_SEQUENCE


@pytest.mark.uses_gpu
def test_iglm_generators_produce_heavy_chains() -> None:
    gen = IgLMGenerator(IgLMGeneratorConfig(prompts="EVQ", model_checkpoint="IgLM-S"))
    segment = _segment(num_proposals=2, length=100)
    gen.assign(segment)
    gen.sample()
    assert all(p.sequence.startswith("EVQ") for p in segment.proposal_sequences)

    infill = IgLMInfillGenerator(IgLMInfillGeneratorConfig(span={"start": 99, "end": 106}, model_checkpoint="IgLM-S"))
    segment = _segment(num_proposals=2, sequence=_HEAVY)
    infill.assign(segment)
    infill.sample()
    for proposal in segment.proposal_sequences:
        assert proposal.sequence.startswith(_PREFIX)
        assert proposal.sequence.endswith(_SUFFIX)
