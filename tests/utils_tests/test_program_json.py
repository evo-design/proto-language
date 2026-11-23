"""tests/utils_tests/test_program_json.py."""

import json
from pathlib import Path
from typing import Any

import pytest
from proto_tools.tools.database_retrieval.ncbi.shared_data_models import NCBIFetchConfig
from pydantic import BaseModel

from proto_language.constraint import ConstraintRegistry, gc_content_constraint
from proto_language.core import Constraint, ConstraintOutput, Construct, Program, Segment
from proto_language.generator import GeneratorRegistry
from proto_language.optimizer import OptimizerRegistry
from proto_language.utils.program_json import config_json, parse_program, serialize_program

EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "examples" / "jsons"
_REGISTRIES = {"constraint": ConstraintRegistry, "generator": GeneratorRegistry, "optimizer": OptimizerRegistry}


def _program(*constraints: Constraint, fixed: Segment, variable: Segment) -> Program:
    generator = GeneratorRegistry.create(key="random-nucleotide", config_dict={})
    generator.assign(variable)
    spec = OptimizerRegistry.get("mcmc")
    optimizer = spec.optimizer_class(
        constructs=[Construct([fixed, variable], label="operator")],
        generators=[generator],
        constraints=list(constraints),
        config=spec.config_model(num_steps=2),
    )
    return Program(optimizers=[optimizer], num_results=1, seed=11)


def _segments() -> tuple[Segment, Segment]:
    return Segment(sequence="ATGCATGC", sequence_type="dna", label="fixed"), Segment(length=12, sequence_type="dna")


def test_serialize_program_writes_the_parser_format_with_seed():
    """Constructs, segments by id, and each component by key with its full config; seed included."""
    fixed, variable = _segments()
    weighted = ConstraintRegistry.create(
        key="gc-content", segments=[variable], config_dict={"min_gc": 40.0, "max_gc": 60.0}, weight=2.0
    )
    filtered = ConstraintRegistry.create(
        key="gc-content",
        segments=[fixed],
        config_dict={"min_gc": 30.0, "max_gc": 70.0},
        label="gc-filter",
        threshold=0.5,
    )
    data = serialize_program(_program(weighted, filtered, fixed=fixed, variable=variable))

    assert data["seed"] == 11 and data["num_results"] == 1
    assert data["constructs"] == [
        {
            "type": "DNA",
            "label": "operator",
            "segments": [
                {"id": "construct0-segment0", "label": "fixed", "sequence": "ATGCATGC"},
                {"id": "construct0-segment1", "label": "segment_1", "length": 12},  # Construct labels it
            ],
        }
    ]
    (stage,) = data["optimization_stages"]
    assert stage["optimizer"]["method"] == "mcmc"
    assert stage["optimizer"]["config"]["num_steps"] == 2
    assert stage["generators"][0]["key"] == "random-nucleotide"
    assert stage["generators"][0]["targets"] == ["construct0-segment1"]
    first, second = stage["constraints"]
    assert first["key"] == "gc-content" and first["weight"] == 2.0 and "threshold" not in first
    assert first["config"]["min_gc"] == 40.0
    assert second["label"] == "gc-filter" and second["threshold"] == 0.5 and "weight" not in second
    assert second["targets"] == ["construct0-segment0"]
    json.dumps(data)


def test_config_json_includes_defaults():
    """Every field is written, defaults included, so the file states how each component was configured."""
    spec = ConstraintRegistry.get("protein-dna-ipsae")
    data = config_json(spec.config_model())
    assert data["structure_tool"] == "alphafold3", "a default the user never set is still recorded"


class _Holder(BaseModel):
    single: NCBIFetchConfig
    several: list[NCBIFetchConfig]
    by_name: dict[str, NCBIFetchConfig]


def test_config_json_omits_credentials_from_env_at_every_depth(monkeypatch: pytest.MonkeyPatch):
    """Credentials fall back to the environment, so a plain dump would copy secrets; they are dropped."""
    monkeypatch.setenv("NCBI_API_KEY", "secret-key-123")
    holder = _Holder(single=NCBIFetchConfig(), several=[NCBIFetchConfig()], by_name={"a": NCBIFetchConfig()})
    assert "secret-key-123" in json.dumps(holder.model_dump(mode="json")), "control: a plain dump leaks it"

    data = config_json(holder)

    assert "secret-key-123" not in json.dumps(data)
    for config in (data["single"], data["several"][0], data["by_name"]["a"]):
        assert "ncbi_api_key" not in config
        assert set(NCBIFetchConfig.model_fields) - {"ncbi_api_key", "ncbi_email"} <= set(config)


def _unregistered_scorer(input_sequences: list[tuple[Any, ...]], config: Any) -> list[ConstraintOutput]:
    return [ConstraintOutput(score=0.0) for _ in input_sequences]


def test_unregistered_component_raises_when_strict_and_is_named_otherwise():
    """An ad-hoc constraint has no key: strict refuses it, the export records its function instead."""
    fixed, variable = _segments()
    adhoc = Constraint(inputs=[variable], function=_unregistered_scorer, function_config={"k": 1})
    registered = Constraint(
        inputs=[variable], function=gc_content_constraint, function_config={"min_gc": 30.0, "max_gc": 70.0}
    )
    program = _program(adhoc, registered, fixed=fixed, variable=variable)

    with pytest.raises(ValueError, match="not registered"):
        serialize_program(program)
    first, second = serialize_program(program, strict=False)["optimization_stages"][0]["constraints"]
    assert first["key"] is None
    assert first["function"].endswith("test_program_json._unregistered_scorer")
    assert first["config"] == {"k": 1}
    assert second["key"] == "gc-content", "a function-built constraint of a registered function keeps its key"


# ── parse_program ────────────────────────────────────────────────────────────


def _validated(kind: str, key: str, config: dict[str, Any]) -> dict[str, Any]:
    return dict(_REGISTRIES[kind].get(key).config_model(**config).model_dump(mode="json"))


@pytest.mark.parametrize("path", sorted(EXAMPLES_DIR.glob("*.json")), ids=lambda p: p.stem)
def test_example_programs_parse_and_round_trip(path: Path):
    """Each example builds, re-parsing its serialization is stable, and no stated setting is lost.

    Configs are compared as validated models, since validators canonicalize shorthand (a structure
    path becomes its contents). Building an optimizer fills settings left unset (``num_results``,
    derived seeds), so for optimizers only the stated settings are compared.
    """
    source = json.loads(path.read_text())
    written = serialize_program(parse_program(source).program)
    assert serialize_program(parse_program(json.loads(json.dumps(written))).program) == written

    for stage_in, stage_out in zip(source["optimization_stages"], written["optimization_stages"], strict=True):
        method = stage_in["optimizer"]["method"]
        stated = _validated("optimizer", method, stage_in["optimizer"]["config"])
        effective = _validated("optimizer", method, stage_out["optimizer"]["config"])
        assert {k: v for k, v in stated.items() if v is not None}.items() <= effective.items(), method
        for kind in ("generator", "constraint"):
            for entry_in, entry_out in zip(stage_in[f"{kind}s"], stage_out[f"{kind}s"], strict=True):
                key = entry_in["key"]
                assert _validated(kind, key, entry_in.get("config", {})) == _validated(kind, key, entry_out["config"])
        for entry_in, entry_out in zip(stage_in["constraints"], stage_out["constraints"], strict=True):
            assert entry_out.get("threshold") == entry_in.get("threshold")
            stated_weight = entry_in.get("weight")
            assert entry_out.get("weight", 1.0) == (1.0 if stated_weight is None else stated_weight)


def _toy() -> dict[str, Any]:
    return dict(json.loads((EXAMPLES_DIR / "toy.json").read_text()))


def _stage(data: dict[str, Any]) -> Any:
    return data["optimization_stages"][0]


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        pytest.param(
            lambda d: d.update(constructs=[]), "Missing or empty required field: constructs", id="no-constructs"
        ),
        pytest.param(
            lambda d: d.pop("num_results"), "Missing or empty required field: num_results", id="no-num-results"
        ),
        pytest.param(lambda d: d["constructs"][0].pop("type"), "Construct 0 must have 'type' field", id="no-type"),
        pytest.param(
            lambda d: d["constructs"][0].update(type="peptide"), "Invalid construct type: peptide", id="bad-type"
        ),
        pytest.param(lambda d: d["constructs"][0]["segments"][0].pop("id"), "segment 0 must have 'id'", id="no-id"),
        pytest.param(
            lambda d: d["constructs"][0]["segments"].append(dict(d["constructs"][0]["segments"][0])),
            "Duplicate segment id",
            id="duplicate-id",
        ),
        pytest.param(
            lambda d: _stage(d)["constraints"][0].update(targets=["nope"]),
            "Target segment 'nope' not found",
            id="unknown-target",
        ),
        pytest.param(
            lambda d: _stage(d)["constraints"][0].update(targets="nope"), "'targets' must be a list", id="str-targets"
        ),
        pytest.param(
            lambda d: _stage(d)["generators"][0].update(targets=[]), "must target at least one segment", id="no-targets"
        ),
        pytest.param(
            lambda d: _stage(d)["optimizer"].update(method="annealing"), "Unknown optimization method", id="bad-method"
        ),
        pytest.param(lambda d: _stage(d)["optimizer"].update(method=3), "'method' must be a str", id="int-method"),
        pytest.param(lambda d: _stage(d).pop("constraints"), "must have 'constraints' field", id="no-constraints"),
    ],
)
def test_parse_program_rejects_malformed_programs(mutate: Any, message: str):
    """Each structural problem raises ``ValueError`` naming it (the unmutated toy program parses)."""
    assert parse_program(_toy()).program.num_results == 1, "control: the toy program is valid"
    data = _toy()
    mutate(data)
    with pytest.raises(ValueError, match=message):
        parse_program(data)


def test_parse_program_warns_when_a_generator_ties_segments():
    """A generator targeting two segments makes them share one sequence, which the parser flags."""
    data = _toy()
    segment = data["constructs"][0]["segments"][0]
    data["constructs"][0]["segments"].append({**segment, "id": "second", "label": "second segment"})
    _stage(data)["generators"][0]["targets"].append("second")
    (warning,) = parse_program(data).warnings
    assert "ties 2 segments" in warning
