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
from proto_language.utils.program_json import config_json, serialize_program

EXAMPLE_JSONS = sorted((Path(__file__).resolve().parents[2] / "examples" / "jsons").glob("*.json"))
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


def _example_components() -> list[Any]:
    params = []
    for path in EXAMPLE_JSONS:
        for s, stage in enumerate(json.loads(path.read_text())["optimization_stages"]):
            entries = [("constraint", e["key"], e.get("config", {})) for e in stage["constraints"]]
            entries += [("generator", e["key"], e.get("config", {})) for e in stage["generators"]]
            entries.append(("optimizer", stage["optimizer"]["method"], stage["optimizer"]["config"]))
            params += [pytest.param(*entry, id=f"{path.stem}-s{s}-{i}-{entry[1]}") for i, entry in enumerate(entries)]
    return params


@pytest.mark.parametrize(("kind", "key", "config"), _example_components())
def test_example_component_configs_dump_as_json(kind: str, key: str, config: dict[str, Any]):
    """Every config the example programs use serializes to JSON, so an export cannot fail on it."""
    model = _REGISTRIES[kind].get(key).config_model(**config)
    json.dumps(config_json(model))
