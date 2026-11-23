"""Static checks that the shipped examples match the current registries and APIs.

Examples are never executed here: several build programs at import time and call
GPU tools. JSON programs are validated against the registries' config models, and
Python scripts are compiled and checked from their AST.
"""

import ast
import importlib
import inspect
import json
import types
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from proto_language.constraint import ConstraintRegistry
from proto_language.generator import GeneratorRegistry
from proto_language.optimizer import OptimizerRegistry
from proto_language.utils.program_json import config_json

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"
EXAMPLE_JSONS = sorted((EXAMPLES_DIR / "jsons").glob("*.json"))
EXAMPLE_SCRIPTS = sorted(EXAMPLES_DIR.rglob("*.py"))
CHECKED_PACKAGES = ("proto_language", "proto_tools")
REGISTRIES: dict[str, Any] = {
    "constraint": ConstraintRegistry,
    "generator": GeneratorRegistry,
    "optimizer": OptimizerRegistry,
}


def _json_components() -> list[Any]:
    """One param per constraint, generator, and optimizer entry in the example JSONs."""
    params = []
    for path in EXAMPLE_JSONS:
        program = json.loads(path.read_text())
        for stage_index, stage in enumerate(program["optimization_stages"]):
            entries = [("constraint", entry["key"], entry) for entry in stage["constraints"]]
            entries += [("generator", entry["key"], entry) for entry in stage["generators"]]
            entries.append(("optimizer", stage["optimizer"]["method"], stage["optimizer"]))
            for i, (kind, key, entry) in enumerate(entries):
                param_id = f"{path.name}-stage{stage_index}-{kind}{i}-{key}"
                params.append(pytest.param(kind, key, entry.get("config", {}), id=param_id))
    return params


@pytest.mark.parametrize(("kind", "key", "config"), _json_components())
def test_example_json_component_validates(kind: str, key: str, config: dict[str, Any]) -> None:
    """Each JSON component key is registered, its config validates, and it dumps to JSON for ``program.json``."""
    spec = REGISTRIES[kind].get(key)
    config_models = [spec.config_model]
    if kind == "constraint" and spec.backward is not None:
        # ConstraintRegistry.create validates the same dict for the backward callable.
        config_models.append(spec.backward_config_model or spec.config_model)
    for config_model in config_models:
        model = config_model.model_validate(config)  # ValidationError names the model and the bad fields
        json.dumps(config_json(model))


def _resolve(node: ast.expr, names: dict[str, Any]) -> Any:
    """Resolve a ``Name``/``Attribute`` chain to an imported proto object, or ``None``."""
    if isinstance(node, ast.Name):
        return names.get(node.id)
    if isinstance(node, ast.Attribute):
        base = _resolve(node.value, names)
        return None if base is None else getattr(base, node.attr, None)
    return None


def _unknown_kwargs(target: Any, kwargs: list[str]) -> list[str]:
    """Keyword arguments that ``target`` (a callable or Pydantic model class) would reject."""
    if inspect.isclass(target) and issubclass(target, BaseModel):
        if target.model_config.get("extra") == "allow":
            return []
        accepted = set(target.model_fields) | {f.alias for f in target.model_fields.values() if f.alias}
        return [k for k in kwargs if k not in accepted]
    try:
        parameters = inspect.signature(target).parameters.values()
    except (TypeError, ValueError):
        return []
    if any(p.kind is p.VAR_KEYWORD for p in parameters):
        return []
    return [k for k in kwargs if k not in {p.name for p in parameters}]


@pytest.mark.parametrize("path", EXAMPLE_SCRIPTS, ids=lambda p: str(p.relative_to(EXAMPLES_DIR)))
def test_example_script_matches_api(path: Path) -> None:
    """Each example script compiles, its proto imports resolve, and proto calls pass accepted kwargs."""
    source = path.read_text()
    tree = ast.parse(source, filename=str(path))
    compile(tree, str(path), "exec")

    errors: list[str] = []
    names: dict[str, Any] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level == 0 and (node.module or "").startswith(CHECKED_PACKAGES):
            assert node.module is not None
            module = importlib.import_module(node.module)
            for alias in node.names:
                if alias.name == "*":
                    continue
                if not hasattr(module, alias.name):
                    try:
                        importlib.import_module(f"{node.module}.{alias.name}")
                    except ModuleNotFoundError:
                        errors.append(f"L{node.lineno}: cannot import {alias.name!r} from {node.module}")
                        continue
                names[alias.asname or alias.name] = getattr(module, alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith(CHECKED_PACKAGES):
                    module = importlib.import_module(alias.name)
                    top = alias.asname or alias.name.split(".")[0]
                    names[top] = module if alias.asname else importlib.import_module(top)

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(_resolve(node.value, names), types.ModuleType):
            if _resolve(node, names) is None:
                errors.append(f"L{node.lineno}: module has no attribute {node.attr!r}")
        elif isinstance(node, ast.Call):
            target = _resolve(node.func, names)
            kwargs = [k.arg for k in node.keywords if k.arg is not None]
            if target is None or not kwargs:
                continue
            unknown = _unknown_kwargs(target, kwargs)
            if unknown:
                errors.append(f"L{node.lineno}: {getattr(target, '__qualname__', target)}() rejects {unknown}")

    assert not errors, f"{path.relative_to(EXAMPLES_DIR)}:\n" + "\n".join(errors)
