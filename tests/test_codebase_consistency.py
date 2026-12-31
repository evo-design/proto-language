"""Consistency checks for proto-language components and their links to proto-tools.

Tool configs, inputs, and outputs are checked by proto-tools' own suite
(``tests/style_consistency_tests/test_tool_config_consistency.py`` and
``test_tool_input_output_consistency.py``), which runs on every proto-tools PR; the submodule
check pins proto-tools main, so they are not re-checked here.
"""

import ast
import importlib
import inspect
import pkgutil
import re
import tomllib
import types
from pathlib import Path
from typing import Union, get_args, get_origin

import pytest
from proto_tools import ToolRegistry
from proto_tools.utils import BaseConfig as ToolsBaseConfig

from proto_language.constraint import ConstraintRegistry
from proto_language.core import GeneratorInputType
from proto_language.generator import GeneratorRegistry
from proto_language.generator.structure_source import StructureSourceConfig
from proto_language.optimizer import OptimizerRegistry
from proto_language.utils.base import BaseConfig as LanguageBaseConfig

# Defines the maximum length of a field title in characters
MAX_FIELD_TITLE_LENGTH = 31

# Defines the maximum length of a field description in characters
MAX_FIELD_DESCRIPTION_LENGTH = 100


def list_of_all_config_models() -> list[type]:
    """List of all config models of registered proto-language components."""
    return [
        spec.config_model
        for spec in [
            *ConstraintRegistry.list_all(),
            *GeneratorRegistry.list_all(),
            *OptimizerRegistry.list_all(),
        ]
    ]


@pytest.mark.parametrize("config_model", list_of_all_config_models())
def test_config_consistency(config_model: type):
    """Determines if config models are defined consistently throughout the codebase.

    for consistency across tooling.
    """
    # Check if config_model is subclass of the proto-language BaseConfig
    assert issubclass(config_model, LanguageBaseConfig), f"Config model {config_model} is not a subclass of BaseConfig"

    # Pull the docstring for the config model
    docstring = config_model.__doc__
    assert docstring is not None, f"{config_model.__name__} is missing docstring. "
    assert len(docstring) > 0, f"{config_model.__name__} docstring is empty. "

    # Ensure all fields are defined consistently
    for field_name, field_info in config_model.model_fields.items():
        # TITLE: Ensure title is explicitly provided and is under 45 characters
        title = field_info.title
        assert title is not None, f"{config_model.__name__}.{field_name} is missing title. "
        assert len(title) <= MAX_FIELD_TITLE_LENGTH, (
            f"{config_model.__name__}.{field_name} title is too long (currently {len(title)} characters, must be under {MAX_FIELD_TITLE_LENGTH} characters). "
        )

        # DESCRIPTION: Must exist and be concise (~15 words / ~90 chars)
        description_error = _field_description_is_valid(field_info.description)
        assert description_error == "", (
            f"{config_model.__name__}.{field_name} {description_error}. "
            "Ensure: Field(..., description='Brief explanation')"
        )

        # OPTIONALITY: Check for Optional types (should be rare)
        # If the default value is None, the field must have annotation Optional[type]
        if field_info.default is None:
            annotation = field_info.annotation
            origin = get_origin(annotation)
            ann_args = get_args(annotation)

            # Optional[...] is Union[..., None]; X | None is types.UnionType
            is_optional = origin in (Union, types.UnionType) and type(None) in ann_args

            if not is_optional:
                raise TypeError(
                    f"{config_model.__name__}.{field_name} default value is None but annotation is not Optional[...]"
                )

    # DOCUMENTATION CHECK: Ensure that all fields are mentioned in the docstring
    # Exclude inherited BaseConfig fields (documented once in BaseConfig)
    # and don't need to be re-documented in every subclass. The proto-tools
    # BaseConfig names (verbose, device, timeout, seed) are excluded too:
    # several component configs redeclare those field names.
    standard_base_config_fields = frozenset(LanguageBaseConfig.model_fields) | frozenset(ToolsBaseConfig.model_fields)
    missing_fields = _find_missing_fields_in_docstring(docstring, config_model.model_fields.keys())
    missing_fields = [f for f in missing_fields if f not in standard_base_config_fields]
    assert len(missing_fields) == 0, (
        f"{config_model.__name__} is missing the following fields in the docstring: {missing_fields}. "
        "Add: Field(..., description='Brief explanation')"
    )


def list_of_all_tools_called() -> list[tuple[str, str]]:
    """List ``(component_key, tool_key)`` for every ``tools_called`` entry."""
    specs = [*ConstraintRegistry.list_all(), *GeneratorRegistry.list_all(), *OptimizerRegistry.list_all()]
    return [(spec.key, tool_key) for spec in specs for tool_key in spec.tools_called]


@pytest.mark.parametrize("component_key, tool_key", list_of_all_tools_called())
def test_tools_called_are_registered(component_key: str, tool_key: str):
    """Every ``tools_called`` entry must name a real ``ToolRegistry`` key.

    Components advertise the proto-tools wrappers they invoke via ``tools_called``;
    a stale or misspelled key silently breaks tool-provenance tracking. Empty
    lists (pure / externally-shelling components) contribute no parametrizations
    and pass trivially.
    """
    valid_tool_keys = {spec.key for spec in ToolRegistry.list_all()}
    assert tool_key in valid_tool_keys, (
        f"{component_key} declares tools_called={tool_key!r}, which is not a ToolRegistry key."
    )


@pytest.mark.parametrize(
    "spec",
    [spec for spec in GeneratorRegistry.list_all() if spec.input_type == GeneratorInputType.STRUCTURE],
    ids=lambda spec: spec.key,
)
def test_structure_generators_take_a_structure_source(spec):
    """Every structure-input generator's config inherits ``StructureSourceConfig``.

    ``resolve_structure_inputs`` and Program validation read ``structure_source`` from it; a
    config without it would fail only when the generator first samples.
    """
    assert issubclass(spec.config_model, StructureSourceConfig), (
        f"{spec.key}: {spec.config_model.__name__} must inherit StructureSourceConfig"
    )


def test_gradient_optimizer_declares_its_backends_gradient_tools():
    """The gradient optimizer's ``tools_called`` is exactly the gradient tools its compiled backends call.

    The list is written by hand on the decorator, so this catches a backend added to
    ``constraint_compiler`` (or ``utils.alphafold2_binder`` / ``utils.alphafold2_design``) without updating it.
    """
    import importlib
    import pkgutil

    import proto_language.optimizer.constraint_compiler as compiler_pkg
    import proto_language.utils.alphafold2_binder as alphafold2_binder
    import proto_language.utils.alphafold2_design as alphafold2_design

    modules = [alphafold2_binder, alphafold2_design]
    modules += [
        importlib.import_module(f"{compiler_pkg.__name__}.{info.name}")
        for info in pkgutil.iter_modules(compiler_pkg.__path__)
    ]
    tool_key_by_function = {id(spec.function): spec.key for spec in ToolRegistry.list_all()}
    called = {
        tool_key_by_function[id(value)]
        for module in modules
        for value in vars(module).values()
        if callable(value) and tool_key_by_function.get(id(value), "").endswith("-gradient")
    }
    assert called, "no gradient tools found in the compiled backends"
    assert set(OptimizerRegistry.get("gradient").tools_called) == called


def test_structure_preparation_users_declare_its_tools():
    """Components that run ``prepare_structures_for_proposals`` list the packers it can call."""
    from proto_language.constraint.protein_structure import structure_preparation

    users = []
    for spec in [*ConstraintRegistry.list_all(), *GeneratorRegistry.list_all()]:
        impl = getattr(spec, "function", None) or getattr(spec, "generator_class", None)
        module = inspect.getmodule(impl)
        if (
            getattr(module, "prepare_structures_for_proposals", None)
            is structure_preparation.prepare_structures_for_proposals
        ):
            users.append(spec.key)
            assert {"fampnn-pack", "ligandmpnn-sample"} <= set(spec.tools_called), spec.key
    assert {"metal3d-probability", "mpnn-mutation"} <= set(users)


def test_structure_tool_choices_are_in_tools_called():
    """Every constraint with a ``structure_tool`` lists the tools each offered choice can call.

    Configs narrow ``structure_tool`` to the predictors a constraint can run, so the choices are the
    contract: ``auto`` can resolve to ESMFold2 or (for ligand chains) Boltz-2, a predictor to its
    kebab-case ``-prediction`` tool (``opendde_v2`` to ``opendde-v2-prediction``), the AF2 binder backend
    to its de novo or template-redesign gradient tool, and each AF2 single-chain design backend to its own
    gradient tool.
    """
    from proto_tools.tools.structure_prediction.dispatch import SP_TOOL_MAP

    from proto_language.constraint.protein_structure.structure_constraint_config import (
        AUTO_DEFAULT_TOOL,
        AUTO_LIGAND_TOOL,
    )

    af2_binder_tools = {"alphafold2-binder-gradient", "alphafold2-binder-redesign-gradient"}
    af2_design_tools = {
        "alphafold2_hallucination": "alphafold2-hallucination-gradient",
        "alphafold2_fixbb": "alphafold2-fixbb-gradient",
    }
    # The distogram loss compares against a binder template, so only the redesign tool can run.
    only_redesign = {"structure-distogram-cce"}
    checked, missing = [], {}
    for spec in ConstraintRegistry.list_all():
        field = spec.config_model.model_fields.get("structure_tool")
        if field is None:
            continue
        checked.append(spec.key)
        expected: set[str] = set()
        for choice in get_args(field.annotation):
            predictors = [AUTO_DEFAULT_TOOL, AUTO_LIGAND_TOOL] if choice == "auto" else [choice]
            expected |= {f"{tool.replace('_', '-')}-prediction" for tool in predictors if tool in SP_TOOL_MAP}
            if choice == "alphafold2_binder":
                expected |= {"alphafold2-binder-redesign-gradient"} if spec.key in only_redesign else af2_binder_tools
            if choice in af2_design_tools:
                expected.add(af2_design_tools[choice])
        if expected - set(spec.tools_called):
            missing[spec.key] = sorted(expected - set(spec.tools_called))
    assert {"protein-dna-ipsae", "structure-rmsd", "structure-plddt", "structure-contact"} <= set(checked)
    assert not missing, f"tools_called omits tools an offered structure_tool can call: {missing}"


def test_constraint_categories_are_snake_case():
    """Registered constraint categories must be snake_case (``^[a-z_]+$``), no whitespace."""
    offenders = [
        (spec.key, spec.category)
        for spec in ConstraintRegistry.list_all()
        if spec.category is not None and not re.fullmatch(r"[a-z_]+", spec.category)
    ]
    assert not offenders, f"non-snake_case constraint categories: {offenders}"


COMPONENT_REGISTRIES = {
    "constraint": ConstraintRegistry,
    "generator": GeneratorRegistry,
    "optimizer": OptimizerRegistry,
}


def list_component_submodules() -> list[str]:
    """List dotted names of the direct children of each component subpackage."""
    return [
        f"proto_language.{package}.{info.name}"
        for package in COMPONENT_REGISTRIES
        for info in pkgutil.iter_modules(importlib.import_module(f"proto_language.{package}").__path__)
    ]


@pytest.mark.parametrize("module_name", list_component_submodules())
def test_component_submodules_reachable_by_attribute(module_name: str):
    """Attribute access from ``proto_language`` must reach every component submodule.

    A top-level name that shadows a subpackage (e.g. re-exporting the ``constraint``
    decorator as ``proto_language.constraint``) breaks this and
    ``import proto_language.constraint.<module> as m``.
    """
    obj = importlib.import_module("proto_language")
    for part in module_name.split(".")[1:]:
        obj = getattr(obj, part)
    assert obj is importlib.import_module(module_name)


def test_component_submodules_importable_with_alias():
    """``import proto_language.<package>.<module> as m`` binds the submodule."""
    import proto_language.constraint.sequence_composition as constraint_module
    import proto_language.generator.esm2_generator as generator_module
    import proto_language.optimizer.mcmc_optimizer as optimizer_module

    assert constraint_module is importlib.import_module("proto_language.constraint.sequence_composition")
    assert generator_module is importlib.import_module("proto_language.generator.esm2_generator")
    assert optimizer_module is importlib.import_module("proto_language.optimizer.mcmc_optimizer")


@pytest.mark.parametrize("package, registry", COMPONENT_REGISTRIES.items())
def test_registry_decorators_importable_from_subpackages(package: str, registry: type):
    """The documented decorator import paths resolve to the registry's ``register``."""
    subpackage = importlib.import_module(f"proto_language.{package}")
    registry_module = importlib.import_module(f"proto_language.{package}.{package}_registry")
    assert getattr(subpackage, package) == registry.register
    assert getattr(registry_module, package) == registry.register


def _field_description_is_valid(description: str) -> str:
    """Check if the description is under MAX_FIELD_DESCRIPTION_LENGTH characters."""
    if description is None:
        return "is None"
    if len(description) > MAX_FIELD_DESCRIPTION_LENGTH:
        return f"is too long (currently {len(description)} characters, must be under {MAX_FIELD_DESCRIPTION_LENGTH} characters)"
    if not description.strip():
        return "description is empty or just whitespace"
    if "\n" in description:
        return "description contains newline characters. Please use single line descriptions."
    return ""


def _find_missing_fields_in_docstring(docstring: str, field_names: list[str]) -> list[str]:
    """Find missing fields in the docstring."""
    return [field_name for field_name in field_names if field_name not in docstring]


# ---------------------------------------------------------------------------
# Test-suite parity with proto-tools
# ---------------------------------------------------------------------------
#
# Both suites gate the same concepts — slow tests, GPU tests, tool envs — and the
# intent has always been that they spell them the same way (proto-tools' conftest
# opens by saying so). They drifted anyway: proto-tools retired the ``integration``
# marker in favour of ``uses_env`` and renamed its gate flags, while proto-language
# kept ``--all``, ``--slow`` and ``--integration`` for months. Nothing failed, because
# nothing compared them.
#
# The invariant below is deliberately one-directional. proto-tools is the superset:
# it gates tool-layer concerns proto-language has no use for (``--benchmark``,
# ``--backend``, the ``network`` and ``extensive`` markers). proto-language may use
# fewer, but it may not invent a different spelling for a shared concept, nor keep one
# proto-tools has retired. Either shows up here as a name absent upstream.

_REPO_ROOT = Path(__file__).resolve().parent.parent
_TOOLS_ROOT = _REPO_ROOT / "proto-tools"

# Options that steer this suite's own reporting rather than gating what runs. They are
# proto-language's business alone, so they are exempt from the parity check.
_LANGUAGE_ONLY_OPTIONS: frozenset[str] = frozenset()


def _addoption_flags(conftest: Path) -> set[str]:
    """Return the long-form CLI flags a conftest registers via ``parser.addoption``.

    Parsed rather than imported: importing proto-tools' conftest would register its
    fixtures and plugins into this session.
    """
    tree = ast.parse(conftest.read_text())
    flags: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if node.func.attr != "addoption":
            continue
        for arg in node.args:
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.startswith("--"):
                flags.add(arg.value)
    return flags


def _declared_markers(pyproject: Path) -> set[str]:
    """Return the marker names declared under ``[tool.pytest.ini_options] markers``."""
    config = tomllib.loads(pyproject.read_text())
    declared = config["tool"]["pytest"]["ini_options"]["markers"]
    # Entries read "name: description" or "name(args): description".
    return {re.split(r"[:(]", entry, maxsplit=1)[0].strip() for entry in declared}


@pytest.mark.skipif(
    not _TOOLS_ROOT.joinpath("tests/conftest.py").exists(), reason="proto-tools submodule not checked out"
)
def test_gate_flags_exist_in_proto_tools() -> None:
    """Every pytest gate flag proto-language defines is spelled the same way in proto-tools."""
    ours = _addoption_flags(_REPO_ROOT / "tests/conftest.py") - _LANGUAGE_ONLY_OPTIONS
    theirs = _addoption_flags(_TOOLS_ROOT / "tests/conftest.py")

    unknown = sorted(ours - theirs)
    assert not unknown, (
        f"These pytest flags are not defined in proto-tools: {unknown}. Both suites gate the same "
        f"concepts and must spell them identically — proto-tools' flags are "
        f"{sorted(theirs)}. Rename to match, or, if the flag is genuinely proto-language's alone, "
        f"add it to _LANGUAGE_ONLY_OPTIONS with a comment saying why."
    )


@pytest.mark.skipif(not _TOOLS_ROOT.joinpath("pyproject.toml").exists(), reason="proto-tools submodule not checked out")
def test_markers_exist_in_proto_tools() -> None:
    """Every pytest marker proto-language declares is also declared in proto-tools.

    Catches a marker proto-tools has retired, such as ``integration``, which it replaced
    with ``uses_env`` plus ``network``.
    """
    ours = _declared_markers(_REPO_ROOT / "pyproject.toml")
    theirs = _declared_markers(_TOOLS_ROOT / "pyproject.toml")

    unknown = sorted(ours - theirs)
    assert not unknown, (
        f"These pytest markers are not declared in proto-tools: {unknown}. A marker that exists "
        f"on only one side means the two suites disagree about what they are selecting; proto-tools' "
        f"markers are {sorted(theirs)}."
    )


def test_uses_gpu_kind_is_validated_outside_the_device_probe() -> None:
    """``uses_gpu(kind=...)`` spellings are checked in every run, not only on GPU hosts.

    The device-count probe is skipped under ``--cpu-only``, which is what CI runs. A ``kind=``
    typo validated only inside that probe would therefore pass CI and surface much later, on
    whoever next ran the GPU suite. Asserts the check sits at function scope in
    ``pytest_collection_modifyitems``, not nested under the ``--cpu-only`` guard.
    """
    tree = ast.parse((_REPO_ROOT / "tests/conftest.py").read_text())
    hook = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "pytest_collection_modifyitems"
    )

    def mentions_kind_usage_error(node: ast.AST) -> bool:
        return any(
            isinstance(sub, ast.Raise)
            and isinstance(sub.exc, ast.Call)
            and "UsageError" in ast.unparse(sub.exc.func)
            and "uses_gpu(kind=" in ast.unparse(sub.exc)
            for sub in ast.walk(node)
        )

    assert mentions_kind_usage_error(hook), "conftest no longer raises UsageError for a bad uses_gpu(kind=...)"

    guarded = [
        node
        for node in ast.walk(hook)
        if isinstance(node, ast.If) and "--cpu-only" in ast.unparse(node.test) and mentions_kind_usage_error(node)
    ]
    assert not guarded, (
        "The uses_gpu(kind=...) validation is nested under a --cpu-only guard, so CI (which runs "
        "--cpu-only) would never catch a typo. Keep it at the top level of "
        "pytest_collection_modifyitems."
    )
