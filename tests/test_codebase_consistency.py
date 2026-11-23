"""consistency."""

import importlib
import inspect
import pkgutil
import re
import types
from typing import Union, get_args, get_origin

import pytest
from proto_tools import BaseToolInput, BaseToolOutput, ToolRegistry
from proto_tools.utils import BaseConfig as ToolsBaseConfig
from proto_tools.utils.tool_io import OUTPUT_METADATA_FIELDS

from proto_language.constraint import ConstraintRegistry
from proto_language.generator import GeneratorRegistry
from proto_language.optimizer import OptimizerRegistry
from proto_language.utils.base import BaseConfig as LanguageBaseConfig

# Defines the maximum length of a field title in characters
MAX_FIELD_TITLE_LENGTH = 31

# Defines the maximum length of a field description in characters
MAX_FIELD_DESCRIPTION_LENGTH = 100


def list_of_all_config_models() -> list[type]:
    """List of all config models of registered components."""
    return [
        spec.config_model
        for spec in [
            *ConstraintRegistry.list_all(),
            *GeneratorRegistry.list_all(),
            *OptimizerRegistry.list_all(),
            *ToolRegistry.list_all(),
        ]
    ]


@pytest.mark.parametrize("config_model", list_of_all_config_models())
def test_config_consistency(config_model: type):
    """Determines if config models are defined consistently throughout the codebase.

    for consistency across tooling.
    """
    # Check if config_model is subclass of BaseConfig (language or tools)
    assert issubclass(config_model, (LanguageBaseConfig, ToolsBaseConfig)), (
        f"Config model {config_model} is not a subclass of BaseConfig"
    )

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
    # and don't need to be re-documented in every subclass.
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


def test_gradient_optimizer_declares_its_backends_gradient_tools():
    """The gradient optimizer's ``tools_called`` is exactly the gradient tools its compiled backends call.

    The list is written by hand on the decorator, so this catches a backend added to
    ``constraint_compiler`` (or ``utils.alphafold2_binder``) without updating it.
    """
    import importlib
    import pkgutil

    import proto_language.optimizer.constraint_compiler as compiler_pkg
    import proto_language.utils.alphafold2_binder as alphafold2_binder

    modules = [alphafold2_binder]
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
    """Constraints that fold with any offered predictor list each one's prediction tool.

    Covers the DNA constraints that narrow ``structure_tool`` and the structure-similarity
    constraints, which pass the chosen tool straight to ``predict_structures``. The confidence
    constraints (which drop tools lacking a metric) and the AF2-binder-only geometry constraints
    declare a deliberate subset and are not checked here. ``run_info.json`` records the versions
    of exactly these tools, so a missing entry drops a predictor the run used.
    """
    from proto_tools.tools.structure_prediction.dispatch import SP_TOOL_MAP

    from proto_language.constraint.protein_structure.structure_constraint_config import (
        AUTO_DEFAULT_TOOL,
        StructureBasedConstraintConfig,
    )
    from proto_language.constraint.protein_structure.structure_similarity_constraint import (
        StructureSimilarityConfig,
    )

    base = StructureBasedConstraintConfig.model_fields["structure_tool"].annotation
    checked, missing = [], {}
    for spec in ConstraintRegistry.list_all():
        field = spec.config_model.model_fields.get("structure_tool")
        if field is None:
            continue
        narrowed_dna = "dna" in (spec.supported_sequence_types or []) and field.annotation != base
        if not (narrowed_dna or issubclass(spec.config_model, StructureSimilarityConfig)):
            continue
        checked.append(spec.key)
        tools = {AUTO_DEFAULT_TOOL if tool == "auto" else tool for tool in get_args(field.annotation)}
        expected = {f"{tool}-prediction" for tool in tools if tool in SP_TOOL_MAP}
        if expected - set(spec.tools_called):
            missing[spec.key] = sorted(expected - set(spec.tools_called))
    assert {"protein-dna-ipsae", "structure-rmsd", "structure-tmscore"} <= set(checked)
    assert not missing, f"tools_called omits offered predictors: {missing}"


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


def list_tool_inputs_and_outputs() -> list[tuple[str, str]]:
    """List of all tool inputs and outputs."""
    return [(tool.input_model, tool.output_model) for tool in ToolRegistry.list_all()]


@pytest.mark.parametrize(
    "tool_input, tool_output",
    list_tool_inputs_and_outputs(),
)
def test_tool_input_and_output_consistency(tool_input: type, tool_output: type):
    """Test if tool inputs and outputs are defined consistently throughout the codebase.

    for consistency across tooling.
    """
    # Ensure tool input inherits from BaseToolInput
    assert issubclass(tool_input, BaseToolInput), f"Tool input {tool_input} is not a subclass of BaseToolInput"
    # Ensure tool output inherits from BaseToolOutput
    assert issubclass(tool_output, BaseToolOutput), f"Tool output {tool_output} is not a subclass of BaseToolOutput"

    # Ensure docstring exists and is not empty for both tool input and output
    input_docstring = tool_input.__doc__
    assert input_docstring is not None, f"Tool input {tool_input.__name__} is missing docstring. "
    assert len(input_docstring) > 0, f"Tool input {tool_input.__name__} docstring is empty. "
    output_docstring = tool_output.__doc__
    assert output_docstring is not None, f"Tool output {tool_output.__name__} is missing docstring. "
    assert len(output_docstring) > 0, f"Tool output {tool_output.__name__} docstring is empty. "

    # Iterate through input fields and ensure they are defined consistently
    for field_name, field_info in tool_input.model_fields.items():
        title = field_info.title
        assert title is not None, f"Tool input {tool_input.__name__}.{field_name} is missing title."
        assert len(title) <= MAX_FIELD_TITLE_LENGTH, (
            f"Tool input {tool_input.__name__}.{field_name} title is too long "
            f"({len(title)} chars, must be ≤ {MAX_FIELD_TITLE_LENGTH})."
        )
        description_error = _field_description_is_valid(field_info.description)
        assert description_error == "", (
            f"Tool input {tool_input.__name__} has field {field_name} {description_error}. "
            "Ensure: Field(..., title='Label', description='Brief explanation')"
        )

    # Iterate through output fields and ensure they are defined consistently
    for field_name, field_info in tool_output.model_fields.items():
        title = field_info.title
        assert title is not None, f"Tool output {tool_output.__name__}.{field_name} is missing title."
        assert len(title) <= MAX_FIELD_TITLE_LENGTH, (
            f"Tool output {tool_output.__name__}.{field_name} title is too long "
            f"({len(title)} chars, must be ≤ {MAX_FIELD_TITLE_LENGTH})."
        )
        description_error = _field_description_is_valid(field_info.description)
        assert description_error == "", (
            f"Tool output {tool_output.__name__} has field {field_name} {description_error}. "
            "Ensure: Field(..., title='Label', description='Brief explanation')"
        )

    # DOCUMENTATION CHECK: Ensure that all fields are mentioned in the docstring
    missing_fields = _find_missing_fields_in_docstring(input_docstring, tool_input.model_fields.keys())
    assert len(missing_fields) == 0, (
        f"Tool input {tool_input.__name__} is missing the following fields in the docstring: {missing_fields}. "
        "Ensure: Field(..., description='Brief explanation')"
    )
    missing_fields = _find_missing_fields_in_docstring(output_docstring, tool_output.model_fields.keys())
    # Remove the standardized output fields the @tool decorator populates
    missing_fields = [field for field in missing_fields if field not in OUTPUT_METADATA_FIELDS]
    assert len(missing_fields) == 0, (
        f"Tool output {tool_output.__name__} is missing the following fields in the docstring: {missing_fields}. "
        "Ensure: Field(..., description='Brief explanation')"
    )

    # Ensure tool output is concrete (all abstract methods implemented)
    assert not inspect.isabstract(tool_output), (
        f"Tool output {tool_output.__name__} is abstract. "
        f"Missing implementations for abstract methods: "
        f"{sorted(tool_output.__abstractmethods__)}"
    )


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
