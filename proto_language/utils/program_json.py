"""Program definitions as JSON: the ``constructs`` / ``optimization_stages`` format.

``serialize_program`` writes a ``Program`` in the JSON format the proto-language API parses and
``examples/jsons/`` uses: constructs with their segments, then one stage per optimizer with its
generators, constraints, and optimizer, each by registry key with its full config. Segments are
named ``construct{i}-segment{j}`` and referenced by those ids. ``Program.export`` writes it as
``program.json``, so an export records exactly how every component was configured (for example
each constraint's ``structure_tool``).

Credential fields (proto-tools ``ConfigField(credential=...)``, such as API keys) are left out:
they fall back to environment variables, so dumping them would copy secrets into the file, and a
loader that omits them reads the same environment again.

Examples:
    >>> data = serialize_program(program)
    >>> sorted(data)  # ['constructs', 'num_results', 'optimization_stages', 'seed', 'verbose']
"""

from typing import Any

from pydantic import BaseModel

from proto_language.constraint.constraint_registry import ConstraintRegistry
from proto_language.core import Constraint, Construct, Generator, Optimizer, Program, Segment
from proto_language.generator.generator_registry import GeneratorRegistry
from proto_language.optimizer.optimizer_registry import OptimizerRegistry
from proto_language.utils.serialization import make_json_safe


def serialize_program(program: Program, *, strict: bool = True) -> dict[str, Any]:
    """Serialize a ``Program`` to the ``constructs`` / ``optimization_stages`` JSON format.

    Args:
        program (Program): The program to serialize.
        strict (bool): Raise on a component with no registry key. With ``False``, such a
            component is written with ``"key": null`` and its ``"function"`` (module and name)
            instead, which records it but cannot be parsed back.

    Returns:
        dict[str, Any]: JSON-safe program definition, including ``seed``.

    Raises:
        ValueError: If ``strict`` and a component is not registered or a generator has no config model.
    """
    segment_ids = {
        id(segment): _segment_id(c, s)
        for c, construct in enumerate(program.constructs)
        for s, segment in enumerate(construct.segments)
    }
    return {
        "constructs": [_construct(construct, c) for c, construct in enumerate(program.constructs)],
        "optimization_stages": [_stage(optimizer, segment_ids, strict) for optimizer in program.optimizers],
        "num_results": program.num_results,
        "verbose": program.verbose,
        "seed": program.seed,
    }


def config_json(config: BaseModel | dict[str, Any] | None) -> dict[str, Any]:
    """Return a component config as JSON-safe data, without credential fields.

    Args:
        config (BaseModel | dict[str, Any] | None): A config model, a raw config dict, or nothing.

    Returns:
        dict[str, Any]: The config's fields (all of them, defaults included), credentials omitted.
    """
    if config is None:
        return {}
    if isinstance(config, BaseModel):
        data = config.model_dump(mode="json")
        _drop_credentials(config, data)
        return dict(make_json_safe(data))
    return dict(make_json_safe(dict(config)))


def _drop_credentials(model: BaseModel, data: dict[str, Any]) -> None:
    """Remove credential fields from ``data`` (the dump of ``model``), recursing into nested models."""
    # proto-tools configs mark credentials; proto-language configs have none.
    credential_fields = getattr(type(model), "credential_fields", None)
    if callable(credential_fields):
        for name in credential_fields():
            data.pop(name, None)
    for name in type(model).model_fields:
        if name in data:
            _drop_nested_credentials(getattr(model, name), data[name])


def _drop_nested_credentials(value: Any, data: Any) -> None:
    """Apply ``_drop_credentials`` to every model inside ``value``, matched with its dump ``data``."""
    if isinstance(value, BaseModel) and isinstance(data, dict):
        _drop_credentials(value, data)
    elif isinstance(value, (list, tuple)) and isinstance(data, list) and len(value) == len(data):
        for item, item_data in zip(value, data, strict=True):
            _drop_nested_credentials(item, item_data)
    elif isinstance(value, dict) and isinstance(data, dict):
        for key, item in value.items():
            if str(key) in data:
                _drop_nested_credentials(item, data[str(key)])


def _segment_id(construct_index: int, segment_index: int) -> str:
    """Return the id a segment is written and referenced by."""
    return f"construct{construct_index}-segment{segment_index}"


def _construct(construct: Construct, index: int) -> dict[str, Any]:
    """Serialize one construct and its segments."""
    result: dict[str, Any] = {
        "type": construct.sequence_type.upper(),
        "segments": [_segment(segment, _segment_id(index, s)) for s, segment in enumerate(construct.segments)],
    }
    if construct.label:
        result["label"] = construct.label
    return result


def _segment(segment: Segment, segment_id: str) -> dict[str, Any]:
    """Serialize a segment as its fixed sequence or its length."""
    result: dict[str, Any] = {"id": segment_id}
    if segment.label:
        result["label"] = segment.label
    if segment.has_original_sequence:
        result["sequence"] = segment.original_sequence.sequence
    else:
        result["length"] = segment.sequence_length
    return result


def _stage(optimizer: Optimizer, segment_ids: dict[int, str], strict: bool) -> dict[str, Any]:
    """Serialize one optimizer stage."""
    return {
        "optimizer": _optimizer(optimizer, segment_ids, strict),
        "generators": [_generator(generator, segment_ids, strict) for generator in optimizer.generators],
        "constraints": [_constraint(constraint, segment_ids, strict) for constraint in optimizer.constraints],
    }


def _unregistered(kind: str, component: object, function: Any, strict: bool) -> str:
    """Return the dotted name of a component without a registry key, or raise when ``strict``."""
    if strict:
        raise ValueError(f"{kind} {component!r} is not registered, so it has no key to serialize.")
    target = function if function is not None else type(component)
    return f"{target.__module__}.{target.__qualname__}"


def _optimizer(optimizer: Optimizer, segment_ids: dict[int, str], strict: bool) -> dict[str, Any]:
    """Serialize an optimizer's method key, config, and target segment."""
    key = OptimizerRegistry.find_key(optimizer)
    result: dict[str, Any] = {"method": key}
    if key is None:
        result["function"] = _unregistered("Optimizer", optimizer, None, strict)
    result["config"] = config_json(optimizer.config)
    target_segment = getattr(optimizer, "target_segment", None)
    single_segment = key is not None and OptimizerRegistry.get(key).targets_single_segment
    if single_segment and (segment_id := segment_ids.get(id(target_segment))) is not None:
        result["target_segment"] = segment_id
    return result


def _generator(generator: Generator, segment_ids: dict[int, str], strict: bool) -> dict[str, Any]:
    """Serialize a generator's key, target segments, and config."""
    key = GeneratorRegistry.find_key(generator)
    result: dict[str, Any] = {"key": key}
    if key is None:
        result["function"] = _unregistered("Generator", generator, None, strict)
    result["targets"] = (
        [segment_ids[id(segment)] for segment in generator.segments if id(segment) in segment_ids]
        if generator.is_assigned
        else []
    )
    config = getattr(generator, "config", None)
    if isinstance(config, BaseModel):
        result["config"] = config_json(config)
    elif strict:
        raise ValueError(f"Generator {key or type(generator).__name__!r} has no config model to serialize.")
    else:
        result["config"] = None
    return result


def _constraint(constraint: Constraint, segment_ids: dict[int, str], strict: bool) -> dict[str, Any]:
    """Serialize a constraint's key, targets, configs, and label/threshold/weight."""
    key = ConstraintRegistry.find_key(constraint)
    result: dict[str, Any] = {"key": key}
    if key is None:
        result["function"] = _unregistered("Constraint", constraint, constraint.function, strict)
    result["targets"] = [segment_ids[id(segment)] for segment in constraint.inputs if id(segment) in segment_ids]
    result["config"] = config_json(constraint.function_config)
    if constraint.backward_config is not None:
        result["backward_config"] = config_json(constraint.backward_config)
    function_name = constraint.function.__name__ if constraint.function is not None else None
    if constraint.label and constraint.label != function_name:
        result["label"] = constraint.label
    if constraint.threshold is not None:
        result["threshold"] = constraint.threshold
    if constraint.threshold is None and constraint.weight != 1.0:
        result["weight"] = constraint.weight
    return result
