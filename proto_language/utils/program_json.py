"""Program definitions as JSON: the ``constructs`` / ``optimization_stages`` format.

``examples/jsons/`` and the proto-language API use this format: constructs with their segments,
then one stage per optimizer with its generators, constraints, and optimizer, each by registry key
with its config. Segments are named ``construct{i}-segment{j}`` and referenced by those ids.
``parse_program`` builds a ``Program`` from it and ``serialize_program`` writes one back, with every
config in full; ``Program.export`` writes the latter as ``program.json``, so an export records
exactly how every component was configured (for example each constraint's ``structure_tool``).
``proto-language program validate|run`` uses both.

Credential fields (proto-tools ``ConfigField(credential=...)``, such as API keys) are left out:
they fall back to environment variables, so dumping them would copy secrets into the file, and a
loader that omits them reads the same environment again.

Examples:
    >>> data = serialize_program(program)
    >>> sorted(data)  # ['constructs', 'num_results', 'optimization_stages', 'seed', 'verbose']
    >>> parse_program(data).program.num_results  # 1
"""

from dataclasses import dataclass, field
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


# ============================================================================
# Parsing
# ============================================================================

_CONSTRUCT_TYPES = ("dna", "rna", "protein", "ligand")


@dataclass
class ParsedProgram:
    """A program built from JSON, with the parser's warnings.

    Attributes:
        program (Program): The built program, ready to ``run``.
        warnings (list[str]): Non-fatal problems, such as a generator tying several segments.
    """

    program: Program
    warnings: list[str] = field(default_factory=list)


def parse_program(data: dict[str, Any]) -> ParsedProgram:
    """Build a ``Program`` from the ``constructs`` / ``optimization_stages`` JSON format.

    Extra top-level keys (``name``, ``description``, ``version``) are ignored. Components are
    created through their registries, so every config is validated as it is read.

    Args:
        data (dict[str, Any]): The program JSON.

    Returns:
        ParsedProgram: The program and any warnings.

    Raises:
        ValueError: If a required field is missing, empty, or of the wrong type, a segment id is
            duplicated or unknown, a construct type, registry key or optimization method is
            unknown, or a single-segment optimizer's ``target_segment`` is missing or not its
            generator's target.
    """
    if not isinstance(data, dict):
        raise ValueError(f"A program JSON must be an object, got {type(data).__name__}")
    missing = [name for name in ("constructs", "optimization_stages", "num_results") if not data.get(name)]
    if missing:
        raise ValueError("; ".join(f"Missing or empty required field: {name}" for name in missing))
    parser = _Parser(data)
    optimizers = parser.optimization_stages(parser.constructs())
    program = Program(
        optimizers=optimizers,
        num_results=data["num_results"],
        verbose=data.get("verbose", False),
        seed=data.get("seed"),
    )
    return ParsedProgram(program=program, warnings=parser.warnings)


def _field(obj: Any, key: str, kind: type, where: str) -> Any:
    """Return ``obj[key]``, raising ``ValueError`` unless ``obj`` is an object holding a ``kind`` there."""
    if not isinstance(obj, dict) or key not in obj:
        raise ValueError(f"{where} must have '{key}' field")
    value = obj[key]
    if not isinstance(value, kind):
        raise ValueError(f"{where}: '{key}' must be a {kind.__name__}, got {type(value).__name__}")
    return value


class _Parser:
    """Stateful parse of one program JSON: segment ids resolve to the segments built from them."""

    def __init__(self, data: dict[str, Any]) -> None:
        self.data = data
        self.segments: dict[str, Segment] = {}
        self.warnings: list[str] = []

    def constructs(self) -> list[Construct]:
        """Build every construct and register its segments by id."""
        constructs = []
        for c, construct_json in enumerate(_field(self.data, "constructs", list, "Program")):
            where = f"Construct {c}"
            sequence_type = _field(construct_json, "type", str, where).lower()
            if sequence_type not in _CONSTRUCT_TYPES:
                raise ValueError(
                    f"Invalid construct type: {sequence_type}. Must be one of: {', '.join(_CONSTRUCT_TYPES)}"
                )
            segments = []
            for s, segment_json in enumerate(_field(construct_json, "segments", list, where)):
                segment_id = _field(segment_json, "id", str, f"{where} segment {s}")
                if segment_id in self.segments:
                    raise ValueError(
                        f"Duplicate segment id '{segment_id}' found in constructs. "
                        "Segment IDs must be unique across the program."
                    )
                segment = Segment(
                    sequence=segment_json.get("sequence"),
                    length=segment_json.get("length"),
                    sequence_type=sequence_type,
                    label=segment_json.get("label"),
                )
                self.segments[segment_id] = segment
                segments.append(segment)
            constructs.append(Construct(segments, label=construct_json.get("label")))
        return constructs

    def _targets(self, component_json: dict[str, Any], where: str) -> list[str]:
        """Return a component's target ids: a non-empty list of distinct known segment ids."""
        targets: list[str] = _field(component_json, "targets", list, where)
        if not all(isinstance(t, str) for t in targets):
            raise ValueError(f"{where} must have 'targets' as a list of strings")
        if not targets:
            raise ValueError(f"{where} must target at least one segment")
        if len(set(targets)) != len(targets):
            raise ValueError(f"{where} cannot target duplicate segments")
        for target in targets:
            if target not in self.segments:
                raise ValueError(f"Target segment '{target}' not found in constructs")
        return targets

    def generators(self, generators_json: list[Any], stage: int) -> list[Generator]:
        """Build and assign one stage's generators."""
        generators = []
        for generator_json in generators_json:
            where = f"Generator in stage {stage}"
            key = _field(generator_json, "key", str, where)
            targets = self._targets(generator_json, where)
            if len(targets) > 1:
                label = generator_json.get("label") or generator_json.get("id") or key
                self.warnings.append(
                    f"Generator '{label}' (stage {stage}) ties {len(targets)} segments — they will all share "
                    "the same generated sequence. Use one generator per segment for independent sequences."
                )
            generator = GeneratorRegistry.create(key=key, config_dict=generator_json.get("config", {}))
            segments = [self.segments[target] for target in targets]
            generator.assign(segments[0] if len(segments) == 1 else segments)
            generators.append(generator)
        return generators

    def constraints(self, constraints_json: list[Any], stage: int) -> list[Constraint]:
        """Build one stage's constraints."""
        constraints = []
        for constraint_json in constraints_json:
            where = f"Constraint in stage {stage}"
            key = _field(constraint_json, "key", str, where)
            constraints.append(
                ConstraintRegistry.create(
                    key=key,
                    segments=[self.segments[target] for target in self._targets(constraint_json, where)],
                    config_dict=constraint_json.get("config", {}),
                    backward_config_dict=constraint_json.get("backward_config"),
                    label=constraint_json.get("label"),
                    threshold=constraint_json.get("threshold"),
                    weight=constraint_json.get("weight"),
                )
            )
        return constraints

    def optimization_stages(self, constructs: list[Construct]) -> list[Optimizer]:
        """Build one optimizer per stage, with its generators and constraints."""
        optimizers = []
        for stage, stage_json in enumerate(_field(self.data, "optimization_stages", list, "Program")):
            where = f"Optimization stage {stage}"
            optimizer_json = _field(stage_json, "optimizer", dict, where)
            generators_json = _field(stage_json, "generators", list, where)
            constraints_json = _field(stage_json, "constraints", list, where)
            method = _field(optimizer_json, "method", str, f"{where} optimizer").lower()
            config = _field(optimizer_json, "config", dict, f"{where} optimizer")
            try:
                spec = OptimizerRegistry.get(method)
            except ValueError:
                raise ValueError(f"Unknown optimization method in stage {stage}: {method}") from None
            kwargs: dict[str, Any] = {
                "constructs": constructs,
                "generators": self.generators(generators_json, stage),
                "constraints": self.constraints(constraints_json, stage),
                "config": spec.config_model(**config),
            }
            if spec.targets_single_segment:
                kwargs["target_segment"] = self._target_segment(method, optimizer_json, generators_json, stage)
            optimizers.append(spec.optimizer_class(**kwargs))
        return optimizers

    def _target_segment(
        self, method: str, optimizer_json: dict[str, Any], generators_json: list[Any], stage: int
    ) -> Segment:
        """Resolve a single-segment optimizer's target, which must be its one generator's target."""
        target_id = optimizer_json.get("target_segment")
        if not target_id:
            raise ValueError(
                f"Optimizer '{method}' in stage {stage} requires 'target_segment' field in optimizer config"
            )
        if target_id not in self.segments:
            raise ValueError(
                f"Target segment '{target_id}' not found in constructs (stage {stage}, optimizer '{method}')"
            )
        if len(generators_json) != 1:
            raise ValueError(
                f"Optimizer '{method}' (stage {stage}) requires exactly 1 generator, got {len(generators_json)}."
            )
        generator_targets = generators_json[0]["targets"]  # validated when the generator was built
        if target_id not in generator_targets:
            raise ValueError(
                f"Optimizer '{method}' (stage {stage}) targets '{target_id}', but its generator targets "
                f"{generator_targets}."
            )
        return self.segments[target_id]
