"""Python ↔ JSON/display conversion helpers used across the language runtime."""

import json
import math
import random
from typing import Any

import numpy as np
import pydantic


def format_pydantic_error(e: pydantic.ValidationError, prefix: str) -> str:
    """Reformat a Pydantic ValidationError as a one-line ``<prefix> — <field>: <msg> [got=<input>]; ...``.

    Each per-field error becomes ``loc.path: msg`` plus the rejected ``input`` when present
    and short, so an LLM agent reading the error sees both *which* field broke and *what*
    value was rejected.
    """
    parts: list[str] = []
    for err in e.errors():
        loc = ".".join(str(p) for p in err["loc"]) or "__root__"
        msg = err["msg"]
        item = f"{loc}: {msg}"
        bad = err.get("input")
        if bad is not None:
            preview = repr(bad)
            if len(preview) > 80:
                preview = preview[:77] + "..."
            item += f" [got={preview}]"
        parts.append(item)
    return f"{prefix} — {'; '.join(parts)}"


def make_json_safe(obj: Any) -> Any:
    """Recursively convert metadata to JSON-safe values, replacing NaN/Inf with None."""
    if isinstance(obj, (float, np.floating)):
        value = float(obj)
        return value if math.isfinite(value) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return make_json_safe(obj.tolist())
    if isinstance(obj, pydantic.BaseModel):
        return make_json_safe(obj.model_dump(mode="json"))
    if isinstance(obj, dict):
        return {_make_json_safe_dict_key(k): make_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [make_json_safe(v) for v in obj]
    if isinstance(obj, tuple):
        return [make_json_safe(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return [make_json_safe(v) for v in obj]
    return obj


def _make_json_safe_dict_key(key: Any) -> str:
    """Convert metadata dict keys to strings that can be encoded as JSON object keys."""
    if isinstance(key, str):
        return key
    safe_key = make_json_safe(key)
    try:
        return json.dumps(safe_key, sort_keys=True, separators=(",", ":"))
    except TypeError:
        return str(safe_key)


def is_plain_int(value: object) -> bool:
    """Return True for ints while excluding bool, which subclasses int."""
    return isinstance(value, int) and not isinstance(value, bool)


def encode_floats(values: list[float]) -> list[float | str]:
    """Encode floats for strict JSON, keeping non-finite values as ``"inf"``, ``"-inf"``, or ``"nan"``.

    ``make_json_safe`` turns NaN/Inf into ``None``; checkpoints that resume a computation
    need them back exactly, so they are stored as strings ``float()`` parses.

    Args:
        values (list[float]): Values to encode.

    Returns:
        list[float | str]: Finite values unchanged, non-finite ones as strings.

    Examples:
        >>> encode_floats([1.5, float("inf")])  # [1.5, 'inf']
    """
    return [float(v) if math.isfinite(v) else str(float(v)) for v in values]


def decode_floats(values: list[float | str]) -> list[float]:
    """Invert ``encode_floats``.

    Args:
        values (list[float | str]): Encoded values.

    Returns:
        list[float]: The decoded floats.

    Examples:
        >>> decode_floats([1.5, "inf"])  # [1.5, inf]
    """
    return [float(v) for v in values]


def random_state_to_json(rng: random.Random | None) -> list[Any] | None:
    """Return a ``random.Random`` generator's state as JSON-safe lists, or None for no generator.

    Args:
        rng (random.Random | None): Generator to capture.

    Returns:
        list[Any] | None: ``[version, internal_state, gauss_next]`` from ``getstate()``.

    Examples:
        >>> random_state_to_json(random.Random(0))[0]  # 3
    """
    if rng is None:
        return None
    version, internal, gauss_next = rng.getstate()
    return [version, list(internal), gauss_next]


def random_state_from_json(state: list[Any] | None) -> random.Random | None:
    """Rebuild a ``random.Random`` from ``random_state_to_json`` output.

    Args:
        state (list[Any] | None): Saved state, or None for no generator.

    Returns:
        random.Random | None: A generator that continues the saved stream.

    Examples:
        >>> rng = random.Random(0)
        >>> random_state_from_json(random_state_to_json(rng)).random() == rng.random()  # True
    """
    if state is None:
        return None
    version, internal, gauss_next = state
    rng = random.Random()  # noqa: S311 -- non-cryptographic
    rng.setstate((version, tuple(internal), gauss_next))
    return rng
