"""Strict JSON contracts of map artifacts: finiteness and duplicate-key checks, and the one error type of a
broken contract (``ContractError``; ``runtime`` raises it too)."""
from __future__ import annotations

import json
import math
from typing import Any, Mapping


class ContractError(ValueError):
    """A document or an input violates its contract (a map artifact, a model reply, a runtime input)."""


def finite_json(value: Any, path: str = "$") -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ContractError(f"{path}: numeric values must be finite")
    if isinstance(value, Mapping):
        for k, v in value.items():
            if not isinstance(k, str):
                raise ContractError(f"{path}: JSON object keys must be strings")
            finite_json(v, f"{path}.{k}")
    elif isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            finite_json(v, f"{path}[{i}]")
    elif value is not None and not isinstance(value, (str, int, float, bool)):
        raise ContractError(f"{path}: not a JSON value")


def strict_json_loads(text: str) -> Any:
    def duplicate_guard(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ContractError(f"duplicate JSON key: {key}")
            result[key] = value
        return result
    def reject_constant(value):
        raise ContractError(f"nonfinite JSON number: {value}")
    try:
        result = json.loads(text, object_pairs_hook=duplicate_guard, parse_constant=reject_constant)
    except json.JSONDecodeError as exc:
        raise ContractError(f"invalid JSON: {exc.msg}") from exc
    finite_json(result)
    return result
