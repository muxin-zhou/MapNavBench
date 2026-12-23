"""Small closed JSON-schema validator for the localizers' public inputs (no coercion)."""
import math


def finite_number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def validate(value, schema, path="value"):
    kind = schema.get("type")
    valid = {"object": lambda: isinstance(value, dict), "array": lambda: isinstance(value, list),
             "number": lambda: finite_number(value),
             "integer": lambda: type(value) is int,
             "string": lambda: isinstance(value, str), "boolean": lambda: type(value) is bool}
    if kind and not valid[kind]():
        raise ValueError(f"{path}: expected {kind}")
    if kind == "object":
        props = schema.get("properties", {})
        if schema.get("additionalProperties") is False and value.keys() - props.keys():
            raise ValueError(f"{path}: unknown keys {sorted(value.keys() - props.keys())}")
        required = set(schema.get("required", []))
        for key, dependencies in schema.get("dependentRequired", {}).items():
            if key in value:
                required.update(dependencies)
        if required - value.keys():
            raise ValueError(f"{path}: missing {sorted(required - value.keys())}")
        for key in value.keys() & props.keys():
            validate(value[key], props[key], f"{path}.{key}")
    if kind == "array":
        if len(value) < schema.get("minItems", 0) or len(value) > schema.get("maxItems", math.inf):
            raise ValueError(f"{path}: wrong array length")
        for i, item in enumerate(value):
            validate(item, schema.get("items", {}), f"{path}[{i}]")
    if kind in ("integer", "number"):
        if value < schema.get("minimum", -math.inf) or value > schema.get("maximum", math.inf):
            raise ValueError(f"{path}: out of bounds")
        if "exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"]:
            raise ValueError(f"{path}: must be positive")
