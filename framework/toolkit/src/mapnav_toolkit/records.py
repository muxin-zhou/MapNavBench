"""A harness's record files: files replaced atomically (``atomic_bytes``), the one JSON writer (``write_json``), the
toolkit's canonical JSON (``canonical_json``, ``canonical_line``) and the JSON form of any value the methods record
(``to_jsonable``). A trip's event log and the usage totals of its model
calls are the agent core's (``mapnav_agent.events``)."""
from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping


def _strict_json_value(value: Any, path: str = "$") -> None:
    """Refuse anything that is not already JSON: no tuple, set, NaN or infinity, no key that is not a string."""
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError(f"{path}: not a finite number: {value!r}")
        return
    if isinstance(value, list):
        for i, item in enumerate(value):
            _strict_json_value(item, f"{path}[{i}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{path}: a key that is not a string: {key!r}")
            _strict_json_value(item, f"{path}.{key}")
        return
    raise ValueError(f"{path}: not a JSON value: {type(value).__name__}")


def canonical_json(value: Any) -> str:
    """The canonical JSON text of a value that is already JSON (dict, list, str, int, finite float, bool, None; a
    tuple or a set is refused, not coerced): keys sorted, no spaces, non-ASCII text as it is (UTF-8 when encoded, no
    Unicode normalisation), a float as Python's shortest repr. Byte for byte the agent core's
    ``mapnav_agent.canonical.canonical_json`` on every value both accept; the toolkit may not import it
    (MAINTAINING.md 2.3), so this is its own copy (docs/KNOWN_GAPS.md: the agent core's should import this one)."""
    _strict_json_value(value)
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def canonical_line(value: Any) -> bytes:
    """One canonical JSON line: ``canonical_json`` in UTF-8 and a ``\n`` (a JSON-lines record)."""
    return (canonical_json(value) + "\n").encode("utf-8")


def to_jsonable(value: Any) -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return to_jsonable(dataclasses.asdict(value))
    if isinstance(value, Mapping):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [to_jsonable(v) for v in (sorted(value) if isinstance(value, (set, frozenset)) else value)]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, bytes):
        return {"byte_length": len(value)}
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return repr(value)


def atomic_bytes(path: str | Path, content: bytes) -> None:
    """Replace a file atomically: a temporary file in its folder, flushed to disk, then moved into place."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".pending-", dir=target.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
        directory_fd = os.open(target.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def write_json(path: str | Path, value: Any, *, sort_keys: bool = False, ensure_ascii: bool = False,
               strict: bool = False) -> None:
    """Write `value` as an indented, newline-terminated UTF-8 JSON document, replaced atomically (atomic_bytes).

    The value is written in its JSON form (to_jsonable) unless `strict`: a strict document must already be JSON, and
    NaN or an infinity is refused. `sort_keys` and `ensure_ascii` keep each record's format: the run ledger's and the
    Jev checks' documents sort their keys, the gateways' call records sort them and escape non-ASCII text."""
    data = value if strict else to_jsonable(value)
    text = json.dumps(data, indent=2, sort_keys=sort_keys, ensure_ascii=ensure_ascii, allow_nan=not strict)
    atomic_bytes(path, (text + "\n").encode("utf-8"))
