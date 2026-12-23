"""A design's record files (mapnav_toolkit.records): JSON files written whole, the JSON form of values."""
import json
from dataclasses import dataclass
from pathlib import Path

import pytest

from mapnav_toolkit.records import to_jsonable, write_json


@dataclass(frozen=True)
class Point:
    x: float
    tags: frozenset


def test_values_take_their_json_form():
    value = {"p": Point(1.5, frozenset({"b", "a"})), 3: (Path("/x"), b"abc", None), "o": object.__class__}
    assert to_jsonable(value) == {"p": {"x": 1.5, "tags": ["a", "b"]}, "3": ["/x", {"byte_length": 3}, None],
                                  "o": "<class 'type'>"}


def test_json_files_are_written_whole(tmp_path):
    path = tmp_path / "deep" / "result.json"
    write_json(path, {"termination": "arrival_declared", "views": ("a", "b")})
    assert json.loads(path.read_text()) == {"termination": "arrival_declared", "views": ["a", "b"]}
    assert path.read_text().endswith("\n") and [p.name for p in path.parent.iterdir()] == ["result.json"]


def test_one_writer_keeps_each_records_format(tmp_path):
    value = {"b": 1.5, "a": "°", "c": (1, 2)}
    write_json(tmp_path / "record.json", value)                                   # a design's record
    assert (tmp_path / "record.json").read_text(encoding="utf-8") == \
        '{\n  "b": 1.5,\n  "a": "°",\n  "c": [\n    1,\n    2\n  ]\n}\n'
    write_json(tmp_path / "ledger.json", value, sort_keys=True, strict=True)      # the run ledger, the Jev checks
    assert (tmp_path / "ledger.json").read_text(encoding="utf-8") == \
        '{\n  "a": "°",\n  "b": 1.5,\n  "c": [\n    1,\n    2\n  ]\n}\n'
    write_json(tmp_path / "call.json", value, sort_keys=True, ensure_ascii=True)  # a gateway's call record
    assert (tmp_path / "call.json").read_text(encoding="utf-8") == \
        '{\n  "a": "\\u00b0",\n  "b": 1.5,\n  "c": [\n    1,\n    2\n  ]\n}\n'


def test_a_strict_document_must_already_be_json(tmp_path):
    with pytest.raises(ValueError):
        write_json(tmp_path / "x.json", {"v": float("nan")}, strict=True)
    with pytest.raises(TypeError):
        write_json(tmp_path / "x.json", {"v": {1}}, strict=True)
    assert list(tmp_path.iterdir()) == []                         # nothing written, no temporary file left
    write_json(tmp_path / "x.json", {"v": {1}, "n": float("nan")})  # a record takes its JSON form
    assert (tmp_path / "x.json").read_text() == '{\n  "v": [\n    1\n  ],\n  "n": NaN\n}\n'


def test_the_canonical_json_is_the_agent_core_s_byte_for_byte_and_refuses_what_is_not_json():
    from mapnav_agent.canonical import canonical_json as agent_canonical_json
    from mapnav_toolkit.records import canonical_json, canonical_line
    values = [{"b": [1, 2.5, -0.0, 1e-07, 3e20], "a": {"é": "café ☕", "z": None, "t": True}}, [], "", 0,
              {"k": "line\nbreak \"quoted\" \\ back sep"}, 0.1 + 0.2, 12345678901234567890]
    for value in values:
        assert canonical_json(value) == agent_canonical_json(value)
    assert canonical_json(values[0]) == ('{"a":{"t":true,"z":null,"é":"café ☕"},"b":[1,2.5,-0.0,1e-07,3e+20]}')
    assert canonical_line({"x": "é"}) == '{"x":"é"}\n'.encode("utf-8")
    for bad, why in (((1, 2), "not a JSON value: tuple"), ({"s": {1}}, r"\$\.s: not a JSON value: set"),
                     ([float("nan")], r"\$\[0\]: not a finite number"), ({1: "a"}, "a key that is not a string"),
                     ({"x": float("inf")}, "not a finite number")):
        with pytest.raises(ValueError, match=why):
            canonical_json(bad)
