"""Every JSON Schema file of the repository holds each key once per object.

``json.loads`` keeps the LAST of two equal keys and drops the first without a word, so a second ``"identity"`` under
``properties`` silently replaced the first (episode_record.schema.json until 2026-10-22). Each schema file is loaded
here with an ``object_pairs_hook`` that refuses a key seen twice in one object.

The schema files: every tracked file under ``configs/schemas/`` that ends in ``.json`` (the schemas and their examples) and every
tracked ``*.schema.json`` anywhere else (the episode record's, the toolkit's topology schema)."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess

import pytest

REPO = Path(__file__).resolve().parents[1]


def schema_files() -> list:
    done = subprocess.run(["git", "-C", str(REPO), "ls-files"], capture_output=True, text=True)
    if done.returncode != 0:
        pytest.skip("not a git checkout")
    listed = done.stdout
    names = [n for n in listed.splitlines() if n.endswith(".schema.json") or (n.startswith("configs/schemas/")
                                                                               and n.endswith(".json"))]
    return sorted(REPO / n for n in names if (REPO / n).is_file())


class DuplicateKey(ValueError):
    pass


def _refuse_duplicates(pairs):
    seen = {}
    for key, value in pairs:
        if key in seen:
            raise DuplicateKey(f"key {key!r} appears twice in one object")
        seen[key] = value
    return seen


def load_strict(path: Path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_refuse_duplicates)


def test_the_strict_loader_refuses_a_key_twice_in_one_object():
    with pytest.raises(DuplicateKey, match="'identity'"):
        json.loads('{"properties": {"identity": {}, "ids": {}, "identity": {"type": "object"}}}',
                   object_pairs_hook=_refuse_duplicates)
    assert json.loads('{"a": {"x": 1}, "b": {"x": 2}}', object_pairs_hook=_refuse_duplicates) == {"a": {"x": 1},
                                                                                                  "b": {"x": 2}}


def test_every_schema_file_holds_each_key_once_per_object():
    files = schema_files()
    names = {p.relative_to(REPO).as_posix() for p in files}
    assert "framework/eval/src/mapnav_eval/score/episode_record.schema.json" in names
    assert "configs/schemas/events/v1/envelope.schema.json" in names and len(files) >= 30
    problems = []
    for path in files:
        try:
            load_strict(path)
        except DuplicateKey as exc:
            problems.append(f"{path.relative_to(REPO)}: {exc}")
    assert not problems, problems
