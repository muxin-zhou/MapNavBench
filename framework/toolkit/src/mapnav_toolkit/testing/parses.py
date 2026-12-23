"""A stand-in parse cache for tests whose map the method's parse cache does not hold (``mapnav_toolkit.map_parse``):
one entry, keyed as the parse step keys it, whose provenance says it is a stand-in. A test points the parse step at it
(``monkeypatch.setattr(map_parse, "CACHE", folder)``)."""
from __future__ import annotations

import json
from pathlib import Path

from .. import map_parse


def cache_holding(folder: str | Path, map_path: str | Path, topology_path: str | Path) -> Path:
    """``folder`` as a parse cache holding the parse in ``topology_path`` (a raw parse) as the parse of ``map_path``."""
    key = map_parse.ParseKey.of(map_parse.sha256_of(map_path))
    entry_dir = Path(folder) / key.id
    entry_dir.mkdir(parents=True)
    raw = Path(topology_path).read_bytes()
    (entry_dir / map_parse.TOPOLOGY).write_bytes(raw)
    entry = {"format": map_parse.ENTRY_FORMAT, "key": key.as_dict(), "key_id": key.id,
             "topology_sha256": map_parse.sha256_of(entry_dir / map_parse.TOPOLOGY),
             "provenance": {"stand_in": "a test's parse cache (mapnav_toolkit.testing.parses)"}}
    (entry_dir / map_parse.ENTRY).write_text(json.dumps(entry, indent=2) + "\n")
    return Path(folder)
