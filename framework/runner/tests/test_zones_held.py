"""The goal zones of the pinned rows are the zones the pinned marks hold (clean round W2; the coordinator's order for the
second draw of the six test areas, 18 Dec: "the goal zones must not move in that draw: every zone_sha256 as it is").

With a store at hand (``MAPNAV_MARKS_STORE``: one split's store or both, os.pathsep between them, with their rows and
their marks files; an area none of them holds is not read), every pinned row of every area whose manifest pins marks
files has a goal zone (the sha256 of its members' footprints, as the marks compute it: ``mapladder_marks``,
``zone_sha256``) that a mark of the row's level holds. A level without a marks file holds no row here (N02 pins marks
for L0 and L1 alone, docs/KNOWN_GAPS.md: its rows on L2 to L4 and on its silent levels are not held); an area that
pins marks for all five levels has every row on them held. A goal with a member that has
no footprint (a hub: no mark holds its zone) is not held here. A mark that keeps a landmark's pieces holds no zone. Both
the rows and the marks are pinned, so a draw that moves a zone fails here until the marks are made again on purpose
(reports/W2/zone_hold.py also holds each row's zone, goal and start node against the rows pinned before a draw).
"""
import hashlib
import json
import os
from pathlib import Path

import pytest

from mapnav_eval.jsonl import jsonl_lines
from mapnav_runner import areas


def zone_sha256(goal):
    """The zone of a goal as the marks hold it, or None for a goal with a member that has no footprint."""
    if not all("footprint" in m for m in goal["members"]):
        return None
    return hashlib.sha256(json.dumps([m["footprint"] for m in goal["members"]],
                                     separators=(",", ":")).encode()).hexdigest()


def test_a_zone_is_the_sha256_of_its_members_footprints_and_a_hub_has_none():
    goal = {"members": [{"id": "a", "footprint": [[[0, 0], [1, 0], [1, 1]]]}, {"id": "b", "footprint": [[[2, 2]]]}]}
    want = hashlib.sha256(b'[[[[0,0],[1,0],[1,1]]],[[[2,2]]]]').hexdigest()
    assert zone_sha256(goal) == want
    moved = {"members": [{"id": "a", "footprint": [[[0, 0], [1, 0], [1, 2]]]}, goal["members"][1]]}
    assert zone_sha256(moved) != want
    assert zone_sha256({"members": [{"id": "hub"}]}) is None


@pytest.mark.skipif(not os.environ.get("MAPNAV_MARKS_STORE"),
                    reason="needs a store holding the rows and the marks files (MAPNAV_MARKS_STORE)")
def test_every_pinned_rows_goal_zone_is_a_zone_its_levels_marks_hold():
    stores = [Path(s) for s in os.environ["MAPNAV_MARKS_STORE"].split(os.pathsep) if s]
    seen = 0
    for area in areas.ids():
        doc = areas.read_manifest(area)
        folder = next((s / f"area_{area}" for s in stores if (s / f"area_{area}").is_dir()), None)
        if not areas.marks_files(doc) or not doc.get("episodes") or folder is None:
            continue
        held = {}
        for rel in areas.marks_files(doc):                 # its levels with a marks file (N02: L0 and L1 alone)
            marks = json.loads(areas.checked_file(folder, rel, doc).read_text())
            held[rel.split("/")[1]] = {(m.get("truth") or {}).get("zone_sha256") for m in marks["marks"]} - {None}
        on_held = 0
        rows_path = areas.checked_file(folder, areas.episodes_rel(doc["split"]), doc)
        for line in jsonl_lines(rows_path.read_text(encoding="utf-8")):
            if not line.strip():
                continue
            row = json.loads(line)
            zone = zone_sha256(row["goal"])
            if zone is None or row["map_level"] not in held:
                continue
            assert zone in held[row["map_level"]], (area, row["episode_id"])
            seen += 1
            on_held += 1
        assert on_held > 0, area                           # an area with marks files has rows they hold
    assert seen > 0
