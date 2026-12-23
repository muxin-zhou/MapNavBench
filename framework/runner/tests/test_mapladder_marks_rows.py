"""A marks file's goal zones come from the episode rows its manifest pins beside it (clean round, W3; the coordinator's
decision of 18 Dec). The marks builder (``mapladder_marks.build``) takes each goal's zone from the area's rows
(``read_rows``): a mark under the zone rule records the digest of the zone and the trips whose rows gave it
(``zone_sha256``, ``zone_trips``), and its ``footprint_world`` is that zone split between the mark's rings. Marks
built from other rows than the pinned ones disagree with them (F17 of the clean round: I24's marks files kept two goal
moves that the rows of record never took, in 24 marks' ``zone_trips``). Offline: the check itself, on a made-up
area. With the stores at hand (``MAPNAV_MARKS_STORE``, as in test_mapladder_marks.py), for every area whose manifest
pins marks files and rows: the rows and each marks file as pinned; every zone-rule mark's goal in the rows, with the
rows' digest and trips; every drawn mark of a goal the rows hold under the zone rule (a goal whose zone meets none of
its drawn pieces keeps the pieces rule: none does; one that ever does is for the helper who keeps the rows to
settle)."""
import hashlib
import json
import os
from pathlib import Path

import pytest

from mapnav_runner import areas, mapladder_marks as MK


def zone_problems(folder: Path, doc: dict) -> list:
    """What in the area's pinned marks files does not come from its pinned rows (empty: everything does)."""
    areas.checked_file(folder, areas.episodes_rel(doc["split"]), doc)
    rows = MK.read_rows(folder)
    out = []
    for rel in areas.marks_files(doc):
        level = rel.split("/")[1]
        marks = json.loads(areas.checked_file(folder, rel, doc).read_text())
        for k, m in enumerate(marks["marks"]):
            t, z = m["truth"], rows.get(m["landmark"])
            if t["footprint_rule"] == MK.RULE_ZONE:
                if z is None:
                    out.append(f"{level} mark {k}: a zone of a goal the rows do not hold")
                elif t["zone_sha256"] != z["sha256"]:
                    out.append(f"{level} mark {k}: its zone_sha256 is not the rows' zone")
                elif t["zone_trips"] != z["trips"]:
                    out.append(f"{level} mark {k}: its zone_trips are not the trips of the rows")
            elif z is not None and m["pieces"] is not None:
                out.append(f"{level} mark {k}: a goal the rows hold, drawn, under the pieces rule")
    return out


def _pin(path: Path) -> dict:
    return {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size, "rule": "r"}


def test_the_check_finds_a_zone_its_rows_do_not_give(tmp_path):
    """A made-up area: one goal of two trips, its mark under the zone rule; the check passes, then finds a changed zone,
    changed trips, a goal the rows no longer hold and a goal under the pieces rule that the rows hold."""
    members = [{"footprint": [[[0, 0], [2, 0], [2, 2], [0, 2]]]}]
    lines = [{"ladder_episode": f"area_mlX-test-000{i}", "goal": {"destination_id": "g1", "members": members}}
             for i in (1, 2)]
    rows_file = tmp_path / "truth/episodes/test/episodes.jsonl"
    rows_file.parent.mkdir(parents=True)
    marks_file = tmp_path / "truth/L2/marks.json"
    marks_file.parent.mkdir(parents=True)
    zone = {"footprint_world": [[[0, 0], [2, 0], [2, 2], [0, 2]]], "footprint_rule": MK.RULE_ZONE,
            "zone_sha256": MK.zone_digest(members), "zone_trips": ["X-0001", "X-0002"]}

    def problems(rows, marks):
        rows_file.write_text("".join(json.dumps(r) + "\n" for r in rows))
        marks_file.write_text(json.dumps({"marks": marks}))
        doc = {"area": "mlX", "split": "test", "files": {}, "derived": {}, "episodes": _pin(rows_file),
               areas.MARKS_KEY: {"schema": MK.SCHEMA, "files": {"truth/L2/marks.json": _pin(marks_file)}}}
        return zone_problems(tmp_path, doc)

    mark = {"landmark": "g1", "pieces": [0], "truth": zone}
    assert problems(lines, [mark]) == []
    moved = [{"footprint": [[[0, 0], [3, 0], [3, 3], [0, 3]]]}]
    assert "zone_sha256" in problems([{**r, "goal": {**r["goal"], "members": moved}} for r in lines], [mark])[0]
    assert "zone_trips" in problems(lines[:1], [mark])[0]
    assert "do not hold" in problems([], [mark])[0]
    pieces = {"landmark": "g1", "pieces": [0], "truth": {**zone, "footprint_rule": MK.RULE_PIECES,
                                                         "zone_sha256": None, "zone_trips": []}}
    assert "pieces rule" in problems(lines, [pieces])[0]
    assert problems(lines, [{**pieces, "pieces": None}]) == []           # its word alone: no outline to hold a zone


def _store_folder(area: str):
    """The area's folder in the first store ``MAPNAV_MARKS_STORE`` names that holds it (os.pathsep between stores)."""
    for store in filter(None, os.environ.get("MAPNAV_MARKS_STORE", "").split(os.pathsep)):
        if (Path(store) / f"area_{area}").is_dir():
            return Path(store) / f"area_{area}"
    return None


MARKED = [a for a in areas.ids() if areas.marks_files(areas.read_manifest(a))]


@pytest.mark.skipif(not os.environ.get("MAPNAV_MARKS_STORE"),
                    reason="needs a store holding the marks files and the rows (MAPNAV_MARKS_STORE)")
@pytest.mark.parametrize("area", MARKED)
def test_every_pinned_marks_file_takes_its_goal_zones_from_the_rows_pinned_beside_it(area):
    doc = areas.read_manifest(area)
    folder = _store_folder(area)
    if folder is None or not doc.get("episodes"):
        pytest.skip(f"no store folder or no rows pinned for {area}")
    assert zone_problems(folder, doc) == []
