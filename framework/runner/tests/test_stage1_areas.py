"""The six Stage-1 MapLadder areas this repository holds (owner decisions O24, O29, O30 and O32): their manifests under
data/mapladder/, their split and dataset version, their success zones and what a development area's manifest shows
of its episodes; with the MapLadder archives at hand (``MAPNAV_MAPLADDER_ARCHIVES``: their folders, separated by
``os.pathsep``), every area prepared from its pinned version and its pinned episodes drawn again."""
import json
import math
import os
from pathlib import Path
import re
import shutil

import pytest

from mapnav_runner import areas, episode_draw, machine as machine_mod, mapladder_closures

# area: (split, MapLadder version, its engine): O24 as amended by O32; O29 (outdoors), O32 (indoors) as amended by O92
# and O93 (2.6.1, whose N02, H2 and I13 engine 1.7.3 drew), O98 and O99 (I13's and BUDAPEST_1's L0, L2, L3 and L4 drawn
# by engine 1.8.0, each on its own world), fw-63 (N02's five maps drawn by engine 1.8.0, RQ3's area)
STAGE1 = {"mlA": ("dev", "2.5.0", "1.7.1"), "mlC": ("dev", "2.5.0", "1.7.1"), "mlBUDAPEST1": ("test", "2.5.0", "1.8.0"),
          "mlH2": ("dev", "2.6.1", "1.7.3"), "mlN02": ("dev", "2.6.1", "1.8.0"), "mlI13": ("test", "2.6.1", "1.8.0")}
# the levels each area's manifest names a parse for: area C's five (27 Oct), areas A's and BUDAPEST_1's five and H2's
# and I13's L0-L2 (3 and 4 Nov); H2's and I13's L3 and L4 of 2.6.1 (4 Nov); I13's and BUDAPEST_1's L0, L2, L3 and L4
# of engine 1.8.0 (16 Nov, O98, O99); N02's L0 of engine 1.8.0 (23 Nov, fw-63: its M0 read first, for RQ3); the two
# test areas' M3^A, L3A (9 Dec, O114: rule 5.62); N02's silent levels name no model reading since the clean round
# (W9, 18 Dec: their texts are W7's drawn texts, drawn_parses; Gemini's derived readings are no longer named)
PARSED = {"mlA": ["L0", "L1", "L2", "L3", "L4"], "mlC": ["L0", "L1", "L2", "L3", "L4"],
          "mlH2": ["L0", "L1", "L2", "L3", "L4"],
          # N02: its M0 and the redesign M0^B (L0B: its reading was pinned by 604712bb, which left this table as
          # it was); its silent levels name no model reading since the clean round (their texts are the drawn
          # reader's, ``drawn_parses``)
          "mlN02": ["L0", "L0B"],
          # the clean round (engine 1.8.1) drew BUDAPEST1's and I13's L2, L3 and L4 again: a level drawn again has no
          # model's reading (its old one read the old picture and is unpinned; the clean round reads the drawn
          # reader's exact text, ``drawn_parses``), and each L3A, made again from the new L3, has none
          "mlBUDAPEST1": ["L0", "L1"],
          "mlI13": ["L0", "L1"]}
# the areas whose episodes lie on their scene's free floor (O91: every indoor area; H2 and I13 4 Nov, N02 with 2.6.1)
FREE_FLOOR = ("mlH2", "mlI13", "mlN02")
# the Stage-2 Phase-1 test areas, whose manifests test_phase1_areas.py checks (the Phase-1 asset plan)
PHASE1 = ("mlD", "mlI24", "mlI36", "mlT1")
# the Stage-2 Phase-2 test area, whose manifest test_phase2_areas.py checks (the Phase-2 asset plan)
PHASE2 = ("mlI35",)


def test_the_stage1_areas_are_the_six_the_owner_chose():
    """Owner decisions O24 and O32: development areas A, C, H2 and N02, test areas BUDAPEST_1 and I13 (their ids:
    pending review, D6); every one of the repository's areas, area C, these six with the Phase-1 and Phase-2 test areas
    and then the BIM areas (P26, fw-26), is listed by ``machine.areas``."""
    from mapnav_runner import bim_areas
    assert areas.ids() == sorted([*STAGE1, *PHASE1, *PHASE2])
    assert machine_mod.areas() == ["C", *sorted([*STAGE1, *PHASE1, *PHASE2]), *bim_areas.ids()]


def test_every_scene_a_manifest_names_is_one_this_checkout_offers(tmp_path):
    """An area's Isaac stage is the prepared stage of the scene its manifest names (O90; BUDAPEST_1's VC+ scene,
    pending review): each named scene is offered by this checkout with no data at hand, its pins committed, so a
    machine without its data lists it as missing, never as unknown."""
    import mapnav_eval.scenes as sc
    env = sc.SceneEnv(store=tmp_path / "store")
    named = {a: areas.scene_of(a) for a in sorted(STAGE1)}
    assert named["mlH2"] == "grscenes:home_MV7J6NIKTKJZ2AABAAAAAEI8" and named["mlBUDAPEST1"] == "vcplus:BUDAPEST_1"
    for area, name in named.items():
        if name is not None:
            row = sc.get(name, env)
            assert row.name == name and row.state == "missing" and row.manifest is None, (area, row)
    assert not (tmp_path / "store").exists()


@pytest.mark.parametrize("area", sorted(STAGE1))
def test_each_stage1_manifest_pins_its_split_version_zones_and_episodes(area):
    """Owner decisions O29, O32, O92 and O93: the outdoor areas at MapLadder v2.5.0, the indoor ones at v2.6.1, drawn
    by its engine 1.7.3 (I13 is valid at every level from 2.6.0's engine on), each valid at every level; every file and
    its episodes pinned (30 rows of this checkout's generator, and 5 more for each trip of a closure record its manifest
    pins, fw-62, and one more for each such trip at its closure's silent level, fw-64), its success zones in the scorer config in its dataset
    config's setting (O25); a development area's manifest shows each episode with its walk cap from its frozen length
    (O31), a test area's nothing of its episodes (O24); a development area's request file approved (O54; area C's first
    held only route C-3's goal, O37), a test area's too (O94: its file in its sealed store, its manifest pins it and
    names the decision, nothing of its sentences); the parses ``PARSED`` names: every area's of all five levels (the test areas' L3A none: the clean round drew their L3 again); a free
    floor pinned by the areas ``FREE_FLOOR`` names (O91) and no other."""
    from mapnav_eval.run_config import WALK_CAP_ROUTE, walk_cap_m
    from mapnav_eval.score import success_zones
    split, version, engine = STAGE1[area]
    doc = areas.read_manifest(area)
    ds = doc["dataset"]
    assert (doc["split"], ds["version"], ds["hub_tag"], ds["engine"]) == (split, version, f"v{version}", engine)
    assert all(ds["valid"].values()) and all(f["from"].startswith(f"data/{ds['config']}/{ds['area']}/")
                                             for f in doc["files"].values())
    setting = "indoor" if ds["config"].startswith("indoor") else "outdoor"
    assert success_zones(f"area_{area}")["scale"] == setting
    ep = doc["episodes"]
    record = mapladder_closures.read_record(area) if doc.get(areas.CLOSURES_KEY) else {"closures": [], "trips": []}
    silent = {c["id"] for c in record["closures"] if c.get("silent")}
    given = [t["slot"] for t in record["trips"]]
    given_rows = sum(
        5 + (t["closure"] in silent) + sum(cid in silent for cid in (t.get("extra_closures") or ()))
        for t in record["trips"]
    )
    assert (ep["rows"], ep["generator"], ep["seed"]) == (30 + given_rows, episode_draw.GENERATOR, episode_draw.SEED)
    parsed = [L for L, p in doc["parses"].items() if p]
    assert parsed == PARSED.get(area, [])
    assert bool(doc.get(areas.FREE_FLOOR_KEY)) == (area in FREE_FLOOR) and not areas.manifest_problems(doc, area)
    if split == "dev":
        assert doc["requests"]["approved"] == "O54"
        assert [s["ladder_episode"] for s in ep["summary"]] == [f"area_{area}-dev-{i:04d}"
                                                                for i in (*range(1, 7), *given)]
        # the summary's cap is the row's (run_config.row_walk_cap): walk_cap_m of L*, raised to 1.5 R by the trip's
        # drawn route R where WALK_CAP_ROUTE is on (cr/goals; the area check measures each row's own R)
        assert all((s["walk_cap_m"] == walk_cap_m(s["ref_length_m"]) or (WALK_CAP_ROUTE and s["walk_cap_m"]
                    > walk_cap_m(s["ref_length_m"]))) and s["ref_length_m"] > 0
                   and s["d_start_goal_footprint_m"] > s["start_more_than_m"] for s in ep["summary"])
    else:
        assert doc["requests"]["approved"] == "O94" and "summary" not in ep


def test_the_licence_pending_floor_says_so_in_its_manifest():
    """N02 (the NVIDIA Isaac Sim 5.1 Office floor) is not part of this release: its manifest says so (its licence
    field), from the dataset's index, so nothing of its maps or captures goes into a public release (O32)."""
    assert areas.read_manifest("mlN02")["dataset"]["license"] == "pending"


def _archives() -> dict:
    out = {}
    for folder in filter(None, os.environ.get("MAPNAV_MAPLADDER_ARCHIVES", "").split(os.pathsep)):
        out[(Path(folder) / "DATASET_VERSION").read_text().strip()] = Path(folder)
    return out


def _hub_of(archives: dict, hub: Path) -> Path:
    """A stand-in of the Hub dataset (``mapladder_fixture.use_hub``) holding every Stage-1 area's maps where the Hub
    holds them, each the archive's file its pin was taken from (byte for byte the Hub's: README_ARCHIVE.md)."""
    for area in STAGE1:
        doc = areas.read_manifest(area)
        ds = doc["dataset"]
        for rel in areas.HUB_MAPS:
            target = hub / "datasets" / areas.HUB_REPO / "resolve" / ds["hub_tag"] / areas.hub_path(ds, rel)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(archives[ds["version"]] / doc["files"][rel]["from"], target)
    return hub


@pytest.mark.skipif(not os.environ.get("MAPNAV_MAPLADDER_ARCHIVES"),
                    reason="needs the MapLadder 2.5.0 and 2.6.1 archives (MAPNAV_MAPLADDER_ARCHIVES)")
def test_the_stage1_areas_are_prepared_and_drawn_again_from_their_archives(tmp_path, monkeypatch):
    """With the archives at hand: every Stage-1 area prepares as pinned, its truth from the archive of its pinned
    version and its maps from a stand-in of the Hub holding the archive's, draws its pinned episodes again and passes
    its check; but an area whose draw needs what no archive holds, its approved request file (O54: a development
    area's, which a machine's store holds) or its free floor (O91, made from its Isaac stage): its draw is refused,
    naming the command that gives it (its episodes are drawn again by ``./mapnav area check`` on a machine whose store
    holds them)."""
    import mapladder_fixture as F
    archives = _archives()
    missing = sorted({STAGE1[a][1] for a in STAGE1} - set(archives))
    assert not missing, f"MAPNAV_MAPLADDER_ARCHIVES lacks the MapLadder archives {missing}"
    F.use_hub(monkeypatch, _hub_of(archives, tmp_path / "hub"))
    m = machine_mod.Machine(area_store=tmp_path / "areas", sealed_area_store=tmp_path / "sealed")
    monkeypatch.setattr(areas, "_MACHINE", m)
    try:
        for area, (_, version, _) in sorted(STAGE1.items()):
            areas.prepare(area, archives[version], machine=m)
            doc = areas.read_manifest(area)
            if doc["requests"] or doc.get(areas.FREE_FLOOR_KEY):        # the request file is read first
                needs = (f"./mapnav area draw {area} --requests FILE" if doc["requests"]
                         else f"./mapnav area floor {area}")
                with pytest.raises(areas.AreaRefused, match=re.escape(needs)):
                    areas.draw(area, machine=m)
                continue
            areas.draw(area, machine=m)
            assert not [line for line in areas.check(area, m) if line[0] == areas.FAIL], area
    finally:
        for store in (m.area_store, m.sealed_area_store):
            if store.exists():
                areas.unseal(store)


@pytest.mark.skipif(not os.environ.get("MAPNAV_STAGE1_PROFILE"),
                    reason="needs a machine profile whose two area stores hold the six areas (MAPNAV_STAGE1_PROFILE)")
@pytest.mark.parametrize("area", sorted(STAGE1))
def test_each_area_draws_its_pinned_episodes_from_its_store_and_a_slot_fix_changes_its_own_slot_alone(area):
    """With the areas' stores at hand (``MAPNAV_STAGE1_PROFILE``: a machine profile whose two stores hold the six
    areas prepared; read only, nothing is written, and an assertion names ids, slots and hashes only, never a row: a
    test area's are sealed, O24): the draw without slot fixes is the policy's and gives the area's pinned episodes
    byte for byte; an area whose manifest pins the owner's slot fixes (O97) gives its pin with them, and the policy's
    draw differs from it in the fixed slots' rows alone, each fixed goal a goal of the area's pool with its sentence
    in the area's approved request file, each fixed start a G* node no other episode starts at, and each fixed slot
    in the policy's cell; a fixed slot that carries the owner's start shift (O101) starts at its start node's point
    moved by exactly that shift, as its rows record."""
    import dataclasses
    import hashlib
    from mapnav_runner import area_requests

    def digest(rows):
        return hashlib.sha256(episode_draw.rows_bytes(rows)).hexdigest()

    def by_slot(rows):
        return {s: [r for r in rows if r["slot"] == s] for s in sorted({r["slot"] for r in rows})}
    m = machine_mod.load(os.environ["MAPNAV_STAGE1_PROFILE"])
    manifest = areas.read_manifest(area)
    pinned, data = areas.read_rows(area, m), areas.area_data(area, m, manifest)
    assert digest(pinned) == manifest["episodes"]["sha256"]
    policy, _ = episode_draw.draw(dataclasses.replace(data, slot_fixes=None))
    fixes = (data.slot_fixes or {}).get("fixes") or []
    if not fixes:
        assert digest(policy) == manifest["episodes"]["sha256"], area
        return
    assert digest(episode_draw.draw(data)[0]) == manifest["episodes"]["sha256"], area
    a, b = by_slot(policy), by_slot(pinned)
    assert [s for s in a if episode_draw.rows_bytes(a[s]) != episode_draw.rows_bytes(b[s])] == \
        sorted(f["slot"] for f in fixes), area
    goals = {g["id"] for g in episode_draw.Walks(data).goals}
    nodes = {n["id"] for n in data.gstar["nodes"]}
    pos = {n["id"]: (n["x"], n["y"]) for n in data.gstar["nodes"]}
    starts = [r["start"]["node"] for r in pinned if r["map_level"] == "L1"]
    for f in fixes:
        rows, cells = b[f["slot"]], {(r["cell"]["length_class"], r["cell"]["start_class"]) for r in a[f["slot"]]}
        assert f["goal"] in goals and {r["goal"]["destination_id"] for r in rows} == {f["goal"]}, (area, f["slot"])
        assert area_requests.request_of(data.requests, f["goal"])[0] is not None, (area, f["slot"])
        assert f["start"] in nodes and {r["start"]["node"] for r in rows} == {f["start"]}, (area, f["slot"])
        assert starts.count(f["start"]) == 1, (area, f["slot"])
        assert {(r["cell"]["length_class"], r["cell"]["start_class"]) for r in rows} == cells, (area, f["slot"])
        if f.get(episode_draw.SLOT_FIX_SHIFT):              # O101: its start node's point moved by the pinned shift
            point = tuple(round(v, 3) for v in pos[f["start"]])
            want = episode_draw.shifted_start(point, f[episode_draw.SLOT_FIX_SHIFT])
            assert {(r["start"]["x"], r["start"]["y"]) for r in rows} == {want}, (area, f["slot"])
            assert {r["start_shift"]["start_moved_m"] for r in rows} == {round(math.dist(want, point), 3)}, \
                (area, f["slot"])


@pytest.mark.skipif(not os.environ.get("MAPNAV_STAGE1_PROFILE"),
                    reason="needs a machine profile whose two area stores hold the six areas (MAPNAV_STAGE1_PROFILE)")
@pytest.mark.parametrize("area", sorted(STAGE1))
def test_an_oracle_row_tells_the_warps_words_on_every_plain_level(area):
    """O102 and W1b on the areas' own files (read only; an assertion names levels and counts, never a row): each
    level's drawing as the relay builds it (``oracle_rows.level_drawing``); L0 and L1 of every area are plain, and of
    the two test areas (engine 1.8.0) L2, L3 and L4 not (W1b: L2 draws its ways 10 to 17 px from the warp's image, L3
    a subgraph of G*; plain is every way and mark drawn within 3 px of the warp's image). On a
    plain level the oracle source given the level's drawing (the relay's since O102) tells what the source without it
    told before, so for the true pose at every metre of every episode's reference route, facing along it and turned,
    the numbers and the words told (``start_pose_words``) are the warp's byte for byte."""
    from mapnav_agent.prompt_text import start_pose_words
    from mapnav_eval.score import EvalChannel
    from mapnav_runner import oracle_rows

    class At:
        """An in-process simulator as the oracle source reads it, at the pose the test sets."""
        pose: dict = {}

        def _oracle_true_pose(self):
            return dict(self.pose)

        def sim_time(self):
            return 0.0
    at = At()
    m = machine_mod.load(os.environ["MAPNAV_STAGE1_PROFILE"])
    gstar = areas.truth_files(area, machine=m)["gt_directory"] / "gt_graph.json"
    rows = areas.read_rows(area, m)
    poses = []
    for r in rows:
        if r["map_level"] != "L1":
            continue                                  # the route and the start are the same at every level
        line = [(float(x), float(y)) for x, y in r["reference_route"]["polyline"]]
        poses.append((float(r["start"]["x"]), float(r["start"]["y"]), float(r["start"]["yaw_deg"])))
        for (x0, y0), (x1, y1) in zip(line, line[1:]):
            n = max(1, math.ceil(math.dist((x0, y0), (x1, y1))))
            yaw = math.degrees(math.atan2(y1 - y0, x1 - x0))
            for k in range(n):
                t = k / n
                poses += [(x0 + t * (x1 - x0), y0 + t * (y1 - y0), yaw + turn) for turn in (0.0, 90.0, -135.0)]
    assert len(poses) > 100
    plain = {}
    for level in ("L0", "L1", "L2", "L3", "L4"):
        files = areas.level_files(area, level, machine=m)
        drawing = oracle_rows.level_drawing(files, gstar)
        plain[level] = drawing.plain
        if not drawing.plain:
            continue
        told = EvalChannel(at).oracle_source(warp=files["warp"], drawing=drawing)
        before = EvalChannel(at).oracle_source(warp=files["warp"])
        assert (told.info["pose_frame"], before.info["pose_frame"]) == ("drawing", "warp")
        for x, y, yaw in poses:
            at.pose = {"x": x, "y": y, "yaw_deg": yaw}
            a, b = told.pose_map(), before.pose_map()
            assert a == b and set(a) == {"fx", "fy", "heading_map_deg"}, (area, level)
            assert start_pose_words(a) == start_pose_words(b), (area, level)
    assert plain["L0"] and plain["L1"], area
    if STAGE1[area][0] == "test":
        assert (plain["L2"], plain["L3"], plain["L4"]) == (False, False, False), area


def test_no_manifest_names_a_file_twice_or_a_store_path_outside_its_rules():
    for area in areas.ids():
        doc = json.loads(areas.manifest_path(area).read_text())
        froms = [f["from"] for f in doc["files"].values()]
        assert len(set(froms)) == len(froms) == len(areas.FILE_RULES)
