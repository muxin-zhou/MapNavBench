"""The clean round's final check and its judgment table (scripts/clean_round_judgment.py), offline: the three rules on
toy goals whose answers are known by hand (a plain level, a mark that reaches too far, a text that ends 4 cm outside
the zone, a hub drawn as one point, a node inside a piece of furniture beside a wall, a hub larger than the grid),
the table made from the areas' tables and the walks, the walks' commit, and what is refused.
With a store (``MAPNAV_MARKS_STORE`` and its machine profile): every pinned text is held to its level's files and
every trip has one goal on its five levels. Trip ids, anonymous goal keys and numbers only."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from shapely.geometry import Point, Polygon, box

from mapnav_runner import trip_set as TS
from mapnav_toolkit.testing.siblings import sibling

ROOT = Path(__file__).resolve().parents[1]
J = sibling(ROOT / "scripts" / "clean_round_judgment.py", "clean_round_judgment")
STORE = os.environ.get("MAPNAV_MARKS_STORE")
PX = 10.0                                           # the toy map: 10 picture px to the metre, 1000 px square
SIZE = (1000.0, 1000.0)
AREA_SLOTS = {"BUDAPEST1": 6, "I13": 6, "T1": 12, "D": 12, "I24": 12, "I36": 12}


class ToyArrival:
    """The scorer's arrival test on a toy goal: the distance to the zone, within r; ``far`` (a function of x, y) says
    which ground within r lies behind a wall (None: a goal without walls, as outdoors)."""

    def __init__(self, zone, r, far=None):
        self.zone, self.headline_m, self.far = zone, float(r), far
        self.walls = None if far is None else object()

    def __call__(self, x, y, z=None):
        d = float(Point(x, y).distance(self.zone))
        side = None if self.far is None or d > self.headline_m else ("far" if self.far(x, y) else "own")
        return d, side, d <= self.headline_m and side != "far"


EXTENT = (0.0, 0.0, 130.0, 100.0)                   # the toy area's ground, world metres (x0, y0, x1, y1)


def scene(monkeypatch, *, zone, mark, ends, plain=True, told=None, kinds=("building",), ground=None, far=None):
    """A toy level for ``judge``: world metres times ``PX`` are picture px (``told``: another telling), the zone and
    the mark as given (the mark in picture px), every grid point standable unless ``ground`` says otherwise, the
    area's ground ``EXTENT``, and the scorer's arrival test a ``ToyArrival`` of the zone (``far``: the ground behind
    a wall)."""
    J.whole_ground.cache_clear()                     # one area's ground per level and process: here one per scene
    monkeypatch.setattr(J, "ground_bounds", lambda area: EXTENT)
    to_px = told or (lambda xy: np.asarray(xy, float) * PX)
    frame = SimpleNamespace(plain=plain, size=SIZE, frac_to_world=lambda fx, fy: (fx * SIZE[0] / PX, fy * SIZE[1] / PX))
    monkeypatch.setattr(J, "goal_zone", lambda goal: zone)
    monkeypatch.setattr(J, "mark_of", lambda area, level, gid: (mark, set(kinds)))
    monkeypatch.setattr(J, "end_nodes", lambda area, level, goal: None if ends is None else [
        {"px": (x * PX, y * PX), "frac": (x * PX / SIZE[0], y * PX / SIZE[1])} for x, y in ends])
    monkeypatch.setattr(J, "px_to_world_warp", lambda area, level, uv: np.asarray(uv, float).reshape(-1, 2) / PX)
    monkeypatch.setattr(J, "told_px", lambda area, level, xy: np.asarray(to_px(xy), float).reshape(-1, 2))
    monkeypatch.setattr(J, "standable", ground or (lambda area, xy: np.ones(len(xy), bool)))
    monkeypatch.setattr(J, "drawing", lambda area, level: frame)
    monkeypatch.setattr(J, "arrival_of", lambda area, goal: ToyArrival(zone, goal["success_radius_m"], far))


def goal(r=3.0, **more):
    return {"destination_id": "g", "success_radius_m": r, "members": [], **more}


def square_px(x0, y0, x1, y1):
    return Polygon([(x0 * PX, y0 * PX), (x1 * PX, y0 * PX), (x1 * PX, y1 * PX), (x0 * PX, y1 * PX)])


def test_a_plain_level_whose_mark_is_the_goal_and_whose_text_ends_inside_the_zone_passes(monkeypatch):
    """The zone is a 2 m square, its mark the same square on the map, the text ends 2.5 m from it: all the ground told
    inside the mark is the zone (0 m beyond r), and the scorer takes a robot at the text's end. On a plain drawing the
    test is asked at the node's own place: one point, its exact distance."""
    scene(monkeypatch, zone=box(50, 50, 52, 52), mark=square_px(50, 50, 52, 52), ends=[(54.5, 51.0)])
    out = J.judge("T1", "L0", goal())
    assert (out["rule1"], out["rule1_beyond_m"]) == ("ok", 0.0)
    assert out["rule3"] == "ok" and out["rule3_m"] == out["rule3_least_m"] == out["rule3_node_m"] == 2.5
    assert (out["asked_at"], out["rule3_n_pts"], out["rule3_arriving_share"], out["rule3_far_share"]) == \
        ("node", 1, 1.0, 0.0)
    assert out["rule6"] == "n/a" and out["rule6_node"] is None and out["text"] == "ok"
    assert out["grid_margin_m"] == J.GRID[True][1] and out["grid_clipped"] is None


def test_rule_1_fails_when_ground_far_from_the_goal_is_told_inside_its_mark(monkeypatch):
    """The mark reaches past the zone: a robot told it stands inside the mark can stand 5 m from the goal (the grid's
    farthest point strictly inside the mark, at x = 57)."""
    scene(monkeypatch, zone=box(50, 50, 52, 52), mark=square_px(50, 50, 57.2, 52), ends=[(51.0, 51.0)])
    out = J.judge("T1", "L0", goal())
    assert out["rule1"] == "fail" and out["rule1_beyond_m"] == 2.0                 # 5 m from the zone, r = 3 m
    assert out["rule3"] == "ok" and out["rule3_node_m"] == 0.0


def test_a_text_that_ends_4_cm_outside_the_zone_fails_rule_3_on_a_plain_drawing(monkeypatch):
    """The case found on 18 Dec 2026 (two trips of one goal): the text's end lies 3.04 m from the zone, r = 3 m. On a
    plain drawing the node has one place and the scorer does not take a robot there: rule 3 fails, with no
    tolerance. On a sketch the same end is read off the sampled ground told at the node (here one grid point, 4 cm
    nearer: 3.0 m), with the page's tolerance, as a row property."""
    scene(monkeypatch, zone=box(50, 50, 52, 52), mark=square_px(50, 50, 52, 52), ends=[(55.04, 51.0)])
    out = J.judge("D", "L0", goal())
    assert out["rule3"] == "fail" and out["rule3_m"] == out["rule3_node_m"] == 3.04 > out["r"]
    assert (out["asked_at"], out["rule3_arriving_share"]) == ("node", 0.0)
    scene(monkeypatch, zone=box(50, 50, 52, 52), mark=square_px(50, 50, 52, 52), ends=[(55.04, 51.0)], plain=False)
    out = J.judge("D", "L3", goal())
    assert out["rule3"] == "ok" and out["rule3_m"] == 3.0 and out["asked_at"] == "told ground"
    assert out["rule3_node_m"] is None and (out["rule3_n_pts"], out["rule3_arriving_share"]) == (1, 1.0)


def test_the_tolerance_is_half_a_metre_outdoors_and_five_centimetres_indoors():
    assert J.rule_result(3.5, 3.0, True) == "ok" and J.rule_result(3.51, 3.0, True) == "fail"
    assert J.rule_result(1.05, 1.0, False) == "ok" and J.rule_result(1.06, 1.0, False) == "fail"


def test_on_a_sketch_a_hub_drawn_as_one_point_gives_rule_3_a_range_and_no_single_place(monkeypatch):
    """Every place within 8 m of (60, 51) is told at one map point, where the text ends its route: the ground told at
    the node reaches from near the zone to far beyond r, and a sketch has no "node's own place"."""
    hub = np.array([60.0, 51.0])

    def told(xy):
        xy = np.asarray(xy, float).reshape(-1, 2)
        out = xy * PX
        out[np.hypot(*(xy - hub).T) <= 8.0] = hub * PX
        return out
    scene(monkeypatch, zone=box(50, 50, 52, 52), mark=square_px(50, 50, 52, 52), ends=[tuple(hub)], plain=False,
          told=told)
    out = J.judge("T1", "L3", goal())
    assert out["rule3"] == "fail" and out["rule3_m"] >= 15.0                       # the hub's far rim
    assert out["rule3_least_m"] <= 0.5                                             # its near rim touches the zone
    assert out["rule3_node_m"] is None and out["rule6_node"] is None and out["asked_at"] == "told ground"
    assert out["rule3_n_pts"] > 500 and 0.05 < out["rule3_arriving_share"] < 0.5   # the part of the hub within r
    assert out["grid_margin_m"] is None and out["grid_clipped"] is None            # a sketch: the whole area's ground


def test_on_a_sketch_the_ground_told_at_a_place_is_found_wherever_in_the_area_it_lies(monkeypatch):
    """The case found on 18 Dec 2026 (one goal on L4): a hub's ground told at its node was a handful of points far
    apart, none at the edge of a 12 m window round the goal, so a window that grows "while its edge is used" never
    grew and the measure stopped at the window. Here three small patches are told at the node: one 9 m from the
    zone, one 33 m east, one 30 m north. The whole area is read, so both far patches count; the same for rule 1 when
    the mark stands over the node."""
    hub = np.array([60.0, 51.0])
    patches = np.array([[60.0, 51.0], [85.0, 51.0], [60.0, 80.0]])

    def told(xy):
        xy = np.asarray(xy, float).reshape(-1, 2)
        out = xy * PX
        near = (np.hypot(xy[:, None, 0] - patches[None, :, 0], xy[:, None, 1] - patches[None, :, 1]) <= 1.2).any(axis=1)
        out[near] = hub * PX
        return out
    scene(monkeypatch, zone=box(50, 50, 52, 52), mark=square_px(50, 50, 52, 52), ends=[tuple(hub)], plain=False,
          told=told)
    out = J.judge("T1", "L4", goal())
    assert 33.0 <= out["rule3_m"] <= 34.3 and out["rule3"] == "fail" and out["rule3_least_m"] <= 8.0
    assert out["rule3_n_pts"] >= 9 and out["rule3_arriving_share"] == 0.0
    assert (out["rule1"], out["rule1_beyond_m"]) == ("ok", 0.0)                    # the mark is the zone: no patch
    scene(monkeypatch, zone=box(50, 50, 52, 52), mark=square_px(59.5, 50.5, 60.5, 51.5), ends=[tuple(hub)],
          plain=False, told=told)
    out = J.judge("T1", "L4", goal())
    assert out["rule1"] == "fail" and 30.0 <= out["rule1_beyond_m"] <= 31.3        # the east patch, 33 m, r = 3 m


def test_on_a_plain_drawing_the_grid_grows_if_ground_it_uses_lies_at_its_edge_and_says_when_it_is_cut_off(monkeypatch):
    """The guard of the exact maps' local grid (on a real plain drawing one map point is one place, so the grid round
    the goal's things is complete; this telling is made up to reach past it): ground within 20 m of (60, 51) is told
    inside the mark, so the grid is doubled once and rule 1 reads the far rim, 28 m from the zone. With one doubling
    allowed and 60 m the table says the measure is cut off, and a judgment refuses such a table."""
    hub = np.array([60.0, 51.0])

    def told(radius):
        def f(xy):
            xy = np.asarray(xy, float).reshape(-1, 2)
            out = xy * PX
            out[np.hypot(*(xy - hub).T) <= radius] = hub * PX
            return out
        return f
    scene(monkeypatch, zone=box(50, 50, 52, 52), mark=square_px(59.5, 50.5, 60.5, 51.5), ends=[(51.0, 51.0)],
          told=told(20.0))
    out = J.judge("T1", "L1", goal())
    assert out["grid_margin_m"] == 24.0 and out["grid_clipped"] is None
    assert out["rule1"] == "fail" and 24.0 <= out["rule1_beyond_m"] <= 25.0        # 28 m from the zone, r = 3 m
    monkeypatch.setattr(J, "GROW_MAX", 1)
    scene(monkeypatch, zone=box(50, 50, 52, 52), mark=square_px(59.5, 50.5, 60.5, 51.5), ends=[(51.0, 51.0)],
          told=told(60.0))
    out = J.judge("T1", "L1", goal())
    assert out["grid_margin_m"] == 24.0 and out["grid_clipped"] == "yes"
    with pytest.raises(SystemExit, match="T1-0003 L1: its grid was still cut off"):
        J.assemble(tables(edit={("T1-0003", "L1"): {"grid_clipped": "yes"}}), {}, store="s", import_log="0" * 64)


def test_a_node_inside_a_piece_of_furniture_is_asked_at_the_nearest_ground_and_a_wall_there_fails_rule_6(monkeypatch):
    """Indoors the goal is a 0.6 m piece of furniture and its node lies inside its outline, where no body can stand
    and where the wall test says "own" without looking (the node's own place: 0 m, own side). The question is asked
    of the standable ground nearest the node. South of the furniture a wall stands between: a node near the south
    edge fails rule 6; a node near the north edge passes."""
    zone = box(50.0, 50.0, 50.6, 50.6)
    floor = lambda area, xy: ~((xy[:, 0] > 50.0) & (xy[:, 0] < 50.6) & (xy[:, 1] > 50.0) & (xy[:, 1] < 50.6))
    for node, rule6 in (((50.3, 50.1), "fail"), ((50.3, 50.5), "ok")):
        scene(monkeypatch, zone=zone, mark=square_px(50.0, 50.0, 50.6, 50.6), ends=[node], ground=floor,
              far=lambda x, y: y < 50.0)
        out = J.judge("I13", "L0", goal(r=1.0))
        assert out["asked_at"] == "nearest ground" and out["rule3_n_pts"] >= 1
        assert (out["rule3_node_m"], out["rule6_node"]) == (0.0, "own")           # the node's own place says nothing
        assert out["rule3"] == "ok" and out["rule3_m"] <= 0.1 and out["rule6"] == rule6, node
        assert out["rule3_far_share"] == (1.0 if rule6 == "fail" else 0.0)


def test_a_level_without_a_text_is_not_judged_and_a_text_without_the_goal_s_place_fails_rule_3(monkeypatch):
    scene(monkeypatch, zone=box(50, 50, 52, 52), mark=square_px(50, 50, 52, 52), ends=None)
    out = J.judge("T1", "L0", goal())
    assert (out["text"], out["rule3"], out["rule6"]) == ("none", "no text", "no text") and out["rule1"] == "ok"
    scene(monkeypatch, zone=box(50, 50, 52, 52), mark=square_px(50, 50, 52, 52), ends=[])
    out = J.judge("T1", "L0", goal())
    assert (out["text"], out["rule3"], out["rule6"]) == ("no place", "fail", "n/a")


def test_a_goal_without_a_mark_has_no_rule_1_result(monkeypatch):
    scene(monkeypatch, zone=box(50, 50, 52, 52), mark=None, ends=[(51.0, 51.0)])
    out = J.judge("T1", "L0", goal())
    assert (out["rule1"], out["rule1_beyond_m"]) == ("no mark", None) and out["rule3"] == "ok"


def test_an_icon_on_a_plain_level_with_no_told_ground_inside_is_read_at_its_centre(monkeypatch):
    """No standable ground is told inside the icon: its centre, through the warp, is the place (1 m from the zone)."""
    scene(monkeypatch, zone=box(50, 50, 52, 52), mark=square_px(52.9, 50.9, 53.1, 51.1), ends=[(51.0, 51.0)],
          kinds=("icon",), ground=lambda area, xy: np.hypot(xy[:, 0] - 53.0, xy[:, 1] - 51.0) > 0.5)
    out = J.judge("T1", "L0", goal())
    assert out["rule1"] == "ok" and out["rule1_beyond_m"] == 0.0


def test_the_rules_put_a_trip_out_on_their_own_levels_only():
    def per(**fail):
        return [{"level": L, **{k: ("fail" if L in fail.get(k, ()) else "ok") for k in TS.RULES}} for L in TS.LEVELS]
    assert not J.trip_out(per())
    for rule in TS.RULES:                           # the exact maps decide, the sketches are described
        assert J.trip_out(per(**{rule: ("L0",)})) and J.trip_out(per(**{rule: ("L1",)}))
        assert not J.trip_out(per(**{rule: ("L2", "L3", "L4")}))


# ----- the table --------------------------------------------------------------------------------------------------------
def tables(commit="a" * 40, texts="b" * 40, changed=0, edit=None):
    """Six areas' tables, every row passing; an area of 12 slots has six goals (slots s and s + 6 share one), an area
    of 6 has three. ``edit``: {(trip, level): {field: value}}."""
    out = {}
    for a, n in AREA_SLOTS.items():
        recs = []
        for s in range(1, n + 1):
            for L in TS.LEVELS:
                trip = f"{a}-{s:04d}"
                rec = {"trip": trip, "goal": f"{a}-G{(s - 1) % (n // 2) + 1}", "level": L, "rule1": "ok",
                       "rule3": "ok", "rule6": "n/a" if a in J.OUTDOOR else "ok"}
                rec.update((edit or {}).get((trip, L), {}))
                recs.append(rec)
        out[a] = ({"commit": commit, "changed": changed, "rows_sha256": rows_of(a), "texts": texts,
                   "table_sha256": f"{len(a) + 100:064x}"}, recs)
    return out


def rows_of(area):
    """The made-up hash these tests' tables name an area's rows by."""
    return f"{len(area):064x}"


def test_the_judgment_is_made_from_the_six_tables_and_the_walks_and_the_trip_set_s_code_takes_it():
    """Each walk comes with the commit it ran on; the table names it per trip and all of them in its header. Each
    comes with the rows it ran on, which must be its area's table's: rows drawn again since put the walk out."""
    walks = {"T1-0007": ("arrived", "d" * 40, rows_of("T1")), "T1-0008": ("failed", "d" * 40, rows_of("T1")),
             "I24-0008": ("arrived", "e" * 40, rows_of("I24"))}
    with pytest.raises(SystemExit, match="walks that ran on other rows than the tables judge: I24-0008, T1-0008 "):
        J.assemble(tables(), {**walks, "T1-0008": ("failed", "d" * 40, rows_of("I24")),
                              "I24-0008": ("arrived", "e" * 40, "9" * 64)}, store="a store", import_log="c" * 64)
    doc = J.assemble(tables(edit={("D-0011", "L0"): {"rule3": "fail"}}), walks, store="a store", import_log="c" * 64)
    assert TS.judgment_problems(doc) == [] and sorted(doc) == sorted(TS.HEADER)
    assert (doc["head"], doc["texts"], doc["store"], doc["decision"]) == ("a" * 40, "b" * 40, "a store", J.DECISION)
    assert doc["walks_heads"] == ["d" * 40, "e" * 40]
    assert (doc["trips"]["T1-0007"]["walk_commit"], doc["trips"]["I24-0008"]["walk_commit"],
            doc["trips"]["T1-0009"]["walk_commit"]) == ("d" * 40, "e" * 40, None)
    assert doc["rows"] == {f"ml{a}": f"{len(a):064x}" for a in AREA_SLOTS}
    assert doc["tables"] == {f"ml{a}": f"{len(a) + 100:064x}" for a in AREA_SLOTS}
    assert doc["trips"]["T1-0007"]["free_walk"] == "arrived" and doc["trips"]["T1-0008"]["free_walk"] == "failed"
    assert doc["trips"]["T1-0009"]["free_walk"] is None and doc["trips"]["D-0011"]["goal"] == "D-G5"
    assert doc["trips"]["D-0011"]["levels"]["L0"] == {"rule1": "ok", "rule3": "fail", "rule6": "n/a"}
    assert not TS.rules_verdict(doc["trips"]["D-0011"]["levels"])[0]
    assert list(doc["trips"])[:2] == ["BUDAPEST1-0001", "BUDAPEST1-0002"]         # by area, then slot


@pytest.mark.parametrize("make, why", [
    (lambda: {k: v for k, v in tables().items() if k != "D"}, "all six areas"),
    (lambda: {**tables(), "D": tables(commit="d" * 40)["D"]}, "commits"),
    (lambda: tables(changed=1), "tracked files changed"),
    (lambda: {**tables(), "D": tables(texts="e" * 40)["D"]}, "name the commit that holds them all"),
    (lambda: tables(edit={("T1-0003", "L4"): {"rule1": "no mark"}}), "T1-0003 L4: rule1 is 'no mark'"),
    (lambda: tables(edit={("I13-0002", "L2"): {"rule3": "no text"}}), "I13-0002 L2: rule3 is 'no text'"),
])
def test_a_judgment_is_refused(make, why):
    with pytest.raises(SystemExit, match=why):
        J.assemble(make(), {}, store="a store", import_log="c" * 64)


def test_a_summary_may_read_tables_of_a_changed_checkout_and_a_judgment_may_not():
    assert J.assemble(tables(changed=3), {}, store="s", import_log="0" * 64, strict=False)["head"] == "a" * 40
    with pytest.raises(SystemExit, match="walks of trips the tables do not hold: X9-0001"):
        J.assemble(tables(), {"X9-0001": ("arrived", "d" * 40, "0" * 64)}, store="s", import_log="0" * 64)


def test_a_table_without_walks_names_no_walks_commit():
    doc = J.assemble(tables(), {}, store="s", import_log="0" * 64)
    assert doc["walks_heads"] == [] and TS.judgment_problems(doc) == []
    assert all(t["free_walk"] is None and t["walk_commit"] is None for t in doc["trips"].values())


def _git(repo, *args):
    done = subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid",
                           "-c", "commit.gpgsign=false", *args], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def test_a_walk_s_commit_and_the_tables_are_of_one_history_with_nothing_that_may_decide_a_walk_changed(tmp_path,
                                                                                                     monkeypatch):
    """The import record keeps the walks' file by sha256 and, for every commit a walk ran on, the files that differ
    between it and the tables'. One of the two commits must hold the other: the walk's may be the earlier one or the
    later one (the second draw comes between the tables and the official walks), and a commit of another branch is
    refused. So is a difference in any
    file but the documents, the tests, the analysis and the clean round's own scripts, plan and judgment: the walker
    and the arrival test, and as much the scorer's configuration, the lock file or a file no list had named. An
    area's manifest may differ in its not-sound marks and in the hash of its rows' file alone: a row carries its
    mark, so drawing the marks again moves that hash. Any other key of the rows' pin (the seed, the generator, the
    number of rows) is a difference. That the rows walked are the rows judged is not held here: each walk names
    its rows (``read_walks``) and ``assemble`` holds them to the tables'."""
    repo = tmp_path / "repo"
    files = {"harnesses/reference/oracle_route/src/oracle_route/trip.py": "A = 1\n",
             "framework/eval/src/mapnav_eval/score/episode.py": "R = 1\n",
             "framework/eval/src/mapnav_eval/score/scorer_config.json": "{}\n",
             "framework/runner/src/mapnav_runner/spawn.py": "S = 1\n",
             "data/robots/cards/ideal_point.json": "{}\n", "uv.lock": "one\n", "new_kind_of_file.cfg": "one\n",
             "data/mapladder/area_mlD.json": json.dumps({"files": {"maps/L0/map.png": "p"},
                                                         "episodes": {"sha256": "r1", "seed": 7, "rows": 60},
                                                         "not_sound": []}),
             "docs/RULES.md": "one\n", "MAINTAINING.md": "one\n", "framework/eval/CHANGELOG.md": "one\n",
             "framework/runner/tests/test_x.py": "T = 1\n", "tests/test_y.py": "T = 1\n"}
    for rel, text in files.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text)
    _git(tmp_path, "init", "-q", "repo")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "the first walks")
    walked = _git(repo, "rev-parse", "HEAD")
    for rel in ("docs/RULES.md", "MAINTAINING.md", "framework/eval/CHANGELOG.md", "framework/runner/tests/test_x.py",
                "tests/test_y.py"):
        (repo / rel).write_text("two\n")
    _git(repo, "commit", "-q", "-am", "documents and tests, and two more walks")
    later = _git(repo, "rev-parse", "HEAD")
    (repo / "data" / "clean_round").mkdir()
    (repo / "data" / "clean_round" / "judgment.json").write_text("{}\n")
    (repo / "scripts").mkdir()
    (repo / "scripts" / "clean_round_plan.json").write_text("{}\n")
    (repo / "analysis" / "clean_round").mkdir(parents=True)
    (repo / "analysis" / "clean_round" / "trip_order.csv").write_text("block,trip\n")
    (repo / "data/mapladder/area_mlD.json").write_text(json.dumps(
        {"files": {"maps/L0/map.png": "p"}, "episodes": {"sha256": "r2", "seed": 7, "rows": 60},
         "not_sound": [{"slot": 5}]}))
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "the judgment, the marks, the plan's trips")
    head = _git(repo, "rev-parse", "HEAD")
    walks = tmp_path / "walks.jsonl"
    walks.write_text(json.dumps(walk(commit=walked)) + "\n" + json.dumps(walk("I24-0008", commit=later)) + "\n")
    monkeypatch.setattr(J, "REPO", repo)
    assert J.read_walks(walks) == {"T1-0007": ("arrived", walked, rows_of("T1")),
                                   "I24-0008": ("arrived", later, rows_of("I24"))}
    after = ["analysis/clean_round/trip_order.csv", "data/clean_round/judgment.json", "data/mapladder/area_mlD.json",
             "scripts/clean_round_plan.json"]
    rec = J.walks_record(walks, [walked, later, walked], head)
    assert rec == {"walks_sha256": hashlib.sha256(walks.read_bytes()).hexdigest(), "head": head,
                   "changed_since": {walked: sorted(after + ["MAINTAINING.md", "docs/RULES.md",
                                                             "framework/eval/CHANGELOG.md",
                                                             "framework/runner/tests/test_x.py", "tests/test_y.py"]),
                                     later: after}}
    assert J.walks_record(walks, [head], head)["changed_since"] == {head: []}
    assert J.walks_record(walks, [head], walked)["changed_since"] == {head: rec["changed_since"][walked]}  # the walk
    # is the later one: the same files differ
    _git(repo, "checkout", "-q", "-b", "aside", walked)
    (repo / "docs/RULES.md").write_text("another branch\n")
    _git(repo, "commit", "-q", "-am", "a commit of another branch: a document alone differs")
    aside = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "-")
    assert _git(repo, "rev-parse", "HEAD") == head
    for one, other in ((aside, head), (head, aside)):
        with pytest.raises(SystemExit, match="are not of one history: neither holds the other"):
            J.walks_record(walks, [one], other)
    for rel in ("harnesses/reference/oracle_route/src/oracle_route/trip.py",
                "framework/eval/src/mapnav_eval/score/episode.py",
                "framework/eval/src/mapnav_eval/score/scorer_config.json",
                "framework/runner/src/mapnav_runner/spawn.py", "data/robots/cards/ideal_point.json", "uv.lock",
                "new_kind_of_file.cfg"):
        (repo / rel).write_text("changed\n")
        _git(repo, "commit", "-q", "-am", "a file that may decide a walk changed")
        with pytest.raises(SystemExit, match=f"files that may decide a walk differ .*: {rel}"):
            J.walks_record(walks, [walked], _git(repo, "rev-parse", "HEAD"))
        with pytest.raises(SystemExit, match=f"files that may decide a walk differ .*: {rel}"):
            J.walks_record(walks, [_git(repo, "rev-parse", "HEAD")], walked)     # and when the walk is the later one
        _git(repo, "reset", "-q", "--hard", head)
    (repo / "framework" / "added.py").write_text("N = 1\n")              # a file the walk's commit did not hold
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "a new file")
    with pytest.raises(SystemExit, match="files that may decide a walk differ .*: framework/added.py"):
        J.walks_record(walks, [walked], _git(repo, "rev-parse", "HEAD"))
    _git(repo, "reset", "-q", "--hard", head)
    (repo / "data/mapladder/area_mlD.json").write_text(json.dumps(     # the manifest's picture pin moved: not a mark
        {"files": {"maps/L0/map.png": "q"}, "episodes": {"sha256": "r2", "seed": 7, "rows": 60},
         "not_sound": [{"slot": 5}]}))
    _git(repo, "commit", "-q", "-am", "a manifest's pin of a picture changed")
    with pytest.raises(SystemExit, match=r"may decide a walk differ .*: data/mapladder/area_mlD.json \(files\)"):
        J.walks_record(walks, [walked], _git(repo, "rev-parse", "HEAD"))
    _git(repo, "reset", "-q", "--hard", head)
    for pin, keys in (({"sha256": "r3", "seed": 8, "rows": 60}, "episodes.seed"),       # rows of another draw
                      ({"sha256": "r3", "seed": 7, "rows": 72}, "episodes.rows"),
                      ({"sha256": "r3", "seed": 7, "rows": 60, "generator": "g/2"}, "episodes.generator"),
                      ("r3", "episodes")):
        (repo / "data/mapladder/area_mlD.json").write_text(json.dumps(
            {"files": {"maps/L0/map.png": "p"}, "episodes": pin, "not_sound": [{"slot": 5}]}))
        _git(repo, "commit", "-q", "-am", "the rows' pin moved in more than the file's hash")
        with pytest.raises(SystemExit, match=rf"differ .*: data/mapladder/area_mlD.json \({keys}\)"):
            J.walks_record(walks, [walked], _git(repo, "rev-parse", "HEAD"))
        _git(repo, "reset", "-q", "--hard", head)
    _git(repo, "reset", "-q", "--hard", head)
    for a in J.AREAS:
        (tmp_path / f"imports_{a}.json").write_text(json.dumps({"mapnav_eval": "x"}))
    data, sha = J.import_log(tmp_path, rec)
    assert json.loads(data)["walks"] == rec and sha == hashlib.sha256(data).hexdigest()
    assert "walks" not in json.loads(J.import_log(tmp_path)[0])


def test_every_file_of_the_checkout_decides_a_walk_but_the_documents_the_tests_and_the_round_s_own():
    """The guard is turned round (the second reviewer's notes 90 and 92: a list of the files that decide a walk was
    never whole): of this checkout's own files, every one under the framework's, the harnesses' and the data's
    folders decides a walk, tests and documents apart; the lock file and the launcher do; the documents, the tests,
    the analysis and the clean round's own scripts and judgment do not."""
    for path in ("framework/eval/src/mapnav_eval/score/scorer_config.json",
                 "framework/eval/src/mapnav_eval/score/area_scoring.py",
                 "framework/eval/src/mapnav_eval/score/goals.py",
                 "framework/runner/src/mapnav_runner/isaac_trial.py", "framework/runner/src/mapnav_runner/spawn.py",
                 "framework/runner/src/mapnav_runner/truth.py", "framework/runner/src/mapnav_runner/worlds/flat.json",
                 "framework/toolkit/src/mapnav_toolkit/runtime.py", "framework/agent/src/mapnav_agent/actions.py",
                 "data/robots/cards/ideal_point.json", "pyproject.toml", "uv.lock", "mapnav",
                 "harnesses/reference/oracle_route/src/oracle_route/trip.py",
                 "framework/eval/src/mapnav_eval/sim/carrier/carrier.py"):
        assert (J.REPO / path).is_file() and J.decides_a_walk(path), path
    for path in ("docs/CLEAN_ROUND_TRIP_SET.md", "MAINTAINING.md", "framework/eval/CHANGELOG.md", "conftest.py",
                 "tests/test_clean_round_judgment.py", "framework/runner/tests/test_trip_set.py",
                 "analysis/clean_round/cr_goals.py", "scripts/clean_round.py", "scripts/clean_round_plan.json",
                 "scripts/clean_round_judgment.py", "data/clean_round/judgment.json"):
        assert not J.decides_a_walk(path), path
    assert (J.REPO / "conftest.py").is_file() and J.decides_a_walk("framework/conftest.py")
    listed = subprocess.run(["git", "-C", str(J.REPO), "ls-files"], capture_output=True, text=True)
    if listed.returncode == 0 and listed.stdout.strip():          # a checkout (an export holds no git folder)
        free = [f for f in listed.stdout.split("\n") if f and not J.decides_a_walk(f)]
        assert free and not [f for f in free if "/src/" in f], [f for f in free if "/src/" in f][:5]
        assert J.decides_a_walk("framework/eval/src/mapnav_eval/probes/README.md")     # a source tree's, read or not
        assert TS.MANIFEST_PATH.fullmatch("data/mapladder/area_mlD.json")
        assert (TS.MANIFEST_FREE, TS.EPISODES_FREE) == (("not_sound",), ("sha256",))
        assert J.decides_a_walk("uv.lock") and not J.decides_a_walk("docs/RULES.md")       # the judging program's is
        # the trip set module's: one rule for the walks' import record, the walks' driver and the paid start's gate


def test_the_texts_commit_can_be_named_when_the_areas_tables_name_several():
    mixed = {**tables(), "D": tables(texts="e" * 40)["D"]}
    assert J.assemble(mixed, {}, store="s", import_log="0" * 64, texts="f" * 40)["texts"] == "f" * 40


WALKED = "abc12345" * 5                             # a full commit id


def walk(trip="T1-0007", **more):
    return {"trip": trip, "arrived": True, "within_cap": True, "status": "COMPLETED", "own_venv": True,
            "commit": WALKED, "rows_sha256": rows_of(trip.split("-")[0]), **more}


def test_a_walk_counts_when_it_completed_in_its_own_interpreter_and_names_its_commit(tmp_path):
    f = tmp_path / "walks.jsonl"
    f.write_text("\n".join(json.dumps(w) for w in (walk(), walk("T1-0008", arrived=False),
                                                   walk("T1-0009", within_cap=False, commit="e" * 40))) + "\n\n")
    assert J.read_walks(f) == {"T1-0007": ("arrived", WALKED, rows_of("T1")),
                               "T1-0008": ("failed", WALKED, rows_of("T1")),
                               "T1-0009": ("failed", "e" * 40, rows_of("T1"))}
    assert J.read_walks(None) == {}


@pytest.mark.parametrize("lines, why", [
    ([walk(), walk()], "a second walk of T1-0007"),
    ([walk(own_venv=False)], "did not complete in its own interpreter"),
    ([walk(status="TIMEOUT")], "did not complete in its own interpreter"),
    ([walk(commit="fff00000")], "does not name the full id of the commit it ran on"),
    ([walk(commit=None)], "does not name the full id of the commit it ran on"),
    ([walk(arrived="yes")], "does not say whether it arrived within its cap"),
    ([walk(rows_sha256=None)], "does not name the rows it ran on"),
    ([walk(rows_sha256="abc")], "does not name the rows it ran on"),
    ([{k: v for k, v in walk().items() if k != "rows_sha256"}], "does not name the rows it ran on"),
])
def test_a_walks_file_is_refused(tmp_path, lines, why):
    f = tmp_path / "walks.jsonl"
    f.write_text("\n".join(json.dumps(w) for w in lines) + "\n")
    with pytest.raises(SystemExit, match=why):
        J.read_walks(f)


def test_a_table_is_read_again_with_what_made_it(tmp_path):
    head = {"commit": "a" * 40, "changed": 0, "rows_sha256": "0" * 64, "texts": "b" * 40, "levels": {}}
    (tmp_path / "final_check_I13.csv").write_text(
        "# " + json.dumps(head) + "\n" + ",".join(J.FIELDS) + "\n" + "I13-0001,I13-G1,L0,1.0,0.0,ok,0.33,ok,0.9,ok,ok,"
        "in,ok,yes,edge,yes,0.1,0.3312,own,nearest ground,4,1.0,0.0,1.5,\n")
    got, recs = J.read_area(tmp_path, "I13")
    sha = hashlib.sha256((tmp_path / "final_check_I13.csv").read_bytes()).hexdigest()
    assert got == {**head, "table_sha256": sha} and len(recs) == 1 and recs[0]["rule6"] == "ok"
    assert recs[0]["rule3_node_m"] == "0.3312" and recs[0]["asked_at"] == "nearest ground"
    assert set(recs[0]) == set(J.FIELDS) and recs[0]["grid_clipped"] == ""
    (tmp_path / "final_check_I24.csv").write_text(",".join(J.FIELDS) + "\n")
    with pytest.raises(SystemExit, match="does not say what made it"):
        J.read_area(tmp_path, "I24")
    with pytest.raises(SystemExit, match="no table of D"):
        J.read_area(tmp_path, "D")


def test_the_program_writes_no_node_id_and_no_name():
    """Its table's fields are ids, keys, numbers and fixed words; where the start stands is a kind, never a node."""
    assert set(J.FIELDS) >= {"trip", "goal", "level", "rule1", "rule3", "rule6", "start_on"}
    source = (ROOT / "scripts" / "clean_round_judgment.py").read_text(encoding="utf-8")
    assert '"start_on": "node" if node is not None else "edge" if edge is not None else "nowhere"' in source
    assert J.AREAS == TS.AREAS and J.LEVELS == TS.LEVELS


# ----- with a store -------------------------------------------------------------------------------------------------------
needs_store = pytest.mark.skipif(not (STORE and os.environ.get("MAPNAV_STAGE1_PROFILE")),
                                 reason="needs a sealed areas folder (MAPNAV_MARKS_STORE) and its machine profile")


@pytest.fixture
def store_machine():
    """The store tests' machine profile, named for the process as a command names it (``areas.use_machine``): the
    script reads the store through the checkout's loaders and the process's profile. The tests used to lean on
    ``MAPNAV_MACHINE``, which the runner suite's tests take out of a whole run's process, so they passed alone and
    failed in a whole run (18 Dec 2026). The root conftest puts the process's profile back after each test."""
    from mapnav_runner import areas, machine
    areas.use_machine(machine.load(os.environ["MAPNAV_STAGE1_PROFILE"]))
    for cached in (getattr(J, name) for name in dir(J)):
        if callable(getattr(cached, "cache_clear", None)):
            cached.cache_clear()                    # nothing read under another profile is kept


@needs_store
@pytest.mark.parametrize("area", J.AREAS)
def test_every_pinned_text_is_of_its_level_s_files_and_every_trip_has_one_goal(area, store_machine):
    keys = J.goal_keys(area)
    assert sorted(keys.values(), key=lambda k: int(k.rsplit("G", 1)[1])) == [f"{area}-G{i + 1}" for i in range(len(keys))]
    for s in J.slots(area):
        assert len({str(J.rows(area)[(s, L)]["goal"]["destination_id"]) for L in J.LEVELS}) == 1
    for L in J.LEVELS:
        text = J.text_of(area, L)                       # refuses a text made from other files
        assert text is not None and text["nodes"]


@needs_store
@pytest.mark.parametrize("area", J.AREAS)
def test_the_arrival_test_is_the_scorer_s_with_the_row_s_own_radius(area, store_machine):
    """Every goal of the area: the scorer's arrival test is built for it (its radius the area's headline zone, the
    row's own), takes a point of the goal's zone as arrived, and refuses none for its walls; indoors every goal has
    walls, outdoors none."""
    for s in J.slots(area):
        g = J.rows(area)[(s, "L0")]["goal"]
        arrival = J.arrival_of(area, g)
        assert arrival.headline_m == float(g["success_radius_m"])
        assert (arrival.walls is None) == (area in J.OUTDOOR)
        p = J.goal_zone(g).representative_point()
        d, side, ok = arrival(p.x, p.y)
        assert d == 0.0 and ok is True and side in (None, "own")
