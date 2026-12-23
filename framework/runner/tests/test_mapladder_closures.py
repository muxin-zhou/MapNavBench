"""A MapLadder area's closure trips (RQ3 on the Stage-1 areas, DECISIONS fw-62; ``mapnav_runner.mapladder_closures``):
the chord and its slab; a closure world's free floor, made again with the slab's triangles (``free_floor.make``'s
``barriers``), the slab cutting its way there and nowhere else; the cut test; a trip's L* on each world's floor; the plan
of a run in a closure world (``world_truth.plan``'s ``floor``); a closure trip's walk cap in each world
(``walk_cap``, ``episode.run_caps``); the record's form and the draw's given trips."""
import hashlib
import io
import json
import math

import numpy as np
import pytest

from mapnav_eval.sim import world as W
from mapnav_runner import episode_draw as D
from mapnav_runner import free_floor as ff
from mapnav_runner import mapladder_closures as C


def box(x0, y0, z0, x1, y1, z1):
    """A solid box's 12 triangles, each face's front outward (right-handed)."""
    p = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    quads = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    return [[p[a], p[b], p[c]] for q in quads for a, b, c in ((q[0], q[1], q[2]), (q[0], q[2], q[3]))]


def floor_plane(x0, y0, x1, y1, z=0.0):
    return [[(x0, y0, z), (x1, y0, z), (x1, y1, z)], [(x0, y0, z), (x1, y1, z), (x0, y1, z)]]


# A loop of two corridors round a block: the north corridor (y 4.0 to 5.6) and the south one (y 0.4 to 2.0), joined at
# both ends (x 0.4 to 2.0 and 22.0 to 23.6), walls round it all; G*'s nodes in the corridors
FRAME = {"x0": 0.0, "y0": 0.0, "extent_m": 24.0}
GSTAR = {"nodes": [{"id": f"g{i}", "x": x, "y": y} for i, (x, y) in
                   enumerate([(1.2, 1.2), (12.0, 1.2), (22.8, 1.2), (22.8, 4.8), (12.0, 4.8), (1.2, 4.8)])]}
CHORD = {"ends": [[12.0, 4.0], [12.0, 5.6]], "way_direction": [1.0, 0.0]}    # across the north corridor, wall to wall


def loop():
    return [*floor_plane(-6, -6, 30, 30), *box(0.0, 0.0, 0.0, 24.0, 0.4, 2.5), *box(0.0, 5.6, 0.0, 24.0, 6.0, 2.5),
            *box(0.0, 0.0, 0.0, 0.4, 6.0, 2.5), *box(23.6, 0.0, 0.0, 24.0, 6.0, 2.5),
            *box(2.0, 2.0, 0.0, 22.0, 4.0, 2.5)]


def make(extra=(), barriers=None, point=None):
    tri = np.array(loop() + [list(map(tuple, t)) for t in extra], np.float32)
    raw, record = ff.make(tri, FRAME, GSTAR, area="mlX", stage={"scene": "test:loop"}, colliders={"colliders": 6},
                          gstar_sha256="7" * 64, log=lambda *_: None, barriers=barriers, point=point)
    return raw, record, C.floor_of(raw)


@pytest.fixture(scope="module")
def floors():
    """W0's floor and the closure world's (the slab across the north corridor), at 10 cm cells."""
    mp = pytest.MonkeyPatch()
    mp.setattr(ff, "CELL_M", 0.1)
    try:
        chord = C.chord_of(CHORD)
        rung = W.from_document(C.world_doc("mlX", "c1", C.slab_of("c1", chord, 0.0), 3))
        w0 = make()
        wc = make(rung.barriers.triangles(), {**rung.barriers.record(), "world_sha256": rung.sha256})
        yield {"chord": chord, "rung": rung, "w0": w0, "wc": wc}
    finally:
        mp.undo()


def test_a_hold_check_s_point_is_the_body_s_sizes_at_another_radius():
    own, own_sha = ff.point_params()
    small = C.check_point(own.radius_m - C.RADIUS_DELTA_M)        # the carrier would refuse it as a body it moves
    assert small.radius_m == pytest.approx(own.radius_m - C.RADIUS_DELTA_M)
    assert all(getattr(small, k) == getattr(own, k) for k in ("height_m", "base_height_m", "clearance_m",
                                                              "max_step_up_m", "max_step_down_m", "max_slope_deg",
                                                              "sample_spacing_m"))
    assert small.sha256() != own_sha and small.sha256() == C.check_point(small.radius_m).sha256()
    assert C.check_point(own.radius_m + C.RADIUS_DELTA_M).sha256() != small.sha256()


def test_a_chord_is_kept_wall_to_wall_and_its_slab_runs_into_the_solid_at_each_end():
    chord = C.chord_of({"ends": [[12.0, 4.0], [12.0, 5.6]], "way_direction": [2.0, 0.0]})
    assert chord == {"ends": [[12.0, 4.0], [12.0, 5.6]], "span_m": 1.6, "middle": [12.0, 4.8],
                     "way_direction": [1.0, 0.0]}
    slab = C.slab_of("c1", chord, 0.01)
    assert np.allclose(slab["ends"], [[12.0, 4.0 - C.INTO_SOLID_M, 0.01 - C.BASE_BELOW_M],
                                      [12.0, 5.6 + C.INTO_SOLID_M, 0.01 - C.BASE_BELOW_M]])
    assert (slab["thickness_m"], slab["height_m"]) == (C.THICKNESS_M, C.HEIGHT_M)
    doc = C.world_doc("mlX", "c1", slab, 3)
    rung = W.from_document(doc)
    assert rung.rung == "W3" and [s.id for s in rung.barriers.slabs] == ["c1"] and not rung.is_base
    assert rung.barriers.slabs[0].length_m == pytest.approx(chord["span_m"] + 2 * C.INTO_SOLID_M)
    for bad in ({"ends": [[12.0, 4.0], [12.1, 4.0]], "way_direction": [1.0, 0.0]},     # 0.1 m: no chord
                {"ends": [[12.0, 4.0], [13.6, 4.2]], "way_direction": [1.0, 0.0]},     # along its way
                {"ends": [[12.0, 4.0]], "way_direction": [1.0, 0.0]}):
        with pytest.raises(C.ClosuresRefused):
            C.chord_of(bad)


def test_a_closure_world_s_floor_is_w0_s_rule_with_the_slab_and_differs_only_where_it_stands(floors):
    raw0, rec0, f0 = floors["w0"]
    rawc, recc, fc = floors["wc"]
    assert "barriers" not in rec0 and recc["barriers"]["ids"] == ["c1"]          # a W0 floor's record as before
    assert recc["barriers"]["world_sha256"] == floors["rung"].sha256
    assert recc["counts"]["triangles"] == rec0["counts"]["triangles"] + 12
    gone = (f0.floor_k != ff.NO_FLOOR) & (fc.floor_k == ff.NO_FLOOR)
    rows, cols = np.nonzero(gone)
    xs, ys = f0.grid.x0 + (cols + 0.5) * f0.grid.cell_m, f0.grid.y0 + (rows + 0.5) * f0.grid.cell_m
    assert len(rows) > 10 and np.all(np.abs(xs - 12.0) <= 0.1 + 0.15 + 0.1)       # under the slab and its reach only
    assert not ((fc.floor_k != ff.NO_FLOOR) & (f0.floor_k == ff.NO_FLOOR)).any()  # nothing new


def test_the_cut_test_finds_the_way_joined_in_w0_and_cut_in_the_closure_world(floors):
    chord = floors["chord"]
    assert C.cut_test(floors["w0"][2], chord)["joined"] is True
    cut = C.cut_test(floors["wc"][2], chord)
    assert cut["joined"] is False and cut["window_m"] == pytest.approx(C.CUT_WINDOW_M + 0.8)
    off = C.cut_test(floors["w0"][2], {**chord, "middle": [12.0, 3.0]})           # inside the block: no way there
    assert off["joined"] is None and "not walked there" in off["why"]


def goal_row(x, y):
    """A row whose goal is a 0.4 m square at (x, y), its start at (1.2, 4.8)."""
    ring = [[x - 0.2, y - 0.2], [x + 0.2, y - 0.2], [x + 0.2, y + 0.2], [x - 0.2, y + 0.2]]
    return {"episode_id": "area_mlX-L1-dev-0007", "area": "area_mlX", "slot": 7, "start": {"x": 1.2, "y": 4.8},
            "ref_length_m": None, "goal": {"destination_id": "lm", "members": [{"id": "lm#0", "footprint": [ring]}]}}


def test_a_trip_s_l_star_is_its_world_s_walk_into_the_goal_s_zone(floors):
    row = goal_row(22.8, 4.8)                                    # east along the north corridor, through the slab
    l0, _, _ = C.trip_length(floors["w0"][2], row, "indoor")
    lc, pts, _ = C.trip_length(floors["wc"][2], row, "indoor")
    assert l0 == pytest.approx(22.8 - 1.2 - 0.2 - 1.0, abs=0.15)
    assert lc > l0 + 3.0                                         # round by the south corridor
    assert all(not (11.7 < p[0] < 12.3 and p[1] > 3.9) for p in pts)


def test_a_closure_world_s_entry_is_its_own_l_star_cap_start_and_checks_for_w_c_and_every_twin_closure(floors):
    """``closure_world_entry``: what the record keeps of a trip in one closure world, W_c's and each of a twin trip's
    ``extra_closures`` alike (its L* on that world's floor, the cap of that L*, the start's code there, the checks)."""
    from mapnav_eval.run_config import row_walk_cap
    row = dict(goal_row(22.8, 4.8), ref_length_m=C.trip_length(floors["w0"][2], goal_row(22.8, 4.8), "indoor")[0])
    wc = floors["wc"][2]
    world, checks = C.closure_world_entry(wc, wc, "c" * 64, row, "indoor", (1.2, 4.8), 0.25)
    lc = round(C.trip_length(wc, row, "indoor")[0], 3)
    assert world == {"world_sha256": "c" * 64, "start": [1.2, 4.8], "ref_length_m": lc,
                     "walk_cap_m": row_walk_cap(row, lc)[0],
                     "floor_sha256": wc.sha256, "start_code": wc.code_at(1.2, 4.8)}
    snapped = round(C.trip_length(wc, row, "indoor", (1.2, 4.8), snap_m=C.CUT_SNAP_M)[0], 3)
    assert checks == {"W_c_reachable": True, "start_on_W_c_floor": wc.code_at(1.2, 4.8) == ff.START,
                      "W_c_reachable_at_0.25_m": True, "W_c_length_at_0.25_m": snapped, "W_c_longer": True}
    w0, checks0 = C.closure_world_entry(floors["w0"][2], floors["w0"][2], "b" * 64, row, "indoor", (1.2, 4.8), 0.25)
    assert w0["ref_length_m"] == round(row["ref_length_m"], 3) and checks0["W_c_longer"] is True


def test_a_draft_s_twin_trip_names_other_closures_of_the_draft_each_once():
    """A draft's trip may name ``extra_closures``: other closures of the draft, each once (the pin then gives each its
    own world entry, as W_c's, and lists the trip under each closure)."""
    def draft(**trip):
        t = {"slot": 7, "set": "test", "start": "n1", "goal": "lm", "closure": "c1", "level": 3, "level_source": {},
             **trip}
        return {"schema": C.DRAFT_SCHEMA, "area": "mlX", "design": {}, "closures": [
            {"id": "c1", "way": "c1", "chord": CHORD}, {"id": "c2", "way": "c2", "chord": CHORD}], "trips": [t]}
    assert C._draft_problems(draft(), "mlX") == []
    assert C._draft_problems(draft(extra_closures=["c2"]), "mlX") == []
    for bad in (["c1"], ["c9"], ["c2", "c2"], [], "c2"):
        assert C._draft_problems(draft(extra_closures=bad), "mlX") == [
            "trip 1's extra_closures is a list of other closures of the draft, each once"], bad


def test_a_draft_closure_s_silent_level_is_its_place_s_or_the_name_it_keeps():
    """A draft closure's ``silent``: false (none), true (``L0s<k>``, k its place) or a silent level's own name, which a
    record pinned again keeps when a closure before it is dropped; names once each."""
    assert [C.draft_silent_level(v, 1) for v in (False, True, "L0s3", "L0s12")] == [None, "L0s2", "L0s3", "L0s12"]
    for bad in ("L0s0", "L0s03", "L1", "L0sx", 3, None, "L0s1000"):
        with pytest.raises(ValueError):
            C.draft_silent_level(bad, 1)
    def draft(*silent):
        return {"schema": C.DRAFT_SCHEMA, "area": "mlX", "design": {}, "trips": [
            {"slot": 7, "set": "test", "start": "n1", "goal": "lm", "closure": "c1", "level": 3, "level_source": {}}],
            "closures": [{"id": f"c{k + 1}", "way": "w", "chord": CHORD, "silent": v} for k, v in enumerate(silent)]}
    assert C._draft_problems(draft("L0s2", "L0s3"), "mlX") == []
    assert C._draft_problems(draft("L0s2", True), "mlX") == ["its closures' silent levels are named once each"]
    assert C._draft_problems(draft("L1", True), "mlX") == [
        "closure 1's silent is true, false or a silent level's name L0s<k> (mapladder_silent)"]


def test_a_trip_s_l_star_in_a_world_follows_its_row_s_walls(monkeypatch):
    """The walls rule in a world's L* (``trip_length``, the open world's and a closure world's, as the row's own:
    ``free_floor.walk_length``'s ``region``): a goal just behind a thin wall across the south corridor, with a door at
    the wall's north end, is within r of the corridor west of the wall first; with the row's walls (``goal.walls``)
    the walk goes on through the door to the goal's side, without them it ends behind the wall."""
    from shapely.geometry import box as rect
    from mapnav_runner.walls_grid import WallGrid
    monkeypatch.setattr(ff, "CELL_M", 0.1)
    x0, y0, x1, y1 = 12.0, 0.4, 12.1, 1.2                           # the wall; its door: y 1.2 to 2.0
    floor = make(extra=box(x0, y0, 0.0, x1, y1, 2.5))[2]
    g = floor.grid
    ny, nx_ = floor.floor_k.shape
    cx, cy = g.x0 + (np.arange(nx_) + 0.5) * g.cell_m, g.y0 + (np.arange(ny) + 0.5) * g.cell_m
    wall = (np.abs(cy[:, None] - (y0 + y1) / 2) < (y1 - y0) / 2 + g.cell_m / 2) & \
           (np.abs(cx[None, :] - (x0 + x1) / 2) < (x1 - x0) / 2 + g.cell_m / 2)
    walls = WallGrid(wall & (floor.floor_k == ff.NO_FLOOR), g.x0, g.y0, g.cell_m)
    row = goal_row(12.5, 0.7)                                       # the goal 0.2 m east of the wall
    goal = rect(12.3, 0.5, 12.7, 0.9)
    walled_row = {**row, "goal": {**row["goal"], "walls": walls.region(goal, goal, D.headline_m("indoor"))}}
    plain, pts0, _ = C.trip_length(floor, row, "indoor")
    walled, pts, _ = C.trip_length(floor, walled_row, "indoor")
    from mapnav_eval.score import walls as score_walls
    side = score_walls.Walls(walled_row["goal"]["walls"]).side
    e0, e1 = D._entry_point(pts0, plain), D._entry_point(pts, walled)
    assert e0[0] < x0 and side(*e0, goal) == "far"                 # within r west of the wall, behind it
    assert e1[1] > y1 and side(*e1, goal) == "own"                 # in the door: the goal seen past the wall's end
    assert walled > plain + 0.3
    assert (walled, pts) == ff.walk_length(floor, goal, D.headline_m("indoor"), D.EDGE_MARGIN_M["indoor"],
                                           (1.2, 4.8), region=walled_row["goal"]["walls"])
    # the draw's walks go into the zone's cells the check counts (no wall between them and the goal), so a start is
    # placed where the check finds its walk (``place_episodes``, ``episode_checks.check_free_starts``)
    from mapnav_runner import episode_checks as ec
    margin = D.EDGE_MARGIN_M["indoor"]
    _, _, _, rows, cols = floor.graph(margin)
    walks = ff.arrival_walks(floor, goal, D.headline_m("indoor"), margin,
                             score_walls.Walls(walled_row["goal"]["walls"]))
    counted = ec._zone_cells(floor, walled_row, D.headline_m("indoor"), rows, cols)
    assert {(rows[k], cols[k]) for k in walks.zone} == {(rows[k], cols[k]) for k in counted}
    assert len(ff.goal_walks(floor, goal, D.headline_m("indoor"), margin).zone) > len(walks.zone) + 10


def test_a_run_in_a_closure_world_plans_its_own_l_star_on_its_floor(floors, tmp_path, monkeypatch):
    from types import SimpleNamespace
    from mapnav_eval.sim.capabilities import SimRefusal
    from mapnav_runner import world_truth
    p = tmp_path / "c1.json"
    p.write_text(json.dumps(C.world_doc("mlX", "c1", C.slab_of("c1", floors["chord"], 0.0), 3)))
    spec = SimpleNamespace(world={"file": str(p)}, area="mlX", purpose="comparison")
    row = dict(goal_row(22.8, 4.8), ref_length_m=20.4)
    got = world_truth.plan(spec, row, None, 0.15, floor=floors["wc"][2], base_floor=floors["w0"][2], scale="indoor")
    assert got["base_geometry"] == world_truth.FREE_FLOOR and got["reachable"]
    assert got["ref_length_m"] > got["base_ref_length_m"] + 3.0 and got["sha256"] == floors["rung"].sha256
    assert got["floor_sha256"] == floors["wc"][2].sha256 and got["scored_ref_length_m"] == 20.4
    monkeypatch.setattr(C, "trip_length", lambda *a, **k: (None, None, None))      # a goal the slab cuts off
    with pytest.raises(SimRefusal) as e:
        world_truth.plan(spec, row, None, 0.15, floor=floors["wc"][2], base_floor=floors["w0"][2], scale="indoor")
    assert e.value.code == W.UNREACHABLE


def test_a_closure_world_s_plan_names_its_corridors_and_a_walk_into_one_meets_the_bound(floors, tmp_path):
    """The plan of a run in a closure world names its closure's geometry (``closure_geometry``: the chord as the gate,
    the closed way on each side a dead end out to the cut test's window), which the truth dump keeps and the scorer
    reads (``mapnav_eval.score.closure``). A walk that follows the map into the closed way, meets the slab, turns back
    and goes round by the south corridor has the depth it walked in, and its walk is at least the world's own L* plus
    twice that depth (L >= L_-^* + 2 d_c), on the closure world's own floor."""
    from types import SimpleNamespace
    from mapnav_eval.score import CLOSURE_GEOMETRY_SCHEMA, spl_world, turnaround
    from mapnav_runner import world_truth
    geom = C.closure_geometry({"id": "c1", "chord": floors["chord"]})
    reach = C.CUT_WINDOW_M + 1.6 / 2
    assert geom["schema"] == CLOSURE_GEOMETRY_SCHEMA == C.CLOSURE_GEOMETRY_SCHEMA and geom["closure"] == "c1"
    assert geom["gates"] == [floors["chord"]["ends"]] and [c["id"] for c in geom["corridors"]] == ["c1+", "c1-"]
    assert [c["mouth"] for c in geom["corridors"]] == [[round(12.0 + reach, 3), 4.8], [round(12.0 - reach, 3), 4.8]]
    assert all(c["gate"] == [12.0, 4.8] and c["half_width_m"] == 0.8 for c in geom["corridors"])
    p = tmp_path / "c1.json"
    p.write_text(json.dumps(C.world_doc("mlX", "c1", C.slab_of("c1", floors["chord"], 0.0), 3)))
    spec = SimpleNamespace(world={"file": str(p)}, area="mlX", purpose="comparison")
    row = dict(goal_row(22.8, 4.8), ref_length_m=20.4)
    kw = {"floor": floors["wc"][2], "base_floor": floors["w0"][2], "scale": "indoor"}
    got = world_truth.plan(spec, row, None, 0.15, closure=geom, **kw)
    assert got["closure"] == geom and "closure" not in world_truth.plan(spec, row, None, 0.15, **kw)
    pts = [(1.2, 4.8), (11.6, 4.8), (1.2, 4.8), (1.2, 1.2), (22.8, 1.2), (22.8, 3.8)]   # into the goal's zone
    traj = np.array([[i, x, y, 0.0] for i, (x, y) in enumerate(pts)])
    walked = sum(math.dist(a, b) for a, b in zip(pts, pts[1:]))
    doc = {"world_rung": {"rung": "c1", "events": [], **got}}
    rec = {"outcome": {"success": True, "path_length_m": round(walked, 3), "ref_length_m": 20.4}}
    found = turnaround(rec, doc, traj)
    assert found["entered"] is True and found["corridor"] == "c1-"
    assert found["depth_m"] == pytest.approx(11.6 - (12.0 - reach), abs=1e-3)
    assert found["excess_m"] == pytest.approx(walked - got["ref_length_m"], abs=1e-3)
    assert found["excess_m"] >= 2 * found["depth_m"]
    assert spl_world(rec, doc) == round(got["ref_length_m"] / walked, 4)


def test_each_n02_closure_s_geometry_is_its_chord_and_its_way_s_two_dead_ends():
    """N02's pinned closures (the clean round's four, W9's rule v5.1 with the join gate: e21, W10's places g203 and
    g54.3, whose record id is g54_3, and g146, the place of e24's detour; e24's own place out, its silent text
    refused; Stage 2's e30, e50 and e32 and rule v5's e22 and e39 left out): each corridor runs along the way's
    direction from its mouth to the chord's middle, the cut test's window long, as wide as the chord across the way's
    axis; the scorer reads it."""
    from mapnav_eval.score import closed_corridors
    record = json.loads(C.record_path("mlN02").read_text())
    assert [c["id"] for c in record["closures"]] == ["e21", "g203", "g54_3", "g146"]
    for c in record["closures"]:
        geom, chord = C.closure_geometry(c), c["chord"]
        found = closed_corridors({"world_rung": {"closure": geom}})
        u, middle = np.array(chord["way_direction"]), np.array(chord["middle"])
        ends = np.array(chord["ends"])
        chord_vector = ends[1] - ends[0]
        across = abs(chord_vector[0] * u[1] - chord_vector[1] * u[0]) / 2
        assert [k["id"] for k in found] == [f"{c['id']}+", f"{c['id']}-"]
        for k, sign in zip(found, (-1.0, 1.0)):
            axis = k["gate"] - k["mouth"]
            assert np.linalg.norm(axis) == pytest.approx(C.CUT_WINDOW_M + chord["span_m"] / 2, abs=2e-3)
            assert np.allclose(axis / np.linalg.norm(axis), sign * u, atol=1e-3)
            assert np.allclose(k["gate"], middle, atol=1e-4) and k["half_width_m"] == pytest.approx(across, abs=1e-3)
            assert chord["span_m"] / 4 <= k["half_width_m"] <= chord["span_m"] / 2 + 1e-3     # within 60 degrees


def record(**over):
    return {"schema": C.SCHEMA, "area": "mlX", "design": {"decision": "fw-62"}, "slab_rule": {}, "ground": {},
            "w0": {}, "closures": [{"id": "c1", "world": {"file": "data/mapladder/worlds/mlX/closure_trips/c1.json",
                                                         "world_sha256": "c" * 64}}],
            "trips": [{"id": "n1-n9", "slot": 7, "set": "pilot", "start": "n1", "goal": "lm", "closure": "c1",
                       "level": 3, "worlds": {"W_c": {"world_sha256": "c" * 64, "ref_length_m": 55.5}}}], **over}


def test_a_closure_trip_s_walk_cap_is_its_world_s_own_and_a_run_in_another_world_is_refused(monkeypatch):
    from mapnav_eval.run_config import COMPARISON_CAPS, WALK_CAP_RULE, RunConfig, walk_cap_m
    from mapnav_runner import designs, episode, truth
    row = {"episode_id": "area_mlX-L0-dev-0007", "area": "area_mlX", "slot": 7, "ref_length_m": 20.0,
           "closure": {"record": "data/mapladder/closure_trips_mlX.json", "trip": "n1-n9", "closure": "c1"}}
    monkeypatch.setattr(truth, "episode", lambda episode_id: row)
    monkeypatch.setattr(C, "read_record", lambda area: record())
    design = designs.get("mip_nav")
    caps, rule = episode.run_caps(design, {}, row["episode_id"], {"sha256": "c" * 64, "rung": "W3"})
    assert caps == {**COMPARISON_CAPS, "max_walk_m": walk_cap_m(55.5)} and rule == C.WALK_CAP_WORLD_RULE
    RunConfig(**caps, walk_cap_rule=rule, method="mip_nav", area_rule_sha256="a" * 64)   # a run config takes it
    for world in (None, {"sha256": W.BASE_SHA256, "rung": "W0"}):
        caps, rule = episode.run_caps(design, {}, row["episode_id"], world)
        assert caps["max_walk_m"] == walk_cap_m(20.0) and rule == WALK_CAP_RULE
    with pytest.raises(ValueError, match="is neither"):
        episode.run_caps(design, {}, row["episode_id"], {"sha256": "d" * 64, "rung": "W2"})


def test_a_record_that_declares_a_start_spread_holds_its_trips_to_it():
    """Every trip its own start (the clean round, 18 Dec): a record whose design declares start_spread_m names each two
    trips whose W0 starts lie closer than that; a record that declares none is not held to one."""
    def trip(tid, slot, xy):
        return {**record()["trips"][0], "id": tid, "slot": slot, "worlds": {**record()["trips"][0]["worlds"],
                                                                           "W0": {"start": list(xy)}}}
    near = record(trips=[trip("n1-n9", 7, (0.0, 0.0)), trip("n2-n9", 8, (2.4, 0.0)), trip("n3-n9", 9, (9.0, 0.0))])
    assert C.record_problems(near, "mlX") == []                                    # declares none
    held = dict(near, design={"decision": "fw-62", "start_spread_m": 2.5})
    assert C.record_problems(held, "mlX") == [
        "trips n1-n9 and n2-n9 start 2.400 m apart, under the record's start spread 2.5 m"]
    same = dict(held, trips=[trip("n67-n89", 7, (-4.875, 11.675)), trip("n68-n89", 8, (-4.875, 11.675))])
    assert C.record_problems(same, "mlX") == [
        "trips n67-n89 and n68-n89 start 0.000 m apart, under the record's start spread 2.5 m"]
    apart = dict(held, trips=[trip("n1-n9", 7, (0.0, 0.0)), trip("n2-n9", 8, (2.5, 0.0))])
    assert C.record_problems(apart, "mlX") == []
    assert any("must be a positive number" in p for p in C.record_problems(
        dict(held, design={"start_spread_m": "2.5"}), "mlX"))


def test_n02_s_closure_trips_each_start_on_their_own_the_main_study_s_spread_apart():
    """N02's pinned record declares the main study's start spread, SPREAD_MIN_U x N02's unit (0.25 m, its dataset's
    scale.unit_m: the rows' start_class_evidence walk_limit_m 2.5 is 10 u), and every two of its trips start at least
    that far apart (the coordinator, 18 Dec). The record pinned at a10400ac fails: it declares none, and n74 and n76
    start 0.25 m apart."""
    rec = json.loads(C.record_path("mlN02").read_text())
    assert rec["design"].get("start_spread_m") == D.SPREAD_MIN_U * 0.25 == 2.5
    starts = [t["worlds"]["W0"]["start"] for t in rec["trips"]]
    assert len(starts) == 8 and min(math.dist(p, q) for k, p in enumerate(starts) for q in starts[k + 1:]) >= 2.5
    assert C.record_problems(rec, "mlN02") == []


def test_a_record_of_the_wrong_form_is_refused_and_the_draw_reads_one_as_given_trips(tmp_path, monkeypatch):
    assert C.record_problems(record(), "mlX") == []
    assert C.record_problems(record(), "mlY") == ["its area is 'mlX', not 'mlY'"]
    assert "slot 7 is given twice" in C.record_problems(record(trips=record()["trips"] * 2), "mlX")
    assert any("names a closure" in p for p in C.record_problems(
        record(trips=[dict(record()["trips"][0], closure="c9")]), "mlX"))
    monkeypatch.setattr(C, "REPO", tmp_path)
    monkeypatch.setattr(C, "DATA", tmp_path / "data")
    path = C.record_path("mlX")
    path.parent.mkdir(parents=True)
    path.write_bytes(C.json_bytes(record()))
    doc = C.given_trips("mlX")
    assert D.given_problems(doc, "mlX") == []
    (t,) = doc["trips"]
    assert (t["slot"], t["start"], t["goal"], t["levels"]) == (7, "n1", "lm", [])
    assert t["row"]["closure"]["trip"] == "n1-n9" and t["row"]["closure"]["record"] == \
        "data/mapladder/closure_trips_mlX.json"
    assert C.given_trips("mlY") is None


def test_the_draw_takes_a_record_s_trips_only_where_the_manifest_pins_that_record(tmp_path, monkeypatch):
    """``areas.area_data`` gives the draw the record's trips through ``pinned_given``: none without a pin, the
    record's trips with the pin of the file there, refused for a record that is not the pinned one; the manifest's
    form holds the pin as {file, sha256, trips}."""
    from mapnav_runner import areas
    monkeypatch.setattr(C, "REPO", tmp_path)
    monkeypatch.setattr(C, "DATA", tmp_path / "data")
    path = C.record_path("mlX")
    path.parent.mkdir(parents=True)
    path.write_bytes(C.json_bytes(record()))
    assert areas.CLOSURES_KEY == C.RECORD_KEY
    assert C.pinned_given("mlX", {"episodes": None}) is None
    pin = {"file": "data/mapladder/closure_trips_mlX.json", "sha256": C.file_sha256(path), "trips": 1}
    given = C.pinned_given("mlX", {C.RECORD_KEY: pin})
    assert given == C.given_trips("mlX") and [t["slot"] for t in given["trips"]] == [7]
    for bad in ({**pin, "sha256": "0" * 64}, {**pin, "trips": 2}, {**pin, "file": "data/mapladder/other.json"}):
        with pytest.raises(areas.AreaRefused):
            C.pinned_given("mlX", {C.RECORD_KEY: bad})
    path.unlink()
    with pytest.raises(areas.AreaRefused, match="is missing"):
        C.pinned_given("mlX", {C.RECORD_KEY: pin})
    doc = json.loads((areas.REPO / "data" / "mapladder" / "area_mlN02.json").read_text())
    ok = {**doc, C.RECORD_KEY: {**pin, "file": "data/mapladder/closure_trips_mlN02.json"}}
    assert areas.manifest_problems(ok, "mlN02") == areas.manifest_problems({**doc, C.RECORD_KEY: None}, "mlN02") == []
    for bad in ({**pin, "file": "data/mapladder/closure_trips_mlN02.json", "trips": 0}, {"sha256": pin["sha256"]}):
        assert any(p.startswith("closures must be null") for p in areas.manifest_problems({**doc, C.RECORD_KEY: bad},
                                                                                           "mlN02"))


def test_a_trip_with_extra_closures_takes_each_closure_world_s_walk_cap_and_refuses_others(monkeypatch):
    from mapnav_eval.run_config import COMPARISON_CAPS, WALK_CAP_RULE, walk_cap_m
    from mapnav_runner import designs, episode, truth
    rec = record(
        closures=[
            {"id": "c1", "world": {"file": "data/mapladder/worlds/mlX/closure_trips/c1.json",
                                   "world_sha256": "c" * 64}},
            {"id": "c2", "world": {"file": "data/mapladder/worlds/mlX/closure_trips/c2.json",
                                   "world_sha256": "e" * 64}},
        ],
        trips=[{"id": "n1-n9", "slot": 7, "set": "pilot", "start": "n1", "goal": "lm", "closure": "c1",
                "level": 3, "worlds": {"W_c": {"world_sha256": "c" * 64, "ref_length_m": 55.5}},
                "extra_closures": {"c2": {"world_sha256": "e" * 64, "ref_length_m": 62.0}}}],
    )
    assert C.record_problems(rec, "mlX") == []
    bad_rec = {**rec, "trips": [{**rec["trips"][0], "extra_closures": {"c1": {"world_sha256": "c" * 64,
                                                                              "ref_length_m": 55.5}}}]}
    assert any("not another closure" in p for p in C.record_problems(bad_rec, "mlX"))
    row = {"episode_id": "area_mlX-L0-dev-0007", "area": "area_mlX", "slot": 7, "ref_length_m": 20.0,
           "closure": {"record": "data/mapladder/closure_trips_mlX.json", "trip": "n1-n9", "closure": "c1"}}
    monkeypatch.setattr(truth, "episode", lambda episode_id: row)
    monkeypatch.setattr(C, "read_record", lambda area: rec)
    design = designs.get("mip_nav")
    caps1, rule1 = episode.run_caps(design, {}, row["episode_id"], {"sha256": "c" * 64, "rung": "W3"})
    caps2, rule2 = episode.run_caps(design, {}, row["episode_id"], {"sha256": "e" * 64, "rung": "W3"})
    caps0, rule0 = episode.run_caps(design, {}, row["episode_id"], None)
    assert caps1 == {**COMPARISON_CAPS, "max_walk_m": walk_cap_m(55.5)} and rule1 == C.WALK_CAP_WORLD_RULE
    assert caps2 == {**COMPARISON_CAPS, "max_walk_m": walk_cap_m(62.0)} and rule2 == C.WALK_CAP_WORLD_RULE
    assert caps0["max_walk_m"] == walk_cap_m(20.0) and rule0 == WALK_CAP_RULE
    with pytest.raises(ValueError, match="is neither"):
        episode.run_caps(design, {}, row["episode_id"], {"sha256": "d" * 64, "rung": "W3"})


def test_a_silent_level_row_runs_in_w0_or_its_own_closure_s_world_only(monkeypatch):
    """A twin trip has a row at the silent level of each of its closures; each runs in W0 or in the world of the
    closure its level blanks, never in the other closure's world (MAINTAINING 5.57)."""
    from mapnav_eval.run_config import COMPARISON_CAPS, walk_cap_m
    from mapnav_runner import designs, episode, truth
    rec = record(
        closures=[
            {"id": "c1", "silent": {"level": "L0s1"},
             "world": {"file": "data/mapladder/worlds/mlX/closure_trips/c1.json", "world_sha256": "c" * 64}},
            {"id": "c2", "silent": {"level": "L0s2"},
             "world": {"file": "data/mapladder/worlds/mlX/closure_trips/c2.json", "world_sha256": "e" * 64}},
        ],
        trips=[{"id": "n1-n9", "slot": 7, "set": "pilot", "start": "n1", "goal": "lm", "closure": "c1",
                "level": 3, "worlds": {"W_c": {"world_sha256": "c" * 64, "ref_length_m": 55.5}},
                "extra_closures": {"c2": {"world_sha256": "e" * 64, "ref_length_m": 62.0}}}],
    )
    rows = {level: {"episode_id": f"area_mlX-{level}-dev-0007", "area": "area_mlX", "slot": 7, "map_level": level,
                    "ref_length_m": 20.0, "closure": {"record": "data/mapladder/closure_trips_mlX.json",
                                                      "trip": "n1-n9", "closure": "c1"}}
            for level in ("L0", "L0s1", "L0s2")}
    monkeypatch.setattr(truth, "episode", lambda episode_id: rows[episode_id.split("-")[1]])
    monkeypatch.setattr(C, "read_record", lambda area: rec)
    design = designs.get("mip_nav")
    w1, w2 = {"sha256": "c" * 64, "rung": "W3"}, {"sha256": "e" * 64, "rung": "W3"}
    for level in ("L0", "L0s1", "L0s2"):          # every row runs in W0
        assert episode.run_caps(design, {}, rows[level]["episode_id"], None)[0]["max_walk_m"] == walk_cap_m(20.0)
    for level in ("L0",):                          # M0's row in both closure worlds
        assert episode.run_caps(design, {}, rows[level]["episode_id"], w1)[0]["max_walk_m"] == walk_cap_m(55.5)
        assert episode.run_caps(design, {}, rows[level]["episode_id"], w2)[0]["max_walk_m"] == walk_cap_m(62.0)
    assert episode.run_caps(design, {}, rows["L0s1"]["episode_id"], w1)[0] == {**COMPARISON_CAPS,
                                                                               "max_walk_m": walk_cap_m(55.5)}
    assert episode.run_caps(design, {}, rows["L0s2"]["episode_id"], w2)[0]["max_walk_m"] == walk_cap_m(62.0)
    with pytest.raises(ValueError, match="blanks closure c1"):
        episode.run_caps(design, {}, rows["L0s1"]["episode_id"], w2)
    with pytest.raises(ValueError, match="blanks closure c2"):
        episode.run_caps(design, {}, rows["L0s2"]["episode_id"], w1)


def test_a_trip_with_extra_closures_gets_silent_levels_for_both_primary_and_extra_closures(tmp_path, monkeypatch):
    rec = record(
        closures=[
            {"id": "c1", "silent": {"level": "L0s1"},
             "world": {"file": "data/mapladder/worlds/mlX/closure_trips/c1.json", "world_sha256": "c" * 64}},
            {"id": "c2", "silent": {"level": "L0s2"},
             "world": {"file": "data/mapladder/worlds/mlX/closure_trips/c2.json", "world_sha256": "e" * 64}},
            {"id": "c3",
             "world": {"file": "data/mapladder/worlds/mlX/closure_trips/c3.json", "world_sha256": "f" * 64}},
        ],
        trips=[{"id": "n1-n9", "slot": 7, "set": "pilot", "start": "n1", "goal": "lm", "closure": "c1",
                "level": 3, "worlds": {"W_c": {"world_sha256": "c" * 64, "ref_length_m": 55.5}},
                "extra_closures": {"c2": {"world_sha256": "e" * 64, "ref_length_m": 62.0},
                                   "c3": {"world_sha256": "f" * 64, "ref_length_m": 65.0}}}],
    )
    monkeypatch.setattr(C, "REPO", tmp_path)
    monkeypatch.setattr(C, "DATA", tmp_path / "data")
    path = C.record_path("mlX")
    path.parent.mkdir(parents=True)
    path.write_bytes(C.json_bytes(rec))
    doc = C.given_trips("mlX")
    assert D.given_problems(doc, "mlX") == []
    assert doc["trips"][0]["levels"] == ["L0s1", "L0s2"]
