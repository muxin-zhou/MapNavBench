"""An indoor area's free floor (owner decision O91: ``free_floor``, ``area_floor``, ``./mapnav area floor <A>``) on
invented scenes: the point's nodes, the ground level, what is floor and what is furniture, start cells and what the
spawn rule chooses elsewhere, the files' bytes and pins; then on the synthetic test area mlU (``mapladder_fixture``,
its colliders a stand-in of the stage's): the floor made and pinned, the episodes drawn on it (a start on furniture
moves the way the point walks, never through a wall; a start on the floor stays; the frozen lengths and bits on the
walks), the area check's lines and their failures on broken rows, a goal the free floor does not reach refused, and an
outdoor area that has none."""
import dataclasses
import hashlib
import io
import json
import math

import numpy as np
import pytest
from shapely.geometry import Point
from shapely.ops import unary_union

from mapnav_eval.score import goal_members
import mapladder_fixture as F
from mapnav_runner import area_floor, areas, episode_checks, episode_draw, free_floor as ff
from mapnav_runner.__main__ import main


def box(x0, y0, z0, x1, y1, z1):
    """A solid box's 12 triangles, each face's front outward (right-handed)."""
    p = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    quads = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    return [[p[a], p[b], p[c]] for q in quads for a, b, c in ((q[0], q[1], q[2]), (q[0], q[2], q[3]))]


def floor_plane(x0, y0, x1, y1, z=0.0):
    return [[(x0, y0, z), (x1, y0, z), (x1, y1, z)], [(x0, y0, z), (x1, y1, z), (x0, y1, z)]]


def tris(*parts):
    return np.array([t for part in parts for t in part], np.float32)


ROOM = {"x0": 0.0, "y0": 0.0, "extent_m": 6.0}
GSTAR = {"nodes": [{"id": f"g{i}", "x": x, "y": y} for i, (x, y) in enumerate([(0.5, 0.5), (5.5, 0.5), (0.5, 5.5)])]}


def room():
    """A 6 m room: the floor, a rug (3 cm), a bed (0.45 m), a platform the point climbs (0.30 m), a table top on
    nothing (0.70 to 0.75 m: the body fits under it) and a wall across part of it."""
    return tris(floor_plane(-6, -6, 12, 12), box(1.0, 1.0, 0.0, 2.0, 2.0, 0.03), box(3.0, 1.0, 0.0, 5.0, 3.0, 0.45),
                box(1.0, 3.0, 0.0, 2.0, 4.0, 0.30), box(3.0, 4.0, 0.70, 4.0, 5.0, 0.75),
                box(0.0, 4.6, 0.0, 2.5, 4.8, 2.5))


def make_room(scene=None, frame=ROOM, gstar=GSTAR):
    raw, record = ff.make(room() if scene is None else scene, frame, gstar, area="mlX", stage={"scene": "test:room"},
                          colliders={"colliders": 6}, gstar_sha256="7" * 64, log=lambda *_: None)
    arrays = {k: np.load(io.BytesIO(raw[name])) for k, name in ff.ARRAYS.items()}
    floor = ff.FreeFloor(record, arrays["floor_k"], arrays["start"], arrays["walk_k"],
                         hashlib.sha256(raw[ff.RECORD]).hexdigest())
    return raw, record, floor


def test_the_node_test_takes_the_points_numbers():
    """The body's top (0.45 + 0.01 m), the first height its step cannot climb (0.35 m), its step between nodes (the
    smaller of 0.35 and 0.345 m) in 2 cm bins, and the 5 cm cells within its 0.15 m radius."""
    point, sha = ff.point_params()
    rule = ff.body_rule(point, point.sample_spacing_m, ff.CELL_M)
    assert (rule["top_k"], rule["up_k"], rule["step_k"], len(rule["offsets"])) == (23, 18, 17, 28)
    assert sha == point.sha256() and point.radius_m == 0.15


def test_floor_and_furniture_in_a_room():
    """The rug is floor (within the spawn rule's curb of the ground level); the bed, the platform the point climbs and
    the wall are not; under the table the floor is free floor, but the spawn rule would put a start on the table; the
    platform is part of what the point walks (``walk_k``), the bed (higher than its step) is not."""
    raw, record, floor = make_room()
    code = {name: floor.code_at(x, y) for name, (x, y) in {
        "floor": (0.5, 0.5), "rug": (1.5, 1.5), "bed": (4.0, 2.0), "platform": (1.5, 3.5),
        "under the table": (3.5, 4.5), "wall": (1.0, 4.7)}.items()}
    assert code == {"floor": ff.START, "rug": ff.START, "bed": ff.NOT_FLOOR, "platform": ff.NOT_FLOOR,
                    "under the table": ff.SPAWN_ELSEWHERE, "wall": ff.NOT_FLOOR}
    k = lambda a, x, y: int(a[floor.cell_of(x, y)[1], floor.cell_of(x, y)[0]])     # noqa: E731
    assert (k(floor.floor_k, 0.5, 0.5), k(floor.floor_k, 1.5, 1.5)) == (0, 1)
    assert k(floor.walk_k, 1.5, 3.5) == 15 and k(floor.walk_k, 4.0, 2.0) == ff.NO_FLOOR
    assert record["ground_level"]["k"] == 0 and record["counts"]["gstar_nodes_on_the_free_floor"] == 3
    assert record["files"] == {name: {"sha256": hashlib.sha256(raw[name]).hexdigest(), "bytes": len(raw[name])}
                               for name in ff.ARRAYS.values()}
    again, _, _ = make_room()
    assert again == raw                                                # the same triangles give the same bytes


def test_the_arrays_are_npy_format_1_and_read_back_against_their_pins(tmp_path):
    raw, record, _ = make_room()
    assert all(raw[name][:8] == b"\x93NUMPY\x01\x00" for name in ff.ARRAYS.values())
    folder = tmp_path / ff.FOLDER
    folder.mkdir(parents=True)
    for name, b in raw.items():
        (folder / name).write_bytes(b)
    pin = {"sha256": hashlib.sha256(raw[ff.RECORD]).hexdigest()}
    assert ff.read(tmp_path, pin).sha256 == pin["sha256"]
    with pytest.raises(ff.FloorRefused, match="pins"):
        ff.read(tmp_path, {"sha256": "0" * 64})
    (folder / "start.npy").write_bytes(raw["start.npy"][:-1] + bytes([raw["start.npy"][-1] ^ 3]))
    with pytest.raises(ff.FloorRefused, match="not the file its record pins"):
        ff.read(tmp_path, pin)


def test_a_line_of_sight_never_crosses_the_wall():
    _, _, floor = make_room()
    mask = floor.walk_cells(0.0)
    assert floor.line_ok((0.5, 4.2), (2.4, 4.2), mask) and not floor.line_ok((1.0, 4.2), (1.0, 5.2), mask)


def test_a_solid_floors_underside_is_no_floor():
    """A floor that is a closed solid slab 0.6 m thick: its underside has room for the body in the voxels (they hold
    surfaces only), but faces down, as the spawn ray never sees it: G*'s nodes vote by the lowest node that faces up,
    so the free floor is the slab's top, with its start cells."""
    scene = room()[2:]                                               # the room without its floor plane ...
    raw, record, floor = make_room(np.concatenate([scene, tris(box(-6, -6, -0.6, 12, 12, 0.0))]))   # ... on a slab
    assert record["ground_level"]["k"] == 0 and record["counts"]["start_cells"] > 0
    assert floor.code_at(0.5, 0.5) == ff.START and floor.code_at(4.0, 2.0) == ff.NOT_FLOOR


def test_the_stance_rule_takes_the_spawns_and_the_points_numbers():
    """The most a solid may lift the point placed at a start: the spawn's nominal trunk height (the executor's, as a
    run's spawn takes it) and its tolerance, less the point's base height (0.31 + 0.10 - 0.325 m); the 45 cells within
    its 0.15 m radius by their nearest point; over the start's own cell, the bins from 0.08 to 0.58 m."""
    from mapnav_eval.sim.params import ExecutorParams
    point, _ = ff.point_params()
    spawn = ff.spawn_params()
    assert spawn.base_nominal_m == ExecutorParams().nominal_base_height_m
    stance = ff.stance_rule(point, spawn, point.sample_spacing_m, ff.CELL_M)
    assert stance["lift_max_m"] == pytest.approx(spawn.base_nominal_m + spawn.base_tol_m - point.base_height_m)
    assert stance["lift_max_m"] == pytest.approx(0.085) and len(stance["bands"]) == 45
    assert (0, 0, 4, 28) in stance["bands"]


@pytest.mark.parametrize("top", [0.06, 0.12, 0.24])
def test_a_start_cell_is_where_the_point_placed_passes_the_spawns_stance_check(top):
    """A low box the point climbs (under its step: floor it walks by) lifts the point placed beside it: its bottom
    sphere rests on the box's edge (``Carrier.place``), and from 0.12 m its trunk stands beyond the stance's tolerance
    over the ground under it (``spawn.verify``), as Isaac refused area H2's start 6 on 4 Nov (a solid 0.24 m high).
    Such a cell is no start (``NO_STANCE``); a box of 6 cm, a doormat's, keeps its neighbours starts. At every start
    cell within 0.65 m of the box, the carrier itself, on the same box, stands within the stance: the cell holding
    the box's edge too, whose column holds the box's top."""
    from types import SimpleNamespace
    from mapnav_eval.sim import spawn as sp
    from mapnav_eval.sim.carrier.boxworld import BoxWorld, Solid
    from mapnav_eval.sim.carrier.carrier import Carrier
    frame = {"x0": 0.0, "y0": 0.0, "extent_m": 3.0}
    gstar = {"nodes": [{"id": "g0", "x": 0.5, "y": 0.5}, {"id": "g1", "x": 2.5, "y": 2.5}]}
    _, record, floor = make_room(tris(floor_plane(-6, -6, 9, 9), box(1.4, 1.4, 0.0, 1.7, 1.7, top)), frame, gstar)
    point, _ = ff.point_params()
    spawn = ff.spawn_params()
    world = BoxWorld([Solid("box", (1.55, 1.55, top / 2), (0.15, 0.15, top / 2))])

    def stance(x, y):
        carrier = Carrier(point, world)
        carrier.place(x, y, 0.0, 0.0)
        z = carrier.pose.h + point.base_height_m
        below = world.ray_down(x, y, z, 10.0)
        return sp.verify(SimpleNamespace(z=z, roll_deg=0.0, pitch_deg=0.0), 0.0, spawn,
                         surface_below=None if below is None else below.z,
                         overlaps=world.overlap_sphere((x, y, z), 0.06))
    beside = (1.325, 1.575)                                    # 7.5 cm from the box's west face
    lifts = top > stance_lift()
    assert floor.code_at(*beside) == (ff.NO_STANCE if lifts else ff.START)
    assert stance(*beside)["base_ok"] is not lifts
    g = floor.grid
    rows, cols = np.nonzero(floor.start == ff.START)
    xs, ys = g.x0 + (cols + 0.5) * g.cell_m, g.y0 + (rows + 0.5) * g.cell_m
    near = np.nonzero((np.abs(xs - 1.55) < 0.65) & (np.abs(ys - 1.55) < 0.65))[0]
    assert len(near) > 300 and all(stance(float(xs[t]), float(ys[t]))["ok"] for t in near)
    assert (record["counts"]["no_stance_cells"] > 0) is lifts and floor.code_at(0.5, 0.5) == ff.START


def stance_lift():
    point, _ = ff.point_params()
    return ff.stance_rule(point, ff.spawn_params(), point.sample_spacing_m, ff.CELL_M)["lift_max_m"]


def test_a_kept_starts_walk_never_leaves_the_floor_at_a_corner():
    """From a start off its cell's centre (one the start rule keeps where it was drawn), the walk first goes to its own
    cell's centre: a diagonal first step from the start itself could cut the corner of a cell off the floor, which the
    line of sight would keep and the area check refuse."""
    _, _, floor = make_room()
    mask = floor.walk_cells(0.0)
    walks = ff.goal_walks(floor, Point(0.5, 0.5).buffer(0.2), 0.3, 0.0)
    near = np.zeros_like(mask)                                       # floor cells beside a cell off the floor
    off = ~mask
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
        near |= np.roll(np.roll(off, dy, 0), dx, 1)
    rows, cols = np.nonzero(mask & near & (floor.start == ff.START))
    tried = 0
    for j, i in zip(rows.tolist(), cols.tolist()):
        cx, cy = floor.centre(i, j)
        ox, oy = ((0.02, 0.02), (0.02, -0.02), (-0.02, 0.02), (-0.02, -0.02))[(i + 2 * j) % 4]
        pts = ff.walk_from(floor, walks, (round(cx + ox, 3), round(cy + oy, 3)), 0.0)
        if pts is not None:
            tried += 1
            assert all(floor.line_ok(a, b, mask) for a, b in zip(pts[:-1], pts[1:])), (pts[:3], (i, j))
    assert tried > 200


def place_room():
    """An 8 m room: the drawn start (2, 3) on a bed the point cannot climb (0.5 m), a wall flush with the bed's south
    side, its walk on G* leaving the bed northwards; the goal far in the north-east."""
    frame = {"x0": 0.0, "y0": 0.0, "extent_m": 8.0}
    gstar = {"nodes": [{"id": f"g{i}", "x": x, "y": y} for i, (x, y) in enumerate([(0.5, 0.5), (6.0, 6.0), (2.0, 6.0)])]}
    _, _, floor = make_room(tris(floor_plane(-6, -6, 14, 14), box(1.0, 2.6, 0.0, 3.0, 4.0, 0.5),
                                 box(0.0, 2.4, 0.0, 5.0, 2.6, 2.5)), frame, gstar)
    members = [{"id": "goal", "geom": Point(7.0, 7.0).buffer(0.3)}]
    walks = ff.goal_walks(floor, members[0]["geom"], 1.0, 1.0)
    return floor, walks, members


def test_a_start_on_a_bed_it_cannot_climb_moves_along_its_walk_on_g_star_never_across_a_wall():
    """The bed is not part of what the point walks: the start rule's walk sets out from the first cell of it along the
    episode's walk on G* (north, off the bed), not from the nearest one in a straight line, which lies across the wall
    (south); the start moves to the nearest start cell from there."""
    floor, walks, members = place_room()
    drawn = (2.0, 3.0)
    _, widx, _, wr, wc = floor.walked_graph()
    g = floor.grid
    nearest = int(np.argmin(np.hypot(g.x0 + (wc + 0.5) * g.cell_m - drawn[0], g.y0 + (wr + 0.5) * g.cell_m - drawn[1])))
    assert g.y0 + (wr[nearest] + 0.5) * g.cell_m < 2.4                 # in a straight line: across the wall
    (x, y), moved = ff.place_start(floor, walks, drawn, members, 3.0, 1.0, [drawn, (2.0, 6.0)])
    assert y > 4.0 and abs(x - 2.0) < 0.05 and 1.0 < moved < 1.3 and floor.code_at(x, y) == ff.START
    assert ff.place_start(floor, walks, drawn, members, 3.0, 1.0, [drawn, (2.0, 3.5)]) is None   # never off the bed


def test_a_start_too_close_to_a_wall_steps_off_it_on_its_own_side():
    """A start on the floor 5 cm from the wall, where the body does not fit: the floor the point walks lies within the
    body's radius and a cell of it on its own side (the far side lies beyond the wall's thickness and the radius), so
    the walk sets out from there, whichever way its walk on G* runs (here through the wall, as no G* would)."""
    floor, walks, members = place_room()
    drawn = (4.0, 2.65)
    assert floor.code_at(*drawn) == ff.NOT_FLOOR and ff.reach_m(floor) == pytest.approx(0.2)
    (x, y), moved = ff.place_start(floor, walks, drawn, members, 3.0, 1.0, [drawn, (4.0, 1.0)])
    assert y > 2.6 and moved < 0.2 and floor.code_at(x, y) == ff.START


def test_two_episodes_never_start_at_one_point():
    """A start an earlier episode holds is passed over: the next start cell by the point's walk."""
    floor, walks, members = place_room()
    route = [(2.0, 3.0), (2.0, 6.0)]
    first, moved = ff.place_start(floor, walks, (2.0, 3.0), members, 3.0, 1.0, route)
    second, moved2 = ff.place_start(floor, walks, (2.0, 3.0), members, 3.0, 1.0, route, {first})
    assert second != first and moved2 >= moved and floor.code_at(*second) == ff.START
    assert ff.place_start(floor, walks, first, members, 3.0, 1.0, route, {first})[0] != first


def test_a_hub_goals_member_is_the_one_nearest_where_the_walk_enters_its_zone():
    """A hub's members share one area (O89), so each is taken by its own 0.5 m disc, as the draw takes it."""
    hub = {"goal_kind": "hub", "members": [{"id": "n1", "position": [0.0, 0.0]}, {"id": "n2", "position": [10.0, 0.0]}]}
    assert ff.nearest_member(hub, (9.0, 0.5)) == 1 and ff.nearest_member(hub, (1.0, 0.5)) == 0
    assert len({m["geom"].wkt for m in goal_members({"goal": hub})}) == 1     # the scorer's members: one area


# ----- the synthetic test area mlU ------------------------------------------------------------------------------------
@pytest.fixture
def ladder(tmp_path, monkeypatch):
    m, archive = F.install(tmp_path, monkeypatch)
    stage = tmp_path / "stage" / "stage.usd"
    stage.parent.mkdir()
    stage.write_text("#usda 1.0\n")
    manifest = tmp_path / "stage" / "manifest.json"
    manifest.write_text(json.dumps({"isaac_stage": str(stage), "mapnav_scene": {
        "scene": "test:flat", "stage_sha256": "5" * 64, "stage_identity": "6" * 64}}))
    m = dataclasses.replace(m, area_manifests={"mlU": manifest})
    monkeypatch.setattr(areas, "_MACHINE", m)
    monkeypatch.setattr(ff, "CELL_M", 0.1)          # a coarser cell keeps these tests quick; the room's is the real one
    yield m, archive
    for store in (m.area_store, m.sealed_area_store):      # a sealed folder is left as pytest can remove it
        if store.exists():
            areas.unseal(store)


def reader_of(scene):
    calls = []

    def read(area, manifest, machine, stage, box_, work, log):
        calls.append((area, stage.name, tuple(round(v, 3) for v in box_)))
        return scene, {"colliders": 3, "triangles": len(scene), "paths": ["/World/a", "/World/b"]}
    read.calls = calls
    return read


def drawn_l1(rows):
    return {r["slot"]: r for r in rows if r["map_level"] == "L1"}


def bed_against_a_wall(sx, sy):
    """A bed the point climbs (0.30 m, over the curb) under the drawn start, a wall just south of it: the nearest floor
    in a straight line lies across the wall."""
    return tris(floor_plane(-12, -12, 28, 28), box(sx - 1.0, sy - 0.4, 0.0, sx + 1.0, sy + 1.0, 0.30),
                box(sx - 3.0, sy - 0.6, 0.0, sx + 3.0, sy - 0.4, 2.5))


def floor_and_draw(m, archive, scene):
    rows, _ = F.drop_in("mlU", m, archive)
    read = reader_of(scene(drawn_l1(rows)))
    made = area_floor.make("mlU", m, pin=True, reader=read, log=lambda *_: None)
    doc = areas.read_manifest("mlU")
    doc["episodes"] = None
    areas.write_manifest("mlU", doc)
    placed, record = areas.draw("mlU", machine=m, pin=True)
    return rows, placed, record, made, read


def test_a_start_on_furniture_moves_the_way_the_point_walks_and_the_others_stay(ladder):
    m, archive = ladder

    def scene(l1):
        s = l1[1]["start"]
        return bed_against_a_wall(s["x"], s["y"])
    rows, placed, record, made, read = floor_and_draw(m, archive, scene)
    before, after = drawn_l1(rows), drawn_l1(placed)
    sx, sy = before[1]["start"]["x"], before[1]["start"]["y"]
    new = after[1]["start"]
    assert new["y"] > sy - 0.4 and after[1]["free_floor"]["start_moved_m"] > 1.0      # not across the wall
    floor = areas.area_data("mlU", m).floor
    assert all(floor.code_at(r["start"]["x"], r["start"]["y"]) == ff.START for r in after.values())
    for slot in range(2, 7):
        assert (after[slot]["start"]["x"], after[slot]["start"]["y"]) == \
               (before[slot]["start"]["x"], before[slot]["start"]["y"])
        assert after[slot]["free_floor"]["start_moved_m"] == 0.0
    for slot, r in after.items():
        assert r["cell"] == before[slot]["cell"] and all(r["goal"][k] == before[slot]["goal"][k] for k in (
            "destination_id", "members", "front_nodes", "labels"))
        assert r["reference_route"]["gt_nodes"] == before[slot]["reference_route"]["gt_nodes"]
        assert r["reference_route"]["via"] == "free floor" and r["iworld"]["rule"] == ff.BITS_RULE
    assert record["free_floor"]["sha256"] == areas.read_manifest("mlU")["free_floor"]["sha256"]
    assert read.calls == [("mlU", "stage.usd", tuple(round(v, 3) for v in ff.box_of(
        json.loads((m.sealed_area_store / "area_mlU/truth/area.json").read_text())["frame"])))]
    assert set(made) == {"area", "free_floor_sha256", "written", "pinned"}              # a test area: its pins only
    lines = areas.check("mlU", m)
    status = {n: s for s, n, _ in lines}
    assert [n for s, n, _ in lines if s == areas.FAIL] == []
    assert status["starts on the free floor"] == status["frozen lengths on the free floor"] == areas.PASS
    assert status["free floor"] == areas.PASS and status["the draw again"] == areas.PASS


def test_the_free_floor_is_made_again_to_its_pin_or_refused(ladder):
    m, archive = ladder
    scene = lambda l1: bed_against_a_wall(l1[1]["start"]["x"], l1[1]["start"]["y"])        # noqa: E731
    rows, placed, _, made, read = floor_and_draw(m, archive, scene)
    same = area_floor.make("mlU", m, reader=read, log=lambda *_: None)
    assert same["free_floor_sha256"] == made["free_floor_sha256"] and not same["pinned"]
    other = reader_of(tris(floor_plane(-12, -12, 28, 28)))
    with pytest.raises(areas.AreaRefused, match="re-pin on purpose"):
        area_floor.make("mlU", m, reader=other, log=lambda *_: None)
    with pytest.raises(areas.AreaRefused, match="pins a free floor already"):
        area_floor.make("mlU", m, pin=True, reader=other, log=lambda *_: None)


def test_a_slot_fix_on_a_free_floor_places_its_own_start_and_leaves_the_other_slots_as_they_were(ladder, tmp_path):
    """Owner decisions O97 and O91: on an area with a free floor, a fixed slot's start is placed on the floor by the
    same rule as every start (``START_RULE``, after the starts placed before it), its frozen length and bits measured
    on the floor's walk; every other slot keeps its placed rows byte for byte, and the area check's free-floor lines
    pass on the fixed rows."""
    m, archive = ladder
    scene = lambda l1: bed_against_a_wall(l1[1]["start"]["x"], l1[1]["start"]["y"])        # noqa: E731
    _, placed, _, _, _ = floor_and_draw(m, archive, scene)
    slot, goal, start, _ = F.another_pair(areas.area_data("mlU", m), placed)
    path = tmp_path / "slot_fixes.json"
    path.write_text(json.dumps(F.slot_fixes("mlU", (slot, goal, start))))
    doc = areas.read_manifest("mlU")
    doc["episodes"] = None
    areas.write_manifest("mlU", doc)
    fixed, _ = areas.draw("mlU", machine=m, pin=True, slot_fixes=path)
    before, after = F.by_slot(placed), F.by_slot(fixed)
    assert [s for s in before if episode_draw.rows_bytes(before[s]) != episode_draw.rows_bytes(after[s])] == [slot]
    for r in after[slot]:
        assert (r["goal"]["destination_id"], r["start"]["node"]) == (goal, start)
        assert r["reference_route"]["via"] == "free floor" and r["iworld"]["rule"] == ff.BITS_RULE
    lines = areas.check("mlU", m)
    status = {n: s for s, n, _ in lines}
    assert [n for s, n, _ in lines if s == areas.FAIL] == []
    assert status["starts on the free floor"] == status["frozen lengths on the free floor"] == areas.PASS


def test_a_start_shift_on_a_free_floor_is_refused_and_nothing_is_written(ladder, tmp_path):
    """Owner decisions O101 and O91: an area whose starts and walks lie on its free floor takes no start shift (the
    free floor places its starts by its own rule, ``START_RULE``): the pin is refused naming the slot alone, and the
    manifest and the store keep what they held."""
    m, archive = ladder
    scene = lambda l1: bed_against_a_wall(l1[1]["start"]["x"], l1[1]["start"]["y"])        # noqa: E731
    _, placed, _, _, _ = floor_and_draw(m, archive, scene)
    path = tmp_path / "slot_fixes.json"
    path.write_text(json.dumps(F.slot_fixes("mlU", (*F.own_pick(placed, 3), {"dx_m": 0.15, "dy_m": 0.0}))))
    doc = areas.read_manifest("mlU")
    doc["episodes"] = None
    areas.write_manifest("mlU", doc)
    manifest = areas.manifest_path("mlU").read_bytes()
    with pytest.raises(areas.AreaRefused, match=r"mlU: slot 3's start shift \(O101\) moves a start whose walk is on G"):
        areas.draw("mlU", machine=m, pin=True, slot_fixes=path)
    assert areas.manifest_path("mlU").read_bytes() == manifest
    assert not (areas.root("mlU", m) / areas.SLOT_FIXES).exists()


def test_a_goal_the_free_floor_does_not_reach_is_refused_and_kept(ladder):
    m, archive = ladder
    rows, _ = F.drop_in("mlU", m, archive)
    goal = drawn_l1(rows)[1]["goal"]
    x0, y0, x1, y1 = unary_union([mm["geom"] for mm in goal_members({"goal": goal})]).bounds
    covered = tris(floor_plane(-12, -12, 28, 28), box(x0 - 2.0, y0 - 2.0, 0.0, x1 + 2.0, y1 + 2.0, 0.6))  # zone: 1 m
    area_floor.make("mlU", m, pin=True, reader=reader_of(covered), log=lambda *_: None)
    doc = areas.read_manifest("mlU")
    doc["episodes"] = None
    areas.write_manifest("mlU", doc)
    with pytest.raises(areas.AreaRefused, match="episode 1: no cell of the free floor lies in its goal's zone") as exc:
        areas.draw("mlU", machine=m, pin=True)
    assert goal["destination_id"] not in str(exc.value)                   # a test area's goal is never named
    assert areas.read_manifest("mlU")["episodes"] is None


@pytest.mark.parametrize("broken, check", [
    ("start", "starts on the free floor"), ("across", "starts on the free floor"),
    ("route", "frozen lengths on the free floor"), ("bits", "bits"), ("unpinned", "starts on the free floor"),
    ("stance", "starts on the free floor")])
def test_the_checks_fail_on_rows_off_the_free_floor(ladder, broken, check):
    m, archive = ladder
    scene = lambda l1: bed_against_a_wall(l1[1]["start"]["x"], l1[1]["start"]["y"])        # noqa: E731
    rows, placed, _, _, _ = floor_and_draw(m, archive, scene)
    data = areas.area_data("mlU", m)
    sx, sy = drawn_l1(rows)[1]["start"]["x"], drawn_l1(rows)[1]["start"]["y"]
    g = data.floor.grid
    rr, cc = np.nonzero(data.floor.start == ff.START)
    xs, ys = g.x0 + (cc + 0.5) * g.cell_m, g.y0 + (rr + 0.5) * g.cell_m
    near = int(np.argmin(np.hypot(xs - sx, ys - sy)))         # the nearest start cell in a straight line ...
    assert ys[near] < sy - 0.6                                 # ... lies across the wall
    for r in placed:
        if r["slot"] != 1:
            continue
        if broken == "start":                                    # back on the bed
            r["start"].update(x=sx, y=sy)
        elif broken == "across":                                 # moved in a straight line, through the wall
            r["start"].update(x=round(float(xs[near]), 3), y=round(float(ys[near]), 3))
        elif broken == "route":                                  # through the wall
            r["reference_route"]["polyline"].insert(1, [sx, sy - 1.0])
        elif broken == "bits":
            r["iworld"]["bits"] = r["iworld"]["bits"] + 1.0
    if broken == "unpinned":
        data = dataclasses.replace(data, floor=None)
    elif broken == "stance":                                     # made when the spawn's stance allowed another lift
        data.floor.record["stance_rule"] = {**data.floor.record["stance_rule"], "lift_max_m": 0.2}
    got = {name: (ok, detail) for name, ok, detail in episode_checks.run_all(placed, data, None, only=(check,))}
    assert list(got) == [check] and got[check][0] is False
    assert {"start": "not in a start cell", "across": "the start rule (O91) gives another start",
            "route": "its reference route leaves the free floor", "bits": "bits, the row",
            "unpinned": "a free floor the area's manifest does not pin",
            "stance": "another stance rule"}[broken] in got[check][1]


def test_an_indoor_area_waits_for_its_free_floor_and_an_outdoor_area_has_none(ladder):
    m, archive = ladder
    F.drop_in("mlU", m, archive)
    F.drop_in("mlT", m, archive)
    lines = areas.check("mlU", m)
    assert [(s, n) for s, n, _ in lines if n == "free floor"] == [(areas.PENDING, "free floor")]
    assert "./mapnav area floor mlU --pin" in next(d for _, n, d in lines if n == "free floor")
    assert not [n for _, n, _ in areas.check("mlT", m) if "free floor" in n]
    with pytest.raises(areas.AreaRefused, match="outdoors"):
        area_floor.make("mlT", m, pin=True, reader=reader_of(tris(floor_plane(0, 0, 1, 1))), log=lambda *_: None)
    doc = areas.read_manifest("mlT")
    doc["free_floor"] = {"file": "truth/free_floor/free_floor.json", "sha256": "1" * 64, "bytes": 1, "rule": "O91"}
    assert areas.manifest_problems(doc, "mlT") == ["only an indoor area pins a free floor (owner decision O91)"]


def test_a_prepare_again_keeps_the_pinned_free_floor(ladder):
    m, archive = ladder
    scene = lambda l1: bed_against_a_wall(l1[1]["start"]["x"], l1[1]["start"]["y"])        # noqa: E731
    floor_and_draw(m, archive, scene)
    record = areas.prepare("mlU", archive, machine=m, force=True)
    assert {area_floor.floor_rel(n) for n in (*area_floor.FILES, ff.MADE)} <= set(record["kept_from_before"])
    assert not [n for s, n, _ in areas.check("mlU", m) if s == areas.FAIL]


def test_a_prepare_again_keeps_the_pinned_wall_grid(ladder, tmp_path):
    """The wall grid beside the free floor (the walls rule, clean round W2): a prepare again keeps it where it is the
    pinned one (``walls_grid.kept``, as ``area_floor.kept`` keeps the floor), so the draw and the check still read
    it; a grid that is not the pinned one is not kept."""
    from mapnav_runner import walls_grid as wg
    m, archive = ladder
    floor_and_draw(m, archive, lambda l1: bed_against_a_wall(l1[1]["start"]["x"], l1[1]["start"]["y"]))
    folder = m.sealed_area_store / "area_mlU"
    doc = areas.read_manifest("mlU")
    floor = ff.read(folder, doc[areas.FREE_FLOOR_KEY])
    free = floor.floor_k != ff.NO_FLOOR
    solid = ~free                                    # a made-up stage: every cell off the floor solid at all heights
    np.savez(tmp_path / "mlU.npz", wall=solid, free=free, solid_120=solid, solid_150=solid, solid_180=solid,
             solid_200=solid, x0=floor.grid.x0, y0=floor.grid.y0, cell=floor.grid.cell_m,
             heights=np.array([1.2, 1.5, 1.8, 2.0]))
    areas.unseal(folder)
    try:
        pin = wg.install(tmp_path / "mlU.npz", folder, floor.record["grid"], free)
    finally:
        areas.seal(folder)
    doc.update({areas.WALLS_KEY: pin, "episodes": None})
    areas.write_manifest("mlU", doc)
    areas.draw("mlU", machine=m, pin=True)                         # its rows store their goals' walls
    files = {f"{wg.FOLDER}/{wg.RECORD}", f"{wg.FOLDER}/{wg.ARRAY}"}
    assert set(wg.kept(areas.read_manifest("mlU"), folder)) == files
    assert wg.kept({**doc, areas.WALLS_KEY: {**pin, "sha256": "0" * 64}}, folder) == []
    record = areas.prepare("mlU", archive, machine=m, force=True)
    assert files <= set(record["kept_from_before"])
    assert areas.area_data("mlU", m).walls is not None
    assert not [n for s, n, _ in areas.check("mlU", m) if s == areas.FAIL]


def test_a_free_floor_made_from_other_truth_is_refused(ladder):
    """A free floor serves the truth it was made from (its record's frame and G*'s sha256): once the area's G* is
    pinned again, the draw refuses it and the check fails its line, until it is made again on purpose."""
    m, archive = ladder
    floor_and_draw(m, archive, lambda l1: tris(floor_plane(-12, -12, 28, 28)))
    folder = m.sealed_area_store / "area_mlU"
    path = folder / area_floor.GSTAR
    doc = areas.read_manifest("mlU")
    raw = (path.read_text().rstrip("\n") + " \n").encode()           # the same graph, another file
    areas.unseal(folder)
    path.write_bytes(raw)
    areas.seal(folder)
    doc["files"][area_floor.GSTAR].update(sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw))
    areas.write_manifest("mlU", doc)
    with pytest.raises(areas.AreaRefused, match="made from another frame or G\\*"):
        areas.area_data("mlU", m)
    lines = {n: (s, d) for s, n, d in areas.check("mlU", m)}
    assert lines["the area's data"][0] == areas.FAIL and "made from another frame or G*" in lines["the area's data"][1]
    [(status, name, detail)] = area_floor.status("mlU", doc, folder, m)
    assert (status, name) == (areas.FAIL, "free floor") and "made again on purpose" in detail


def test_the_floor_command_prints_a_test_areas_pins_only(ladder, tmp_path, capsys, monkeypatch):
    """``./mapnav area floor``: a test area's pins only (owner decision O24); a refusal is one line, exit 2."""
    m, archive = ladder
    F.drop_in("mlU", m, archive)
    F.drop_in("mlT", m, archive)
    profile = tmp_path / "machine.json"
    profile.write_text(json.dumps({"area_store": str(m.area_store), "sealed_area_store": str(m.sealed_area_store),
                                   "area_manifests": {"mlU": str(m.area_manifests["mlU"])}}))
    monkeypatch.setattr(area_floor, "read_colliders", reader_of(tris(floor_plane(-12, -12, 28, 28))))
    assert main(["area", "floor", "mlU", "--pin", "--machine", str(profile)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert set(out) == {"area", "free_floor_sha256", "written", "pinned"} and out["pinned"] is True
    assert main(["area", "floor", "mlT", "--machine", str(profile)]) == 2
    err = capsys.readouterr().err
    assert err.startswith("refused: area mlT is outdoors") and err.count("\n") == 1
