"""The walls rule on made-up wall grids (clean round W2; ``mapnav_runner.walls_grid``, ``mapnav_eval.score.walls``):
what counts as a wall between a robot and its goal, rule 6 (no wall between a goal and its walkway end), the stored
cells a row carries, the first point of a walk that counts as arrived (L*), and the truth file's install and read.
A grid of 5 cm cells, 10 m x 10 m, x0 = y0 = 0; walls 15 cm thick (3 cells) unless a test says otherwise."""
import json

import numpy as np
import pytest
import shapely
from shapely.geometry import Point, box

from mapnav_eval.score import walls as W
from mapnav_runner import episode_draw as ed, walls_grid as wg

CELL = 0.05
N = 200


def grid(*walls, free=None):
    """A WallGrid with wall cells in the given boxes (x0, y0, x1, y1 in metres)."""
    a = np.zeros((N, N), bool)
    for x0, y0, x1, y1 in walls:
        a[int(round(y0 / CELL)):int(round(y1 / CELL)), int(round(x0 / CELL)):int(round(x1 / CELL))] = True
    return wg.WallGrid(a, 0.0, 0.0, CELL, sha256="0" * 64)


def side(g, goal, xy, radius=1.0, zone=None):
    zone = goal if zone is None else zone
    return W.Walls(g.region(zone, goal, radius)).side(xy[0], xy[1], zone)


GOAL = box(5.3, 4.5, 5.8, 5.5)                      # a goal 0.3 m east of a wall at x = 5.0 .. 5.15
WALL = (5.0, 0.0, 5.15, 10.0)


def test_a_thin_wall_parts_the_robot_from_the_goal():
    g = grid(WALL)
    assert side(g, GOAL, (4.6, 5.0)) == "far"        # 0.7 m from the goal, across the wall
    assert side(g, GOAL, (6.3, 5.0)) == "own" and side(g, GOAL, (5.25, 4.0)) == "own"
    assert side(g, GOAL, (3.9, 5.0)) is None         # beyond r: no side


def test_a_door_lets_the_line_through_and_its_jambs_do_not():
    g = grid((5.0, 0.0, 5.15, 4.6), (5.0, 5.4, 5.15, 10.0))     # a door at y = 4.6 .. 5.4
    assert side(g, GOAL, (4.6, 5.0)) == "own"        # straight through the door
    assert side(g, GOAL, (4.6, 4.0)) == "far"        # its line to the goal's corner meets the jamb below the door


def test_a_goal_in_the_middle_of_a_room_is_reached_from_every_side():
    g = grid((0.0, 0.0, 10.0, 0.15), (0.0, 9.85, 10.0, 10.0))
    goal = box(4.5, 4.5, 5.5, 5.5)
    for xy in [(3.6, 5.0), (6.4, 5.0), (5.0, 3.6), (5.0, 6.4), (3.9, 3.9), (6.1, 6.1)]:
        assert side(g, goal, xy) == "own"


def test_a_goal_against_a_wall_is_not_reached_from_the_next_room():
    goal = box(5.15, 4.5, 5.6, 5.5)                 # against the wall's east face
    g = grid(WALL)
    assert side(g, goal, (4.7, 5.0)) == "far"        # the next room, 0.45 m from the goal through the wall
    assert side(g, goal, (5.9, 5.0)) == "own"
    # the goal's own cells, less than 2 cells (0.1 m) from its pieces, are never a wall: a wall thinner than that
    # against the goal does not part it from the next room (the rule's limit: a 15 cm wall does)
    thin = grid((5.05, 0.0, 5.15, 10.0))
    assert side(thin, goal, (4.7, 5.0)) == "own"


def test_a_corner_the_line_grazes_by_the_goal_is_no_wall_and_the_room_round_it_is_far():
    g = grid((5.0, 5.0, 10.0, 5.15), (5.0, 5.0, 5.15, 10.0))     # a room's corner at (5, 5), the room to the north east
    goal = box(5.15, 5.15, 5.6, 5.6)                 # in the corner
    assert side(g, goal, (6.3, 5.3)) == "own" and side(g, goal, (5.3, 6.3)) == "own"
    assert side(g, goal, (4.6, 4.6)) == "far"        # round the corner, outside the room
    assert side(g, goal, (6.0, 4.7)) == "far"        # below the room's south wall


def test_a_robot_a_little_off_the_free_floor_by_a_cupboard_keeps_its_side():
    """The body is 0.15 m wide: a robot whose centre stands 3 cm outside the free floor by a tall cupboard (its solid
    a wall at those heights) is no farther from the goal across the room for it."""
    cupboard = (2.0, 4.0, 2.6, 6.0)                  # solid at 1.2 .. 1.8 m: wall cells
    g = grid(cupboard)
    goal = box(3.5, 4.8, 3.9, 5.2)
    assert side(g, goal, (2.6 + 0.15 - 0.03, 5.0)) == "own"     # its body touching the cupboard, 3 cm off the floor
    assert side(g, goal, (1.8, 5.0), radius=2.0) == "far"         # behind the cupboard


def test_a_tall_goal_is_no_wall_to_itself():
    """A tall goal, a cupboard say, is solid at all three heights: its own cells (within 2 cells of its pieces) never
    count, so a robot in front of it is on its side even where the solid reaches a little beyond its footprint."""
    goal = box(5.0, 5.0, 5.6, 5.6)
    g = grid((4.95, 4.95, 5.65, 5.65))              # its solid, 5 cm beyond its footprint all round
    for xy in [(4.5, 5.3), (6.1, 5.3), (5.3, 4.5), (5.3, 6.1)]:
        assert side(g, goal, xy) == "own"


def test_hanging_things_over_the_free_floor_are_no_wall():
    """Solid cells over the free floor (a lamp, a door leaf the robot drives under) are not kept as walls."""
    z = {"wall": np.zeros((N, N), bool), "free": np.ones((N, N), bool)}
    z["wall"][100:104, :] = True                     # solid across the room, over free floor
    z["free"][:, :20] = False
    z["wall"][:, 10:13] = True                       # a wall off the free floor
    g = wg.WallGrid(z["wall"] & ~z["free"], 0, 0, CELL)
    assert not g.wall[100:104, 20:].any() and g.wall[50, 10:13].all()


def test_rule_6_is_one_function_of_a_walkway_end_and_the_pieces():
    g = grid(WALL)
    assert wg.wall_between(g, (4.6, 5.0), GOAL)       # the end across the wall
    assert not wg.wall_between(g, (6.3, 5.0), GOAL)
    assert not wg.wall_between(None, (4.6, 5.0), GOAL)          # no grid: no wall
    assert not wg.wall_between(g, (5.5, 5.0), GOAL)   # an end on the pieces
    door = grid((5.0, 0.0, 5.15, 4.6), (5.0, 5.4, 5.15, 10.0))
    assert not wg.wall_between(door, (4.6, 5.0), GOAL)


def test_the_coordinators_grid_is_read_as_it_counts(tmp_path):
    wall = np.zeros((N, N), bool)
    free = np.zeros((N, N), bool)
    wall[:, 100:103] = True
    wall[50, 120:125] = True
    free[50, 110:130] = True                         # that bit of solid hangs over the free floor
    np.savez(tmp_path / "mlX.npz", wall=wall, free=free, x0=0.0, y0=0.0, cell=CELL)
    g = wg.WallGrid.from_npz(tmp_path / "mlX.npz")
    assert g.wall[:, 100:103].all() and not g.wall[50, 120:125].any() and len(g.sha256) == 64
    assert wg.wall_between(g, (4.6, 5.0), GOAL)


def test_a_rows_stored_walls_are_the_cells_that_count_round_the_zone():
    g = grid(WALL, (0.0, 0.0, 10.0, 0.15))
    reg = g.region(GOAL, GOAL, 1.0)
    assert set(reg) == set(W.FIELDS) and reg["rule"] == W.RULE and reg["own_m"] == W.OWN_M
    walls = W.Walls(reg)
    i0, j0, ni, nj = reg["box"]
    assert np.array_equal(walls.cells, g.counted(i0, j0, i0 + ni, j0 + nj, GOAL))
    assert box(*shapely.bounds(walls.geom)).within(GOAL.buffer(1.0 + 2 * CELL + 1e-6).envelope)
    rng = np.random.default_rng(3)
    xs, ys = rng.uniform(4.0, 7.0, 400), rng.uniform(3.4, 6.6, 400)
    sides = walls.sides(xs, ys, GOAL)
    for x, y, s in zip(xs, ys, sides):
        if s:                                         # the stored cells decide as the grid does
            q = shapely.ops.nearest_points(GOAL, Point(x, y))[0]
            assert (s == 2) == (GOAL.distance(Point(x, y)) > 0 and g.crosses((x, y), (q.x, q.y), GOAL))


def test_the_reference_walk_ends_at_its_first_point_that_counts_as_arrived():
    """L* goes to the first point on the walk that counts as arrived: within r and on the goal's side; a walk that
    passes the goal behind its wall first goes on to the door."""
    g = grid((5.0, 0.0, 5.15, 7.0))                  # the wall ends at y = 7: a way round it
    walls = W.Walls(g.region(GOAL, GOAL, 1.0))
    pts = [(4.6, 2.0), (4.6, 7.5), (5.6, 7.5), (5.6, 5.6)]
    ok = lambda p: walls.side(p[0], p[1], GOAL) != "far"                     # noqa: E731  (free_floor.arrival_walk's)
    plain = ed.first_in_zone(pts, GOAL, 1.0)
    walled = ed.first_in_zone(pts, GOAL, 1.0, ok=ok)
    assert plain == pytest.approx(4.5 - 0.51 ** 0.5 - 2.0, abs=0.02)       # within r already behind the wall
    assert walled == pytest.approx(5.5 + 1.0 + 1.0, abs=0.02)               # round the wall's end, then within r


def math_dist(a, b):
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def test_the_truth_file_is_installed_on_the_floor_s_grid_and_read_as_pinned(tmp_path):
    wall = np.zeros((N, N), bool)
    free = np.ones((N, N), bool)
    free[:, 95:110] = False
    wall[:, 100:103] = True
    wall[10, 0:5] = True                             # hanging over the free floor
    z = dict(wall=wall, free=free, solid_120=wall, solid_150=wall, solid_180=wall, solid_200=wall,
             x0=0.0, y0=0.0, cell=CELL, heights=np.array([1.2, 1.5, 1.8, 2.0]))
    np.savez(tmp_path / "mlX.npz", **z)
    floor = {"x0": 0.0, "y0": 0.0, "cell_m": CELL}
    pin = wg.install(tmp_path / "mlX.npz", tmp_path / "area", floor, free)
    g = wg.read(tmp_path / "area", pin)
    assert g.wall[:, 100:103].all() and not g.wall[10, 0:5].any() and g.sha256 == pin["sha256"]
    rec = json.loads((tmp_path / "area" / wg.FOLDER / wg.RECORD).read_text())
    assert rec["solid_cells_on_free_floor"] == 5 and rec["wall_cells"] == 3 * N
    with pytest.raises(wg.WallsRefused, match="free floor's"):
        wg.install(tmp_path / "mlX.npz", tmp_path / "b", {**floor, "x0": 0.025}, free)
    with pytest.raises(wg.WallsRefused, match="free cells"):
        wg.install(tmp_path / "mlX.npz", tmp_path / "b", floor, ~free)
    (tmp_path / "area" / wg.FOLDER / wg.ARRAY).write_bytes(wg.npy_bytes(np.zeros((N, N), np.uint8)))
    with pytest.raises(wg.WallsRefused, match="not the one its record names"):
        wg.read(tmp_path / "area", pin)
    with pytest.raises(wg.WallsRefused, match="not the pinned one"):
        wg.read(tmp_path / "area", {**pin, "sha256": "0" * 64})


def test_an_area_manifest_pins_its_wall_grid_beside_its_free_floor(tmp_path, monkeypatch):
    """The manifest's ``walls``: null, or the pin {file: truth/walls/walls.json, sha256, bytes, rule}; only beside the
    free floor whose grid it lies on."""
    import mapladder_fixture as F
    from mapnav_runner import areas
    m, archive = F.install(tmp_path, monkeypatch)
    try:
        F.drop_in("mlT", m, archive)
        doc = areas.read_manifest("mlT")
        pin = {"file": f"{wg.FOLDER}/{wg.RECORD}", "sha256": "a" * 64, "bytes": 10, "rule": wg.SOURCE_RULE}
        assert areas.manifest_problems({**doc, areas.WALLS_KEY: None}, "mlT") == []
        assert any("needs the area's free floor" in p for p in
                   areas.manifest_problems({**doc, areas.FREE_FLOOR_KEY: None, areas.WALLS_KEY: pin}, "mlT"))
        for bad in ({**pin, "file": "truth/walls.json"}, {k: v for k, v in pin.items() if k != "rule"}, "walls"):
            assert any(p.startswith("walls must be null") for p in
                       areas.manifest_problems({**doc, areas.WALLS_KEY: bad}, "mlT"))
    finally:
        for store in (m.area_store, m.sealed_area_store):
            if store.exists():
                areas.unseal(store)
