"""The goal zone rule (clean round W2, decided by the lead of the repair): a landmark goal made one area (``episode_draw.zone_shape``,
``AreaData.goal_zone``, the area manifest's ``goal_zone``), its pieces kept in the row for the second score
(``goal.before``), the policy's picks unchanged; and slot fixes pinned with a request file at once."""
import json

import pytest
from shapely.geometry import Point, Polygon

import mapladder_fixture as F
from mapnav_runner import areas, episode_draw as ed, truth

L_SHAPE = [Polygon([(0, 0), (10, 0), (10, 10), (8, 10), (8, 2), (0, 2)])]       # an L: its bay around (5, 5), 3 m from it
ROWS = [Polygon([(0, 0), (20, 0), (20, 3), (0, 3)]), Polygon([(0, 12), (20, 12), (20, 15), (0, 15)])]
FRONT = (14.0, 5.0)                                                               # a walkway end 4 m off the L


@pytest.fixture
def ladder(tmp_path, monkeypatch):
    m, archive = F.install(tmp_path, monkeypatch)
    yield m, archive
    for store in (m.area_store, m.sealed_area_store):
        if store.exists():
            areas.unseal(store)


def test_an_object_becomes_the_hull_of_its_pieces_and_of_its_walkway_end():
    [(zone, ring, held)] = ed.zone_shape("one_area", L_SHAPE, [FRONT], roofed=True)
    assert zone.contains(Point(5, 5))                    # a map draws an object as a box: its bay is the object's
    assert zone.distance(Point(*FRONT)) < 1e-9 and held == [0]     # the walkway end belongs to the goal
    assert ring[0] == ring[-1] and all(round(v, ed.ZONE_ROUND) == v for p in ring for v in p)


def test_an_object_behind_a_wall_from_its_walkway_end_is_its_pieces_alone():
    """Rule 6 (clean round W2): with a wall cell on the straight line from the walkway end to the pieces' nearest
    point, the zone is the pieces' hull alone; a wall beside that line leaves the hull with the end."""
    import numpy as np
    from mapnav_runner.walls_grid import WallGrid
    wall = np.zeros((300, 400), bool)                   # 5 cm cells over 20 m x 15 m
    wall[:, 240:243] = True                              # a 15 cm wall at x = 12.0 .. 12.15 m, the end beyond it
    [(zone, _, held)] = ed.zone_shape("one_area", L_SHAPE, [FRONT], roofed=True, walls=WallGrid(wall, 0, 0, 0.05))
    assert zone.equals(L_SHAPE[0].convex_hull) and zone.distance(Point(*FRONT)) > 3.5 and held == [0]
    wall[:, :] = False
    wall[160:, 240:243] = True                           # the wall ends at y = 8 m: the line to the L passes below it
    [(zone, _, _)] = ed.zone_shape("one_area", L_SHAPE, [FRONT], roofed=True, walls=WallGrid(wall, 0, 0, 0.05))
    assert zone.distance(Point(*FRONT)) < 1e-9


def test_an_area_keeps_its_outline_and_is_joined_to_its_walkway_end_by_a_narrow_step():
    [(zone, _, held)] = ed.zone_shape("one_area", L_SHAPE, [FRONT], roofed=False)
    assert zone.distance(Point(5, 5)) > 2.5              # a lawn's bay is not the lawn
    assert zone.distance(Point(*FRONT)) < 1e-9 and held == [0]
    assert zone.area < L_SHAPE[0].area + 4.0 * 2 * ed.ZONE_STEP_HALF_M + 0.5


def test_an_area_of_several_pieces_is_their_closing_with_the_ground_between_them_and_no_corner():
    """The coordinator, clean round W2: a car park of two rows is one area with the lane between them (the closing by
    7.5 m: out by it, back in by it), not their hull: the corners beyond the rows' ends stay out."""
    [(zone, _, held)] = ed.zone_shape("one_area", ROWS, [(10.0, 7.5)], roofed=False)
    assert zone.contains(Point(10, 7.5)) and zone.contains(Point(3, 7.5)) and zone.geom_type == "Polygon"
    assert not zone.contains(Point(0.5, 7.5)) and ROWS[0].union(ROWS[1]).convex_hull.contains(Point(0.5, 7.5))
    assert held == [0]


def test_an_area_s_pieces_far_apart_stay_members_of_their_own_and_the_walkway_end_joins_the_nearest():
    """Clean round W2 Q3 (decided by the lead of the repair): pieces less
    than 15 m apart (outline to outline, single linkage) are one group, made
    one area by their closing where they face each other; pieces end to end farther apart than the closing joins stay
    parts of their own; a piece farther than 15 m from every other is a group of its own; the walkway end belongs to
    the nearest part alone (its step), the other parts hold none."""
    chain = Polygon([(34, 0), (44, 0), (44, 3), (34, 3)])            # 14 m beyond the rows' end, in line with them
    far = Polygon([(60, 0), (70, 0), (70, 3), (60, 3)])            # 16 m from the chain: a group of its own
    groups = ed.zone_shape("one_area", ROWS + [chain, far], [(72.0, 6.0)], roofed=False)
    assert len(groups) == 3
    zones = [z for z, _, _ in groups]
    assert zones[0].contains(Point(10, 7.5)) and zones[1].covers(chain) and zones[2].covers(far)
    assert not any(z.contains(Point(27, 1.5)) for z in zones)        # end to end, 14 m: no ground between
    assert not any(z.contains(Point(52, 1.5)) for z in zones)        # the ground between far groups is no goal
    assert [h for _, _, h in groups] == [[], [], [0]] and zones[2].distance(Point(72.0, 6.0)) < 1e-9
    side = Polygon([(0, 17), (20, 17), (20, 20), (0, 20)])           # side by side, 14 m apart: one area
    [(zone, _, _)] = ed.zone_shape("one_area", [ROWS[0], side], [(10.0, 10.0)], roofed=False)
    assert zone.contains(Point(10, 10))


def test_the_closing_leaves_out_class_0_ground_unless_that_cuts_the_area_in_two():
    """The coordinator, clean round W2: ground the closing added that the area's classes raster codes 0 (inside a
    building, not walkable) is taken out of the zone, unless taking it out would cut the zone in pieces (a zone is one
    ring: a building the lane surrounds stays a hole filled, ground no robot stands on)."""
    import numpy as np

    class Frame:                                     # 1 m pixels, world = pixel corners
        def world_to_rc(self, xy):
            xy = np.asarray(xy, float)
            return np.column_stack([xy[:, 1] - 0.5, xy[:, 0] - 0.5])

        def px_to_world(self, uv):
            return np.asarray(uv, float)

    cls = np.full((20, 30), 2, np.uint8)
    cls[5:10, 14:22] = 0                             # a building at the lane's end, x 14..22, y 5..10
    [(zone, _, _)] = ed.zone_shape("one_area", ROWS, [(3.0, 7.5)], roofed=False, ground=(cls, Frame(), "x"))
    assert not zone.intersects(Polygon([(14.2, 5.2), (19.8, 5.2), (19.8, 9.8), (14.2, 9.8)]))
    assert zone.contains(Point(3, 7.5)) and zone.contains(Point(12, 7.5)) and zone.covers(ROWS[0])
    assert zone.covers(ROWS[1])
    cls[5:10, :] = 0                                 # a building across the whole lane: taking it out cuts the area
    [(zone, _, _)] = ed.zone_shape("one_area", ROWS, [(3.0, 7.5)], roofed=False, ground=(cls, Frame(), "x"))
    assert zone.contains(Point(10, 7.5))


def test_the_convex_hull_rule_fills_an_area_s_bay_too_and_footprint_is_no_zone_rule():
    [(zone, _, _)] = ed.zone_shape("convex_hull", L_SHAPE, [FRONT], roofed=False)
    assert zone.contains(Point(5, 5))
    with pytest.raises(ValueError):
        ed.zone_shape("footprint", L_SHAPE, [FRONT], roofed=False)


def test_a_zone_the_millimetre_rounding_would_make_touch_itself_stores_a_valid_ring():
    """A notch 0.4 mm off the opposite edge: rounded to the millimetre the ring would touch itself; the row's ring is
    then its rounded points' hull, valid, and the polygon returned is the ring's own (Gemini's finding)."""
    notch = Polygon([(0, 0), (10, 0), (10, 10), (5, 0.0004), (0, 10)])
    assert notch.is_valid and not Polygon([(0, 0), (10, 0), (10, 10), (5, 0.0), (0, 10)]).is_valid
    [(zone, ring, _)] = ed.zone_shape("one_area", [notch], [], roofed=False)
    assert Polygon(ring).is_valid and zone.equals(Polygon(ring)) and zone.covers(notch)
    assert all(round(v, ed.ZONE_ROUND) == v for p in ring for v in p)


def test_the_manifest_names_a_goal_zone_rule_or_none(ladder):
    m, archive = ladder
    F.drop_in("mlT", m, archive)
    doc = areas.read_manifest("mlT")
    assert areas.manifest_problems(doc, "mlT") == []
    for good in ({"rule": "one_area"}, {"rule": "convex_hull"}, None):
        assert areas.manifest_problems({**doc, areas.GOAL_ZONE_KEY: good}, "mlT") == []
    for bad in ({"rule": "footprint"}, {"rule": "hull"}, {"rule": "one_area", "why": "x"}, "one_area"):
        assert any("goal_zone must be null" in p for p in areas.manifest_problems({**doc, areas.GOAL_ZONE_KEY: bad},
                                                                                  "mlT"))


def test_one_area_keeps_every_pick_and_keeps_the_goal_before_for_the_second_score(ladder):
    """The rule changes the goals' zones and what is measured to them, never the policy's picks: every slot keeps its
    start node and goal; each landmark goal is one member ``<id>#zone``; ``goal.before`` holds its pieces and its
    frozen length to them, the old row's; the area check passes."""
    m, archive = ladder
    rows, _ = F.drop_in("mlT", m, archive)
    doc = areas.read_manifest("mlT")
    doc[areas.GOAL_ZONE_KEY], doc["episodes"] = {"rule": "one_area"}, None
    areas.write_manifest("mlT", doc)
    new, _ = areas.draw("mlT", machine=m, pin=True)
    old_by, new_by = F.by_slot(rows), F.by_slot(new)
    assert sorted(old_by) == sorted(new_by)
    landmarks = 0
    for s in old_by:
        for a, b in zip(old_by[s], new_by[s]):
            assert (a["start"]["node"], a["goal"]["destination_id"]) == (b["start"]["node"], b["goal"]["destination_id"])
            if b["goal"]["goal_kind"] != "landmark":
                assert "before" not in b["goal"] and b["goal"]["members"] == a["goal"]["members"]
                continue
            landmarks += 1
            assert [mm["id"] for mm in b["goal"]["members"]] == [f"{b['goal']['destination_id']}#{ed.GOAL_ZONE_MEMBER}"]
            assert b["goal"]["zone_rule"] == "one_area"
            assert b["goal"]["before"]["members"] == a["goal"]["members"]
            assert b["goal"]["before"]["ref_length_m"] == a["ref_length_m"]
            assert b["goal"]["before"]["ref_footprint_id"] == a["ref_footprint_id"]
            assert b["ref_length_m"] <= a["ref_length_m"]          # the zone holds the pieces: never farther
    assert landmarks
    budgets = {}
    for r in new:
        if "walk_budget" in r:
            assert budgets.setdefault(r["slot"], r["walk_budget"]) == r["walk_budget"]
    assert not budgets or all(b["route_m"] is None or b["route_m"] > 0 for b in budgets.values())
    lines = areas.check("mlT", m)
    assert [n for s, n, _ in lines if s == areas.FAIL] == []


def test_slot_fixes_and_a_request_file_are_pinned_at_once_only_over_episodes_drawn_anew(ladder, tmp_path):
    """Slot fixes that take a goal off the routes need the request file without its sentence, and each alone is
    refused: with the episodes' pin set to null both are taken at once (the file then checked as any request file);
    over pinned episodes they stay one at a time."""
    m, archive = ladder
    rows, _ = F.drop_in("mlU", m, archive)
    slot, goal, start, _ = F.another_pair(areas.area_data("mlU", m), rows)
    path, requests = tmp_path / "slot_fixes.json", tmp_path / "requests.json"
    path.write_text(json.dumps(F.slot_fixes("mlU", (slot, goal, start))))
    requests.write_text("{}")
    with pytest.raises(areas.AreaRefused, match="one at a time"):
        areas.draw("mlU", machine=m, pin=True, requests=requests, slot_fixes=path)
    doc = areas.read_manifest("mlU")
    doc["episodes"] = None
    areas.write_manifest("mlU", doc)
    with pytest.raises(areas.AreaRefused) as got:
        areas.draw("mlU", machine=m, pin=True, requests=requests, slot_fixes=path)
    assert "one at a time" not in str(got.value) and "the request file" in str(got.value)


def test_a_goal_made_one_area_still_counts_its_pieces_for_the_reading_s_places():
    """A goal of two pieces that a parse draws as two places of its name stays a group for the goal lookup
    (``truth.goal_place``, the inputs' check "goals are places") after the zone rule made it one member."""
    pieces = [{"id": "g#0", "footprint": [[[0, 0], [1, 0], [1, 1], [0, 0]]]},
              {"id": "g#1", "footprint": [[[5, 0], [6, 0], [6, 1], [5, 0]]]}]
    goal = {"members": [{"id": "g#zone", "footprint": [[[0, 0], [6, 0], [6, 1], [0, 0]]]}],
            "before": {"rule": "footprint", "members": pieces}}
    body = {"places": [{"name": "Goal", "nodes": ["a"]}, {"name": "Goal", "nodes": ["b"]}]}
    assert truth.goal_members(goal) == 2 and truth.goal_members({"members": pieces[:1]}) == 1
    assert truth.goal_members({}) == 1
    assert truth.goal_place(body, "Goal", truth.goal_members(goal))["nodes"] == ["a", "b"]
    with pytest.raises(ValueError):
        truth.goal_place(body, "Goal", len(goal["members"]))      # counted by its one zone member: refused


def test_the_walk_cap_takes_the_trip_s_drawn_route_when_its_row_records_one(monkeypatch):
    """Clean round W2 Q4: max(2 L*, L* + 100 m, 1.5 R) with the row's drawn route R; without R (or the switch off) the
    old max(2 L*, L* + 100 m)."""
    from mapnav_eval import run_config as rc
    assert rc.walk_cap_m(100.0) == 200.0 and rc.walk_cap_m(100.0, None) == 200.0
    assert rc.walk_cap_m(100.0, 150.0) == 225.0 and rc.walk_cap_m(100.0, 120.0) == 200.0
    assert rc.walk_cap_m(20.0, 90.0) == 135.0 and rc.walk_cap_m(20.0, 0.0) == 120.0
    assert rc.table_caps(100.0, 150.0)["max_walk_m"] == 225.0 and rc.table_caps(100.0)["max_walk_m"] == 200.0
    monkeypatch.setattr(rc, "WALK_CAP_ROUTE", False)
    assert rc.walk_cap_m(100.0, 150.0) == 200.0


def test_the_drawn_route_through_a_merged_place_counts_the_walk_between_its_members():
    """Gemini's review of the drawn route R (clean round W2): a drawn node that merges several G* nodes (a hub, a
    square) is crossed by the G* walk between the member a way ends at and the member the next way leaves from, not at
    no cost. A map with a hub: way 1 ends at its member a, way 2 leaves from its member b, 50 m from a on G*."""
    from types import SimpleNamespace
    drawing = SimpleNamespace(
        ids=["w1", "w2"], uv={"S": None, "H": None, "G": None},
        ends={"w1": ("S", "H"), "w2": ("H", "G")},
        chains={"w1": ("s", [(0.0, 0.0), (10.0, 0.0)], "a"), "w2": ("b", [(60.0, 0.0), (70.0, 0.0)], "g")},
        members={"S": ["s"], "H": ["a", "b", "c"], "G": ["g"]})
    walks = {frozenset(("a", "b")): 50.0, frozenset(("a", "c")): 20.0, frozenset(("b", "c")): 30.0}
    gstar_m = lambda x, y: walks.get(frozenset((x, y)))                          # noqa: E731
    assert ed.drawn_route_m(drawing, (0.0, 0.0), ["g"]) == 20.0                  # the hub at no cost (before)
    assert ed.drawn_route_m(drawing, (0.0, 0.0), ["g"], gstar_m) == 70.0         # a -> b, 50 m, its shortest
    assert ed.drawn_route_m(drawing, (0.0, 0.0), ["c"], gstar_m) == 30.0         # a goal member of the hub itself
    assert ed.drawn_route_m(drawing, (0.0, 0.0), ["x"], gstar_m) is None


def test_the_area_check_compares_every_field_a_trip_shares_across_its_levels():
    """Gemini's review (clean round W2): the walk budget, the goal before the zone rule, the zone rule and the stored
    walls are the trip's, the same at every level; a row whose level differs is a problem the check names."""
    from mapnav_runner import episode_checks as ec
    assert {"walk_budget"} <= set(ec.LADDER_SAME)
    assert {"before", "zone_rule", "walls"} <= set(ec.GOAL_SAME)
    a = {"slot": 1, "walk_budget": {"route_m": 10.0}, "goal": {"before": {"rule": "footprint"}, "zone_rule": "one_area",
                                                               "walls": {"cells": [0, 4]}}}
    assert ec._same_problems([a, json.loads(json.dumps(a))]) == []
    for key, b in (("walk_budget", {**a, "walk_budget": {"route_m": 11.0}}),
                   ("goal.before", {**a, "goal": {**a["goal"], "before": {"rule": "x"}}}),
                   ("goal.zone_rule", {**a, "goal": {**a["goal"], "zone_rule": "convex_hull"}}),
                   ("goal.walls", {**a, "goal": {**a["goal"], "walls": {"cells": [1, 4]}}})):
        assert ec._same_problems([a, b]) == [f"episode 1: {key} differs between its levels"]


def test_a_zone_the_rounding_makes_touch_itself_is_mended_and_keeps_its_concavity():
    """``rounded_ring``: a slit narrower than the millimetre closes when the outline is rounded, so the rounded ring
    touches itself; mended (``buffer(0)``), the zone keeps its notch (a concavity such as the class 0 cut leaves),
    where the hull of the rounded points would fill it. A neck narrower than the millimetre parts the zone in two when
    mended: the hull joins them, as before."""
    u = Polygon([(0, 0), (0.9998, 0), (0.9998, 1.0), (1.0002, 1.0), (1.0002, 0), (10, 0), (10, 10), (7, 10), (7, 3),
                 (3, 3), (3, 10), (0, 10)])
    assert u.is_valid and not Polygon([[round(x, 3), round(y, 3)] for x, y in u.exterior.coords]).is_valid
    z = Polygon(ed.rounded_ring(u))
    assert z.is_valid and not z.contains(Point(5, 6)) and z.area == pytest.approx(72.0, abs=1e-6)
    neck = Polygon([(0, 0), (4, 0), (4, 1.9998), (6, 1.9998), (6, 0), (10, 0), (10, 4), (6, 4), (6, 2.0002),
                    (4, 2.0002), (4, 4), (0, 4)])
    assert neck.is_valid
    h = Polygon(ed.rounded_ring(neck))
    assert h.is_valid and h.area == pytest.approx(40.0, abs=1e-6)
    sq = Polygon([(0.00049, 0), (2, 0), (2, 2), (0, 2)])
    assert ed.rounded_ring(sq) == [[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0], [0.0, 0.0]]
