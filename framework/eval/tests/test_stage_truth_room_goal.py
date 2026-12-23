"""A rung's stage truth measures a room goal to the zone the scorer scores (fw-27 (4); ``sim.world.truth_zone``,
``sim.world.room_zone_nodes``): the room's floor plus the headline radius walked, by the run's body on the stage being
judged, each stage its own; every other goal keeps its reference point. Box worlds, no pxr.

The fixture: a room (x 2 .. 6, y 0.5 .. 4) whose south wall has two 1 m doors, A (x 2.5 .. 3.5) and B (x 4.5 .. 5.5);
the start is in the corridor south of it at (0, -1.5) and the reference point (the row's front node) just outside door
B at (5, -0.5)."""
from __future__ import annotations

import copy

import numpy as np
import pytest

from mapnav_eval.score import episode as E, room_zone as RZ
from mapnav_eval.sim import world
from mapnav_eval.sim.capabilities import SimRefusal
from mapnav_eval.stage_truth import geometry as G, query as Q
from mapnav_eval.stage_truth.field import FieldError

CARRIER = {"schema": "mapnav_harness.carrier/1", "params": {"radius_m": 0.15, "height_m": 0.45, "max_step_up_m": 0.35,
                                                            "max_step_down_m": 0.345, "max_slope_deg": 50.0,
                                                            "clearance_m": 0.01}}
WIDE = copy.deepcopy(CARRIER)
WIDE["params"]["radius_m"] = 0.45                    # passes neither 1 m door
H = 2.6
WALLS = [(1.8, 2.5, 0.3, 0.5, 0, H), (3.5, 4.5, 0.3, 0.5, 0, H), (5.5, 6.2, 0.3, 0.5, 0, H),
         (1.8, 2.0, 0.3, 4.2, 0, H), (6.0, 6.2, 0.3, 4.2, 0, H), (1.8, 6.2, 4.0, 4.2, 0, H)]
REGION = (-1.0, 9.0, -3.0, 5.0)
ROOM = [[2.0, 0.5], [6.0, 0.5], [6.0, 4.0], [2.0, 4.0], [2.0, 0.5]]
START, POINT = [0.0, -1.5], [5.0, -0.5]
ROOM_GOAL = {"point": POINT, "room": {"id": "R", "outline": [ROOM], "floor_level_m": 0.0, "walk_m": 1.0}}
DOOR_A_FILLED = (2.0, 4.0, 0.3, 2.0, 0.0, 2.0)       # debris over door A and the room's floor behind it
POINT_BLOCKED = (4.6, 5.4, -0.9, -0.1, 0.0, 2.0)     # debris on the reference point, before door B
# the floor not built over the room and its doors (ground slabs everywhere else, 0.4 m clear of the outline)
NO_FLOOR_GROUND = [(-1, 9, -3, 0.1, -0.1, 0.0), (-1, 1.6, 0.1, 5, -0.1, 0.0), (6.4, 9, 0.1, 5, -0.1, 0.0),
                   (1.6, 6.4, 4.4, 5, -0.1, 0.0)]
SHA_W0, SHA_RUNG = "b" * 64, "a" * 64


def product(extra=(), sha=SHA_RUNG, *, floor=True):
    p = (G.from_boxes(WALLS + list(extra), REGION) if floor
         else G.from_boxes(WALLS + list(extra) + NO_FLOOR_GROUND, REGION, ground_z=None))
    return G.GeometryProduct(p.triangles, p.owner, p.owners, dict(p.provenance, stage={"stage_sha256": sha}))


def stage_rung(**over):
    doc = {"schema": world.SCHEMA, "rung": "W1", "summary": "a snapshot", "layers": [], "events": [],
           "goal_may_be_unreachable": True,
           "stage": {"scene": "fixture:room@t1", "area": "bimfxF1", "ladder": "construction", "rung": "t1",
                     "root_sha256": "c" * 64, "stage_sha256": SHA_RUNG}}
    doc.update(over)
    return world.from_document(doc)


def both(rung_product, carrier=CARRIER):
    """(zone rule, point rule) of one rung stage against W0."""
    rung = stage_rung()
    return (world.stage_truth(rung, rung_product, carrier, START, ROOM_GOAL, base=product(sha=SHA_W0)),
            world.stage_truth(rung, rung_product, carrier, START, tuple(POINT), base=product(sha=SHA_W0)))


def test_control_a_room_reachable_both_ways_gives_the_same_reachability_and_an_l_star_no_longer():
    """Control: on the intact room (rung as W0) the zone and the point are both reachable; the zone's L* is no longer
    than the point's (the zone holds the floor's approach by door A, nearer the start), and equal to its baseline's."""
    zone, point = both(product())
    assert zone["reachable"] is point["reachable"] is True
    assert zone["ref_length_m"] <= point["ref_length_m"]
    assert zone["ref_length_m"] == pytest.approx(zone["base_ref_length_m"])
    assert point["ref_length_m"] == pytest.approx(point["base_ref_length_m"])
    assert zone["goal_zone"] == world.ROOM_ZONE and "goal_zone" not in point


def test_a_rung_that_fills_the_room_by_its_near_door_but_leaves_the_point_free_is_an_effect():
    """Debris over door A and the floor behind it, door B and the reference point free: the point's L* is the
    baseline's (the old rule: no effect), the zone's is not (the room is now entered by door B only)."""
    zone, point = both(product([DOOR_A_FILLED]))
    assert point["reachable"] and point["ref_length_m"] == pytest.approx(point["base_ref_length_m"], abs=1e-6)
    assert zone["reachable"] and zone["ref_length_m"] > zone["base_ref_length_m"] + 1.0


def test_a_rung_that_blocks_the_point_while_the_room_stays_reachable_by_its_other_door_is_reachable():
    """Debris on the reference point before door B: the point is unreachable (the old rule), the room is reachable
    by door A with its L*, the baseline's."""
    zone, point = both(product([POINT_BLOCKED]))
    assert point["reachable"] is False and point["ref_length_m"] is None
    assert zone["reachable"] is True and zone["ref_length_m"] == pytest.approx(zone["base_ref_length_m"], abs=1e-6)


def test_a_room_with_no_standable_node_of_its_zone_on_the_rung_is_unreachable_with_its_reason():
    """The room's floor and doors not built: its zone holds no node, so it is unreachable there with the reason, never
    an error; the point outside stays reachable. A rung that may not cut the goal off is refused, as a point is."""
    bare = product(floor=False)
    zone, point = both(bare)
    assert zone["reachable"] is False and zone["ref_length_m"] is None
    assert "room 'R' has no node the body can stand at within 1 m walked of its floor" in zone["unreachable_reason"]
    assert point["reachable"] is True
    assert not world.room_zone_nodes(Q.walkable_field(bare, CARRIER), [ROOM], 0.0, 1.0).any()
    with pytest.raises(SimRefusal, match="cuts the goal off"):
        world.stage_truth(stage_rung(goal_may_be_unreachable=False), bare, CARRIER, START, ROOM_GOAL)


def test_the_baseline_is_measured_to_its_own_stage_s_zone():
    """With door A filled on the rung, the baseline's L* is still its own zone's (by door A), not the rung's zone's."""
    zone, _ = both(product([DOOR_A_FILLED]))
    wf0 = Q.walkable_field(product(sha=SHA_W0), CARRIER)
    own = Q.answer(wf0, START, {"nodes": world.room_zone_nodes(wf0, [ROOM], 0.0, 1.0)}, with_path=False)
    assert zone["base_ref_length_m"] == pytest.approx(own["l_star_m"], abs=1e-6)
    assert zone["base_ref_length_m"] < zone["ref_length_m"] - 1.0


def test_the_zone_is_the_run_body_s_own_never_the_reference_body_s():
    """A body too wide for either door has no walk into the room, and its own zone (the floor plus 1 m of ITS walk)
    never leaves the room: unreachable. The reference capsule's zone reaches outside the doors, where the wide body
    can stand: measured to it, the room would read reachable."""
    rung = stage_rung()
    wide = world.stage_truth(rung, product(), WIDE, START, ROOM_GOAL)
    assert wide["reachable"] is False and "no walk joins" in wide["unreachable_reason"]
    assert world.stage_truth(rung, product(), CARRIER, START, ROOM_GOAL)["reachable"] is True     # control
    wfw, wfc = Q.walkable_field(product(), WIDE), Q.walkable_field(product(), CARRIER)
    capsule_zone = {"nodes": world.room_zone_nodes(wfc, [ROOM], 0.0, 1.0)}
    assert Q.answer(wfw, START, capsule_zone, with_path=False)["reachable"] is True


def test_the_zone_is_exactly_the_nodes_the_scorer_counts_as_arrived():
    """``room_zone_nodes`` is the scorer's own zone at the headline radius: the nodes whose distance a ``RoomZone``
    (the scorer's file) stores is within it; and at each node's cell centre and level the scorer's own arrival rule
    (``score.episode.false_arrival``, the same comparison as its success column) counts a declared arrival there as
    arrived exactly when the node is in the zone (sampled in, out and on the boundary ring)."""
    wf = Q.walkable_field(product([DOOR_A_FILLED]), CARRIER)
    mask = world.room_zone_nodes(wf, [ROOM], 0.0, 1.0)
    zone = RZ.RoomZone.build(wf, [ROOM], 0.0, goal_id="R", body={"name": "capsule"}, stage={})
    with np.errstate(invalid="ignore"):
        stored = zone.dist <= 1.0
    assert np.array_equal(mask, stored) and mask.any() and (~mask & wf.standable).any()
    rng = np.random.default_rng(3)
    k, j, i = np.nonzero(wf.standable)
    d = zone.dist[k, j, i]
    ring = np.flatnonzero((d > 0.8) & (d < 1.2))             # the zone's edge, where a lenient test would differ
    pick = np.concatenate([rng.choice(len(k), 200, replace=False), rng.choice(ring, min(len(ring), 200), replace=False)])
    for n in pick:
        x, y = wf.grid.centre(i[n], j[n])
        d_fp = zone.distance(float(x), float(y), float(wf.level[k[n], j[n], i[n]]))
        arrived = E.false_arrival(True, d_fp, 1.0) is False
        assert arrived == bool(mask[k[n], j[n], i[n]])
    assert E.false_arrival(True, 1.0, 1.0) is False and E.false_arrival(True, 1.0 + 1e-6, 1.0) is True    # control


def test_the_zone_s_nodes_are_only_nodes_the_body_can_stand_at():
    """A node set naming every node of the field: only its standable nodes are goal nodes (never a node the body
    cannot stand at, whatever the caller's mask holds)."""
    wf = Q.walkable_field(product(), CARRIER)
    assert (~wf.standable).any()                              # control: the field has nodes the body cannot stand at
    assert np.array_equal(Q.goal_mask(wf, {"nodes": np.ones(wf.shape, bool)}), wf.standable)


def test_object_and_point_goals_keep_the_reference_point():
    """A goal that is no room goal (a point pair, or {"point"} with no room: an object or point goal, a MapLadder
    episode's, a probe's) is measured to its point within the radius: the same answer as the point zone, and the
    record names no goal zone (read as the point)."""
    rung = stage_rung()
    pair = world.stage_truth(rung, product([DOOR_A_FILLED]), CARRIER, START, tuple(POINT), base=product(sha=SHA_W0))
    named = world.stage_truth(rung, product([DOOR_A_FILLED]), CARRIER, START, {"point": POINT},
                              base=product(sha=SHA_W0))
    wf = Q.walkable_field(product([DOOR_A_FILLED]), CARRIER)
    direct = Q.answer(wf, START, {"point": POINT, "radius_m": 0.0}, with_path=False)
    assert pair == named and pair["ref_length_m"] == direct["l_star_m"] and "goal_zone" not in pair
    assert world.goal_zone_rule(tuple(POINT)) == world.goal_zone_rule({"point": POINT}) == world.POINT_ZONE
    assert world.goal_zone_rule(ROOM_GOAL) == world.ROOM_ZONE


def test_a_node_zone_must_be_a_bool_array_of_the_field_s_shape():
    """Control: a node set of the field's shape is accepted (its standable nodes); one of another shape, another
    type, or beside a point is refused with its reason."""
    wf = Q.walkable_field(product(), CARRIER)
    nodes = world.room_zone_nodes(wf, [ROOM], 0.0, 1.0)
    assert np.array_equal(Q.goal_mask(wf, {"nodes": nodes}), nodes & wf.standable)
    for bad in ({"nodes": nodes[:, 1:]}, {"nodes": nodes.astype(np.uint8)}, {"nodes": nodes, "point": POINT},
                {"nodes": nodes.tolist()}):
        with pytest.raises(FieldError, match="a node zone is") as exc:
            Q.goal_mask(wf, bad)
        assert exc.value.code == Q.BAD_ZONE
