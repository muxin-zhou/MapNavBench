"""Doors (fw-27 (1), 2026-11-10): a door is an operable element, in the stage at a run's start and closed, never an
obstacle in the truth (``stage_truth.operable``, ``GeometryProduct.truth_triangles``); opening it is a callable action
served by the body's door policy, the placeholder ``oracle_door`` (``mapnav_eval.sim.doors``), on the CPU box world by
taking the door's solids out and in Isaac by making its prim inactive in the session layer (proved here on a pxr
fixture stage, no Isaac)."""
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from eval_support import small_config
from mapnav_eval.sim import BackendSim, Pose2D
from mapnav_eval.sim import doors as D
from mapnav_eval.stage_truth import extract as X
from mapnav_eval.stage_truth import geometry as G
from mapnav_eval.stage_truth import query as Q
from mapnav_eval.stage_truth.operable import operable_of

CARRIER = {"radius_m": 0.15, "height_m": 0.45, "max_step_up_m": 0.35, "max_step_down_m": 0.345,
           "max_slope_deg": 50.0, "clearance_m": 0.01}
REGION, BAND = (0.0, 8.0, 0.0, 6.0), (-0.5, 3.0)
START, GOAL = [1.0, 3.0], {"point": [7.0, 3.0], "radius_m": 0.0}
# a wall across the floor at x 4 with a 1 m doorway at y 2.5-3.5, and the door's leaf in it (box 2)
WALLS = [(4.0, 4.3, 0.0, 2.5, 0.0, 2.5), (4.0, 4.3, 3.5, 6.0, 0.0, 2.5)]
LEAF = (4.1, 4.2, 2.5, 3.5, 0.0, 2.2)


# ----- the truth: every door can be opened ---------------------------------------------------------------------------
def test_the_operable_rule_is_a_door_by_its_class_or_its_category_and_never_a_non_physical_one():
    assert operable_of(["IfcDoor"]) == "doors" and operable_of(["ifcdoorstandardcase"]) == "doors"
    assert operable_of(["IfcBuildingElementProxy"], "doors") == "doors"
    assert operable_of(["IfcWall"], "walls") is None and operable_of(["IfcWindow"]) is None
    assert operable_of(["IfcDoor", "IfcOpeningElement"]) is None


def test_a_door_s_triangles_stay_in_the_product_and_the_truth_walks_through_it():
    product = G.from_boxes(WALLS + [LEAF], REGION, band=BAND, doors={2: "door/1"})
    assert [d["id"] for d in product.doors] == ["door/1"] and product.owners[3]["door"] == "door/1"
    assert len(product.truth_triangles()) == len(product.triangles) - 12          # the leaf's 12 left out
    assert Q.truth(product, CARRIER, START, GOAL, with_path=False)["reachable"]
    shut = G.from_boxes(WALLS + [LEAF], REGION, band=BAND)                       # the same leaf, no door
    assert not Q.truth(shut, CARRIER, START, GOAL, with_path=False)["reachable"]
    assert len(product.truth_triangles(closed=["door/1"])) == len(product.triangles)


def test_a_door_record_is_its_footprint_centre_level_and_top():
    d = G.from_boxes(WALLS + [LEAF], REGION, band=BAND, doors={2: "door/1"}).doors[0]
    assert d["footprint"] == [[[4.1, 2.5], [4.2, 2.5], [4.2, 3.5], [4.1, 3.5]]]          # its cells, not one past
    assert d["centre"] == [4.15, 3.0] and (d["level_m"], d["top_m"]) == (0.0, 2.2) and d["owners"] == [3]
    assert d["elements"] == ["door/1"]


def test_a_door_footprint_is_the_union_of_its_triangles_projections_never_their_hull():
    """A leaf swung open beside its frame (an L of two thin plates, 0.9 m each way): its footprint covers the L, not
    the 0.9 x 0.9 square its hull would (the 25 swung ctr doors); a leaf of no thickness keeps its cells."""
    ell = np.concatenate([G.box_triangles((0, 0, 0), (0.9, 0.04, 2.1)), G.box_triangles((0, 0, 0), (0.04, 0.9, 2.1))])
    rings = G.door_footprint(ell)
    assert rings == [[[0.0, 0.0], [0.9, 0.0], [0.9, 0.05], [0.0, 0.05]], [[0.0, 0.05], [0.05, 0.05], [0.05, 0.9],
                                                                          [0.0, 0.9]]]
    door = D.Door.from_record(G.door_record("l", [0], ell))
    assert door.distance(0.6, 0.6) == pytest.approx(0.55)              # inside the square, outside the L
    plane = np.array([[[0, 0, 0], [0.6, 0.6, 0], [0.6, 0.6, 2]], [[0, 0, 0], [0.6, 0.6, 2], [0, 0, 2]]], float)
    cells = G.door_footprint(plane)
    assert len(cells) == 12 and all(r[2][0] - r[0][0] == pytest.approx(0.05) for r in cells)   # its diagonal


def test_door_elements_sharing_an_ifc_globalid_are_one_door():
    """A leaf and its ``__glass`` sibling (one IFC GlobalId) are one door, its id the smaller path; an element with no
    GlobalId is a door of its own."""
    owners = [{"door": "/W/d/leaf"}, {"door": "/W/d/leaf__glass"}, {"door": "/W/e/leaf"}, {}]
    groups = G.group_doors(owners, {"/W/d/leaf": "G1", "/W/d/leaf__glass": "G1", "/W/e/leaf": None})
    assert groups == {"/W/d/leaf": {"elements": ["/W/d/leaf", "/W/d/leaf__glass"], "global_id": "G1"},
                      "/W/e/leaf": {"elements": ["/W/e/leaf"], "global_id": None}}
    assert [o.get("door") for o in owners] == ["/W/d/leaf", "/W/d/leaf", "/W/e/leaf", None]
    tri = np.concatenate([G.box_triangles((4.1, 2.5, 0), (4.2, 3.0, 2.2)), G.box_triangles((4.1, 3.0, 0),
                                                                                         (4.2, 3.5, 2.2)),
                          G.box_triangles((6.1, 2.5, 0), (6.2, 3.5, 2.2))])
    owner = np.repeat(np.arange(3, dtype=np.int32), 12)
    recs = G.door_records(tri, owner, owners[:3], groups)
    assert [(r["id"], r["owners"], r["global_id"]) for r in recs] == [("/W/d/leaf", [0, 1], "G1"),
                                                                       ("/W/e/leaf", [2], None)]
    assert recs[0]["footprint"] == [[[4.1, 2.5], [4.2, 2.5], [4.2, 3.5], [4.1, 3.5]]]


def test_the_extraction_makes_one_door_of_elements_sharing_a_globalid_and_isaac_opens_them_together(tmp_path):
    from pxr import Sdf, Usd
    st = _stage(tmp_path / "s.usda")
    _box(st, "/World/floor", (0.0, 8.0, 0.0, 6.0, -0.2, 0.0))
    _box(st, "/World/wall_a", WALLS[0], "IfcWall")
    _box(st, "/World/wall_b", WALLS[1], "IfcWall")
    for name, box in (("leaf", (4.1, 4.2, 2.5, 3.0, 0.0, 2.2)), ("leaf__glass", (4.1, 4.2, 3.0, 3.5, 0.0, 2.2))):
        m = _box(st, f"/World/Doors/{name}", box, "IfcDoor", "doors")
        m.GetPrim().CreateAttribute("ifc:globalId", Sdf.ValueTypeNames.String).Set("0abcDEF")
    st.GetRootLayer().Save()
    p = X.extract(tmp_path / "s.usda", REGION, BAND, identity=False)
    assert [(d["id"], d["elements"], d["global_id"]) for d in p.doors] == [
        ("/World/Doors/leaf", ["/World/Doors/leaf", "/World/Doors/leaf__glass"], "0abcDEF")]
    assert p.provenance["operable"]["doors"] == 1 and p.provenance["operable"]["door_elements"] == 2
    stage = Usd.Stage.Open(str(tmp_path / "s.usda"))
    opener = D.UsdSessionDoors(stage)
    assert [d.id for d in opener.doors()] == ["/World/Doors/leaf"] and opener.doors()[0].footprint == tuple(
        D.Door.from_record(p.doors[0]).footprint)
    opener.set_open("/World/Doors/leaf", True)
    assert not stage.GetPrimAtPath("/World/Doors/leaf").IsActive()
    assert not stage.GetPrimAtPath("/World/Doors/leaf__glass").IsActive()


def test_a_product_without_doors_hashes_as_before_and_a_bad_door_list_is_refused():
    plain = G.from_boxes(WALLS, REGION, band=BAND)
    # the digest the product had before fw-27 (framework 05914ab): no doors key enters a product without doors
    assert plain.digest == "476198450d5614ab0f199e8b81c5e2cc4c924c781324414a5d71c0abb1d441a8"
    assert plain.digest == G.content_sha256(plain.triangles, plain.owner, plain.owners, plain.provenance)
    assert "doors" not in plain.meta() and plain.identity()["doors"] == 0
    product = G.from_boxes(WALLS + [LEAF], REGION, band=BAND, doors={2: "door/1"})
    with pytest.raises(G.GeometryError, match="does not list it"):
        G.GeometryProduct(product.triangles, product.owner, product.owners, product.provenance, doors=[])
    with pytest.raises(G.GeometryError, match="no door"):
        product.truth_triangles(closed=["door/9"])


def test_a_product_with_doors_saves_and_loads_them(tmp_path):
    product = G.from_boxes(WALLS + [LEAF], REGION, band=BAND, doors={2: "door/1"})
    back = G.load(product.save(tmp_path / "p.npz"))
    assert back.doors == product.doors and back.digest == product.digest


# ----- the extraction: an IfcDoor element with a collider ------------------------------------------------------------
def _stage(path):
    from pxr import Usd, UsdGeom
    st = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    UsdGeom.SetStageUpAxis(st, "Z")
    UsdGeom.Xform.Define(st, "/World")
    return st


def _box(st, path, box, labels=None, category=None):
    from pxr import Sdf, UsdGeom, UsdPhysics
    x0, x1, y0, y1, z0, z1 = box
    tri = G.box_triangles((x0, y0, z0), (x1, y1, z1))
    mesh = UsdGeom.Mesh.Define(st, path)
    mesh.CreatePointsAttr([tuple(map(float, p)) for p in tri.reshape(-1, 3)])
    mesh.CreateFaceVertexCountsAttr([3] * len(tri))
    mesh.CreateFaceVertexIndicesAttr(list(range(3 * len(tri))))
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    if labels:
        mesh.GetPrim().CreateAttribute("ifc:class", Sdf.ValueTypeNames.String).Set(labels)
    if category:
        mesh.GetPrim().CreateAttribute("ifc:category", Sdf.ValueTypeNames.String).Set(category)
    return mesh


def _door_stage(tmp_path, leaf_class="IfcDoor", category="doors"):
    """A non-BIM fixture: a floor, the wall with its doorway and a door leaf element (class and category given)."""
    st = _stage(tmp_path / "s.usda")
    _box(st, "/World/floor", (0.0, 8.0, 0.0, 6.0, -0.2, 0.0))
    _box(st, "/World/wall_a", WALLS[0], "IfcWall")
    _box(st, "/World/wall_b", WALLS[1], "IfcWall")
    _box(st, "/World/Doors/leaf", LEAF, leaf_class, category)
    st.GetRootLayer().Save()
    return tmp_path / "s.usda"


def test_the_extraction_lists_an_ifcdoor_element_and_the_truth_passes_it(tmp_path):
    p = X.extract(_door_stage(tmp_path), REGION, BAND, identity=False)
    assert [d["id"] for d in p.doors] == ["/World/Doors/leaf"]
    assert p.provenance["operable"]["doors"] == 1
    assert Q.truth(p, CARRIER, START, GOAL, with_path=False)["reachable"]
    wall = X.extract(_door_stage(tmp_path / "w", leaf_class="IfcWall", category="walls"), REGION, BAND,
                     identity=False)
    assert wall.doors == [] and not Q.truth(wall, CARRIER, START, GOAL, with_path=False)["reachable"]


def test_a_door_with_no_collider_is_no_obstacle_and_not_listed_whatever_its_category(tmp_path):
    """A door leaf with no collider of its own (or a disabled one), filed under a census category: a door all the same,
    so never a census obstacle; no obstacle in physics either, so it is not listed (one with none is counted)."""
    st = _stage(tmp_path / "s.usda")
    _box(st, "/World/floor", (0.0, 8.0, 0.0, 6.0, -0.2, 0.0))
    _box(st, "/World/wall_a", WALLS[0], "IfcWall")
    _box(st, "/World/wall_b", WALLS[1], "IfcWall")
    from pxr import UsdPhysics
    leaf = _box(st, "/World/Doors/leaf", LEAF, "IfcDoor", "furniture")
    leaf.GetPrim().RemoveAPI(UsdPhysics.CollisionAPI)
    st.GetRootLayer().Save()
    p = X.extract(tmp_path / "s.usda", REGION, BAND, identity=False)
    assert p.doors == [] and p.provenance["operable"]["doors_without_collider"] == 1
    assert not p.provenance["census"]["elements_added"]
    assert Q.truth(p, CARRIER, START, GOAL, with_path=False)["reachable"]
    leaf.GetPrim().ApplyAPI(UsdPhysics.CollisionAPI)                    # ... and one whose collider is disabled
    UsdPhysics.CollisionAPI(leaf.GetPrim()).CreateCollisionEnabledAttr(False)
    st.GetRootLayer().Save()
    p = X.extract(tmp_path / "s.usda", REGION, BAND, identity=False)
    assert p.doors == [] and not p.provenance["census"]["elements_added"]
    assert Q.truth(p, CARRIER, START, GOAL, with_path=False)["reachable"]


def test_a_door_filed_under_a_census_category_is_still_a_door(tmp_path):
    p = X.extract(_door_stage(tmp_path, category="furniture"), REGION, BAND, identity=False)
    assert [d["id"] for d in p.doors] == ["/World/Doors/leaf"]
    assert not p.provenance["census"]["elements_added"]


# ----- the door policy: the placeholder ------------------------------------------------------------------------------
DOOR = D.Door("d", (((4.1, 2.5), (4.2, 2.5), (4.2, 3.5), (4.1, 3.5)),), (4.15, 3.0), 0.0, 2.2)


def _nothing_solid(door, segments):
    """The line of sight of a world with nothing solid in it: the rule's other tests alone (sight: below)."""
    return [True] * len(segments)


def _state(x, y=3.0, yaw_deg=0.0, z=0.0, radius=0.15, doors=(DOOR,), step_up=D.DEFAULT_STEP_UP_M,
           clear=_nothing_solid):
    return D.DoorState(x, y, z, math.radians(yaw_deg), radius, tuple(doors), step_up_m=step_up, clear=clear)


def test_the_placeholder_opens_the_door_within_its_reach_and_not_past_it():
    """Within the body's radius + 0.6 m (the coordinator's design, fw-27 (1)) of the footprint, for any body's radius."""
    assert (D.REACH_MARGIN_M, D.FACING_DEG) == (0.6, 60.0)
    for radius in (0.15, 0.33):
        reach = radius + 0.6
        assert D.OracleDoor().open(_state(4.1 - reach + 0.01, radius=radius)).door == "d"
        assert D.OracleDoor().open(_state(4.1 - reach - 0.01, radius=radius)).reason == D.NO_DOOR


def test_the_placeholder_opens_only_a_door_some_part_of_which_is_in_front_of_the_robot():
    """In front: a part of the footprint within the 60 degree cone, within reach (the coordinator's ruling: the
    footprint, not its centre)."""
    x = 3.9                                                            # 0.2 m short of the leaf
    side = (4.2 - x) * math.tan(math.radians(D.FACING_DEG))            # the leaf's corner (4.2, 2.5) at the cone's edge
    assert D.OracleDoor().open(_state(x, 2.5 - side + 0.02, yaw_deg=0.0)).door == "d"
    assert D.OracleDoor().open(_state(x, 2.5 - side - 0.02, yaw_deg=0.0)).reason == D.NO_DOOR   # within reach, aside
    assert D.OracleDoor().open(_state(x, yaw_deg=180.0)).reason == D.NO_DOOR
    assert D.OracleDoor().open(_state(x, yaw_deg=90.0 - D.FACING_DEG + 1.0)).door == "d"


def test_a_wide_door_faced_squarely_at_close_range_opens():
    """A 2.4 m door (fantasy's, sixty5's) faced squarely near one end: its centre lies 74 degrees aside, but the leaf
    straight ahead, 0.2 m off, is in front."""
    wide = D.Door("w", (((4.1, 0.0), (4.15, 0.0), (4.15, 2.4), (4.1, 2.4)),), (4.125, 1.2), 0.0, 2.2)
    state = _state(3.9, 0.3, yaw_deg=0.0, doors=(wide,))
    assert math.degrees(math.atan2(1.2 - 0.3, 4.125 - 3.9)) > D.FACING_DEG
    assert D.OracleDoor().open(state).door == "w"


def test_the_part_in_front_must_itself_be_within_reach():
    """A leaf along the heading, 0.7 m aside: within reach (0.15 + 0.6 m) only where it lies aside; its part in the
    cone starts 0.7 / sin 60 = 0.81 m off, past reach: refused."""
    long_leaf = D.Door("l", (((2.0, 3.7), (5.0, 3.7), (5.0, 3.75), (2.0, 3.75)),), (3.5, 3.725), 0.0, 2.2)
    state = _state(2.8, 3.0, yaw_deg=0.0, doors=(long_leaf,))
    assert long_leaf.distance(2.8, 3.0) == pytest.approx(0.7)
    assert long_leaf.in_front_m(2.8, 3.0, 0.0) == pytest.approx(0.7 / math.sin(math.radians(60.0)))
    assert D.OracleDoor().open(state).reason == D.NO_DOOR


def test_the_placeholder_opens_the_nearest_door_in_front_ties_by_id():
    near = D.Door("z_near", (((4.1, 2.5), (4.2, 2.5), (4.2, 3.5), (4.1, 3.5)),), (4.15, 3.0), 0.0, 2.2)
    far = D.Door("a_far", (((4.4, 2.5), (4.5, 2.5), (4.5, 3.5), (4.4, 3.5)),), (4.45, 3.0), 0.0, 2.2)
    assert D.OracleDoor().open(_state(3.9, doors=(far, near), radius=0.35)).door == "z_near"
    twin = D.Door("a_twin", near.footprint, near.centre, 0.0, 2.2)
    assert D.OracleDoor().open(_state(3.9, doors=(near, twin), radius=0.35)).door == "a_twin"


def test_the_placeholder_opens_a_door_on_the_robot_s_own_level_only():
    assert D.OracleDoor().open(_state(3.8, z=D.DOOR_PROBE_M - 2.2 + 0.01)).reason == D.NO_DOOR   # leaf below
    assert D.OracleDoor().open(_state(3.8, z=-D.DEFAULT_STEP_UP_M - 0.01)).reason == D.NO_DOOR    # door a step up
    assert D.OracleDoor().open(_state(3.8, z=-D.DEFAULT_STEP_UP_M + 0.01)).door == "d"
    assert D.OracleDoor().open(_state(3.8, z=-0.2, step_up=0.19)).detail == {"why": D.NOT_ON_LEVEL}   # the body's own
    assert D.OracleDoor().open(_state(3.8, z=-0.2, step_up=0.21)).door == "d"


def test_an_unknown_door_policy_is_refused_and_every_body_has_the_placeholder():
    from mapnav_eval.sim import bodies
    from mapnav_eval.sim.capabilities import SimRefusal
    with pytest.raises(SimRefusal, match="no door policy"):
        D.get("learned_v0")
    for name, spec in bodies.registry().items():
        assert spec.door_policy == D.ORACLE_DOOR, name
    spec = bodies.get("capsule")
    from dataclasses import replace
    assert any("door_policy" in p for p in bodies.spec_problems(replace(spec, name="x", backend_names={
        "kinematic": "cpu_x"}, door_policy="learned_v0"), bodies.registry()))


# ----- the action on the CPU carrier ---------------------------------------------------------------------------------
def _carrier_sim(tmp_path=None):
    from mapnav_eval.sim.carrier.boxworld import BoxWorld, Solid
    from mapnav_eval.sim.carrier.config import DEFAULT_CONFIG, load_config
    from mapnav_eval.sim.carrier.cpu_backend import CpuCarrierBackend
    world = BoxWorld([Solid("wall_a", (3.1, -2.0, 1.0), (0.05, 1.5, 1.0)), Solid("wall_b", (3.1, 2.0, 1.0),
                                                                                (0.05, 1.5, 1.0)),
                      Solid("leaf", (3.1, 0.0, 1.0), (0.03, 0.5, 1.0))], doors={"door1": ["leaf"]})
    be = CpuCarrierBackend(world, load_config(DEFAULT_CONFIG)["params"])
    return BackendSim(be, small_config(noise=False, safety_enabled=False), runs_root=tmp_path), be


def test_the_carrier_opens_the_door_it_faces_walks_through_and_a_reset_closes_it(tmp_path):
    sim, be = _carrier_sim(tmp_path)
    sim.reset(Pose2D(0.0, 0.0, 0.0), seed=1)
    assert sim.session_meta["doors"] == {"policy": D.ORACLE_DOOR, "rule": D.ORACLE_DOOR_RULE, "doors": 1,
                                         "step_up_m": 0.35, "step_up_source": "carrier"}
    far = sim.open_door()
    assert not far.opened and far.reason == D.NO_DOOR and far.sim_time_s == 0.0
    assert sim.walk(5.0).ending == "blocked"
    t = sim.sim_time()
    assert sim.open_door().opened and sim.sim_time() == t                   # no simulated time
    assert "leaf" not in [s.name for s in be.world.solids] and len(be._view.world.boxes) == 2
    assert sim.walk(3.0).ending == "done"
    truth = sim._eval_truth()["doors"]
    assert truth["doors_opened"] == 1 and truth["opened"][0]["door"] == "door1"
    assert truth["opened"][0]["policy"] == D.ORACLE_DOOR and set(truth["opened"][0]["pose"]) == {"x", "y", "z",
                                                                                                   "yaw_deg"}
    assert [r for r in sim.run_log() if r["op"] == "open_door"][-1]["report"] == {"opened": True, "reason": None,
                                                                                   "sim_time_s": 0.0}
    sim.reset(Pose2D(0.0, 0.0, 0.0), seed=1)
    assert [s.name for s in be.world.solids] == ["wall_a", "wall_b", "leaf"] and len(be._view.world.boxes) == 3
    assert sim._eval_truth()["doors"]["doors_opened"] == 0


def test_the_door_rule_reads_the_floor_under_the_body_not_its_base(tmp_path):
    """The carrier's base stands 0.325 m over its floor: a low leaf (its top 0.6 m, over the floor + 0.5 m) is in the
    body's way, which only the floor's height shows (the base's would put the probe at 0.825 m)."""
    from mapnav_eval.sim.carrier.boxworld import BoxWorld, Solid
    from mapnav_eval.sim.carrier.config import DEFAULT_CONFIG, load_config
    from mapnav_eval.sim.carrier.cpu_backend import CpuCarrierBackend
    world = BoxWorld([Solid("low", (3.1, 0.0, 0.3), (0.03, 0.5, 0.3))], doors={"low": ["low"]})
    be = CpuCarrierBackend(world, load_config(DEFAULT_CONFIG)["params"])
    sim = BackendSim(be, small_config(noise=False, safety_enabled=False), runs_root=tmp_path)
    sim.reset(Pose2D(2.6, 0.0, 0.0), seed=1)
    assert be.true_state().base_height_m == pytest.approx(0.325)
    assert sim.open_door().opened


def test_a_door_opened_leaves_the_loaded_identity_as_loaded(tmp_path):
    sim, be = _carrier_sim(tmp_path)
    sim.reset(Pose2D(2.6, 0.0, 0.0), seed=1)
    before = sim.loaded_identity()["stage_sha256"]
    assert sim.open_door().opened
    assert sim.loaded_identity()["stage_sha256"] == before


def test_the_method_view_holds_open_door_only_when_asked_and_the_server_serves_it(tmp_path):
    from mapnav_eval.sim.api import DOOR_CALLS, EXTENDED_API, method_view
    from mapnav_eval.sim.server import handle
    sim, _ = _carrier_sim(tmp_path)
    sim.reset(Pose2D(2.6, 0.0, 0.0), seed=1)
    assert not hasattr(method_view(sim, EXTENDED_API), "open_door")
    assert handle(sim, "open_door", {}, {}, "e", "") == {"opened": True, "reason": None, "sim_time_s": 0.0}
    assert method_view(sim, EXTENDED_API + DOOR_CALLS).open_door().reason == D.NO_DOOR


def test_a_box_world_without_doors_keeps_its_hash_and_a_door_must_name_its_solids():
    from mapnav_eval.sim.carrier.boxworld import BoxWorld, Solid
    plain = BoxWorld([Solid("leaf", (3.1, 0.0, 1.0), (0.03, 0.5, 1.0))])
    assert "doors" not in plain.spec()
    assert BoxWorld.from_spec(plain.spec()).sha256() == plain.sha256()
    with pytest.raises(ValueError, match="must be named solids"):
        BoxWorld([Solid("leaf", (3.1, 0.0, 1.0), (0.03, 0.5, 1.0))], doors={"d": ["nothing"]})


# ----- the Isaac path: the session layer, on a pxr fixture stage ------------------------------------------------------
def test_isaac_opens_a_door_in_the_session_layer_only_and_physics_no_longer_meets_it(tmp_path):
    from pxr import Usd
    path = _door_stage(tmp_path)
    root_bytes = path.read_bytes()
    st = Usd.Stage.Open(str(path))
    opener = D.UsdSessionDoors(st)
    assert [d.id for d in opener.doors()] == ["/World/Doors/leaf"]
    assert opener.doors()[0].footprint and opener.doors()[0].top_m == pytest.approx(2.2)
    opener.set_open("/World/Doors/leaf", True)
    assert not st.GetPrimAtPath("/World/Doors/leaf").IsActive()
    assert st.GetSessionLayer().GetPrimAtPath("/World/Doors/leaf").active is False
    assert not st.GetRootLayer().dirty and "active" not in st.GetRootLayer().ExportToString()
    st.GetRootLayer().Save()
    assert path.read_bytes() == root_bytes                                 # never saved into the stage
    assert D.stage_doors(st) == ()                                         # the composed stage holds no door collider
    opener.set_open("/World/Doors/leaf", False)
    assert st.GetPrimAtPath("/World/Doors/leaf").IsActive()


def test_the_opener_of_a_backend_is_its_box_world_its_stage_or_none(tmp_path):
    from mapnav_eval.sim.kinematic import KinematicBackend, KinematicWorld
    sim, be = _carrier_sim(tmp_path)
    assert isinstance(D.opener_for(be), D.BoxDoors)
    assert D.opener_for(KinematicBackend(KinematicWorld())) is None

    class FakeIsaac:
        def __init__(self, stage):
            self.stage = stage
    from pxr import Usd
    st = Usd.Stage.Open(str(_door_stage(tmp_path)))
    assert isinstance(D.opener_for(FakeIsaac(st)), D.UsdSessionDoors)


def test_a_door_policy_naming_a_door_that_is_not_closed_is_refused():
    class Rogue:
        name = "rogue"

        def open(self, state):
            return D.DoorOutcome(door="elsewhere")
    slot = D.DoorSlot(Rogue(), None)
    with pytest.raises(ValueError, match="not a closed door"):
        slot.open(_state(3.8))
    with pytest.raises(ValueError):
        D.DoorOutcome(door="d", reason=D.NO_DOOR)


def test_the_truth_dump_carries_the_doors_only_where_there_are_doors(tmp_path):
    from mapnav_eval.score import EvalChannel
    from mapnav_eval.sim.kinematic import KinematicBackend, KinematicWorld
    sim, _ = _carrier_sim(tmp_path / "runs")
    sim.reset(Pose2D(2.6, 0.0, 0.0), seed=1)
    sim.open_door()
    EvalChannel(sim).dump_truth(tmp_path / "t")
    import json
    doc = json.loads((tmp_path / "t" / "episode_truth.json").read_text())
    assert doc["doors"]["doors_opened"] == 1 and doc["doors"]["policy"] == D.ORACLE_DOOR
    plain = BackendSim(KinematicBackend(KinematicWorld()), small_config(noise=False), runs_root=tmp_path / "r2")
    plain.reset(Pose2D(0.0, 0.0, 0.0), seed=1)
    EvalChannel(plain).dump_truth(tmp_path / "t2")
    assert "doors" not in json.loads((tmp_path / "t2" / "episode_truth.json").read_text())


def test_runs_under_two_door_policies_never_share_a_row():
    from mapnav_eval.score.row_identity import RowIdentityRefused, check_row
    base = {"config_sha256": "c", "robot_executed": "capsule"}
    check_row([{**base, "door_policy": "oracle_door"}, {**base, "door_policy": "oracle_door"}])
    with pytest.raises(RowIdentityRefused, match="door_policy"):
        check_row([{**base, "door_policy": "oracle_door"}, {**base, "door_policy": "learned_v0"}])


def test_the_extractor_identity_covers_the_operable_rule(tmp_path, monkeypatch):
    """A change to the operable rule changes what a product holds, so it changes the extractor's identity (the
    products and the ladders keyed on it go stale)."""
    from pathlib import Path
    from mapnav_eval.stage_truth import operable as O
    before = X.extractor_sha256()
    copy = tmp_path / "operable.py"
    copy.write_text(Path(O.__file__).read_text() + "\n# a changed rule\n")
    monkeypatch.setattr(O, "__file__", str(copy))
    assert X.extractor_sha256() != before


def test_an_isaac_stage_is_scanned_for_doors_at_the_first_open_door_never_at_start_up(tmp_path):
    """Every run builds a door slot; on Isaac the stage is walked for doors only when a door is first asked for (a
    MapLadder run never calls open_door, so it never walks its stage), and the truth records the count only then."""
    from pxr import Usd
    st = Usd.Stage.Open(str(_door_stage(tmp_path)))
    opener = D.UsdSessionDoors(st)
    slot = D.DoorSlot(D.get(D.ORACLE_DOOR), opener)
    assert opener.scans == 0 and slot.record() == {"policy": D.ORACLE_DOOR, "rule": D.ORACLE_DOOR_RULE, "doors": None,
                                                   "step_up_m": D.DEFAULT_STEP_UP_M, "step_up_source": "default"}
    assert slot.truth()["doors"] is None and slot.count() is None
    out = slot.open(_state(3.8, doors=slot.closed()))
    assert out.door == "/World/Doors/leaf" and opener.scans == 1 and slot.count() == 1
    slot.closed()
    assert opener.scans == 1


def test_an_oracle_pose_names_the_doors_opened_only_in_a_world_with_doors(tmp_path):
    from mapnav_eval.sim.kinematic import KinematicBackend, KinematicWorld
    sim, _ = _carrier_sim(tmp_path / "a")
    sim.reset(Pose2D(2.6, 0.0, 0.0), seed=1)
    assert sim._oracle_true_pose()["doors_opened"] == []
    assert sim.open_door().opened and sim._oracle_true_pose()["doors_opened"] == ["door1"]
    plain = BackendSim(KinematicBackend(KinematicWorld()), small_config(noise=False), runs_root=tmp_path / "b")
    plain.reset(Pose2D(0.0, 0.0, 0.0), seed=1)
    assert "doors_opened" not in plain._oracle_true_pose()


# ----- line of sight (round 2, F1-F5): the placeholder opens only a door the robot could reach ------------------------
# the real producer: ``DoorSlot.open`` through ``BackendSim.open_door`` on a CPU box world, and on a pxr fixture stage
ROBOT = Pose2D(2.6, 0.0, 0.0)                  # facing +x; the carrier's radius 0.15, its reach 0.75 m


def _leaf_solid(name, x0, x1, y0, y1, z0=0.0, z1=2.0):
    from mapnav_eval.sim.carrier.boxworld import Solid
    return Solid(name, ((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2), ((x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2))


def _box_sim(tmp_path, solids, doors, carrier=None, rung=None):
    from mapnav_eval.sim.carrier.boxworld import BoxWorld
    from mapnav_eval.sim.carrier.config import DEFAULT_CONFIG, load_config
    from mapnav_eval.sim.carrier.cpu_backend import CpuCarrierBackend
    be = CpuCarrierBackend(BoxWorld(list(solids), doors=doors), load_config(carrier or DEFAULT_CONFIG)["params"])
    if rung is not None:
        from mapnav_eval.sim import world as W
        be = W.WorldDriver(be, W.from_document(rung))
    sim = BackendSim(be, small_config(noise=False, safety_enabled=False), runs_root=tmp_path)
    sim.reset(ROBOT, seed=1)
    return sim


def _refusal(sim):
    return sim._eval_truth()["doors"]["refused"][-1]


def test_sight_control_a_door_straight_ahead_with_nothing_between_opens(tmp_path):
    """Control first: the instrument that refuses below opens a door in clear view (and records the rule)."""
    sim = _box_sim(tmp_path, [_leaf_solid("leaf", 3.07, 3.13, -0.5, 0.5)], {"d": ["leaf"]})
    rep = sim.open_door()
    assert rep.as_dict() == {"opened": True, "reason": None, "sim_time_s": 0.0}
    truth = sim._eval_truth()["doors"]
    assert truth["opened"][0]["door"] == "d" and truth["opened"][0]["rule"] == D.ORACLE_DOOR_RULE
    assert truth["rule"] == D.ORACLE_DOOR_RULE and truth["refused"] == []
    assert "sight" not in truth                       # the box world builds no line of sight: nothing to record
    # each bundle's middle line reaches into the leaf itself: the judged door's own solid is what ``clear`` must
    # leave out (its outer lines may pass beside a leaf's end)
    door = sim.doors.doors[0]
    middle = D.sight_bundles(D.DoorState(2.6, 0.0, 0.0, 0.0, 0.15, (door,)), door)[:, D.SIGHT_LINES // 2]
    assert len(middle) > 10 and D.segments_meet_solid(middle, _leaf_solid("l", 3.07, 3.13, -0.5, 0.5)).all()


def test_a_door_behind_a_thin_wall_does_not_open_and_the_truth_says_occluded(tmp_path):
    from mapnav_eval.sim.server import handle
    leaf = _leaf_solid("leaf", 3.07, 3.13, -0.5, 0.5)
    wall = _leaf_solid("thin_wall", 2.9, 2.92, -1.0, 1.0)                   # 2 cm, within reach, in the cone
    sim = _box_sim(tmp_path, [leaf, wall], {"d": ["leaf"]})
    assert handle(sim, "open_door", {}, {}, "e", "") == {"opened": False, "reason": D.NO_DOOR, "sim_time_s": 0.0}
    assert D.NO_DOOR_WORDS == "there is no closed door close in front of the robot"     # what the method's words say
    r = _refusal(sim)
    assert (r["why"], r["occluded"], r["event"], r["rule"]) == (D.OCCLUDED, ["d"], "door_refused", D.ORACLE_DOOR_RULE)
    assert sim._eval_truth()["doors"]["doors_opened"] == 0
    assert [r for r in sim.run_log() if r["op"] == "open_door"][-1]["report"] == {"opened": False,
                                                                                   "reason": D.NO_DOOR,
                                                                                   "sim_time_s": 0.0}


def test_of_two_doors_in_the_cone_the_one_in_clear_view_opens_not_the_nearer_occluded_one(tmp_path):
    near = _leaf_solid("near", 2.95, 3.0, -0.55, -0.25)                     # 0.43 m off, 35 degrees right
    far = _leaf_solid("far", 3.15, 3.2, 0.1, 0.5)                           # 0.56 m off, in clear view
    wall = _leaf_solid("shield", 2.85, 2.87, -0.7, -0.12)                   # between the body and the near door
    sim = _box_sim(tmp_path, [near, far, wall], {"near": ["near"], "far": ["far"]})
    assert sim.open_door().opened and sim._eval_truth()["doors"]["opened"][0]["door"] == "far"
    # control: without the shield the nearer one opens, as under rule 1
    sim = _box_sim(tmp_path / "b", [near, far], {"near": ["near"], "far": ["far"]})
    assert sim.open_door().opened and sim._eval_truth()["doors"]["opened"][0]["door"] == "near"


def test_a_door_behind_a_closed_door_opens_after_it_and_a_reset_restores_the_occluders(tmp_path):
    front = _leaf_solid("front", 2.95, 3.0, -0.5, 0.5)
    back = _leaf_solid("back", 3.1, 3.15, -0.5, 0.5)
    sim = _box_sim(tmp_path, [front, back], {"front": ["front"], "z_back": ["back"]})
    for _ in range(2):                       # the second round after a reset: the doors closed, the occluders back
        assert sim.open_door().opened and sim.open_door().opened
        assert [e["door"] for e in sim._eval_truth()["doors"]["opened"]] == ["front", "z_back"]
        assert not sim.open_door().opened and _refusal(sim)["why"] == D.NO_CLOSED_DOOR
        sim.reset(ROBOT, seed=1)
        assert sim._eval_truth()["doors"] == {**sim._eval_truth()["doors"], "opened": [], "refused": [],
                                              "doors_opened": 0}
    # the back door alone is judged occluded while the front one stands: a slot asked of it only
    slot = sim.doors
    st = sim.backend.true_state()
    out = slot.open(D.DoorState(st.x, st.y, 0.0, st.yaw, 0.15, tuple(d for d in slot.closed() if d.id == "z_back")))
    assert out.detail == {"why": D.OCCLUDED, "occluded": ["z_back"]}


def test_a_world_rung_s_object_between_the_robot_and_the_door_blocks_it(tmp_path):
    from mapnav_eval.sim import world as W
    crate = {"name": "crate", "initial": "present", "xmin": 2.88, "xmax": 2.98, "ymin": -0.8, "ymax": 0.8,
             "zmin": 0.0, "zmax": 1.2}
    rung = {"schema": W.SCHEMA, "rung": "W1", "summary": "a crate before the door",
            "layers": [{"id": "site", "kind": "boxes", "objects": [crate]}], "events": []}
    leaf = _leaf_solid("leaf", 3.07, 3.13, -0.5, 0.5)
    sim = _box_sim(tmp_path, [leaf], {"d": ["leaf"]}, rung=rung)
    assert not sim.open_door().opened and _refusal(sim)["why"] == D.OCCLUDED
    absent = {**rung, "layers": [{"id": "site", "kind": "boxes", "objects": [{**crate, "initial": "absent"}]}]}
    assert _box_sim(tmp_path / "b", [leaf], {"d": ["leaf"]}, rung=absent).open_door().opened     # control


def test_a_door_seen_only_through_a_hole_narrower_than_the_minimum_does_not_open(tmp_path):
    leaf = _leaf_solid("leaf", 3.07, 3.13, -0.5, 0.5)

    def wall_with_gap(half_gap):
        return [_leaf_solid("wall_l", 2.9, 2.92, -1.5, -half_gap), _leaf_solid("wall_r", 2.9, 2.92, half_gap, 1.5)]
    hole = _box_sim(tmp_path, [leaf, *wall_with_gap(0.05)], {"d": ["leaf"]})        # a 10 cm hole: a hand's
    # one segment through the hole meets nothing: the bundle's width is what refuses
    assert hole.doors.line_of_sight()[0]("d", np.array([[[2.6, 0.0, 0.35], [3.05, 0.0, 0.35]]])) == [True]
    assert not hole.open_door().opened and _refusal(hole)["why"] == D.OCCLUDED
    narrow = _box_sim(tmp_path / "n", [leaf, *wall_with_gap(D.MIN_CLEAR_WIDTH_M / 2 - 0.03)], {"d": ["leaf"]})
    assert not narrow.open_door().opened and _refusal(narrow)["why"] == D.OCCLUDED    # under the minimum width
    doorway = _box_sim(tmp_path / "w", [leaf, *wall_with_gap(0.45)], {"d": ["leaf"]})  # a doorway's 0.9 m
    assert doorway.open_door().opened
    assert MIN_WIDTH_PINNED == (D.MIN_CLEAR_WIDTH_M, D.SIGHT_LINES, D.SIGHT_HEIGHTS_M)


MIN_WIDTH_PINNED = (0.3, 7, (0.2, 0.35, 0.5))


def test_a_door_whose_foot_is_above_the_body_s_step_up_opens_only_for_a_body_that_steps_that_high(tmp_path):
    """Two bodies' carrier configs (sim/carrier/bodies): the Go2's capsule steps 0.165 m, Spot's 0.305 m; a leaf whose
    foot is 0.25 m over the floor opens for Spot only, and run.json records each body's step-up."""
    from mapnav_eval.paths import resource
    leaf = _leaf_solid("leaf", 3.07, 3.13, -0.5, 0.5, 0.25, 2.25)
    out = {}
    for body in ("capsule_go2", "capsule_spot"):
        cfg = resource("mapnav_eval.sim.carrier", f"bodies/{body}/carrier.json")
        sim = _box_sim(tmp_path / body, [leaf], {"d": ["leaf"]}, carrier=cfg)
        meta = sim.session_meta["doors"]
        out[body] = (sim.open_door().opened, meta["step_up_m"], meta["step_up_source"])
        if not out[body][0]:
            assert _refusal(sim)["why"] == D.NOT_ON_LEVEL
    assert out == {"capsule_go2": (False, 0.165, "carrier"), "capsule_spot": (True, 0.305, "carrier")}


def test_a_policy_body_takes_the_default_step_and_the_record_says_so():
    from mapnav_eval.sim.kinematic import KinematicBackend, KinematicWorld
    assert D.body_step_up(KinematicBackend(KinematicWorld())) == (D.DEFAULT_STEP_UP_M, "default")
    assert D.DEFAULT_STEP_UP_M == 0.35

    class IsaacCarrierLike:                         # the Isaac carrier names its parameters carrier_params
        carrier_params = SimpleNamespace(radius_m=0.25, max_step_up_m=0.305)
    assert D.body_step_up(IsaacCarrierLike()) == (0.305, "carrier") and D.body_radius(IsaacCarrierLike()) == 0.25


def test_a_backend_without_geometry_opens_no_door_and_the_truth_says_why():
    class NoSight:                                   # an opener that offers no line of sight
        def doors(self):
            return (DOOR,)

        def set_open(self, door, opened):
            raise AssertionError("never opened unchecked")
    slot = D.DoorSlot(D.get(D.ORACLE_DOOR), NoSight())
    out = slot.open(_state(3.8, doors=slot.closed(), clear=_nothing_solid))         # a state's own clear is not used
    assert out.reason == D.NO_DOOR and out.detail == {"why": D.NO_GEOMETRY}
    assert slot.truth()["refused"][0]["why"] == D.NO_GEOMETRY and "offers no line of sight" in \
        slot.truth()["refused"][0]["geometry"]
    assert D.OracleDoor().open(_state(3.8, clear=None)).detail == {"why": D.NO_GEOMETRY}
    # control: the same state with a line of sight opens
    assert D.OracleDoor().open(_state(3.8)).door == "d"


def test_each_refusal_names_its_own_why():
    assert D.OracleDoor().open(_state(3.8, doors=())).detail == {"why": D.NO_CLOSED_DOOR}
    assert D.OracleDoor().open(_state(3.8, z=2.0)).detail == {"why": D.NOT_ON_LEVEL}
    assert D.OracleDoor().open(_state(2.0)).detail == {"why": D.OUT_OF_REACH}
    assert D.OracleDoor().open(_state(3.8, yaw_deg=180.0)).detail == {"why": D.NOT_IN_FRONT}
    assert D.OracleDoor().open(_state(3.8, clear=lambda d, s: [False] * len(s))).detail == {
        "why": D.OCCLUDED, "occluded": ["d"]}


# ----- the Isaac path's line of sight, on a pxr fixture stage --------------------------------------------------------
def _sight_stage(tmp_path):
    """The door stage (a wall with a doorway at x 4, its leaf) plus a second door at x 1.1 behind a wall plate."""
    st = _stage(tmp_path / "s.usda")
    _box(st, "/World/floor", (0.0, 8.0, 0.0, 6.0, -0.2, 0.0))
    _box(st, "/World/wall_a", WALLS[0], "IfcWall")
    _box(st, "/World/wall_b", WALLS[1], "IfcWall")
    _box(st, "/World/Doors/leaf", LEAF, "IfcDoor", "doors")
    _box(st, "/World/Doors/hidden", (1.1, 1.2, 2.5, 3.5, 0.0, 2.2), "IfcDoor", "doors")
    _box(st, "/World/plate", (0.95, 0.97, 2.0, 4.0, 0.0, 2.5), "IfcWall")
    st.GetRootLayer().Save()
    return tmp_path / "s.usda"


def test_isaac_sight_meets_the_stage_s_colliders_one_door_occluded_by_a_wall_prim_one_not(tmp_path):
    from pxr import Usd
    stage = Usd.Stage.Open(str(_sight_stage(tmp_path)))
    opener = D.UsdSessionDoors(stage)
    slot = D.DoorSlot(D.get(D.ORACLE_DOOR), opener)
    assert slot.open(_state(3.8, doors=slot.closed())).door == "/World/Doors/leaf"          # control: in clear view
    assert opener.sight.builds == 1 and opener.sight.sight is not None
    rec = slot.truth()["sight"]                       # the build's cost and its triangles, in the truth
    assert rec["builds"] == 1 and rec["problem"] is None and rec["triangles"] == len(opener.sight.sight.triangles) > 0
    assert isinstance(rec["build_s"], float) and rec["build_s"] >= 0
    out = slot.open(_state(0.6, doors=slot.closed()))
    assert out.detail == {"why": D.OCCLUDED, "occluded": ["/World/Doors/hidden"]}
    assert not stage.GetPrimAtPath("/World/Doors/leaf").IsActive()
    assert stage.GetPrimAtPath("/World/Doors/hidden").IsActive()
    # the plate taken out of the stage file: the hidden door is in view
    stage2 = Usd.Stage.Open(str(_sight_stage(tmp_path / "b")))
    stage2.RemovePrim("/World/plate")
    stage2.GetRootLayer().Save()
    slot2 = D.DoorSlot(D.get(D.ORACLE_DOOR), D.UsdSessionDoors(stage2))
    assert slot2.open(_state(0.6, doors=slot2.closed())).door == "/World/Doors/hidden"
    assert opener.sight.builds == 1                                                         # once per run


def test_isaac_sight_follows_openings_a_door_behind_a_door(tmp_path):
    from pxr import Usd
    st = _stage(tmp_path / "s.usda")
    _box(st, "/World/floor", (0.0, 8.0, 0.0, 6.0, -0.2, 0.0))
    _box(st, "/World/Doors/front", (4.0, 4.05, 2.5, 3.5, 0.0, 2.2), "IfcDoor", "doors")
    _box(st, "/World/Doors/z_back", (4.15, 4.2, 2.5, 3.5, 0.0, 2.2), "IfcDoor", "doors")
    st.GetRootLayer().Save()
    stage = Usd.Stage.Open(str(tmp_path / "s.usda"))
    opener = D.UsdSessionDoors(stage)
    slot = D.DoorSlot(D.get(D.ORACLE_DOOR), opener)
    back_only = lambda: tuple(d for d in slot.closed() if d.id == "/World/Doors/z_back")   # noqa: E731
    assert slot.open(_state(3.7, doors=back_only())).detail["why"] == D.OCCLUDED          # the front leaf between
    assert slot.open(_state(3.7, doors=slot.closed())).door == "/World/Doors/front"
    assert slot.open(_state(3.7, doors=slot.closed())).door == "/World/Doors/z_back"
    slot.reset()
    assert opener.open_now == [] and slot.open(_state(3.7, doors=back_only())).detail["why"] == D.OCCLUDED


def test_an_isaac_stage_with_no_file_has_no_geometry_and_opens_nothing():
    from pxr import Usd
    mem = Usd.Stage.CreateInMemory()
    slot = D.DoorSlot(D.get(D.ORACLE_DOOR), D.UsdSessionDoors(mem, doors=(DOOR,)))
    assert slot.open(_state(3.8, doors=slot.closed())).detail == {"why": D.NO_GEOMETRY}
    assert "no file" in slot.truth()["refused"][0]["geometry"]
    assert slot.truth()["sight"]["problem"] == slot.truth()["refused"][0]["geometry"]
    assert slot.truth()["sight"]["triangles"] is None


# ----- the stage in memory against its file (the first GPU run, 2026-11-11) -------------------------------------------
# On Isaac Sim 5.1 the root layer is dirty by the first open_door: Kit's render prims under /Render and the stage's time
# metadata, written by Kit and Isaac (data/isaac51_root_layer_edits/kit_root_edits.usda, exported from that run: 84
# differences from the file). The extraction opens the root layer's file by path and USD composes it from the layers
# this process holds, edits included, so every difference that is not on the closed list must refuse.
KIT_EDITS = Path(__file__).parent / "data" / "isaac51_root_layer_edits"
KIT_EDIT_COUNT = 84                          # the differences measured on Isaac at the sight's build (smoke-fix/diag3)
TIME_FIELDS = 3                              # of them, the time metadata (doors.ROOT_TIME_METADATA)
PLATE = (4.0, 4.06, 2.4, 3.6, 0.0, 2.5)      # a wall plate in the doorway, between a robot at x 3.8 and the leaf
TARGET = "/Render/OmniverseGlobalRenderSettings"


@pytest.fixture(scope="module")
def kit_flags():
    """Kit's two editor flags registered as prim metadata (as Kit's omni.usd.core plugInfo.json does), so usd-core
    reads the exported edits. The registration is process-wide and stays for the rest of the pytest process (pxr has
    no way to undo it); the two flags mean nothing to any other test."""
    from pxr import Plug
    Plug.Registry().RegisterPlugins(str(KIT_EDITS / "plugInfo.json"))


def _kit_edits(stage):
    """Kit's and Isaac's root-layer writes as measured on Isaac, onto ``stage``'s root layer in memory."""
    from pxr import Sdf
    kit = Sdf.Layer.OpenAsAnonymous(str(KIT_EDITS / "kit_root_edits.usda"))
    root = stage.GetRootLayer()
    for key in D.ROOT_TIME_METADATA:
        root.pseudoRoot.SetInfo(key, kit.pseudoRoot.GetInfo(key))
    Sdf.CopySpec(kit, D.KIT_RENDER_ROOT, root, D.KIT_RENDER_ROOT)
    return stage


def _open_leaf(stage):
    slot = D.DoorSlot(D.get(D.ORACLE_DOOR), D.UsdSessionDoors(stage))
    return slot, slot.open(_state(3.8, doors=slot.closed()))


def _refused(stage, reason):
    """The real producer refuses: the slot's open_door gives no_geometry with ``reason`` in the truth, and the sight
    built no triangle; returns the problem."""
    slot, out = _open_leaf(stage)
    assert out.detail == {"why": D.NO_GEOMETRY} and out.reason == D.NO_DOOR
    problem = slot.truth()["refused"][0]["geometry"]
    assert reason in problem and problem == slot.truth()["sight"]["problem"]
    assert slot.truth()["sight"]["triangles"] is None
    return problem


def _triangles(path):
    return len(X.extract(path, REGION, BAND, identity=False).triangles)


def test_a_clean_stage_and_one_with_kit_s_measured_edits_build_the_same_sight_and_open_the_door(tmp_path, kit_flags):
    from pxr import Usd
    clean = Usd.Stage.Open(str(_door_stage(tmp_path / "c")))
    assert not clean.GetRootLayer().dirty and D.stage_edits(clean) == (None, {"layers": 0, "harmless": 0, "refused": 0})
    slot0, out0 = _open_leaf(clean)                                                       # control: clean
    assert out0.door == "/World/Doors/leaf"
    kit = _kit_edits(Usd.Stage.Open(str(_door_stage(tmp_path / "k"))))
    root = kit.GetRootLayer()
    changes = D.layer_changes(root)
    assert root.dirty and len(changes) == KIT_EDIT_COUNT                    # the Isaac case, reproduced exactly
    assert {c["field"] for c in changes if c["path"] == "/"} == set(D.ROOT_TIME_METADATA)
    assert all(c["path"] == "/" or (c["path"].startswith("/Render") and c["field"] is None and c["change"] == "added")
               for c in changes)
    assert D.stage_edits(kit) == (None, {"layers": 1, "harmless": KIT_EDIT_COUNT, "refused": 0})
    slot1, out1 = _open_leaf(kit)
    assert out1.door == "/World/Doors/leaf"
    assert slot1.truth()["sight"]["layer_edits"] == {"layers": 1, "harmless": KIT_EDIT_COUNT, "refused": 0}
    a, b = slot0.opener.sight.sight.triangles, slot1.opener.sight.sight.triangles
    assert a.shape == b.shape and np.array_equal(a, b)                  # Kit's render prims add no triangle


def test_an_edit_in_memory_reaches_the_extraction_so_the_check_is_needed(tmp_path):
    """The instrument is live: a wall plate authored in the root layer in memory (never saved) is in the extraction
    of the root layer's file, so a sight built without the comparison would see a stage the run did not load."""
    from pxr import Usd
    path = _door_stage(tmp_path)
    before = _triangles(path)
    stage = Usd.Stage.Open(str(path))
    _box(stage, "/World/plate", PLATE, "IfcWall")
    assert _triangles(path) == before + 12


# -- each edit: (what the file holds first, saved; whether Kit's edits come next; the edit in memory; the reason)
def _nothing(st, tmp):
    pass


def _plate(st, tmp):
    _box(st, "/World/plate", PLATE, "IfcWall")


def _remove_wall(st, tmp):
    st.RemovePrim("/World/wall_a")


def _move_wall(st, tmp):
    from pxr import UsdGeom
    attr = UsdGeom.Mesh(st.GetPrimAtPath("/World/wall_a")).GetPointsAttr()
    attr.Set([(x + 0.5, y, z) for x, y, z in attr.Get()])


def _clear_collider(st, tmp):
    st.GetRootLayer().GetPrimAtPath("/World/wall_a").ClearInfo("apiSchemas")       # a field gone from memory


def _rung_sublayer(st, tmp):
    """A world rung's usd layer, added by the world's own producer (``world.PxrStage.insert_sublayer``)."""
    from mapnav_eval.sim import world as W
    from pxr import Usd
    rung = Usd.Stage.CreateNew(str(tmp / "rung.usda"))
    _box(rung, "/World/crate", PLATE, "IfcFurnishingElement", "furniture")
    rung.GetRootLayer().Save()
    W.PxrStage(st).insert_sublayer(str(tmp / "rung.usda"))


def _other_file(tmp):
    from pxr import Usd
    other = Usd.Stage.CreateNew(str(tmp / "other.usda"))
    _box(other, "/Thing", PLATE, "IfcWall")
    other.GetRootLayer().Save()
    return str(tmp / "other.usda")


def _reference(st, tmp):
    st.GetPrimAtPath("/World/floor").GetReferences().AddReference(_other_file(tmp), "/Thing")


def _metres(st, tmp):
    from pxr import UsdGeom
    UsdGeom.SetStageMetersPerUnit(st, 0.01)


def _layer_data(st, tmp):
    st.GetRootLayer().customLayerData = {"cameraSettings": {"boundCamera": "/OmniverseKit_Persp"}}


def _mesh_under_render(st, tmp):
    _box(st, "/Render/OmniverseKit/plate", PLATE, "IfcWall")


def _reference_on_render_product(st, tmp):
    st.GetPrimAtPath(TARGET).GetReferences().AddReference(_other_file(tmp), "/Thing")


def _property_on_scope(st, tmp):
    from pxr import Sdf
    st.GetPrimAtPath("/Render/Vars").CreateAttribute("points", Sdf.ValueTypeNames.Point3fArray).Set([(0, 0, 0)])


def _kind_on_scope(st, tmp):
    st.GetRootLayer().GetPrimAtPath("/Render/Vars").kind = "component"


def _type_of_render_prim(st, tmp):
    st.GetRootLayer().GetPrimAtPath("/Render/Vars/LdrColor").typeName = "Cube"


def _variant_under_render(st, tmp):
    """A variant spec under /Render with no variantSetNames field: only its path shows it."""
    from pxr import Sdf
    vset = Sdf.VariantSetSpec(st.GetRootLayer().GetPrimAtPath("/Render/Vars"), "look")
    Sdf.VariantSpec(vset, "a")


def _collider_api_on_render_settings(st, tmp):
    from pxr import Sdf
    st.GetRootLayer().GetPrimAtPath(TARGET).SetInfo(
        "apiSchemas", Sdf.TokenListOp.Create(prependedItems=["PhysicsCollisionAPI"]))


def _plate_referencing(asset):
    """The file's plate (no collider of its own) references the render settings Kit will add; ``asset``: how the
    reference names the root file (the reviewer's E1 spellings)."""
    def prep(st, tmp):
        _box(st, "/World/plate", PLATE, "IfcWall")
        st.GetRootLayer().GetPrimAtPath("/World/plate").ClearInfo("apiSchemas")
        refs = st.GetPrimAtPath("/World/plate").GetReferences()
        if asset == "internal":
            refs.AddInternalReference(TARGET)
        else:
            refs.AddReference("./s.usda" if asset == "relative" else str(tmp / "s.usda"), TARGET)
    return prep


def _plate_composing(arc):
    """The file's plate (no collider of its own) inherits from, or specializes, Kit's render settings directly."""
    def prep(st, tmp):
        _box(st, "/World/plate", PLATE, "IfcWall")
        st.GetRootLayer().GetPrimAtPath("/World/plate").ClearInfo("apiSchemas")
        prim = st.GetPrimAtPath("/World/plate")
        (prim.GetInherits().AddInherit if arc == "inherit" else prim.GetSpecializes().AddSpecialize)(TARGET)
    return prep


def _variant_reference(on_variant):
    """The reviewer's E14: an internal reference into /Render authored on a variant spec, or on a prim inside one."""
    def prep(st, tmp):
        from pxr import Sdf
        p = st.DefinePrim("/World/V")
        vs = p.GetVariantSets().AddVariantSet("look")
        vs.AddVariant("a")
        vs.SetVariantSelection("a")
        with vs.GetVariantEditContext():
            _box(st, "/World/V/plate", PLATE, "IfcWall")
        lyr = st.GetRootLayer()
        plate = lyr.GetPrimAtPath("/World/V{look=a}plate")
        plate.ClearInfo("apiSchemas")
        ref = Sdf.Reference(primPath=Sdf.Path(TARGET))
        if not on_variant:
            plate.referenceList.prependedItems.append(ref)
            return
        lyr.GetPrimAtPath("/World/V{look=a}").referenceList.prependedItems.append(ref)
        lyr.GetPrimAtPath("/World/V").typeName = "Mesh"
        for name in ("points", "faceVertexCounts", "faceVertexIndices"):
            Sdf.CopySpec(lyr, f"/World/V{{look=a}}plate.{name}", lyr, f"/World/V.{name}")
        del lyr.GetPrimAtPath("/World/V{look=a}").nameChildren["plate"]
    return prep


def _class_referencing(st, tmp):
    """An abstract prim (a class nothing inherits yet) with an internal reference into /Render: every prim's
    composition is read, not only the ones a default traversal visits."""
    from pxr import Sdf
    st.DefinePrim("/World/C").SetSpecifier(Sdf.SpecifierClass)
    st.GetPrimAtPath("/World/C").GetReferences().AddInternalReference(TARGET)


def _hidden_plate(specifier):
    """The reviewer's E2 and E3: the file holds a collider plate under /Render below a scope that keeps it out of the
    extraction (``over``) or abstract (``class``)."""
    def prep(st, tmp):
        from pxr import Sdf
        _box(st, "/Render/Hidden/plate", PLATE, "IfcWall")
        lyr = st.GetRootLayer()
        lyr.GetPrimAtPath("/Render").specifier = Sdf.SpecifierOver if specifier == "over" else Sdf.SpecifierDef
        lyr.GetPrimAtPath("/Render/Hidden").specifier = getattr(Sdf, f"Specifier{specifier.capitalize()}")
    return prep


def _defined(st, tmp):
    from pxr import Sdf
    for path in ("/Render", "/Render/Hidden"):
        st.GetRootLayer().GetPrimAtPath(path).specifier = Sdf.SpecifierDef


def _visible_plate(st, tmp):
    _box(st, "/Render/Shown/plate", PLATE, "IfcWall")


def _kit_flagged_plate(st, tmp):
    """The file holds /Render with Kit's own flags (as a stage Kit saved would) and a collider plate under it."""
    _visible_plate(st, tmp)
    for key in ("no_delete", "hide_in_stage_window"):
        st.GetRootLayer().GetPrimAtPath("/Render").SetInfo(key, True)


def _kit_children(st, tmp):
    """Kit's measured edits added beside what the file holds under /Render (its children and the time metadata)."""
    from pxr import Sdf
    kit = Sdf.Layer.OpenAsAnonymous(str(KIT_EDITS / "kit_root_edits.usda"))
    root = st.GetRootLayer()
    for key in D.ROOT_TIME_METADATA:
        root.pseudoRoot.SetInfo(key, kit.pseudoRoot.GetInfo(key))
    for child in kit.GetPrimAtPath(D.KIT_RENDER_ROOT).nameChildren:
        Sdf.CopySpec(kit, child.path, root, child.path)


def _remove_shown(st, tmp):
    _kit_children(st, tmp)
    del st.GetRootLayer().GetPrimAtPath("/Render").nameChildren["Shown"]


def _undefined(st, tmp):
    from pxr import Sdf
    st.GetRootLayer().GetPrimAtPath("/Render/Shown").specifier = Sdf.SpecifierOver


SPOILS = "under /Render that are not Kit's render prims alone"
FILE_SPEC = "a spec the file holds under /Render: only added specs are Kit's"
EDITS = [
    ("plate", _nothing, False, _plate, "/World/plate: spec added"),
    ("remove_wall", _nothing, False, _remove_wall, "/World/wall_a: spec removed"),
    ("move_wall", _nothing, False, _move_wall, "/World/wall_a.points: default changed"),
    ("clear_collider", _nothing, False, _clear_collider, "/World/wall_a: apiSchemas removed"),
    ("rung_sublayer", _nothing, False, _rung_sublayer, "/: subLayers added"),
    ("reference", _nothing, False, _reference, "/World/floor: references added"),
    ("metres", _nothing, False, _metres, "/: metersPerUnit changed"),
    ("layer_data", _nothing, False, _layer_data, "/: customLayerData added"),     # Kit's, unmeasured: refused
    ("mesh_under_render", _nothing, True, _mesh_under_render, "/Render/OmniverseKit/plate: type Mesh"),
    ("reference_on_render_product", _nothing, True, _reference_on_render_product, f"{TARGET}: fields references"),
    ("property_on_scope", _nothing, True, _property_on_scope, "/Render/Vars: a typeless prim with a property"),
    ("kind_on_scope", _nothing, True, _kind_on_scope, "/Render/Vars: fields kind"),
    ("type_of_render_prim", _nothing, True, _type_of_render_prim, "/Render/Vars/LdrColor: type Cube"),
    ("variant_under_render", _nothing, True, _variant_under_render, "/Render/Vars{look=a}: a variant"),
    # the reviewer's exploits (recheck1, B1 and B2): each would add the plate's 12 triangles to the extraction
    ("E1_internal_reference", _plate_referencing("internal"), True, _collider_api_on_render_settings,
     f"/World/plate composes {TARGET} (Pcp.ArcTypeReference)"),
    ("E1_self_reference_relative", _plate_referencing("relative"), True, _collider_api_on_render_settings,
     f"/World/plate composes {TARGET} (Pcp.ArcTypeReference)"),
    ("E1_self_reference_absolute", _plate_referencing("absolute"), True, _collider_api_on_render_settings,
     f"/World/plate composes {TARGET} (Pcp.ArcTypeReference)"),
    ("direct_inherit", _plate_composing("inherit"), True, _collider_api_on_render_settings,
     f"/World/plate composes {TARGET} (Pcp.ArcTypeInherit)"),
    ("direct_specializes", _plate_composing("specialize"), True, _collider_api_on_render_settings,
     f"/World/plate composes {TARGET} (Pcp.ArcTypeSpecialize)"),
    ("E14_reference_on_a_variant", _variant_reference(True), True, _collider_api_on_render_settings,
     f"/World/V composes {TARGET} (Pcp.ArcTypeReference)"),
    ("E14_reference_inside_a_variant", _variant_reference(False), True, _collider_api_on_render_settings,
     f"/World/V/plate composes {TARGET} (Pcp.ArcTypeReference)"),
    ("class_composing_render", _class_referencing, True, _nothing,
     f"/World/C composes {TARGET} (Pcp.ArcTypeReference)"),
    ("E2_over_made_def", _hidden_plate("over"), False, _defined, f"/Render: specifier changed ({FILE_SPEC})"),
    ("E3_class_made_def", _hidden_plate("class"), False, _defined, f"/Render/Hidden: specifier changed ({FILE_SPEC})"),
    ("def_made_over", _visible_plate, False, _undefined, f"/Render/Shown: specifier changed ({FILE_SPEC})"),
    ("file_shape_under_render", _kit_flagged_plate, False, _kit_children, "/Render/Shown/plate: type Mesh"),
    ("file_render_spec_removed", _kit_flagged_plate, False, _remove_shown,
     f"/Render/Shown: spec removed ({FILE_SPEC})"),            # the file's collider under /Render taken out
]


@pytest.mark.parametrize("prep,with_kit,edit,reason", [e[1:] for e in EDITS], ids=[e[0] for e in EDITS])
def test_every_edit_in_memory_that_may_change_geometry_is_not_the_stage(tmp_path, kit_flags, prep, with_kit, edit,
                                                                        reason):
    from pxr import Usd
    path = _door_stage(tmp_path)
    stage = Usd.Stage.Open(str(path))
    prep(stage, tmp_path)
    stage.GetRootLayer().Save()
    stage = Usd.Stage.Open(str(path))
    assert D.stage_edits(stage)[0] is None                              # control: the file as saved passes
    if with_kit:
        _kit_edits(stage)
        if edit is not _nothing and prep is _nothing:
            assert D.stage_edits(stage)[0] is None                      # control: Kit's edits alone pass
    edit(stage, tmp_path)
    problem, rec = D.stage_edits(stage)
    assert problem is not None and reason in problem and rec["refused"] >= 1
    # accepted alongside: the time fields when Kit's edits are there and something spoils /Render; Kit's children
    # (all but the /Render spec the file holds) when only the removal is refused
    expected = KIT_EDIT_COUNT - 1 if edit is _remove_shown else TIME_FIELDS if with_kit or edit is _kit_children else 0
    assert rec["harmless"] == expected
    if with_kit and "/World" not in reason[:7]:
        assert SPOILS in problem or "composes" in problem
    assert _refused(stage, reason) == problem


def test_the_reviewer_s_composition_exploits_would_add_the_plate(tmp_path, kit_flags):
    """The exploits are live: with the edits applied, the extraction holds the plate's 12 triangles more than the
    file's own (so the refusals above stop a real geometry change, not a dead case)."""
    from pxr import Usd
    for name, prep in (("rel", _plate_referencing("relative")), ("var", _variant_reference(True))):
        path = _door_stage(tmp_path / name)
        stage = Usd.Stage.Open(str(path))
        prep(stage, tmp_path / name)
        stage.GetRootLayer().Save()
        before = _triangles(path)
        stage = _kit_edits(Usd.Stage.Open(str(path)))
        _collider_api_on_render_settings(stage, tmp_path)
        assert _triangles(path) == before + 12, name
    path = _door_stage(tmp_path / "e2")
    stage = Usd.Stage.Open(str(path))
    _hidden_plate("over")(stage, tmp_path)
    stage.GetRootLayer().Save()
    before = _triangles(path)
    _defined(Usd.Stage.Open(str(path)), tmp_path)
    assert _triangles(path) == before + 12


def _instanced(tmp_path, inherit):
    """A stage whose /World/I is an instance of another file's /Thing (a plate with no collider), the plate
    inheriting, or not, from Kit's render settings: its prims are read only through the instance's prototype."""
    from pxr import Usd
    path = _door_stage(tmp_path)
    other = Usd.Stage.CreateNew(str(tmp_path / "thing.usda"))
    other.DefinePrim("/Thing", "Xform")
    _box(other, "/Thing/plate", PLATE, "IfcWall")
    other.GetRootLayer().GetPrimAtPath("/Thing/plate").ClearInfo("apiSchemas")
    if inherit:
        other.GetPrimAtPath("/Thing/plate").GetInherits().AddInherit(TARGET)
    other.GetRootLayer().Save()
    stage = Usd.Stage.Open(str(path))
    inst = stage.DefinePrim("/World/I")
    inst.GetReferences().AddReference(str(tmp_path / "thing.usda"), "/Thing")
    inst.SetInstanceable(True)
    stage.GetRootLayer().Save()
    return _kit_edits(Usd.Stage.Open(str(path)))


def test_an_instance_s_prims_are_read_through_its_prototype(tmp_path, kit_flags):
    """Instancing does not stop Kit's edits (control: an instanced stage with Kit's edits opens the door), and an
    instance's prim that composes /Render, seen only in its prototype, refuses."""
    stage = _instanced(tmp_path / "plain", inherit=False)
    assert stage.GetPrototypes() and D.stage_edits(stage)[0] is None
    assert _open_leaf(stage)[1].door == "/World/Doors/leaf"
    stage = _instanced(tmp_path / "inherit", inherit=True)
    _refused(stage, f"/World/I/plate composes {TARGET} (Pcp.ArcTypeInherit)")


def _with_side_layer(tmp_path, holds="/World"):
    from pxr import Usd
    side = Usd.Stage.CreateNew(str(tmp_path / "side.usda"))
    side.DefinePrim(holds)
    side.GetRootLayer().Save()
    path = _door_stage(tmp_path)
    stage = Usd.Stage.Open(str(path))
    stage.GetRootLayer().subLayerPaths.append(str(tmp_path / "side.usda"))
    stage.GetRootLayer().Save()
    return path


def test_kit_s_render_edits_refuse_when_another_layer_has_an_opinion_on_render(tmp_path, kit_flags):
    """The closed list holds only while every opinion on /Render is the root layer's own: a sublayer of the stage
    (saved, so the root layer is clean of it) with a /Render prim makes Kit's edits not the stage."""
    from pxr import Usd
    stage = Usd.Stage.Open(str(_with_side_layer(tmp_path, holds="/Render/Vars")))
    assert not stage.GetRootLayer().dirty and D.stage_edits(stage)[0] is None                  # control
    _kit_edits(stage)
    problem, rec = D.stage_edits(stage)
    assert "another layer of the stage holds /Render" in problem and rec["harmless"] == TIME_FIELDS
    _refused(stage, "another layer of the stage holds /Render")


def test_an_edit_in_memory_of_another_layer_of_the_stage_is_not_the_stage(tmp_path):
    from pxr import Usd
    path = _with_side_layer(tmp_path)
    stage = Usd.Stage.Open(str(path))
    assert D.stage_edits(stage)[0] is None and _open_leaf(stage)[1].door == "/World/Doors/leaf"    # control
    stage = Usd.Stage.Open(str(path))
    layer = next(lyr for lyr in stage.GetLayerStack() if lyr.realPath.endswith("side.usda"))
    with Usd.EditContext(stage, layer):
        _box(stage, "/World/plate", PLATE, "IfcWall")
    problem, _rec = D.stage_edits(stage)
    assert problem.startswith(f"the stage's layer {layer.identifier} in memory is not its file")
    _refused(stage, "/World/plate: spec added")


def test_a_muted_sublayer_or_an_unloaded_payload_edited_in_memory_is_compared(tmp_path):
    """The reviewer's E4 and E5 (S1): the layers compared are those of the stage the extraction reads (every payload
    loaded, nothing muted), not the run's stage's, so an edited layer the run's stage mutes or leaves unloaded is
    compared too."""
    from pxr import Sdf, Usd
    stage = Usd.Stage.Open(str(_with_side_layer(tmp_path / "m")))
    side = Sdf.Layer.FindOrOpen(str(tmp_path / "m" / "side.usda"))
    stage.MuteLayer(side.identifier)
    assert _open_leaf(stage)[1].door == "/World/Doors/leaf"                                       # control
    stage = Usd.Stage.Open(str(tmp_path / "m" / "s.usda"))
    stage.MuteLayer(side.identifier)
    plate = Usd.Stage.CreateInMemory()
    _box(plate, "/plate", PLATE, "IfcWall")
    Sdf.CopySpec(plate.GetRootLayer(), "/plate", side, "/World/plate")
    assert side.dirty and side not in stage.GetUsedLayers()                 # the run's stage does not see it
    _refused(stage, f"layer {side.identifier} in memory is not its file")
    path = _door_stage(tmp_path / "p")
    pay = Usd.Stage.CreateNew(str(tmp_path / "p" / "pay.usda"))
    pay.DefinePrim("/P")
    pay.GetRootLayer().Save()
    stage = Usd.Stage.Open(str(path))
    stage.DefinePrim("/World/P").GetPayloads().AddPayload(str(tmp_path / "p" / "pay.usda"), "/P")
    stage.GetRootLayer().Save()
    stage = Usd.Stage.Open(str(path))
    stage.Unload("/World/P")
    layer = Sdf.Layer.FindOrOpen(str(tmp_path / "p" / "pay.usda"))
    Sdf.CopySpec(plate.GetRootLayer(), "/plate", layer, "/P/plate")
    assert layer.dirty and layer not in stage.GetUsedLayers()
    _refused(stage, f"layer {layer.identifier} in memory is not its file")


def test_a_sublayer_s_offset_changed_in_memory_is_not_the_stage(tmp_path):
    """A field pxr hands to Python only through the layer (``subLayerOffsets``) is still compared: a time offset on
    an existing sublayer is a difference."""
    from pxr import Sdf, Usd
    stage = Usd.Stage.Open(str(_with_side_layer(tmp_path)))
    assert D.stage_edits(stage)[0] is None                                                     # control
    stage.GetRootLayer().subLayerOffsets[0] = Sdf.LayerOffset(10.0, 2.0)
    _refused(stage, "/: subLayerOffsets changed")


def test_the_session_layer_s_edits_are_not_compared(tmp_path):
    """The run's own prims (the physics scene, the robot, the cameras, door openings) go in the session layer, which
    the extraction never reads: they leave the root layer clean and the door opens."""
    from pxr import Usd
    stage = Usd.Stage.Open(str(_door_stage(tmp_path)))
    with Usd.EditContext(stage, Usd.EditTarget(stage.GetSessionLayer())):
        _box(stage, "/World/plate", PLATE, "IfcWall")
    assert not stage.GetRootLayer().dirty and D.stage_edits(stage) == (None, {"layers": 0, "harmless": 0,
                                                                              "refused": 0})
    assert _open_leaf(stage)[1].door == "/World/Doors/leaf"


# -- the fail-closed paths: what cannot be compared or read refuses
def test_a_dirty_layer_whose_file_is_gone_or_unreadable_refuses(tmp_path, kit_flags):
    from pxr import Usd
    path = _door_stage(tmp_path / "gone")
    stage = _kit_edits(Usd.Stage.Open(str(path)))
    path.unlink()
    _refused(stage, "the stage's root layer has unsaved edits and no file to compare them with")
    path = _door_stage(tmp_path / "bad")
    stage = _kit_edits(Usd.Stage.Open(str(path)))
    path.write_text("#usda 1.0\n(\n garbage")
    _refused(stage, "the stage's layers could not be compared with their files: ErrorException")


def test_a_field_pxr_cannot_hand_over_is_never_the_same(tmp_path, monkeypatch):
    from pxr import Usd
    stage = Usd.Stage.Open(str(_door_stage(tmp_path)))
    _move_wall(stage, tmp_path)
    real = D._info

    def info(spec, key, layer):
        if key == "faceVertexCounts" or (key == "default" and str(spec.path).endswith("faceVertexCounts")):
            raise TypeError("no to_python converter")
        return real(spec, key, layer)
    monkeypatch.setattr(D, "_info", info)
    assert {"path": "/World/wall_a.faceVertexCounts", "field": "default", "change": "unreadable"} in \
        D.layer_changes(stage.GetRootLayer())


def test_only_a_target_path_s_spec_is_skipped_as_none(tmp_path, monkeypatch):
    """A spec pxr hands over as none is skipped only on a target path (a relationship target's or a connection's,
    compared on its property); any other is unreadable, so refused."""
    from pxr import Sdf, Usd
    stage = Usd.Stage.Open(str(_door_stage(tmp_path)))
    rel = stage.GetPrimAtPath("/World/wall_a").CreateRelationship("pair")
    rel.AddTarget("/World/wall_b")
    stage.GetRootLayer().Save()
    stage = Usd.Stage.Open(str(tmp_path / "s.usda"))
    specs = D._layer_specs(stage.GetRootLayer())
    target = "/World/wall_a.pair[/World/wall_b]"
    assert specs[target] is None and Sdf.Path(target).IsTargetPath()
    assert all(v is not None for k, v in specs.items() if k != target)
    stage.GetPrimAtPath("/World/wall_a").GetRelationship("pair").SetTargets(["/World/floor"])
    assert {"path": "/World/wall_a.pair", "field": "targetPaths", "change": "changed"} in \
        D.layer_changes(stage.GetRootLayer())
    real = D._layer_specs
    monkeypatch.setattr(D, "_layer_specs", lambda layer: {**real(layer), "/World/wall_b": None}
                        if not layer.anonymous else real(layer))
    assert {"path": "/World/wall_b", "field": None, "change": "unreadable"} in D.layer_changes(stage.GetRootLayer())


def test_composition_decides_even_where_a_spelling_check_would_miss(tmp_path, kit_flags, monkeypatch):
    """Defence in depth: with the subtree check blinded, the composition walk alone refuses a render prim that
    composes something (the mirror case), and a prim whose composition cannot be read refuses."""
    from pxr import Usd
    stage = _kit_edits(Usd.Stage.Open(str(_door_stage(tmp_path))))
    _reference_on_render_product(stage, tmp_path)
    monkeypatch.setattr(D, "_render_subtree_why", lambda layer: None)
    problem, _rec = D.stage_edits(stage)
    assert f"{TARGET} under /Render composes /Thing (Pcp.ArcTypeReference)" in problem
    clean = _kit_edits(Usd.Stage.Open(str(_door_stage(tmp_path / "c"))))
    assert D.stage_edits(clean)[0] is None                                                     # control
    monkeypatch.setattr(Usd.Prim, "GetPrimIndex", lambda prim: (_ for _ in ()).throw(RuntimeError("no index")))
    problem, _rec = D.stage_edits(clean)
    assert "its composition cannot be read (RuntimeError: no index)" in problem
    monkeypatch.setattr(Usd.Prim, "GetPrimIndex", lambda prim: SimpleNamespace(IsValid=lambda: False))
    assert "its composition cannot be read" in D.stage_edits(clean)[0]


def test_the_extraction_reads_the_stage_compared_or_nothing(tmp_path, kit_flags, monkeypatch):
    """The build opens the extraction's stage once and has the extraction find it; a stage that is not that one (a
    cache answering the open with another stage) refuses, and so does a compared stage of another root layer."""
    from pxr import Usd
    stage = Usd.Stage.Open(str(_door_stage(tmp_path)))
    other = Usd.Stage.Open(str(_door_stage(tmp_path / "o")))
    assert D.stage_edits(stage, other)[0] == "the extraction's stage is not this stage's root layer"
    real, calls = D.extraction_stage, []

    def opens(path):
        calls.append(path)
        return real(path) if len(calls) == 1 else stage
    monkeypatch.setattr(D, "extraction_stage", opens)
    _refused(stage, "the extraction would not read the stage compared")


def _plated_stage(tmp_path):
    """The door stage with a collider plate in the doorway, saved: from x 3.8 the leaf is occluded."""
    from pxr import Usd
    path = _door_stage(tmp_path)
    stage = Usd.Stage.Open(str(path))
    _box(stage, "/World/plate", PLATE, "IfcWall")
    stage.GetRootLayer().Save()
    return path


@pytest.mark.parametrize("held", ["own_session", "masked", "run_s_own"])
def test_a_stage_cache_already_active_does_not_answer_the_sight(tmp_path, kit_flags, held):
    """Recheck2 S1: a stage cache already active in the process (a real ``UsdUtils.StageCache`` context) holding
    another stage of the same root layer, whose session layer deactivates the plate or which is opened masked to the
    door and walls, or holding the run's own stage: the sight still reads a fresh stage of the file, so the plate
    occludes the leaf (the same answer as with no outer cache, the control)."""
    from pxr import Sdf, Usd, UsdUtils
    path = _plated_stage(tmp_path)
    control = _kit_edits(Usd.Stage.Open(str(path)))
    assert _open_leaf(control)[1].detail == {"why": D.OCCLUDED, "occluded": ["/World/Doors/leaf"]}
    live = _kit_edits(Usd.Stage.Open(str(path)))
    if held == "own_session":
        session = Sdf.Layer.CreateAnonymous("other-session")
        other = Usd.Stage.Open(Sdf.Layer.FindOrOpen(str(path)), session, Usd.Stage.LoadAll)
        with Usd.EditContext(other, session):
            other.GetPrimAtPath("/World/plate").SetActive(False)
    elif held == "masked":
        other = Usd.Stage.OpenMasked(str(path), Usd.StagePopulationMask(
            ["/World/Doors", "/World/wall_a", "/World/wall_b", "/World/floor"]))
    else:
        other = live
    cache = UsdUtils.StageCache.Get()
    cache.Insert(other)
    try:
        with Usd.StageCacheContext(cache):
            assert held == "run_s_own" or Usd.Stage.Open(str(path), Usd.Stage.LoadAll) == other   # the cache is live
            slot, out = _open_leaf(live)
    finally:
        cache.Clear()
    assert out.detail == {"why": D.OCCLUDED, "occluded": ["/World/Doors/leaf"]}
    assert slot.truth()["sight"]["layer_edits"] == {"layers": 1, "harmless": KIT_EDIT_COUNT, "refused": 0}


def test_the_sight_never_reads_the_run_s_own_stage(tmp_path, monkeypatch):
    """Were the extraction's open answered with the run's stage (its session layer: the robot, the door openings),
    the build refuses: the session layers are compared."""
    from pxr import Usd
    stage = Usd.Stage.Open(str(_door_stage(tmp_path)))
    monkeypatch.setattr(D, "extraction_stage", lambda path: stage)
    _refused(stage, "the extraction would not read the stage compared")


def test_any_failure_of_the_extraction_is_a_recorded_refusal(tmp_path, monkeypatch):
    from pxr import Usd
    from mapnav_eval.stage_truth import extract as XX
    stage = Usd.Stage.Open(str(_door_stage(tmp_path)))

    def broken(*a, **k):
        raise KeyError("door")
    monkeypatch.setattr(XX, "extract", broken)
    _refused(stage, "the stage truth's extraction failed: KeyError: 'door'")


def test_render_in_stack_names_the_layers_of_the_root_s_own_stack_that_hold_render(tmp_path):
    """The prepare's offline check (sim.doors.render_in_stack): none on the door stage (control, its stack counted as
    USD composes it), the root layer itself, a nested sublayer, and a sublayer that does not resolve; a layer reached
    only by reference is not in the stack."""
    from pxr import Sdf, Usd
    path = _with_side_layer(tmp_path)
    stage = Usd.Stage.Open(str(path))
    assert D.render_in_stack(path) == {"layers": [], "unresolved": [], "layers_in_stack": 2}
    assert len(stage.GetLayerStack(includeSessionLayers=False)) == 2
    deep = Usd.Stage.CreateNew(str(tmp_path / "deep.usda"))
    deep.DefinePrim("/Render/Vars")
    deep.GetRootLayer().Save()
    side = Sdf.Layer.FindOrOpen(str(tmp_path / "side.usda"))
    side.subLayerPaths.append("./deep.usda")
    side.Save()
    ref = Usd.Stage.CreateNew(str(tmp_path / "asset.usda"))
    ref.DefinePrim("/Render/Vars")
    ref.DefinePrim("/Asset")
    ref.GetRootLayer().Save()
    stage.GetPrimAtPath("/World/floor").GetReferences().AddReference(str(tmp_path / "asset.usda"), "/Asset")
    stage.GetRootLayer().Save()
    assert D.render_in_stack(path) == {"layers": ["deep.usda"], "unresolved": [], "layers_in_stack": 3}
    Sdf.CreatePrimInLayer(stage.GetRootLayer(), "/Render")       # a spec of the root's own (an over)
    stage.GetRootLayer().subLayerPaths.append("./missing.usda")
    stage.GetRootLayer().Save()
    got = D.render_in_stack(path)
    assert got["layers"] == ["s.usda", "deep.usda"] and got["unresolved"] == ["./missing.usda (in s.usda)"]


def test_the_sight_grid_prefilter_loses_no_triangle():
    """Random segments over a stage's triangles (walls, small boxes, a big floor slab): the grid's answer is the
    brute-force answer over every triangle, segment by segment, and some segments are met (not a dead instrument)."""
    rng = np.random.default_rng(7)
    boxes = [G.box_triangles((x, y, 0.0), (x + w, y + d, h)) for x, y, w, d, h in
             rng.uniform((0, 0, 0.02, 0.02, 0.1), (20, 20, 1.5, 1.5, 2.5), size=(150, 5))]
    slab = G.box_triangles((-50.0, -50.0, -0.3), (50.0, 50.0, 0.0))
    tri = np.concatenate(boxes + [slab])
    door_of = [None] * len(tri)
    door_of[:12] = ["d0"] * 12
    sight = D.TriangleSight(tri, door_of)
    assert len(sight.big) == 4                                          # the slab's top and bottom: every query
    p0 = rng.uniform((-1, -1, -0.5), (21, 21, 2.0), size=(400, 3))
    p1 = p0 + rng.uniform(-1.5, 1.5, size=(400, 3))
    seg = np.stack([p0, p1], axis=1)
    for without in ((), ("d0",)):
        keep = np.array([d is None or d not in without for d in door_of])
        brute = [not h for h in D.segments_meet_triangles(seg, tri[keep])]
        grid = []
        for s in seg:                                                    # one query per segment: its own cells
            grid += sight.clear(s[None], without=without)
        assert grid == brute
        assert 50 < sum(not g for g in grid) < 400
    assert sight.clear(seg, without=()) == [not h for h in D.segments_meet_triangles(seg, tri)]


def test_a_segment_meets_a_solid_as_it_meets_its_triangles():
    """The box world's slab test and the stage's triangle test agree on a turned, pitched box (one rule, two
    representations), touching included."""
    from mapnav_eval.sim.carrier.boxworld import Solid
    rng = np.random.default_rng(3)
    s = Solid("s", (1.0, 2.0, 0.8), (0.4, 0.2, 0.6), yaw_deg=30.0, pitch_deg=10.0)
    c = s.corners()
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    tri = np.array([[c[a], c[b], c[cc]] for f in faces for a, b, cc in ((f[0], f[1], f[2]), (f[0], f[2], f[3]))])
    p0 = rng.uniform((0, 1, 0), (2, 3, 1.6), size=(500, 3))
    p1 = rng.uniform((0, 1, 0), (2, 3, 1.6), size=(500, 3))
    seg = np.stack([p0, p1], axis=1)
    slab, tris = D.segments_meet_solid(seg, s), D.segments_meet_triangles(seg, tri)
    inside = np.array([s.closest(p)[0] == 0 and s.closest(q)[0] == 0 for p, q in zip(p0, p1)])
    assert (slab == (tris | inside)).all() and 100 < slab.sum() < 500                # wholly inside: no face crossed


def test_a_line_of_sight_passes_only_at_heights_the_leaf_spans_never_over_its_top(tmp_path):
    """A low leaf a step up (its foot 0.25 m, its top 0.7 m: the heights 0.45 and 0.6 m over its foot reach it, 0.75 m
    would pass over it) behind a 0.65 m kerb wall: the kerb blocks every height that reaches the leaf."""
    leaf = _leaf_solid("leaf", 3.07, 3.13, -0.5, 0.5, 0.25, 0.7)
    kerb = _leaf_solid("kerb", 2.9, 2.92, -1.0, 1.0, 0.0, 0.65)
    assert _box_sim(tmp_path / "a", [leaf], {"d": ["leaf"]}).open_door().opened                    # control
    sim = _box_sim(tmp_path / "b", [leaf, kerb], {"d": ["leaf"]})
    assert not sim.open_door().opened and _refusal(sim)["why"] == D.OCCLUDED


def test_a_line_of_sight_under_a_leaf_s_foot_does_not_count(tmp_path):
    """A leaf a step up (its foot 0.3 m) behind a screen hanging from 0.3 m: a line at 0.2 m over the floor would pass
    under the screen and under the leaf, reaching no door; the heights start over the leaf's foot, so it is occluded."""
    leaf = _leaf_solid("leaf", 3.07, 3.13, -0.5, 0.5, 0.3, 2.3)
    screen = _leaf_solid("screen", 2.9, 2.92, -1.0, 1.0, 0.3, 2.4)
    assert _box_sim(tmp_path / "a", [leaf], {"d": ["leaf"]}).open_door().opened                    # control
    sim = _box_sim(tmp_path / "b", [leaf, screen], {"d": ["leaf"]})
    assert not sim.open_door().opened and _refusal(sim)["why"] == D.OCCLUDED


def test_a_door_just_within_reach_has_a_line_of_sight_whatever_the_outline_s_sampling():
    """The nearest point of the outline is always a target: a body 0.2 mm inside reach of a point between two samples
    (the leaf's face sampled every 5 cm from y 2.5; the body at y 3.025) still has a line to it."""
    reach = 0.15 + D.REACH_MARGIN_M
    state = _state(4.1 - reach + 0.0002, y=3.025)
    assert min(math.hypot(4.1 - state.x, 2.5 + 0.05 * k - 3.025) for k in range(21)) > reach      # no sample in reach
    assert D.OracleDoor().open(state).door == "d"


def test_a_line_of_sight_ends_only_at_the_part_of_the_door_inside_the_cone():
    """A long leaf from beside the robot (out of the cone) to in front of it (y 0.5, x 0.1-1.0; the robot at the origin
    facing +x): every target lies in the cone, so when the part in the cone is blocked the door is occluded even though
    its part beside the robot is in clear view."""
    leaf = D.Door("l", (((0.1, 0.5), (1.0, 0.5), (1.0, 0.55), (0.1, 0.55)),), (0.55, 0.52), 0.0, 2.0)
    targets = leaf.sight_targets(0.0, 0.0, 0.0, 0.75)
    assert targets and all(abs(math.degrees(math.atan2(y, x))) <= D.FACING_DEG + 1e-3 for x, y in targets)
    beside = [(x, y) for x, y in leaf.footprint[0] if abs(math.degrees(math.atan2(y, x))) > D.FACING_DEG]
    assert beside and min(math.hypot(x, y) for x, y in beside) < 0.75        # a part out of the cone within reach

    def cone_blocked(door, segs):                    # a solid across the cone: every segment ending inside it is met
        return [abs(math.degrees(math.atan2(sg[1][1], sg[1][0]))) > D.FACING_DEG + 1 for sg in segs]
    state = D.DoorState(0.0, 0.0, 0.0, 0.0, 0.15, (leaf,))
    assert D.OracleDoor().open(replace_clear(state, _nothing_solid)).door == "l"                  # control
    assert D.OracleDoor().open(replace_clear(state, cone_blocked)).detail == {"why": D.OCCLUDED, "occluded": ["l"]}


def replace_clear(state, clear):
    from dataclasses import replace
    return replace(state, clear=clear)


def test_a_door_with_no_line_to_sample_is_refused_as_such_never_as_occluded():
    """A low leaf a step up (its foot 0.34 m, its top 0.5 m): no sight height fits under its top, so no segment is
    tested; the refusal says ``no_sight_line``, not ``occluded`` (nothing solid was found), and it never opens."""
    short = D.Door("s", (((0.5, -0.4), (0.55, -0.4), (0.55, 0.4), (0.5, 0.4)),), (0.52, 0.0), 0.34, 0.5)
    state = D.DoorState(0.0, 0.0, 0.0, 0.0, 0.15, (short,), clear=_nothing_solid)
    assert len(D.sight_bundles(state, short)) == 0
    assert D.OracleDoor().open(state).detail == {"why": D.NO_SIGHT_LINE, "unsampled": ["s"]}
    # control: the same leaf a little taller has lines, and opens
    tall = D.Door("s", short.footprint, short.centre, 0.34, 0.6)
    assert D.OracleDoor().open(D.DoorState(0.0, 0.0, 0.0, 0.0, 0.15, (tall,), clear=_nothing_solid)).door == "s"
    # beside an occluded door, the refusal is occluded and names the unsampled one too
    both = D.DoorState(3.8, 3.0, 0.0, 0.0, 0.15, (DOOR, D.Door("s", (((4.0, 2.9), (4.05, 2.9), (4.05, 3.1),
                                                                            (4.0, 3.1)),), (4.02, 3.0), 0.34, 0.5)),
                       clear=lambda d, sg: [False] * len(sg))
    assert D.OracleDoor().open(both).detail == {"why": D.OCCLUDED, "occluded": ["d"], "unsampled": ["s"]}
    assert D.NO_SIGHT_LINE in D.WHY


def test_a_line_of_sight_that_answers_the_wrong_number_of_segments_is_refused():
    state = _state(3.8, clear=lambda d, sg: [True] * (len(sg) - 1))
    with pytest.raises(ValueError, match="line of sight answered"):
        D.OracleDoor().open(state)
    assert D.OracleDoor().open(_state(3.8)).door == "d"                                       # control


def test_the_box_world_s_bounds_prefilter_loses_no_solid():
    """Random small turned boxes and random short segments, one query each (its own bounds, as ``sight_bundles``
    asks): ``solids_clear`` (``BoxDoors.clear``'s rule) is the unfiltered answer over every solid, some segments met and
    some not (not a dead instrument); a skipped solid is left out by identity."""
    from mapnav_eval.sim.carrier.boxworld import Solid
    rng = np.random.default_rng(11)
    solids = [Solid(f"s{k}", tuple(c), tuple(h), yaw_deg=float(y)) for k, (c, h, y) in enumerate(zip(
        rng.uniform((0, 0, 0.2), (6, 6, 1.5), size=(60, 3)), rng.uniform(0.02, 0.3, size=(60, 3)),
        rng.uniform(0, 90, size=60)))]
    p0 = rng.uniform((0, 0, 0), (6, 6, 1.8), size=(600, 3))
    p1 = p0 + rng.uniform(-0.6, 0.6, size=(600, 3))
    seg = np.stack([p0, p1], axis=1)
    for skip in ((), tuple(solids[::3])):
        keep = [s for s in solids if not any(s is o for o in skip)]
        brute = [not any(D.segments_meet_solid(sg[None], s)[0] for s in keep) for sg in seg]
        got = [D.solids_clear(solids, sg[None], skip=skip)[0] for sg in seg]
        assert got == brute and 20 < brute.count(False) < 580
    assert D.solids_clear(solids, seg) == [not any(D.segments_meet_solid(sg[None], s)[0] for s in solids)
                                           for sg in seg]


def test_a_query_s_blocks_bound_its_arrays_and_give_the_unblocked_answer():
    """``segments_meet_triangles`` in blocks of few pairs (``pairs``) and few triangles (``chunk``) gives the answer of
    one block, so the bound on a query's transient memory changes no answer."""
    rng = np.random.default_rng(5)
    tri = np.repeat(rng.uniform(0, 4, (300, 1, 3)), 3, axis=1) + rng.uniform(-0.4, 0.4, (300, 3, 3))
    p0 = rng.uniform(0, 4, (500, 3))
    seg = np.stack([p0, p0 + rng.uniform(-1, 1, (500, 3))], axis=1)
    whole = D.segments_meet_triangles(seg, tri, chunk=10 ** 6, pairs=10 ** 9)
    assert 50 < whole.sum() < 450
    for chunk, pairs in ((7, 13), (64, 1), (300, 4096), (1000, 10 ** 6)):
        assert (D.segments_meet_triangles(seg, tri, chunk=chunk, pairs=pairs) == whole).all()
