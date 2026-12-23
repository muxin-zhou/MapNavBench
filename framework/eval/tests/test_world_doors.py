"""A world's door states (the ``doors`` block of ``mapnav.world/1``, ``mapnav_eval.sim.world.WorldDoors``): its form
and refusals; its identity (the lists, never the rule's words; a world without a block unchanged); the W0 rule; the
truth with the shut doors solid (``stage_truth``, ``door_states_product``); the door slot putting the states back at
every reset on the CPU box world, on a pxr fixture stage (the Isaac opener's path, no Isaac) and through a server;
the backend flag ``world_doors``; and what the method side reads of it: nothing."""
from __future__ import annotations

import dataclasses
import json
import math
import sys

import pytest

from eval_support import DOOR_A as A, DOOR_B as B, DOOR_C as C, doors_box_world, doors_world, small_config
from mapnav_eval.paths import REPO
from mapnav_eval.sim import BackendSim, Pose2D, backends, server
from mapnav_eval.sim import doors as D
from mapnav_eval.sim import world as W
from mapnav_eval.sim.capabilities import MISSING_CAPABILITY, SimRefusal
from mapnav_eval.stage_truth import geometry as G


def door(did, *elements):
    return {"id": did, "elements": list(elements or (did,))}


PLATED_W0 = {"scene": "bim:bimtest@W0+plates", "area": "bimtest", "ladder": "construction", "rung": "W0",
             "root_sha256": "a" * 64, "stage_sha256": "b" * 64}
T44 = {**PLATED_W0, "scene": "bim:bimtest@t44", "rung": "t44", "stage_sha256": "c" * 64}
BOXES = {"id": "site", "kind": "boxes", "objects": [{"name": "crate", "initial": "present", "xmin": 6.0, "xmax": 6.5,
                                                     "ymin": 4.6, "ymax": 6.0, "zmin": 0.0, "zmax": 1.0}]}


# ----- the block ------------------------------------------------------------------------------------------------------
def test_a_doors_block_parses_into_the_rung_s_open_and_shut_doors():
    doc = doors_world(open_=(), shut=())
    doc["doors"].update(open=[door(A), door(C, C, C + "_glass")], shut=[door(B)])
    rung = W.from_document(doc)
    assert isinstance(rung.doors, W.WorldDoors) and not rung.is_base
    assert [d.id for d in rung.doors.open] == [A, C] and rung.doors.open[1].elements == (C, C + "_glass")
    assert [d.id for d in rung.doors.shut] == [B] and rung.doors.ids() == {A, B, C}
    assert rung.doors.record() == {"open": 2, "shut": [B]} and rung.doors.rule.startswith("the trip's closure")
    with pytest.raises(dataclasses.FrozenInstanceError):
        rung.doors.rule = "other"
    assert W.from_document({k: v for k, v in doc.items() if k != "doors"} | {"rung": "W0"}).doors is None


@pytest.mark.parametrize("change, problem", [
    (lambda b: b.pop("rule"), "doors: missing ['rule']"),
    (lambda b: b.update(colour=1), "unknown ['colour']"),
    (lambda b: b.update(rule="  "), "doors.rule must be a non-empty string"),
    (lambda b: b.update(open={"a": 1}), "doors.open must be a list"),
    (lambda b: b["open"].append("a"), "doors.open[1] must be an object"),
    (lambda b: b["open"][0].pop("elements"), "doors.open[0]: missing ['elements']"),
    (lambda b: b["shut"][0].update(why="x"), "unknown ['why']"),
    (lambda b: b["open"][0].update(id=""), "doors.open[0].id must be a non-empty string"),
    (lambda b: b["open"].append(door(B)), f"door {B!r} is named twice"),
    (lambda b: b["shut"].append(door(B, B + "2")), "is named twice"),
    (lambda b: b["open"][0].update(elements=[]), "must name the door's element prims"),
    (lambda b: b["open"][0].update(elements=A), "elements must be a list"),
    (lambda b: b["open"][0].update(elements=["World/Doors/a"]), "must be an absolute prim path"),
    (lambda b: b["open"][0].update(elements=["/World/Doors/"]), "must be an absolute prim path"),
    (lambda b: b["open"][0].update(elements=["/World//a"]), "must be an absolute prim path"),
    (lambda b: b["open"][0].update(elements=["/World/1a"]), "must be an absolute prim path"),
    (lambda b: b["open"][0].update(elements=["/World/a.b"]), "must be an absolute prim path"),
    (lambda b: b["open"][0].update(elements=["/World/a b"]), "must be an absolute prim path"),
    (lambda b: b["open"][0].update(elements=[7]), "must be an absolute prim path"),
    (lambda b: b["open"][0].update(elements=[A, A]), f"{A} is named twice"),
    (lambda b: b["shut"][0].update(elements=[A]), f"(an element of door {A!r} too)"),
])
def test_a_bad_doors_block_is_refused_with_its_problem(change, problem):
    doc = doors_world()
    change(doc["doors"])
    with pytest.raises(SimRefusal) as e:
        W.from_document(doc)
    assert e.value.code == W.BAD_RUNG and problem in e.value.problem


def test_a_doors_block_that_is_no_object_is_refused():
    with pytest.raises(SimRefusal, match="doors must be an object"):
        W.from_document(doors_world(doors=[door(A)]))


# ----- identity -------------------------------------------------------------------------------------------------------
# computed with the world module of ebd60c70, before doors blocks: no committed world file's identity moves
COMMITTED = {"data/bim/worlds/bimctrF1/plates/W0.json":
             "694279f6b790c8a6984c1627a071807cf5efc5353460f7f57eb1630eb71bdb37",
             "data/bim/worlds/bimctrF1/plates/t05.json":
             "fbce4837d7b8e9dc849c8b095a028ba380f62cda6db6d5c5e4a6edceaeee6b02",
             "data/bim/worlds/bimctrF1/t04.json": "b45e69fe7caa724f676b373a8f9088cfddfd55efa4e985833c63e88cd2913065",
             "data/bim/worlds/bimctrF1/pga0.25.json":
             "4b9ca3ba7eb9923c34b223c10d4dcc1ed62ec43be7d58e4eda94a46e7a5a2310"}


def test_a_world_without_a_doors_block_keeps_its_identity():
    for rel, sha in COMMITTED.items():
        assert W.load(REPO / rel).sha256 == sha, rel
    assert W.BASE_SHA256 == "f639cad94d4a9d414e588363304bb777dcf15f7f4ee182557205fcbf85e4e9ed"


def test_the_identity_covers_the_open_and_shut_doors_each_list_sorted_and_never_the_rule():
    def sha(doc):
        return W.from_document(doc).sha256
    base = doors_world()
    worded = doors_world()
    worded["doors"]["rule"] = "other words for the same closure"
    assert sha(worded) == sha(base)
    two, swapped = doors_world(open_=(A, C)), doors_world(open_=(C, A))
    assert sha(two) == sha(swapped) != sha(base)                              # a list is read sorted by door id
    glass, reordered = doors_world(), doors_world()
    glass["doors"]["open"] = [door(A, A, A + "_glass")]
    reordered["doors"]["open"] = [door(A, A + "_glass", A)]
    assert len({sha(base), sha(glass), sha(reordered)}) == 3                  # a door's elements as given
    open_b = doors_world(rung="W0", open_=(A, B), shut=())                     # b open instead of shut
    empty = doors_world(rung="W0", open_=(), shut=())
    plain = {k: v for k, v in empty.items() if k != "doors"}
    assert len({sha(base), sha(open_b), sha(empty), W.BASE_SHA256}) == 4 and sha(plain) == W.BASE_SHA256
    assert not W.from_document(empty).is_base and W.from_document(plain).is_base


@pytest.mark.parametrize("rung, stage, open_, shut, layers, words", [
    ("W0", PLATED_W0, (A, B), (), False, None),                          # every door open: still the W0 under plates
    ("W3", PLATED_W0, (A, B), (), False, "its world file is W0"),
    ("W3", PLATED_W0, (A,), (B,), False, None),                           # a door shut: an edit of W0 above it
    ("W4", PLATED_W0, (A,), (B,), False, None),
    ("W0", PLATED_W0, (A,), (B,), False, "W0 is the area as mapped"),
    ("W4", PLATED_W0, (A,), (B,), True, "with no layer and no event"),    # a W0 stage still takes no layer
    ("W0", None, (A,), (), False, None),
    ("W1", None, (A,), (), False, "W0 is the area as mapped"),
    ("W1", None, (A,), (B,), False, None),
    ("W0", None, (A,), (B,), False, "W0 is the area as mapped"),
    ("W2", T44, (A,), (B,), False, None),
    ("W0", T44, (A,), (), False, "W0 is the area as mapped"),
])
def test_on_its_w0_stage_a_block_that_shuts_no_door_is_w0_and_one_that_shuts_a_door_is_above_it(rung, stage, open_,
                                                                                                shut, layers, words):
    extra = {"stage": dict(stage)} if stage else {}
    if layers:
        extra["layers"] = [BOXES]
    doc = doors_world(rung=rung, open_=open_, shut=shut, **extra)
    if words is None:
        found = W.from_document(doc)
        assert found.rung == rung and not found.is_base and found.sha256 != W.BASE_SHA256
        if stage and rung != "W0":                                        # a stage world's W label is not its identity
            assert W.from_document(dict(doc, rung="W9")).sha256 == found.sha256
    else:
        with pytest.raises(SimRefusal, match=words):
            W.from_document(doc)


def test_the_world_record_names_the_door_states():
    from mapnav_eval.sim.carrier.config import DEFAULT_CONFIG, load_config
    from mapnav_eval.sim.carrier.cpu_backend import CpuCarrierBackend
    driver = W.WorldDriver(CpuCarrierBackend(doors_box_world(), load_config(DEFAULT_CONFIG)["params"]),
                           W.from_document(doors_world()))
    assert driver.world_record()["doors"] == {"open": 1, "shut": [B]}
    assert driver.describe()["world"]["sha256"] == W.from_document(doors_world()).sha256


# ----- the truth: a shut door is solid --------------------------------------------------------------------------------
CARRIER = {"radius_m": 0.15, "height_m": 0.45, "max_step_up_m": 0.35, "max_step_down_m": 0.345,
           "max_slope_deg": 50.0, "clearance_m": 0.01}
REGION, BAND = (0.0, 8.0, 0.0, 6.0), (-0.5, 3.0)
# a wall across the floor at x 4 with two doorways (a at y 1-2, b at y 4-5), each with its leaf, a door element
WALLS = [(4.0, 4.3, 0.0, 1.0, 0.0, 2.5), (4.0, 4.3, 2.0, 4.0, 0.0, 2.5), (4.0, 4.3, 5.0, 6.0, 0.0, 2.5)]
LEAF_A, LEAF_B = (4.1, 4.2, 1.0, 2.0, 0.0, 2.2), (4.1, 4.2, 4.0, 5.0, 0.0, 2.2)
GLASS_A = (4.12, 4.18, 1.2, 1.8, 0.5, 2.0)               # leaf a's glass: another element of the same door
START, GOAL = [1.0, 1.5], (7.0, 1.5)


def two_doors(stage_sha=None, glass=False):
    """The floor's product: doors a and b (and, with ``glass``, a's glass sharing its GlobalId: one door a of two
    elements), made with a stage identity when ``stage_sha`` is given."""
    p = G.from_boxes(WALLS + [LEAF_A, LEAF_B] + ([GLASS_A] if glass else []), REGION, band=BAND,
                     doors={3: A, 4: B, **({5: A + "_glass"} if glass else {})})
    owners = [dict(o) for o in p.owners]
    groups = G.group_doors(owners, {A: "gid-a", A + "_glass": "gid-a", B: None})
    prov = dict(p.provenance, **({"stage": {"stage_sha256": stage_sha}} if stage_sha else {}))
    return G.GeometryProduct(p.triangles, p.owner, owners, prov,
                             doors=G.door_records(p.triangles, p.owner, owners, groups))


def truth(doc, product=None, **kw):
    return W.stage_truth(W.from_document(doc), product or two_doors(), CARRIER, START, GOAL, **kw)


def test_a_shut_door_on_the_only_way_cuts_the_goal_off_one_beside_another_way_lengthens_l_star_and_one_off_it_not():
    open_all = truth(doors_world(rung="W0", open_=(A, B), shut=()))
    assert open_all["reachable"] and open_all["ref_length_m"] == pytest.approx(6.0, abs=0.25)
    assert open_all["ref_length_m"] == open_all["base_ref_length_m"]
    a_shut = truth(doors_world(open_=(B,), shut=(A,)))                         # round by doorway b
    assert a_shut["reachable"] and a_shut["ref_length_m"] > open_all["ref_length_m"] + 2.0
    assert a_shut["base_ref_length_m"] == pytest.approx(open_all["ref_length_m"])   # the stage as loaded: every door open
    assert truth(doors_world(open_=(A,), shut=(B,)))["ref_length_m"] == pytest.approx(open_all["ref_length_m"])
    neither = truth(doors_world(rung="W1", open_=(), shut=(A,)))              # b named in neither: open in the truth
    assert neither["ref_length_m"] == pytest.approx(a_shut["ref_length_m"])
    both = doors_world(open_=(), shut=(A, B))
    with pytest.raises(SimRefusal) as e:
        truth(both)
    assert e.value.code == W.UNREACHABLE
    cut = truth(dict(both, goal_may_be_unreachable=True))
    assert cut["reachable"] is False and cut["ref_length_m"] is None
    assert cut["geometry_sha256"] == two_doors().digest                       # the product as given, as under boxes


def test_a_stage_world_s_truth_is_its_own_stage_with_its_shut_doors_solid_beside_its_baseline():
    own, w0 = two_doors("d" * 64), two_doors("e" * 64)
    doc = doors_world(rung="W3", open_=(B,), shut=(A,), stage=dict(PLATED_W0, stage_sha256="d" * 64))
    out = truth(doc, own, base=w0)
    assert out["reachable"] and out["ref_length_m"] > out["base_ref_length_m"] + 2.0
    assert out["base_ref_length_m"] == pytest.approx(6.0, abs=0.25)
    w0_doors = doors_world(rung="W0", open_=(A, B), shut=(), stage=dict(PLATED_W0, stage_sha256="d" * 64))
    same = truth(w0_doors, own, base=w0)
    assert same["ref_length_m"] == pytest.approx(same["base_ref_length_m"])
    other = doors_world(rung="W3", open_=(B, C), shut=(A,), stage=dict(PLATED_W0, stage_sha256="d" * 64))
    with pytest.raises(SimRefusal) as e:                                # another stage's product: refused as that first
        truth(other, w0, base=w0)
    assert e.value.code == W.BAD_STAGE


def test_a_room_goal_s_zone_never_passes_a_shut_door():
    """The room east of the wall: its zone (its floor and 1 m walked) reaches back through an open doorway and never
    through a shut one, so a start west of doorway a reaches it through a only while a is open."""
    room = {"point": [6.0, 3.0], "room": {"id": "east", "outline": [[[4.3, 0.0], [8.0, 0.0], [8.0, 6.0], [4.3, 6.0]]],
                                         "floor_level_m": 0.0, "walk_m": 1.0}}
    rung_open = W.from_document(doors_world(rung="W0", open_=(A, B), shut=()))
    rung_shut = W.from_document(doors_world(open_=(B,), shut=(A,)))
    near_a = [3.2, 1.5]                                                         # 0.8 m west of doorway a
    opened = W.stage_truth(rung_open, two_doors(), CARRIER, near_a, room)
    shut = W.stage_truth(rung_shut, two_doors(), CARRIER, near_a, room)
    assert opened["ref_length_m"] < 0.3 and opened["goal_zone"] == W.ROOM_ZONE
    assert shut["ref_length_m"] > 2.0                                           # round by doorway b


def test_a_doors_block_the_stage_does_not_hold_is_refused_and_a_door_is_named_whole():
    for doc, words in ((doors_world(rung="W0", open_=(C,), shut=()), f"open door {C!r} is no door of the stage"),
                       (doors_world(rung="W1", open_=(), shut=(C,)), f"shut door {C!r} is no door of the stage")):
        with pytest.raises(SimRefusal) as e:
            truth(doc)
        assert e.value.code == W.BAD_DOORS and words in e.value.problem
    glass = two_doors(glass=True)
    assert [d["elements"] for d in glass.doors] == [[A, A + "_glass"], [B]]
    part = doors_world(open_=(B,), shut=(A,))                                   # a named by its leaf alone
    with pytest.raises(SimRefusal) as e:
        truth(part, glass)
    assert e.value.code == W.BAD_DOORS and "the stage's door is made of" in e.value.problem
    whole = doors_world(open_=(B,), shut=())
    whole["doors"]["shut"] = [door(A, A + "_glass", A)]
    assert truth(whole, glass)["ref_length_m"] > 8.0


def test_with_doors_shut_makes_a_new_product_whose_shut_leaves_are_solid_and_says_so():
    p = two_doors()
    shut = W.with_doors_shut(p, [A])
    assert [d["id"] for d in shut.doors] == [B] and [d["id"] for d in p.doors] == [A, B]      # the pinned one as it was
    assert len(shut.truth_triangles()) == len(p.truth_triangles()) + 12                       # leaf a's 12 triangles
    assert shut.provenance["doors_shut"] == {"doors": [A], "base_content_sha256": p.digest}
    assert shut.digest != p.digest and not any(o.get("door") == A for o in shut.owners)
    assert W.with_doors_shut(p, []) is p and W.door_states_product(W.base_rung(), p) is p
    with pytest.raises(SimRefusal) as e:
        W.with_doors_shut(p, [C])
    assert e.value.code == W.BAD_DOORS


def test_a_doors_block_and_a_box_layer_are_measured_together():
    """A rung's boxes join the product with its door states, its doors kept (the boxes' product holds them)."""
    doc = doors_world(open_=(B,), shut=(A,), layers=[BOXES])
    with_crate, without = truth(doc), truth(doors_world(open_=(B,), shut=(A,)))
    assert with_crate["reachable"] and with_crate["ref_length_m"] >= without["ref_length_m"] - 1e-6


# ----- the simulator: the door slot puts the states back at every reset -----------------------------------------------
def carrier_sim(tmp_path, doc=None):
    from mapnav_eval.sim.carrier.config import DEFAULT_CONFIG, load_config
    from mapnav_eval.sim.carrier.cpu_backend import CpuCarrierBackend
    be = CpuCarrierBackend(doors_box_world(), load_config(DEFAULT_CONFIG)["params"])
    backend = be if doc is None else W.WorldDriver(be, W.from_document(doc))
    return BackendSim(backend, small_config(noise=False, safety_enabled=False), runs_root=tmp_path), be


def solids(be):
    return [s.name for s in be.world.solids]


def test_every_reset_opens_the_world_s_open_doors_and_the_policy_never_opens_a_shut_one(tmp_path):
    sim, be = carrier_sim(tmp_path, doors_world())                     # a open, b shut, c named in neither
    sim.reset(Pose2D(0.0, 0.0, 0.0), seed=1)
    assert "leaf_a" not in solids(be) and {"leaf_b", "leaf_c"} <= set(solids(be)) and len(be._view.world.boxes) == 5
    assert sim.walk(5.0).ending == "done"                              # through doorway a, no door action
    sim.reset(Pose2D(2.6, 3.0, 0.0), seed=1)                           # facing leaf b, within the policy's reach
    assert "leaf_a" not in solids(be)
    assert not sim.open_door().opened and "leaf_b" in solids(be)
    assert sim.walk(2.0).ending == "blocked"
    doors = sim._eval_truth()["doors"]
    assert doors["doors_opened"] == 0 and doors["opened"] == [] and doors["refused"][-1]["why"] == D.OUT_OF_REACH
    assert doors["world"] == {"open": 1, "shut": [B]}
    plain, _ = carrier_sim(tmp_path / "plain")                          # control: without the block the policy opens b
    plain.reset(Pose2D(2.6, 3.0, 0.0), seed=1)
    assert plain.open_door().opened and plain._eval_truth()["doors"]["opened"][0]["door"] == B


def test_a_door_named_in_neither_list_is_as_without_the_block(tmp_path):
    sim, be = carrier_sim(tmp_path, doors_world())
    sim.reset(Pose2D(-1.5, 0.0, 180.0), seed=1)                        # facing leaf c, closed at the start
    assert "leaf_c" in solids(be) and sim.open_door().opened and "leaf_c" not in solids(be)
    doors = sim._eval_truth()["doors"]
    assert [e["door"] for e in doors["opened"]] == [C] and doors["doors_opened"] == 1      # the policy's opening alone
    assert sim._oracle_true_pose()["doors_opened"] == [C]
    sim.reset(Pose2D(0.0, 0.0, 0.0), seed=1)
    assert "leaf_c" in solids(be) and "leaf_a" not in solids(be) and "leaf_b" in solids(be)
    assert sim._eval_truth()["doors"]["doors_opened"] == 0


def test_the_door_states_are_the_evaluation_side_s_record_and_never_the_method_s(tmp_path):
    from mapnav_eval.score import EvalChannel
    sim, _ = carrier_sim(tmp_path / "runs", doors_world())
    sim.reset(Pose2D(0.0, 0.0, 0.0), seed=1)
    states = {"open": 1, "shut": [B]}
    assert sim.session_meta["doors"]["world"] == states == sim._eval_run()["session"]["doors"]["world"]
    run = json.loads((sim.run_dir / "run.json").read_text())
    assert set(run["session"]["doors"]) == {"policy", "rule", "step_up_m", "step_up_source"}
    assert B not in json.dumps(run)
    assert sim._eval_truth()["world"]["doors"] == states
    doc = json.loads(EvalChannel(sim).dump_truth(tmp_path / "t")[1].read_text())
    assert doc["world_rung"]["doors"] == states and doc["doors"]["world"] == states


def test_a_world_whose_doors_the_backend_cannot_apply_is_refused_before_any_reset(tmp_path):
    from mapnav_eval.sim.kinematic import KinematicBackend, KinematicWorld
    with pytest.raises(SimRefusal) as e:
        BackendSim(W.WorldDriver(KinematicBackend(KinematicWorld()), W.from_document(doors_world())),
                   small_config(noise=False), runs_root=tmp_path)
    assert e.value.code == W.BAD_DOORS and "the backend has no door opener" in e.value.problem
    with pytest.raises(SimRefusal, match="'/World/Doors/z' is no door of this world"):
        carrier_sim(tmp_path / "u", doors_world(rung="W0", open_=("/World/Doors/z",), shut=()))
    part = doors_world()
    part["doors"]["open"] = [door(A, A, A + "_glass")]
    with pytest.raises(SimRefusal, match="names the elements"):
        carrier_sim(tmp_path / "p", part)


# ----- the Isaac opener's path on a pxr fixture stage -----------------------------------------------------------------
def usd_stage(tmp_path):
    """A stage of the floor above: a slab, the wall with its two doorways and their leaves (IfcDoor), and leaf c
    standing free in the west room; each a mesh with a collider."""
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics
    path = tmp_path / "doors.usda"
    st = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    UsdGeom.SetStageUpAxis(st, "Z")
    UsdGeom.Xform.Define(st, "/World")
    parts = [("/World/slab", (0.0, 8.0, 0.0, 6.0, -0.2, 0.0), "IfcSlab")] + \
        [(f"/World/wall_{k}", w, "IfcWall") for k, w in enumerate(WALLS)] + \
        [(A, LEAF_A, "IfcDoor"), (B, LEAF_B, "IfcDoor"), (C, (1.0, 1.1, 4.5, 5.5, 0.0, 2.2), "IfcDoor")]
    for prim, (x0, x1, y0, y1, z0, z1), cls in parts:
        tri = G.box_triangles((x0, y0, z0), (x1, y1, z1))
        mesh = UsdGeom.Mesh.Define(st, prim)
        mesh.CreatePointsAttr([tuple(map(float, p)) for p in tri.reshape(-1, 3)])
        mesh.CreateFaceVertexCountsAttr([3] * len(tri))
        mesh.CreateFaceVertexIndicesAttr(list(range(3 * len(tri))))
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        mesh.GetPrim().CreateAttribute("ifc:class", Sdf.ValueTypeNames.String).Set(cls)
    st.GetRootLayer().Save()
    return path


class FakeIsaac:
    def __init__(self, stage):
        self.stage = stage


def test_on_a_usd_stage_the_world_s_doors_are_set_in_the_session_layer_by_their_elements_never_by_a_scan(tmp_path):
    from pxr import Usd
    from mapnav_eval.stage_truth import extract as X
    path = usd_stage(tmp_path)
    root_bytes = path.read_bytes()
    st = Usd.Stage.Open(str(path))
    rung = W.from_document(doors_world())                               # a open, b shut, c named in neither
    opener = D.opener_for(FakeIsaac(st), rung.doors)
    assert isinstance(opener, D.UsdSessionDoors)
    slot = D.DoorSlot(D.get(D.ORACLE_DOOR), opener, world=rung.doors)
    for _ in range(2):                                                  # every reset
        slot.reset()
        assert not st.GetPrimAtPath(A).IsActive() and st.GetPrimAtPath(B).IsActive() and st.GetPrimAtPath(C).IsActive()
        assert st.GetSessionLayer().GetPrimAtPath(A).active is False and not st.GetRootLayer().dirty
        assert opener.scans == 0 and slot.count() is None               # no stage scan at start-up
    assert slot.record()["world"] == {"open": 1, "shut": [B]} and slot.truth()["doors_opened"] == 0
    assert [d.id for d in slot.closed()] == [C] and opener.scans == 1  # the policy's doors, scanned at first use
    opener.set_open(C, True)                                            # as the policy opens c in a trip
    slot.opened.append(C)
    slot.reset()                                                        # closed again with the world's states, at once
    assert st.GetPrimAtPath(C).IsActive() and not st.GetPrimAtPath(A).IsActive() and st.GetPrimAtPath(B).IsActive()
    assert slot.opened == [] and opener.scans == 1
    st.GetRootLayer().Save()
    assert path.read_bytes() == root_bytes                              # never saved into the stage
    product = X.extract(path, REGION, BAND, identity=False)            # the stage's product names the same doors
    assert [d["id"] for d in product.doors] == [A, B, C] and W.door_states_problem(rung.doors, product) is None


def test_through_the_simulator_a_stage_s_opener_is_given_the_world_s_doors_and_never_scans_for_them(tmp_path):
    """``BackendSim`` gives the opener of a backend that holds a stage (as Isaac's does: ``UsdSessionDoors``) the
    world's door states: its reset opens door a in the session layer by the elements the world names, scanning
    nothing, and run.json's session record names the states."""
    from pxr import Usd
    from mapnav_eval.sim.kinematic import KinematicBackend, KinematicWorld

    class StagedStandIn(KinematicBackend):              # the CPU stand-in holding a stage, as an Isaac backend does
        def __init__(self, stage):
            super().__init__(KinematicWorld())
            self.stage = stage
    st = Usd.Stage.Open(str(usd_stage(tmp_path)))
    sim = BackendSim(W.WorldDriver(StagedStandIn(st), W.from_document(doors_world())), small_config(noise=False),
                     runs_root=tmp_path / "runs")
    assert isinstance(sim.doors.opener, D.UsdSessionDoors)
    sim.reset(Pose2D(0.5, 0.5, 0.0), seed=1)
    assert not st.GetPrimAtPath(A).IsActive() and st.GetPrimAtPath(B).IsActive() and st.GetPrimAtPath(C).IsActive()
    assert sim.doors.opener.scans == 0 and sim.session_meta["doors"]["world"] == {"open": 1, "shut": [B]}


def test_a_door_whose_element_lies_under_another_world_door_s_element_survives_every_reset(tmp_path):
    """A world door's element may lie under another's (a leaf's panel, a door of its own): the first reset makes both
    inactive in one edit; a later reset neither looks the inner one up again (no prim stands under an inactive one)
    nor writes anything."""
    from pxr import Usd, UsdGeom
    outer, inner = "/World/Doors/x", "/World/Doors/x/panel"
    path = tmp_path / "nested.usda"
    made = Usd.Stage.CreateNew(str(path))
    UsdGeom.Xform.Define(made, "/World")
    UsdGeom.Mesh.Define(made, outer)
    UsdGeom.Mesh.Define(made, inner)
    made.GetRootLayer().Save()
    st = Usd.Stage.Open(str(path))
    rung = W.from_document(doors_world(rung="W0", open_=(outer, inner), shut=()))
    slot = D.DoorSlot(D.get(D.ORACLE_DOOR), D.UsdSessionDoors(st, world=rung.doors), world=rung.doors)
    for _ in range(3):
        slot.reset()
        assert not st.GetPrimAtPath(outer).IsActive() and not st.GetPrimAtPath(inner).IsValid()
    assert st.GetSessionLayer().GetPrimAtPath(inner).active is False and slot.opener.scans == 0


def many_doors(path, n):
    """A stage of ``n`` door leaves (IfcDoor, each with a collider), as a building floor holds some 200."""
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics
    st = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    UsdGeom.SetStageUpAxis(st, "Z")
    UsdGeom.Xform.Define(st, "/World")
    for k in range(n):
        tri = G.box_triangles((k, 0.0, 0.0), (k + 0.1, 1.0, 2.0))
        mesh = UsdGeom.Mesh.Define(st, f"/World/Doors/d{k:03d}")
        mesh.CreatePointsAttr([tuple(map(float, p)) for p in tri.reshape(-1, 3)])
        mesh.CreateFaceVertexCountsAttr([3] * len(tri))
        mesh.CreateFaceVertexIndicesAttr(list(range(3 * len(tri))))
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        mesh.GetPrim().CreateAttribute("ifc:class", Sdf.ValueTypeNames.String).Set("IfcDoor")
    st.GetRootLayer().Save()
    return [f"/World/Doors/d{k:03d}" for k in range(n)]


def test_a_reset_puts_every_door_state_in_one_edit_of_the_session_layer_and_a_second_one_writes_nothing(tmp_path):
    """A building floor's W0 world opens every door it has (some 200): a reset authors them in one change block, one
    change notice (door by door: two notices a door), the session layer the same as door by door; a second reset
    writes nothing; closing a door again in the batch removes its opinion."""
    from pxr import Tf, Usd
    ids = many_doors(tmp_path / "many.usda", 60)
    rung = W.from_document(doors_world(rung="W4", open_=ids[1:], shut=ids[:1]))
    batch, single = Usd.Stage.Open(str(tmp_path / "many.usda")), Usd.Stage.Open(str(tmp_path / "many.usda"))
    seen = {"batch": 0, "single": 0}
    keys = [Tf.Notice.Register(Usd.Notice.ObjectsChanged, lambda n, s, k=k: seen.__setitem__(k, seen[k] + 1), st)
            for k, st in (("batch", batch), ("single", single))]
    slot = D.DoorSlot(D.get(D.ORACLE_DOOR), D.UsdSessionDoors(batch, world=rung.doors), world=rung.doors)
    slot.reset()
    by_door = D.UsdSessionDoors(single, world=rung.doors)
    for d in ids[1:]:
        by_door.set_open(d, True)
    assert seen == {"batch": 1, "single": 2 * len(ids[1:])} and keys
    assert batch.GetSessionLayer().ExportToString() == single.GetSessionLayer().ExportToString()
    assert all(not batch.GetPrimAtPath(d).IsActive() for d in ids[1:]) and batch.GetPrimAtPath(ids[0]).IsActive()
    slot.reset()
    assert seen["batch"] == 1 and slot.opener.scans == 0                # a second reset: nothing written, no scan
    slot.opener.set_states([], ids[1:3])
    assert seen["batch"] == 2 and batch.GetPrimAtPath(ids[1]).IsActive() and ids[1] not in slot.opener.open_now
    slot.reset()
    assert seen["batch"] == 3 and not batch.GetPrimAtPath(ids[1]).IsActive()


# ----- the backend flag ------------------------------------------------------------------------------------------------
def check(tmp_path, backend, body, doc):
    from mapnav_eval.sim import followers
    path = tmp_path / "w.json"
    path.write_text(json.dumps(doc))
    return server.check_capabilities(backends.get(backend), body, followers.FollowerConfig.from_args(None, None, False),
                                     str(path))


def test_a_world_with_doors_needs_world_doors_which_the_cpu_carrier_bodies_have_and_isaac51_once_measured(tmp_path):
    """The server asks the backend for ``world_doors`` before anything starts: the CPU carrier bodies have it, the
    Go2's CPU stand-in not; isaac51 has it only once its GPU check is recorded (``capabilities.MEASURED_ON_GPU``, its
    one line; not yet: docs/KNOWN_GAPS.md), and refuses a doors world until then."""
    from mapnav_eval.sim.capabilities import MEASURED_ON_GPU
    for body in backends.CARRIER_BODIES:
        assert check(tmp_path, "kinematic", body, doors_world()).doors is not None
    on_gpu = ("isaac51", "world_doors") in MEASURED_ON_GPU
    assert backends.get("isaac51").capabilities.world_doors is on_gpu
    if on_gpu:
        assert check(tmp_path, "isaac51", "capsule", doors_world()).doors is not None
    for backend, body in (("kinematic", "go2"),) + ((("isaac51", "capsule"),) if not on_gpu else ()):
        with pytest.raises(SimRefusal) as e:
            check(tmp_path, backend, body, doors_world())
        assert e.value.code == MISSING_CAPABILITY and "world rung W1's doors needs world_doors" in e.value.problem
    plain = {k: v for k, v in doors_world(rung="W0").items() if k != "doors"}
    assert check(tmp_path, "isaac51", "capsule", plain).is_base
    every = doors_world(rung="W4", layers=[BOXES], stage=dict(T44))
    assert [list(n) for n, _ in W.capability_needs(W.from_document(every))] == [["world_stages"], ["world_events"],
                                                                               ["world_doors"]]


def test_a_kinematic_server_applies_a_world_s_door_states_and_the_method_reads_nothing_of_them(tmp_path):
    from mapnav_eval.score import EvalChannel
    from mapnav_eval.sim import launch_server
    from mapnav_eval.testing import point_sim_config
    files = {"boxworld.json": doors_box_world().spec(), "w.json": doors_world(),
             "starts.json": {"s0": {"x": 0.0, "y": 0.0, "yaw_deg": 0.0}}, "cfg.json": point_sim_config()}
    for name, doc in files.items():
        (tmp_path / name).write_text(json.dumps(doc))
    h = launch_server(["--backend", "kinematic", "--body", "capsule", "--kinematic-world", str(tmp_path / "boxworld.json"),
                       "--world", str(tmp_path / "w.json"), "--start-table", str(tmp_path / "starts.json"),
                       "--config", str(tmp_path / "cfg.json"), "--runs-root", str(tmp_path / "runs"),
                       "--eval-dir", str(tmp_path / "eval")],
                      python=sys.executable, gpu_lock=None, log_path=str(tmp_path / "srv.log"), ready_timeout_s=60)
    try:
        c = h.client()
        c.reset("s0", seed=1, run_id="d1")
        walked = c.walk(5.0)
        found = EvalChannel(h).truth()
        info = c.info()
        c.close()
    finally:
        assert h.stop(30) == 0
    assert walked.ending == "done"                                      # through doorway a, open since the reset
    assert found["world"]["doors"] == {"open": 1, "shut": [B]} == found["doors"]["world"]
    run = json.loads((tmp_path / "runs" / "d1" / "run.json").read_text())
    assert "world" not in run["session"]["doors"] and B not in json.dumps(run) and B not in json.dumps(info)
