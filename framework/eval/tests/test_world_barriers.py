"""A world's barriers (the ``barriers`` block of ``mapnav.world/1``, ``mapnav_eval.sim.world.WorldBarriers``): its form
and refusals; its identity (the slabs, never the rule's words; a world without a block unchanged); the W0 rule; one
shape for every side (``WorldSlab``: 8 corners, 12 triangles facing outward); the truth with the slabs solid
(``stage_truth``, ``plan_truth``); the Isaac stage's slabs on a pxr fixture stage (``sim.barriers``: session layer,
triangle-mesh collider, material, outside the robot's root, read back by the collider reader as the truth's
triangles) and their self-check; the world driver's check that the backend stands them; the backend flag
``world_barriers``; and what the method side reads of them: nothing."""
from __future__ import annotations

import dataclasses
import json
import math

import numpy as np
import pytest

from eval_support import small_config
from mapnav_eval.paths import REPO
from mapnav_eval.sim import backends, public, server
from mapnav_eval.sim import barriers as BR
from mapnav_eval.sim import world as W
from mapnav_eval.sim.capabilities import MISSING_CAPABILITY, SimRefusal
from mapnav_eval.stage_truth import geometry as G

# a slab in doorway a of test_world_doors' floor (the wall at x 4.0-4.3, doorway a at y 1-2, b at y 4-5): 0.2 m thick
# down the wall's middle, from y 0.7 to 2.3 (0.3 m into the wall each side), 2.5 m tall, its base 5 cm under the floor
SLAB_A = {"id": "slab_a", "ends": [[4.15, 0.7, -0.05], [4.15, 2.3, -0.05]], "thickness_m": 0.2, "height_m": 2.5}
SLAB_B = {"id": "slab_b", "ends": [[4.15, 3.7, -0.05], [4.15, 5.3, -0.05]], "thickness_m": 0.2, "height_m": 2.5}


def barriers_world(rung="W1", slabs=(SLAB_A,), **more):
    """A ``mapnav.world/1`` document that stands ``slabs`` for the whole trip."""
    doc = {"schema": "mapnav.world/1", "rung": rung, "summary": "a corridor closed by a slab for the trip",
           "layers": [], "events": [],
           "barriers": {"rule": "the trip's closure: one slab across the way", "slabs": [dict(s) for s in slabs]}}
    doc.update(more)
    return doc


# ----- the block ------------------------------------------------------------------------------------------------------
def test_a_barriers_block_parses_into_the_rung_s_slabs():
    rung = W.from_document(barriers_world(slabs=(SLAB_B, SLAB_A)))
    assert isinstance(rung.barriers, W.WorldBarriers) and not rung.is_base and rung.doors is None
    assert [s.id for s in rung.barriers.slabs] == ["slab_b", "slab_a"]
    a = rung.barriers.slabs[1]
    assert a.ends == ((4.15, 0.7, -0.05), (4.15, 2.3, -0.05)) and a.thickness_m == 0.2 and a.height_m == 2.5
    assert a.length_m == pytest.approx(1.6)
    assert rung.barriers.record() == {"slabs": 2, "ids": ["slab_a", "slab_b"], "sha256": rung.barriers.sha256}
    with pytest.raises(dataclasses.FrozenInstanceError):
        rung.barriers.rule = "other"
    assert [list(n) for n, _ in W.capability_needs(rung)] == [["world_barriers"]]


@pytest.mark.parametrize("change, problem", [
    (lambda b: b.pop("rule"), "barriers: missing ['rule']"),
    (lambda b: b.update(colour=1), "unknown ['colour']"),
    (lambda b: b.update(rule=" "), "barriers.rule must be a non-empty string"),
    (lambda b: b.update(slabs=[]), "must hold at least one slab"),
    (lambda b: b.update(slabs={"a": 1}), "barriers.slabs must be a list"),
    (lambda b: b["slabs"][0].pop("height_m"), "missing ['height_m']"),
    (lambda b: b["slabs"][0].update(look="red"), "unknown ['look']"),
    (lambda b: b["slabs"][0].update(id="1a"), "must be an identifier"),
    (lambda b: b["slabs"][0].update(id="a b"), "must be an identifier"),
    (lambda b: b["slabs"][0].update(id=""), "must be an identifier"),
    (lambda b: b["slabs"].append(dict(SLAB_B, id="slab_a")), "slab 'slab_a' is named twice"),
    (lambda b: b["slabs"][0].update(ends=[[0, 0, 0]]), "must be two points [x, y, z], not 1"),
    (lambda b: b["slabs"][0].update(ends=[[0, 0], [1, 1]]), "ends[0] must be [x, y, z]"),
    (lambda b: b["slabs"][0].update(ends=[[0, 0, 0], [1, "a", 0]]), "ends[1][1] must be a finite number"),
    (lambda b: b["slabs"][0].update(ends=[[0, 0, 0], [1, float("nan"), 0]]), "must be a finite number"),
    (lambda b: b["slabs"][0].update(ends=[[0, 0, 0], [0.05, 0, 1]]), "less than 0.1 m"),
    (lambda b: b["slabs"][0].update(thickness_m=0.01), "thickness_m must lie in [0.05, 1.0] m"),
    (lambda b: b["slabs"][0].update(thickness_m=1.5), "thickness_m must lie in [0.05, 1.0] m"),
    (lambda b: b["slabs"][0].update(thickness_m=True), "thickness_m must be a finite number"),
    (lambda b: b["slabs"][0].update(height_m=0.5), "height_m must be at least 1.0 m"),
])
def test_a_bad_barriers_block_is_refused_with_its_problem(change, problem):
    doc = barriers_world()
    change(doc["barriers"])
    with pytest.raises(SimRefusal) as e:
        W.from_document(doc)
    assert e.value.code == W.BAD_RUNG and problem in e.value.problem


# ----- identity -------------------------------------------------------------------------------------------------------
def test_a_world_without_a_barriers_block_keeps_its_identity():
    """Every committed world file keeps the identity it had before barriers blocks (as before doors blocks)."""
    from test_world_doors import COMMITTED
    for rel, sha in COMMITTED.items():
        assert W.load(REPO / rel).sha256 == sha, rel
    assert W.BASE_SHA256 == "f639cad94d4a9d414e588363304bb777dcf15f7f4ee182557205fcbf85e4e9ed"


def test_the_identity_covers_the_slabs_sorted_by_id_their_numbers_as_floats_never_the_rule():
    def sha(doc):
        return W.from_document(doc).sha256
    base = barriers_world(slabs=(SLAB_A, SLAB_B))
    worded = barriers_world(slabs=(SLAB_A, SLAB_B))
    worded["barriers"]["rule"] = "other words for the same slabs"
    swapped = barriers_world(slabs=(SLAB_B, SLAB_A))
    ints = barriers_world(slabs=(dict(SLAB_A, height_m=3), SLAB_B))
    floats = barriers_world(slabs=(dict(SLAB_A, height_m=3.0), SLAB_B))
    assert sha(worded) == sha(base) == sha(swapped)
    assert sha(ints) == sha(floats) != sha(base)
    moved = barriers_world(slabs=(dict(SLAB_A, ends=[[4.15, 0.7, -0.05], [4.15, 2.31, -0.05]]), SLAB_B))
    thicker = barriers_world(slabs=(dict(SLAB_A, thickness_m=0.25), SLAB_B))
    renamed = barriers_world(slabs=(dict(SLAB_A, id="slab_c"), SLAB_B))
    assert len({sha(base), sha(moved), sha(thicker), sha(renamed), W.BASE_SHA256}) == 5
    a = W.from_document(base).barriers
    assert a.sha256 == W.from_document(swapped).barriers.sha256 != W.from_document(moved).barriers.sha256


@pytest.mark.parametrize("rung, stage, words", [
    ("W1", None, None),                                                  # a slab: an edit of W0 above it
    ("W3", None, None),
    ("W0", None, "W0 is the area as mapped"),
    ("W3", "plated", None),                                              # on a W0 stage under an overlay too
    ("W0", "plated", "W0 is the area as mapped"),
])
def test_a_barriers_block_makes_the_world_an_edit_of_w0(rung, stage, words):
    from test_world_doors import PLATED_W0
    doc = barriers_world(rung=rung, **({"stage": dict(PLATED_W0)} if stage else {}))
    if words is None:
        found = W.from_document(doc)
        assert found.rung == rung and not found.is_base and found.sha256 != W.BASE_SHA256
    else:
        with pytest.raises(SimRefusal, match=words):
            W.from_document(doc)


# ----- one shape ------------------------------------------------------------------------------------------------------
def test_a_slab_is_8_corners_and_12_triangles_facing_outward_the_same_for_truth_and_stage():
    sloped = W.WorldSlab("s", ((-5.186, 45.852, -0.05), (-1.37, 47.092, 0.40)), 0.2, 2.5)
    for slab in (W.from_document(barriers_world()).barriers.slabs[0], sloped):
        tri, corners, faces = slab.triangles(), slab.corners(), W.slab_faces()
        assert tri.shape == (12, 3, 3) and corners.shape == (8, 3) and len(faces) == 12
        assert np.allclose(tri, corners[np.array(faces)])
        middle = corners.mean(axis=0)
        for t in tri:                                                    # every face turns away from the middle
            assert np.dot(np.cross(t[1] - t[0], t[2] - t[0]), t.mean(axis=0) - middle) > 0
        (ax, ay, az), (bx, by, bz) = slab.ends
        bottom = corners[[0, 2, 4, 6]]
        assert sorted(np.round(bottom[:, 2], 6)) == sorted([round(az, 6)] * 2 + [round(bz, 6)] * 2)
        assert np.allclose(corners[[1, 3, 5, 7], 2] - corners[[0, 2, 4, 6], 2], slab.height_m)
        across = corners[2] - corners[0]                                 # one end's two sides: the thickness, level
        assert np.hypot(*across[:2]) == pytest.approx(slab.thickness_m) and across[2] == pytest.approx(0.0)
        assert np.dot(across[:2], (bx - ax, by - ay)) == pytest.approx(0.0, abs=1e-9)
    a = W.from_document(barriers_world()).barriers.slabs[0]
    assert a.distance_xy(4.15, 1.5) == 0.0 and a.distance_xy(3.55, 1.5) == pytest.approx(0.5)
    assert a.distance_xy(4.15, 3.3) == pytest.approx(1.0) and a.top_z_min() == pytest.approx(2.45)


# ----- the truth: a slab is solid -------------------------------------------------------------------------------------
def test_a_slab_across_a_doorway_lengthens_l_star_and_two_cut_the_goal_off_on_a_stage():
    from test_world_doors import CARRIER, GOAL, START
    open_both = W.stage_truth(W.base_rung(), G.from_boxes(_walls(), REGION, band=BAND), CARRIER, START, GOAL)
    one = W.stage_truth(W.from_document(barriers_world()), G.from_boxes(_walls(), REGION, band=BAND), CARRIER, START,
                        GOAL)
    assert open_both["reachable"] and one["reachable"]
    assert one["ref_length_m"] > open_both["ref_length_m"] + 2.0                # round by doorway b
    assert one["base_ref_length_m"] == pytest.approx(open_both["ref_length_m"])
    with pytest.raises(SimRefusal) as e:
        W.stage_truth(W.from_document(barriers_world(slabs=(SLAB_A, SLAB_B))), G.from_boxes(_walls(), REGION,
                      band=BAND), CARRIER, START, GOAL)
    assert e.value.code == W.UNREACHABLE
    cut = W.stage_truth(W.from_document(barriers_world(slabs=(SLAB_A, SLAB_B), goal_may_be_unreachable=True)),
                        G.from_boxes(_walls(), REGION, band=BAND), CARRIER, START, GOAL)
    assert cut["reachable"] is False and cut["ref_length_m"] is None


REGION, BAND = (0.0, 8.0, 0.0, 6.0), (-0.5, 3.0)


def _walls():
    """The floor of ``test_world_doors``: a wall at x 4.0-4.3 with doorways a (y 1-2) and b (y 4-5), no leaves."""
    from test_world_doors import WALLS
    return list(WALLS)


def test_a_slab_joins_the_product_as_one_owner_of_12_triangles_and_says_so():
    """The rung's slabs join a copy of the product (its owners ``rung/<W>/barrier/<id>``), the product as given named
    by ``geometry_sha256``; a box layer and a slab are measured together."""
    p = G.from_boxes(_walls(), REGION, band=BAND)
    from test_world_doors import BOXES, CARRIER, GOAL, START
    both = W.stage_truth(W.from_document(barriers_world(layers=[BOXES])), p, CARRIER, START, GOAL)
    alone = W.stage_truth(W.from_document(barriers_world()), p, CARRIER, START, GOAL)
    assert both["geometry_sha256"] == alone["geometry_sha256"] == p.digest
    assert both["ref_length_m"] >= alone["ref_length_m"] - 1e-6


def test_a_slab_is_solid_in_the_cpu_world_s_plan_truth():
    """``plan_truth`` (the CPU world's grid): a slab across the corridor between two walls cuts the straight way, its
    footprint by the body's radius, and a slab lower than the step is no solid."""
    walls = [(-1.0, 9.0, 1.9, 2.0, 0.0, 2.5), (-1.0, 9.0, -2.0, -1.9, 0.0, 2.5),       # a closed corridor:
             (-1.1, -1.0, -2.0, 2.0, 0.0, 2.5), (9.0, 9.1, -2.0, 2.0, 0.0, 2.5)]         # y -1.9 .. 1.9, x -1 .. 9
    start, goal = (0.0, 0.0), (8.0, 0.0)
    across = {"id": "x", "ends": [[4.0, -2.3, 0.0], [4.0, 2.3, 0.0]], "thickness_m": 0.2, "height_m": 2.0}
    short = dict(across, ends=[[4.0, -1.0, 0.0], [4.0, 2.3, 0.0]])                     # leaves 0.9 m open at y < -1
    low = dict(across, height_m=1.0, ends=[[4.0, -2.3, -0.9], [4.0, 2.3, -0.9]])      # its top at 0.1 m: a step
    free = W.plan_truth(W.base_rung(), walls, start, goal, radius_m=0.15)
    assert free["ref_length_m"] == pytest.approx(8.0, abs=0.3)
    with pytest.raises(SimRefusal):
        W.plan_truth(W.from_document(barriers_world(slabs=(across,))), walls, start, goal, radius_m=0.15)
    round_it = W.plan_truth(W.from_document(barriers_world(slabs=(short,))), walls, start, goal, radius_m=0.15)
    assert round_it["reachable"] and round_it["ref_length_m"] > free["ref_length_m"] + 0.5
    step = W.plan_truth(W.from_document(barriers_world(slabs=(low,))), walls, start, goal, radius_m=0.15)
    assert step["ref_length_m"] == pytest.approx(free["ref_length_m"])


# ----- the Isaac stage's slabs (pxr fixture stage, no Isaac) ----------------------------------------------------------
def _usd_stage(tmp_path):
    """A floor of a stage: the floor slab and the wall with its two doorways, each a mesh with a collider; the session
    layer its edit target, as the Isaac backend sets it."""
    from pxr import Usd, UsdGeom, UsdPhysics
    path = tmp_path / "floor.usda"
    st = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    UsdGeom.SetStageUpAxis(st, "Z")
    UsdGeom.Xform.Define(st, "/World")
    for k, (x0, x1, y0, y1, z0, z1) in enumerate([(0.0, 8.0, 0.0, 6.0, -0.2, 0.0)] + _walls()):
        tri = G.box_triangles((x0, y0, z0), (x1, y1, z1))
        mesh = UsdGeom.Mesh.Define(st, f"/World/part_{k}")
        mesh.CreatePointsAttr([tuple(map(float, p)) for p in tri.reshape(-1, 3)])
        mesh.CreateFaceVertexCountsAttr([3] * len(tri))
        mesh.CreateFaceVertexIndicesAttr(list(range(3 * len(tri))))
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    st.GetRootLayer().Save()
    stage = Usd.Stage.Open(str(path))
    stage.SetEditTarget(Usd.EditTarget(stage.GetSessionLayer()))
    return path, stage


def test_on_a_usd_stage_each_slab_is_a_triangle_mesh_collider_in_the_session_layer_outside_the_robot_s_root(tmp_path):
    from pxr import UsdGeom, UsdPhysics, UsdShade
    from mapnav_eval.sim.carrier.paint import is_paint
    from mapnav_eval.sim.isaac.backend import ROOT
    path, stage = _usd_stage(tmp_path)
    root_before = path.read_text()
    rung = W.from_document(barriers_world(slabs=(SLAB_A, SLAB_B)))
    done = BR.author(stage, rung.barriers)
    assert done["prims"] == [BR.ROOT_PATH + "/slab_a", BR.ROOT_PATH + "/slab_b"] and done["triangles"] == 24
    for slab, prim_path in zip(rung.barriers.slabs, done["prims"]):
        prim = stage.GetPrimAtPath(prim_path)
        assert prim.IsA(UsdGeom.Mesh) and not prim.IsA(UsdGeom.Cube) and not prim_path.startswith(ROOT)
        mesh = UsdGeom.Mesh(prim)
        points = np.array(mesh.GetPointsAttr().Get(), float)
        assert points.shape == (8, 3) and np.allclose(points, slab.corners(), atol=1e-5)
        assert list(mesh.GetFaceVertexCountsAttr().Get()) == [3] * 12
        assert np.array(mesh.GetFaceVertexIndicesAttr().Get()).reshape(12, 3).tolist() == [list(f) for f in
                                                                                         W.slab_faces()]
        assert prim.HasAPI(UsdPhysics.CollisionAPI)
        assert UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() == "none"
        bound = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
        assert str(bound.GetPath()) == BR.MATERIAL_PATH
        assert not is_paint((prim_path, BR.MATERIAL_PATH), points)                        # a solid, never paint
        assert stage.GetSessionLayer().GetPrimAtPath(prim_path) is not None             # authored in the session
        assert stage.GetRootLayer().GetPrimAtPath(prim_path) is None
    assert path.read_text() == root_before                                              # nothing saved to the stage


def test_the_collider_reader_reads_a_stage_s_slabs_back_as_the_truth_s_triangles(tmp_path):
    """One shape for every side: what the Isaac stage authors, the collider reader (``scenes.colliders``, the free
    floor's and the stage truth's source) reads back as ``WorldSlab.triangles``."""
    from mapnav_eval.scenes import colliders
    _, stage = _usd_stage(tmp_path)
    rung = W.from_document(barriers_world(slabs=(SLAB_A, SLAB_B)))
    BR.author(stage, rung.barriers)
    flat = tmp_path / "flat.usda"
    stage.Flatten().Export(str(flat))
    tri, owners, record = colliders.extract(flat, (-1.0, -1.0, 9.0, 7.0))
    paths = record["paths"]
    for slab in rung.barriers.slabs:
        k = paths.index(BR.prim_path(slab))
        got = np.asarray(tri)[np.asarray(owners) == k]
        assert got.shape == (12, 3, 3) and np.allclose(got, slab.triangles(), atol=1e-5)


class FakeHit:
    def __init__(self, distance, collider):
        self.distance, self.collider, self.normal = distance, collider, (1.0, 0.0, 0.0)


def to_faces_xy(slab, x, y):
    """The distance in the plane from (x, y) to the nearest side of the slab's footprint, inside it or not."""
    foot = np.asarray(slab.footprint(), float)
    p, best = np.array([x, y], float), math.inf
    for a, b in zip(foot, np.roll(foot, -1, axis=0)):
        t = np.clip(np.dot(p - a, b - a) / np.dot(b - a, b - a), 0.0, 1.0)
        best = min(best, float(np.linalg.norm(p - (a + t * (b - a)))))
    return best


class FakeQueries:
    """The point's queries over one slab, as PhysX answers them for a triangle mesh: an overlap reports it only where
    the sphere touches its faces (inside it, nothing), a sphere swept at a face meets it at the face (``wrong``: another
    collider in the way)."""

    def __init__(self, slab, wrong=None):
        self.slab, self.wrong = slab, wrong

    def overlap_sphere(self, center, radius):
        return [BR.prim_path(self.slab)] if to_faces_xy(self.slab, center[0], center[1]) < radius else []

    def sweep_sphere(self, center, radius, direction, distance):
        if self.wrong:
            return FakeHit(0.05, self.wrong)
        gap = self.slab.distance_xy(center[0], center[1]) - radius
        return FakeHit(gap, BR.prim_path(self.slab)) if gap <= distance else None


def test_the_self_check_meets_each_slab_at_both_faces_and_refuses_a_slab_it_does_not_meet():
    slab = W.from_document(barriers_world()).barriers.slabs[0]
    middle = slab.corners().mean(axis=0)
    assert FakeQueries(slab).overlap_sphere(middle, BR.CHECK_RADIUS_M) == []     # a mesh has no inside (GPU, 23 Nov)
    found = BR.self_check(FakeQueries(slab), W.WorldBarriers("r", (slab,)))
    assert found["ok"] and found["slabs"][0]["sweeps_m"] == [pytest.approx(BR.CHECK_OFF_M - BR.CHECK_RADIUS_M)] * 2
    with pytest.raises(RuntimeError, match="swept at the left face of slab slab_a finds"):
        BR.self_check(FakeQueries(slab, wrong="/World/lamp"), W.WorldBarriers("r", (slab,)))
    other = W.WorldSlab("elsewhere", ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)), 0.2, 2.0)
    with pytest.raises(RuntimeError, match="an overlap on the left face of slab elsewhere reports"):
        BR.self_check(FakeQueries(slab), W.WorldBarriers("r", (other,)))


# ----- the driver: the backend must stand them ------------------------------------------------------------------------
class Standing:
    """A backend's description as an Isaac backend gives it, standing ``sha`` (None: no barriers)."""

    def __init__(self, sha):
        self.sha = sha

    def describe(self):
        return {"backend": "fake"} | ({} if self.sha is None else {"barriers": {"sha256": self.sha, "slabs": 1}})


def test_the_world_driver_refuses_a_backend_that_does_not_stand_the_world_s_barriers():
    rung = W.from_document(barriers_world())
    for sha in (None, "0" * 64):
        with pytest.raises(SimRefusal) as e:
            W.WorldDriver(Standing(sha), rung)
        assert e.value.code == W.BAD_BARRIERS
    driver = W.WorldDriver(Standing(rung.barriers.sha256), rung)
    assert driver.world_record()["barriers"] == rung.barriers.record()
    assert driver.describe()["world"]["sha256"] == rung.sha256


def test_the_barriers_are_the_evaluation_side_s_record_and_never_the_method_s():
    rung = W.from_document(barriers_world())
    full = {"backend": "isaac_capsule", "barriers": {**rung.barriers.record(), "prims": ["/World/MapnavBarriers/a"]}}
    assert "barriers" not in public.description(full)
    assert "slab_a" not in json.dumps(public.description(full))


# ----- the flag -------------------------------------------------------------------------------------------------------
def check(tmp_path, backend, body, doc):
    from mapnav_eval.sim import followers
    path = tmp_path / "w.json"
    path.write_text(json.dumps(doc))
    return server.check_capabilities(backends.get(backend), body, followers.FollowerConfig.from_args(None, None, False),
                                     str(path))


def test_a_world_with_barriers_needs_world_barriers_which_isaac51_claims_only_once_measured_and_never_for_the_go2(
        tmp_path):
    """The server asks the backend for ``world_barriers`` before anything starts: no CPU world stands a slab; isaac51
    has it only once its GPU check is recorded (``capabilities.MEASURED_ON_GPU``), and on the carrier bodies only."""
    from mapnav_eval.sim.capabilities import MEASURED_ON_GPU
    on_gpu = ("isaac51", "world_barriers") in MEASURED_ON_GPU
    spec = backends.get("isaac51")
    assert spec.capabilities.world_barriers is on_gpu
    assert spec.capabilities_for("go2").world_barriers is False
    assert spec.capabilities_for("go2").world_doors is spec.capabilities.world_doors          # the Go2 keeps the rest
    refused = [("kinematic", "capsule"), ("kinematic", "go2"), ("isaac51", "go2")]
    if on_gpu:
        for body in backends.CARRIER_BODIES:
            assert check(tmp_path, "isaac51", body, barriers_world()).barriers is not None
    else:
        refused.append(("isaac51", "capsule"))
    for backend, body in refused:
        with pytest.raises(SimRefusal) as e:
            check(tmp_path, backend, body, barriers_world())
        assert e.value.code == MISSING_CAPABILITY and "world rung W1's barriers needs world_barriers" in e.value.problem


def test_an_isaac_body_is_given_its_world_s_barriers_and_a_world_without_them_builds_as_before():
    from mapnav_eval.sim import bodies
    rung = W.from_document(barriers_world())
    req = bodies.BodyRequest(backend="isaac", sim_config=small_config(), barriers=rung.barriers)
    assert bodies.barrier_kwargs(req) == {"barriers": rung.barriers}
    assert bodies.barrier_kwargs(dataclasses.replace(req, barriers=None)) == {}
