"""The stage truth's extraction (``mapnav_eval.stage_truth.extract``, P26) on small USD stages built here with USD's
own library (usd-core, the ``stage`` extra, in the dev group): exactly the colliders PhysX would use go into the
geometry product (a render-only mesh and a disabled collider do not; an invisible, a guide and an instanced collider
do), each mesh approximation makes its solid, and a stage the truth cannot read is refused. Then the truth over the
extracted product: a corridor closed only by a mesh with no collider is open."""
import json

import numpy as np
import pytest

from mapnav_eval.stage_truth import extract as X
from mapnav_eval.stage_truth import geometry as G
from mapnav_eval.stage_truth import query as Q

CARRIER = {"radius_m": 0.15, "height_m": 0.45, "max_step_up_m": 0.35, "max_step_down_m": 0.345,
           "max_slope_deg": 50.0, "clearance_m": 0.01}
REGION, BAND = (0.0, 8.0, 0.0, 6.0), (-0.5, 3.0)


def test_the_suite_environment_has_usd_core():
    """The suite builds real stages; a checkout synced without the dev group fails here, never skips."""
    from pxr import Usd
    assert Usd.GetVersion() >= (0, 25, 5)


def _stage(path, units=1.0, up="Z"):
    from pxr import Usd, UsdGeom
    st = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(st, units)
    UsdGeom.SetStageUpAxis(st, up)
    UsdGeom.Xform.Define(st, "/World")
    return st


def _box(st, path, lo, hi, collide=True, enabled=True):
    """A Mesh box (lo..hi), with CollisionAPI unless ``collide`` is False."""
    from pxr import UsdGeom, UsdPhysics
    tri = G.box_triangles(lo, hi)
    mesh = UsdGeom.Mesh.Define(st, path)
    mesh.CreatePointsAttr([tuple(map(float, p)) for p in tri.reshape(-1, 3)])
    mesh.CreateFaceVertexCountsAttr([3] * len(tri))
    mesh.CreateFaceVertexIndicesAttr(list(range(3 * len(tri))))
    if collide:
        api = UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        if not enabled:
            api.CreateCollisionEnabledAttr(False)
    return mesh


def _floor(st):
    from pxr import UsdGeom, UsdPhysics
    cube = UsdGeom.Cube.Define(st, "/World/floor")
    cube.CreateSizeAttr(1.0)
    UsdGeom.XformCommonAPI(cube).SetTranslate((4.0, 3.0, -0.1))
    UsdGeom.XformCommonAPI(cube).SetScale((8.0, 6.0, 0.2))     # top at z 0
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())


def _corridor_stage(tmp_path, closer):
    """A floor, a wall across it at x 4 with a 1 m door at y 2.5-3.5, and ``closer`` filling the door."""
    st = _stage(tmp_path / "s.usda")
    _floor(st)
    _box(st, "/World/wall_a", (4.0, 0.0, 0.0), (4.3, 2.5, 2.5))
    _box(st, "/World/wall_b", (4.0, 3.5, 0.0), (4.3, 6.0, 2.5))
    closer(st)
    st.GetRootLayer().Save()
    return tmp_path / "s.usda"


def _door_open(path) -> bool:
    p = X.extract(path, REGION, BAND, identity=False)
    return Q.truth(p, CARRIER, [1.0, 3.0], {"point": [7.0, 3.0], "radius_m": 0.0}, with_path=False)["reachable"]


def test_a_door_closed_by_a_collider_is_closed(tmp_path):
    assert not _door_open(_corridor_stage(tmp_path, lambda st: _box(st, "/World/leaf", (4.0, 2.5, 0), (4.3, 3.5, 2.2))))


def test_a_door_closed_only_by_a_mesh_with_no_collider_is_open(tmp_path):
    path = _corridor_stage(tmp_path, lambda st: _box(st, "/World/glass", (4.0, 2.5, 0), (4.3, 3.5, 2.2),
                                                     collide=False))
    assert _door_open(path)
    p = X.extract(path, REGION, BAND, identity=False)
    assert p.provenance["excluded"]["no_collision_api"] == 1
    assert p.provenance["excluded_examples"]["no_collision_api"] == ["/World/glass"]


def _labelled(st, path, label, legacy=False):
    """An Xform element carrying a class label (USD semantics' LabelsAPI, or the older Isaac semantics API)."""
    from pxr import Sdf, UsdGeom
    x = UsdGeom.Xform.Define(st, path).GetPrim()
    if legacy:
        x.CreateAttribute("semantic:Semantics_ab12:params:semanticType", Sdf.ValueTypeNames.String).Set("class")
        x.CreateAttribute("semantic:Semantics_ab12:params:semanticData", Sdf.ValueTypeNames.String).Set(label)
    else:
        x.CreateAttribute("semantics:labels:class", Sdf.ValueTypeNames.TokenArray).Set([label])
    return x


def test_a_census_element_with_no_collider_is_an_obstacle_and_counted_per_class(tmp_path):
    """The obstacle census (owner, 2026-11-09): a window (IfcWindow) with no collider closes the door in the truth,
    though PhysX would let a body through; physics alone (``census={}``) leaves the door open."""
    def closer(st):
        _labelled(st, "/World/win", "IfcWindow")
        _box(st, "/World/win/glass", (4.0, 2.5, 0), (4.3, 3.5, 2.2), collide=False)
    path = _corridor_stage(tmp_path, closer)
    assert not _door_open(path)
    p = X.extract(path, REGION, BAND, identity=False)
    cen = p.provenance["census"]
    assert cen["elements_added"] == {"windows": 1} and cen["shapes_added"] == {"windows": 1}
    assert cen["disagrees_with_physics"] and [o["census"] for o in p.owners if "census" in o] == ["windows"]
    phys = X.extract(path, REGION, BAND, identity=False, census={})
    assert Q.truth(phys, CARRIER, [1.0, 3.0], {"point": [7.0, 3.0], "radius_m": 0.0})["reachable"]
    assert phys.provenance["excluded"]["no_collision_api"] == 1


def test_the_census_reads_the_older_semantics_too_and_ignores_classes_it_does_not_declare(tmp_path):
    def closer(st):
        _labelled(st, "/World/worker", "person", legacy=True)
        _box(st, "/World/worker/body", (4.0, 2.5, 0), (4.3, 3.5, 1.8), collide=False)
    (tmp_path / "a").mkdir()
    assert not _door_open(_corridor_stage(tmp_path / "a", closer))

    def plant(st):
        _labelled(st, "/World/plant", "pot_plant")
        _box(st, "/World/plant/leaves", (4.0, 2.5, 0), (4.3, 3.5, 1.8), collide=False)
    (tmp_path / "b").mkdir()
    assert _door_open(_corridor_stage(tmp_path / "b", plant))


def test_a_census_element_with_its_own_collider_collides_through_it_alone(tmp_path):
    """A worker whose collision proxy (purpose guide, as the corpus's guardrails and lifts have) covers half the door:
    its render meshes are not added, so the other half stays open; the proxy itself collides."""
    from pxr import UsdGeom

    def closer(st):
        _labelled(st, "/World/worker", "person")
        _box(st, "/World/worker/visual", (4.0, 2.5, 0), (4.3, 3.5, 1.8), collide=False)
        proxy = _box(st, "/World/worker/collision_proxy", (4.0, 2.5, 0), (4.3, 2.9, 1.8))
        UsdGeom.Imageable(proxy).CreatePurposeAttr("guide")
    path = _corridor_stage(tmp_path, closer)
    p = X.extract(path, REGION, BAND, identity=False)
    assert p.provenance["census"]["elements_added"] == {}
    assert p.provenance["census"]["elements_with_own_collider"] == {"workers": 1}
    assert p.provenance["counts"]["guide_in"] == 1
    assert _door_open(path)                                      # 0.6 m of the door left beside the proxy


def test_a_door_closed_by_a_disabled_collider_is_open(tmp_path):
    path = _corridor_stage(tmp_path, lambda st: _box(st, "/World/leaf", (4.0, 2.5, 0), (4.3, 3.5, 2.2), enabled=False))
    assert _door_open(path)
    assert X.extract(path, REGION, BAND, identity=False).provenance["excluded"]["collision_disabled"] == 1


def test_an_inactive_collider_is_not_part_of_the_stage(tmp_path):
    def closer(st):
        _box(st, "/World/leaf", (4.0, 2.5, 0), (4.3, 3.5, 2.2)).GetPrim().SetActive(False)
    assert _door_open(_corridor_stage(tmp_path, closer))


def test_invisible_and_guide_colliders_still_collide(tmp_path):
    from pxr import UsdGeom

    def closer(st):
        m = _box(st, "/World/proxy", (4.0, 2.5, 0), (4.3, 3.0, 2.2))
        UsdGeom.Imageable(m).MakeInvisible()
        g = _box(st, "/World/guide", (4.0, 3.0, 0), (4.3, 3.5, 2.2))
        UsdGeom.Imageable(g).CreatePurposeAttr("guide")
    path = _corridor_stage(tmp_path, closer)
    assert not _door_open(path)
    counts = X.extract(path, REGION, BAND, identity=False).provenance["counts"]
    assert counts["invisible_in"] == 1 and counts["guide_in"] == 1


def test_an_instanced_collider_is_a_collider(tmp_path):
    from pxr import Sdf, Usd, UsdGeom
    proto = _stage(tmp_path / "leaf.usda")
    _box(proto, "/World/leaf", (0, 0, 0), (0.3, 1.0, 2.2))
    proto.SetDefaultPrim(proto.GetPrimAtPath("/World"))
    proto.GetRootLayer().Save()

    def closer(st):
        ref = UsdGeom.Xform.Define(st, "/World/door")
        ref.GetPrim().GetReferences().AddReference("leaf.usda")
        UsdGeom.XformCommonAPI(ref).SetTranslate((4.0, 2.5, 0.0))
        ref.GetPrim().SetInstanceable(True)
    path = _corridor_stage(tmp_path, closer)
    p = X.extract(path, REGION, BAND, identity=False)
    assert p.provenance["counts"]["instance_proxies_in"] == 1
    assert not _door_open(path)


def test_a_convex_hull_approximation_fills_the_meshs_hollow(tmp_path):
    from pxr import UsdPhysics

    def u_shape(st, approx):
        # a U of three boxes open to -x; its hull closes the door the U stands in
        m1 = _box(st, "/World/u", (4.0, 2.5, 0.0), (4.3, 2.6, 2.2))
        pts = list(m1.GetPointsAttr().Get())
        extra = G.box_triangles((4.0, 3.4, 0.0), (4.3, 3.5, 2.2)).reshape(-1, 3)
        pts += [tuple(map(float, p)) for p in extra]
        m1.GetPointsAttr().Set(pts)
        m1.GetFaceVertexCountsAttr().Set([3] * (len(pts) // 3))
        m1.GetFaceVertexIndicesAttr().Set(list(range(len(pts))))
        api = UsdPhysics.MeshCollisionAPI.Apply(m1.GetPrim())
        api.CreateApproximationAttr(approx)
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    assert _door_open(_corridor_stage(tmp_path / "a", lambda st: u_shape(st, "none")))
    assert not _door_open(_corridor_stage(tmp_path / "b", lambda st: u_shape(st, "convexHull")))


def test_analytic_shapes_are_read_with_their_transforms(tmp_path):
    from pxr import UsdGeom, UsdPhysics
    st = _stage(tmp_path / "s.usda")
    cyl = UsdGeom.Cylinder.Define(st, "/World/post")
    cyl.CreateRadiusAttr(0.25)
    cyl.CreateHeightAttr(2.0)
    cyl.CreateAxisAttr("Z")
    UsdGeom.XformCommonAPI(cyl).SetTranslate((3.0, 2.0, 1.0))
    UsdPhysics.CollisionAPI.Apply(cyl.GetPrim())
    st.GetRootLayer().Save()
    p = X.extract(tmp_path / "s.usda", REGION, BAND, identity=False)
    lo, hi = p.triangles.reshape(-1, 3).min(axis=0), p.triangles.reshape(-1, 3).max(axis=0)
    assert lo == pytest.approx([2.75, 1.75, 0.0], abs=0.01) and hi == pytest.approx([3.25, 2.25, 2.0], abs=0.01)
    assert p.owners[0]["approximation"] == "cylinder"


def test_a_stage_not_in_metres_or_not_z_up_is_refused(tmp_path):
    st = _stage(tmp_path / "cm.usda", units=0.01)
    st.GetRootLayer().Save()
    with pytest.raises(X.ExtractError, match="STAGE_TRUTH_REFUSED: .*metres, z up"):
        X.extract(tmp_path / "cm.usda", REGION, BAND, identity=False)
    st = _stage(tmp_path / "y.usda", up="Y")
    st.GetRootLayer().Save()
    with pytest.raises(X.ExtractError, match="metres, z up"):
        X.extract(tmp_path / "y.usda", REGION, BAND, identity=False)


def test_a_collider_under_a_point_instancer_is_refused(tmp_path):
    from pxr import UsdGeom
    st = _stage(tmp_path / "s.usda")
    UsdGeom.PointInstancer.Define(st, "/World/inst")
    _box(st, "/World/inst/proto", (0, 0, 0), (1, 1, 1))
    st.GetRootLayer().Save()
    with pytest.raises(X.ExtractError, match="PointInstancer"):
        X.extract(tmp_path / "s.usda", REGION, BAND, identity=False)


def test_an_unknown_mesh_approximation_is_refused(tmp_path):
    from pxr import UsdPhysics
    st = _stage(tmp_path / "s.usda")
    m = _box(st, "/World/m", (1, 1, 0), (2, 2, 1))
    UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr("someNewApproximation")
    st.GetRootLayer().Save()
    with pytest.raises(X.ExtractError, match="approximation 'someNewApproximation'"):
        X.extract(tmp_path / "s.usda", REGION, BAND, identity=False)


def test_the_product_is_pinned_by_the_stage_the_extractor_and_pxr(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    path = _corridor_stage(tmp_path, lambda st: None)
    out = tmp_path / "g.npz"
    assert X.main(["--stage", str(path), "--region", *map(str, REGION), "--band", *map(str, BAND),
                   "--out", str(out)]) == 0
    p = G.load(out)
    prov = p.provenance
    assert len(prov["stage"]["stage_sha256"]) == 64 and prov["extractor"]["sha256"] == X.extractor_sha256()
    assert prov["pxr_version"].startswith("0.") and prov["region_xy"] == list(REGION) and prov["band_z"] == list(BAND)
    again = X.extract(path, REGION, BAND)
    assert again.digest == p.digest                              # the same stage gives the same product
    path.write_text(path.read_text().replace("(4.3, 2.5, 2.5)", "(4.3, 2.5, 2.4)"))
    assert X.extract(path, REGION, BAND).provenance["stage"]["stage_sha256"] != prov["stage"]["stage_sha256"]


# ------------------------------------------------------------------------------------------------ review fixes (P26)
def _u_mesh(st, path, approx=None, xform=None):
    """A U of two posts (y 2.5-2.6 and 3.4-3.5) in the door, one mesh; its hull or box closes the door, its triangles
    do not."""
    from pxr import UsdPhysics
    m = _box(st, path, (4.0, 2.5, 0.0), (4.3, 2.6, 2.2))
    pts = list(m.GetPointsAttr().Get())
    pts += [tuple(map(float, p)) for p in G.box_triangles((4.0, 3.4, 0.0), (4.3, 3.5, 2.2)).reshape(-1, 3)]
    m.GetPointsAttr().Set(pts)
    m.GetFaceVertexCountsAttr().Set([3] * (len(pts) // 3))
    m.GetFaceVertexIndicesAttr().Set(list(range(len(pts))))
    if approx:
        UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr(approx)
    return m


@pytest.mark.parametrize("approx,closed", [("convexDecomposition", False), ("meshSimplification", False),
                                           ("sdf", False), ("boundingCube", True), ("convexHull", True)])
def test_each_mesh_approximation_makes_its_solid(tmp_path, approx, closed):
    path = _corridor_stage(tmp_path, lambda st: _u_mesh(st, "/World/u", approx))
    assert _door_open(path) is (not closed)
    assert X.extract(path, REGION, BAND, identity=False).owners[-1]["approximation"] == approx


def test_a_bounding_sphere_is_the_sphere_around_the_meshs_points(tmp_path):
    from pxr import UsdPhysics
    st = _stage(tmp_path / "s.usda")
    m = _box(st, "/World/m", (1.0, 1.0, 0.0), (2.0, 3.0, 1.0))
    UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr("boundingSphere")
    st.GetRootLayer().Save()
    pts = X.extract(tmp_path / "s.usda", REGION, (-2.0, 3.0), identity=False).triangles.reshape(-1, 3)
    r = np.linalg.norm([1.0, 2.0, 1.0]) / 2
    assert (pts.max(axis=0) - pts.min(axis=0)) == pytest.approx([2 * r] * 3, rel=0.02)
    assert (pts.max(axis=0) + pts.min(axis=0)) / 2 == pytest.approx([1.5, 2.0, 0.5], abs=1e-3)


def test_capsules_cones_and_planes_are_read_with_their_placement(tmp_path):
    from pxr import UsdGeom, UsdPhysics
    st = _stage(tmp_path / "s.usda")
    cap = UsdGeom.Capsule.Define(st, "/World/cap")
    cap.CreateRadiusAttr(0.2)
    cap.CreateHeightAttr(1.0)
    cap.CreateAxisAttr("X")
    UsdGeom.XformCommonAPI(cap).SetTranslate((3.0, 1.0, 0.5))
    UsdGeom.XformCommonAPI(cap).SetScale((2.0, 1.0, 1.0))      # along its axis: a longer capsule, still round
    cone = UsdGeom.Cone.Define(st, "/World/cone")
    cone.CreateRadiusAttr(0.3)
    cone.CreateHeightAttr(0.6)
    UsdGeom.XformCommonAPI(cone).SetTranslate((6.0, 4.0, 0.3))
    plane = UsdGeom.Plane.Define(st, "/World/ground")
    UsdGeom.XformCommonAPI(plane).SetTranslate((0.0, 0.0, 0.25))
    for p in (cap, cone, plane):
        UsdPhysics.CollisionAPI.Apply(p.GetPrim())
    st.GetRootLayer().Save()
    prod = X.extract(tmp_path / "s.usda", REGION, BAND, identity=False)
    by = {o["path"]: np.flatnonzero(prod.owner == k) for k, o in enumerate(prod.owners)}
    c = prod.triangles[by["/World/cap"]].reshape(-1, 3)
    assert c.min(axis=0) == pytest.approx([3.0 - 1.0 - 0.2, 0.8, 0.3], abs=0.01)   # length 2 x 1.0 + caps of 0.2
    assert c.max(axis=0) == pytest.approx([3.0 + 1.0 + 0.2, 1.2, 0.7], abs=0.01)
    k = prod.triangles[by["/World/cone"]].reshape(-1, 3)
    assert k.min(axis=0)[2] == pytest.approx(0.0, abs=1e-6) and k.max(axis=0)[2] == pytest.approx(0.6, abs=1e-6)
    g = prod.triangles[by["/World/ground"]].reshape(-1, 3)
    assert np.allclose(g[:, 2], 0.25) and g[:, 0].min() == REGION[0] and g[:, 1].max() == REGION[3]


def test_an_unevenly_scaled_round_shape_takes_its_largest_scale_and_a_plane_facing_down_is_refused(tmp_path):
    from pxr import UsdGeom, UsdPhysics
    st = _stage(tmp_path / "s.usda")
    sph = UsdGeom.Sphere.Define(st, "/World/egg")
    sph.CreateRadiusAttr(0.5)
    UsdGeom.XformCommonAPI(sph).SetTranslate((3.0, 3.0, 1.0))
    UsdGeom.XformCommonAPI(sph).SetScale((1.0, 2.0, 1.0))
    UsdPhysics.CollisionAPI.Apply(sph.GetPrim())
    st.GetRootLayer().Save()
    p = X.extract(tmp_path / "s.usda", REGION, BAND, identity=False)
    ext = p.triangles.reshape(-1, 3).max(axis=0) - p.triangles.reshape(-1, 3).min(axis=0)
    assert ext == pytest.approx([2.0, 2.0, 2.0], rel=0.02)              # round, radius 0.5 x 2
    assert p.provenance["uneven_round_shapes"] == 1 and p.provenance["uneven_round_examples"][0][0] == "/World/egg"
    st = _stage(tmp_path / "p.usda")
    plane = UsdGeom.Plane.Define(st, "/World/ceiling")
    UsdGeom.XformCommonAPI(plane).SetRotate((180.0, 0.0, 0.0))
    UsdPhysics.CollisionAPI.Apply(plane.GetPrim())
    st.GetRootLayer().Save()
    with pytest.raises(X.ExtractError, match="must face straight up"):
        X.extract(tmp_path / "p.usda", REGION, BAND, identity=False)


def test_a_time_sampled_collider_is_refused(tmp_path):
    from pxr import UsdGeom
    st = _stage(tmp_path / "s.usda")
    m = _box(st, "/World/m", (1, 1, 0), (2, 2, 1))
    op = UsdGeom.Xformable(m).AddTranslateOp()
    op.Set((0.0, 0.0, 0.0), 0.0)
    op.Set((1.0, 0.0, 0.0), 10.0)
    st.GetRootLayer().Save()
    with pytest.raises(X.ExtractError, match="time-sampled"):
        X.extract(tmp_path / "s.usda", REGION, BAND, identity=False)


def test_a_triangle_mesh_on_a_dynamic_body_is_its_hull_and_on_a_kinematic_one_its_triangles(tmp_path):
    from pxr import UsdPhysics

    def body(kinematic):
        def closer(st):
            m = _u_mesh(st, "/World/u")
            rb = UsdPhysics.RigidBodyAPI.Apply(m.GetPrim())
            if kinematic:
                rb.CreateKinematicEnabledAttr(True)
        return closer
    (tmp_path / "d").mkdir()
    (tmp_path / "k").mkdir()
    dyn = _corridor_stage(tmp_path / "d", body(False))
    assert not _door_open(dyn)
    assert X.extract(dyn, REGION, BAND, identity=False).owners[-1]["approximation"].startswith("convexHull")
    assert _door_open(_corridor_stage(tmp_path / "k", body(True)))


def test_a_stage_with_a_layer_that_does_not_resolve_is_refused(tmp_path):
    from pxr import UsdGeom
    st = _stage(tmp_path / "s.usda")
    UsdGeom.Xform.Define(st, "/World/missing").GetPrim().GetReferences().AddReference("gone.usda")
    st.GetRootLayer().Save()
    with pytest.raises(X.ExtractError, match="do not resolve"):
        X.extract(tmp_path / "s.usda", REGION, BAND, identity=False)


def test_a_collider_in_a_point_instancers_prototype_elsewhere_is_refused(tmp_path):
    from pxr import UsdGeom
    st = _stage(tmp_path / "s.usda")
    _box(st, "/World/protos/crate", (0, 0, 0), (1, 1, 1))       # its own place, outside the instancer
    inst = UsdGeom.PointInstancer.Define(st, "/World/inst")
    inst.CreatePrototypesRel().AddTarget("/World/protos/crate")
    inst.CreatePositionsAttr([(3.0, 3.0, 0.0), (5.0, 3.0, 0.0)])
    inst.CreateProtoIndicesAttr([0, 0])
    st.GetRootLayer().Save()
    with pytest.raises(X.ExtractError, match="PointInstancer"):
        X.extract(tmp_path / "s.usda", REGION, BAND, identity=False)


def test_a_census_element_whose_collider_is_disabled_is_an_obstacle(tmp_path):
    def closer(st):
        _labelled(st, "/World/win", "IfcWindow")
        _box(st, "/World/win/glass", (4.0, 2.5, 0), (4.3, 3.5, 2.2), enabled=False)
    path = _corridor_stage(tmp_path, closer)
    assert not _door_open(path)
    assert X.extract(path, REGION, BAND, identity=False).provenance["census"]["elements_added"] == {"windows": 1}


def test_every_class_label_of_an_element_is_read(tmp_path):
    from pxr import Sdf, UsdGeom

    def closer(st):
        x = UsdGeom.Xform.Define(st, "/World/el").GetPrim()
        x.CreateAttribute("semantics:labels:class", Sdf.ValueTypeNames.TokenArray).Set(["element", "IfcFurniture"])
        _box(st, "/World/el/body", (4.0, 2.5, 0), (4.3, 3.5, 1.0), collide=False)
    path = _corridor_stage(tmp_path, closer)
    assert X.extract(path, REGION, BAND, identity=False).provenance["census"]["elements_added"] == {"furniture": 1}


def _ifc(st, path, ifc_class, category):
    from pxr import Sdf, UsdGeom
    x = UsdGeom.Xform.Define(st, path).GetPrim()
    x.CreateAttribute("ifc:class", Sdf.ValueTypeNames.String).Set(ifc_class)
    x.CreateAttribute("ifc:category", Sdf.ValueTypeNames.String).Set(category)
    return x


def test_an_ifc_element_counts_by_its_category_and_a_class_that_is_no_physical_thing_never(tmp_path):
    """One census rule (``stage_truth.census``): an IfcBuildingElementProxy the model files under ``mep`` is MEP and
    closes the door; an IfcGrid filed under ``mep`` (sixty5 files 89 so) is drawing axes and never counts."""
    def proxy(st):
        _ifc(st, "/World/pump", "IfcBuildingElementProxy", "mep")
        _box(st, "/World/pump/body", (4.0, 2.5, 0), (4.3, 3.5, 1.0), collide=False)
    (tmp_path / "a").mkdir()
    path = _corridor_stage(tmp_path / "a", proxy)
    assert not _door_open(path)
    assert X.extract(path, REGION, BAND, identity=False).provenance["census"]["elements_added"] == {"mep": 1}

    def grid(st):
        _ifc(st, "/World/grid", "IfcGrid", "mep")
        _box(st, "/World/grid/axes", (4.0, 2.5, 0), (4.3, 3.5, 1.0), collide=False)
    (tmp_path / "b").mkdir()
    assert _door_open(_corridor_stage(tmp_path / "b", grid))


def test_the_truth_and_the_bim_stage_check_count_one_census(tmp_path):
    """The truth's census and the BIM stage check's (``scenes.bim_usd.check``) are one rule: on one stage they find the
    same elements per class, and the provenance names the rule's categories and non-physical classes."""
    from pxr import Usd
    from mapnav_eval.stage_truth import census as C

    def closer(st):
        _ifc(st, "/World/pump", "IfcBuildingElementProxy", "mep")
        _box(st, "/World/pump/body", (4.0, 2.5, 0), (4.3, 3.0, 1.0), collide=False)
        _ifc(st, "/World/grid", "IfcGrid", "mep")
        _box(st, "/World/grid/axes", (1.0, 1.0, 0), (1.2, 1.2, 1.0), collide=False)
        _labelled(st, "/World/win", "IfcWindow")
        _box(st, "/World/win/glass", (4.0, 3.0, 0), (4.3, 3.5, 2.2), collide=False)
    path = _corridor_stage(tmp_path, closer)
    p = X.extract(path, REGION, BAND, identity=False)
    stage = C.stage_census(Usd.Stage.Open(str(path)))
    assert {g: r["without_collider"] for g, r in stage.items() if r["without_collider"]} == \
        p.provenance["census"]["elements_added"] == {"mep": 1, "windows": 1}
    assert p.provenance["census"]["categories"] == {g: list(v) for g, v in C.CATEGORIES.items()}
    assert "IfcGrid" in p.provenance["census"]["not_physical"]
