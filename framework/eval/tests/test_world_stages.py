"""Stage rungs (P26 part B, fw-26): a world rung may be a whole pinned stage, loaded as the run's stage; its truth is
its own stage's; W0 and Wn rows of an area's ladder pair by area and episode; the physics scene rule. Offline: a
non-BIM fixture stage proves the Isaac path (manifest, capability, loaded identity) without starting Isaac."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from mapnav_eval.provenance import loaded_identity, stage_identity
from mapnav_eval.score import pairing
from mapnav_eval.sim import backends, physics_scene, server, world
from mapnav_eval.sim.capabilities import SimRefusal
from mapnav_eval.stage_truth import geometry as G

SHA_A, SHA_B = "a" * 64, "b" * 64


def stage_doc(stage_sha=SHA_A, **over):
    pin = {"scene": "fixture:floor@t1", "area": "bimfxF1", "ladder": "construction", "rung": "t1",
           "root_sha256": SHA_B, "stage_sha256": stage_sha}
    pin.update(over)
    return {"schema": world.SCHEMA, "rung": "W1", "summary": "the floor's t1 snapshot", "layers": [], "events": [],
            "goal_may_be_unreachable": True, "stage": pin}


BOX_RUNG = {"schema": "mapnav.world/1", "rung": "W1", "summary": "a barrier", "events": [
    {"id": "e", "action": "appear", "target": "bar", "at_s": 5}], "layers": [{"id": "b", "kind": "boxes", "objects": [
        {"name": "bar", "initial": "absent", "xmin": 1, "xmax": 2, "ymin": -1, "ymax": 1, "zmin": 0, "zmax": 1}]}]}


# ----- the rung document ----------------------------------------------------------------------------------------------
def test_a_rung_without_a_stage_keeps_its_identity_from_before_stage_rungs():
    # computed with the world module of framework-v1 0b30641 (before stage rungs)
    assert world.from_document(BOX_RUNG).sha256 == "957a44fbbba0e9a59faeff550e4499d9c45d5758099bfaab4336bd6422c5e638"
    assert world.BASE_SHA256 == "f639cad94d4a9d414e588363304bb777dcf15f7f4ee182557205fcbf85e4e9ed"


def test_a_stage_rungs_identity_is_its_pin_not_its_w_label():
    """A slot added to a ladder later renumbers its W labels; no rung's identity moves (keyed on the corpus rung)."""
    assert world.from_document(dict(stage_doc(), rung="W7")).sha256 == world.from_document(stage_doc()).sha256
    assert world.from_document(dict(BOX_RUNG, rung="W2")).sha256 != world.from_document(BOX_RUNG).sha256


def test_ladder_stage_pins_that_cannot_be_read_refuse_the_pairing(monkeypatch):
    from mapnav_eval.scenes import bim_rungs
    from mapnav_eval.scenes.base import SceneError

    def broken(repo):
        raise SceneError("stage x is pinned twice")
    monkeypatch.setattr(bim_rungs, "ladder_stages", broken)
    with pytest.raises(pairing.PairingRefused, match="pinned twice"):
        pairing._ladder_stages()


def test_a_stage_rung_parses_and_its_identity_covers_its_pin():
    r = world.from_document(stage_doc())
    assert not r.is_base and r.stage.stage_sha256 == SHA_A and r.stage.ladder == "construction"
    assert world.from_document(stage_doc(SHA_B)).sha256 != r.sha256
    assert world.from_document(stage_doc(rung="t2")).sha256 != r.sha256
    other_summary = dict(stage_doc(), summary="other words")
    assert world.from_document(other_summary).sha256 == r.sha256


@pytest.mark.parametrize("change, match", [
    ({"ladder": "flood"}, "ladder must be one of"), ({"stage_sha256": "A" * 64}, "sha256"),
    ({"root_sha256": "ab"}, "sha256"), ({"scene": "noscene"}, "scene name"), ({"area": ""}, "non-empty")])
def test_a_bad_stage_pin_is_refused(change, match):
    with pytest.raises(SimRefusal, match=match):
        world.from_document(stage_doc(**change))


def test_w0_has_no_stage_and_a_stage_pin_takes_no_other_key():
    with pytest.raises(SimRefusal, match="W0 is the area as mapped"):
        world.from_document(dict(stage_doc(), rung="W0"))
    doc = stage_doc()
    doc["stage"]["extra"] = 1
    with pytest.raises(SimRefusal, match="unknown"):
        world.from_document(doc)


# ----- the server: capability, manifest, loaded identity --------------------------------------------------------------
class _Follower:
    is_default, name = True, "executor"


def _write(tmp_path, doc, name="w.json"):
    p = tmp_path / name
    p.write_text(json.dumps(doc))
    return str(p)


def test_isaac51_admits_a_stage_rung_and_the_cpu_world_refuses_it(tmp_path):
    f = _write(tmp_path, stage_doc())
    rung = server.check_capabilities(backends.get("isaac51"), "capsule", _Follower(), f)
    assert rung.stage.stage_sha256 == SHA_A
    with pytest.raises(SimRefusal, match="world_stages"):
        server.check_capabilities(backends.get("kinematic"), "capsule", _Follower(), f)


def test_a_stage_rung_with_layers_still_needs_world_events_on_isaac(tmp_path):
    doc = dict(stage_doc(), layers=BOX_RUNG["layers"], events=BOX_RUNG["events"])
    with pytest.raises(SimRefusal, match="world_events"):
        server.check_capabilities(backends.get("isaac51"), "capsule", _Follower(), _write(tmp_path, doc))


FIXTURE_STAGE = """#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 1
    upAxis = "Z"
)
def Xform "World"
{
    def Cube "floor" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
        double size = 1
        double3 xformOp:scale = (8, 4, 0.1)
        double3 xformOp:translate = (0, 0, -0.05)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
    }
}
"""


def fixture_stage(tmp_path) -> tuple:
    """A non-BIM stage (one floor, no physics scene) and its prepared area manifest, as a scene source writes one."""
    root = tmp_path / "stage" / "floor.usda"
    root.parent.mkdir(parents=True)
    root.write_text(FIXTURE_STAGE)
    sha = stage_identity(root)["stage_sha256"]
    man = tmp_path / "manifest.json"
    man.write_text(json.dumps({"isaac_stage": str(root), "mapnav_scene": {"scene": "fixture:floor@t1",
                                                                          "family": "fixture", "stage_sha256": sha}}))
    return root, sha, man


class FakeIsaac:
    """What the WorldDriver sees of an Isaac backend: its loaded identity (hashed from the stage it opened)."""

    def __init__(self, root):
        self._id = loaded_identity(str(root), None, used_layers=[str(root)])

    def loaded_identity(self):
        return dict(self._id)

    def describe(self):
        return {"backend": "isaac_capsule"}


def test_the_offline_path_of_a_stage_rung_on_isaac(tmp_path):
    """The path a GPU smoke run would take, up to Isaac itself: the rung admitted on isaac51, its manifest checked
    before load, the loaded stage's identity checked after it, the run's record naming the stage; no BIM refusal for
    a non-BIM stage."""
    from mapnav_eval.scenes.bim import run_refusal
    root, sha, man = fixture_stage(tmp_path)
    f = _write(tmp_path, stage_doc(sha, scene="fixture:floor@t1"))
    rung = server.check_capabilities(backends.get("isaac51"), "capsule", _Follower(), f)
    assert world.stage_manifest_problem(rung, str(man)) is None
    assert run_refusal(str(man), tmp_path) is None
    driver = world.WorldDriver(FakeIsaac(root), rung)          # no world stage asked of an Isaac backend
    assert driver.loaded_identity()["stage_sha256"] == sha
    assert driver.world_record()["stage"]["stage_sha256"] == sha
    assert driver.describe()["world"]["sha256"] == rung.sha256


def test_a_manifest_or_a_loaded_stage_other_than_the_rungs_is_refused(tmp_path):
    root, sha, man = fixture_stage(tmp_path)
    rung = world.from_document(stage_doc(SHA_A))
    assert "names stage" in world.stage_manifest_problem(rung, str(man))
    assert "give its manifest" in world.stage_manifest_problem(rung, None)
    with pytest.raises(SimRefusal, match="the backend loaded"):
        world.WorldDriver(FakeIsaac(root), rung)


def test_a_rung_with_layers_on_isaac_is_still_refused_by_the_stage(tmp_path):
    root, sha, _ = fixture_stage(tmp_path)
    doc = dict(stage_doc(sha), layers=BOX_RUNG["layers"], events=BOX_RUNG["events"])
    with pytest.raises(SimRefusal, match="no world stage"):
        world.WorldDriver(FakeIsaac(root), world.from_document(doc))


# ----- the stage truth of a stage rung --------------------------------------------------------------------------------
CARRIER = {"schema": "mapnav_harness.carrier/1", "params": {"radius_m": 0.15, "height_m": 0.45, "max_step_up_m": 0.35,
                                                            "max_step_down_m": 0.345, "max_slope_deg": 50.0,
                                                            "clearance_m": 0.01}}


def product_of(boxes, stage_sha):
    p = G.from_boxes(boxes, (-1.0, 9.0, -2.0, 2.0))
    prov = dict(p.provenance, stage={"stage_sha256": stage_sha})
    return G.GeometryProduct(p.triangles, p.owner, p.owners, prov)


WALL = (3.0, 3.3, -2.0, 2.0, 0.0, 2.0)        # cuts the corridor


def test_a_stage_rungs_truth_is_its_own_stages_beside_w0s():
    rung = world.from_document(stage_doc(SHA_A))
    w0, open_rung, cut = product_of([], SHA_B), product_of([], SHA_A), product_of([WALL], SHA_A)
    same = world.stage_truth(rung, open_rung, CARRIER, [0.0, 0.0], (7.0, 0.0), base=w0)
    assert same["reachable"] and same["base_ref_length_m"] == pytest.approx(same["ref_length_m"])
    gone = world.stage_truth(rung, cut, CARRIER, [0.0, 0.0], (7.0, 0.0), base=w0)
    assert gone["reachable"] is False and gone["base_ref_length_m"] == pytest.approx(7.0, abs=0.2)
    with pytest.raises(SimRefusal, match="baseline"):          # an episode the ladder's baseline cannot serve
        world.stage_truth(rung, open_rung, CARRIER, [0.0, 0.0], (7.0, 0.0), base=product_of([WALL], SHA_B))
    with pytest.raises(SimRefusal, match="product is of stage"):
        world.stage_truth(rung, w0, CARRIER, [0.0, 0.0], (7.0, 0.0))


def test_a_start_the_rung_gives_no_floor_is_unreachable_with_its_reason():
    rung = world.from_document(stage_doc(SHA_A))
    hole = product_of([], SHA_A)
    hole = G.from_boxes([], (4.0, 9.0, -2.0, 2.0))       # the rung's floor not built where the start is
    hole = G.GeometryProduct(hole.triangles, hole.owner, hole.owners, dict(hole.provenance, stage={"stage_sha256": SHA_A}))
    out = world.stage_truth(rung, hole, CARRIER, [0.0, 0.0], (7.0, 0.0))
    assert out["reachable"] is False and "not standable" in out["unreachable_reason"]
    strict = world.from_document(dict(stage_doc(SHA_A), goal_may_be_unreachable=False))
    with pytest.raises(SimRefusal, match="cuts the goal off"):
        world.stage_truth(strict, hole, CARRIER, [0.0, 0.0], (7.0, 0.0))


# ----- pairing by area and episode ------------------------------------------------------------------------------------
LADDERS = {"w0": {"area": "bimfxF1", "ladder": None, "rung": "W0", "group": "construction", "baseline": True},
           "c1": {"area": "bimfxF1", "ladder": "construction", "rung": "t1", "group": "construction", "baseline": False},
           "c2": {"area": "bimfxF1", "ladder": "construction", "rung": "t2", "group": "construction", "baseline": False},
           "e0": {"area": "bimfxF1", "ladder": "earthquake", "rung": "pga0", "group": "earthquake", "baseline": True},
           "e1": {"area": "bimfxF1", "ladder": "earthquake", "rung": "pga0.5", "group": "earthquake", "baseline": False},
           "z0": {"area": "bimzzF1", "ladder": None, "rung": "W0", "group": "construction", "baseline": True}}
EP = "area_bimfxF1-L1-dev-0001"


@pytest.mark.parametrize("a, b, episode, pairs", [
    ("w0", "c1", EP, True), ("e0", "e1", EP, True), ("c1", "c2", EP, True),
    ("w0", "e1", EP, False), ("w0", "e0", EP, False),   # an earthquake stage pairs with its own PGA 0, never with W0
    ("c1", "e1", EP, False), ("c1", "e0", EP, False),   # the two ladders are reported apart
    ("w0", "z0", EP, False),                       # another area's stage
    ("w0", "c1", "area_bimzzF1-L1-dev-0001", False),   # an episode of another area
    ("w0", "unpinned", EP, False), ("w0", "c1", "not-an-episode", False)])
def test_ladder_stages_pair_only_within_the_episodes_area(a, b, episode, pairs):
    assert (pairing.ladder_stage_pair(a, b, episode, LADDERS) == "bimfxF1") is pairs


def test_pair_records_pairs_w0_and_a_rung_by_episode_and_refuses_the_rest():
    import copy
    from test_pairing import A, B, _meta, _rec
    from mapnav_eval import score
    recs = [_rec("hm4", EP), _rec("hm_rd", EP)]
    meta = _meta(recs)
    ladders = {SHA_A: LADDERS["w0"], SHA_B: LADDERS["c1"], "e" * 64: LADDERS["e1"], "c" * 64: LADDERS["c2"],
               "f" * 64: LADDERS["e0"]}

    def stages(a, b):
        m = copy.deepcopy(meta)
        m[f"hm4-U-{EP}"]["params"]["scene"]["stage_sha256"] = a
        m[f"hm_rd-U-{EP}"]["params"]["scene"]["stage_sha256"] = b
        return m
    assert score.pair_records(recs, A, B, stages(SHA_A, SHA_B), ladders=ladders)["summary"]["pairs"] == 1
    assert score.pair_records(recs, A, B, stages(SHA_B, "c" * 64), ladders=ladders)["summary"]["pairs"] == 1
    assert score.pair_records(recs, A, B, stages("f" * 64, "e" * 64), ladders=ladders)["summary"]["pairs"] == 1
    for a, b in ((SHA_B, "e" * 64), (SHA_A, "e" * 64), (SHA_A, "f" * 64), (SHA_A, "d" * 64)):   # across; no ladder
        with pytest.raises(score.PairingRefused, match="stage_sha256"):
            score.pair_records(recs, A, B, stages(a, b), ladders=ladders)
    other = [_rec("hm4", "area_bimzzF1-L1-dev-0001"), _rec("hm_rd", "area_bimzzF1-L1-dev-0001")]
    m = _meta(other)
    m["hm4-U-area_bimzzF1-L1-dev-0001"]["params"]["scene"]["stage_sha256"] = SHA_A
    m["hm_rd-U-area_bimzzF1-L1-dev-0001"]["params"]["scene"]["stage_sha256"] = SHA_B
    with pytest.raises(score.PairingRefused, match="stage_sha256"):    # the stages are another area's
        score.pair_records(other, A, B, m, ladders=ladders)


# ----- the physics scene ----------------------------------------------------------------------------------------------
def _open(tmp_path, text, name="s.usda"):
    from pxr import Usd
    p = tmp_path / name
    p.write_text(text)
    return p, Usd.Stage.Open(str(p))


def test_a_stage_without_a_physics_scene_gets_one_in_its_session_layer_only(tmp_path):
    from pxr import UsdPhysics
    path, stage = _open(tmp_path, FIXTURE_STAGE)
    before = path.read_bytes()
    assert physics_scene.find(stage) is None
    got = physics_scene.ensure(stage)
    assert got["source"] == "session" and got["path"] == physics_scene.SESSION_PATH
    assert got["gravity_direction"] == [0.0, 0.0, -1.0] and got["gravity_magnitude"] == pytest.approx(9.81)
    assert stage.GetPrimAtPath(physics_scene.SESSION_PATH).IsA(UsdPhysics.Scene)
    assert stage.GetSessionLayer().GetPrimAtPath(physics_scene.SESSION_PATH) is not None
    assert not stage.GetRootLayer().GetPrimAtPath(physics_scene.SESSION_PATH)
    assert not stage.GetRootLayer().dirty
    stage.Save()
    assert path.read_bytes() == before                      # no stage file changes
    again = physics_scene.ensure(stage)                       # once there, it is found, not authored twice ...
    assert (again["source"], again["path"]) == ("session", physics_scene.SESSION_PATH)   # ... and still named the rule's


def test_a_stage_keeps_its_own_physics_scene(tmp_path):
    own = FIXTURE_STAGE.replace('def Xform "World"\n{', 'def Xform "World"\n{\n    def PhysicsScene "physicsScene"\n'
                                '    {\n        float physics:gravityMagnitude = 9.81\n    }')
    _, stage = _open(tmp_path, own)
    got = physics_scene.ensure(stage)
    assert (got["source"], got["path"], got["gravity_magnitude"]) == ("stage", "/World/physicsScene", pytest.approx(9.81))
    assert got["gravity_direction"] is None and got["gravity_unauthored"] == ["gravity_direction"]   # left to the fallback
    assert got["unauthored_means"] == physics_scene.UNAUTHORED_MEANS
    assert not stage.GetSessionLayer().GetPrimAtPath(physics_scene.SESSION_PATH)


def test_a_stage_scene_that_authors_no_gravity_is_recorded_as_the_fallbacks_never_a_non_finite_number(tmp_path):
    """J5: a stage's own scene (``/World/physicsScene``) as a run records it: a scene that authors no gravity
    has UsdPhysics' fallbacks, (0, 0, 0) and -inf; the record holds null for both, names them unauthored and says what
    that means, and is valid JSON (no -Infinity). Control: a scene that authors both records them, none unauthored."""
    import json
    bare = FIXTURE_STAGE.replace('def Xform "World"\n{', 'def Xform "World"\n{\n    def PhysicsScene "physicsScene"\n'
                                 '    {\n    }')
    _, stage = _open(tmp_path, bare)
    got = physics_scene.ensure(stage)
    assert (got["source"], got["path"]) == ("stage", "/World/physicsScene")
    assert (got["gravity_direction"], got["gravity_magnitude"]) == (None, None)
    assert got["gravity_unauthored"] == ["gravity_direction", "gravity_magnitude"]
    assert "down axis" in got["unauthored_means"] and "earth gravity" in got["unauthored_means"]
    json.dumps(got, allow_nan=False)
    full = FIXTURE_STAGE.replace('def Xform "World"\n{', 'def Xform "World"\n{\n    def PhysicsScene "physicsScene"\n'
                                 '    {\n        vector3f physics:gravityDirection = (0, 0, -1)\n'
                                 '        float physics:gravityMagnitude = 9.81\n    }')
    _, stage = _open(tmp_path, full, "f.usda")
    got = physics_scene.ensure(stage)
    assert got["gravity_direction"] == [0.0, 0.0, -1.0] and got["gravity_magnitude"] == pytest.approx(9.81)
    assert "gravity_unauthored" not in got and got["source"] == "stage"


def test_gravity_follows_the_stages_axis_and_units_and_a_taken_path_is_refused(tmp_path):
    y_cm = FIXTURE_STAGE.replace('upAxis = "Z"', 'upAxis = "Y"').replace("metersPerUnit = 1", "metersPerUnit = 0.01")
    _, stage = _open(tmp_path, y_cm)
    got = physics_scene.ensure(stage)
    assert got["gravity_direction"] == [0.0, -1.0, 0.0] and got["gravity_magnitude"] == pytest.approx(981.0)
    taken = FIXTURE_STAGE + 'def Xform "mapnavPhysicsScene"\n{\n}\n'
    _, stage = _open(tmp_path, taken, "t.usda")
    with pytest.raises(physics_scene.PhysicsSceneError, match="another prim"):
        physics_scene.ensure(stage)
