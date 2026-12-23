"""The world ladder (``mapnav_eval.sim.world``): rungs, their events on the CPU world, the USD path on a fake stage,
the rung's truth and its identity."""
import copy
import json

import pytest

from eval_support import small_config
from mapnav_eval.sim import BackendSim, Pose2D
from mapnav_eval.sim.capabilities import SimRefusal
from mapnav_eval.sim.kinematic import Box, KinematicBackend, KinematicWorld
from mapnav_eval.sim import world as W

BARRIER = {"name": "barrier", "initial": "absent", "xmin": 1.4, "xmax": 1.6, "ymin": -2.0, "ymax": 2.0,
           "zmin": 0.0, "zmax": 1.0}
DOOR = {"name": "door", "initial": "present", "xmin": 3.0, "xmax": 3.2, "ymin": -0.5, "ymax": 0.5,
        "zmin": 0.0, "zmax": 2.0}
DOC = {"schema": W.SCHEMA, "rung": "W1", "summary": "a barrier appears after 1 s; the door opens on approach",
       "layers": [{"id": "site", "kind": "boxes", "objects": [BARRIER, DOOR]}],
       "events": [{"id": "barrier_up", "action": "appear", "target": "barrier", "at_s": 1.0},
                  {"id": "door_opens", "action": "vanish", "target": "door",
                   "enter": {"xmin": 0.2, "xmax": 1.0, "ymin": -1.0, "ymax": 1.0}}]}


def _driver(doc=DOC):
    be = KinematicBackend(KinematicWorld())
    return W.WorldDriver(be, W.from_document(doc)), be


def _walk(d, seconds, v=0.5):
    d.set_command(v, 0.0, 0.0)
    for _ in range(int(round(seconds / d.control_dt))):
        d.step()


def test_events_fire_at_their_time_and_trigger_and_are_recorded():
    d, be = _driver()
    d.reset(0.0, 0.0, 0.0)
    assert [b.xmin for b in be.world.boxes] == [3.0]                  # the door; the barrier not yet
    _walk(d, 1.2)
    rec = d.world_record()
    assert [e["id"] for e in rec["events"]] == ["door_opens", "barrier_up"]
    door, barrier = rec["events"]
    assert 0.2 <= door["robot_xy"][0] <= 1.0 and door["t_sim"] < 1.0
    assert barrier["t_sim"] == pytest.approx(1.0, abs=0.021)
    assert [b.xmin for b in be.world.boxes] == [1.4]                  # the door gone, the barrier up
    _walk(d, 3.0)
    assert d.true_state().x < 1.4 - 0.29                               # the barrier stops the robot
    assert rec["rung"] == "W1" and rec["sha256"] == W.from_document(DOC).sha256


def test_a_reset_puts_the_world_back_and_rearms_the_events():
    d, be = _driver()
    d.reset(0.0, 0.0, 0.0)
    _walk(d, 2.0)
    first = d.world_record()
    d.reset(0.0, 0.0, 0.0)
    assert d.world_record()["events"] == [] and [b.xmin for b in be.world.boxes] == [3.0]
    _walk(d, 2.0)
    assert d.world_record() == first                                  # warm: the same events at the same times


def test_the_loaded_identity_is_the_base_stage_and_the_rung():
    d, be = _driver()
    base = KinematicBackend(KinematicWorld()).loaded_identity()
    d.reset(0.0, 0.0, 0.0)
    _walk(d, 2.0)                                                     # events change the boxes, not the identity
    li = d.loaded_identity()
    assert li["stage_sha256"] == base["stage_sha256"] and li["world_sha256"] == W.from_document(DOC).sha256
    assert d.describe()["backend"] == "kinematic" and d.describe()["world"]["rung"] == "W1"


def test_the_eval_truth_carries_the_rung_and_its_events(tmp_path):
    d, _ = _driver()
    sim = BackendSim(d, small_config(noise=False, safety_enabled=False), runs_root=tmp_path)
    sim.reset(Pose2D(0.0, 0.0, 0.0), seed=1)
    sim.walk(1.0)
    truth = sim._eval_truth()
    assert truth["world"]["rung"] == "W1" and truth["world"]["events"][0]["id"] == "door_opens"
    assert truth["loaded_identity"]["world_sha256"] == W.from_document(DOC).sha256


@pytest.mark.parametrize("change, problem", [
    (lambda d: d.update(schema="mapnav.world/0"), "is not mapnav.world/1"),
    (lambda d: d.update(rung="X1"), "is not W0, W1"),
    (lambda d: d.update(rung="W0"), "W0 is the area as mapped"),
    (lambda d: d["events"][0].update(target="ghost"), "'ghost' is no object"),
    (lambda d: d["events"][0].update(action="explode"), "action must be one of"),
    (lambda d: d["events"][0].update(enter={"xmin": 0, "xmax": 1, "ymin": 0, "ymax": 1}), "exactly one"),
    (lambda d: d["events"][1].update(id="barrier_up"), "used twice"),
    (lambda d: d["layers"][0]["objects"][1].update(name="barrier"), "named twice"),
    (lambda d: d["layers"][0]["objects"][0].update(initial="maybe"), "initial must be one of"),
    (lambda d: d["layers"][0]["objects"][0].update(xmax=1.0), "empty box"),
    (lambda d: d.update(colour="red"), "unknown ['colour']"),
    (lambda d: d["events"][0].update(at_s=-1), "negative"),
    (lambda d: d.update(layers=5), "layers must be a list, not int"),
    (lambda d: d.update(events={"a": 1}), "events must be a list, not dict"),
    (lambda d: d["layers"][0].update(objects=3), "layers[0].objects must be a list, not int"),
    (lambda d: d["events"][0].update(id=["barrier_up"]), "events[0].id must be a non-empty string"),
    (lambda d: d["events"][0].update(target=["barrier"]), "events[0].target must be a non-empty string"),
    (lambda d: d["layers"][0].update(id=""), "layers[0].id must be a non-empty string"),
    (lambda d: d["layers"][0]["objects"][0].update(name=7), "objects[0].name must be a non-empty string"),
    (lambda d: d.update(summary=None), "summary must be a non-empty string, not None"),
    (lambda d: d.update(summary="  "), "summary must be a non-empty string"),
    (lambda d: d.update(rung=1), "rung 1 is not W0, W1"),
])
def test_a_bad_rung_is_refused_with_its_reason(change, problem):
    doc = copy.deepcopy(DOC)
    change(doc)
    with pytest.raises(SimRefusal) as e:
        W.from_document(doc)
    assert e.value.code == W.BAD_RUNG and problem in e.value.problem


def test_w0_is_the_base_and_its_hash_is_fixed():
    assert W.base_rung().is_base and W.base_rung().sha256 == W.BASE_SHA256
    assert W.from_document(DOC).sha256 != W.BASE_SHA256


@pytest.mark.parametrize("w0", [
    {"summary": "the site as drawn on 3 Nov"},
    {"goal_may_be_unreachable": False},
    {"goal_may_be_unreachable": True},
])
def test_every_w0_file_has_the_one_base_identity(w0):
    """W0 is the area as mapped, however its file words it: its summary and defaults never reach its sha256."""
    doc = {"schema": W.SCHEMA, "rung": "W0", "summary": "the area as mapped", "layers": [], "events": [], **w0}
    assert W.from_document(doc).sha256 == W.BASE_SHA256


def test_a_rung_identity_is_what_it_does_not_how_it_is_worded():
    worded = copy.deepcopy(DOC)
    worded["summary"] = "another wording"
    worded["events"][0]["at_s"] = 1                                   # an int is the same number
    assert W.from_document(worded).sha256 == W.from_document(DOC).sha256
    moved = copy.deepcopy(DOC)
    moved["events"][0]["at_s"] = 1.5
    explicit = {**copy.deepcopy(DOC), "goal_may_be_unreachable": False}
    assert W.from_document(moved).sha256 != W.from_document(DOC).sha256
    assert W.from_document(explicit).sha256 == W.from_document(DOC).sha256


class FakeStage:
    def __init__(self):
        self.calls = []

    def insert_sublayer(self, path):
        self.calls.append(("sublayer", path))

    def set_active(self, prim_path, active):
        self.calls.append(("active", prim_path, active))


USD_DOC = {"schema": W.SCHEMA, "rung": "W2", "summary": "a skip appears in the lane",
           "layers": [{"id": "skip", "kind": "usd", "path": "/layers/skip.usda", "sha256": "a" * 64,
                       "objects": [{"name": "skip", "initial": "absent", "prim_path": "/World/site/skip"}]}],
           "events": [{"id": "skip_in", "action": "appear", "target": "skip", "at_s": 0.04}]}


def test_the_usd_path_inserts_the_checked_layer_and_switches_prims():
    fake = FakeStage()
    be = KinematicBackend(KinematicWorld())
    d = W.WorldDriver(be, W.from_document(USD_DOC), stage=W.UsdStage(fake, sha256_of=lambda p: "a" * 64))
    d.reset(0.0, 0.0, 0.0)
    d.step(); d.step()
    assert fake.calls == [("sublayer", "/layers/skip.usda"), ("active", "/World/site/skip", False),
                          ("active", "/World/site/skip", False), ("active", "/World/site/skip", True)]


def test_the_usd_path_refuses_a_layer_whose_file_changed():
    with pytest.raises(SimRefusal) as e:
        W.WorldDriver(KinematicBackend(KinematicWorld()), W.from_document(USD_DOC),
                      stage=W.UsdStage(FakeStage(), sha256_of=lambda p: "b" * 64))
    assert e.value.code == W.BAD_STAGE and "has sha256 " + "b" * 64 in e.value.problem


def test_the_kinematic_stage_refuses_a_usd_layer():
    with pytest.raises(SimRefusal) as e:
        W.WorldDriver(KinematicBackend(KinematicWorld()), W.from_document(USD_DOC))
    assert e.value.code == W.BAD_STAGE and "the kinematic world takes boxes" in e.value.problem


AREA = (-2.0, 7.0, -5.0, 5.0)


def test_the_rung_truth_gives_its_own_l_star_and_refuses_a_goal_it_cuts_off():
    open_doc = copy.deepcopy(DOC)
    open_doc["layers"][0]["objects"] = [{**BARRIER, "ymin": -1.0, "ymax": 1.0}, DOOR]
    t = W.plan_truth(W.from_document(open_doc), [], (0.0, 0.0), (5.0, 0.0), radius_m=0.3)
    assert t["reachable"] and t["ref_length_m"] > t["base_ref_length_m"] == pytest.approx(5.0, abs=0.01)
    walled = copy.deepcopy(DOC)
    walled["layers"][0]["objects"][0].update(ymin=-20.0, ymax=20.0)
    with pytest.raises(SimRefusal) as e:
        W.plan_truth(W.from_document(walled), [], (0.0, 0.0), (5.0, 0.0), radius_m=0.3, bounds=AREA)
    assert e.value.code == W.UNREACHABLE
    walled["goal_may_be_unreachable"] = True
    t = W.plan_truth(W.from_document(walled), [], (0.0, 0.0), (5.0, 0.0), radius_m=0.3, bounds=AREA)
    assert t["reachable"] is False and t["ref_length_m"] is None


def _check(tmp_path, backend, body="go2", doc=DOC):
    """The server's capability check (``server.check_capabilities``), run before any backend starts."""
    from mapnav_eval.sim import backends, followers, server
    path = tmp_path / "w.json"
    path.write_text(json.dumps(doc))
    follower = followers.FollowerConfig.from_args(None, None, False)
    return server.check_capabilities(backends.get(backend), body, follower, str(path))


def test_the_server_refuses_a_rung_on_a_backend_without_world_events(tmp_path, monkeypatch):
    from mapnav_eval.sim import backends
    from mapnav_eval.sim.capabilities import MISSING_CAPABILITY, Capabilities
    monkeypatch.setitem(backends._REGISTRY, "kin_static",
                        backends.BackendSpec("kin_static", "kinematic", None, False, Capabilities(), "test"))
    with pytest.raises(SimRefusal) as e:
        _check(tmp_path, "kin_static")
    assert e.value.code == MISSING_CAPABILITY
    assert e.value.problem.endswith("world rung W1 needs world_events, which backend 'kin_static (body go2)' lacks")


def test_isaac51_refuses_a_rung_until_its_layers_are_admitted(tmp_path):
    with pytest.raises(SimRefusal) as e:
        _check(tmp_path, "isaac")
    assert "world rung W1 needs world_events, which backend 'isaac51 (body go2)' lacks" in e.value.problem


def test_the_server_reads_w0_and_every_kinematic_body_takes_a_rung(tmp_path):
    w0 = {"schema": W.SCHEMA, "rung": "W0", "summary": "as drawn", "layers": [], "events": []}
    rung = _check(tmp_path, "isaac", doc=w0)                          # W0 needs no flag, on any backend
    assert rung.is_base and rung.sha256 == W.BASE_SHA256
    for body in ("go2", "point", "isolation_point"):
        assert _check(tmp_path, "kinematic", body).rung == "W1"
    bad = copy.deepcopy(DOC)
    bad["layers"] = 5
    with pytest.raises(SimRefusal) as e:
        _check(tmp_path, "kinematic", doc=bad)
    assert e.value.code == W.BAD_RUNG and e.value.problem.startswith("--world ")


def test_a_kinematic_server_serves_a_rung_and_the_truth_records_it(tmp_path):
    import sys
    from mapnav_eval.sim import launch_server
    path = tmp_path / "w1.json"
    path.write_text(json.dumps(DOC))
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps(small_config(noise=False, safety_enabled=False).as_dict()))
    h = launch_server(["--backend", "kinematic", "--world", str(path), "--config", str(cfg), "--no-save-frames"],
                      python=sys.executable, log_path=str(tmp_path / "server.log"), ready_timeout_s=120)
    try:
        c = h.client()
        assert c.info()["sim_backend"]["name"] == "kinematic"
        assert "loaded_identity" not in c.info() and h.eval_info()["loaded_identity"]["sim_backend"] == "kinematic"
        c.reset(Pose2D(0.0, 0.0, 0.0), seed=1)
        c.walk(1.0)
        truth = h._eval_call("eval_truth")
        assert truth["world"]["rung"] == "W1" and truth["world"]["events"][0]["id"] == "door_opens"
        assert truth["loaded_identity"]["world_sha256"] == W.from_document(DOC).sha256
    finally:
        h.stop()


def test_the_point_carrier_on_the_cpu_meets_a_barrier_that_appears():
    """The default body's CPU backend: the rung's barrier becomes a solid the carrier's move is refused at."""
    from mapnav_eval.sim.carrier.boxworld import BoxWorld
    from mapnav_eval.sim.carrier.config import DEFAULT_CONFIG, load_config
    from mapnav_eval.sim.carrier.cpu_backend import CpuCarrierBackend
    be = CpuCarrierBackend(BoxWorld(), load_config(DEFAULT_CONFIG)["params"])
    d = W.WorldDriver(be, W.from_document(DOC))
    d.reset(0.0, 0.0, 0.0)
    assert [s.name for s in be.world.solids] == ["door"] and len(be._view.world.boxes) == 1
    _walk(d, 4.0)
    assert [e["id"] for e in d.world_record()["events"]] == ["door_opens", "barrier_up"]
    assert [s.name for s in be.world.solids] == ["barrier"] and d.true_state().x < 1.4
    d.reset(0.0, 0.0, 0.0)
    assert [s.name for s in be.world.solids] == ["door"]


def test_the_described_box_world_stays_the_loaded_one_while_events_change_it():
    """The carrier's describe() names its live box-world spec; under a rung it stays the base, as loaded."""
    from mapnav_eval.sim.carrier.boxworld import BoxWorld
    from mapnav_eval.sim.carrier.config import DEFAULT_CONFIG, load_config
    from mapnav_eval.sim.carrier.cpu_backend import CpuCarrierBackend
    be = CpuCarrierBackend(BoxWorld(), load_config(DEFAULT_CONFIG)["params"])
    base = be.describe()["world_sha256"]
    d = W.WorldDriver(be, W.from_document(DOC))
    d.reset(0.0, 0.0, 0.0)
    _walk(d, 4.0)
    assert be.describe()["world_sha256"] != base                       # the live world changed ...
    assert d.describe()["world_sha256"] == base                       # ... the described one did not
    assert d.describe()["world"]["sha256"] == W.from_document(DOC).sha256


def test_a_step_with_no_event_pending_reads_no_state():
    d, be = _driver({**DOC, "events": DOC["events"][:1]})
    d.reset(0.0, 0.0, 0.0)
    _walk(d, 1.2)                                                     # the one event has fired
    calls = []
    be.true_state = lambda: calls.append(1)
    d.step()
    assert calls == []


def test_the_truth_dump_carries_the_rung_and_scoring_takes_it_into_the_identity(tmp_path):
    """The eval side is what ran: the dump's world_rung and the scored record's world_sha256 come from the server."""
    from mapnav_eval import score
    from mapnav_eval.score.episode import WorldRungError, ran_world, scene_of, world_of
    d, _ = _driver()
    sim = BackendSim(d, small_config(noise=False, safety_enabled=False), runs_root=tmp_path / "runs")
    sim.reset(Pose2D(0.0, 0.0, 0.0), seed=1)
    sim.walk(1.0)
    doc = json.loads(score.EvalChannel(sim).dump_truth(tmp_path / "truth")[1].read_text())
    sha = W.from_document(DOC).sha256
    assert doc["world_rung"]["sha256"] == sha and world_of(doc) == sha and scene_of(doc)["world_sha256"] == sha
    declared_w0 = {"identity": {"config_sha256": "a" * 64, "world_sha256": W.BASE_SHA256}}
    assert ran_world(copy.deepcopy(declared_w0), doc)["identity"]["world_sha256"] == sha
    with pytest.raises(WorldRungError, match="declares world rung"):
        ran_world({"identity": {"config_sha256": "a" * 64, "world_sha256": "e" * 64}}, doc)
    assert ran_world({"identity": {"config_sha256": None}}, doc) == {"identity": {"config_sha256": None}}
    plain = BackendSim(KinematicBackend(KinematicWorld()), small_config(noise=False), runs_root=tmp_path / "r2")
    plain.reset(Pose2D(0.0, 0.0, 0.0), seed=1)
    plain.walk(0.5)
    w0 = json.loads(score.EvalChannel(plain).dump_truth(tmp_path / "t2")[1].read_text())
    assert "world_rung" not in w0 and world_of(w0) == W.BASE_SHA256 and "world_sha256" not in scene_of(w0)
    with pytest.raises(WorldRungError, match="is not its loaded identity"):
        world_of({**doc, "loaded_identity": {**doc["loaded_identity"], "world_sha256": "f" * 64}})
