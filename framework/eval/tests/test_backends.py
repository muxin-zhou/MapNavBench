"""The backend factory and its capability refusals (``mapnav_eval.sim.backends``, ``sim.capabilities``)."""
import pytest

from mapnav_eval.sim import backends
from mapnav_eval.sim.capabilities import MISSING_CAPABILITY, Capabilities, SimRefusal, require


def test_the_factory_names_isaac51_and_kinematic_and_reads_the_legacy_name():
    assert {"isaac51", "kinematic"} <= set(backends.registry())
    assert backends.get("isaac") is backends.get("isaac51")
    assert backends.get("isaac51").family == "isaac" and backends.get("kinematic").family == "kinematic"
    assert backends.get("kinematic").record()["capabilities"]["sensor_kinds"] == ["depth", "lidar", "rgb"]
    assert backends.get("kinematic").record("point")["capabilities"]["sensor_kinds"] == ["depth", "rgb"]


def test_an_unknown_backend_is_refused_with_its_code_and_fix():
    with pytest.raises(SimRefusal) as e:
        backends.get("isaac62")
    assert e.value.code == backends.UNKNOWN_BACKEND
    assert "no simulator backend 'isaac62'" in e.value.problem and "isaac51" in e.value.fix


def test_register_refuses_a_taken_name_and_an_unknown_family():
    spec = backends.get("kinematic")
    with pytest.raises(ValueError, match="the name is taken"):
        backends.register(spec)
    with pytest.raises(ValueError, match="family 'newton'"):
        backends.register(backends.BackendSpec("x", "newton", None, False, Capabilities(), "x"))


def test_a_run_that_needs_a_flag_its_backend_lacks_is_refused():
    caps = Capabilities(followers=True, sensor_kinds=frozenset({"rgb"}))
    with pytest.raises(SimRefusal) as e:
        require("b", caps, {"warm_reset": True, "sensor_kinds": ["rgb", "lidar"]}, why="the warm pool")
    assert e.value.code == MISSING_CAPABILITY
    assert e.value.problem == "the warm pool needs warm_reset, sensor_kinds ['lidar'], which backend 'b' lacks"
    require("b", caps, {"followers": True, "sensor_kinds": "rgb"}, why="ok")       # what it has passes
    with pytest.raises(KeyError, match="not a backend capability"):
        require("b", caps, {"teleport": True}, why="x")


def test_a_new_backend_gets_the_strict_default():
    assert Capabilities().lacking({"deterministic_replay": True, "followers": True, "world_events": True}) == [
        "deterministic_replay", "followers", "world_events"]


def test_the_server_refusal_names_the_missing_flag(monkeypatch):
    from mapnav_eval.sim import followers, server
    monkeypatch.setitem(backends._REGISTRY, "kin_nofollow",
                        backends.BackendSpec("kin_nofollow", "kinematic", None, False, Capabilities(), "test"))
    follower = followers.FollowerConfig.from_args("nav2_rpp", None, False)
    with pytest.raises(SimRefusal) as e:
        server.check_capabilities(backends.get("kin_nofollow"), "go2", follower, None)
    assert e.value.code == MISSING_CAPABILITY
    assert e.value.problem == "follower 'nav2_rpp' needs followers, which backend 'kin_nofollow (body go2)' lacks"
    assert server.check_capabilities(backends.get("kinematic"), "point", follower, None) is None


def test_flags_hold_per_body_where_they_were_measured():
    """The CPU point carrier has no exact state and its describe() carries move counts across resets: on the
    kinematic backend its bodies keep L0 replay, followers, sensors, world events and a world's door states, never
    warm reset or L1. The Go2's CPU stand-in has every flag of the backend but ``world_doors``: it has no door
    opener (``sim.doors.opener_for``)."""
    from dataclasses import replace
    kin = backends.get("kinematic")
    assert kin.capabilities_for("go2") == replace(kin.capabilities, world_doors=False)
    assert kin.capabilities == kin.capabilities_for(None)
    for body in backends.CARRIER_BODIES:                    # the capsules, the point, the isolation point (fw-26)
        caps = kin.capabilities_for(body)
        assert caps.deterministic_replay and caps.followers and caps.world_events and caps.world_doors
        assert not (caps.warm_reset or caps.restores_velocities)
        assert kin.record(body)["capabilities"]["warm_reset"] is False
        with pytest.raises(SimRefusal) as e:
            kin.require({"warm_reset": True}, why="the warm pool", body=body)
        assert e.value.problem == f"the warm pool needs warm_reset, which backend 'kinematic (body {body})' lacks"
    kin.require({"warm_reset": True}, why="the warm pool", body="go2")


def test_two_releases_of_one_family_never_pair_while_old_records_pair_with_the_first():
    from mapnav_eval.score.episode import scene_of
    from mapnav_eval.score.pairing import like_key

    def key(sim_backend):
        li = {"stage_sha256": "s" * 64, "policy_sha256": "p" * 64}
        if sim_backend:
            li["sim_backend"] = sim_backend
        return like_key({"params": {"scene": scene_of({"loaded_identity": li, "world": {"backend": "isaac_point"}})}})
    assert key(None) == key("isaac51")                     # a record made before releases had names ran Isaac 5.1
    assert key("isaac62") != key("isaac51") and key("isaac62")["sim_backend"] == "isaac62"
    assert "sim_backend" not in key("isaac51")


def test_a_w0_row_and_a_w1_row_of_one_episode_pair_on_purpose():
    """``scene_of`` records the rung above W0, but the like key leaves it out (``SCENE_KEYS``): the world ladder
    compares the same episode across rungs, and the row identity keeps the rows apart."""
    from mapnav_eval.score.episode import scene_of
    from mapnav_eval.score.pairing import like_key

    def scene(world):
        li = {"stage_sha256": "s" * 64, "policy_sha256": "p" * 64, **({"world_sha256": world} if world else {})}
        return scene_of({"loaded_identity": li, "world": {"backend": "kinematic"}})
    w0, w1 = scene(None), scene("e" * 64)
    assert "world_sha256" not in w0 and w1["world_sha256"] == "e" * 64
    assert like_key({"params": {"scene": w0}}) == like_key({"params": {"scene": w1}})
