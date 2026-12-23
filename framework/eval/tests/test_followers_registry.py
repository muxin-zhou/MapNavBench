"""The follower registry: every built-in constant has a source, ``register`` refuses what it cannot record, a plug-in
follower registered in code runs under the shared rules, and the follower API reaches a method only from a simulator
that has it."""
import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest

from mapnav_eval.sim import FOLLOWER_API, Pose2D, method_view
from mapnav_eval.sim import followers
from mapnav_eval.sim.followers import (DEFAULT_FOLLOWER, FollowerConfig, FollowerSpec, check, code_identity, get,
                                       list_followers, register, resolved)
from mapnav_eval.sim.params import ExecutorParams

from eval_support import follower


class StraightTo:
    """A plug-in's control law: drive at a fixed speed toward the last target, turning toward it."""

    def __init__(self, constants, control_dt):
        self.speed, self.gain, self.stop = constants["speed"], constants["gain"], constants["stop_m"]
        self.arrived_at_goal, self.current_wp_idx, self.last_event = False, 0, None

    def update(self, base_xy, base_yaw, targets):
        x, y = targets[-1][0], targets[-1][1]
        dx, dy = x - base_xy[0], y - base_xy[1]
        if math.hypot(dx, dy) <= self.stop:
            self.arrived_at_goal, self.current_wp_idx, self.last_event = True, len(targets), "reached_goal"
            return 0.0, 0.0, 0.0
        err = math.atan2(math.sin(math.atan2(dy, dx) - base_yaw), math.cos(math.atan2(dy, dx) - base_yaw))
        return (self.speed if abs(err) < 0.5 else 0.0), 0.0, max(-1.0, min(1.0, self.gain * err))


def _straight_spec(name="test_straight", **change):
    spec = FollowerSpec(name=name, kind="path", description="a test follower: straight to the last target",
                        defaults={"speed": lambda e: e.walk_speed_m_s, "gain": 2.0, "stop_m": 0.05},
                        sources={"speed": "the executor's walk speed", "gain": "chosen for the test",
                                 "stop_m": "the NavVerse port's term_dist"},
                        origin="tests/test_followers_registry.py (test only)", build=StraightTo)
    return dataclasses.replace(spec, **change)


@pytest.fixture
def registered():
    names = []

    def _register(spec):
        register(spec)
        names.append(spec.name)
        return spec
    yield _register
    for n in names:
        followers._REGISTRY.pop(n, None)


def test_builtins_and_every_constant_sourced():
    assert {d["name"] for d in list_followers()} >= {"harness", "navverse_waypoint", "nav2_rpp"}
    assert DEFAULT_FOLLOWER == "harness"
    for d in list_followers():
        assert d["origin"] and d["description"]
        assert all(c["source"].strip() for c in d["constants"].values()), d["name"]
    nv = {d["name"]: d for d in list_followers()}["navverse_waypoint"]["constants"]
    assert nv["max_vel"]["value"] == [0.6, 0.0, 1.0]                # from the shared executor's limits
    assert "records/followers/go2_navverse_tuning_2026-10-18" in nv["kp"]["source"]
    assert get("nav2_rpp").resolve(ExecutorParams(walk_speed_m_s=0.4), {})["desired_linear_vel"] == 0.4


def test_the_cited_tuning_record_is_kept():
    """Every source citing a record of the evaluation package (its folder's records/) names a folder that exists,
    with its README."""
    import re
    package_folder = Path(__file__).resolve().parents[1]
    cited = {m for d in list_followers() for c in d["constants"].values()
             for m in re.findall(r"records/[\w./-]+", c["source"])}
    assert cited == {"records/followers/go2_navverse_tuning_2026-10-18"}
    for rel in cited:
        assert (package_folder / rel / "README.md").is_file(), rel


def test_resolved_constants_and_overrides():
    r = resolved(follower(term_dist=0.08), ExecutorParams())
    assert r["name"] == "navverse_waypoint" and r["kind"] == "waypoint" and r["constants"]["term_dist"] == 0.08
    assert r["constants"]["term_yaw"] == pytest.approx(math.radians(ExecutorParams().turn_stop_deg))
    assert FollowerConfig.from_dict(follower(term_dist=0.08).as_dict()) == follower(term_dist=0.08)
    assert follower(term_dist=0.08).sha256() != follower().sha256()


def test_check_refuses_a_value_the_law_refuses():
    check(follower("nav2_rpp"), ExecutorParams())
    with pytest.raises(ValueError, match="path_resolution_m"):
        check(follower("nav2_rpp", path_resolution_m=2.0), ExecutorParams())
    with pytest.raises(ValueError, match="refuses its constants"):
        check(follower("nav2_rpp", speed_feedback="measured"), ExecutorParams())


@pytest.mark.parametrize("change,why", [
    (dict(name="navverse_waypoint"), "already registered"),
    (dict(sources={"speed": "the executor's walk speed", "gain": "chosen"}), "constants without a source: ['stop_m']"),
    (dict(sources={"speed": "x", "gain": " ", "stop_m": "y"}), "constants without a source: ['gain']"),
    (dict(sources={"speed": "x", "gain": "y", "stop_m": "z", "extra": "w"}), "sources of constants it does not have"),
    (dict(kind="primitive"), "the harness executor itself"),
    (dict(kind="teleport"), "kind 'teleport'"),
    (dict(build=None), "needs a build function"),
    (dict(description=""), "needs a description"),
    (dict(origin=" "), "needs its origin"),
    (dict(name=" spaced "), "without surrounding blanks"),
    (dict(modules=("no_such_module_anywhere",)), "not importable"),
], ids=["duplicate", "unsourced", "blank_source", "stray_source", "primitive", "kind", "no_build", "no_description",
        "no_origin", "blank_name", "module"])
def test_register_refuses(change, why):
    before = dict(followers._REGISTRY)
    with pytest.raises(ValueError) as e:
        register(_straight_spec(**change))
    assert why in str(e.value)
    assert followers._REGISTRY == before                            # nothing half-registered


def test_a_registered_follower_runs_under_the_shared_rules(registered, make_follower_sim):
    spec = registered(_straight_spec())
    sim, be = make_follower_sim(follower=follower("test_straight"), noise=False)
    sim.reset(Pose2D(0, 0, 0), seed=1, run_id="plugin")
    rep = sim.follow_path([[3.0, 2.0]])
    assert rep.ending == "done" and rep.follower == "test_straight" and rep.final_error_m <= 0.05 + 0.03
    info = sim.follower_info()
    assert info["constants"] == {"gain": 2.0, "speed": 0.6, "stop_m": 0.05} and not info["is_default"]
    assert __name__ in info["code"]["sha256"]                      # the plug-in's own module is in its code identity
    assert code_identity(spec)["sha256"][__name__] == info["code"]["sha256"][__name__]
    assert sim._eval_truth()["run_rules"]["follower"]["name"] == "test_straight"
    wall, _ = make_follower_sim(follower=follower("test_straight"), noise=False, boxes=[(4.0, 5.0, -3, 3, 0, 2)])
    wall.reset(Pose2D(0, 0, 0), seed=1)
    assert wall.follow_path([[8.0, 0.0]]).ending == "blocked"      # the harness's safety stop holds for it too


def test_follower_api_needs_a_simulator_with_it(make_sim, make_follower_sim):
    plain, _ = make_sim()
    with pytest.raises(ValueError, match="no follower calls"):
        method_view(plain, FOLLOWER_API)
    sim, _ = make_follower_sim()
    view = method_view(sim, FOLLOWER_API)
    sim.reset(Pose2D(0, 0, 0), seed=1)
    assert view.follow_path([[1.0, 0.0]]).ending == "done" and view.follower_info()["name"] == "harness"
    assert not hasattr(view, "reset") and not hasattr(method_view(sim), "follow_path")
    assert np.isfinite(view.odometry().x)
