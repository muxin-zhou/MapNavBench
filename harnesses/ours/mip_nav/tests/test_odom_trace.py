"""The new token is capture-based method odometry, available without depth or truth."""
import hashlib
from types import SimpleNamespace

import pytest

from mip_nav.env import Map2WorldEnv, TOKENS
from test_env import an_env
from test_tracked_position_env import Body


def trace_env(tmp_path, kind="rgb", **identity):
    tmp_path.mkdir(parents=True, exist_ok=True)
    body = Body()
    _, trip = an_env(tmp_path, executor=body, tool_input=kind)
    trip.run_info = identity
    env = Map2WorldEnv(trip, SimpleNamespace(walked_m=0.0, executor=body), SimpleNamespace(call=body.call),
                       sent_map=None, first_channels=("request",))
    return env, body


@pytest.mark.parametrize("kind", ["rgb", "rgbd"])
def test_first_capture_then_one_per_executed_action(tmp_path, kind):
    env, body = trace_env(tmp_path, kind, episode_id="episode-a", repeat=2)
    initial = env.inputs()["$odom.trace"]
    assert TOKENS["$odom.trace"] == ()
    assert initial == {"seed": int(hashlib.sha256(b"episode-a:2").hexdigest()[:8], 16),
                       "captures": [{"t_s": 10.0, "x_m": 0.0, "y_m": 0.0, "yaw_rad": 0.0}]}
    env.act("walk", 1)
    env.act("turn", 90)
    env.act("walk", 2)
    trace = env.inputs()["$odom.trace"]
    assert len(trace["captures"]) == 4
    assert [p["t_s"] for p in trace["captures"]] == [10, 11, 12, 13]
    assert trace["captures"][-1] == {k: getattr(body.last_observation.odom, k) for k in initial["captures"][0]}
    assert len(initial["captures"]) == 1  # prior responses are snapshots
    trace["captures"][0]["x_m"] = 12345
    assert env.inputs()["$odom.trace"]["captures"][0]["x_m"] == 0


def test_refused_actions_do_not_change_trace_at_either_refusal_layer(tmp_path):
    env, _ = trace_env(tmp_path)
    before = env.inputs()["$odom.trace"]
    assert env.act("walk", -1)["entry"]["refused"]
    assert env.act("fly", 1)["entry"]["refused"]
    env._calls = SimpleNamespace(call=lambda request: SimpleNamespace(ok=False, text="refused"))
    assert env.act("turn", 90)["entry"]["refused"]
    assert env.inputs()["$odom.trace"] == before


def test_no_observation_or_identity_metadata_leaks(tmp_path):
    env, body = trace_env(tmp_path, episode_id="a", repeat=1, truth={"x": 999}, oracle_pose=[99, 99])
    body.last_observation.true_pose = [999, 888]
    body.last_observation.goal = "secret"
    env.act("walk", 1)
    trace = env.inputs()["$odom.trace"]
    assert set(trace) == {"seed", "captures"}
    assert all(set(c) == {"t_s", "x_m", "y_m", "yaw_rad"} for c in trace["captures"])
    assert "secret" not in str(trace) and "999" not in str(trace)


def test_seed_fallback_and_pairing(tmp_path):
    def seed(name, **identity):
        return trace_env(tmp_path / name, **identity)[0].inputs()["$odom.trace"]["seed"]
    assert seed("one", episode_id="a") == seed("two", episode_id="a", repeat=0)
    assert seed("three", episode_id="a", repeat=None) == seed("four", episode_id="a")
    assert seed("five", episode_id="a", repeat=1) != seed("six", episode_id="a", repeat=0)
    assert seed("seven", episode_id="b") != seed("eight", episode_id="a")
    assert seed("nine") == seed("ten")


def test_trace_reads_actual_capture_not_requested_motion(tmp_path):
    env, body = trace_env(tmp_path)
    original = body.call
    def short(request):
        original(SimpleNamespace(tool="walk", args={"cap_m": 0.3}))
        return SimpleNamespace(ok=True, value={"walked_m": 10.0, "outcome": "done"})
    env._calls = SimpleNamespace(call=short)
    env.act("walk", 10)
    assert env.inputs()["$odom.trace"]["captures"][-1]["x_m"] == 0.3


def test_action_cut_short_keeps_its_capture_but_pre_motion_cap_adds_nothing(tmp_path):
    env,body = trace_env(tmp_path)
    def cut(request):
        body.call(SimpleNamespace(tool="walk",args={"cap_m":.6}))
        raise RuntimeError("episode ended after capture")
    env._calls = SimpleNamespace(call=cut)
    assert env.act("walk",2)["episode_over"]
    captures = env.inputs()["$odom.trace"]["captures"]
    assert len(captures) == 2 and captures[-1]["x_m"] == .6
    env,body = trace_env(tmp_path/"pre")
    def cap(request):
        raise RuntimeError("cap before action")
    env._calls = SimpleNamespace(call=cap)
    assert env.act("walk",2)["episode_over"]
    assert len(env.inputs()["$odom.trace"]["captures"]) == 1
