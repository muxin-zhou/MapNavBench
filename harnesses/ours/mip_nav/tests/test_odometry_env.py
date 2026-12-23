"""The odometry line through the env's verbs, with no CLI (round 3 T3, ``odometry=line``; the gate patched open in this process, so
these tests do not rest on the code's value, which is on since the owner's yes for test rows, docs/DECISIONS.md fw-40): the line after every step that ran is ``from_start`` of the origin and the capture's odometry
after the step's last action, rounded as the words say; which steps get it (one that ran, not a refused one, not one that ends the
episode); with position tracked both lines in order, a fix's start said after its tracked line and on its record (not after a
tracked or a lost); after the working map's snapshot; the rows; no odometry where one must be ends the trip; and the gate switched
off (a patch) sends nothing and is a close error."""
import json
import math
from types import SimpleNamespace

import pytest

import mapnav_agent.tools as T
from mapnav_agent.events import EventLog
from mapnav_toolkit.runtime import OdomPose
from mapnav_toolkit.tracked_position import FromStart, Pose, Start, from_start

from mip_nav.env import Map2WorldEnv
from mip_nav.trip import MipNavBudgets
from mip_nav.trip_odometry import EVENT_KIND, TripOdometry
from mip_nav.trip_position import EVENT_KIND as TRACKED_KIND, TripPosition

from test_tracked_position_env import NOTES, PICTURE, SEES, Body, events, step


@pytest.fixture
def opened(monkeypatch):
    monkeypatch.setattr(T, "ODOMETRY_WORDS_APPROVED", True)


def an_env(tmp_path, *, tracked=False, notes=NOTES, start=(0.0, 0.0, 0.0)):
    """An env under odometry line (and position tracked when asked); the robot's odometry starts at ``start`` (x, y, yaw), the trip's
    first capture, which is the origin."""
    body = Body()
    body.x, body.y, body.yaw = start
    body.last_observation = body._observation()
    step_actions = ("at", "declare_unreachable") if tracked else ("declare_unreachable",)
    trip = SimpleNamespace(events=EventLog(tmp_path / "events.jsonl", lambda: 0.0, harness="mip_nav"), ledger=None,
                           budgets=MipNavBudgets(), dir=tmp_path, calls=1, request="Go", view_size="640x360", start_pose=None,
                           parse_text=None, oracle=None, reads=0, sees=SEES, tool_input="rgb", executor=body,
                           step_actions=step_actions, picture=PICTURE, routes_topo=None, map_turn_text=None)
    trip.stop = lambda: trip.calls
    actions = SimpleNamespace(walked_m=0.0, looks=0, executor=body)
    position = TripPosition(PICTURE, notes, tmp_path / "tracked_position") if tracked else None
    odometer = TripOdometry(body.last_observation.odom)
    env = Map2WorldEnv(trip, actions, SimpleNamespace(call=body.call), sent_map=None, first_channels=("request",),
                       position=position, odometry=odometer)
    return env, body, position, odometer


def expected(odometer, body):
    return T.odometry_line(from_start(odometer.origin, Pose.of(body.last_observation.odom)))


def test_every_step_that_ran_ends_with_the_pose_from_the_start(tmp_path, opened):
    """The robot starts at odometry (5, -3) facing +y (yaw 90): the origin. A turn of 90 to the right and a walk of 2 m: 2 m to the
    right, facing 90. A turn of 180 and 3 m: 1 m to the left, facing 270. A turn of 90 to the left and 1.5 m: 1.5 m behind, facing
    180. Each line is from_start of the origin and the capture's odometry after the step's last action, rounded."""
    env, body, _, odometer = an_env(tmp_path, start=(5.0, -3.0, math.pi / 2))
    _, line, _ = step(env, [{"turn": 90}, {"walk": 2}])
    assert line == ("By the robot's own odometry, it is now 0.0 m ahead and 2.0 m to the right, measured from where the trip started (ahead is the "
                    "way it first faced), facing 90 degrees clockwise from the way it first faced.") == expected(odometer, body)
    _, line, _ = step(env, [{"turn": 180}, {"walk": 3}])
    assert "0.0 m ahead and 1.0 m to the left" in line and "facing 270 degrees" in line and line == expected(odometer, body)
    _, line, _ = step(env, [{"turn": -90}, {"walk": 1.5}])
    assert "1.5 m behind and 1.0 m to the left" in line and "facing 180 degrees" in line and line == expected(odometer, body)
    rows = [r["data"] for r in events(tmp_path, EVENT_KIND)]
    assert len(rows) == 3 and odometer.lines == 3
    assert rows[0]["ahead_m"] == pytest.approx(0, abs=1e-9) and rows[0]["right_m"] == pytest.approx(2) and rows[0]["facing"] == pytest.approx(90)
    assert rows[2]["odom"] == {"t_s": body.t, "x_m": body.x, "y_m": body.y, "yaw_rad": body.yaw}
    assert all(r["start"] is None and len(r["text_sha256"]) == 64 for r in rows)
    record = odometer.record()
    assert record["origin"] == {"t_s": 10.0, "x_m": 5.0, "y_m": -3.0, "yaw_rad": math.pi / 2} and record["lines"] == 3
    assert record["last"]["ahead_m"] == pytest.approx(-1.5) and record["words_sha256"] == T.odometry_model_words_sha256()


def test_the_line_reads_the_capture_s_odometry_not_the_step_s_numbers(tmp_path, opened):
    """A walk the controller cut short: the capture's odometry moved 0.7 m though 2 m were asked; the line says 0.7. The source is the
    executor's last observation, as the tracker's."""
    env, body, _, odometer = an_env(tmp_path)
    real = body.call

    def short(request):
        if request.tool == "walk":
            done = real(SimpleNamespace(tool="walk", args={"cap_m": 0.7}))
            return SimpleNamespace(ok=True, value={"walked_m": 2.0, "outcome": "done"})      # what the step says: 2 m
        return real(request)
    env._calls = SimpleNamespace(call=short)
    _, line, _ = step(env, [{"walk": 2}])
    assert "0.7 m ahead and 0.0 m to the right" in line


def test_which_steps_get_the_line(tmp_path, opened):
    """A refused step gets none (nothing ran), a step that ends the episode none, a step whose result holds an error none; observe
    none. Control: a step that ran gets it."""
    env, body, _, odometer = an_env(tmp_path)
    _, line, problems = step(env, [{"fly": 1}])
    assert problems and line is None
    seq = env.called("step", {"actions": [{"walk": 1}]})["seq"]
    env.act("walk", 1)
    result = {"ran": 1, "asked": 2, "results": [], "walked_total_m": 1, "episode_over": False, "error": "a tool failed"}
    assert env.answered(seq, "step", json.dumps(result), value=result) == {}
    seq = env.called("step", {"actions": [{"walk": 1}]})["seq"]
    env.act("walk", 1)
    result = {"ran": 1, "asked": 1, "results": [], "walked_total_m": 1, "episode_over": True}
    assert env.answered(seq, "step", json.dumps(result), value=result) == {}
    _, line, _ = step(env, [{"walk": 1}])                                                     # control
    assert line is not None and "3.0 m ahead" in line
    assert odometer.lines == 1 and len(events(tmp_path, EVENT_KIND)) == 1


def test_with_the_tracked_position_both_lines_in_order_and_a_fix_says_the_start(tmp_path, opened):
    """The robot walks 2 m and turns 90 right before any fix. A fix at (400, 200) facing 90: by it the trip started 20 px below, at
    (400, 220), first facing 0. The tracked line, its start sentence, then the odometry line. A tracked step and a lost step get both
    lines and no start sentence. The fix's record holds the start; the row of the fix's line holds it with the sentence's sha256."""
    env, body, position, odometer = an_env(tmp_path, tracked=True)
    step(env, [{"at": "lost"}, {"walk": 2}, {"turn": 90}])
    _, text, _ = step(env, [{"at": {"point": [400, 200], "facing": 90}}])
    tracked, odometry = text.split(T.ODOMETRY_BREAK)
    start = T.odometry_start(Start((400, 220), 0, True))
    assert start == (" By the position you gave, the trip started at [400, 220] on your map picture, and the way the robot first "
                     "faced is 0 degrees clockwise from the top of the picture.")
    assert tracked == position.line(None) + start and odometry == expected(odometer, body)
    assert tracked.startswith("Tracked by the robot's odometry") and "2.0 m ahead" in odometry
    for at in ("tracked", "lost"):
        _, text, _ = step(env, [{"at": at}, {"walk": 1}])
        tracked, odometry = text.split(T.ODOMETRY_BREAK)
        assert "the trip started" not in tracked and odometry == expected(odometer, body), at
    assert position.fixes[0]["start"]["point"] == pytest.approx([400, 220]) and position.fixes[0]["start"]["inside"] is True
    rows = [r["data"] for r in events(tmp_path, EVENT_KIND)]
    assert [r["start"] is not None for r in rows] == [False, True, False, False]
    assert rows[1]["start"]["text_sha256"] == __import__("hashlib").sha256(start.encode()).hexdigest()
    kinds = [r["kind"] for r in map(json.loads, (tmp_path / "events.jsonl").read_text().splitlines())]
    for i, kind in enumerate(kinds):                       # each odometry row follows its call's tool_result and tracked rows
        if kind == EVENT_KIND:
            assert kinds[i - 2:i] == ["tool_result", TRACKED_KIND]
    assert not [r for r in events(tmp_path, "localization") if r["data"]["source"] not in ("position_fix", "position_tracked")]


def test_a_fix_on_a_map_with_no_scale_says_the_facing_only_and_a_start_off_the_picture_is_said(tmp_path, opened):
    env, body, position, odometer = an_env(tmp_path, tracked=True, notes=None)
    step(env, [{"at": "lost"}, {"walk": 2}, {"turn": 90}])
    _, text, _ = step(env, [{"at": {"point": [400, 200], "facing": 90}}])
    assert text.split(T.ODOMETRY_BREAK)[0].endswith(T.odometry_start(Start(None, 0, None)))
    (tmp_path / "far").mkdir()
    env2, body2, position2, _ = an_env(tmp_path / "far", tracked=True)
    step(env2, [{"at": "lost"}, {"walk": 15}, {"walk": 15}])
    _, text, _ = step(env2, [{"at": {"point": [400, 200], "facing": 0}}])
    assert text.split(T.ODOMETRY_BREAK)[0].endswith(" That starting point is outside your map picture.")
    assert "[400, 500]" in text and position2.fixes[0]["start"]["inside"] is False


def test_no_odometry_where_one_must_be_ends_the_trip(tmp_path, opened):
    """No capture's odometry after an action: NoOdometry ends the trip, never a guess and never a skip. The origin too."""
    env, body, _, odometer = an_env(tmp_path)
    body.last_observation = None                 # an action whose capture holds no odometry
    env._calls = SimpleNamespace(call=lambda request: SimpleNamespace(ok=True, value={"walked_m": 1.0, "outcome": "done"}))
    seq = env.called("step", {"actions": [{"walk": 1}]})["seq"]
    done = env.act("walk", 1)
    assert done["episode_over"] is True and type(env.ended).__name__ == "NoOdometry"
    from mip_nav.trip_position import NoOdometry
    with pytest.raises(NoOdometry):
        TripOdometry(None)


def test_switched_off_no_line_is_sent_and_it_is_a_close_error(tmp_path, monkeypatch):
    """The switch turned off (a function's patch, as before fw-40, or as a switch turned off mid-trip would be): a trip that got this
    far sends no line and no start sentence, and each is a close error of ours. Control: patched open, the same step gets its line."""
    monkeypatch.setattr(T, "ODOMETRY_WORDS_APPROVED", False)
    assert T.ODOMETRY_WORDS_APPROVED is False
    env, body, position, odometer = an_env(tmp_path, tracked=True)
    _, text, _ = step(env, [{"at": {"point": [400, 200], "facing": 0}}, {"walk": 1}])
    assert T.ODOMETRY_BREAK not in text and "the trip started" not in text and text == position.line(None)
    assert [e["message"].split(":")[0] for e in odometer.errors] == ["no start sent after a fix", "no odometry line sent after a step"]
    assert not events(tmp_path, EVENT_KIND)
    monkeypatch.setattr(T, "ODOMETRY_WORDS_APPROVED", True)                  # control (T4: the docstring named it; now it runs)
    (tmp_path / "open").mkdir()
    env, body, position, odometer = an_env(tmp_path / "open", tracked=True)
    _, text, _ = step(env, [{"at": {"point": [400, 200], "facing": 0}}, {"walk": 1}])
    assert T.ODOMETRY_BREAK in text and "the trip started" in text and not odometer.errors
    assert len(events(tmp_path / "open", EVENT_KIND)) == 1


def test_each_row_is_caused_by_its_step_s_tool_call_row(tmp_path, opened):
    """m1: each mip_nav.odometry row names its step's tool_call row as its cause (and follows that call's tool_result row). Control:
    the steps' tool_call rows are distinct, so a cause of the wrong step would not match."""
    env, body, _, odometer = an_env(tmp_path)
    step(env, [{"walk": 1}])
    step(env, [{"fly": 1}])                                  # refused: no line, no row
    step(env, [{"turn": 90}])
    rows = list(map(json.loads, (tmp_path / "events.jsonl").read_text().splitlines()))
    calls = [r["seq"] for r in rows if r["kind"] == "tool_call"]
    odometry = [r for r in rows if r["kind"] == EVENT_KIND]
    assert len(set(calls)) == 3 and [r["cause"] for r in odometry] == [calls[0], calls[2]]
    for r in odometry:
        (result,) = [x for x in rows if x["kind"] == "tool_result" and x["cause"] == r["cause"]]
        assert result["seq"] < r["seq"]


def test_a_walk_the_trip_s_end_cuts_short_still_feeds_the_record_s_last_pose(tmp_path, opened):
    """m6: the walk moves the robot 0.6 m, its capture is taken, then the simulator ends the episode (a trip ending inside the action):
    no line is sent, the trip ends, and result.json's last pose is the capture the robot stands at (0.6 m ahead), not the pose before
    the walk. Control: with no capture held then, the pose fed before stays (never a guess)."""
    env, body, _, odometer = an_env(tmp_path)
    step(env, [{"walk": 1}])
    real = body.call

    def cut(request):
        real(SimpleNamespace(tool="walk", args={"cap_m": 0.6}))          # the robot moved and was captured
        raise RuntimeError("the simulator ended the episode")
    env._calls = SimpleNamespace(call=cut)
    done = env.act("walk", 2)
    assert done["episode_over"] is True and env.ended is not None
    assert odometer.record()["last"]["ahead_m"] == pytest.approx(1.6) and odometer.lines == 1
    (tmp_path / "none").mkdir()
    env2, body2, _, odometer2 = an_env(tmp_path / "none")
    step(env2, [{"walk": 1}])

    def cut_blind(request):
        body2.last_observation = None
        raise RuntimeError("the simulator ended the episode")
    env2._calls = SimpleNamespace(call=cut_blind)
    env2.act("walk", 2)
    assert odometer2.record()["last"]["ahead_m"] == pytest.approx(1.0)
