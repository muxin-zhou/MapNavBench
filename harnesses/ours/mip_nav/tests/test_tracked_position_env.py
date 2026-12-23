"""The tracked position through the env's verbs, with no CLI (P35, ``position=tracked``; the gate patched open in this process, as a
test may): each form of the at accepted and each refusal with its words (no at, an at not first, two of them, tracked with no fix,
a point outside, a facing that is no number, localize asked for under the option), the line after a step as the tracker's numbers,
the localization rows a fix and a tracked write (and lost none), the event row per step, the marked map, and the gate switched off by a
patch (the code sets it on since fw-38)."""
import json
import math
from types import SimpleNamespace

import pytest

import mapnav_agent.tools as T
from mapnav_agent.events import EventLog
from mapnav_agent.pictures import map_picture, position_box
from mapnav_toolkit.runtime import OdomPose
from mapnav_toolkit.tracked_position import Pose, Tracker

from mip_nav.env import Map2WorldEnv
from mip_nav.trip import MipNavBudgets
from mip_nav.trip_position import EVENT_KIND, FIX_SOURCE, TRACKED_SOURCE, TripPosition

PICTURE = (800, 400)
NOTES = {"scale_bar": {"present": True, "meters_per_image_width": 80.0}}       # 0.1 m a pixel
SEES = ("request", "rgb:*", "tool_result:observe", "tool_result:step", "odometry", "map_image", "map_text")
ACTIONS = ("at", "declare_unreachable")


@pytest.fixture
def opened(monkeypatch):
    monkeypatch.setattr(T, "TRACKED_POSITION_WORDS_APPROVED", True)


class Body:
    """The robot's own odometry, moved by the stub's walks and turns (a turn to the right lowers the yaw)."""

    def __init__(self):
        self.x = self.y = self.yaw = 0.0
        self.t = 10.0
        self.last_observation = self._observation()

    def _observation(self):
        return SimpleNamespace(odom=OdomPose(self.t, self.x, self.y, self.yaw))

    def call(self, request):
        self.t += 1.0
        if request.tool == "walk":
            metres = float(request.args["cap_m"])
            self.x += metres * math.cos(self.yaw)
            self.y += metres * math.sin(self.yaw)
            self.last_observation = self._observation()
            return SimpleNamespace(ok=True, value={"walked_m": metres, "outcome": "done"})
        degrees = float(request.args["degrees"])
        self.yaw -= math.radians(degrees)
        self.last_observation = self._observation()
        return SimpleNamespace(ok=True, value={"turned_deg": degrees})


def an_env(tmp_path, *, notes=NOTES, sent_map=None, step_actions=ACTIONS):
    body = Body()
    trip = SimpleNamespace(events=EventLog(tmp_path / "events.jsonl", lambda: 0.0, harness="mip_nav"), ledger=None,
                           budgets=MipNavBudgets(), dir=tmp_path, calls=1, request="Go", view_size="640x360", start_pose=None,
                           parse_text=None, oracle=None, tells_pose=False, reads=0, sees=SEES, tool_input="rgb", executor=body,
                           step_actions=tuple(step_actions), picture=PICTURE, routes_topo=None, map_turn_text=None)
    trip.stop = lambda: trip.calls
    actions = SimpleNamespace(walked_m=0.0, looks=0, executor=body)
    position = TripPosition(PICTURE, notes, tmp_path / "tracked_position")
    env = Map2WorldEnv(trip, actions, SimpleNamespace(call=body.call), sent_map=sent_map, first_channels=("request",),
                       position=position)
    return env, trip, body, position


def step(env, actions):
    """One step as step.py runs it: called, check (refused whole), each act in order (halting on a refusal), answered; (the
    result's text, the line or None, the problems)."""
    seq = env.called("step", {"actions": actions})["seq"]
    problems = env.check(actions, outside=[])["problems"]
    if problems:
        env.answered(seq, "step", "; ".join(problems), refused=True)
        return None, None, problems
    entries = []
    for action in actions:
        (kind, value), = action.items()
        done = env.act(kind, value)
        entries.append(done["entry"])
        if "refused" in done["entry"] or done["episode_over"]:
            break
    result = {"ran": len(entries), "asked": len(actions), "results": entries, "walked_total_m": 0, "episode_over": False}
    answer = env.answered(seq, "step", json.dumps(result), value=result)
    return result, answer.get("map_now"), []


def events(tmp_path, kind):
    return [r for r in map(json.loads, (tmp_path / "events.jsonl").read_text().splitlines()) if r["kind"] == kind]


def test_each_form_is_accepted_and_the_line_is_the_tracker_s_numbers(tmp_path, opened):
    """A fix at (400, 200) facing 0; a turn of 90 to the right and a walk of 2 m: tracked at (420, 200) facing 90, about 2 m walked. A
    tracked keeps it (a walk of 1 m more: (430, 200), 3 m). A new fix far away, (100, 100) facing 0: the check's numbers (the carried
    point (430, 200) facing 90, about 3 m walked, 345 px = 34.5 m away, the facing -90). Lost: no tracked position. The same numbers
    from the tracker itself. Control: with no at, the step is refused (below)."""
    env, trip, body, position = an_env(tmp_path)
    _, line, problems = step(env, [{"at": {"point": [400, 200], "facing": 0}}, {"turn": 90}, {"walk": 2}])
    assert problems == [] and line == ("Tracked by the robot's odometry from the position you gave: at [420, 200] on your map "
                                       "picture, facing 90 degrees; about 2 m walked since you gave it.")
    _, line, _ = step(env, [{"at": "tracked"}, {"walk": 1}])
    assert line == ("Tracked by the robot's odometry from the position you gave: at [430, 200] on your map picture, facing 90 "
                    "degrees; about 3 m walked since you gave it.")
    _, line, _ = step(env, [{"at": {"point": [100, 100], "facing": 0}}])
    assert line == ("Tracked by the robot's odometry from the position you gave: at [100, 100] on your map picture, facing 0 degrees; "
                    "about 0 m walked since you gave it. Your last position, carried to the moment you gave this one, was at [430, 200] "
                    "facing 90 degrees, about 3 m walked: 345 pixels (34.5 m) from the point you gave; the facing you gave differs from it "
                    "by -90 degrees (positive: clockwise).")
    _, line, _ = step(env, [{"at": "lost"}, {"walk": 1}])
    assert line == T.TRACKED_LOST
    # the tracker on its own, fed the same odometry: the same numbers
    t, _ = Tracker(PICTURE, 0.1).fixed((400, 200), 0, Pose(0, 0, 0))
    t = t.moved(Pose(0, 0, -math.pi / 2)).moved(Pose(0, -2, -math.pi / 2)).moved(Pose(0, -3, -math.pi / 2))
    _, check = t.fixed((100, 100), 0, Pose(0, -3, -math.pi / 2))
    assert round(check.distance_px) == 345 and math.isclose(check.facing_difference, -90)
    rows = events(tmp_path, EVENT_KIND)
    assert [r["data"]["form"] for r in rows] == ["fix", "tracked", "fix", "lost"]
    assert [r["data"]["tracked"]["point"] if r["data"]["tracked"] else None for r in rows][:3] == [
        pytest.approx([420, 200]), pytest.approx([430, 200]), pytest.approx([100, 100])]
    assert rows[3]["data"]["tracked"] is None and all(r["data"]["text_sha256"] for r in rows)
    assert rows[2]["data"]["check"]["distance_m"] == pytest.approx(34.5, abs=0.05)
    record = position.record(tmp_path)
    assert record["forms"] == {"fix": 2, "tracked": 1, "lost": 1} and record["steps"] == 4 and record["lines"] == 4
    assert [f["point"] for f in record["fixes"]] == [[400.0, 200.0], [100.0, 100.0]] and record["fixes"][0]["check"] is None
    assert record["m_per_px"] == 0.1 and record["scale_source"] == "map_notes.scale_bar.meters_per_image_width"


def test_a_fix_is_a_counted_localization_a_tracked_one_is_not_and_lost_writes_none(tmp_path, opened):
    env, trip, body, _ = an_env(tmp_path)
    step(env, [{"at": {"point": [400, 200], "facing": 0}}, {"walk": 1}])
    step(env, [{"at": "tracked"}])
    step(env, [{"at": "lost"}])
    located = events(tmp_path, "localization")
    assert [(r["data"]["source"], r["data"]["counted"]) for r in located] == [(FIX_SOURCE, True), (TRACKED_SOURCE, False)]
    assert located[0]["data"]["map_point"] == [0.5, 0.5] and located[0]["data"]["t_s"] == 10.0
    assert located[1]["data"]["map_point"] == pytest.approx([0.5, 190 / 400]) and located[1]["data"]["loc_index"] is None
    assert located[1]["data"]["t_s"] == 11.0                                 # the capture the robot stands at after the walk
    assert env.localized == [{"point": [400.0, 200.0], "map_point": [0.5, 0.5], "source": FIX_SOURCE}]


@pytest.mark.parametrize("actions, words", [
    ([{"walk": 1}], T.AT_FIRST),                                                            # no at
    ([{"turn": 30}, {"at": "lost"}], T.AT_FIRST),                                           # an at, not first
    ([{"at": "lost"}, {"at": "lost"}], T.AT_ONCE),                                          # two of them
    ([{"at": "tracked"}], T.AT_NONE),                                                       # tracked with no fix
    ([{"at": {"point": [801, 10], "facing": 0}}], "[x, y] is outside your map picture (800 x 400 pixels)"),
    ([{"at": {"point": [10, 10], "facing": "north"}}], T.AT_FACING),                       # a facing that is no number
    ([{"at": {"point": [10, 10], "facing": 361}}], T.AT_FACING),
    ([{"at": {"point": [10, 10]}}], T.AT_SHAPE),
    ([{"at": "somewhere"}], T.AT_SHAPE),
    ([{"at": "lost"}, {"localize": [10, 10]}], 'must be {"walk": m}, {"turn": d}, {"declare_unreachable": "<why>"} or '),
])
def test_each_refusal_is_said_in_its_words_and_nothing_runs(tmp_path, opened, actions, words):
    env, trip, body, position = an_env(tmp_path)
    before = (body.x, body.y, body.yaw)
    _, line, problems = step(env, actions)
    assert line is None and any(words in p for p in problems), problems
    assert (body.x, body.y, body.yaw) == before and position.tracker.fix is None and events(tmp_path, "localization") == []
    (row,) = events(tmp_path, EVENT_KIND)
    assert row["data"]["refused"] and row["data"]["form"] is None and position.refused_steps == 1


def test_control_the_same_instrument_accepts_each_form(tmp_path, opened):
    """The refusals above are not a dead instrument: the same env runs a fix, then tracked, then lost."""
    env, *_ = an_env(tmp_path)
    for actions in ([{"at": {"point": [10, 10], "facing": 360}}], [{"at": "tracked"}], [{"at": "lost"}]):
        assert step(env, actions)[2] == []


def test_with_no_scale_the_line_says_the_facing_and_the_metres(tmp_path, opened):
    env, *_ = an_env(tmp_path, notes={"scale_bar": {"present": False}})
    _, line, _ = step(env, [{"at": {"point": [400, 200], "facing": 350}}, {"turn": 20}, {"walk": 1.25}])
    assert line == ("Tracked by the robot's odometry from the position you gave: facing 10 degrees; about 1.3 m walked since you gave it. "
                    "Your map has no scale bar the harness can read, so the point is not tracked.")


def test_a_point_carried_off_the_picture_is_said_and_not_drawn(tmp_path, opened):
    env, trip, body, position = an_env(tmp_path)
    _, line, _ = step(env, [{"at": {"point": [400, 20], "facing": 0}}, {"walk": 5}])
    assert line.endswith("at [400, -30] on your map picture, facing 0 degrees; about 5 m walked since you gave it. That point is outside "
                         "your map picture.")
    assert position.mark() is None


def test_observe_map_sends_the_marked_picture_while_a_position_is_tracked(tmp_path, opened):
    """Before any fix: the plain map. After a fix: the map with the mark, kept under tracked_position/ and named with its sha256 on the
    call's row; its pixels differ from the plain map's only inside the mark's box. After lost: the plain map again."""
    from PIL import Image, ImageChops
    import numpy as np
    source = tmp_path / "level.png"
    Image.fromarray(np.random.default_rng(3).integers(0, 256, size=(PICTURE[1], PICTURE[0], 3), dtype=np.uint8)).save(source)
    sent = map_picture(source, None, tmp_path / "inputs")
    env, trip, body, position = an_env(tmp_path, sent_map=sent)

    def observe():
        seq = env.called("observe", {"target": "map"})["seq"]
        got = env.map()
        env.answered(seq, "observe", "map")
        return got
    first = observe()
    assert "jpeg" in first, (first, env.ended)
    again = env.map()
    assert "jpeg" in again, (again, env.ended)
    assert first["jpeg"] == again["jpeg"]                     # control: no fix, the plain map twice
    plain = open(sent["sent"], "rb").read()
    step(env, [{"at": {"point": [300, 150], "facing": 45}}])
    marked = observe()
    assert "jpeg" in marked, (marked, env.ended)
    import base64
    assert base64.b64decode(marked["jpeg"]) != plain
    (kept,) = position.pictures
    assert kept["path"].endswith("tracked_position/map_0001.jpg") and kept["point"] == [300.0, 150.0] and kept["facing"] == 45.0
    rows = [r for r in events(tmp_path, EVENT_KIND) if r["data"]["tool"] == "observe"]
    assert rows[0]["data"]["picture"] == "tracked_position/map_0001.jpg" and rows[0]["data"]["picture_sha256"] == kept["sha256"]
    assert rows[0]["data"]["mark"] == [300.0, 150.0, 45.0]                 # the numbers the picture check holds the file to
    with Image.open(sent["png"]) as a:
        from mapnav_agent.pictures import mark_position
        drawn = mark_position(a, 300, 150, 45)
        box = ImageChops.difference(a.convert("RGB"), drawn).getbbox()
    left, top, right, bottom = position_box(300, 150)
    assert box is not None and left <= box[0] and top <= box[1] and box[2] <= right + 1 and box[3] <= bottom + 1
    step(env, [{"at": "lost"}])
    assert base64.b64decode(observe()["jpeg"]) == plain


def a_map(tmp_path):
    from PIL import Image
    import numpy as np
    tmp_path.mkdir(parents=True, exist_ok=True)
    source = tmp_path / "level.png"
    Image.fromarray(np.random.default_rng(3).integers(0, 256, size=(PICTURE[1], PICTURE[0], 3), dtype=np.uint8)).save(source)
    return map_picture(source, None, tmp_path / "inputs")


def observe_map(env):
    """observe("map") as observe.py runs it: called, the map verb, answered; the picture's bytes sent."""
    import base64
    seq = env.called("observe", {"target": "map"})["seq"]
    got = env.map()
    env.answered(seq, "observe", "map")
    return base64.b64decode(got["jpeg"])


def test_with_the_gate_closed_no_line_and_no_mark_is_sent_and_each_is_a_close_error(tmp_path, monkeypatch, opened):
    """The gate closed after a fix (the switch is read at each line and each picture): the step's line is not sent, and an
    observe("map") inside its call sends the plain map, byte for byte; each is a close error naming the gate. Control: the same
    observe with the gate open sends the marked map."""
    sent = a_map(tmp_path)
    plain = open(sent["sent"], "rb").read()
    env, trip, body, position = an_env(tmp_path, sent_map=sent)
    assert step(env, [{"at": {"point": [400, 200], "facing": 0}}])[1] is not None
    assert observe_map(env) != plain                                                     # control: open, the mark goes
    monkeypatch.setattr(T, "TRACKED_POSITION_WORDS_APPROVED", False)
    _, line, _ = step(env, [{"at": "tracked"}])
    assert line is None and len(position.errors) == 1 and T.TRACKED_POSITION_GATE in position.errors[0]["message"]
    assert position.mark() is not None and observe_map(env) == plain
    assert len(position.errors) == 2 and position.errors[1]["message"].startswith("no marked map sent: ")
    assert T.TRACKED_POSITION_GATE in position.errors[1]["message"] and len(position.pictures) == 1


def test_no_scale_and_a_point_off_the_picture_send_the_plain_map(tmp_path, opened):
    """S1: the mark goes only while the tracked point lies on the picture. With no scale bar (the facing tracked, no point) and with
    a point carried off the picture, observe("map") sends the plain map byte for byte. Control: the same trip, back on the picture
    by a new fix, sends the marked map."""
    sent = a_map(tmp_path / "a")
    plain = open(sent["sent"], "rb").read()
    env, *_ = an_env(tmp_path / "a", notes={"scale_bar": {"present": False}}, sent_map=sent)
    step(env, [{"at": {"point": [400, 200], "facing": 0}}, {"turn": 30}, {"walk": 1}])
    assert observe_map(env) == plain
    sent = a_map(tmp_path / "b")
    plain = open(sent["sent"], "rb").read()
    env, trip, body, position = an_env(tmp_path / "b", sent_map=sent)
    step(env, [{"at": {"point": [790, 200], "facing": 90}}, {"walk": 2}])                 # carried to (810, 200)
    assert position.tracker.now().inside is False and observe_map(env) == plain
    step(env, [{"at": {"point": [700, 200], "facing": 90}}])
    assert observe_map(env) != plain                                                       # control


def test_the_far_edges_of_the_picture_are_on_it(tmp_path, opened):
    """inside holds the picture's far edges, x = W and y = H, as localize's bounds do: a point carried exactly there is drawn."""
    sent = a_map(tmp_path)
    plain = open(sent["sent"], "rb").read()
    env, trip, body, position = an_env(tmp_path, sent_map=sent)
    step(env, [{"at": {"point": [790, 400], "facing": 90}}, {"walk": 1}])                  # carried to (800, 400): the corner
    tracked = position.tracker.now()
    assert tracked.point == pytest.approx((800, 400)) and tracked.inside is True and position.mark() is not None
    assert observe_map(env) != plain


def test_a_kept_tracked_off_the_picture_writes_its_row_with_no_map_point_and_the_trip_goes_on(tmp_path, opened):
    env, trip, body, position = an_env(tmp_path)
    step(env, [{"at": {"point": [790, 200], "facing": 90}}, {"walk": 2}])                 # carried to (810, 200)
    _, line, problems = step(env, [{"at": "tracked"}, {"turn": 180}])
    assert problems == [] and line is not None and env.ended is None
    (kept,) = [r["data"] for r in events(tmp_path, "localization") if r["data"]["source"] == TRACKED_SOURCE]
    assert kept["counted"] is False and "map_point" not in kept and kept["t_s"] is not None


def test_a_tracked_step_holds_as_many_moves_as_any_other(tmp_path, opened):
    """m7: the step's limit (max_step_actions) counts the actions after the at. Control: one move more is refused in the limit's
    words."""
    env, trip, body, position = an_env(tmp_path)
    most = trip.budgets.max_step_actions
    assert step(env, [{"at": {"point": [400, 200], "facing": 0}}, *[{"turn": 10}] * most])[2] == []
    _, _, problems = step(env, [{"at": "tracked"}, *[{"turn": 10}] * (most + 1)])
    assert problems == [f"actions: at most {most} actions per step"]


def test_an_action_with_no_odometry_after_it_is_never_skipped(tmp_path, opened):
    from mip_nav.trip_position import NoOdometry
    position = TripPosition(PICTURE, NOTES, tmp_path / "p")
    with pytest.raises(NoOdometry):
        position.moved(None)
