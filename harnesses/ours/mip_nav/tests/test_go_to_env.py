"""The go_to action through the env's verbs (round 3 T5, ``go_to=point``), with no CLI and no model: the real action tools and the real
point controller over the toolkit's box world (``go_to_world``), the gate patched open in this process (as the code sets it too, on
since the owner's yes for test rows, docs/DECISIONS.md fw-42; the patch keeps these tests off the default). The distance measured is the scene's for points of each view, at both view sizes; the robot stops
the controller's stop distance short of a near point, walks the cap toward a far one, and says a blocked approach; each refusal runs
nothing; the episode's end, the trackers, the rows and the record."""
import math

import pytest

import mapnav_agent.tools as T
from mapnav_agent.channels import ChannelError
from mapnav_toolkit.controller import WalkLimits
from mapnav_toolkit.runtime import BudgetLimits, Ledger
from mapnav_toolkit.testing.fake_world import Box, FakeParams

from mip_nav.trip_go_to import EVENT_KIND, REFUSAL_KINDS
from mip_nav.trip_odometry import EVENT_KIND as ODOMETRY_KIND, TripOdometry
from mip_nav.trip_position import TripPosition

from go_to_world import AHEAD_WALL, LARGE, RIGHT_WALL, SEES, a_world, observe, rows, sent_size, step

BEHIND_WALL = Box(-4.4, -4.0, -10.0, 10.0, height_m=2.0)     # its near face 4.0 m behind the robot's origin
LEFT_WALL = Box(-2.0, 2.0, 2.0, 2.4, height_m=2.0)           # its near face 2.0 m to the robot's left
FOUR = (AHEAD_WALL, RIGHT_WALL, BEHIND_WALL, LEFT_WALL)
DISTANCES = {"ahead": 5.0, "right": 3.0, "behind": 4.0, "left": 2.0}
BEARINGS = {"ahead": 0.0, "right": 90.0, "behind": 180.0, "left": -90.0}


@pytest.fixture
def opened(monkeypatch):
    monkeypatch.setattr(T, "GO_TO_WORDS_APPROVED", True)


def centre(env, label):
    width, height = sent_size(env, label)
    return [width / 2, height / 2]


def go(label, point):
    return {"go_to": {"view": label, "point": point}}


def unmoved(adapter, controller, before):
    """Nothing ran: the robot stands where it stood, no walk was asked of the simulator, the controller has not captured again."""
    return (adapter.sim.x, adapter.sim.y, adapter.sim.yaw) == (0.0, 0.0, 0.0) and not adapter.sim.walks \
        and controller.last_observation.id == before


@pytest.mark.parametrize("params, view_size, sent", [(None, "640x360", (96, 54)), (LARGE, "640x360", (640, 360)),
                                                     (LARGE, "full", (960, 540))])
def test_each_view_s_centre_is_measured_at_the_scene_s_distance_and_bearing(tmp_path, opened, params, view_size, sent):
    """Walls across each camera's axis at 5, 3, 4 and 2 m from the robot's origin. The centre of each picture as sent is that camera's
    principal point in the frame at every view size (96 x 54 frames sent as they are, 960 x 540 frames fitted to 640 x 360 or sent
    full), so each centre is aimed at that view's bearing (0, 90, 180, -90) and measured at its wall's distance, by depth. Nothing
    moves while it is aimed."""
    env, controller, adapter, _ = a_world(tmp_path, FOUR, params=params, view_size=view_size)
    look = observe(env)
    assert [view["label"] for view in look["views"]] == list(DISTANCES)
    before = controller.last_observation.id
    for label, distance in DISTANCES.items():
        assert sent_size(env, label) == sent
        aim = env._go_to_aim({"view": label, "point": centre(env, label)})
        frame = (params or FakeParams()).width_px, (params or FakeParams()).height_px
        assert aim["pixel"] == [(frame[0] - 1) / 2, (frame[1] - 1) / 2] and aim["frame"] == list(frame)
        assert aim["range_source"] == "depth" and aim["measured_m"] == pytest.approx(distance, abs=2e-3)
        assert math.isclose(((aim["bearing_deg"] - BEARINGS[label] + 180) % 360) - 180, 0, abs_tol=0.6)
    assert unmoved(adapter, controller, before)


@pytest.mark.parametrize("label, pose", [("ahead", (4.0, 0.0, 0.0)), ("right", (0.0, -2.0, -90.0))])
def test_a_go_to_walks_to_the_marked_point_and_its_entry_is_the_controller_s_numbers(tmp_path, opened, label, pose):
    """A go_to to the centre of the ahead picture (the wall 5.0 m off) and, in another trip, of the right one (3.0 m): the robot turns to
    face the point and stops the controller's stop distance (1 m) short of it, at (4, 0) facing ahead, at (0, -2) facing right. The
    entry as sent: the action as given, measured_m, turned_deg, walked_m, blocked, from the go_to tool's own value (its tool_result
    row), rounded as walk's numbers are; walked_total_m counts the metres."""
    env, controller, adapter, _ = a_world(tmp_path, params=LARGE)
    observe(env)
    point = centre(env, label)
    result, _, problems = step(env, [go(label, point)])
    assert problems == []
    entry, = result["results"]
    assert list(entry) == ["go_to", "measured_m", "turned_deg", "walked_m", "left_m", "blocked"]
    tool = [r for r in rows(tmp_path, "tool_result") if r["data"]["tool"] == "go_to"][-1]["x"]["value"]
    assert entry == {"go_to": {"view": label, "point": point}, "measured_m": round(tool["measured_m"], 1),
                     "turned_deg": round(tool["turned_deg"]), "walked_m": round(tool["walked_m"], 1),
                     "left_m": round(tool["left_m"], 1), "blocked": False}
    assert tool["left_m"] == pytest.approx(tool["measured_m"] - tool["walked_m"], abs=0.01)       # straight: measured less walked
    assert tool["measured_m"] == pytest.approx(DISTANCES[label], abs=2e-3) and tool["range_source"] == "depth"
    assert tool["walked_m"] == pytest.approx(DISTANCES[label] - controller.params.default_stop_distance_m, abs=2e-3)
    assert entry["turned_deg"] == round(BEARINGS[label])
    assert (adapter.sim.x, adapter.sim.y) == (pytest.approx(pose[0], abs=2e-3), pytest.approx(pose[1], abs=2e-3))
    assert math.degrees(adapter.sim.yaw) == pytest.approx(pose[2], abs=0.6)
    assert result["walked_total_m"] == entry["walked_m"] and env._actions.walked_m == pytest.approx(tool["walked_m"])


def test_two_points_are_measured_apart_by_their_own_distances(tmp_path, opened):
    """Two points of the same look, a near wall to the right (3.0 m) and a far one ahead (5.0 m), aimed with no motion: two
    distances, each the scene's. A measurement that ignores the point cannot give both."""
    env, *_ = a_world(tmp_path)
    observe(env)
    near = env._go_to_aim({"view": "right", "point": centre(env, "right")})["measured_m"]
    far = env._go_to_aim({"view": "ahead", "point": centre(env, "ahead")})["measured_m"]
    assert near == pytest.approx(3.0, abs=2e-3) and far == pytest.approx(5.0, abs=2e-3)


def test_a_far_point_is_walked_to_the_cap_and_the_cap_is_the_longest_walk_held_to_the_approach_cap(tmp_path, opened):
    """A wall 12 m ahead with the trip's longest walk 3 m: measured 12.0, the robot walks the cap, 3 m. With a longest walk of 30 m and
    the controller's approach cap 2.5 m, the cap is 2.5 m."""
    env, controller, adapter, _ = a_world(tmp_path, (Box(12.0, 12.4, -20, 20, height_m=3.0),), longest_walk_m=3.0)
    observe(env)
    result, _, _ = step(env, [go("ahead", centre(env, "ahead"))])
    entry, = result["results"]
    assert entry["measured_m"] == 12 and entry["walked_m"] == 3 and math.hypot(adapter.sim.x, adapter.sim.y) == pytest.approx(3.0, abs=1e-6)
    assert env._go_to.cap_m == 3.0
    env, controller, adapter, _ = a_world(tmp_path / "b", (Box(12.0, 12.4, -20, 20, height_m=3.0),), longest_walk_m=30.0,
                                          limits=WalkLimits(approach_cap_m=2.5))
    observe(env)
    result, _, _ = step(env, [go("ahead", centre(env, "ahead"))])
    assert env._go_to.cap_m == 2.5 and result["results"][0]["walked_m"] == 2.5 and math.hypot(adapter.sim.x, adapter.sim.y) == pytest.approx(2.5, abs=1e-6)


def test_a_blocked_approach_says_so_and_ends_the_step(tmp_path, opened):
    """A box no camera sees (only the walk's safety stop finds it) 2 m ahead, the wall 5 m: the approach is stopped 1.6 m on (2.0 - the
    robot's 0.1 m radius - the 0.3 m safety stop), its entry says blocked, and the step's declare_arrival after it does not run."""
    hidden = Box(2.0, 2.2, -1.0, 1.0, visible=False)
    env, controller, adapter, _ = a_world(tmp_path, (AHEAD_WALL, hidden))
    observe(env)
    result, _, _ = step(env, [go("ahead", centre(env, "ahead")), {"declare_arrival": "here"}])
    assert result["ran"] == 1 and env.arrival is None
    entry, = result["results"]
    assert entry["blocked"] is True and entry["walked_m"] == 1.6 and entry["measured_m"] == 5
    row, = rows(tmp_path, EVENT_KIND)
    assert row["data"]["ending"] == "blocked" and "executor safety stop" in row["data"]["blocked_note"]


def test_go_to_then_declare_arrival_in_one_step(tmp_path, opened):
    """[go_to, declare_arrival] in one step: both run, the arrival is declared after the walk."""
    env, controller, adapter, _ = a_world(tmp_path)
    observe(env)
    result, _, problems = step(env, [go("ahead", centre(env, "ahead")), {"declare_arrival": "the wall is right ahead"}])
    assert problems == [] and result["ran"] == 2 and env.arrival is not None
    assert result["results"][1] == {"declare_arrival": "the wall is right ahead"} and adapter.sim.x == pytest.approx(4.0, abs=2e-3)


@pytest.mark.parametrize("actions, kind", [
    ([{"go_to": 5}], "shape"), ([{"go_to": {"view": "ahead"}}], "shape"), ([{"go_to": {"view": "ahead", "point": [1, 2, 3]}}], "shape"),
    ([{"go_to": {"view": " ", "point": [1, 2]}}], "shape"),
    ([{"turn": 30}, {"go_to": {"view": "ahead", "point": [48, 27]}}], "no_look"),
    ([{"walk": 1}, {"go_to": {"view": "ahead", "point": [48, 27]}}], "no_look"),
    ([{"go_to": {"view": "front", "point": [48, 27]}}], "view"),
    ([{"go_to": {"view": "ahead", "point": [97, 27]}}], "point"), ([{"go_to": {"view": "ahead", "point": [-1, 27]}}], "point"),
    ([{"go_to": {"view": "ahead", "point": [48, 54.5]}}], "point"),
    ([{"go_to": {"view": "ahead", "point": [48, 0]}}], "no_depth"),
])
def test_each_refusal_at_the_check_runs_nothing(tmp_path, opened, actions, kind):
    """Each refusal of a go_to, by the step's check before anything of the step runs, in its words: the shape; no fresh look by the
    step's own list (a turn or a walk before it); a view the last look does not have (its views named); a point off the picture as
    sent (its size named); a point where the depth camera has no return (the sky above the wall). The robot does not move and the
    controller does not capture; the refusal is counted by its kind."""
    env, controller, adapter, _ = a_world(tmp_path)
    observe(env)
    before = controller.last_observation.id
    result, _, problems = step(env, actions)
    words = {"shape": T.GO_TO_SHAPE_REFUSAL, "no_look": T.GO_TO_NO_LOOK, "view": T.go_to_view_refusal(["ahead", "right", "behind", "left"]),
             "point": T.go_to_point_refusal(96, 54), "no_depth": T.GO_TO_NO_DEPTH}[kind]
    assert result is None and problems == [f"actions[{len(actions) - 1}]: {words}"]
    assert unmoved(adapter, controller, before)
    assert env._go_to.record()["refusals"] == {k: int(k == kind) for k in REFUSAL_KINDS} and env._go_to.ran == 0
    assert not [r for r in rows(tmp_path, "tool_call") if r["data"]["tool"] == "go_to"] and not rows(tmp_path, EVENT_KIND)


def test_the_picture_s_edges_are_inside_it(tmp_path, opened):
    """Control for the point's refusal: a point on the picture's corner (0, 0) and on its far corner (W, H) is inside it; each is aimed
    (the far corner sees the ground: a range by depth), with no motion."""
    env, *_ = a_world(tmp_path)
    observe(env)
    assert env._go_to_aim({"view": "ahead", "point": [96, 54]})["pixel"] == [95.0, 53.0]
    assert isinstance(env._go_to_aim({"view": "ahead", "point": [0, 54]}), dict)
    assert env._go_to_aim({"view": "ahead", "point": [0, 0]}) == T.GO_TO_NO_DEPTH       # the sky at the top corner


def test_no_look_yet_and_no_look_since_the_robot_moved_are_refused(tmp_path, opened):
    """Before any look, and after a step that walked, a go_to is refused at the check by the robot's state (no list shows it); control:
    after a new look it runs."""
    env, controller, adapter, _ = a_world(tmp_path)
    _, _, problems = step(env, [go("ahead", [48, 27])])
    assert problems == [f"actions[0]: {T.GO_TO_NO_LOOK}"]
    observe(env)
    step(env, [{"walk": 1}])
    _, _, problems = step(env, [go("ahead", [48, 27])])
    assert problems == [f"actions[0]: {T.GO_TO_NO_LOOK}"] and adapter.sim.x == pytest.approx(1.0)
    observe(env)
    result, _, problems = step(env, [go("ahead", [48, 27])])
    assert problems == [] and result["results"][0]["walked_m"] == 3 and env._go_to.record()["refusals"]["no_look"] == 2


def test_at_the_tool_no_fresh_look_and_no_depth_are_refused_before_any_motion(tmp_path, opened):
    """The rules hold at the action too, where no check came first: a go_to the env runs after a walk of the same step (as an outside
    tool's motion would come) is refused in GO_TO_NO_LOOK; the registry's go_to tool itself (``ActionTools.go_to``) refuses no fresh
    look and a pixel with no depth return before the controller moves."""
    from mapnav_agent.tools import BAD_TARGET, UNKNOWN_VIEW, ToolRefusal
    env, controller, adapter, _ = a_world(tmp_path, (Box(5.0, 5.4, -10.0, 10.0, height_m=1.0),))    # a low wall: sky above it
    observe(env)
    seq = env.called("step", {"actions": []})["seq"]
    env.act("walk", 2)
    done = env.act("go_to", {"view": "ahead", "point": [48, 27]})
    assert done["entry"] == {"go_to": {"view": "ahead", "point": [48, 27]}, "refused": T.GO_TO_NO_LOOK}
    assert adapter.sim.x == pytest.approx(2.0) and len(adapter.sim.walks) == 1
    env.answered(seq, "step", "{}", value={})
    tools = env._actions
    with pytest.raises(ToolRefusal) as refused:
        tools.go_to("front_b000", (47.5, 26.5), 5.0)
    assert (refused.value.code, refused.value.message) == (UNKNOWN_VIEW, T.GO_TO_NO_LOOK)
    observe(env)
    walks = len(adapter.sim.walks)
    with pytest.raises(ToolRefusal) as refused:
        tools.go_to("front_b000", (47.5, 0.0), 5.0)
    assert (refused.value.code, refused.value.message) == (BAD_TARGET, T.GO_TO_NO_DEPTH)
    with pytest.raises(ToolRefusal) as refused:
        tools.go_to("front_b999", (47.5, 26.5), 5.0)
    assert refused.value.message == T.go_to_view_refusal(["ahead", "right", "behind", "left"])
    assert len(adapter.sim.walks) == walks and adapter.sim.x == pytest.approx(2.0)
    answer = tools.go_to("front_b000", (47.5, 26.5), 5.0)                     # control: the same tool runs on a fresh look
    assert answer.value["outcome"] == "cap_reached" and adapter.sim.x == pytest.approx(4.0, abs=2e-3)   # 3 m off: 2 m on


@pytest.mark.parametrize("cause", ["area", "budget"])
def test_a_go_to_can_end_the_episode_as_a_walk_can(tmp_path, opened, cause):
    """The simulator ends the episode 1.5 m into the approach (the robot left the area), or the ledger's distance cap of 1.5 m: the trip
    ends there, as a walk's would (episode_ended, or the budget's limit row); the step's result says the episode is over and its
    go_to row says the trip's end cut it short."""
    ledger = Ledger(BudgetLimits(max_distance_m=1.5)) if cause == "budget" else None
    params = FakeParams(ends_episode_at_m=1.5) if cause == "area" else None
    env, controller, adapter, _ = a_world(tmp_path, params=params, ledger=ledger)
    observe(env)
    result, _, _ = step(env, [go("ahead", centre(env, "ahead"))])
    assert result["episode_over"] is True and env.ended is not None
    termination = getattr(env.ended, "termination", None)
    assert termination == ("episode_ended" if cause == "area" else "execution_budget")
    row, = rows(tmp_path, EVENT_KIND)
    assert row["data"]["ending"] == "trip_ended" and row["data"]["measured_m"] == pytest.approx(5.0, abs=2e-3)
    if cause == "budget":
        assert [r for r in rows(tmp_path, "limit")]


def test_the_trackers_are_fed_after_a_go_to(tmp_path, opened):
    """With position tracked and the odometry line: a fix, then a go_to to the right wall (3 m: the robot turns right and walks 2 m).
    The tracked position moved by the robot's own odometry (the fix at (400, 200) facing 0 on a map of 0.1 m a pixel: now (420, 200)
    facing 90); the odometry line says 0.0 m ahead and 2.0 m to the right, facing 90; both lines follow the step, in that order."""
    notes = {"scale_bar": {"present": True, "meters_per_image_width": 80.0}}
    position = TripPosition((800, 400), notes, tmp_path / "tracked_position")
    sees = (*SEES, "map_image", "map_text")
    env, controller, adapter, _ = a_world(tmp_path, params=LARGE, position=position, sees=sees,
                                          step_actions=("go_to", "at", "declare_unreachable"))
    env._odometer = odometer = TripOdometry(controller.last_observation.odom)
    observe(env)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(T, "ODOMETRY_WORDS_APPROVED", True)
        result, answer, problems = step(env, [{"at": {"point": [400, 200], "facing": 0}}, go("right", centre(env, "right"))])
    assert problems == [] and result["results"][1]["walked_m"] == 2
    tracked, line = answer["map_now"].split(T.ODOMETRY_BREAK)
    assert tracked.startswith("Tracked by the robot's odometry from the position you gave: at [420, 200] on your map picture, "
                              "facing 90 degrees")
    assert line == ("By the robot's own odometry, it is now 0.0 m ahead and 2.0 m to the right, measured from where the trip started "
                    "(ahead is the way it first faced), facing 90 degrees clockwise from the way it first faced.")
    assert odometer.last.x_m == controller.last_observation.odom.x_m and len(rows(tmp_path, ODOMETRY_KIND)) == 1


def test_one_row_per_go_to_that_ran_after_its_step_s_tool_result(tmp_path, opened):
    """The go_to row comes right after its step's (the model's) tool_result row, caused by the step's tool_call row, with the view and
    its id, the point as sent and in the frame, the sizes, the bearing, the range and its source, the metres walked, how it ended.
    No localization row: the agent stated nothing about the map. The record: the words' sha256, the stop and the cap, one ran."""
    env, controller, adapter, _ = a_world(tmp_path, params=LARGE)
    observe(env)
    step(env, [go("ahead", [320, 180])])
    events = [r for r in map(__import__("json").loads, (tmp_path / "events.jsonl").read_text().split("\n")[:-1])]
    index = next(i for i, r in enumerate(events) if r["kind"] == EVENT_KIND)
    step_result = events[index - 1]
    assert step_result["kind"] == "tool_result" and step_result["data"]["tool"] == "step" and step_result["x"]["by"] == "model"
    call = next(r for r in events if r["kind"] == "tool_call" and r["data"]["tool"] == "step")
    data = events[index]["data"]
    assert events[index]["cause"] == call["seq"] == step_result["cause"]
    assert data == {"view": "ahead", "view_id": "front_b000", "point": [320, 180], "sent": [640, 360], "pixel": [479.5, 269.5],
                    "frame": [960, 540], "bearing_deg": data["bearing_deg"], "measured_m": data["measured_m"], "range_source": "depth",
                    "walked_m": pytest.approx(4.0, abs=2e-3), "left_m": pytest.approx(1.0, abs=2e-3), "turned_deg": data["turned_deg"],
                    "go_arounds": 0, "ending": "cap_reached",
                    "blocked_note": None}
    assert abs(data["bearing_deg"]) < 0.1 and data["measured_m"] == pytest.approx(5.0, abs=2e-3)
    assert not [r for r in events if r["kind"] == "localization"]
    assert env._go_to.record() == {"words_sha256": T.go_to_model_words_sha256(), "stop_m": 1.0, "cap_m": 20.0, "ran": 1,
                                   "refusals": dict.fromkeys(REFUSAL_KINDS, 0)}


def test_switched_off_during_a_trip_nothing_runs_and_the_trip_ends(tmp_path, opened, monkeypatch):
    """The gate switched off after the trip was made (a patch): a go_to that passed the check runs nothing, the trip ends with nothing
    of the option sent, and the record holds a close error. Control: the same go_to with the gate open runs (the tests above)."""
    env, controller, adapter, _ = a_world(tmp_path)
    observe(env)
    before = controller.last_observation.id
    monkeypatch.setattr(T, "GO_TO_WORDS_APPROVED", False)
    result, answer, _ = step(env, [go("ahead", [48, 27])])
    assert result["episode_over"] is True and env.ended is not None and answer == {}
    assert unmoved(adapter, controller, before)
    assert env._go_to.errors and env._go_to.errors[0]["message"] == "no go_to run: " + T.GO_TO_GATE
    assert "are switched off" in T.GO_TO_GATE


def test_an_undeclared_depth_point_channel_ends_the_trip_before_anything_moves(tmp_path, opened):
    """A navigator whose declaration lacks depth_point: the go_to that would tell it a depth-measured distance ends the trip with a
    ChannelError before the controller moves. Control: declared, it runs (the tests above)."""
    env, controller, adapter, _ = a_world(tmp_path, sees=tuple(c for c in SEES if c != "depth_point"))
    observe(env)
    before = controller.last_observation.id
    result, _, _ = step(env, [go("ahead", [48, 27])])
    assert isinstance(env.ended, ChannelError) and result["episode_over"] is True
    assert unmoved(adapter, controller, before)


def test_a_range_from_level_ground_alone_is_refused(tmp_path, opened):
    """With no depth kept for the capture (the tap emptied), a point below the horizon still has a range by level ground
    (``pixel_target``'s fallback): it is refused, at the check and at the tool, in GO_TO_NO_DEPTH, and nothing moves. Control: the
    controller does give that point a range, from the ground."""
    from mapnav_agent.tools import BAD_TARGET, ToolRefusal
    env, controller, adapter, _ = a_world(tmp_path)
    observe(env)
    adapter.tap.frames = {}                                      # the capture's depth is gone; its pictures are not
    point = [48, 50]                                             # near the bottom of the ahead picture: the ground
    target = controller.target("front_b000", (47.5, 49.5), env._actions.seen)
    assert target.range_source == "ground_plane" and target.range_m > 0                    # control
    _, _, problems = step(env, [go("ahead", point)])
    assert problems == [f"actions[0]: {T.GO_TO_NO_DEPTH}"]
    with pytest.raises(ToolRefusal) as refused:
        env._actions.go_to("front_b000", (47.5, 49.5), 5.0)
    assert (refused.value.code, refused.value.message) == (BAD_TARGET, T.GO_TO_NO_DEPTH)
    assert not adapter.sim.walks and adapter.sim.yaw == 0.0



# ----- the fix round (T5) ---------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("look_ahead", [True, False])
def test_a_range_whose_last_step_is_no_corridor_length_stops_short_on_both_bodies(tmp_path, opened, look_ahead):
    """The ahead wall 4.3 m off (the approach's last step 1.3 m: inside the band where the look-ahead body read its own target as an
    obstacle): on both bodies the entry says measured 4.3, walked 3.3, left 1, not blocked, and the robot stands 1 m short."""
    env, controller, adapter, _ = a_world(tmp_path, (Box(4.3, 4.7, -10.0, 10.0, height_m=2.0),), params=LARGE, look_ahead=look_ahead)
    observe(env)
    result, _, _ = step(env, [go("ahead", [320, 180])])
    entry, = result["results"]
    assert entry == {"go_to": {"view": "ahead", "point": [320, 180]}, "measured_m": 4.3, "turned_deg": 0, "walked_m": 3.3,
                     "left_m": 1, "blocked": False}
    assert adapter.sim.x == pytest.approx(3.3, abs=0.01) and abs(adapter.sim.y) < 0.01
    row, = rows(tmp_path, EVENT_KIND)
    assert row["data"]["left_m"] == pytest.approx(1.0, abs=0.01) and row["data"]["ending"] == "cap_reached"


def test_a_pitched_camera_beside_a_level_one_is_measured_through_its_own_camera(tmp_path, opened):
    """A level camera and one pitched 60 degrees down at bearing 0 (labels "ahead" and "ahead, 60° down"), the pitched one taller
    (96 x 72): its picture's centre is measured at its own axis's ground point, 0.345 + 0.325 / tan(60) = 0.533 m by this arithmetic
    (the level camera's ray through that pixel meets the ground about 2.08 m off, 0.345 + 0.325 / tan(atan(9 / 48)): what
    the first frame at the bearing gave); a point low in it, past the level frame's last row, is aimed, not raised, at a nearer range."""
    import dataclasses
    from types import SimpleNamespace
    from mapnav_eval.sim.rig import default_rig
    level, = [c for c in default_rig().cameras if c.camera_id == "front_b000"]
    cameras = [dataclasses.replace(level, camera_id="ring_b000", width=96, height=54),
               dataclasses.replace(level, camera_id="down", width=96, height=72, pitch_deg=60.0)]
    env, controller, adapter, _ = a_world(tmp_path, (), rig=SimpleNamespace(cameras=cameras), view_size="full")
    look = observe(env)
    assert [view["label"] for view in look["views"]] == ["ahead", "ahead, 60° down"]
    aim = env._go_to_aim({"view": "ahead, 60° down", "point": [48, 36]})
    assert aim["view_id"] == "down_b000" and aim["measured_m"] == pytest.approx(0.345 + 0.325 / math.tan(math.radians(60)), abs=0.01)
    assert aim["measured_m"] < 1.0                               # not the level camera's 2.08 m
    low = env._go_to_aim({"view": "ahead, 60° down", "point": [48, 71]})
    assert isinstance(low, dict) and low["measured_m"] < aim["measured_m"]


def test_a_go_to_the_harness_cannot_aim_ends_the_trip_with_none_of_its_words(tmp_path, opened, monkeypatch):
    """When the controller cannot aim at the view's pixel (a ValueError of ``target``: ours, never the model's), the check sends no
    go_to words: the trip ends (``GoToFault``), and the record holds a close error. Nothing moves."""
    from mip_nav.env import GoToFault
    env, controller, adapter, _ = a_world(tmp_path)
    observe(env)
    before = controller.last_observation.id
    monkeypatch.setattr(controller, "target", lambda *a: (_ for _ in ()).throw(ValueError("pixel off the frame")))
    result, _, problems = step(env, [go("ahead", [48, 27])])
    assert problems == [] and isinstance(env.ended, GoToFault) and result["episode_over"] is True
    assert env._go_to.errors and "pixel off the frame" in env._go_to.errors[0]["message"]
    assert unmoved(adapter, controller, before)


def test_a_no_depth_refusal_records_the_depth_channel_it_tells(tmp_path, opened):
    """A refusal in GO_TO_NO_DEPTH tells the model what the depth camera measured: its call's record holds depth_point. Control: a
    view refusal does not."""
    env, *_ = a_world(tmp_path)
    observe(env)
    step(env, [go("front", [48, 27])])
    assert "depth_point" not in env._done[-1].channels
    step(env, [go("ahead", [48, 0])])
    assert "depth_point" in env._done[-1].channels and "tool_result:step" in env._done[-1].channels


def test_after_a_go_around_left_m_is_the_controller_s_distance_not_measured_less_walked(tmp_path, opened):
    """N-b: a low post on the line 2.2 m ahead (under the cameras' axes, in the body's band), a wall 8 m off: the approach goes around
    the post. The entry's left_m is the controller's own number (the go_to tool's value) to one decimal, and not measured less walked;
    the box world's pose agrees with it. Since T7 the approach aims at the point again after the go-around, so it ends about the stop
    distance (1 m) short of it (at T5's base: 2.6 m, beside the line), and the row and the tool's value count the go-around."""
    env, controller, adapter, _ = a_world(tmp_path, (Box(2.2, 2.4, -0.3, 0.3, height_m=0.25), Box(8.0, 8.4, -10.0, 10.0, height_m=3.0)))
    observe(env)
    result, _, _ = step(env, [go("ahead", centre(env, "ahead"))])
    entry, = result["results"]
    tool = [r for r in rows(tmp_path, "tool_result") if r["data"]["tool"] == "go_to"][-1]["x"]["value"]
    assert entry["left_m"] == round(tool["left_m"], 1) and tool["left_m"] == pytest.approx(1.0, abs=0.2)
    assert entry["left_m"] != round(tool["measured_m"] - tool["walked_m"], 1)
    assert tool["go_arounds"] >= 1 and list(entry) == ["go_to", "measured_m", "turned_deg", "walked_m", "left_m", "blocked"]
    bearing = math.radians(tool["bearing_deg"])
    wall_point = (8.0, -8.0 * math.tan(bearing))
    assert tool["left_m"] == pytest.approx(math.hypot(wall_point[0] - adapter.sim.x, wall_point[1] - adapter.sim.y), abs=0.05)
    row, = rows(tmp_path, EVENT_KIND)
    assert row["data"]["left_m"] == tool["left_m"] and row["data"]["go_arounds"] == tool["go_arounds"]
    assert type(row["data"]["go_arounds"]) is int


def test_a_body_stop_with_no_cap_left_for_a_way_round_is_sent_as_blocked(tmp_path, opened):
    """T7 fix round (M1): the capsule (no look-ahead), a post 4 m ahead, the mark on a wall 10 m off, the trip's longest walk 3.7 m.
    The body refuses the move 3.6 m on, with 0.1 m of cap left: no sidestep fits, so the approach ends blocked with the executor's
    note and the entry says blocked (the step halts), never cap_reached while the robot stands at the post."""
    post = Box(4.0, 4.4, -0.3, 0.3, height_m=0.25)
    env, controller, adapter, _ = a_world(tmp_path, (post, Box(10.0, 10.4, -10.0, 10.0, height_m=3.0)), longest_walk_m=3.7,
                                          look_ahead=False)
    observe(env)
    result, _, _ = step(env, [go("ahead", centre(env, "ahead")), {"declare_arrival": "here"}])
    assert result["ran"] == 1 and env.arrival is None
    entry, = result["results"]
    assert entry["blocked"] is True and entry["walked_m"] == 3.6 and entry["left_m"] == 6.4
    row, = rows(tmp_path, EVENT_KIND)
    assert row["data"]["ending"] == "blocked" and row["data"]["go_arounds"] == 0
    assert row["data"]["blocked_note"].startswith("executor safety stop: walk ended blocked after 1.6 m of 1.7 m; ")
