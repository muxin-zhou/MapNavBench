"""The measured arrival through the env's verbs (round 3 T8, ``arrival_mark=depth``), with no CLI and no model: the real action tools and the
real point controller over the toolkit's box world (``go_to_world``), the gate patched open in this process (as the code sets it too,
on since the owner's yes for test rows, docs/DECISIONS.md fw-45; the patch sets the same value, so these tests hold if the
default moves). The scene's distances are known from how it is built: a declaration whose mark is nearer than the
radius stands and ends the trip as a declared arrival does; one whose mark is farther is refused with the scene's distance to one
decimal, and the trip goes on; the edge at the radius, compared unrounded; each refusal runs nothing and ends nothing; the rows and
the record."""
import json

import pytest

import mapnav_agent.tools as T
from mapnav_agent.channels import ChannelError
from mapnav_toolkit.testing.fake_world import Box, FakeParams

from mip_nav.trip_arrival_mark import EVENT_KIND, REFUSAL_KINDS

from go_to_world import AHEAD_WALL, LARGE, RIGHT_WALL, SEES, a_world, observe, rows, step

ARRIVAL = ("declare_unreachable",)                   # the step actions of a trip with the measured arrival and no go_to


@pytest.fixture
def opened(monkeypatch):
    monkeypatch.setattr(T, "ARRIVAL_MARK_WORDS_APPROVED", True)


def mark(view, point, evidence="the wall is right there"):
    return {"declare_arrival": {"evidence": evidence, "view": view, "point": point}}


def world(tmp_path, radius=4.0, **kwargs):
    """A world with the measured arrival at ``radius`` and go_to off (unless told otherwise)."""
    options = {"go_to": False, "step_actions": ARRIVAL, **kwargs}
    return a_world(tmp_path, arrival_mark=radius, **options)


def unmoved(adapter, controller, before):
    return (adapter.sim.x, adapter.sim.y, adapter.sim.yaw) == (0.0, 0.0, 0.0) and not adapter.sim.walks \
        and controller.last_observation.id == before


def counts(env, **kinds):
    return {kind: kinds.get(kind, 0) for kind in REFUSAL_KINDS}


# ----- the instrument is alive ---------------------------------------------------------------------------------------------------
def test_a_near_mark_stands_and_a_far_one_is_refused_with_the_scene_s_distance(tmp_path, opened):
    """Radius 4 m. The right picture's centre (the right wall's near face, 3.0 m off): the declaration stands, the trip ends as a
    declared arrival (``env.arrival``, its evidence), and its entry is the action as given. The ahead picture's centre (the ahead
    wall, 5.0 m off), in another trip: refused, its entry the action as given, measured_m 5 and the sentence with 5 and 4; nothing
    ends and the robot does not move. Each declaration measured is one row."""
    env, controller, adapter, _ = world(tmp_path / "near")
    observe(env)
    result, answer, problems = step(env, [mark("right", [48, 27])])
    assert problems == [] and result["episode_over"] is True and env.arrival is not None and env.ended is None
    assert result["results"] == [mark("right", [48, 27])]
    assert env.arrival.details["evidence"] == "the wall is right there" and env.arrival.details["declared"] is True
    assert env._arrival_mark.record()["stood"] == 1 and env._arrival_mark.record()["too_far"] == 0
    row, = rows(tmp_path / "near", EVENT_KIND)
    assert row["data"]["range_m"] == pytest.approx(3.0, abs=2e-3) and row["data"]["measured_m"] == 3 and row["data"]["stood"] is True
    env, controller, adapter, _ = world(tmp_path / "far")
    observe(env)
    before = controller.last_observation.id
    result, answer, problems = step(env, [mark("ahead", [48, 27])])
    entry, = result["results"]
    assert problems == [] and result["episode_over"] is False and env.arrival is None and env.ended is None
    assert entry == {**mark("ahead", [48, 27]), "measured_m": 5,
                     "refused": "the point you marked is 5 meters from the robot by its depth camera; an arrival is declared "
                                "within 4 meters. The episode goes on."}
    assert entry["refused"] == T.arrival_mark_too_far(5.0, 4.0) and list(entry) == ["declare_arrival", "measured_m", "refused"]
    assert unmoved(adapter, controller, before)
    row, = rows(tmp_path / "far", EVENT_KIND)
    assert row["data"]["range_m"] == pytest.approx(5.0, abs=2e-3) and row["data"]["measured_m"] == 5 and row["data"]["stood"] is False


def test_the_numbers_told_are_the_scene_s_to_one_decimal(tmp_path, opened):
    """A wall 4.3 m ahead, radius 3: told 4.3 (not 4, not 4.30); a wall 7.46 m ahead: told 7.5. The scene's distance, rounded once."""
    for name, face, told in (("a", 4.3, 4.3), ("b", 7.46, 7.5)):
        env, *_ = world(tmp_path / name, 3.0, boxes=(Box(face, face + 0.4, -10.0, 10.0, height_m=2.0),), params=LARGE)
        observe(env)
        result, _, _ = step(env, [mark("ahead", [320, 180])])
        assert result["results"][0]["measured_m"] == told and f"is {told} meters from" in result["results"][0]["refused"], name


# ----- the edge: the number compared is the number told (R1) ------------------------------------------------------------------
@pytest.mark.parametrize("face, told, stands", [(3.04, 3, True), (3.0, 3, True), (3.06, 3.1, False)])
def test_the_number_compared_is_the_number_told(tmp_path, opened, face, told, stands):
    """The right wall's near face at 3.04 m (told 3: stands), 3.0 m (stands) and 3.06 m (told 3.1: refused), radius 3. The range is
    rounded once, by the rule that makes measured_m, and that one number is compared; the row keeps the unrounded range under
    range_m beside it. Comparing the unrounded range would refuse 3.04 (the first round's rule, its mutant)."""
    env, *_ = world(tmp_path, 3.0, boxes=(AHEAD_WALL, Box(-2.0, 2.0, -(face + 0.4), -face, height_m=2.0)))
    observe(env)
    result, _, _ = step(env, [mark("right", [48, 27])])
    entry, = result["results"]
    assert (env.arrival is not None) is stands and ("refused" in entry) is (not stands)
    row, = rows(tmp_path, EVENT_KIND)
    assert row["data"]["measured_m"] == told and row["data"]["range_m"] == pytest.approx(face, abs=0.003)
    assert row["data"]["stood"] is stands
    if not stands:
        assert entry["measured_m"] == told and entry["refused"] == T.arrival_mark_too_far(row["data"]["range_m"], 3.0)
        assert f"is {told} meters from the robot" in entry["refused"]


def test_a_radius_that_is_not_a_one_decimal_number_compares_the_number_told(tmp_path, opened):
    """Against a radius of 2.55 (which a trip refuses before it starts: test_arrival_mark_run.py; the rule itself takes it), a wall
    2.5 m off stands and one 2.6 m off is refused, told 2.6 and "within 2.55 meters"."""
    for face, stands in ((2.5, True), (2.6, False)):
        env, *_ = world(tmp_path / str(face), 2.55, boxes=(Box(-2.0, 2.0, -(face + 0.4), -face, height_m=2.0),))
        observe(env)
        result, _, _ = step(env, [mark("right", [48, 27])])
        assert (env.arrival is not None) is stands, face
        if not stands:
            assert result["results"][0]["refused"].endswith("is 2.6 meters from the robot by its depth camera; an arrival is "
                                                            "declared within 2.55 meters. The episode goes on.")


def test_one_meter_takes_its_singular(tmp_path, opened):
    """A radius of 0.5 and a mark 1.0 m off (a wall 1.0 m to the right): "is 1 meter from the robot ... within 0.5 meters"."""
    env, *_ = world(tmp_path, 0.5, boxes=(Box(-2.0, 2.0, -1.4, -1.0, height_m=2.0),))
    observe(env)
    result, _, _ = step(env, [mark("right", [48, 27])])
    assert result["results"][0]["refused"].startswith("the point you marked is 1 meter from the robot")
    assert "within 0.5 meters." in result["results"][0]["refused"]


# ----- each refusal: nothing runs, nothing ends ----------------------------------------------------------------------------------
@pytest.mark.parametrize("actions, kind", [
    ([{"declare_arrival": "here"}], "shape"),                                                   # the plain form
    ([{"declare_arrival": {"evidence": "here", "view": "ahead"}}], "shape"),
    ([{"declare_arrival": {"evidence": " ", "view": "ahead", "point": [48, 27]}}], "shape"),
    ([{"declare_arrival": {"evidence": "here", "view": "ahead", "point": [48, 27], "node": "n1"}}], "shape"),
    ([{"declare_arrival": {"evidence": "here", "view": "ahead", "point": [48]}}], "shape"),
    ([{"walk": 1}, mark("ahead", [48, 27])], "no_look"),
    ([{"turn": 30}, mark("ahead", [48, 27])], "no_look"),
    ([mark("front", [48, 27])], "view"),
    ([mark("ahead", [97, 27])], "point"), ([mark("ahead", [-1, 27])], "point"),
    ([mark("ahead", [48, 0])], "no_depth"),                                                     # the sky above the wall
])
def test_each_refusal_at_the_check_runs_nothing_and_ends_nothing(tmp_path, opened, actions, kind):
    """Each refusal of a declaration by the step's check, before anything of the step runs, in its words: the shape (the plain text
    form too, and a fourth key); no fresh look by the step's own list (a walk or a turn before it: refused whole, the walk not run);
    a view the last look does not have; a point off the picture as sent; a point where the depth camera has no return. The robot does
    not move, the trip does not end, no row is written, and the refusal is counted by its kind."""
    env, controller, adapter, _ = world(tmp_path)
    observe(env)
    before = controller.last_observation.id
    result, _, problems = step(env, actions)
    words = {"shape": T.ARRIVAL_MARK_SHAPE_REFUSAL, "no_look": T.ARRIVAL_MARK_NO_LOOK,
             "view": T.go_to_view_refusal(["ahead", "right", "behind", "left"]), "point": T.go_to_point_refusal(96, 54),
             "no_depth": T.ARRIVAL_MARK_NO_DEPTH}[kind]
    assert result is None and problems == [f"actions[{len(actions) - 1}]: {words}"]
    assert unmoved(adapter, controller, before) and env.arrival is None and env.ended is None
    record = env._arrival_mark.record()
    assert record["refusals"] == counts(env, **{kind: 1}) and record["measured"] == 0
    assert not rows(tmp_path, EVENT_KIND)


def test_after_a_go_to_of_the_same_step_it_is_refused_whole(tmp_path, opened, monkeypatch):
    """With go_to point too: [go_to, declare_arrival] is refused whole, the go_to not run; control: go_to in one step, a look, then a
    declaration that stands."""
    monkeypatch.setattr(T, "GO_TO_WORDS_APPROVED", True)
    env, controller, adapter, _ = world(tmp_path, 3.0, go_to=True, step_actions=("go_to", *ARRIVAL))
    observe(env)
    before = controller.last_observation.id
    go = {"go_to": {"view": "ahead", "point": [48, 27]}}
    result, _, problems = step(env, [go, mark("ahead", [48, 27])])
    assert result is None and problems == [f"actions[1]: {T.ARRIVAL_MARK_NO_LOOK}"]
    assert unmoved(adapter, controller, before) and env._go_to.ran == 0
    result, _, problems = step(env, [go])
    assert problems == [] and result["results"][0]["walked_m"] == 4
    observe(env)
    result, _, problems = step(env, [mark("ahead", [48, 27])])
    assert problems == [] and env.arrival is not None and result["episode_over"] is True


def test_after_an_open_door_of_the_same_step_it_is_refused_whole(tmp_path, opened):
    """The door action voids the look (``ActionTools.open_door``): [open_door, declare_arrival] is refused whole by the step's list,
    in the no-look words, before the door is asked."""
    env, controller, adapter, _ = world(tmp_path, step_actions=("open_door", *ARRIVAL))
    observe(env)
    before = controller.last_observation.id
    result, _, problems = step(env, [{"open_door": True}, mark("ahead", [48, 27])])
    assert result is None and problems == [f"actions[1]: {T.ARRIVAL_MARK_NO_LOOK}"] and unmoved(adapter, controller, before)


def test_no_look_yet_and_no_look_since_the_robot_moved_are_refused_by_the_robot_s_state(tmp_path, opened):
    """Before any look, and after a step that walked, a declaration is refused at the check by the robot's state (no list shows it);
    at the action too, where no check came first (a declaration the env runs after a walk of the same step, as an outside tool's
    motion would come). Control: after a new look it is measured."""
    env, controller, adapter, _ = world(tmp_path)
    _, _, problems = step(env, [mark("ahead", [48, 27])])
    assert problems == [f"actions[0]: {T.ARRIVAL_MARK_NO_LOOK}"]
    observe(env)
    step(env, [{"walk": 1}])
    _, _, problems = step(env, [mark("ahead", [48, 27])])
    assert problems == [f"actions[0]: {T.ARRIVAL_MARK_NO_LOOK}"]
    observe(env)
    seq = env.called("step", {"actions": []})["seq"]
    env.act("walk", 1)
    done = env.act("declare_arrival", mark("ahead", [48, 27])["declare_arrival"])
    assert done["entry"] == {**mark("ahead", [48, 27]), "refused": T.ARRIVAL_MARK_NO_LOOK} and done["episode_over"] is False
    env.answered(seq, "step", "{}", value={})
    assert env._arrival_mark.record()["refusals"]["no_look"] == 3 and env.arrival is None
    observe(env)
    result, _, problems = step(env, [mark("ahead", [48, 27])])                                 # 3 m off now: radius 4
    assert problems == [] and env.arrival is not None


def test_a_range_from_level_ground_alone_is_refused(tmp_path, opened):
    """With no depth kept for the capture (the tap emptied), a point below the horizon has a range by level ground (``pixel_target``'s
    fallback), and one nearer than the radius: refused in the no-depth words before the rule is asked, at the check and at the
    action; nothing ends. Control: the controller does give that point a range, from the ground, within the radius."""
    env, controller, adapter, _ = world(tmp_path, 10.0)
    observe(env)
    adapter.tap.frames = {}
    target = controller.target("front_b000", (47.5, 49.5), env._actions.seen)
    assert target.range_source == "ground_plane" and 0 < target.range_m < 10.0                  # control
    _, _, problems = step(env, [mark("ahead", [48, 50])])
    assert problems == [f"actions[0]: {T.ARRIVAL_MARK_NO_DEPTH}"]
    seq = env.called("step", {"actions": []})["seq"]
    done = env.act("declare_arrival", mark("ahead", [48, 50])["declare_arrival"])
    assert done["entry"] == {**mark("ahead", [48, 50]), "refused": T.ARRIVAL_MARK_NO_DEPTH}
    env.answered(seq, "step", "{}", value={})
    assert env.arrival is None and env._arrival_mark.record()["refusals"]["no_depth"] == 2 and not rows(tmp_path, EVENT_KIND)


# ----- what a refused declaration does to the step and the trip ----------------------------------------------------------------
def test_actions_before_it_run_and_actions_after_it_do_not(tmp_path, opened):
    """[localize, declaration too far, walk]: the localize (no motion) runs, the declaration is refused with its distance, and the
    step halts there, as after any refused action: the walk does not run. The next step runs; a later declaration that stands ends
    the trip."""
    env, controller, adapter, _ = world(tmp_path, step_actions=("localize", *ARRIVAL))
    observe(env)
    result, _, problems = step(env, [{"localize": [10, 10]}, mark("ahead", [48, 27]), {"walk": 1}])
    assert problems == [] and result["ran"] == 2 and result["results"][0] == {"localize": [10, 10]}
    assert result["results"][1]["measured_m"] == 5 and result["episode_over"] is False and not adapter.sim.walks
    result, _, _ = step(env, [{"walk": 2}])
    assert result["results"][0]["walked_m"] == 2
    observe(env)
    result, _, _ = step(env, [mark("ahead", [48, 27])])
    assert result["episode_over"] is True and env.arrival is not None
    assert env._arrival_mark.record() == {"words_sha256": T.arrival_mark_model_words_sha256(), "radius_m": 4.0, "measured": 2,
                                          "stood": 1, "too_far": 1, "refusals": counts(env)}


def test_one_row_per_declaration_measured_after_its_step_s_tool_result(tmp_path, opened):
    """The row comes right after its step's (the model's) tool_result row, caused by the step's tool_call row: the view as given and its
    id, the point as sent and in the frame, the two sizes, the bearing, the range and its source, the radius, whether it stood. No
    localization row."""
    env, *_ = world(tmp_path, params=LARGE)
    observe(env)
    step(env, [mark("ahead", [320, 180])])
    events = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().split("\n")[:-1]]
    index = next(i for i, r in enumerate(events) if r["kind"] == EVENT_KIND)
    before = events[index - 1]
    assert before["kind"] == "tool_result" and before["data"]["tool"] == "step" and before["x"]["by"] == "model"
    call = next(r for r in events if r["kind"] == "tool_call" and r["data"]["tool"] == "step")
    data = events[index]["data"]
    assert events[index]["cause"] == call["seq"] == before["cause"]
    assert data == {"view": "ahead", "view_id": "front_b000", "point": [320, 180], "sent": [640, 360], "pixel": [479.5, 269.5],
                    "frame": [960, 540], "bearing_deg": data["bearing_deg"], "measured_m": 5, "range_source": "depth",
                    "range_m": data["range_m"], "height_m": data["height_m"], "radius_m": 4.0, "stood": False}
    assert abs(data["bearing_deg"]) < 0.1 and data["range_m"] == pytest.approx(5.0, abs=2e-3)
    assert data["height_m"] == pytest.approx(0.325 - (5.0 - 0.345) * 0.5 / 480, abs=0.003)     # the axis, sampled at row 270
    assert not [r for r in events if r["kind"] == "localization"]


def test_switched_off_during_a_trip_nothing_is_measured_and_the_trip_ends(tmp_path, opened, monkeypatch):
    """The gate switched off after the trip was made (a patch): a declaration is neither checked nor measured, the trip ends with
    nothing of the option sent, and the record holds a close error; at the action too. Control: open, it is measured (above)."""
    env, controller, adapter, _ = world(tmp_path)
    observe(env)
    monkeypatch.setattr(T, "ARRIVAL_MARK_WORDS_APPROVED", False)
    result, answer, problems = step(env, [mark("right", [48, 27])])
    assert problems == [] and result["episode_over"] is True and env.ended is not None and env.arrival is None and answer == {}
    assert env._arrival_mark.errors[0]["message"] == "no declaration checked: " + T.ARRIVAL_MARK_GATE
    env, *_ = world(tmp_path / "act")
    observe(env)
    seq = env.called("step", {"actions": []})["seq"]
    done = env.act("declare_arrival", mark("right", [48, 27])["declare_arrival"])
    assert done["episode_over"] is True and env.ended is not None and env.arrival is None
    assert env._arrival_mark.errors[0]["message"] == "no declaration measured: " + T.ARRIVAL_MARK_GATE
    assert env._arrival_mark.record()["measured"] == 0 and seq is not None


def test_an_undeclared_depth_point_channel_ends_the_trip_and_declares_nothing(tmp_path, opened):
    """A navigator whose declaration lacks depth_point: the declaration that would tell it a depth-measured distance ends the trip
    with a ChannelError, and no arrival is declared."""
    env, *_ = world(tmp_path, sees=tuple(c for c in SEES if c != "depth_point"))
    observe(env)
    result, _, _ = step(env, [mark("right", [48, 27])])
    assert isinstance(env.ended, ChannelError) and env.arrival is None and result["episode_over"] is True


def test_a_mark_the_harness_cannot_aim_at_ends_the_trip_with_none_of_its_words(tmp_path, opened, monkeypatch):
    """When the controller cannot aim at the view's pixel (a ValueError of ``target``: ours), the check sends no words of the option:
    the trip ends (``ArrivalMarkFault``), and the record holds a close error."""
    from mip_nav.env import ArrivalMarkFault
    env, controller, *_ = world(tmp_path)
    observe(env)
    monkeypatch.setattr(controller, "target", lambda *a: (_ for _ in ()).throw(ValueError("pixel off the frame")))
    result, _, problems = step(env, [mark("ahead", [48, 27])])
    assert problems == [] and isinstance(env.ended, ArrivalMarkFault) and env.arrival is None
    error, = env._arrival_mark.errors
    assert error["type"] == "ArrivalMarkFault" and error["message"].startswith("declare_arrival of ")


def test_the_channel_is_recorded_for_a_measure_and_a_no_depth_refusal(tmp_path, opened):
    """A measured declaration and a no-depth refusal tell the model what the depth camera measured: the call's record holds
    depth_point. Control: a view refusal does not."""
    env, *_ = world(tmp_path)
    observe(env)
    step(env, [mark("front", [48, 27])])
    assert "depth_point" not in env._done[-1].channels
    step(env, [mark("ahead", [48, 0])])
    assert "depth_point" in env._done[-1].channels
    step(env, [mark("ahead", [48, 27])])
    assert "depth_point" in env._done[-1].channels


@pytest.mark.parametrize("approved", [False, True])
def test_without_the_option_the_plain_declaration_is_the_base_s(tmp_path, monkeypatch, approved):
    """Control, with the gate switched off (a patch) and as the code sets it (on since fw-45): a trip without the option declares in
    the plain form, and the marked form is refused in the base's words, whichever way the switch is set."""
    assert T.ARRIVAL_MARK_WORDS_APPROVED is True                                  # the code's (fw-45)
    monkeypatch.setattr(T, "ARRIVAL_MARK_WORDS_APPROVED", approved)
    env, *_ = a_world(tmp_path, go_to=False, step_actions=ARRIVAL)
    observe(env)
    _, _, problems = step(env, [mark("right", [48, 27])])
    assert problems == ["actions[0]: declare_arrival takes what shows you are there"]
    result, _, _ = step(env, [{"declare_arrival": "here"}])
    assert result["results"] == [{"declare_arrival": "here"}] and env.arrival is not None and env._arrival_mark is None


def test_no_truth_no_judgment_by_what_the_code_imports_and_reads():
    """Item 4: the measured arrival never reads the episode's goal and never judges the mark. Its module imports only the agent core's
    tools (and the standard library); the env's code for it names no goal, truth, oracle, scorer or episode record, and its trip stub
    here has none to read (the tests above run on a SimpleNamespace with a request and no goal). The structure tests forbid truth for
    the whole harness (framework/runner/tests/test_agent_imports.py and the rest); nothing here needs a waiver."""
    import ast
    import inspect
    import mip_nav.trip_arrival_mark as module
    from mip_nav.env import Map2WorldEnv
    tree = ast.parse(inspect.getsource(module))
    imported = {(node.module if isinstance(node, ast.ImportFrom) else alias.name).split(".")[0]
                for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom))
                for alias in (node.names if isinstance(node, ast.Import) else [None])}
    assert imported == {"__future__", "collections", "mapnav_agent"}
    for method in (Map2WorldEnv._arrival_mark_problems, Map2WorldEnv._arrival_mark_run, Map2WorldEnv._arrival_aim, Map2WorldEnv._aim,
                   Map2WorldEnv._arrival_mark_row):
        function, = ast.parse(inspect.cleandoc("\n" + inspect.getsource(method))).body
        function.body = [node for node in function.body if not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant))]
        body = ast.unparse(function)                  # the code itself, its docstring and comments left out
        assert "self._trip.executor" in body or method.__name__ != "_aim"                         # control: it reads something
        for word in ("goal", "truth", "oracle", "mapnav_eval", "score", "success", "request", "episode"):
            assert word not in body, (method.__name__, word)



# ----- the rule's own guard (N2) and the marked point's height (F2) ------------------------------------------------------------
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1.0, 0.0])
def test_a_range_that_is_not_a_finite_number_above_0_is_no_depth(tmp_path, opened, monkeypatch, bad):
    """A target whose range by depth is NaN, infinity, -1 or 0 (patched in, as the review's P1 did; depth_at keeps only finite
    positive depths, so none comes today): refused in the no-depth words, at the check and at the action, counted no_depth; never
    too far, never standing, no row."""
    from mapnav_toolkit.pixel_targets import PixelTarget
    env, controller, *_ = world(tmp_path)
    observe(env)
    monkeypatch.setattr(controller, "target", lambda view_id, pixel, observation: PixelTarget(view_id, tuple(pixel), 0.0, bad, "depth"))
    _, _, problems = step(env, [mark("ahead", [48, 27])])
    assert problems == [f"actions[0]: {T.ARRIVAL_MARK_NO_DEPTH}"]
    seq = env.called("step", {"actions": []})["seq"]
    done = env.act("declare_arrival", mark("ahead", [48, 27])["declare_arrival"])
    env.answered(seq, "step", "{}", value={})
    assert done["entry"] == {**mark("ahead", [48, 27]), "refused": T.ARRIVAL_MARK_NO_DEPTH} and env.arrival is None
    record = env._arrival_mark.record()
    assert record["refusals"]["no_depth"] == 2 and record["measured"] == record["too_far"] == record["stood"] == 0
    assert not rows(tmp_path, EVENT_KIND)


def test_the_row_records_the_marked_point_s_height_above_the_ground(tmp_path, opened):
    """The box world's heights, by hand: the floor at the bottom of the ahead picture is at 0; the ahead wall (its face 5.0 m off,
    2 m high) is at 0.325 + (5.0 - 0.345) * (26.5 - v) / 48 for the frame row v the depth is sampled at (the ahead camera 0.345 m
    ahead of the origin and 0.325 m up, level, fy 48 and cy 26.5 for 96 x 54 at 90 degrees; the depth is sampled at the pixel's
    centre, Python's round of the frame pixel): the picture's centre (26.5, row 26) gives 0.373 m, the point (48, 10) (row 10)
    1.925 m. Nothing is told to the model: each
    of these is refused or stands by its range alone. The floor at the robot's feet stands (radius 4): the harness does not judge
    what the marked thing is (the coordinator's ruling on the review's SF1)."""
    env, controller, *_ = world(tmp_path, 4.0)
    observe(env)
    step(env, [mark("ahead", [48, 27])])
    step(env, [mark("ahead", [48, 10])])
    result, _, _ = step(env, [mark("ahead", [48, 54], "the floor")])
    heights = [r["data"]["height_m"] for r in rows(tmp_path, EVENT_KIND)]
    assert heights[0] == pytest.approx(0.325 + (5.0 - 0.345) * (26.5 - 26) / 48, abs=0.005)
    assert heights[1] == pytest.approx(0.325 + (5.0 - 0.345) * (26.5 - 10) / 48, abs=0.005)
    assert heights[2] == pytest.approx(0.0, abs=0.01) and env.arrival is not None
    assert all(type(h) is float and round(h, 3) == h for h in heights)
    assert "height" not in json.dumps(result)


def test_a_height_that_rounds_to_zero_from_below_is_written_0(tmp_path, opened, monkeypatch):
    """The recheck's RN1: a floor point a hair below the level ground (the depth window's spread) rounds to -0.0; the row writes 0.0.
    Control: a height of -0.004 is written -0.004."""
    env, controller, *_ = world(tmp_path)
    observe(env)
    for height, written in ((-0.0004, "0.0"), (-0.004, "-0.004")):
        monkeypatch.setattr(controller, "point_height", lambda *args, h=height: h)
        step(env, [mark("ahead", [48, 27])])
        row = rows(tmp_path, EVENT_KIND)[-1]["data"]
        assert json.dumps(row["height_m"]) == written
