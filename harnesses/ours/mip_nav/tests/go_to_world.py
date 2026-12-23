"""The go_to action's offline world (round 3 T5): the env's verbs over the real action tools (``ActionTools``, ``ToolCalls``) and the real
point controller over the toolkit's box world (``FakeAdapter``: rendered RGB and optical-z depth, kept by the controller's depth tap),
with no CLI and no model. The scenes are built so that each distance a go_to measures is known from the scene itself: the default
rig's cameras look along the robot's axes from 0.325 m up, the ahead camera 0.345 m ahead of the robot's origin; the centre of a
picture is that camera's principal point (``cx = (w - 1) / 2``), so its ray is the camera's axis, and a box face across that axis at
d metres from the robot's origin is measured d away."""
import json
from pathlib import Path
from types import SimpleNamespace

from mapnav_agent.actions import ActionTools, ToolCalls
from mapnav_agent.events import EventLog
from mapnav_agent.tools import HARNESS
from mapnav_toolkit.blocked_check import GO_AROUND, RuleBlockedCheck
from mapnav_toolkit.controller import PointController, WalkLimits
from mapnav_toolkit.testing.fake_world import Box, FakeAdapter, FakeParams

from mip_nav.env import Map2WorldEnv, actions_for
from mip_nav.trip import MipNavBudgets
from mip_nav.trip_arrival_mark import TripArrivalMark
from mip_nav.trip_go_to import TripGoTo

SEES = ("request", "rgb:*", "tool_result:observe", "tool_result:step", "odometry", "depth_point")
AHEAD_WALL = Box(5.0, 5.4, -10.0, 10.0, height_m=2.0)        # its near face 5.0 m ahead of the robot's origin, across the ahead axis
RIGHT_WALL = Box(-2.0, 2.0, -3.4, -3.0, height_m=2.0)        # its near face 3.0 m to the robot's right, across the right camera's axis
LARGE = FakeParams(width_px=960, height_px=540)              # frames that 640x360 fits down by 1.5


def a_world(tmp_path, boxes=(AHEAD_WALL, RIGHT_WALL), *, params=None, view_size="640x360", longest_walk_m=20.0, ledger=None,
            limits=None, position=None, odometer=None, sees=SEES, step_actions=("go_to", "declare_unreachable"), go_to=True,
            look_ahead=True, rig=None, arrival_mark=None):
    """(env, controller, adapter, the trip's stand-in) after the trip's first capture. ``look_ahead``: the body reads depth before
    each step (True, a measured body's) or stops itself (False, the capsule's); ``rig``: the cameras (None: the default rig);
    ``arrival_mark``: the measured arrival's radius (round 3 T8; None: the option off)."""
    Path(tmp_path).mkdir(parents=True, exist_ok=True)
    adapter = FakeAdapter(boxes, params=params, ledger=ledger, rig=rig)
    controller = PointController(adapter, RuleBlockedCheck(GO_AROUND), limits or WalkLimits(), look_ahead=look_ahead)
    events = EventLog(Path(tmp_path) / "events.jsonl", lambda: 0.0, harness="mip_nav")
    budgets = MipNavBudgets(longest_walk_m=longest_walk_m)
    trip = SimpleNamespace(events=events, ledger=ledger, budgets=budgets, dir=Path(tmp_path), calls=1, request="Go",
                           view_size=view_size, start_pose=None, parse_text=None, oracle=None, reads=0, sees=sees, tool_input="rgb",
                           executor=controller, step_actions=step_actions, picture=(800, 400), routes_topo=None,
                           map_turn_text=None)
    trip.stop = lambda: trip.calls
    actions = ActionTools(controller, trip_dir=tmp_path, events=events, ledger=ledger, stop_id=trip.stop)
    calls = ToolCalls(actions_for(step_actions), actions, events, stop_id=trip.stop, by=HARNESS)
    controller.capture()                                       # the trip's first capture, before any model call
    cap = min(longest_walk_m, controller.limits.approach_cap_m)
    env = Map2WorldEnv(trip, actions, calls, sent_map=None, first_channels=("request",), position=position, odometry=odometer,
                       go_to=TripGoTo(controller.params.default_stop_distance_m, cap) if go_to else None,
                       arrival_mark=None if arrival_mark is None else TripArrivalMark(arrival_mark))
    return env, controller, adapter, trip


def observe(env):
    """observe("world") as observe.py runs it: called, look, answered; the look's answer."""
    seq = env.called("observe", {"target": "world"})["seq"]
    look = env.look()
    env.answered(seq, "observe", "views")
    return look


def step(env, actions):
    """One step as step.py runs it: called, check (refused whole), each act in order (halting on a refusal, a blocked walk or the
    episode's end), answered; (the result, the env's answer, the problems)."""
    seq = env.called("step", {"actions": actions})["seq"]
    problems = env.check(actions, outside=[])["problems"]
    if problems:
        env.answered(seq, "step", "; ".join(problems), refused=True)
        return None, {}, problems
    entries, total, over = [], 0, False
    for action in actions:
        (kind, value), = action.items()
        done = env.act(kind, value)
        entries.append(done["entry"])
        total, over = done["walked_total_m"], done["episode_over"]
        if over or "refused" in done["entry"] or done["entry"].get("blocked"):
            break
    result = {"ran": len(entries), "asked": len(actions), "results": entries, "walked_total_m": total, "episode_over": over}
    answer = env.answered(seq, "step", json.dumps(result), value=result)
    return result, answer, []


def rows(tmp_path, kind):
    return [r for r in map(json.loads, (Path(tmp_path) / "events.jsonl").read_text().split("\n")[:-1]) if r["kind"] == kind]


def sent_size(env, label):
    """The size of a view of the last look as it was sent."""
    from PIL import Image
    view = next(v for v in env._last_look["views"] if v["label"] == label)
    with Image.open(view["sent"]) as picture:
        return picture.size
