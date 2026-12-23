"""The working map wired into mip_nav (P30, W2b-2a; the option ``working_map``): at the env's level with a stub executor (each action
accepted and refused through ``check`` and ``act``, the pilot's step shapes, a localize inside a step, a blocked walk, a trip that ends
inside a step, a step that fails after rows ran, the numbers of the row as sent), the snapshot and its three conditions, the step
refusals and the core's refusal log, a killed trip's log, and the option's refusals through the plan's check (``describe
--check-options`` and the runner's ``make_spec``), ``navigate`` and ``MipNavTrip``. Both flags (the list's and the loop's) open only by a
function's patch. The free wire trip with the option on is in test_wire_working_map.py."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from mapnav_toolkit.runtime import OdomPose

from PIL import Image
import pytest

import mapnav_agent.tools as T
from mapnav_agent.events import EventLog
from mapnav_agent.loop import TripEnd
from mapnav_agent.testing.command_contract import set_keys
from mapnav_agent.testing.conformance_suite import load_hook
from mapnav_agent.tools import offered_step_actions
from mapnav_agent.working_map_loop import moves_of
from mapnav_toolkit.map_parse import CACHE
from mapnav_toolkit.refusal import Refused
from mapnav_toolkit.working_map import WorkingMap, make_base, read_log, replay, state_bytes
from mapnav_toolkit.working_map_text import loop_words_sha256, map_now

import mip_nav.trip
from mip_nav import cli
from mip_nav.env import MAP_NOW, Map2WorldEnv
from mip_nav.trip import MipNavBudgets, MipNavTrip, Seat
from mip_nav.trip_map import (EVENT_KIND, LOG_FILE, REFUSALS_FILE, STATE_FILE, STEP_REFUSALS_FILE, TORN_LINE, TripMap,
                              action_words_sha256, read_trip_log)

from navigate_stub import captured

_HOOK = load_hook(Path(__file__).with_name("conformance.py"), "mip_nav_conformance")
argv = _HOOK.argv
AREA_C = "39b92b935319c19df776059f615a319f6aaabf3cb20a3210c409e65395bbad39"      # area C L2's cached reading
PICTURE = (1143, 1006)                                                             # area C's 2000 x 1760 map, as sent
WITH = ("localize", "mark_way", "mark_place", "remark", "declare_unreachable")
SEES = ("request", "map_text", "rgb:*", "tool_result:observe", "tool_result:step", "odometry")
OVER = "the episode is over"


def reading() -> bytes:
    return (Path(CACHE) / AREA_C / "topology.json").read_bytes()


def base():
    return make_base(reading(), None, PICTURE)


def at(node):
    """A localize's point on a node of area C at the picture as sent (whole pixels)."""
    x, y = base().pixel(node)
    return [round(x), round(y)]


def on_way(edge):
    """A point half way along a way of area C at the picture as sent."""
    b = base()
    e = b.topology.edges[edge]
    (ux, uy), (vx, vy) = b.pixel(e.u), b.pixel(e.v)
    return [round((ux + vx) / 2), round((uy + vy) / 2)]


@pytest.fixture
def loop_open(monkeypatch):
    """Both switches on, as the code sets them since fw-35 (a function's patch, so these tests do not depend on that default)."""
    monkeypatch.setattr(T, "WORKING_MAP_WORDS_APPROVED", True)
    monkeypatch.setattr(T, "WORKING_MAP_LOOP_WORDS_APPROVED", True)


class Executor:
    """The action tools' stand-in: each walk answers the next raw metres of ``walks`` (more digits than a step shows, and never the
    odometry), blocked when the value is a ("blocked", m) pair; a turn turns two degrees more than asked; ``end_at`` (a call's index)
    ends the trip there, as a cap would."""

    def __init__(self, walks=(), end_at=None):
        self.walks, self.end_at, self.asked = list(walks), end_at, []

    def call(self, request):
        self.asked.append((request.tool, dict(request.args)))
        if self.end_at is not None and len(self.asked) - 1 == self.end_at:
            raise TripEnd("walked_too_far")
        if request.tool == "walk":
            walked = self.walks.pop(0)
            blocked = isinstance(walked, tuple)
            return SimpleNamespace(ok=True, value={"walked_m": walked[1] if blocked else walked, "outcome": "blocked" if blocked else "done"})
        if request.tool == "turn":
            degrees = request.args["degrees"]
            return SimpleNamespace(ok=True, value={"turned_deg": degrees + (2 if degrees > 0 else -2)})
        raise AssertionError(f"no {request.tool} expected: a mark never reaches the action tools")


def an_env(tmp_path, *, executor=None, on=True, step_actions=WITH):
    trip = SimpleNamespace(events=EventLog(tmp_path / "events.jsonl", lambda: 0.0, harness="mip_nav"), ledger=None, budgets=MipNavBudgets(),
                           dir=tmp_path, seat=SimpleNamespace(name="cc", backend="claude", model="claude-opus-5-5", effort="xhigh"), calls=1,
                           request="Go to the bus stop", view_size="640x360", start_pose=None, parse_text=None, oracle=None, reads=0, sees=SEES,
                           tool_input="rgb", step_actions=offered_step_actions(step_actions), picture=PICTURE, routes_topo=None)
    trip.stop = lambda: trip.calls
    # the capture the robot stands at, its odometry clock at 12.5 s (a localization row's time)
    trip.executor = SimpleNamespace(last_observation=SimpleNamespace(odom=OdomPose(12.5, 0.0, 0.0, 0.0)))
    trip_map = TripMap(base(), tmp_path / "working_map") if on else None
    # odometry 99.9 m: whatever the env knows beside the row, it is never what the map is written from
    actions = SimpleNamespace(walked_m=99.9, looks=0, executor=None)
    env = Map2WorldEnv(trip, actions, executor or Executor(), sent_map=None, first_channels=["request"], working_map=trip_map)
    return env, trip, trip_map


def step(env, actions, *, fail_at=None):
    """MIP's step tool as mip/tools/map2world/step.py runs it, on the env's verbs (the bridge's JSON in between): the parts it returns."""
    seq = env.called("step", {"actions": actions})["seq"]
    problems = env.check(actions=actions, outside=[])["problems"]
    if problems:
        text = "; ".join(problems)
        env.answered(seq=seq, tool="step", text=text, refused=True)
        return [text]
    entries, walked, over, failure = [], 0, False, None
    try:
        for index, action in enumerate(actions):
            if index == fail_at:
                raise RuntimeError("the bridge lost the env")
            kind, value = next(iter(action.items()))
            done = json.loads(json.dumps(env.act(kind=kind, value=value)))
            if done.get("over"):
                done["entry"]["refused"] = OVER
            entries.append(done["entry"])
            walked = done["walked_total_m"]
            over = over or done["episode_over"]
            if over or "refused" in done["entry"] or done["entry"].get("blocked"):
                break
    except Exception as exc:  # noqa: BLE001 - as step.py
        failure = str(exc)
    if failure is not None and not entries:
        env.answered(seq=seq, tool="step", text=failure, failed=True)
        return [f"step error: {failure}"]
    result = {"ran": len(entries), "asked": len(actions), "results": entries, "walked_total_m": walked, "episode_over": over,
              **({"error": failure} if failure is not None else {})}
    text = json.dumps(result)
    answer = json.loads(json.dumps(env.answered(seq=seq, tool="step", text=text, value=json.loads(text))))
    snapshot = answer.get(MAP_NOW)
    return [text, *([snapshot] if snapshot else [])]


def logged(tmp_path):
    """The log as written, read back: its entries as (writer, op, args, ref)."""
    working_map, torn = read_trip_log(base(), (tmp_path / "working_map" / LOG_FILE).read_bytes())
    assert torn is None
    return [(e.writer, e.op, e.args, e.ref) for e in working_map.entries]


def events(tmp_path, kind=None):
    rows = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    return [r for r in rows if kind is None or r["kind"] == kind]


def snapshot_now(tmp_path):
    """map_now of the log as written, replayed."""
    working_map = read_log(base(), (tmp_path / "working_map" / LOG_FILE).read_bytes())
    return map_now(working_map.state, base())


# -- each action through check and act ------------------------------------------------------------------------------------------------
def test_each_mark_is_accepted_after_a_localize_and_written_as_the_action_as_given(tmp_path, loop_open):
    """Control: localize at lawn, then each mark in its own step: each row is the action as given, each is one agent entry referring to
    its step's tool_call row, the stop the trip's; a remark needs no position."""
    env, trip, _ = an_env(tmp_path)
    parts = step(env, [{"localize": at("lawn")}, {"mark_place": ["lawn", "seen"]}])
    assert json.loads(parts[0])["results"] == [{"localize": at("lawn")}, {"mark_place": ["lawn", "seen"]}]
    trip.calls = 2
    parts = step(env, [{"mark_way": ["l2", "blocked"]}, {"remark": ["l2", "big trees"]}])
    assert json.loads(parts[0])["results"] == [{"mark_way": ["l2", "blocked"]}, {"remark": ["l2", "big trees"]}]
    calls = [r["seq"] for r in events(tmp_path, "tool_call")]
    assert logged(tmp_path) == [
        ("agent", "at", {"point": at("lawn"), "picture": list(PICTURE)}, f"event:{calls[0]}"),
        ("agent", "place_seen", {"node": "lawn", "seen": "confirmed"}, f"event:{calls[0]}"),
        ("agent", "way", {"edge": "l2", "state": "blocked"}, f"event:{calls[1]}"),
        ("agent", "remark", {"edge": "l2", "text": "big trees"}, f"event:{calls[1]}")]
    stops = [json.loads(line).get("stop") for line in (tmp_path / "working_map" / LOG_FILE).read_text().splitlines()[1:]]
    assert stops == [1, 1, 2, 2]


def test_a_mark_never_reaches_the_turn_fall_through_or_the_action_tools(tmp_path, loop_open):
    """Each of the three runs in its own branch of act: no action tool is called (the executor fails on any), its row is the action as
    given, and it moves nothing (no moved entry, no odometry change)."""
    executor = Executor()
    env, _, _ = an_env(tmp_path, executor=executor)
    env.called("step", {"actions": []})
    assert env.act("localize", at("lawn"))["entry"] == {"localize": at("lawn")}
    for kind, value in (("mark_way", ["l2", "open"]), ("mark_place", ["lawn", "missing"]), ("remark", ["lawn", "x"])):
        done = env.act(kind, value)
        assert done["entry"] == {kind: value} and done["episode_over"] is False and "refused" not in done["entry"]
    assert executor.asked == [] and [op for _, op, _, _ in logged(tmp_path)] == ["at", "way", "place_seen", "remark"]


@pytest.mark.parametrize("actions, line, code", [
    ([{"mark_way": ["l2", "blocked"]}], 'actions[0]: mark_way needs you to say where you are first (localize)', "NO_POSITION"),
    ([{"localize": "LAWN"}, {"mark_way": ["x9", "blocked"]}], 'actions[1]: your map has no way "x9"', "UNKNOWN_EDGE"),
    ([{"localize": "LAWN"}, {"mark_way": ["l3", "blocked"]}],
     "actions[1]: mark_way is only for a way you are on or at an end of; you last said you are at lawn", "NOT_AT_EDGE"),
    ([{"localize": "L2"}, {"mark_place": ["lawn", "seen"]}],
     "actions[1]: mark_place is only for the node you last said you are at; you last said you are on way l2", "NOT_AT_NODE"),
    ([{"localize": "LAWN"}, {"mark_place": ["x9", "seen"]}], 'actions[1]: your map has no node "x9"', "UNKNOWN_NODE"),
    ([{"remark": ["x9", "a note"]}], 'actions[0]: your map has no node or way "x9"', "UNKNOWN_NODE"),
])
def test_a_bad_mark_refuses_the_whole_step_before_anything_runs_in_p30_s_words(tmp_path, loop_open, actions, line, code):
    """The step-wide check (with the step's own localizes replayed): the step is refused whole with the actions[i]: prefix, nothing runs,
    nothing enters the log, the refusal is one line of step_refusals.jsonl (the step's event, the index, the action as given, the core's
    code, the words the model read) and one mip_nav.working_map row after the step's tool_result row. The core's refusal log stays
    its header alone."""
    points = {"LAWN": at("lawn"), "L2": on_way("l2")}
    actions = [{k: points.get(v, v) if k == "localize" else v for k, v in a.items()} for a in actions]
    executor = Executor()
    env, _, trip_map = an_env(tmp_path, executor=executor)
    parts = step(env, [*actions, {"walk": 5}])
    assert parts == [line] and executor.asked == [] and logged(tmp_path) == []
    rows = [json.loads(x) for x in (tmp_path / "working_map" / STEP_REFUSALS_FILE).read_text().splitlines()]
    (call,) = events(tmp_path, "tool_call")
    index = int(line[len("actions["):line.index("]")])
    assert rows[1:] == [{"ref": f"event:{call['seq']}", "stop": 1, "index": index, "action": actions[index], "code": code, "words": line}]
    kinds = [r["kind"] for r in events(tmp_path)]
    assert kinds[-2:] == ["tool_result", EVENT_KIND]
    (row,) = events(tmp_path, EVENT_KIND)
    assert row["cause"] == call["seq"] and row["data"] == {"entries": [], "step_refusals": [{"index": index, "code": code}],
                                                           "snapshot_sha256": None}
    assert trip_map.step_refused == {code: 1}
    assert len((tmp_path / "working_map" / REFUSALS_FILE).read_text().splitlines()) == 1


def test_a_bad_shape_is_said_once_and_recorded_as_a_mark_problem(tmp_path, loop_open):
    """A mark whose shape the registry's check refuses is in the step's refusal once (not again from the mark check), and is a step
    refusal of code ARGS; a mark problem comes after the registry's problems."""
    env, _, _ = an_env(tmp_path)
    parts = step(env, [{"mark_way": ["l2", "shut"]}, {"walk": 50}, {"mark_place": ["lawn", "seen"]}])
    assert parts == ['actions[0]: mark_way takes a way id of your map and one of "open", "blocked", "impassable"; '
                     'actions[1]: walk takes meters, 0 < m <= 20; '
                     'actions[2]: mark_place needs you to say where you are first (localize)']
    rows = [json.loads(x) for x in (tmp_path / "working_map" / STEP_REFUSALS_FILE).read_text().splitlines()[1:]]
    assert [(r["index"], r["code"]) for r in rows] == [(0, "ARGS"), (2, "NO_POSITION")]


# -- moved: what moves_of gives for each row as sent ----------------------------------------------------------------------------------
# The pilot's steps (area C, 11 Nov, the six runs' tool_call rows) take nine shapes: the seven that leave the episode open, each
# with the raw metres the stub answers, here; the two that end it, [walk, declare_arrival] and [declare_arrival], in ARRIVING.
PILOT_SHAPES = [
    ([{"walk": 15}], [15.149]),
    ([{"turn": -90}], []),
    ([{"turn": 10}, {"walk": 10}], [10.051]),
    ([{"walk": 7}, {"turn": -90}], [7.12]),
    ([{"turn": 180}, {"walk": 5}, {"turn": -90}], [5.08]),
    ([{"walk": 3}, {"turn": -60}, {"walk": 8}], [3.0, ("blocked", 5.94)]),
    ([{"localize": "LAWN"}, {"walk": 4}], [4.04]),
]
ARRIVING = [([{"walk": 4}, {"declare_arrival": "here"}], [4.04]), ([{"declare_arrival": "here"}], [])]


def test_the_pilot_s_step_shapes_write_the_moves_of_their_results_as_sent(tmp_path, loop_open):
    """Each step of the pilot's seven shapes that leave the episode open, in turn on one trip: the log's moved entries are exactly moves_of of each step's result as
    sent, the waiting turn carried across steps, never the raw metres or the odometry; each step's snapshot is map_now of the log
    replayed so far."""
    walks = [w for _, ws in PILOT_SHAPES for w in ws]
    env, trip, _ = an_env(tmp_path, executor=Executor(walks))
    expected, pending = [], 0
    for number, (actions, _) in enumerate(PILOT_SHAPES, start=1):
        trip.calls = number
        actions = [{"localize": at("lawn")} if a == {"localize": "LAWN"} else a for a in actions]
        parts = step(env, actions)
        moves, pending = moves_of(json.loads(parts[0]), pending)
        expected += [args for _, args in moves]
        assert [args for _, op, args, _ in logged(tmp_path) if op == "moved"] == expected
        assert parts[1:] == [snapshot_now(tmp_path)]
    assert expected[0] == {"turn_deg": 0, "walked_m": 15.1} and expected[-2] == {"turn_deg": -62, "walked_m": 5.9}
    assert expected[-1] == {"turn_deg": 0, "walked_m": 4}
    assert expected[3] == {"turn_deg": -90 - 2 + 182, "walked_m": 5.1}          # the turn waiting from step 4, then step 5's turn
    assert all(writer == "harness" for writer, op, _, _ in logged(tmp_path) if op == "moved")


class Arriving(Executor):
    """The action tools' stand-in, and the arrival tool, which ends the trip declared (as the framework's ``declare_arrival``)."""

    def call(self, request):
        if request.tool == "declare_arrival":
            self.asked.append((request.tool, dict(request.args)))
            raise TripEnd("declared_arrival", declared=True)
        return super().call(request)


@pytest.mark.parametrize("actions, walks", ARRIVING)
def test_the_pilot_s_shapes_that_declare_arrival_write_their_walk_and_get_no_snapshot(tmp_path, loop_open, actions, walks):
    """[walk, declare_arrival] and [declare_arrival]: the walk before the arrival writes its moved from its row as sent, the arrival
    writes nothing, the episode is over so no snapshot is sent, and the state written at the close is the log's replay."""
    env, _, trip_map = an_env(tmp_path, executor=Arriving(walks))
    parts = step(env, actions)
    result = json.loads(parts[0])
    assert result["episode_over"] is True and len(parts) == 1 and env.arrival is not None
    moves, _ = moves_of(result, 0)
    assert [(op, args) for _, op, args, _ in logged(tmp_path)] == [("moved", args) for _, args in moves]
    assert [args["walked_m"] for _, args in moves] == ([4] if walks else [])
    trip_map.close()
    log = read_log(base(), (tmp_path / "working_map" / LOG_FILE).read_bytes())
    assert (tmp_path / "working_map" / STATE_FILE).read_bytes() == state_bytes(replay(base(), log.entries))


def test_the_log_holds_the_metres_shown_not_the_raw_ones_nor_the_odometry(tmp_path, loop_open):
    """15.149 m walked raw is 15.1 in the step's row and in the log; the odometry (99.9 m here) is never read."""
    env, _, _ = an_env(tmp_path, executor=Executor([15.149]))
    parts = step(env, [{"walk": 15.149}])
    assert json.loads(parts[0])["results"] == [{"walk": 15.149, "walked_m": 15.1, "blocked": False}]
    assert logged(tmp_path)[-1][:3] == ("harness", "moved", {"turn_deg": 0, "walked_m": 15.1})


def test_a_localize_in_the_middle_of_a_step_writes_the_entries_in_the_order_the_rows_ran(tmp_path, loop_open):
    """[walk, localize, turn, walk]: moved, at, moved; the turn before the localize is dropped, the one after it waits for the walk."""
    env, _, _ = an_env(tmp_path, executor=Executor([4.04, 6.06]))
    step(env, [{"turn": 30}, {"walk": 4}, {"localize": at("lawn")}, {"turn": -45}, {"walk": 6}])
    assert [(op, args) for _, op, args, _ in logged(tmp_path)] == [
        ("moved", {"turn_deg": 32, "walked_m": 4}), ("at", {"point": at("lawn"), "picture": list(PICTURE)}),
        ("moved", {"turn_deg": -47, "walked_m": 6.1})]


def test_a_localize_drops_the_turn_waiting_for_a_walk_from_this_step_and_the_one_before(tmp_path, loop_open):
    """A turn that waits at a localize (from the step before, and in the same step) is no part of the walk after the at: that walk's
    moved has turn_deg 0, the turn after the localize counted. Control: with no localize the waiting turns are summed into the walk."""
    env, trip, _ = an_env(tmp_path, executor=Executor([6.0, 5.0]))
    step(env, [{"turn": 30}])
    trip.calls = 2
    step(env, [{"turn": 20}, {"localize": at("lawn")}, {"walk": 6}])
    trip.calls = 3
    step(env, [{"turn": 40}])
    trip.calls = 4
    step(env, [{"turn": -10}, {"walk": 5}])
    assert [(op, args) for _, op, args, _ in logged(tmp_path)] == [
        ("at", {"point": at("lawn"), "picture": list(PICTURE)}), ("moved", {"turn_deg": 0, "walked_m": 6}),
        ("moved", {"turn_deg": 42 - 12, "walked_m": 5})]


def test_a_blocked_walk_stops_the_step_and_the_rows_after_it_write_nothing(tmp_path, loop_open):
    executor = Executor([("blocked", 2.26)])
    env, _, _ = an_env(tmp_path, executor=executor)
    parts = step(env, [{"localize": at("lawn")}, {"walk": 8}, {"remark": ["lawn", "after the wall"]}, {"turn": 90}])
    assert json.loads(parts[0])["ran"] == 2 and len(parts) == 2
    assert [op for _, op, _, _ in logged(tmp_path)] == ["at", "moved"] and executor.asked == [("walk", {"bearing_deg": 0.0, "cap_m": 8.0})]


def test_a_trip_that_ends_inside_a_step_keeps_the_entries_of_the_rows_that_ran(tmp_path, loop_open):
    """A cap ends the trip on the walk after a localize and a mark: the at and the mark are in the log, the walk cut short is a moved
    whose metres are unknown (its row as sent has none), nothing after it runs; the step's mip_nav.working_map row follows its
    tool_result row, which the end wrote; no snapshot."""
    env, _, trip_map = an_env(tmp_path, executor=Executor([], end_at=0))
    parts = step(env, [{"localize": at("lawn")}, {"mark_place": ["lawn", "seen"]}, {"walk": 5}, {"remark": ["lawn", "x"]}])
    assert json.loads(parts[0])["results"][-1] == {"walk": 5} and len(parts) == 1 and env.ended is not None
    assert [(op, args) for _, op, args, _ in logged(tmp_path)] == [
        ("at", {"point": at("lawn"), "picture": list(PICTURE)}), ("place_seen", {"node": "lawn", "seen": "confirmed"}),
        ("moved", {"turn_deg": 0, "walked_m": None})]
    kinds = [r["kind"] for r in events(tmp_path)]
    assert kinds[-2:] == ["tool_result", EVENT_KIND]
    (row,) = events(tmp_path, EVENT_KIND)
    assert row["data"]["entries"] == [1, 2, 3] and row["data"]["snapshot_sha256"] is None
    assert env.act("walk", 3)["over"] is True and len(logged(tmp_path)) == 3        # a row after the end writes nothing
    trip_map.close()
    assert (tmp_path / "working_map" / STATE_FILE).read_bytes() == state_bytes(replay(base(), read_log(
        base(), (tmp_path / "working_map" / LOG_FILE).read_bytes()).entries))


def test_a_step_that_fails_after_rows_ran_keeps_their_entries_and_gets_no_snapshot(tmp_path, loop_open):
    env, _, _ = an_env(tmp_path, executor=Executor([3.33]))
    parts = step(env, [{"localize": at("lawn")}, {"walk": 3}, {"turn": 90}], fail_at=2)
    assert "error" in json.loads(parts[0]) and len(parts) == 1
    assert [op for _, op, _, _ in logged(tmp_path)] == ["at", "moved"]
    (row,) = events(tmp_path, EVENT_KIND)
    assert row["data"]["snapshot_sha256"] is None and row["data"]["entries"] == [1, 2]


# -- the snapshot ------------------------------------------------------------------------------------------------------------------------
def test_the_snapshot_comes_after_a_step_that_ran_and_is_map_now_of_the_log(tmp_path, loop_open):
    """Control: a step that ran gets one more part, map_now of the state the log replays to; the event row holds its sha256."""
    env, _, _ = an_env(tmp_path)
    parts = step(env, [{"localize": at("sculptures")}, {"mark_way": ["l3", "blocked"]}])
    assert len(parts) == 2 and parts[1] == snapshot_now(tmp_path)
    assert parts[1].startswith("Your map now\nYou last said you are at: sculptures (Tall sculptures).\n")
    (row,) = events(tmp_path, EVENT_KIND)
    assert row["data"]["snapshot_sha256"] == hashlib.sha256(parts[1].encode("utf-8")).hexdigest()
    # its channel, map_text, goes with the step's result: test_the_snapshot_s_channel_goes_on_the_call_that_carries_its_step_s_result


def test_the_snapshot_s_channel_goes_on_the_call_that_carries_its_step_s_result(tmp_path, loop_open):
    """The snapshot is made from the map (the map_text channel), and that channel belongs to the model call that carries its step's
    result (the seat's call records, env._parts), not to the call due next when it was made: reply 1's step is refused (no snapshot);
    reply 2's step runs and sends the snapshot before reply 1's result is told. Call 2 holds reply 1's result alone, no map_text;
    call 3 holds map_text with reply 2's result."""
    env, trip, _ = an_env(tmp_path)
    env.told("the briefing", tools=[], asks=True)
    env.replied(None, None, "s1", "reply 1")
    first = step(env, [{"mark_way": ["x9", "open"]}])                # refused: no snapshot
    assert len(first) == 1
    second = step(env, [{"localize": at("lawn")}])                   # reply 2's tool, before reply 1's result is told
    assert len(second) == 2
    env.told(first[0], asks=True)                                     # call 2 begins with reply 1's result
    env.replied(None, None, "s1", "reply 2")
    env.told(second[0], asks=True)                                    # call 3 with reply 2's
    starts = [r["data"] for r in events(tmp_path, "model_call") if r["phase"] == "start"]
    assert len(starts) == 3 and "map_text" not in starts[0]["channels"]
    assert starts[1]["channels"] == ["tool_result:step"]
    assert "map_text" in starts[2]["channels"] and "tool_result:step" in starts[2]["channels"]


@pytest.mark.parametrize("value", [
    {"ran": 0, "asked": 1, "results": [], "walked_total_m": 0, "episode_over": False},
    {"ran": 1, "asked": 2, "results": [{"turn": 90, "turned_deg": 92}], "walked_total_m": 0, "episode_over": False, "error": "lost"},
    {"ran": 1, "asked": 1, "results": [{"declare_arrival": "here"}], "walked_total_m": 0, "episode_over": True},
])
def test_no_snapshot_without_a_row_run_after_an_error_or_once_the_episode_is_over(tmp_path, loop_open, value):
    env, _, _ = an_env(tmp_path)
    seq = env.called("step", {"actions": [{"turn": 90}]})["seq"]
    assert env.answered(seq, "step", json.dumps(value), value=value) == {}
    control = {"ran": 1, "asked": 1, "results": [{"turn": 90, "turned_deg": 92}], "walked_total_m": 0, "episode_over": False}
    seq = env.called("step", {"actions": [{"turn": 90}]})["seq"]
    assert set(env.answered(seq, "step", json.dumps(control), value=control)) == {MAP_NOW}


def test_no_snapshot_on_a_refused_step_for_observe_or_once_the_trip_has_ended(tmp_path, loop_open):
    env, _, _ = an_env(tmp_path)
    assert step(env, [{"mark_way": ["l2", "blocked"]}]) == ["actions[0]: mark_way needs you to say where you are first (localize)"]
    seq = env.called("observe", {"target": "world"})["seq"]
    assert env.answered(seq, "observe", "views", value={"ran": 1}) == {}
    env._end(TripEnd("walked_too_far"))
    assert env.answered(3, "step", "{}", value={"ran": 1, "results": [], "episode_over": False}) == {}


def test_the_loop_s_gate_is_asked_at_each_snapshot(tmp_path, monkeypatch, loop_open):
    """A gate closed after the trip began sends no snapshot, and says so among the close errors."""
    env, _, trip_map = an_env(tmp_path)
    assert len(step(env, [{"turn": 90}])) == 2
    monkeypatch.setattr(T, "WORKING_MAP_LOOP_WORDS_APPROVED", False)
    assert len(step(env, [{"turn": 90}])) == 1
    assert trip_map.errors and T.WORKING_MAP_LOOP_GATE in trip_map.errors[-1]["message"]


def test_with_the_option_off_answered_gives_nothing_and_the_records_hold_no_working_map(tmp_path):
    """The env with no working map: a step's parts are its result alone, and no working-map file or row is made."""
    env, _, _ = an_env(tmp_path, on=False, step_actions=("localize", "declare_unreachable"))
    parts = step(env, [{"localize": at("lawn")}, {"turn": 90}])
    assert len(parts) == 1 and not (tmp_path / "working_map").exists() and events(tmp_path, EVENT_KIND) == []
    assert step(env, [{"mark_way": ["l2", "open"]}])[0].startswith('actions[0]: must be {"walk": m}')


def test_a_core_refusal_while_a_row_runs_is_a_close_error_never_the_model_s(tmp_path, loop_open):
    """A mark that skips the check (our bug) and is refused by the core: the core's refusal log holds it, the close errors name it, the
    row the model reads is unchanged."""
    env, _, trip_map = an_env(tmp_path)
    env.called("step", {"actions": []})
    done = env.act("mark_place", ["lawn", "seen"])          # no localize before it, and no check
    assert done["entry"] == {"mark_place": ["lawn", "seen"]} and logged(tmp_path) == []
    lines = (tmp_path / "working_map" / REFUSALS_FILE).read_text().splitlines()
    assert len(lines) == 2 and json.loads(lines[1])["code"] == "NO_POSITION"
    assert "NO_POSITION" in trip_map.errors[0]["message"] and "a bug of ours" in trip_map.errors[0]["message"]


# -- the records -----------------------------------------------------------------------------------------------------------------------
def test_a_killed_trip_s_log_reads_back_less_its_torn_last_line(tmp_path, loop_open):
    """Control: the whole log reads back with no word. A log whose last line was cut mid-write reads back less that line, saying so,
    and its state is the replay of the entries read. Any other fault is read_log's refusal."""
    env, _, _ = an_env(tmp_path, executor=Executor([2.0]))
    step(env, [{"localize": at("lawn")}, {"walk": 2}, {"remark": ["lawn", "a note"]}])
    data = (tmp_path / "working_map" / LOG_FILE).read_bytes()
    whole, torn = read_trip_log(base(), data)
    assert torn is None and len(whole.entries) == 3
    cut, torn = read_trip_log(base(), data[:-7])
    assert torn == TORN_LINE.format(entries=2) and [e.op for e in cut.entries] == ["at", "moved"]
    assert state_bytes(cut.state) == state_bytes(replay(base(), whole.entries[:2]))
    with pytest.raises(Exception, match="not the canonical JSON|LOG"):
        read_trip_log(base(), data.replace(b'"a note"', b'"a  note" '))


def test_the_record_names_the_rules_the_base_the_words_the_counts_and_the_log(tmp_path, loop_open):
    env, _, trip_map = an_env(tmp_path, executor=Executor([2.0]))
    step(env, [{"localize": at("lawn")}, {"walk": 2}, {"mark_place": ["lawn", "seen"]}])
    step(env, [{"mark_way": ["x9", "open"]}])
    trip_map.close()
    record = trip_map.record()
    log = (tmp_path / "working_map" / LOG_FILE).read_bytes()
    assert record == {"rules": WorkingMap.start(base()).rules.to_json(), "topology_sha256": base().topology_sha256,
                      "picture": list(PICTURE), "loop_words_sha256": loop_words_sha256(), "action_words_sha256": action_words_sha256(),
                      "entries": {"agent": {"at": 1, "place_seen": 1}, "harness": {"moved": 1}}, "refusals": 0,
                      "step_refusals": {"UNKNOWN_EDGE": 1}, "log": "working_map/log.jsonl",
                      "log_sha256": hashlib.sha256(log).hexdigest()}
    assert (tmp_path / "working_map" / STATE_FILE).read_bytes() == state_bytes(read_log(base(), log).state)


def test_the_action_words_hash_moves_with_each_of_the_step_s_words_for_the_three(monkeypatch):
    before = action_words_sha256()
    monkeypatch.setitem(T.WORKING_MAP_REFUSALS, "remark", {"UNKNOWN_NODE": "no such id {id}"})
    assert action_words_sha256() != before
    monkeypatch.undo()
    monkeypatch.setattr("mip_nav.trip_map.WORKING_MAP_LINES", ", then the map")
    assert action_words_sha256() != before


# -- the option's refusals --------------------------------------------------------------------------------------------------------------
ON = {"working_map": "on", "map_text": "list"}


def check(options, capsys):
    """The plan's check of these options (``describe --check-options``): its status and the message it gives (its JSON's, on a refusal)."""
    status = cli.main(["describe", "--check-options", json.dumps(options)])
    err = capsys.readouterr().err
    return status, json.loads(err)["message"] if status == 2 else err


def test_the_option_is_refused_while_either_flag_is_false(monkeypatch, capsys):
    """Both switches turned off (a function's patch, as before fw-35): the plan's check refuses on (the list's gate names map_text
    list); the list's on alone: the loop's gate by name. Both on: accepted (control)."""
    monkeypatch.setattr(T, "WORKING_MAP_WORDS_APPROVED", False)
    monkeypatch.setattr(T, "WORKING_MAP_LOOP_WORDS_APPROVED", False)
    status, err = check(ON, capsys)
    assert status == 2 and T.WORKING_MAP_GATE in err
    monkeypatch.setattr(T, "WORKING_MAP_WORDS_APPROVED", True)
    status, err = check(ON, capsys)
    assert status == 2 and f"working_map on: {T.WORKING_MAP_LOOP_GATE}" in err
    monkeypatch.setattr(T, "WORKING_MAP_LOOP_WORDS_APPROVED", True)
    assert check(ON, capsys)[0] == 0
    assert check({"working_map": "off"}, capsys)[0] == 0


@pytest.mark.parametrize("change, words", [
    ({"map_text": "parse"}, mip_nav.trip.WORKING_MAP_NEED_LIST),
    ({"map_text": "none"}, mip_nav.trip.WORKING_MAP_NEED_LIST),
    ({"localize": "no"}, mip_nav.trip.WORKING_MAP_NEED_LOCALIZE),
    ({"cell": "map2world_routes", "map_text": "parse"}, None),          # the routes cell's own rule comes first
    ({"cell": "map2world_free_jev"}, "cell map2world_free_jev serves observe:jev"),
    ({"cell": "map2world_free_routes", "map_text": "list"}, None),
    ({"cell": "map2world_free_tool"}, "cell map2world_free_tool serves observe:signs, step:go_to"),
])
def test_the_plan_s_check_refuses_on_by_name(loop_open, capsys, change, words):
    """Control: on with a list, a shown map, localize and the default or a free cell with no tool of its own passes."""
    assert check({**ON, "cell": "map2world_free_walk"}, capsys)[0] == 0
    status, err = check({**ON, **change}, capsys)
    assert status == 2
    if words is not None:
        assert words in err and "working_map on keeps the agent's working map" in err


@pytest.mark.parametrize("condition", ["blank", "withheld"])
def test_on_needs_a_shown_map(loop_open, capsys, condition):
    status, err = check({**ON, "map_condition": condition}, capsys)
    assert status == 2 and "it needs map_condition shown" in err


def test_by_default_the_option_is_admitted_by_the_plan_s_check_and_the_runner_s_plan(capsys):
    """With no patch (both switches as the code sets them, fw-35): the plan's check admits on with a list, and make_spec (every runner
    path, the check in a process of its own) plans it as a row of its own; off is planned with no row label (control); its other needs
    still hold (no localize: refused by name). The default stays off."""
    from mapnav_runner import episode, machine
    from graph_fixture import pin_design_contract
    pin = pin_design_contract()
    assert T.WORKING_MAP_WORDS_APPROVED is True and T.WORKING_MAP_LOOP_WORDS_APPROVED is True
    assert cli.WORKING_MAP_OPTION.values[0] == "off" and cli.DEFAULT_STEP_ACTIONS == ("localize", "declare_unreachable")
    assert check(ON, capsys)[0] == 0 and check({**ON, "map_text": "list_xy"}, capsys)[0] == 0
    spec = episode.make_spec("mip_nav", pin.EPISODE, machine.Machine(), models=pin.named("mip_nav"), options={"working_map": "off"})
    assert spec.options["working_map"] == "off" and episode.row_label(spec) is None
    spec = episode.make_spec("mip_nav", pin.EPISODE, machine.Machine(), models=pin.named("mip_nav"), options=ON)
    assert spec.options["working_map"] == "on" and "working_map=on" in episode.row_label(spec)
    with pytest.raises(ValueError, match="it needs localize=yes"):
        episode.make_spec("mip_nav", pin.EPISODE, machine.Machine(), models=pin.named("mip_nav"), options={**ON, "localize": "no"})


def a_trip(folder, **kwargs):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    map_path = folder / "map.png"
    Image.new("RGB", (2000, 1760), (240, 236, 220)).save(map_path)
    topology = folder / "topology.json"
    topology.write_bytes(reading())
    options = {"map_path": map_path, "map_topology": topology, "map_text": "list", "working_map": True,
               "step_actions": WITH, **kwargs}
    if options["map_path"] is None or options["map_text"] not in ("list", "list_xy", "parse"):
        options["map_topology"] = None
    return MipNavTrip(request="Go to the bus stop", seat=Seat(backend="claude", model="claude-opus-5-5", effort="xhigh"), executor=None,
                      trip_dir=folder / "trip", arrival_m=3.0, **options)


def test_the_trip_refuses_on_by_name_and_keeps_the_base_of_its_list(tmp_path, monkeypatch, loop_open):
    """Control: a trip with on keeps the base its list is of (the reading at the picture as sent). Each refusal by name, before any
    record: map_text parse, a blank map, no localize, a cell with a tool of its own, the oracle level; and the three actions only with
    the option."""
    trip = a_trip(tmp_path / "ok")
    assert trip.working_map and trip.map_base.picture == PICTURE and trip.map_base.topology_sha256 == hashlib.sha256(reading()).hexdigest()
    for name, kwargs, words in (
            ("parse", {"map_text": "parse"}, mip_nav.trip.WORKING_MAP_NEED_LIST),
            ("blank", {"map_blank": True, "map_text": "none"}, mip_nav.trip.WORKING_MAP_NEED_LIST),
            ("noloc", {"step_actions": WITH[1:]}, mip_nav.trip.WORKING_MAP_NEED_LOCALIZE),
            ("cell", {"cell": "map2world_free_jev"}, "cell map2world_free_jev serves observe:jev"),
            ("oracle", {"oracle": object()}, mip_nav.trip.WORKING_MAP_ORACLE)):
        with pytest.raises(Refused) as refused:
            a_trip(tmp_path / name, **kwargs)
        assert words in str(refused.value), name
        assert not (tmp_path / name / "trip").exists()
    with pytest.raises(ValueError, match="together, exactly when working_map is on"):
        a_trip(tmp_path / "off", working_map=False)
    with pytest.raises(ValueError, match="together, exactly when working_map is on"):
        a_trip(tmp_path / "two", step_actions=("localize", "mark_way", "remark"))


def test_the_trip_with_the_loop_s_flag_closed_is_refused(tmp_path, monkeypatch):
    """The loop's switch off (a function's patch), the list's on: the trip refuses on by the loop's gate. By default it is made."""
    assert a_trip(tmp_path / "default").working_map is True
    monkeypatch.setattr(T, "WORKING_MAP_WORDS_APPROVED", True)
    monkeypatch.setattr(T, "WORKING_MAP_LOOP_WORDS_APPROVED", False)
    with pytest.raises(Refused, match="working_map on: the working map in the loop's words"):
        a_trip(tmp_path / "t")


def test_a_trip_whose_base_is_not_of_the_picture_as_sent_ends_before_any_model_call(tmp_path, loop_open):
    """A base of another picture than the map as sent is an error of ours: run ends the trip with it before the first capture and the
    first model call, and writes its result."""
    other = make_base(reading(), None, (400, 300))
    trip = a_trip(tmp_path / "t", map_base=other, map_list="a list\n")
    result = trip.run()
    assert result["termination"] == "error" and result["calls"] == 0 and "working_map" not in result
    assert "the working map's base is of a 400 x 300 picture" in json.dumps(result["details"])


def test_navigate_refuses_on_at_the_oracle_level_before_any_record(tmp_path, monkeypatch, capsys, loop_open):
    """The runner's plan cannot see the setting; navigate can (its --oracle-socket): refused there, nothing written, no connection.
    Control: the same in setting K goes to the trip with the base and the option, and the start pose seeds nothing."""
    set_keys(monkeypatch, cli.CONTRACT)
    trips, connects = [], []
    captured(monkeypatch, trips, connects)
    (tmp_path / "k").mkdir()
    assert cli.main(argv(tmp_path / "k") + ["--map-text", "list", "--working-map", "on"]) == 0
    handed = trips[-1]
    assert handed["working_map"] is True and handed["map_base"].picture == PICTURE
    assert handed["step_actions"] == ("localize", "declare_unreachable", "mark_way", "mark_place", "remark")
    assert TripMap(handed["map_base"], tmp_path / "k_map").map.entries == ()          # setting K's start pose seeds nothing
    (tmp_path / "o").mkdir()
    args = argv(tmp_path / "o")
    at_pose = args.index("--start-pose-map")
    del args[at_pose:at_pose + 2]
    socket = tmp_path / "relay.sock"
    socket.write_text("")
    told = len(trips), len(connects)
    for row in ("oracle-pose", "oracle-start-route"):      # each of its labelled oracle rows names itself (O105)
        assert cli.main(args + ["--oracle-socket", str(socket), "--oracle-row", row, "--map-text", "list",
                                "--working-map", "on"]) == 2
        assert mip_nav.trip.WORKING_MAP_ORACLE in capsys.readouterr().err
    assert (len(trips), len(connects)) == told and not (tmp_path / "o" / "trip").exists()


def test_a_working_map_run_is_a_row_of_its_own(monkeypatch):
    """Once the harness's check lets it through (stubbed, as the owner's yes would): the row label names working_map=on beside the list,
    so it never pools with a list run without it."""
    from mapnav_runner import designs, episode, machine
    from graph_fixture import pin_design_contract
    pin = pin_design_contract()
    monkeypatch.setattr(designs.Design, "resolve_options", lambda self, given: {**{o.name: o.values[0] for o in self.options}, **given})
    labels = {name: episode.row_label(episode.make_spec("mip_nav", pin.EPISODE, machine.Machine(), models=pin.named("mip_nav"),
                                                        options=options))
              for name, options in (("list", {"map_text": "list"}), ("on", ON), ("off", {"working_map": "off"}))}
    assert labels["off"] is None and labels["list"] == "ablation map_text=list" and "working_map=on" in labels["on"]
    assert labels["on"] != labels["list"]


def test_with_the_option_off_what_moves_is_the_config_the_version_and_the_prompt_tree(tmp_path):
    """A6: the resolved config of every run holds working_map off (so its config_sha256 moves), the harness version is 0.8.22 (trip_start's
    version), and the prompt tree's hash is of mip_code/ with step.py in it (the config example pins it); the bytes a model reads with the
    option off are test_wire's, test_trip_offline's, test_replay's and test_words' pins, untouched."""
    from mapnav_agent.events import tree_sha256
    import mip_nav
    from mip_nav.trip import MIP_CODE
    assert mip_nav.__version__ == "0.9.4"          # 0.8.4 moved it first (W2b-2a), 0.8.5 the gates (fw-35), 0.8.6 the door words (O-a), 0.8.7 P31, 0.8.8 G3, 0.8.9 the owned map's gate (fw-36), 0.8.10 the tracked position (P35), 0.8.11 its gate (fw-38), 0.8.12 the odometry line (T3), 0.8.13 its gate (fw-40), 0.8.14 go_to behind its closed gate (T5), 0.8.15 its gate (fw-42), 0.8.16 the approach aims again after a go-around (T7), 0.8.17 the measured arrival behind its closed gate (T8), 0.8.18 its gate (fw-45), 0.8.19 an accept that cannot block the trip's end (T10), 0.8.20 the map gap behind its closed gate (T12), 0.8.21 its gate (fw-47), 0.8.22 the trip rules behind their closed gate (T22), 0.9.0 the start and its route row (O105), 0.9.1 the route row's arms behind their closed gate (Stage 2 Phase 0.5), 0.9.2 the cc seat's CLI 2.1.339 (O106), 0.9.3 one session window for every model and the pinned prices (clean round Q1, Q5), 0.9.4 the map reader behind its switch (W7; 0.9.3 on its branch before the join)
    assert cli.DEFAULT_STEP_ACTIONS == ("localize", "declare_unreachable")
    example = json.loads((_HOOK.ROOT / "configs/schemas/config/v1/examples/mip_nav.resolved.json").read_text())
    assert example["options"]["working_map"] == "off" and example["prompts"]["sha256"] == tree_sha256(MIP_CODE)
    assert 'MAP_NOW = "map_now"' in (MIP_CODE / "mip/tools/map2world/step.py").read_text()
    from mip_nav.env import MAP_NOW as ENV_KEY
    assert ENV_KEY == "map_now"
