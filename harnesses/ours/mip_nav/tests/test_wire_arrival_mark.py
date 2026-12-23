"""The wire of free trips with the measured arrival (round 3 T8, mip_nav's ``arrival_mark=depth``), with no patch: the gate as the code
sets it, on since the owner's yes for test rows (docs/DECISIONS.md fw-45; MIP's processes read no flag, the trip hands them the words): the requests
the real pinned Claude CLI sends MIP's scripted endpoint, caught by test_wire.py's relay. The world is the toolkit's box world with
960 x 540 frames, sent at 640 x 360, and two walls whose distances are known from how the scene is built: the near face of one 3.0 m
to the robot's right, of the other 4.3 m ahead. The radius step's words state is 3 m.

Trips: alone (a declaration too far, measured at the wall's 4.3 m; each refusal; an unknown action's line; a walk, a declaration
with no look since; a look and a declaration that stands, 2.8 m off), beside the same trip without the option (each marked
declaration the base refuses in its own words, the plain one put in the base's refused form, the last one the base's plain
declaration); with go_to point (a go_to, a look, then a declaration that stands); with position tracked; with the odometry line; with
working_map graph; with declare_unreachable ending the trip after a refused declaration. Every text the option adds is in
``arrival_mark_model_words``, and nothing else differs."""
import copy
import json
import re

import pytest

import mapnav_agent.tools as T
from mapnav_toolkit.testing.fake_world import Box, FakeParams

from mip_nav import cli
from mip_nav.trip import seat_clients
from mip_nav.trip_arrival_mark import EVENT_KIND, REFUSAL_KINDS
from mip_nav.trip_odometry import EVENT_KIND as ODOMETRY_KIND
from mip_nav.trip_position import EVENT_KIND as TRACKED_KIND

from graph_fixture import yard_reading
from standin import needs_mip, run
from test_wire import BUDGET_USD
from test_wire_tracked import scaled_reading
from wire_capture import Relay

SIZE = (800, 400)
AHEAD_WALL = Box(4.3, 4.7, -10.0, 10.0, height_m=2.0)
RIGHT_WALL = Box(-2.0, 2.0, -3.4, -3.0, height_m=2.0)
LARGE = FakeParams(width_px=960, height_px=540)
CENTRE = [320, 180]
LU = ("localize", "declare_unreachable")
EVIDENCE = "the wall is close ahead"


def mark(view, point, evidence=EVIDENCE):
    return {"declare_arrival": {"evidence": evidence, "view": view, "point": point}}


ALONE_MOVES = [
    ["observe", {"target": "world"}],
    ["step", {"actions": [mark("ahead", CENTRE)]}],                       # 1: too far, 4.3 m
    ["step", {"actions": [mark("front", CENTRE)]}],                       # 2: view
    ["step", {"actions": [mark("ahead", [320, 0])]}],                     # 3: no depth, the sky above the wall
    ["step", {"actions": [mark("ahead", [700, 10])]}],                    # 4: point
    ["step", {"actions": [{"declare_arrival": "here"}]}],                 # 5: shape, the plain form
    ["step", {"actions": [{"walk": 1}, mark("ahead", CENTRE)]}],          # 6: no look, by the step's list: the walk does not run
    ["step", {"actions": [{"fly": 1}]}],                                  # 7: the unknown action's line names the marked shape
    ["step", {"actions": [{"walk": 1.5}]}],                               # 8: 2.8 m from the wall now
    ["step", {"actions": [mark("ahead", CENTRE)]}],                       # 9: no look since the robot moved, by its state
    ["observe", {"target": "world"}],
    ["step", {"actions": [mark("ahead", CENTRE)]}]]                       # 11: stands, 2.8 m
# The same trip without the option: the marked declarations the base refuses in its own words, the plain one in the form the base
# refuses in the same words (so the trip goes on), and the last one the base's plain declaration with the same evidence.
OFF_MOVES = copy.deepcopy(ALONE_MOVES)
OFF_MOVES[5] = ["step", {"actions": [{"declare_arrival": " "}]}]
OFF_MOVES[-1] = ["step", {"actions": [{"declare_arrival": EVIDENCE}]}]
GO_TO_MOVES = [["observe", {"target": "world"}], ["step", {"actions": [{"go_to": {"view": "right", "point": CENTRE}}]}],
               ["observe", {"target": "world"}], ["step", {"actions": [mark("ahead", CENTRE)]}]]       # 1.0 m: stands
TRACKED_MOVES = [["observe", {"target": "world"}],
                 ["step", {"actions": [{"at": {"point": [400, 200], "facing": 0}}, mark("ahead", CENTRE)]}],
                 ["step", {"actions": [{"at": "tracked"}, {"walk": 1.5}]}], ["observe", {"target": "world"}],
                 ["step", {"actions": [{"at": "tracked"}, mark("ahead", CENTRE)]}]]
ODOMETRY_MOVES = [["observe", {"target": "world"}], ["step", {"actions": [mark("ahead", CENTRE)]}],
                  ["step", {"actions": [mark("right", CENTRE)]}]]                                       # 3.0 m: stands (radius 3.5)
GRAPH_MOVES = [["observe", {"target": "world"}], ["step", {"actions": [{"localize": [200, 200]}, mark("ahead", CENTRE)]}],
               ["step", {"actions": [mark("right", CENTRE)]}]]
UNREACHABLE_MOVES = [["observe", {"target": "world"}], ["step", {"actions": [mark("ahead", CENTRE)]}],
                     ["step", {"actions": [{"declare_unreachable": "the wall is in the way"}]}]]


def twin(moves, first=None):
    """The off twin of an option trip (F7): each step with its marked declarations taken out (a step left empty does a localize, or
    keeps its at), then the base's plain declaration; observes as they were. It shares the option trip's base texts (each kind of
    line, entry and refusal) without sharing its moves."""
    out = []
    for tool, args in moves:
        if tool != "step":
            out.append([tool, args])
            continue
        kept = [a for a in args["actions"] if not isinstance(a.get("declare_arrival"), dict)]
        out.append(["step", {"actions": kept or [first or {"localize": [200, 200]}]}])
    end = [{"at": "tracked"}] if first is not None else []
    return [*out, ["step", {"actions": [*end, {"declare_arrival": EVIDENCE}]}]]


CASES = {
    "alone": (ALONE_MOVES, dict(parse=scaled_reading(), step_actions=LU, arrival_mark="depth")),
    "alone_off": (OFF_MOVES, dict(parse=scaled_reading(), step_actions=LU)),
    "go_to": (GO_TO_MOVES, dict(parse=scaled_reading(), step_actions=("go_to", *LU), go_to="point", arrival_mark="depth")),
    "tracked": (TRACKED_MOVES, dict(parse=scaled_reading(), position="tracked", step_actions=("at", "declare_unreachable"),
                                    arrival_mark="depth")),
    "odometry": (ODOMETRY_MOVES, dict(parse=scaled_reading(), odometry="line", step_actions=LU, arrival_mark="depth", arrival_m=3.5)),
    "graph": (GRAPH_MOVES, dict(parse=yard_reading(), working_graph=True, step_actions=LU, arrival_mark="depth", arrival_m=3.5)),
    "unreachable": (UNREACHABLE_MOVES, dict(parse=scaled_reading(), step_actions=LU, arrival_mark="depth")),
}
TWINS = {f"{name}_twin": (twin(moves, {"at": "tracked"} if name == "tracked" else None),
                          {k: v for k, v in options.items() if k != "arrival_mark"})
         for name, (moves, options) in CASES.items() if name not in ("alone", "alone_off")}
CASES.update(TWINS)


def a_trip(folder, moves, **options):
    from mapnav_toolkit.runtime import BudgetLimits, Ledger
    relay = Relay(folder / "wire")
    try:
        result, events, adapter = run(folder, executable=str(relay.cli(seat_clients()["mip:cc"])), moves=moves,
                                      ledger=Ledger(BudgetLimits(max_cost_usd=BUDGET_USD)), map_size=SIZE,
                                      boxes=(AHEAD_WALL, RIGHT_WALL), params=LARGE, **options)
    finally:
        relay.close()
    return {"trip": folder / "trip", "bodies": [r.json() for r in relay.messages()], "result": result, "events": events,
            "adapter": adapter}


@pytest.fixture(scope="module")
def wire(tmp_path_factory):
    needs_mip()
    assert T.ARRIVAL_MARK_WORDS_APPROVED is True           # the code's (fw-45): no patch below
    assert T.GO_TO_WORDS_APPROVED is True and T.ODOMETRY_WORDS_APPROVED is True       # fw-42, fw-40: no patch
    out = {}
    for name, (moves, options) in CASES.items():
        out[name] = a_trip(tmp_path_factory.mktemp(f"wire_arrival_mark_{name}"), moves, **options)
    assert T.ARRIVAL_MARK_WORDS_APPROVED is True
    return out


def uses(body):
    return {b["id"]: b["name"] for m in body["messages"] if m["role"] == "assistant" for b in m["content"] if b.get("type") == "tool_use"}


def step_results(body):
    """Each step's result as sent, in order: the texts of its tool_result."""
    named = uses(body)
    return [[c["text"] for c in b["content"] if c["type"] == "text"] for m in body["messages"] if m["role"] == "user"
            for b in m["content"] if isinstance(b, dict) and b.get("type") == "tool_result" and named[b["tool_use_id"]].endswith("step")]


def last(trip):
    return step_results(trip["bodies"][-1])


def kinds(trip, kind):
    return [e for e in trip["events"] if e["kind"] == kind]


def test_a_far_mark_is_refused_with_the_scene_s_distance_and_a_near_one_stands(wire):
    """As sent: the declaration at the ahead picture's centre (the wall's 4.3 m) is refused with measured_m 4.3 and the sentence,
    the trip goes on; after a walk of 1.5 m and a look, the same mark (2.8 m) stands and the trip ends declared_arrival, with the one
    arrival_declared event, whose data equal the base trip's (the same evidence). Each call counts against the trip's budget: the
    alone trip made as many model calls as its twin without the option, one per request. The robot stands 1.5 m on."""
    trip, off = wire["alone"], wire["alone_off"]
    results = last(trip)
    refused = json.loads(results[0][0])
    assert refused == {"ran": 1, "asked": 1, "results": [{**mark("ahead", CENTRE), "measured_m": 4.3,
                       "refused": "the point you marked is 4.3 meters from the robot by its depth camera; an arrival is declared "
                                  "within 3 meters. The episode goes on."}], "walked_total_m": 0, "episode_over": False}
    final = [e for e in trip["events"] if e["kind"] == "tool_result" and e["data"]["tool"] == "step"][-1]["x"]["value"]
    assert final == {"ran": 1, "asked": 1, "results": [mark("ahead", CENTRE)], "walked_total_m": 1.5, "episode_over": True}
    assert trip["result"]["termination"] == "declared_arrival" and trip["result"]["declared_arrival"] is True
    arrival, = kinds(trip, "arrival_declared")
    base, = kinds(off, "arrival_declared")
    assert arrival["data"]["evidence"] == base["data"]["evidence"] == EVIDENCE and set(arrival["data"]) == set(base["data"])
    assert {**arrival["data"], "details": None} == {**base["data"], "details": None}
    assert set(arrival["data"]["details"]) == set(base["data"]["details"]) == {"tool_call"}     # its own trip's row number
    assert trip["result"]["calls"] == off["result"]["calls"] == len(trip["bodies"]) == len(off["bodies"]) >= len(ALONE_MOVES)
    assert trip["result"]["tool_calls"] == off["result"]["tool_calls"]
    rows = kinds(trip, EVENT_KIND)
    assert [r["data"]["stood"] for r in rows] == [False, True]
    assert [r["data"]["measured_m"] for r in rows] == [pytest.approx(4.3, abs=0.01), pytest.approx(2.8, abs=0.01)]
    assert trip["adapter"].sim.x == pytest.approx(1.5, abs=0.01)


def test_each_refusal_as_sent_and_the_record(wire):
    """The refusals as sent, each in its words, with nothing run (the walk before a declaration in one step did not run); the unknown
    action's line ends with the marked shape. result.json's arrival_mark: the words' sha256, the radius, two measured, one stood, one
    too far, one refusal of each kind but no_look's two; trip_start names the option; one row per declaration measured, right after
    its step's tool_result row and before the arrival_declared row; no localization row."""
    trip = wire["alone"]
    results = last(trip)
    assert results[1:6] == [[f"actions[0]: {T.go_to_view_refusal(['ahead', 'right', 'behind', 'left'])}"],
                            [f"actions[0]: {T.ARRIVAL_MARK_NO_DEPTH}"], [f"actions[0]: {T.go_to_point_refusal(640, 360)}"],
                            [f"actions[0]: {T.ARRIVAL_MARK_SHAPE_REFUSAL}"], [f"actions[1]: {T.ARRIVAL_MARK_NO_LOOK}"]]
    assert results[6] == ['actions[0]: must be {"walk": m}, {"turn": d}, {"localize": [x, y]}, {"declare_unreachable": "<why>"} or '
                          + T.ARRIVAL_MARK_SHAPE]
    assert json.loads(results[7][0])["results"][0]["walked_m"] == 1.5
    assert results[8] == [f"actions[0]: {T.ARRIVAL_MARK_NO_LOOK}"]
    assert trip["result"]["arrival_mark"] == {"words_sha256": T.arrival_mark_model_words_sha256(), "radius_m": 3.0, "measured": 2,
                                              "stood": 1, "too_far": 1,
                                              "refusals": {"shape": 1, "no_look": 2, "view": 1, "point": 1, "no_depth": 1}}
    assert set(trip["result"]["arrival_mark"]["refusals"]) == set(REFUSAL_KINDS)
    start, = kinds(trip, "trip_start")
    assert start["x"]["arrival_mark"] == "depth" and start["data"]["step_actions"] == list(LU)
    events = trip["events"]
    rows = [i for i, e in enumerate(events) if e["kind"] == EVENT_KIND]
    arrival = next(i for i, e in enumerate(events) if e["kind"] == "arrival_declared")
    for i in rows:
        before = events[i - 1]
        assert before["kind"] == "tool_result" and before["data"]["tool"] == "step" and before["x"]["by"] == "model"
        assert events[i]["cause"] == before["cause"] and i < arrival
    assert all(events[i]["data"]["pixel"] == [479.5, 269.5] and events[i]["data"]["sent"] == [640, 360]
               and events[i]["data"]["frame"] == [960, 540] and events[i]["data"]["radius_m"] == 3.0 for i in rows)
    assert not kinds(trip, "localization")
    off = wire["alone_off"]
    assert "arrival_mark" not in off["result"] and "arrival_mark" not in kinds(off, "trip_start")[0]["x"]
    assert not kinds(off, EVENT_KIND)


def test_the_runner_s_check_of_the_record_s_channels_passes_with_the_declaration_and_fails_without(wire):
    """The calls after a measured declaration carry depth_point. The runner's own channel check passes the trip's events with the roles
    as the run's options declare them and refuses them with the base roles, naming depth_point; the run without it passes the base."""
    from mapnav_runner import conformance, designs
    events = wire["alone"]["trip"] / "events.jsonl"
    design = designs.get("mip_nav")
    assert conformance.channel_problems(events, design.roles_in({"arrival_mark": "depth"})) == []
    assert conformance.channel_problems(events, design.roles) == [
        f"navigator was sent 'depth_point', which its declaration {list(cli.NAVIGATOR.sees)} does not name"]
    assert conformance.channel_problems(wire["alone_off"]["trip"] / "events.jsonl", [cli.NAVIGATOR]) == []         # control


def test_the_runner_s_check_of_a_run_passes_the_trip_by_the_options_the_runner_s_plan_resolves(wire):
    """With no patch, the runner's own check of a run's channels (``conformance.run_channel_problems``, the one ``./mapnav
    conformance``'s runner trip makes) passes the measured-arrival trip's own records with a report whose options are those the
    runner's plan resolves for arrival_mark=depth (make_spec: the harness's real check, in a process of its own); with the options of
    a run that asks for nothing it refuses them, naming depth_point. Control: the off trip passes with the plain run's options."""
    from mapnav_runner import conformance, designs, episode, machine
    from graph_fixture import pin_design_contract
    pin = pin_design_contract()
    spec = lambda options: episode.make_spec("mip_nav", pin.EPISODE, machine.Machine(), models=pin.named("mip_nav"), options=options)
    depth, plain = spec({"arrival_mark": "depth"}).options, spec({}).options
    assert depth["arrival_mark"] == "depth" and plain["arrival_mark"] == "off"
    design, events = designs.get("mip_nav"), wire["alone"]["trip"] / "events.jsonl"
    assert conformance.run_channel_problems(design, {"config": {"options": depth}}, events) == []
    assert conformance.run_channel_problems(design, {"config": {"options": plain}}, events) == [
        f"navigator was sent 'depth_point', which its declaration {list(cli.NAVIGATOR.sees)} does not name"]
    off = wire["alone_off"]["trip"] / "events.jsonl"
    assert conformance.run_channel_problems(design, {"config": {"options": plain}}, off) == []                    # control


def test_with_go_to_a_go_to_then_a_look_then_a_declaration_that_stands(wire):
    """go_to point too: the go_to walks 2 m toward the right wall and stops 1 m short; after a look, the mark on the wall ahead of the
    robot (the right wall, 1.0 m off) stands. The two options' rows are each their own."""
    trip = wire["go_to"]
    entry = json.loads(last(trip)[0][0])["results"][0]
    assert entry["walked_m"] == 2 and entry["left_m"] == 1
    row, = kinds(trip, EVENT_KIND)
    assert row["data"]["stood"] is True and row["data"]["measured_m"] == pytest.approx(1.0, abs=0.01)
    assert len(kinds(trip, "mip_nav.go_to")) == 1 and trip["result"]["termination"] == "declared_arrival"
    start, = kinds(trip, "trip_start")
    assert start["x"]["go_to"] == "point" and start["x"]["arrival_mark"] == "depth"


def test_with_the_tracked_position_the_tracked_line_follows_a_refused_declaration(wire):
    """position tracked: [at, a declaration too far] runs the at and refuses the declaration; the step's tracked line follows as after
    any step that ran. After a walk and a look, [at tracked, the declaration] stands."""
    trip = wire["tracked"]
    results = last(trip)
    first = json.loads(results[0][0])
    assert first["ran"] == 2 and first["results"][1]["measured_m"] == 4.3 and "refused" in first["results"][1]
    assert results[0][1].startswith("Tracked by the robot's odometry from the position you gave: at [400, 200]")
    assert trip["result"]["termination"] == "declared_arrival"
    assert [r["data"]["tool"] for r in kinds(trip, TRACKED_KIND)].count("step") == 3


def test_with_the_odometry_line_it_follows_a_refused_declaration(wire):
    """odometry line (radius 3.5): the line follows the step whose declaration was refused (4.3 m, told with the trip's radius); the
    right wall's mark, 3.0 m off, stands."""
    trip = wire["odometry"]
    results = last(trip)
    entry = json.loads(results[0][0])["results"][0]
    assert entry["measured_m"] == 4.3 and entry["refused"] == T.arrival_mark_too_far(4.3, 3.5) and "within 3.5 meters" in entry["refused"]
    assert results[0][1].startswith("By the robot's own odometry, it is now 0.0 m ahead and 0.0 m to the right")
    assert len(kinds(trip, ODOMETRY_KIND)) == 1
    row = kinds(trip, EVENT_KIND)[-1]["data"]
    assert row["measured_m"] == pytest.approx(3.0, abs=0.002) and row["stood"] is True and row["radius_m"] == 3.5
    assert trip["result"]["termination"] == "declared_arrival"


def test_with_the_owned_map_its_line_follows_and_a_declaration_writes_nothing(wire):
    """working_map graph: [localize, a declaration too far] writes the localize's at and nothing for the declaration; the owned map's
    line follows the step."""
    trip = wire["graph"]
    results = last(trip)
    first = json.loads(results[0][0])
    assert first["ran"] == 2 and first["results"][0] == {"localize": [200, 200]} and "refused" in first["results"][1]
    assert results[0][1].startswith("You last said you are")


def test_with_declare_unreachable_a_refused_declaration_leaves_it_to_end_the_trip(wire):
    trip = wire["unreachable"]
    assert trip["result"]["termination"] == "declared_unreachable" and trip["result"]["declared_arrival"] is False
    assert trip["result"]["arrival_mark"]["too_far"] == 1 and not kinds(trip, "arrival_declared")


# ----- the words list is whole ---------------------------------------------------------------------------------------------------
NUMBER = r"[0-9]+(?:\.[0-9]+)?"
NEVER = "(?!)"
LISTED = {name: text for name, text, _ in T.arrival_mark_model_words()}
BASE_SHAPE_REFUSAL = T.step_action_problem("declare_arrival", {"evidence": "x"}, 20, LU)      # the base's words for a marked one
BASE_SENTENCE = ('{"declare_arrival": "<what shows you are there>"} = permanently ENDS the episode — issue it only when you '
                 'believe the robot is within 3 meters of the destination.')


def listed(name, slots=None):
    """The listed text ``name`` as a pattern, its slots by ``slots``; NEVER when the list does not hold it."""
    if name not in LISTED:
        return NEVER
    text = re.escape(LISTED[name])
    for slot, rx in (slots or {}).items():
        text = text.replace(re.escape("{" + slot + "}"), rx)
    return text


UNIT = "(?:" + listed("GO_TO_METER") + "|" + listed("GO_TO_METERS") + ")"
SENTENCE = listed("ARRIVAL_MARK_SENTENCE", {"arrival": NUMBER + " " + UNIT})
VIEWS = r"[a-z°, 0-9]+?(?:" + listed("GO_TO_VIEW_JOIN") + r"[a-z°, 0-9]+?)*"
REFUSAL = "(?:" + "|".join([listed("ARRIVAL_MARK_SHAPE_REFUSAL"), listed("ARRIVAL_MARK_NO_LOOK"), listed("ARRIVAL_MARK_NO_DEPTH"),
                            listed("GO_TO_VIEW", {"views": VIEWS}),
                            listed("GO_TO_POINT", {"width": "[0-9]+", "height": "[0-9]+"})]) + ")"
TOO_FAR = listed("ARRIVAL_MARK_TOO_FAR", {"measured": NUMBER + " " + UNIT, "arrival": NUMBER + " " + UNIT})
STEP_LINE = listed("ARRIVAL_MARK_STEP_LINE", {"arrival": NUMBER + " " + UNIT})
PLAIN_CLAUSE = ('{"declare_arrival": "<what shows you are there>"} = permanently end the episode, declaring you have reached the '
                'destination.')        # MIP's step_line's own clause (mip_nav.trip.PLAIN_DECLARATION_CLAUSE, held there to MIP's file)
SHAPE = LISTED.get("ARRIVAL_MARK_SHAPE")
MEASURED = LISTED.get("GO_TO_MEASURED")


def without_the_option(body):
    """A request's harness texts less exactly what the option may add, each as the words list holds it: the declaration's sentence in
    step's description (put back as the base's); each step refusal of a declaration put back as the base's words for a marked one; a
    step's result whose one entry is a declaration refused as too far (the listed key and sentence, beside the action) put back as the
    base's refusal of that step; the marked shape in the unknown action's line put back as the base's; a declaration that stood,
    given back as the model wrote it, put back as the base's plain one with the same evidence. The model's own messages are left
    out."""
    body = copy.deepcopy(body)
    for tool in body["tools"]:
        if tool["name"].endswith("step"):
            tool["description"] = re.sub(SENTENCE, lambda m: BASE_SENTENCE, tool["description"], count=1)
    body["system"] = system_less(body["system"])
    user = []
    for message in body["messages"]:
        if message["role"] != "user":
            continue
        for block in message["content"] if isinstance(message["content"], list) else []:
            if not (isinstance(block, dict) and block.get("type") == "tool_result" and isinstance(block.get("content"), list)):
                continue
            for part in block["content"]:
                if part.get("type") != "text":
                    continue
                text = re.sub(r"(actions\[[0-9]+\]: )" + REFUSAL + "(?=$|; )", lambda m: m.group(1) + BASE_SHAPE_REFUSAL, part["text"])
                if SHAPE is not None and text.startswith("actions[") and text.endswith(" or " + SHAPE):
                    text = text[:-len(SHAPE)] + '{"declare_arrival": "<what shows you are there>"}'
                if text.startswith('{"ran"'):
                    result = json.loads(text)
                    entries = result["results"]
                    if (len(entries) == 1 and set(entries[0]) == {"declare_arrival", MEASURED, "refused"}
                            and re.fullmatch(TOO_FAR, entries[0]["refused"])):
                        text = f"actions[0]: {BASE_SHAPE_REFUSAL}"
                    elif any(isinstance(e.get("declare_arrival"), dict) and "refused" not in e for e in entries):
                        for e in entries:        # a declaration that stood: the model's own action given back, as the base's
                            if isinstance(e.get("declare_arrival"), dict) and "refused" not in e:
                                e["declare_arrival"] = e["declare_arrival"]["evidence"]
                        text = json.dumps(result)
                part["text"] = text
        user.append(message)
    return {"system": body["system"], "tools": body["tools"], "user": user}


def system_less(system):
    """The system prompt's blocks with the briefing's marked clause (``ARRIVAL_MARK_STEP_LINE``, filled) put back as MIP's own."""
    system = copy.deepcopy(system)
    for block in system if isinstance(system, list) else []:
        if isinstance(block, dict) and isinstance(block.get("text"), str):
            block["text"] = re.sub(STEP_LINE, lambda m: PLAIN_CLAUSE, block["text"])
    return system


def texts(stripped):
    out = [json.dumps(stripped["system"]), json.dumps(stripped["tools"])]
    for message in stripped["user"]:
        for block in message["content"] if isinstance(message["content"], list) else [message["content"]]:
            if isinstance(block, dict) and block.get("type") == "tool_result":
                out += [part.get("text") for part in block.get("content") or [] if part.get("type") == "text"]
            elif isinstance(block, dict) and block.get("type") == "text":
                out.append(block["text"])
    return out


def named_plain(body):
    from test_wire_graph import named
    body = named(body)
    return {"system": body["system"], "tools": body["tools"], "user": [m for m in body["messages"] if m["role"] == "user"]}


def test_every_text_the_option_adds_is_in_the_words_list_and_nothing_else_differs(wire):
    """Request by request, the trip with the option less what the list holds equals the trip without it: every text the option sent is
    one of ``arrival_mark_model_words``, filled, and nothing else moved (the briefing, the other tools, the pictures' texts, every
    other result). Control: as sent, they differ, and a name the list does not hold strips nothing."""
    from test_wire_graph import named
    on, off = wire["alone"]["bodies"], wire["alone_off"]["bodies"]
    assert len(on) == len(off)
    for i, (a, b) in enumerate(zip(on, off)):
        assert texts(without_the_option(named(a))) == texts(named_plain(b)), i
    assert texts(without_the_option(named(on[-1]))) != texts(named_plain(on[-1]))          # control: something was stripped
    assert any(texts(named_plain(a)) != texts(named_plain(b)) for a, b in zip(on, off))
    assert listed("ARRIVAL_MARK_NOT_A_NAME") == NEVER


def test_every_listed_text_was_sent(wire):
    """The other way round: each text of the list reached a model on the alone trip (filled where it has slots), but GO_TO_METER,
    which only a radius or a distance of exactly 1 m sends (held in test_arrival_mark_words.py)."""
    sent = "\n".join([tool["description"] for body in wire["alone"]["bodies"] for tool in body["tools"]]
                     + [b["text"] for body in wire["alone"]["bodies"] for b in body["system"] if isinstance(b, dict) and "text" in b]
                     + [t for body in wire["alone"]["bodies"] for t in texts(named_plain(body))[2:] if t])
    for name, text, _ in T.arrival_mark_model_words():
        if name == "GO_TO_METER":
            continue
        pattern = listed(name, {"arrival": NUMBER + " " + UNIT, "measured": NUMBER + " " + UNIT, "views": VIEWS,
                                "width": "[0-9]+", "height": "[0-9]+"})
        assert re.search(pattern, sent), name



# ----- F1: no plain declaration anywhere under the option; F7: every option trip's texts are the list's or its twin's --------------
PLAIN_SHAPE = '{"declare_arrival": "<what shows you are there>"}'
OPTION_TRIPS = ("alone", "go_to", "tracked", "odometry", "graph", "unreachable")


def every_text(body):
    """Every harness text of a request as the model reads it: the system blocks, each tool's description, and every text of every
    user message (tool results and the CLI's own). The model's own replies are left out (the script's words)."""
    out = [b["text"] for b in body["system"] if isinstance(b, dict) and isinstance(b.get("text"), str)]
    out += [tool.get("description") or "" for tool in body["tools"]]
    for message in body["messages"]:
        if message["role"] != "user":
            continue
        blocks = message["content"] if isinstance(message["content"], list) else [{"type": "text", "text": message["content"]}]
        for block in blocks:
            if isinstance(block, dict) and block.get("type") == "tool_result":
                out += [part.get("text") for part in block.get("content") or [] if part.get("type") == "text"]
            elif isinstance(block, dict) and block.get("type") == "text":
                out.append(block["text"])
    return [t for t in out if t]


def test_no_request_of_an_option_trip_holds_the_plain_declaration_anywhere(wire):
    """F1 (the review's MF1): under the option the plain form is refused, so no text a model reads may teach it: not the system
    prompt (MIP's step_line, overridden), not a tool's description, not a result, not the CLI's own lines. Every request of every
    option trip is searched. A test that compares a trip with its off twin can find only text the option adds, never base text that
    becomes false under it: this one reads the option trips alone. Control: the off trips do hold the plain form (in the briefing and
    in step's description), so the search sees it where it is."""
    for name in OPTION_TRIPS:
        for i, body in enumerate(wire[name]["bodies"]):
            found = [t for t in every_text(body) if PLAIN_SHAPE in t]
            assert not found, (name, i, found[:1])
        system = "\n".join(b["text"] for b in wire[name]["bodies"][0]["system"] if isinstance(b, dict) and "text" in b)
        assert re.search(STEP_LINE, system) and "at most 20;" in system, name        # MIP's ${max_walk} still filled
    off = wire["alone_off"]["bodies"][0]
    assert sum(PLAIN_SHAPE in t for t in every_text(off)) >= 2                                         # control


def numbers_named(text):
    return re.sub(NUMBER, "N", text)


def vocabulary(bodies):
    """What a trip's results said, numbers named: each text part, each step entry (as sorted JSON), each refusal line's words, each
    step result's keys."""
    texts_, entries, refusals, keys = set(), set(), set(), set()
    for body in bodies:
        for text in user_texts(body):
            texts_.add(numbers_named(text))
            if text.startswith('{"ran"'):
                result = json.loads(text)
                keys.add(tuple(sorted(result)))
                entries.update(numbers_named(json.dumps(e, sort_keys=True)) for e in result["results"])
            elif text.startswith("actions["):
                refusals.update(numbers_named(line.split(": ", 1)[1]) for line in text.split("; actions["))
    return texts_, entries, refusals, keys


def user_texts(body):
    out = []
    for message in body["messages"]:
        if message["role"] != "user":
            continue
        blocks = message["content"] if isinstance(message["content"], list) else [{"type": "text", "text": message["content"]}]
        for block in blocks:
            if isinstance(block, dict) and block.get("type") == "tool_result":
                out += [part.get("text") for part in block.get("content") or [] if part.get("type") == "text"]
            elif isinstance(block, dict) and block.get("type") == "text":
                out.append(block["text"])
    return [t for t in out if t]


def unlisted(on, off, listed_name=listed):
    """F7: what an option trip sent that is neither one of ``arrival_mark_model_words`` (filled, by patterns built from the list) nor
    a text its off twin sent, numbers named. The system prompt and the tools must equal the twin's once the listed clause and
    sentence are put back as the base's; every result text, step entry, refusal line and result shape must be the twin's, or a
    declaration's entry of the listed keys and words, or a listed refusal. A step with several entries is read entry by entry.
    Returns the problems (none: whole)."""
    from test_wire_graph import named
    step_sentence = listed_name("ARRIVAL_MARK_SENTENCE", {"arrival": NUMBER + " " + UNIT})
    line = listed_name("ARRIVAL_MARK_STEP_LINE", {"arrival": NUMBER + " " + UNIT})
    too_far = listed_name("ARRIVAL_MARK_TOO_FAR", {"measured": NUMBER + " " + UNIT, "arrival": NUMBER + " " + UNIT})
    refusal = "(?:" + "|".join([listed_name("ARRIVAL_MARK_SHAPE_REFUSAL"), listed_name("ARRIVAL_MARK_NO_LOOK"),
                                listed_name("ARRIVAL_MARK_NO_DEPTH"), listed_name("GO_TO_VIEW", {"views": VIEWS}),
                                listed_name("GO_TO_POINT", {"width": "[0-9]+", "height": "[0-9]+"})]) + ")"
    measured = LISTED.get("GO_TO_MEASURED") if listed_name("GO_TO_MEASURED") != NEVER else None
    shape = LISTED.get("ARRIVAL_MARK_SHAPE") if listed_name("ARRIVAL_MARK_SHAPE") != NEVER else None
    twin_bodies = [named(b) for b in off]
    texts_, entries, refusals, keys = vocabulary(twin_bodies)
    base_system = json.dumps(twin_bodies[0]["system"], sort_keys=True)
    base_tools = copy.deepcopy(twin_bodies[0]["tools"])
    for tool in base_tools:                  # the base's sentence at the twin's own radius, named as the option's will be
        if tool["name"].endswith("step"):
            tool["description"] = re.sub(BASE_SENTENCE_RX, "<the declaration's sentence>", tool["description"], count=1)
    base_tools = json.dumps(base_tools, sort_keys=True)
    problems = []
    for i, body in enumerate(named(b) for b in on):
        system = copy.deepcopy(body["system"])
        for block in system:
            if isinstance(block, dict) and isinstance(block.get("text"), str):
                block["text"] = re.sub(line, lambda m: PLAIN_CLAUSE, block["text"])
        if json.dumps(system, sort_keys=True) != base_system:
            problems.append((i, "system"))
        tools = copy.deepcopy(body["tools"])
        for tool in tools:
            if tool["name"].endswith("step"):
                tool["description"] = re.sub(step_sentence, "<the declaration's sentence>", tool["description"], count=1)
        if json.dumps(tools, sort_keys=True) != base_tools:
            problems.append((i, "tools"))
        for text in user_texts(body):
            if text.startswith('{"ran"'):
                result = json.loads(text)
                if tuple(sorted(result)) not in keys:
                    problems.append((i, "result keys", sorted(result)))
                for entry in result["results"]:
                    if isinstance(entry.get("declare_arrival"), dict):
                        extra = set(entry) - {"declare_arrival"}
                        ok = extra <= {measured, "refused"} and (
                            "refused" not in entry or re.fullmatch(too_far, entry["refused"]) or re.fullmatch(refusal, entry["refused"]))
                        if not ok or (measured in extra) != ("refused" in entry and bool(re.fullmatch(too_far, entry["refused"]))):
                            problems.append((i, "declaration", entry))
                    elif numbers_named(json.dumps(entry, sort_keys=True)) not in entries:
                        problems.append((i, "entry", entry))
            elif text.startswith("actions["):
                for part in text.split("; actions["):
                    words = part.split(": ", 1)[1]
                    if shape is not None and words.endswith(" or " + shape):
                        words = words[:-len(shape)] + PLAIN_SHAPE
                    if not (re.fullmatch(refusal, words) or numbers_named(words) in refusals
                            or numbers_named(words) == numbers_named(BASE_UNKNOWN_LINE)):
                        problems.append((i, "refusal", words))
            elif numbers_named(text) not in texts_:
                problems.append((i, "text", text[:120]))
    return problems


BASE_UNKNOWN_LINE = T.step_action_problem("fly", 1, 20, LU)
BASE_SENTENCE_RX = re.escape(BASE_SENTENCE).replace(re.escape("within 3 meters"), "within " + NUMBER + " meters")


@pytest.mark.parametrize("name, twin_name", [("alone", "alone_off"), ("go_to", "go_to_twin"), ("tracked", "tracked_twin"),
                                             ("odometry", "odometry_twin"), ("graph", "graph_twin"),
                                             ("unreachable", "unreachable_twin")])
def test_every_option_trip_sends_only_the_list_s_words_and_its_twin_s(wire, name, twin_name):
    """F7 (the review's N6): each option trip, request by request, against its off twin (the same options less the mark; its moves
    the option trip's less its marked declarations): nothing is sent that is neither listed nor the twin's, read entry by entry (a
    step of [at, too far] or [localize, too far] too). This can find only what the option adds; what it makes false is the test
    above's. Controls: the list less one name (the too-far sentence, the briefing's clause) leaves that text unaccounted for."""
    on, off = wire[name]["bodies"], wire[twin_name]["bodies"]
    assert unlisted(on, off) == []
    if name in ("alone", "tracked", "odometry", "graph", "unreachable"):
        drop = lambda n, slots=None, skip="ARRIVAL_MARK_TOO_FAR": NEVER if n == skip else listed(n, slots)
        assert any(p[1] == "declaration" for p in unlisted(on, off, drop))
    drop_line = lambda n, slots=None: NEVER if n == "ARRIVAL_MARK_STEP_LINE" else listed(n, slots)
    assert any(p[1] == "system" for p in unlisted(on, off, drop_line))


# ----- round 3 (the recheck's RS1): every briefing variant a trip can pick, as MIP composes it -----------------------------------
SIMPLE = [["observe", {"target": "world"}], ["step", {"actions": [mark("ahead", CENTRE)]}],
          ["step", {"actions": [{"fly": 1}]}], ["step", {"actions": [mark("right", CENTRE)]}]]


def a_card():
    from mapnav_toolkit.robot_card import card_path, load_card
    return load_card(card_path("go2_harness"))


VARIANT_CASES = {      # each briefing built another way: setting K, the no-map briefing, a blank map, the card's fragments, the oracle
    # level, a cell that attaches an outside tool (its own words between step's parts), K with the owned map (its own variant file)
    "K": (SIMPLE, dict(parse=scaled_reading(), step_actions=LU, start_pose="START_POSE")),
    "withheld": (SIMPLE, dict(map_condition="withheld", map_text="none", step_actions=("declare_unreachable",))),
    "blank": (SIMPLE, dict(map_condition="blank", map_text="none", step_actions=LU)),
    "card": (SIMPLE, dict(parse=scaled_reading(), step_actions=LU, card="CARD")),
    "oracle": (SIMPLE, dict(parse=scaled_reading(), step_actions=LU, oracle="ORACLE")),
    "outside_tool": (SIMPLE, dict(parse=scaled_reading(), step_actions=LU, cell="map2world_free_tool")),
    "K_graph": (GRAPH_MOVES, dict(parse=yard_reading(), working_graph=True, step_actions=LU, arrival_m=3.5, start_pose="START_POSE")),
}


@pytest.fixture(scope="module")
def variant_trips(tmp_path_factory):
    from standin import START_POSE, StandInOracle
    needs_mip()
    assert T.ARRIVAL_MARK_WORDS_APPROVED is True           # the code's (fw-45): no patch below
    out = {}
    for name, (moves, options) in VARIANT_CASES.items():
        options = {**options, "arrival_mark": "depth"}
        options.update({k: v for k, v in (("start_pose", START_POSE), ("card", a_card()), ("oracle", StandInOracle))
                        if options.get(k) in ("START_POSE", "CARD", "ORACLE")})
        out[name] = a_trip(tmp_path_factory.mktemp(f"wire_arrival_mark_variant_{name}"), moves, **options)
    assert T.ARRIVAL_MARK_WORDS_APPROVED is True
    return out


def mip_line(radius):
    """MIP's step_line as its file holds it, its plain clause replaced, its ${max_walk} filled as the trip fills it (20)."""
    from mip_nav.trip import marked_step_line
    return marked_step_line(radius).replace("${prompts.fragments.max_walk}", "20")


@pytest.mark.parametrize("name", list(VARIANT_CASES))
def test_every_briefing_variant_sends_the_marked_line_and_no_plain_declaration(variant_trips, name):
    """RS1: for every way the briefing is built, as MIP composes it on the wire: no request holds the plain declaration's shape
    anywhere (system, tools, results), and the system prompt holds MIP's own step line with the one clause replaced, once."""
    trip = variant_trips[name]
    radius = 3.5 if name == "K_graph" else 3.0
    for i, body in enumerate(trip["bodies"]):
        found = [t for t in every_text(body) if PLAIN_SHAPE in t]
        assert not found, (name, i, found[:1])
    system = "\n".join(b["text"] for b in trip["bodies"][0]["system"] if isinstance(b, dict) and "text" in b)
    assert system.count(mip_line(radius)) == 1, name
    assert system.count("declare_arrival") == 1, name           # the one clause, nowhere else in the briefing


def test_the_variant_trips_are_briefed_each_its_own_way(variant_trips, wire):
    """Control for the test above: the briefings and tool descriptions of the six variants other than the blank map are six
    different texts, and none is the U trip's (each is really another way of building the briefing). The blank map's run is a
    shown run whose model sees a white map (O40): its briefing is the U trip's by design, byte for byte."""
    told = lambda trip: json.dumps([trip["bodies"][0]["system"], trip["bodies"][0]["tools"]])
    texts_ = {name: told(trip) for name, trip in variant_trips.items() if name != "blank"}
    assert len(set(texts_.values())) == len(texts_) and told(wire["alone"]) not in texts_.values()
    assert json.dumps(variant_trips["blank"]["bodies"][0]["system"]) == json.dumps(wire["alone"]["bodies"][0]["system"])
