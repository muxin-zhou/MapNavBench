"""The wire of free trips with go_to (round 3 T5, mip_nav's ``go_to=point``), with no patch: the gate as the code sets it, on since the
owner's yes for test rows (docs/DECISIONS.md fw-42; MIP's processes read no flag, the trip hands them the words): the requests the real pinned Claude
CLI sends MIP's scripted endpoint, caught by test_wire.py's relay. The world is the toolkit's box world with 960 x 540 frames, sent at
640 x 360, and two walls whose distances are known from how the scene is built: the near face of one 3.0 m to the robot's right, of
the other 4.3 m ahead (the centre of a picture as sent is its camera's principal point, so its ray is the camera's axis).

Trips: alone (two go_tos measured at their walls' distances, each refusal, an unknown action's line, and [go_to, declare_arrival]),
beside the same trip with each go_to that ran done by the turn and the walk it made and go_to not offered; with position tracked; with
the odometry line; with working_map graph. Every text the option adds is in ``go_to_model_words``, and nothing else differs."""
import copy
import json
import math
import re

import pytest

import mapnav_agent.tools as T
from mapnav_toolkit.testing.fake_world import Box, FakeParams

from mip_nav import cli
from mip_nav.trip import seat_clients
from mip_nav.trip_go_to import EVENT_KIND, REFUSAL_KINDS
from mip_nav.trip_odometry import EVENT_KIND as ODOMETRY_KIND
from mip_nav.trip_position import EVENT_KIND as TRACKED_KIND

from graph_fixture import yard_reading
from standin import needs_mip, run
from test_wire import BUDGET_USD
from test_wire_tracked import scaled_reading
from wire_capture import Relay

SIZE = (800, 400)                                    # the map picture (0.1 m a pixel with scaled_reading)
AHEAD_WALL = Box(4.3, 4.7, -10.0, 10.0, height_m=2.0)        # 4.3 m: the approach's last step is 1.3 m, no corridor length
RIGHT_WALL = Box(-2.0, 2.0, -3.4, -3.0, height_m=2.0)
LARGE = FakeParams(width_px=960, height_px=540)
CENTRE = [320, 180]
LU = ("localize", "declare_unreachable")
GO = ("go_to", *LU)


def go(view, point):
    return {"go_to": {"view": view, "point": point}}


# alone: right wall 3.0 m (turn right, walk 2), turn back left, then refusals of each kind, an unknown action, and the ahead wall 5.0 m
# with an arrival (walk 4)
ALONE_MOVES = [
    ["observe", {"target": "world"}],
    ["step", {"actions": [go("right", CENTRE)]}],                         # measured 3, turned 90, walked 2
    ["step", {"actions": [{"turn": -90}]}],
    ["observe", {"target": "world"}],
    ["step", {"actions": [go("front", CENTRE)]}],                         # view
    ["step", {"actions": [go("ahead", [320, 0])]}],                       # no depth: the sky above the wall
    ["step", {"actions": [go("ahead", [700, 10])]}],                      # point
    ["step", {"actions": [{"go_to": 3}]}],                                # shape
    ["step", {"actions": [{"turn": 10}, go("ahead", CENTRE)]}],           # no look, by the step's list
    ["step", {"actions": [{"fly": 1}]}],                                  # the unknown action's line names go_to's shape
    ["step", {"actions": [go("ahead", CENTRE), {"declare_arrival": "the wall is a meter ahead"}]}]]   # measured 4.3, walked 3.3
# the same trip with go_to not offered: each go_to that ran done by the motions it made, the others as they were
OFF_MOVES = [move if move[0] != "step" else ["step", {"actions": [a for action in move[1]["actions"] for a in (
    [{"turn": 90}, {"walk": 2}] if action == go("right", CENTRE) and move is ALONE_MOVES[1] else
    [{"walk": 3.3}] if action == go("ahead", CENTRE) and move is ALONE_MOVES[-1] else [action])]}] for move in ALONE_MOVES]
TRACKED_MOVES = [
    ["observe", {"target": "world"}],
    ["step", {"actions": [{"at": {"point": [400, 200], "facing": 0}}, go("right", CENTRE)]}],
    ["step", {"actions": [{"at": "tracked"}, {"declare_arrival": "here"}]}]]
ODOMETRY_MOVES = [["observe", {"target": "world"}], ["step", {"actions": [go("right", CENTRE)]}],
                  ["step", {"actions": [{"declare_arrival": "here"}]}]]
GRAPH_MOVES = [["observe", {"target": "world"}], ["step", {"actions": [{"localize": [200, 200]}, go("right", CENTRE)]}],
               ["step", {"actions": [{"declare_arrival": "here"}]}]]
AROUND_MOVES = [["observe", {"target": "world"}], ["step", {"actions": [go("ahead", CENTRE)]}],
                ["step", {"actions": [{"declare_arrival": "here"}]}]]
# a low post on the line 2.2 m ahead (under the cameras' axes, in the body's band) before a wall 8 m off: the approach goes around it
AROUND_BOXES = (Box(2.2, 2.4, -0.3, 0.3, height_m=0.25), Box(8.0, 8.4, -10.0, 10.0, height_m=3.0))
CASES = {
    "alone": (ALONE_MOVES, dict(parse=scaled_reading(), step_actions=GO, go_to="point")),
    "alone_off": (OFF_MOVES, dict(parse=scaled_reading(), step_actions=LU)),
    "tracked": (TRACKED_MOVES, dict(parse=scaled_reading(), position="tracked", step_actions=("go_to", "at", "declare_unreachable"),
                                    go_to="point")),
    "odometry": (ODOMETRY_MOVES, dict(parse=scaled_reading(), odometry="line", step_actions=GO, go_to="point")),
    "graph": (GRAPH_MOVES, dict(parse=yard_reading(), working_graph=True, step_actions=GO, go_to="point")),
    "around": (AROUND_MOVES, dict(parse=scaled_reading(), step_actions=GO, go_to="point", boxes=AROUND_BOXES)),
}


def a_trip(folder, moves, **options):
    from mapnav_toolkit.runtime import BudgetLimits, Ledger
    relay = Relay(folder / "wire")
    try:
        result, events, adapter = run(folder, executable=str(relay.cli(seat_clients()["mip:cc"])), moves=moves,
                                      ledger=Ledger(BudgetLimits(max_cost_usd=BUDGET_USD)), map_size=SIZE,
                                      **{"boxes": (AHEAD_WALL, RIGHT_WALL), **options}, params=LARGE)
    finally:
        relay.close()
    return {"trip": folder / "trip", "bodies": [r.json() for r in relay.messages()], "result": result, "events": events,
            "adapter": adapter}


@pytest.fixture(scope="module")
def wire(tmp_path_factory):
    needs_mip()
    assert T.GO_TO_WORDS_APPROVED is True and T.ODOMETRY_WORDS_APPROVED is True     # the code's (fw-42, fw-40): no patch below
    out = {}
    for name, (moves, options) in CASES.items():
        out[name] = a_trip(tmp_path_factory.mktemp(f"wire_go_to_{name}"), moves, **options)
    assert T.GO_TO_WORDS_APPROVED is True
    return out


def uses(body):
    return {b["id"]: b["name"] for m in body["messages"] if m["role"] == "assistant" for b in m["content"] if b.get("type") == "tool_use"}


def step_results(body):
    """Each step's result as sent, in order: the texts of its tool_result."""
    named = uses(body)
    return [[c["text"] for c in b["content"] if c["type"] == "text"] for m in body["messages"] if m["role"] == "user"
            for b in m["content"] if isinstance(b, dict) and b.get("type") == "tool_result" and named[b["tool_use_id"]].endswith("step")]


def last(trip):
    """The step results the trip's last request carries (a step that ended the trip is answered to no one: see ``sent_last``)."""
    return step_results(trip["bodies"][-1])


def sent_last(trip):
    """The last step's result, as its tool_result row holds the text step.py returned (the trip ended with it, so no request carries
    it)."""
    return [e for e in trip["events"] if e["kind"] == "tool_result" and e["data"]["tool"] == "step"][-1]


def test_each_go_to_is_measured_at_its_wall_s_distance_and_walks_to_it(wire):
    """As sent: the go_to to the right picture's centre measured 3 (the right wall's 3.0 m), turned 90, walked 2 and left 1 (stopping
    the controller's 1 m short); the one to the ahead picture's centre, after the turn back, measured 4.3 (the ahead wall's 4.3 m: its
    last step, 1.3 m, is no corridor length), walked 3.3 and left 1, and the arrival in the same step ran. The robot ends 1 m short of
    the ahead wall, 2 m right of where it started. Each entry is
    the go_to tool's own numbers (its tool_result row), rounded as walk's are."""
    trip = wire["alone"]
    results = last(trip)
    first, final = json.loads(results[0][0]), sent_last(trip)["x"]["value"]
    assert first["results"] == [{"go_to": go("right", CENTRE)["go_to"], "measured_m": 3, "turned_deg": 90, "walked_m": 2,
                                 "left_m": 1, "blocked": False}]
    assert final["ran"] == 2 and final["episode_over"] is True and final["walked_total_m"] == 5.3
    assert final["results"] == [{"go_to": go("ahead", CENTRE)["go_to"], "measured_m": 4.3, "turned_deg": 0, "walked_m": 3.3,
                                 "left_m": 1, "blocked": False}, {"declare_arrival": "the wall is a meter ahead"}]
    tools = [e["x"]["value"] for e in trip["events"] if e["kind"] == "tool_result" and e["data"]["tool"] == "go_to"]
    assert [v["measured_m"] for v in tools] == [pytest.approx(3.0, abs=0.01), pytest.approx(4.3, abs=0.01)]     # within 1 cm
    assert [v["walked_m"] for v in tools] == [pytest.approx(2.0, abs=0.01), pytest.approx(3.3, abs=0.01)]
    assert [v["left_m"] for v in tools] == [pytest.approx(1.0, abs=0.01), pytest.approx(1.0, abs=0.01)]
    sim = trip["adapter"].sim
    assert (sim.x, sim.y) == (pytest.approx(3.3, abs=0.01), pytest.approx(-2.0, abs=0.01))
    assert trip["result"]["termination"] == "declared_arrival" and trip["result"]["walked_m"] == pytest.approx(5.3, abs=0.01)


def test_each_refusal_as_sent_and_the_record(wire):
    """The refusals as sent, each in its words (the view names the look's views, the point the picture's size as sent), with nothing run;
    the unknown action's line names go_to's shape. result.json's go_to: the words' sha256, the stop and the cap, two ran, one refusal of
    each kind; trip_start names the option and offers go_to; one mip_nav.go_to row per go_to that ran, right after its step's
    tool_result row; no localization row comes from a go_to."""
    trip = wire["alone"]
    results = last(trip)
    assert results[2:7] == [[f"actions[0]: {T.go_to_view_refusal(['ahead', 'right', 'behind', 'left'])}"],
                            [f"actions[0]: {T.GO_TO_NO_DEPTH}"], [f"actions[0]: {T.go_to_point_refusal(640, 360)}"],
                            [f"actions[0]: {T.GO_TO_SHAPE_REFUSAL}"], [f"actions[1]: {T.GO_TO_NO_LOOK}"]]
    assert results[7] == ['actions[0]: must be {"walk": m}, {"turn": d}, ' + T.GO_TO_SHAPE + ', {"localize": [x, y]}, '
                          '{"declare_unreachable": "<why>"} or {"declare_arrival": "<what shows you are there>"}']
    record = trip["result"]["go_to"]
    assert record == {"words_sha256": T.go_to_model_words_sha256(), "stop_m": 1.0, "cap_m": 20.0, "ran": 2,
                      "refusals": dict.fromkeys(REFUSAL_KINDS, 1)}
    start, = [e for e in trip["events"] if e["kind"] == "trip_start"]
    assert start["x"]["go_to"] == "point" and start["data"]["step_actions"] == list(GO)
    events = trip["events"]
    rows = [i for i, e in enumerate(events) if e["kind"] == EVENT_KIND]
    assert len(rows) == 2
    for i in rows:
        before = events[i - 1]
        assert before["kind"] == "tool_result" and before["data"]["tool"] == "step" and before["x"]["by"] == "model"
        assert events[i]["cause"] == before["cause"]
    assert [events[i]["data"]["view"] for i in rows] == ["right", "ahead"]
    assert all(events[i]["data"]["pixel"] == [479.5, 269.5] and events[i]["data"]["sent"] == [640, 360] for i in rows)
    assert not [e for e in events if e["kind"] == "localization"]
    assert "go_to" not in wire["alone_off"]["result"] and "go_to" not in [e for e in wire["alone_off"]["events"]
                                                                          if e["kind"] == "trip_start"][0]["x"]


def test_the_runner_s_check_of_the_record_s_channels_passes_with_the_declaration_and_fails_without(wire):
    """The calls after a go_to carry depth_point. The runner's own channel check (``conformance.channel_problems``) passes the trip's
    events with the roles as the run's options declare them (``Design.roles_in``, which the runner's conformance now uses) and refuses
    them with the base roles (``Design.roles``), naming depth_point; the run without the option passes the base ones."""
    from mapnav_runner import conformance, designs
    events = wire["alone"]["trip"] / "events.jsonl"
    design = designs.get("mip_nav")
    assert conformance.channel_problems(events, design.roles_in({"go_to": "point"})) == []
    problems = conformance.channel_problems(events, design.roles)
    assert problems == [f"navigator was sent 'depth_point', which its declaration {list(cli.NAVIGATOR.sees)} does not name"]
    assert conformance.channel_problems(wire["alone_off"]["trip"] / "events.jsonl", [cli.NAVIGATOR]) == []         # control


def test_the_runner_s_check_of_a_run_passes_the_go_to_trip_by_the_options_the_runner_s_plan_resolves(wire):
    """With no patch, the runner's own check of a run's channels (``conformance.run_channel_problems``, the one ``./mapnav
    conformance``'s runner trip makes) passes the go_to trip's own records with a report whose options are those the runner's plan
    resolves for go_to=point (make_spec: the harness's real check, in a process of its own); with the options of a run that asks for
    nothing it refuses them, naming depth_point. Control: the off trip passes with the plain run's options."""
    from mapnav_runner import conformance, designs, episode, machine
    from graph_fixture import pin_design_contract
    pin = pin_design_contract()
    spec = lambda options: episode.make_spec("mip_nav", pin.EPISODE, machine.Machine(), models=pin.named("mip_nav"), options=options)
    point, plain = spec({"go_to": "point"}).options, spec({}).options
    assert point["go_to"] == "point" and plain["go_to"] == "off"
    design, events = designs.get("mip_nav"), wire["alone"]["trip"] / "events.jsonl"
    assert conformance.run_channel_problems(design, {"config": {"options": point}}, events) == []
    assert conformance.run_channel_problems(design, {"config": {"options": plain}}, events) == [
        f"navigator was sent 'depth_point', which its declaration {list(cli.NAVIGATOR.sees)} does not name"]
    off = wire["alone_off"]["trip"] / "events.jsonl"
    assert conformance.run_channel_problems(design, {"config": {"options": plain}}, off) == []                    # control


def test_with_the_tracked_position_the_tracked_line_follows_and_the_tracker_moved_by_the_odometry(wire):
    """A fix at (400, 200) facing 0 (0.1 m a pixel), then a go_to to the right wall in the same step: the robot turned right and walked
    2 m, so the tracked line says (420, 200) facing 90, about 2 m walked; the next step's tracked at keeps it."""
    results = last(wire["tracked"])
    assert results[0][0].startswith('{"ran": 2')
    assert results[0][1].startswith("Tracked by the robot's odometry from the position you gave: at [420, 200] on your map picture, "
                                    "facing 90 degrees; about 2 m walked since you gave it.")
    rows = [e for e in wire["tracked"]["events"] if e["kind"] == TRACKED_KIND and e["data"]["tool"] == "step"]
    assert rows[0]["data"]["tracked"]["point"] == [pytest.approx(420.0, abs=0.1), pytest.approx(200.0, abs=0.1)]     # 1 cm


def test_with_the_odometry_line_it_follows_the_go_to(wire):
    results = last(wire["odometry"])
    assert results[0][1] == ("By the robot's own odometry, it is now 0.0 m ahead and 2.0 m to the right, measured from where the trip "
                             "started (ahead is the way it first faced), facing 90 degrees clockwise from the way it first faced.")
    assert len([e for e in wire["odometry"]["events"] if e["kind"] == ODOMETRY_KIND]) == 1


def test_with_the_owned_map_the_go_to_is_its_turn_and_its_walk(wire):
    """working_map graph: the go_to's motion goes into the owned map as the turn and the walk it made (a moved of 90 degrees and 2 m),
    so the line after the step counts its metres."""
    results = last(wire["graph"])
    assert json.loads(results[0][0])["results"][1]["walked_m"] == 2
    log = [json.loads(line) for line in (wire["graph"]["trip"] / "working_graph" / "log.jsonl").read_text().split("\n")[:-1]]
    moved = [entry for entry in log if "moved" in json.dumps(entry)]
    assert moved and '"walked_m": 2' in json.dumps(moved[-1]) and '"turn_deg": 90' in json.dumps(moved[-1])
    assert "2 m" in results[0][1]


# ----- the words list is whole ---------------------------------------------------------------------------------------------------
NUMBER = r"[0-9]+(?:\.[0-9]+)?"
NEVER = "(?!)"
LISTED = {name: text for name, text, _ in T.go_to_model_words()}


def listed(name, slots=None):
    """The listed text ``name`` as a pattern, its slots by ``slots``; NEVER when the list does not hold it."""
    if name not in LISTED:
        return NEVER
    text = re.escape(LISTED[name])
    for slot, rx in (slots or {}).items():
        text = text.replace(re.escape("{" + slot + "}"), rx)
    return text


UNIT = "(?:" + listed("GO_TO_METER") + "|" + listed("GO_TO_METERS") + ")"
SENTENCE = listed("GO_TO_SENTENCE", {"max": NUMBER + " " + UNIT, "stop": NUMBER + " " + UNIT})
VIEWS = r"[a-z°, 0-9]+?(?:" + listed("GO_TO_VIEW_JOIN") + r"[a-z°, 0-9]+?)*"
REFUSAL = "(?:" + "|".join([listed("GO_TO_SHAPE_REFUSAL"), listed("GO_TO_NO_LOOK"), listed("GO_TO_NO_DEPTH"),
                            listed("GO_TO_VIEW", {"views": VIEWS}), listed("GO_TO_POINT", {"width": "[0-9]+", "height": "[0-9]+"})]) + ")"
SHAPE = LISTED.get("GO_TO_SHAPE")                    # a text, not a pattern: replaced as it is
MEASURED = LISTED.get("GO_TO_MEASURED")
LEFT = LISTED.get("GO_TO_LEFT")


def as_moves(entries):
    """A go_to entry as the turn and the walk it made (the off trip's actions); its keys beyond the model's own action must be the
    listed one and walk's and turn's: an unlisted key is left, and the comparison fails."""
    out = []
    for entry in entries:
        if "go_to" in entry and "refused" not in entry and set(entry) == {"go_to", MEASURED, "turned_deg", "walked_m", LEFT, "blocked"}:
            out += ([{"turn": entry["turned_deg"], "turned_deg": entry["turned_deg"]}] if entry["turned_deg"] else [])
            out.append({"walk": entry["walked_m"], "walked_m": entry["walked_m"], "blocked": entry["blocked"]})
        else:
            out.append(entry)
    return out


def without_the_option(body):
    """A request's harness texts less exactly what the option may add, each as the words list holds it (``LISTED``): step's sentence
    (and the "; " after it, step's own joint) in step's description; each step refusal of a go_to put back as the line the off trip
    sends for an action it does not offer; go_to's shape in the unknown action's line; and each go_to entry of a step's result as the
    turn and the walk it made. A walk's sideways end (``aside_m``, clean round W4: another option's words, held in test_wire_aside) is
    taken out of every entry: the off trip's plain walk steps around the right wall where the go_to aims past it. The model's own
    messages (the script's) are left out: they are not the harness's words."""
    body = copy.deepcopy(body)
    for tool in body["tools"]:
        if tool["name"].endswith("step"):
            tool["description"] = re.sub(SENTENCE + "; ", "", tool["description"], count=1)
    unknown = T.step_action_problem("go_to", None, 20, LU)            # the off trip's words for an action it is not offered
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
                text = re.sub(r"(actions\[[0-9]+\]: )" + REFUSAL + "(?=$|; )", lambda m: m.group(1) + unknown, part["text"])
                text = text.replace(SHAPE + ", ", "", 1) if SHAPE is not None and text.startswith("actions[") else text
                if text.startswith('{"ran"'):
                    result = json.loads(text)
                    result["results"] = [{k: v for k, v in entry.items() if k != T.ASIDE_KEY} if isinstance(entry, dict) else entry
                                         for entry in result["results"]]
                    result["results"] = as_moves(result["results"])
                    result["ran"] = result["asked"] = len(result["results"])
                    text = json.dumps(result)
                part["text"] = text
        user.append(message)
    return {"system": body["system"], "tools": body["tools"], "user": user}


def texts(stripped):
    """The texts of a request's harness parts (its pictures' bytes left out: the off trip's turn and walk are the go_to's motions, to
    the odometry's last digits)."""
    out = [json.dumps(stripped["system"]), json.dumps(stripped["tools"])]
    for message in stripped["user"]:
        for block in message["content"] if isinstance(message["content"], list) else [message["content"]]:
            if isinstance(block, dict) and block.get("type") == "tool_result":
                out += [part.get("text") for part in block.get("content") or [] if part.get("type") == "text"]
            elif isinstance(block, dict) and block.get("type") == "text":
                out.append(block["text"])
    return out


def test_every_text_the_option_adds_is_in_the_words_list_and_nothing_else_differs(wire):
    """Request by request, the trip with go_to less what the list holds equals the trip without it whose go_tos are the turns and walks
    they made: every text the option sent is one of ``go_to_model_words``, filled, and nothing else moved. Control: as sent, they
    differ (step's description, the refusals, the entries), and a pattern the list does not hold strips nothing."""
    from test_wire_graph import named
    on, off = wire["alone"]["bodies"], wire["alone_off"]["bodies"]
    assert len(on) == len(off)
    for i, (a, b) in enumerate(zip(on, off)):
        assert texts(without_the_option(named(a))) == texts(without_the_option(named(b))), i
    assert texts(without_the_option(named(on[0]))) != texts(named_plain(on[0]))          # control: something was stripped
    assert any(texts(named_plain(a)) != texts(named_plain(b)) for a, b in zip(on, off))
    assert listed("GO_TO_NOT_A_NAME") == NEVER and not re.search(NEVER, "anything")


def named_plain(body):
    """The same parts as ``without_the_option`` gives, nothing stripped."""
    from test_wire_graph import named
    body = named(body)
    return {"system": body["system"], "tools": body["tools"], "user": [m for m in body["messages"] if m["role"] == "user"]}


def test_after_a_go_around_left_m_as_sent_is_the_controller_s(wire):
    """N-b on the wire: the approach goes around the post. left_m as sent is the go_to tool's own number to one decimal, not measured
    less walked. Since T7 the approach aims at the point again after the go-around and ends about the stop distance (1 m) short of
    it (T5's base: off the line, 2.6 m from it). The trip's go_to row holds go_arounds, an integer, the tool's (the alone trip's rows:
    0), and the runner's channel check passes the trip with the roles its options declare."""
    from mapnav_runner import conformance, designs
    trip = wire["around"]
    entry = json.loads(last(trip)[0][0])["results"][0]
    tool = [e["x"]["value"] for e in trip["events"] if e["kind"] == "tool_result" and e["data"]["tool"] == "go_to"][-1]
    assert entry["left_m"] == round(tool["left_m"], 1) and tool["left_m"] == pytest.approx(1.0, abs=0.2)
    assert entry["left_m"] != round(tool["measured_m"] - tool["walked_m"], 1) and entry["blocked"] is False
    assert list(entry) == ["go_to", "measured_m", "turned_deg", "walked_m", "left_m", "blocked"]
    sim = trip["adapter"].sim
    wall_point = (8.0, -8.0 * math.tan(math.radians(tool["bearing_deg"])))
    assert math.hypot(wall_point[0] - sim.x, wall_point[1] - sim.y) == pytest.approx(1.0, abs=0.2)     # the box world agrees
    row, = [e["data"] for e in trip["events"] if e["kind"] == EVENT_KIND]
    assert type(row["go_arounds"]) is int and row["go_arounds"] == tool["go_arounds"] >= 1
    assert [e["data"]["go_arounds"] for e in wire["alone"]["events"] if e["kind"] == EVENT_KIND] == [0, 0]
    roles = designs.get("mip_nav").roles_in({"go_to": "point"})
    assert conformance.channel_problems(trip["trip"] / "events.jsonl", roles) == []
