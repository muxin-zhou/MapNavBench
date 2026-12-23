"""The wire of free trips with the odometry line (round 3 T3, mip_nav's ``odometry=line``), with no patch: its gate as the code sets it
(``ODOMETRY_WORDS_APPROVED``, on since the owner's yes for test rows, docs/DECISIONS.md fw-40; MIP's processes read no flag, the trip
hands them the words): the requests the real pinned
Claude CLI sends MIP's scripted endpoint, caught by test_wire.py's relay. Six trips with the option, each beside the same trip
without it: alone on the main row; with position tracked (scale 0.1 m a pixel); with working_map graph; with position tracked on a
reading with no usable scale bar; with no map; and with working_map on. Each line as sent is the toolkit's numbers; with the tracked position both lines
in order and a fix says the start; and every text the option adds is in ``odometry_model_words`` and nothing else differs."""
import copy
import hashlib
import json
import re

import pytest

import mapnav_agent.tools as T
from mapnav_toolkit.tracked_position import FromStart, Pose, Start, from_start

from mip_nav.trip import seat_clients
from mip_nav.trip_odometry import EVENT_KIND
from mip_nav.trip_position import EVENT_KIND as TRACKED_KIND

from graph_fixture import yard_reading
from standin import needs_mip, run
from test_wire import BUDGET_USD, list_reading
from test_wire_working_map import WORKING_ACTIONS, WORKING_MOVES
from test_wire_graph import PARSE_MOVES, named
from test_wire_tracked import TRACKED_MOVES, scaled_reading
from wire_capture import Relay

SIZE = (800, 400)
ALONE_MOVES = [
    ["observe", {"target": "map"}],
    ["step", {"actions": [{"localize": [200, 200]}, {"walk": 1}]}],                 # 1 m ahead
    ["step", {"actions": [{"turn": 90}, {"walk": 1}]}],                             # right 90, 1 m: 1 m ahead, 1 m right, facing 90
    ["step", {"actions": [{"fly": 1}]}],                                            # refused: no line
    ["step", {"actions": [{"turn": -90}]}],
    ["step", {"actions": [{"walk": 1}, {"declare_arrival": "here"}]}]]              # the end: no line
NO_SCALE_MOVES = [
    ["step", {"actions": [{"at": "lost"}, {"walk": 1}]}],
    ["step", {"actions": [{"at": {"point": [200, 200], "facing": 90}}, {"turn": 90}]}],     # a fix with no scale: the facing only
    ["step", {"actions": [{"at": "tracked"}, {"declare_arrival": "here"}]}]]
NO_MAP_MOVES = [["observe", {"target": "world"}], ["step", {"actions": [{"walk": 1}]}], ["step", {"actions": [{"turn": -45}]}],
                ["step", {"actions": [{"declare_arrival": "here"}]}]]
LU = ("localize", "declare_unreachable")
CASES = {
    "alone": (ALONE_MOVES, dict(parse=scaled_reading(), step_actions=LU)),
    "tracked": (TRACKED_MOVES, dict(parse=scaled_reading(), position="tracked", step_actions=("at", "declare_unreachable"))),
    "graph": (PARSE_MOVES, dict(parse=yard_reading(), working_graph=True, step_actions=LU)),
    "no_scale": (NO_SCALE_MOVES, dict(parse=yard_reading(), position="tracked", step_actions=("at", "declare_unreachable"))),
    "no_map": (NO_MAP_MOVES, dict(map_condition="withheld", map_text="none", step_actions=("declare_unreachable",))),
    # the working map's own trip (test_wire_working_map: its points are of the stand-in's 400 x 300 picture): the line after "Your map
    # now", which ends with a newline of its own, so a blank line comes before the line
    "working": (WORKING_MOVES, dict(parse=list_reading(), map_text="list", working_map=True, step_actions=WORKING_ACTIONS,
                                    map_size=(400, 300))),
}


def a_trip(folder, moves, **options):
    from mapnav_toolkit.runtime import BudgetLimits, Ledger
    relay = Relay(folder / "wire")
    try:
        result, events, _ = run(folder, executable=str(relay.cli(seat_clients()["mip:cc"])), moves=moves,
                                ledger=Ledger(BudgetLimits(max_cost_usd=BUDGET_USD)), **{"map_size": SIZE, **options})
    finally:
        relay.close()
    return {"trip": folder / "trip", "bodies": [r.json() for r in relay.messages()], "result": result, "events": events}


@pytest.fixture(scope="module")
def wire(tmp_path_factory):
    needs_mip()
    assert T.ODOMETRY_WORDS_APPROVED is True                        # the code's: on since fw-40; no patch below
    out = {}
    for name, (moves, options) in CASES.items():
        out[name] = a_trip(tmp_path_factory.mktemp(f"wire_odometry_{name}"), moves, odometry="line", **options)
    for name, (moves, options) in CASES.items():
        out[name + "_off"] = a_trip(tmp_path_factory.mktemp(f"wire_odometry_{name}_off"), moves, **options)
    assert T.ODOMETRY_WORDS_APPROVED is True                        # as the code sets it: the trips ran with no patch
    return out


def step_results(body):
    """Each step's result as sent, in order: the texts of its tool_result."""
    uses = {b["id"]: b["name"] for m in body["messages"] if m["role"] == "assistant" for b in m["content"] if b.get("type") == "tool_use"}
    return [[c["text"] for c in b["content"] if c["type"] == "text"] for m in body["messages"] if m["role"] == "user"
            for b in m["content"] if isinstance(b, dict) and b.get("type") == "tool_result" and uses[b["tool_use_id"]].endswith("step")]


def pattern(template, slots):
    text = re.escape(template)
    for slot, rx in slots.items():
        text = text.replace(re.escape("{" + slot + "}"), rx)
    return text


NUMBER = r"-?[0-9]+(?:\.[0-9]+)?"
NEVER = "(?!)"                    # a pattern that matches nothing: what a text not in the list strips
# Every pattern below is built from the words list itself (``odometry_model_words``), never from the module's constants: a text the
# option sends that the list does not hold is then never stripped, and the comparison with the off trip fails.
LISTED = {name: text for name, text, _ in T.odometry_model_words()}


def listed(name, slots=None):
    """The listed text ``name`` as a pattern, its slots by ``slots``; NEVER when the list does not hold it."""
    return NEVER if name not in LISTED else pattern(LISTED[name], slots or {})


def either(*names):
    return "(?:" + "|".join(listed(name) for name in names) + ")"


LINE = listed("ODOMETRY_LINE", {"ahead_m": r"[0-9]+\.[0-9]", "right_m": r"[0-9]+\.[0-9]", "facing": r"[0-9]+",
                                "ahead_or_behind": either("ODOMETRY_AHEAD", "ODOMETRY_BEHIND"),
                                "right_or_left": either("ODOMETRY_RIGHT", "ODOMETRY_LEFT")})
START = "(?:" + "|".join([listed("ODOMETRY_START", {"x": NUMBER, "y": NUMBER, "facing": "[0-9]+"})
                          + "(?:" + listed("ODOMETRY_START_OUTSIDE") + ")?",
                          listed("ODOMETRY_START_NO_SCALE", {"facing": "[0-9]+"})]) + ")"
BREAK = listed("ODOMETRY_BREAK")
CLAUSE = LISTED.get("ODOMETRY_STEP_CLAUSE")


def without_the_option(body):
    """A request less exactly what the option may add, each text as the words list holds it (``LISTED``): step's clause (once, in
    step's description alone), and in each step result the start sentence and the line (with its break, or the whole text part when
    it is the part's only text). A text the list does not hold is left in place."""
    body = copy.deepcopy(body)
    for tool in body["tools"]:
        if CLAUSE is not None:
            tool["description"] = tool["description"].replace(CLAUSE, "", 1 if tool["name"].endswith("step") else 0)
    for message in body["messages"]:
        for block in message["content"] if isinstance(message["content"], list) else []:
            if not (isinstance(block, dict) and block.get("type") == "tool_result" and isinstance(block.get("content"), list)):
                continue
            kept = []
            for part in block["content"]:
                if part.get("type") == "text":
                    if re.fullmatch(LINE, part["text"]):
                        continue
                    part["text"] = re.sub(START + "(?=" + BREAK + LINE + "$)", "", part["text"])
                    part["text"] = re.sub(BREAK + LINE + "$", "", part["text"])
                kept.append(part)
            block["content"] = kept
    return body


@pytest.mark.parametrize("name", list(CASES))
def test_every_text_the_option_adds_is_in_the_words_list_and_nothing_else_differs(wire, name):
    """Against the same trip without the option: every request, with the clause, the start sentences and the lines taken out (by
    the list's own templates, ``odometry_model_words``, never the module's constants), equals the off trip's, byte for byte (random
    parts named); the trip's briefing is the same. So a text the option sends and the list does not hold fails here. Control: as
    sent, the requests differ, and each trip sent at least one line; a text not in the list is not stripped (``listed``)."""
    on, off = wire[name]["bodies"], wire[name + "_off"]["bodies"]
    assert len(on) == len(off) and on[-1] != off[-1]                                                    # control
    assert [named(without_the_option(b)) for b in on] == [named(b) for b in off], name
    assert any(re.search(LINE, t) for r in step_results(on[-1]) for t in r)
    assert listed("NOT_A_LISTED_NAME") == NEVER and not re.search(NEVER, T.ODOMETRY_START_NO_SCALE)                 # control


@pytest.mark.parametrize("name", list(CASES))
def test_each_line_as_sent_is_the_toolkit_s_numbers_and_its_row(wire, name):
    """Each step that ran without ending the trip ends with its line: from_start of result.json's origin and the row's odometry,
    rendered by odometry_line, its sha256 on its row; a refused step and the step that ends the trip get none."""
    got = wire[name]
    record = got["result"]["odometry"]
    origin = Pose.of(record["origin"])
    rows = [e["data"] for e in got["events"] if e["kind"] == EVENT_KIND]
    lines = [r[-1].split(T.ODOMETRY_BREAK)[-1] for r in step_results(got["bodies"][-1]) if re.search(LINE + "$", r[-1])]
    assert len(lines) == len(rows) == record["lines"] >= 1
    for line, row in zip(lines, rows):
        pose = from_start(origin, Pose.of(row["odom"]))
        assert line == T.odometry_line(pose) == T.odometry_line(FromStart(row["ahead_m"], row["right_m"], row["facing"]))
        assert hashlib.sha256(line.encode()).hexdigest() == row["text_sha256"]
    final = step_results(got["bodies"][-1])[-1]
    assert len(final) == 1 and json.loads(final[0])["episode_over"] is True                              # the end: no line
    assert record["words_sha256"] == T.odometry_model_words_sha256()
    (start,) = [e for e in got["events"] if e["kind"] == "trip_start"]
    assert start["x"]["odometry"] == "line"
    (off_start,) = [e for e in wire[name + "_off"]["events"] if e["kind"] == "trip_start"]
    assert "odometry" not in off_start["x"] and "odometry" not in wire[name + "_off"]["result"]                # control
    localized = lambda trip: [(e["data"]["source"], e["data"]["counted"]) for e in trip["events"] if e["kind"] == "localization"]
    assert localized(got) == localized(wire[name + "_off"])                     # the line and the start write no localization row


def test_alone_the_hand_worked_lines(wire):
    results = step_results(wire["alone"]["bodies"][-1])
    assert results[0][-1].startswith("By the robot's own odometry, it is now 1.0 m ahead and 0.0 m to the right")
    assert "it is now 1.0 m ahead and 1.0 m to the right" in results[1][-1] and "facing 90 degrees" in results[1][-1]
    assert len(results[2]) == 1 and results[2][0].startswith("actions[0]: ")                             # refused: no line
    assert "facing 0 degrees" in results[3][-1]


def test_with_the_tracked_position_both_lines_in_order_and_a_fix_says_the_start(wire):
    """The tracked line first, then the line; after a fix (turns 1 and 5) the start by it between them, carried from the fix's record;
    after a kept tracked and a lost, no start. The fix's record holds the start. The tracked line is the off trip's, word for word."""
    got, off = wire["tracked"], wire["tracked_off"]
    on_results, off_results = step_results(got["bodies"][-1]), step_results(off["bodies"][-1])
    fixes = got["result"]["tracked_position"]["fixes"]
    starts = iter(fixes)
    for move, on, plain in zip([m for m in TRACKED_MOVES if m[0] == "step"], on_results, off_results):
        if len(plain) == 1:                                                            # refused or the end: nothing added
            assert on == plain
            continue
        tracked, line = on[1].split(T.ODOMETRY_BREAK)
        assert re.fullmatch(LINE, line) and tracked.startswith(plain[1])
        at = move[1]["actions"][0]["at"]
        if isinstance(at, dict):
            s = next(starts)["start"]
            sentence = T.odometry_start(Start(tuple(s["point"]), s["facing"], s["inside"]))
            assert tracked == plain[1] + sentence and sentence.startswith(" By the position you gave, the trip started at [")
        else:
            assert tracked == plain[1]
    assert all("start" in f for f in fixes) and all("start" not in f for f in off["result"]["tracked_position"]["fixes"])
    rows = [e["data"] for e in got["events"] if e["kind"] == EVENT_KIND]
    assert [r["start"] is not None for r in rows] == [True, False, True, False]
    kinds = [e["kind"] for e in got["events"]]
    for i, kind in enumerate(kinds):
        if kind == EVENT_KIND:
            assert kinds[i - 2:i] == ["tool_result", TRACKED_KIND]


def test_with_no_scale_a_fix_says_the_facing_only(wire):
    results = step_results(wire["no_scale"]["bodies"][-1])
    tracked = results[1][1].split(T.ODOMETRY_BREAK)[0]
    assert re.search(pattern(T.ODOMETRY_START_NO_SCALE, {"facing": "[0-9]+"}) + "$", tracked) and "trip started at" not in tracked
    (fix,) = wire["no_scale"]["result"]["tracked_position"]["fixes"]
    assert fix["start"]["point"] is None and fix["start"]["inside"] is None


def test_with_no_map_and_with_the_owned_map_the_line_follows(wire):
    assert wire["no_map"]["result"]["map"] == "withheld" and "1.0 m ahead" in step_results(wire["no_map"]["bodies"][-1])[0][-1]
    graph = step_results(wire["graph"]["bodies"][-1])
    graph_off = step_results(wire["graph_off"]["bodies"][-1])
    joined = [on[-1] for on, off in zip(graph, graph_off) if len(on) == 2 and len(off) == 2]
    assert joined and all(T.ODOMETRY_BREAK in text for text in joined)


def test_the_origin_is_the_trip_s_first_capture_away_from_the_odometry_s_zero(tmp_path):
    """The box world's robot placed at odometry (2, -1) facing +y (yaw 90) before the trip's first capture: result.json's origin is
    that pose, and after a walk of 1 m the line says 1.0 m ahead and 0.0 m to the right, facing 0 (from the odometry's zero it
    would be 2 m ahead and 0 m to the left facing 270, the robot having faced +x there). No relay: the scripted endpoint alone."""
    import math
    needs_mip()
    assert T.ODOMETRY_WORDS_APPROVED is True                        # the code's (fw-40): no patch
    result, events, _ = run(tmp_path, moves=[["step", {"actions": [{"walk": 1}]}], ["step", {"actions": [{"declare_arrival": "here"}]}]],
                            step_actions=LU, odometry="line", place=(2.0, -1.0, 90.0))
    origin = result["odometry"]["origin"]
    assert (origin["x_m"], origin["y_m"]) == pytest.approx((2.0, -1.0)) and origin["yaw_rad"] == pytest.approx(math.pi / 2)
    (row,) = [e["data"] for e in events if e["kind"] == EVENT_KIND]
    assert row["ahead_m"] == pytest.approx(1.0, abs=0.05) and row["right_m"] == pytest.approx(0.0, abs=0.05)


def test_with_the_working_map_the_line_follows_its_snapshot_after_a_blank_line(wire):
    """m5: after a step that ran under working_map on, the last part is the off trip's snapshot (which ends with a newline), then the
    break, then the line: so a blank line comes before it. The off trip's part is the snapshot alone."""
    on, off = step_results(wire["working"]["bodies"][-1]), step_results(wire["working_off"]["bodies"][-1])
    joined = [(a[-1], b[-1]) for a, b in zip(on, off) if len(a) == 2 and len(b) == 2]
    assert joined
    for sent, snapshot in joined:
        assert snapshot.endswith("\n") and sent.startswith(snapshot + T.ODOMETRY_BREAK)
        assert re.fullmatch(LINE, sent[len(snapshot) + len(T.ODOMETRY_BREAK):]) and "\n\nBy the robot's own odometry" in sent


def test_a_closed_gate_s_close_error_reaches_result_json(tmp_path):
    """S2: the gate closed after the trip admitted the option (the env asks it at each line; here the env's own ask is closed, as a
    switch turned off mid-trip would be): no line and no row is sent, and result.json's details.close_errors names it. Control: the
    same trip with the env's gate open has no close error and one line."""
    import mip_nav.env
    needs_mip()
    moves = [["step", {"actions": [{"walk": 1}]}], ["step", {"actions": [{"declare_arrival": "here"}]}]]
    assert T.ODOMETRY_WORDS_APPROVED is True                        # the code's (fw-40): the trip's own gate open, no patch of it
    with pytest.MonkeyPatch.context() as patch:
        result, events, _ = run(tmp_path, name="open", moves=moves, step_actions=LU, odometry="line")
        assert "close_errors" not in result["details"] and result["odometry"]["lines"] == 1              # control
        patch.setattr(mip_nav.env, "odometry_offer_problems", lambda: [T.ODOMETRY_GATE])
        result, events, _ = run(tmp_path, name="closed", moves=moves, step_actions=LU, odometry="line")
    errors = [e["message"] for e in result["details"]["close_errors"]]
    assert errors == ["no odometry line sent after a step: " + T.ODOMETRY_GATE]
    assert result["odometry"]["lines"] == 0 and not [e for e in events if e["kind"] == EVENT_KIND]
