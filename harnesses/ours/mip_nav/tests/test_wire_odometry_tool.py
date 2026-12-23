"""The wire of a free trip with the odometry tool (``odometry=tool``; W6's example of one skill as its own MCP tool), beside the same
trip without it: the requests the real pinned Claude CLI sends MIP's scripted endpoint, caught by test_wire.py's relay. The tool's
words' switch is patched open in this process only (in the code it is closed: the owner's yes; MIP's processes read no flag, the trip
hands them the words). The CLI offers observe, odometry and step, in that order, as the call records offer them; the tool's
description and empty schema are the ones the trip gives; the briefing's list of tools holds its line after step's; each answer is
the toolkit's numbers and its row; no step result carries the line; and with the tool's description, its line and its calls taken
out, every request equals the trip without the option, so observe and step are offered as before."""
import copy
import hashlib
import json

import pytest

import mapnav_agent.tools as T
from mapnav_toolkit.tracked_position import FromStart, Pose, from_start

from mip_nav.client_text import TOOL_PREFIX
from mip_nav.trip import seat_clients
from mip_nav.trip_odometry import EVENT_KIND

from standin import needs_mip, run
from test_wire import BUDGET_USD
from test_wire_graph import named
from test_wire_tracked import scaled_reading
from wire_capture import Relay

SIZE = (800, 400)
TOOL_MOVES = [
    ["odometry", {}],                                                              # before it moves: 0.0 ahead, 0.0 right, facing 0
    ["observe", {"target": "map"}],
    ["step", {"actions": [{"localize": [200, 200]}, {"walk": 1}]}],                # 1 m ahead; no line after the step
    ["step", {"actions": [{"turn": 90}, {"walk": 1}]}],                            # right 90, 1 m
    ["odometry", {}],                                                              # 1.0 ahead, 1.0 right, facing 90
    ["step", {"actions": [{"walk": 1}, {"declare_arrival": "here"}]}]]
OFF_MOVES = [move for move in TOOL_MOVES if move[0] != "odometry"]
LU = ("localize", "declare_unreachable")


def a_trip(folder, moves, **options):
    from mapnav_toolkit.runtime import BudgetLimits, Ledger
    relay = Relay(folder / "wire")
    try:
        result, events, _ = run(folder, executable=str(relay.cli(seat_clients()["mip:cc"])), moves=moves,
                                ledger=Ledger(BudgetLimits(max_cost_usd=BUDGET_USD)), map_size=SIZE, parse=scaled_reading(),
                                step_actions=LU, **options)
    finally:
        relay.close()
    return {"bodies": [r.json() for r in relay.messages()], "result": result, "events": events}


@pytest.fixture(scope="module")
def wire(tmp_path_factory):
    needs_mip()
    assert T.ODOMETRY_TOOL_WORDS_APPROVED is False                  # the code's: closed until the owner's yes; opened here alone
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(T, "ODOMETRY_TOOL_WORDS_APPROVED", True)
        on = a_trip(tmp_path_factory.mktemp("wire_odometry_tool"), TOOL_MOVES, odometry="tool")
    off = a_trip(tmp_path_factory.mktemp("wire_odometry_tool_off"), OFF_MOVES)
    return {"on": on, "off": off}


def results_of(body, tool):
    """Each result of ``tool`` as sent, in order: the texts of its tool_result."""
    uses = {b["id"]: b["name"] for m in body["messages"] if m["role"] == "assistant" for b in m["content"] if b.get("type") == "tool_use"}
    return [[c["text"] for c in b["content"] if c["type"] == "text"] for m in body["messages"] if m["role"] == "user"
            for b in m["content"] if isinstance(b, dict) and b.get("type") == "tool_result" and uses[b["tool_use_id"]] == TOOL_PREFIX + tool]


def system_text(body):
    return "".join(b["text"] for b in body["system"] if isinstance(b, dict) and "text" in b)


def test_the_cli_offers_observe_odometry_and_step_as_the_records_do(wire):
    """Every request offers the three tools in name order with the trip's description of odometry and an empty schema; the briefing
    names it after step; the trip ended by its declared arrival with no close error, and its call records offered the same tools."""
    on = wire["on"]
    for body in on["bodies"]:
        assert [t["name"] for t in body["tools"]] == [TOOL_PREFIX + n for n in ("observe", "odometry", "step")]
        (tool,) = [t for t in body["tools"] if t["name"] == TOOL_PREFIX + "odometry"]
        assert tool["description"] == T.ODOMETRY_DESCRIPTION and not tool["input_schema"].get("properties")
        assert T.ODOMETRY_BRIEFING_LINE in system_text(body)
    assert on["result"]["termination"] == "declared_arrival" and on["result"]["odometry"]["form"] == "tool"
    assert not on["result"].get("close_errors") and not on["result"]["odometry"].get("errors")


def test_each_answer_is_the_toolkit_s_numbers_and_its_row_and_no_step_carries_the_line(wire):
    on = wire["on"]
    record = on["result"]["odometry"]
    origin = Pose.of(record["origin"])
    rows = [e for e in on["events"] if e["kind"] == EVENT_KIND]
    answers = [r[-1] for r in results_of(on["bodies"][-1], "odometry")]
    assert len(answers) == len(rows) == record["lines"] == 2
    calls = [e["seq"] for e in on["events"] if e["kind"] == "tool_call" and e["data"]["tool"] == "odometry"]
    assert [r["cause"] for r in rows] == calls
    for text, row in zip(answers, (r["data"] for r in rows)):
        assert text == T.odometry_line(from_start(origin, Pose.of(row["odom"]))) == \
            T.odometry_line(FromStart(row["ahead_m"], row["right_m"], row["facing"]))
        assert hashlib.sha256(text.encode()).hexdigest() == row["text_sha256"]
    assert answers[0].startswith("By the robot's own odometry, it is now 0.0 m ahead and 0.0 m to the right")
    assert "1.0 m ahead and 1.0 m to the right" in answers[1] and "facing 90 degrees" in answers[1]
    steps = results_of(on["bodies"][-1], "step")
    assert steps and not any("By the robot's own odometry" in t for r in steps for t in r)
    assert record["words_sha256"] == T.odometry_tool_model_words_sha256()


def without_the_tool(body):
    """A request less what the option adds: the odometry tool, its line in the briefing, and each odometry call's turn (its tool use
    and its result; no budget line follows it since the CLI is handed no money limit of its own, trip.CLI_MONEY_LIMIT, clean round
    W4), as test_wire_graph's ``without_the_owned_map`` takes out a map call's)."""
    body = copy.deepcopy(body)
    body["tools"] = [t for t in body["tools"] if t["name"] != TOOL_PREFIX + "odometry"]
    for block in body["system"]:
        if isinstance(block, dict) and "text" in block:
            block["text"] = block["text"].replace("\n" + T.ODOMETRY_BRIEFING_LINE, "", 1)
    kept, skip = [], 0
    for message in body["messages"]:
        if skip:
            skip -= 1
            continue
        content = message["content"]
        if message["role"] == "assistant" and any(b.get("type") == "tool_use" and b["name"] == TOOL_PREFIX + "odometry"
                                                  for b in content):
            skip = 1                     # its result (no budget line after it: trip.CLI_MONEY_LIMIT is off)
            continue
        kept.append(message)
    body["messages"] = kept
    return body


def test_less_the_tool_every_request_is_the_trip_s_without_the_option(wire):
    """Observe and step are offered word for word as without the option, and the briefing differs by the tool's line alone: with the
    tool, its line and its two calls taken out, the requests that follow the same moves equal the off trip's (random parts named)."""
    on, off = wire["on"]["bodies"], wire["off"]["bodies"]
    assert on[-1] != off[-1]                                                                             # control
    stripped = [named(without_the_tool(b)) for b in on]
    for body in [named(b) for b in off]:
        assert body["tools"] == stripped[-1]["tools"] and body["system"] == stripped[-1]["system"]
    assert stripped[-1]["messages"] == named(off[-1])["messages"]
