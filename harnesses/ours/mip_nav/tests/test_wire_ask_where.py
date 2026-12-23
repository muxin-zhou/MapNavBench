"""The wire of a free trip of the row oracle-ask-where with the ask_where tool (``ask_where=1``; W6: the robot asks a person nearby where
it is), beside the same trip in setting U: the requests the real pinned Claude CLI sends MIP's scripted endpoint (test_wire.py's relay),
and the last request the Codex CLI sends it (the endpoint's own dump). The tool's words' switch is patched open in this process only (in
the code it is closed: the owner's yes; MIP's processes read no flag, the trip hands them the words). The relay is a stand-in that reads
the box world's true pose and adds the extras the real relay adds (a node, a goal distance).

On both seats the tool is offered with the trip's description; its first answer is the oracle level's sentence for the pose read
(mip's inside.POSITION, O75) and "Questions left: 0."; the second reads nothing and says no question is left. On the Claude seat the
tools come in name order (ask_where, observe, step) with an empty schema, the briefing's list of tools holds the line with the count;
with the tool's description, its line and its two calls taken out, every request equals the trip of setting U byte for byte: nothing
else of the row tells the pose, and the relay's extras are in no request. The trip's records: one relay read, one ``mip_nav.ask_where``
row a question, result.json's ``ask_where`` and trip_start's tools and option."""
import copy
import hashlib
import json
from pathlib import Path

import pytest

import mapnav_agent.tools as T
from mapnav_agent.prompt_text import start_pose_words

from mip_nav.client_text import TOOL_PREFIX
from mip_nav.env import ASK_WHERE_EVENT
from mip_nav.trip import MIP_CODE, ORACLE_ASK_WHERE, seat_clients

from standin import needs_mip, run
from test_codex_seat import how_it_ended, offered
from test_wire import BUDGET_USD
from test_wire_graph import named
from test_wire_odometry_tool import results_of, system_text
from test_wire_tracked import scaled_reading
from wire_capture import Relay

SIZE = (800, 400)
LU = ("localize", "declare_unreachable")
ASK_MOVES = [
    ["ask_where", {}],                                                             # at the start: the start's pose, 0 left
    ["observe", {"target": "map"}],
    ["step", {"actions": [{"localize": [200, 200]}, {"walk": 1}]}],
    ["ask_where", {}],                                                             # past the count: nothing read
    ["step", {"actions": [{"declare_arrival": "here"}]}]]
U_MOVES = [move for move in ASK_MOVES if move[0] != "ask_where"]
SECRET_NODE, SECRET_DISTANCE = "n-secret-node", 123.25


class AskRelay:
    """The relay's pose channel on the box world: the true pose on a 40 m x 20 m map (x to the right, y up, yaw counter-clockwise
    from x), with the relay's extras. Every read is kept in ``AskRelay.log``."""
    log: list = []

    def __init__(self, adapter):
        self.adapter, self.closed = adapter, False

    def read(self, channel):
        import math
        assert channel == "pose", channel
        sim = self.adapter.sim
        pose = {"fx": 0.25 + sim.x / 40.0, "fy": 0.5 - sim.y / 20.0, "heading_map_deg": (90.0 - math.degrees(sim.yaw)) % 360.0,
                "nearest_node": SECRET_NODE, "goal_distance_m": SECRET_DISTANCE}
        AskRelay.log.append(pose)
        return pose

    def close(self):
        self.closed = True


def a_trip(folder, moves, **options):
    from mapnav_toolkit.runtime import BudgetLimits, Ledger
    relay = Relay(folder / "wire")
    try:
        result, events, _ = run(folder, executable=str(relay.cli(seat_clients()["mip:cc"])), moves=moves,
                                ledger=Ledger(BudgetLimits(max_cost_usd=BUDGET_USD)), map_size=SIZE, parse=scaled_reading(),
                                step_actions=LU, **options)
    finally:
        relay.close()
    return {"bodies": [r.json() for r in relay.messages()], "result": result, "events": events, "reads": list(AskRelay.log)}


ROW = dict(oracle=AskRelay, oracle_row=ORACLE_ASK_WHERE, ask_where=1)


@pytest.fixture(scope="module")
def wire(tmp_path_factory):
    needs_mip()
    # the switch is set here too, so that these wire tests hold whatever the code's own setting is (open since fw-65)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(T, "ASK_WHERE_WORDS_APPROVED", True)
        AskRelay.log.clear()
        on = a_trip(tmp_path_factory.mktemp("wire_ask_where"), ASK_MOVES, **ROW)
    AskRelay.log.clear()
    u = a_trip(tmp_path_factory.mktemp("wire_ask_where_u"), U_MOVES)
    return {"on": on, "u": u}


def test_the_cli_offers_ask_where_observe_and_step_and_the_briefing_names_it_with_the_count(wire):
    on = wire["on"]
    assert on["result"]["termination"] == "declared_arrival", on["result"].get("details")
    for body in on["bodies"]:
        assert [t["name"] for t in body["tools"]] == [TOOL_PREFIX + n for n in ("ask_where", "observe", "step")]
        (tool,) = [t for t in body["tools"] if t["name"] == TOOL_PREFIX + "ask_where"]
        assert tool["description"] == T.ASK_WHERE_DESCRIPTION and not tool["input_schema"].get("properties")
        assert T.ask_where_briefing_line(1) in system_text(body)
        assert system_text(body).count(T.ASK_WHERE_AUTONOMY_RULE) == 1 and U_RULE not in system_text(body)
    assert all(system_text(body).count(U_RULE) == 1 for body in wire["u"]["bodies"])       # control: setting U is told MIP's rule
    start = next(e for e in on["events"] if e["kind"] == "trip_start")
    assert [t["name"] for t in start["data"]["tools"]] == ["observe", "step", "ask_where"] and start["x"]["ask_where"] == 1
    assert start["data"]["setting"] == ORACLE_ASK_WHERE


def test_the_first_answer_is_the_told_pose_and_the_second_reads_nothing_and_each_is_its_row(wire):
    """One relay read (the first question's), told in the oracle level's words with "Questions left: 0."; the second question says
    none is left; one row a question, caused by its own tool_call row; the oracle reads and result.json's ask_where agree."""
    import sys
    if str(MIP_CODE) not in sys.path:
        sys.path.insert(0, str(MIP_CODE))
    from mip.tools.map2world.inside import POSITION
    on = wire["on"]
    (read,) = on["reads"]
    answers = results_of(on["bodies"][-1], "ask_where")
    told = POSITION.format(**start_pose_words(read))
    assert answers == [[told, "Questions left: 0."], [T.ASK_WHERE_NONE_LEFT]]
    assert told.startswith("you are right now 25% of the way across the map from its left edge and 50% of the way down")
    rows = [e for e in on["events"] if e["kind"] == ASK_WHERE_EVENT]
    calls = [e["seq"] for e in on["events"] if e["kind"] == "tool_call" and e["data"]["tool"] == "ask_where"]
    assert [r["cause"] for r in rows] == calls and len(calls) == 2
    assert [r["data"]["question"] for r in rows] == [1, 2] and [r["data"]["steps"] for r in rows] == [0, 1]
    assert rows[0]["data"]["told"] == start_pose_words(read) and rows[1]["data"]["pose"] is None
    assert rows[0]["data"]["text_sha256"] == hashlib.sha256(b"Questions left: 0.").hexdigest()
    record = on["result"]["ask_where"]
    assert record["questions"] == 1 and record["asked"] == 2 and record["answered"] == 1 and on["result"]["oracle_reads"] == 1
    assert record["answers"][0]["told"] == start_pose_words(read) and record["words_sha256"] == T.ask_where_model_words_sha256()
    assert not on["result"]["details"].get("close_errors")


U_RULE = "- Work autonomously until you declare arrival; nobody can answer questions."     # MIP's rule, as setting U is told it


def without_the_tool(body):
    """A request less what the tool adds: the tool, its line in the briefing, the row's form of the rule on questions (MIP's own
    put back), and each ask_where call's turn (its tool use and its result; no budget line follows it since the CLI is handed no
    money limit of its own, trip.CLI_MONEY_LIMIT, clean round W4), as test_wire_odometry_tool's ``without_the_tool`` takes out an
    odometry call's)."""
    body = copy.deepcopy(body)
    body["tools"] = [t for t in body["tools"] if t["name"] != TOOL_PREFIX + "ask_where"]
    for block in body["system"]:
        if isinstance(block, dict) and "text" in block:
            block["text"] = block["text"].replace("\n" + T.ask_where_briefing_line(1), "", 1)
            block["text"] = block["text"].replace(T.ASK_WHERE_AUTONOMY_RULE, U_RULE, 1)
    kept, skip = [], 0
    for message in body["messages"]:
        if skip:
            skip -= 1
            continue
        if message["role"] == "assistant" and any(b.get("type") == "tool_use" and b["name"] == TOOL_PREFIX + "ask_where"
                                                  for b in message["content"]):
            skip = 1                     # its result (no budget line after it: trip.CLI_MONEY_LIMIT is off)
            continue
        kept.append(message)
    body["messages"] = kept
    return body


def test_less_the_tool_every_request_is_setting_u_s_and_no_request_holds_the_relay_s_extras(wire):
    """Nothing else of the row tells the pose: with the tool, its line and its two calls taken out, the requests equal the trip of
    setting U (random parts named), observe and step word for word. The relay's node and goal distance are in no request."""
    on, u = wire["on"]["bodies"], wire["u"]["bodies"]
    assert on[-1] != u[-1]                                                                             # control
    stripped = [named(without_the_tool(b)) for b in on]
    for body in [named(b) for b in u]:
        assert body["tools"] == stripped[-1]["tools"] and body["system"] == stripped[-1]["system"]
    assert stripped[-1]["messages"] == named(u[-1])["messages"]
    everything = json.dumps(on)
    assert SECRET_NODE not in everything and str(SECRET_DISTANCE) not in everything


def test_on_the_codex_seat_the_tool_is_offered_and_answers_the_same_words(tmp_path):
    """The Codex CLI is offered ask_where among the env's tools with the trip's description, and its outputs carry the told pose with
    the count, then the words that say none is left (the endpoint's own dump of the last request)."""
    needs_mip()
    dumps = Path(tmp_path) / "wire"
    dumps.mkdir()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(T, "ASK_WHERE_WORDS_APPROVED", True)
        patch.delenv("AC_FAKE_DEBUG", raising=False)
        patch.setenv("AC_FAKE_DUMP", str(dumps / "codex.json"))
        AskRelay.log.clear()
        result, _, _ = run(tmp_path, seat="codex", moves=ASK_MOVES, map_size=SIZE, parse=scaled_reading(), step_actions=LU, **ROW)
    assert result.get("termination") == "declared_arrival", how_it_ended(result)
    kept = sorted(dumps.glob("codex.req*.json"), key=lambda p: int(p.suffixes[-2][4:]))
    request = json.loads(kept[-1].read_text())
    tools = offered(request)["mcp__env"]
    assert sorted(tools) == ["ask_where", "observe", "step"] and tools["ask_where"]["description"] == T.ASK_WHERE_DESCRIPTION
    assert T.ASK_WHERE_AUTONOMY_RULE in json.dumps(request) and U_RULE not in json.dumps(request)     # the row's rule, not MIP's
    (read,) = AskRelay.log
    import sys
    if str(MIP_CODE) not in sys.path:
        sys.path.insert(0, str(MIP_CODE))
    from mip.tools.map2world.inside import POSITION
    outputs = json.dumps([item["output"] for item in request["input"] if item.get("type") == "function_call_output"])
    assert json.dumps(POSITION.format(**start_pose_words(read)))[1:-1] in outputs and "Questions left: 0." in outputs
    assert json.dumps(T.ASK_WHERE_NONE_LEFT)[1:-1] in outputs
    assert SECRET_NODE not in json.dumps(request) and result["oracle_reads"] == 1
    assert result["ask_where"]["asked"] == 2 and result["ask_where"]["answered"] == 1
