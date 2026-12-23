"""The sideways end of a walk on the wire (clean round W4, ``mapnav_agent.tools.ASIDE_*``): its words on as the code sets them, and
switched off in this process for the control (MIP's processes read no flag, the trip hands them the words). A walk the point
controller takes around a small box ends to the side of its straight line. On the Claude seat, the requests the real pinned CLI
sends MIP's scripted endpoint (test_wire.py's relay): against the same trip with the words off, every request less step's clause and
the walk's ``aside_m`` (each as ``aside_model_words`` holds it) equals the off trip's byte for byte (random parts named), so the words
add nothing else. On both seats (the Codex seat by its trip's records): the walk's entry says how far, to the left (negative), and
step's description holds the clause once; with the words off, the same trip says nothing of it."""
import copy
import json
import re

import pytest

import mapnav_agent.tools as T
from mapnav_toolkit.testing.fake_world import Box

from mip_nav.trip import seat_clients

from standin import needs_mip, prompts, run
from test_wire import BUDGET_USD
from test_wire_graph import named
from wire_capture import Relay

BOX = Box(2.0, 2.4, -0.6, 0.3)          # in the way ahead (the robot faces +x), more of it to the robot's right: it steps around left
MOVES = [["step", {"actions": [{"walk": 6}]}], ["step", {"actions": [{"declare_arrival": "here"}]}]]
LISTED = {name: text for name, text, _ in T.aside_model_words()}
NUMBER = r"-?[0-9]+(?:\.[0-9])?"
VALUE = re.escape(', "' + LISTED["ASIDE_KEY"] + '": ') + NUMBER          # the key as the list holds it, with its value
CLAUSE = LISTED["ASIDE_STEP_CLAUSE"]


def a_trip(folder, seat, on, relay=False):
    from mapnav_toolkit.runtime import BudgetLimits, Ledger
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(T, "ASIDE_WORDS_ON", on)
        wire = Relay(folder / "wire") if relay else None
        try:
            result, _, _ = run(folder, seat=seat, boxes=[BOX], moves=MOVES, ledger=Ledger(BudgetLimits(max_cost_usd=BUDGET_USD)),
                               executable=str(wire.cli(seat_clients()["mip:cc"])) if relay else None)
        finally:
            if wire is not None:
                wire.close()
    return {"trip": folder / "trip", "result": result, "bodies": [r.json() for r in wire.messages()] if relay else None}


@pytest.fixture(scope="module")
def trips(tmp_path_factory):
    needs_mip()
    assert T.ASIDE_WORDS_ON is True                         # the code's: each trip below sets it, the off ones for the control
    out = {}
    for seat in ("cc", "codex"):
        for on in (True, False):
            out[seat, on] = a_trip(tmp_path_factory.mktemp(f"wire_aside_{seat}_{on}"), seat, on, relay=seat == "cc")
    assert T.ASIDE_WORDS_ON is True
    return out


def walk_entry(trip_dir):
    """The walk's entry in step's result, as the call after the walk recorded what the model read (its prompt.txt)."""
    text = prompts(trip_dir)[1]
    found = re.search(r'\{"ran": .*\}', text)
    return json.loads(found.group(0))["results"][0]


def step_description(trip_dir):
    offered = json.loads((trip_dir / "navigator" / "calls" / "0001" / "tools.json").read_text())["tools_offered"]
    return next(tool["description"] for tool in offered if tool["name"].endswith("step"))


def without_the_words(body):
    """A request less exactly what the words add, each text as the list holds it: step's clause (once, in step's description alone)
    and the walk's key with its value in each step result's text."""
    body = copy.deepcopy(body)
    for tool in body["tools"]:
        if tool["name"].endswith("step"):
            tool["description"] = tool["description"].replace(CLAUSE, "", 1)
    for message in body["messages"]:
        for block in message["content"] if isinstance(message["content"], list) else []:
            if isinstance(block, dict) and block.get("type") == "tool_result" and isinstance(block.get("content"), list):
                for part in block["content"]:
                    if part.get("type") == "text":
                        part["text"] = re.sub(VALUE, "", part["text"])
    return body


def test_on_the_claude_seat_the_words_add_only_their_listed_texts(trips):
    """Every request of the trip with the words on, less the clause and the key, equals the trip's with them off. Control: as sent,
    the last requests differ, and the walk's result as sent holds the key with its value."""
    on, off = trips["cc", True]["bodies"], trips["cc", False]["bodies"]
    assert len(on) == len(off) >= 2 and on[-1] != off[-1]                                                      # control
    assert [named(without_the_words(b)) for b in on] == [named(b) for b in off]
    assert re.search(VALUE, json.dumps(on[-1]["messages"], ensure_ascii=False).replace('\\"', '"'))


@pytest.mark.parametrize("seat", ("cc", "codex"))
def test_switched_on_the_walk_around_the_box_says_how_far_to_its_left_on_both_seats(trips, seat):
    trip = trips[seat, True]
    entry = walk_entry(trip["trip"])
    assert trip["result"]["termination"] == "declared_arrival"
    assert entry["walk"] == 6 and entry["blocked"] is False and entry[T.ASIDE_KEY] <= -T.ASIDE_MIN_M, entry
    assert step_description(trip["trip"]).count(CLAUSE) == 1


@pytest.mark.parametrize("seat", ("cc", "codex"))
def test_control_switched_off_the_same_walk_says_nothing_of_it(trips, seat):
    trip = trips[seat, False]
    entry = walk_entry(trip["trip"])
    assert entry["walk"] == 6 and T.ASIDE_KEY not in entry
    assert "aside" not in step_description(trip["trip"])
