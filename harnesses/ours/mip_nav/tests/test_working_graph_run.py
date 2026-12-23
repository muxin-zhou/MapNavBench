"""The owned map wired into mip_nav (P31, G2; the option ``working_map=graph``): at the env's level with a stub executor, on the core's
YARD reading (graph_fixture): each statement kind accepted and refused through the verb ``map_call``, several in one call, a question,
a call refused whole, a call cut by the trip's end, a core that raises, the race order of the seat package (a map call's channels land
on the model call that carries its result), both ways of stating a position counted once each, the moved entries of a step's rows,
the line after a step and its three conditions, the records (the log read back under the record's sha256 and count, the state, every
answer kept), the three marks never offered; the gate switched off on every path (the plan's check, ``MipNavTrip``, navigate, the
verb, the line, step's text, the trip_start row, the overrides), by a function's patch; and the gate as the code sets it (on since the
owner's yes for test rows, docs/DECISIONS.md fw-36) admitting a graph run on every path. The free wire trip is in test_wire_graph.py."""
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from mapnav_toolkit.runtime import OdomPose

from PIL import Image
import pytest

import mapnav_agent.tools as T
from mapnav_agent.events import EventLog, trip_start_data
from mapnav_agent.jsonl import jsonl_lines
from mapnav_agent.testing.command_contract import set_keys
from mapnav_agent.testing.conformance_suite import load_hook
from mapnav_agent.tools import offered_step_actions
from mapnav_toolkit import working_graph_words as W
from mapnav_toolkit.refusal import Refused
from mapnav_toolkit.working_graph import WorkingGraph, read_log, replay, state_bytes
from mapnav_toolkit.working_graph_text import given_text, words_sha256
from mapnav_toolkit.working_map import make_base

import mip_nav.trip
from mip_nav import cli
from mip_nav.env import LOCALIZE_SOURCE, Map2WorldEnv
from mip_nav.trip import MipNavTrip, Seat
from mip_nav.trip_graph import (ANSWERS_FILE, ANSWERS_SCHEMA, EVENT_KIND, LOG_FILE, MAP_AT_SOURCE, REFUSALS_FILE, STATE_FILE,
                                TripGraph)

from graph_fixture import YARD_PICTURE, yard_reading
from navigate_stub import captured
from test_working_map_run import Executor, step

_HOOK = load_hook(Path(__file__).with_name("conformance.py"), "mip_nav_conformance")
argv = _HOOK.argv
PICTURE = YARD_PICTURE
SEES = ("request", "map_text", "rgb:*", "tool_result:observe", "tool_result:step", "tool_result:map", "odometry")
WITH = ("localize", "declare_unreachable")
OVER = "the episode is over"
GATE, YARD, HALL, STORE = [100, 400], [500, 400], [900, 400], [700, 650]
RULE = {"rule": {"avoid": {"kind": "stairs"}, "why": "I am wheeled (my card)"}}


def base():
    return make_base(yard_reading(), None, PICTURE)


@pytest.fixture
def graph_open(monkeypatch):
    """The owned map's words switched on, as the code sets them since fw-36 (a function's patch, so these tests do not depend on that
    default)."""
    monkeypatch.setattr(T, "WORKING_MAP_WORDS_APPROVED", True)
    monkeypatch.setattr(T, "WORKING_GRAPH_WORDS_APPROVED", True)


def an_env(tmp_path, *, executor=None, on=True, sees=SEES):
    tmp_path.mkdir(parents=True, exist_ok=True)
    trip = SimpleNamespace(events=EventLog(tmp_path / "events.jsonl", lambda: 0.0, harness="mip_nav"), ledger=None,
                           budgets=mip_nav.trip.MipNavBudgets(), dir=tmp_path,
                           seat=SimpleNamespace(name="cc", backend="claude", model="claude-opus-5-5", effort="xhigh"), calls=1,
                           request="Go to the hall", view_size="640x360", start_pose=None, parse_text=None, oracle=None, reads=0,
                           sees=sees, tool_input="rgb", step_actions=offered_step_actions(WITH), picture=PICTURE, routes_topo=None)
    trip.stop = lambda: trip.calls
    trip.executor = SimpleNamespace(last_observation=SimpleNamespace(odom=OdomPose(12.5, 0.0, 0.0, 0.0)))
    graph = TripGraph(base(), tmp_path / "working_graph") if on else None
    actions = SimpleNamespace(walked_m=99.9, looks=0, executor=None)
    env = Map2WorldEnv(trip, actions, executor or Executor(), sent_map=None, first_channels=["request"], working_graph=graph)
    return env, trip, graph


class _Bridge:
    """MIP's session as mip/tools/map2world/map.py sees it (``mip.core.toolset.Session``): each ``call`` an env verb through the
    bridge's JSON (Python's, which writes NaN as MIP's envclient does), and the mcp it registers the tool on."""

    def __init__(self, env):
        self.env, self.tool_calls, self.episode_over, self.options, self.notes = env, 0, False, {"inside": {}}, {}
        self.fn = None

    def call(self, verb, **kwargs):
        return json.loads(json.dumps(getattr(self.env, verb)(**json.loads(json.dumps(kwargs)))))

    def tool(self, name, description):
        def register(fn):
            self.fn = fn
            return fn
        return register


def map_tool(env):
    """The real map tool of mip/tools/map2world/map.py, registered on the env (one per env, as one session per trip)."""
    if getattr(env, "_test_bridge", None) is None:
        from mip_nav.trip import MIP_CODE
        if str(MIP_CODE) not in sys.path:
            sys.path.insert(0, str(MIP_CODE))
        import mip.tools.map2world.map as module
        bridge = _Bridge(env)
        module.register(bridge, bridge, "the description")
        env._test_bridge = bridge
    return env._test_bridge.fn


def map_call(env, do=None, ask=None):
    """A call of the real map tool (FastMCP drops an argument it does not know, so a misnamed one is a call with neither)."""
    return map_tool(env)(do=do, ask=ask)


def events(tmp_path, kind=None):
    rows = [json.loads(line) for line in jsonl_lines((tmp_path / "events.jsonl").read_text())]
    return [r for r in rows if kind is None or r["kind"] == kind]


def logged(tmp_path):
    """The log as written, read back: (writer, op, args, ref) of each entry."""
    graph = read_log(base(), (tmp_path / "working_graph" / LOG_FILE).read_bytes())
    return [(e.writer, e.op, e.args, e.ref) for e in graph.entries]


def refusal_log(tmp_path):
    return [json.loads(line) for line in (tmp_path / "working_graph" / REFUSALS_FILE).read_text().splitlines()[1:]]


def refusals_reason(tmp_path):
    return refusal_log(tmp_path)[-1]["reason"]


def answers(tmp_path):
    lines = [json.loads(line) for line in (tmp_path / "working_graph" / ANSWERS_FILE).read_text().splitlines()]
    assert lines[0] == {"schema": ANSWERS_SCHEMA, **base().identity}
    return lines[1:]


def core(calls, ref="event:1"):
    """The same calls on a graph of the core's own, for the answers the verb must give: [(do, ask), ...] at stops 1, 2, ... -> the
    last Called."""
    graph, called = WorkingGraph.start(base()), None
    for stop, (do, ask) in enumerate(calls, start=1):
        called = graph.call(do, ask, stop=stop, ref=ref)
        graph = called.graph
    return called


# -- the verb: each statement kind, several a call, a question --------------------------------------------------------------------------
STATEMENTS = [
    ({"at": {"node": "gate"}}, {"at": {"node": "nowhere"}}, "UNKNOWN_ID"),
    ({"at": {"way": "w1", "fraction": 0.25}}, {"at": {"way": "w1", "fraction": 1.5}}, "BAD_VALUE"),
    ({"at": {"point": YARD}}, {"at": {"point": [5000, 1]}}, "OUTSIDE"),
    ({"add": {"way": ["yard", "hall"], "facts": {"kind": "ramp"}, "known": "seen"}}, {"add": {"way": ["yard", "yard"]}}, "SAME_NODE"),
    ({"add": {"node": [300, 300], "name": "kiosk"}}, {"add": {"node": [300, 300], "kind": "x"}}, "ARGS"),
    ({"add": {"region": ["w3", "store"], "name": "the back"}}, {"add": {"region": ["nowhere"], "name": "x"}}, "UNKNOWN_ID"),
    ({"move": {"node": "store", "point": [720, 640]}}, {"move": {"node": "store", "point": [9999, 0]}}, "OUTSIDE"),
    ({"set": {"on": "w4", "name": "kind", "value": "stairs", "known": "seen"}}, {"set": {"on": "w4", "name": "Kind", "value": 1}},
     "BAD_VALUE"),
    ({"judge": {"on": "w3", "for_me": "no", "why": "kerb too high"}}, {"judge": {"on": "w3", "for_me": "maybe"}}, "BAD_VALUE"),
    ({"retire": {"on": "store"}}, {"retire": {"on": "gate", "back": True}}, "NOT_RETIRED"),
    (RULE, {"rule": {"drop": {"kind": "ramp"}}}, "NO_SUCH_RULE"),
]


@pytest.mark.parametrize("accepted, refused, code", STATEMENTS, ids=[s[0].__iter__().__next__() + str(i) for i, s in
                                                                     enumerate(STATEMENTS)])
def test_each_statement_kind_is_accepted_and_refused_through_the_verb_in_the_core_s_words(tmp_path, graph_open, accepted, refused,
                                                                                          code):
    """Control: after at gate, the statement is one more agent entry of the log, referring to the map call's tool_call row, at the
    trip's stop; the answer is the core's own for the same call. Its refused form changes nothing, is answered by the core's reason
    (NOT_DONE), is kept in the refusal log with its code, and the call's event row names it by its index and code. The call is ok in
    status either way."""
    env, trip, graph = an_env(tmp_path)
    first = [{"at": {"node": "gate"}}]
    map_call(env, first)
    trip.calls = 2
    (text,) = map_call(env, [accepted])
    assert text == core([(first, None), ([accepted], None)]).text
    calls = [r["seq"] for r in events(tmp_path, "tool_call")]
    assert logged(tmp_path)[-1] == ("agent", next(iter(accepted)), json.loads(json.dumps(accepted))[next(iter(accepted))],
                                    f"event:{calls[1]}")
    before = logged(tmp_path)
    trip.calls = 3
    (text,) = map_call(env, [refused])
    assert logged(tmp_path) == before
    assert text.startswith(f"Not done ({next(iter(refused))}): ") and refusals_reason(tmp_path) in text
    refusals = refusal_log(tmp_path)
    assert refusals[-1]["code"] == code and refusals[-1]["ref"] == f"event:{[r['seq'] for r in events(tmp_path, 'tool_call')][2]}"
    rows = events(tmp_path, EVENT_KIND)
    assert rows[-1]["data"]["refused"] == [{"index": 1, "code": code}] and rows[-1]["data"]["entries"] == []
    results = events(tmp_path, "tool_result")
    assert [r["data"]["status"] for r in results] == ["ok", "ok", "ok"] and results[-1]["data"]["tool"] == "map"


def test_several_statements_in_one_call_each_on_its_own_with_one_stop_and_one_ref_and_the_owner_s_example(tmp_path, graph_open):
    """The owner's example (P31 section 3, as the core plays it): four calls, each answered as the core answers them; the second
    holds an accepted at, an accepted set and a refused one between them, each on its own; every entry of a call has its stop and its
    ref; the questions' answers are in the log; the event rows hold the entries' seqs, the refusals by index and the sha256 of each
    answer, which answers.jsonl keeps whole."""
    env, trip, _ = an_env(tmp_path)
    calls = [([{"at": {"node": "gate"}}, RULE], {"way_to": "hall"}),
             ([{"at": {"node": "store"}}, {"set": {"on": "nowhere", "name": "kind", "value": "x"}},
               {"set": {"on": "w4", "name": "kind", "value": "stairs", "known": "seen"}}], {"way_to": "hall"}),
             ([{"at": {"node": "yard"}}, {"add": {"way": ["yard", "hall"], "facts": {"kind": "ramp"}, "known": "seen"}}],
              {"way_to": "hall"}),
             ([{"judge": {"on": "w3", "for_me": "no", "why": "kerb too high, I tried twice"}}], None)]
    graph, texts = WorkingGraph.start(base()), []
    for stop, (do, ask) in enumerate(calls, start=1):
        trip.calls = stop
        (text,) = map_call(env, do, ask)
        texts.append(text)
        expected = graph.call(do, ask, stop=stop, ref="event:1")
        graph = expected.graph
        assert text == expected.text, stop
    assert texts[0].endswith("A way to hall on your map: gate, w1, yard, w3, store, w4, hall.\n")
    assert 'Not done (set): your map has no node, way or region "nowhere".' in texts[1]
    assert texts[2].endswith("A way to hall on your map: yard, x1, hall.\n")
    seqs = [r["seq"] for r in events(tmp_path, "tool_call")]
    entries = logged(tmp_path)
    assert [(w, op, ref) for w, op, _, ref in entries] == [
        ("agent", "at", f"event:{seqs[0]}"), ("agent", "rule", f"event:{seqs[0]}"), ("agent", "ask", f"event:{seqs[0]}"),
        ("agent", "at", f"event:{seqs[1]}"), ("agent", "set", f"event:{seqs[1]}"), ("agent", "ask", f"event:{seqs[1]}"),
        ("agent", "at", f"event:{seqs[2]}"), ("agent", "add", f"event:{seqs[2]}"), ("agent", "ask", f"event:{seqs[2]}"),
        ("agent", "judge", f"event:{seqs[3]}")]
    rows = [r["data"] for r in events(tmp_path, EVENT_KIND)]
    assert [r["entries"] for r in rows] == [[1, 2, 3], [4, 5, 6], [7, 8, 9], [10]]
    assert rows[1]["refused"] == [{"index": 2, "code": "UNKNOWN_ID"}] and rows[3]["question"] is None
    assert rows[0]["question"] == {"kind": "way_to", "code": None}
    kept = answers(tmp_path)
    assert [a["text"] for a in kept] == texts and all(a["tool"] == "map" for a in kept)
    assert [r["text_sha256"] for r in rows] == [hashlib.sha256(t.encode("utf-8")).hexdigest() for t in texts]
    assert [a["ref"] for a in kept] == [f"event:{s}" for s in seqs] and [a["stop"] for a in kept] == [1, 2, 3, 4]
    values = [r["x"]["value"] for r in events(tmp_path, "tool_result")]
    assert values[1] == {"entries": [4, 5, 6], "refused": [{"index": 2, "code": "UNKNOWN_ID"}], "question": None}


def test_a_question_before_any_at_is_refused_by_the_core_and_one_that_is_no_question_too(tmp_path, graph_open):
    """here with no position: the core's NO_POSITION, in its words; an ask that is no mapping and one of no known shape: the core's
    ARGS (the verb lets the core judge the question, so its refusal is a recorded one); the call stays ok; the question's kind and
    code are on the event row."""
    env, trip, _ = an_env(tmp_path)
    (text,) = map_call(env, None, {"here": True})
    assert text == W.NO_AT + "\n" + W.NOT_DONE.format(op="ask", reason=W.REFUSALS["NO_POSITION"].format(
        what=W.NO_POSITION_QUESTION)) + "\n"
    map_call(env, [{"at": {"node": "yard"}}])
    (text,) = map_call(env, None, "here")
    assert "Not done (ask): ask takes {here} or {way_to}, not a text." in text
    (text,) = map_call(env, None, {"here": True, "way_to": "hall"})
    assert 'Not done (ask): ask takes {here} or {way_to}, not ["here","way_to"].' in text
    rows = [r["data"]["question"] for r in events(tmp_path, EVENT_KIND)]
    assert rows == [{"kind": "here", "code": "NO_POSITION"}, None, {"kind": None, "code": "ARGS"}, {"kind": None, "code": "ARGS"}]
    (text,) = map_call(env, None, {"here": True})
    assert text.startswith("You say you are at: yard (Yard), since stop 1.\n")
    assert [r["data"]["status"] for r in events(tmp_path, "tool_result")] == ["ok"] * 5


CALL_REFUSAL = 'map error: one call is {"do": [statements], "ask": question}: at most 16 statements, and at least one of the two'


@pytest.mark.parametrize("do, ask", [({"at": {"node": "gate"}}, None), ("at gate", None), (3, {"here": True}),
                                     ([{"at": {"node": "gate"}}] * (T.MAP_MOST_STATEMENTS + 1), None),
                                     (None, None), ([], None),                                     # neither, so a misnamed one too
                                     ([{"at": {"way": "w1", "fraction": float("nan")}}], None),   # not plain JSON
                                     ([{"add": {"node": [10, 10], "name": "a\ud800"}}], None)])
def test_a_call_that_is_no_call_is_refused_whole_and_applies_nothing(tmp_path, graph_open, do, ask):
    """Control: 16 statements are taken, each on its own. A do that is no list, 17 statements, neither a statement nor a question
    (a misnamed argument, which FastMCP drops, is that), or a call that is not plain JSON (NaN, a text UTF-8 cannot hold; map.py
    catches it before called): one refusal of the call in MAP_CALL_REFUSAL's words (code bad_arguments), its tool_call and
    tool_result rows written, nothing logged or kept in the refusal log, the text kept in answers.jsonl, the event row with no
    entries and the text's sha256."""
    env, _, graph = an_env(tmp_path)
    (text,) = map_call(env, [{"at": {"node": "gate"}}] * T.MAP_MOST_STATEMENTS)
    assert len(logged(tmp_path)) == T.MAP_MOST_STATEMENTS
    before = (tmp_path / "working_graph" / LOG_FILE).read_bytes(), (tmp_path / "working_graph" / REFUSALS_FILE).read_bytes()
    (text,) = map_call(env, do, ask)
    assert text == T.map_call_refusal() == CALL_REFUSAL
    assert ((tmp_path / "working_graph" / LOG_FILE).read_bytes(), (tmp_path / "working_graph" / REFUSALS_FILE).read_bytes()) == before
    assert [e["data"]["tool"] for e in events(tmp_path, "tool_call")] == ["map", "map"]
    result = events(tmp_path, "tool_result")[-1]["data"]
    assert (result["status"], result["code"]) == ("refused", T.BAD_ARGUMENTS)
    row = events(tmp_path, EVENT_KIND)[-1]["data"]
    assert row["entries"] == [] and row["refused"] == [] and row["text_sha256"] == hashlib.sha256(text.encode()).hexdigest()
    assert answers(tmp_path)[-1]["text"] == text and graph.call_refusals == 1 and env.ended is None


def test_a_call_that_is_not_plain_json_is_recorded_as_text(tmp_path, graph_open):
    """Its tool_call row holds the call's args as one ASCII text (NaN as written), so the event log is written."""
    env, _, _ = an_env(tmp_path)
    map_call(env, [{"at": {"way": "w1", "fraction": float("nan")}}])
    (row,) = events(tmp_path, "tool_call")
    assert row["data"]["args"] == {"not_plain": '{"do": [{"at": {"way": "w1", "fraction": NaN}}]}'}


# -- the end of the trip, the core raising, the race order --------------------------------------------------------------------------------
def test_a_map_call_after_the_end_or_a_declared_end_is_answered_over_and_writes_nothing(tmp_path, graph_open):
    """The trip ended between called and the verb (a cap, the simulator): the verb answers over and nothing is written; called after
    the end gives no seq. A declared arrival: over, as step and routes answer it."""
    env, trip, _ = an_env(tmp_path)
    seq = env.called("map", {"do": [{"at": {"node": "gate"}}]})["seq"]
    env._end(RuntimeError("a cap"))
    assert env.map_call(do=[{"at": {"node": "gate"}}]) == {"over": True}
    assert env.called("map", {})["seq"] is None and seq is not None
    assert logged(tmp_path) == [] and events(tmp_path, EVENT_KIND) == [] and answers(tmp_path) == []
    env2, _, _ = an_env(tmp_path / "arrived")
    env2.arrival = object()
    assert map_call(env2, [{"at": {"node": "gate"}}]) == [OVER] and logged(tmp_path / "arrived") == []


def test_an_exception_of_ours_in_the_verb_ends_the_trip_and_the_model_reads_none_of_it(tmp_path, graph_open, monkeypatch):
    """A bug of ours: the core raises inside the verb, or the records after it do. The trip ends (env.ended is the exception), the
    call's tool_result is the end's (failed, trip_ended), the exception is a close error of the owned map's, and the model is sent
    nothing but the end's words. No sentence of ours carries an exception's words."""
    for where, target in (("core", "call"), ("records", "sent")):
        env, _, graph = an_env(tmp_path / where)
        monkeypatch.setattr(graph, target, lambda *a, **k: (_ for _ in ()).throw(KeyError("lost")))
        assert map_call(env, [{"at": {"node": "gate"}}]) == [OVER]
        assert isinstance(env.ended, KeyError) and graph.errors[0]["type"] == "KeyError"
        result = events(tmp_path / where, "tool_result")[-1]["data"]
        assert (result["status"], result["code"]) == ("failed", T.TRIP_ENDED) and "lost" not in json.dumps(answers(tmp_path / where))
        monkeypatch.undo()
        monkeypatch.setattr(T, "WORKING_MAP_WORDS_APPROVED", True)
        monkeypatch.setattr(T, "WORKING_GRAPH_WORDS_APPROVED", True)


@pytest.mark.parametrize("seed", [11, 12])
def test_no_call_a_model_can_send_reaches_the_bug_path(tmp_path, graph_open, seed):
    """The core's seeded fuzz (framework/toolkit/tests/working_graph_fuzz.py), through the real map.py and the verb: 120 calls,
    none ends the trip, each is answered ok or refused whole, and each answer is made of the words module and its data."""
    fuzz = _toolkit_fuzz()
    env, trip, graph = an_env(tmp_path)
    for index, (do, ask) in enumerate(fuzz.fuzz_calls(seed, 120), start=1):
        trip.calls = index
        (text,) = map_call(env, do, ask)
        assert env.ended is None, (index, env.ended)
        if text != T.map_call_refusal():
            assert fuzz.answer_problems(text, graph.state, [do, ask]) == [], index
    statuses = {e["data"]["status"] for e in events(tmp_path, "tool_result")}
    assert statuses <= {"ok", "refused"} and graph.errors == []


def _toolkit_fuzz():
    folder = str(Path(__file__).resolve().parents[4] / "framework" / "toolkit" / "tests")
    sys.path.insert(0, folder)
    try:
        import working_graph_fuzz
    finally:
        sys.path.remove(folder)
    return working_graph_fuzz


def test_a_map_call_outside_a_graph_run_or_its_tool_call_ends_the_trip_with_nothing_sent(tmp_path, graph_open):
    """A bug of ours, never a model's word: with no owned map, or the verb called with no map tool call open, the trip ends."""
    env, _, _ = an_env(tmp_path, on=False)
    env.called("map", {})
    assert env.map_call(do=[]) == {"over": True} and "no owned map is kept in this run" in str(env.ended)
    env2, _, _ = an_env(tmp_path / "x")
    assert env2.map_call(do=[]) == {"over": True} and "outside a map tool call" in str(env2.ended)


def test_a_map_call_s_channels_go_on_the_model_call_that_carries_its_result(tmp_path, graph_open):
    """The seat package's race order, forced: reply 1's map call is refused whole (no reading named); reply 2's map call is answered
    (map_text) before reply 1's result is told. Call 2 holds reply 1's result alone, tool_result:map; call 3 holds map_text with reply
    2's. Control: the briefing's call holds neither."""
    env, _, _ = an_env(tmp_path)
    env.told("the briefing", tools=[], asks=True)
    env.replied(None, None, "s1", "reply 1")
    first = map_call(env, "not a list")
    second = map_call(env, [{"at": {"node": "gate"}}])
    env.told(first[0], asks=True)
    env.replied(None, None, "s1", "reply 2")
    env.told(second[0], asks=True)
    starts = [r["data"] for r in events(tmp_path, "model_call") if r["phase"] == "start"]
    assert len(starts) == 3 and not {"map_text", "tool_result:map"} & set(starts[0]["channels"])
    assert starts[1]["channels"] == ["tool_result:map"]
    assert starts[2]["channels"] == ["map_text", "tool_result:map"]


def test_a_run_that_does_not_declare_tool_result_map_ends_at_the_call_that_would_carry_it(tmp_path, graph_open):
    """The navigator's declaration without tool_result:map (a graph run's sees_in always adds it): the next model call is refused before
    anything is sent (ChannelError), the harness's bug."""
    from mapnav_agent.channels import ChannelError
    env, _, _ = an_env(tmp_path, sees=tuple(s for s in SEES if s != "tool_result:map"))
    env.told("the briefing", tools=[], asks=True)
    env.replied(None, None, "s1", "reply 1")
    (text,) = map_call(env, [{"at": {"node": "gate"}}])
    env.told(text, asks=True)
    assert isinstance(env.ended, ChannelError) and "tool_result:map" in str(env.ended)
    assert len([r for r in events(tmp_path, "model_call") if r["phase"] == "start"]) == 1


# -- the two ways of stating a position, the moved entries, the line after a step -------------------------------------------------------
def test_localize_and_a_map_call_s_last_at_each_write_one_counted_localization_row(tmp_path, graph_open):
    """A localize: one counted row of source localize (map point x / W, y / H) and one at by its point in the log. A map call: one
    counted row of source map_at, of its last accepted at (the earlier ones are in the log alone), its point the point given or the
    node's or the point at the way's fraction, as things stood at that at (a node moved after it in the same call is not its
    point); a call whose ats are all refused writes none. loc_index runs over both."""
    env, trip, _ = an_env(tmp_path)
    step(env, [{"localize": YARD}])
    trip.calls = 2
    map_call(env, [{"at": {"node": "gate"}}, {"at": {"way": "w3", "fraction": 0.5}}])
    map_call(env, [{"at": {"node": "gate"}}, {"move": {"node": "gate", "point": [200, 300]}}, {"at": {"point": HALL}},
                   {"at": {"node": "nowhere"}}])
    map_call(env, [{"at": {"node": "gate"}}, {"move": {"node": "gate", "point": [300, 300]}}])
    map_call(env, [{"at": {"node": "nowhere"}}])
    rows = [r["data"] for r in events(tmp_path, "localization")]
    assert [(r["source"], r["counted"], r["loc_index"], r["node"]) for r in rows] == [
        (LOCALIZE_SOURCE, True, 0, None), (MAP_AT_SOURCE, True, 1, None), (MAP_AT_SOURCE, True, 2, None),
        (MAP_AT_SOURCE, True, 3, None)]
    assert [r["map_point"] for r in rows] == [[500 / 1600, 0.5], [600 / 1600, 525 / 800], [900 / 1600, 0.5],
                                              [200 / 1600, 300 / 800]]
    assert env.localized[0] == {"point": YARD, "map_point": [500 / 1600, 0.5]}
    assert env.localized[1] == {"point": [600.0, 525.0], "map_point": [600 / 1600, 525 / 800], "source": MAP_AT_SOURCE}
    assert [(w, op, a) for w, op, a, _ in logged(tmp_path)][:2] == [("agent", "at", {"point": YARD}), ("agent", "at", {"node": "gate"})]
    assert sum(1 for _, op, _, _ in logged(tmp_path) if op == "at") == 1 + 5


def test_a_localize_the_core_refuses_counts_and_its_refusal_opens_the_line_after_the_step(tmp_path, graph_open):
    """The core refuses a localize's at only when no live node is left to place the point on (NOTHING_HERE: the agent retired every
    node). The localize still counts (its row is written), the line after that step opens with the core's own refusal, then the usual
    line; no close error. Control: the next step's line has no such first line."""
    env, trip, graph = an_env(tmp_path)
    map_call(env, [{"retire": {"on": node}} for node in ("gate", "yard", "hall", "store")])
    trip.calls = 2
    parts = step(env, [{"localize": YARD}])
    assert parts[-1] == ("Not done (at): your map has no node left to place the point on.\n"
                         "You have not said where you are on your map yet.")
    assert [r["data"]["source"] for r in events(tmp_path, "localization")] == [LOCALIZE_SOURCE] and graph.errors == []
    assert events(tmp_path, EVENT_KIND)[-1]["data"]["refused"] == [{"index": 0, "code": "NOTHING_HERE"}]
    assert step(env, [{"turn": 30}])[-1] == "You have not said where you are on your map yet."


def test_a_point_sent_as_fractions_is_refused_by_the_core_through_the_verb_and_in_the_line_after_a_localize(tmp_path, graph_open):
    """G3 fix pass: under map_text parse the model holds each node's fx, fy. A map call's at, add or move with a point of two numbers
    below 1 (hall's fx and fy, the review's case) is refused in the core's words (POINT_FRACTIONS: pixels, the picture's size,
    fractions), nothing changes, the call is ok. A localize of such a point (step's own check takes it, a pixel of the picture)
    still counts, and the line after the step opens with the same refusal, as for NOTHING_HERE. Control: hall's pixels place the
    agent at hall."""
    env, trip, graph = an_env(tmp_path)
    reason = W.REFUSALS["POINT_FRACTIONS"].format(x="0.5625", y="0.5", picture="1600 x 800")
    assert map_call(env, [{"at": {"point": [0.5625, 0.5]}}]) == [f"Not done (at): {reason}.\nYou have not said where you are on your map yet.\n"]
    assert map_call(env, [{"add": {"node": [0.5, 0.5], "name": "Kiosk"}}, {"move": {"node": "yard", "point": [0.33, 0.52]}}])[0] \
        .count("looks like fractions of your map picture") == 2
    assert graph.graph.entries == () and "x1" not in graph.state.nodes and not graph.statements
    trip.calls = 3
    parts = step(env, [{"localize": [0.5625, 0.5]}])
    assert parts[-1] == f"Not done (at): {reason}.\nYou have not said where you are on your map yet."
    assert events(tmp_path, EVENT_KIND)[-1]["data"]["refused"] == [{"index": 0, "code": "POINT_FRACTIONS"}] and graph.errors == []
    assert [r["data"]["source"] for r in events(tmp_path, "localization")] == [LOCALIZE_SOURCE]
    trip.calls = 4
    assert map_call(env, [{"at": {"point": HALL}}])[0].startswith("You say you are at: hall")          # control: pixels


def test_each_walk_is_one_moved_of_its_row_as_sent_and_an_at_drops_the_waiting_turn(tmp_path, graph_open):
    """A turn waits for the next walk (across steps), a walk is the harness's moved with the row's numbers as sent (never the odometry,
    99.9), a localize drops the waiting turn, and so does an at a map call states; a refused row writes nothing."""
    env, trip, _ = an_env(tmp_path, executor=Executor(walks=[1.249, 2.0, 3.0]))
    step(env, [{"turn": 30}])
    step(env, [{"walk": 1.25}])
    step(env, [{"turn": 40}, {"localize": GATE}, {"walk": 2}])
    step(env, [{"turn": 50}])
    map_call(env, [{"at": {"node": "gate"}}])
    step(env, [{"walk": 3}])
    step(env, [{"walk": 3}, {"walk": 0}])                      # refused whole: nothing runs, nothing written
    moved = [(w, a) for w, op, a, _ in logged(tmp_path) if op == "moved"]
    assert moved == [("harness", {"turn_deg": 32, "walked_m": 1.2}), ("harness", {"turn_deg": 0, "walked_m": 2}),
                     ("harness", {"turn_deg": 0, "walked_m": 3})]


def test_the_line_after_a_step_is_the_core_s_words_and_says_the_metres_reported_since(tmp_path, graph_open):
    """Before any at: NO_AT. After a localize, one line: LAST_AT and HERE_NOT_WALKED, then after a walk HERE_WALKED of the metres shown;
    after a walk cut short (no metres): HERE_WALKED_UNKNOWN. Each is the last part of the step's result, on map_text, its sha256 on
    the step's event row, kept whole in answers.jsonl."""
    env, trip, graph = an_env(tmp_path, executor=Executor(walks=[1.249]))
    parts = step(env, [{"turn": 30}])
    assert parts[-1] == "You have not said where you are on your map yet." == W.NO_AT
    trip.calls = 2
    parts = step(env, [{"localize": YARD}])
    assert parts[-1] == "You last said you are at yard (stop 2). Since then the step tool has reported no walk."
    parts = step(env, [{"walk": 1.25}])
    assert parts[-1] == "You last said you are at yard (stop 2). Since then the step tool has reported 1.2 m walked."
    graph.row("walk", 3, {"walk": 3}, index=0, stop=2, ref="event:1", ran=False)      # a walk cut short: no metres
    assert graph.line() == ("You last said you are at yard (stop 2). Since then a step did not report its metres, so how far you have "
                            "walked is not known.")
    rows = [r for r in events(tmp_path, EVENT_KIND)]
    kept = [a for a in answers(tmp_path) if a["tool"] == "step"]
    assert [a["text"] for a in kept] == [W.NO_AT, "You last said you are at yard (stop 2). Since then the step tool has reported no walk.",
                                         "You last said you are at yard (stop 2). Since then the step tool has reported 1.2 m walked."]
    assert [r["data"]["text_sha256"] for r in rows] == [hashlib.sha256(a["text"].encode()).hexdigest() for a in kept]
    assert rows[0]["data"]["entries"] == [] and rows[1]["data"]["entries"] == [1]


def test_a_far_point_says_its_distance_through_the_verb_in_the_at_s_answer_here_and_the_line_after_a_step(tmp_path, graph_open):
    """G4, through the real map.py and the verb: a localize of a point far from everything, then the line after the step,
    says how far the point is from where the map put it (whole pixels); a map at of a far point says it in its answer and
    here repeats it; a point within node_radius_px is there, as before (control). Each text is kept whole in answers.jsonl."""
    env, trip, _ = an_env(tmp_path, executor=Executor(walks=[1.0]))
    far = " The point [1, 1] you gave is 411 pixels from gate on your map."
    trip.calls = 1
    parts = step(env, [{"localize": [1, 1]}])
    assert parts[-1] == "You last said you are at gate (stop 1)." + far + " Since then the step tool has reported no walk."
    trip.calls = 2
    parts = step(env, [{"walk": 1}])
    assert parts[-1] == "You last said you are at gate (stop 1)." + far + " Since then the step tool has reported 1 m walked."
    trip.calls = 3
    parts = step(env, [{"localize": [100, 384]}])                                   # control: at the radius, there
    assert parts[-1] == "You last said you are at gate (stop 3). Since then the step tool has reported no walk."
    trip.calls = 4
    assert map_call(env, [{"at": {"point": [300, 600]}}]) == [
        "You say you are on way w1, at 0.5 of the way from gate to yard. The point [300, 600] you gave is 200 pixels from way w1 "
        "on your map.\n"]
    trip.calls = 5
    (here,) = map_call(env, None, {"here": True})
    assert here.startswith("You say you are on way w1, at 0.5 of the way from gate to yard, since stop 4. The point [300, 600] you "
                           "gave is 200 pixels from way w1 on your map.\n")
    trip.calls = 6
    assert map_call(env, [{"at": {"point": [1, 1]}}]) == ["You say you are at: gate." + far + "\n"]
    assert map_call(env, [{"at": {"point": [100, 384]}}]) == ["You say you are at: gate. (The point [100, 384] is there on your map.)\n"]
    kept = [a["text"] for a in answers(tmp_path)]
    assert sum(far in text for text in kept) == 3 and sum("200 pixels from way w1" in text for text in kept) == 2


@pytest.mark.parametrize("value", [
    {"ran": 0, "asked": 1, "results": [], "walked_total_m": 0, "episode_over": False},
    {"ran": 1, "asked": 2, "results": [{"turn": 90, "turned_deg": 92}], "walked_total_m": 0, "episode_over": False, "error": "lost"},
    {"ran": 1, "asked": 1, "results": [{"declare_arrival": "here"}], "walked_total_m": 0, "episode_over": True},
])
def test_no_line_without_a_row_run_after_an_error_or_once_the_episode_is_over(tmp_path, graph_open, value):
    env, _, _ = an_env(tmp_path)
    seq = env.called("step", {"actions": []})["seq"]
    assert env.answered(seq=seq, tool="step", text=json.dumps(value), value=value) == {}
    control = {"ran": 1, "asked": 1, "results": [{"turn": 90, "turned_deg": 92}], "walked_total_m": 0, "episode_over": False}
    seq = env.called("step", {"actions": []})["seq"]
    assert env.answered(seq=seq, tool="step", text=json.dumps(control), value=control) == {"map_now": W.NO_AT}


def test_a_step_that_wrote_entries_and_sent_no_line_still_gets_its_row(tmp_path, graph_open):
    """A step whose walk wrote a moved and which then failed (its result holds an error): no line is sent, and its
    mip_nav.working_graph row names the entry, with no text."""
    env, trip, _ = an_env(tmp_path, executor=Executor(walks=[1.0]))
    map_call(env, [{"at": {"node": "yard"}}])
    parts = step(env, [{"walk": 1}, {"turn": 30}], fail_at=1)
    assert len(parts) == 1 and json.loads(parts[0])["error"]
    row = events(tmp_path, EVENT_KIND)[-1]
    assert row["data"] == {"entries": [2], "refused": [], "question": None, "text_sha256": None}
    assert row["cause"] == [e["seq"] for e in events(tmp_path, "tool_call")][-1]


def test_no_line_on_a_refused_step_on_a_map_call_or_without_the_owned_map(tmp_path, graph_open):
    env, _, _ = an_env(tmp_path)
    assert step(env, [{"walk": -1}])[1:] == []
    assert map_call(env, [{"at": {"node": "gate"}}])[0].startswith("You say you are at: gate.")
    off, _, _ = an_env(tmp_path / "off", on=False)
    assert step(off, [{"turn": 30}])[1:] == [] and not (tmp_path / "off" / "working_graph").exists()


def test_a_graph_run_offers_none_of_the_three_marks_and_its_step_refuses_one_with_the_shapes_line(tmp_path, graph_open):
    """step_actions_in adds the frozen map's three marks only for on; MipNavTrip refuses them with graph; the env, given a graph run's
    offered actions, refuses a mark_way with the shapes line, as any action not offered."""
    assert not set(cli.step_actions_in({"working_map": "graph"})) & set(T.WORKING_MAP_ACTIONS)
    assert set(T.WORKING_MAP_ACTIONS) <= set(cli.step_actions_in({"working_map": "on"}))
    env, _, _ = an_env(tmp_path)
    (text,) = step(env, [{"mark_way": ["w1", "blocked"]}])
    assert text.startswith('actions[0]: must be {"walk": m}, {"turn": d}, {"localize": [x, y]}')
    with pytest.raises(ValueError, match="exactly when working_map is on"):
        a_trip(tmp_path / "marks", step_actions=("localize", "mark_way", "mark_place", "remark"))


# -- the records ----------------------------------------------------------------------------------------------------------------------
def test_the_log_reads_back_under_the_record_and_replays_to_the_state_and_a_killed_trip_s_log_reads_as_of_its_last_write(tmp_path,
                                                                                                                       graph_open):
    """After each call the log is whole on disk (a killed trip's reads with read_log as of its last call, no torn line); at the close
    state.json is the replay; result.json's record names the log's sha256 and its number of entries, which read_log takes, and a log
    one entry short is refused against them (control: the true record reads)."""
    env, trip, graph = an_env(tmp_path, executor=Executor(walks=[2.0]))
    map_call(env, [{"at": {"node": "gate"}}, RULE], {"way_to": "hall"})
    data = (tmp_path / "working_graph" / LOG_FILE).read_bytes()
    assert data.endswith(b"\n") and len(read_log(base(), data).entries) == 3            # the trip killed here: it reads
    trip.calls = 2
    step(env, [{"walk": 2}])
    map_call(env, [{"judge": {"on": "w3", "for_me": "no"}}])
    graph.close()
    data = (tmp_path / "working_graph" / LOG_FILE).read_bytes()
    record = graph.record()
    read = read_log(base(), data, record_sha256=record["log_sha256"], record_entries=record["log_entries"])
    assert (tmp_path / "working_graph" / STATE_FILE).read_bytes() == state_bytes(replay(base(), read.entries))
    short = data[: data[:-1].rfind(b"\n") + 1]
    with pytest.raises(Exception, match="the log's number of entries is 4, and the run's record keeps 5"):
        read_log(base(), short, record_entries=record["log_entries"])
    assert record["statements"] == {"agent": {"at": 1, "judge": 1, "rule": 1}, "harness": {"moved": 1}}
    assert record["questions"] == {"way_to": 1} and record["refused"] == {} and record["calls"] == 2 and record["lines"] == 1
    assert record["words_sha256"] == words_sha256() and record["map_words_sha256"] == T.map_words_sha256()
    assert record["parameters"] == WorkingGraph.start(base()).parameters.to_json() and record["picture"] == list(PICTURE)
    folder = tmp_path / "working_graph"
    assert record["refusals_count"] == 0 and record["refusals_sha256"] == hashlib.sha256((folder / REFUSALS_FILE).read_bytes()).hexdigest()
    assert record["answers_sha256"] == hashlib.sha256((folder / ANSWERS_FILE).read_bytes()).hexdigest()
    assert record["model_words_sha256"] == T.graph_model_words_sha256()


def test_answers_read_back_strictly_and_a_truncated_file_s_torn_last_line_is_named(tmp_path, graph_open):
    """read_answers: the header, then one answer {ref, stop, text, tool} a line, as sent. A file cut inside its last line (what a
    trip killed while it appended one leaves; no process is killed here) reads back less that line, saying so; a line of another
    shape, or no JSON, is refused by its number. Control: the whole file reads with no torn line."""
    from mip_nav.trip_graph import TORN_ANSWER, read_answers
    env, _, graph = an_env(tmp_path)
    sent = [map_call(env, [{"at": {"node": "gate"}}])[0], map_call(env, None, {"here": True})[0]]
    graph.close()
    data = (tmp_path / "working_graph" / ANSWERS_FILE).read_bytes()
    rows, torn = read_answers(base(), data)
    assert [r["text"] for r in rows] == sent and torn is None
    rows, torn = read_answers(base(), data[:-25])                # killed mid-append of the last line
    assert [r["text"] for r in rows] == sent[:1] and torn == TORN_ANSWER.format(lines=1)
    with pytest.raises(ValueError, match="line 2 of answers.jsonl is not one answer"):
        read_answers(base(), data.replace(b'"tool":"map"', b'"tool":"map","x":1', 1))
    with pytest.raises(ValueError, match="line 2 of answers.jsonl is not JSON"):
        read_answers(base(), data.replace(b'{"ref"', b'{{"ref"', 1))
    assert not list((tmp_path / "working_graph").glob(".*.tmp"))


def test_the_map_words_hash_moves_with_each_of_the_tool_s_own_words(monkeypatch):
    """map_words_sha256 covers every word of MAP_WORDS (the core's words have words_sha256): each changed alone moves it."""
    before = T.map_words_sha256()
    for name in T.MAP_WORDS:
        value = getattr(T, name)
        monkeypatch.setattr(T, name, value + 1 if isinstance(value, int) else {**value, "x": 1} if isinstance(value, dict)
                            else value + " ")
        assert T.map_words_sha256() != before, name
        monkeypatch.setattr(T, name, value)
    assert T.map_words_sha256() == before


# -- the approved words, held against the text written out here -----------------------------------------------------------------------
# P31 section 7 (page version 47, "words approved" 11 Nov 2026), HTML-unescaped
APPROVED_DESCRIPTION = (
    'Your own map: the reading of the map you were sent, which you keep correct as you travel. Ask it the way to a place: it keeps '
    'to what you have told it. It does not move the robot. One call: {"do": [statements], "ask": question}; either may be left out. '
    'Statements run in order and each is accepted or refused on its own; the answer says what changed. {"at": {"node": id}} (or '
    '{"way": id, "fraction": f}, or {"point": [x, y]}) = where you are. {"add": {"way": [id, id]}} (or {"node": [x, y], "name": '
    '"..."}, or {"region": [ids], "name": "..."}) = something the map lacks. {"move": {"node": id, "point": [x, y]}} = a place drawn '
    'in the wrong spot. {"set": {"on": id, "name": "kind", "value": "stairs", "known": "seen"}} = a fact ("known": map, seen, tried '
    'or guess; value null takes it off). {"judge": {"on": id, "for_me": "no", "why": "..."}} = whether this robot can use it (yes, '
    'no, unknown). {"retire": {"on": id}} = not there ("back": true restores it). {"rule": {"avoid": {"kind": "stairs"}, "why": '
    '"..."}} = avoid everything that has a fact ({"drop": ...} ends it). Ask {"here": true}: where you said you are, the metres '
    'walked since, the ways out. Ask {"way_to": "<node or place>"}: a way there that leaves out what you judged no and what your rules '
    'avoid.')
# The second fix pass's sentence on how added ids are made (NOT approved; it goes to the owner), after "lacks." of the page's
IDS_SENTENCE = ("An added node or way is named x1, x2, and so on in order, a region g1, g2 (an id your map already has is "
                "skipped); the answer names it.")
# G3's fix pass (NOT approved; for the owner): the edges are the ways, after "you were sent"; a point is pixels, at the first point
EDGES_CLAUSE = " (its edges are your ways, by the same ids)"
PIXELS_CLAUSE = " (pixels of your map picture, as localize takes them)"
DESCRIPTION = (APPROVED_DESCRIPTION.replace("the map lacks. ", "the map lacks. " + IDS_SENTENCE + " ")
               .replace("the map you were sent,", "the map you were sent" + EDGES_CLAUSE + ",")
               .replace('{"point": [x, y]})', '{"point": [x, y]}' + PIXELS_CLAUSE + ")", 1))
CLIENT_SCHEMA = ('{"type":"object","properties":{"do":{"default":null,"title":"Do"},"ask":{"default":null,"title":"Ask"}},'
                 '"title":"mapArguments"}')         # as the Claude CLI sent it (the closing check's wire body)
APPROVED_TOOL_LINE = ("- map(do, ask): your own map of this place. You correct it as you travel and ask it the way; it keeps to what "
                      "you have told it.")
APPROVED_STEP_CLAUSE = "then whether the episode is over, then where you last said you are on your map."
APPROVED_LINES = ("You last said you are at yard (stop 2). Since then the step tool has reported 14.2 m walked.",
                  "You have not said where you are on your map yet.")
# working_graph_words after the G2 fix passes (bd3d2142's was cbc89ec2...: every word the core sends moved into it, five
# refusals' echoes rendered by given_text; the second pass: the shapes and the two lists whole, e1f5758f... before it; G3's fix
# pass: POINT_FRACTIONS and SEED_ID_LONG, 1b2f3680... before it; G4: POINT_AWAY_NODE and POINT_AWAY_WAY, a4b20f0c... before it)
CORE_WORDS_SHA256 = "a7f959b1406027d8e34019c4b5a010ea30d31250789a5ee487d3440382b37cad"
# tools.graph_model_words() (G4: the core's two new entries, POINT_AWAY_NODE and POINT_AWAY_WAY, 8aad92ba... before it; G3's fix
# pass: the description's two clauses and the core's two new entries, 681756ca... before that)
MODEL_WORDS_SHA256 = "d5c6d91c23e7448bbf0f23d602921f75d864af45c3c8211a2c2169a6d66d2ad8"


def test_the_words_a_model_reads_are_the_approved_ones():
    """The tool's name, its description (the page's 1262 characters, and the second fix pass's sentence on ids, NEW, after
    "lacks."), the briefing's tool line, step's clause and the line after a step, each against the page's text written out here;
    the core's words (their sha256); the two forms of the line as the trip makes them, on the page's own example (at yard, stop 2,
    14.2 m)."""
    assert T.MAP == "map" and len(APPROVED_DESCRIPTION) == 1262 and T.MAP_DESCRIPTION == DESCRIPTION
    assert T.MAP_DESCRIPTION_ADDED == IDS_SENTENCE
    assert T.MAP_DESCRIPTION_EDGES == EDGES_CLAUSE and T.MAP_DESCRIPTION_PIXELS == PIXELS_CLAUSE
    assert T.MAP_DESCRIPTION.count(EDGES_CLAUSE) == T.MAP_DESCRIPTION.count(PIXELS_CLAUSE) == 1
    assert T.MAP_BRIEFING_LINE == APPROVED_TOOL_LINE
    assert T.MAP_STEP_CLAUSE == ", then where you last said you are on your map"         # the page's clause, before its full stop
    assert words_sha256() == CORE_WORDS_SHA256
    graph = WorkingGraph.start(base()).call([{"at": {"node": "yard"}}], stop=2, ref="event:1").graph
    graph = graph.call([{"moved": {"turn_deg": 0, "walked_m": 14.2}}], stop=3, ref="event:2", writer="harness").graph
    trip_graph = SimpleNamespace(state=graph.state)
    assert TripGraph.line(trip_graph) == APPROVED_LINES[0]
    assert TripGraph.line(SimpleNamespace(state=WorkingGraph.start(base()).state)) == APPROVED_LINES[1]


def test_the_list_of_every_word_a_graph_run_sends_is_pinned_and_holds_the_tool_as_the_client_shows_it():
    """tools.graph_model_words: the tool's name as the client shows it (client_text's prefix and the tool's name), its
    description, its schema as the wire test pins it, the briefing line, step's clause, the call refusal, MIP's words of the end,
    then every entry of the core's words module; its sha256 pinned (a change of any word moves it)."""
    from mip_nav import client_text as ct
    from mip_nav.trip import MIP_CODE
    if str(MIP_CODE) not in sys.path:
        sys.path.insert(0, str(MIP_CODE))
    from mip.tools.map2world.inside import OVER as MIP_OVER
    triples = T.graph_model_words()
    pairs = {name: text for name, text, _ in triples}
    assert pairs["MAP_CLIENT_NAME"] == ct.TOOL_PREFIX + T.MAP and pairs["MAP_OVER"] == MIP_OVER
    assert pairs["MAP_DESCRIPTION"] == DESCRIPTION and pairs["MAP_CALL_REFUSAL"] == CALL_REFUSAL
    assert pairs["MAP_SCHEMA"] == CLIENT_SCHEMA and pairs["DIRECTIONS[1]"] == "up and right"      # the client's bytes
    assert "GIVEN_MOST" not in {n for n, _, r in triples if r == T.READ_BY_MODEL}
    assert pairs["REFUSALS.NOTHING_HERE"] == W.REFUSALS["NOTHING_HERE"] and pairs["KINDS.region"] == "region"
    core_entries = sum(len(v) if isinstance(v, (dict, tuple, list)) else 1 for v in (getattr(W, n) for n in W.WORDS))
    assert len(pairs) == 7 + core_entries
    assert T.graph_model_words_sha256() == MODEL_WORDS_SHA256


def test_step_s_closing_sentence_gains_the_approved_clause_and_only_with_graph(graph_open):
    after = T.step_parts(20, 3, ("localize",), (1600, 800), graph=True)[1]
    assert "then whether the episode is over, then where you last said you are on your map. The camera views change" in after
    assert T.step_parts(20, 3, ("localize",), (1600, 800))[1] == after.replace(T.MAP_STEP_CLAUSE, "")
    with pytest.raises(ValueError, match="not offered together"):
        T.step_parts(20, 3, ("localize", *T.WORKING_MAP_ACTIONS), (1600, 800), graph=True)


# -- the gate, closed, on every path ------------------------------------------------------------------------------------------------------
GRAPH = {"map_text": "list", "working_map": "graph"}
GRAPH_PARSE = {"map_text": "parse", "working_map": "graph"}      # G3: the owned map on the main row's reading


def check(options, capsys):
    """The plan's check of these options (``describe --check-options``): its status and its message."""
    status = cli.main(["describe", "--check-options", json.dumps(options)])
    err = capsys.readouterr().err
    return status, json.loads(err)["message"] if status == 2 else err


def a_trip(folder, topology_bytes=None, **kwargs):
    """A graph trip on the YARD reading (``topology_bytes``: another reading) and a map picture of PICTURE's size, not run."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    map_path = folder / "map.png"
    Image.new("RGB", PICTURE, (240, 236, 220)).save(map_path)
    topology = folder / "topology.json"
    topology.write_bytes(yard_reading() if topology_bytes is None else topology_bytes)
    options = {"map_path": map_path, "map_topology": topology, "map_text": "list", "working_graph": True, "step_actions": WITH,
               **kwargs}
    if options["map_path"] is None or options.get("map_blank") or options["map_text"] not in ("list", "list_xy", "parse"):
        options["map_topology"] = None
    return MipNavTrip(request="Go to the hall", seat=Seat(backend="claude", model="claude-opus-5-5", effort="xhigh"), executor=None,
                      trip_dir=folder / "trip", arrival_m=3.0, **options)


def test_switched_off_every_path_refuses_graph_by_its_gate(tmp_path, monkeypatch, capsys):
    """WORKING_GRAPH_WORDS_APPROVED turned off (a function's patch, as before fw-36): the plan's check, MipNavTrip, model_offer_problems
    (so trip_start_data and the offered schemas), step's text, the trip's overrides, the verb (the trip ends) and the line (a close
    error, none sent) each refuse by the gate's words. The list's gate comes first when it is closed too. Control: off and on pass the
    plan's check."""
    monkeypatch.setattr(T, "WORKING_GRAPH_WORDS_APPROVED", False)
    assert T.WORKING_GRAPH_WORDS_APPROVED is False and T.working_graph_offer_problems() == [T.WORKING_GRAPH_GATE]
    assert "fw-36" in T.WORKING_GRAPH_GATE and "WORKING_GRAPH_WORDS_APPROVED is False" in T.WORKING_GRAPH_GATE
    gate = T.WORKING_GRAPH_GATE
    status, err = check(GRAPH, capsys)
    assert status == 2 and f"working_map graph: {gate}" in err
    assert check({"working_map": "off"}, capsys)[0] == 0 and check({"map_text": "list", "working_map": "on"}, capsys)[0] == 0
    with pytest.raises(Refused, match="working_map graph: the owned map's words"):
        a_trip(tmp_path / "t")
    assert not (tmp_path / "t" / "trip").exists()
    assert T.model_offer_problems(["observe", "step", "map"]) == [gate] and T.model_offer_problems(["observe", "step"]) == []
    with pytest.raises(ValueError, match="the owned map's words"):
        trip_start_data(harness="mip_nav", setting="U", roles={}, tools={"navigator": ("observe", "step", "map")},
                        prompt_dir=tmp_path, version="0")
    with pytest.raises(ValueError, match="the owned map's words"):
        T.step_parts(20, 3, (), None, graph=True)
    with pytest.raises(ValueError, match="the owned map's words"):
        mip_nav.trip.map_tool_overrides()
    env, _, graph = an_env(tmp_path / "env")
    env.called("map", {})
    assert env.map_call(do=[]) == {"over": True} and "the owned map's words" in str(env.ended)
    env2, _, graph2 = an_env(tmp_path / "env2")
    assert step(env2, [{"turn": 30}])[1:] == [] and "no line sent after a step" in graph2.errors[0]["message"]
    monkeypatch.setattr(T, "WORKING_MAP_WORDS_APPROVED", False)
    status, err = check(GRAPH, capsys)
    assert status == 2 and T.WORKING_MAP_GATE in err and gate not in err
    # the gate first: a graph run that also breaks a need is refused in the gate's words (G3 fix pass: the reading text, a shown map)
    monkeypatch.setattr(T, "WORKING_MAP_WORDS_APPROVED", True)
    for options in ({"working_map": "graph", "map_text": "none"}, {"working_map": "graph", "map_condition": "blank"},
                    {"working_map": "graph", "map_condition": "withheld", "map_text": "none"}):
        status, err = check(options, capsys)
        assert status == 2 and err.startswith(f"working_map graph: {gate}"), options
    for name, kwargs in (("blank", {"map_text": "parse", "map_blank": True}), ("none", {"map_text": "none"}),
                         ("withheld", {"map_text": "parse", "map_path": None})):
        with pytest.raises(Refused) as refused:
            a_trip(tmp_path / f"first_{name}", **kwargs)
        assert str(refused.value).startswith(f"working_map graph: {gate}"), name
        assert not (tmp_path / f"first_{name}" / "trip").exists()
    # G3: graph on the main row's reading (map_text parse) is refused by the owned map's gate alone, on every path, list's gate open or not
    for list_gate in (False, True):
        monkeypatch.setattr(T, "WORKING_MAP_WORDS_APPROVED", list_gate)
        status, err = check(GRAPH_PARSE, capsys)
        assert status == 2 and f"working_map graph: {gate}" in err and T.WORKING_MAP_GATE not in err, list_gate
        with pytest.raises(Refused, match="working_map graph: the owned map's words"):
            a_trip(tmp_path / f"p{list_gate}", map_text="parse")
        assert not (tmp_path / f"p{list_gate}" / "trip").exists()
    set_keys(monkeypatch, cli.CONTRACT)
    trips, connects = [], []
    captured(monkeypatch, trips, connects)
    (tmp_path / "nav").mkdir()
    assert cli.main(argv(tmp_path / "nav") + ["--working-map", "graph"]) == 2
    assert f"working_map graph: {gate}" in capsys.readouterr().err
    assert not trips and not connects and not (tmp_path / "nav" / "trip").exists()
    monkeypatch.setattr(T, "WORKING_GRAPH_WORDS_APPROVED", True)        # control: the same command passes with the gate open
    (tmp_path / "nav2").mkdir()
    assert cli.main(argv(tmp_path / "nav2") + ["--working-map", "graph"]) == 0 and len(trips) == 1


def test_by_default_every_path_admits_graph_on_parse_and_on_a_list(tmp_path, monkeypatch, capsys):
    """With no patch (the switch as the code sets it, the owner's yes for test rows, docs/DECISIONS.md fw-36): the plan's check admits
    graph on parse and on list and list_xy, the runner's plan (make_spec, the check in a process of its own, which no patch reaches)
    plans each as a row of its own, MipNavTrip makes the trip, model_offer_problems, trip_start_data, step's clause and the overrides
    take the map tool, and navigate hands the trip graph. The defaults do not move (working_map off, map_text parse), and a need still
    refuses by name (no localize). Control: a run that asks for no graph is planned with no row label."""
    from mapnav_runner import episode, machine
    from graph_fixture import pin_design_contract
    pin = pin_design_contract()
    assert T.WORKING_GRAPH_WORDS_APPROVED is True and T.working_graph_offer_problems() == []
    assert cli.WORKING_MAP_OPTION.values[0] == "off" and cli.MAP_TEXT.values[0] == "parse"
    for options in (GRAPH_PARSE, GRAPH, {**GRAPH, "map_text": "list_xy"}, {"working_map": "graph"}):
        assert check(options, capsys)[0] == 0, options
    status, err = check({**GRAPH_PARSE, "localize": "no"}, capsys)
    assert status == 2 and mip_nav.trip.WORKING_GRAPH_NEED_LOCALIZE in err
    plain = episode.make_spec("mip_nav", pin.EPISODE, machine.Machine(), models=pin.named("mip_nav"), options={})
    assert plain.options["working_map"] == "off" and plain.options["map_text"] == "parse" and episode.row_label(plain) is None
    for options in (GRAPH_PARSE, GRAPH):
        spec = episode.make_spec("mip_nav", pin.EPISODE, machine.Machine(), models=pin.named("mip_nav"), options=options)
        assert {name: spec.options[name] for name in options} == options
        assert "working_map=graph" in episode.row_label(spec), options
    with pytest.raises(ValueError, match="it needs localize=yes"):
        episode.make_spec("mip_nav", pin.EPISODE, machine.Machine(), models=pin.named("mip_nav"), options={**GRAPH_PARSE, "localize": "no"})
    for name, map_text in (("parse", "parse"), ("list", "list")):
        trip = a_trip(tmp_path / name, map_text=map_text)
        assert trip.working_graph and trip.working_option == "graph" and trip.tools == ("observe", "step", "map"), name
    assert T.model_offer_problems(["observe", "step", "map"]) == []
    trip_start_data(harness="mip_nav", setting="U", roles={}, tools={"navigator": ("observe", "step", "map")}, prompt_dir=tmp_path,
                    version="0")
    assert T.MAP_STEP_CLAUSE in "".join(T.step_parts(20, 3, (), None, graph=True))
    assert mip_nav.trip.map_tool_overrides()
    set_keys(monkeypatch, cli.CONTRACT)
    trips, connects = [], []
    captured(monkeypatch, trips, connects)
    (tmp_path / "nav").mkdir()
    assert cli.main(argv(tmp_path / "nav") + ["--working-map", "graph"]) == 0 and len(trips) == 1
    assert trips[-1]["working_graph"] is True and trips[-1]["map_text"] == "parse"


@pytest.mark.parametrize("change, words", [
    ({"map_text": "none"}, mip_nav.trip.WORKING_GRAPH_NEED_READING),
    ({"map_text": "parse", "map_condition": "blank"}, mip_nav.trip.WORKING_GRAPH_NEED_SHOWN),
    ({"map_text": "none", "map_condition": "blank"}, mip_nav.trip.WORKING_GRAPH_NEED_READING),     # the reading text before a shown map
    ({"map_text": "parse", "map_condition": "withheld", "localize": "no"}, mip_nav.trip.WORKING_GRAPH_NEED_SHOWN),
    ({"map_text": "parse", "localize": "no"}, mip_nav.trip.WORKING_GRAPH_NEED_LOCALIZE),
    ({"localize": "no"}, mip_nav.trip.WORKING_GRAPH_NEED_LOCALIZE),
    ({"cell": "map2world_free_jev"}, "cell map2world_free_jev serves observe:jev"),
    ({"cell": "map2world_free_tool"}, "cell map2world_free_tool serves observe:signs, step:go_to"),
])
def test_the_plan_s_check_refuses_graph_by_name(graph_open, capsys, change, words):
    """Control: graph with a list or with parse (G3: the main row's reading), a shown map, localize and a free cell with no tool of its
    own passes; each need by its words, the reading text first, then the shown map, then localize."""
    assert check({**GRAPH, "cell": "map2world_free_walk"}, capsys)[0] == 0
    assert check({**GRAPH_PARSE, "cell": "map2world_free_walk"}, capsys)[0] == 0
    assert check({"working_map": "graph"}, capsys)[0] == 0                 # parse is the default
    status, err = check({**GRAPH, **change}, capsys)
    assert status == 2 and words in err and "working_map graph keeps the agent's own map" in err


def test_the_trip_refuses_graph_by_name_in_the_gate_s_order_and_keeps_the_base_of_its_list(tmp_path, graph_open):
    """Control: a graph trip keeps its list's base and is offered observe, step and map. Each refusal by name before any record; the
    order: the graph's gate, then a reading text (G3: parse, list or list_xy; none refused), a shown map, localize, the oracle level,
    the cell (two needs broken at once: the first named)."""
    trip = a_trip(tmp_path / "ok")
    assert trip.working_graph and not trip.working_map and trip.working_option == "graph"
    assert trip.map_base.picture == mip_nav.trip.map_sent_picture(tmp_path / "ok" / "map.png") == (1517, 758)
    assert trip.tools == ("observe", "step", "map") and "tool_result:map" in trip.sees
    for name, kwargs, words in (
            ("none", {"map_text": "none", "step_actions": ()}, mip_nav.trip.WORKING_GRAPH_NEED_READING),
            ("blank", {"map_text": "parse", "map_blank": True, "step_actions": ()}, mip_nav.trip.WORKING_GRAPH_NEED_SHOWN),
            ("none_blank", {"map_text": "none", "map_blank": True, "step_actions": ()}, mip_nav.trip.WORKING_GRAPH_NEED_READING),
            ("withheld", {"map_text": "parse", "map_path": None, "step_actions": ()}, mip_nav.trip.WORKING_GRAPH_NEED_SHOWN),
            ("noloc", {"step_actions": ("declare_unreachable",), "oracle": object()}, mip_nav.trip.WORKING_GRAPH_NEED_LOCALIZE),
            ("oracle", {"oracle": object(), "cell": "map2world_free_jev"}, mip_nav.trip.WORKING_GRAPH_ORACLE),
            ("cell", {"cell": "map2world_free_jev"}, "cell map2world_free_jev serves observe:jev")):
        with pytest.raises(Refused) as refused:
            a_trip(tmp_path / name, **kwargs)
        assert words in str(refused.value), name
        assert not (tmp_path / name / "trip").exists()
    with pytest.raises(ValueError, match="not both"):
        a_trip(tmp_path / "both", working_map=True)
    assert a_trip(tmp_path / "off", working_graph=False, map_text="parse").working_option == "off"
    with pytest.raises(ValueError, match="offered by working_graph alone"):     # no raw override offers it to another run
        a_trip(tmp_path / "raw", working_graph=False, map_text="parse", overrides=["agent.tools.use=[map2world.map]"])


def test_navigate_refuses_graph_at_the_oracle_level_and_hands_the_trip_the_value(tmp_path, monkeypatch, capsys, graph_open):
    """The runner's plan cannot see the setting; navigate can: refused there with the graph's words, nothing written. Control: setting
    K hands the trip working_map graph, the base, and the navigator's declaration with tool_result:map."""
    set_keys(monkeypatch, cli.CONTRACT)
    trips, connects = [], []
    captured(monkeypatch, trips, connects)
    (tmp_path / "k").mkdir()
    assert cli.main(argv(tmp_path / "k") + ["--map-text", "list", "--working-map", "graph"]) == 0
    handed = trips[-1]
    assert handed["working_graph"] is True and handed["working_map"] is False and handed["map_base"] is not None and "tool_result:map" in handed["sees"]
    assert handed["step_actions"] == ("localize", "declare_unreachable")
    (tmp_path / "o").mkdir()
    args = argv(tmp_path / "o")
    at_pose = args.index("--start-pose-map")
    del args[at_pose:at_pose + 2]
    socket = tmp_path / "relay.sock"
    socket.write_text("")
    told = len(trips), len(connects)
    assert cli.main(args + ["--oracle-socket", str(socket), "--oracle-row", "oracle-pose", "--map-text", "list",
                            "--working-map", "graph"]) == 2         # the socket names its row (O105)
    assert mip_nav.trip.WORKING_GRAPH_ORACLE in capsys.readouterr().err
    assert (len(trips), len(connects)) == told and not (tmp_path / "o" / "trip").exists()


def test_a_graph_run_s_overrides_offer_the_map_tool_before_observe_and_step_with_its_description(graph_open):
    """The two overrides: the cell's tools with map first (the order the Claude CLI sends them in), and the description as the prompts group's tools.map.text (++: the group
    holds observe and step alone), spelled as Hydra reads a quoted string."""
    use, text = mip_nav.trip.map_tool_overrides()
    assert use == "agent.tools.use=[map2world.map,map2world.observe,map2world.step]"
    assert text == "++prompts.tools.map.text=" + mip_nav.trip.quoted(DESCRIPTION)


def test_a_graph_run_is_a_row_of_its_own_and_localizing(monkeypatch):
    """Once the harness's check lets it through (stubbed): the row label names working_map=graph beside the list, and the runner
    treats the run as a localizing one (as a localize run: the start check not applicable with its own reason)."""
    from mapnav_runner import designs, episode, machine
    from graph_fixture import pin_design_contract
    pin = pin_design_contract()
    monkeypatch.setattr(designs.Design, "resolve_options", lambda self, given: {**{o.name: o.values[0] for o in self.options}, **given})
    spec = episode.make_spec("mip_nav", pin.EPISODE, machine.Machine(), models=pin.named("mip_nav"), options=GRAPH)
    assert "working_map=graph" in episode.row_label(spec)
    design = designs.get("mip_nav")
    assert design.localizing_in({**GRAPH, "localize": "no"}) and design.localization_free


def test_a_contract_that_adds_a_map_made_tool_by_a_value_it_does_not_declare_localizing_is_refused():
    """option_tools: a map-made tool (MAP_TOOLS) added by a localization-free harness for a value outside its localizing is refused, by
    the contract and by the runner; control: mip_nav's own declaration passes both."""
    from dataclasses import replace
    from mapnav_agent.config import option_tools_problems
    options = [o.as_dict() for o in cli.CONTRACT.options]
    assert option_tools_problems(cli.CONTRACT.option_tools, options, {"navigator"}, localizing=cli.CONTRACT.localizing,
                                 localization_free=True) == []
    problems = option_tools_problems(cli.CONTRACT.option_tools, options, {"navigator"}, localizing={"localize": ("yes",)},
                                     localization_free=True)
    assert problems == ["working_map=graph offers 'navigator' ['map'], made from the map, and is not one of its localizing values: "
                        "such a run names places on the map"]
    with pytest.raises(ValueError, match="its option_tools: working_map=graph offers 'navigator'"):
        replace(cli.CONTRACT, localizing={"localize": ("yes",)})
    from mapnav_runner import designs
    real = designs.get("mip_nav").contract
    assert designs.get("mip_nav").localization_free is True

    class Declared(designs.Design):
        @property
        def contract(self):
            return {**real, "localizing": {"localize": ["yes"]}}
    with pytest.raises(ValueError, match="working_map=graph offers 'navigator'"):
        Declared("mip_nav").localization_free


# -- the briefings of a graph run (G2b): new variant files, each pinned ------------------------------------------------------------------
@pytest.mark.parametrize("name", ["map2world_u_graph", "map2world_k_graph", "map2world_u_graph.card_go2_harness"])
def test_the_owned_map_s_briefings_are_pinned(graph_open, name):
    """Each briefing a graph run can read (U, K, U told the card; a graph run shows the map and is no oracle level), as MIP renders it
    with the trip's overrides, is its golden byte for byte."""
    from golden_words import GOLDEN, GRAPH_GOLDENS, VARIANTS, rendered
    variant, card_id = GRAPH_GOLDENS[name]
    assert rendered(variant, VARIANTS[variant], card_id=card_id, graph=True) == (GOLDEN / f"{name}.json").read_text(), \
        "a re-pin is deliberate: golden_words.py --repin"


@pytest.mark.parametrize("name", ["map2world_u_graph", "map2world_k_graph", "map2world_u_graph.card_go2_harness"])
def test_a_graph_briefing_is_its_setting_s_but_for_the_map_line_step_s_clause_and_the_map_tool(name):
    """Against the setting's own golden: the briefing gains exactly one line, the approved tool line, right after step's line; step's
    text gains exactly the approved clause; observe's text and the first message are the same; the map tool's description is the
    approved one. The setting's variant files stay as they are (the graph ones are new files)."""
    from golden_words import CARD_GOLDEN, GOLDEN, GRAPH_GOLDENS
    variant, card_id = GRAPH_GOLDENS[name]
    plain = json.loads((GOLDEN / f"{CARD_GOLDEN if card_id else variant}.json").read_text())
    graph = json.loads((GOLDEN / f"{name}.json").read_text())
    lines, more = plain["system"].split("\n"), graph["system"].split("\n")
    at = next(i for i, line in enumerate(lines) if line.startswith("- step(actions): "))
    assert more == [*lines[:at + 1], APPROVED_TOOL_LINE, *lines[at + 1:]]
    assert graph["tools"]["step"] == plain["tools"]["step"].replace(
        "then whether the episode is over.", APPROVED_STEP_CLAUSE)
    assert graph["tools"]["step"] != plain["tools"]["step"] and graph["tools"]["observe"] == plain["tools"]["observe"]
    assert graph["first_message"] == plain["first_message"] and graph["tools"]["map"] == DESCRIPTION
    assert sorted(graph["tools"]) == ["map", "observe", "step"] and sorted(plain["tools"]) == ["observe", "step"]


def test_a_graph_trip_reads_the_graph_variant_of_its_setting_and_no_other_trip_does(tmp_path, graph_open):
    assert a_trip(tmp_path / "u").variant == "map2world_u_graph"
    assert a_trip(tmp_path / "k", start_pose={"fx": 0.25, "fy": 0.5, "heading_map_deg": 90.0}).variant == "map2world_k_graph"
    assert a_trip(tmp_path / "off", working_graph=False, map_text="parse").variant == "map2world_u"
    assert a_trip(tmp_path / "on", working_graph=False, working_map=True, step_actions=("localize", *T.WORKING_MAP_ACTIONS)).variant == "map2world_u"


def test_the_resolved_config_names_the_tools_the_run_offers():
    """A graph run's resolved config names observe, step and map (harness_config.tools_of of its options); off and on keep the
    two, and the default config's bytes are as before; the config schema admits both forms."""
    from dataclasses import asdict
    from mapnav_agent import harness_config as hc
    contract, budgets = cli.CONTRACT.describe(), asdict(mip_nav.trip.MipNavBudgets())
    flags = {"schema": hc.SCHEMA, "harness": "mip_nav"}
    graph, _ = hc.resolve(contract, budgets, flags={**flags, "options": {"working_map": "graph", "map_text": "list"}})
    assert graph["tools"] == {"navigator": ["observe", "step", "map"]}
    for value in ("off", "on"):
        resolved, _ = hc.resolve(contract, budgets, flags={**flags, "options": {"working_map": value, "map_text": "list"}})
        assert resolved["tools"] == {"navigator": ["observe", "step"]}
    assert hc.defaults(contract, budgets)["tools"] == {"navigator": ["observe", "step"]}
    with pytest.raises(hc.ConfigError, match="tools is fixed by mip_nav's version"):
        hc.validate({**graph, "tools": {"navigator": ["observe", "step"]}}, contract, budgets)


# -- who reads each entry of the list (the second fix pass, ruling 4) ----------------------------------------------------------------
class _Tracked(str):
    """A word of the core's words module that records each use of it (format, join, concatenation, interpolation) while a
    model's call or a step's line is being answered."""
    hits: set = set()
    on = [False]

    def __new__(cls, value, name):
        self = super().__new__(cls, value)
        self.name = name
        return self

    def _hit(self):
        if _Tracked.on[0]:
            _Tracked.hits.add(self.name)

    def format(self, *args, **kwargs):
        self._hit()
        return str.format(str(self), *args, **kwargs)

    def __format__(self, spec):
        self._hit()
        return format(str(self), spec)

    def join(self, items):
        self._hit()
        return str(self).join(items)

    def __add__(self, other):
        self._hit()
        return str(self) + other

    def __radd__(self, other):
        self._hit()
        return other + str(self)


def _track_words(monkeypatch):
    for name in W.WORDS:
        value = getattr(W, name)
        if isinstance(value, dict):
            monkeypatch.setattr(W, name, {k: (_Tracked(v, f"{name}.{k}") if isinstance(v, str) else v) for k, v in value.items()})
        elif isinstance(value, tuple):
            monkeypatch.setattr(W, name, tuple(_Tracked(v, f"{name}[{i}]") for i, v in enumerate(value)))
        elif isinstance(value, str):
            monkeypatch.setattr(W, name, _Tracked(value, name))
    import mip_nav.env as E
    real_map, real_line = E.Map2WorldEnv.map_call, E.Map2WorldEnv._graph_line

    def tracked(real):
        def run(self, *args, **kwargs):
            _Tracked.on[0] = True
            try:
                return real(self, *args, **kwargs)
            finally:
                _Tracked.on[0] = False
        return run
    monkeypatch.setattr(E.Map2WorldEnv, "map_call", tracked(real_map))
    monkeypatch.setattr(E.Map2WorldEnv, "_graph_line", tracked(real_line))


# Calls the fuzz does not make often enough, each to reach entries a model can read (the closing check's, and more).
REACH_CALLS = [
    ([{"at": {"node": "gate"}}], {"here": True}), (None, {"way_to": "hall"}),
    ([{"rule": {"avoid": {"kind": "stairs"}, "why": "w"}}], {"way_to": "hall"}),
    ([{"set": {"on": "w4", "name": "kind", "value": "stairs", "known": "seen"}}], {"way_to": "hall"}),
    ([{"add": {"way": ["yard", "hall"], "facts": {"kind": "ramp"}, "known": "seen"}}], {"way_to": "Hall"}),
    ([{"add": {"node": [300, 300], "name": "Hall"}}, {"add": {"node": "here", "name": "Here"}}], None),
    ([{"add": {"region": ["gate", "w1"], "name": "front", "facts": {"lit": True}, "known": "guess"}}], None),
    ([{"set": {"on": "g1", "name": "lit", "value": False, "known": "seen"}},
      {"set": {"on": "gate", "name": "lit", "value": True, "known": "seen", "why": "lamp"}}], None),
    ([{"set": {"on": "gate", "name": "lit", "value": None}}, {"set": {"on": "w2", "name": "kind", "value": None}},
      {"set": {"on": "w1", "name": "kind", "value": "path", "known": "seen"}}, {"set": {"on": "w1", "name": "kind", "value": None}}],
     None),
    ([{"judge": {"on": "w3", "for_me": "no", "why": "kerb"}}, {"judge": {"on": "w3", "for_me": "yes"}},
      {"judge": {"on": "w3", "for_me": "unknown"}}], None),
    ([{"judge": {"on": "g1", "for_me": "no"}}, {"judge": {"on": "w1", "for_me": "yes"}}, {"judge": {"on": "gate", "for_me": "yes"}}],
     {"way_to": "store"}),
    ([{"retire": {"on": "w4"}}, {"retire": {"on": "w4"}}, {"retire": {"on": "w4", "back": True}}, {"retire": {"on": "w4", "back": True}}],
     None),
    ([{"retire": {"on": "store"}}, {"add": {"way": ["store", "gate"]}}, {"retire": {"on": "w3", "back": True}}], {"way_to": "store"}),
    ([{"retire": {"on": "store", "back": True}}, {"move": {"node": "store", "point": [720, 660]}}], None),
    ([{"rule": {"drop": {"kind": "stairs"}}}, {"rule": {"drop": {"kind": "stairs"}}}, {"rule": {"avoid": {"kind": "ramp"}}},
      {"rule": {"avoid": {"kind": "ramp"}}}], None),
    ([{"at": {"way": "w1"}}, {"at": {"way": "w1", "fraction": 0.3}}, {"at": {"point": [120, 410]}}], None), (None, {"here": True}),
    # G4: a point far from where the map puts it, on a node and on a way, then here and LAST_AT
    ([{"at": {"point": [1, 1]}}], None), (None, {"here": True}), ([{"at": {"point": [300, 600]}}], None),
    ([{"rule": {"avoid": {"kind": "mud"}}}, {"rule": {"drop": {"kind": "mud"}}}], None),
    ([{"add": {"node": "here"}}, {"at": {"way": "w2", "fraction": 0.5}}], {"way_to": "gate"}),
    ([{"judge": {"on": "w2", "for_me": "no"}}], {"way_to": "hall"}), (None, {"way_to": "Gate"}),
    ([{"at": {"node": "yard"}}, {"retire": {"on": "yard"}}], {"here": True}), (None, {"way_to": "nowhere"}),
    ([{"retire": {"on": "yard", "back": True}}, {"at": {"node": "yard"}}, {"add": {"way": ["yard", "yard"]}}], None),
    ([{"moved": {"turn_deg": 0, "walked_m": 1}}, {"add": {"node": [5000, 1]}}, {"set": {"on": "gate", "name": "a", "value": 1}}], None),
    ([{"add": {"node": [10 + i, 10]}} for i in range(16)], None),
    ([{"set": {"on": "gate", "name": f"f{i}", "value": i, "known": "seen"}} for i in range(13)], None),
    ([{"at": {"node": "gate"}}], {"way_to": "store"}),
    ([{"at": {"point": [0.5625, 0.5]}}], None),                       # G3 fix pass: fractions sent as a point (POINT_FRACTIONS)
]


# More calls, each in a trip of its own (REACH_TRIPS), for the entries the calls above cannot reach in one trip: each
# list a trip's calls at stops 1, 2, ...; a "step" entry is a step's actions.
REACH_TRIPS = [
    [([{"at": {"node": "yard"}}, {"set": {"on": "w3", "name": "wet", "value": True, "known": "seen"}}], None),
     (None, {"here": True}), (None, {"here": True}), ([{"at": {"node": "yard"}}], {"here": 1}),
     ([{"add": {"node": [500, 100], "name": "north"}}, {"add": {"way": ["yard", "x1"]}}], {"here": True}),
     ([{"at": {"node": "x1"}}], {"here": True}), ([{"at": {"node": "hall"}}], {"here": True}),
     ([{"at": {"node": "store"}}], {"here": True}),
     ([{"add": {"node": [100, 400]}}, {"add": {"way": ["gate", "x3"]}}, {"at": {"node": "gate"}}], {"here": True}),
     ([{"add": {"node": [700, 100]}}, {"add": {"way": ["x5", "x1"]}}], {"here": True})],
    [([{"at": {"node": "gate"}}, {"add": {"node": [30, 30], "facts": {"a": 1}}}, {"add": {"node": [30, 30], "known": "seen"}},
      {"add": {"node": [30, 30], "facts": {f"f{i}": i for i in range(13)}, "known": "seen"}}, {"at": 1.5}], None),
     ([{"add": {"region": ["gate"], "name": "one"}}, {"add": {"region": ["gate", "w1", "yard"], "name": "front"}}], None),
     ([{"set": {"on": "gate", "name": "lit", "value": True, "known": "seen"}},
       {"set": {"on": "g1", "name": "lit", "value": False, "known": "seen"}},
       {"set": {"on": "yard", "name": "lit", "value": True, "known": "seen"}},
       {"set": {"on": "g2", "name": "lit", "value": False, "known": "seen"}}], None),
     ([{"add": {"node": [110, 420], "name": "Hall"}}, {"add": {"node": [120, 430], "name": "Hall"}},
       {"add": {"way": ["x1", "hall"]}}, {"add": {"way": ["x1", "gate"]}}, {"add": {"node": [10, 790]}},
       {"add": {"way": ["x4", "x2"]}}], None),
     ([{"rule": {"avoid": {"kind": "stairs"}}}, {"judge": {"on": "w2", "for_me": "unknown"}}], None),
     ([{"judge": {"on": "gate", "for_me": "no"}}], {"way_to": "store"}),
     ([{"judge": {"on": "gate", "for_me": "yes"}}, {"judge": {"on": "hall", "for_me": "no"}}], {"way_to": "hall"}),
     ([{"at": {"node": "yard"}}, {"judge": {"on": "yard", "for_me": "no"}}], {"here": True}), (None, {"way_to": "gate"}),
     (None, {"way_to": "yard"}),
     ([{"add": {"node": [1500, 50], "name": "island"}}], {"way_to": "island"}),
     ([{"judge": {"on": "yard", "for_me": "yes"}}, {"at": {"way": "w2", "fraction": 0.5}}, {"judge": {"on": "w2", "for_me": "no"}},
       {"judge": {"on": "w1", "for_me": "no"}}], {"way_to": "gate"}),
     ([{"judge": {"on": "yard", "for_me": "no"}}], {"way_to": "gate"}),
     ([{"at": {"node": "gate"}}, {"judge": {"on": "w1", "for_me": "no"}}], {"here": True})],
    [([{"at": {"node": "yard"}}, {"retire": {"on": "gate"}}, {"at": {"way": "w1"}}], None),
     ([{"retire": {"on": n}} for n in ("yard", "hall", "store")] + [{"at": {"point": [10, 10]}}], None),
     ([{"retire": {"on": n, "back": True}} for n in ("gate", "yard", "hall", "store")], None),
     ([{"add": {"node": [10 + i, 10]}} for i in range(16)], None),
     ([{"add": {"region": [f"x{i}" for i in range(1, 17)], "name": "the row"}}, {"judge": {"on": "g1", "for_me": "no"}}], None),
     ([{"add": {"node": [10 + i, 20]}} for i in range(9)], None),
     ([{"rule": {"avoid": {"kind": "walkway"}}}], None)],
    [([{"at": {"way": "w2", "fraction": 0.5}}, {"judge": {"on": "w2", "for_me": "no"}}, {"judge": {"on": "hall", "for_me": "no"}}],
      {"way_to": "gate"}),
     ([{"judge": {"on": "hall", "for_me": "yes"}}, {"judge": {"on": "w4", "for_me": "no"}}], {"way_to": "gate"})],
]
# Entries a model can read that no call on the YARD reading reaches, each with the test that renders it.
READ_ELSEWHERE = {"WAY_UNSURE": "framework/toolkit/tests/test_working_graph.py::test_the_reader_s_doubt_is_said_and_any_statement_on_the_way_lifts_it"}


def test_who_reads_each_entry_of_the_list_holds_both_ways(tmp_path, graph_open, monkeypatch):
    """graph_model_words says of each entry whether a model can read it. Through the real map.py and the verb (the core's fuzz,
    REACH_CALLS and steps), every word of the core's module that is used is one marked a model's, and every entry marked a
    model's is used at least once (the seven tool entries are the wire test's, test_wire_graph). Each unread entry says why."""
    _track_words(monkeypatch)
    fuzz = _toolkit_fuzz()
    env, trip, _ = an_env(tmp_path / "fuzz", executor=Executor(walks=[2.0] * 200))
    number = 0
    for seed in (21, 22, 23):
        for do, ask in fuzz.fuzz_calls(seed, 120):
            number += 1
            trip.calls = number
            map_call(env, do, ask)
    texts = []
    env, trip, _ = an_env(tmp_path / "reach", executor=Executor(walks=[2.0] * 200))
    for index, (do, ask) in enumerate(REACH_CALLS, start=1):
        trip.calls = index
        texts += map_call(env, do, ask)
        if index in (8, 9, 12):
            texts += step(env, [{"walk": 2}, {"localize": [150, 400]}, {"turn": 30}, {"walk": 2}])
    for number, calls in enumerate(REACH_TRIPS):
        env, trip, _ = an_env(tmp_path / f"trip{number}", executor=Executor(walks=[2.0] * 50))
        for index, (do, ask) in enumerate(calls, start=1):
            trip.calls = index
            texts += map_call(env, do, ask)
    # a word only ever appended to a plain str (str + word does not call the word's __radd__) is seen in the texts
    heads = {name: getattr(W, name).split("{")[0] for name in W.WORDS if isinstance(getattr(W, name), str)}
    for name, head in heads.items():                  # a head no other word starts with, seen in a text sent
        alone = not any(other != name and o.startswith(head) for other, o in heads.items())
        if len(head) >= 8 and alone and any(head in text for text in texts):
            _Tracked.hits.add(name)
    triples = T.graph_model_words()
    read = {name for name, _, reader in triples[7:] if reader == T.READ_BY_MODEL}
    unread = {name: reader for name, _, reader in triples[7:] if reader != T.READ_BY_MODEL}
    assert sorted(set(_Tracked.hits) & set(unread)) == []
    assert sorted(read - _Tracked.hits - set(READ_ELSEWHERE)) == [], " ".join(sorted(read - _Tracked.hits - set(READ_ELSEWHERE)))
    assert all(reader.startswith("none: ") for reader in unread.values())


def test_a_failure_of_ours_after_the_core_applied_a_call_leaves_even_records(tmp_path, graph_open, monkeypatch):
    """A fault after graph.call (here in the localization row's point): the trip ends; the log holds the call's entries and is
    the truth; the call's event row lists exactly those entries and no text; answers.jsonl holds no answer for it; result.json's
    working_graph names the call and the error (ended_by). Control: the call before it is recorded whole."""
    import mip_nav.trip_graph as TG
    env, trip, graph = an_env(tmp_path)
    map_call(env, [{"at": {"node": "gate"}}])
    monkeypatch.setattr(TG, "stated_point", lambda *a, **k: (_ for _ in ()).throw(ZeroDivisionError("lost")))
    trip.calls = 2
    assert map_call(env, [{"at": {"node": "yard"}}, {"rule": {"avoid": {"kind": "stairs"}}}]) == [OVER]
    seq = [e["seq"] for e in events(tmp_path, "tool_call")][-1]
    held = [s for w, op, a, ref in [(e.writer, e.op, e.args, e.ref) for e in graph.graph.entries] for s in [ref] if s == f"event:{seq}"]
    assert len(held) == 2 and [e[3] for e in logged(tmp_path)].count(f"event:{seq}") == 2
    row = [r for r in events(tmp_path, EVENT_KIND) if r["cause"] == seq][0]["data"]
    assert row["entries"] == [2, 3] and row["text_sha256"] is None and row["refused"] == []
    assert [a["ref"] for a in answers(tmp_path)] == [f"event:{[e['seq'] for e in events(tmp_path, 'tool_call')][0]}"]
    assert graph.record()["ended_by"] == {"ref": f"event:{seq}", "type": "ZeroDivisionError"} and isinstance(env.ended, ZeroDivisionError)


def test_map_py_s_record_of_a_call_that_is_not_plain_json_never_raises():
    """map.py's fallback for the record: the call's text, or null when even that cannot be made (an integer past Python's digit
    limit); never an exception, so the model reads the call refusal and never Python's words."""
    from mip_nav.trip import MIP_CODE
    if str(MIP_CODE) not in sys.path:
        sys.path.insert(0, str(MIP_CODE))
    import mip.tools.map2world.map as module
    assert module.as_text({"do": [float("nan")]}) == '{"do": [NaN]}'
    assert module.as_text({"do": [10 ** 5000]}) is None and module.plain({"do": [10 ** 5000]}) is False


def test_a_huge_integer_in_a_call_is_refused_whole_and_recorded_as_null(tmp_path, graph_open):
    env, _, _ = an_env(tmp_path)
    assert map_call(env, [{"at": {"point": [10 ** 5000, 1]}}]) == [CALL_REFUSAL]
    (row,) = events(tmp_path, "tool_call")
    assert row["data"]["args"] == {"not_plain": None} and env.ended is None


def changed_reading(change) -> bytes:
    """The YARD reading with ``change`` applied to its JSON (as the toolkit's fixture writes it)."""
    data = json.loads(yard_reading())
    change(data)
    return json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")


def test_a_graph_run_on_parse_keeps_the_main_row_s_map_turn_and_seeds_from_the_same_reading(tmp_path, graph_open):
    """G3 ruling 2: a graph trip of map_text parse builds the owned map's base from the reading and the picture as sent, as a list
    run's base is built (the same base, identity and all), makes and sends no list (map_list None, its map turn the reading's bytes, as
    the off trip's), and keeps no map_view; navigate hands the trip the base it built under the parse entry's sha256 and no list.
    Control: the list run's base is the same base and its map turn is the list."""
    graph = a_trip(tmp_path / "g", map_text="parse")
    off = a_trip(tmp_path / "o", map_text="parse", working_graph=False, step_actions=WITH)
    listed = a_trip(tmp_path / "l", map_text="list")
    assert graph.map_list is None and graph.map_turn_text == off.map_turn_text == yard_reading().decode("utf-8") == graph.parse_text
    assert listed.map_turn_text != graph.map_turn_text and listed.map_turn_text.startswith("Your map as a list")
    assert graph.map_base is not None and off.map_base is None
    assert graph.map_base.identity == listed.map_base.identity and graph.map_base.picture == listed.map_base.picture == (1517, 758)
    assert graph.map_base.topology_sha256 == hashlib.sha256(yard_reading()).hexdigest()
    with pytest.raises(ValueError, match="seeding the owned map"):          # a base with parse is the owned map's alone
        a_trip(tmp_path / "x", map_text="parse", working_graph=False, map_base=graph.map_base)


def test_navigate_hands_a_graph_run_on_parse_the_base_and_no_list(tmp_path, monkeypatch, graph_open):
    """navigate under working_map graph and map_text parse (the default): the base of the cached parse, named by the entry's sha256,
    at the map picture's size as sent; no list. Control: off hands no base."""
    set_keys(monkeypatch, cli.CONTRACT)
    trips, connects = [], []
    captured(monkeypatch, trips, connects)
    (tmp_path / "g").mkdir()
    assert cli.main(argv(tmp_path / "g") + ["--working-map", "graph"]) == 0
    handed = trips[-1]
    assert handed["map_text"] == "parse" and handed["map_list"] is None and handed["working_graph"] is True
    base = handed["map_base"]
    assert base.topology_sha256 == hashlib.sha256(Path(handed["map_topology"]).read_bytes()).hexdigest()
    assert tuple(base.picture) == mip_nav.trip.map_sent_picture(tmp_path / "g" / "map.png")
    (tmp_path / "o").mkdir()
    assert cli.main(argv(tmp_path / "o")) == 0
    assert trips[-1]["map_base"] is None and trips[-1]["map_list"] is None and trips[-1]["working_graph"] is False


def _long_id(d):
    """YARD with its node gate renamed to an id of 65 characters, one over the seed's bound (G3 fix pass)."""
    new = "g" * 65
    for n in d["nodes"]:
        n["id"] = new if n["id"] == "gate" else n["id"]
    for e in d["edges"]:
        e["u"], e["v"] = (new if e["u"] == "gate" else e["u"]), (new if e["v"] == "gate" else e["v"])
    for place in d["places"]:
        place["nodes"] = [new if n == "gate" else n for n in place["nodes"]]


SEED_REFUSALS = {"twice": (lambda d: d["edges"][0].update(id="gate"), W.SEED_ID_TWICE.format(id="gate")),
                 "long": (_long_id, W.SEED_ID_LONG.format(id=given_text("g" * 65), count=65, most=64))}


@pytest.mark.parametrize("seed", sorted(SEED_REFUSALS))
@pytest.mark.parametrize("map_text", ["parse", "list"])
def test_a_reading_the_seed_refuses_refuses_the_graph_run_before_it_starts(tmp_path, monkeypatch, capsys, graph_open, map_text, seed):
    """G3 ruling 2: a reading the owned map's seed refuses (an id that names a node and a way, SEED_ID_TWICE; an id longer than
    the seed's bound, SEED_ID_LONG, G3 fix pass; the base builds both)
    refuses a graph run of parse or of a list where a list run's unbuilt reading is refused: build_map_base with graph, MipNavTrip
    (its own base, and a base the command handed it), navigate (exit 2, the reason, no record, no connection). Control: the same
    reading builds a base, and an off run of it is made; a reading the base refuses is named as for a list, with parse's words."""
    change, reason = SEED_REFUSALS[seed]
    raw = changed_reading(change)
    base = mip_nav.trip.build_map_base(map_text, raw, None, PICTURE)              # control: the base takes it
    assert a_trip(tmp_path / "off", map_text=map_text, working_graph=False, topology_bytes=raw).working_option == "off"
    with pytest.raises(Refused) as refused:
        mip_nav.trip.build_map_base(map_text, raw, None, PICTURE, graph=True)
    assert str(refused.value) == f"working_map graph: the map's reading cannot seed the owned map: {reason}"
    for name, kwargs in (("own", {}), ("given", {"map_base": base})):
        with pytest.raises(Refused, match="cannot seed the owned map") as refused:
            a_trip(tmp_path / name, map_text=map_text, topology_bytes=raw, **kwargs)
        assert reason in str(refused.value) and not (tmp_path / name / "trip").exists()
    floors = changed_reading(lambda d: d["nodes"][0].update(floor="1"))
    with pytest.raises(Refused) as refused:
        mip_nav.trip.build_map_base(map_text, floors, None, PICTURE, graph=True)
    assert str(refused.value).startswith(f"map_text {map_text}: the map's reading cannot "
                                         + ("seed the owned map: " if map_text == "parse" else "be sent as a list: "))
    assert "a reading with floors" in str(refused.value)
    from mapnav_toolkit import map_parse
    set_keys(monkeypatch, cli.CONTRACT)
    trips, connects = [], []
    captured(monkeypatch, trips, connects)
    bad = tmp_path / "bad" / "topology.json"
    bad.parent.mkdir()
    bad.write_bytes(raw)
    real = map_parse.read_map

    def changed(path, **kwargs):
        found = real(path, **kwargs)
        parse = type(found.parse)(found.parse.key, bad, hashlib.sha256(raw).hexdigest(), found.parse.provenance)
        return type(found)(parse, found.record)
    monkeypatch.setattr(map_parse, "read_map", changed)
    (tmp_path / "run").mkdir()
    assert cli.main(argv(tmp_path / "run") + ["--map-text", map_text, "--working-map", "graph"]) == 2
    assert json.loads(capsys.readouterr().err)["message"] == f"working_map graph: the map's reading cannot seed the owned map: {reason}"
    assert not trips and not connects and not (tmp_path / "run" / "trip").exists()
    (tmp_path / "run_off").mkdir()                                              # control: the same reading, off, is handed on
    assert cli.main(argv(tmp_path / "run_off") + ["--map-text", map_text]) == 0 and len(trips) == 1


def cached_readings():
    """Every reading of the method-side parse cache on this machine (``mapnav_toolkit.map_parse.CACHE``, never data/truth/)."""
    from mapnav_toolkit.map_parse import CACHE
    return sorted(path for path in Path(CACHE).glob("*/topology.json"))


def test_the_ids_hold_on_every_cached_reading():
    """G3: for each cached reading the base takes (through the trip's own builder, graph=True), every node id and every edge id of the
    JSON the main row sends is an id of the seeded graph and no other id exists before the agent adds one (no region, every node and
    way of origin seed), and a statement naming each is accepted: at each node, at the middle of each way, judge on each way. The
    picture's size does not change an id (a fixed size). Control: an id the reading lacks is refused (UNKNOWN_ID)."""
    from mapnav_toolkit.contracts import strict_json_loads
    readings = cached_readings()
    assert readings                               # the checkout's cache holds the approved parses (41 on 12 Nov 2026)
    taken = 0
    for path in readings:
        raw = path.read_bytes()
        doc = strict_json_loads(raw.decode("utf-8"))
        doc = doc["topology"] if "nodes" not in doc else doc            # an hm3-map-1 wrapper holds the parse under topology
        nodes, edges = [n["id"] for n in doc["nodes"]], [e["id"] for e in doc["edges"]]
        try:
            base = mip_nav.trip.build_map_base("parse", raw, None, (1000, 1000), graph=True)
        except Refused:
            continue
        taken += 1
        state = WorkingGraph.start(base).state
        assert set(state.nodes) == set(nodes) and len(nodes) == len(set(nodes)), path.parent.name
        assert set(state.ways) == set(edges) and len(edges) == len(set(edges)), path.parent.name
        assert not state.regions and {n.origin for n in state.nodes.values()} == {w.origin for w in state.ways.values()} == {"seed"}
        statements = ([{"at": {"node": n}} for n in nodes] + [{"at": {"way": e, "fraction": 0.5}} for e in edges]
                      + [{"judge": {"on": e, "for_me": "yes"}} for e in edges])
        called = WorkingGraph.start(base).call(statements, stop=1, ref="event:1")
        assert called.graph.refusals == (), (path.parent.name, called.graph.refusals[:1])
        assert len(called.graph.entries) == len(statements)
        missing = WorkingGraph.start(base).call([{"at": {"node": "no_such_id_g3"}}], stop=1, ref="event:1")
        assert [r.code for r in missing.graph.refusals] == ["UNKNOWN_ID"]
    assert taken == len(readings), taken          # every cached reading builds a base and a seed today
