"""The span tree of a trip's events (mapnav_agent.event_spans): trip > step > model call, tool call, with
OpenTelemetry GenAI names; the rows stay valid mapnav.events/1, and old rows (no otel) still read and export."""
import json

from mapnav_agent import events as ev
from mapnav_agent.event_spans import SCHEMA_MINOR, otel_of, otlp_json, otlp_spans, span_id
from mapnav_agent.events import EventLog
from mapnav_agent.testing.event_schema import assert_valid_events, row_problems

TRACE = "0123456789abcdef0123456789abcdef"


def _trip(tmp_path):
    ticks = iter(float(i) for i in range(100))
    log = EventLog(tmp_path / "events.jsonl", lambda: next(ticks), harness="hmx", trace_id=TRACE)
    log.emit("trip_start", None, **ev.trip_start_data(
        harness="hmx", setting="U", roles={"navigator": {"model": "m-1", "backend": "claude", "effort": "low"}},
        tools={"navigator": ["recall"]}, prompt_dir=ev.SCHEMA_DIR, version="0.1.0"))
    start = log.emit("model_call", 1, role="navigator", phase="start", reason="act", session_index=0,
                     first_in_session=True, images=0, image_bytes=0, session_image_bytes=0,
                     text_sha256=ev.sha256_text("t"), channels=["request"])
    tool = log.emit("tool_call", 1, tool="step", args={"actions": []}, round=1, rounds_left=0)
    act = log.emit("action", 1, phase="start", action="walk", target=None, budget_left=None)
    log.emit("action", 1, phase="end", cause=act, action="walk", ok=True, outcome="done", walked_m=1.0,
             turned_deg=None, observation_id=None, blocked_note=None, error=None)
    log.emit("tool_result", 1, cause=tool, tool="step", status="refused", code="bad_target", problems=["p"],
             text_chars=1, text_sha256=ev.sha256_text("p"), images=[], truncated=None)
    log.emit("model_call", 1, role="navigator", phase="end", cause=start, ok=True, call_index=1, record=None,
             usage={"call_index": 1, "backend": "claude", "model": "m-1", "input_tokens": 10, "output_tokens": 3,
                    "cost_usd": 0.5, "session_id": "s-1", "model_reported": "m-1-snap"},
             reply_sha256=ev.sha256_text("r"), error=None, attempt=None, final=None)
    log.emit("note", 2, text="a later step")
    log.emit("trip_end", None, termination="session_ended", declared_arrival=False, wall_s=1.0,
             usage_by_role={}, error=None)
    log.close()
    return [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]


def _rows_without_otel(rows):
    return [{k: v for k, v in r.items() if k != "otel"} for r in rows]


def test_every_row_has_its_span_and_the_tree_is_trip_step_call_tool_action(tmp_path):
    rows = _trip(tmp_path)
    o = [r["otel"] for r in rows]
    trip, step1, step2 = (span_id(TRACE, k) for k in ("trip", "step/1", "step/2"))
    assert {x["trace_id"] for x in o} == {TRACE}
    assert (o[0]["span_id"], o[0]["parent_span_id"]) == (trip, None) and o[-1]["span_id"] == trip
    call, tool, action = o[1], o[2], o[3]
    assert call["parent_span_id"] == step1 and tool["parent_span_id"] == step1 and action["parent_span_id"] == tool["span_id"]
    assert len({call["span_id"], tool["span_id"], action["span_id"], step1}) == 4
    assert o[4]["span_id"] == action["span_id"] and o[5]["span_id"] == tool["span_id"] and o[6]["span_id"] == call["span_id"]
    assert (o[7]["span_id"], o[7]["parent_span_id"]) == (step2, trip)


def test_the_span_names_and_attributes_are_open_telemetry_gen_ai_s(tmp_path):
    rows = _trip(tmp_path)
    assert rows[0]["otel"]["name"] == "invoke_agent hmx"
    assert rows[1]["otel"]["name"] == "chat m-1" and rows[1]["otel"]["attributes"] == {
        "gen_ai.operation.name": "chat", "gen_ai.provider.name": "anthropic", "mapnav.backend": "claude",
        "gen_ai.request.model": "m-1", "mapnav.role": "navigator", "mapnav.reason": "act"}
    assert rows[2]["otel"]["name"] == "execute_tool step"
    assert rows[2]["otel"]["attributes"] == {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "step",
                                             "mapnav.seq": rows[2]["seq"]}    # no model call id is recorded
    assert rows[5]["otel"]["attributes"] == {"error.type": "bad_target"}
    assert rows[6]["otel"]["attributes"] == {"gen_ai.usage.input_tokens": 10, "gen_ai.usage.output_tokens": 3,
                                             "gen_ai.response.model": "m-1-snap", "gen_ai.conversation.id": "s-1",
                                             "mapnav.cost_usd": 0.5}


def test_the_rows_are_valid_with_otel_and_without_it(tmp_path):
    rows = _trip(tmp_path)
    assert_valid_events(rows, "hmx")
    assert_valid_events(_rows_without_otel(rows), "hmx")       # a 1.0 stream reads as before
    bad = {**rows[0], "otel": {**rows[0]["otel"], "span_id": "xyz"}}
    assert any("otel/span_id" in p for p in row_problems(bad))
    assert any("otel" in p for p in row_problems({**rows[0], "otel": {**rows[0]["otel"], "extra": 1}}))


def test_an_old_stream_gets_the_same_tree_from_the_same_rules(tmp_path):
    rows = _trip(tmp_path)
    derived = otel_of(_rows_without_otel(rows), "hmx")
    trace = derived[0]["trace_id"]
    assert len(trace) == 32 and trace != TRACE

    def shape(otels, trace_id):     # the tree with the ids written as their keys' positions
        ids = {span_id(trace_id, "trip"): "trip"}
        return [(ids.setdefault(x["span_id"], len(ids)), ids.get(x["parent_span_id"])) for x in otels]
    assert shape(derived, trace) == shape([r["otel"] for r in rows], TRACE)
    mixed = [rows[0], *_rows_without_otel(rows[1:])]        # some rows with otel, some without: one derived tree
    assert shape(otel_of(mixed, "hmx"), otel_of(mixed, "hmx")[0]["trace_id"]) == shape(derived, trace)


def test_two_old_trips_that_started_in_the_same_second_are_two_traces(tmp_path):
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    a, b = (_rows_without_otel(_trip(tmp_path / n)) for n in ("a", "b"))
    b = [{**r, "utc": a[0]["utc"]} for r in b]                  # the same first row, to the second
    b[-1] = {**b[-1], "data": {**b[-1]["data"], "wall_s": 2.0}}     # a later row differs
    assert b[0] == a[0] and otel_of(a, "hmx")[0]["trace_id"] != otel_of(b, "hmx")[0]["trace_id"]
    assert otel_of(a, "hmx")[0]["trace_id"] == otel_of(list(a), "hmx")[0]["trace_id"]    # and it is reproducible


def test_the_export_is_otlp_json_with_a_synthesized_step_span(tmp_path):
    rows = _trip(tmp_path)
    spans = {s["name"]: s for s in otlp_spans(rows, "hmx")}
    assert set(spans) == {"invoke_agent hmx", "step 1", "chat m-1", "execute_tool step", "action walk", "step 2"}
    assert spans["step 1"]["parent_span_id"] == span_id(TRACE, "trip")
    assert spans["chat m-1"]["start_s"] == 2.0 and spans["chat m-1"]["end_s"] == 7.0
    out = otlp_json(rows, "hmx")
    otlp = out["resourceSpans"][0]["scopeSpans"][0]["spans"]
    assert len(otlp) == 6 and all(len(s["traceId"]) == 32 and len(s["spanId"]) == 16 for s in otlp)
    tool = next(s for s in otlp if s["name"] == "execute_tool step")
    assert tool["status"] == {"code": 2} and int(tool["endTimeUnixNano"]) > int(tool["startTimeUnixNano"])
    assert {s["name"]: s["kind"] for s in otlp}["chat m-1"] == 3 and tool["kind"] == 1    # CLIENT, INTERNAL
    assert out["resourceSpans"][0]["scopeSpans"][0]["scope"]["version"] == SCHEMA_MINOR
    assert json.loads(json.dumps(out)) == out and otlp_json([], "hmx") == {"resourceSpans": []}


def test_a_refused_row_leaves_the_tree_as_it_was(tmp_path):
    ticks = iter(float(i) for i in range(100))
    log = EventLog(tmp_path / "events.jsonl", lambda: next(ticks), harness="hmx", trace_id=TRACE)
    try:
        log.emit("tool_call", 1, tool="step", args={"m": float("nan")}, round=1, rounds_left=0)
    except ValueError as exc:
        assert "non-finite" in str(exc)
    seq = log.emit("tool_call", 1, tool="step", args={}, round=1, rounds_left=0)
    act = log.emit("action", 1, phase="start", action="walk", target=None, budget_left=None)
    log.close()
    rows = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert seq == 0 and rows[1]["otel"]["parent_span_id"] == rows[0]["otel"]["span_id"] == span_id(TRACE, "row/0")
    assert act == 1


def test_a_harness_tool_inside_the_model_s_tool_call_is_its_child(tmp_path):
    log = EventLog(tmp_path / "events.jsonl", lambda: 0.0, harness="hmx", trace_id=TRACE)
    step = log.emit("tool_call", 1, tool="step", args={}, round=1, rounds_left=0)
    walk = log.emit("tool_call", 1, tool="walk", args={}, round=1, rounds_left=0)
    log.close()
    rows = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert rows[walk]["otel"]["parent_span_id"] == rows[step]["otel"]["span_id"] == span_id(TRACE, "row/0")
    assert rows[step]["otel"]["parent_span_id"] == span_id(TRACE, "step/1")


def test_two_harness_tools_in_turn_inside_one_model_tool_call_are_both_its_children(tmp_path):
    """turn, its result, walk, its result: a closed tool span is no parent (mip_nav's step that turns, then walks)."""
    log = EventLog(tmp_path / "events.jsonl", lambda: 0.0, harness="hmx", trace_id=TRACE)
    step = log.emit("tool_call", 1, tool="step", args={}, round=1, rounds_left=0)
    turns = []
    for tool in ("turn", "walk"):
        seq = log.emit("tool_call", 1, tool=tool, args={}, round=1, rounds_left=0)
        log.emit("tool_result", 1, cause=seq, tool=tool, status="ok", code=None, problems=[], text_chars=0,
                 text_sha256=ev.sha256_text(""), images=[], truncated=None)
        turns.append(seq)
    log.emit("tool_result", 1, cause=step, tool="step", status="ok", code=None, problems=[], text_chars=0,
             text_sha256=ev.sha256_text(""), images=[], truncated=None)
    after = log.emit("tool_call", 1, tool="observe", args={}, round=2, rounds_left=0)
    log.close()
    rows = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    step_span = rows[step]["otel"]["span_id"]
    assert [rows[t]["otel"]["parent_span_id"] for t in turns] == [step_span, step_span]
    assert rows[after]["otel"]["parent_span_id"] == span_id(TRACE, "step/1")     # the step call is closed


def test_the_envelope_schema_s_version_is_the_events_minor():
    envelope = json.loads((ev.SCHEMA_DIR / "envelope.schema.json").read_text(encoding="utf-8"))
    assert envelope["version"] == SCHEMA_MINOR == ev.SCHEMA_MINOR
