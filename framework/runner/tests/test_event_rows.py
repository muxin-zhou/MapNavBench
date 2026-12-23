"""The evaluation side's readers of mapnav.events/1 (mapnav_runner.event_rows): the watchdog's one pending rule, the
init gate's first counted localization, the one localization column, usage by role, the format reader; old streams
(rows without schema_version) keep today's readers."""
import json

import pytest

from mapnav_runner import event_rows, gate, run_records, scoring
from mapnav_runner import supervise as sv

import test_supervise as ts

V1 = "mapnav.events/1"


def _row(seq, kind, data=None, **envelope):
    return {"schema_version": V1, "seq": seq, "kind": kind, "elapsed_s": float(seq), "utc": "2026-10-21T00:00:00Z",
            "stop_id": envelope.pop("stop_id", None), "data": data or {}, **envelope}


def _loc(seq, node, counted=True, t_s=5.0, **data):
    return _row(seq, "localization", {"source": "stop", "counted": counted, "node": node, "facing": None,
                                      "hypotheses": None, "trigger": data.get("trigger", "start"),
                                      "loc_index": data.get("loc_index"), "t_s": t_s, "fallback": None}, stop_id=2)


def _call(seq, phase):
    return _row(seq, "model_call", {}, role="navigator", phase=phase)


def test_a_model_call_is_pending_exactly_when_the_last_row_is_its_start():
    assert event_rows.is_pending(_call(3, "start")) and not event_rows.is_pending(_call(4, "end"))
    assert not event_rows.is_pending(_row(5, "tool_call")) and not event_rows.is_pending(None)
    assert sv.model_call_pending(_call(3, "start"), ()) and not sv.model_call_pending(_call(4, "end"), ())
    # an old stream's row: the harness's pending kinds; a v1 row ignores them
    assert sv.model_call_pending({"kind": "tool_round"}, ("tool_round",))
    assert not sv.model_call_pending(_row(1, "tool_call"), ("tool_call",))
    assert sv.stall_limit_s(_call(3, "start"), (), 1500.0) == 1800.0 and sv.stall_limit_s(_call(4, "end"), (), 1500.0) == 900.0


def test_the_watchdog_gives_a_pending_v1_call_the_model_timeout(tmp_path):
    (tmp_path / "method").mkdir()
    ts._write(tmp_path / "method" / "events.jsonl", _row(0, "trip_start"), _call(1, "start"))
    (_, watchdog, _), stopped = ts._run(tmp_path, ts.FakeProc(), pending=(), clock=ts._clock(100.0))
    assert stopped and watchdog["limit_s"] == 1800.0 and watchdog["model_call_pending"] is True


def test_the_watchdog_does_not_wait_on_an_answered_v1_call(tmp_path):
    (tmp_path / "method").mkdir()
    ts._write(tmp_path / "method" / "events.jsonl", _row(0, "trip_start"), _call(1, "start"), _call(2, "end"))
    (_, watchdog, _), stopped = ts._run(tmp_path, ts.FakeProc(), pending=("model_call",), clock=ts._clock(100.0))
    assert stopped and watchdog["limit_s"] == 900.0 and watchdog["model_call_pending"] is False


def test_the_gate_reads_the_first_counted_localization_with_a_node():
    rows = [_row(0, "trip_start"), _loc(1, "e", counted=False), _loc(2, None), _loc(3, "c", loc_index=0), _loc(4, "a")]
    first = gate.first_localization(rows)
    assert first["seq"] == 3
    verdict = gate.gate_verdict(first, ts.START, ts.NODES_WORLD)
    assert verdict["predicted_node"] == "c" and verdict["hops"] == 1 and verdict["pass"] is True
    assert (verdict["event_kind"], verdict["event_seq"], verdict["gate_stop_id"], verdict["trigger"],
            verdict["loc_index"]) == ("localization", 3, 2, "start", 0)
    assert gate.first_localization([_row(0, "trip_start"), _loc(1, "e", counted=False)]) is None


def test_the_gate_still_reads_an_old_stream():
    first = gate.first_localization([{"kind": "trip_start", "seq": 0}, ts._decision("b")])
    assert gate.gate_verdict(first, ts.START, ts.NODES_WORLD)["predicted_node"] == "b"


def test_an_unknown_format_version_is_refused_by_the_readers_and_never_judged_live():
    """The readers refuse a row of an unknown format version; the live gate and watchdog never raise inside the
    supervision loop: they skip it (the post-run events check fails the method for it)."""
    bad = {**_loc(1, "a"), "schema_version": "mapnav.events/2"}
    with pytest.raises(ValueError, match="unknown event format"):
        event_rows.row_format(bad)
    assert gate.first_localization([bad]) is None and gate.first_localization([bad, _loc(2, "b")])["seq"] == 2
    assert sv.model_call_pending(bad, ()) is False


def test_the_localization_column_is_every_counted_localization_with_a_node():
    rows = [_row(0, "trip_start"), _loc(1, "a", t_s=1.5), _loc(2, "b", counted=False), _loc(3, None),
            _loc(4, "c", t_s=9.0), {**_row(5, "hm4.destination"), "x": {"node": "z"}}]
    assert event_rows.localization_column(rows) == [{"t_s": 1.5, "node": "a"}, {"t_s": 9.0, "node": "c"}]


def test_a_localization_with_a_map_point_counts_with_or_without_a_node():
    """P24: a localization is a point on the map; a counted row with a map_point counts though it names no node, the
    column carries its point (an old row gives exactly {t_s, node}), and the gate reads it first."""
    point = _loc(2, None, t_s=3.0)
    point["data"]["map_point"] = [0.25, 0.75]
    both = _loc(4, "c", t_s=9.0)
    both["data"]["map_point"] = [0.5, 0.5]
    rows = [_row(0, "trip_start"), _loc(1, None), point, _loc(3, "b", t_s=5.0), both]
    assert event_rows.localization_column(rows) == [{"t_s": 3.0, "node": None, "map_point": [0.25, 0.75]},
                                                    {"t_s": 5.0, "node": "b"},
                                                    {"t_s": 9.0, "node": "c", "map_point": [0.5, 0.5]}]
    assert gate.first_localization(rows)["seq"] == 2 and gate.map_point(gate.first_localization(rows)) == [0.25, 0.75]


def test_the_format_reader(tmp_path):
    path = tmp_path / "events.jsonl"
    assert run_records.read_events(path) == {"format": None, "rows": []}
    path.write_text(json.dumps(_row(0, "trip_start")) + "\n" + json.dumps(_loc(1, "a")) + "\n{\"cut")
    assert run_records.read_events(path)["format"] == V1 and len(run_records.read_events(path)["rows"]) == 2
    path.write_text(json.dumps({"seq": 0, "kind": "trip_start"}) + "\n")
    assert run_records.read_events(path)["format"] is None
    path.write_text(json.dumps({"seq": 0, "kind": "trip_start"}) + "\n" + json.dumps(_loc(1, "a")) + "\n")
    with pytest.raises(ValueError, match="more than one event format"):
        run_records.read_events(path)
    path.write_text(json.dumps({**_row(0, "trip_start"), "schema_version": "mapnav.events/9"}) + "\n")
    with pytest.raises(ValueError, match="unknown event format"):
        run_records.read_events(path)


def test_usage_is_read_by_role_and_keeps_every_role():
    by_role = {"usage_by_role": {"navigator": {"calls": 2, "input_tokens": 50, "output_tokens": 5, "cost_usd": 0.25,
                                               "elapsed_s": 1.0},
                                 "walker": {"calls": 5, "input_tokens": 70, "output_tokens": 7, "cost_usd": 0.5,
                                            "elapsed_s": 2.0}},
               "usage": {"calls": 999}}
    assert scoring.usage_cost(by_role) == {"calls": 7, "tokens_in": 120, "tokens_out": 12, "latency_s": 3.0,
                                           "usd_list_equiv": 0.75}
    assert set(scoring.usage_by_role(scoring.result_usage(by_role), ["navigator", "walker"])) == {"navigator", "walker"}
    assert scoring.usage_cost({"usage": {"calls": 3, "input_tokens": 1}})["calls"] == 3     # an old result


def test_the_runner_names_exactly_the_schema_folders_kinds():
    """The runner reads the schemas as files (it imports nothing of the agent core's writer)."""
    from mapnav_runner.paths import REPO
    kinds = sorted(p.name.split(".")[0] for p in (REPO / "configs" / "schemas" / "events" / "v1" / "kinds").glob("*.schema.json"))
    assert kinds == sorted(event_rows.COMMON_KINDS)
    envelope = json.loads((REPO / "configs" / "schemas" / "events" / "v1" / "envelope.schema.json").read_text())
    assert envelope["properties"]["schema_version"]["const"] == event_rows.SCHEMA_VERSION


def test_a_present_map_point_counts_whatever_its_value_and_null_does_not():
    """P24 review, the choice: a counted row whose map_point is present and not null is a localization (the method said
    where it was), malformed or not ("here", [], false); the gate fails a malformed one as the method's own answer and
    a localizing run's record keeps it unjudged with its reason. A null map_point with no node is no localization. The
    events schema (the reader part) is where a malformed row will be refused as a row."""
    rows = []
    for seq, value in enumerate(("here", [], False, None), 1):
        row = _loc(seq, None, t_s=float(seq))
        row["data"]["map_point"] = value
        rows.append(row)
    assert [r["seq"] for r in event_rows.counted_localizations(rows)] == [1, 2, 3]
    assert event_rows.localization_column(rows)[1] == {"t_s": 2.0, "node": None, "map_point": []}
    from test_gate_scoring import LINE_JUDGE
    verdict = gate.gate_verdict(rows[0], (0.0, 0.0), None, LINE_JUDGE)
    assert verdict["pass"] is False and "map_point must be" in verdict["reason"]
