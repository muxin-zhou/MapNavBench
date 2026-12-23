"""A trip's records in the agent core (mapnav_agent.events): the event log in mapnav.events/1, its schemas, the
recorded gateway, the blocked-check rows and the one usage-totals shape."""
import json
from pathlib import Path

import pytest

from mapnav_agent import events as ev
from mapnav_agent.events import EventLog, RecordedGateway, usage_by_role, usage_totals
from mapnav_agent.gateways import GatewayError, GatewayTurn
from mapnav_agent.loop import call_model, TripEnd
from mapnav_agent.testing.event_schema import assert_valid_events, row_problems, stream_problems


def _log(tmp_path, ticks=None):
    ticks = iter(ticks or [float(i) for i in range(100)])
    return EventLog(tmp_path / "events.jsonl", lambda: next(ticks), harness="hmx")


def _rows(tmp_path):
    return [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]


def _start(log):
    return log.emit("trip_start", None, **ev.trip_start_data(
        harness="hmx", setting="U", roles={"navigator": {"model": "m", "backend": "claude", "effort": "low"}},
        tools={"navigator": ["recall"]}, prompt_dir=ev.SCHEMA_DIR, version="0.1.0"))


def test_the_schema_folder_holds_exactly_the_common_kinds():
    names = sorted(p.name.split(".")[0] for p in (ev.SCHEMA_DIR / "kinds").glob("*.schema.json"))
    assert names == sorted(ev.COMMON_KINDS) and "arrival_declared" in names and "arrival_claim" not in names
    assert ev.ARRIVAL_DECLARED == "arrival_declared"


def test_the_event_log_numbers_flushes_and_names_the_format(tmp_path):
    log = _log(tmp_path, [10.0, 10.5, 12.25])
    _start(log)
    log.emit("hmx.destination", 3, place={"front"})
    rows = _rows(tmp_path)          # before close
    log.close()
    assert [(r["seq"], r["kind"], r["stop_id"], r["elapsed_s"]) for r in rows] == [
        (0, "trip_start", None, 0.5), (1, "hmx.destination", 3, 2.25)]
    assert {r["schema_version"] for r in rows} == {"mapnav.events/1"} and rows[0]["utc"].endswith("Z")
    assert rows[1]["data"] == {"place": ["front"]}
    assert_valid_events(rows, "hmx")


def test_the_writer_refuses_an_unknown_kind_and_a_missing_phase_or_role(tmp_path):
    log = _log(tmp_path)
    for kind in ("stop_decision", "hm4.destination", "hmx.", "hmx.Bad"):
        with pytest.raises(ValueError, match="unknown event kind"):
            log.emit(kind, None)
    with pytest.raises(ValueError, match="phase"):
        log.emit("model_call", None, role="navigator")
    with pytest.raises(ValueError, match="role"):
        log.emit("check", None, question="blocked")
    with pytest.raises(ValueError, match="no phase"):
        log.emit("note", None, phase="start", text="t")
    assert log.seq == 0 and _rows(tmp_path) == []


def test_the_schemas_refuse_an_unknown_kind_and_loose_data():
    base = {"schema_version": "mapnav.events/1", "seq": 0, "elapsed_s": 0.0, "utc": "2026-10-21T00:00:00Z",
            "stop_id": None}
    assert row_problems({**base, "kind": "stop_decision", "data": {}})
    assert row_problems({**base, "kind": "note", "data": {"text": "t", "extra": 1}})
    assert row_problems({**base, "kind": "note", "data": {"text": "t"}, "schema_version": "mapnav.events/2"})
    assert not row_problems({**base, "kind": "note", "data": {"text": "t"}, "x": {"anything": [1]}})
    assert not row_problems({**base, "kind": "hmx.anything", "data": {"free": True}})


def test_minor_1_2_s_step_actions_is_optional_and_a_1_1_trip_start_still_reads(tmp_path):
    """Events minor 1.2 (fw-20) adds trip_start's step_actions: written only when a step action is offered, checked as
    a non-empty list of words; a trip_start of minor 1.1 (no step_actions) and of 1.0 (no otel either) stay valid."""
    log = _log(tmp_path)
    log.emit("trip_start", None, **ev.trip_start_data(
        harness="hmx", setting="U", roles={}, tools={}, prompt_dir=ev.SCHEMA_DIR, version="0.1.0",
        step_actions=("localize",)))
    log.close()
    [row] = _rows(tmp_path)
    assert row["data"]["step_actions"] == ["localize"] and not row_problems(row)
    old = {k: v for k, v in row.items()}
    old["data"] = {k: v for k, v in row["data"].items() if k != "step_actions"}
    assert not row_problems(old)                                                     # minor 1.1
    assert not row_problems({k: v for k, v in old.items() if k != ev.OTEL_KEY})      # minor 1.0
    assert row_problems({**old, "data": {**old["data"], "step_actions": []}})       # offered none: absent, not empty
    tool = ev.SCHEMA_DIR / "kinds" / "trip_start.schema.json"
    assert "minor 1.2" in json.loads(tool.read_text())["definitions"]["data"]["properties"]["step_actions"]["description"]


def test_minor_1_3_s_map_point_is_optional_checked_and_a_node_row_of_1_2_still_reads(tmp_path):
    """Events minor 1.3 (P24, fw-24) adds a localization's map_point [fx, fy], fractions of the map picture: written only
    when given (a node row keeps its bytes), each a finite number in [0, 1] (the edges included), never a bool, NaN or
    infinity; a counted row with one needs its t_s; with it the node is optional. Rows of minor 1.2 and earlier (a node,
    no map_point) stay valid."""
    assert ev.SCHEMA_MINOR == "1.3"
    log = _log(tmp_path)
    log.emit("localization", 0, **ev.localization_data(source="localize", counted=True, node=None, loc_index=0,
                                                       t_s=1.5, map_point=(0.25, 1)))
    log.emit("localization", 0, **ev.localization_data(source="start", counted=True, node="lawn", t_s=2.0))
    log.close()
    point, node = _rows(tmp_path)
    assert point["data"]["map_point"] == [0.25, 1.0] and point["data"]["node"] is None and not row_problems(point)
    assert "map_point" not in node["data"] and not row_problems(node)                 # the node form, as in 1.2
    assert row_problems({**point, "data": {**point["data"], "map_point": [0.25, 1.5]}})
    assert row_problems({**point, "data": {**point["data"], "map_point": [0.25]}})
    assert row_problems({**point, "data": {**point["data"], "t_s": None}})            # counted: its time
    for bad in ([0.5, float("nan")], [0.5, float("inf")], [True, 0.5], [-0.01, 0.5], [0.5, 1.0001], (0.5,), "0.5,0.5",
                [0.5, 0.5, 0.5], [0.5, "0.5"]):
        with pytest.raises(ValueError, match="map_point"):
            ev.localization_data(source="localize", counted=True, node=None, t_s=0.0, map_point=bad)
    with pytest.raises(ValueError, match="t_s"):
        ev.localization_data(source="localize", counted=True, node=None, map_point=(0.5, 0.5))
    assert ev.map_point_problem([0, 0]) is None and ev.map_point_problem([1, 1]) is None
    for huge in ([10 ** 400, 0], [0, -10 ** 400]):                 # an int too large for a float: a problem, not a raise
        assert ev.map_point_problem(huge).startswith("a map_point is [fx, fy]")
        with pytest.raises(ValueError):
            ev.localization_data(source="localize", counted=True, node=None, t_s=0.0, map_point=huge)
    schema = json.loads((ev.SCHEMA_DIR / "kinds" / "localization.schema.json").read_text())
    assert "minor 1.3" in schema["definitions"]["data"]["properties"]["map_point"]["description"]


class _Gateway:
    session_id, session_index, session_image_bytes, trip_dir = None, 0, 0, "/trip"

    def __init__(self, fail=0):
        self.fail, self.calls = fail, 0

    def ask(self, turn):
        self.calls += 1
        if self.calls <= self.fail:
            raise GatewayError("boom", kind="timeout", record_path=f"/trip/calls/{self.calls:04d}")
        from mapnav_agent.gateways import GatewayReply
        return GatewayReply("reply", {"call_index": self.calls, "backend": "scripted", "model": "m"},
                            f"/trip/calls/{self.calls:04d}")


def test_a_recorded_gateway_pairs_every_ask_and_records_the_attempts(tmp_path):
    log = _log(tmp_path)
    _start(log)
    gateway = RecordedGateway(_Gateway(fail=1), log, "navigator", sees=(), ledger=None, stop_id=lambda: 4)
    reply = call_model(lambda: gateway.ask(GatewayTurn("look", (), channels=()), reason="stop"), retries=1,
                       on_failure=lambda exc, failure: None)
    assert reply.raw_text == "reply" and gateway.session_index == 0      # the rest passes through
    rows = _rows(tmp_path)
    calls = [r for r in rows if r["kind"] == "model_call"]
    assert [(r["phase"], r["data"].get("ok"), r["data"].get("attempt"), r["data"].get("final")) for r in calls] == [
        ("start", None, None, None), ("end", False, 0, False), ("start", None, None, None), ("end", True, 1, None)]
    assert calls[0]["data"]["text_sha256"] == ev.sha256_text("look") and calls[1]["data"]["record"] == "calls/0001"
    assert calls[1]["cause"] == calls[0]["seq"] and calls[3]["data"]["reply_sha256"] == ev.sha256_text("reply")
    log.emit("trip_end", None, termination="arrived", declared_arrival=True, wall_s=1.0,
             usage_by_role={}, error=None)
    assert_valid_events(tmp_path / "events.jsonl", "hmx")


def test_the_last_failed_attempt_is_final_and_ends_the_trip(tmp_path):
    log = _log(tmp_path)
    gateway = RecordedGateway(_Gateway(fail=5), log, "walker", sees=(), ledger=None)
    with pytest.raises(TripEnd):
        call_model(lambda: gateway.ask(GatewayTurn("go", (), channels=())), retries=1, on_failure=lambda exc, failure: None)
    ends = [r["data"] for r in _rows(tmp_path) if r.get("phase") == "end"]
    assert [(e["attempt"], e["final"]) for e in ends] == [(0, False), (1, True)]


class _Raising(_Gateway):
    def __init__(self, exc):
        super().__init__()
        self.exc = exc

    def ask(self, turn):
        raise self.exc


@pytest.mark.parametrize("exc", [KeyboardInterrupt(), TripEnd("wall_time"), ValueError("a bug in the backend")],
                         ids=["interrupt", "trip_end", "not_a_gateway_error"])
def test_whatever_ends_an_ask_answers_its_start_before_it_goes_on(tmp_path, exc):
    """The runner's SIGINT (KeyboardInterrupt), a TripEnd and an exception that is not a GatewayError each get the
    start's end row (ok false, the error's type), then go on unchanged: no call is left open at trip_end."""
    log = _log(tmp_path)
    _start(log)
    gateway = RecordedGateway(_Raising(exc), log, "navigator", sees=(), ledger=None)
    with pytest.raises(type(exc)) as raised:
        gateway.ask(GatewayTurn("look", (), channels=()))
    assert raised.value is exc
    log.emit("trip_end", None, termination="interrupted", declared_arrival=False, wall_s=1.0, usage_by_role={},
             error=None)
    rows = assert_valid_events(tmp_path / "events.jsonl", "hmx")
    end = rows[2]
    assert (end["kind"], end["phase"], end["cause"]) == ("model_call", "end", 1)
    assert end["data"]["ok"] is False and end["data"]["error"]["type"] == type(exc).__name__
    assert end["data"]["attempt"] is None and end["data"]["final"] is None


def test_the_stream_rules_find_an_unanswered_call_and_a_late_start(tmp_path):
    log = _log(tmp_path)
    log.emit("model_call", None, role="navigator", phase="start", reason=None, session_index=0,
             first_in_session=True, images=0, image_bytes=0, session_image_bytes=0, text_sha256="0" * 64)
    _start(log)
    log.emit("trip_end", None, termination="t", declared_arrival=False, wall_s=1.0, usage_by_role={}, error=None)
    problems = " ".join(stream_problems(_rows(tmp_path), "hmx"))
    assert "S2" in problems and "S6" in problems


def test_a_blocked_check_verdict_is_a_check_row(tmp_path):
    log = _log(tmp_path)
    _start(log)
    record = ev.blocked_check_recorder(log, lambda: 2)
    record("step", walked_m=1.0)                       # not a verdict: no row
    record("jev", state="blocked?", choice="blocked", probabilities={"blocked": 0.9, "clear": 0.1},
           confidence=0.9, record_path="jev_calls/0001")
    record("jev", state="blocked?", error="unusable reply", record_path="jev_calls/0002")
    rows = _rows(tmp_path)[1:]
    assert [(r["kind"], r["role"], r["data"]["verdict"]) for r in rows] == [
        ("check", "blocked_check", "blocked"), ("check", "blocked_check", None)]
    assert rows[1]["data"]["error"]["message"] == "unusable reply"
    assert_valid_events(_rows(tmp_path), "hmx")


def test_usage_totals_count_what_each_call_reports():
    rows = [{"input_tokens": 100, "cache_read_tokens": 80, "output_tokens": 5, "cost_usd": 0.1, "elapsed_s": 2},
            {"input_tokens": 50, "cache_read_tokens": None, "output_tokens": 1}, {}]
    totals = usage_totals(rows)
    assert totals["calls"] == 3 and totals["input_tokens"] == 150 and totals["calls_without_input_tokens"] == 1
    assert totals["cache_read_share"] == pytest.approx(0.8) and totals["cost_usd"] == pytest.approx(0.1)
    assert totals["cache_write_tokens"] is None and usage_totals([])["cache_read_share"] is None


def test_usage_by_role_keeps_every_role_in_one_shape():
    rows = [{"role": "navigator", "input_tokens": 3, "model": "a"}, {"role": "walker", "input_tokens": 1, "model": "a"},
            {"role": "navigator", "input_tokens": 2, "model": "a"}]
    by_role = usage_by_role(rows)
    assert list(by_role) == ["navigator", "walker"]
    assert by_role["navigator"]["input_tokens"] == 5 and by_role["walker"]["calls"] == 1
    assert set(by_role["navigator"]) == set(usage_totals([]))


def test_usage_totals_carry_the_client_provenance_of_the_cli_calls_only():
    """The rows of calls through a command-line client (with `client_version`) give the client versions and the models
    requested and reported; a reported id that is not its call's requested id is named, never refused; rows of no such
    call (a stand-in, a decision model) add none of these keys."""
    cli = [{"model": "claude-opus-5-5", "model_reported": "claude-opus-5-5", "client_version": "2.1.306"},
           {"model": "claude-opus-5-5", "model_reported": "claude-opus-5-5,claude-haiku-5", "client_version": None},
           {"model": "claude-opus-5-5", "model_reported": None, "client_version": "2.1.306"}]
    totals = usage_totals(cli + [{"model": "jev-test", "input_tokens": 3}])
    assert totals["client_versions"] == ["2.1.306"] and totals["calls_without_client_version"] == 1
    assert totals["models_requested"] == ["claude-opus-5-5"]
    assert totals["models_reported"] == ["claude-haiku-5", "claude-opus-5-5"]
    assert totals["models_reported_not_requested"] == ["claude-haiku-5"] and totals["calls_without_model_reported"] == 1
    assert usage_totals(cli[:1])["models_reported_not_requested"] == []
    scripted = usage_totals([{"model": "scripted", "model_reported": "scripted", "input_tokens": 1}])
    assert not {"client_versions", "models_requested", "models_reported"} & set(scripted)


# ----- rollover, rejected replies, limits, usage, the trip_end error --------------------------------------------------
def _scripted(tmp_path, replies, **kw):
    from mapnav_agent.testing.gateways import ScriptedGateway
    return ScriptedGateway(trip_dir=tmp_path / "gw", replies=replies, **kw)


def test_a_recorded_rollover_writes_its_row_before_the_new_session(tmp_path):
    """RecordedGateway.rollover: the rollover row (the reason and next image bytes of the rule's last answer through
    the wrapper, the sessions, the held context and image bytes, the handoff's hash) is written before the call that
    uses the fresh session."""
    log = _log(tmp_path)
    _start(log)
    inner = _scripted(tmp_path, ["one", "two"], context_limit_tokens=2, rollover_fraction=0.5)
    gateway = RecordedGateway(inner, log, "walker", sees=(), ledger=None, stop_id=lambda: 3)
    gateway.start_trip("static text", [], channels=())
    gateway.ask(GatewayTurn("look", (), channels=()))
    assert gateway.should_rollover(next_image_bytes=1234)
    held = inner.context_tokens_estimate()
    gateway.rollover("the handoff", channels=())
    gateway.ask(GatewayTurn("look again", (), channels=()))
    rows = _rows(tmp_path)
    kinds = [(r["kind"], r.get("phase")) for r in rows]
    assert kinds[3:5] == [("rollover", None), ("model_call", "start")]
    assert rows[3]["role"] == "walker" and rows[3]["stop_id"] == 3
    assert rows[3]["data"] == {"reason": "context", "from_session": 0, "to_session": 1, "context_tokens": held,
                               "image_bytes": 0, "next_image_bytes": 1234,
                               "handoff_sha256": ev.sha256_text("the handoff")}
    assert rows[4]["data"]["session_index"] == 1 and inner.session_index == 1
    log.emit("trip_end", None, termination="t", declared_arrival=False, wall_s=1.0, usage_by_role={}, error=None)
    assert_valid_events(tmp_path / "events.jsonl", "hmx")


def test_a_budget_that_ends_the_trip_writes_its_limit_row_first(tmp_path):
    log = _log(tmp_path)
    _start(log)
    end = ev.ended_by_limit(log, 4, name="stop_limit", value=60, limit=60, stop_id=4, stops=60)
    assert isinstance(end, TripEnd) and end.termination == "stop_limit" and end.details == {"stop_id": 4, "stops": 60}
    ev.limit_reached(log, 5, name="tool_rounds", value=3, limit=3, effect="refused_request")
    rows = _rows(tmp_path)
    assert [(r["kind"], r["stop_id"], r["data"]) for r in rows[1:]] == [
        ("limit", 4, {"name": "stop_limit", "value": 60, "limit": 60, "effect": "ended_trip"}),
        ("limit", 5, {"name": "tool_rounds", "value": 3, "limit": 3, "effect": "refused_request"})]
    assert_valid_events(rows, "hmx")


def test_one_trip_end_error_for_one_controller_failure():
    """The controller's failure details become the same trip_end error in every harness (ExecutionError, its message
    and kind), nested in a step's details or not; a recorded error keeps its keys; a bare message gets the type."""
    controller = {"kind": "invalid_action", "error": "ContractError: leg target outside the map"}
    want = {"type": "ExecutionError", "message": "ContractError: leg target outside the map", "kind": "invalid_action"}
    assert ev.trip_end_error("execution_error", {"error": controller}) == want
    assert ev.trip_end_error("execution_error", {"error": {"command": {}, "leg_ending": "error",
                                                           "controller": controller}}) == want
    assert ev.trip_end_error("error", {"error": {"type": "ValueError", "message": "m", "traceback": "tb"}}) == {
        "type": "ValueError", "message": "m", "traceback": "tb"}
    assert ev.trip_end_error("invalid_decision", {"error": "commit without a leg"}) == {
        "type": "TripError", "message": "commit without a leg"}
    assert ev.trip_end_error("arrived", {}) is None and ev.error_row(None) is None


def test_usage_by_role_counts_every_call_failed_ones_included(tmp_path):
    """trip_usage: a frontier role's calls are its model_call end rows (a failed call with its ledger row), the
    decision roles' their rows; every role named appears; a gateway that is not recorded is refused."""
    log = _log(tmp_path)
    _start(log)
    gateway = RecordedGateway(_scripted(tmp_path, [GatewayError("boom", kind="exit"), "fine"]), log, "navigator", sees=(), ledger=None)
    gateway.start_trip("static", [], channels=())
    with pytest.raises(GatewayError):
        gateway.ask(GatewayTurn("one", (), channels=()))
    gateway.ask(GatewayTurn("two", (), channels=()))
    usage = ev.trip_usage({"navigator": gateway}, {"blocked_check": [{"input_tokens": 5, "error": None}],
                                                   "step_check": []})
    assert list(usage) == ["navigator", "blocked_check", "step_check"]
    assert (usage["navigator"]["calls"], usage["navigator"]["errors"]) == (2, 1)
    assert usage["blocked_check"]["input_tokens"] == 5 and usage["step_check"]["calls"] == 0
    with pytest.raises(TypeError):
        ev.trip_usage({"navigator": gateway.wrapped})


def test_blocked_checks_reach_the_trip_through_set_record_only(tmp_path):
    log = _log(tmp_path)

    class Executor:
        def __init__(self):
            self.targets = []

        def set_record(self, record):
            self.targets.append(record)

    executor = Executor()
    rows = ev.record_blocked_checks(executor, log, lambda: 7)
    assert executor.targets == [rows]
    rows("jev", state={"s": 1}, choice="continue", probabilities={"continue": 1.0}, confidence=1.0,
         record_path="r", usage={"input_tokens": 3, "output_tokens": 1, "cost_usd": 0.001}, model="jev")
    rows("jev", state={"s": 2}, error="unusable", record_path="r2")
    assert [(r["error"], r["input_tokens"]) for r in rows.usage_rows] == [(None, 3), ("unusable", None)]
    with pytest.raises(TypeError, match="set_record"):
        ev.record_blocked_checks(object(), log)


# ----- trip_start provenance -----------------------------------------------------------------------------------------
def test_the_git_state_is_this_checkouts_head_and_its_dirt(tmp_path):
    """git_state on a repository made here: HEAD's commit (not its parent's), clean, then dirty after an edit to a
    tracked file; None outside a repository."""
    import subprocess
    repo = tmp_path / "repo"
    repo.mkdir()
    git = lambda *a: subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *a],
                                    check=True, capture_output=True, text=True).stdout.strip()
    git("init", "-q")
    (repo / "prompts").mkdir()
    (repo / "prompts" / "a.md").write_text("one")
    git("add", "-A")
    git("commit", "-q", "-m", "first")
    (repo / "prompts" / "a.md").write_text("two")
    git("commit", "-q", "-am", "second")
    head = git("rev-parse", "HEAD")
    assert head != git("rev-parse", "HEAD~1")
    assert ev.git_state(repo / "prompts") == {"commit": head, "dirty": False}
    (repo / "prompts" / "a.md").write_text("three")
    ev._GIT.clear()                                    # asked once per process: forget the clean answer
    assert ev.git_state(repo / "prompts") == {"commit": head, "dirty": True}
    outside = tmp_path / "outside"
    outside.mkdir()
    assert ev.git_state(outside) is None or ev.git_state(outside)["commit"] != head


def test_the_prompt_set_hash_is_the_one_folder_hash_and_refuses_a_missing_folder(tmp_path):
    from mapnav_eval.hashing import tree_sha256
    (tmp_path / "set").mkdir()
    (tmp_path / "set" / "turn.md").write_text("hello")
    assert ev.tree_sha256(tmp_path / "set") == tree_sha256(tmp_path / "set")
    with pytest.raises(NotADirectoryError):
        ev.tree_sha256(tmp_path / "no_such_set")
    with pytest.raises(NotADirectoryError):
        ev.trip_start_data(harness="hmx", setting="U", roles={}, tools={}, prompt_dir=tmp_path / "missing",
                           version="1")


def test_a_harness_version_comes_from_its_package_and_is_never_unknown(tmp_path, monkeypatch):
    import sys
    (tmp_path / "hm_versioned").mkdir()
    (tmp_path / "hm_versioned" / "__init__.py").write_text('__version__ = "9.9.9"\n')
    (tmp_path / "hm_unversioned").mkdir()
    (tmp_path / "hm_unversioned" / "__init__.py").write_text("")
    monkeypatch.syspath_prepend(str(tmp_path))
    assert ev.harness_version("hm_versioned") == "9.9.9"
    with pytest.raises(ValueError, match="no __version__"):
        ev.harness_version("hm_unversioned")
    for name in ("hm_versioned", "hm_unversioned"):
        sys.modules.pop(name, None)


def test_the_writer_refuses_a_non_finite_number(tmp_path):
    log = _log(tmp_path)
    for value in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="non-finite"):
            log.emit("note", None, text="t", x={"v": value})
    assert log.seq == 0 and _rows(tmp_path) == []


def test_s7_a_localization_is_counted_exactly_when_its_source_is_declared(tmp_path):
    log = _log(tmp_path)
    _start(log)
    loc = dict(facing=None, hypotheses=None, trigger=None, loc_index=None, t_s=1.0, fallback=None)
    log.emit("localization", None, source="stop", counted=True, node="a", **loc)
    log.emit("localization", None, source="reply", counted=True, node="b", **loc)       # counted, not declared
    log.emit("localization", None, source="stop", counted=False, node="c", **loc)       # declared, not counted
    rows = _rows(tmp_path)
    assert stream_problems(rows, "hmx") == []                                           # not checked without them
    problems = stream_problems(rows, "hmx", counted_sources=("stop",))
    assert [p.split(":")[0] for p in problems] == ["S7", "S7"] and "seq 2" in problems[0] and "seq 3" in problems[1]


def test_the_post_run_check_of_an_events_file(tmp_path):
    from mapnav_agent.event_check import check_file
    log = _log(tmp_path)
    _start(log)
    log.emit("trip_end", None, termination="t", declared_arrival=False, wall_s=1.0, usage_by_role={}, error=None)
    log.close()
    good = check_file(tmp_path / "events.jsonl", "hmx")
    assert good == {"format": "mapnav.events/1", "rows": 2, "problems": [], "problems_total": 0, "valid": True}
    bad = tmp_path / "bad.jsonl"
    bad.write_text((tmp_path / "events.jsonl").read_text().replace('"seq": 1', '"seq": 5') + "not json\n")
    checked = check_file(bad, "hmx")
    assert checked["valid"] is False and any("S1" in p for p in checked["problems"])
    assert any("not JSON" in p for p in checked["problems"])
    old = tmp_path / "old.jsonl"
    old.write_text('{"kind": "trip_start", "seq": 1, "data": {}}\n')
    assert check_file(old, "hmx")["valid"] is None and "old stream" in check_file(old, "hmx")["skipped"]
    future = tmp_path / "future.jsonl"
    future.write_text((tmp_path / "events.jsonl").read_text().replace("mapnav.events/1", "mapnav.events/2"))
    assert check_file(future, "hmx")["unknown_format"] == "mapnav.events/2"
    assert check_file(tmp_path / "none.jsonl", "hmx")["valid"] is None


def test_a_localization_row_has_one_form_and_a_counted_placement_needs_its_time(tmp_path):
    """mapnav_agent.events.localization_data (shared by hm_rd and hm_lg): every field the localization schema
    requires, a row that passes it; a counted placement with a node and no odometry time is refused before anything is
    written (the init gate and the localization column judge it at that time); an uncounted or nodeless row may have
    none. odometry_t_s reads a capture's odometry clock, never a bool."""
    with pytest.raises(ValueError, match="needs the odometry time"):
        ev.localization_data(source="start", counted=True, node="lawn", t_s=None)
    with pytest.raises(ValueError, match="true or false"):
        ev.localization_data(source="start", counted=1, node="lawn", t_s=0.0)
    assert ev.localization_data(source="start", counted=True, node=None)["t_s"] is None
    assert ev.localization_data(source="reply", counted=False, node="lawn")["counted"] is False
    assert ev.odometry_t_s({"t_s": 3}) == 3.0 and ev.odometry_t_s({"t_s": True}) is None
    assert ev.odometry_t_s(None) is None and ev.odometry_t_s({}) is None
    log = EventLog(tmp_path / "events.jsonl", lambda: 0.0, harness="hmx")
    log.emit("trip_start", None, **ev.trip_start_data(harness="hmx", setting="U", roles={}, tools={},
                                                      prompt_dir=ev.SCHEMA_DIR, version="0.1.0"))
    log.emit("localization", 0, **ev.localization_data(source="start", counted=True, node="lawn", facing="north",
                                                       trigger="start", loc_index=0, t_s=ev.odometry_t_s({"t_s": 2})))
    log.close()
    rows = assert_valid_events(tmp_path / "events.jsonl", "hmx", counted_sources=("start",))
    assert rows[1]["data"] == {"source": "start", "counted": True, "node": "lawn", "facing": "north",
                               "hypotheses": None, "trigger": "start", "loc_index": 0, "t_s": 2.0, "fallback": None}


def test_the_event_schemas_of_an_unknown_root_are_refused_with_a_code(monkeypatch):
    monkeypatch.setattr(ev, "SCHEMA_DIR", None)
    with pytest.raises(RuntimeError, match="^events.no_schemas: .*fix: run from a checkout or set MAPNAV_REPO"):
        ev.schema_dir()
