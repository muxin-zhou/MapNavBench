"""A model provider's own failure (an invalid login, one past its usage or rate limit, an outage) is class D
(``ProviderUnavailable``, status PROVIDER_FAILED; owner, 2026-10-22: "okay"), read from the method's own records: its
result.json and the failed call's record, both written by the agent core's real Claude CLI gateway here (a stand-in
transport answers with the CLI's recorded result events). A usage-policy refusal and a method's own failure stay class
C (METHOD_FAILED)."""
import json
from pathlib import Path
import shutil
import subprocess

import pytest

from mapnav_runner import scoring

FIXTURES = Path(__file__).resolve().parents[2] / "agent" / "tests" / "fixtures" / "gateway_cli"
SESSIONS = {"claude_usage_limit.jsonl": "0000000b-0000-4000-8000-00000000000b",
            "claude_safety_refusal.jsonl": "00000004-0000-4000-8000-000000000004"}


def cli_answer(name, **replace):
    """A recorded result event of the Claude CLI (the agent core's fixtures), its fields in ``replace`` replaced. Only
    the 429 usage limit was recorded on 2026-10-22; the 401 of the second smoke attempt left no saved event, so its row
    is the 429's with the status and the error's name replaced (the API's name for a 401: authentication_error)."""
    lines = (FIXTURES / name).read_text().splitlines()
    result = json.loads(lines[-1])
    result.update(replace)
    return "\n".join(lines[:-1] + [json.dumps(result)]) + "\n"


ANSWERS = {"429": cli_answer("claude_usage_limit.jsonl"),
           "401": cli_answer("claude_usage_limit.jsonl", api_error_status=401, api_error="authentication_error",
                             result="Invalid API key · Please run /login"),
           "529": cli_answer("claude_usage_limit.jsonl", api_error_status=529, api_error="overloaded_error",
                             result="API Error: Overloaded"),
           "400": cli_answer("claude_usage_limit.jsonl", api_error_status=400, api_error="invalid_request_error",
                             result="API Error: 400"),
           "refusal": cli_answer("claude_safety_refusal.jsonl")}


class Transport:
    """The CLI's answers in turn, each with exit status 1 (the real CLI's on a failure it reports), and its version."""

    def __init__(self, answers):
        self.answers, self.calls = list(answers), 0

    def __call__(self, argv, *, input_text, cwd, timeout_s, env):
        if list(argv[1:]) == ["--version"]:
            return subprocess.CompletedProcess(argv, 0, "2.1.303 (Claude Code)\n", "")
        self.calls += 1
        return subprocess.CompletedProcess(argv, 1, self.answers.pop(0), "")


def trip(method: Path, *answers, session=SESSIONS["claude_usage_limit.jsonl"], events=False, retries=None,
         rows=(), gateway=None):
    """One trip of a method whose every model call goes through the agent core: its gateway, call_model with the
    harnesses' retries, trip_ending and write_result, as every harness ends a trip. ``events``: the calls go through
    the core's RecordedGateway into a mapnav.events/1 log (events.jsonl), with ``rows`` ((kind, data) pairs) emitted
    before the call. ``gateway``: a function of the trip's records folder that makes the gateway in place of the
    Claude CLI's (``answers`` then unused). Returns (result, CLI calls)."""
    from mapnav_agent.gateways import GATEWAY_RETRIES, GatewayTurn, make_gateway
    from mapnav_agent.loop import TRIP_ENDINGS, call_model, trip_ending, write_result
    transport = Transport(answers)
    method.mkdir(parents=True, exist_ok=True)
    if gateway is not None:
        gw = gateway(method / "navigator")
    else:
        gw = make_gateway("claude", model="claude-opus-5-5", effort="low", trip_dir=str(method / "navigator"),
                          transport=transport)
        gw.new_session_id = lambda: session
    log = None
    if events:
        import time
        from mapnav_agent.events import EventLog, RecordedGateway
        log = EventLog(method / "events.jsonl", time.monotonic, harness="stand_in")
        for kind, data in rows:
            log.emit(kind, None, **data)
        gw = RecordedGateway(gw, log, "navigator", sees=("request",), ledger=None)
        gw.start_trip("STATIC", [], channels=("request",))
        ask = lambda: gw.ask(GatewayTurn("where now?", (), channels=("request",)), reason="localize")  # noqa: E731
    else:
        gw.start_trip("STATIC", [])
        ask = lambda: gw.ask(GatewayTurn("where now?", ()))  # noqa: E731
    try:
        call_model(ask, retries=GATEWAY_RETRIES if retries is None else retries,
                   on_failure=lambda exc, failure: None, details={"where": "navigator"})
        termination, details, declared = "arrival_confirmed", {}, True
    except TRIP_ENDINGS as exc:
        termination, details, declared = trip_ending(exc)
    result = {"declared_arrival": declared, "termination": termination, "details": details}
    write_result(method, result, emit=lambda *a, **k: None)
    if log is not None:
        log.close()
    return json.loads((method / "result.json").read_text()), transport.calls


def classify(result, method, console):
    """What the runner makes of a finished method (``post_checks.verdict``'s steps): its failure, status and record."""
    from mapnav_runner.designs import ERROR_TERMINATIONS, TRIP_EXITS
    failed = scoring.method_failure(exit_status=1, result=result, error_terminations=ERROR_TERMINATIONS,
                                    trip_exits=TRIP_EXITS, stopped=False)
    provider = scoring.provider_failure(result, method) if failed else None
    status = scoring.episode_status(gate={"pass": True}, method_failed=failed, provider_failed=provider is not None)
    return status, scoring.failure_of(status, method_failed=failed, watchdog=None, server_exit=None, server_log=None,
                                      console=console, provider=provider)


@pytest.fixture
def console(tmp_path):
    path = tmp_path / "method-console.log"
    path.write_text("the method's console\n")
    return path


@pytest.mark.parametrize("status", ["429", "401"])
def test_a_login_the_provider_refused_is_class_d_with_its_call_record_as_trace(tmp_path, console, status):
    """The two smoke attempts of 2026-10-22 (a 429 usage limit, then a 401 invalid login), each at its first call: one
    call (not asked again), the trip ends gateway_error, and the runner's record is class D, ProviderUnavailable, whose
    evidence names the status and holds the failed call's invocation.json with its sha256; pairing accepts it
    (check_d_evidence) and the record validates."""
    from mapnav_eval import score
    from mapnav_eval.episode_end import check_d_evidence
    method = tmp_path / "method"
    result, calls = trip(method, ANSWERS[status])
    assert calls == 1 and result["termination"] == "gateway_error"
    found = scoring.provider_failure(result, method)
    assert found is not None and found["kind"] == "provider_account"
    assert found["provider"]["api_error_status"] == int(status)
    state, (fc, evidence) = classify(result, method, console)
    assert (state, fc, evidence["type"]) == ("PROVIDER_FAILED", "D", "ProviderUnavailable")
    assert f"api_error_status {status}" in evidence["problems"] and check_d_evidence(evidence) is None
    assert Path(evidence["trace_file"]).name == "invocation.json"
    assert Path(evidence["trace_file"]).parent == Path(result["details"]["error"]["record_path"])
    assert "PROVIDER_FAILED" not in scoring.OK_STATUSES and scoring.end_reason(state, None, result) == "provider_failed"
    record = score.new_record(method="hm_lg", episode_id="e1", area="C", body="point", run_id="r1", seed=1)
    record.update(failure_class=fc, failure=evidence)
    assert score.validate(record) == []


def test_an_outage_that_lasts_through_its_retry_is_class_d(tmp_path, console):
    """An outage (529) is asked again (GATEWAY_RETRIES); when its retry fails the same way the trip ends gateway_error
    and the episode is class D like a login failure."""
    method = tmp_path / "method"
    result, calls = trip(method, ANSWERS["529"], ANSWERS["529"])
    assert calls == 2 and result["details"]["error"]["kind"] == "provider_outage"
    state, (fc, evidence) = classify(result, method, console)
    assert (state, fc, evidence["type"]) == ("PROVIDER_FAILED", "D", "ProviderUnavailable")


@pytest.mark.parametrize("answer", ["refusal", "400"])
def test_a_refusal_and_a_bad_request_stay_the_methods_failure(tmp_path, console, answer):
    """A usage-policy refusal (no api_error_status; never asked again, rule 3.15) and an error status off the list (400:
    a request made wrong) with no events to show the trip never reached its model are the method's failures:
    METHOD_FAILED, class C, MethodFailed with the console as trace."""
    method = tmp_path / "method"
    session = SESSIONS["claude_safety_refusal.jsonl" if answer == "refusal" else "claude_usage_limit.jsonl"]
    result, calls = trip(method, *[ANSWERS[answer]] * 2, session=session)
    assert result["termination"] == "gateway_error" and calls == (1 if answer == "refusal" else 2)
    assert scoring.provider_failure(result, method) is None
    state, (fc, evidence) = classify(result, method, console)
    assert (state, fc, evidence["type"], evidence["trace_file"]) == ("METHOD_FAILED", "C", "MethodFailed", str(console))


def test_a_methods_own_error_stays_class_c(tmp_path, console):
    """A trip that ended in the method's own error (a bug: termination error) or a gateway error without a provider's
    report (a CLI that could not be launched) is class C."""
    for result in ({"termination": "error", "declared_arrival": False,
                    "details": {"error": {"type": "ValueError", "message": "a bug"}}},
                   {"termination": "gateway_error", "declared_arrival": False,
                    "details": {"error": {"type": "GatewayError", "message": "CLI could not be launched",
                                          "kind": "launch", "record_path": None}}}):
        assert scoring.provider_failure(result, tmp_path) is None
        state, (fc, evidence) = classify(result, tmp_path, console)
        assert (state, fc, evidence["type"]) == ("METHOD_FAILED", "C", "MethodFailed")


def _tampered(how, result, method):
    error = result["details"]["error"]
    call = Path(error["record_path"]) / scoring.CALL_RECORD_FILE
    recorded = json.loads(call.read_text())
    if how == "no call record":
        call.unlink()
    elif how == "the call record says another status":
        call.write_text(json.dumps({**recorded, "provider": {**recorded["provider"], "api_error_status": 500}}))
    elif how == "the call record says another kind":
        call.write_text(json.dumps({**recorded, "error_kind": "failed"}))
    elif how == "a call record outside the method's records":
        outside = method.parent / "elsewhere"
        shutil.copytree(Path(error["record_path"]), outside)
        error["record_path"] = str(outside)
    elif how == "a kind its status does not have":
        error["kind"] = "provider_outage"
    elif how == "a status off the list":
        error["provider"] = {**error["provider"], "api_error_status": 418}
    elif how == "another termination":
        result["termination"] = "error"
    elif how == "a status that is not a number":
        error["provider"] = {**error["provider"], "api_error_status": "429"}
    return result


@pytest.mark.parametrize("how", ["no call record", "the call record says another status",
                                 "the call record says another kind", "a call record outside the method's records",
                                 "a kind its status does not have", "a status off the list", "another termination",
                                 "a status that is not a number"])
def test_class_d_needs_the_methods_records_to_agree(tmp_path, how):
    """The provider failure is read from two records the gateway wrote apart, result.json's error and the failed call's
    invocation.json, inside the method's records: when either is missing or they disagree it is no provider failure
    (the trip stays the method's failure, class C). Each case is a real 429 trip with one record changed; unchanged it
    is one."""
    method = tmp_path / "method"
    result, _ = trip(method, ANSWERS["429"])
    assert scoring.provider_failure(result, method) is not None
    assert scoring.provider_failure(_tampered(how, result, method), method) is None


def test_the_provider_failed_status_needs_its_evidence():
    with pytest.raises(ValueError, match="without the provider failure"):
        scoring.failure_of("PROVIDER_FAILED", method_failed="x", watchdog=None, server_exit=None, server_log=None,
                           console=None, provider=None)
    assert scoring.episode_status(gate=None, method_failed="boom", provider_failed=True) == "PROVIDER_FAILED"
    assert scoring.episode_status(gate={"pass": True}, provider_failed=True) == "COMPLETED"   # no failure, no D


REFUSED_400 = cli_answer("claude_usage_limit.jsonl", api_error_status=400, api_error=None, api_error_origin=None,
                         result="API Error: 400 Claude Code 2.1.191 does not support this model; version 2.1.280 or "
                                "newer is required.")


def _flag(result, method, console):
    """What the runner records of a trip: (status, failure class, provider failure kind or None, the flag or None,
    the record's failure problems), as post_checks and the record do."""
    found = scoring.provider_failure(result, method)
    flag = scoring.first_request_rejected(result, method)
    from mapnav_runner.designs import ERROR_TERMINATIONS, TRIP_EXITS
    failed = scoring.method_failure(exit_status=1, result=result, error_terminations=ERROR_TERMINATIONS,
                                    trip_exits=TRIP_EXITS, stopped=False)
    status = scoring.episode_status(gate={"pass": True}, method_failed=failed, provider_failed=found is not None)
    fc, evidence = scoring.failure_of(status, method_failed=failed, watchdog=None, server_exit=None, server_log=None,
                                      console=console, provider=found, rejected=None if found else flag)
    return status, fc, None if found is None else found["kind"], flag, evidence["problems"]


TYPED_402 = cli_answer("claude_usage_limit.jsonl", api_error_status=402, api_error="billing_error",
                       result="API Error: 402 credit balance too low")


def test_a_first_request_refused_with_no_type_is_the_methods_failure_flagged(tmp_path, console):
    """J2, an excuse needs evidence: the first paid mip_nav trip's shape (one call refused with status 400, no
    api_error, zero usage, no tool call) through the core's gateway and event log is the method's failure, class C,
    flagged first_request_rejected (origin unknown) in the report and the record's problems. Controls first, on the
    same trip shape: a 401 and a 529 are class D by their status; a 402 the client typed billing_error is class D
    refused_before_output."""
    from mapnav_eval.episode_end import check_d_evidence
    for name, answer, kind in (("401", ANSWERS["401"], "provider_account"), ("529", ANSWERS["529"], "provider_outage"),
                               ("402", TYPED_402, "refused_before_output")):
        method = tmp_path / name
        result, calls = trip(method, answer, events=True, retries=0)
        assert calls == 1 and scoring.never_reached_the_model(method / "events.jsonl") is True
        status, fc, found, flag, problems = _flag(result, method, console)
        assert (status, fc, found, flag) == ("PROVIDER_FAILED", "D", kind, None), name
        assert f"kind {kind}" in problems
        assert check_d_evidence(classify(result, method, console)[1][1]) is None
    found = scoring.provider_failure(trip(tmp_path / "402b", TYPED_402, events=True, retries=0)[0], tmp_path / "402b")
    assert "credit balance too low" in found["message"] and found["provider"]["api_error"] == "billing_error"
    method = tmp_path / "method"
    result, calls = trip(method, REFUSED_400, events=True, retries=0)
    assert calls == 1 and scoring.never_reached_the_model(method / "events.jsonl") is True
    status, fc, found, flag, problems = _flag(result, method, console)
    assert (status, fc, found) == ("METHOD_FAILED", "C", None)
    assert flag["api_error_status"] == 400 and flag["api_error"] is None and flag["origin"] == "unknown"
    assert flag["record_path"] == result["details"]["error"]["record_path"] and flag["note"] in problems
    assert "origin unknown" in flag["note"]
    bare, _ = trip(tmp_path / "bare", TYPED_402, retries=0)          # no events: nothing shows it never reached the model
    assert scoring.provider_failure(bare, tmp_path / "bare") is None
    assert scoring.first_request_rejected(bare, tmp_path / "bare") is None


@pytest.mark.parametrize("typed", [["billing_error"], {"billing_error": True}, 402, True, ("billing_error",)])
def test_an_error_type_that_is_not_a_string_is_no_excuse_and_no_crash(tmp_path, console, typed):
    """A method writes its own result.json: an ``api_error`` that is a list, an object or a number (a JSON value a set
    cannot hold, or one that is not a type name) is no evidence of a client refusal. The trip stays the method's
    failure, class C, flagged, and reading it never raises (a crash here left a failed episode with no record).
    Control first: the same trip with the string type is class D."""
    method = tmp_path / "method"
    result, calls = trip(method, TYPED_402, events=True, retries=0)
    assert calls == 1 and scoring.provider_failure(result, method)["kind"] == "refused_before_output"
    result = json.loads(json.dumps(result))
    result["details"]["error"]["provider"]["api_error"] = typed
    assert scoring.provider_failure(result, method) is None
    status, fc, found, flag, problems = _flag(result, method, console)
    assert (status, fc, found) == ("METHOD_FAILED", "C", None)
    assert flag["api_error"] is None and flag["api_error_status"] == 402 and flag["note"] in problems


@pytest.mark.parametrize("answer, typed", [
    (ANSWERS["400"], "invalid_request_error"),
    (cli_answer("claude_usage_limit.jsonl", api_error_status=413, api_error="request_too_large",
                api_error_origin="first_party", result="API Error: 413 request too large"), "request_too_large"),
    (cli_answer("claude_usage_limit.jsonl", api_error_status=413, api_error=None, api_error_origin="first_party",
                result="API Error: 413"), None),
    (cli_answer("claude_usage_limit.jsonl", api_error_status=422, api_error="not_a_known_type",
                api_error_origin=None, result="API Error: 422"), "not_a_known_type")])
def test_a_first_request_refused_for_the_request_or_unknown_stays_the_methods_failure(tmp_path, console, answer,
                                                                                       typed):
    """A first request the API rejected with a type that names the request (a 400 invalid_request_error, a 413
    request_too_large: too many picture bytes, a malformed tool list), with no type, or with a type not on the list,
    is the method's failure, class C, although the trip never reached its model, and flagged. Control: the 402
    billing_error above is class D through the same instrument."""
    method = tmp_path / "method"
    result, calls = trip(method, answer, events=True, retries=0)
    assert calls == 1 and scoring.never_reached_the_model(method / "events.jsonl") is True   # the shape holds
    status, fc, found, flag, problems = _flag(result, method, console)
    assert (status, fc, found) == ("METHOD_FAILED", "C", None)
    assert flag["api_error"] == typed and flag["note"] in problems


@pytest.mark.parametrize("how", ["a tool call", "a token produced"])
def test_a_typed_client_refusal_after_any_output_is_not_excused(tmp_path, console, how):
    """A 402 billing_error after the trip's model had made a tool call or produced a token stays the method's
    failure, class C, unflagged (it was not the first request)."""
    method = tmp_path / "method"
    rows = (("tool_call", {"tool": "observe", "args": {}}),) if how == "a tool call" else ()
    result, _ = trip(method, TYPED_402, events=True, retries=0, rows=rows)
    if how == "a token produced":
        events = method / "events.jsonl"
        lines = [json.loads(x) for x in events.read_text().splitlines()]
        for row in lines:
            if row["kind"] == "model_call" and row.get("phase") == "end":
                row["data"]["usage"]["input_tokens"] = 12
        events.write_text("".join(json.dumps(x) + "\n" for x in lines))
    assert scoring.never_reached_the_model(method / "events.jsonl") is False
    status, fc, found, flag, _ = _flag(result, method, console)
    assert (status, fc, found, flag) == ("METHOD_FAILED", "C", None, None)


# ----- the API seat (mapnav_agent.seats.api), its error body's type carried --------------------------------------------
def api_seat(status, body):
    """A function making the Anthropic API seat whose HTTP transport answers every POST with ``status`` and ``body``."""
    def make(trip_dir):
        from mapnav_agent import seats
        def http(url, sent, headers, timeout_s):
            return status, json.dumps(body).encode()
        return seats.make("anthropic_api", model="claude-opus-5-5", trip_dir=str(trip_dir), key_env=None, http=http)
    return make


def anthropic_error(kind):
    return {"type": "error", "error": {"type": kind, "message": "words that may quote the request"}}


@pytest.mark.parametrize("status, body, state, kind, typed", [
    (401, anthropic_error("authentication_error"), "PROVIDER_FAILED", "provider_account", "authentication_error"),
    (529, anthropic_error("overloaded_error"), "PROVIDER_FAILED", "provider_outage", "overloaded_error"),
    (402, anthropic_error("billing_error"), "METHOD_FAILED", None, "billing_error"),
    (400, anthropic_error("invalid_request_error"), "METHOD_FAILED", None, "invalid_request_error"),
    (413, anthropic_error("request_too_large"), "METHOD_FAILED", None, "request_too_large"),
    (400, {"detail": "no error object"}, "METHOD_FAILED", None, None),
    (402, {"error": {"type": "billing error: quote of the request"}}, "METHOD_FAILED", None, None)])
def test_the_api_seats_first_request_refusal_is_read_from_its_status_and_typed_error(tmp_path, console, status, body,
                                                                                      state, kind, typed):
    """Through the API seat: a 401 and a 529 are class D by their status. Its error body's type is carried as
    api_error (a short identifier only, never the message), but the seat records a failed call's usage as null
    (unknown: an error body reports none), so nothing shows the trip produced no token and no other refusal is
    excused, a 402 billing_error included: a 400 or 413 of the request, a body with no type and the 402 are the
    method's failure, flagged (the flag reads a null usage as well as 0; it excuses nothing)."""
    method = tmp_path / "method"
    result, _ = trip(method, events=True, retries=0, gateway=api_seat(status, body))
    assert result["details"]["error"]["provider"]["api_error"] == typed
    assert scoring.never_reached_the_model(method / "events.jsonl") is False
    assert scoring.never_reached_the_model(method / "events.jsonl", unknown_usage=True) is True
    got, fc, found, flag, problems = _flag(result, method, console)
    assert (got, found) == (state, kind)
    assert (flag is None) is (state == "PROVIDER_FAILED")
    if flag is not None:
        assert flag["api_error_status"] == status and flag["note"] in problems and fc == "C"
    assert "quote" not in json.dumps(result["details"]["error"]["provider"])      # the type alone, never the words


def test_the_api_seats_typed_refusal_after_a_tool_call_is_the_methods_failure(tmp_path, console):
    method = tmp_path / "method"
    result, _ = trip(method, events=True, retries=0, rows=(("tool_call", {"tool": "observe", "args": {}}),),
                     gateway=api_seat(402, anthropic_error("billing_error")))
    assert result["details"]["error"]["provider"]["api_error"] == "billing_error"
    assert _flag(result, method, console)[:4] == ("METHOD_FAILED", "C", None, None)


@pytest.mark.parametrize("how", ["a tool call", "an action", "usage not recorded", "a token produced",
                                 "a call answered", "a policy refusal", "a policy refusal with a status"])
def test_a_trip_that_reached_its_model_is_not_refused_before_output(tmp_path, console, how):
    """The rule is read from the records alone: a tool call or an action in the trip, a call whose usage is not
    recorded as zero (null is unknown, not zero), a call that produced a token, and a usage-policy refusal (no status:
    the method's failure, class C, O3) each keep the trip the method's failure."""
    method = tmp_path / "method"
    rows, answer, session = (), REFUSED_400, SESSIONS["claude_usage_limit.jsonl"]
    if how == "a tool call":
        rows = (("tool_call", {"tool": "observe", "args": {}}),)
    elif how == "an action":
        rows = (("action", {"phase": "start"}),)
    elif how == "a policy refusal":
        answer, session = ANSWERS["refusal"], SESSIONS["claude_safety_refusal.jsonl"]
    try:
        result, _ = trip(method, answer, events=True, retries=0, rows=rows, session=session)
    except Exception as exc:  # noqa: BLE001 - a row the log's schema refuses: write it by hand after the trip
        pytest.fail(f"the stand-in trip could not be made: {exc}")
    events = method / "events.jsonl"
    lines = [json.loads(x) for x in events.read_text().splitlines()]
    if how in ("usage not recorded", "a token produced", "a call answered"):
        for row in lines:
            if row["kind"] == "model_call" and row.get("phase") == "end":
                if how == "a call answered":
                    row["data"]["ok"] = True
                else:
                    row["data"]["usage"]["output_tokens"] = None if how == "usage not recorded" else 7
        events.write_text("".join(json.dumps(x) + "\n" for x in lines))
    if how == "a policy refusal with a status":       # both records agree it was refused for the usage policy
        error = result["details"]["error"]
        error["kind"] = "refusal"
        call = Path(error["record_path"]) / scoring.CALL_RECORD_FILE
        call.write_text(json.dumps({**json.loads(call.read_text()), "error_kind": "refusal"}))
    else:
        assert scoring.never_reached_the_model(events) is False
    assert scoring.provider_failure(result, method) is None
    state, (fc, _) = classify(result, method, console)
    assert (state, fc) == ("METHOD_FAILED", "C")
