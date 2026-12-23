"""The Claude seat's usage can never silently go low: MIP's recorder reads each call's usage from the CLI's session file, so the session
history stays on (trip.CLI_ENVIRONMENT), and a trip whose session file is not there has its usage unknown, says so (result.json
usage_source "missing") and is kept out of every comparison.

On the real pinned CLI and MIP's scripted endpoint, through the relay of wire_capture.py, which gives the scripted model a usage the
endpoint does not (it reports zeros): each answer's message_start says 3 input tokens and its message_delta 7 output tokens, so the CLI's
stream has a message's output as it began (0) and its session file the whole (7). The relay counts the answers, so the right totals are
known: 3 and 7 for each request the endpoint answered."""
import json

import pytest

from mapnav_eval.score import USAGE_UNKNOWN, integrity_refusal
from mapnav_runner.episode_record import record_checks
from mapnav_toolkit.runtime import BudgetLimits, Ledger

from mip_nav import trip as trip_module
from mip_nav.trip import seat_clients

from standin import needs_mip, run
from wire_capture import Relay

INPUT, OUTPUT = 3, 7
USAGE = {b'"usage": {"output_tokens": 0}}': b'"usage": {"output_tokens": %d}}' % OUTPUT,
         b'"usage": {"input_tokens": 0, "output_tokens": 0}}': b'"usage": {"input_tokens": %d, "output_tokens": 0}}' % INPUT}
ARRIVE = ["step", {"actions": [{"declare_arrival": "here"}]}]
LOOK = ["observe", {"target": "world"}]
HISTORY_OFF = "CLAUDE_CODE_SKIP_PROMPT_HISTORY"


def a_trip(folder, *, ledger=None, moves=(LOOK, ARRIVE)):
    """(result, ledger summary, the requests the endpoint answered)."""
    needs_mip()
    relay = Relay(folder / "wire", replies=USAGE)
    ledger = ledger or Ledger(BudgetLimits())
    try:
        result, _, _ = run(folder, executable=str(relay.cli(seat_clients()["mip:cc"])), ledger=ledger, moves=list(moves))
    finally:
        relay.close()
    return result, ledger.summary(), len(relay.messages())


def clean_leak_scan():
    return {"hits_total": 0, "files_with_hits": [], "clean": True}


def a_record(result):
    """The record's integrity as the runner fills it from report.json, the method's result in it, beside a clean leak scan."""
    return record_checks({"ids": {"models": {}}}, {"leak_scan": clean_leak_scan(), "method_result": result})


def test_the_session_history_stays_on():
    assert HISTORY_OFF not in trip_module.CLI_ENVIRONMENT


def rows_of(folder):
    events = [json.loads(line) for line in (folder / "trip" / "events.jsonl").read_text().splitlines()]
    return [e["data"]["usage"] for e in events if e["kind"] == "model_call" and e["phase"] == "end"]


@pytest.mark.parametrize("name, limits, moves, calls", [("whole", BudgetLimits(), [LOOK] * 4 + [ARRIVE], 6),
                                                         ("capped", BudgetLimits(max_model_calls=3), [LOOK] * 5 + [ARRIVE], 3)])
def test_control_with_the_session_file_the_totals_and_the_ledger_are_what_the_endpoint_answered(tmp_path, name, limits, moves, calls):
    """The usage source is the CLI's session file. The session's totals are 3 and 7 tokens for each answer the endpoint gave, and the
    ledger holds exactly what result.json reports, tokens and cost, a whole session and one stopped at a cap alike (the cap's remainder
    reaches the ledger too). Each row whose figure is the stream's start figure (0 output tokens: the CLI had not written its message by
    the reply) is named in usage_rows_stream_start; every other row holds the whole message. The record is clean."""
    result, ledger, answered = a_trip(tmp_path / name, ledger=Ledger(limits), moves=moves)
    totals = result["usage_by_role"]["navigator"]
    assert result["usage_source"] == "cli_session" and answered == calls
    assert (totals["input_tokens"], totals["output_tokens"]) == (INPUT * answered, OUTPUT * answered)
    assert totals["calls_without_output_tokens"] == 0 and totals["cost_usd"] is not None
    assert (ledger["input_tokens"], ledger["output_tokens"]) == (totals["input_tokens"], totals["output_tokens"])
    assert ledger["cost_usd"] == pytest.approx(totals["cost_usd"]) and ledger["calls_without_cost"] == 0
    rows = rows_of(tmp_path / name)
    named = set(result["usage_rows_stream_start"])
    for row in rows:
        if row["call_index"] in named:
            assert row["output_tokens"] in (0, None), row
        elif row["error"] is None and row["cost_source"] == "price_table":
            assert (row["input_tokens"], row["output_tokens"]) == (INPUT, OUTPUT), row
    integrity = a_record(result)["integrity"]
    assert "usage_source" not in integrity and integrity_refusal({"integrity": integrity}) is None


def test_without_the_session_file_the_usage_is_unknown_never_low_and_no_comparison_takes_the_record(tmp_path, monkeypatch):
    """The CLI's session history off (the defect state, made on purpose): no session file, so the result names the usage source missing,
    every call's tokens and cost are null (the totals null, every call counted without them) and the ledger's cost unknown, the trip's
    record of its client's text says it found no session, and a comparison refuses the record, saying why."""
    monkeypatch.setitem(trip_module.CLI_ENVIRONMENT, HISTORY_OFF, "1")
    result, ledger, answered = a_trip(tmp_path)
    rows = result["usage_by_role"]["navigator"]
    assert answered == 3 and not (tmp_path / "trip" / "mip" / "cli_session").exists()
    assert result["usage_source"] == "missing" and rows["calls"] == 3
    for key in ("input_tokens", "output_tokens", "cost_usd"):
        assert rows[key] is None and rows[f"calls_without_{key}"] == 3, key
    assert ledger["cost_usd"] is None and ledger["output_tokens"] is None and ledger["calls_without_cost"] == 3
    assert json.loads((tmp_path / "trip" / result["client_text"]).read_text())["found"] is False
    assert result["client_text_pin"]["verdict"] == "missing" and "usage_rows_stream_start" not in result
    record = a_record(result)
    assert record["integrity"]["usage_source"] == USAGE_UNKNOWN
    why = integrity_refusal(record)
    assert why is not None and "no record of what its model calls used" in why and "usage and cost are unknown" in why
    assert integrity_refusal(record, "diagnostic") is None        # a diagnostic run is never refused here


@pytest.mark.parametrize("result", [{}, {"usage_source": "cli_session"}, {"termination": "declared_arrival"}])
def test_a_result_that_names_no_missing_usage_source_reads_as_before(result):
    """Old results (no field) and clean ones add nothing to the record's integrity."""
    integrity = a_record(result)["integrity"]
    assert "usage_source" not in integrity and integrity_refusal({"integrity": integrity}) is None


def test_during_a_trip_the_ledger_holds_every_message_the_cli_has_written_by_each_reply(tmp_path, monkeypatch):
    """At each reply the ledger catches up with the CLI's session file (env.Map2WorldEnv._catch_up): it holds at least the output of every
    message the file held when the env read it at that reply (env.SessionUsage), never only the rows' stream figures, which say 0 output
    for most calls; it never holds more than the endpoint has answered; and it ends equal to what the endpoint answered. How far the file
    trails the session is the CLI's (docs/KNOWN_GAPS.md gives it as measured)."""
    from mip_nav import env as env_module
    seen = []
    replied = env_module.Map2WorldEnv._reply

    def spy(self, *args, **kwargs):
        try:
            return replied(self, *args, **kwargs)
        finally:
            written = sum(counts["output_tokens"] for counts in self._session._messages.values())
            seen.append((len(self.rows), written, self._trip.ledger.summary()["output_tokens"]))
    monkeypatch.setattr(env_module.Map2WorldEnv, "_reply", spy)
    result, ledger, answered = a_trip(tmp_path, moves=[LOOK] * 5 + [ARRIVE])
    assert answered == 7 and len(seen) >= 5          # six moves, and the reply the session ends with
    assert any(written for _, written, _ in seen), seen          # the control: the file was read during the trip
    for calls, written, output in seen:
        assert written <= output <= OUTPUT * answered, seen
    assert ledger["output_tokens"] == result["usage_by_role"]["navigator"]["output_tokens"] == OUTPUT * answered


def test_the_settle_trues_the_ledger_up_to_what_the_result_reports_whatever_it_missed_on_the_way():
    """env.Map2WorldEnv._true_up, alone: a call the ledger did not charge (over a cap) and a session rest leave the ledger below the result;
    the true-up charges exactly the difference, tokens and cost, counting no call; a ledger already at or above the result is left as it
    is (never lowered); and an advance the catch-up took is netted out of the row that reports it (_net_of_advance)."""
    from types import SimpleNamespace
    from mip_nav import env as env_module
    ledger = Ledger(BudgetLimits())
    env = object.__new__(env_module.Map2WorldEnv)
    env._trip = SimpleNamespace(ledger=ledger, seat=SimpleNamespace(name="cc", model="claude-opus-5-5"))
    env._ledger_has, env._ledger_cost = dict.fromkeys(env_module.LEDGER_FIELDS, 0), 0.0
    env._advance, env._advance_cost = dict.fromkeys(env_module.LEDGER_FIELDS, 0), 0.0
    row = {"input_tokens": 3, "cache_read_tokens": 0, "cache_write_tokens": 0, "output_tokens": 7, "cost_usd": 0.000152}
    ledger.before_model_attempt(env_module.STAGE, 0)
    ledger.record_model_attempt({"stage": env_module.STAGE, "attempt": 0, "usage": row})
    env._took(row, row["cost_usd"])                                  # the one call the ledger charged
    env.rows = [row, dict(row)]                                     # the second: over the cap, never charged
    env.unsettled = {"tokens": {"input_tokens": 1, "cache_read_tokens": 0, "cache_write_tokens": 0, "output_tokens": 2}, "cost_usd": 0.00005}
    env._true_up()
    summary = ledger.summary()
    assert (summary["input_tokens"], summary["output_tokens"]) == (7, 16) and summary["cost_usd"] == pytest.approx(0.000354)
    assert summary["counts"]["model_calls"] == 1
    env._true_up()                                                  # at the result already: nothing more
    assert ledger.summary()["output_tokens"] == 16
    env._advance["output_tokens"], env._advance_cost = 5, 0.0001
    net = env._net_of_advance({"input_tokens": 3, "output_tokens": 7, "cost_usd": 0.000152})
    assert (net["output_tokens"], env._advance["output_tokens"]) == (2, 0) and net["cost_usd"] == pytest.approx(0.000052)


def test_a_settle_after_a_call_the_ledger_did_not_charge_leaves_the_ledger_at_the_result(tmp_path, monkeypatch):
    """env.Map2WorldEnv._settle with no call open: its rest goes to the ledger and the call over the cap the ledger never charged is
    trued up, so the ledger holds the result's totals (no session file here: nothing to catch up from)."""
    from types import SimpleNamespace
    from mip_nav import env as env_module
    monkeypatch.setenv("HOME", str(tmp_path))
    ledger = Ledger(BudgetLimits())
    env = object.__new__(env_module.Map2WorldEnv)
    env._trip = SimpleNamespace(ledger=ledger, seat=SimpleNamespace(name="cc", model="claude-opus-5-5"))
    env._ledger_has, env._ledger_cost = dict.fromkeys(env_module.LEDGER_FIELDS, 0), 0.0
    env._advance, env._advance_cost = dict.fromkeys(env_module.LEDGER_FIELDS, 0), 0.0
    env.session_seen, env._start, env.unsettled, env.ended = False, None, None, RuntimeError("the trip ended at a cap")
    row = {"input_tokens": 3, "cache_read_tokens": 0, "cache_write_tokens": 0, "output_tokens": 7, "cost_usd": 0.000152}
    ledger.before_model_attempt(env_module.STAGE, 0)
    ledger.record_model_attempt({"stage": env_module.STAGE, "attempt": 0, "usage": row})
    env._took(row, row["cost_usd"])
    env.rows = [row, dict(row)]                                     # the second: over the cap, never charged
    whole = {"input": 9, "output": 21, "cache_read": 0, "cache_write_5m": 0, "cache_write_1h": 0}
    env._settle(whole, 0.000456, "00000020-0000-4000-8000-000000000020", None, None, True, None)
    summary = ledger.summary()
    assert (summary["input_tokens"], summary["output_tokens"]) == (9, 21) and summary["cost_usd"] == pytest.approx(0.000456)


def test_the_session_reader_never_raises_on_the_file_s_content(tmp_path, monkeypatch):
    """env.SessionUsage reads on a session file whose lines include JSON that is no object, a usage number too large for an integer,
    a string usage and a line cut short: each is skipped, the messages that are whole are read."""
    from mip_nav import env as env_module
    monkeypatch.setenv("HOME", str(tmp_path))
    session_id = "00000020-0000-4000-8000-000000000020"
    path = tmp_path / ".claude" / "projects" / "-tmp-w" / f"{session_id}.jsonl"
    path.parent.mkdir(parents=True)
    good = {"type": "assistant", "message": {"id": "m1", "usage": {"input_tokens": 3, "output_tokens": 7}}}
    lines = [json.dumps(good), "[1]", "5", '"text"', json.dumps({"type": "assistant", "message": {"id": "m2", "usage": {"output_tokens": 1e400}}}),
             json.dumps({"type": "assistant", "message": {"id": "m3", "usage": {"output_tokens": "seven"}}}),
             json.dumps({"type": "assistant", "message": {"id": "m4", "usage": {"output_tokens": [7]}}})]
    path.write_text("\n".join(lines) + "\n" + '{"type": "assistant", "mess')
    reader = env_module.SessionUsage()
    assert reader.totals(session_id) == {"input_tokens": 3, "cache_read_tokens": 0, "cache_write_tokens": 0, "output_tokens": 7}
    assert reader.message(session_id, 1)["output_tokens"] == 7 and reader.message(session_id, 2) is None


def test_a_session_reader_that_fails_makes_the_usage_unknown_never_low_under_a_clean_label(tmp_path, monkeypatch):
    """The re-check's crash: the env's reader of the session file raising after its first message. The trip goes on to its end; its
    usage source is then missing (unknown), its rows' tokens and cost null and the ledger's unknown, the reason in its details, and no
    comparison takes it: no path ends with a low usage under the label cli_session."""
    from mip_nav import env as env_module
    read = env_module.SessionUsage._read

    def failing(self, session_id):
        found = read(self, session_id)
        if found and self._messages:
            raise AttributeError("'list' object has no attribute 'get'")
        return found
    monkeypatch.setattr(env_module.SessionUsage, "_read", failing)
    result, ledger, answered = a_trip(tmp_path, moves=[LOOK] * 2 + [ARRIVE])
    assert result["termination"] == "declared_arrival" and answered == 4
    assert result["usage_source"] == "missing" and "could not be read on: AttributeError" in result["details"]["usage_reader"]
    totals = result["usage_by_role"]["navigator"]
    assert totals["output_tokens"] is None and totals["cost_usd"] is None and ledger["cost_usd"] is None
    why = integrity_refusal(a_record(result))
    assert why is not None and "usage and cost are unknown" in why


def test_a_session_file_that_cannot_be_read_any_more_stops_the_reader_and_the_usage_is_unknown(tmp_path, monkeypatch):
    """env.SessionUsage: a file read once that then cannot be opened (an OSError) raises, so the env takes the reader as stopped
    (``_keep_up``) and the trip's usage reads unknown; a file never there is only not seen yet (the control)."""
    from mip_nav import env as env_module
    monkeypatch.setenv("HOME", str(tmp_path))
    session_id = "00000020-0000-4000-8000-000000000020"
    reader = env_module.SessionUsage()
    assert reader.totals(session_id) is None                       # never there: not seen, no error
    path = tmp_path / ".claude" / "projects" / "-tmp-w" / f"{session_id}.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"type": "assistant", "message": {"id": "m1", "usage": {"input_tokens": 3, "output_tokens": 7}}}) + "\n")
    assert reader.totals(session_id)["output_tokens"] == 7
    path.chmod(0)
    try:
        with pytest.raises(OSError):
            reader.totals(session_id)
        env = object.__new__(env_module.Map2WorldEnv)
        env.usage_reader_failed = False
        env._keep_up(lambda: reader.totals(session_id))
        assert str(env.usage_reader_failed).startswith("PermissionError")
    finally:
        path.chmod(0o600)
