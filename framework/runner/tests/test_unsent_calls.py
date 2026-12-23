"""A call refused before anything is sent is no model call (round-2 integration of W4's leak-scan call count with F1's
run-ledger charge): the usage's calls, the run ledger's count and the scan's call records agree."""
import json
import time

import pytest

from mapnav_agent.events import EventLog, RecordedGateway
from mapnav_agent.gateways import GatewayError, GatewayTurn
from mapnav_toolkit.runtime import BudgetLimits, Ledger

TURN = GatewayTurn(text="where now?", image_paths=(), channels=("request",))


def _sent_and_refused(tmp_path, *, refuse, max_session_image_bytes=None, images=()):
    import json as _json
    from mapnav_agent.events import trip_usage
    from mapnav_agent.testing.gateways import ScriptedGateway
    ledger = Ledger(BudgetLimits(max_model_calls=5), tmp_path / "ledger")
    (tmp_path / "trip").mkdir()
    events = EventLog(tmp_path / "trip" / "events.jsonl", time.monotonic, harness="toy")
    inner = ScriptedGateway(trip_dir=tmp_path / "trip", replies=["one", "two"], refuse_before_sending=refuse,
                            max_session_image_bytes=max_session_image_bytes)
    rec = RecordedGateway(inner, events, "navigator", sees=("request",), ledger=ledger)
    inner.start_trip("static", [], channels=("request",))
    rec.ask(TURN)
    with pytest.raises(GatewayError) as refused:
        rec.ask(GatewayTurn(text="look", image_paths=tuple(images), channels=("request",)))
    rows = [_json.loads(line) for line in (tmp_path / "trip" / "events.jsonl").read_text().splitlines()]
    return refused.value, trip_usage({"navigator": rec})["navigator"], ledger.summary(), rows


def _scan(tmp_path, totals):
    import json as _json
    from mapnav_runner import leak_scan, scoring
    trace = tmp_path / "trace"
    trace.mkdir(exist_ok=True)
    (trace / leak_scan.TRUTH_FILE).write_text(_json.dumps({"ref_footprint_id": "fp_nowhere_00"}))
    reported = scoring.usage_cost({"usage_by_role": {"navigator": totals}})["calls"]
    return leak_scan.scan(tmp_path / "trip", trace, reported_calls=reported)


@pytest.mark.parametrize("case", ["image_bound", "launch"])
def test_a_call_refused_before_sending_is_no_call_for_the_usage_the_ledger_or_the_scan(tmp_path, case):
    """A gateway's pre-send refusal (the session's image bound; a client that cannot be launched) makes no call record:
    it is not in the usage's calls (calls_not_sent counts it), the run ledger takes its charge back, its model_call
    start is answered by an end row, and the leak scan of the records is complete (before: reported 2 vs 1 record,
    incomplete, and the run refused for comparison)."""
    from PIL import Image
    image = tmp_path / "a.png"
    Image.new("RGB", (64, 64), (1, 2, 3)).save(image)
    exc, totals, summary, rows = (_sent_and_refused(tmp_path, refuse=(), max_session_image_bytes=10, images=[image])
                                  if case == "image_bound" else _sent_and_refused(tmp_path, refuse=(2,)))
    assert exc.sent is False and exc.record_path is None
    assert totals["calls"] == 1 and totals["calls_not_sent"] == 1 and totals["errors"] == 0
    assert summary["counts"]["model_calls"] == 1 and summary["usage_pending"] == 0
    starts = [r for r in rows if r["kind"] == "model_call" and r["phase"] == "start"]
    ends = [r for r in rows if r["kind"] == "model_call" and r["phase"] == "end"]
    assert len(starts) == len(ends) == 2 and ends[-1]["data"]["ok"] is False
    scanned = _scan(tmp_path, totals)
    assert scanned["incomplete"] is None and scanned["call_records"] == scanned["calls_reported"] == 1, scanned


def test_a_sent_call_without_its_record_still_makes_the_scan_incomplete(tmp_path):
    """The other side of the rule: a call that was sent and failed (its record made) is a call; with its record gone
    the scan is incomplete, as W4 intends."""
    import shutil
    from mapnav_agent.events import trip_usage
    from mapnav_agent.testing.gateways import ScriptedGateway
    (tmp_path / "trip").mkdir()
    events = EventLog(tmp_path / "trip" / "events.jsonl", time.monotonic, harness="toy")
    inner = ScriptedGateway(trip_dir=tmp_path / "trip", replies=["one", GatewayError("timed out", kind="timeout")])
    rec = RecordedGateway(inner, events, "navigator", sees=("request",), ledger=None)
    inner.start_trip("static", [], channels=("request",))
    rec.ask(TURN)
    with pytest.raises(GatewayError) as failed:
        rec.ask(TURN)
    assert failed.value.sent is True and failed.value.record_path is not None
    totals = trip_usage({"navigator": rec})["navigator"]
    assert totals["calls"] == 2 and totals["errors"] == 1 and "calls_not_sent" not in totals
    assert _scan(tmp_path, totals)["incomplete"] is None
    shutil.rmtree(failed.value.record_path)
    assert _scan(tmp_path, totals)["incomplete"]
