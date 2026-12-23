"""One episode's record, status and summary (evaluation side).

mapnav_eval's scorer (``mapnav_eval.score``) scores every harness. The runner fills the record's run fields
(``run_fields``: who ran, what the harness declared, why the episode ended, what it cost, and the failure class with its
evidence), writes ``evaluation/score_inputs.json`` and scores it with ``mapnav_eval.score.score_inputs``, so a
re-score (``python -m mapnav_eval.score <run>/evaluation/score_inputs.json``) runs the same code.

A false arrival (the record's ``outcome.false_arrival``, mapnav_eval's one rule ``score.false_arrival``) is a declared
arrival beyond the headline zone; the summary shows it next to success.

Success needs a declared arrival within the headline zone AND a passed init gate (setting U: the method's first
localization passes the start check, ``gate.gate_verdict``; a method that never localized has not passed it; setting K
and a labelled oracle row: given),
except in setting U for a harness whose contract declares it reads no map (``map_free``): its start check is not
applicable (``gate.not_applicable_gate``, recorded so in the record's ``localization.initial.gate``, report.json's
``init_gate`` and the summary's ``start_check``, never as passed), so its success is the declared arrival within the
headline zone alone. Such a harness fails as a method if it showed a model the map or localized on one
(``map_free_breach``). The zones are the episode's area's (owner decision O25: success zones have a scale per
setting, measured from the goal's footprint, ``mapnav_eval.score.success_zones``; outdoors a 3 m headline with 5 m
and 10 m columns, indoors 1.0 m with 1.5 m and 2.0 m). The summary names the columns as the record does: ``success``
(the headline zone), ``success_outer_zone`` and the ``success_zones`` they were scored at (until mapnav_eval 0.10.0
``success_harness_3m`` and ``success_footprint_10m``, the latter ``success_paper_10m`` until 2026-10-22: the readers
take every name through ``run_records.success_summary``).
``success_c17_scorer_10m`` in the summary is the C17 scorer's rule at its own 10 m (``C17_SUCCESS_M``, in both
settings), which does not ask for a declared arrival.

Status (``episode_status``) and the record's failure class:
- PLACEMENT_REJECTED / PLACEMENT_ONLY_OK: the start check failed / a placement run ended after it (no record);
- SIMULATOR_FAILED: the system ended the run (owner decision O41): the server died during the episode, or the truth
  dump after the method found it hung (or alive with a failed dump) and killed it (``episode.simulator_failed``,
  report.json's truth dump ``server_killed``); class D, ``SimCrashed``: the episode counts for no design and is run
  again;
- PROVIDER_FAILED: the method's trip ended ``gateway_error`` because its model's provider failed the call itself (an
  invalid login or one past its usage or rate limit, an outage: ``provider_failure``, read from the method's own
  records), class D, ``ProviderUnavailable`` (owner, 2026-10-22: "okay"), or because the provider refused a call,
  with an error its client typed as a refusal of the client, account or service, before the trip's model produced any
  token or made any tool call (it never reached the model: ``REFUSED_BEFORE_OUTPUT_KIND``, J2, a default pending the
  owner's review); a usage-policy refusal and every other failed call stay METHOD_FAILED, class C (a first request
  refused with no such type is flagged, ``first_request_rejected``);
- WATCHDOG_STALL, WALL_TIMEOUT: the runner stopped a silent or overlong method (class C);
- INIT_GATE_FAILED: the runner stopped the method at a failed gate (a scored outcome; never for a not-applicable
  start check);
- METHOD_FAILED: the method ended in one of its error terminations, without a result, interrupted, with an exit
  status that is not one of its trip exits (0 declared arrival, 1 ended without one), or breaking the arrival contract
  (``arrival_check``: a declared arrival in result.json <=> exactly one ``arrival_declared`` event in its events.jsonl),
  and the runner did not stop it (class C: the method broke its own contract; class D is the infrastructure's alone:
  PROVIDER_FAILED above);
- METHOD_ENDED_BEFORE_INIT: setting U, the method ended without ever localizing (a scored outcome; a map-free
  harness, whose start check is not applicable, completes instead);
- COMPLETED.

The simulator ending the episode (out of the area, the rescue limit, an episode cap: mapnav_eval's ``EpisodeEnded``)
ends the trip ``episode_ended`` (``mapnav_agent.protocol.EPISODE_ENDED``), which is no error termination (owner
decision J3, 2026-10-21): the status is the one of any trip that ended without an error (COMPLETED, or in setting U
INIT_GATE_FAILED / METHOD_ENDED_BEFORE_INIT), never METHOD_FAILED; the record is a failed trip with the simulator's end
reason as ``outcome.end_reason`` (from the truth dump, ``end_reason``) and no failure class, as mapnav_eval classifies
an episode end (``mapnav_eval.episode_end.failure_class_of``); ``mapnav_eval.score.end_reason_counts`` counts such
records by reason.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional, Sequence

from mapnav_agent.gateways import (CLIENT_REFUSAL_ERROR_TYPES, PROVIDER_FAILURE_STATUSES, PROVIDER_FIELDS,
                                   REFUSAL_KIND, REFUSED_BEFORE_OUTPUT_KIND)
from mapnav_agent.protocol import ARRIVAL_DECLARED, FRONTIER_STAGE_PREFIX, GATEWAY_ERROR, INTERRUPTED
from mapnav_eval.score import NEVER_LOCALIZED_REASON

from . import gate as gates
from .run_records import read_jsonl

OK_STATUSES = ("COMPLETED", "INIT_GATE_FAILED", "PLACEMENT_ONLY_OK")
RUNNER_END_REASONS = {"SIMULATOR_FAILED": "simulator_failed", "PROVIDER_FAILED": "provider_failed",
                      "WATCHDOG_STALL": "watchdog_stall", "WALL_TIMEOUT": "wall_timeout",
                      "INIT_GATE_FAILED": "init_gate_failed"}
CALL_RECORD_FILE = "invocation.json"   # a frontier call's record of its client's answer (mapnav_agent.gateways.base)
C17_SUCCESS_M = 10.0   # the C17 scorer's SUCCESS_M: its own rule, kept for comparison, the same in both settings
RULE = ("headline zone (success): init gate passed AND declared arrival AND d_F within the episode's headline zone "
        "(success_zones.headline_m); outer zone (success_outer_zone): the same within its outer zone "
        "(success_zones.outer_m); C17 scorer (success_c17_scorer_10m): init gate passed AND "
        f"d_F <= {C17_SUCCESS_M:g} m; in setting K the gate is given; in setting U a map-free harness has no start "
        "check (not applicable: the rules above without the gate); false arrival: declared arrival AND d_F beyond the "
        "headline zone, whatever the gate")


def arrival_check(result: Optional[dict], events_path: Path) -> dict:
    """The arrival contract of one trip, checked after it: the method's result declares arrival (``declared_arrival``
    true; no result: no declaration) <=> its events.jsonl holds exactly one ``ARRIVAL_DECLARED`` event. Returns what
    report.json records: {"declared_arrival", "arrival_events" (None when the log could not be read), "ok",
    "problem" (None when ok)}. A missing log holds no event; an unreadable one fails the check (its last line may be
    cut short, as a stopped writer leaves it)."""
    declared = bool((result or {}).get("declared_arrival"))
    try:
        events = read_jsonl(events_path, missing_ok=True, cut_ok=True)
    except (OSError, ValueError) as exc:
        return {"declared_arrival": declared, "arrival_events": None, "ok": False,
                "problem": f"its events could not be read ({type(exc).__name__}: {exc})"}
    count = sum(1 for e in events if e.get("kind") == ARRIVAL_DECLARED)
    ok = count == (1 if declared else 0)
    return {"declared_arrival": declared, "arrival_events": count, "ok": ok,
            "problem": None if ok else (f"declared_arrival {str(declared).lower()} with {count} {ARRIVAL_DECLARED} "
                                        f"event(s): exactly one per declared arrival, none otherwise")}


def method_failure(*, exit_status: Optional[int], result: Optional[dict], error_terminations, trip_exits,
                   stopped: bool, arrival: Optional[dict] = None, config: Optional[dict] = None):
    """Why the method's process failed, or None. A method whose trip ran under another harness config than the run
    records (``config``: ``episode.config_check``'s verdict) has failed, stopped or not: its row would mix configs. A
    method the runner stopped (watchdog, wall limit, failed init gate) has not failed on its own; otherwise: no result,
    an error termination, an interruption, an exit status that is not one of the harness's trip exits, or a broken
    arrival contract (``arrival``: ``arrival_check``'s verdict)."""
    if config is not None and not config["ok"]:
        return f"the method's harness config is not the run's: {config['problem']}"
    if stopped:
        return None
    if result is None:
        return "the method wrote no result.json"
    termination = result.get("termination")
    if termination in error_terminations:
        return f"the method ended with termination {termination!r}"
    if termination == INTERRUPTED:
        return "the method was interrupted, not by the runner"
    if exit_status not in trip_exits:
        return f"the method exited with status {exit_status}"
    if arrival is not None and not arrival["ok"]:
        return f"the method broke the arrival contract: {arrival['problem']}"
    return None


# What a trip that never reached its model holds (REFUSED_BEFORE_OUTPUT_KIND): every model call's usage recorded as
# these zeros, and none of these rows (a tool call, its result, an action, a localization or a declared arrival)
ZERO_USAGE_KEYS = ("input_tokens", "cache_read_tokens", "cache_write_tokens", "output_tokens", "cost_usd")
MODEL_OUTPUT_KINDS = ("tool_call", "tool_result", "action", "localization", "arrival_declared", "decision")


def never_reached_the_model(events_path: Path, *, unknown_usage: bool = False) -> bool:
    """Whether a trip's events (mapnav.events/1) show it never reached its model: at least one model call ended, every
    ended call failed (``data.ok`` false) with each of ``ZERO_USAGE_KEYS`` recorded as 0 (a null, unknown, is not
    zero), and no row of ``MODEL_OUTPUT_KINDS``. Events that cannot be read, or an old stream with no ended call, show
    nothing: False. ``unknown_usage``: a null usage passes too (the flag of ``first_request_rejected`` only, never an
    excuse: the API seats record a failed call's usage as null)."""
    try:
        events = read_jsonl(events_path, missing_ok=True, cut_ok=True)
    except (OSError, ValueError):
        return False
    ended = [e for e in events if e.get("kind") == "model_call" and e.get("phase") == "end"]
    if not ended or any(e.get("kind") in MODEL_OUTPUT_KINDS for e in events):
        return False
    for row in ended:
        data = row.get("data") if isinstance(row.get("data"), dict) else {}
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        if data.get("ok") is not False:
            return False
        for key in ZERO_USAGE_KEYS:
            value = usage.get(key)
            if unknown_usage and value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value != 0:
                return False
    return True


def provider_failure(result: Optional[dict], method_dir: Path) -> Optional[dict]:
    """The provider failure that ended a method's trip, read from the method's own records, or None. It is one exactly
    when (1) result.json ends ``gateway_error`` with an error (``details.error``, the agent core's
    ``loop.gateway_error_of``) whose ``provider`` reports an HTTP status on the list
    (``mapnav_agent.gateways.PROVIDER_FAILURE_STATUSES``) and whose ``kind`` is that status's kind, and (2) the failed
    call's record (``record_path``, a folder inside the method's records) holds ``CALL_RECORD_FILE``, whose
    ``error_kind`` and ``provider`` are the same: two records the gateway wrote apart agree. Nothing is read from a
    text; a third party's harness that does not record its gateway errors so is never a provider failure (its trip
    stays the method's failure, class C). Returns {"kind", "provider", "message", "record_path", "trace_file"}: the
    call record is the class-D evidence's trace file (it holds the client's own report beside the gateway's reading;
    the CLI's raw stdout is ``stdout.txt`` beside it).

    It is also one (kind ``REFUSED_BEFORE_OUTPUT_KIND``, J2) when the trip never reached its model and the record shows
    the refusal was of the client, the account or the service: (1) holds for any integer status with the error's own
    kind (not a usage-policy refusal, ``REFUSAL_KIND``, which stays the method's failure, class C, O3) and with an
    ``api_error`` in ``CLIENT_REFUSAL_ERROR_TYPES`` (e.g. a 402 billing_error), (2) holds with that kind, and the
    trip's events show no token produced by any call and no tool call made (``never_reached_the_model``). An excuse
    needs evidence, never the absence of it: an ``api_error`` that is null (mip_nav's recorder: its client reports the
    status alone, so the first paid mip_nav trip of 10 Nov 2026, refused 400, has none) or names the request
    (invalid_request_error, request_too_large: an oversized picture, a malformed tool list) is the method's failure,
    class C, flagged (``first_request_rejected``). ``api_error_origin`` (the CLI's "first_party") names where the API
    runs, not whose fault the error is, and is not read. A status after any token or tool call stays the method's
    failure."""
    if not isinstance(result, dict) or result.get("termination") != GATEWAY_ERROR:
        return None
    error = (result.get("details") or {}).get("error")
    if not isinstance(error, dict) or not isinstance(error.get("provider"), dict):
        return None
    provider = {key: error["provider"].get(key) for key in PROVIDER_FIELDS}
    status = provider["api_error_status"]
    if not isinstance(status, int) or isinstance(status, bool) or not isinstance(error.get("record_path"), str):
        return None
    kind = PROVIDER_FAILURE_STATUSES.get(status)
    recorded_kind = kind
    if kind is None or error.get("kind") != kind:
        recorded_kind = error.get("kind")
        typed = provider["api_error"]      # a method writes its own result.json: a list or an object here is no type
        if (not isinstance(recorded_kind, str) or recorded_kind == REFUSAL_KIND
                or not isinstance(typed, str) or typed not in CLIENT_REFUSAL_ERROR_TYPES
                or not never_reached_the_model(Path(method_dir) / "events.jsonl")):
            return None
        kind = REFUSED_BEFORE_OUTPUT_KIND
    method_dir = Path(method_dir).resolve()
    call_dir = Path(error["record_path"]).resolve()
    if method_dir not in call_dir.parents:
        return None                      # a call record outside the method's own records is no evidence
    trace = call_dir / CALL_RECORD_FILE
    try:
        recorded = json.loads(trace.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(recorded, dict) or recorded.get("error_kind") != recorded_kind \
            or recorded.get("provider") != provider:
        return None
    return {"kind": kind, "provider": provider, "message": str(error.get("message") or ""),
            "record_path": str(call_dir), "trace_file": str(trace)}


def first_request_rejected(result: Optional[dict], method_dir: Path) -> Optional[dict]:
    """The flag a person reads on a trip the provider refused before any output when the record does not show whose the
    refusal was, or None: the trip ended ``gateway_error`` on a call refused with an integer API error status (not a
    usage-policy refusal), its events show it never reached its model (``never_reached_the_model``, a usage recorded
    as null passing as well as 0: the flag asks a person to look and excuses nothing), and
    ``provider_failure`` does not excuse it. Such a trip stays the method's failure, class C (an excuse needs evidence);
    the flag says the provider rejected its first request and the origin is unknown, so a person can look at the call
    record. Returns {"api_error_status", "api_error", "origin": "unknown", "record_path", "note"}."""
    if not isinstance(result, dict) or result.get("termination") != GATEWAY_ERROR:
        return None
    error = (result.get("details") or {}).get("error")
    if not isinstance(error, dict) or not isinstance(error.get("provider"), dict) or error.get("kind") == REFUSAL_KIND:
        return None
    status, typed = error["provider"].get("api_error_status"), error["provider"].get("api_error")
    if not isinstance(status, int) or isinstance(status, bool):
        return None
    if (not never_reached_the_model(Path(method_dir) / "events.jsonl", unknown_usage=True)
            or provider_failure(result, method_dir)):
        return None
    record = error.get("record_path") if isinstance(error.get("record_path"), str) else None
    return {"api_error_status": status, "api_error": typed if isinstance(typed, str) else None, "origin": "unknown",
            "record_path": record,
            "note": (f"the provider rejected the trip's first request before any output (api_error_status {status}, "
                     f"api_error {typed if isinstance(typed, str) else None}); the record does not show whether it "
                     f"refused the method's request or the client, account or service: origin unknown, see the call "
                     f"record {record}")}


def episode_status(*, verification_ok: bool = True, placement_only: bool = False, simulator_failed: bool = False,
                   watchdog=None, wall_timeout: bool = False, gate=None, method_failed: Optional[str] = None,
                   provider_failed: bool = False) -> str:
    """The run's status (the module's list). ``provider_failed``: the method's failure is its model provider's
    (``provider_failure``); it only names a failure ``method_failed`` already found."""
    if not verification_ok:
        return "PLACEMENT_REJECTED"
    if placement_only:
        return "PLACEMENT_ONLY_OK"
    if simulator_failed:
        return "SIMULATOR_FAILED"
    if watchdog is not None:
        return "WATCHDOG_STALL"
    if wall_timeout:
        return "WALL_TIMEOUT"
    if gates.gate_failed(gate):
        return "INIT_GATE_FAILED"
    if method_failed:
        return "PROVIDER_FAILED" if provider_failed else "METHOD_FAILED"
    if gate is None:
        return "METHOD_ENDED_BEFORE_INIT"
    return "COMPLETED"


def scoring_gate(gate, setting: str) -> dict:
    """The init gate the scorer applies, with the same keys whatever its kind: the live gate (its start check's rule
    and numbers), a failed one when a setting-U method never localized, the given start of K or a labelled oracle row,
    or setting U's not-applicable start check of a map-free harness (``pass`` null, which the scorer does not count as
    failed: ``mapnav_eval.score.score_episode`` fails success only on ``pass`` false)."""
    blank = dict.fromkeys(gates.START_CHECK_KEYS)
    if gates.is_not_applicable(gate):
        return {"pass": None, **blank, "setting": "U", "given": False,
                "status": gates.NOT_APPLICABLE, "reason": gate.get("reason") or gates.MAP_FREE_REASON}
    if gate is not None:          # the keys of the rule it was judged by (an old record's: nearest_nodes, unchanged)
        keys = gates.RULE_KEYS.get(gate.get("rule"), gates.START_CHECK_KEYS)
        out = {"pass": gate.get("pass"), **{k: gate.get(k) for k in keys},
               "setting": gate.get("setting"), "given": setting != "U"}
        if gates.is_unjudged(gate):           # P24: the evaluation side lacked what to judge it on
            out["status"] = gates.GATE_UNJUDGED
        return {**out, "reason": gate["reason"]} if gate.get("reason") else out
    # A setting-U run that never localized, scored by the runner at its end: under the rule it never met (P24:
    # ground_share). A rescore never comes here: it reads the init_gate its score_inputs.json stored, so an old record
    # keeps the nearest_nodes keys it was written with (eval/test_start_check.py's old records).
    if setting == "U":
        return {"pass": False, **dict.fromkeys(gates.GROUND_SHARE_KEYS), "rule": gates.START_CHECK_RULE,
                "share": gates.GROUND_SHARE_SHARE, "setting": "U", "given": False,
                "reason": NEVER_LOCALIZED_REASON}
    return {"pass": True, **blank, "setting": setting, "given": True}


def _known_sum(values):
    known = [float(v) for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
    return sum(known) if known else None


def result_usage(result: Optional[dict]):
    """A result's usage: ``usage_by_role`` ({role: totals}, every harness since C8: owner decision D3), else the old
    ``usage`` (one totals dict, or totals per model or role: the results before C8)."""
    result = result or {}
    by_role = result.get("usage_by_role")
    return by_role if isinstance(by_role, dict) else result.get("usage")


def usage_cost(result: Optional[dict]) -> dict:
    """The model usage a harness reported in result.json (``result_usage``: by role, or an old result's ``usage``):
    sums of the known values over its roles (null when none is known)."""
    usage = result_usage(result)
    if not isinstance(usage, dict):
        return {"calls": None, "tokens_in": None, "tokens_out": None, "latency_s": None, "usd_list_equiv": None}
    totals = [usage] if "calls" in usage else [v for v in usage.values() if isinstance(v, dict)]

    def total(key, integral=False):
        s = _known_sum(t.get(key) for t in totals)
        return None if s is None else (int(round(s)) if integral else round(s, 4))
    return {"calls": total("calls", True), "tokens_in": total("input_tokens", True),
            "tokens_out": total("output_tokens", True), "latency_s": total("elapsed_s"),
            "usd_list_equiv": total("cost_usd")}


def usage_by_role(usage, cli_roles: Sequence[str]) -> dict:
    """{role: its usage totals} from result.json ``usage`` in the shapes the harnesses write it: one totals dict (with
    ``calls``: the run's one CLI role; several roles joined by "+"), totals per role (keyed by role), or totals per
    model naming their ``role`` (several roles of one model: ``by_role``)."""
    if not isinstance(usage, dict):
        return {}
    if "calls" in usage:
        return {"+".join(cli_roles) or "*": usage}
    out = {}
    for key, totals in usage.items():
        if not isinstance(totals, dict):
            continue
        if isinstance(totals.get("by_role"), dict):
            out.update({str(r): t for r, t in totals["by_role"].items() if isinstance(t, dict)})
        else:
            out[str(totals.get("role") or key)] = totals
    return out


def models_reported(result: Optional[dict], models: dict, cli_roles: Sequence[str]) -> dict:
    """Per role whose usage holds calls through a command-line client (the agent core's client totals,
    ``mapnav_agent.gateways.client_totals``, in result.json ``usage``): ``requested`` (the run's model of that role),
    ``reported`` (the ids the client reported), ``reported_differs`` (a reported id is not the requested one: said
    here, never a failure), ``reported_not_requested``, ``calls_without_model_reported``, ``client_versions``, the
    model snapshots the client reported (``snapshots``: ``mapnav_agent.gateways.ledger.model_snapshot`` per call;
    ``calls_without_snapshot``: calls whose client reported none, every Codex CLI call; both null for a result made
    before snapshots were recorded) and ``snapshot``, the role's one snapshot when the calls that reported one all
    reported the same one (a call without one, a timed-out call among them, says nothing of it; null when no call
    reported one, or calls reported several), which the episode record keeps (``ids.models.<role>.snapshot``; owner
    decision O59). A role with no such calls is left out; {} when the result has no usage."""
    out = {}
    for role, totals in usage_by_role(result_usage(result), cli_roles).items():
        if "models_reported" not in totals:
            continue
        requested = (models.get(role) or {}).get("model")
        differs = list(totals.get("models_reported_not_requested") or [])
        snapshots, without = totals.get("model_snapshots"), totals.get("calls_without_model_snapshot")
        out[role] = {"requested": requested if requested is not None else totals.get("models_requested"),
                     "reported": totals["models_reported"], "reported_differs": bool(differs),
                     "reported_not_requested": differs,
                     "calls_without_model_reported": totals.get("calls_without_model_reported"),
                     "client_versions": totals.get("client_versions"),
                     "snapshots": snapshots, "calls_without_snapshot": without,
                     "snapshot": snapshots[0] if isinstance(snapshots, list) and len(snapshots) == 1 else None}
    return out


# What a method's usage is checked against after its trip (report.json ``caps_check``): the model calls its run ledger
# charged (``counts.model_calls`` of mapnav_toolkit.runtime.Ledger's summary: every model call, the frontier calls and
# the decision-model calls, mapnav_agent.loop.charge_model_call; the ledger already stopped the trip at the caps) and
# the cost: when the ledger holds the frontier calls (a stage named FRONTIER_STAGE_PREFIX + role in its
# ``model_usage_by_stage``) the ledger's known cost of its priced calls (``known_cost_usd``) and its unpriced calls
# alone; otherwise (no ledger summary, or a method that charges only its decision-model calls there) the cost the
# result's usage reports plus the ledger's priced calls, and both sides' unpriced calls, which are then disjoint. An
# unpriced call is counted once, never priced as zero.
MODEL_CALLS_COUNTED = ("the model calls charged on the method's run ledger (its ledger/summary.json "
                       "counts.model_calls: every frontier and decision-model call)")
UNPRICED_KEYS = ("calls_without_cost_usd", "calls_without_cost")   # a usage totals dict's unpriced calls (the agent
                                                                    # core's usage_totals, the gateways' ledger_totals)


# The cost cap is the run ledger's stop threshold (``mapnav_toolkit.runtime.Ledger.check``, its summary's
# ``threshold_semantics``: "reported-usage stop thresholds, not guaranteed caps"): the ledger checks the priced sum
# before every model call and stops the run once it has reached the cap, so the call that crosses it, and the
# session's rest charged after the trip, go over it. A run whose ledger started no call at or over the cap kept it
# (clean round, W8: five old runs ended by their $5 threshold at $5.10 to $5.18, a call of $0.08 to $0.10 and a rest
# of $0.08 to $0.12 over it, were recorded as over their cap).
COST_THRESHOLD_RULE = ("the cost cap is the run ledger's stop threshold: kept when no model call started after the "
                       "priced sum had reached it; the call that crossed it and the session's rest after the trip go "
                       "over it")


def calls_started_over_cap(events, cap) -> Optional[int]:
    """How many model calls a run ledger's events (``mapnav_toolkit.runtime.Ledger.record``'s chain, read in
    ``sequence`` order) started when the priced sum of the calls and session rests before them had already reached
    ``cap`` (USD): 0 when the threshold stopped the run as it is meant to (``COST_THRESHOLD_RULE``). An unpriced call
    adds nothing, as on the ledger. None without events or without a cap."""
    if events is None or cap is None:
        return None
    total, over = 0.0, 0
    for event in sorted(events, key=lambda e: e.get("sequence", 0)):
        kind, data = event.get("kind"), event.get("data") or {}
        if kind == "model_attempt_started":
            over += total >= cap
            continue
        if kind == "model_attempt_completed":
            cost = ((data.get("record") or {}).get("usage") or {}).get("cost_usd")
        elif kind == "model_session_rest":
            cost = (data.get("usage") or {}).get("cost_usd")
        else:
            continue
        if isinstance(cost, (int, float)) and not isinstance(cost, bool) and math.isfinite(cost):
            total += cost
    return over


def caps_check(caps: dict, result: Optional[dict], ledger: Optional[dict],
               started_over_cap: Optional[int] = None) -> dict:
    """The method's reported usage against the run's caps: ``model_calls`` (the calls charged on its run ledger,
    ``MODEL_CALLS_COUNTED``; the result's reported calls beside them, unchecked) and ``cost_usd`` (the priced calls'
    known cost, the number of unpriced calls); each with its cap and ``within`` (None when the usage is unknown: no
    ledger summary, no priced call, a ledger stage whose usage is unknown), and ``ok``: False when a usage passed its cap, None when one is unknown, else
    True. ``ledger``: the run ledger's summary (None: the method wrote none). ``started_over_cap``: the model calls the
    run ledger started at or over the cost cap (``calls_started_over_cap``; None: not read). A priced cost over the
    cap is within it when that is 0 (``COST_THRESHOLD_RULE``), and ``cost_usd`` then says so (its
    ``calls_started_at_or_over_cap`` and ``rule``); read or not, a cost at or under the cap prints as before."""
    usage = result_usage(result)        # usage_by_role (every harness since C8), else an old result's usage
    totals = ([usage] if "calls" in usage else [v for v in usage.values() if isinstance(v, dict)]) \
        if isinstance(usage, dict) else []
    reported = usage_cost(result)
    def count(value):
        return value if isinstance(value, int) and not isinstance(value, bool) else None
    charged = count(((ledger or {}).get("counts") or {}).get("model_calls"))
    ledger_unpriced = count((ledger or {}).get("calls_without_cost"))
    known = (ledger or {}).get("known_cost_usd")
    ledger_priced = (charged or 0) - (ledger_unpriced or 0) if ledger_unpriced is not None else 0
    ledger_cost = float(known) if ledger_priced > 0 and isinstance(known, (int, float)) else None
    stages = (ledger or {}).get("model_usage_by_stage")
    if (ledger or {}).get("usage_unknown_stages"):
        # a stage whose figures turned out not to be known (Ledger.record_usage_unknown): the cost is unknown, never the
        # other stages' priced sum alone (a summary without the key, every one before it, reads as before)
        priced, unpriced = None, ledger_unpriced
    elif isinstance(stages, dict) and any(str(s).startswith(FRONTIER_STAGE_PREFIX) for s in stages):
        # the method charges its frontier calls on the ledger: the ledger's priced sum and gaps are every call's (the
        # result's usage holds the same frontier calls again, priced or not)
        priced, unpriced = ledger_cost, ledger_unpriced
    else:                # the frontier calls are not on the ledger: the result's cost and gaps, and the ledger's
        priced = _known_sum([reported["usd_list_equiv"], ledger_cost])
        unpriced = _known_sum([next((t[k] for k in UNPRICED_KEYS if t.get(k) is not None), None) for t in totals]
                              + [ledger_unpriced])

    def within(value, cap):
        return None if value is None else value <= cap
    out = {"caps": dict(caps),
           "model_calls": {"charged": charged, "cap": caps["max_model_calls"],
                           "within": within(charged, caps["max_model_calls"]), "counts": MODEL_CALLS_COUNTED,
                           "reported_calls": reported["calls"]},
           "cost_usd": {"priced": None if priced is None else round(priced, 4),
                        "unpriced_calls": None if unpriced is None else int(unpriced), "cap": caps["max_cost_usd"],
                        "within": within(priced, caps["max_cost_usd"])}}
    if out["cost_usd"]["within"] is False and started_over_cap is not None:     # over: did the threshold hold?
        out["cost_usd"].update(within=started_over_cap == 0, calls_started_at_or_over_cap=int(started_over_cap),
                               rule=COST_THRESHOLD_RULE)
    checks = [out["model_calls"]["within"], out["cost_usd"]["within"]]
    out["ok"] = False if False in checks else (None if None in checks else True)
    return out


def failure_of(status: str, *, method_failed: Optional[str], watchdog, server_exit, server_log: Optional[Path],
               console: Optional[Path], provider: Optional[dict] = None, server_killed: bool = False,
               rejected: Optional[dict] = None):
    """(failure_class, evidence) of a status, classified by the harness (``mapnav_eval.episode_end.failure_record``:
    class D only for its D types, here a failed simulator, SimCrashed, dead or killed hung (``server_killed``), and the
    method's model provider failing its call, ProviderUnavailable; C for a method the runner had to stop or that
    failed), with the server's log, the failed call's record (``provider_failure``) or the method's console as trace;
    none otherwise. ``rejected``: ``first_request_rejected``'s flag, added to a failed method's problems."""
    from mapnav_eval.episode_end import failure_record
    if status == "SIMULATOR_FAILED" and server_killed and server_exit is None:
        return failure_record("SimCrashed", problems=["no truth dump from a live server: the runner killed it"],
                              message="the simulator server hung after the method's trip", trace_file=server_log)
    if status == "SIMULATOR_FAILED":
        return failure_record("SimCrashed", problems=[f"server exit status {server_exit}"],
                              message="the simulator server died during the episode", trace_file=server_log)
    if status == "PROVIDER_FAILED":
        if not provider:
            raise ValueError("status PROVIDER_FAILED without the provider failure read from the method's records")
        p = provider["provider"]
        return failure_record("ProviderUnavailable",
                              problems=[f"api_error_status {p['api_error_status']}", f"api_error {p['api_error']}",
                                        f"api_error_origin {p['api_error_origin']}", f"kind {provider['kind']}",
                                        f"call record {provider['record_path']}"],
                              message=provider["message"] or "the model's provider failed the method's call",
                              trace_file=provider["trace_file"])
    if status == "WATCHDOG_STALL":
        return failure_record("WatchdogStall",
                              problems=[f"silent for {watchdog['stalled_s']:.0f} s (limit {watchdog['limit_s']:.0f} s)",
                                        f"last event {watchdog['last_event_kind']}"],
                              message="the runner stopped a silent method", trace_file=console)
    if status == "WALL_TIMEOUT":
        return failure_record("WallTimeout", message="the method passed its wall limit (max_wall_s + the margin)",
                              trace_file=console)
    if status == "METHOD_FAILED":
        problems = [method_failed, *([rejected["note"]] if rejected else [])]
        return failure_record("MethodFailed", problems=problems, message=method_failed, trace_file=console)
    return None, None


def map_free_breach(events_path: Path, pictures_check: Optional[dict]) -> Optional[str]:
    """Why a map-free run (a harness whose contract declares it reads no map, or a run that chooses its
    ``map_free_option``: ``designs.Design.map_free_in``) broke that declaration after its trip, or None: a picture a
    frontier model was sent is the input map (``pictures_check`` counts ``map``, ``picture_check``), a model call's
    start row names a channel made from the map or placed on it (``mapnav_agent.config.MAP_CHANNELS``: a marked or
    resized map, which the picture check cannot recognise, is sent as ``map_image``), or the method localized on a map
    (``gate.first_localization`` over its events: a counted localization with a node). Any makes it a failed method
    (class C): its start check was not applied because it declared it never localizes on a map. A picture check that
    did not run (no counts) or events that cannot be read are recorded elsewhere and break nothing here."""
    counts = (pictures_check or {}).get("counts") or {}
    if isinstance(counts.get("map"), int) and counts["map"] > 0:
        return (f"the harness declares it reads no map (map_free) but sent the map to a model ({counts['map']} "
                f"picture(s), pictures_check)")
    try:
        events = read_jsonl(events_path, missing_ok=True, cut_ok=True)
    except (OSError, ValueError):
        return None
    from mapnav_agent.channels import split
    from mapnav_agent.config import MAP_CHANNELS
    for row in events:
        if not isinstance(row, dict):           # no row of mapnav.events/1: the events check fails it, not this
            continue
        data = row.get("data")
        if row.get("kind") == "model_call" and row.get("phase") == "start" and isinstance(data, dict):
            shown = [c for c in data.get("channels") or () if isinstance(c, str) and split(c)[0] in MAP_CHANNELS]
            if shown:
                return (f"the harness declares it reads no map (map_free) but a model call was sent {shown} (event "
                        f"seq {row.get('seq')})")
    first = gates.first_localization(events)
    if first is not None:
        return (f"the harness declares it reads no map (map_free) but localized on one (event seq "
                f"{first.get('seq')}, kind {first.get('kind')!r})")
    return None


def localization_breach(events_path: Path) -> Optional[str]:
    """Why a run of a harness whose contract declares it names no place on the map (``localization_free``:
    ``designs.Design.place_free_in``) broke that declaration after its trip, or None: a ``localization`` row in its
    events (counted or not, with a node or without), or in an old stream a stop_decision that localizes
    (``gate.first_localization``). Either makes it a failed method (class C): its start check was not applied because
    it declared it never localizes on the map. Events that cannot be read are recorded elsewhere and break nothing
    here."""
    try:
        events = read_jsonl(events_path, missing_ok=True, cut_ok=True)
    except (OSError, ValueError):
        return None
    for row in events:
        if isinstance(row, dict) and (row.get("kind") == gates.GATE_EVENT_KIND or gates.first_localization([row])):
            return (f"the harness declares it names no place on the map (localization_free) but localized on it "
                    f"(event seq {row.get('seq')}, kind {row.get('kind')!r})")
    return None


BLANK_MAP_UNJUDGED = ("no map was shown (a blank or withheld map): a point named without the map names no place, so it is "
                      "not judged")


def recorded_localizations(located: Optional[Sequence[dict]], trajectory, nodes_world: Optional[dict],
                           ground=None, *, map_shown: bool = True) -> dict:
    """The localizations of a run whose localizations are optional and recorded only (fw-19,
    ``designs.Design.localizing_in``), each judged at its own time, never against the start. A localization with a map
    point (P24) by its error in metres from the true position at its ``t_s`` and by the start check's ground_share rule
    around that position (``gate.judge_point``; ``ground``: the level's ``gate.ground_judge``); one with a node, as a
    diagnostic only where the level's node table is held, as the gate judges a node (``gate.judge_node``: the node
    nearest the true position then) with the rows' hop accuracy (``gate.hop_accuracy``). A row of an old record (a
    node, no point) is recorded exactly as before P24. ``never_localized`` is a diagnostic here, never a status;
    ``first_wrong``: the first localization failed the ground_share rule at its time, or (a node and no point) was not
    the true nearest node then (None without one, or without what to judge it on). A map point that is not two
    fractions in [0, 1] is recorded unjudged with its reason (``why``), never raised: the row is the method's, and the
    record is still scored. ``judged_by`` and ``share`` (P25), written together whenever a row holds a point and a
    judge is given: ``ground_share`` and the share its judge applied; with no judge (which no localizing run meets:
    ``episode.start_judge`` refuses one before it starts) the points are recorded unjudged and neither is written, so
    the record judged nothing by ground_share; ``localizations_judged_by`` and ``localizations_share`` give the rule
    and the share for the row guard. ``located``: the localization column (``event_rows.localization_column``).
    ``map_shown`` False (a blank-map run, ``designs.Design.blank_map_in``, or a run whose map is withheld,
    ``designs.Design.map_free_in``; clean round, W8): its map points are recorded
    unjudged with that reason (``BLANK_MAP_UNJUDGED``), like a run with no judge, since the picture they were named on
    holds nothing to name a place by; before, they were judged against the level's warp and one could fail its run as
    localized_wrong."""
    rows, points = [], False
    if not map_shown:
        ground = None
    for item in located or []:
        row = {"t_s": item.get("t_s"), "node": item.get("node")}
        if item.get("map_point") is not None and not map_shown:     # no map shown: recorded, never judged
            points = True
            row.update({"map_point": item["map_point"], "error_m": None, "pass": None, "why": BLANK_MAP_UNJUDGED})
        elif item.get("map_point") is not None:            # P24: judged in metres; the node only a diagnostic
            points = True
            try:
                judged = gates.judge_point(item["map_point"], item.get("t_s"), trajectory, ground)
            except ValueError as exc:                     # not two fractions in [0, 1]: recorded, unjudged
                judged = {"map_point": item["map_point"], "error_m": None, "pass": None, "why": str(exc)}
            row.update(judged if judged is not None else {"map_point": item["map_point"], "error_m": None,
                                                          "pass": None})
            if item.get("node") and nodes_world:
                true_node, d, hop, _pose = gates.judge_node(item["node"], item.get("t_s"), trajectory, nodes_world)
                row.update(true_node=true_node, true_node_distance_m=d, hops=hop)
        else:
            true_node, d, hop, _pose = gates.judge_node(item.get("node"), item.get("t_s"), trajectory, nodes_world)
            row.update(true_node=true_node, true_node_distance_m=d, hops=hop)
        rows.append(row)
    first = rows[0] if rows else None
    if first is None:
        first_wrong = None
    elif "map_point" in first:
        first_wrong = None if first["pass"] is None else not first["pass"]
    else:
        first_wrong = None if first["true_node"] is None else first["node"] != first["true_node"]
    out = {"rule": "each localization judged at its own time (gate.judge_node), none gated: optional and recorded, "
                   "fw-19",
           "localizations": rows, "never_localized": not rows, "first_wrong": first_wrong,
           "hop_accuracy": gates.hop_accuracy([r["hops"] for r in rows if r.get("true_node") is not None])}
    if points:                       # P24: what the point rows say, beside the node diagnostic
        if ground is not None:       # judged: the rule and (P25) the share, always together (a P24 record: no share)
            out["judged_by"], out["share"] = gates.GROUND_SHARE_RULE, ground.share
        known = [r for r in rows if "map_point" in r and r["pass"] is not None]
        out["rule"] = ("each localization judged at its own time, none gated (optional and recorded, fw-19): a map "
                       "point by its error in metres and the start check's ground_share rule around the true position "
                       "then (gate.judge_point, P24); a node, as a diagnostic, by gate.judge_node")
        out["point_accuracy"] = {"rule": gates.GROUND_SHARE_RULE, "judged": len(known),
                                 "passed": (sum(r["pass"] for r in known) / len(known)) if known else None,
                                 "mean_error_m": (round(sum(r["error_m"] for r in known) / len(known), 2)
                                                  if known else None),
                                 "unjudged": sum(1 for r in rows if "map_point" in r) - len(known)}
    return out


def localizations_judged_by(record: Optional[dict]) -> Optional[str]:
    """The rule a localizing run's recorded localizations were judged by (``recorded_localizations``' record): P24's
    ``ground_share`` when a row holds a map point, ``node`` (``mapnav_eval.score.NODE_JUDGED``) when only node rows were
    judged, None when none was (never localized, nothing judged). The scoring gate keeps it
    (``mapnav_eval.score.LOCALIZATIONS_JUDGED_BY``), so localizing runs of the two eras never pool."""
    from mapnav_eval.score import NODE_JUDGED
    if not isinstance(record, dict) or not record.get("localizations"):
        return None
    if record.get("judged_by"):
        return record["judged_by"]
    return NODE_JUDGED if any(r.get("true_node") is not None for r in record["localizations"]) else None


def localizations_share(record: Optional[dict]) -> Optional[float]:
    """The share a localizing run's map points were judged at (P25, ``recorded_localizations``' ``share``), None when
    they were not judged by ground_share or the record names none (a P24 record: the row guard reads it as 0.2,
    ``mapnav_eval.score.record_start_check_share``)."""
    if localizations_judged_by(record) != gates.GROUND_SHARE_RULE:
        return None
    share = record.get("share")
    return float(share) if isinstance(share, (int, float)) and not isinstance(share, bool) else None


def pointing_check(located: Optional[Sequence[dict]], start_pose_map: Optional[dict], warp,
                   start_world: Optional[dict] = None) -> dict:
    """Setting K's pointing check (P24): the first localization with a map point (``located``: the localization column)
    judged against the start the run was given (``start_pose_map``, the episode row's K start pose on the map, the
    arrow drawn on it): its error in map fractions (dfx, dfy and their length), in pixels of the level's map
    (``warp.map_size_px``) and in metres (the two points placed through the level's frame: the start nearest the true
    start ``start_world``, the point nearest that; W1b). The start check in K stays
    given. ``status``: ``judged``, ``no_map_point`` (the run made no localization with a map point) or ``unjudged``
    (no start pose on the map or no warp)."""
    from mapnav_eval.score import map_point_of, place_map_point
    item = next((x for x in located or [] if x.get("map_point") is not None), None)
    out = {"check": "the first localization with a map point against the start given on the map (setting K)",
           "status": "no_map_point", "t_s": None, "map_point": None, "given_map_point": None, "error_frac": None,
           "error_px": None, "error_m": None}
    if start_pose_map is not None:
        out["given_map_point"] = [float(start_pose_map["fx"]), float(start_pose_map["fy"])]
    if item is None:
        return out
    try:
        fx, fy = map_point_of(item["map_point"])
    except ValueError as exc:
        return {**out, "status": "unjudged", "t_s": item.get("t_s"), "map_point": item["map_point"], "why": str(exc)}
    out.update(t_s=item.get("t_s"), map_point=[fx, fy])
    if start_pose_map is None or warp is None:
        return {**out, "status": "unjudged", "why": "no start pose on the map or no warp of the level"}
    gx, gy = out["given_map_point"]
    W, H = (float(v) for v in warp.map_size_px)
    # where the level's drawing draws several places at one point, the start given is placed nearest the true start
    # and the point pointed at nearest that (W1b, R2)
    hint = None if not start_world else (float(start_world["x"]), float(start_world["y"]))
    b = place_map_point([gx, gy], warp, near=hint)
    a = place_map_point([fx, fy], warp, near=b)
    import math
    return {**out, "status": "judged",
            "error_frac": {"dfx": round(fx - gx, 5), "dfy": round(fy - gy, 5),
                           "norm": round(math.hypot(fx - gx, fy - gy), 5)},
            "error_px": round(math.hypot((fx - gx) * W, (fy - gy) * H), 1), "error_m": round(math.dist(a, b), 2)}


def end_reason(status: str, truth_end_reason: Optional[str], result: Optional[dict]) -> str:
    """The simulator's end reason, else the runner's, else the harness's termination."""
    if truth_end_reason:
        return truth_end_reason
    if status in RUNNER_END_REASONS:
        return RUNNER_END_REASONS[status]
    return (result or {}).get("termination") or "no_result"


def run_fields(record: dict, *, result: Optional[dict], status: str, truth_doc: dict, failure, wall_s: float,
               supersedes: Optional[str] = None) -> dict:
    """Fill the run fields of a new record (its ids already set). ``supersedes``: the run_id of the class-D record
    this run re-runs (``reruns``; ``outcome.rerun`` true and ``outcome.supersedes``, which pairing reads), None for a
    run that re-runs nothing."""
    out = record["outcome"]
    out["declared_arrival"] = bool((result or {}).get("declared_arrival"))   # no result: no declaration was made
    out["end_reason"] = end_reason(status, truth_doc.get("end_reason"), result)
    out["rescues"] = len(truth_doc.get("rescues") or [])
    out["rerun"] = supersedes is not None
    out["supersedes"] = supersedes
    record["cost"].update(usage_cost(result), sim_time_s=truth_doc.get("sim_time_s"), wall_time_s=round(wall_s, 3))
    record["failure_class"], record["failure"] = failure
    return record


def summary(record: dict, *, gate: dict, d_foot0, pointing: Optional[dict] = None) -> dict:
    """report.json's evaluation block, from the scored record: its success columns under the record's names, with the
    zones they were scored at; in setting K the pointing check beside the start check (``pointing``,
    ``pointing_check``; absent otherwise)."""
    not_applicable = gates.is_not_applicable(gate) or gates.is_unjudged(gate)
    o, init_ok = record["outcome"], (None if not_applicable else bool(gate.get("pass")))
    d = o["d_footprint_m"]
    return {"setting": gate.get("setting"), "init_ok": init_ok, "start_check": gates.start_check(gate),
            **({} if pointing is None else {"pointing_check": pointing}),
            "declared_arrival": o["declared_arrival"],
            "d_footprint_m": d, "d_footprint_start_m": d_foot0, "path_length_m": o["path_length_m"],
            "ref_length_m": o["ref_length_m"], "spl": o["spl"], "success": o["success"],
            "false_arrival": o["false_arrival"],
            "success_outer_zone": o["success_outer_zone"], "success_zones": o["success_zones"],
            "success_c17_scorer_10m": (None if d is None else (init_ok is not False) and d <= C17_SUCCESS_M),
            "end_reason": o["end_reason"], "failure_class": record["failure_class"],
            "record": "evaluation/episode_record.json", "rule": RULE}
