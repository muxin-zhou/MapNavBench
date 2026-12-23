"""The checks stage: the post-run checks, each a registered ``Check``, and the run's verdict.

A check reads the finished trip (the method's records, the truth dump, report.json so far) and its result goes into
report.json under its name, in registration order. A ``guarded`` check never fails the run: an exception of its
own is recorded as ``{"error": {type, message}, **fallback}`` in its place. ``verdict`` then reads the checks'
results and sets the run's status, ``method_failure`` and ``provider_failure``.

A new check is one ``register(Check(...))``; a name is registered once (``CheckRefused`` otherwise).

Nothing here imports ``episode``.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys
from typing import TYPE_CHECKING, Any, Callable, List, Mapping, Optional

from mapnav_toolkit.map_parse import RECORD as MAP_PARSE_RECORD    # which parse the method used, in its records
from mapnav_agent.protocol import RESULT_FILE    # the result every harness writes into its records folder

from . import designs, gate as gates, lease, leak_scan, oracle_rows, picture_check, scoring
from .spawn import CONSOLE_LOG

if TYPE_CHECKING:
    from .pipeline import Episode

LEDGER_SUMMARY = Path("ledger") / "summary.json"    # a method's run ledger summary, in its records folder (every
                                                    # harness's, mapnav_toolkit.runtime.Ledger)
LEDGER_EVENTS = Path("ledger") / "events"           # its chain: one JSON file per event (Ledger.record)


class CheckRefused(ValueError):
    """A check that cannot be registered (its name is taken). The message starts with its code."""


@dataclass(frozen=True)
class Check:
    """One post-run check: ``name`` is its report.json key, ``compute(ep)`` its result; ``fallback`` not None makes it
    guarded (an exception is recorded, never a failed run); ``after(result)`` runs once it is recorded."""
    name: str
    compute: Callable[["Episode"], Any]
    fallback: Optional[Mapping] = None
    after: Optional[Callable[[Any], None]] = None


CHECKS: List[Check] = []


def register(check: Check) -> Check:
    if any(c.name == check.name for c in CHECKS):
        raise CheckRefused(f"CHECK_NAME_TAKEN: a post-run check named {check.name!r} is registered already; give the "
                           "new check a name of its own")
    CHECKS.append(check)
    return check


def run_checks(ep: "Episode", checks=None) -> None:
    """The method's result (report.json ``method_result``, ``ep.result``), then every check in order."""
    result_file = ep.method / RESULT_FILE
    ep.result = json.loads(result_file.read_text()) if result_file.exists() else None
    ep.report["method_result"] = ep.result
    for check in CHECKS if checks is None else checks:
        if check.fallback is None:
            value = check.compute(ep)
        else:
            try:
                value = check.compute(ep)
            except Exception as exc:  # noqa: BLE001 - a guarded check is recorded, never a failed run
                value = {"error": {"type": type(exc).__name__, "message": str(exc)}, **check.fallback}
        ep.report[check.name] = value
        if check.after is not None:
            check.after(value)


# ----- the checks ---------------------------------------------------------------------------------------------------
def config_check(spec, events: Path) -> Optional[dict]:
    """The cross-check of the harness config (C9): the config_sha256 the method computed from its own flags (its
    trip_start row, ``mapnav_agent.command.method_config_sha256``) against config.resolved.json's. None when the
    method wrote no trip_start (it never started a trip: the other checks say why); else {ok, runner, method,
    problem}."""
    from .run_records import read_events
    expected = spec.harness_config.get("config_sha256")
    try:
        rows = read_events(events)["rows"]
    except (OSError, ValueError) as exc:
        return {"ok": False, "runner": expected, "method": None, "problem": f"its events are unreadable: {exc}"}
    start = next((r for r in rows if r.get("kind") == "trip_start"), None)
    if start is None:
        return None
    method = (start.get("data") or {}).get("config_sha256")
    if method == expected:
        return {"ok": True, "runner": expected, "method": method, "problem": None}
    problem = ("the method recorded no config_sha256 in trip_start" if method is None else
               f"the method's config_sha256 {method} is not config.resolved.json's {expected}: the command did not "
               "carry the config the run records")
    return {"ok": False, "runner": expected, "method": method, "problem": problem}


def caps_check(spec, result: Optional[dict], records: Path) -> dict:
    """report.json's ``caps_check`` (``scoring.caps_check``): the method's reported usage (its result.json and its run
    ledger's summary, ``<records>/ledger/summary.json``, which a method may not have written: no summary, unknown)
    against the run's caps. A summary that is there but unreadable is named in ``ledger_error`` and read as none. A
    priced cost over the cap is read against the ledger's chain (``<records>/ledger/events``,
    ``scoring.calls_started_over_cap``): within when no call started at or over the cap (``COST_THRESHOLD_RULE``); a
    chain that cannot be read is named in ``ledger_events_error`` and the cost stays over its cap."""
    from .run_records import read_json
    try:
        ledger = read_json(records / LEDGER_SUMMARY, default=None)
    except (OSError, ValueError) as exc:
        return {**scoring.caps_check(spec.caps, result, None), "ledger_error": str(exc)}
    out = scoring.caps_check(spec.caps, result, ledger)
    if out["cost_usd"]["within"] is not False:
        return out
    try:                # over the cap: the ledger's chain says whether its stop threshold held (COST_THRESHOLD_RULE)
        events = [read_json(p) for p in sorted((records / LEDGER_EVENTS).glob("*.json"))] or None
    except (OSError, ValueError) as exc:
        return {**out, "ledger_events_error": str(exc)}
    return scoring.caps_check(spec.caps, result, ledger,
                              scoring.calls_started_over_cap(events, spec.caps.get("max_cost_usd")))


def method_map_parse(method: Path, nodes_world: dict) -> Optional[dict]:
    """Which parse of the map the method used (its records' ``map_parse.json``: key, sha256, provenance), and whether
    it is the parse the evaluation side places (``placed_by_evaluation``: the node table's topology). None when the
    method wrote none (a stopped run). A file that is not a JSON object is the method's to answer for: it is recorded
    as ``{"unreadable": why, "placed_by_evaluation": null}``, never a failed check, and the map-reading check fails the
    method for it (``self_report_problem``). Since round 3, ``placed_by_evaluation`` true follows from the pre-run
    check (the plan is the evaluation side's topology, ``episode.pre_run_reading_problem``) and the map-reading check
    (the method's record is the plan); it stays for reports written before them. The file names the base reading, the
    parse the method read at its start, only: a state the method builds from it during the trip goes under its own
    name, never here (MAINTAINING 5.36)."""
    path = method / MAP_PARSE_RECORD
    if not path.is_file():
        return None
    try:
        record = json.loads(path.read_text())
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        return {"unreadable": f"{type(exc).__name__}: {exc}"[:300], "placed_by_evaluation": None}
    if not isinstance(record, dict):
        return {"unreadable": f"a JSON {type(record).__name__}, not an object", "placed_by_evaluation": None}
    placed = None if nodes_world is None else record.get("topology_sha256") == nodes_world["topology_sha256"]
    return {**record, "placed_by_evaluation": placed}


def parse_problem(read: Optional[Mapping], planned: Optional[Mapping], *, where: str = "run") -> Optional[str]:
    """Why the parse a method's records name (``read``: its ``map_parse.json``, report.json ``method_map_parse``) is not
    the reading planned for it (``planned``: {key_id, topology_sha256}, ``designs.planned_reading``; the ladder's
    ``rung_parse``): another key, the same key over another topology, a record that cannot be read, or a parse read in
    a ``where`` (run, rung) that reads none. None when it is the plan, or when the method left no record of one (a
    stopped run says nothing). The one comparison of a run's reading with its plan, the ladder's
    (``ladder.parse_problem``) and every run's (``self_report_problem``)."""
    if read is None:
        return None
    if read.get("unreadable"):
        return f"its map_parse.json is not a parse record ({read['unreadable']})"
    if planned is None:
        return f"it read the parse {str(read.get('key_id'))[:12]} in a {where} that reads none"
    if read.get("key_id") != planned["key_id"] or read.get("topology_sha256") != planned["topology_sha256"]:
        words = f"it read the parse {str(read.get('key_id'))[:12]}, not the {where}'s {planned['key_id'][:12]}"
        if read.get("topology_sha256") != planned["topology_sha256"]:
            words += (f" (topology {str(read.get('topology_sha256'))[:12]} read, {planned['topology_sha256'][:12]} "
                      "planned)")
        return words
    return None


def self_report_problem(result: Optional[dict], read: Optional[Mapping], planned: Optional[Mapping]) -> Optional[str]:
    """Why what the method says it read (its records' ``map_parse.json``, ``read``, and its result.json's
    ``map_reading.parse_sha256``) is not the reading planned before it started (``planned``, report.json
    ``planned_parse``; round 3, R), or None: ``parse_problem`` of the record (another reading, or a record that is no
    parse record), none written where one was planned, then the result's topology against the plan's. Asked only of a
    method that wrote its result and of a run whose cache entry is still the plan after it (``map_reading``): the
    disagreement is then the method's own, and fails it as a wrong reader does."""
    if planned is not None and read is None:
        return (f"it wrote no map_parse.json, though its run planned the reading {planned['key_id'][:12]} "
                f"(topology {planned['topology_sha256'][:12]})")
    problem = parse_problem(read, planned)
    if problem:
        return problem
    reading = result.get("map_reading") if isinstance(result, dict) else None
    named = reading.get("parse_sha256") if isinstance(reading, dict) else None
    if planned is not None and named != planned["topology_sha256"]:
        return (f"its result.json names the reading {str(named)[:12]}, not the planned topology "
                f"{planned['topology_sha256'][:12]} (parse {planned['key_id'][:12]})")
    return None      # a result naming a reading where none is planned: the reader check's (map_reading's problem)


def cache_after(design, options: Optional[Mapping], map_sha256: Optional[str]) -> dict:
    """The method's parse cache entry for the run's map read again once the method has exited (round 3, R), by the one
    lookup that planned it (``designs.planned_reading``): {"reading": {key_id, topology_sha256}}, or {"error": why}
    when the entry is now missing, refused, or the map's sha256 is unknown."""
    if not map_sha256:
        return {"error": "the run recorded no input map sha256 (report.json inputs_sha256.map)"}
    try:
        return {"reading": designs.planned_reading(design, options, map_sha256)}
    except ValueError as exc:
        return {"error": str(exc)}


def cache_change(planned: Mapping, after: Mapping) -> Optional[str]:
    """Why the cache entry read after the run (``after``, ``cache_after``) is not the planned reading (``planned``), or
    None when it still is: the entry was replaced, removed or broken while the run ran."""
    now = after.get("reading")
    if now == dict(planned):
        return None
    if now is None:
        return (f"the parse cache's entry {planned['key_id'][:12]} planned for the run (topology "
                f"{planned['topology_sha256'][:12]}) cannot be read after it: {after.get('error')}")
    return (f"the parse cache's entry for the run's map changed while it ran: planned {planned['key_id'][:12]} "
            f"(topology {planned['topology_sha256'][:12]}), after the run {str(now.get('key_id'))[:12]} (topology "
            f"{str(now.get('topology_sha256'))[:12]})")


def map_reading(result: Optional[dict], planned_reader: Optional[str], planned_parse: Optional[Mapping] = None,
                read: Optional[Mapping] = None, after: Optional[Mapping] = None) -> Optional[dict]:
    """report.json's ``map_reading`` (P24, fw-24; round 3, R): the method's map-reading stage as its result.json names
    it, {reader, parse_sha256, cost_usd, time_s, cached}; None when it names no reading while its row identity plans
    none (a harness that reads no parse), and when the method wrote no result (a stopped or crashed run: it failed
    already, and nothing it wrote about its reading is asked) unless the planned entry changed under it: then
    {reader null, cache_problem, cache_after}, so its record is flagged as any run's (its verdict stays a failure; an
    entry that vanished before the method read it is what makes such a method fail, and the flag says so).
    ``parse_sha256`` and ``map_parse.json`` name the base reading only, the parse the method read at its start; a
    state it builds from it during the trip goes under its own name, never there (MAINTAINING 5.36).

    Two kinds of finding, kept apart:
    - ``problem``, the method's failure (``verdict``: METHOD_FAILED, class C, its record kept and scored as a
      failure): a reader other than the one the row identity planned (``planned_reader``; "none" when it plans none),
      a result that names no reading where one is planned, and, in a run that planned a reading
      (``planned_parse``) whose cache entry is still that reading after the run (``after``, ``cache_after``), its
      own records naming another reading, a record that is not one, or none (``self_report_problem``);
    - ``cache_problem``, an evaluation-side fault: the entry is no longer the plan after the run (``cache_change``,
      with the entry as read again, ``cache_after``): the cache changed under the run, so the planned reading in its
      row identity may not be what it ran on, whatever the method says; the record is kept and scored, its
      ``integrity.parse_cache_changed`` says so (``parse_cache_integrity``, ``episode_record.record_checks``), and no
      comparison takes it (``pairing.integrity_refusal``); the method is not failed for its reading (a wrong reader
      still fails it). ``after`` None (not read again): no cache judgement, and a self-report mismatch is the
      method's."""
    if not isinstance(result, dict):     # no result: nothing it said is asked; the cache is still read again
        changed = None if planned_parse is None or after is None else cache_change(planned_parse, after)
        return None if not changed else {"reader": None, "cache_problem": changed, "cache_after": dict(after)}
    reading = result.get("map_reading")
    if not isinstance(reading, dict):
        if planned_reader is None and planned_parse is None:
            return None
        out = {"reader": None}
        if planned_reader is not None:
            out["problem"] = (f"the method names no map reading in its result.json, but the run's row identity names "
                              f"the map reader {planned_reader!r}")
    else:
        out = dict(reading)
        from mapnav_toolkit.map_parse import NO_READER
        if reading.get("reader") != (NO_READER if planned_reader is None else planned_reader):
            out["problem"] = (f"the method read the map as {reading.get('reader')!r}, but the run's row identity names "
                              f"the map reader {planned_reader!r}")
    if planned_parse is None:
        return out
    changed = None if after is None else cache_change(planned_parse, after)
    if changed:
        out["cache_problem"] = changed    # what its records say of the reading is not held against it; a wrong
        out["cache_after"] = dict(after)  # reader is still its own (the reader does not depend on the cache)
        return out
    if not out.get("problem"):
        problem = self_report_problem(result, read, planned_parse)
        if problem:
            out["problem"] = (f"the method's own records are not the reading planned before it started, while the "
                              f"parse cache still holds that reading: {problem}")
    return out


def map_reading_check(ep: "Episode") -> Optional[dict]:
    """The registered map-reading check: ``map_reading`` with the run's planned reader and reading, the method's
    ``map_parse.json`` (``method_map_parse``) and the cache entry read again now that the method has exited
    (``cache_after``, for every run that planned a reading, with a result or without one)."""
    planned = ep.report.get("planned_parse")
    after = (cache_after(ep.design, ep.spec.options, (ep.report.get("inputs_sha256") or {}).get("map"))
             if planned is not None else None)
    return map_reading(ep.result, ep.report.get("map_reader"), planned, ep.report.get("method_map_parse"), after)


def parse_cache_integrity(report: Mapping) -> dict:
    """The record's ``integrity`` entries for its map reading (round 3, R), from report.json's post check; {} for a run
    whose planned entry was the plan after it, a run that planned none, or one whose check made no judgement:
    ``parse_cache_changed`` {key_id, planned_topology_sha256, after_topology_sha256 (null: no entry could be read),
    why} when the entry read again after the run is no longer the plan (``map_reading``'s ``cache_problem``), and
    ``parse_cache_unchecked`` (the error's type) when the check raised in a run that planned a reading, so whether the
    run read its plan is unknown. Either keeps the record out of every comparison (``pairing.integrity_refusal``),
    and a diagnostic one is warned of (``./mapnav compare``): an evaluation-side fault, not the method's; the record
    is scored."""
    checked, planned = report.get("map_reading"), report.get("planned_parse")
    if not isinstance(checked, Mapping) or not isinstance(planned, Mapping):
        return {}
    if checked.get("cache_problem"):
        now = (checked.get("cache_after") or {}).get("reading")
        now = now if isinstance(now, Mapping) else {}
        return {"parse_cache_changed": {"key_id": planned["key_id"],
                                        "planned_topology_sha256": planned["topology_sha256"],
                                        "after_topology_sha256": now.get("topology_sha256"),
                                        "why": str(checked["cache_problem"])[:500]}}
    if isinstance(checked.get("error"), Mapping):
        return {"parse_cache_unchecked": str(checked["error"].get("type") or "error")}
    return {}


def announce_reading(value) -> None:
    """Print the post check's evaluation-side fault of the map reading loudly, as the leak scan prints its hits."""
    if isinstance(value, Mapping) and value.get("cache_problem"):
        print(f"MAP READING NOT AS PLANNED (the parse cache changed under the run, an evaluation-side fault; the "
              f"record is kept out of every comparison): {value['cache_problem']}", file=sys.stderr)


def events_check(path: Path, harness: str) -> dict:
    """The post-run check of the method's events (``mapnav_agent.event_check.check_file``: every row against
    mapnav.events/1 and the stream rules S1-S6), recorded in report.json (``events_check``) like the leak scan: a
    problem is recorded, not a failed run, except rows of an unknown format version, which fail the method; an error
    of the check itself is recorded as such (its registration is guarded)."""
    from mapnav_agent.event_check import check_file
    return check_file(path, harness)


register(Check("models", lambda ep: scoring.models_reported(ep.result, ep.spec.models,
                                                            [r.name for r in ep.design.roles if r.cli])))
register(Check("arrival_check", lambda ep: scoring.arrival_check(ep.result, ep.method / "events.jsonl")))
register(Check("caps_check", lambda ep: caps_check(ep.spec, ep.result, ep.method)))
register(Check("config_check", lambda ep: config_check(ep.spec, ep.method / "events.jsonl")))
register(Check("method_map_parse", lambda ep: method_map_parse(ep.method, ep.nodes_world)))
def calls_expected(design, result) -> bool:
    """Whether the leak scan requires result.json's usage to report a model call count, for each of the contract's
    roles: the run's harness has model roles (its contract's ``roles``; a free cell's too: it reports its calls, 0 or
    more) and the method wrote a result.json. A named default (pending the owner's review): a method that wrote none
    (it crashed, or was stopped and did not answer: ``scoring.method_failure``, ``episode_status``) has no count to
    read, so its records are scanned as they stand and its calls are not checked. Requiring one would make its scan
    incomplete, and a comparison refuses as a whole any pairing that holds an incomplete scan
    (``pairing.integrity_refusal``), so one crashed trip would block every table it belongs to."""
    return bool(design.roles) and result is not None


# the leak scan: recorded and printed loudly, never a failed run (C8); every call usage reports, recorded, the count
# read as written (``leak_scan.reported_call_count``) and required of a harness with model roles
register(Check("leak_scan", lambda ep: leak_scan.scan(ep.method, ep.truth / "trace",
                                                      reported_calls=leak_scan.reported_call_count(
                                                          ep.result, [r.name for r in ep.design.roles]),
                                                      extra=ep.design.contract.get("model_facing") or (),
                                                      calls_expected=calls_expected(ep.design, ep.result)),
               fallback={"clean": None}, after=leak_scan.announce))
def start_pose_drawn(ep: "Episode") -> Optional[dict]:
    """The start pose the run's map picture carries an arrow at: setting K's (``ready["start_pose_map"]``), or the
    one a labelled row whose channels hold ``start_pose`` was told (``ready["oracle_told"]["start_pose_map"]``: mip_nav's
    oracle-start-route draws K's arrow there, O105); None for a run told no start."""
    return ep.ready.get("start_pose_map") or (ep.ready.get("oracle_told") or {}).get("start_pose_map")


# where each picture a model was sent came from: recorded, never a failed run; an unverified picture keeps the record
# out of every comparison (mapnav_eval.score.integrity_refusal) and is printed loudly
def route_drawn(ep: "Episode") -> Optional[list]:
    """The told route's line a run of a row told its route may draw under its start arrow (Stage 2 Phase 0.5, arm A:
    ``picture_check.told_route_drawn`` from the approved told text and the level's reading the run read); None for a run
    told no route."""
    told = (ep.ready.get("oracle_told") or {}).get("route")
    if not told:
        return None
    return picture_check.told_route_drawn(told.get("text"), (ep.ready.get("level") or {}).get("parse"), start_pose_drawn(ep))


register(Check("pictures_check", lambda ep: picture_check.check(
    ep.method, ep.truth / "trace" / leak_scan.TRUTH_FILE, ep.report["inputs_sha256"].get("map"),
    map_path=ep.trial / "inputs" / "map.png", start_pose=start_pose_drawn(ep),
    blank=ep.design.blank_map_in(ep.spec.options), route=route_drawn(ep)),
    fallback={"counts": None}, after=picture_check.announce))
register(Check("events_check", lambda ep: events_check(ep.method / "events.jsonl", ep.design.name),
               fallback={"valid": None}))
# the channels the simulator served, by privilege (fw-16), from the eval-side truth dump: an oracle channel outside a
# labelled oracle row is a hit, recorded and printed loudly like the leak scan; registered last, so report.json's
# earlier keys keep their order
register(Check("channel_reads", lambda ep: leak_scan.channel_reads(ep.truth / "trace",
                                                                   oracle_rows.is_oracle_setting(ep.spec.setting)),
               fallback={"clean": None}, after=leak_scan.announce_channel_reads))


# The two ways Python says an import found no module: ``import a.b`` / ``importlib.import_module`` and ``from a import b``.
_NO_MODULE = re.compile(r"No module named '(mapnav_eval(?:\.\w+)*)'")
_NO_NAME = re.compile(r"cannot import name '(\w+)' from '(mapnav_eval(?:\.\w+)*)'")


def eval_client_check(console: Path, result: Optional[dict]) -> dict:
    """The evaluator modules the method tried to import (fw-5): only the staged eval client is on its PYTHONPATH
    (``spawn.method_path``), so such an import fails there, and its error, in the method's console log or its
    result.json, names the module. {ok, modules, problem}; a failed method whose error names one fails with
    ``problem`` (``verdict``)."""
    from mapnav_eval.layers import is_evaluator_module
    text = (console.read_text(errors="replace") if console.is_file() else "") + json.dumps(result)
    named = [m.group(1) for m in _NO_MODULE.finditer(text)] + [
        f"{m.group(2)}.{m.group(1)}" for m in _NO_NAME.finditer(text)]
    modules = sorted({m for m in named if is_evaluator_module(m)})
    problem = (f"EVAL_CLIENT_ONLY: the method imported {', '.join(modules)}, of the evaluator: only the eval client "
               "(mapnav_eval.layers.CLIENT) is on the method's path; fix: import mapnav_eval's client API "
               "(layers.CLIENT_API) only, and leave the evaluator to the evaluation side") if modules else None
    return {"ok": not modules, "modules": modules, "problem": problem}


register(Check("eval_client_check", lambda ep: eval_client_check(ep.trial / CONSOLE_LOG, ep.result),
               fallback={"ok": None, "modules": None, "problem": None}))
# the method's map-reading stage (P24, fw-24), appended last so report.json's earlier keys keep their order
register(Check("map_reading", map_reading_check, fallback={"reader": None}, after=announce_reading))


# ----- the verdict --------------------------------------------------------------------------------------------------
def verdict(ep: "Episode") -> None:
    """The run's status from its checks: the method's failure (its exit, its result, a stop, its arrival, its config
    and event format, a breach of a map-free or localization-free declaration, a map reading its row identity does not
    name), the provider's (class D, read from
    the method's own records), and the simulator's (``lease.simulator_failed``)."""
    report, method = ep.report, ep.method
    configured, unknown_format = report["config_check"], report["events_check"].get("unknown_format")
    stopped = ep.watchdog is not None or ep.wall_timeout or gates.gate_failed(ep.gate)
    # a stream of an unknown format: its config cannot be read either (config_check stays in the report), so the
    # failure names the format, the cause, not the config it hides
    failed = scoring.method_failure(exit_status=ep.exit_status, result=ep.result, stopped=stopped,
                                    error_terminations=designs.ERROR_TERMINATIONS, trip_exits=designs.TRIP_EXITS,
                                    arrival=report["arrival_check"], config=None if unknown_format else configured)
    if failed and report["eval_client_check"]["problem"]:    # it failed on an evaluator import: that is the cause
        failed = report["eval_client_check"]["problem"]
    if unknown_format and not failed:     # a stream the evaluation cannot read
        failed = f"the method wrote events in a format the runner does not read ({unknown_format!r})"
    if ep.map_free and not failed:    # a map-free run that showed a model the map or localized on one
        failed = scoring.map_free_breach(method / "events.jsonl", report["pictures_check"])
    if ep.place_free and not failed:  # a localization-free run that localized on the map
        failed = scoring.localization_breach(method / "events.jsonl")
    if not failed:                    # its map reading is not the one its row identity names (P24, fw-24)
        failed = (report.get("map_reading") or {}).get("problem")
    # the method's model provider failed its call (class D), read from its own records; never for a trip whose
    # config or event format already failed it (that failure is the method's)
    provider = (scoring.provider_failure(ep.result, method)
                if failed and not unknown_format and (configured or {}).get("ok", True) else None)
    report["status"] = scoring.episode_status(simulator_failed=lease.simulator_failed(ep.server_exit,
                                                                                      report["truth_dump"]),
                                              watchdog=ep.watchdog, wall_timeout=ep.wall_timeout, gate=ep.gate,
                                              method_failed=failed, provider_failed=provider is not None)
    report["method_failure"] = failed
    report["provider_failure"] = provider
    # a first request the provider refused before any output, with nothing to show whose the refusal was: the method's
    # failure, flagged so a person can look (absent otherwise: an optional field, J2)
    rejected = scoring.first_request_rejected(ep.result, method) if failed and provider is None else None
    if rejected is not None:
        report["first_request_rejected"] = rejected
    ep.failed, ep.provider = failed, provider
