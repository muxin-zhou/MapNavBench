"""The score stage: the episode record and its evaluation.

``score(ep)`` builds the record (``new_record``) when the truth dump wrote the trace, fills its post-run fields from
report.json (``record_checks``) and its run fields (``scoring.run_fields``), writes
``evaluation/score_inputs.json`` and scores it with the harness scorer (``mapnav_eval.score``); a refused score is
recorded as ``scoring_refused``. A door policy the run did not run under or could not judge a door by
(``door_policy_problem``) is refused for scoring before the record is scored: the run joins no row and its method is
not failed for it. A planned map reading whose cache entry changed under the run is no such case: the record is
scored and kept, flagged in its ``integrity`` (``record_checks``), and no comparison takes it (round 3, R).

Nothing here imports ``episode``.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from mapnav_eval.sim.launch import SERVER_LOG_GLOB

from . import designs, event_rows, run_records, scoring, truth as truth_mod

if TYPE_CHECKING:
    from .pipeline import Episode


def trip_version(events: Path) -> Optional[str]:
    """The harness version the method wrote in its trip_start row (``mapnav_agent.events``), None when it wrote no
    trip_start or its events are unreadable (the config check says why)."""
    try:
        rows = run_records.read_events(events)["rows"]
    except (OSError, ValueError):
        return None
    start = next((r for r in rows if r.get("kind") == "trip_start"), None)
    version = ((start or {}).get("data") or {}).get("harness_version")
    return str(version) if version else None


def new_record(spec, rc, identity: dict, harness: dict, *, seed, t_start: str, t_end: str,
               row_identity: Optional[dict] = None, harness_version: Optional[str] = None) -> dict:
    """The episode record with its ids (``mapnav_eval.score.new_record``): ``seed`` is the value the simulator was
    reset with (the start check passes the one it gave ``client.reset``), ``repeat`` the run's repeat index; its
    ``identity`` is report.json's ``row_identity`` (``mapnav_eval.score.run_identity``), which every record of a row
    shares; its ``code_sha256`` the method's code (``episode.method_identity``) and its ``harness_version`` the
    trip_start row's (``trip_version``): with the models, its condition (owner decision O59)."""
    from mapnav_eval.score import episode_set_key, new_record as harness_record
    commit = identity.get("commit")
    return harness_record(
        identity=row_identity,
        method=spec.design,
        method_commit=None if commit is None else commit + ("+dirty" if identity["dirty_files"] else ""),
        code_sha256=identity.get("code_sha256"), harness_version=harness_version,
        harness_tag=harness.get("tag") or harness.get("commit"),
        episode_set_key=episode_set_key(truth_mod.files(spec.area, spec.split)["episodes"]),
        episode_id=spec.episode_id, seed=seed, repeat=spec.repeat, setting=spec.setting, area=spec.area,
        body=spec.body, map_level=spec.level,
        memory_mode=rc.memory_mode, run_id=spec.run_name, t_start=t_start, t_end=t_end,
        oracle_channels=list(rc.oracle_channels), row_label=rc.row_label,
        models={role: {**{k: m.get(k) for k in ("model", "backend", "effort")}, "snapshot": None}
                for role, m in spec.models.items()})


def record_checks(record: dict, report: dict) -> dict:
    """Fill a new record's post-run fields from report.json: ``integrity`` (the leak scan and the picture check,
    ``mapnav_eval.score.integrity_fields``) and each role's model ``snapshot`` (report.json ``models.<role>.snapshot``:
    the one snapshot its client reported for every call; null otherwise). A method result whose usage source is missing
    (``mapnav_agent.protocol.USAGE_SOURCE``: its client's own record of what the calls used was not there) adds
    ``integrity.usage_source`` "missing", which no comparison takes (``pairing.integrity_refusal``); a method result
    naming its client text's verdict (``CLIENT_TEXT_PIN``: a seat with a client between the harness and the model) adds
    ``integrity.client_text`` and, when it is not "pinned", its ``client_text_reasons`` (a value that is no verdict is
    "unpinned", saying so), which no comparison takes either; a result without either field adds nothing. A run whose
    planned map reading's cache entry changed under it, or whose map-reading check raised, adds
    ``integrity.parse_cache_changed`` or ``parse_cache_unchecked`` (``post_checks.parse_cache_integrity``), which no
    comparison takes either (round 3, R)."""
    from mapnav_agent.protocol import (CLIENT_TEXT_PIN, CLIENT_TEXT_PINNED, CLIENT_TEXT_UNPINNED, CLIENT_TEXT_VERDICTS, USAGE_SOURCE,
                                       USAGE_SOURCE_MISSING)
    from mapnav_eval.score import USAGE_UNKNOWN, integrity_fields
    record["integrity"] = integrity_fields(report.get("leak_scan"), report.get("pictures_check"),
                                           report.get("channel_reads"))
    result = report.get("method_result")
    if isinstance(result, dict) and result.get(USAGE_SOURCE) == USAGE_SOURCE_MISSING:
        record["integrity"]["usage_source"] = USAGE_UNKNOWN
    pin = result.get(CLIENT_TEXT_PIN) if isinstance(result, dict) else None
    if pin is not None:                 # a seat with a client between the harness and the model: its text's verdict
        verdict = pin.get("verdict") if isinstance(pin, dict) else None
        reasons = pin.get("reasons") if isinstance(pin, dict) else None
        record["integrity"]["client_text"] = verdict if verdict in CLIENT_TEXT_VERDICTS else CLIENT_TEXT_UNPINNED
        if record["integrity"]["client_text"] != CLIENT_TEXT_PINNED:
            record["integrity"]["client_text_reasons"] = (
                [str(r) for r in reasons] if isinstance(reasons, list) and reasons
                else [f"the result's client_text_pin is not a verdict of {list(CLIENT_TEXT_VERDICTS)}: {pin!r}"[:300]])
    from .post_checks import parse_cache_integrity
    record["integrity"].update(parse_cache_integrity(report))   # round 3, R: the planned reading's entry changed
    for role, model in record["ids"]["models"].items():
        model["snapshot"] = ((report.get("models") or {}).get(role) or {}).get("snapshot")
    return record


def localizations(design: designs.Design, trial: Path, options=None):
    """The localizations a run's record scores, [{t_s, node}]: every counted localization row with a node
    (``event_rows.localization_column``), read by the scorer's one reader of the stream (``run_records.read_events``:
    a malformed, mixed or unknown-version stream raises ValueError, which the caller records). None for a run whose
    localizations are not recorded (``designs.Design.localizing_in`` its ``options``) and for a stream of no format (an
    old stream, rows without ``schema_version``: rescore it at the tag archive/pre-framework-v1)."""
    if not design.localizing_in(options):
        return None
    stream = run_records.read_events(Path(trial) / "method" / "events.jsonl")
    return None if stream["format"] is None else event_rows.localization_column(stream["rows"])


def k_pointing(ep: "Episode") -> dict:
    """Setting K's pointing check (``scoring.pointing_check``) of a run: its counted localizations read by the one
    reader of the stream (``run_records.read_events``, ``event_rows.localization_column``), the start pose on the map it
    was given and its level's frame (``truth.frame``, the one K's start is told in; the warp without
    ``gate.K_START_IN_DRAWING``); a stream that cannot be read is recorded as unjudged, saying why."""
    try:
        stream = run_records.read_events(ep.method / "events.jsonl")
        located = event_rows.localization_column(stream["rows"]) if stream["format"] is not None else []
        from . import gate
        warp = (truth_mod.frame if gate.K_START_IN_DRAWING else truth_mod.warp)(ep.spec.area, ep.spec.level)
    except (OSError, ValueError) as exc:
        return {"check": "the first localization with a map point against the start given on the map (setting K)",
                "status": "unjudged", "why": f"{type(exc).__name__}: {exc}"}
    return scoring.pointing_check(located, ep.ready.get("start_pose_map"), warp, ep.ready.get("start"))


def room_zone_inputs(truth: Path, ready: dict) -> dict:
    """The score inputs of a room goal's zone (fw-27 (4)): the run's zone file the start check wrote in its evaluation
    folder (``room_zone``) and the content digest of the geometry product the run was planned on
    (``room_zone_geometry``, ``episode.room_zone_ready``), which the scorer requires of the zone; none without the
    file (not a room goal)."""
    from mapnav_eval.score import ROOM_ZONE_FILE
    if not (Path(truth) / ROOM_ZONE_FILE).is_file():
        return {}
    product = ready.get("room_zone_product")
    return {"room_zone": ROOM_ZONE_FILE,
            "room_zone_geometry": None if product is None else product.identity()["content_sha256"]}


def door_policy_problem(planned, doors, route_doors: int = 0) -> str | None:
    """Why a run cannot be scored under its planned door policy (fw-27 (1)), else None: a run whose row identity names
    a door policy (``planned``: an episode of an area with doors, whose row lists ``doors_on_route``, maybe none) must
    have run under that policy where its truth dump records one (``doors``: episode_truth.json ``doors``, the
    simulator's door slot, written for a world with doors); a truth that records none (a backend with no opener, the
    Go2's CPU stand-in) is refused only when the route crosses doors (``route_doors``: how many), since no door could
    open there."""
    if planned is None:
        return None
    actual = (doors or {}).get("policy")
    if actual is None:
        if not route_doors:
            return None
        return (f"the run was planned under door policy {planned!r} for a route crossing {route_doors} door(s), but "
                "its world records no door policy (it has no doors to open)")
    if actual != planned:
        return f"the run was planned under door policy {planned!r} but ran under {actual!r}"
    # an evaluation-side fault: the simulator had no geometry to judge a door by, so on a route that crosses doors no
    # door could open, and the run would be scored as the method's failure (round 2, F)
    blind = [r for r in (doors or {}).get("refused") or [] if r.get("why") == "no_geometry"]
    if blind and route_doors:
        return (f"the run's world gave its door policy no geometry to judge a door by ({blind[0].get('geometry')}), "
                f"on a route crossing {route_doors} door(s): no door could open, an evaluation-side fault")
    return None


def score(ep: "Episode") -> None:
    from mapnav_eval.score import REFUSALS, score_inputs as score_from
    spec, report, truth, method = ep.spec, ep.report, ep.truth, ep.method
    trace_file = truth / "trace" / "episode_truth.json"
    if not trace_file.exists():
        return
    record = new_record(spec, ep.rc, report["method_source"], report["harness"], seed=ep.seed, t_start=ep.t_start,
                        t_end=ep.t_end, row_identity=report["row_identity"],
                        harness_version=trip_version(method / "events.jsonl"))
    record_checks(record, report)
    doors = json.loads(trace_file.read_text()).get("doors") or {}
    planned = (report.get("row_identity") or {}).get("door_policy")
    if planned is not None or doors.get("doors_opened"):    # fw-27 (1): the run's door policy and its openings
        report["doors"] = {"policy": doors.get("policy"), "doors": doors.get("doors"),
                           "doors_opened": doors.get("doors_opened")}
    problem = door_policy_problem(planned, doors, len((ep.ready.get("row") or {}).get("doors_on_route") or []))
    if problem:              # never scored, so never in a row: its identity would name a policy it did not run under
        report["scoring_refused"] = {"type": "DoorPolicyMismatch", "message": problem}
        return
    server_log = next(iter(sorted((truth / "harness").glob(SERVER_LOG_GLOB))), None)
    scoring.run_fields(record, result=ep.result, status=report["status"],
                       truth_doc=json.loads(trace_file.read_text()), wall_s=ep.method_wall_s,
                       supersedes=(spec.rerun_of or {}).get("run_id"),
                       failure=scoring.failure_of(report["status"], method_failed=ep.failed, watchdog=ep.watchdog,
                                                  server_exit=ep.server_exit, server_log=server_log,
                                                  server_killed=bool(report["truth_dump"].get("server_killed")),
                                                  console=ep.launch.console, provider=ep.provider,
                                                  rejected=report.get("first_request_rejected")))
    score_gate = scoring.scoring_gate(ep.gate, spec.setting)
    try:
        located = localizations(ep.design, ep.trial, spec.options)
    except Exception as exc:  # noqa: BLE001 - the record is still scored, without the localization column
        located, report["localizations_error"] = None, {"type": type(exc).__name__, "message": str(exc)}
    if ep.localizing:            # fw-19: every localization judged at its own time, none gated, none the "initial"
        doc = json.loads(trace_file.read_text())
        trajectory = truth_mod.trajectory_array(run_records.read_jsonl(
            truth / "trace" / (doc.get("trajectory_file") or "trajectory.jsonl"), missing_ok=True))
        report["localization_record"] = scoring.recorded_localizations(
            located, trajectory, ep.nodes_world, ep.ready.get("ground"),
            map_shown=ep.design.map_shown_in(spec.options))    # a blank or withheld map's points: unjudged (W8)
    level = ep.ready["level"]
    score_inputs = {"record": record, "truth_dir": "trace", "gt_dir": str(ep.ready["truth"]["gt_directory"]),
                    "topology": (None if level["parse"] is None     # a map-only level: none
                                 else str(truth_mod.level_files(spec.area, spec.level,
                                                                reader=ep.ready.get("reader", "model"))["parse"])),
                    "purpose": spec.purpose, "init_gate": score_gate,
                    "committed_node": (ep.gate or {}).get("predicted_node"),
                    "localizations": located,
                    "events": os.path.relpath(method / "events.jsonl", truth)}    # the blind-arrival column reads it
    score_inputs.update(room_zone_inputs(truth, ep.ready))
    if "localization_record" in report:     # fw-19: the failure reason's never_localized and localized_wrong read it
        score_inputs["localization_record"] = report["localization_record"]
        from mapnav_eval.score import LOCALIZATIONS_JUDGED_BY, LOCALIZATIONS_SHARE    # the rule they met (P24) and
        score_gate[LOCALIZATIONS_JUDGED_BY] = scoring.localizations_judged_by(report["localization_record"])
        share = scoring.localizations_share(report["localization_record"])    # its share (P25), for the row guard
        if share is not None:                                                  # written only when set
            score_gate[LOCALIZATIONS_SHARE] = share
    (truth / "score_inputs.json").write_text(json.dumps(score_inputs, indent=1, default=str) + "\n")
    if spec.setting == "K":      # P24: the first localization's pointing error against the given start (B5)
        report["pointing_check"] = k_pointing(ep)
    try:
        scored = score_from(truth / "score_inputs.json")
        report["evaluation"] = scoring.summary(scored, gate=score_gate, d_foot0=ep.d_foot0,
                                               pointing=report.get("pointing_check"))
    except REFUSALS as exc:
        report["scoring_refused"] = {"type": type(exc).__name__, "message": str(exc)}

