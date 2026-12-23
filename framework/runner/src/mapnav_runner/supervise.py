"""Supervising the method process: the live init gate (setting U), the watchdog and the wall limit.

WATCHDOG: when the method shows no activity (no new event, no new file in its record tree) for ``stall_s`` (or, while
a model call is pending, for the model timeout + WATCHDOG_MODEL_MARGIN_S), it is stopped (SIGINT). A model call is
pending while the last event is a ``model_call`` start (mapnav.events/1: ``event_rows.is_pending``); in an old stream
(rows without ``schema_version``, the runs before C8) while it is one of the harness's ``pending_kinds``. Such a run ends WATCHDOG_STALL, a class-C
failure (the method stopped making progress; ``scoring.failure_of``). WALL LIMIT: the method is stopped ``wall_s``
after it started (WALL_TIMEOUT). A failed init gate also stops the method at once.

``supervise_stage(ep)`` is the pipeline's supervise stage: it starts the method the spawn stage prepared (with a
labelled oracle row's relay serving it), supervises it to its end, then dumps the truth and records the server's end
(``lease.truth_and_server_end``).
"""
from __future__ import annotations

import contextlib
import datetime as dt
import json
import os
from pathlib import Path
import signal
import subprocess
import time
from typing import TYPE_CHECKING

from mapnav_eval.jsonl import jsonl_lines

from . import lease, oracle_rows, truth as truth_mod
from .event_rows import is_pending, row_format
from .gate import first_localization, gate_failed, gate_verdict

if TYPE_CHECKING:
    from .pipeline import Episode

WATCHDOG_STALL_S = 900.0         # 15 min without method activity
WATCHDOG_MODEL_MARGIN_S = 300.0  # extra allowance over the model timeout while a model call is pending
POLL_S = 0.5                     # method and event poll period
LIVENESS_SCAN_S = 10.0           # period of the record-tree mtime scan
METHOD_STOP_WAIT_S = 180.0       # after SIGINT, before terminate


class EventWatcher:
    """Reads the method's events.jsonl as it grows (complete lines only; evaluation side, read only)."""

    def __init__(self, path):
        self.path, self.offset, self.last_kind, self.count, self.last = Path(path), 0, None, 0, None

    def poll(self):
        if not self.path.exists():
            return []
        with self.path.open("rb") as handle:
            handle.seek(self.offset)
            chunk = handle.read()
        end = chunk.rfind(b"\n")
        if end < 0:
            return []
        self.offset += end + 1
        events = []
        for line in jsonl_lines(chunk[:end + 1]):
            if line.strip():
                try:
                    events.append(json.loads(line))
                except ValueError:
                    continue
        if events:
            self.last, self.count = events[-1], self.count + len(events)
            self.last_kind = self.last.get("kind")
        return events


def newest_mtime(directory):
    """Latest modification time of any file under ``directory`` (0 when none)."""
    latest = 0.0
    for root, _, files in os.walk(directory):
        for name in files:
            try:
                latest = max(latest, os.stat(os.path.join(root, name)).st_mtime)
            except OSError:
                pass
    return latest


def model_call_pending(last, pending_kinds) -> bool:
    """A model call is pending: the last row (a dict, or an old caller's kind string) is a model_call start in
    mapnav.events/1; in an old stream its kind is one of ``pending_kinds``. A row of an unknown format version is no
    pending call: the watchdog goes on with the plain stall limit, and the post-run events check
    (``mapnav_agent.event_check.check_file``) fails the method for it, instead of the runner failing mid-run."""
    if last is None:
        return False
    if isinstance(last, str):
        return last in pending_kinds
    try:
        version = row_format(last)
    except ValueError:
        return False
    if version is not None:
        return is_pending(last)
    return last.get("kind") in pending_kinds


def stall_limit_s(last, pending_kinds, model_timeout_s, stall_s=WATCHDOG_STALL_S):
    """Allowed inactivity: longer while a model call is pending (its timeout plus a margin)."""
    if model_call_pending(last, pending_kinds):
        return max(stall_s, model_timeout_s + WATCHDOG_MODEL_MARGIN_S)
    return stall_s


def stop_method(proc):
    if proc.poll() is not None:
        return
    proc.send_signal(signal.SIGINT)
    try:
        proc.wait(timeout=METHOD_STOP_WAIT_S)
    except subprocess.TimeoutExpired:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()


def supervise(proc, events_path, records, *, gate_on, pending_kinds, model_timeout_s, wall_s, stall_s, started,
              truth=None, stop=stop_method, clock=time.time, timer=time.monotonic, sleep=None):
    """Poll the method until it ends. ``gate_on`` (the settled true start (x, y), the level's node table or None, and
    optionally the level's ground_share judge, ``gate.ground_judge``) judges the live init gate (setting U,
    ``gate.gate_verdict``); None: no live gate (setting K). ``clock`` (seconds comparable with file mtimes) times the watchdog; ``timer`` (seconds no
    clock change moves, the timer of ``started``) times the wall limit (``wall_s`` after the call) and the gate's
    detection. ``sleep`` (the pause between polls; tests give a fake clock's) defaults to waiting on the method itself
    for ``POLL_S``, so the loop sees a method that ends at once instead of a tick later. Returns (gate, watchdog,
    wall_timeout)."""
    if sleep is None:
        def sleep(seconds):
            try:
                proc.wait(timeout=seconds)
            except subprocess.TimeoutExpired:
                pass
    watcher, gate, watchdog, wall_timeout = EventWatcher(events_path), None, None, False
    last_activity, last_scan, last_mtime = clock(), 0.0, 0.0
    deadline = timer() + wall_s

    def judge(events):
        nonlocal gate
        if gate_on is not None and gate is None and (event := first_localization(events)) is not None:
            gate = gate_verdict(event, *gate_on) | {"detected_wall_s": timer() - started}
            if truth is not None:
                (Path(truth) / "init_gate.json").write_text(json.dumps(gate, indent=2))
            print(json.dumps({"init_gate": gate}), flush=True)
        return gate

    while proc.poll() is None:
        events, now = watcher.poll(), clock()
        if events:
            last_activity = now
        if now - last_scan >= LIVENESS_SCAN_S:
            last_scan, mtime = now, newest_mtime(records) if Path(records).exists() else 0.0
            if mtime > last_mtime:
                last_mtime, last_activity = mtime, max(last_activity, mtime)
        if judge(events) is not None and gate_failed(gate) and proc.poll() is None:   # an unjudged gate goes on
            stop(proc)
            break
        limit = stall_limit_s(watcher.last, pending_kinds, model_timeout_s, stall_s)
        if now - last_activity > limit:
            watchdog = {"stalled_s": now - last_activity, "limit_s": limit, "last_event_kind": watcher.last_kind,
                        "model_call_pending": model_call_pending(watcher.last, pending_kinds),
                        "events_seen": watcher.count}
            print(json.dumps({"watchdog": watchdog}), flush=True)
            stop(proc)
            break
        if timer() > deadline:
            wall_timeout = True
            stop(proc)
            break
        sleep(POLL_S)
    judge(watcher.poll())   # a method that ended between polls: its last events still count for the gate
    return gate, watchdog, wall_timeout


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def supervise_stage(ep: "Episode") -> None:
    """Start ``ep.launch`` and supervise it (``supervise``) to its end, killing it if it outlives that; record its exit
    status, the gate (setting U's live gate, unless the start check does not apply), the watchdog, the wall limit,
    the truth dump and the server's exit (``ep.server_exit``)."""
    spec, report = ep.spec, ep.report
    relay = (oracle_rows.relay(ep.server, ep.rc, ep.row,
                               truth_mod.level_files(spec.area, spec.level, reader=ep.ready.get("reader", "model")), ep.truth,
                               ep.relay_socket, zone=ep.ready.get("room_zone"),
                               gstar=Path(ep.ready["truth"]["gt_directory"]) / "gt_graph.json",
                               told=ep.ready.get("oracle_told"))
             if ep.oracle_row else contextlib.nullcontext(None))
    live_gate = spec.setting == "U" and not ep.no_start_check       # U: the live init gate judges the start
    ep.t_start, method_started = utc_now(), time.monotonic()
    with relay as oracle_record, ep.launch.console.open("w") as stream:
        if oracle_record is not None:           # a labelled oracle row: its relay's record (reads once it stops)
            report["oracle"] = oracle_record
        proc = ep.launch.start(stream)
        try:
            gate, ep.watchdog, ep.wall_timeout = supervise(
                proc, ep.method / "events.jsonl", ep.method,
                gate_on=((ep.verification["true_pose"]["x"], ep.verification["true_pose"]["y"]), ep.nodes_world,
                         ep.ready.get("ground")) if live_gate else None,
                pending_kinds=ep.design.pending_kinds, model_timeout_s=spec.model_timeout_s,
                wall_s=spec.method_wall_s, stall_s=spec.watchdog_stall_s, started=ep.started, truth=ep.truth)
            proc.wait()
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            report["method_exit_status"] = ep.exit_status = proc.returncode
    ep.method_wall_s, ep.t_end = time.monotonic() - method_started, utc_now()
    if live_gate:
        ep.gate = gate
    report.update(init_gate=ep.gate, watchdog=ep.watchdog, method_wall_timeout=ep.wall_timeout)
    ep.server_exit, report["truth_dump"] = lease.truth_and_server_end(ep.channel, ep.server, ep.truth / "trace",
                                                                      ep.row, ep.nodes_world,
                                                                      ep.ready.get("world_truth"))
