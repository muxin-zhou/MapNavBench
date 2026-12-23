"""The seal stage: the run folder's report.json and its manifest, written last whatever happened, and the exit status.

Every run folder gets a ``manifest.json`` (``run_manifest``): "open" when the folder is made (``episode.execute``), and
here, after report.json, every file with its sha256 and size and the status "finalized"; ``./mapnav compare`` refuses
a record whose run folder does not match it.

Nothing here imports ``episode``.
"""
from __future__ import annotations

import json
from pathlib import Path
import time

from . import run_manifest, scoring
from .exits import EXIT_BUSY, EXIT_FAILED, EXIT_OK

SIM_BUSY = "SIM_BUSY"   # report.json: the site's GPU cap or lock, or srun's --immediate, left no room; nothing ran
STARTED = "started"    # report.json's status from the run's start until its end writes its own (an interrupted run's stays)
SHOWN = ("status", "init_gate", "watchdog", "arrival_check", "evaluation", "wall_s", "start_verification", "error")


def site_busy(exc: BaseException) -> bool:
    """A server that could not start for lack of room (the shim's or a server's exit status 75 before it was ready):
    the run ends with EXIT_BUSY and report.json's status SIM_BUSY, its folder kept (the server log says why) and no
    episode record (nothing ran: no scorer, pairing or summary counts it; a retry is a new run)."""
    from mapnav_eval.sim import SimCrashed
    return isinstance(exc, SimCrashed) and exc.phase == "startup" and exc.exit_status == EXIT_BUSY


def failed(report: dict, exc: BaseException) -> None:
    """Record an exception that ended the run (SIM_BUSY when the server found no room, else FAILED)."""
    report.update(status=SIM_BUSY if site_busy(exc) else "FAILED",
                  error={"type": type(exc).__name__, "message": str(exc)})


def seal(trial: Path, report: dict, run_name: str, started: float, log=print) -> None:
    """report.json with the run's wall time, then the finalized manifest (last), then the run's short summary."""
    report["wall_s"] = time.monotonic() - started
    (trial / "report.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    run_manifest.finalize(trial, run_name)          # last: every file of the folder with its sha256 and size
    log(json.dumps({k: v for k, v in report.items() if k in SHOWN}, indent=2, default=str))
    log(f"run folder: {trial}")


def exit_status(report: dict) -> int:
    """EXIT_BUSY for a server that found no room; EXIT_OK for a status in ``scoring.OK_STATUSES`` whose record was
    scored and localized without a refusal or an error; EXIT_FAILED otherwise."""
    if report["status"] == SIM_BUSY:
        return EXIT_BUSY
    clean = not any(k in report for k in ("scoring_refused", "localizations_error"))
    return EXIT_OK if report["status"] in scoring.OK_STATUSES and clean else EXIT_FAILED
