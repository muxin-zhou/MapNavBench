"""The harness's Isaac smoke test and executor measurement trial (``mapnav_eval.sim.isaac.trial``), launched with
this machine's paths (the machine profile) and under the GPU lock. Free: no model; it uses the GPU.

    python -m mapnav_runner isaac-trial --plan smoke|rig|executor|turnresp [--out DIR] [--wait-gpu [S]] [-- ARGS]

ARGS go to the trial unchanged (e.g. ``-- --turns 90 -90``). The run folder holds ``trial.log`` and ``summary.json``;
the measurements are printed at the end.
"""
from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path
import subprocess
from typing import Optional, Sequence

from .exits import EXIT_BUSY, EXIT_FAILED, EXIT_OK, say_refused
from .gpu import GpuBusy, whole_gpu
from .machine import Machine
from .paths import EVAL_SRC, REPO

PLANS = ("smoke", "rig", "executor", "turnresp")
AREA = "C"                      # the trial's starts are area C's
TIMEOUT_S = 1800.0              # the longest plan takes about 4 min after a cold start of about 3 min


def command(machine: Machine, plan: str, out: Path, extra: Sequence[str] = ()) -> list:
    if plan not in PLANS:
        raise ValueError(f"plan must be one of {PLANS}")
    return [str(machine.isaac_python), "-u", "-m", "mapnav_eval.sim.isaac.trial", "--plan", plan,
            "--manifest", str(machine.area_manifest(AREA)), "--out", str(out), *extra]


def environment(machine: Machine, base=None) -> dict:
    """The environment of an Isaac job the runner starts itself (the trial, the body probe): this repository's harness
    first on PYTHONPATH, then the caller's (where a plug-in module is found, as for the simulator server), this
    repository's policy and the machine's paths, explicitly; and no bytecode written into this checkout
    (PYTHONDONTWRITEBYTECODE: the runner's own `python -B` does not reach its children)."""
    from mapnav_eval.paths import REPO_POLICY
    base = dict(base if base is not None else os.environ)
    path = os.pathsep.join([str(EVAL_SRC), *([base["PYTHONPATH"]] if base.get("PYTHONPATH") else [])])
    return dict(base, PYTHONPATH=path, PYTHONDONTWRITEBYTECODE="1", MAPNAV_REPO=str(REPO),
                MAPNAV_GO2_POLICY=str(REPO / REPO_POLICY), MAPNAV_GO2_USD=str(machine.go2_usd),
                MAPNAV_ISAAC_PYTHON=str(machine.isaac_python))


def run(machine: Machine, plan: str, *, out: Optional[Path] = None, wait_gpu_s: Optional[float] = 0.0,
        extra: Sequence[str] = (), log=print) -> int:
    problems = machine.problems("placement", AREA)
    if problems:
        return say_refused("this machine cannot run the trial yet:\n  - " + "\n  - ".join(problems))
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(out) if out else machine.experiments / "isaac-trial" / f"{plan}-{stamp}"
    cmd = command(machine, plan, out, extra)
    hold = whole_gpu(machine.lock_path(), {"what": f"isaac-trial {plan}", "run_id": out.name},
                     slots=machine.gpu_slots, wait_s=wait_gpu_s, log=log)
    try:
        hold.__enter__()                  # before anything starts: a busy GPU leaves no run folder behind
    except GpuBusy as exc:
        return say_refused(exc, EXIT_BUSY)
    try:
        out.mkdir(parents=True, exist_ok=False)
        with (out / "trial.log").open("w") as stream:
            # hold.env(): the lock file and the descriptor the trial inherits (its server_lock checks that file)
            proc = subprocess.Popen(cmd, env={**environment(machine), **hold.env()}, cwd=out, stdout=stream,
                                    stderr=subprocess.STDOUT, pass_fds=(hold.fd,))
            hold.add_server(proc.pid)
            try:
                code = proc.wait(timeout=TIMEOUT_S)
            except subprocess.TimeoutExpired:
                proc.kill()
                code = proc.wait()
                log(f"the trial passed {TIMEOUT_S:.0f} s and was stopped")
    finally:
        hold.__exit__(None, None, None)
    summary = out / "summary.json"
    if summary.is_file():
        from mapnav_eval.sim.isaac.trial import summarize
        log(summarize(json.loads(summary.read_text())))
    log(f"exit status {code}; log: {out / 'trial.log'}")
    return EXIT_OK if code == 0 and summary.is_file() else EXIT_FAILED
