"""The follower and body commands of ``python -m mapnav_runner`` (``./mapnav``), on the harness's libraries.

    followers [--json]            the followers (mapnav_eval.sim.followers), their constants and each one's source
    followtest [--embodiment ...] [--follower ...] [--path ...] [--seeds N] [--noise off|on|both] [--socket]
                                  the collision-off follower test (mapnav_eval.sim.followers.followtest); free; the
                                  isaac_go2 embodiment needs --socket, Isaac Sim and the GPU lock
    probe-body [--body go2] [--plugin MODULE ...] [-- PROBE_ARGS]
                                  measure a body in Isaac Sim (mapnav_eval.sim.isaac.probe_body); free, GPU; it
                                  writes the records only (the method files come from them: ``robots``)

Outputs go under the machine profile's experiments folder (``followtest/``, ``probe-body/``) unless ``--out`` names
another. The wiring into ``__main__``: ``add_parsers(sub)`` adds the three subcommands; ``run(args, machine)`` runs
the one parsed (``args.command`` in ``COMMANDS``).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
import subprocess
import sys
from typing import List, Optional, Union

from .exits import EXIT_BUSY, EXIT_FAILED, EXIT_OK, EXIT_REFUSED, say_refused
from .gpu import GpuBusy, Hold, WholeGpu, whole_gpu
from .machine import Machine

COMMANDS = ("followers", "followtest", "probe-body")
# The committed Go2 probe runs took 674 s (198 trials) and 1111 s (324 trials), about 3.4 s per trial after a cold
# start of about 3 min (data/robots/bodies/go2/step-record*.json, wall_s): 2 h covers about 2000 trials.
PROBE_TIMEOUT_S = 7200.0


def add_parsers(sub) -> None:
    """The ``followers``, ``followtest`` and ``probe-body`` subcommands on the runner's subparsers."""
    from mapnav_eval.sim.followers.followtest import EMBODIMENTS, PATHS
    from mapnav_eval.sim.isaac.probe_body import DEFAULT_PROBE_BODY
    p = sub.add_parser("followers", help="the followers, their constants and each constant's source")
    p.add_argument("--json", action="store_true")
    p.add_argument("--machine")
    p = sub.add_parser("followtest", help="the collision-off test of the following function and the locomotion")
    p.add_argument("--embodiment", nargs="*", default=["kinematic", "kinematic_perturbed", "point_carrier"],
                   choices=sorted(EMBODIMENTS))
    p.add_argument("--follower", nargs="*", default=["harness", "navverse_waypoint"])
    p.add_argument("--follower-params", help="a JSON object of constants for every follower but harness")
    p.add_argument("--path", nargs="*", default=list(PATHS), choices=list(PATHS))
    p.add_argument("--seeds", type=int, default=5, help="odometry-noise seeds per path (noise on)")
    p.add_argument("--noise", choices=("off", "on", "both"), default="both")
    p.add_argument("--no-locomotion", dest="locomotion", action="store_false",
                   help="skip the open-loop locomotion probe")
    p.add_argument("--socket", action="store_true", help="through the simulator server (needed for isaac_go2)")
    p.add_argument("--out", help="the report folder (default: <experiments>/followtest/<UTC stamp>)")
    p.add_argument("--wait-gpu", nargs="?", type=float, const=-1.0, default=0.0, metavar="SECONDS")
    p.add_argument("--machine")
    p = sub.add_parser("probe-body", help="measure a body in Isaac Sim (records only; free, GPU)")
    p.add_argument("--body", default=DEFAULT_PROBE_BODY,
                   help="a body Isaac runs: the harness's (sim.bodies) or one a --plugin module registers")
    p.add_argument("--plugin", action="append", default=[], metavar="MODULE",
                   help="a module that registers a body (mapnav_eval.sim.plugins), imported here before --body is "
                        "checked and by the probe (both need it on PYTHONPATH); repeatable")
    p.add_argument("--out", help="the records folder (default: <experiments>/probe-body/<body>-<UTC stamp>)")
    p.add_argument("--wait-gpu", nargs="?", type=float, const=-1.0, default=0.0, metavar="SECONDS")
    p.add_argument("--machine")
    p.add_argument("probe_args", nargs=argparse.REMAINDER,
                   help="after --: the probe's own arguments (--heights, --starts, --skip-geometry, ...)")


def run(args, machine: Machine, log=print) -> int:
    """Run the subcommand ``args.command`` parsed by ``add_parsers``; returns the exit status."""
    if args.command == "followers":
        return followers(as_json=args.json, log=log)
    wait = None if args.wait_gpu < 0 else args.wait_gpu
    if args.command == "followtest":
        return followtest(machine, embodiments=args.embodiment, followers=args.follower,
                          follower_params=args.follower_params, paths=args.path, seeds=args.seeds, noise=args.noise,
                          locomotion=args.locomotion, socket=args.socket, out=Path(args.out) if args.out else None,
                          wait_gpu_s=wait, log=log)
    if args.command == "probe-body":
        from mapnav_eval.sim import bodies, plugins
        try:
            plugins.load(args.plugin)                 # before the body: a plug-in may register it
        except plugins.PluginError as exc:
            return say_refused(f"--plugin {exc}")
        isaac_bodies = sorted(b for b, s in bodies.registry().items() if "isaac" in s.backend_names)
        if args.body not in isaac_bodies:
            return say_refused(f"--body {args.body!r} is not a body Isaac runs (bodies: {isaac_bodies})")
        extra = args.probe_args[1:] if args.probe_args[:1] == ["--"] else args.probe_args
        return probe_body(machine, args.body, out=Path(args.out) if args.out else None, wait_gpu_s=wait, extra=extra,
                          plugins=args.plugin, log=log)
    raise ValueError(f"not a follower or body command: {args.command!r}")


def _stamp() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _hold(machine: Machine, what: str, run_id: str, wait_gpu_s, log) -> Optional[Union[Hold, WholeGpu]]:
    hold = whole_gpu(machine.lock_path(), {"what": what, "run_id": run_id}, slots=machine.gpu_slots,
                     wait_s=wait_gpu_s, log=log)
    try:
        hold.__enter__()                  # before anything starts: a busy GPU leaves no folder behind
    except GpuBusy as exc:
        say_refused(exc)
        return None
    return hold


# ----- followers ----------------------------------------------------------------------------------------------------
def followers(*, as_json: bool = False, log=print) -> int:
    from mapnav_eval.sim.followers import list_followers
    rows = list_followers()
    if as_json:
        log(json.dumps(rows, indent=1, default=str))
        return EXIT_OK
    for r in rows:
        log(f"{r['name']} ({r['kind']}): {r['description']}")
        for k, c in (r.get("constants") or {}).items():
            log(f"    {k} = {c['value']}   [{c['source']}]")
    return EXIT_OK


# ----- followtest ---------------------------------------------------------------------------------------------------
def followtest(machine: Machine, *, embodiments, followers, follower_params: Optional[str] = None, paths, seeds: int,
               noise: str, locomotion: bool = True, socket: bool = False, out: Optional[Path] = None,
               wait_gpu_s=0.0, log=print) -> int:
    from mapnav_eval.sim.followers import FollowerConfig
    from mapnav_eval.sim.followers.followtest import EMBODIMENTS, ServerSetup, write_report
    try:
        params = json.loads(follower_params) if follower_params else {}
        if not isinstance(params, dict):
            raise ValueError("--follower-params must be a JSON object")
        configs = [FollowerConfig(name=n, params=params if n != "harness" else {}) for n in followers]
    except ValueError as exc:
        return say_refused(exc)
    isaac = [e for e in embodiments if EMBODIMENTS[e].backend == "isaac"]
    if isaac and not socket:
        return say_refused(f"{', '.join(isaac)} runs through the simulator server only: add --socket")
    problems = machine.problems("placement") if isaac else []      # a free Isaac job on a generated stage
    if problems:
        return say_refused("this machine cannot run Isaac yet:\n  - " + "\n  - ".join(problems))
    out = Path(out) if out else machine.experiments / "followtest" / _stamp()
    if out.exists():
        return say_refused(f"{out} exists (a report is never overwritten)")
    hold = _hold(machine, f"followtest {' '.join(isaac)}", out.name, wait_gpu_s, log) if isaac else None
    if isaac and hold is None:
        return EXIT_BUSY
    try:
        server = None
        if socket:
            extra: List[str] = []
            env: tuple = ()
            if isaac:
                from mapnav_eval.sim.isaac.probe_body import write_course
                from .isaac_trial import environment
                _, manifest = write_course(out / "stage", (), "followtest flat stage: open ground, no obstacles "
                                           "(mapnav_eval.sim.isaac.probe_body.course_usda with no platform)")
                extra = ["--area-manifest", str(manifest)]
                env = tuple((k, v) for k, v in environment(machine).items() if k.startswith("MAPNAV_"))
            server = ServerSetup(python=str(machine.isaac_python) if isaac else sys.executable,
                                 work_dir=out / "servers", extra_args=tuple(extra), gpu_lock=hold, env=env)
        noise_modes = {"off": (False,), "on": (True,), "both": (False, True)}[noise]
        write_report(out, embodiments=embodiments, followers=configs, paths=paths, seeds=seeds,
                     noise_modes=noise_modes, server=server, locomotion=locomotion, log=log)
    finally:
        if hold is not None:
            hold.__exit__(None, None, None)
    log(f"wrote {out / 'followtest.json'} and {out / 'followtest.md'}")
    return EXIT_OK


# ----- probe-body ---------------------------------------------------------------------------------------------------
def probe_command(machine: Machine, body: str, out: Path, extra=(), plugins=()) -> list:
    return [str(machine.isaac_python), "-u", "-m", "mapnav_eval.sim.isaac.probe_body", str(out), "--body", body,
            *[a for module in plugins for a in ("--plugin", module)], *extra]


def probe_body(machine: Machine, body: str, *, out: Optional[Path] = None, wait_gpu_s=0.0, extra=(), plugins=(),
               log=print) -> int:
    """The probe in its own process (the machine's Isaac Python and paths), holding the GPU lock the runner took."""
    from .isaac_trial import environment
    problems = machine.problems("placement")          # a free Isaac job on a generated stage
    if problems:
        return say_refused("this machine cannot run the probe yet:\n  - " + "\n  - ".join(problems))
    out = Path(out) if out else machine.experiments / "probe-body" / f"{body}-{_stamp()}"
    if out.exists():
        return say_refused(f"{out} exists (records are never overwritten)")
    hold = _hold(machine, f"probe-body {body}", out.name, wait_gpu_s, log)
    if hold is None:
        return EXIT_BUSY
    try:
        out.mkdir(parents=True, exist_ok=False)
        with (out / "probe.log").open("w") as stream:
            # hold.env(): the lock file and the descriptor the probe inherits (its server_lock checks that file)
            proc = subprocess.Popen(probe_command(machine, body, out, extra, plugins),
                                    env={**environment(machine), **hold.env()}, cwd=out, stdout=stream,
                                    stderr=subprocess.STDOUT, pass_fds=(hold.fd,))
            hold.add_server(proc.pid)
            try:
                code = proc.wait(timeout=PROBE_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                proc.kill()
                code = proc.wait()
                log(f"the probe passed {PROBE_TIMEOUT_S:.0f} s and was stopped")
    finally:
        hold.__exit__(None, None, None)
    records = sorted(p.name for p in out.glob("*-record*.json"))
    for name in records:
        rec = json.loads((out / name).read_text())
        if "max_step_up_m" in rec:
            log(f"{name}: step up {rec['max_step_up_m']} m (first failure {rec['first_failed_up_m']}), down "
                f"{rec['max_step_down_m']} m (first failure {rec['first_failed_down_m']})")
    log(f"exit status {code}; records {records}; log: {out / 'probe.log'}")
    return EXIT_OK if code == 0 and records else EXIT_FAILED


__all__ = ["COMMANDS", "EXIT_FAILED", "EXIT_OK", "EXIT_REFUSED", "PROBE_TIMEOUT_S", "add_parsers", "followers",
           "followtest", "probe_body", "probe_command", "run"]
