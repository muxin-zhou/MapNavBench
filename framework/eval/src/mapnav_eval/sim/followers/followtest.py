"""Collision-off test of the following function and of the embodiment's locomotion, measured against the true pose.

NavVerse's waypoint follower has no obstacle avoidance: it tracks the path it is given. This test therefore turns
collision off and isolates what is left:

- open ground with nothing to hit (an empty kinematic world / box world);
- the shared executor's safety stop disabled (``ExecutorParams.safety_enabled=False``, the harness's diagnostics
  switch). The executor parameters are part of a run's run rules, so such a run never pairs with a comparison run.

Two probes, generic over the harness's ``RobotBackend`` (no embodiment-specific code):

1. ``locomotion_probe``: open loop. Constant body-velocity commands go straight to the backend (``set_command`` /
   ``step``), with no follower and no executor in between. It reports the steady achieved speed, sideways speed and
   yaw rate against the commanded ones, and the time to reach 90 %.
2. ``follow_suite``: closed loop. Each path (``PATHS``, metres in the start frame: x forward, y left) runs through
   ``FollowerSim.follow_path`` with each follower. The follower sees odometry only. Errors are measured on the TRUE
   trajectory (``EvalChannel``: the eval side), mapped into the start frame: final position error, along-track
   overshoot, cross-track RMS / max, path-length ratio, final heading error, and odometry drift at the end. With
   odometry noise on, each path repeats over several noise seeds, and every spread names that source (the seeds); the
   point carrier, whose body requires the noise off (owner decision O76), runs with it off only.

Embodiments (``EMBODIMENTS``) are (body, backend) pairs of the body registry (``sim.bodies``): the Go2 body's CPU
kinematic stand-in; the same stand-in with synthetic command-tracking errors (a stress test of closed-loop correction,
NOT a model of the Go2; in process only); the point carrier (``carrier/point-carrier.json``) on an empty CPU box world;
the Isaac Go2, through the simulator server only (``ServerSetup``: Isaac Sim, the caller's GPU ``Hold`` and an area
manifest). The caller names the output folder; nothing here writes outside it.
"""
from __future__ import annotations

import dataclasses
import json
import math
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from . import FollowerConfig


# ------------------------------------------------------------------------------------------------------- paths
@dataclass(frozen=True)
class TestPath:
    __test__ = False                               # not a pytest test class
    name: str
    waypoints: Tuple[Tuple[float, float], ...]
    final_yaw_deg: Optional[float] = None
    note: str = ""


def _arc(radius: float, deg: float, step_deg: float = 10.0) -> Tuple[Tuple[float, float], ...]:
    n = int(round(deg / step_deg))
    return tuple((round(radius * math.sin(math.radians(step_deg * k)), 6),
                  round(radius * (1.0 - math.cos(math.radians(step_deg * k))), 6)) for k in range(1, n + 1))


PATHS: Dict[str, TestPath] = {p.name: p for p in (
    TestPath("step_1m", ((1.0, 0.0),), note="one 1 m move straight ahead"),
    TestPath("straight_5m", ((5.0, 0.0),)),
    TestPath("straight_20m", ((20.0, 0.0),)),
    TestPath("left_L", ((3.0, 0.0), (3.0, 3.0)), note="3 m, a 90 deg left corner, 3 m"),
    TestPath("right_L", ((3.0, 0.0), (3.0, -3.0)), note="3 m, a 90 deg right corner, 3 m"),
    TestPath("out_and_back", ((3.0, 0.0), (0.0, 0.0)), note="3 m out, a 180 deg reversal, 3 m back"),
    TestPath("zigzag", ((2.0, 1.0), (4.0, -1.0), (6.0, 1.0), (8.0, -1.0))),
    TestPath("arc_r3", _arc(3.0, 90.0), note="a quarter circle of radius 3 m to the left, a waypoint every 10 deg"),
    TestPath("square_3m", ((3.0, 0.0), (3.0, 3.0), (0.0, 3.0), (0.0, 0.0)), note="closes at the start"),
    TestPath("pose_final_yaw", ((2.0, 1.0),), final_yaw_deg=90.0, note="a point, then face +90 deg (left)"),
)}


# ------------------------------------------------------------------------------------------------- embodiments
PERTURBED = {"speed_gain_err": -0.10, "lateral_drift": 0.05, "yaw_drift_rad_s": 0.05, "yaw_deadzone_rad_s": 0.05}


@dataclass(frozen=True)
class Embodiment:
    """A (body, backend) pair of the body registry. ``backend_kw``: the kinematic stand-in's synthetic errors (in
    process only: the server builds the body's own backend)."""
    name: str
    description: str
    body: str
    backend: str                                    # "kinematic" | "isaac"
    backend_kw: Mapping[str, float] = field(default_factory=dict)

    @property
    def in_process(self) -> bool:
        return self.backend == "kinematic"

    @property
    def server_form(self) -> bool:
        return not self.backend_kw

    def build(self):
        """The CPU backend, in this process."""
        if not self.in_process:
            raise ValueError(f"embodiment {self.name!r} runs through the simulator server only")
        if self.body == "go2":
            from ..kinematic import KinematicBackend, KinematicWorld
            return KinematicBackend(KinematicWorld(), **dict(self.backend_kw))
        if self.body == "capsule":
            from ..carrier.boxworld import BoxWorld
            from ..carrier.config import DEFAULT_CONFIG, load_config
            from ..carrier.cpu_backend import CpuCarrierBackend
            return CpuCarrierBackend(BoxWorld([]), load_config(DEFAULT_CONFIG)["params"])
        raise ValueError(f"no in-process build for body {self.body!r}")

    def server_args(self, work_dir: Path) -> List[str]:
        """The simulator server's body and backend arguments (an empty world for a CPU carrier)."""
        args = ["--backend", self.backend, "--body", self.body]
        if self.body == "capsule" and self.backend == "kinematic":
            from ..carrier.boxworld import BoxWorld
            world = Path(work_dir) / "box_world.json"
            world.write_text(json.dumps(BoxWorld([]).spec()))
            args += ["--kinematic-world", str(world)]
        return args


EMBODIMENTS: Dict[str, Embodiment] = {e.name: e for e in (
    Embodiment("kinematic", "the Go2 body's CPU kinematic stand-in: the commanded body velocity through a 0.1 s "
               "first-order lag, otherwise exact", "go2", "kinematic"),
    Embodiment("kinematic_perturbed", "the same stand-in with synthetic tracking errors "
               + ", ".join(f"{k}={v}" for k, v in PERTURBED.items())
               + " (a stress test of closed-loop correction; NOT a model of the Go2)", "go2", "kinematic",
               PERTURBED),
    Embodiment("point_carrier", "the point carrier (sim/carrier/point-carrier.json: a collision-aware capsule, "
               "0.6 m/s, 1.0 rad/s, 0.1 s velocity lag) on an empty CPU box world", "capsule", "kinematic"),
    Embodiment("isaac_go2", "the Go2 with its locomotion policy in Isaac Sim (through the simulator server; needs "
               "Isaac Sim, the GPU lock and an area manifest)", "go2", "isaac"),
)}


@dataclass(frozen=True)
class ServerSetup:
    """How ``follow_suite`` starts simulator servers: the server's Python, the folder for their logs and run folders,
    extra server arguments (``--area-manifest M`` for Isaac), the caller's GPU ``Hold`` (sim.gpu: an Isaac server
    without one takes the lock itself or is refused) and the servers' extra environment (``launch_server(env=)``)."""
    python: str
    work_dir: Path
    extra_args: Tuple[str, ...] = ()
    gpu_lock: Optional[object] = None
    env: Tuple[Tuple[str, str], ...] = ()


# ------------------------------------------------------------------------------------------ 1. locomotion probe
LOCOMOTION_COMMANDS = (("forward_0.3", 0.3, 0.0, 0.0), ("forward_0.6", 0.6, 0.0, 0.0),
                       ("turn_left_0.5", 0.0, 0.0, 0.5), ("turn_right_1.0", 0.0, 0.0, -1.0),
                       ("arc_0.6_0.5", 0.6, 0.0, 0.5), ("sideways_0.2", 0.0, 0.2, 0.0))


def _wrap_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


RISE_SMOOTH_S = 0.2       # a legged gait oscillates within a stride: the rise time is read on a trailing mean


def locomotion_probe(backend, commands: Sequence[tuple] = LOCOMOTION_COMMANDS, duration_s: float = 4.0) -> List[dict]:
    """Open-loop response of ``backend`` to constant body-velocity commands, from rest at the origin. Steady values
    are averaged over the last half of the window, in the body frame of each step (forward, left, yaw rate). The rise
    time is the first time the commanded axis's ``RISE_SMOOTH_S`` trailing mean reaches 90 % of its steady value."""
    out = []
    dt = float(backend.control_dt)
    n = int(round(duration_s / dt))
    for name, vx, vy, wz in commands:
        backend.reset(0.0, 0.0, 0.0)
        backend.set_command(vx, vy, wz)
        s = [backend.true_state()]
        for _ in range(n):
            backend.step()
            s.append(backend.true_state())
        fwd, left, rate = [], [], []
        for a, b in zip(s[:-1], s[1:]):
            h = float(b.t - a.t) or dt
            dx, dy = b.x - a.x, b.y - a.y
            c, si = math.cos(a.yaw), math.sin(a.yaw)
            fwd.append((c * dx + si * dy) / h)
            left.append((-si * dx + c * dy) / h)
            rate.append(_wrap_pi(b.yaw - a.yaw) / h)
        half = len(fwd) // 2
        steady = {"forward_m_s": float(np.mean(fwd[half:])), "left_m_s": float(np.mean(left[half:])),
                  "yaw_rate_rad_s": float(np.mean(rate[half:]))}
        main = max((("forward_m_s", vx), ("left_m_s", vy), ("yaw_rate_rad_s", wz)), key=lambda kv: abs(kv[1]))
        series = np.asarray({"forward_m_s": fwd, "left_m_s": left, "yaw_rate_rad_s": rate}[main[0]])
        w = max(1, int(round(RISE_SMOOTH_S / dt)))
        smooth = np.convolve(series, np.ones(w) / w, mode="full")[:len(series)]     # trailing mean
        goal = 0.9 * steady[main[0]]
        rise = next(((i + 1) * dt for i, v in enumerate(smooth) if abs(v) >= abs(goal) > 0), None)
        out.append({"command": name, "commanded": {"vx": vx, "vy": vy, "wz": wz},
                    "steady": {k: round(v, 4) for k, v in steady.items()},
                    "ratio": round(steady[main[0]] / main[1], 4) if main[1] else None,
                    "rise_90_s": None if rise is None else round(rise, 3),
                    "fell": bool(getattr(s[-1], "roll_deg", 0.0) and abs(s[-1].roll_deg) > 45.0)})
    return out


# -------------------------------------------------------------------------------------------- 2. follow suite
def collision_off_config(noise: bool, base=None):
    """The simulator config of this test: the shared executor with its safety stop off; odometry noise on or off."""
    from ..params import SimConfig
    base = base or SimConfig()
    return dataclasses.replace(base, executor=dataclasses.replace(base.executor, safety_enabled=False),
                               odom_noise=dataclasses.replace(base.odom_noise, enabled=noise))


def _to_start_frame(x: float, y: float, start: Tuple[float, float, float]) -> Tuple[float, float]:
    dx, dy = x - start[0], y - start[1]
    c, s = math.cos(start[2]), math.sin(start[2])
    return c * dx + s * dy, -s * dx + c * dy


def _seg_dist(p, a, b) -> float:
    ab = (b[0] - a[0], b[1] - a[1])
    L2 = ab[0] ** 2 + ab[1] ** 2
    t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((p[0] - a[0]) * ab[0] + (p[1] - a[1]) * ab[1]) / L2))
    return math.hypot(p[0] - a[0] - t * ab[0], p[1] - a[1] - t * ab[1])


def measure(path: TestPath, trajectory: Sequence[dict], final_true: dict, start_world: dict, odom_end, report: dict
            ) -> dict:
    """The errors of one run (see the module docstring); ``trajectory`` / ``final_true`` / ``start_world``: the
    eval side's true poses (x, y, yaw_deg); ``odom_end``: the odometry pose at the end (start frame)."""
    st = (float(start_world["x"]), float(start_world["y"]), math.radians(float(start_world["yaw_deg"])))
    pts = [_to_start_frame(float(r["x"]), float(r["y"]), st) for r in trajectory]
    fx, fy = _to_start_frame(float(final_true["x"]), float(final_true["y"]), st)
    pts.append((fx, fy))
    poly = [(0.0, 0.0)] + [tuple(map(float, w)) for w in path.waypoints]
    goal = poly[-1]
    xt = [min(_seg_dist(p, a, b) for a, b in zip(poly[:-1], poly[1:])) for p in pts]
    a, b = poly[-2], poly[-1]
    seg = (b[0] - a[0], b[1] - a[1])
    L = math.hypot(*seg)
    overshoot = None if L == 0 else ((fx - goal[0]) * seg[0] + (fy - goal[1]) * seg[1]) / L
    cmd_len = sum(math.hypot(q[0] - p[0], q[1] - p[1]) for p, q in zip(poly[:-1], poly[1:]))
    true_len = sum(math.hypot(q[0] - p[0], q[1] - p[1]) for p, q in zip(pts[:-1], pts[1:]))
    yaw_end = math.degrees(_wrap_pi(math.radians(float(final_true["yaw_deg"])) - st[2]))
    head_err = None if path.final_yaw_deg is None else math.degrees(
        _wrap_pi(math.radians(yaw_end - float(path.final_yaw_deg))))
    return {"final_error_m": round(math.hypot(fx - goal[0], fy - goal[1]), 4),
            "final_error_odom_m": round(math.hypot(odom_end.x - goal[0], odom_end.y - goal[1]), 4),
            "odom_drift_m": round(math.hypot(fx - odom_end.x, fy - odom_end.y), 4),
            "overshoot_m": None if overshoot is None else round(overshoot, 4),
            "cross_track_rms_m": round(math.sqrt(sum(v * v for v in xt) / len(xt)), 4),
            "cross_track_max_m": round(max(xt), 4),
            "path_ratio": round(true_len / cmd_len, 4) if cmd_len > 0 else None,
            "final_heading_error_deg": None if head_err is None else round(head_err, 2),
            "end_yaw_deg": round(yaw_end, 2), "sim_time_s": round(float(report["sim_time_s"]), 3),
            "ending": report["ending"], "rescued": bool(report["rescued"])}


def run_in_process(embodiment: Embodiment, follower: FollowerConfig, path: TestPath, *, noise: bool, seed: int
                   ) -> dict:
    from ...score import EvalChannel
    from ..api import OdomPose, Pose2D
    from .sim import FollowerSim
    sim = FollowerSim(embodiment.build(), collision_off_config(noise), runs_root=None, save_frames=False,
                      follower=follower)
    sim.reset(Pose2D(0.0, 0.0, 0.0), seed=seed, run_id=f"followtest-{path.name}-{seed}")
    ev = EvalChannel(sim)
    start = ev.true_pose()
    rep = sim.follow_path(list(path.waypoints), final_yaw_deg=path.final_yaw_deg).as_dict()
    # the odometry a client reads: the wire rounds x and y to 0.1 mm (OdomPose.as_dict), so the in-process and socket
    # runs measure the same quantity (exact odometry 0.003153 m from the goal reads 0.003132 m on the wire)
    odom = OdomPose.from_dict(sim.odometry().as_dict())
    return measure(path, ev.truth()["trajectory"], ev.true_pose(), start, odom, rep)


def follower_args(follower: FollowerConfig) -> List[str]:
    """The simulator server's arguments for ``follower`` (none for the default: today's command lines)."""
    if follower.is_default:
        return []
    return (["--follower", follower.name]
            + (["--follower-params", json.dumps(dict(follower.params), sort_keys=True)] if follower.params else [])
            + (["--route-primitives"] if follower.route_primitives else []))


class SocketRunner:
    """The same runs through the simulator server, one server per (embodiment, follower, noise): the path the Isaac
    Go2 takes. Its log, run folders and eval-side files go under ``setup.work_dir/<name>``."""

    def __init__(self, embodiment: Embodiment, follower: FollowerConfig, *, noise: bool, setup: ServerSetup,
                 name: Optional[str] = None):
        from ..launch import launch_server
        if not embodiment.server_form:
            raise ValueError(f"embodiment {embodiment.name!r} has no simulator-server form")
        d = Path(setup.work_dir) / (name or f"{embodiment.name}-{follower.name}-noise_{'on' if noise else 'off'}")
        d.mkdir(parents=True, exist_ok=False)
        cfg = d / "sim_config.json"
        cfg.write_text(json.dumps(collision_off_config(noise).as_dict()))
        args = [*embodiment.server_args(d), "--config", str(cfg), "--runs-root", str(d / "runs"), "--eval-dir",
                str(d / "eval"), "--no-save-frames", *follower_args(follower), *setup.extra_args]
        self.handle = launch_server(args, python=setup.python, gpu_lock=setup.gpu_lock, log_path=str(d / "server.log"),
                                    ready_timeout_s=900, env=dict(setup.env))
        self.client = self.handle.client()

    def run(self, path: TestPath, *, seed: int) -> dict:
        from ...score import EvalChannel
        from ..api import Pose2D
        self.client.reset(Pose2D(0.0, 0.0, 0.0), seed=seed, run_id=f"followtest-{path.name}-{seed}")
        ev = EvalChannel(self.handle)
        start = ev.true_pose()
        rep = self.client.follow_path(list(path.waypoints), final_yaw_deg=path.final_yaw_deg).as_dict()
        return measure(path, ev.truth()["trajectory"], ev.true_pose(), start, self.client.odometry(), rep)

    def close(self) -> int:
        try:
            self.client.close()
        finally:
            rc = self.handle.stop()
        return rc


def _stats(values: List[float]) -> Optional[dict]:
    v = [x for x in values if x is not None]
    if not v:
        return None
    return {"mean": round(statistics.fmean(v), 4), "sd": round(statistics.stdev(v), 4) if len(v) > 1 else 0.0,
            "min": round(min(v), 4), "max": round(max(v), 4)}


METRICS = ("final_error_m", "overshoot_m", "cross_track_rms_m", "cross_track_max_m", "path_ratio",
           "final_heading_error_deg", "final_error_odom_m", "odom_drift_m", "sim_time_s")


def _unavailable(emb: Embodiment, server: Optional[ServerSetup]) -> Optional[str]:
    if server is None and not emb.in_process:
        return "needs the simulator server (ServerSetup; ./mapnav followtest --socket)"
    if server is not None and not emb.server_form:
        return "has no simulator-server form (its synthetic errors exist in process only)"
    return None


def _runs_with_noise(emb: Embodiment) -> bool:
    """False for a body that requires its odometer without noise (``sim.bodies``: the point, owner decision O76): the
    server refuses it the noise, so it has no such run in this process either."""
    from .. import bodies
    return bodies.get(emb.body).sim_config_requires.get("odom_noise.enabled", True) is not False


def follow_suite(embodiments: Sequence[str], followers: Sequence[FollowerConfig], paths: Sequence[str], *,
                 seeds: int = 3, noise_modes: Sequence[bool] = (False, True), server: Optional[ServerSetup] = None,
                 log: Callable[[str], None] = print) -> dict:
    """Every embodiment x follower x path, noise off (one run: deterministic) and on (``seeds`` odometry-noise
    seeds; not for a body that requires none, ``_runs_with_noise``, which the skipped list names), in this process or
    through the simulator server (``server``). Returns the per-run rows and, per cell, each metric's mean / sd / min /
    max over the seeds."""
    rows, cells, skipped = [], [], []
    for en in embodiments:
        emb = EMBODIMENTS[en]
        why = _unavailable(emb, server)
        if why:
            skipped.append({"embodiment": en, "why": why})
            log(f"skip {en}: {why}")
            continue
        modes = list(noise_modes)
        if True in modes and not _runs_with_noise(emb):
            modes.remove(True)
            why = "its body requires the odometer without noise: no run with noise on (owner decision O76)"
            skipped.append({"embodiment": en, "why": why})
            log(f"skip {en}, noise on: {why}")
        for fcfg in followers:
            for noise in modes:
                runner = SocketRunner(emb, fcfg, noise=noise, setup=server) if server is not None else None
                try:
                    for pn in paths:
                        path = PATHS[pn]
                        got = []
                        for seed in (range(seeds) if noise else (0,)):
                            m = runner.run(path, seed=seed) if runner else \
                                run_in_process(emb, fcfg, path, noise=noise, seed=seed)
                            row = {"embodiment": en, "follower": fcfg.name, "path": pn, "noise": noise, "seed": seed,
                                   **m}
                            rows.append(row)
                            got.append(row)
                        cell = {"embodiment": en, "follower": fcfg.name, "path": pn, "noise": noise, "n": len(got),
                                "spread_over": f"{len(got)} odometry-noise seeds" if noise else "deterministic",
                                "endings": {e: sum(r["ending"] == e for r in got) for e in sorted({r["ending"]
                                                                                                    for r in got})},
                                **{k: _stats([r[k] for r in got]) for k in METRICS}}
                        cells.append(cell)
                        fe = cell["final_error_m"]
                        log(f"{en:20s} {fcfg.name:18s} {pn:15s} noise={'on ' if noise else 'off'} "
                            f"final {fe['mean']:.3f} m (max {fe['max']:.3f})  xtrack rms "
                            f"{cell['cross_track_rms_m']['mean']:.3f}  {cell['endings']}")
                finally:
                    if runner is not None:
                        runner.close()
    return {"rows": rows, "cells": cells, "skipped": skipped}


def markdown_table(cells: Sequence[dict], noise: bool) -> str:
    head = ("| embodiment | follower | path | final error m (mean / max) | overshoot m | cross-track RMS / max m | "
            "path ratio | heading err deg | time s | endings |")
    lines = [head, "|" + "---|" * 10]
    for c in cells:
        if c["noise"] != noise:
            continue

        def f(k, w="mean", nd=3):
            s = c.get(k)
            return "-" if not s else f"{s[w]:.{nd}f}"
        lines.append(f"| {c['embodiment']} | {c['follower']} | {c['path']} | {f('final_error_m')} / "
                     f"{f('final_error_m', 'max')} | {f('overshoot_m')} | {f('cross_track_rms_m')} / "
                     f"{f('cross_track_max_m', 'max')} | {f('path_ratio')} | {f('final_heading_error_deg', nd=1)} | "
                     f"{f('sim_time_s', nd=1)} | {c['endings']} |")
    return "\n".join(lines)


def write_report(out: Path, *, embodiments: Sequence[str], followers: Sequence[FollowerConfig], paths: Sequence[str],
                 seeds: int, noise_modes: Sequence[bool], server: Optional[ServerSetup] = None, locomotion: bool = True,
                 log: Callable[[str], None] = print) -> dict:
    """Run the test and write ``followtest.json`` and ``followtest.md`` into ``out`` (the caller's folder; refused
    when it already holds a report, so a report is never overwritten); through the server, the servers' folders go to
    ``out/servers``. Returns the report."""
    out = Path(out)
    if (out / "followtest.json").exists():
        raise FileExistsError(f"{out / 'followtest.json'} exists: a report is never overwritten")
    out.mkdir(parents=True, exist_ok=True)
    report = {"embodiments": {n: EMBODIMENTS[n].description for n in embodiments},
              "collision": "off: open ground, no obstacles; the shared executor's safety stop disabled",
              "followers": [f.as_dict() for f in followers], "paths": {n: PATHS[n].waypoints for n in paths},
              "through_server": server is not None}
    if locomotion and server is None:
        report["locomotion"] = {n: locomotion_probe(EMBODIMENTS[n].build()) for n in embodiments
                                if EMBODIMENTS[n].in_process}
    if server is not None:
        server = dataclasses.replace(server, work_dir=out / "servers")
    report.update(follow_suite(embodiments, followers, paths, seeds=seeds, noise_modes=noise_modes, server=server,
                               log=log))
    (out / "followtest.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
    md = ["# Collision-off follower test", "", report["collision"], ""]
    for nz in noise_modes:
        md += [f"## odometry noise {'on' if nz else 'off'}", "", markdown_table(report["cells"], nz), ""]
    (out / "followtest.md").write_text("\n".join(md) + "\n")
    return report


__all__ = ["EMBODIMENTS", "LOCOMOTION_COMMANDS", "METRICS", "PATHS", "PERTURBED", "Embodiment", "ServerSetup",
           "SocketRunner", "TestPath", "collision_off_config", "follow_suite", "follower_args", "locomotion_probe",
           "markdown_table", "measure", "run_in_process", "write_report"]
