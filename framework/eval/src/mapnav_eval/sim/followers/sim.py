"""``FollowerSim``: the harness simulator (``BackendSim``) with a swappable follower (``mapnav_eval.sim.followers``).

The simulator server always runs this class. It adds one call and, when asked, routes the existing motion calls
through the selected follower:

- ``follow_path(waypoints, final_yaw_deg=None)``: walk through waypoints given in the ODOMETRY frame (metres, the
  frame ``odometry()`` reports in) with the configured follower; returns a ``FollowReport``;
- ``route_primitives`` (follower config): ``turn`` / ``turn_to`` / ``walk`` (and so ``follow_segments``) are executed
  by the follower too, so a method written against the plain harness API runs unchanged on another lower layer.

Every follower steps the robot through the harness's own ``_tick`` (noisy odometry, truth log, episode caps,
out-of-area rule, rescue snapshots), checks the harness's own fell rule (and rescue limit) every tick and uses the
harness's own stop rule, on the rig's level forward camera, while it moves forward. A follower receives the odometry
pose only.

With the default follower (``harness``, nothing routed) the object behaves exactly as ``BackendSim``: no method of the
harness is overridden in effect, ``follow_path`` drives the harness's own ``turn_to`` / ``walk``, and the run rules and
run.json are the harness's own, so its records pair with plain harness records (the parity tests show it). A
non-default follower is diagnostic only: a comparison run refuses it, and it adds a ``follower`` block (the resolved
constants and the sha256 of its code) to run.json and to the run rules, so its records never pair with records of
another lower layer (``mapnav_eval.score.like_key``).
"""
from __future__ import annotations

import collections
import math
from typing import List, Optional, Sequence

import numpy as np

from ..api import FollowReport, SegmentReport, TurnReport, WalkReport, wrap_deg
from ..backend_sim import BackendSim
from . import FollowerConfig, code_identity, get, resolved
from .navverse import NO_YAW

MAX_WAYPOINTS = 256


def _wrap_pi(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


class FollowerSim(BackendSim):
    """``BackendSim`` with a follower (``follower=FollowerConfig(...)``; default: the harness executor itself)."""

    def __init__(self, *args, follower: Optional[FollowerConfig] = None, **kwargs):
        self.follower = follower or FollowerConfig()
        super().__init__(*args, **kwargs)
        self._spec = get(self.follower.name)
        self._constants = self._spec.resolve(self.p, self.follower.params)
        self._routed = bool(self.follower.route_primitives)
        if self.run_config is not None and self.run_config.purpose == "comparison" and not self.follower.is_default:
            raise ValueError("a comparison run uses the harness executor as its lower layer (owner decision "
                             f"2026-10-19: other followers are diagnostic only); follower {self.follower.name!r} "
                             "is for diagnostic runs only")

    # ================================================================== identity
    def follower_info(self) -> dict:
        return {**resolved(self.follower, self.p), "is_default": self.follower.is_default,
                "code": code_identity(self._spec), "origin": self._spec.origin}

    def reset(self, start, seed: int, run_id: Optional[str] = None, run_meta: Optional[dict] = None) -> None:
        if not self.follower.is_default:
            run_meta = {**(run_meta or {}), "follower": self.follower_info()}
        super().reset(start, seed, run_id=run_id, run_meta=run_meta)

    def _run_rules(self) -> dict:
        rules = super()._run_rules()
        if self.follower.is_default:
            return rules
        return {**rules, "follower": self.follower_info()}

    # ================================================================== the plain motion calls
    def turn(self, delta_yaw_deg: float) -> TurnReport:
        if not self._routed:
            return super().turn(delta_yaw_deg)
        self._need_reset()
        rep = self._follow_turn(float(delta_yaw_deg), tag="turn")
        self._sim_log({"op": "turn", "args": {"delta_yaw_deg": delta_yaw_deg}, "report": rep.as_dict(),
                       "follower": self.follower.name})
        return rep

    def turn_to(self, yaw_odo_deg: float) -> TurnReport:
        if not self._routed:
            return super().turn_to(yaw_odo_deg)
        self._need_reset()
        delta = wrap_deg(float(yaw_odo_deg) - self.odo.pose().yaw_deg)
        rep = self._follow_turn(delta, tag="turn_to")
        self._sim_log({"op": "turn_to", "args": {"yaw_odo_deg": yaw_odo_deg}, "report": rep.as_dict(),
                       "follower": self.follower.name})
        return rep

    def walk(self, distance_m: float) -> WalkReport:
        if not self._routed:
            return super().walk(distance_m)
        self._need_reset()
        rep = self._follow_walk(float(distance_m))
        self._sim_log({"op": "walk", "args": {"distance_m": distance_m}, "report": rep.as_dict(),
                       "follower": self.follower.name})
        return rep

    # ================================================================== follow_path
    def follow_path(self, waypoints: Sequence[Sequence[float]], final_yaw_deg: Optional[float] = None) -> FollowReport:
        """Walk through ``waypoints`` [[x, y], ...] (odometry frame, metres) with the configured follower, then face
        ``final_yaw_deg`` (odometry yaw, degrees, counter-clockwise +) when given. Each leg (the first from the current
        pose) is at most the executor's ``walk_max_m``."""
        self._need_reset()
        pts = self._check_waypoints(waypoints)
        if final_yaw_deg is not None and not math.isfinite(float(final_yaw_deg)):
            raise ValueError("final_yaw_deg must be finite")
        if self._spec.kind == "primitive":
            rep = self._follow_primitive(pts, final_yaw_deg)
        elif self._spec.kind == "path":
            rep = self._follow_tracker(pts, final_yaw_deg)
        else:
            rep = self._follow_waypoints(pts, final_yaw_deg)
        self._sim_log({"op": "follow_path", "args": {"waypoints": [list(map(float, p)) for p in pts],
                                                     "final_yaw_deg": final_yaw_deg},
                       "report": rep.as_dict(), "follower": self.follower.name})
        return rep

    def _check_waypoints(self, waypoints) -> np.ndarray:
        arr = np.asarray(waypoints, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != 2 or not 1 <= len(arr) <= MAX_WAYPOINTS:
            raise ValueError(f"waypoints must be 1..{MAX_WAYPOINTS} rows of (x, y) in the odometry frame")
        if not np.isfinite(arr).all():
            raise ValueError("waypoints must be finite")
        o = self.odo.pose()
        prev = np.array([o.x, o.y])
        for p in arr:
            leg = float(np.hypot(*(p - prev)))
            if leg > self.p.walk_max_m + 1e-9:
                raise ValueError(f"a leg of {leg:.2f} m exceeds walk_max_m {self.p.walk_max_m} m; add waypoints")
            prev = p
        return arr

    @staticmethod
    def _path_length(o, pts: np.ndarray) -> float:
        prev, total = np.array([o.x, o.y]), 0.0
        for p in pts:
            total += float(np.hypot(*(p - prev)))
            prev = p
        return total

    def _follow_primitive(self, pts: np.ndarray, final_yaw_deg: Optional[float]) -> FollowReport:
        """The harness follower: per waypoint, the harness's own turn_to toward it and walk to it (each computed from
        the current odometry pose, so errors do not add up); a remainder below walk_min_m is not walked."""
        p = self.p
        t0, o0, yaw0 = self.backend.sim_time(), self.odo.pose(), self.odo.yaw_unwrapped_deg
        commanded = self._path_length(o0, pts)
        segments: List[SegmentReport] = []
        ending, blocked_at, rescued, reached, walked = "done", None, False, 0, 0.0
        for x, y in pts:
            o = self.odo.pose()
            dist = math.hypot(x - o.x, y - o.y)
            if dist >= p.walk_min_m:
                tr = BackendSim.turn_to(self, math.degrees(math.atan2(y - o.y, x - o.x)))
                rescued = rescued or tr.rescued
                if tr.ending != "done":
                    segments.append(SegmentReport(tr, None))
                    ending = tr.ending
                    break
                wr = BackendSim.walk(self, min(dist, p.walk_max_m))
                segments.append(SegmentReport(tr, wr))
                rescued = rescued or wr.rescued
                if wr.ending != "done":
                    ending = wr.ending
                    blocked_at = None if wr.blocked_at_m is None else walked + wr.blocked_at_m
                    walked += wr.odom_distance_m
                    break
                walked += wr.odom_distance_m
            reached += 1
        if ending == "done" and final_yaw_deg is not None:
            tr = BackendSim.turn_to(self, float(final_yaw_deg))
            segments.append(SegmentReport(tr, None))
            rescued = rescued or tr.rescued
            if tr.ending != "done":
                ending = tr.ending
        o1 = self.odo.pose()
        return FollowReport(follower=self.follower.name, waypoints=len(pts), waypoints_reached=reached,
                            commanded_path_m=commanded, odom_path_m=walked,
                            odom_distance_m=math.hypot(o1.x - o0.x, o1.y - o0.y),
                            final_error_m=math.hypot(pts[-1][0] - o1.x, pts[-1][1] - o1.y),
                            net_turn_deg=self.odo.yaw_unwrapped_deg - yaw0, ending=ending, blocked_at_m=blocked_at,
                            rescued=rescued, sim_time_s=self.backend.sim_time() - t0,
                            segments=[s.as_dict() for s in segments])

    def _follow_waypoints(self, pts: np.ndarray, final_yaw_deg: Optional[float]) -> FollowReport:
        """The waypoint follower along ``pts``. A final heading goes to the follower with the last waypoint when the
        profile can move sideways; a unicycle profile (``FollowerSpec.unicycle``) reaches the point first and then
        turns in place to it (NavVerse's final approach removes a sideways offset by sideways motion: a unicycle
        facing a set heading next to the point cannot close it and stalls, as NavVerse's own turtlebot profile does;
        golden scenario navverse_turtlebot/behind_final_yaw)."""
        o0, yaw0, t0 = self.odo.pose(), self.odo.yaw_unwrapped_deg, self.backend.sim_time()
        targets = np.concatenate([pts, np.full((len(pts), 1), NO_YAW)], axis=1)
        c = self._constants
        separate_turn = final_yaw_deg is not None and bool(self._spec.unicycle(c))
        if final_yaw_deg is not None and not separate_turn:  # wrapped: a yaw above 10 rad means "no yaw" (NavVerse)
            targets[-1, 2] = _wrap_pi(math.radians(float(final_yaw_deg)))
        legs = np.hypot(*np.diff(np.vstack([[o0.x, o0.y], pts]), axis=0).T)
        pieces = self._spec.pieces((o0.x, o0.y), pts, c)
        out = {"ending": "done", "blocked_at": None, "rescued": False, "path_m": 0.0, "reached": 0}
        for begin, end in pieces:                             # one after another; each from where the last ended
            budget = float(sum(self.p.turn_timeout_s + self.p.walk_timeout_s(float(l)) for l in legs[begin:end]))
            got = self._track(targets[begin:end], budget, walking=True, tag="follow")
            out = {"ending": got["ending"], "rescued": out["rescued"] or got["rescued"],
                   "blocked_at": None if got["blocked_at"] is None else out["path_m"] + got["blocked_at"],
                   "path_m": out["path_m"] + got["path_m"], "reached": begin + got["reached"]}
            if got["ending"] != "done":
                break
        if separate_turn and out["ending"] == "done":
            o = self.odo.pose()
            turn = self._track(np.array([[o.x, o.y, _wrap_pi(math.radians(float(final_yaw_deg)))]]),
                               self.p.turn_timeout_s, walking=False, tag="follow_turn", rotate_only=True)
            out = {**out, "ending": turn["ending"], "rescued": out["rescued"] or turn["rescued"],
                   "path_m": out["path_m"] + turn["path_m"]}
        o1 = self.odo.pose()
        if out["ending"] == "done" or final_yaw_deg is None:
            self._heading_target = self.odo.yaw_unwrapped_deg
        return FollowReport(follower=self.follower.name, waypoints=len(pts), waypoints_reached=out["reached"],
                            commanded_path_m=float(legs.sum()), odom_path_m=out["path_m"],
                            odom_distance_m=math.hypot(o1.x - o0.x, o1.y - o0.y),
                            final_error_m=math.hypot(pts[-1][0] - o1.x, pts[-1][1] - o1.y),
                            net_turn_deg=self.odo.yaw_unwrapped_deg - yaw0, ending=out["ending"],
                            blocked_at_m=out["blocked_at"], rescued=out["rescued"],
                            sim_time_s=self.backend.sim_time() - t0, pieces=len(pieces))

    def _follow_tracker(self, pts: np.ndarray, final_yaw_deg: Optional[float]) -> FollowReport:
        """A path tracker (kind "path"): the path in the follower's pieces (``FollowerSpec.pieces``, one after
        another, each from where the last ended), the final heading (if any) handed to the tracker with the last
        waypoint. The time budget is the waypoint followers' (a turn and a walk per leg), plus a turn for a final
        heading."""
        o0, yaw0, t0 = self.odo.pose(), self.odo.yaw_unwrapped_deg, self.backend.sim_time()
        targets = np.concatenate([pts, np.full((len(pts), 1), NO_YAW)], axis=1)
        if final_yaw_deg is not None:
            targets[-1, 2] = _wrap_pi(math.radians(float(final_yaw_deg)))
        legs = np.hypot(*np.diff(np.vstack([[o0.x, o0.y], pts]), axis=0).T)
        pieces = self._spec.pieces((o0.x, o0.y), pts, self._constants)
        out = {"ending": "done", "blocked_at": None, "rescued": False, "path_m": 0.0, "reached": 0}
        for k, (begin, end) in enumerate(pieces):
            budget = float(sum(self.p.turn_timeout_s + self.p.walk_timeout_s(float(l)) for l in legs[begin:end]))
            if final_yaw_deg is not None and k == len(pieces) - 1:
                budget += self.p.turn_timeout_s
            got = self._track(targets[begin:end], budget, walking=True, tag="follow")
            out = {"ending": got["ending"], "rescued": out["rescued"] or got["rescued"],
                   "blocked_at": None if got["blocked_at"] is None else out["path_m"] + got["blocked_at"],
                   "path_m": out["path_m"] + got["path_m"], "reached": begin + got["reached"]}
            if got["ending"] != "done":
                break
        o1 = self.odo.pose()
        if out["ending"] == "done" or final_yaw_deg is None:
            self._heading_target = self.odo.yaw_unwrapped_deg
        return FollowReport(follower=self.follower.name, waypoints=len(pts), waypoints_reached=out["reached"],
                            commanded_path_m=float(legs.sum()), odom_path_m=out["path_m"],
                            odom_distance_m=math.hypot(o1.x - o0.x, o1.y - o0.y),
                            final_error_m=math.hypot(pts[-1][0] - o1.x, pts[-1][1] - o1.y),
                            net_turn_deg=self.odo.yaw_unwrapped_deg - yaw0, ending=out["ending"],
                            blocked_at_m=out["blocked_at"], rescued=out["rescued"],
                            sim_time_s=self.backend.sim_time() - t0, pieces=len(pieces))

    # ================================================================== routed primitives
    def _follow_walk(self, ell: float) -> WalkReport:
        """``walk`` through the follower: a waypoint ``ell`` metres along the heading the harness walk would hold
        (the last turn's target when within heading_target_max_dev_deg, else the current yaw); same range check."""
        p = self.p
        if not (p.walk_min_m - 1e-9 <= ell <= p.walk_max_m + 1e-9):
            raise ValueError(f"walk distance {ell} m outside [{p.walk_min_m}, {p.walk_max_m}] m")
        t0, o0 = self.backend.sim_time(), self.odo.pose()
        yaw_now = self.odo.yaw_unwrapped_deg
        tgt = self._heading_target
        yaw_ref = tgt if tgt is not None and abs(tgt - yaw_now) <= p.heading_target_max_dev_deg else yaw_now
        self._heading_target = yaw_ref
        r = math.radians(yaw_ref)
        target = np.array([[o0.x + ell * math.cos(r), o0.y + ell * math.sin(r), NO_YAW]])
        out = self._track(target, p.walk_timeout_s(ell), walking=True, tag="walk")
        o1 = self.odo.pose()
        return WalkReport(commanded_m=ell, odom_distance_m=math.hypot(o1.x - o0.x, o1.y - o0.y),
                          net_turn_deg=self.odo.yaw_unwrapped_deg - yaw_ref, ending=out["ending"],
                          blocked_at_m=out["blocked_at"], rescued=out["rescued"],
                          sim_time_s=self.backend.sim_time() - t0)

    def _follow_turn(self, delta_deg: float, tag: str) -> TurnReport:
        """``turn`` through the follower: face current yaw + delta in place, under the follower's yaw law (the follower
        takes the shorter way round, so |delta| > 180 ends at the same heading by the other side); done on the yaw
        alone (``rotate_only``). No safety check, as for the harness's turn."""
        t0, o0, y_start = self.backend.sim_time(), self.odo.pose(), self.odo.yaw_unwrapped_deg
        target_deg = y_start + delta_deg
        target = np.array([[o0.x, o0.y, _wrap_pi(math.radians(target_deg))]])
        out = self._track(target, self.p.turn_timeout_s, walking=False, tag=tag, rotate_only=True)
        self._heading_target = target_deg
        ending = out["ending"] if out["ending"] in ("done", "fell") else "timeout"
        return TurnReport(commanded_deg=delta_deg, odom_turn_deg=self.odo.yaw_unwrapped_deg - y_start, ending=ending,
                          sim_time_s=self.backend.sim_time() - t0, rescued=out["rescued"])

    # ================================================================== the control loop
    def _track(self, targets: np.ndarray, budget_s: float, *, walking: bool, tag: str,
               rotate_only: bool = False) -> dict:
        """Drive the follower to ``targets`` [[x, y, yaw | NO_YAW], ...] (odometry frame) at the control rate.

        Each control period: the follower's command from the odometry pose; the episode budget; while walking and
        commanding forward motion, the harness safety check at its rate (blocked after safety_consecutive hits; a
        pause in forward motion re-arms it) and the stuck rule over stuck_window_s of forward motion; one harness
        ``_tick``; the harness fell rule. Ends: done (the follower arrived), blocked, stuck, fell (rescued) or timeout
        (``budget_s`` of simulated time). Then the harness settle, as after every primitive. ``rotate_only``: a turn in
        place, done on the heading alone, with the follower's ``FollowerSpec.turn_in_place`` constants (NavVerse's
        law: its term_dist infinite, so its yaw law alone acts; a path tracker gets a one-pose path with that
        heading). A path tracker that loses the path (Nav2: the robot farther from it than the plan's crop distance)
        ends "stuck"."""
        p = self.p
        constants = self._spec.turn_in_place(dict(self._constants)) if rotate_only else dict(self._constants)
        follower = self._spec.build(constants, float(self.backend.control_dt))
        t0 = self.backend.sim_time()
        o = self.odo.pose()
        prev = (o.x, o.y)
        path_m, consecutive, next_safety = 0.0, 0, None
        hist: collections.deque = collections.deque()
        every, cams = self._walk_capture
        next_cap = None if (every is None or not walking) else t0 + every
        ending, blocked_at, rescued = None, None, False
        while True:
            t = self.backend.sim_time()
            o = self.odo.pose()
            vx, vy, wz = follower.update((o.x, o.y), o.yaw, targets)
            if follower.arrived_at_goal:
                ending = "done"
                break
            if getattr(follower, "failed", None):
                self.log.executor({"t": round(t, 3), "check": "follower", "during": tag, "failed": follower.failed})
                ending = "stuck"
                break
            if t - t0 >= budget_s:
                ending = "timeout"
                break
            forward = walking and vx > 0.0
            if forward:
                if p.safety_enabled:
                    if next_safety is None:
                        next_safety = t
                    if t >= next_safety - 1e-9:
                        dmin = self._safety_min_depth()
                        hit = dmin < p.safety_stop_depth_m
                        consecutive = consecutive + 1 if hit else 0
                        self.log.executor({"t": round(t, 3), "check": "safety", "during": tag,
                                           "min_depth_m": None if math.isinf(dmin) else round(dmin, 3), "hit": hit,
                                           "consecutive": consecutive})
                        if consecutive >= p.safety_consecutive:
                            ending, blocked_at = "blocked", path_m
                            break
                        next_safety += 1.0 / p.safety_rate_hz
                hist.append((t, o.x, o.y))
                while len(hist) > 1 and hist[1][0] <= t - p.stuck_window_s + 1e-9:
                    hist.popleft()
                if hist[0][0] <= t - p.stuck_window_s + 1e-9:
                    prog = math.hypot(o.x - hist[0][1], o.y - hist[0][2])
                    if prog < p.stuck_min_progress_m:
                        self.log.executor({"t": round(t, 3), "check": "stuck", "during": tag,
                                           "progress_m": round(prog, 4)})
                        ending = "stuck"
                        break
            else:
                consecutive, next_safety = 0, None
                hist.clear()
            st = self._tick(vx, vy, wz)
            if self._fell(st):
                self._rescue(st, tag)
                ending, rescued = "fell", True
                break
            o2 = self.odo.pose()
            path_m += math.hypot(o2.x - prev[0], o2.y - prev[1])
            prev = (o2.x, o2.y)
            if next_cap is not None and self.backend.sim_time() >= next_cap - 1e-9:
                self._walk_frames.extend(self.capture_frames(cams))
                next_cap += every
        if ending != "fell" and self._settle(tag):
            ending, rescued = "fell", True
        if ending != "fell":
            o3 = self.odo.pose()
            path_m += math.hypot(o3.x - prev[0], o3.y - prev[1])
        reached = len(targets) if ending == "done" else int(follower.current_wp_idx)
        return {"ending": ending, "blocked_at": blocked_at, "rescued": rescued, "path_m": path_m,
                "reached": reached}


__all__ = ["MAX_WAYPOINTS", "FollowerSim"]
