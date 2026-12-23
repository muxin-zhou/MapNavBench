"""Where a waypoint path is split into pieces that a follower's control law takes as given (``FollowerSpec.pieces``).

NavVerse's waypoint law and a path tracker ended by Nav2's goal checker both assume a path that never comes back near
itself. A method may send any path, so ``FollowerSim`` follows such a path in pieces, one after another, each from
where the last one ended. The rules use the follower's own constants; nothing depends on a scene.
"""
from __future__ import annotations

import math
from typing import List

import numpy as np


def _samples(points: np.ndarray, step_m: float = 0.05, max_per_leg: int = 200) -> tuple:
    """Points along the polyline ``points`` (every ``step_m``, at most ``max_per_leg`` per leg), and their arc
    lengths."""
    out, arc, s = [points[0]], [0.0], 0.0
    for a, b in zip(points[:-1], points[1:]):
        leg = float(np.hypot(*(b - a)))
        n = max(1, min(max_per_leg, int(math.ceil(leg / step_m))))
        for k in range(1, n + 1):
            out.append(a + (b - a) * (k / n))
            arc.append(s + leg * k / n)
        s += leg
    return np.asarray(out), np.asarray(arc)


def follow_pieces(start_xy, pts: np.ndarray, *, term_dist: float, arrive_dist: float, lookahead: float) -> List[tuple]:
    """Split ``pts`` into pieces [(begin, end), ...] that NavVerse's WaypointFollower follows as given.

    Its control law (kept verbatim in navverse.py) assumes a path that never comes back near itself: every
    update it (1) stops when the robot is within ``term_dist`` of the LAST waypoint, and (2) moves its target index to
    the waypoint NEAREST the robot. A path back to its start therefore "arrives" at once, and a path passing near a
    later waypoint skips ahead. NavVerse never meets this (its A* paths do not revisit themselves); an agent may send
    any path. A waypoint starts a new piece when the robot, on the path before it, would trigger either rule:
    (1) a point of the earlier path within ``term_dist + arrive_dist`` of it (``arrive_dist`` allowing for
    cross-track error) whose distance along the path to it exceeds the straight distance by more than ``lookahead``;
    (2) a point of an earlier leg (before the leg that ends at it) to which it is strictly nearer than every waypoint
    already in the piece. The first waypoint of a piece is always taken. The rule is the law's own, from its own
    constants: nothing depends on a scene. A path with neither condition is one piece (NavVerse's behaviour)."""
    pieces, begin = [], 0
    anchor = np.asarray(start_xy, float)
    for j in range(1, len(pts)):
        earlier = np.vstack([anchor, pts[begin:j]])           # the piece's path up to the waypoint before pts[j]
        q, s_q = _samples(earlier)
        w = pts[j]
        d_w = np.hypot(*(q - w).T)
        s_w = s_q[-1] + float(np.hypot(*(w - pts[j - 1])))
        early_stop = bool(np.any((d_w < term_dist + arrive_dist) & (s_w - s_q > d_w + lookahead)))
        d_in = np.min(np.hypot(q[:, None, 0] - pts[begin:j][None, :, 0], q[:, None, 1] - pts[begin:j][None, :, 1]),
                      axis=1)
        on_earlier_legs = s_q < s_q[-1] - 1e-9                # excludes the end point pts[j - 1] itself
        nearest_jump = bool(np.any((d_w < d_in) & on_earlier_legs))
        if early_stop or nearest_jump:
            pieces.append((begin, j))
            begin, anchor = j, pts[j - 1]
    pieces.append((begin, len(pts)))
    return pieces


def tracker_pieces(start_xy, pts: np.ndarray, *, goal_tol: float, lookahead: float) -> List[tuple]:
    """Split ``pts`` into pieces [(begin, end), ...] for a path tracker ended by Nav2's SimpleGoalChecker.

    The goal checker looks at the distance to the LAST pose only, so a path that comes back near its end point earlier
    on (a loop back to the start, a reversal) is "reached" while the robot is still on that earlier part. A waypoint
    ends the piece before it when a point of the piece's earlier path lies within ``goal_tol + lookahead`` of it (the
    tracker keeps within about the lookahead distance of the path) and its distance along the path to the waypoint
    exceeds the straight distance by more than ``lookahead`` (so the final approach itself does not count). The rule
    uses the tracker's own constants; a path without such a return is one piece."""
    pieces, begin = [], 0
    anchor = np.asarray(start_xy, float)
    for j in range(len(pts)):
        if j == begin:
            continue
        earlier = np.vstack([anchor, pts[begin:j]])
        q, s_q = _samples(earlier)
        w = pts[j]
        d_w = np.hypot(*(q - w).T)
        s_w = s_q[-1] + float(np.hypot(*(w - pts[j - 1])))
        if bool(np.any((d_w < goal_tol + lookahead) & (s_w - s_q > d_w + lookahead))):
            pieces.append((begin, j))
            begin, anchor = j, pts[j - 1]
    pieces.append((begin, len(pts)))
    return pieces


__all__ = ["follow_pieces", "tracker_pieces"]
