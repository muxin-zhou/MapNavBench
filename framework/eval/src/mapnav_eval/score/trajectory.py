"""The true position at a time on a trajectory: one rule for every scorer module (``episode``, ``geodesic``).
EVALUATION SIDE ONLY."""
from __future__ import annotations

import numpy as np


def pose_at(traj: np.ndarray, t: float) -> np.ndarray:
    """Linear interpolation of x, y at time t (clamped to the trajectory)."""
    ts = traj[:, 0]
    if t <= ts[0]:
        return traj[0, 1:3]
    if t >= ts[-1]:
        return traj[-1, 1:3]
    i = int(np.searchsorted(ts, t))
    t0, t1 = ts[i - 1], ts[i]
    a = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
    return traj[i - 1, 1:3] * (1 - a) + traj[i, 1:3] * a
