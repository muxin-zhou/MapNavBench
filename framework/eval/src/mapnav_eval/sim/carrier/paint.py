"""What on a stage is paint and not a solid: the point takes it out of the scene it queries (its backends).

A stage exported from a game engine can give a decal a collider. A decal is paint projected on what lies under it; the
export makes of its projection one flat sheet, which no camera sees, RGB or depth, and whose collider answers every
query. On area C's stage 151 of them, up to 35 m wide and up to 1.5 m over the road: one stands 0.46 m over a road for
30 m, and paid runs stopped there at open road and called it an invisible barrier. Treated as a solid it stops a walk at
nothing, or carries the point on air.

The rule is one for every stage, and names no stage's prims: a collider is paint when it says so (its prim's path or its
material's path names a decal) and it has no body (its points lie in one plane). A solid named a decal keeps its
collider, and so does a sheet of any other name, which may be a floor or a wall. Anything else like it that refuses a
move is named in the evaluation-side log.
"""
from __future__ import annotations

import re
from typing import Iterable, Sequence

import numpy as np

PAINT_NAME = re.compile("decal", re.IGNORECASE)
FLAT_M = 1e-3                       # points within this of one plane have no body


def is_flat(points: Sequence[Sequence[float]]) -> bool:
    """Whether the points lie in one plane."""
    centred = np.asarray(points, dtype=np.float64)
    if centred.ndim != 2 or len(centred) < 3:
        return False
    centred = centred - centred.mean(axis=0)
    normal = np.linalg.svd(centred, full_matrices=False)[2][-1]
    return bool(np.abs(centred @ normal).max() <= FLAT_M)


def is_paint(names: Iterable[str], points: Sequence[Sequence[float]]) -> bool:
    """Whether a collider with these names (its prim's path, its material's) and these points is only paint."""
    return any(PAINT_NAME.search(name) for name in names) and is_flat(points)
