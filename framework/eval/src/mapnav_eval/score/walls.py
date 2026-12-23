"""The walls rule indoors (clean round W2): a robot within the headline radius of an indoor goal has arrived only when no
wall stands between it and the goal; the wall cells near a goal as the draw stores them in the episode row
(``goal.walls``, made by ``mapnav_runner.walls_grid.region`` from the area's wall grid, on any free floor's grid: an
area's or a closure world's) and as the scorer and the draw's checks read them.

The rule (``RULE``, the coordinator's of 18 Dec 2026): a wall is a 5 cm cell of the area's free-floor grid where its
Isaac stage is solid at 1.2, 1.5 and 1.8 m above the floor (the area's wall grid, a pinned truth file: what blocks the
straight line above furniture height; an open counter, solid at 1.2 m only, does not). Two kinds of wall cell do not
count (``mapnav_runner.walls_grid``): one on the free floor (a thing hanging over the floor the robot drives on: a
robot that stands under it still sees the goal), and the goal's own, the cells less than ``OWN_M`` from its pieces (the
cells they meet, grown by 2 cells: a tall goal, a cupboard say, is solid at those heights itself, and a line on
a 5 cm grid can clip a wall's corner next to the goal; a wall thinner than that right against the goal is no wall). A robot within r of the goal's zone has arrived when the straight line from it to the zone's
nearest point crosses no wall cell that counts. The zone of an object is the hull of its pieces and its walkway end only
when no wall lies between them (rule 6: the line from the end to the pieces' nearest point crosses none); otherwise its
pieces alone (``mapnav_runner.episode_draw.zone_shape``).

"Crosses" is exact: the line's inside meets the inside of the union of the wall cells' squares (shapely's DE-9IM
pattern ``T********``): a line through a wall passes; a line that only runs along a wall's face or touches its corner
does not. The line starts at the robot's centre wherever it stands, on the grid of free cells or a little off it (by a
cupboard, against a wall: its body keeps its centre 0.15 m from the solid, farther than a wall cell reaches), so a few
centimetres off the free floor change nothing unless a wall stands between it and the goal.

The row stores the wall cells that count (``FIELDS``): every such cell of the grid in the box round the zone and r and a
cell, run-length coded row after row (``encode``): exact, compact and read without the grid. A line from a place within
r of the zone to the zone's nearest point lies within r of the zone, so the box holds every cell the rule can meet.

What it decides (``mapnav_eval.score.episode``): the arrival, that is success, the false arrival and SPL, at the
headline zone. The distance the record reports (``d_footprint_m``) and the measures built on distances (the middle
and outer zones, the oracle autostop, the ladder's zone entries) stay distances; ``outcome.goal_side`` says on which
side the robot stood ("own", or "far": a wall between it and the goal; null beyond the headline radius). A row
without ``goal.walls`` is scored as before."""
import math
from typing import Dict, List, Optional, Sequence

RULE = ("walls 1: within r of the zone, arrived only when the straight line to the zone's nearest point crosses no "
        "wall cell (a 5 cm cell where the stage is solid at 1.2, 1.5 and 1.8 m above the floor), a cell on the free "
        "floor and the goal's own, less than 2 cells (0.1 m) from its pieces, not counted")
OWN_M = 0.1
HEIGHTS_M = (1.2, 1.5, 1.8)
FIELDS = ("rule", "radius_m", "own_m", "grid", "box", "cells", "source_sha256")
SIDES = ("own", "far")
CROSSES = "T********"          # the line's inside meets the walls' inside


def encode(bits: Sequence[Sequence[int]]) -> List[int]:
    """Run-length code of a box of 0/1 cells, row after row: [value, count, value, count, ...]."""
    out: List[int] = []
    for row in bits:
        for c in row:
            c = int(bool(c))
            if out and out[-2] == c:
                out[-1] += 1
            else:
                out += [c, 1]
    return out


def decode(region: dict):
    """The stored box as a (rows x columns) bool array: True a wall cell that counts."""
    import numpy as np
    ni, nj = int(region["box"][2]), int(region["box"][3])
    runs = region["cells"]
    if len(runs) % 2 or any(int(c) not in (0, 1) or int(n) < 1 for c, n in zip(runs[0::2], runs[1::2])):
        raise ValueError("the walls' cells are not runs of 0 and 1")
    flat = np.repeat(np.asarray(runs[0::2], bool), np.asarray(runs[1::2], np.int64))
    if len(flat) != ni * nj:
        raise ValueError(f"the walls' cells code {len(flat)} cells, not their box's {ni * nj}")
    return flat.reshape(nj, ni)


def squares(cells, x0: float, y0: float, cell: float, i0: int = 0, j0: int = 0):
    """The union of the True cells' squares of a box whose first cell is (i0, j0) on the grid (x0, y0, cell): each
    row's runs one rectangle, then their union (one geometry, prepared; empty when no cell)."""
    import numpy as np
    import shapely
    boxes = []
    for j in range(cells.shape[0]):
        row = np.concatenate([[False], cells[j], [False]]).astype(np.int8)
        starts, ends = np.nonzero(np.diff(row) == 1)[0], np.nonzero(np.diff(row) == -1)[0]
        for a, b in zip(starts.tolist(), ends.tolist()):
            boxes.append(shapely.box(x0 + (i0 + a) * cell, y0 + (j0 + j) * cell,
                                     x0 + (i0 + b) * cell, y0 + (j0 + j + 1) * cell))
    geom = shapely.union_all(boxes) if boxes else shapely.Polygon()
    shapely.prepare(geom)
    return geom


class Walls:
    """A row's stored walls (``goal.walls``), decoded once: the ``side`` of a place."""

    def __init__(self, region: dict):
        missing = [k for k in FIELDS if k not in region]
        if missing:
            raise ValueError(f"the walls lack {missing}")
        self.region = region
        self.cells = decode(region)
        g = region["grid"]
        self.x0, self.y0, self.cell = float(g["x0"]), float(g["y0"]), float(g["cell_m"])
        self.i0, self.j0 = int(region["box"][0]), int(region["box"][1])
        self.radius = float(region["radius_m"])
        self.geom = squares(self.cells, self.x0, self.y0, self.cell, self.i0, self.j0)

    def crossed(self, lines):
        """Per line (shapely, an array or one) whether it crosses a wall (module text)."""
        import shapely
        if self.geom.is_empty:
            import numpy as np
            return np.zeros(len(lines), bool) if hasattr(lines, "__len__") else False
        return shapely.relate_pattern(lines, self.geom, CROSSES)

    def side(self, x: float, y: float, zone) -> Optional[str]:
        """"own" or "far" for a place within the stored radius of ``zone`` (the union of the goal's zones, as the
        scorer measures ``d_footprint_m``), None beyond it: "far" when the line from it to the zone's nearest point
        crosses a wall."""
        return {0: None, 1: "own", 2: "far"}[int(self.sides([x], [y], zone)[0])]

    def sides(self, xs, ys, zone):
        """``side`` of many places at once: an int8 array, 0 beyond the radius, 1 own, 2 far."""
        import numpy as np
        import shapely
        pts = shapely.points(np.asarray(xs, float), np.asarray(ys, float))
        d = shapely.distance(zone, pts)
        out = np.zeros(len(pts), np.int8)
        near = np.nonzero(d <= self.radius)[0]
        out[near] = 1
        k = near[d[near] > 0]
        if len(k):
            far = np.asarray(self.crossed(shapely.shortest_line(pts[k], zone)), bool)
            out[k[far]] = 2
        return out

    def counts(self) -> Dict[str, int]:
        return {"wall": int(self.cells.sum()), "cells": int(self.cells.size)}


def read(goal: Optional[dict]) -> Optional[Walls]:
    """The goal's stored walls, None when it has none (a row scored as before)."""
    region = (goal or {}).get("walls")
    return Walls(region) if region else None


def arrived(d_footprint_m: Optional[float], headline_m: float, side: Optional[str]) -> bool:
    """THE arrival test at the headline zone: within its radius of the goal and no wall between."""
    return d_footprint_m is not None and d_footprint_m <= headline_m and side != "far"


def headline_side(walls: Optional[Walls], xy, zone) -> Optional[str]:
    """The record's ``goal_side`` of an end ``xy`` (None without walls or beyond the stored radius)."""
    if walls is None or xy is None or zone is None:
        return None
    x, y = float(xy[0]), float(xy[1])
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    return walls.side(x, y, zone)
