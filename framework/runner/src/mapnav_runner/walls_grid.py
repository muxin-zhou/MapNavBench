"""An indoor area's wall grid (the walls rule, clean round W2; the rule and how a row's walls are read:
``mapnav_eval.score.walls``): the cells of its free floor's 5 cm grid where its Isaac stage is solid at 1.2, 1.5 and
1.8 m above its floor and that are not free floor themselves (a thing hanging over the floor the robot drives on is no
wall), kept as a pinned truth file and used by the draw:

    truth/walls/walls.json     the record (``SCHEMA``): its rule, grid, heights, the array's sha256, its source
    truth/walls/walls.npy      uint8 (rows y, columns x): 1 a wall cell that counts

The manifest's ``walls`` pins the record (file, sha256, bytes, rule), as ``free_floor`` pins the floor; an area that
pins it is drawn by the walls rule (``areas.area_data``: ``AreaData.walls``). The grid is made in the simulator by the
coordinator's ``walls_isaac.py`` (a cell is solid at a height when a sphere of its half diagonal at its centre, that
height above the floor, touches a collider of the stage the runs use); ``install`` keeps its walls off the free floor.

What the draw makes of it (any free floor on the grid: an area's or a closure world's, ``WallGrid.from_npz``):
``WallGrid.region`` (the wall cells near a goal that count, less the goal's own, the row's ``goal.walls``) and
``wall_between`` (rule 6: a wall on the straight line from a goal's walkway end to its pieces' nearest point; the zone
rule then keeps the pieces alone, ``episode_draw.zone_shape``)."""
from __future__ import annotations

import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
from typing import List, Optional, Sequence, Tuple

SCHEMA = "mapnav.walls/1"
FOLDER = "truth/walls"
RECORD = "walls.json"
ARRAY = "walls.npy"
HEIGHTS_M = (1.2, 1.5, 1.8)
SOURCE_RULE = ("clean round W2, the coordinator's walls_isaac.py: a 5 cm cell of the free floor's grid is solid at a "
               "height when a sphere of the cell's half diagonal at its centre, that height above the floor, touches a "
               "collider of the area's Isaac stage; a wall: solid at 1.2, 1.5 and 1.8 m and not on the free floor")


class WallsRefused(ValueError):
    """A wall grid that is not the pinned one, or not on its free floor's grid."""


class WallGrid:
    """An area's walls that count, ``wall`` (bool, rows y, columns x) on the grid (x0, y0, cell_m), and its record's
    sha256 (a made-up grid: any bool array)."""

    def __init__(self, wall, x0: float, y0: float, cell_m: float, sha256: str = ""):
        import numpy as np
        self.wall = np.asarray(wall, bool)
        self.x0, self.y0, self.cell = float(x0), float(y0), float(cell_m)
        self.sha256 = sha256

    @classmethod
    def from_npz(cls, npz: Path) -> "WallGrid":
        """The coordinator's grid (walls_isaac.py's npz) as it counts: its ``wall`` cells off its ``free`` floor (a
        closure world's floor on the same grid: W9's N02)."""
        import numpy as np
        raw = Path(npz).read_bytes()
        z = np.load(io.BytesIO(raw), allow_pickle=False)
        return cls(np.asarray(z["wall"], bool) & ~np.asarray(z["free"], bool), float(z["x0"]), float(z["y0"]),
                   float(z["cell"]), sha256=_sha(raw))

    def _box(self, geom, pad: float):
        """(i0, j0, i1, j1): the grid's cells whose squares meet ``geom``'s bounds grown by ``pad``, clipped."""
        ny, nx = self.wall.shape
        x0, y0, x1, y1 = geom.bounds
        i0 = max(0, int(math.floor((x0 - pad - self.x0) / self.cell)))
        j0 = max(0, int(math.floor((y0 - pad - self.y0) / self.cell)))
        i1 = min(nx, int(math.floor((x1 + pad - self.x0) / self.cell)) + 1)
        j1 = min(ny, int(math.floor((y1 + pad - self.y0) / self.cell)) + 1)
        return i0, j0, max(i0, i1), max(j0, j1)

    def counted(self, i0: int, j0: int, i1: int, j1: int, pieces):
        """The wall cells of the box [i0, i1) x [j0, j1) that count for a goal of footprints ``pieces``: the grid's,
        less the goal's own (a cell whose square lies less than ``OWN_M`` from the pieces: the cells they meet, grown
        by 2 cells)."""
        import numpy as np
        import shapely
        from mapnav_eval.score import walls as score_walls
        cells = self.wall[j0:j1, i0:i1].copy()
        if pieces is None or pieces.is_empty or not cells.any():
            return cells
        jj, ii = np.nonzero(cells)
        sq = shapely.box(self.x0 + (ii + i0) * self.cell, self.y0 + (jj + j0) * self.cell,
                         self.x0 + (ii + i0 + 1) * self.cell, self.y0 + (jj + j0 + 1) * self.cell)
        own = shapely.distance(sq, pieces) < score_walls.OWN_M - 1e-9
        cells[jj[own], ii[own]] = False
        return cells

    def region(self, zone, pieces, radius: float) -> dict:
        """A goal's walls for its row (``goal.walls``): the wall cells that count (``counted``) in the box round
        ``zone`` (the union of its zones) and ``radius`` and a cell, run-length coded (``mapnav_eval.score.walls``)."""
        from mapnav_eval.score import walls as W
        i0, j0, i1, j1 = self._box(zone, radius + self.cell)
        cells = self.counted(i0, j0, i1, j1, pieces)
        return {"rule": W.RULE, "radius_m": float(radius), "own_m": W.OWN_M,
                "grid": {"x0": self.x0, "y0": self.y0, "cell_m": self.cell},
                "box": [i0, j0, i1 - i0, j1 - j0], "cells": W.encode(cells.tolist()), "source_sha256": self.sha256}

    def crosses(self, a: Tuple[float, float], b: Tuple[float, float], pieces=None) -> bool:
        """Whether the straight line from ``a`` to ``b`` crosses a wall cell that counts for the goal of ``pieces``
        (``mapnav_eval.score.walls``: the line's inside meets the cells' inside)."""
        import shapely
        from mapnav_eval.score import walls as W
        line = shapely.LineString([tuple(a), tuple(b)])
        if line.length == 0:
            return False
        i0, j0, i1, j1 = self._box(line, self.cell)
        walls = W.squares(self.counted(i0, j0, i1, j1, pieces), self.x0, self.y0, self.cell, i0, j0)
        return bool(not walls.is_empty and shapely.relate_pattern(line, walls, W.CROSSES))


# Rule 6, and a trip dropped when it or W2's rules 1 and 3 refuse it: decided by the lead of the repair.
def wall_between(grid: Optional[WallGrid], end: Sequence[float], pieces) -> bool:
    """Rule 6 (clean round W2): whether a wall stands between a goal's walkway end ``end`` and its pieces ``pieces``
    (a shapely geometry, its footprints): the straight line from the end to the pieces' nearest point crosses a wall
    cell that counts (``WallGrid.crosses``). False without a grid. One function for an area's goals and a closure
    world's (W9: ``wall_between(WallGrid.from_npz(npz), end, pieces)``)."""
    import shapely
    from shapely.ops import nearest_points
    if grid is None or pieces is None or pieces.is_empty:
        return False
    p = shapely.Point(float(end[0]), float(end[1]))
    if pieces.distance(p) == 0:
        return False
    q = nearest_points(pieces, p)[0]
    return grid.crosses((p.x, p.y), (q.x, q.y), pieces)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def npy_bytes(array) -> bytes:
    import numpy as np
    buf = io.BytesIO()
    np.save(buf, array, allow_pickle=False)
    return buf.getvalue()


def json_bytes(doc) -> bytes:
    return (json.dumps(doc, indent=1, sort_keys=True) + "\n").encode()


def install(npz: Path, folder: Path, floor_grid: dict, floor_cells) -> dict:
    """The coordinator's grid ``npz`` (walls_isaac.py's) into an area's ``folder``: ``truth/walls/walls.npy`` (its
    ``wall`` cells off the free floor) and the record; refused unless it lies on the free floor's grid ``floor_grid``
    (its record's ``grid``: x0, y0, cell_m), its free cells are the floor's ``floor_cells`` (bool, rows y, columns x)
    and its heights begin 1.2, 1.5, 1.8 m. Returns the manifest's pin."""
    import numpy as np
    raw = Path(npz).read_bytes()
    z = np.load(io.BytesIO(raw), allow_pickle=False)
    heights = [float(h) for h in z["heights"]][:3]
    if heights != list(HEIGHTS_M):
        raise WallsRefused(f"the wall grid's heights {heights} are not {list(HEIGHTS_M)}")
    grid = {"x0": float(z["x0"]), "y0": float(z["y0"]), "cell_m": float(z["cell"])}
    want = {k: float(floor_grid[k]) for k in ("x0", "y0", "cell_m")}
    if grid != want:
        raise WallsRefused(f"the wall grid's grid {grid} is not its free floor's {want}")
    free = np.asarray(floor_cells, bool)
    if not np.array_equal(np.asarray(z["free"], bool), free):
        raise WallsRefused("the wall grid's free cells are not its free floor's")
    solid = np.asarray(z["wall"], bool)
    if not np.array_equal(solid, np.asarray(z["solid_120"], bool) & np.asarray(z["solid_150"], bool)
                          & np.asarray(z["solid_180"], bool)):
        raise WallsRefused("the wall grid's walls are not the cells solid at its three heights")
    wall = solid & ~free
    arr = npy_bytes(wall.astype(np.uint8))
    record = {"schema_version": SCHEMA, "rule": SOURCE_RULE, "heights_m": heights,
              "grid": {**grid, "nx": int(wall.shape[1]), "ny": int(wall.shape[0])},
              "array": {"file": ARRAY, "sha256": _sha(arr), "dtype": "uint8", "shape": list(wall.shape)},
              "source": {"file": Path(npz).name, "sha256": _sha(raw)}, "wall_cells": int(wall.sum()),
              "solid_cells_on_free_floor": int((solid & free).sum())}
    out = Path(folder) / FOLDER
    out.mkdir(parents=True, exist_ok=True)
    (out / ARRAY).write_bytes(arr)
    rec = json_bytes(record)
    (out / RECORD).write_bytes(rec)
    return {"file": f"{FOLDER}/{RECORD}", "sha256": _sha(rec), "bytes": len(rec), "rule": SOURCE_RULE}


def kept(manifest: dict, folder: Path) -> List[str]:
    """The wall grid's files a prepare keeps (``areas.prepare``, as ``area_floor.kept`` keeps the free floor): its
    record and array where the manifest pins the grid (``walls``) and both are the pinned ones; none otherwise (a
    grid made again is installed on purpose)."""
    pin = manifest.get("walls")
    if not pin:
        return []
    try:
        read(folder, pin)
        array = json.loads((Path(folder) / pin["file"]).read_text())["array"]["file"]
    except (WallsRefused, OSError, KeyError, TypeError, ValueError):
        return []
    rec = PurePosixPath(pin["file"])
    return [str(rec), str(rec.parent / array)]


def read(folder: Path, pin: dict) -> WallGrid:
    """An area's wall grid as its manifest pins it (``walls``); refused when a file is not the pinned one."""
    import numpy as np
    folder = Path(folder)
    rec_path = folder / pin["file"]
    raw = rec_path.read_bytes() if rec_path.exists() else b""
    if not raw or _sha(raw) != pin.get("sha256"):
        raise WallsRefused(f"{pin['file']} is {'missing' if not raw else 'not the pinned one'}")
    record = json.loads(raw)
    if record.get("schema_version") != SCHEMA:
        raise WallsRefused(f"{pin['file']} is not a {SCHEMA} record")
    arr = (rec_path.parent / record["array"]["file"]).read_bytes()
    if _sha(arr) != record["array"]["sha256"]:
        raise WallsRefused(f"{record['array']['file']} is not the one its record names")
    wall = np.load(io.BytesIO(arr), allow_pickle=False).astype(bool)
    if list(wall.shape) != list(record["array"]["shape"]):
        raise WallsRefused(f"{record['array']['file']}'s shape is not its record's")
    g = record["grid"]
    return WallGrid(wall, g["x0"], g["y0"], g["cell_m"], sha256=pin["sha256"])
