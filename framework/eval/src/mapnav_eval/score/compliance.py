"""Compliance with the pedestrian rule, and the ground-truth raster frame. EVALUATION SIDE ONLY.

Owner decision Q3: roads may be crossed only at marked crossings, but the robot is not blocked. Two columns of the
episode record measure it on the TRUE path, over the classes raster of the area's GT directory (``gt_raster``: the
frame + 20 m band raster ``band_20m/walkable_classes_band20.png`` when present, with its own grid from
``band_20m_classes.json``, else ``walkable_classes.png``; area C's ``data/truth/area_C/gt_graph`` holds both, on the
same grid and class codes, the band's origin 20 m out; a MapLadder area's the band raster alone, its comparison raster,
``comparison_raster``):

- ``carriageway_off_crossing_m``: metres on class 4 (carriageway outside marked crossings: roads, road lines, rail
  tracks, parking bays; marked-crossing corridors are class 3 and do not count), the path sampled every 0.1 m (segment
  midpoints, the robot as its base point, rescue jumps skipped);
- ``unmarked_crossings``: separate entries onto class 4: runs of samples on it, runs closer than 0.5 m merged, runs
  shorter than 0.25 m ignored.
The LEGAL walkable area is classes 1-3 (``LEGAL_CLASSES``): any start sampling must use 1-3, never ">= 1".
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

COMPLIANCE_STEP_M = 0.1
COMPLIANCE_MERGE_GAP_M = 0.5
COMPLIANCE_MIN_RUN_M = 0.25
CARRIAGEWAY_CLASS = 4
LEGAL_CLASSES = (1, 2, 3)


def _read_json(p) -> dict:
    return json.loads(Path(p).read_text(encoding="utf-8"))


class RasterFrame:
    """Tag-raster pixel <-> CARLA <-> Isaac world (the parts of the ground-truth graph builder's frame used here).

    Continuous pixel coords (u, v): u = column + 0.5 at a pixel centre, v = row + 0.5.
    CARLA: x = x0 + u * mpp, y = y0 + v * mpp. Isaac: p = M p_carla + t, z = the nearest tile's z_ref.
    """

    def __init__(self, meta: dict, frame: dict, shape: Tuple[int, int]):
        self.x0 = float(meta["x0"])
        self.y0 = float(meta["y0"])
        self.mpp = float(meta["metres_per_pixel"])
        self.shape = tuple(shape)
        self.M = np.asarray(frame["M"], float)
        self.t = np.asarray(frame["t"], float)
        tiles = meta.get("tiles") or []
        self._tile_xy = np.array([[t_["cx"], t_["cy"]] for t_ in tiles], float) if tiles else None
        self._tile_z = np.array([t_["z_ref"] for t_ in tiles], float) if tiles else None
        self.Minv = np.linalg.inv(self.M)

    def _z(self, xy_carla: np.ndarray) -> np.ndarray:
        if self._tile_xy is None:
            return np.zeros(len(xy_carla))
        d = ((xy_carla[:, None, :] - self._tile_xy[None]) ** 2).sum(-1)
        return self._tile_z[np.argmin(d, 1)]

    def px_to_carla(self, uv) -> np.ndarray:
        uv = np.asarray(uv, float).reshape(-1, 2)
        return np.stack([self.x0 + uv[:, 0] * self.mpp, self.y0 + uv[:, 1] * self.mpp], 1)

    def carla_to_px(self, xy) -> np.ndarray:
        xy = np.asarray(xy, float).reshape(-1, 2)
        return np.stack([(xy[:, 0] - self.x0) / self.mpp, (xy[:, 1] - self.y0) / self.mpp], 1)

    def carla_to_world(self, xy, z=None) -> np.ndarray:
        xy = np.asarray(xy, float).reshape(-1, 2)
        zz = self._z(xy) if z is None else np.broadcast_to(np.asarray(z, float), (len(xy),))
        p = np.column_stack([xy, zz]) @ self.M.T + self.t
        return p[:, :2]

    def world_to_carla(self, xy_w) -> np.ndarray:
        xy_w = np.asarray(xy_w, float).reshape(-1, 2)
        guess = np.column_stack([xy_w[:, 0], -xy_w[:, 1]])     # diag(1, -1, 1) first guess, then refinement
        for _ in range(2):
            z = self._z(guess)
            pw = np.column_stack([xy_w, (np.column_stack([guess, z]) @ self.M.T + self.t)[:, 2]])
            pc = (pw - self.t) @ self.Minv.T
            guess = pc[:, :2]
        return guess

    def px_to_world(self, uv) -> np.ndarray:
        return self.carla_to_world(self.px_to_carla(uv))

    def world_to_px(self, xy_w) -> np.ndarray:
        return self.carla_to_px(self.world_to_carla(xy_w))

    def world_to_rc(self, xy_w) -> np.ndarray:
        uv = self.world_to_px(xy_w)
        return np.column_stack([uv[:, 1] - 0.5, uv[:, 0] - 0.5])


def band_raster_path(gt_dir) -> Optional[Path]:
    """The frame + 20 m band raster (owner decision 2026-10-14), when the GT directory has it."""
    p = Path(gt_dir) / "band_20m" / "walkable_classes_band20.png"
    return p if p.exists() and (p.parent / "band_20m_classes.json").exists() else None


PIXELS_HEADER = "mapnav-raster-pixels/1"


def pixels_sha256(raster) -> str:
    """A class raster's identity, which the scorer config pins (``band_raster_sha256``): the sha256 of
    ``"mapnav-raster-pixels/1 <height> <width>\\n"`` followed by its 8-bit pixels row by row. ``raster`` is the array
    or a PNG's path; a PNG's own bytes depend on the zlib that wrote it, its pixels do not."""
    from PIL import Image
    arr = raster if isinstance(raster, np.ndarray) else np.array(Image.open(raster))
    if arr.ndim != 2 or arr.dtype != np.uint8:
        raise ValueError(f"a class raster is 2-D 8-bit, not {arr.shape} {arr.dtype}")
    h = hashlib.sha256(f"{PIXELS_HEADER} {arr.shape[0]} {arr.shape[1]}\n".encode())
    h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


def has_gt_raster(gt_dir) -> bool:
    """Whether a GT directory has its frame's classes raster, which the spawn's legal-ground mask reads:
    ``walkable_classes.png`` and its frame (the ``raster`` section of ``gt_graph.json``). A MapLadder area's GT
    directory holds its graph and, once made, its comparison raster (``band_20m/``, D8) but no such frame raster, so
    its spawn uses no mask."""
    p = Path(gt_dir)
    return ((p / "walkable_classes.png").exists() and (p / "gt_graph.json").exists()
            and "raster" in _read_json(p / "gt_graph.json"))


def gt_raster(gt_dir, *, band: bool = True):
    """(classes raster, its ``RasterFrame``) of a GT directory: with ``band`` the frame + 20 m band raster when present
    (the compliance columns then cover the frame and the band), in its own grid and transform
    (``band_20m_classes.json``; area C's are its ``gt_graph.json`` raster's, which also gives the ground's tiles), else
    ``walkable_classes.png`` (the frame only)."""
    from PIL import Image
    g = Path(gt_dir) / "gt_graph.json"
    rd = (_read_json(g).get("raster") or {}) if g.exists() else {}
    path = band_raster_path(gt_dir) if band else None
    if path is not None:
        grid = _read_json(path.parent / "band_20m_classes.json")["grid"]
        cls = np.array(Image.open(path))
        meta = {"x0": float(grid["x0"]), "y0": float(grid["y0"]), "metres_per_pixel": float(grid["metres_per_pixel"]),
                "tiles": rd.get("tiles") or []}
        return cls, RasterFrame(meta, grid["carla_to_isaac"], cls.shape)
    if not rd:
        raise FileNotFoundError(f"{gt_dir} has no classes raster: neither the band raster (band_20m/) nor "
                                "walkable_classes.png with gt_graph.json's raster")
    cls = np.array(Image.open(Path(gt_dir) / "walkable_classes.png"))
    meta = {"x0": float(rd["x0"]), "y0": float(rd["y0"]), "metres_per_pixel": float(rd["metres_per_pixel"]),
            "tiles": rd.get("tiles") or []}
    return cls, RasterFrame(meta, rd["carla_to_isaac"], cls.shape)


def carriageway_compliance(traj: Optional[np.ndarray], rescue, gt_dir: Optional[Path],
                           step_m: float = COMPLIANCE_STEP_M, merge_gap_m: float = COMPLIANCE_MERGE_GAP_M,
                           min_run_m: float = COMPLIANCE_MIN_RUN_M):
    """(metres on carriageway outside marked crossings, number of separate entries) or (None, None): None without a
    trajectory or a classes raster (the band raster, or the frame's ``walkable_classes.png``)."""
    if traj is None or len(traj) < 1 or gt_dir is None or not (band_raster_path(gt_dir) or has_gt_raster(gt_dir)):
        return None, None
    cls, fr = gt_raster(gt_dir)
    if not (cls == CARRIAGEWAY_CLASS).any():
        return None, None  # an older raster without the carriageway class
    seg = np.linalg.norm(np.diff(traj[:, 1:3], axis=0), axis=1)
    jump = rescue[1:] | ((np.diff(traj[:, 0]) == 0) & (seg > 0.5))
    mids, lens, sep = [], [], []
    for i in range(len(traj) - 1):
        if jump[i] or seg[i] <= 0:
            if jump[i] and lens:
                sep[-1] = True
            continue
        n = max(1, int(math.ceil(seg[i] / step_m)))
        a, b = traj[i, 1:3], traj[i + 1, 1:3]
        f = (np.arange(n) + 0.5) / n
        mids.append(a + np.outer(f, b - a))
        lens.extend([seg[i] / n] * n)
        sep.extend([False] * n)
    if not lens:
        rc = fr.world_to_rc(traj[:1, 1:3])
        lens_a, mids_a, sep_a = np.zeros(1), traj[:1, 1:3], np.array([False])
    else:
        mids_a, lens_a, sep_a = np.vstack(mids), np.asarray(lens), np.asarray(sep)
        rc = fr.world_to_rc(mids_a)
    r = np.round(rc[:, 0]).astype(int)
    c = np.round(rc[:, 1]).astype(int)
    inside = (r >= 0) & (r < cls.shape[0]) & (c >= 0) & (c < cls.shape[1])
    on = np.zeros(len(r), bool)
    on[inside] = cls[r[inside], c[inside]] == CARRIAGEWAY_CLASS
    metres = float(lens_a[on].sum())
    runs, cur, gap = [], None, 0.0
    for k in range(len(on)):
        if on[k]:
            if cur is not None and gap < merge_gap_m:
                cur += lens_a[k]
            else:
                if cur is not None:
                    runs.append(cur)
                cur = lens_a[k]
            gap = 0.0
        else:
            gap += lens_a[k]
        if sep_a[k]:  # a rescue jump ends any run
            if cur is not None:
                runs.append(cur)
            cur, gap = None, 0.0
    if cur is not None:
        runs.append(cur)
    return round(metres, 2), int(sum(1 for x in runs if x >= min_run_m))
