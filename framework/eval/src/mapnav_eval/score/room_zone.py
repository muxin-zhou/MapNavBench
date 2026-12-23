"""A room goal's success zone by walking distance (owner's ruling fw-27 (4), 2026-11-10; O25 amended for rooms).

A room goal (``is_room_goal``: an episode row's goal whose ``goal_kind`` is a place, ``ROOM_GOAL_KINDS``) is measured
along the walkable floor, not in a straight line: its distance from a position is the shortest walk of the run's body
from there to the room's floor, 0 on it; the headline zone is the room's floor plus 1.0 m walked, the 1.5 m and 2.0 m
columns the same rule. Object and point goals, and every MapLadder area's goals, keep O25's distance from the
footprint (``episode.d_goal``).

- **The room's floor** (``floor_mask``): the standable nodes of the walkable field (``mapnav_eval.stage_truth``) whose
  cell centre lies inside the room's outline and whose resting level lies within the body's step up of the room's own
  floor height (``floor_level_m``, the episodes package's place level), so a split level over or under the room, or the
  next storey, is not its floor.
- **The walk** (``walk_to``): the exact multi-source bucket Dijkstra of the field's own search, run backwards over its
  moves (a move is taken as the body takes it, from a node towards the floor; a step up and a step down may differ), so
  every node's value is the length of the shortest walk from it to any floor node; NaN where no node stands, inf where
  no walk joins it to the floor.
- **Where the robot is** (``RoomZone.distance``): the settled position meets the field at the nearest standable cell
  whose centre lies within the body's radius (``snap_m``) of it; with the position's resting level known (a true
  pose's ``z`` less its ``base_h``: ``resting_level``), only nodes within a step of it count, the nearest in level;
  a cell holding several levels and no level known takes the farthest of them (never scores a robot in by a level it
  may not stand on). No standable cell within the radius: inf, in no zone.
- **Its file** (``save``/``load``): the distances and levels with a document naming every key it depends on (the goal:
  its id, its outline's sha256 and floor height; the body: its name, the carrier it was measured with, the backend names
  it reports; the stage: its identity and its geometry product's content digest; this module's sha256 and the stage
  truth's code sha256), sealed by a content digest checked on load. ``check_run`` refuses a zone of another episode,
  room, stage, geometry product or body than the run's; the code it was measured by is recorded in the scoring
  parameters (``code_identity``), never refused, so a sealed run re-scores from its own zone.

Numpy and shapely on the scorer's side: loading and reading a zone needs no stage, no pxr and no field (the scorer
reads no stage truth).
"""
from __future__ import annotations

import hashlib
import json
import math
import zipfile
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

SCHEMA = "mapnav.room_zone/1"
MEASURE = "walk"                       # the success_zones parameter of a record scored by this rule
FOOTPRINT_MEASURE = "footprint"        # O25's straight line from the goal's footprint (every other goal)
RULE = ("a room goal's distance is the run body's shortest walk on its walkable field to the room's floor (the "
        "standable nodes inside the outline within a step of the room's floor height), 0 on it; a position meets the "
        "field at the nearest standable cell within the body's radius (fw-27 (4))")
ROOM_GOAL_KINDS = ("place",)           # a BIM area's rooms (bim_episodes.goals_of); MapLadder's goals are landmarks/hubs
ZONE_FILE = "room_zone.npz"            # the run's zone in its evaluation folder (score inputs ``room_zone``)


class RoomZoneError(ValueError):
    """A room goal the scorer cannot measure by walking (no zone, a zone of another run, a goal without its floor
    height, a room with no floor): refused, never scored by the straight line."""


def is_room_goal(goal: Optional[dict]) -> bool:
    """A goal measured by walking: its ``goal_kind`` is a place (``ROOM_GOAL_KINDS``)."""
    return isinstance(goal, dict) and goal.get("goal_kind") in ROOM_GOAL_KINDS


def code_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def outline_sha256(rings) -> str:
    """The sha256 of a room's outline rings, rounded to the millimetre."""
    rr = [[[round(float(x), 3), round(float(y), 3)] for x, y in r] for r in rings]
    return hashlib.sha256(json.dumps(rr, separators=(",", ":")).encode()).hexdigest()


def room_of(goal: dict) -> tuple:
    """(destination id, outline rings, floor height) of a room goal's row; RoomZoneError without them."""
    members = goal.get("members") or []
    level = goal.get("floor_level_m")
    if len(members) != 1 or not members[0].get("footprint"):
        raise RoomZoneError(f"room goal {goal.get('destination_id')!r} needs exactly one member with its outline")
    if not isinstance(level, (int, float)) or isinstance(level, bool):
        raise RoomZoneError(f"room goal {goal.get('destination_id')!r} names no floor height (floor_level_m): its "
                            "floor cannot be told from a level over or under it")
    return goal.get("destination_id"), members[0]["footprint"], float(level)


# ----- the floor and the walk --------------------------------------------------------------------------------------
def floor_mask(wf, rings, level_m: float) -> np.ndarray:
    """The room's floor on a walkable field (module docstring): (K, ny, nx) bool."""
    import shapely
    from shapely.geometry import Polygon
    rings = [r for r in rings if len(r) >= 4]
    poly = Polygon(rings[0], rings[1:])
    poly = poly if poly.is_valid else poly.buffer(0)
    g = wf.grid
    ii, jj = np.meshgrid(np.arange(g.nx), np.arange(g.ny))
    cx, cy = g.centre(ii, jj)
    inside = shapely.contains_xy(poly, cx, cy)
    with np.errstate(invalid="ignore"):
        on = np.abs(wf.level - float(level_m)) <= float(wf.body.max_step_up_m) + 1e-9
    return wf.standable & inside[None] & on


def walk_to(wf, targets: np.ndarray) -> np.ndarray:
    """The shortest walk (m) from every node to any node of ``targets`` (K, ny, nx), over the field's moves taken
    forwards (module docstring): exact bucket Dijkstra, one cell wide, as ``WalkableField.distances`` searches."""
    K, ny, nx = wf.shape
    plane = ny * nx
    dist = np.full(K * plane, np.inf)
    seeds = np.flatnonzero(targets.reshape(-1))
    dist[seeds] = 0.0
    width = wf.grid.cell_m * (1 - 1e-9)
    buckets = {0: [seeds]} if len(seeds) else {}
    settled = np.zeros(K * plane, bool)
    steps = [((di, dj), w, wf.moves[(di, dj)].reshape(K, -1)) for (di, dj), w in wf._steps()]
    k = 0
    while buckets:
        if k not in buckets:
            k = min(buckets)
        nodes = np.unique(np.concatenate(buckets.pop(k)))
        nodes = nodes[~settled[nodes] & (dist[nodes] < (k + 1) * width)]
        settled[nodes] = True
        if len(nodes):
            lay, rem = np.divmod(nodes, plane)
            j, i = np.divmod(rem, nx)
            for (di, dj), w, mv in steps:
                ja, ia = j - dj, i - di                 # the cell a move by (di, dj) into this node starts from
                ok = (ja >= 0) & (ja < ny) & (ia >= 0) & (ia < nx)
                if not ok.any():
                    continue
                src_cell = ja[ok] * nx + ia[ok]
                to_lay, base = lay[ok], dist[nodes[ok]] + w
                for ka in range(K):
                    hit = mv[ka, src_cell] == to_lay
                    if not hit.any():
                        continue
                    src = ka * plane + src_cell[hit]
                    cand = base[hit]
                    better = cand < dist[src]
                    if not better.any():
                        continue
                    src, cand = src[better], cand[better]
                    np.minimum.at(dist, src, cand)
                    bk = np.floor(cand / width).astype(np.int64)
                    for b in np.unique(bk):
                        buckets.setdefault(int(b), []).append(src[bk == b])
        k += 1
    out = dist.reshape(K, ny, nx)
    out[~wf.standable] = np.nan
    return out


# ----- the zone ----------------------------------------------------------------------------------------------------
def _digest(dist: np.ndarray, level: np.ndarray, doc: dict) -> str:
    h = hashlib.sha256()
    for a in (dist, level):
        a = np.ascontiguousarray(a, dtype=np.float32)
        h.update(str(a.shape).encode() + a.tobytes())
    h.update(json.dumps({k: v for k, v in doc.items() if k != "content_sha256"}, sort_keys=True).encode())
    return h.hexdigest()


class RoomZone:
    """A room goal's walking distances over one body's field on one stage (module docstring)."""

    def __init__(self, dist: np.ndarray, level: np.ndarray, doc: dict):
        self.dist = np.asarray(dist, np.float32)
        self.level = np.asarray(level, np.float32)
        self.doc = dict(doc)
        g = self.doc["grid"]
        self.x0, self.y0, self.cell = float(g["x0"]), float(g["y0"]), float(g["cell_m"])
        self.nx, self.ny = int(g["nx"]), int(g["ny"])
        if self.dist.shape[1:] != (self.ny, self.nx) or self.level.shape != self.dist.shape:
            raise RoomZoneError("a room zone whose arrays are not its grid's")

    # -- making
    @classmethod
    def build(cls, wf, rings, level_m: float, *, goal_id, body: dict, stage: dict) -> "RoomZone":
        """The zone of a room (its outline ``rings`` and floor height ``level_m``) on a field: ``body`` {name,
        measured_as, why, backends}, ``stage`` {stage_sha256, geometry_sha256}. A room with no floor on the field is
        refused."""
        floor = floor_mask(wf, rings, level_m)
        if not floor.any():
            raise RoomZoneError(f"room {goal_id!r} has no floor on the field of {body.get('measured_as')!r}: no "
                                f"standable node inside its outline within a step of {level_m} m")
        dist = walk_to(wf, floor)
        cell = float(wf.grid.cell_m)
        doc = {"schema": SCHEMA, "rule": RULE, "code_sha256": code_sha256(),
               "truth_code_sha256": wf.provenance.get("truth_code_sha256") or truth_code_sha256(),
               "goal": {"id": goal_id, "outline_sha256": outline_sha256(rings), "floor_level_m": float(level_m)},
               "body": {**body, "body_sha256": wf.provenance.get("body_sha256") or wf.body.sha256()},
               "stage": dict(stage), "grid": wf.grid.as_dict(),
               "step_m": float(wf.body.max_step_up_m), "snap_m": float(wf.body.radius_m),
               "floor_m2": round(float(floor.any(axis=0).sum()) * cell * cell, 4), "episode_id": None}
        return cls(dist, wf.level, doc)

    def bound(self, episode_id: str, backend: Optional[str] = None) -> "RoomZone":
        """A copy naming the run's episode (and the backend name the run reported), as a run's evaluation folder
        holds it."""
        doc = dict(self.doc, episode_id=episode_id)
        if backend is not None:
            doc["body"] = dict(doc["body"], backend=backend)
        return RoomZone(self.dist, self.level, doc)

    # -- reading
    def _cells_near(self, x: float, y: float):
        r = float(self.doc["snap_m"])
        i0, i1 = int(math.floor((x - r - self.x0) / self.cell)), int(math.floor((x + r - self.x0) / self.cell))
        j0, j1 = int(math.floor((y - r - self.y0) / self.cell)), int(math.floor((y + r - self.y0) / self.cell))
        i0, j0, i1, j1 = max(i0, 0), max(j0, 0), min(i1, self.nx - 1), min(j1, self.ny - 1)
        if i1 < i0 or j1 < j0:
            return []
        ii, jj = np.meshgrid(np.arange(i0, i1 + 1), np.arange(j0, j1 + 1))
        d = np.hypot(self.x0 + (ii + 0.5) * self.cell - x, self.y0 + (jj + 0.5) * self.cell - y)
        keep = d <= r + 1e-9
        order = np.lexsort((ii[keep], jj[keep], d[keep]))
        return list(zip(d[keep][order], jj[keep][order], ii[keep][order]))

    def distance(self, x: float, y: float, z: Optional[float] = None) -> float:
        """The walk (m) from a settled position to the room's floor (module docstring); inf in no zone."""
        tol = float(self.doc["step_m"])
        for _, j, i in self._cells_near(float(x), float(y)):
            lv = self.level[:, j, i]
            ks = np.flatnonzero(np.isfinite(lv))
            if z is not None:
                ks = ks[np.abs(lv[ks] - float(z)) <= tol + 1e-9]
            if not len(ks):
                continue
            if z is not None:
                k = ks[int(np.argmin(np.abs(lv[ks] - float(z))))]
                return float(self.dist[k, j, i])
            return float(np.max(self.dist[ks, j, i]))
        return math.inf

    def distances(self, xy, z: Optional[Sequence[Optional[float]]] = None) -> np.ndarray:
        """``distance`` of every point of ``xy`` (N x 2)."""
        pts = np.asarray(xy, float).reshape(-1, 2)
        zs = [None] * len(pts) if z is None else list(z)
        return np.array([self.distance(p[0], p[1], q) for p, q in zip(pts, zs)], float)

    def area_m2(self, radius: float) -> float:
        """The floor area (m2, columns with a node) within ``radius`` walked of the room's floor."""
        with np.errstate(invalid="ignore"):
            cols = (self.dist <= radius + 1e-9).any(axis=0)
        return round(float(cols.sum()) * self.cell * self.cell, 4)

    def code_identity(self) -> dict:
        """The code the zone was measured by: this module's sha256 and the stage truth's (field, raster, geometry)."""
        return {"code_sha256": self.doc.get("code_sha256"), "truth_code_sha256": self.doc.get("truth_code_sha256")}

    def identity(self) -> dict:
        """What a record's scoring parameters keep of the zone: its keys and its content digest."""
        return {"content_sha256": self.doc.get("content_sha256") or _digest(self.dist, self.level, self.doc),
                "goal": self.doc["goal"], "body": self.doc["body"], "stage": self.doc["stage"],
                "code_sha256": self.doc["code_sha256"], "episode_id": self.doc.get("episode_id")}

    # -- checks
    def check_run(self, doc: dict, geometry_sha256: Optional[str] = None) -> None:
        """RoomZoneError unless this zone is the run's: its episode, its goal (outline and floor height), the stage
        it loaded (``loaded_identity.stage_sha256``), a backend name of the zone's body (``world.backend``), the
        geometry product the runner planned the run on (``geometry_sha256``, its score inputs' ``room_zone_geometry``;
        required). The code it was measured by (this module's and the stage truth's) is no refusal: a sealed run is
        re-scored from its own zone (MAINTAINING 7.3), and the codes go into the record's parameters
        (``code_identity``), so runs measured by other code never pool or pair."""
        row = doc.get("episode") if isinstance(doc.get("episode"), dict) else {}
        problems = []
        if geometry_sha256 is None or self.doc["stage"].get("geometry_sha256") != geometry_sha256:
            problems.append(f"it is of geometry product {str(self.doc['stage'].get('geometry_sha256'))[:12]}, the run "
                            f"was planned on {str(geometry_sha256)[:12]}")
        eid = row.get("episode_id")
        if self.doc.get("episode_id") != eid:
            problems.append(f"it is episode {self.doc.get('episode_id')!r}'s, the run's is {eid!r}")
        goal = row.get("goal") or doc.get("goal") or {}
        try:
            gid, rings, level = room_of(goal)
            if (self.doc["goal"]["id"], self.doc["goal"]["outline_sha256"], self.doc["goal"]["floor_level_m"]) != \
                    (gid, outline_sha256(rings), level):
                problems.append("it is another room's (its id, outline or floor height)")
        except RoomZoneError as exc:
            problems.append(str(exc))
        stage = ((doc.get("loaded_identity") or {}).get("stage_sha256"))
        if self.doc["stage"].get("stage_sha256") != stage:
            problems.append(f"it is of stage {str(self.doc['stage'].get('stage_sha256'))[:12]}, the run loaded "
                            f"{str(stage)[:12]}")
        backend = (doc.get("world") or {}).get("backend")
        if backend not in (self.doc["body"].get("backends") or []):
            problems.append(f"it is body {self.doc['body'].get('name')!r}'s (backends "
                            f"{self.doc['body'].get('backends')}), the run ran on {backend!r}")
        if problems:
            raise RoomZoneError("the room zone is not this run's: " + "; ".join(problems))

    # -- files
    def save(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        doc = dict(self.doc)
        doc["content_sha256"] = _digest(self.dist, self.level, doc)
        tmp = path.with_name(path.name + ".part")
        with open(tmp, "wb") as f:
            np.savez_compressed(f, dist=self.dist, level=self.level,
                                doc=np.frombuffer(json.dumps(doc, sort_keys=True).encode(), np.uint8))
        tmp.replace(path)
        self.doc = doc
        return path

    @classmethod
    def load(cls, path) -> "RoomZone":
        """The zone in a file, its content digest checked; RoomZoneError otherwise."""
        try:
            with np.load(Path(path), allow_pickle=False) as z:
                dist, level = z["dist"], z["level"]
                doc = json.loads(bytes(z["doc"]).decode())
        except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as exc:
            raise RoomZoneError(f"the room zone {path} cannot be read: {exc}") from None
        if doc.get("schema") != SCHEMA:
            raise RoomZoneError(f"{path} is not a {SCHEMA} file")
        if doc.get("content_sha256") != _digest(dist, level, doc):
            raise RoomZoneError(f"the room zone {path} was changed after it was made (its content digest)")
        return cls(dist, level, doc)


def read_for_run(doc: dict, path, geometry_sha256: Optional[str] = None) -> Optional[RoomZone]:
    """The run's room zone for the scorer: None when the run's goal is not a room goal; else the zone at ``path``,
    checked against the truth dump and the run's geometry product (``check_run``), or RoomZoneError (no file,
    another run's)."""
    row = doc.get("episode") if isinstance(doc.get("episode"), dict) else {}
    if not is_room_goal(row.get("goal")):
        return None
    if path is None or not Path(path).is_file():
        raise RoomZoneError(f"episode {row.get('episode_id')!r} has a room goal, measured by walking (fw-27 (4)), "
                            "and its score inputs name no room zone file: refusing to score it by the straight line")
    zone = RoomZone.load(path)
    zone.check_run(doc, geometry_sha256)
    return zone


def resting_level(pose: Optional[dict]) -> Optional[float]:
    """The level a body rests at, as the walkable field stores it, from a true pose or a trajectory row: its ``z`` (the
    body's base) less its ``base_h`` (the base's height over the surface it stands on); None when either is missing
    (the level is then unknown, ``RoomZone.distance``'s farthest-level rule)."""
    if not isinstance(pose, dict):
        return None
    z, b = pose.get("z"), pose.get("base_h")
    if isinstance(z, bool) or isinstance(b, bool) or not isinstance(z, (int, float)) or not isinstance(b, (int, float)):
        return None
    return float(z) - float(b)


def trajectory_levels(truth_dir, doc: dict) -> Optional[list]:
    """The resting level of every row of a truth dump's trajectory (``resting_level``; None where a row lacks one), in
    ``episode.load_trajectory``'s order; None without a trajectory file."""
    p = Path(truth_dir) / (doc.get("trajectory_file") or "trajectory.jsonl")
    if not p.exists():
        return None
    rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [resting_level(r) for r in rows] or None


def truth_code_sha256() -> str:
    from ..stage_truth.query import truth_code_sha256 as code
    return code()


__all__ = ["FOOTPRINT_MEASURE", "MEASURE", "ROOM_GOAL_KINDS", "RULE", "RoomZone", "RoomZoneError", "SCHEMA",
           "ZONE_FILE", "code_sha256", "floor_mask", "is_room_goal", "outline_sha256", "read_for_run", "resting_level", "trajectory_levels",
           "room_of", "truth_code_sha256", "walk_to"]
