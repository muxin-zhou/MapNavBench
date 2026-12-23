"""Room zones on the runner's side (the owner's ruling fw-27 (4)): a room goal's zone by walking, made for the episode
draw and for each run, cached in the area's store. Evaluation side only; nothing here reaches a method.

- **Whose walk** (``zone_body``): the run's own body when the stage truth can place it (a carrier body: capsule and the
  shaped capsules); a body it cannot place (point, which ignores geometry; go2 and isolation_point, which have no
  carrier configuration the truth reads) is measured with the reference body ``capsule`` (``bim_episodes.REFERENCE_BODY``),
  and the zone says so (``body.measured_as``, ``body.why``). The draw measures with the reference body on W0, as it
  measures L*.
- **Over which stage**: the run's own (its stage rung's geometry product, ``bim_rungs.truth_inputs``; W0's product,
  ``bim_rungs.w0_product``, for a run on W0).
- **The cache** (``for_run``): one file per room, body and stage under the area's store (``CACHE``), named by the
  sha256 of every key the zone depends on (this rule's code, the stage's geometry digest, the body's carrier numbers,
  the room's id, outline and floor height); a file is used again only when its own document names exactly those keys
  (``cached``), else it is measured again and replaced: recomputed on demand, never pinned (no BIM episode is pinned
  yet). The run's copy, naming its episode and backend, goes to its evaluation folder (``room_zone.ZONE_FILE``), where
  the scorer reads it and refuses one of another episode, stage or body.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Dict, Optional, Tuple

CACHE = "truth/room_zones"


def zone_body(body: str) -> Tuple[dict, dict]:
    """(carrier config, body record {name, measured_as, why, backends}) the room zones of a run of ``body`` are
    measured with (module docstring)."""
    from mapnav_eval.sim import bodies
    from . import bim_episodes, bim_rungs
    try:
        carrier, measured_as, why = bim_rungs.carrier_config(body), body, None
    except bim_rungs.RungsRefused as exc:
        carrier, measured_as = bim_episodes.reference_carrier(), bim_episodes.REFERENCE_BODY
        why = f"{exc}; its room zones are the reference body's ({measured_as})"
    try:
        backends = sorted(bodies.get(body).backend_names.values())
    except KeyError:
        backends = []
    return carrier, {"name": body, "measured_as": measured_as, "why": why, "backends": backends}


def stage_of(wf) -> dict:
    """The stage keys of a field: its product's stage identity and content digest."""
    g = wf.provenance.get("geometry") or {}
    return {"stage_sha256": g.get("stage_sha256"), "geometry_sha256": g.get("content_sha256")}


class FieldZones:
    """The room zones of one field (one body on one stage), each room measured once (in memory)."""

    def __init__(self, wf, body: dict):
        self.wf, self.body = wf, dict(body)
        self._zones: Dict[tuple, object] = {}

    def of(self, goal_id: str, rings, level_m: float):
        from mapnav_eval.score import RoomZone, outline_sha256
        key = (goal_id, outline_sha256(rings), float(level_m))
        if key not in self._zones:
            self._zones[key] = RoomZone.build(self.wf, rings, level_m, goal_id=goal_id, body=self.body,
                                              stage=stage_of(self.wf))
        return self._zones[key]

    def of_goal(self, goal: dict):
        """The zone of a draw goal (``bim_episodes.goals_of``'s form: its one member's outline, its ``level_m``)."""
        from mapnav_eval.score import RoomZoneError
        if goal.get("level_m") is None:
            raise RoomZoneError(f"room {goal.get('id')!r} has no floor height")
        return self.of(goal["id"], goal["members"][0]["footprint"], goal["level_m"])

    def distance(self, goal: dict, x: float, y: float, z: Optional[float] = None) -> float:
        """The draw's start distance (``episode_draw.AreaData.distance``): the scorer's own (``RoomZone.distance``)."""
        return self.of_goal(goal).distance(x, y, z)


def reference_zones(wf) -> FieldZones:
    """The draw's zones: the reference body's (``bim_episodes.REFERENCE_BODY``) on W0's field."""
    from . import bim_episodes
    _, body = zone_body(bim_episodes.REFERENCE_BODY)
    return FieldZones(wf, body)


def cache_key(geometry_sha256: str, body_sha256: str, goal_id: str, outline: str, level_m: float) -> str:
    from mapnav_eval.score import room_zone_code_sha256
    from mapnav_eval.stage_truth.query import truth_code_sha256
    doc = {"code_sha256": room_zone_code_sha256(), "truth_code_sha256": truth_code_sha256(),
           "geometry_sha256": geometry_sha256, "body_sha256": body_sha256, "goal": [goal_id, outline, float(level_m)]}
    return hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()


def cached(path: Path, *, geometry_sha256: str, body_sha256: str, goal_id: str, outline: str, level_m: float):
    """The zone in a cache file when its own document names exactly these keys (and this rule's code and the stage
    truth's code as they are now), else None (missing, unreadable, changed, of another stage, body, room or code)."""
    from mapnav_eval.score import RoomZone, RoomZoneError, room_zone_code_sha256
    from mapnav_eval.stage_truth.query import truth_code_sha256
    if not Path(path).is_file():
        return None
    try:
        z = RoomZone.load(path)
    except RoomZoneError:
        return None
    d = z.doc
    want = (room_zone_code_sha256(), truth_code_sha256(), geometry_sha256, body_sha256, goal_id, outline,
            float(level_m))
    got = (d.get("code_sha256"), d.get("truth_code_sha256"), d["stage"].get("geometry_sha256"), d["body"].get("body_sha256"), d["goal"].get("id"),
           d["goal"].get("outline_sha256"), d["goal"].get("floor_level_m"))
    return z if got == want else None


def run_product(spec, row: dict, machine, stage_truth: Optional[dict] = None, *, log=print):
    """The geometry product a room goal's run is planned on (its stage rung's, ``stage_truth['geometry']``, else W0's),
    or None when its goal is not a room goal."""
    from mapnav_eval.score import is_room_goal
    if not is_room_goal(row.get("goal")):
        return None
    from . import bim_rungs
    return (stage_truth or {}).get("geometry") or bim_rungs.w0_product(spec.area, machine, log=log)


def for_run(spec, row: dict, machine, stage_truth: Optional[dict] = None, *, store: Optional[Path] = None,
            product=None, log=print):
    """The room zone of a run (module docstring), or None when its goal is not a room goal. ``product``: the stage's
    geometry product when the caller holds it (a test); else the stage rung's (``stage_truth['geometry']``) or W0's."""
    from mapnav_eval.score import RoomZone, is_room_goal, outline_sha256, room_of
    from mapnav_eval.stage_truth import walkable_field
    from mapnav_eval.stage_truth.field import Body
    if not is_room_goal(row.get("goal")):
        return None
    from . import bim_areas
    gid, rings, level = room_of(row["goal"])
    if product is None:
        product = run_product(spec, row, machine, stage_truth, log=log)
    if store is None:
        manifest = bim_areas.read_manifest(spec.area)
        store = bim_areas.root(spec.area, machine, manifest)
    carrier, body = zone_body(spec.body)
    ident = product.identity()
    body_sha = Body.from_carrier(carrier).sha256()
    outline = outline_sha256(rings)
    key = cache_key(ident["content_sha256"], body_sha, gid, outline, level)
    path = Path(store) / CACHE / f"{key[:32]}.npz"
    zone = cached(path, geometry_sha256=ident["content_sha256"], body_sha256=body_sha, goal_id=gid, outline=outline,
                  level_m=level)
    if zone is None:
        log(f"room zone of {gid} for {body['measured_as']} on stage {str(ident.get('stage_sha256'))[:12]}: measured")
        wf = walkable_field(product, carrier)
        zone = RoomZone.build(wf, rings, level, goal_id=gid, body=body, stage=stage_of(wf))
        zone.save(path)
    # one file serves every body with these carrier numbers (a body measured with the reference body's): the run's
    # copy names the run's own body and its backend names
    doc = {k: v for k, v in zone.doc.items() if k != "content_sha256"}
    return RoomZone(zone.dist, zone.level, {**doc, "body": {**body, "body_sha256": body_sha}})


NO_WALK = "ROOM-GOAL-NO-WALK"


def start_level(start: dict, gstar: Optional[dict] = None) -> Optional[float]:
    """The resting level a run starts at: the start's ``z`` (an episode row's start carries its G* node's level); for a
    start without one (an override), the level of the G* node it stands on (within a millimetre, ``node_levels``);
    else None, unknown (``RoomZone.distance`` then takes a stacked cell's farthest level)."""
    if start.get("z") is not None:
        return float(start["z"])
    levels = (gstar or {}).get("node_levels") or {}
    for n in (gstar or {}).get("nodes") or []:
        if math.hypot(float(n["x"]) - float(start["x"]), float(n["y"]) - float(start["y"])) <= 1e-3 and \
                levels.get(n["id"]) is not None:
            return float(levels[n["id"]])
    return None


def start_refusal(zone, start: dict, gstar: Optional[dict] = None) -> Optional[str]:
    """Why a run cannot be started (``NO_WALK`` and its words), or None: its body has no walk on its stage from the
    episode's start (at its level, ``start_level``) to the goal room's floor, so it could never succeed. The run's
    world truth says nothing of it on W0 (``world_truth.plan`` gives None there)."""
    if zone is None:
        return None
    z = start_level(start, gstar)
    if math.isfinite(zone.distance(float(start["x"]), float(start["y"]), z)):
        return None
    b = zone.doc["body"]
    at = (f"z {z}" if z is not None else
          "its level unknown (no z, on no G* node): a stacked cell's farthest level")
    return (f"{NO_WALK}: body {b.get('name')!r} (measured as {b.get('measured_as')!r}) has no walk on this stage from "
            f"the start ({start['x']}, {start['y']}, {at}) to the floor of room {zone.doc['goal']['id']!r}")


__all__ = ["CACHE", "NO_WALK", "FieldZones", "cache_key", "cached", "for_run", "reference_zones", "run_product",
           "stage_of", "start_level", "start_refusal", "zone_body"]
