"""The truth of a run's world rung, planned before any run folder exists (fw-15: "truth follows the world").

``plan`` measures the rung's truth from the episode's start to its goal (``truth_goal``): a **room goal**
(``score.room_zone.is_room_goal``) to the zone the scorer scores, its headline zone (the room's floor plus its area's
headline radius walked, by the run's body on the stage measured: ``mapnav_eval.sim.world.truth_zone``, fw-27 (4)),
wherever a stage truth measures it; every other goal, and a room goal where no stage truth does, to its reference goal
point (the row's ``ref_front_node``, the end of its frozen L*). The record names the rule in ``goal_zone``
(``"room_walk"``; absent for the point, and a record without it reads as ``"point"``: ``goal_zone_of``):

- on an **empty base world** (a CPU kinematic world file with no solids, boxes, holes or surfaces: ``--sim
  kinematic``'s default flat ground) the answer is exact: the rung's reachability and L* beside the base world's,
  except for a rung with a doors block, whose doors are a base world's that this plan does not see (as below);
- on a **stage whose geometry product is given** (``geometry``: a pinned ``mapnav.stage_geometry/1`` product of the
  base stage, P26, made with the stage's identity, which must be the run's stage, ``stage_sha256``) with the executed
  body's carrier config (``carrier``), the stage truth answers to its stated bound (the ``stage_truth.field`` module's
  error bound): the rung's reachability and L* beside the base stage's (``sim.world.stage_truth``); a rung with
  USD-layer objects is refused there (``WORLD-TRUTH-UNSUPPORTED``); a rung with a doors block is measured with its shut
  doors solid (``sim.world.door_states_product``: refused ``WORLD-DOORS`` for a block its stage's product does not
  hold), so a closure world's L* is its own. A stage rung's products come from ``bim_rungs.truth_inputs`` (a plated
  world's among them: its own stage's product beside W0's);
- in a **MapLadder area's closure world** (a barriers block, ``mapladder_closures``: ``floor``, the area's free floor
  made again with the world's slabs, and ``base_floor``, the area's own), the walk on each floor from the row's start
  into the goal's headline zone, as the draw measures a frozen length (``free_floor.walk_length``): the world's L*
  beside W0's, exact to the floors' cell, and the closure's geometry (``closure``,
  ``mapladder_closures.closure_geometry``: its gate and its closed way's dead-end corridors), which the scorer reads
  for the run's turnaround telemetry (``mapnav_eval.score.closure``);
- on **any other base world** (an area's stage, a box world with solids) the evaluation side holds no geometry of the
  base world, so the rung's objects are planned alone. Objects only ever remove paths, so a goal they cut off by
  themselves is cut off in the real world too, and that is refused; a goal they leave open may still be closed by the
  base world (or by a door its doors block shuts), so its reachability and the rung's L* are unknown (None).

A rung that cuts the goal off is refused ``WORLD-UNREACHABLE`` unless it declares ``goal_may_be_unreachable``; a
comparison run of a rung whose L* is unknown is refused ``WORLD_L_STAR_UNKNOWN``, since SPL and the walk cap would
use the base world's L*. The answer goes into the truth dump's ``world_rung`` (``EvalChannel.dump_truth``'s
``world_truth``), where ``score.embodiment.unreachable_truth`` reads ``reachable``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

SCHEMA = "mapnav.world_truth/1"
EXACT, OBJECTS_ONLY = "empty base world", "the rung's objects alone"
STAGE_GEOMETRY = "stage geometry product"
STAGE_MISMATCH = "STAGE_MISMATCH"
L_STAR_UNKNOWN = "WORLD_L_STAR_UNKNOWN"


def _empty_world_file(sim) -> bool:
    """True when the run's simulator is the CPU kinematic world and its world file holds no geometry at all."""
    if sim is None or getattr(sim, "backend", None) != "kinematic" or "--kinematic-world" not in sim.args:
        return False
    try:
        doc = json.loads(Path(sim.args[sim.args.index("--kinematic-world") + 1]).read_text())
    except (OSError, ValueError, IndexError):
        return False
    return isinstance(doc, dict) and not any(isinstance(v, list) and v for v in doc.values())


def goal_point(row: dict) -> tuple:
    """The reference goal point: the world position of the row's ``ref_front_node`` (where its L* ends)."""
    goal = row.get("goal") or {}
    fronts = goal.get("front_nodes_world") or {}
    node = row.get("ref_front_node")
    if node in fronts:
        return tuple(fronts[node][:2])
    nearest = (goal.get("nearest_member") or {}).get("front_world")
    if nearest:
        return tuple(nearest[:2])
    raise ValueError(f"episode {row.get('episode_id')}: its row names no reference goal point (ref_front_node "
                     f"{node!r} is not in goal.front_nodes_world)")


def truth_goal(row: dict) -> dict:
    """The goal a rung's stage truth measures to (``mapnav_eval.sim.world.truth_zone``): ``{"point": the reference
    goal point}`` for every goal, with ``"room"`` {id, outline, floor_level_m, walk_m} for a room goal
    (``score.room_zone.room_of``; ``walk_m`` its area's headline radius, ``score.success_zones`` of the row's
    ``area``, the scorer's own). ``RoomZoneError`` for a room goal without its outline or floor height, and
    ``SuccessZonesError`` for one whose area has no success zones: never measured to the point instead."""
    from mapnav_eval.score import is_room_goal, room_of, success_zones
    point = [float(v) for v in goal_point(row)]
    if not is_room_goal(row.get("goal")):
        return {"point": point}
    gid, rings, level = room_of(row["goal"])
    return {"point": point, "room": {"id": gid, "outline": rings, "floor_level_m": level,
                                     "walk_m": float(success_zones(row.get("area"))["headline_m"])}}


def goal_zone_of(record: Optional[dict]) -> str:
    """The rule a ``mapnav.world_truth/1`` record's truth was measured by: its ``goal_zone``, ``"point"`` without one
    (every record before the room rule, and every point goal's)."""
    return (record or {}).get("goal_zone") or "point"


def plan(spec, row: dict, sim, radius_m: float, *, geometry=None, carrier: Optional[dict] = None,
         stage_sha256: Optional[str] = None, base_geometry=None, floor=None, base_floor=None,
         scale: Optional[str] = None, closure: Optional[dict] = None) -> Optional[dict]:
    """The rung's planned truth (module docstring), or None for a run in W0; ``SimRefusal`` (``WORLD-UNREACHABLE``)
    or ValueError (``WORLD_L_STAR_UNKNOWN``) for a run that is never started. ``geometry`` (a product or its path),
    ``carrier`` and the run's ``stage_sha256`` come together or not at all; a product made without the stage's
    identity, or of another stage, is refused (``STAGE_MISMATCH``).

    A **stage rung** (P26 part B: the rung's ``stage`` replaces the area's): ``geometry`` is the rung's own stage's
    product (``stage_sha256`` the rung's) and ``base_geometry`` its ladder's baseline's (W0's for the construction
    ladder, the PGA 0 stage's for the earthquake ladder), which gives ``base_ref_length_m``; the episode's
    frozen L* (W0's) stays the scored one. A stage rung whose body the stage truth cannot place (``carrier`` None: no
    carrier body) or whose products are not given has an unknown L*: refused for a comparison
    (``WORLD_L_STAR_UNKNOWN``), a diagnostic run's reachability None."""
    from mapnav_eval.sim import world as world_mod
    if spec.world is None:
        return None
    rung = world_mod.load(spec.world["file"])
    if rung.is_base:
        return None
    if rung.stage is not None and (geometry is None or carrier is None):
        out = {"schema": SCHEMA, "rung": rung.rung, "sha256": rung.sha256, "base_geometry": None, "reachable": None,
               "ref_length_m": None, "base_ref_length_m": None, "grid_m": None, "radius_m": radius_m,
               "scored_ref_length_m": row.get("ref_length_m"),
               "stage": {"scene": rung.stage.scene, "stage_sha256": rung.stage.stage_sha256}}
        if spec.purpose == "comparison":
            raise ValueError(f"{L_STAR_UNKNOWN}: world rung {rung.rung} runs in the stage of {rung.stage.scene}, and "
                             "the stage truth has no geometry of it or cannot place this body, so its L* is unknown; "
                             "run it with --purpose diagnostic")
        return out
    if floor is not None:                   # a MapLadder area's closure world: its free floor (mapladder_closures)
        return _floor_plan(spec, rung, row, floor, base_floor, scale, radius_m, closure)
    if not ((geometry is None) == (carrier is None) == (stage_sha256 is None)):
        raise ValueError("the stage truth needs the base stage's geometry product, the body's carrier config and the "
                         "run's stage sha256 together")
    if geometry is not None:
        from mapnav_eval.stage_truth import geometry as geometry_mod
        product = geometry if isinstance(geometry, geometry_mod.GeometryProduct) else geometry_mod.load(geometry)
        made_of = (product.provenance.get("stage") or {}).get("stage_sha256")
        if made_of is None or made_of != stage_sha256:
            raise ValueError(f"{STAGE_MISMATCH}: the geometry product was made of stage {made_of}, the run's stage is "
                             f"{stage_sha256}")
        start = [float(row["start"]["x"]), float(row["start"]["y"])]
        if row["start"].get("z") is not None:
            start.append(float(row["start"]["z"]))
        base = None
        if base_geometry is not None:
            base = (base_geometry if isinstance(base_geometry, geometry_mod.GeometryProduct)
                    else geometry_mod.load(base_geometry))
        found = world_mod.stage_truth(rung, product, carrier, start, truth_goal(row), base=base)
        extra = {} if rung.stage is None else {
            "stage": {"scene": rung.stage.scene, "stage_sha256": rung.stage.stage_sha256},
            "base_geometry_sha256": None if base is None else base.digest,
            "unreachable_reason": found.get("unreachable_reason")}
        if found.get("goal_zone"):
            extra["goal_zone"] = found["goal_zone"]           # absent: the point (``goal_zone_of``)
        return {**extra, "schema": SCHEMA, "rung": rung.rung, "sha256": rung.sha256, "base_geometry": STAGE_GEOMETRY,
                "geometry_sha256": found["geometry_sha256"], "body_sha256": found["body_sha256"],
                "reachable": found["reachable"], "ref_length_m": found["ref_length_m"],
                "base_ref_length_m": found["base_ref_length_m"], "grid_m": found["grid_m"], "radius_m": radius_m,
                "scored_ref_length_m": row.get("ref_length_m")}
    exact = _empty_world_file(sim) and rung.doors is None      # a doors block's doors are a base world's: unseen
    start = (float(row["start"]["x"]), float(row["start"]["y"]))
    found = world_mod.plan_truth(rung, [], start, goal_point(row), radius_m=radius_m)   # WORLD-UNREACHABLE
    reachable = found["reachable"] if exact or not found["reachable"] else None
    out = {"schema": SCHEMA, "rung": rung.rung, "sha256": rung.sha256, "base_geometry": EXACT if exact else OBJECTS_ONLY,
           "reachable": reachable, "ref_length_m": found["ref_length_m"] if exact else None,
           "base_ref_length_m": found["base_ref_length_m"] if exact else None, "grid_m": found["grid_m"],
           "radius_m": radius_m, "scored_ref_length_m": row.get("ref_length_m")}
    if spec.purpose == "comparison" and out["ref_length_m"] is None:
        raise ValueError(f"{L_STAR_UNKNOWN}: world rung {rung.rung} runs over a base world the evaluation side holds "
                         "no geometry of, so the rung's L* is unknown and SPL and the walk cap would use the base "
                         "world's; run it with --purpose diagnostic")
    return out


FREE_FLOOR = "free floor"


def _floor_plan(spec, rung, row: dict, floor, base_floor, scale: str, radius_m: float,
                closure: Optional[dict] = None) -> dict:
    """The plan of a run in a MapLadder area's closure world (``plan``'s ``floor``): its L* and W0's on the two free
    floors from the row's start (``mapladder_closures.trip_length``), and the closure's geometry when given
    (``closure``); refused ``WORLD-UNREACHABLE`` as every rung is."""
    from mapnav_eval.sim.capabilities import SimRefusal
    from mapnav_eval.sim.world import UNREACHABLE
    from .mapladder_closures import trip_length
    mine, _, _ = trip_length(floor, row, scale)
    base, _, _ = trip_length(base_floor, row, scale) if base_floor is not None else (None, None, None)
    if mine is None and not rung.goal_may_be_unreachable:
        raise SimRefusal(UNREACHABLE, f"rung {rung.rung} cuts the goal off from the start",
                         "move the rung's slabs, or declare goal_may_be_unreachable in the rung")
    return {"schema": SCHEMA, "rung": rung.rung, "sha256": rung.sha256, "base_geometry": FREE_FLOOR,
            "floor_sha256": floor.sha256, "base_floor_sha256": None if base_floor is None else base_floor.sha256,
            "reachable": mine is not None, "ref_length_m": None if mine is None else round(mine, 3),
            "base_ref_length_m": None if base is None else round(base, 3), "grid_m": floor.grid.cell_m,
            "radius_m": radius_m, "scored_ref_length_m": row.get("ref_length_m"),
            **({"closure": closure} if closure is not None else {})}


__all__ = ["EXACT", "FREE_FLOOR", "L_STAR_UNKNOWN", "OBJECTS_ONLY", "SCHEMA", "STAGE_GEOMETRY", "STAGE_MISMATCH",
           "goal_point", "goal_zone_of", "plan", "truth_goal"]
