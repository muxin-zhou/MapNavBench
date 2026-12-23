"""A synthetic building floor for the G* and BIM episode tests (P26 part A): walls as boxes on a flat floor (the CPU
box world's product, ``mapnav_eval.stage_truth.geometry.from_boxes``), a corridor with rooms on both sides through
doorways, the plan's exact affine at 20 px/m and the rooms as places in the plan places' form. No pxr, no stage."""
from __future__ import annotations

import json

WALL_T = 0.2
WALL_H = 2.6
DOOR_W = 1.2
X0, X1, Y0, Y1 = 0.0, 30.0, 0.0, 20.0          # the floor's walls; the plan's frame is 2 m larger on every side
CORRIDOR = (9.2, 10.8)                       # 1.4 m clear between the wall faces
ROOM_XS = ((0.0, 10.0), (10.0, 20.0), (20.0, 30.0))


def walls(doors: bool = True, door_leaves: bool = False):
    """Boxes (xmin, xmax, ymin, ymax, zmin, zmax): the outer walls, the corridor's two walls with a doorway into each
    room (``door_leaves``: a closed leaf in every doorway, as the BIM stages' doors collide), the walls between rooms."""
    t, h = WALL_T / 2, WALL_H
    out = [(X0 - t, X1 + t, Y0 - t, Y0 + t, 0, h), (X0 - t, X1 + t, Y1 - t, Y1 + t, 0, h),
           (X0 - t, X0 + t, Y0, Y1, 0, h), (X1 - t, X1 + t, Y0, Y1, 0, h)]
    for y in CORRIDOR:
        xs = [X0]
        for a, b in ROOM_XS:
            mid = (a + b) / 2
            xs += [mid - DOOR_W / 2, mid + DOOR_W / 2]
        xs.append(X1)
        for k in range(0, len(xs), 2):
            out.append((xs[k], xs[k + 1], y - t, y + t, 0, h))
        if not doors or door_leaves:
            for a, b in ROOM_XS:
                mid = (a + b) / 2
                out.append((mid - DOOR_W / 2, mid + DOOR_W / 2, y - t, y + t, 0, h))
    for a, _ in ROOM_XS[1:]:
        out += [(a - t, a + t, Y0, CORRIDOR[0], 0, h), (a - t, a + t, CORRIDOR[1], Y1, 0, h)]
    return out


def product(**kw):
    from mapnav_eval.stage_truth.geometry import from_boxes
    return from_boxes(walls(**kw), (X0 - 2, X1 + 2, Y0 - 2, Y1 + 2), ground_z=0.0, band=(-1.0, 3.0))


def plan():
    W, H = int((X1 - X0 + 4) * 20), int((Y1 - Y0 + 4) * 20)
    return {"storey": "L1_X", "elevation_m": 0.0, "cut_plane_z_m": 1.2, "px_per_m": 20.0, "width": W, "height": H,
            "pixel_to_world": [[0.05, 0.0, X0 - 2], [0.0, -0.05, Y1 + 2], [0.0, 0.0, 1.0]],
            "world_to_pixel": [[20.0, 0.0, -(X0 - 2) * 20], [0.0, -20.0, (Y1 + 2) * 20], [0.0, 0.0, 1.0]],
            "valid": True}


def frame():
    return {"frame_carla": {"x0": X0 - 2, "x1": X1 + 2, "y0": Y0 - 2, "y1": Y1 + 2}}


def places():
    from mapnav_runner.bim_areas import inner_point, ring_area
    out = []
    for side, (ya, yb) in (("s", (Y0, CORRIDOR[0])), ("n", (CORRIDOR[1], Y1))):
        for k, (a, b) in enumerate(ROOM_XS):
            ring = [[a + 0.1, ya + 0.1], [b - 0.1, ya + 0.1], [b - 0.1, yb - 0.1], [a + 0.1, yb - 0.1],
                    [a + 0.1, ya + 0.1]]
            pt = inner_point([ring])
            out.append({"id": f"R{side}{k}", "plan_name": f"{k}", "footprint_rings": [ring],
                        "area_m2": round(ring_area(ring), 4), "inner_point": [round(pt[0], 4), round(pt[1], 4)]})
    return out


def footprint(grid):
    """The building's footprint on a grid: the cells inside the outer walls (what the plan's drawn walls enclose)."""
    import numpy as np
    ii, jj = np.meshgrid(np.arange(grid.nx), np.arange(grid.ny))
    cx, cy = grid.centre(ii, jj)
    return (cx > X0) & (cx < X1) & (cy > Y0) & (cy < Y1)


def field(**kw):
    from mapnav_eval.stage_truth import walkable_field
    from mapnav_runner.bim_episodes import reference_carrier
    return walkable_field(product(**kw), reference_carrier())


def floor(numbered=None, requests=None, silent=None, given=None, **kw):
    """(the field, G* with its destinations, the draw's AreaData) of the synthetic floor; ``numbered``: M0's labels
    (its level drawn too, its warp the plan's enlarged twice, as ``bim_numbered.scaled_warp`` makes it), ``requests``:
    a request file, ``silent``: {silent level: its labels} (each drawn on M0's warp, as a closure record's M_s is),
    ``given``: the floor's given trips (``bim_closures.given_trips``' form), all as the BIM draw passes them
    (``bim_episodes.floor_data``)."""
    from mapnav_eval.score import make_affine
    from mapnav_eval.score import load_eval_warp as load_warp
    from mapnav_runner import bim_episodes as E, gstar as G, room_zones
    wf = field(**kw)
    p = plan()
    g = G.derive(wf, p["elevation_m"], p["cut_plane_z_m"], footprint(wf.grid))
    pl = places()
    zones = room_zones.reference_zones(wf)
    levels = E.place_levels(E.room_masks(pl, wf.grid), wf.standable, wf.level)
    g["destinations"] = E.destinations(pl, g, levels, float(wf.body.max_step_up_m), zones)
    plan_warp = make_affine([p["width"], p["height"]], p["pixel_to_world"], p["world_to_pixel"])
    warp = load_warp(plan_warp)
    m0 = None
    if numbered is not None:
        from mapnav_runner.bim_numbered import scaled_warp
        m0 = {"warp": load_warp(scaled_warp(plan_warp, 2, (2 * p["width"], 2 * p["height"]))), "labels": numbered,
              "valid": True}
    quiet = None
    if silent is not None:
        quiet = {L: {"warp": m0["warp"], "labels": labels, "valid": True} for L, labels in silent.items()}
    data = E.floor_data("bimsynthF1", "dev", {"name": "synthetic", "version": "0"}, p, frame(), warp, True, g, pl,
                        "the plan's rooms", wf, zones, numbered=m0, requests=requests, silent=quiet, given=given)
    return wf, g, data


def dumps(doc) -> str:
    return json.dumps(doc, sort_keys=True)
