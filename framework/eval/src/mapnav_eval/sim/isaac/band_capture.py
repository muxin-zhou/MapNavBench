"""The band of a MapLadder area, captured in Isaac Sim (the comparison rasters, D8): the class label of the top
surface under every pixel centre of the band around the area's frame. EVALUATION SIDE ONLY. Runs ONLY inside the Isaac
Sim 5.1 env, under the caller's GPU hold (``mapnav_runner.area_rasters`` gives the runner's lock):

    <isaac python> -B band_capture.py MANIFEST OUT_DIR --grid GRID.json

``GRID.json`` is the raster's grid (``score.comparison_raster.Grid``: x0, y0 in the band files' frame, x = Isaac x and
y = -Isaac y, the pixel side, the frame's side in pixels and the band in pixels). The stage is the area's
(``MANIFEST``: its ``isaac_stage``), opened by the point's own backend, as a run's simulator opens it: its colliders,
the stage's paint taken out of the scene, one settle step, no camera. For every pixel centre of the band (the grid
outside the frame), one ray straight down from above the scene finds the nearest surface (a triangle counts from
either side, as in every query of the point's; the backend's own probe left out), and the surface's class label is
that of the nearest prim at or above its collider carrying one: USD semantics (``semantics:labels:class``), else a
legacy SemanticsAPI label of type class. Writes ``OUT_DIR/band_labels.npy`` (uint16, the grid's shape: 0 where the
ray met nothing, 1 a surface with no label, 2 and up the labels of ``band_capture.json`` in their order; 0 in the
frame, which is not captured) and ``OUT_DIR/band_capture.json`` (the labels, the counts, the stage's loaded identity,
the parameters and the wall time).
"""
import argparse
import json
import os
import sys
import time

import numpy as np

RAY_FROM_Z = 1000.0          # above every stage of the areas (Town15's ground ~130-155 m; a VC+ city's ~0)
RAY_LENGTH = 2000.0


def grid_rays(grid: dict):
    """(rows, cols, x, y) of the band's pixel centres, row by row (the grid outside the frame)."""
    side = int(grid["n"]) + 2 * int(grid["band_px"])
    b, n = int(grid["band_px"]), int(grid["n"])
    inside = np.zeros((side, side), bool)
    inside[b:b + n, b:b + n] = True
    rows, cols = np.nonzero(~inside)
    x = float(grid["x0"]) + (cols + 0.5) * float(grid["mpp"])
    y = -(float(grid["y0"]) + (rows + 0.5) * float(grid["mpp"]))
    return rows, cols, x, y, side


def label_of(stage, path: str, cache: dict):
    """The class words of the nearest prim at or above ``path`` that carries a class label (a tuple), or None."""
    if path in cache:
        return cache[path]
    prim = stage.GetPrimAtPath(path)
    found = None
    while prim and prim.IsValid() and str(prim.GetPath()) != "/":
        attr = prim.GetAttribute("semantics:labels:class")
        value = attr.Get() if attr and attr.IsValid() else None
        if value:
            found = tuple(str(v) for v in value)
            break
        for a in prim.GetAttributes():                    # legacy SemanticsAPI: semantic:<inst>:params:semanticType
            name = a.GetName()
            if name.startswith("semantic:") and name.endswith(":params:semanticType") and a.Get() == "class":
                data = prim.GetAttribute(name[:-len("semanticType")] + "semanticData").Get()
                if data:
                    found = (str(data),)
                    break
        if found:
            break
        prim = prim.GetParent()
    cache[path] = found
    return found


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="band_capture.py", description=__doc__.split("\n")[0])
    ap.add_argument("manifest")
    ap.add_argument("out")
    ap.add_argument("--grid", required=True)
    a = ap.parse_args(argv)
    grid = json.loads(open(a.grid).read())
    os.makedirs(a.out, exist_ok=True)
    rows, cols, xs, ys, side = grid_rays(grid)

    t0 = time.time()
    from mapnav_eval.sim.carrier.config import DEFAULT_CONFIG, load_config
    from mapnav_eval.sim.carrier.isaac_backend import IsaacCarrierBackend      # starts the SimulationApp
    from mapnav_eval.sim.isaac.backend import ROOT
    carrier = load_config(DEFAULT_CONFIG)
    be = IsaacCarrierBackend(carrier=carrier["params"], log_path=None, area_manifest=a.manifest, cameras=())
    load_s = round(time.time() - t0, 1)
    print(f"loaded in {load_s} s (app {be.app_start_s} s, stage setup {be.stage_setup_s} s); "
          f"{len(rows)} rays", flush=True)
    carb, sq, stage = be._carb, be._sq, be.stage
    down = carb.Float3(0.0, 0.0, -1.0)

    labels, index_of, cache = [], {}, {}
    out = np.zeros((side, side), np.uint16)
    t1 = time.time()
    root_hits = 0
    for k in range(len(rows)):
        if k and k % 500000 == 0:
            print(f"  {k} of {len(rows)} rays, {round(time.time() - t1, 1)} s", flush=True)
        origin = carb.Float3(float(xs[k]), float(ys[k]), RAY_FROM_Z)
        hit = sq.raycast_closest(origin, down, RAY_LENGTH, True)
        path = str(hit.get("collision") or "") if hit.get("hit") else ""
        if path.startswith(ROOT):                         # the backend's own probe: the highest other surface
            root_hits += 1
            best = []

            def cb(h):
                p = str(getattr(h, "collision", "") or "")
                if not p.startswith(ROOT) and (not best or float(h.position[2]) > best[0][0]):
                    best[:] = [(float(h.position[2]), p)]
                return True
            sq.raycast_all(origin, down, RAY_LENGTH, cb, True)
            path = best[0][1] if best else ""
        if not path:
            continue                                      # 0: no surface
        words = label_of(stage, path, cache)
        if words is None:
            out[rows[k], cols[k]] = 1
            continue
        if words not in index_of:
            index_of[words] = len(labels)
            labels.append(words)
        out[rows[k], cols[k]] = 2 + index_of[words]
    rays_s = round(time.time() - t1, 1)
    order = sorted(range(len(labels)), key=lambda i: labels[i])       # the labels sorted: the same order every run
    remap = np.zeros(2 + len(labels), np.uint16)
    remap[:2] = (0, 1)
    for new, old in enumerate(order):
        remap[2 + old] = 2 + new
    out = remap[out]
    labels = [list(labels[i]) for i in order]
    counts = np.bincount(out[rows, cols], minlength=2 + len(labels))
    np.save(os.path.join(a.out, "band_labels.npy"), out, allow_pickle=False)
    record = {"what": "the class label of the top surface under each pixel centre of the band (sim.isaac.band_capture)",
              "manifest": os.path.abspath(a.manifest), "grid": grid, "rays": int(len(rows)),
              "ray": {"from_z": RAY_FROM_Z, "length": RAY_LENGTH, "both_sides": True, "query": "raycast_closest"},
              "labels": labels, "counts": {"no surface": int(counts[0]), "no label": int(counts[1]),
                                           **{",".join(w): int(counts[2 + i]) for i, w in enumerate(labels)}},
              "probe_hits_skipped": root_hits, "paint": be.paint,
              "loaded_identity": be.loaded_identity(), "kit_build": be.kit_build,
              "load_s": load_s, "rays_s": rays_s, "wall_s": round(time.time() - t0, 1)}
    with open(os.path.join(a.out, "band_capture.json"), "w") as f:
        f.write(json.dumps(record, indent=1, default=str) + "\n")
    print(f"captured {len(rows)} rays in {rays_s} s: {len(labels)} labels, {int(counts[0])} with no surface, "
          f"{int(counts[1])} with no label", flush=True)


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except BaseException as exc:          # noqa: BLE001 - reported, then the process ends at once (Kit hangs)
        import traceback
        traceback.print_exc()
        print(f"band capture failed: {type(exc).__name__}: {exc}", flush=True)
        os._exit(1)
    os._exit(0)                           # as the server ends: Kit's shutdown hangs on a live stage
