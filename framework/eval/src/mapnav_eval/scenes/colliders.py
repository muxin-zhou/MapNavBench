#!/usr/bin/env python3
"""A stage's collider triangles in world metres: the solids the point's scene queries answer (evaluation side).

    python -I -B colliders.py --stage STAGE --box X0 Y0 X1 Y1 --out FOLDER

Runs in any Python with pxr and NumPy (the scene source's, ``usd_python``), on the CPU; ``run`` starts it from the
runner's side. It reads the stage as the simulator composes it and writes ``FOLDER/triangles.npy``
(float32, (N, 3, 3), every triangle a collider gives whose xy bounds meet the box), ``FOLDER/owners.npy`` (int32, each
triangle's collider), ``FOLDER/colliders.json`` (each collider's path, and what was read, left out or refused). The
same stage and box give the same files. What counts, as PhysX takes a USD stage:

- a collider is an active prim with ``UsdPhysics.CollisionAPI`` whose ``physics:collisionEnabled`` is not false,
  reached through instance proxies; a mesh collider is its own triangles; a prim with PhysX's mesh-merge collision
  (``PhysxMeshMergeCollisionAPI``: a GRScenes model's Instance prim, typed Mesh or Xform) is the meshes its
  ``collisionmeshes`` collection includes, and nothing else under it; a Z plane collider (``UsdGeom.Plane``: PhysX's
  infinite plane, the floor of an Isaac Sim environment) is two triangles over the box; a collider prim of another
  kind with neither is no shape;
- a mesh's approximation must be a triangle mesh (``none``, or none authored); any other approximation, a plane of
  another axis and a collider of another geometry type are refused, naming the prim: what PhysX would cook from them
  is not read here;
- every polygon is fanned from its first vertex; a triangle's front face is its right-handed one, turned for a mesh
  authored ``leftHanded`` and for a transform that mirrors, so that the triangles' normals face as the simulator's;
- a mesh collider that is only paint (``mapnav_eval.sim.carrier.paint``: decal-named and flat) is left out, as the
  point's backends take it out (``IsaacCarrierBackend._take_out_paint``); the record keeps how many and the sha256 of
  their sorted paths, as the backend's own record does.

Nothing here is truth of an episode; what the triangles are made into is (``mapnav_runner.free_floor``).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

SCHEMA = "mapnav.colliders/1"
SCRIPT = Path(__file__).resolve()
PAINT_RULE = SCRIPT.parents[1] / "sim" / "carrier" / "paint.py"      # loaded by path: this runs in isolated mode
MERGE_API = "PhysxMeshMergeCollisionAPI"
MERGE_COLLECTION = "collisionmeshes"
TRIANGLE_MESH = (None, "none")                  # the approximations read as the mesh's own triangles
FILES = {"triangles": "triangles.npy", "owners": "owners.npy", "record": "colliders.json"}
RUN_TIMEOUT_S = 3600.0                          # a guard, not a measurement: a stage of tens of millions of triangles
USD_PYTHON = {"grscenes": "grscenes_usd_python", "isaac_envs": "isaac_envs_usd_python",
              "vcplus": "vcplus_usd_python", "navverse": "usd_python"}      # the SceneEnv field of each source's pxr


class CollidersRefused(RuntimeError):
    """A collider this reader does not reproduce, or a stage it cannot read (one line)."""


# ----- the caller's side (no pxr) -------------------------------------------------------------------------------------
def usd_python(scene: str, env) -> str:
    """The Python with pxr the scene's source makes its stage with (``SceneEnv``), for ``run``."""
    source = str(scene).partition(":")[0]
    field = USD_PYTHON.get(source)
    py = getattr(env, field, None) if field else None
    if source == "navverse":
        py = py or getattr(env, "navverse_python", None)
    if not py:
        raise CollidersRefused(f"no Python with pxr for the scene {scene}: its source's usd_python is not set in the "
                               "machine profile" if field else f"the scene source of {scene} names no Python with pxr")
    return str(py)


def run(stage: Path, box: Sequence[float], out: Path, python: str, log=print) -> dict:
    """This script on ``stage`` in ``python`` (a Python with pxr), its files into ``out``: returns its record. A
    failure is refused with the end of its output."""
    from .base import child_environment
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    args = [str(python), "-I", "-B", str(SCRIPT), "--stage", str(stage), "--box", *[repr(float(v)) for v in box],
            "--out", str(out)]
    t0 = time.time()
    try:
        p = subprocess.run(args, capture_output=True, text=True, timeout=RUN_TIMEOUT_S, env=child_environment(),
                           cwd=str(out))
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise CollidersRefused(f"the colliders of {stage} were not read: {exc}") from None
    if p.returncode != 0 or not (out / FILES["record"]).is_file():
        tail = [ln for ln in (p.stderr or "").splitlines() if ln.strip() and not ln.startswith("Warning")][-3:]
        raise CollidersRefused(f"the colliders of {stage} were not read (exit {p.returncode}): " + " | ".join(tail))
    record = json.loads((out / FILES["record"]).read_text())
    log(f"colliders of {stage.name}: {record['triangles']} triangles of {record['colliders']} colliders in "
        f"{time.time() - t0:.0f} s")
    return record


def load(folder: Path):
    """(triangles float32 (N, 3, 3), owners int32 (N,), the record) of a folder ``run`` wrote."""
    import numpy as np
    folder = Path(folder)
    tri = np.load(folder / FILES["triangles"], allow_pickle=False)
    owners = np.load(folder / FILES["owners"], allow_pickle=False)
    record = json.loads((folder / FILES["record"]).read_text())
    if tri.ndim != 3 or tri.shape[1:] != (3, 3) or owners.shape != (len(tri),) or record.get("schema") != SCHEMA:
        raise CollidersRefused(f"{folder} does not hold the colliders of one stage ({SCHEMA})")
    return tri, owners, record


# ----- the reader (pxr) -----------------------------------------------------------------------------------------------
def _paint_rule():
    spec = importlib.util.spec_from_file_location("mapnav_paint_rule", PAINT_RULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fan(counts, indices):
    """The triangles of polygons fanned from each one's first vertex: (a, b, c) index arrays, a polygon's triangles
    in order (a polygon of fewer than three vertices has none)."""
    import numpy as np
    counts = np.asarray(counts, dtype=np.int64)
    indices = np.asarray(indices, dtype=np.int64)
    if counts.sum() != indices.size or (counts.size and counts.min() < 0):
        raise CollidersRefused("a mesh's face vertex counts do not add up to its indices")
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int64)
    a, b, c, order = [], [], [], []
    for k in range(3, int(counts.max()) + 1 if counts.size else 3):
        face = np.nonzero(counts >= k)[0]
        s = starts[face]
        a.append(indices[s])
        b.append(indices[s + k - 2])
        c.append(indices[s + k - 1])
        order.append(face * (1 << 20) + k)       # each polygon's triangles together, in their fan order
    if not a:
        empty = np.zeros(0, np.int64)
        return empty, empty, empty
    o = np.argsort(np.concatenate(order), kind="stable")
    return np.concatenate(a)[o], np.concatenate(b)[o], np.concatenate(c)[o]


def world_points(points, matrix, meters_per_unit: float):
    """Points (N, 3) through a row-vector 4 x 4 transform (USD's: p_world = [p 1] M), in metres; element by element,
    so that the bytes do not depend on a BLAS."""
    import numpy as np
    P = np.asarray(points, dtype=np.float64)
    M = np.asarray(matrix, dtype=np.float64)
    out = P[:, 0:1] * M[0, :3] + P[:, 1:2] * M[1, :3] + P[:, 2:3] * M[2, :3] + M[3, :3]
    return out * float(meters_per_unit)


def mirrors(matrix) -> bool:
    """Whether a transform's linear part mirrors (a negative determinant)."""
    import numpy as np
    return bool(np.linalg.det(np.asarray(matrix, dtype=np.float64)[:3, :3]) < 0)


def mesh_triangles(points, counts, indices, matrix, meters_per_unit: float, left_handed: bool, box):
    """A mesh's triangles in the world whose xy bounds meet ``box``: float64 (N, 3, 3), each one's front face its
    right-handed one in the world."""
    import numpy as np
    if points is None or counts is None or indices is None or len(points) == 0 or len(counts) == 0:
        return np.zeros((0, 3, 3))
    W = world_points(points, matrix, meters_per_unit)
    a, b, c = fan(counts, indices)
    if left_handed != mirrors(matrix):               # the front face is the other winding
        b, c = c, b
    T = np.stack([W[a], W[b], W[c]], axis=1)
    x0, y0, x1, y1 = box
    keep = ((T[:, :, 0].max(1) >= x0) & (T[:, :, 0].min(1) <= x1) & (T[:, :, 1].max(1) >= y0)
            & (T[:, :, 1].min(1) <= y1))
    return T[keep]


def plane_triangles(z: float, box):
    """A Z plane collider over the box: two triangles facing up."""
    import numpy as np
    x0, y0, x1, y1 = box
    return np.array([[[x0, y0, z], [x1, y0, z], [x1, y1, z]], [[x0, y0, z], [x1, y1, z], [x0, y1, z]]], np.float64)


def extract(stage_path: Path, box: Sequence[float]):
    """(triangles float32 (N, 3, 3), owners int32 (N,), the record) of the stage's colliders inside ``box``."""
    import numpy as np
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade
    paint = _paint_rule()
    box = tuple(float(v) for v in box)
    t0 = time.time()
    stage = Usd.Stage.Open(str(stage_path), Usd.Stage.LoadAll)
    if stage is None:
        raise CollidersRefused(f"{stage_path} does not open as a USD stage")
    mpu = float(UsdGeom.GetStageMetersPerUnit(stage))
    tc = Usd.TimeCode.Default()
    cache = UsdGeom.XformCache(tc)
    pred = Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate)
    tris: List = []
    owners: List = []
    paths: List[str] = []
    seen = set()
    record = {"schema": SCHEMA, "box": list(box), "meters_per_unit": mpu, "colliders": 0, "mesh_colliders": 0,
              "merge_colliders": 0, "planes": [], "meshes": 0, "left_handed": 0, "mirrored": 0,
              "no_shape": {"count": 0, "first": []}, "paint": {"taken_out": 0, "sha256": None}}
    painted = []

    def enabled(prim) -> bool:
        v = UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
        return v is None or bool(v)

    def approximation(prim):
        if not prim.HasAPI(UsdPhysics.MeshCollisionAPI):
            return None
        return UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get()

    def schemas(prim) -> List[str]:
        api = prim.GetMetadata("apiSchemas")
        return [str(s) for s in (api.GetAddedOrExplicitItems() if api else [])]

    def add_mesh(mesh_prim, owner_path: str) -> None:
        key = str(mesh_prim.GetPath())
        if key in seen:
            return
        seen.add(key)
        mesh = UsdGeom.Mesh(mesh_prim)
        matrix = np.array(cache.GetLocalToWorldTransform(mesh_prim), dtype=np.float64)
        left = mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded
        record["left_handed"] += int(left)
        record["mirrored"] += int(mirrors(matrix))
        T = mesh_triangles(mesh.GetPointsAttr().Get(), mesh.GetFaceVertexCountsAttr().Get(),
                           mesh.GetFaceVertexIndicesAttr().Get(), matrix, mpu, left, box)
        record["meshes"] += 1
        if len(T):
            owners.append(np.full(len(T), len(paths), np.int32))
            tris.append(T.astype(np.float32))
            paths.append(key if key == owner_path else f"{owner_path} {key}")

    for prim in Usd.PrimRange(stage.GetPseudoRoot(), pred):
        if not prim.HasAPI(UsdPhysics.CollisionAPI) or not enabled(prim):
            continue
        path = str(prim.GetPath())
        if prim.IsA(UsdGeom.Mesh):                   # the backend's paint test: every mesh prim that is a collider
            material = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
            points = UsdGeom.Mesh(prim).GetPointsAttr().Get()
            if points is not None and len(points) and \
                    paint.is_paint((path, str(material.GetPath()) if material else ""), points):
                painted.append(path)
                continue
        if MERGE_API in schemas(prim):               # a GRScenes model's Instance prim, a Mesh or an Xform
            if approximation(prim) not in TRIANGLE_MESH:
                raise CollidersRefused(f"{path}: approximation {approximation(prim)!r} (only a triangle mesh is read)")
            query = Usd.CollectionAPI(prim, MERGE_COLLECTION).ComputeMembershipQuery()
            compute = getattr(Usd, "ComputeIncludedPathsFromCollection", None) or Usd.CollectionAPI.ComputeIncludedPaths
            included = compute(query, stage, pred)
            record["colliders"] += 1
            record["merge_colliders"] += 1
            for member in sorted(included):
                q = stage.GetPrimAtPath(member)
                if q and q.IsA(UsdGeom.Mesh) and q.IsActive():
                    add_mesh(q, path)
        elif prim.IsA(UsdGeom.Mesh):
            if approximation(prim) not in TRIANGLE_MESH:
                raise CollidersRefused(f"{path}: approximation {approximation(prim)!r} (only a triangle mesh is read)")
            record["colliders"] += 1
            record["mesh_colliders"] += 1
            add_mesh(prim, path)
        elif prim.IsA(UsdGeom.Plane):
            plane = UsdGeom.Plane(prim)
            if plane.GetAxisAttr().Get() != UsdGeom.Tokens.z:
                raise CollidersRefused(f"{path}: a plane collider of axis {plane.GetAxisAttr().Get()} (only Z is read)")
            matrix = np.array(cache.GetLocalToWorldTransform(prim), dtype=np.float64)
            z = float(world_points([[0.0, 0.0, 0.0]], matrix, mpu)[0, 2])
            record["colliders"] += 1
            record["planes"].append({"path": path, "z": round(z, 6)})
            owners.append(np.full(2, len(paths), np.int32))
            tris.append(plane_triangles(z, box).astype(np.float32))
            paths.append(path)
        elif prim.IsA(UsdGeom.Gprim):
            raise CollidersRefused(f"{path}: a {prim.GetTypeName()} collider (only meshes and Z planes are read)")
        else:
            record["no_shape"]["count"] += 1
            if len(record["no_shape"]["first"]) < 10:
                record["no_shape"]["first"].append(path)
    tri = np.concatenate(tris) if tris else np.zeros((0, 3, 3), np.float32)
    owner = np.concatenate(owners) if owners else np.zeros(0, np.int32)
    painted.sort()
    record["paint"] = {"taken_out": len(painted),
                       "sha256": hashlib.sha256("\n".join(painted).encode()).hexdigest() if painted else None}
    record.update(triangles=int(len(tri)), owners=len(paths), paths=paths, seconds=round(time.time() - t0, 1))
    return tri, owner, record


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="colliders.py", description=__doc__.split("\n\n")[0])
    ap.add_argument("--stage", required=True)
    ap.add_argument("--box", type=float, nargs=4, required=True, metavar=("X0", "Y0", "X1", "Y1"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    import numpy as np
    try:
        tri, owner, record = extract(Path(a.stage), a.box)
    except CollidersRefused as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / FILES["triangles"], tri, allow_pickle=False)
    np.save(out / FILES["owners"], owner, allow_pickle=False)
    (out / FILES["record"]).write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in record.items() if k != "paths"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
