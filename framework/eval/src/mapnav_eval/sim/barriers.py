"""A world's barriers on an Isaac stage (``sim.world.WorldBarriers``): authored at load, checked, reported.

Each slab is authored before physics starts in the stage's edit target, the session layer (``isaac.backend``: nothing
is saved to the area's stage, nothing of an instance edited), outside the robot's root prim (``isaac.backend.ROOT``,
whose colliders the point's queries skip): a ``UsdGeom.Mesh`` at ``ROOT_PATH/<id>`` of the slab's 8 corners and its
12 triangles (``world.WorldSlab.corners``, ``world.slab_faces``: the very triangles its truth holds, facing outward), a
triangle-mesh collider as the stage's are (CollisionAPI, MeshCollisionAPI approximation ``none``) and one plain
material the cameras see (``LOOK``, a UsdPreviewSurface). Never a ``UsdGeom.Cube`` (the collider reader takes meshes
and Z planes only, so the truth could not read it back) and never flat (the paint rule takes out a flat sheet named a
decal: ``carrier.paint``).

Once physics has stepped, a carrier body checks every slab against PhysX's own queries as its point sees them
(``self_check``, the point's navigation world): an overlap on each of its two faces reports it (a triangle mesh has no
inside: PhysX reports it only where a query touches its triangles, so an overlap inside the slab reports nothing), and
a sphere swept at each face from ``CHECK_OFF_M`` off meets it there, its own collider; a slab that fails is never
served (the server does not start). ``record`` is what the backend's ``describe()["barriers"]`` holds (the evaluation side's only: no key
of it is public, ``sim.public``); its ``sha256`` is the block's (``WorldBarriers.sha256``), which the world driver
checks against the run's world before any reset (``world.barriers_problem``).
"""
from __future__ import annotations

from typing import Dict, List, Optional

ROOT_PATH = "/World/MapnavBarriers"     # outside the robot's root prim (isaac.backend.ROOT): the point's queries see it
MATERIAL_PATH = ROOT_PATH + "/Looks/BarrierLook"
# The barriers' one look: a plain matte partition, the light grey-beige of a painted wall (an indoor closure; the
# owner's design is a solid slab across a corridor, and nothing on it names a closure)
LOOK = {"shader": "UsdPreviewSurface", "diffuse_rgb": [0.72, 0.70, 0.66], "roughness": 0.85, "metallic": 0.0}
CHECK_OFF_M = 0.3            # a check sphere starts this far off a face, at the slab's middle
CHECK_RADIUS_M = 0.05
CHECK_TOL_M = 0.01           # the sweep's contact within this of where the face is


def prim_path(slab) -> str:
    """The prim a slab is authored at."""
    return f"{ROOT_PATH}/{slab.id}"


def author(stage, barriers) -> dict:
    """Before physics starts, in the stage's edit target (the backend sets the session layer): each slab of
    ``barriers`` a triangle-mesh collider with the look's material (module docstring). Returns what was authored:
    {"prims": [...], "material": its path, "triangles": how many}."""
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt
    from .world import slab_faces
    UsdGeom.Xform.Define(stage, ROOT_PATH)
    material = UsdShade.Material.Define(stage, MATERIAL_PATH)
    shader = UsdShade.Shader.Define(stage, MATERIAL_PATH + "/Shader")
    shader.CreateIdAttr(LOOK["shader"])
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*LOOK["diffuse_rgb"]))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(LOOK["roughness"]))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(LOOK["metallic"]))
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    faces = slab_faces()
    prims: List[str] = []
    for slab in barriers.slabs:
        corners = slab.corners()
        mesh = UsdGeom.Mesh.Define(stage, prim_path(slab))
        mesh.GetPointsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*(float(v) for v in p)) for p in corners]))
        mesh.GetFaceVertexCountsAttr().Set([3] * len(faces))
        mesh.GetFaceVertexIndicesAttr().Set([i for f in faces for i in f])
        mesh.GetSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)        # flat faces: the triangles as they are
        mesh.GetExtentAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*(float(v) for v in corners.min(axis=0))),
                                                Gf.Vec3f(*(float(v) for v in corners.max(axis=0)))]))
        prim = mesh.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        UsdPhysics.MeshCollisionAPI.Apply(prim).GetApproximationAttr().Set("none")
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)
        prims.append(str(prim.GetPath()))
    return {"prims": prims, "material": MATERIAL_PATH, "triangles": len(faces) * len(barriers.slabs)}


def self_check(world, barriers) -> dict:
    """Each slab of ``barriers`` as PhysX answers ``world``'s queries (the point's navigation world, ``carrier``'s
    ``PhysxWorld``): an overlap sphere centred on each face, at the slab's middle, reports its prim (a triangle mesh has
    no inside, module docstring), and a sphere swept at each face from ``CHECK_OFF_M`` off, along the face's normal,
    meets its prim within ``CHECK_TOL_M`` of the face. RuntimeError naming the slab and what was found otherwise.
    Returns the record ({"ok", "slabs": [{"id", "sweeps_m"}]})."""
    out = []
    for slab in barriers.slabs:
        path = prim_path(slab)
        middle = tuple(float(v) for v in slab.corners().mean(axis=0))
        nx, ny = (float(v) for v in slab.matrix()[1, :2])
        half = slab.thickness_m / 2.0
        sweeps = []
        for side in (1.0, -1.0):
            face = (middle[0] + side * nx * half, middle[1] + side * ny * half, middle[2])
            found = world.overlap_sphere(face, CHECK_RADIUS_M)
            if path not in found:
                raise RuntimeError(f"barriers self-check: an overlap on {'the left' if side > 0 else 'the right'} "
                                   f"face of slab {slab.id} reports {found[:3]}, not {path}")
            off = half + CHECK_OFF_M
            start = (middle[0] + side * nx * off, middle[1] + side * ny * off, middle[2])
            hit = world.sweep_sphere(start, CHECK_RADIUS_M, (-side * nx, -side * ny, 0.0), CHECK_OFF_M + 0.2)
            want = CHECK_OFF_M - CHECK_RADIUS_M
            if hit is None or hit.collider != path or abs(hit.distance - want) > CHECK_TOL_M:
                raise RuntimeError(f"barriers self-check: a sphere swept at {'the left' if side > 0 else 'the right'} "
                                   f"face of slab {slab.id} finds {hit}, not {path} at {want:.3f} m")
            sweeps.append(round(float(hit.distance), 4))
        out.append({"id": slab.id, "sweeps_m": sweeps})
    return {"ok": True, "slabs": out, "rule": f"an overlap on each face of each slab at its middle; a sphere of "
                                              f"{CHECK_RADIUS_M} m swept at each face from {CHECK_OFF_M} m off meets "
                                              "it there"}


def record(barriers, authored: Dict, check: Optional[Dict] = None) -> dict:
    """``describe()["barriers"]``: the block's record (``WorldBarriers.record``: how many slabs, their ids, its sha256),
    the prims and material authored, the layer, the look and the self-check's record (None: not checked: a body
    without a point's queries)."""
    return {**barriers.record(), "prims": list(authored["prims"]), "material": authored["material"],
            "triangles": authored["triangles"], "layer": "session", "look": dict(LOOK), "self_check": check}


__all__ = ["CHECK_OFF_M", "CHECK_RADIUS_M", "CHECK_TOL_M", "LOOK", "MATERIAL_PATH", "ROOT_PATH", "author", "prim_path",
           "record", "self_check"]
