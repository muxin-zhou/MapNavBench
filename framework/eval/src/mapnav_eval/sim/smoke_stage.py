"""The stage smoke's fixture: a small USD stage of our own, built from code, that exercises each Isaac path proved only
offline (``scripts/remote/smoke_episode.py --fixture doors``): a stage rung admitted on isaac51 (``world_stages``), the
physics scene added in the session layer (``sim.physics_scene``: the stage authors none), the capsule on Isaac
(``isaac_capsule``), a door opened in the session layer (``sim.doors.UsdSessionDoors``) and the stage identity checked
after load; and its CPU twin, the same solids as boxes for the kinematic backend, so one script runs on both.

It is test support, not a scene source and not an area of the study: no registry lists it (``./mapnav scenes``,
``./mapnav area``), its episode id is not of the study's form (``area_<A>-L<n>-dev|test-NNNN``), so ``./mapnav run``
refuses it, and its run config is a diagnostic one. ``build(folder)`` writes, into ``folder`` only:

- ``stage/doors.usda``: Z up, metres, no ``UsdPhysics.Scene``; every solid a triangle mesh (or, for the one round
  collider, a ``UsdGeom.Cylinder``) with an enabled ``UsdPhysics.CollisionAPI`` and an IFC class label (``ifc:class``,
  ``ifc:category``, as the BIM stages carry them: ``stage_truth.census.labels_of``): a floor slab; two rooms (outer
  walls) divided by a wall with one doorway and its lintel; in the doorway a door leaf (``IfcDoor``, so
  ``stage_truth.operable`` calls it a door); a second door behind the east wall (a door within reach through a wall,
  for a door rule later; nothing here opens it); in room 2 a low platform (``LOW_STEP_M``, under the capsule's 0.35 m
  step up) and, beyond it, a high one (``HIGH_STEP_M`` over the floor, ``HIGH_STEP_M - LOW_STEP_M`` over the low one,
  both above it); a piece of furniture (an obstacle class, with its collider); and a cylinder collider (r 0.03 m, h
  0.30 m, ``IfcPipeSegment``) 20 mm beside a mesh of thin triangles (a 3 mm strip, ``IfcPipeFitting``). That last pair
  is a guard against the PhysX cylinder hang the corpus agent reported (10 Nov 2026), **not a reproduction**: its toy
  stages did not hang, and the hang needs a robot's moving cylinder near certain exact BIM meshes. Two lights, so an
  RTX camera sees the rooms;
- ``manifest.json``: its Isaac area manifest as a scene source writes one (``isaac_stage``, ``mapnav_scene`` with the
  stage's identity, family ``fixture``);
- ``world_rung.json``: a ``mapnav.world/1`` stage rung pinning that stage (an Isaac run gives it as ``--world``; the
  CPU world refuses stage rungs, ``world_stages``);
- ``box_world.json``: the twin (``carrier.boxworld.BoxWorld``): the same solids as boxes (the round collider as its
  bounds), the slab as the ground plane (``ground_z0`` 0), the doorway's leaf declared a door (``doors``) under the
  stage's own element path, so a door id reads the same on both backends;
- ``area_frame.json``: the out-of-area frame (``provenance.parse_area_frame``), the fixture's walls plus a margin;
- ``episode.json``: the synthetic episode row (start in room 1 facing the door, a point goal on the low platform in
  room 2), its ids saying ``fixture``.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Optional, Tuple

FIXTURE = "doors"                              # the one fixture (``--fixture doors``)
SCENE = "fixture:doors@s1"                     # the manifest's and the rung's scene name (source fixture, never listed)
FAMILY = "fixture"
AREA = "fixture_doors"                         # the rung's area field: no area of the study is named so
EPISODE_ID = "fixture-doors-0001"              # not of the study's form: ./mapnav run refuses it
SPLIT = "dev"                                  # the run config's split (it must name one; a diagnostic run)
SEED = 7
STAGE_FILE = "stage/doors.usda"

Box = Tuple[float, float, float, float, float, float]      # x0, x1, y0, y1, z0, z1 (metres, Z up)

WALL_H = 2.5
DOOR_TOP = 2.2
LOW_STEP_M = 0.15                              # under the capsule's step up (0.35 m, sim/carrier/point-carrier.json)
HIGH_STEP_M = 0.60                             # 0.60 over the floor, 0.45 over the low platform: above it either way
ROOM_1 = (0.0, 4.0, 0.0, 4.0)                  # x0, x1, y0, y1 of each room's floor
ROOM_2 = (4.2, 8.2, 0.0, 4.0)
DOOR_ID = "/World/Doors/door_1"                # the doorway's leaf: the door's id on both backends
DOOR_2_ID = "/World/Doors/door_2"              # behind the east wall
CYLINDER = "/World/Mep/pipe_segment"           # the round collider (a guard, not a reproduction)
CYLINDER_R, CYLINDER_H, CYLINDER_XY = 0.03, 0.30, (0.6, 0.6)
THIN_MESH = "/World/Mep/pipe_fitting"          # its thin-triangle neighbour, 20 mm off its surface
THIN_GAP_M, THIN_W_M = 0.020, 0.003
START = {"x": 2.0, "y": 2.0, "yaw_deg": 0.0, "z": None}       # room 1, facing the door (+x)
GOAL_XY = (6.7, 2.0)                                           # on the low platform, room 2


@dataclass(frozen=True)
class Solid:
    path: str                    # its prim path on the stage, and its solid's name in the twin
    box: Box
    ifc_class: str
    category: Optional[str] = None
    color: Tuple[float, float, float] = (0.7, 0.7, 0.7)
    stage_only: bool = False     # the slab: the twin's ground plane stands for it


_cx, _cy = CYLINDER_XY
SOLIDS: Tuple[Solid, ...] = (
    Solid("/World/Floor/slab", (-0.4, 8.8, -0.4, 4.4, -0.2, 0.0), "IfcSlab", "floors", (0.55, 0.55, 0.5), True),
    Solid("/World/Walls/west", (-0.2, 0.0, -0.2, 4.2, 0.0, WALL_H), "IfcWall", "walls", (0.85, 0.8, 0.7)),
    Solid("/World/Walls/east", (8.2, 8.4, -0.2, 4.2, 0.0, WALL_H), "IfcWall", "walls", (0.7, 0.8, 0.85)),
    Solid("/World/Walls/south", (0.0, 8.2, -0.2, 0.0, 0.0, WALL_H), "IfcWall", "walls", (0.8, 0.85, 0.7)),
    Solid("/World/Walls/north", (0.0, 8.2, 4.0, 4.2, 0.0, WALL_H), "IfcWall", "walls", (0.75, 0.7, 0.85)),
    Solid("/World/Walls/divider_a", (4.0, 4.2, 0.0, 1.5, 0.0, WALL_H), "IfcWall", "walls", (0.9, 0.9, 0.9)),
    Solid("/World/Walls/divider_b", (4.0, 4.2, 2.5, 4.0, 0.0, WALL_H), "IfcWall", "walls", (0.9, 0.9, 0.9)),
    Solid("/World/Walls/lintel", (4.0, 4.2, 1.5, 2.5, DOOR_TOP, WALL_H), "IfcWall", "walls", (0.9, 0.9, 0.9)),
    Solid(DOOR_ID, (4.05, 4.15, 1.5, 2.5, 0.0, DOOR_TOP), "IfcDoor", "doors", (0.6, 0.3, 0.1)),
    Solid(DOOR_2_ID, (8.5, 8.6, 1.5, 2.5, 0.0, DOOR_TOP), "IfcDoor", "doors", (0.6, 0.3, 0.1)),
    Solid("/World/Room2/platform_low", (6.0, 7.4, 1.4, 2.6, 0.0, LOW_STEP_M), "IfcSlab", "floors", (0.2, 0.6, 0.2)),
    Solid("/World/Room2/platform_high", (7.4, 8.0, 1.0, 3.0, 0.0, HIGH_STEP_M), "IfcSlab", "floors", (0.6, 0.2, 0.2)),
    Solid("/World/Room1/cabinet", (0.6, 1.2, 3.0, 3.6, 0.0, 0.8), "IfcFurnishingElement", "furniture", (0.3, 0.3, 0.7)),
    Solid(CYLINDER, (_cx - CYLINDER_R, _cx + CYLINDER_R, _cy - CYLINDER_R, _cy + CYLINDER_R, 0.0, CYLINDER_H),
          "IfcPipeSegment", "mep", (0.8, 0.8, 0.2)),
    Solid(THIN_MESH, (_cx + CYLINDER_R + THIN_GAP_M, _cx + CYLINDER_R + THIN_GAP_M + THIN_W_M, _cy - 0.15, _cy + 0.15,
                      0.0, CYLINDER_H), "IfcPipeFitting", "mep", (0.8, 0.5, 0.2)),
)
SOLID = {s.path: s for s in SOLIDS}
DOORS_OF_TWIN = {DOOR_ID: [DOOR_ID], DOOR_2_ID: [DOOR_2_ID]}
FRAME_MARGIN_M = 2.0                           # the out-of-area frame: the walls' bounds plus this


@dataclass(frozen=True)
class Fixture:
    """What ``build`` wrote (absolute paths), the stage's identity and the episode row."""
    folder: Path
    stage: Path
    manifest: Path
    world_rung: Path
    box_world: Path
    area_frame: Path
    episode_file: Path
    stage_sha256: str
    root_sha256: str
    episode: dict
    doors_declared: bool

    def truth_files(self) -> dict:
        """The evaluation-side files a server is started with (``mapnav_runner.lease.server_args``' ``truth``): the
        out-of-area frame, and a G* folder that does not exist (no spawn-ground mask: the fixture has no classes
        raster)."""
        return {"area_frame": self.area_frame, "gt_directory": self.folder / "no_gt_graph",
                "episodes": self.episode_file}


def box_triangles(box: Box):
    """A box's 12 triangles, outward (``stage_truth.geometry.box_triangles``)."""
    from ..stage_truth.geometry import box_triangles as tri
    x0, x1, y0, y1, z0, z1 = box
    return tri((x0, y0, z0), (x1, y1, z1))


def bounds() -> Box:
    """The fixture's solids' bounds."""
    out = [min(s.box[0] for s in SOLIDS), max(s.box[1] for s in SOLIDS), min(s.box[2] for s in SOLIDS),
           max(s.box[3] for s in SOLIDS), min(s.box[4] for s in SOLIDS), max(s.box[5] for s in SOLIDS)]
    return tuple(out)


def room_diagonal_m() -> float:
    """The longest straight line inside the walls (the largest depth a camera there can measure)."""
    x0, x1, y0, y1 = ROOM_1[0], ROOM_2[1], ROOM_1[2], ROOM_1[3]
    return math.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2 + WALL_H ** 2)


def write_stage(path: Path) -> Path:
    """The fixture's USD stage (module docstring), written with the framework's own pxr (usd-core)."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, Vt
    path.parent.mkdir(parents=True, exist_ok=True)
    st = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    world = UsdGeom.Xform.Define(st, "/World")
    st.SetDefaultPrim(world.GetPrim())
    for s in SOLIDS:
        UsdGeom.Xform.Define(st, str(Sdf.Path(s.path).GetParentPath()))
        if s.path == CYLINDER:
            prim = UsdGeom.Cylinder.Define(st, s.path)
            prim.CreateRadiusAttr(CYLINDER_R)
            prim.CreateHeightAttr(CYLINDER_H)
            prim.CreateAxisAttr(UsdGeom.Tokens.z)
            prim.AddTranslateOp().Set(Gf.Vec3d(_cx, _cy, CYLINDER_H / 2.0))
        else:
            prim = UsdGeom.Mesh.Define(st, s.path)
            tri = box_triangles(s.box)
            prim.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, p)) for p in tri.reshape(-1, 3)]))
            prim.CreateFaceVertexCountsAttr([3] * len(tri))
            prim.CreateFaceVertexIndicesAttr(list(range(3 * len(tri))))
            prim.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
            UsdPhysics.MeshCollisionAPI.Apply(prim.GetPrim()).CreateApproximationAttr("none")   # its own triangles
        prim.CreateDisplayColorAttr([Gf.Vec3f(*s.color)])
        UsdPhysics.CollisionAPI.Apply(prim.GetPrim()).CreateCollisionEnabledAttr(True)
        prim.GetPrim().CreateAttribute("ifc:class", Sdf.ValueTypeNames.String).Set(s.ifc_class)
        if s.category:
            prim.GetPrim().CreateAttribute("ifc:category", Sdf.ValueTypeNames.String).Set(s.category)
    UsdGeom.Xform.Define(st, "/World/Lights")
    sun = UsdLux.DistantLight.Define(st, "/World/Lights/sun")
    sun.CreateIntensityAttr(3000.0)
    sun.AddRotateXYZOp().Set(Gf.Vec3f(40.0, 0.0, 30.0))
    dome = UsdLux.DomeLight.Define(st, "/World/Lights/sky")
    dome.CreateIntensityAttr(800.0)
    st.GetRootLayer().Save()
    return path


def box_world_spec(doors_declared: bool = True) -> dict:
    """The twin (``BoxWorld.from_spec``): every solid but the slab as a box (centre, half sizes), the slab as the
    ground plane; ``doors_declared`` False leaves the doors undeclared (the control of a broken twin)."""
    solids = []
    for s in SOLIDS:
        if s.stage_only:
            continue
        x0, x1, y0, y1, z0, z1 = s.box
        solids.append({"name": s.path, "center": [(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2],
                       "half": [(x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2]})
    spec = {"solids": solids, "holes": [], "ground_z0": 0.0}
    if doors_declared:
        spec["doors"] = {k: list(v) for k, v in DOORS_OF_TWIN.items()}
    return spec


def area_frame_doc() -> dict:
    """The out-of-area frame (``provenance.parse_area_frame``): the world frame is the frame (identity transform)."""
    x0, x1, y0, y1 = bounds()[:4]
    m = FRAME_MARGIN_M
    return {"frame_carla": {"x0": x0 - m, "x1": x1 + m, "y0": y0 - m, "y1": y1 + m},
            "carla_to_isaac": {"M": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], "t": [0.0, 0.0, 0.0]},
            "margin_m": 20.0, "note": "the stage smoke's fixture (mapnav_eval.sim.smoke_stage), not an area"}


def episode_row() -> dict:
    """The synthetic episode row (the start table's ``initial``, the truth dump's ``episode``): not an episode of the
    study."""
    return {"episode_id": EPISODE_ID, "area": AREA, "split": SPLIT, "fixture": FIXTURE,
            "start": dict(START), "goal": {"type": "point", "position": list(GOAL_XY), "radius_m": 0.5},
            "public": {"seed": SEED}, "ref_length_m": None, "ref_footprint_id": None, "ref_front_node": None}


def rung_doc(stage_sha256: str, root_sha256: str) -> dict:
    """The ``mapnav.world/1`` stage rung that pins the fixture's stage."""
    return {"schema": "mapnav.world/1", "rung": "W1", "summary": "the stage smoke's fixture (not an area of the study)",
            "layers": [], "events": [], "goal_may_be_unreachable": True,
            "stage": {"scene": SCENE, "area": AREA, "ladder": "construction", "rung": "s1",
                      "root_sha256": root_sha256, "stage_sha256": stage_sha256}}


def build(folder, *, doors_declared: bool = True) -> Fixture:
    """Write the fixture into ``folder`` (module docstring). ``doors_declared`` False: the twin declares no door (the
    stage is unchanged), the control a door check must fail on."""
    from ..provenance import file_sha256, stage_identity
    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    stage = write_stage(folder / STAGE_FILE)
    ident = stage_identity(stage)
    sha, root_sha = ident["stage_sha256"], file_sha256(stage)
    manifest = folder / "manifest.json"
    manifest.write_text(json.dumps({"isaac_stage": str(stage), "mapnav_scene": {
        "scene": SCENE, "family": FAMILY, "stage_sha256": sha, "root_sha256": root_sha,
        "prepared_by": "mapnav_eval.sim.smoke_stage.build"}}, indent=1) + "\n")
    rung = folder / "world_rung.json"
    rung.write_text(json.dumps(rung_doc(sha, root_sha), indent=1) + "\n")
    twin = folder / "box_world.json"
    twin.write_text(json.dumps(box_world_spec(doors_declared), indent=1) + "\n")
    frame = folder / "area_frame.json"
    frame.write_text(json.dumps(area_frame_doc(), indent=1) + "\n")
    row = episode_row()
    ep = folder / "episode.json"
    ep.write_text(json.dumps(row, indent=1) + "\n")
    return Fixture(folder, stage, manifest, rung, twin, frame, ep, sha, root_sha, row, doors_declared)


__all__ = ["AREA", "CYLINDER", "DOOR_2_ID", "DOOR_ID", "EPISODE_ID", "FAMILY", "FIXTURE", "Fixture", "GOAL_XY",
           "HIGH_STEP_M", "LOW_STEP_M", "ROOM_1", "ROOM_2", "SCENE", "SOLIDS", "START", "THIN_MESH", "area_frame_doc",
           "box_world_spec", "build", "episode_row", "room_diagonal_m", "rung_doc", "write_stage"]
