"""The point carrier in Isaac Sim: the stage, the cameras and PhysX's scene queries, with no robot in the simulator.

No robot asset is referenced, no articulation created and no policy file opened or hashed, and the physics engine never
steps during a trip: one settle step at load, before the self-checks, and after that PhysX only answers scene queries
on the static scene. The point's pose comes from the motion core (``carrier.py``), and the cameras are placed from it
directly.

The simulator is ``IsaacGo2Backend``'s, its renderer and spawn rays included. Its robot's parts are hooks that this body
leaves out (``_identify_policy``, ``_author_terrain_friction``, ``_start_robot``) or fills with its probe and with
taking the stage's paint out of the scene (``_author_robot``, ``paint.py``), and what of it read the Go2 reads the
point's pose here (state, cameras, ``overlaps``, ``describe``). Every physics edit still happens before the simulation
starts.

Self-checks refuse to serve before any episode:
- the PhysX ray, sweep and overlap queries are verified against the probe. The probe is a 1 m cube of triangles facing
  inward, the stage's kind of collider seen from behind, far above the scene, kept under the backend's root prim
  (``ROOT``), so that every harness query and the point's own world skip it;
- no query finds the paint it took out;
- in a world with barriers, each slab answers the point's own queries where it stands (``sim.barriers.self_check``);
- at the first reset, the ground under the start must register as a collider.
"""
from __future__ import annotations

import time
import hashlib
from typing import Dict, List, Optional, Sequence

import numpy as np

from mapnav_eval.sim.backend import TrueState
from mapnav_eval.sim.isaac.backend import PARK_XYZ, ROOT, IsaacGo2Backend

from .carrier import DOWN, LABEL, Carrier, CarrierError, CarrierParams, Pose, Surface, SweepHit, describe_params
from .evallog import EvalLog
from .paint import is_paint

PROBE_PATH = ROOT + "/CarrierProbe"      # under the root prim: navigation queries skip it
PROBE_XYZ = (0.0, 0.0, 600.0)            # free space above the scene
PROBE_HALF = (0.5, 0.5, 0.5)
# A box's faces over its corners (``boxworld.Solid.corners``), facing outward: -x, +x, -y, +y, -z, +z.
BOX_FACES = ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))
NO_ROBOT = "none in the simulator: an ideal point; no robot asset, articulation or policy is loaded"


class PhysxWorld:
    """The point's ``World`` over omni.physx's scene query; colliders under ``exclude_prefix`` skipped (None: none)."""

    def __init__(self, sq, carb, exclude_prefix: Optional[str] = ROOT):
        self.sq, self.carb, self.exclude = sq, carb, exclude_prefix

    def _excluded(self, path: str) -> bool:
        return self.exclude is not None and path.startswith(self.exclude)

    def ray_down(self, x: float, y: float, z_from: float, length: float) -> Optional[Surface]:
        best = []

        def cb(hit):
            path = str(getattr(hit, "collision", "") or "")
            if self._excluded(path) or float(getattr(hit, "distance", 1.0)) <= 1e-3:
                return True
            if not best or float(hit.position[2]) > best[0].z:
                best[:] = [Surface(float(hit.position[2]), abs(float(hit.normal[2])), path)]
            return True
        self.sq.raycast_all(self.carb.Float3(float(x), float(y), float(z_from)), self.carb.Float3(0.0, 0.0, -1.0),
                            float(length), cb, True)
        return best[0] if best else None

    def sweep_sphere(self, center: Sequence[float], radius: float, direction: Sequence[float],
                     distance: float) -> Optional[SweepHit]:
        hit = self.sq.sweep_sphere_closest(float(radius), self.carb.Float3(*(float(v) for v in center)),
                                           self.carb.Float3(*(float(v) for v in direction)), float(distance), True)
        if not hit["hit"]:
            return None
        path = str(hit.get("collision") or "")
        if self._excluded(path):
            return None
        normal = hit["normal"]
        return SweepHit(float(hit["distance"]), (float(normal[0]), float(normal[1]), float(normal[2])), path)

    def overlap_sphere(self, center: Sequence[float], radius: float) -> List[str]:
        found = []

        def cb(hit):
            path = str(getattr(hit, "collision", "") or getattr(hit, "rigid_body", "") or "")
            if path and not self._excluded(path):
                found.append(path)
            return True
        self.sq.overlap_sphere(float(radius), self.carb.Float3(*(float(v) for v in center)), cb, False)
        return sorted(set(found))


def author_mesh(stage, path: str, points: Sequence[Sequence[float]], faces: Sequence[Sequence[int]]):
    """Before physics starts: a triangle-mesh collider of these faces, as the stage's are."""
    from pxr import Gf, UsdGeom, UsdPhysics, Vt
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.GetPointsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*(float(v) for v in p)) for p in points]))
    mesh.GetFaceVertexCountsAttr().Set([len(f) for f in faces])
    mesh.GetFaceVertexIndicesAttr().Set([i for f in faces for i in f])
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).GetApproximationAttr().Set("none")
    return mesh


def scene_query_self_check(world: PhysxWorld, navigation: PhysxWorld, probe_path: str = PROBE_PATH,
                           probe_xyz: Sequence[float] = PROBE_XYZ) -> dict:
    """Verify the queries the point relies on against the probe: a 1 m cube in free space, defined before physics
    started and kept, whose faces all turn away from these queries. ``world`` sees it; ``navigation`` is the point's own
    world, which must not see it."""
    cx, cy, cz = (float(c) for c in probe_xyz)
    half = float(PROBE_HALF[0])
    if world.overlap_sphere((cx + 3.0, cy, cz), half):
        raise RuntimeError("carrier self-check: a sphere in free space beside the probe reports a collider")
    if probe_path not in world.overlap_sphere((cx, cy, cz + half), 0.1):
        raise RuntimeError("carrier self-check: overlap_sphere does not report a static collider it intersects")
    if (navigation.overlap_sphere((cx, cy, cz), 0.6) or navigation.ray_down(cx, cy, cz + 2.0, 3.0) is not None
            or navigation.sweep_sphere((cx, cy, cz + 2.0), 0.1, DOWN, 3.0) is not None):
        raise RuntimeError("carrier self-check: the carrier's navigation queries see the probe")
    top = world.ray_down(cx, cy, cz + 2.0, 3.0)
    if top is None or abs(top.z - (cz + half)) > 2e-3 or abs(top.normal_z - 1.0) > 1e-3:
        raise RuntimeError(f"carrier self-check: a downward ray finds {top} instead of the probe's top")
    radius, start = 0.1, cx + 2.0
    side = world.sweep_sphere((start, cy, cz), radius, (-1.0, 0.0, 0.0), 2.0)
    if (side is None or abs(side.distance - (start - cx - half - radius)) > 2e-3 or abs(side.normal[0]) < 0.99
            or side.collider != probe_path):
        raise RuntimeError(f"carrier self-check: a sphere swept at the probe's side finds {side}")
    if world.sweep_sphere((start, cy, cz), radius, (1.0, 0.0, 0.0), 2.0) is not None:
        raise RuntimeError("carrier self-check: a sphere swept away from the probe reports a contact")
    down = world.sweep_sphere((cx, cy, cz + 2.0), radius, DOWN, 3.0)
    if down is None or abs(down.distance - (2.0 - half - radius)) > 2e-3 or abs(down.normal[2]) < 0.99:
        raise RuntimeError(f"carrier self-check: a sphere swept down on the probe finds {down}")
    return {"probe_path": probe_path, "probe_xyz": [cx, cy, cz], "ray_top_z": top.z, "sweep_side_m": side.distance,
            "sweep_down_m": down.distance, "navigation_sees_probe": False, "ok": True}


def paint_self_check(world: PhysxWorld, sheets: Sequence[dict]) -> None:
    """No query finds the paint taken out: a ray from over each sheet's middle does not stop at it."""
    for sheet in sheets:
        x, y, z = sheet["at"]
        found = world.ray_down(x, y, z + 0.25, 0.5)
        if found is not None and found.collider == sheet["path"]:
            raise RuntimeError(f"carrier self-check: paint taken out still answers queries: {sheet['path']}")


class IsaacCarrierBackend(IsaacGo2Backend):
    # describe()["backend"]: the name the body that builds it declares (``backend_name``, sim.bodies), else this one,
    # the capsule's (fw-26). Records pair by it, so every carrier body reports its own.
    BACKEND_NAME = "isaac_capsule"

    def __init__(self, *, carrier: CarrierParams, log_path: Optional[str] = None, backend_name: Optional[str] = None,
                 **kwargs):
        if backend_name is not None:
            self.BACKEND_NAME = backend_name
        super().__init__(**kwargs)
        self._carrier_init(carrier, PhysxWorld(self._sq, self._carb, ROOT), log_path)
        self._settle_physics()
        check_world = PhysxWorld(self._sq, self._carb, None)
        self.scene_query_check = scene_query_self_check(check_world, self._cworld)
        paint_self_check(check_world, self._paint)
        if self.barriers is not None:            # each slab as the point's own queries meet it (sim.barriers)
            from mapnav_eval.sim.barriers import self_check as barriers_self_check
            self.barriers_check = barriers_self_check(self._cworld, self.barriers)
        self.carrier_log.note("carrier_ready", probe=self.probe, scene_query_check=self.scene_query_check,
                              paint=self.paint, paint_paths=sorted(sheet["path"] for sheet in self._paint),
                              barriers=self.barriers_check)

    def _carrier_init(self, params: CarrierParams, world, log_path: Optional[str]) -> None:
        self.carrier_params = params
        self._cworld = world
        self.carrier_log = EvalLog(log_path)
        self.carrier = Carrier(params, world, sink=self.carrier_log.carrier_record)
        self.carrier_log.pose_of = lambda: self.carrier.pose
        self._ground_checked = False
        self.scene_query_check = None

    # ------------------------------------------------------------------ the parent's robot hooks: no robot
    def _identify_policy(self) -> None:
        self.policy_sha256 = self.policy_path = None

    def _author_terrain_friction(self, stage, scene: str) -> None:
        """Nothing touches the ground here."""

    def _author_robot(self, stage) -> None:
        self.probe = self._define_probe()
        self._paint = self._take_out_paint(stage)
        paths = sorted(sheet["path"] for sheet in self._paint)
        self.paint = {"taken_out": len(paths), "sha256": hashlib.sha256("\n".join(paths).encode()).hexdigest()}

    def _start_robot(self) -> None:
        """No articulation and no policy."""

    # ------------------------------------------------------------------ Isaac primitives (small, for tests to fake)
    def _define_probe(self) -> dict:
        """Before physics starts: the probe, under the root prim (whose transform is the park position)."""
        from pxr import UsdGeom
        local = np.array(PROBE_XYZ, dtype=np.float64) - np.array(PARK_XYZ, dtype=np.float64)
        points = [local + np.array((sx, sy, sz)) * np.array(PROBE_HALF)
                  for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
        mesh = author_mesh(self.stage, PROBE_PATH, points, [tuple(reversed(face)) for face in BOX_FACES])
        UsdGeom.Imageable(mesh.GetPrim()).MakeInvisible()
        return {"path": PROBE_PATH, "world_xyz": list(PROBE_XYZ), "half": list(PROBE_HALF), "kept": True}

    def _take_out_paint(self, stage) -> List[dict]:
        """Before physics starts: every collider that is only paint (``paint.py``) stops being a collider, for every
        query this simulator asks. What it took out: each one's path and the middle of its sheet."""
        from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade
        found = []
        for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate)):
            if not (prim.IsA(UsdGeom.Mesh) and prim.HasAPI(UsdPhysics.CollisionAPI)):
                continue
            material = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
            names = (str(prim.GetPath()), str(material.GetPath()) if material else "")
            points = UsdGeom.Mesh(prim).GetPointsAttr().Get()
            if points is not None and is_paint(names, points):
                middle = np.asarray(points, dtype=np.float64).mean(axis=0)
                world = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                at = world.Transform(Gf.Vec3d(*(float(v) for v in middle)))
                found.append({"path": str(prim.GetPath()), "at": [float(at[0]), float(at[1]), float(at[2])]})
        for sheet in found:
            prim = stage.GetPrimAtPath(sheet["path"])
            while prim.IsInstanceProxy():                  # an instance's parts are not edited: its root stops being it
                root = prim
                while root.IsInstanceProxy():
                    root = root.GetParent()
                root.SetInstanceable(False)
                prim = stage.GetPrimAtPath(sheet["path"])
            UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Set(False)
        return found

    def _settle_physics(self) -> None:
        """The one physics step of this body, at load: the scene's colliders answer queries from here on."""
        self.app.update()
        self.sim.step(render=False)

    # ------------------------------------------------------------------ backend contract
    def reset(self, x: float, y: float, yaw_rad: float, z_ground: Optional[float] = None) -> None:
        zg = float(z_ground) if z_ground is not None else self._probe_ground(x, y)
        try:
            self.carrier.place(float(x), float(y), float(yaw_rad), zg)
        except CarrierError as exc:
            from mapnav_eval.episode_end import SpawnFailed
            raise SpawnFailed(f"point carrier: {exc.msg} (class-D infrastructure failure)",
                              {"carrier": exc.info}) from exc
        if not self._ground_checked:
            pose = self.carrier.pose
            if not self._cworld.overlap_sphere((pose.x, pose.y, pose.h), 0.1):
                raise RuntimeError("carrier self-check: the ground under the start does not register as a collider")
            self._ground_checked = True
        self._cmd = np.zeros(3)
        self._t = 0.0
        self.reset_info = {"z_ground": zg, "z_given": z_ground is not None}

    def step(self) -> None:
        t0 = time.time()
        self.carrier_log.t = self._t + self.control_dt
        self.carrier.step(float(self._cmd[0]), float(self._cmd[1]), float(self._cmd[2]), self.control_dt)
        self._t += self.control_dt
        self.timing["carrier_steps"] = self.timing.get("carrier_steps", 0) + 1
        self.timing["carrier_wall_s"] = self.timing.get("carrier_wall_s", 0.0) + time.time() - t0

    def true_state(self) -> TrueState:
        pose = self.carrier.pose
        base = self.carrier.base_position(pose)
        cam = next(iter(self._cams.values()))["cfg"]          # the rig's first camera (configured first)
        eye = base + self.carrier.rotation(pose) @ np.array([cam.forward_m, cam.left_m, cam.mount_up_m])
        gze = self._ground_z(eye[0], eye[1], eye[2] + 0.3)
        # The point stands at its height, level: its base height and attitude are so by construction.
        return TrueState(t=self._t, x=pose.x, y=pose.y, z=float(base[2]), yaw=pose.yaw, roll_deg=0.0, pitch_deg=0.0,
                         base_height_m=self.carrier_params.base_height_m,
                         camera_height_m=None if gze is None else float(eye[2] - gze))

    def _place_cameras(self, cameras) -> dict:
        """The cameras at their mount on the point's pose (world = local x base, row vectors)."""
        pose = self.carrier.pose
        if pose is None:
            return {}
        r = self.carrier.rotation(pose)
        mb = np.eye(4)
        mb[:3, :3] = r.T
        mb[3, :3] = self.carrier.base_position(pose)
        out = {}
        for name in cameras:
            c = self._cams[name]
            w = c["usd_local"] @ mb
            c["op"].Set(self._Gf.Matrix4d(*[float(v) for v in w.ravel()]))
            out[name] = w
        return out

    def _base_position(self):
        """The point's base position (the run lamp's anchor, ``IsaacGo2Backend._place_run_lamp``), None before it is
        placed."""
        pose = self.carrier.pose
        return None if pose is None else self.carrier.base_position(pose)

    def overlaps(self, radius: float = 0.06) -> List[str]:
        """Static colliders overlapping a sphere at the point's origin (an interpenetrating spawn)."""
        return self._overlaps_at(self.carrier.base_position(self.carrier.pose), radius)

    def move_refusal(self) -> Optional[dict]:
        """Why the point's last step refused its move, None when it did not (the walk's stop, ``BackendSim._walk``)."""
        return self.carrier.refusal

    def snapshot(self) -> Dict:
        return {"pose": self.carrier.pose.as_dict()}

    def restore(self, snap: Dict) -> None:
        self.carrier.restore(Pose(**snap["pose"]))

    def describe(self) -> dict:
        check = self.scene_query_check
        return self._describe_simulator() | {
            "robot": NO_ROBOT, "policy_sha256": None,
            "legged_policy": {"loaded": False, "used_for_locomotion": False},
            "locomotion": describe_params(self.carrier_params) | {
                "stats": dict(self.carrier.stats), "paint": self.paint,
                "scene_query_check": None if check is None else {"ok": check["ok"]}}}

    def loaded_identity(self) -> dict:
        return super().loaded_identity() | {"locomotion": "idealized_carrier", "label": LABEL,
                                            "carrier_params_sha256": self.carrier_params.sha256()}

    def close(self) -> None:
        self.carrier_log.close()
        super().close()
