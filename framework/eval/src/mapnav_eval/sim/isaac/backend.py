"""Isaac Sim 5.1 backend: the Unitree Go2 (NVIDIA's Isaac Lab asset) under the locomotion policy model_2298 in a
transplanted CARLA area stage. Runs ONLY inside the Isaac Sim 5.1 env (its python is ``MAPNAV_ISAAC_PYTHON``).

Adapted from the reference runner ``stage6_robot/go2_walk.py`` of the CARLA-to-Isaac transfer (its verbatim copy and
origin note are in git history: ``git show ac092f9:harness/third_party/isaac_transplant_ref/ORIGIN.md``): the same
physics (200 Hz) and policy (50 Hz) rates, the same observation (48 values + the 187-ray height scan), the same Isaac
Lab DC motor model applied as joint efforts, the same contact setting (terrain 1.0 x robot 0.8/0.6, multiply), the same
eye mount (0.345 m ahead of the trunk origin, level).
What is new: the robot is driven by a velocity COMMAND that the harness executor sets every control step, it can be
reset/teleported to any pose, and cameras are rendered on demand (RGB + distance_to_image_plane) through per-camera
render products that are enabled only while they are read. A capture that returns a picture is read only once the
renderer has settled (``RENDER_SETTLE`` updates after its products were enabled, decision fw-69).

Locomotion stack disclosure: the policy's height scan is the low-level controller's own terrain sensor. It is
computed inside ``_policy_step`` and never stored, returned or logged; nothing on the navigation API can reach it.

A scene manifest may name ``mdl_search_paths``: folders the renderer also searches for the MDL modules its stage's
materials import (a GRScenes stage's materials import modules of the release's Materials folder, which the publisher
asks to have on the MDL search path). The app starts with them (``start_app``) and ``describe`` reports them.
A scene manifest may name ``render_settings``: renderer settings its cameras need beyond the harness's own
(``ROBOT_RENDER_SETTINGS``), a flat map of ``/rtx/`` setting paths to plain values (an NVIDIA environment's ambient
light, which its publisher sets in a root layer that the harness's stage only references:
``scenes.isaac_envs.RENDER_SETTINGS``). They are set after the harness's own (``scene_render_settings``, checked before
the app starts) and ``describe`` reports them.
A scene manifest may name ``run_lights``: lights the run adds to the stage (``sim.run_lights``; no scene source
declares any today, a per-run light condition is to use it): checked before the app starts, added to the session layer
once the stage is open, a light that follows the robot moved to the base before every render (``render_many``), and
``describe`` and ``loaded_identity`` report them (``run_lights``, ``run_lights_sha256``). A manifest that names none
gets none, and nothing of this backend's calls or records changes for it.
A run may name a weather rung (``weather``, a ``sim.weather.WeatherRung``: the server's ``--weather FILE``): checked
before the app starts (the scene source's ``own_sky_lights``; refused beside ``run_lights``), composed in the session layer
after the stage opens and before the first render (``_compose_weather``), its lamp moved with the base, its exposure set
and read back; ``describe`` (``weather``) and ``loaded_identity`` (``weather_sha256``) report it. Without one nothing
of this backend's calls or records changes. ``read_render_settings`` reads back the renderer settings of this session, and ``stage_lights`` counts the composed stage's own lights (the scene probe reports both).
A run's world may stand barriers (``barriers``, a ``sim.world.WorldBarriers``: the server passes its world rung's block):
each slab authored as a triangle-mesh collider in the session layer after the weather and before the robot and before
physics starts (``sim.barriers.author``), outside the robot's root; ``describe`` (``barriers``) and ``loaded_identity``
(``barriers_sha256``) report them, and a carrier body checks each against PhysX's queries once physics has stepped
(``sim.barriers.self_check``). Without them nothing of this backend's calls or records changes.

The simulator (the app, the stage, the cameras, the scene queries) is the same for every body built on this class; the
robot's parts are hooks (``_identify_policy``, ``_author_terrain_friction``, ``_author_robot``, ``_start_robot``), which
a body without a robot leaves out (``carrier/isaac_backend.py``).
"""
from __future__ import annotations

import json
import math
import os
import time
from typing import Dict, List, Optional, Sequence

import numpy as np

from ...paths import POLICY_NOT_IN_RELEASE
from ...provenance import file_sha256
from ..backend import RawImage, TrueState
from ..camera import extrinsics_from_config, intrinsics_from_usd, usd_camera_attrs, usd_local_transform
from ..params import CameraConfig, RobotConfig
from .. import barriers as _barriers
from .. import run_lights as _run_lights
from .. import weather as _weather

BASE_Z0 = 0.40                                   # spawn height of the trunk above the ground (UNITREE_GO2_CFG init state)
KP, KD, SAT, TAU_MAX, VMAX = 25.0, 0.5, 23.5, 23.5, 30.0
ACTION_SCALE = 0.25
_gx, _gy = np.meshgrid(np.arange(-0.8, 0.8 + 1e-9, 0.1), np.arange(-0.5, 0.5 + 1e-9, 0.1), indexing="xy")
SCAN_XY = np.stack([_gx.ravel(), _gy.ravel()], 1)          # 187 x 2, Isaac Lab GridPatternCfg(resolution=0.1, size=[1.6, 1.0])
SCAN_OFFSET, SCAN_START_ABOVE_BASE_M = 0.5, 1.0
ROBOT_RENDER_SETTINGS = {"/rtx/post/histogram/enabled": True, "/rtx/post/motionblur/enabled": False}
# Renderer updates before a capture that returns a PICTURE is read (decision fw-69, 19 Dec 2026). A camera's render
# product is enabled only while it is read, and the real-time ray tracer then builds its picture anew: the denoised
# light, DLSS and the auto exposure need many updates. Read at the first frame of the right pose, as every capture was
# until fw-69 (3 to 5 updates), a picture of a GRScenes home lay 13 to 40 of 255 from the settled one, with up to 67 %
# of its pixels off by more than 24, and one of an outdoor area 7 to 15; two runs of one trip, the same walk to the
# millimetre, differed by 11 on average (20 in the worst picture). After 32 updates a look lies about 1 from the
# settled one indoors and 2 to 3 outdoors, close to what two settled captures differ by (0.7 to 1.5 and 1.6 to 1.8),
# and two runs of one trip differ by 0.7 (1.1 between two sites). A run's first looks are the exception: the renderer
# starts cold and its light keeps moving for some hundred updates of the run, so a look in that time lies 2 to 5 from
# where it ends (the first, at 32 updates, 2.5 to 4.7); runs that make the same captures agree on those looks all the
# same, and so do sites. Measured on 19 Dec 2026, by numbers only (docs/KNOWN_GAPS.md,
# "Camera pictures"). A capture that returns no picture (the walk's safety check reads depth alone, many times a
# metre) keeps ``render_warmup``: depth has no memory (read after 3 updates it equals the settled depth but for
# single edge pixels).
RENDER_SETTLE = 32
# The renderer settings read back for the scene probe's report (``read_render_settings``) beside every key the harness
# and the scene set: the auto exposure's. Kit's RTX auto exposure ships clamped (useExposureClamping true, minEV 50, by
# the BIM-USD corpus's maintainer), black interior frames once came from that clamp, and a session once dropped a
# histogram setting it was given: so they are read where the pictures are made. Read only, never set here.
READ_BACK_SETTINGS = ("/rtx/post/histogram/enabled", "/rtx/post/histogram/useExposureClamping",
                      "/rtx/post/histogram/minEV", "/rtx/post/histogram/maxEV",
                      # and those the corpus's protocol reads
                      "/rtx/post/histogram/whiteScale", "/rtx/post/histogram/tau", "/rtx/post/tonemap/op",
                      "/rtx/post/tonemap/filmIso", "/rtx/post/tonemap/cameraShutter", "/rtx/post/tonemap/fNumber",
                      "/rtx/post/tonemap/whitepoint")


def scene_render_settings(manifest: dict) -> Dict[str, object]:
    """A scene manifest's ``render_settings`` (none: empty), checked: a map of ``/rtx/`` setting paths to plain values
    (true or false, a number); anything else is refused before the app starts."""
    got = manifest.get("render_settings") or {}
    if not isinstance(got, dict) or not all(
            isinstance(k, str) and k.startswith("/rtx/") and isinstance(v, (bool, int, float)) for k, v in got.items()):
        raise ValueError(f"refused: the scene manifest's render_settings is not a map of /rtx/ setting paths to plain "
                         f"values: {str(got)[:200]}")
    return dict(sorted(got.items()))


# Physics settings, set right after the SimulationApp starts and BEFORE the stage opens, then read back: a read-back
# that differs refuses the server (``apply_physics_settings``); what was read back goes into the description
# (``physics_settings``) and so into run.json. A default for the owner's review (round 2, package I; docs/DECISIONS.md
# "Pending review"), on for every body.
# - /physics/collisionApproximateCylinders: Cylinder colliders are cooked as convex meshes, not PhysX's custom-geometry
#   cylinders. Source: the corpus agent, from values of another site's set-up (10 Nov 2026, to be held to our own run): with custom-geometry
#   cylinders PhysX can hang forever inside world.step(), holding the GIL, when a robot's UsdGeom.Cylinder collider
#   comes 10 to 40 mm from certain exact BIM triangle meshes of very thin triangles (pipe and fitting meshes, a stair's
#   1 to 4 mm bullnose strips); with this bool set by carb.settings set_bool right after SimulationApp(...) and before
#   the stage opened, read back and logged, its walk harness never froze (3 of 3), and its scene that froze at step 0
#   ran 300 steps, 6 of 6 variants clean. Not tested by it: the command-line or kit-file route, or setting it after a
#   stage is open; it has no small repro (toy stages did not hang). The setting is GLOBAL: it also approximates every
#   static Cylinder collider of a stage (a floor's pipes and columns), not only a robot's; Cone colliders (a few to 42
#   per BIM floor, by its count) it does not cover. The shape change, by its measurement: r 0.03 m, h 0.30 m is cooked
#   as an inscribed 30-sided prism (largest radial deviation 0.164 mm, the caps exact); if n stays 30 at larger radii,
#   about 0.55 % of the radius inward (2.7 mm at 0.5 m). Our own truth cuts round shapes into 32 sides drawn AROUND the
#   circle (``stage_truth.geometry.ROUND_SIDES``: at most 0.48 % of the radius outward), so truth and physics may
#   disagree on a static cylinder by about 1 % of its radius, truth on the safe side. Not measured by us until the
#   stage smoke's GPU run reports the cooked collider (``describe()["round_colliders"]["cooked"]``).
PHYSICS_SETTINGS = {"/physics/collisionApproximateCylinders": True}
ROOT = "/World/Go2Root"
CAM_ROOT = "/World/Go2Cams"
PARK_XYZ = (0.0, 0.0, 500.0)                     # where the robot waits before the first reset (free space)

_APP = None
_APP_MDL: tuple = ()                             # the MDL search paths the app was started with
_APP_RENDERER: dict = {}                         # how the app's renderer came up (``wait_for_renderer``'s record)
MDL_SEARCH_PATHS_SETTING = "/renderer/mdl/searchPaths/custom"     # Kit's own: ';'-separated folders

# The renderer is attached BEFORE a stage opens (docs/DECISIONS.md fw-67). Isaac Sim's own start waits for its viewport
# for at most 60 frames (``SimulationApp._wait_for_viewport``, MAX_FRAMES; 1.3 s on a fast CPU) and swallows the
# timeout (one Info line, "Timeout waiting for viewport"). Where the RTX engine attaches later than that, a stage
# opened right after ``SimulationApp(...)`` is drawn WITHOUT its instanced geometry for the whole run, while physics
# still has every collider: measured on 19 Dec 2026 at the lab site (the engine attached 5.4 s after the wait began;
# isaac_envs:office was drawn as its floor under the sky: no wall, ceiling or furniture, in RGB and in depth, so the
# executor's corridor check saw free space through walls), with the same stage files, the same loaded identity and no
# warning. On desktop1 and desktop2 the engine attached 0.4 s and 0.7 s after the wait began, inside Isaac's 60 frames. So
# this module waits in seconds, not in frames, until the active viewport has delivered a frame (``frame_info`` has a
# ``viewport_handle``: the engine is attached to the stage's context), then a few frames more as Isaac does, and only
# then lets a stage open; ``describe()["timing"]`` carries the wait; an app whose renderer does not come up within
# RENDERER_WAIT_S, or that has no viewport to ask, refuses the server (``RendererNotReady``).
RENDERER_WAIT_S = 900.0                          # the longest wait for the renderer's first frame, in seconds
RENDERER_SETTLE_FRAMES = 10                      # app updates after the first frame (Isaac's own DOCKING_FRAMES)
RENDERER_SIGNAL = "the active viewport's frame_info carries a viewport_handle"


class RendererNotReady(RuntimeError):
    """The app's renderer did not come up (``wait_for_renderer``): the server does not go on to open a stage."""


def _active_viewport():
    """Kit's active viewport (the one ``SimulationApp`` itself waits for), or None."""
    from omni.kit.viewport.utility import get_active_viewport
    return get_active_viewport()


def wait_for_renderer(app, limit_s: Optional[float] = None, settle_frames: Optional[int] = None,
                      now=None, sleep=None) -> dict:
    """Update ``app`` until its active viewport has delivered a frame, at most ``limit_s`` seconds (none:
    RENDERER_WAIT_S), then ``settle_frames`` updates more (none: RENDERER_SETTLE_FRAMES). Returns the record
    {ready, waited_s, frames, limit_s, signal}; raises ``RendererNotReady`` when there is no viewport to ask or the
    frame does not come in time."""
    limit_s = RENDERER_WAIT_S if limit_s is None else float(limit_s)
    settle_frames = RENDERER_SETTLE_FRAMES if settle_frames is None else int(settle_frames)
    now, sleep = now or time.monotonic, sleep or time.sleep
    viewport = _active_viewport()
    if viewport is None:
        raise RendererNotReady("refused: the Isaac app has no active viewport, so the server cannot tell that the "
                               "renderer is attached before a stage opens (fw-67)")
    t0, frames = now(), 0
    while (viewport.frame_info or {}).get("viewport_handle", None) is None:
        if now() - t0 > limit_s:
            raise RendererNotReady(f"refused: the renderer delivered no frame within {limit_s:g} s of the app's start "
                                   f"({frames} app updates): no stage is opened on an app whose renderer is not "
                                   f"attached (fw-67)")
        app.update()
        sleep(0.02)                              # as Isaac's own wait: fewer frames until the first one is rendered
        frames += 1
    for _ in range(settle_frames):
        app.update()
    return {"ready": True, "waited_s": round(now() - t0, 3), "frames": frames, "limit_s": limit_s,
            "signal": RENDERER_SIGNAL}


def start_app(headless: bool = True, renderer: str = "RaytracedLighting", width: int = 1280, height: int = 720,
              mdl_search_paths: Sequence[str] = ()):
    """Create the SimulationApp (once per process). Same settings as the reference runner's
    lib/isaac_common.start_app, and the renderer's custom MDL search paths when a stage needs them (none: Kit's
    launch as before). A second call asking for other paths is refused: the renderer reads them only at start.
    The app is handed out only once its renderer is attached (``wait_for_renderer``, fw-67): what it measured is
    ``renderer_record()``."""
    global _APP, _APP_MDL, _APP_RENDERER
    paths = tuple(str(p) for p in mdl_search_paths)
    if _APP is None:
        # The owner accepted NVIDIA's Omniverse License Agreement (params.USER_DECISIONS["omniverse_eula"]).
        os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
        from isaacsim import SimulationApp
        config = {"headless": headless, "renderer": renderer, "width": width, "height": height, "anti_aliasing": 3}
        if paths:
            config["extra_args"] = [f"--{MDL_SEARCH_PATHS_SETTING}={';'.join(paths)}"]
        app = SimulationApp(config)
        record = wait_for_renderer(app)          # before anything opens a stage on this app
        _APP, _APP_MDL, _APP_RENDERER = app, paths, record
        print(f"[mapnav_eval.sim.isaac] the renderer delivered its first frame {record['waited_s']} s and "
              f"{record['frames']} app updates after SimulationApp returned", flush=True)
    elif paths != _APP_MDL:
        raise RuntimeError(f"the Isaac app of this process started with the MDL search paths {list(_APP_MDL)}, not "
                           f"{list(paths)} (the renderer reads them only at start)")
    return _APP


def renderer_record() -> dict:
    """How the renderer of this process's app came up (``wait_for_renderer``'s record; empty before ``start_app``)."""
    return dict(_APP_RENDERER)


class PhysicsSettingsRefused(RuntimeError):
    """A physics setting read back other than it was set (``apply_physics_settings``): the server does not go on."""


def apply_physics_settings(settings, table=None) -> dict:
    """Set each of ``table`` (default ``PHYSICS_SETTINGS``) on carb's ``settings`` (a bool by ``set_bool``, anything
    else by ``set``), read each back with ``get`` and return what was read back; ``PhysicsSettingsRefused`` when any
    read-back is not what was set (a bool must read back as that bool). Called before the stage opens."""
    table = PHYSICS_SETTINGS if table is None else table
    got = {}
    for key, value in table.items():
        if isinstance(value, bool):
            settings.set_bool(key, value)
        else:
            settings.set(key, value)
        back = settings.get(key)
        if back is not value and not (not isinstance(value, bool) and back == value):
            raise PhysicsSettingsRefused(f"physics setting {key}: set {value!r}, read back {back!r}; the server does "
                                         "not go on (PHYSICS_SETTINGS must hold before the stage opens)")
        got[key] = back
    return got


def cooked_vertex_counts(paths, limit: int = 10) -> dict:
    """The cooked convex collider's vertex count of each listed prim (at most ``limit``), as PhysX's cooking interface
    reports it, if this Isaac's API gives it: {path: count | None, "why": what the API did not give}. Never raises."""
    out: dict = {}
    try:
        from omni.physx import get_physx_cooking_interface
        cooking = get_physx_cooking_interface()
    except Exception as exc:  # noqa: BLE001 - an API this Isaac lacks: said so, never fatal
        return {"why": f"no cooking interface: {type(exc).__name__}: {exc}"}
    for path in list(paths)[:limit]:
        try:
            data = cooking.get_convex_mesh_data(str(path), 0)
            verts = (data or {}).get("vertices") if isinstance(data, dict) else None
            out[str(path)] = None if verts is None else len(verts)
        except Exception as exc:  # noqa: BLE001
            out[str(path)] = None
            out["why"] = f"get_convex_mesh_data: {type(exc).__name__}: {exc}"
    return out


def round_colliders(stage, robot_root: Optional[str] = None, examples: int = 50) -> dict:
    """The Cylinder, Cone and Capsule prims of a composed stage that hold an enabled ``UsdPhysics.CollisionAPI``
    (instance proxies included, inactive prims not composed), the stage's and the robot's (paths under ``robot_root``)
    apart: per side and type their count and up to ``examples`` paths (``listed_all`` False when more). PhysX's
    ``/physics/collisionApproximateCylinders`` cooks Cylinder colliders as convex meshes; Cones it does not cover."""
    from pxr import Usd, UsdPhysics
    pred = Usd.TraverseInstanceProxies(Usd.PrimIsActive & Usd.PrimIsDefined & Usd.PrimIsLoaded & ~Usd.PrimIsAbstract)
    kinds = ("Cylinder", "Cone", "Capsule")
    found: Dict[str, Dict[str, List[str]]] = {side: {k: [] for k in kinds} for side in ("stage", "robot")}
    for prim in stage.Traverse(pred):
        kind = prim.GetTypeName()
        if kind not in kinds or not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        if UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:
            continue
        path = str(prim.GetPath())
        robot = robot_root is not None and (path == robot_root or path.startswith(robot_root.rstrip("/") + "/"))
        found["robot" if robot else "stage"][kind].append(path)
    return {side: {kind: {"count": len(paths), "paths": sorted(paths)[:examples], "listed_all": len(paths) <= examples}
                   for kind, paths in by_kind.items()} for side, by_kind in found.items()}


def stand_angle(joint: str) -> float:
    leg, part = joint.split("_")[0], joint.split("_")[1]
    if part == "hip":
        return 0.1 if leg[1] == "L" else -0.1
    if part == "thigh":
        return 0.8 if leg[0] == "F" else 1.0
    return -1.5


def quat_to_R(q) -> np.ndarray:
    """(w, x, y, z) -> body-to-world rotation matrix."""
    w, x, y, z = [float(c) for c in q]
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def load_policy(path: str):
    """rsl_rl ActorCritic checkpoint -> actor MLP (ELU between layers) + optional observation normaliser (as in the
    reference runner; tensors only, no pickled code)."""
    if not path or not os.path.isfile(path):
        raise RuntimeError(POLICY_NOT_IN_RELEASE)
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=True)
    sd = ck.get("model_state_dict", ck)
    idx = sorted({int(k.split(".")[1]) for k in sd if k.startswith("actor.") and k.endswith(".weight")})
    layers, dims = [], []
    for n, i in enumerate(idx):
        w, b = sd["actor.%d.weight" % i], sd["actor.%d.bias" % i]
        lin = torch.nn.Linear(w.shape[1], w.shape[0])
        lin.weight.data.copy_(w)
        lin.bias.data.copy_(b)
        layers.append(lin)
        dims.append(tuple(w.shape))
        if n < len(idx) - 1:
            layers.append(torch.nn.ELU())
    actor = torch.nn.Sequential(*layers).eval()
    norm = None
    for pre in ("actor_obs_normalizer.", "obs_normalizer."):
        if pre + "_mean" in sd:
            norm = (sd[pre + "_mean"].numpy().reshape(-1), sd[pre + "_std"].numpy().reshape(-1))
    if norm is None and isinstance(ck.get("obs_norm_state_dict"), dict) and "_mean" in ck["obs_norm_state_dict"]:
        o = ck["obs_norm_state_dict"]
        norm = (o["_mean"].numpy().reshape(-1), o["_std"].numpy().reshape(-1))
    info = {"path": path, "iter": ck.get("iter"), "actor_layers": dims, "obs_dim": int(dims[0][1]),
            "normaliser": norm is not None}

    def act(obs):
        x = obs if norm is None else (obs - norm[0]) / (norm[1] + 1e-2)
        with torch.no_grad():
            return actor(torch.as_tensor(x, dtype=torch.float32)[None])[0].numpy().astype(np.float64)
    return act, info


class CaptureStale(RuntimeError):
    """A camera's delivered frame was still not rendered at its current pose after ``max_render_updates``
    renderer updates (never seen in the measurements: the frame arrives two updates late). Nothing is returned."""


class IsaacGo2Backend:
    BACKEND_NAME = "isaac_go2"                   # describe()["backend"]; the bodies registry names it (sim.bodies)

    def __init__(self, area_manifest: str, robot: Optional[RobotConfig] = None, cameras: Sequence[CameraConfig] = (),
                 headless: bool = True, render_warmup: int = 3, settle_on_reset_s: float = 1.5,
                 max_render_updates: int = 30, sensors: Sequence = (), weather=None, barriers=None,
                 render_settle: int = RENDER_SETTLE):
        rc = robot or RobotConfig()
        self.rc = rc
        # each rig camera's data types beyond rgb and depth (``sim.sensors``): their annotators are attached when the
        # camera is made (``configure_camera``), so the render batch is the same all episode
        self._extra_types = {s.id: tuple(c for c in s.channels if c not in ("rgb", "depth"))
                             for s in sensors if s.kind == "camera"}
        self._identify_policy()
        self.render_warmup = int(render_warmup)
        self.render_settle = int(render_settle)          # updates before a capture with a picture is read (fw-69)
        self.max_render_updates = int(max_render_updates)
        self.settle_on_reset_s = float(settle_on_reset_s)
        self.control_dt = rc.physics_dt * rc.decimation
        t0 = time.time()
        self.manifest_path = os.path.abspath(area_manifest)
        man = json.load(open(self.manifest_path))
        self.mdl_search_paths = [str(p) for p in man.get("mdl_search_paths") or []]
        self.scene_render_settings = scene_render_settings(man)
        self.run_lights = _run_lights.scene_run_lights(man)        # checked before the app starts; none: []
        self.run_lights_sha256 = _run_lights.run_lights_sha256(self.run_lights)
        self._run_follow, self.run_light_prims = [], {}
        self.barriers = barriers                                   # a sim.world.WorldBarriers, or None (none stand)
        self.barriers_authored, self.barriers_check = None, None
        self.weather = weather                                     # a sim.weather.WeatherRung, or None (today's light)
        if weather is not None:                                    # checked before the app starts
            self.own_sky_lights = _weather.scene_own_sky_lights(man)
            if self.run_lights:
                raise _weather.WeatherRefused(
                    "refused: the scene manifest names run_lights and the run a weather condition: two sources of "
                    "the run's light (the condition brings its own robot lamp)")
        self.app = start_app(headless=headless, mdl_search_paths=self.mdl_search_paths)
        import carb
        import omni.kit.app
        import omni.replicator.core as rep
        import omni.usd
        from isaacsim.core.api import SimulationContext
        from isaacsim.core.utils.stage import is_stage_loading
        from omni.physx import get_physx_scene_query_interface
        from pxr import Gf, Usd, UsdGeom, UsdPhysics
        self._carb, self._rep, self._Gf, self._UsdGeom = carb, rep, Gf, UsdGeom
        self.kit_build = omni.kit.app.get_app().get_build_version()
        self.app_start_s = round(time.time() - t0, 1)
        # before the stage opens (PHYSICS_SETTINGS): set, read back, recorded; a read-back that differs refuses
        self.physics_settings = apply_physics_settings(carb.settings.get_settings())

        self.stage_path = man["isaac_stage"]
        t1 = time.time()
        ctx = omni.usd.get_context()
        ctx.open_stage(self.stage_path)
        for _ in range(5):
            self.app.update()
        while is_stage_loading():
            self.app.update()
        stage = ctx.get_stage()
        self.stage = stage
        used = [getattr(lyr, "realPath", "") for lyr in stage.GetUsedLayers()]
        from ...provenance import loaded_identity as _loaded
        self._loaded_identity = _loaded(self.stage_path, self.policy_sha256, used_layers=used,
                                        policy_path=self.policy_path,
                                        computed_from="the files this server opened, hashed at load")
        if self.run_lights_sha256 is not None:                   # what the run adds to the stage is the run's scene
            self._loaded_identity["run_lights_sha256"] = self.run_lights_sha256
        if weather is not None:                                  # and so is the weather it composes (sim.weather)
            self._loaded_identity["weather_sha256"] = weather.sha256
        if barriers is not None:                                 # and so are the world's barriers (sim.barriers)
            self._loaded_identity["barriers_sha256"] = barriers.sha256
        stage.SetEditTarget(Usd.EditTarget(stage.GetSessionLayer()))      # nothing is saved to the area stage
        from ..physics_scene import ensure as _physics_scene     # the stage's own, else a session-layer one (P26)
        self.physics_scene = _physics_scene(stage)
        scene = self.physics_scene["path"]
        self._author_terrain_friction(stage, scene)
        for k, v in ROBOT_RENDER_SETTINGS.items():
            carb.settings.get_settings().set(k, v)
        for k, v in self.scene_render_settings.items():           # the scene's own, after the harness's
            carb.settings.get_settings().set(k, v)
        if self.run_lights:                                        # the scene's run lights (session layer, sim.run_lights)
            authored = _run_lights.author(stage, self.run_lights)
            self._run_follow, self.run_light_prims = authored["follow"], authored["prims"]
        if weather is not None:                                    # the run's condition (session layer, sim.weather)
            self._compose_weather(stage)
        if barriers is not None:                                   # the world's slabs (session layer, sim.barriers)
            self.barriers_authored = _barriers.author(stage, barriers)
        root = UsdGeom.Xform.Define(stage, ROOT)
        root.AddTranslateOp().Set(Gf.Vec3d(*PARK_XYZ))
        self._author_robot(stage)
        self.round_colliders = round_colliders(stage, robot_root=ROOT)   # on the loaded stage, the robot's apart
        self._cams: Dict[str, dict] = {}
        for cfg in cameras:
            self.configure_camera(cfg)
        self.stage_setup_s = round(time.time() - t1, 1)

        self.sim = SimulationContext(physics_dt=rc.physics_dt, rendering_dt=rc.physics_dt * rc.decimation,
                                     stage_units_in_meters=1.0, physics_prim_path=scene)
        self.sim.initialize_physics()
        self.sim.play()
        self._sq = get_physx_scene_query_interface()
        self._cmd = np.zeros(3)
        self._t = 0.0
        self._nstep = 0
        self._state_cache = None
        self.timing = {"app_start_s": self.app_start_s, "stage_setup_s": self.stage_setup_s,
                       "renders": 0, "render_wall_s": 0.0}
        waited = renderer_record()                               # fw-67: the renderer was attached before the stage
        if waited:
            self.timing["renderer_wait_s"], self.timing["renderer_wait_frames"] = waited["waited_s"], waited["frames"]
        self._start_robot()

    # ================================================================== the robot (a body without one leaves these out)
    def _identify_policy(self) -> None:
        """Before anything starts: the walking policy's file, hashed and checked against its pin."""
        rc = self.rc
        try:
            sha = file_sha256(rc.policy_path)
        except (TypeError, OSError):
            raise RuntimeError(POLICY_NOT_IN_RELEASE) from None
        if rc.policy_sha256 and sha != rc.policy_sha256:
            raise RuntimeError(f"policy sha256 mismatch: {sha} != {rc.policy_sha256}")
        self.policy_sha256, self.policy_path = sha, rc.policy_path

    def _author_terrain_friction(self, stage, scene: str) -> None:
        """The ground's contact setting (session layer), bound to the physics scene."""
        from pxr import PhysxSchema, UsdPhysics, UsdShade
        rc = self.rc
        if rc.terrain_friction is not None:
            mat = UsdShade.Material.Define(stage, "/World/PhysicsMaterials/default")
            mapi = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
            mapi.CreateStaticFrictionAttr(float(rc.terrain_friction))
            mapi.CreateDynamicFrictionAttr(float(rc.terrain_friction))
            mapi.CreateRestitutionAttr(0.0)
            px = PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim())
            px.CreateFrictionCombineModeAttr("multiply")
            px.CreateRestitutionCombineModeAttr("multiply")
            UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(scene)).Bind(
                mat, UsdShade.Tokens.weakerThanDescendants, "physics")

    def _author_robot(self, stage) -> None:
        """Before physics starts (session layer): the Go2's reference, its contact setting, drives and solver."""
        from pxr import PhysxSchema, Usd, UsdPhysics, UsdShade
        from ..assets import resolve_go2_asset
        rc = self.rc
        go2_path, self.go2_asset = resolve_go2_asset(rc)       # the local copy (owner decision Q14)
        robot = stage.DefinePrim(ROOT + "/go2")
        robot.GetReferences().AddReference(go2_path)
        for _ in range(5):
            self.app.update()
        if rc.robot_friction:
            fs, fd = [float(c) for c in rc.robot_friction]
            rmat = UsdShade.Material.Define(stage, "/World/PhysicsMaterials/go2")
            rapi = UsdPhysics.MaterialAPI.Apply(rmat.GetPrim())
            rapi.CreateStaticFrictionAttr(fs)
            rapi.CreateDynamicFrictionAttr(fd)
            rapi.CreateRestitutionAttr(0.0)
            rpx = PhysxSchema.PhysxMaterialAPI.Apply(rmat.GetPrim())
            rpx.CreateFrictionCombineModeAttr("multiply")
            rpx.CreateRestitutionCombineModeAttr("multiply")
            UsdShade.MaterialBindingAPI.Apply(robot).Bind(rmat, UsdShade.Tokens.strongerThanDescendants, "physics")
        for p in Usd.PrimRange(robot):
            nm = p.GetName().split("_")
            if p.IsA(UsdPhysics.RevoluteJoint) and nm[-1] == "joint" and len(nm) == 3 and nm[1] in ("hip", "thigh", "calf"):
                d = UsdPhysics.DriveAPI.Apply(p, "angular")                 # explicit actuators: no PhysX PD
                d.CreateStiffnessAttr(0.0)
                d.CreateDampingAttr(0.0)
                js = PhysxSchema.JointStateAPI.Apply(p, "angular")
                js.CreatePositionAttr(math.degrees(stand_angle(p.GetName())))
                js.CreateVelocityAttr(0.0)
        ar = next((p for p in Usd.PrimRange(robot) if p.HasAPI(UsdPhysics.ArticulationRootAPI)), None)
        if ar is None:
            raise RuntimeError("Go2 asset did not load (no articulation root): NVIDIA's asset server read failed? retry")
        pa = PhysxSchema.PhysxArticulationAPI.Apply(ar)
        pa.CreateSolverPositionIterationCountAttr(4)
        pa.CreateSolverVelocityIterationCountAttr(0)
        pa.CreateEnabledSelfCollisionsAttr(False)
        base = next(p for p in Usd.PrimRange(robot) if p.GetName() == "base")
        self.base_path = str(base.GetPath())
        self._articulation_path = str(ar.GetPath())

    def _start_robot(self) -> None:
        """Once physics started: the articulation, its joints and mass, and the walking policy."""
        from isaacsim.core.prims import SingleArticulation
        self.go2 = SingleArticulation(prim_path=self._articulation_path, name="go2")
        self.go2.initialize()
        self.names = list(self.go2.dof_names)
        self.q0 = np.array([stand_angle(n) for n in self.names])
        av = self.go2._articulation_view
        av.set_gains(kps=np.zeros((1, len(self.names))), kds=np.zeros((1, len(self.names))))
        self.mass_kg = round(float(np.sum(av.get_body_masses())), 2)
        self._act, self.policy_info = load_policy(self.rc.policy_path)
        n_scan = len(SCAN_XY)
        if self.policy_info["obs_dim"] not in (48, 48 + n_scan):
            raise RuntimeError(f"unexpected policy input size {self.policy_info['obs_dim']}")
        self._use_scan = self.policy_info["obs_dim"] == 48 + n_scan
        self._g = np.array([0.0, 0.0, -1.0])
        self._last = np.zeros(len(self.names))
        self._tau_sat = 0.0
        self.timing.update(policy_steps=0, policy_wall_s=0.0)

    # ================================================================== description
    def _describe_simulator(self) -> dict:
        """What every body on this backend reports: the simulator, the stage, the renderer and the cameras."""
        import isaacsim
        try:
            from importlib.metadata import version as _v
            isv = _v("isaacsim")
        except Exception:
            isv = None
        return {"backend": self.BACKEND_NAME, "isaacsim": isv, "kit_build": self.kit_build, "stage": self.stage_path,
                "area_manifest": self.manifest_path, "mdl_search_paths": self.mdl_search_paths,
                "physics_dt": self.rc.physics_dt, "decimation": self.rc.decimation,
                "render_settings": ROBOT_RENDER_SETTINGS, "scene_render_settings": self.scene_render_settings,
                "render_warmup": self.render_warmup, "render_settle": self.render_settle,
                "render_sync": {"rule": "read once every delivered frame's render-time pose stamp (camera_params) "
                                        "equals the cameras' placement; a capture that returns a picture, after "
                                        "render_settle updates at least",
                                "max_render_updates": self.max_render_updates, "tol_m": self.STAMP_TOL_M,
                                "tol_rot": self.STAMP_TOL_ROT},
                "cameras": {k: v["cfg"].as_dict() for k, v in self._cams.items()}, "timing": dict(self.timing),
                "physics_scene": dict(self.physics_scene), "physics_settings": dict(self.physics_settings),
                "round_colliders": self._round_record(), **self._run_lights_record(), **self._weather_record(),
                **self._barriers_record()}

    def _barriers_record(self) -> dict:
        """``describe``'s ``barriers`` (``sim.barriers.record``), only in a world with barriers: a run without them is
        described as before."""
        if getattr(self, "barriers", None) is None or getattr(self, "barriers_authored", None) is None:
            return {}
        return {"barriers": _barriers.record(self.barriers, self.barriers_authored, self.barriers_check)}

    def _compose_weather(self, stage) -> None:
        """After the stage opens and before the first render: the weather rung composed in the session layer
        (``sim.weather.compose``: the frame, the layer, the values, the scene's own sky and sun inactive, the robot
        lamp, which then follows the base as a run light does), then its exposure set on carb after the harness's and
        the scene's renderer settings and read back at once (``weather.exposure_record``: a setting that reads back
        otherwise is listed in ``not_as_set``, in ``describe``'s ``weather``, never ignored)."""
        composed = _weather.compose(stage, self.weather, self.own_sky_lights)
        self._run_follow = [*self._run_follow, *composed.pop("follow")]
        settings = self._carb.settings.get_settings()
        for k, v in _weather.exposure_settings(self.weather).items():
            settings.set(k, v)
        self.weather_composed = composed
        self.weather_exposure = _weather.exposure_record(self.weather, self._read_setting)

    def _read_setting(self, key):
        try:
            return self._carb.settings.get_settings().get(key)
        except Exception:                                          # noqa: BLE001 - an unknown key: read as None
            return None

    def _weather_record(self) -> dict:
        """``describe``'s ``weather`` (the rung's record, what was composed and the exposure as read back at load),
        only under a weather rung: a run without one is described as before."""
        if getattr(self, "weather", None) is None:
            return {}
        return {"weather": {**self.weather.record(), "composed": dict(self.weather_composed),
                            "exposure_read_back": dict(self.weather_exposure)}}

    def _run_lights_record(self) -> dict:
        """``describe``'s ``run_lights`` (the lights, their prims, the session layer, their sha256), only for a scene
        that names some: a scene without any is described as before."""
        if not getattr(self, "run_lights", None):
            return {}
        return {"run_lights": {"lights": [dict(x) for x in self.run_lights], "prims": dict(self.run_light_prims),
                               "layer": "session", "sha256": self.run_lights_sha256}}

    def read_render_settings(self) -> dict:
        """The renderer settings of this session read back now: {key: {"asked": what the harness and then the scene
        set (None: not set by us), "read": what carb's settings give}}, for ``READ_BACK_SETTINGS`` and every key of
        ``ROBOT_RENDER_SETTINGS`` and the scene's ``render_settings`` (and, under a weather rung, of its exposure's
        settings and read-back list, the weather's set last). A key Kit does not know reads as None, never a
        failure. Reads only."""
        settings = self._carb.settings.get_settings()
        rung = getattr(self, "weather", None)
        asked = {**ROBOT_RENDER_SETTINGS, **self.scene_render_settings, **_weather.exposure_settings(rung)}
        keys = list(dict.fromkeys([*READ_BACK_SETTINGS, *ROBOT_RENDER_SETTINGS, *self.scene_render_settings,
                                   *_weather.exposure_read_keys(rung)]))

        def read(key):
            try:
                return settings.get(key)
            except Exception:                                      # noqa: BLE001 - an unknown key: read as None
                return None
        return {k: {"asked": asked.get(k), "read": read(k)} for k in keys}

    def stage_lights(self) -> dict:
        """The composed stage's own light prims counted by type (the run lights left out: ``describe``'s
        ``run_lights``)."""
        return _run_lights.light_counts(self.stage)

    def _base_position(self):
        """The robot's base position in the world now, or None before there is one (the run lamp's anchor)."""
        if getattr(self, "go2", None) is None:
            return None
        return np.asarray(self.go2.get_world_pose()[0], float)

    def _place_run_lamp(self) -> None:
        """Before a render: each run light that follows the robot to the base position plus its ``above_base_m``
        (none: nothing, not even a pose read)."""
        follow = getattr(self, "_run_follow", None)
        if not follow:
            return
        base = self._base_position()
        if base is not None:
            for op, above in follow:
                _run_lights.place_lamp(self.stage, op, base, above)

    def _round_record(self) -> dict:
        """The round colliders listed at load, with their cooked vertex counts (asked once, after physics started)."""
        rec = dict(self.round_colliders)
        if "cooked" not in rec:
            cyl = [p for side in ("robot", "stage") for p in rec.get(side, {}).get("Cylinder", {}).get("paths", [])]
            rec["cooked"] = cooked_vertex_counts(cyl) if cyl else {}
            self.round_colliders = rec
        return dict(rec)

    def describe(self) -> dict:
        return self._describe_simulator() | {
            "robot_usd": self.go2_asset, "robot_mass_kg": self.mass_kg,
            "policy": self.rc.policy_path, "policy_sha256": self.policy_sha256,
            "policy_info": {k: v for k, v in self.policy_info.items() if k != "path"},
            "locomotion_inputs": "48 proprioceptive values + 187-ray height scan (locomotion controller only; "
                                 "never exposed to navigation)" if self._use_scan else "48 proprioceptive values",
            "actuator": "Isaac Lab DC motor (explicit efforts: kp 25, kd 0.5, sat 23.5 N m, vmax 30 rad/s)",
            "terrain_friction": self.rc.terrain_friction,
            "robot_friction": None if self.rc.robot_friction is None else list(self.rc.robot_friction),
            "dof_order": self.names}

    # ================================================================== cameras
    def configure_camera(self, cfg: CameraConfig) -> None:
        old = self._cams.get(cfg.camera_id)
        if old is not None and old["cfg"].render_key() == cfg.render_key():
            return
        if old is not None:
            for ann in old["anns"].values():
                ann.detach()
            if old.get("extra") is not None:
                old["extra"].detach()
        rep = self._rep
        # Cameras are WORLD-level prims placed from the base pose right before each render (``_place_cameras``), not
        # children of the moving base link: parented cameras cost every physics step (13-15 ms/policy step with 2
        # cameras, ~50 ms with 6, ~109 ms with 24 on 2026-10-13). The rendered view is the same: the pose is set from
        # the same physics state the frame is taken in.
        path = CAM_ROOT + "/cam_" + cfg.camera_id
        attrs = usd_camera_attrs(cfg)
        cam = self._UsdGeom.Camera.Define(self.stage, path)
        cam.GetFocalLengthAttr().Set(float(attrs["focalLength"]))
        cam.GetHorizontalApertureAttr().Set(float(attrs["horizontalAperture"]))
        cam.GetVerticalApertureAttr().Set(float(attrs["verticalAperture"]))
        cam.GetClippingRangeAttr().Set(self._Gf.Vec2f(float(cfg.near_clip_m), float(cfg.far_clip_m)))
        xf = self._UsdGeom.Xformable(cam.GetPrim())
        xf.ClearXformOpOrder()
        local = usd_local_transform(cfg)                  # camera in the base frame (row-vector USD convention)
        op = xf.AddTransformOp()
        op.Set(self._Gf.Matrix4d(*[float(v) for v in local.ravel()]))
        rp = rep.create.render_product(path, (cfg.width, cfg.height), force_new=True, name="mapnav_" + cfg.camera_id)
        anns = {}
        if cfg.rgb:
            anns["rgb"] = rep.AnnotatorRegistry.get_annotator("rgb")
            anns["rgb"].attach([rp])
        if cfg.depth:
            anns["depth"] = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
            anns["depth"].attach([rp])
        # The camera pose each delivered frame was RENDERED at (the frame's render-time pose stamp)
        anns["camera_params"] = rep.AnnotatorRegistry.get_annotator("camera_params")
        anns["camera_params"].attach([rp])
        # the camera's other data types (segmentation, normals, ...: ``isaac.sensors``), on the same render product,
        # sharing its rgb and depth annotators rather than attaching them twice
        extra = getattr(self, "_extra_types", {}).get(cfg.camera_id, ())
        extra_anns = None
        if extra:
            from .sensors import CameraAnnotators
            extra_anns = CameraAnnotators(rep.AnnotatorRegistry, rp, extra,
                                          shared={"rgb": anns.get("rgb"), "distance_to_image_plane": anns.get("depth")})
        # calibration read back from the simulator (USD attributes) -> intrinsics; the mount -> extrinsics
        fl = cam.GetFocalLengthAttr().Get()
        ha = cam.GetHorizontalApertureAttr().Get()
        va = cam.GetVerticalApertureAttr().Get()
        K = intrinsics_from_usd(cfg.width, cfg.height, fl, ha, va)
        self._cams[cfg.camera_id] = {"cfg": cfg, "path": path, "rp": rp, "anns": anns, "K": K,
                                     "E": extrinsics_from_config(cfg), "usd_local": local, "op": op,
                                     "extra": extra_anns}
        self._set_enabled(cfg.camera_id, False)

    def _place_cameras(self, cameras) -> dict:
        """Put the listed cameras at their mount on the robot's CURRENT base pose (world = local x base, row vectors).
        Returns {camera: its camera-to-world matrix} (what a fresh frame's render-time pose stamp must equal)."""
        if getattr(self, "go2", None) is None:
            return {}
        pos, quat = self.go2.get_world_pose()
        R = quat_to_R(quat)
        Mb = np.eye(4)
        Mb[:3, :3] = R.T                                  # rows = base axes in the world
        Mb[3, :3] = np.asarray(pos, float)
        out = {}
        for name in cameras:
            c = self._cams[name]
            W = c["usd_local"] @ Mb
            c["op"].Set(self._Gf.Matrix4d(*[float(v) for v in W.ravel()]))
            out[name] = W
        return out

    STAMP_TOL_M = 1e-3                                    # render-time camera position vs the placement
    STAMP_TOL_ROT = 1e-3                                  # render-time camera rotation (matrix entries)

    def _render_stamp(self, name: str, W) -> dict:
        """The pose a camera's CURRENTLY delivered frame was rendered at (the ``camera_params`` annotator's
        view transform, delivered with the frame), compared with the placement ``W``. EVAL SIDE only."""
        d = self._cams[name]["anns"]["camera_params"].get_data()
        v = np.asarray((d or {}).get("cameraViewTransform", np.zeros(16)), float).reshape(4, 4)
        if abs(np.linalg.det(v)) < 1e-12:
            return {"ok": False, "why": "no frame delivered yet"}
        inv = np.linalg.inv(v)                            # camera-to-world, row vectors (= W when fresh)
        dpos = float(np.abs(inv[3, :3] - W[3, :3]).max())
        drot = float(np.abs(inv[:3, :3] - W[:3, :3]).max())
        return {"ok": dpos <= self.STAMP_TOL_M and drot <= self.STAMP_TOL_ROT, "dpos_m": round(dpos, 6),
                "drot": round(drot, 6), "camera_world_xyz": [round(float(x), 4) for x in inv[3, :3]]}

    def _set_enabled(self, name: str, on: bool) -> None:
        rp = self._cams[name]["rp"]
        ht = getattr(rp, "hydra_texture", None)
        if ht is not None:
            ht.set_updates_enabled(bool(on))

    def calibration(self, camera_id: str):
        c = self._cams[camera_id]
        return c["K"], c["E"]

    def render(self, camera: str, rgb: bool = True, depth: bool = True) -> RawImage:
        return self.render_many([camera], rgb=rgb, depth=depth)[camera]

    def render_many(self, cameras, rgb: bool = True, depth: bool = True) -> dict:
        """Render several cameras in ONE simulator step: only their render products are enabled, the renderer runs
        (no physics step) and every annotator is read once EVERY camera's delivered frame was rendered at the pose
        the cameras were just placed at.

        The RTX annotators deliver a frame about two renderer updates after it was rendered (measured on area C; it
        varies), so a fixed number of warm-up updates could return the frame of the PREVIOUS capture (the view before a
        turn or a walk). The render-time pose stamp of each delivered frame (the ``camera_params`` annotator, delivered
        with it) is checked against the placement: at least ``render_warmup`` updates, then one more update until every
        stamp matches (at most ``max_render_updates``; else ``CaptureStale``). A capture that returns a PICTURE (``rgb``,
        and a camera of it has one) makes ``render_settle`` updates first, in place of ``render_warmup``, and may
        make as many more for the stamp as a depth-only capture may: the products were just enabled, and the renderer's
        picture of the first updates is not settled (``RENDER_SETTLE``, fw-69). The stamp stays on the eval side
        (``RawImage.render_stamp``). A camera's other data types (``RawImage.extra``) are read after the same stamp
        check as its rgb and depth; that they are delivered with the stamp's frame is NOT measured yet (a precondition
        for adding them to isaac51's ``sensor_kinds``, ``sim.backends``)."""
        t0 = time.time()
        want = list(dict.fromkeys(cameras))
        placed = self._place_cameras(want)
        self._place_run_lamp()
        for name in self._cams:
            self._set_enabled(name, name in set(want))
        pictured = bool(rgb) and any("rgb" in self._cams[name]["anns"] for name in want)
        warmup = max(self.render_warmup, self.render_settle) if pictured else self.render_warmup
        most = self.max_render_updates + warmup - self.render_warmup
        n = 0
        for _ in range(warmup):
            self.sim.render()
            n += 1
        stamps = {}
        while placed:
            stamps = {name: self._render_stamp(name, placed[name]) for name in want}
            stale = {k: v for k, v in stamps.items() if not v["ok"]}
            if not stale:
                break
            if n >= most:
                for name in want:
                    self._set_enabled(name, False)
                raise CaptureStale(f"after {n} renderer updates the delivered frame of {sorted(stale)} is still not "
                                   f"rendered at the cameras' current pose: {stale}")
            self.sim.render()
            n += 1
        out = {}
        for name in want:
            c = self._cams[name]
            img = dep = None
            if rgb and "rgb" in c["anns"]:
                img = np.asarray(c["anns"]["rgb"].get_data())[..., :3].copy()
            if depth and "depth" in c["anns"]:
                dep = np.asarray(c["anns"]["depth"].get_data(), dtype=np.float32).copy()
                if dep.ndim == 3:
                    dep = dep[..., 0]
            st = stamps.get(name)
            out[name] = RawImage(rgb=img, depth=dep, intrinsics=c["K"], extrinsics=c["E"],
                                 render_stamp=None if st is None else {**st, "updates": n},
                                 extra=None if c.get("extra") is None else c["extra"].read())
        for name in want:
            self._set_enabled(name, False)
        self.timing["renders"] += 1
        self.timing["render_updates"] = self.timing.get("render_updates", 0) + n
        self.timing["render_wall_s"] += time.time() - t0
        return out

    # ================================================================== ground queries (PhysX scene query)
    def _ground_z(self, x: float, y: float, z_from: float, length: float = 5.0) -> Optional[float]:
        """Top of the static world under (x, y): the highest non-robot hit of a downward ray starting at z_from."""
        hits = []
        carb = self._carb

        def cb(hit):
            if not hit.collision.startswith(ROOT):
                hits.append(float(hit.position[2]))
            return True
        self._sq.raycast_all(carb.Float3(float(x), float(y), float(z_from)), carb.Float3(0.0, 0.0, -1.0), float(length), cb)
        return max(hits) if hits else None

    def _height_scan(self, pos: np.ndarray, R: np.ndarray) -> np.ndarray:
        """Isaac Lab's height scan (locomotion controller input only)."""
        yaw = math.atan2(R[1, 0], R[0, 0])
        c, s_ = math.cos(yaw), math.sin(yaw)
        out = np.empty(len(SCAN_XY))
        for i, (dx, dy) in enumerate(SCAN_XY):
            z = self._ground_z(pos[0] + c * dx - s_ * dy, pos[1] + s_ * dx + c * dy, pos[2] + SCAN_START_ABOVE_BASE_M)
            out[i] = 1.0 if z is None else pos[2] - z - SCAN_OFFSET
        return np.clip(out, -1.0, 1.0)

    # ================================================================== control
    def set_command(self, vx: float, vy: float, wz: float) -> None:
        self._cmd = np.array([float(vx), float(vy), float(wz)])

    def step(self) -> None:
        t0 = time.time()
        go2 = self.go2
        pos, quat = go2.get_world_pose()
        pos = np.asarray(pos, float)
        R = quat_to_R(quat)
        lin_b = R.T @ np.asarray(go2.get_linear_velocity(), float)
        ang_b = R.T @ np.asarray(go2.get_angular_velocity(), float)
        q, qd = np.asarray(go2.get_joint_positions(), float), np.asarray(go2.get_joint_velocities(), float)
        parts = [lin_b, ang_b, R.T @ self._g, self._cmd, q - self.q0, qd, self._last]
        if self._use_scan:
            parts.append(self._height_scan(pos, R))
        act = self._act(np.concatenate(parts).astype(np.float32))
        self._last = act
        target = self.q0 + ACTION_SCALE * act
        for _ in range(self.rc.decimation):
            q, qd = np.asarray(go2.get_joint_positions(), float), np.asarray(go2.get_joint_velocities(), float)
            tau = KP * (target - q) - KD * qd
            hi = np.clip(SAT * (1.0 - qd / VMAX), 0.0, TAU_MAX)
            lo = np.clip(SAT * (-1.0 - qd / VMAX), -TAU_MAX, 0.0)
            tc = np.clip(tau, lo, hi)
            self._tau_sat = float(np.mean(np.abs(tc - tau) > 1e-6))
            go2.set_joint_efforts(tc)
            self.sim.step(render=False)
        self._t += self.control_dt
        self._nstep += 1
        self._state_cache = None
        self.timing["policy_steps"] += 1
        self.timing["policy_wall_s"] += time.time() - t0

    def sim_time(self) -> float:
        return self._t

    def true_state(self) -> TrueState:
        if self._state_cache is not None and self._state_cache[0] == self._nstep:
            return self._state_cache[1]
        pos, quat = self.go2.get_world_pose()
        pos = np.asarray(pos, float)
        R = quat_to_R(quat)
        yaw = math.atan2(R[1, 0], R[0, 0])
        roll = math.degrees(math.atan2(R[2, 1], R[2, 2]))
        pitch_down = math.degrees(math.asin(max(-1.0, min(1.0, -R[2, 0]))))     # + = nose down, as the reference runner
        gz = self._ground_z(pos[0], pos[1], pos[2] + 0.3)
        bh = None if gz is None else float(pos[2] - gz)
        cam = next(iter(self._cams.values()))["cfg"]          # the rig's first camera (configured first)
        eye = pos + R @ np.array([cam.forward_m, cam.left_m, cam.mount_up_m])
        gze = self._ground_z(eye[0], eye[1], eye[2] + 0.3)
        eh = None if gze is None else float(eye[2] - gze)
        st = TrueState(t=self._t, x=float(pos[0]), y=float(pos[1]), z=float(pos[2]), yaw=yaw, roll_deg=roll,
                       pitch_deg=pitch_down, base_height_m=bh, camera_height_m=eh)
        self._state_cache = (self._nstep, st)
        return st

    # ================================================================== reset / rescue
    def _place(self, x: float, y: float, z_base: float, yaw: float) -> None:
        go2 = self.go2
        go2.set_world_pose(position=np.array([x, y, z_base], float),
                           orientation=np.array([math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)], float))
        go2.set_linear_velocity(np.zeros(3))
        go2.set_angular_velocity(np.zeros(3))
        go2.set_joint_positions(self.q0)
        go2.set_joint_velocities(np.zeros_like(self.q0))
        go2.set_joint_efforts(np.zeros_like(self.q0))
        self._last = np.zeros_like(self.q0)
        self._cmd = np.zeros(3)
        self._state_cache = None

    def loaded_identity(self) -> dict:
        """The composed stage and the policy this server LOADED (the full run record and ``eval_info``: the
        evaluation side's, ``sim.public``)."""
        return dict(self._loaded_identity)

    # ================================================================== spawn rays (sim.spawn)
    def rays_down(self, x: float, y: float) -> List[tuple]:
        """(z, normal_z) of every static surface a downward ray from far above (x, y) crosses (front faces: the
        surfaces facing up), the robot excluded."""
        hits = []
        carb = self._carb

        def cb(hit):
            if not hit.collision.startswith(ROOT):
                hits.append((float(hit.position[2]), float(hit.normal[2])))
            return True
        self._sq.raycast_all(carb.Float3(float(x), float(y), 1000.0), carb.Float3(0.0, 0.0, -1.0), 2000.0, cb)
        return hits

    def clearance_up(self, x: float, y: float, z: float, length: float = 20.0) -> float:
        """Free space above (x, y, z) to the first static surface, seen from BOTH sides (a single-sided paving plane
        above a terrain surface counts): inf when none within ``length``."""
        dists = []
        carb = self._carb

        def cb(hit):
            if not hit.collision.startswith(ROOT):
                dists.append(float(hit.distance))
            return True
        o, d = carb.Float3(float(x), float(y), float(z) + 0.02), carb.Float3(0.0, 0.0, 1.0)
        try:
            self._sq.raycast_all(o, d, float(length), cb, True)            # bothSides
            self.spawn_both_sides = True
        except TypeError:                                                   # an API without bothSides: front faces
            self._sq.raycast_all(o, d, float(length), cb)
            self.spawn_both_sides = False
        return (min(dists) + 0.02) if dists else math.inf

    def surface_below(self, x: float, y: float, z_from: float) -> Optional[float]:
        return self._ground_z(x, y, z_from)

    def overlaps(self, radius: float = 0.06) -> List[str]:
        """Static colliders overlapping a sphere at the trunk centre (an interpenetrating spawn)."""
        pos, _ = self.go2.get_world_pose()
        return self._overlaps_at(pos, radius)

    def _overlaps_at(self, pos, radius: float) -> List[str]:
        found = []
        carb = self._carb

        def cb(hit):
            path = str(getattr(hit, "collision", "") or getattr(hit, "rigid_body", ""))
            if path and not path.startswith(ROOT):
                found.append(path)
            return True
        try:
            self._sq.overlap_sphere(float(radius), carb.Float3(float(pos[0]), float(pos[1]), float(pos[2])), cb, False)
        except (AttributeError, TypeError):
            return []
        return sorted(set(found))

    def _probe_ground(self, x: float, y: float) -> float:
        """Ground height when the caller gives none (direct backend use; ``BackendSim`` plans the spawn itself with the
        stage height map): the highest standable surface that is not an overhang (``sim.spawn``)."""
        from ..spawn import SpawnParams, plan
        pl = plan(self, x, y, None, SpawnParams())
        if pl["chosen_z"] is None:
            from ...episode_end import SpawnFailed
            raise SpawnFailed("no standable surface at the start (class-D infrastructure failure)", {"plan": pl})
        self.last_spawn_plan = pl
        return float(pl["chosen_z"])

    def reset(self, x: float, y: float, yaw_rad: float, z_ground: Optional[float] = None) -> None:
        zg = float(z_ground) if z_ground is not None else self._probe_ground(x, y)
        self._place(x, y, zg + BASE_Z0, yaw_rad)
        self.reset_info = {"z_ground": zg, "z_given": z_ground is not None}
        for _ in range(max(1, int(round(self.settle_on_reset_s / self.control_dt)))):
            self.step()
        self._t = 0.0
        self._state_cache = None

    def snapshot(self) -> Dict:
        st = self.true_state()
        return {"x": st.x, "y": st.y, "z": st.z, "yaw": st.yaw, "base_h": st.base_height_m}

    def restore(self, snap: Dict) -> None:
        gz = self._ground_z(snap["x"], snap["y"], snap["z"] + 0.3)
        z = (gz + BASE_Z0) if gz is not None else snap["z"] + 0.1
        self._place(snap["x"], snap["y"], z, snap["yaw"])

    def close(self) -> None:
        try:
            self.sim.stop()
        except Exception:
            pass
        global _APP
        if _APP is not None:
            _APP.close()
            _APP = None
