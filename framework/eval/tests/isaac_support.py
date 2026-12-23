"""Stand-ins for Isaac Sim's modules, so the Isaac backends' real constructors and methods run on the CPU (no Kit, no
GPU): ``Stand`` records what was done and in what order, and answers PhysX's scene queries over a ``BoxWorld``. What
Isaac itself does with these calls is not checked by anything that uses them."""
import json
import sys
from types import SimpleNamespace
from unittest import mock

import numpy as np

from mapnav_eval import provenance
from mapnav_eval.sim import assets, run_lights
from mapnav_eval.sim.carrier.boxworld import BoxWorld, Solid
from mapnav_eval.sim.carrier.isaac_backend import PROBE_HALF, PROBE_PATH, PROBE_XYZ
from mapnav_eval.sim.isaac import backend as isaac_backend
from mapnav_eval.sim.params import RobotConfig

PROBE = Solid(PROBE_PATH, PROBE_XYZ, PROBE_HALF)
JOINTS = ["FL_hip_joint", "FL_thigh_joint", "FL_calf_joint"]
LINK_PATH = isaac_backend.ROOT + "/go2/base"


class SceneQuery:
    """PhysX's scene query over a ``BoxWorld``: its ground and its solids."""

    def __init__(self, world):
        self.world = world

    def raycast_all(self, origin, direction, length, callback, both_sides=False):
        x, y, z = origin
        if direction[2] > 0:
            return
        terrain = self.world.terrain_z(x, y)
        hits = [] if terrain is None else [("/World/ground", z - terrain, 1.0)]
        for s in self.world.solids:
            entered = s.ray_down(x, y, z)
            if entered is not None:
                hits.append((s.name, entered[0], entered[1]))
        for name, distance, normal_z in hits:
            if 0.0 < distance <= length:
                callback(SimpleNamespace(collision=name, position=(x, y, z - distance), normal=(0.0, 0.0, normal_z),
                                         distance=distance))

    def overlap_sphere(self, radius, center, callback, any_hit):
        for name in self.world.overlap_sphere(center, radius):
            callback(SimpleNamespace(collision=name))

    def sweep_sphere_closest(self, radius, origin, direction, distance, both_sides=False):
        hit = self.world.sweep_sphere(origin, radius, direction, distance)
        if hit is None:
            return {"hit": False}
        return {"hit": True, "distance": hit.distance, "normal": hit.normal, "collision": hit.collider}


class Attribute:
    def __init__(self):
        self.value = None

    def Set(self, value):
        self.value = value

    def Get(self):
        return self.value


class Camera:
    """A USD camera prim, and the place its transform op writes the matrix a frame's stamp reads back."""

    def __init__(self, path, placed):
        self.path, self.placed = path, placed
        self.attrs = {}

    def _attr(self, name):
        return self.attrs.setdefault(name, Attribute())

    def GetFocalLengthAttr(self):
        return self._attr("focal")

    def GetHorizontalApertureAttr(self):
        return self._attr("h")

    def GetVerticalApertureAttr(self):
        return self._attr("v")

    def GetClippingRangeAttr(self):
        return self._attr("clip")

    def GetPrim(self):
        return self

    def ClearXformOpOrder(self):
        pass

    def AddTransformOp(self):
        return SimpleNamespace(Set=lambda m: self.placed.__setitem__(self.path, m))


class Annotator:
    """An RTX annotator: its frame is rendered at once at the cameras' placement, and its depth reads ``Stand.depth_m``
    at every pixel."""

    def __init__(self, kind, stand):
        self.kind, self.stand, self.product = kind, stand, None

    def attach(self, products):
        self.product = products[0]

    def detach(self):
        self.product = None

    def get_data(self):
        h, w = self.stand.shapes[self.product.path]
        if self.kind == "camera_params":
            return {"cameraViewTransform": np.linalg.inv(self.stand.placed[self.product.path]).ravel()}
        if self.kind == "rgb":
            return np.full((h, w, 4), self.stand.rgb, np.uint8)
        return np.full((h, w), self.stand.depth_m, np.float32)


class Collider:
    """A mesh collider on the stage. ``proxy``: its parents' levels up to its instance's root; ``enabled``: its
    ``physics:collisionEnabled``."""

    def __init__(self, path, points, material="", at=(0.0, 0.0, 0.0), proxy=0):
        self.path, self.points, self.material, self.at, self.proxy = path, points, material, at, proxy
        self.enabled, self.made_plain = True, []

    def GetPath(self):
        return self.path

    def IsA(self, kind):
        return True

    def HasAPI(self, api):
        return True

    def IsInstanceProxy(self):
        return self.proxy > 0

    def GetParent(self):
        return _InstanceLevel(self, self.proxy - 1)

    def GetPointsAttr(self):
        return SimpleNamespace(Get=lambda: self.points)

    def ComputeLocalToWorldTransform(self, time):
        return SimpleNamespace(Transform=lambda point: self.at)


class _InstanceLevel:
    """A parent of a ``Collider`` under an instance."""

    def __init__(self, collider, proxy):
        self.collider, self.proxy = collider, proxy

    def IsInstanceProxy(self):
        return self.proxy > 0

    def GetParent(self):
        return _InstanceLevel(self.collider, self.proxy - 1)

    def SetInstanceable(self, value):
        self.collider.made_plain.append(value)
        self.collider.proxy = 0


class Stand:
    """Isaac Sim's modules, for a test (``conftest.isaac_modules``). ``events``: what was done, in order; ``steps``,
    ``renders``: the physics steps and the renderer's updates; ``articulations``: the Go2s made; ``identity``: what
    ``provenance.loaded_identity`` was asked for; ``scene``: the scene query; ``app``: the app (its ``update``s);
    ``depth_m``: what every camera's depth reads (inf: nothing hit); ``meshes``: the stage's ``Collider``s;
    ``lights``: the run lights defined ({path: their attributes}); ``lamp_at``: every position the run lamp was set to;
    ``rgb``: what every camera's rgb reads (0: black)."""

    def __init__(self, monkeypatch, tmp_path, world=None):
        self.events, self.articulations, self.placed, self.shapes = [], [], {}, {}
        self.steps, self.renders, self.identity, self.depth_m = 0, 0, None, np.inf
        self.meshes, self.lights, self.lamp_at, self.rgb = [], {}, [], 0
        self.world = BoxWorld([PROBE]) if world is None else world
        self.scene, self.app = SceneQuery(self.world), mock.MagicMock()
        self.monkeypatch, self.tmp_path = monkeypatch, tmp_path
        self._install()
        self.manifest = tmp_path / "stand_manifest.json"
        self.manifest.write_text(json.dumps({"isaac_stage": str(tmp_path / "stage.usda")}))

    def of(self, *names):
        """The events of these kinds, in order."""
        return [e for e in self.events if e.split()[0] in names]

    def _note(self, event, result=None):
        self.events.append(event)
        return mock.MagicMock() if result is None else result

    # ------------------------------------------------------------------ the modules
    def _simulation(self):
        stand = self

        class Simulation:
            def __init__(self, **kwargs):
                stand.events.append("simulation")

            def initialize_physics(self):
                stand.events.append("initialize_physics")

            def play(self):
                stand.events.append("play")

            def step(self, render=True):
                stand.steps += 1

            def render(self):
                stand.renders += 1

            def stop(self):
                stand.events.append("stop")
        return Simulation

    def _articulation(self):
        stand = self

        class Articulation:
            """The Go2: at rest wherever it was put."""

            def __init__(self, prim_path, name):
                self.prim_path, self.position = prim_path, np.array([0.0, 0.0, 500.4])
                self.dof_names = list(JOINTS)
                self._articulation_view = mock.MagicMock()
                self._articulation_view.get_body_masses.return_value = np.array([7.0, 8.0])
                stand.events.append("articulation")
                stand.articulations.append(self)

            def initialize(self):
                stand.events.append("articulation.initialize")

            def get_world_pose(self):
                return self.position, np.array([1.0, 0.0, 0.0, 0.0])

            def get_linear_velocity(self):
                return np.zeros(3)

            get_angular_velocity = get_linear_velocity

            def get_joint_positions(self):
                return np.zeros(len(JOINTS))

            get_joint_velocities = get_joint_positions

            def __getattr__(self, name):                 # set_joint_efforts and the other setters
                if name.startswith("set_"):
                    return lambda *a, **k: None
                raise AttributeError(name)
        return Articulation

    def _pxr(self, stage):
        joint, base = mock.MagicMock(), mock.MagicMock()
        joint.GetName.return_value, joint.HasAPI.return_value, joint.IsA.return_value = JOINTS[0], False, True
        base.GetName.return_value, base.HasAPI.return_value, base.IsA.return_value = "base", True, False
        base.GetPath.return_value = LINK_PATH
        pxr = mock.MagicMock()
        pxr.Gf.Matrix4d = lambda *v: np.array(v, float).reshape(4, 4)
        pxr.Usd.PrimRange = lambda prim, *traversal: self.meshes if traversal else [joint, base]
        pxr.UsdGeom.Xformable = lambda prim: prim
        pxr.UsdGeom.Mesh.side_effect = lambda prim: prim
        pxr.UsdGeom.Mesh.Define.side_effect = lambda s, path: self._note(f"mesh {path}")
        pxr.UsdShade.MaterialBindingAPI.side_effect = lambda prim: SimpleNamespace(ComputeBoundMaterial=lambda: (
            SimpleNamespace(GetPath=lambda: prim.material) if prim.material else None, None))
        pxr.UsdPhysics.CollisionAPI.side_effect = lambda prim: SimpleNamespace(
            GetCollisionEnabledAttr=lambda: SimpleNamespace(Set=lambda value: setattr(prim, "enabled", value)))
        pxr.UsdGeom.Camera.Define = lambda s, path: self._note("camera", Camera(path, self.placed))
        pxr.UsdGeom.Xform.Define.side_effect = lambda s, path: self._note(f"root {path}")
        pxr.UsdShade.Material.Define.side_effect = lambda s, path: self._note(f"material {path}")
        pxr.Gf.Vec3d = lambda *v: tuple(float(c) for c in v)
        pxr.UsdLux.DomeLight.Define.side_effect = lambda s, path: self._light("DomeLight", path)
        pxr.UsdLux.SphereLight.Define.side_effect = lambda s, path: self._light("SphereLight", path)
        scene_prim = mock.MagicMock()
        scene_prim.IsA.side_effect = lambda kind: kind is pxr.UsdPhysics.Scene
        scene_prim.GetPath.return_value = "/World/PhysicsScene"
        stage.Traverse.return_value = [scene_prim]
        return pxr

    def _light(self, kind, path):
        """A run light: its attributes as set; a sphere light's translate op records where it is put."""
        attrs = self.lights.setdefault(path, {"type": kind})
        self._note(f"light {path}")
        light = mock.MagicMock()
        light.CreateIntensityAttr.side_effect = lambda v: attrs.__setitem__("intensity", v)
        light.CreateRadiusAttr.side_effect = lambda v: attrs.__setitem__("radius", v)
        light.CreateNormalizeAttr.side_effect = lambda v: attrs.__setitem__("normalize", v)
        light.GetPrim.return_value.AddTranslateOp.return_value = SimpleNamespace(Set=self.lamp_at.append)
        return light

    def _define_prim(self, path):
        robot = self._note(f"define_prim {path}")
        robot.GetReferences.return_value.AddReference.side_effect = lambda p: self._note("reference")
        return robot

    def _product(self, path, size):
        self.shapes[path] = (size[1], size[0])
        product = mock.MagicMock()
        product.path = path
        return product

    def _install(self):
        stage = mock.MagicMock()
        stage.GetUsedLayers.return_value = []
        nothing = SimpleNamespace(IsValid=lambda: False)            # the stage holds no prim at the run lights' root
        stage.GetPrimAtPath.side_effect = lambda path: nothing if path == run_lights.ROOT else next(
            (m for m in self.meshes if m.path == path), mock.MagicMock())
        stage.DefinePrim.side_effect = self._define_prim
        omni = mock.MagicMock()
        omni.kit.app.get_app.return_value.get_build_version.return_value = "stand-in"
        omni.usd.get_context.return_value.open_stage.side_effect = lambda path: self._note("open_stage")
        omni.usd.get_context.return_value.get_stage.return_value = stage
        omni.physx.get_physx_scene_query_interface = lambda: self.scene
        rep = omni.replicator.core
        rep.create.render_product.side_effect = lambda path, size, **kw: self._product(path, size)
        rep.AnnotatorRegistry.get_annotator.side_effect = lambda kind: Annotator(kind, self)
        carb = mock.MagicMock()
        carb.Float3 = lambda *v: tuple(v)
        carb.Float4 = lambda *v: tuple(v)
        self.settings = {}                       # carb's settings: what was set, read back by get

        def setting(event):
            def put(key, value):
                self.settings[key] = value
                self._note(event(key))
            return put
        carb.settings.get_settings.return_value.set.side_effect = setting(lambda key: "render_setting")
        carb.settings.get_settings.return_value.set_bool.side_effect = setting(lambda key: f"physics_setting {key}")
        carb.settings.get_settings.return_value.get.side_effect = lambda key: self.settings.get(key)
        modules = {"isaacsim": mock.MagicMock(), "isaacsim.core": mock.MagicMock(),
                   "isaacsim.core.utils": mock.MagicMock(),
                   "isaacsim.core.api": SimpleNamespace(SimulationContext=self._simulation()),
                   "isaacsim.core.prims": SimpleNamespace(SingleArticulation=self._articulation()),
                   "isaacsim.core.utils.stage": SimpleNamespace(is_stage_loading=lambda: False),
                   "carb": carb, "omni": omni, "omni.kit": omni.kit, "omni.kit.app": omni.kit.app,
                   "omni.replicator": omni.replicator, "omni.replicator.core": rep, "omni.usd": omni.usd,
                   "omni.physx": omni.physx, "pxr": self._pxr(stage)}
        for name, module in modules.items():
            self.monkeypatch.setitem(sys.modules, name, module)
        patch = self.monkeypatch.setattr
        self.mdl_search_paths = None                   # what the backend asked the app to start with

        def start_app(headless=True, mdl_search_paths=()):
            self.mdl_search_paths = list(mdl_search_paths)
            return self._note("start_app", self.app)
        patch(isaac_backend, "start_app", start_app)
        patch(isaac_backend, "file_sha256", lambda path: self._note("hash_policy", RobotConfig().policy_sha256))
        patch(isaac_backend, "load_policy", lambda path: self._note(
            "load_policy", (lambda obs: np.zeros(len(JOINTS)), {"obs_dim": 48})))
        patch(assets, "resolve_go2_asset", lambda rc: self._note(
            "resolve_asset", ("go2.usd", {"used": "local", "sha256": "a" * 64, "requested": "go2.usd"})))

        def loaded(stage_path, policy_sha256, used_layers=(), **extra):
            self.identity = {"stage_sha256": "s" * 64, "policy_sha256": policy_sha256, **extra}
            return dict(self.identity)
        patch(provenance, "loaded_identity", loaded)
