"""The Go2's Isaac backend over stand-ins for Isaac Sim's modules (``isaac_support``; no Isaac, no GPU): it hashes its
policy, references its robot, starts physics and builds its articulation in one fixed order, and describes itself with
the same facts. What Isaac itself does with these calls is not checked here."""
import json

import numpy as np
import pytest

from isaac_support import JOINTS, LINK_PATH, PROBE
from mapnav_eval.sim.isaac import backend as isaac_backend
from mapnav_eval.sim.isaac.backend import ROOT, IsaacGo2Backend
from mapnav_eval.sim.params import CameraConfig, RobotConfig

DESCRIPTION = {"backend", "isaacsim", "kit_build", "stage", "area_manifest", "mdl_search_paths", "robot_usd",
               "robot_mass_kg", "policy",
               "policy_sha256", "policy_info", "locomotion_inputs", "physics_dt", "decimation", "actuator",
               "terrain_friction", "robot_friction", "render_settings", "scene_render_settings", "render_warmup",
               "render_settle", "render_sync", "cameras", "timing", "dof_order", "physics_scene", "physics_settings",
               "round_colliders"}


def _go2(stand, **kwargs):
    return IsaacGo2Backend(area_manifest=str(stand.manifest), **kwargs)


def test_it_builds_its_robot_in_one_fixed_order(isaac_modules):
    stand = isaac_modules
    be = _go2(stand, cameras=[CameraConfig()])
    assert stand.events == [
        "hash_policy", "start_app", "physics_setting /physics/collisionApproximateCylinders", "open_stage",
        "material /World/PhysicsMaterials/default", "render_setting",
        "render_setting", f"root {ROOT}", "resolve_asset", f"define_prim {ROOT}/go2", "reference",
        "material /World/PhysicsMaterials/go2", "camera", "simulation", "initialize_physics", "play", "articulation",
        "articulation.initialize", "load_policy"]
    assert stand.identity["policy_sha256"] == RobotConfig().policy_sha256 == be.policy_sha256
    assert stand.identity["policy_path"] == RobotConfig().policy_path
    assert stand.articulations[0].prim_path == LINK_PATH == be.base_path
    assert be.mass_kg == 15.0 and be.names == JOINTS and be.go2_asset["used"] == "local"
    assert be.timing["policy_steps"] == 0 and be.timing["policy_wall_s"] == 0.0


def test_it_describes_itself_with_the_robots_facts(isaac_modules):
    described = _go2(isaac_modules).describe()
    assert set(described) == DESCRIPTION and described["backend"] == "isaac_go2"
    assert described["policy_sha256"] == RobotConfig().policy_sha256 and described["robot_mass_kg"] == 15.0
    assert described["locomotion_inputs"] == "48 proprioceptive values" and described["dof_order"] == JOINTS
    assert described["robot_friction"] == [0.8, 0.6] and described["terrain_friction"] == 1.0
    assert described["actuator"].startswith("Isaac Lab DC motor") and described["robot_usd"]["used"] == "local"
    # the stage's own physics scene, by the one rule (sim.physics_scene, fw-26), recorded with the rule
    assert (described["physics_scene"]["source"], described["physics_scene"]["path"]) == ("stage", "/World/PhysicsScene")
    assert described["physics_scene"]["rule"].startswith("physics_scene/1")


def test_the_app_starts_with_the_mdl_search_paths_a_scene_manifest_names(isaac_modules, tmp_path):
    """A GRScenes stage's materials import MDL modules of the release's Materials folder: its manifest names that
    folder, the app starts with it and the run's description says so; a manifest that names none starts Kit as before."""
    assert _go2(isaac_modules).describe()["mdl_search_paths"] == [] and isaac_modules.mdl_search_paths == []
    named = tmp_path / "named_manifest.json"
    named.write_text(json.dumps({**json.loads(isaac_modules.manifest.read_text()),
                                 "mdl_search_paths": ["/data/home_scenes/Materials"]}))
    described = IsaacGo2Backend(area_manifest=str(named)).describe()
    assert described["mdl_search_paths"] == ["/data/home_scenes/Materials"] == isaac_modules.mdl_search_paths


def test_a_scene_manifests_render_settings_are_set_after_the_harness_own_and_described(isaac_modules, tmp_path):
    """An NVIDIA environment lights its floor with its publisher's ambient light, a render setting of a root layer that
    the harness's stage only references: the scene's manifest names it (``render_settings``), the backend sets it after
    its own settings and describes it; a manifest that names none sets the harness's own only; anything but ``/rtx/``
    setting paths to plain values is refused before the app starts."""
    import sys
    assert _go2(isaac_modules).describe()["scene_render_settings"] == {}
    base = json.loads(isaac_modules.manifest.read_text())
    lit = tmp_path / "lit_manifest.json"
    lit.write_text(json.dumps({**base, "render_settings": {"/rtx/sceneDb/ambientLightIntensity": 1.0}}))
    setter = sys.modules["carb"].settings.get_settings.return_value.set
    setter.reset_mock()
    described = IsaacGo2Backend(area_manifest=str(lit)).describe()
    assert described["scene_render_settings"] == {"/rtx/sceneDb/ambientLightIntensity": 1.0}
    keys = [c.args[0] for c in setter.call_args_list]
    assert keys == list(isaac_backend.ROBOT_RENDER_SETTINGS) + ["/rtx/sceneDb/ambientLightIntensity"]
    for bad in ({"/app/window/x": 1}, {"/rtx/x": "on"}, ["/rtx/x"]):
        lit.write_text(json.dumps({**base, "render_settings": bad}))
        starts = isaac_modules.events.count("start_app")
        with pytest.raises(ValueError, match="render_settings"):
            IsaacGo2Backend(area_manifest=str(lit))
        assert isaac_modules.events.count("start_app") == starts


def test_start_app_hands_the_mdl_search_paths_to_kit_once(monkeypatch):
    """The real ``start_app`` over a stand-in ``SimulationApp``: the paths become Kit's custom MDL search path setting
    (';'-separated), none leaves Kit's launch as it was, and a second start asking for other paths is refused."""
    import sys
    from types import SimpleNamespace
    started = []
    monkeypatch.setitem(sys.modules, "isaacsim", SimpleNamespace(
        SimulationApp=lambda config: started.append(config) or SimpleNamespace(update=lambda: None)))
    monkeypatch.setattr(isaac_backend, "_active_viewport",
                        lambda: SimpleNamespace(frame_info={"viewport_handle": 1}))     # a renderer that is up
    monkeypatch.setattr(isaac_backend, "_APP_MDL", ())                  # all three restored after the test
    monkeypatch.setattr(isaac_backend, "_APP_RENDERER", {})
    for paths, extra in (((), None), (("/a/Materials", "/b"), ["--/renderer/mdl/searchPaths/custom=/a/Materials;/b"])):
        monkeypatch.setattr(isaac_backend, "_APP", None)
        app = isaac_backend.start_app(mdl_search_paths=paths)
        assert started[-1].get("extra_args") == extra and started[-1]["renderer"] == "RaytracedLighting"
        assert isaac_backend.start_app(mdl_search_paths=paths) is app and len(started) == (1 if not paths else 2)
    with pytest.raises(RuntimeError, match="started with the MDL search paths"):
        isaac_backend.start_app(mdl_search_paths=())


class _SlowRenderer:
    """A stand-in app and its viewport: the viewport has delivered a frame once the app was updated ``after`` times
    (None: never)."""

    def __init__(self, after):
        self.after, self.updates = after, 0

    def update(self):
        self.updates += 1

    @property
    def frame_info(self):
        return {"viewport_handle": 7} if self.after is not None and self.updates >= self.after else {}


def test_the_app_is_handed_out_only_once_its_renderer_delivered_a_frame(monkeypatch, capsys):
    """fw-67, the lab's case of 19 Dec 2026: Isaac's own start gives up after 60 frames and swallows the timeout, so
    ``SimulationApp(...)`` can return before the RTX engine is attached. ``start_app`` then keeps updating the app
    until the viewport has a frame (here after 137 updates, more than Isaac's 60), runs the settle frames, records the
    wait, and only then hands the app out: nothing can open a stage on it before."""
    import sys
    from types import SimpleNamespace
    slow = _SlowRenderer(after=137)
    seen = []
    monkeypatch.setitem(sys.modules, "isaacsim", SimpleNamespace(SimulationApp=lambda config: slow))
    monkeypatch.setattr(isaac_backend, "_active_viewport", lambda: slow)
    monkeypatch.setattr(isaac_backend.time, "sleep", lambda s: seen.append(s))
    for name, value in (("_APP", None), ("_APP_MDL", ()), ("_APP_RENDERER", {})):
        monkeypatch.setattr(isaac_backend, name, value)
    assert isaac_backend.renderer_record() == {}                       # before any start: nothing to report
    app = isaac_backend.start_app()
    assert app is slow and slow.updates == 137 + isaac_backend.RENDERER_SETTLE_FRAMES and len(seen) == 137
    record = isaac_backend.renderer_record()
    assert record["ready"] is True and record["frames"] == 137 and record["signal"] == isaac_backend.RENDERER_SIGNAL
    assert record["limit_s"] == isaac_backend.RENDERER_WAIT_S and record["waited_s"] >= 0
    assert "the renderer delivered its first frame" in capsys.readouterr().out
    isaac_backend.start_app()                                          # the same app again: no second wait
    assert slow.updates == 137 + isaac_backend.RENDERER_SETTLE_FRAMES


def test_a_renderer_that_is_up_at_once_costs_only_the_settle_frames():
    ready = _SlowRenderer(after=0)
    orig = isaac_backend._active_viewport
    isaac_backend._active_viewport = lambda: ready
    try:
        record = isaac_backend.wait_for_renderer(ready, sleep=lambda s: None)
    finally:
        isaac_backend._active_viewport = orig
    assert record["frames"] == 0 and ready.updates == isaac_backend.RENDERER_SETTLE_FRAMES and record["ready"] is True


def test_no_stage_opens_on_an_app_whose_renderer_never_comes_up(monkeypatch):
    """The wait is in seconds, not in frames: after ``limit_s`` seconds without a frame the server is refused, and
    the app that ``start_app`` made is not kept (a later call would start over, not hand out a blind app)."""
    import sys
    from types import SimpleNamespace
    never = _SlowRenderer(after=None)
    now = [0.0]
    monkeypatch.setattr(isaac_backend, "_active_viewport", lambda: never)
    with pytest.raises(isaac_backend.RendererNotReady, match="delivered no frame within 30 s"):
        isaac_backend.wait_for_renderer(never, limit_s=30.0, now=lambda: now[0],
                                        sleep=lambda s: now.__setitem__(0, now[0] + 1.0))
    assert never.updates == 31                                         # one update a second until the limit passed
    monkeypatch.setitem(sys.modules, "isaacsim", SimpleNamespace(SimulationApp=lambda config: never))
    monkeypatch.setattr(isaac_backend, "RENDERER_WAIT_S", 0.0)         # read at the call, not when the module loaded
    for name, value in (("_APP", None), ("_APP_MDL", ()), ("_APP_RENDERER", {})):
        monkeypatch.setattr(isaac_backend, name, value)
    monkeypatch.setattr(isaac_backend.time, "sleep", lambda s: None)
    with pytest.raises(isaac_backend.RendererNotReady, match="within 0 s"):
        isaac_backend.start_app()
    assert isaac_backend._APP is None and isaac_backend.renderer_record() == {}


def test_an_app_without_a_viewport_is_refused(monkeypatch):
    monkeypatch.setattr(isaac_backend, "_active_viewport", lambda: None)
    app = _SlowRenderer(after=0)
    with pytest.raises(isaac_backend.RendererNotReady, match="no active viewport"):
        isaac_backend.wait_for_renderer(app)
    assert app.updates == 0


def test_a_backend_reports_the_renderer_wait_with_its_timing(isaac_modules, monkeypatch):
    """What ``start_app`` measured goes into ``describe()["timing"]`` (the run's full record, run_full.json); the
    stand-in app of these tests measured nothing, and then the two keys are not there."""
    assert "renderer_wait_s" not in _go2(isaac_modules).describe()["timing"]
    monkeypatch.setattr(isaac_backend, "_APP_RENDERER", {"ready": True, "waited_s": 5.4, "frames": 251,
                                                         "limit_s": 900.0, "signal": isaac_backend.RENDERER_SIGNAL})
    timing = _go2(isaac_modules).describe()["timing"]
    assert timing["renderer_wait_s"] == 5.4 and timing["renderer_wait_frames"] == 251


def test_a_capture_with_a_picture_is_read_after_the_renderer_settled(isaac_modules):
    """fw-69: a camera's render product is enabled only while it is read, and the renderer's pictures of the first
    updates after that are not settled (measured: 13 to 26 of 255 from the settled picture indoors). So a capture
    that returns a picture makes ``render_settle`` updates before it reads; a capture that returns none (the walk's
    safety check reads depth alone) makes ``render_warmup``, as before."""
    stand = isaac_modules
    be = _go2(stand, cameras=[CameraConfig(), CameraConfig(camera_id="deep", rgb=False)])
    assert (be.render_settle, be.render_warmup) == (isaac_backend.RENDER_SETTLE, 3) == (32, 3)
    before = stand.renders
    raw = be.render_many(["front"])["front"]
    assert stand.renders - before == 32 and raw.render_stamp["updates"] == 32
    assert raw.rgb is not None and raw.depth is not None
    before = stand.renders
    raw = be.render("front", rgb=False, depth=True)              # the walk's safety check
    assert stand.renders - before == 3 and raw.render_stamp["updates"] == 3 and raw.rgb is None
    before = stand.renders
    raw = be.render_many(["deep"])["deep"]                       # a camera without a picture: nothing to settle
    assert stand.renders - before == 3 and raw.rgb is None and raw.depth is not None
    before = stand.renders
    both = be.render_many(["front", "deep"])                     # one camera of the capture has a picture
    assert stand.renders - before == 32 and both["deep"].render_stamp["updates"] == 32
    described = be.describe()
    assert described["render_settle"] == 32 and described["render_warmup"] == 3
    assert "render_settle" in described["render_sync"]["rule"]


def test_a_backend_made_with_another_settle_count_keeps_it(isaac_modules):
    stand = isaac_modules
    be = _go2(stand, cameras=[CameraConfig()], render_settle=8)
    before = stand.renders
    be.render_many(["front"])
    assert stand.renders - before == 8 and be.describe()["render_settle"] == 8
    be = _go2(stand, cameras=[CameraConfig()], render_settle=0)   # never below the warm-up of a depth capture
    before = stand.renders
    be.render_many(["front"])
    assert stand.renders - before == 3


def test_a_frame_that_stays_stale_ends_a_capture_after_as_many_more_updates_as_before(isaac_modules, monkeypatch):
    """The stamp check may ask for 27 updates beyond the first ones (30 in all for a depth-only capture, as before
    fw-69); a capture with a picture may ask for as many beyond its 32."""
    stand = isaac_modules
    be = _go2(stand, cameras=[CameraConfig()])
    monkeypatch.setattr(be, "_render_stamp", lambda name, world: {"ok": False, "why": "no frame delivered yet"})
    before = stand.renders
    with pytest.raises(isaac_backend.CaptureStale, match="after 59 renderer updates"):
        be.render_many(["front"])
    assert stand.renders - before == 59
    before = stand.renders
    with pytest.raises(isaac_backend.CaptureStale, match="after 30 renderer updates"):
        be.render("front", rgb=False, depth=True)
    assert stand.renders - before == 30


def test_it_refuses_another_policy_before_anything_starts(isaac_modules, monkeypatch):
    monkeypatch.setattr(isaac_backend, "file_sha256", lambda path: "0" * 64)
    with pytest.raises(RuntimeError, match="policy sha256 mismatch"):
        _go2(isaac_modules)
    assert "start_app" not in isaac_modules.events


def test_it_steps_physics_at_its_own_rate_and_overlaps_reads_its_own_pose(isaac_modules):
    stand = isaac_modules
    be = _go2(stand)
    be.set_command(0.5, 0.0, 0.0)
    be.step()
    assert stand.steps == RobotConfig().decimation and be.timing["policy_steps"] == 1
    assert be.overlaps() == []                                  # the trunk where the articulation is: free space
    stand.world.solids.append(type(PROBE)("/World/post", (0.0, 0.0, 500.4), (1.0, 1.0, 1.0)))
    assert be.overlaps() == ["/World/post"]
    stand.articulations[0].position = np.array([5.0, 0.0, 500.4])
    assert be.overlaps() == []
