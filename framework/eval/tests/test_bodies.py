"""The body registry (``mapnav_eval.sim.bodies``): every body reports backend names of its own (records pair by
them), the names match what the backends report, ``register`` refuses what would break that, a body's requirements on
the simulator configuration are checked, and a plug-in can register a body for the server."""
import dataclasses
import json
import sys
import textwrap
from pathlib import Path

import pytest

from mapnav_eval.sim import SimConfig
from mapnav_eval.sim import bodies
from mapnav_eval.sim.bodies import BodyRequest, BodySpec, backend_name, register, registry
from mapnav_eval.sim.carrier import LABEL as CARRIER_LABEL
from mapnav_eval.sim.carrier.boxworld import BoxWorld
from mapnav_eval.sim.carrier.config import DEFAULT_CONFIG as POINT_CONFIG
from mapnav_eval.sim.carrier.cpu_backend import CpuCarrierBackend
from mapnav_eval.sim.carrier.isaac_backend import IsaacCarrierBackend
from mapnav_eval.sim.carrier.isolation import LABEL as ISOLATION_LABEL
from mapnav_eval.sim.carrier.isolation import CpuIsolationBackend, IsaacIsolationBackend
from mapnav_eval.sim.client import SimRefused
from mapnav_eval.sim.launch import launch_server
from mapnav_eval.sim.isaac.backend import IsaacGo2Backend
from mapnav_eval.sim.kinematic import KinematicBackend

# The class constant each backend reports when no body names it (a carrier body gives its own, fw-26: the capsule's
# are the classes' defaults, the point's are its own over the isolation classes).
BACKEND_CLASSES = {("go2", "isaac"): IsaacGo2Backend, ("go2", "kinematic"): KinematicBackend,
                   ("capsule", "isaac"): IsaacCarrierBackend, ("capsule", "kinematic"): CpuCarrierBackend,
                   ("isolation_point", "isaac"): IsaacIsolationBackend,
                   ("isolation_point", "kinematic"): CpuIsolationBackend}
POINT_SIM_CONFIG = POINT_CONFIG.parent / "point-simconfig.json"     # the point's simulator config by hand (--config)


def test_every_body_has_backend_names_of_its_own():
    names = [(b.name, k, n) for b in registry().values() for k, n in b.backend_names.items()]
    assert len({n for _, _, n in names}) == len(names), names
    assert {(b, k) for b, k, _ in names} >= set(BACKEND_CLASSES)
    for (body, backend), cls in BACKEND_CLASSES.items():          # the name each backend class reports
        assert backend_name(body, backend) == cls.BACKEND_NAME, (body, backend)
    assert bodies.DEFAULT_SERVER_BODY == "go2"
    with pytest.raises(KeyError):
        backend_name("go2", "mujoco")


@pytest.mark.parametrize("body", ["go2", "capsule", "point", "isolation_point"])
def test_cpu_builds_report_their_declared_name(tmp_path, body):
    spec = bodies.get(body)
    world = tmp_path / "world.json"
    world.write_text(json.dumps(BoxWorld().spec() if body != "go2" else {"boxes": []}))
    cfg = SimConfig.from_dict({"executor": {"safety_enabled": False}, "odom_noise": {"enabled": False}})
    req = BodyRequest(backend="kinematic", sim_config=cfg, config=bodies.load_body_config(spec, None),
                      kinematic_world=str(world))
    assert bodies.request_problems(spec, req) == []
    be = bodies.build(spec, req)
    assert be.describe()["backend"] == spec.backend_names["kinematic"]


def test_labels_and_records():
    assert bodies.get("capsule").label == CARRIER_LABEL and bodies.get("isolation_point").label == ISOLATION_LABEL
    from mapnav_eval.sim.carrier.point import LABEL as POINT_LABEL
    assert bodies.get("point").label == POINT_LABEL                     # fw-26: the point ignores geometry
    assert "not a robot result" in ISOLATION_LABEL and bodies.get("go2").label is None
    iso = bodies.get("isolation_point")
    req = BodyRequest(backend="isaac", sim_config=SimConfig(), config=bodies.load_body_config(iso, None))
    rec = iso.record(req)
    assert rec["name"] == "isolation_point" and rec["backend_name"] == "isaac_isolation_point"
    assert rec["label"] == ISOLATION_LABEL and rec["sim_config_requires"] == {"executor.safety_enabled": False}
    assert len(rec["config"]["params_sha256"]) == 64 and rec["config"]["path"].endswith("isolation-point.json")
    assert bodies.get("go2").record(req) == {"name": "go2", "backend_name": "isaac_go2", "sim_config_requires": {},
                                               "door_policy": "oracle_door"}


def test_requirements_on_the_simulator_configuration():
    iso = bodies.get("isolation_point")
    assert bodies.requirement_problems(iso, SimConfig()) == [
        "it needs executor.safety_enabled = False in the simulator configuration (--config), not True"]
    off = SimConfig.from_dict({"executor": {"safety_enabled": False}})
    assert bodies.requirement_problems(iso, off) == []
    point = bodies.get("point")                                 # its refused move is the walk's stop, and no noise (O76)
    noise = "it needs odom_noise.enabled = False in the simulator configuration (--config), not True"
    assert bodies.requirement_problems(point, SimConfig()) == [*bodies.requirement_problems(iso, SimConfig()), noise]
    assert bodies.requirement_problems(point, off) == [noise]
    assert bodies.requirement_problems(point, SimConfig.from_dict(json.loads(POINT_SIM_CONFIG.read_text()))) == []
    assert point.sim_config_requires == {"executor.safety_enabled": False, "odom_noise.enabled": False}
    assert iso.sim_config_requires == {"executor.safety_enabled": False}    # the isolation body and the Go2 keep the noise
    assert bodies.requirement_problems(bodies.get("go2"), SimConfig()) == []


def test_the_point_s_simulator_config_changes_the_stop_and_the_noise_only():
    off = SimConfig.from_dict(json.loads(POINT_SIM_CONFIG.read_text()))
    default = SimConfig()
    assert off.as_dict() == {**default.as_dict(), "executor": {**default.as_dict()["executor"], "safety_enabled": False},
                             "odom_noise": {**default.as_dict()["odom_noise"], "enabled": False}}


def _variant(name="test_variant", **change):
    class VariantBackend(KinematicBackend):
        BACKEND_NAME = "test_kinematic_variant"
    spec = BodySpec(name=name, description="a test body: the kinematic stand-in under another name",
                    backend_names={"kinematic": "test_kinematic_variant"}, build=lambda r: VariantBackend())
    return dataclasses.replace(spec, **change)


@pytest.fixture
def registered():
    names = []

    def _register(spec):
        register(spec)
        names.append(spec.name)
        return spec
    yield _register
    for n in names:
        bodies._REGISTRY.pop(n, None)


@pytest.mark.parametrize("change,why", [
    (dict(name="go2"), "already registered"),
    (dict(backend_names={"kinematic": "kinematic"}), "backend name 'kinematic' is body 'go2'"),
    (dict(backend_names={"kinematic": "cpu_isolation_point"}), "is body 'isolation_point'"),
    (dict(backend_names={"isaac": "same", "kinematic": "same"}), "repeat"),
    (dict(backend_names={"mujoco": "test_mujoco"}), "backend_names must map"),
    (dict(backend_names={}), "backend_names must map"),
    (dict(sim_config_requires={"executor.no_such_setting": 1}), "is not a setting"),
    (dict(description=" "), "needs a description"),
    (dict(name=""), "without surrounding blanks"),
], ids=["duplicate", "go2_name", "isolation_name", "repeated", "unknown_backend", "no_backend", "requirement",
        "no_description", "no_name"])
def test_register_refuses(change, why):
    before = registry()
    with pytest.raises(ValueError) as e:
        register(_variant(**change))
    assert why in str(e.value)
    assert registry() == before


def test_a_registered_body_builds_and_a_misnamed_backend_is_caught(registered):
    spec = registered(_variant())
    req = BodyRequest(backend="kinematic", sim_config=SimConfig())
    assert bodies.build(spec, req).describe()["backend"] == "test_kinematic_variant"
    assert bodies.request_problems(spec, dataclasses.replace(req, backend="isaac")) == [
        "it does not run on the 'isaac' backend (it runs on ['kinematic'])"]
    liar = registered(_variant(name="test_liar", backend_names={"kinematic": "test_liar_name"},
                               build=lambda r: KinematicBackend()))
    with pytest.raises(RuntimeError, match="reports 'kinematic', the body declares 'test_liar_name'"):
        bodies.build(liar, req)


PLUGIN = textwrap.dedent('''
    """A test plug-in: registers the body test_plugin_body (the kinematic stand-in under its own backend name)."""
    from mapnav_eval.sim.bodies import BodySpec, register
    from mapnav_eval.sim.kinematic import KinematicBackend


    class PluginBackend(KinematicBackend):
        BACKEND_NAME = "test_plugin_kinematic"


    register(BodySpec(name="test_plugin_body", description="a test body", build=lambda r: PluginBackend(),
                      backend_names={"kinematic": "test_plugin_kinematic"}))
''')


def test_a_plugin_registers_a_body_for_the_server(tmp_path, monkeypatch):
    plugins = tmp_path / "plugins"
    plugins.mkdir()
    (plugins / "body_plugin.py").write_text(PLUGIN)
    monkeypatch.setenv("PYTHONPATH", str(plugins))
    base = ["--backend", "kinematic", "--runs-root", str(tmp_path / "runs"), "--no-save-frames"]
    h = launch_server(base + ["--plugin", "body_plugin", "--body", "test_plugin_body"], python=sys.executable,
                      log_path=str(tmp_path / "srv.log"), ready_timeout_s=120)
    try:
        c = h.client()
        from mapnav_eval.sim import Pose2D
        c.reset(Pose2D(0.0, 0.0, 0.0), seed=1, run_id="plugin_body")
        info = c.info()
        assert info["backend"]["backend"] == "test_plugin_kinematic" and info["body"]["name"] == "test_plugin_body"
        assert c.walk(1.0).ending == "done"
        c.close()
    finally:
        assert h.stop() == 0
    from mapnav_eval.sim.client import SimRefused
    with pytest.raises(SimRefused):                        # without the plug-in the name is not a --body choice
        launch_server(base + ["--body", "test_plugin_body"], python=sys.executable,
                      log_path=str(tmp_path / "srv2.log"), ready_timeout_s=120)
    assert "invalid choice: 'test_plugin_body'" in Path(tmp_path / "srv2.log").read_text()


def test_go2_refuses_a_body_config_and_point_needs_a_world(tmp_path):
    base = ["--backend", "kinematic", "--runs-root", str(tmp_path / "runs"), "--no-save-frames"]
    for name, extra, why in (("go2", ["--body-config", "x.json"], "body 'go2' takes no --body-config"),
                             ("point", ["--body", "point"], "the CPU carrier needs --kinematic-world"),
                             ("iso", ["--body", "isolation_point"], "it needs executor.safety_enabled = False")):
        with pytest.raises(SimRefused):
            launch_server(base + extra, python=sys.executable, log_path=str(tmp_path / f"{name}.log"),
                          ready_timeout_s=120)
        assert why in (tmp_path / f"{name}.log").read_text(), name
