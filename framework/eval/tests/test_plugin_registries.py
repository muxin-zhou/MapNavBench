"""The evaluation side's registries take their kinds' entry points (``map2world.bodies``, ``.followers``,
``.sim_backends``, ``.metrics``, ``.execution_rungs``: ``mapnav_eval.extensions``) on first use: a plug-in is named
like a built-in one, and a refused plug-in refuses its registry's use (the simulator server's configuration) in the
mechanism's words, never a crash."""
import pytest

from mapnav_eval.extensions import PluginError
from mapnav_eval.score import metrics
from mapnav_eval.sim import backends, bodies, execution, followers, sensors
from mapnav_eval.testing import fake_distribution

BODY_MODULE = '''
from mapnav_eval.sim.bodies import BodySpec
from mapnav_eval.sim.kinematic import KinematicBackend

BODY = BodySpec(name="toy_plugin_body", description="a plug-in body: the kinematic stand-in",
                backend_names={"kinematic": "toy_plugin_body"}, build=lambda r: KinematicBackend(),
                records="/nowhere/toy_plugin_body")
TAKEN = BodySpec(name="go2", description="a second go2", backend_names={"kinematic": "toy_go2"},
                 build=lambda r: KinematicBackend())
'''

FOLLOWER_MODULE = '''
from mapnav_eval.sim.followers import FollowerSpec


class Stop:
    def __init__(self, constants, control_dt):
        self.arrived_at_goal, self.current_wp_idx, self.last_event = True, 0, "reached_goal"

    def update(self, base_xy, base_yaw, targets):
        return 0.0, 0.0, 0.0


FOLLOWER = FollowerSpec(name="toy_plugin_follower", kind="path", description="a plug-in follower: stops",
                        defaults={"gain": 1.0}, sources={"gain": "chosen for the test"},
                        origin="tests/test_plugin_registries.py (test only)", build=Stop)
'''


REGISTRIES = {"bodies": (bodies, "_REGISTRY"), "followers": (followers, "_REGISTRY"),
              "sim_backends": (backends, "_REGISTRY"), "metrics": (metrics, "REGISTRY"),
              "execution_rungs": (execution, "_REGISTRY"), "sensor_kinds": (sensors, "KINDS")}


@pytest.fixture
def site(tmp_path, monkeypatch):
    """A folder on sys.path that the test installs distributions into; the registries as they were afterwards, and
    their PRODUCTION plug-in groups fresh (installed again on first use), so the groups' wiring (kind, register,
    lookup) is what the tests reach."""
    monkeypatch.syspath_prepend(str(tmp_path))
    for module, attr in REGISTRIES.values():
        monkeypatch.setattr(module, attr, dict(getattr(module, attr)))
        monkeypatch.setattr(module._PLUGINS, "installed", None)
    return tmp_path


def fresh(module):
    """Install ``module``'s group again on its next use (a second distribution was added)."""
    module._PLUGINS.installed = None


def test_each_registry_reads_its_own_group():
    """The kinds the production groups are bound to: a body plug-in in ``map2world.rigs`` would never be read."""
    assert {kind: module._PLUGINS.kind for kind, (module, _) in REGISTRIES.items()} == {
        kind: kind for kind in REGISTRIES}


def test_the_server_records_the_groups_of_the_registries_it_reads():
    """run.json's ``session.plugin_groups`` (and the start check's comparison) covers every group the server's own
    registries install: its bodies, followers and backends."""
    from mapnav_eval.sim.server import SERVER_PLUGIN_KINDS
    assert set(SERVER_PLUGIN_KINDS) == {m._PLUGINS.kind for m in (bodies, followers, backends, sensors)}


def _install(site, module, source, group, entries):
    (site / f"{module}.py").write_text(source)
    fake_distribution(site, module.replace("_", "-"), entry_points={group: entries})


def test_a_plugin_body_is_in_the_registry_and_the_servers_body_choices(site):
    _install(site, "toy_bodies_a", BODY_MODULE, "map2world.bodies", {"toy_plugin_body": "toy_bodies_a:BODY"})
    assert bodies.get("toy_plugin_body").records == "/nowhere/toy_plugin_body"
    assert bodies.backend_name("toy_plugin_body", "kinematic") == "toy_plugin_body"
    from mapnav_eval.sim.server import build_parser
    assert build_parser().parse_args(["--socket", "s", "--body", "toy_plugin_body"]).body == "toy_plugin_body"


def test_a_plugin_body_the_registry_refuses_refuses_the_server_with_the_reason(site, capsys):
    _install(site, "toy_bodies_b", BODY_MODULE, "map2world.bodies", {"go2": "toy_bodies_b:TAKEN"})
    with pytest.raises(PluginError) as exc:
        bodies.registry()
    assert exc.value.code == "plugin.refused" and "a body named 'go2' is already registered" in str(exc.value)
    from mapnav_eval.sim import server
    from mapnav_eval.sim.launch import EXIT_SERVER_REFUSED
    with pytest.raises(SystemExit) as stop:
        server.main(["--socket", "s"])
    assert stop.value.code == EXIT_SERVER_REFUSED
    assert "refused: plugin.refused: map2world.bodies 'go2' (toy-bodies-b 1.0" in capsys.readouterr().err


def test_a_plugin_follower_is_named_like_a_built_in_one(site):
    _install(site, "toy_followers_c", FOLLOWER_MODULE, "map2world.followers",
             {"toy_plugin_follower": "toy_followers_c:FOLLOWER"})
    assert followers.FollowerConfig("toy_plugin_follower").name == "toy_plugin_follower"
    assert "toy_plugin_follower" in [f["name"] for f in followers.list_followers()]


def test_a_follower_entry_point_named_otherwise_than_its_spec_is_refused(site):
    _install(site, "toy_followers_d", FOLLOWER_MODULE, "map2world.followers", {"other": "toy_followers_d:FOLLOWER"})
    with pytest.raises(PluginError) as exc:
        followers.get("harness")
    assert exc.value.code == "plugin.name" and "names itself 'toy_plugin_follower'" in str(exc.value)


BACKEND_METRIC_MODULE = '''
import dataclasses
from mapnav_eval.score.metrics import Metric
from mapnav_eval.sim import backends

BACKEND = dataclasses.replace(backends.get("kinematic"), name="toy_kinematic2", summary="a plug-in backend")
TAKEN = dataclasses.replace(backends.get("kinematic"), summary="a second kinematic")
METRIC = Metric("toy_turns", 1, "mean", lambda record, truth: 3.0)
RESERVED = Metric("method", 1, "mean", lambda record, truth: 3.0)
'''


def test_a_plugin_backend_is_a_backend_name_and_a_taken_one_is_refused(site):
    _install(site, "toy_backends_e", BACKEND_METRIC_MODULE, "map2world.sim_backends",
             {"toy_kinematic2": "toy_backends_e:BACKEND"})
    assert "toy_kinematic2" in backends.names() and backends.get("toy_kinematic2").family == "kinematic"
    _install(site, "toy_backends_f", BACKEND_METRIC_MODULE, "map2world.sim_backends",
             {"kinematic": "toy_backends_f:TAKEN"})
    fresh(backends)
    with pytest.raises(PluginError) as exc:
        backends.names()
    assert exc.value.code == "plugin.refused" and "backend 'kinematic' refused: the name is taken" in str(exc.value)


def test_a_plugin_metric_joins_the_registry_after_the_ladder_and_its_checks_still_apply(site):
    _install(site, "toy_metrics_g", BACKEND_METRIC_MODULE, "map2world.metrics", {"toy_turns": "toy_metrics_g:METRIC"})
    names = [m.name for m in metrics.registered()]
    assert names[:len(metrics.LADDER)] == [m.name for m in metrics.LADDER] and names[-1] == "toy_turns"
    _install(site, "toy_metrics_h", BACKEND_METRIC_MODULE, "map2world.metrics", {"method": "toy_metrics_h:RESERVED"})
    fresh(metrics)
    with pytest.raises(PluginError) as exc:
        metrics.registered()
    assert exc.value.code == "plugin.refused" and "metric.reserved" in str(exc.value)


RUNG_MODULE = '''
from mapnav_eval.sim.execution import ExecutionRung

RUNG = ExecutionRung("E9", "toy_rung", "point", "harness", ("method route", "harness executor", "point carrier"),
                     "a plug-in rung", False)
FOLLOWED = ExecutionRung("E8", "toy_followed", "point", "nav2_rpp", ("method route", "a follower"), "following",
                         False)
NO_BODY = ExecutionRung("E7", "toy_nobody", "no_such_body", "harness", (), "nothing", False)
'''


def test_a_plugin_execution_rung_is_on_the_simulators_ladder_and_one_without_its_body_is_refused(site):
    """``sim.execution`` owns ``map2world.execution_rungs``: a plug-in rung is found by name and id, and its registry's
    checks (a body and follower the simulator has) refuse one in the mechanism's words."""
    _install(site, "toy_rungs_i", RUNG_MODULE, "map2world.execution_rungs", {"toy_rung": "toy_rungs_i:RUNG"})
    assert execution.get("E9") is execution.get("toy_rung") and "toy_rung" in execution.registry()
    assert execution.for_body("point").id == "E0"                        # the built-in rung of a body comes first
    _install(site, "toy_rungs_j", RUNG_MODULE, "map2world.execution_rungs", {"toy_nobody": "toy_rungs_j:NO_BODY"})
    fresh(execution)
    with pytest.raises(PluginError) as exc:
        execution.registry()
    assert exc.value.code == "plugin.refused" and "no body 'no_such_body'" in str(exc.value)


SENSOR_MODULE = '''
from mapnav_eval.sim.sensors import ChannelType, METHOD, SensorKind

KIND = SensorKind("toy_sonar", {"range": ChannelType("float32", (1,), METHOD, "range", "metres")},
                  params=lambda raw, where: {})
'''


def test_a_sensor_kind_arrives_by_entry_point_like_every_other_kind(site):
    """Sensor kinds have their own group (``map2world.sensor_kinds``), not only a ``--plugin`` module: a rig can name
    an installed kind."""
    _install(site, "toy_sensors", SENSOR_MODULE, "map2world.sensor_kinds", {"toy_sonar": "toy_sensors:KIND"})
    assert sensors.kind_named("toy_sonar").channels["range"].dtype == "float32"


def test_the_development_flags_share_the_one_importer_and_its_refusal(site):
    """``--plugin`` (the simulator) and ``--method-plugin`` (the method's side) import through
    ``extensions.import_modules``: one refusal class, one record shape ({module, file, sha256}; the simulator's
    run.json keeps {module, sha256})."""
    from mapnav_eval import extensions
    from mapnav_eval.hashing import file_sha256
    from mapnav_eval.sim import plugins
    from mapnav_toolkit import method_plugins
    from mapnav_toolkit.refusal import Refused
    (site / "toy_dev_plugin.py").write_text("X = 1\n")
    path = str(site / "toy_dev_plugin.py")
    assert plugins.PluginError is extensions.PluginError
    assert extensions.import_modules(["toy_dev_plugin"]) == [{"module": "toy_dev_plugin", "file": path,
                                                              "sha256": file_sha256(path)}]
    assert plugins.load(["toy_dev_plugin"]) == [{"module": "toy_dev_plugin", "sha256": file_sha256(path)}]
    assert method_plugins.import_plugins(["toy_dev_plugin"])[0].X == 1
    with pytest.raises(PluginError) as exc:
        plugins.load(["toy_no_such_dev_plugin"])
    assert exc.value.code == "plugin.import_failed"
    with pytest.raises(Refused, match="^plugin.import_failed: toy_no_such_dev_plugin: ModuleNotFoundError"):
        method_plugins.import_plugins(["toy_no_such_dev_plugin"])
