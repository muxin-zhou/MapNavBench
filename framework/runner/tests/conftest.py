"""The runner's tests run against this repository's runner, harness and toolkit, and each must come from here, never
from an installed copy (mapnav_toolkit.testing.checkout)."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "framework/toolkit/src"))       # the bootstrap below comes from this checkout's toolkit
from mapnav_toolkit.testing.checkout import checkout_first  # noqa: E402

checkout_first(ROOT, ["framework/runner/src", "framework/eval/src", "framework/toolkit/src", "framework/agent/src"])


@pytest.fixture(scope="session", autouse=True)
def empty_model_cache(tmp_path_factory):
    """No test reads this machine's model cache: a machine whose profile names none finds an empty one
    (``Machine.model_cache_dir``: ``HF_HUB_CACHE`` first), and so does every command a test starts."""
    patch = pytest.MonkeyPatch()
    cache = tmp_path_factory.mktemp("empty_model_cache")
    patch.setenv("HF_HUB_CACHE", str(cache))
    yield cache
    patch.undo()


@pytest.fixture(scope="session", autouse=True)
def no_machine_profile(tmp_path_factory):
    """No test reads this machine's profile or reaches the Hub: ``MAPNAV_MACHINE`` and the HF token variables are unset
    and the default profile's folder (``machine.default_profile``: ``XDG_CONFIG_HOME``) is an empty one of the
    session's, for this process and every command a test starts; a prepare downloads only from a stand-in Hub a test
    names (``mapladder_fixture.use_hub``). Returns that folder."""
    from mapnav_eval.scenes.base import TOKEN_VARIABLES, SceneError
    from mapnav_runner import areas, machine

    def no_hub(*args, **kwargs):
        raise SceneError("the runner's tests never reach the Hub: name a stand-in of it (mapladder_fixture.use_hub)")
    patch = pytest.MonkeyPatch()
    folder = tmp_path_factory.mktemp("config_home")
    patch.delenv("MAPNAV_MACHINE", raising=False)
    for name in TOKEN_VARIABLES:
        patch.delenv(name, raising=False)
    patch.setenv(machine.CONFIG_HOME_ENV, str(folder))
    patch.setattr(areas, "hf_download", no_hub)
    yield folder
    patch.undo()


@pytest.fixture(autouse=True)
def sealed_checkout(request, monkeypatch):
    """The runner's tests run on a working checkout, whose uncommitted changes would refuse every comparison run they
    make: in-process, ``episode.worktree_state`` reports a clean checkout. The sealed-run tests (marked
    ``real_worktree``) use the real check, on scratch repositories."""
    if request.node.get_closest_marker("real_worktree"):
        return
    from mapnav_runner import episode
    monkeypatch.setattr(episode, "worktree_state", lambda repo=None: {"clean": True, "changed": [], "n_changed": 0,
                                                                      "error": None})


def pytest_configure(config):
    config.addinivalue_line("markers", "real_worktree: the test uses the real checkout-state check (sealed runs)")


@pytest.fixture(autouse=True)
def no_simulator_outlives_its_test(request):
    """The episode tests start simulator servers, directly or through the loopback site (shim, host, server): nothing
    they started runs on after the test, whatever the code under test did. What still runs at teardown, after a short
    grace, is killed (``mapnav_eval.testing.reap``: every process naming the test's folder, with its descendants)
    and the test errors."""
    if request.path.stem not in ("test_episode", "test_remote_site"):
        yield
        return
    folder = str(request.getfixturevalue("tmp_path"))
    yield
    from mapnav_eval.testing import reap
    killed = reap(folder)
    if killed:
        pytest.fail(f"{len(killed)} process(es) of this test still ran at its end and were killed: {killed}")


REVISION = "a" * 40                                 # the stand-in models' revision


def _hub_model(cache: Path, repo: str, files: dict, revision: str = REVISION) -> dict:
    """A model in a model cache of the Hugging Face hub layout, as a download leaves it (``conformance.hub_model``, the
    one writer). Returns {file: sha256}."""
    from mapnav_runner.conformance import hub_model
    return hub_model(cache, repo, files, revision)


@pytest.fixture(scope="session")
def hub_model():
    """``hub_model(cache, repo, {file: text}, revision=REVISION)``: a model in a hub-layout model cache."""
    return _hub_model


FAMILY_PLUGIN = '''"""A method plug-in of the runner's tests: two perception model families that only it registers."""
from mapnav_toolkit.semantic_families import DETECTION_ROLE, SEGMENTATION_ROLE, ModelFamily, register

DEFAULTS = {"do_resize": True, "size": {"height": 8, "width": 8}, "resample": 2, "do_center_crop": False,
            "crop_size": None, "do_rescale": True, "rescale_factor": 1 / 255, "do_normalize": True,
            "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5]}


def no_runtime(*args):
    raise RuntimeError("the runner's tests run no model")


for role, name in ((SEGMENTATION_ROLE, "runner_test_segmenter"), (DETECTION_ROLE, "runner_test_detector")):
    register(ModelFamily(role=role, name=name, model_type=name, model_classes=("RunnerTestModel",),
                         processors=frozenset({"RunnerTestProcessor"}), preprocessing_defaults=DEFAULTS,
                         source="the runner's tests", module=__name__, backend=no_runtime, decode=no_runtime))
'''


@pytest.fixture
def family_plugin(tmp_path, monkeypatch):
    """A method plug-in module (``FAMILY_PLUGIN``) importable here, from a folder of its own, that registers the model
    families runner_test_segmenter and runner_test_detector; the registry and sys.modules forget it after the test.
    Returns (its module name, its file)."""
    from mapnav_toolkit import semantic_families
    folder = tmp_path / "method_plugins"
    folder.mkdir()
    (folder / "runner_test_family_plugin.py").write_text(FAMILY_PLUGIN)
    monkeypatch.syspath_prepend(str(folder))
    monkeypatch.setattr(semantic_families, "_REGISTRY", {role: dict(families) for role, families
                                                         in semantic_families._REGISTRY.items()})
    yield "runner_test_family_plugin", folder / "runner_test_family_plugin.py"
    sys.modules.pop("runner_test_family_plugin", None)


@pytest.fixture(scope="session")
def built_inputs(tmp_path_factory, empty_model_cache):
    """Area C inputs with their semantics: a stand-in configuration naming two stand-in models of the built-in
    families, whose files are in a stand-in model cache (the toolkit checks files and their sha256, not what they
    hold). Shared by the session: a test that changes inputs changes a copy."""
    from mapnav_runner import inputs, machine
    here = tmp_path_factory.mktemp("semantics")
    doc = {"device": "cpu",
           "segmentation": {"name": f"org/seg-model@{REVISION}", "architecture": "segformer",
                            "files_sha256": _hub_model(here / "hub", "org/seg-model",
                                                       {"config.json": "{}", "model.bin": "s"}),
                            "label_map": {"sidewalk": "pedestrian_surface"}, "minimum_probability": 0.5},
           "detection": {"name": f"org/det-model@{REVISION}", "architecture": "owlvit",
                         "files_sha256": _hub_model(here / "hub", "org/det-model",
                                                    {"config.json": "{}", "model.bin": "d"}),
                         "queries": [{"text": "a person", "category": "person"}], "minimum_score": 0.2,
                         "nms_iou": 0.5, "maximum_objects": 8}}
    (here / "semantics.json").write_text(json.dumps(doc))
    root = tmp_path_factory.mktemp("inputs") / "area_C"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(inputs, "SEMANTICS_CONFIG", here / "semantics.json")
        record = inputs.build("C", machine.Machine(model_cache=here / "hub"), root=root)
    assert record["missing_method_inputs"] == [] and inputs.SEMANTICS in record["outputs"]
    return root


@pytest.fixture(params=["default", "sigint_ignored"])
def stop_disposition(request):
    """The test process's SIGINT disposition, set for one test and restored after it: ``default`` (a terminal's run)
    or ``sigint_ignored`` (a run started in the background by a shell without job control, ``nohup ... &``, or a
    batch scheduler: every child inherits the ignored signal). A method the runner starts must be stoppable either
    way (``sandbox.default_stop_signals``). Returns the name."""
    import signal
    before = signal.getsignal(signal.SIGINT)
    if request.param == "sigint_ignored":
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        yield request.param
    finally:
        signal.signal(signal.SIGINT, before)
