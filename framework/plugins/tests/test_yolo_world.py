"""The YOLO-World method plug-in (framework/plugins/mapnav_yolo_world.py), offline: what it imports at its top level, its
registration, the model folder check, the letterbox, the decoding, the query limit, the order in which it sets
ultralytics' settings and imports it, and its production backend on stand-in torch, ultralytics and clip modules.
Parity with ultralytics itself is scripts/perception_parity.py's (it needs the pinned environment)."""
import ast
import importlib
import importlib.abc
import importlib.machinery
import importlib.metadata
import io
import os
from pathlib import Path
import subprocess
import sys
import types
import zipfile

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]          # this checkout
PLUGINS = ROOT / "framework" / "plugins"
from mapnav_toolkit import semantic_families
from mapnav_toolkit.runtime import PerceptionCapabilityError
from mapnav_toolkit.semantic_families import DETECTION_ROLE, PerceptionInferenceError

MODULE = "mapnav_yolo_world"
VARIABLES = ("YOLO_CONFIG_DIR", "YOLO_OFFLINE", "YOLO_AUTOINSTALL", "YOLO_VERBOSE", "OMP_NUM_THREADS")


@pytest.fixture
def plugin(monkeypatch):
    """The plug-in imported afresh into a copy of the registry; its settings record and the variables its backend
    sets are restored afterwards."""
    monkeypatch.setattr(semantic_families, "_REGISTRY", semantic_families.registry())
    monkeypatch.delitem(sys.modules, MODULE, raising=False)
    for name in VARIABLES:
        monkeypatch.setenv(name, "restored after the test")
        monkeypatch.delenv(name)
    module = importlib.import_module(MODULE)
    assert Path(module.__file__) == PLUGINS / f"{MODULE}.py"
    return module


def png_of(rgb) -> bytes:
    stream = io.BytesIO()
    Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(stream, format="PNG")
    return stream.getvalue()


# -- the module ------------------------------------------------------------------------------------------------------


def test_its_top_level_imports_only_the_standard_library_and_the_toolkit():
    """The runner imports every method plug-in in its own environment, which need not have torch or ultralytics:
    the model libraries are imported inside the backend and the preparation only, never with the module."""
    tree = ast.parse((PLUGINS / f"{MODULE}.py").read_text())
    top = [alias.name if isinstance(node, ast.Import) else node.module for node in tree.body
           if isinstance(node, (ast.Import, ast.ImportFrom)) for alias in node.names]
    assert top and all(name.split(".")[0] in sys.stdlib_module_names or name == "__future__"
                       or name.startswith("mapnav_toolkit.") for name in top), top
    path = [str(ROOT / "framework" / package / "src") for package in ("toolkit", "eval")] + [str(PLUGINS)]
    probe = subprocess.run([sys.executable, "-B", "-c", (
        f"import sys; sys.path[:0] = {path!r}; import {MODULE}; "
        "print(sorted(m for m in ('ultralytics', 'clip', 'cv2', 'torch', 'torchvision') if m in sys.modules))")],
        capture_output=True, text=True, env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"})
    assert probe.returncode == 0, probe.stderr[-2000:]
    assert probe.stdout.strip() == "[]"


def test_it_registers_yolo_world_with_its_hooks_and_pinned_runtime(plugin):
    family = semantic_families.get(DETECTION_ROLE, "yolo_world")
    assert family.module == MODULE and not semantic_families.is_built_in(family)
    assert (family.metadata, family.preparation, family.backend, family.decode) == (
        plugin.declaration, plugin.YoloWorldPreparation.from_model, plugin.UltralyticsYoloWorld, plugin.decode)
    assert (family.processors, dict(family.preprocessing_defaults)) == (frozenset(), {})
    assert family.runtime.label == "ultralytics_local_files_only"
    assert dict(family.runtime.packages) == {
        "torch": "2.7.0", "torchvision": "0.22.0", "ultralytics": "8.4.170",
        "clip": "1.0@a13192f8cb767260d7dfd98c843b0716593169e7", "opencv-python-headless": "5.0.0.93"}
    assert dict(family.runtime.environment) == {"YOLO_OFFLINE": "1", "YOLO_AUTOINSTALL": "False",
                                                "YOLO_VERBOSE": "False", "OMP_NUM_THREADS": "1"}
    assert dict(plugin.SETTINGS) == {name: value for name, value in family.runtime.environment
                                     if name.startswith("YOLO_")}
    assert "AGPL-3.0" in plugin.__doc__ and "OMP_NUM_THREADS" in plugin.__doc__ and "torch.save" in plugin.__doc__


@pytest.mark.parametrize("providers, refused", [
    (["opencv-python-headless"], None),
    (["opencv-python-headless", "opencv-python-headless"], None),                  # one distribution, two paths
    (["opencv-python-headless", "opencv-python"], ["opencv-python"]),
    (["opencv_contrib_python", "opencv-python-headless"], ["opencv-contrib-python"]),
    (["opencv-python"], ["opencv-python"]),
], ids=["headless", "headless_twice", "gui_build_too", "contrib_build_too", "gui_build_only"])
def test_a_second_distribution_of_cv2_is_refused(plugin, monkeypatch, providers, refused):
    """ultralytics declares opencv-python, which pip installs into the same cv2/ folder as the pinned headless build:
    any distribution but opencv-python-headless that provides cv2 is refused, in one line, before the backend
    imports anything (no torch here)."""
    monkeypatch.setattr(importlib.metadata, "packages_distributions", lambda: {"cv2": providers, "PIL": ["pillow"]})
    if refused is None:
        plugin.require_one_cv2()
        return
    message = (f"yolo_world: cv2 must come from opencv-python-headless alone, but {refused} also provide it "
               "(uninstall them; configs/requirements/requirements-perception-yolo-world.txt)")
    for check in (plugin.require_one_cv2, lambda: plugin.UltralyticsYoloWorld(_asset("/nowhere"), "cpu", ("a dog",))):
        with pytest.raises(PerceptionCapabilityError) as caught:
            check()
        assert str(caught.value) == message


# -- the model folder -------------------------------------------------------------------------------------------------

# Hand-written pickles that name the checkpoint's classes, never unpickled: protocol 2 (GLOBAL, as the checkpoint is
# written) and protocol 4 (STACK_GLOBAL with memoized strings).
GLOBALS_2 = (b"\x80\x02cultralytics.nn.tasks\nWorldModel\nq\x00cultralytics.nn.modules.head\nWorldDetect\nq\x01"
             b"\x86q\x02.")


def _short(text: str) -> bytes:
    return b"\x8c" + bytes([len(text)]) + text.encode()


def _protocol_4(head_class: str) -> bytes:
    """Two classes from fresh strings, then the first again from the memo (BINGET 0 and 1), as a tuple."""
    return (b"\x80\x04" + _short("ultralytics.nn.tasks") + b"\x94" + _short("WorldModel") + b"\x94\x93\x94"
            + _short("ultralytics.nn.modules.head") + b"\x94" + _short(head_class) + b"\x94\x93\x94"
            + b"h\x00h\x01\x93\x94\x87\x94.")


GLOBALS_4, GLOBALS_4_WRONG = _protocol_4("WorldDetect"), _protocol_4("Detect")


def model_folder(root: Path, *, checkpoint="yolov8s-worldv2.pt", data=GLOBALS_2, encoder=True, extra=None,
                 torchscript=True) -> Path:
    root.mkdir(parents=True)
    stem = Path(checkpoint).stem
    with zipfile.ZipFile(root / checkpoint, "w") as archive:
        archive.writestr(f"{stem}/data.pkl", data)
        archive.writestr(f"{stem}/data/0", b"\x00" * 8)
    if encoder:
        with zipfile.ZipFile(root / "ViT-B-32.pt", "w") as archive:
            archive.writestr("ViT-B-32/data.pkl", b"\x80\x02}q\x00.")
            if torchscript:
                archive.writestr("ViT-B-32/constants.pkl", b"\x80\x02).")
                archive.writestr("ViT-B-32/code/__torch__/model.py", "class CLIP: pass\n")
    if extra:
        (root / extra).write_bytes(b"undeclared")
    return root


def test_the_pickle_scan_reads_both_protocols_without_unpickling(plugin):
    expected = {"ultralytics.nn.tasks WorldModel", "ultralytics.nn.modules.head WorldDetect"}
    assert plugin.pickled_classes(GLOBALS_2) == expected
    assert plugin.pickled_classes(GLOBALS_4) == expected
    assert "ultralytics.nn.modules.head WorldDetect" not in plugin.pickled_classes(GLOBALS_4_WRONG)


def test_a_model_folder_of_a_checkpoint_and_a_text_encoder_is_accepted(tmp_path, plugin):
    family = semantic_families.get(DETECTION_ROLE, "yolo_world")
    for name, data in (("yolov8s-worldv2.pt", GLOBALS_2), ("yolov8x-worldv2.pt", GLOBALS_4)):
        assert plugin.declaration(model_folder(tmp_path / name, checkpoint=name, data=data), family) == {}


@pytest.mark.parametrize("folder, message", [
    (dict(extra="README.md"), "must hold exactly one yolov8{s,m,l,x}-worldv2.pt and ViT-B-32.pt"),
    (dict(encoder=False), "must hold exactly one"),
    (dict(checkpoint="yolov8n-worldv2.pt"), "must hold exactly one"),
    (dict(checkpoint="yolov8s-world.pt"), "must hold exactly one"),
    (dict(data=GLOBALS_4_WRONG), "is not a YOLO-World checkpoint: its pickle names no "
                                 "['ultralytics.nn.modules.head WorldDetect']"),
    (dict(data=b"\x80\x02}q\x00."), "is not a YOLO-World checkpoint"),
    (dict(torchscript=False), "ViT-B-32.pt is not a TorchScript CLIP archive"),
], ids=["extra_file", "no_encoder", "nano_checkpoint", "v1_checkpoint", "no_world_detect", "no_classes",
        "encoder_not_torchscript"])
def test_a_folder_that_is_not_yolo_world_is_refused(tmp_path, plugin, folder, message):
    family = semantic_families.get(DETECTION_ROLE, "yolo_world")
    with pytest.raises(PerceptionCapabilityError, match=re_escape(message)):
        plugin.declaration(model_folder(tmp_path / "m", **folder), family)


def test_a_checkpoint_that_is_not_an_archive_is_refused(tmp_path, plugin):
    folder = model_folder(tmp_path / "m")
    (folder / "yolov8s-worldv2.pt").write_bytes(b"not a zip archive")
    with pytest.raises(PerceptionCapabilityError, match="are not torch archives"):
        plugin.declaration(folder, semantic_families.get(DETECTION_ROLE, "yolo_world"))


def re_escape(text):
    import re
    return re.escape(text)


# -- the letterbox ----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("frame, resized, padding", [
    ((720, 1280), (640, 360), (12, 12, 0, 0)), ((1280, 720), (360, 640), (0, 0, 12, 12)),
    ((480, 640), (640, 480), (0, 0, 0, 0)), ((500, 500), (640, 640), (0, 0, 0, 0)),
    ((333, 1000), (640, 213), (5, 6, 0, 0)), ((384, 640), (640, 384), (0, 0, 0, 0))])
def test_the_letterbox_geometry_is_ultralytics(plugin, frame, resized, padding):
    """LetterBox(640, auto=True, stride=32): scale to fit, pad each side to a multiple of 32, centred, the odd pixel
    at the bottom (right): round(d - 0.1), round(d + 0.1)."""
    assert plugin.YoloWorldPreparation(640, 32, 114).geometry(*frame) == (resized, padding)


def test_a_frame_that_needs_no_resize_is_only_padded_and_scaled(plugin):
    """A 480 x 640 frame at r = 1 needs no cv2 call: the input is the frame / 255, float32, channels first."""
    prepare = plugin.YoloWorldPreparation.from_model(Path("."), None)
    assert prepare == plugin.YoloWorldPreparation(640, 32, 114)
    rgb = np.random.default_rng(4).integers(0, 256, (480, 640, 3), dtype=np.uint8)
    pixels, frame = prepare(png_of(rgb))
    assert frame == (480, 640) and pixels.shape == (1, 3, 480, 640) and pixels.dtype == np.float32
    assert np.array_equal(pixels[0].transpose(1, 2, 0), rgb.astype(np.float32) / np.float32(255))


def test_a_wide_frame_is_resized_by_opencv_and_padded_with_114(plugin):
    cv2 = pytest.importorskip("cv2")
    rgb = np.random.default_rng(5).integers(0, 256, (720, 1280, 3), dtype=np.uint8)
    pixels, frame = plugin.YoloWorldPreparation(640, 32, 114)(png_of(rgb))
    assert frame == (720, 1280) and pixels.shape == (1, 3, 384, 640)
    image = pixels[0].transpose(1, 2, 0)
    assert np.array_equal(image[:12], np.full((12, 640, 3), np.float32(114) / np.float32(255)))
    assert np.array_equal(image[372:], np.full((12, 640, 3), np.float32(114) / np.float32(255)))
    resized = cv2.resize(rgb, (640, 360), interpolation=cv2.INTER_LINEAR)
    assert np.array_equal(image[12:372], resized.astype(np.float32) / np.float32(255))


# -- the decoding -----------------------------------------------------------------------------------------------------


def test_the_letterbox_is_undone_as_scale_boxes_does(plugin):
    """1280 x 720 at 640 x 384: gain 0.5, pad 0 across and 12 down, so X = 2x and Y = 2(y - 12); the best query wins
    and boxes are not clipped."""
    y = np.zeros((1, 4 + 2, 3), dtype=np.float32)
    y[0, :4, 0] = (320, 192, 64, 32)                     # cx, cy, w, h in input pixels
    y[0, 4:, 0] = (0.2, 0.7)
    y[0, :4, 1] = (5, 14, 20, 10)                        # partly in the top padding
    y[0, 4:, 1] = (0.9, 0.1)
    y[0, :4, 2] = (600, 300, 100, 50)
    query, score, box = plugin.decode((y, (384, 640)), 2, (720, 1280))
    assert list(query) == [1, 0, 0] and score == pytest.approx([0.7, 0.9, 0.0])
    assert np.allclose(box[0], (576, 328, 704, 392)) and np.allclose(box[1], (-10, -6, 30, 14))
    assert np.allclose(box[2], (1100, 526, 1300, 626))
    query, score, box = plugin.decode((y[:, :, :1], (480, 640)), 2, (480, 640))     # no letterbox: identity
    assert np.allclose(box[0], (288, 176, 352, 208))


def test_the_padding_is_rounded_as_scale_boxes_rounds_it(plugin):
    """The photograph's geometry, 600 x 512 at 640 x 576: gain 16/15 and 546.13 resized columns, so the padding across
    is round((576 - 546) / 2 - 0.1) = 15, the whole pixels LetterBox added, not (576 - 546.13) / 2."""
    assert plugin.YoloWorldPreparation(640, 32, 114).geometry(600, 512) == ((546, 640), (0, 0, 15, 15))
    y = np.zeros((1, 4 + 1, 1), dtype=np.float32)
    y[0, :, 0] = (288, 320, 100, 200, 0.5)
    _, _, box = plugin.decode((y, (640, 576)), 1, (600, 512))
    assert box[0] == pytest.approx((209.0625, 206.25, 302.8125, 393.75), abs=1e-9)


@pytest.mark.parametrize("output", [
    lambda y: y,
    lambda y: (y, (384,)),
    lambda y: (y, [384, 640]),
    lambda y: (y, (384.0, 640)),
    lambda y: (y[:, :5], (384, 640)),
    lambda y: (np.where(y > 0.5, np.nan, y), (384, 640)),
    lambda y: (y * np.array([1, 1, 1, 1, 2, 2], np.float32)[None, :, None], (384, 640)),
    lambda y: (y * np.array([1, 1, -1, 1, 1, 1], np.float32)[None, :, None], (384, 640)),
], ids=["no_input_size", "size_short", "size_a_list", "size_float", "rows_short", "nan", "score_above_one",
        "negative_width"])
def test_a_malformed_output_is_refused(plugin, output):
    y = np.zeros((1, 6, 4), dtype=np.float32)
    y[0, :4] = 10.0
    y[0, 4:] = 0.6
    with pytest.raises(PerceptionInferenceError):
        plugin.decode(output(y), 2, (720, 1280))


# -- the queries ------------------------------------------------------------------------------------------------------


def test_a_query_clip_would_cut_is_refused(plugin):
    def tokenize(texts, context_length, truncate):
        assert (context_length, truncate) == (77, False)
        if len(texts[0].split()) + 2 > context_length:
            raise RuntimeError(f"Input {texts[0]} is too long for context length {context_length}")
    plugin.query_tokens(tokenize, ("a person", " ".join(["w"] * 75)))
    with pytest.raises(PerceptionCapabilityError, match=re_escape("yolo_world queries longer than 77 tokens (start and "
                                                                  "end included): ['" + " ".join(["w"] * 76))):
        plugin.query_tokens(tokenize, ("a person", " ".join(["w"] * 76)))


# -- ultralytics' settings, then its import ---------------------------------------------------------------------------


class StandInUltralytics(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """``import ultralytics.utils`` reads its settings from the environment when first imported, as the real package
    does: ONLINE unless YOLO_OFFLINE is truthy, AUTOINSTALL unless YOLO_AUTOINSTALL is falsy, the settings file in
    YOLO_CONFIG_DIR/Ultralytics (else the home folder)."""

    truthy = ("1", "true", "yes", "on", "y", "t")

    def find_spec(self, name, path=None, target=None):
        if name in ("ultralytics", "ultralytics.utils"):
            return importlib.machinery.ModuleSpec(name, self, is_package=name == "ultralytics")
        return None

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        if module.__name__ == "ultralytics.utils":
            env = lambda name, default: os.environ.get(name, default).strip().lower()  # noqa: E731
            module.ONLINE = env("YOLO_OFFLINE", "") not in self.truthy
            module.AUTOINSTALL = env("YOLO_AUTOINSTALL", "true") in self.truthy
            folder = os.environ.get("YOLO_CONFIG_DIR") or str(Path.home() / ".config")
            module.SETTINGS_FILE = Path(folder) / "Ultralytics" / "settings.json"


@pytest.fixture
def stand_in_ultralytics(monkeypatch, plugin):
    for name in ("ultralytics", "ultralytics.utils"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    finder = StandInUltralytics()
    monkeypatch.setattr(sys, "meta_path", [finder, *sys.meta_path])
    monkeypatch.setattr(plugin, "_CONFIG_DIR", [])
    yield finder
    for name in ("ultralytics", "ultralytics.utils"):
        sys.modules.pop(name, None)


def test_ultralytics_is_imported_after_its_settings_are_set(plugin, stand_in_ultralytics):
    """The first import happens after YOLO_CONFIG_DIR (a new temporary folder) and the runtime's variables are set:
    offline, no auto-install, the settings file in that folder. A second backend in the process finds it imported
    with those settings."""
    os.environ["OMP_NUM_THREADS"] = "4"                  # a value set before is replaced (the fixture restores it)
    settings = plugin._import_ultralytics()
    folder = Path(plugin._CONFIG_DIR[0])
    assert folder.is_dir() and os.environ["YOLO_CONFIG_DIR"] == str(folder)
    assert {name: os.environ[name] for name in VARIABLES[1:]} == dict(plugin.RUNTIME.environment)
    assert settings.ONLINE is False and settings.AUTOINSTALL is False
    assert folder in settings.SETTINGS_FILE.parents and not str(settings.SETTINGS_FILE).startswith(str(Path.home()))
    assert plugin._import_ultralytics() is settings and len(plugin._CONFIG_DIR) == 1


def test_ultralytics_imported_before_with_other_settings_is_refused(plugin, stand_in_ultralytics):
    import ultralytics.utils                              # noqa: F401  another importer: the home folder's settings
    with pytest.raises(PerceptionCapabilityError, match="ultralytics was imported before its backend set its settings"):
        plugin._import_ultralytics()
    plugin._CONFIG_DIR.append(str(Path(os.environ.get("TMPDIR", "/tmp"))))   # as if this module had imported it
    with pytest.raises(PerceptionCapabilityError, match="ultralytics runs with other settings"):
        plugin._import_ultralytics()


def test_a_wrong_reading_of_the_offline_variable_is_caught(plugin, stand_in_ultralytics, monkeypatch):
    """If ultralytics read YOLO_OFFLINE otherwise (here: only "true" counts), the settings check refuses the run
    rather than letting it probe the network."""
    monkeypatch.setattr(StandInUltralytics, "truthy", ("true",))
    with pytest.raises(PerceptionCapabilityError, match=r"online True"):
        plugin._import_ultralytics()


# -- the production backend on stand-in libraries ---------------------------------------------------------------------


@pytest.fixture
def stand_in_libraries(monkeypatch, plugin, tmp_path):
    """Stand-in torch, clip and ultralytics modules with the calls the backend makes, and the plug-in's settings as if
    it had imported ultralytics itself; returns the log of what the backend did."""
    log = []

    class Tensor:
        def __init__(self, array):
            self.array = np.asarray(array)

        def to(self, device):
            log.append(("to", str(device)))
            return self

        def detach(self):
            return self

        def float(self):
            return Tensor(self.array.astype(np.float32))

        def cpu(self):
            return self

        def numpy(self):
            return self.array

        def max(self):
            return self.array.max()

    class InferenceMode:
        def __enter__(self):
            log.append(("inference_mode",))

        def __exit__(self, *args):
            return False

    def module(name, **attributes):
        made = types.ModuleType(name)
        made.__spec__ = importlib.machinery.ModuleSpec(name, None)
        made.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, made)
        return made

    class WorldDetect:
        pass

    class WorldModel:
        def __init__(self, stride=32, imgsz=640, head=WorldDetect):
            self.model, self.stride, self.args = [head()], Tensor([stride / 4, stride / 2, stride]), {"imgsz": imgsz}
            self.clip_model, self.txt_feats = "a cached encoder", Tensor(np.zeros((1, 80, 512)))

        def set_classes(self, texts):
            log.append(("set_classes", list(texts), self.clip_model))
            self.txt_feats = Tensor(np.ones((1, len(texts), 512)))

    loaded = {"model": WorldModel()}

    def load_checkpoint(path):
        log.append(("load_checkpoint", Path(path).name))
        return loaded["model"], {}

    class AutoBackend:
        def __init__(self, model, **options):
            log.append(("AutoBackend", options))
            self.backend = types.SimpleNamespace(model=model)

        def eval(self):
            return self

        def __call__(self, x):
            log.append(("forward", x.array.shape))
            return [Tensor(np.full((1, 4 + loaded["model"].txt_feats.array.shape[1], 6), 0.5)), "raw head output"]

    def tokenize(texts, context_length, truncate):
        log.append(("tokenize", tuple(texts)))
        if len(texts[0]) > 60:
            raise RuntimeError("too long")

    module("torch", device=lambda name: f"device:{name}", from_numpy=Tensor, inference_mode=InferenceMode,
           cuda=types.SimpleNamespace(is_available=lambda: False, device_count=lambda: 0),
           backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False)))
    module("clip", tokenize=tokenize)
    folder = tmp_path / "ultralytics_settings"
    folder.mkdir()
    module("ultralytics")
    module("ultralytics.utils", ONLINE=False, AUTOINSTALL=False, SETTINGS_FILE=folder / "Ultralytics" / "s.json")
    module("ultralytics.nn")
    module("ultralytics.nn.autobackend", AutoBackend=AutoBackend)
    module("ultralytics.nn.modules")
    module("ultralytics.nn.modules.head", WorldDetect=WorldDetect)
    module("ultralytics.nn.tasks", WorldModel=WorldModel, load_checkpoint=load_checkpoint)
    module("ultralytics.nn.text_model", build_text_model=lambda variant, device: log.append(
        ("build_text_model", variant, device)) or "the local encoder")
    monkeypatch.setattr(plugin, "_CONFIG_DIR", [str(folder)])
    monkeypatch.setattr(importlib.metadata, "packages_distributions", lambda: {"cv2": ["opencv-python-headless"]})
    log.append(("loaded", loaded, WorldModel, WorldDetect))
    return log


def _asset(folder):
    return types.SimpleNamespace(model_dir=str(folder))


def test_the_backend_encodes_the_queries_from_the_local_file_then_loads_and_checks(tmp_path, plugin,
                                                                                  stand_in_libraries):
    log = stand_in_libraries
    loaded, world_model, _ = log.pop()[1:]
    folder = model_folder(tmp_path / "m")
    backend = plugin.UltralyticsYoloWorld(_asset(folder), "cpu", ("a person", "a car"))
    steps = [row[0] for row in log]
    assert steps[:4] == ["tokenize", "tokenize", "load_checkpoint", "build_text_model"]
    assert log[3] == ("build_text_model", f"clip:{folder / 'ViT-B-32.pt'}", "device:cpu")   # by file, on the cpu
    assert log[4] == ("set_classes", ["a person", "a car"], "the local encoder")
    assert loaded["model"].clip_model is None                                             # the encoder is dropped
    assert log[5] == ("AutoBackend", {"device": "device:cpu", "fp16": False, "fuse": True, "verbose": False,
                                      "channels_last": False})
    assert ("to", "device:cpu") in log[6:]                                                # the text features moved
    pixels = np.zeros((1, 3, 384, 640), np.float32)
    y, size = backend(pixels)
    assert size == (384, 640) and y.shape == (1, 6, 6) and y.dtype == np.float32
    assert ("inference_mode",) in log and ("forward", (1, 3, 384, 640)) in log
    query, score, box = plugin.decode((y, size), 2, (720, 1280))
    assert len(query) == 6 and np.allclose(score, 0.5)


@pytest.mark.parametrize("model, message", [
    (dict(stride=16), "is not a YOLO-World model of stride 32 and image size 640"),
    (dict(imgsz=1280), "is not a YOLO-World model of stride 32 and image size 640"),
    (dict(head=object), "is not a YOLO-World model"),
], ids=["stride", "image_size", "head"])
def test_a_checkpoint_of_another_model_is_refused_after_loading(tmp_path, plugin, stand_in_libraries, model, message):
    log = stand_in_libraries
    loaded, world_model, _ = log.pop()[1:]
    loaded["model"] = world_model(**model)
    with pytest.raises(PerceptionCapabilityError, match=re_escape(message)):
        plugin.UltralyticsYoloWorld(_asset(model_folder(tmp_path / "m")), "cpu", ("a person",))
    assert "AutoBackend" not in [row[0] for row in log]


def test_a_long_query_is_refused_before_the_checkpoint_loads(tmp_path, plugin, stand_in_libraries):
    log = stand_in_libraries
    log.pop()
    with pytest.raises(PerceptionCapabilityError, match="yolo_world queries longer than 77 tokens"):
        plugin.UltralyticsYoloWorld(_asset(model_folder(tmp_path / "m")), "cpu", ("a person", "x" * 61))
    assert "load_checkpoint" not in [row[0] for row in log]


def test_a_text_encoder_path_with_a_colon_is_refused(tmp_path, plugin, stand_in_libraries):
    stand_in_libraries.pop()
    with pytest.raises(PerceptionCapabilityError, match="may not contain ':'"):
        plugin.UltralyticsYoloWorld(_asset(model_folder(tmp_path / "a:b")), "cpu", ("a person",))
