"""YOLO-World (``yolo_world``): open-vocabulary object detection by Ultralytics' YOLOv8-Worldv2, as a method plug-in.

A method plug-in, not a built-in family, because of its separate runtime (ultralytics, Ultralytics' fork of CLIP,
OpenCV; configs/requirements/requirements-perception-yolo-world.txt, installed in two steps so that one distribution provides cv2) and its
license. Importing this module registers the family; at its top level it imports only the standard library and the
toolkit, so the runner can import it in an environment without torch or ultralytics. ultralytics, clip and cv2 are
imported inside the backend factory and the preparation's call.

License: ultralytics 8.4.170, the CLIP fork (github.com/ultralytics/CLIP at commit a13192f8) and the YOLO-World v2
weights are AGPL-3.0 (Ultralytics offers an Enterprise License instead); OpenAI's CLIP code is MIT and the ViT-B/32
weights carry no license file of their own. A run with this family uses those packages and weights under their
terms; this module, part of this repository, only calls them.

Using it (data/assets/README.md): the configuration names the family as its detection ``architecture``, e.g.
data/assets/perception/variants/yolo_world_s.json; the two files are not on the Hugging Face Hub, so the configuration's
``sources`` give their URLs and ``./mapnav models --fetch`` puts them in the machine's file store; a run names this
module with this repository's ``framework/plugins/`` folder on the runner's import path:

    PYTHONPATH=framework/plugins ./mapnav inputs --area C --semantics data/assets/perception/variants/yolo_world_s.json \\
        --root <folder> --method-plugin mapnav_yolo_world
    PYTHONPATH=framework/plugins ./mapnav run --harness mip_nav --episode ... --inputs <folder> --method-plugin mapnav_yolo_world ...

What it reproduces, from ultralytics 8.4.170's predict path (``scripts/perception_parity.py`` compares it with the
library):

- the model folder (``declaration``, the ``metadata`` hook): exactly the checkpoint ``yolov8{s,m,l,x}-worldv2.pt``
  and the text encoder ``ViT-B-32.pt``; both torch zip archives, the checkpoint's pickle naming ``WorldModel`` and
  ``WorldDetect`` (read with ``pickletools``, nothing unpickled), the encoder a TorchScript archive;
- the frame (``YoloWorldPreparation``, the ``preparation`` hook): ``LetterBox(640, auto=True, stride=32)`` (scale to
  fit 640, keep the aspect, pad to a multiple of 32, centred, value 114; 1280 x 720 becomes 640 x 384), resized with
  ``cv2.resize(INTER_LINEAR)`` only when the size changes, as LetterBox does, in RGB (the library letterboxes BGR and
  flips; per-channel steps make them equal), then float32 / 255, channels first;
- the queries: encoded once by the CLIP fork from the local ``ViT-B-32.pt`` (``build_text_model("clip:<file>")``,
  never by name, which would download) on the CPU in float32; a query of more than 77 tokens is refused when the
  backend loads (CLIP would cut it);
- the model (``UltralyticsYoloWorld``): ``load_checkpoint`` (pickle: the file's sha256 is checked before), checked
  as a ``WorldModel`` with a ``WorldDetect`` head, stride 32 and image size 640, run through
  ``AutoBackend(fp16=False, fuse=True, channels_last=False)``; its raw output (1, 4 + Q, N): (cx, cy, w, h) in
  letterboxed input pixels and per-query scores, sigmoid already applied, with the input's (height, width);
- ``decode``: per candidate the best query and its score; the box's corners with the letterbox undone as
  ``scale_boxes`` does (gain = min(h_in / H, w_in / W), pad = round((in - round(frame * gain)) / 2 - 0.1)), not
  clipped. The library's own predict also clips, thresholds (score > conf) and suppresses per query with
  torchvision; the shared code thresholds (score >= minimum_score) and suppresses per category itself.

The runtime (``RUNTIME``) pins its packages, and the backend refuses to load when any distribution but
opencv-python-headless provides ``cv2`` (``require_one_cv2``): ultralytics declares opencv-python, the build with a
GUI, which pip installs into the same ``cv2/`` folder, so the pin of the headless build would not say which one
``import cv2`` loads.

Process-wide state: ultralytics reads its settings when it is first imported, writes a settings file and changes
numpy's and torch's print options, OpenCV's thread count, ``NUMEXPR_MAX_THREADS`` and some logging variables. Two of
its import's effects last for the whole process:

- ``OMP_NUM_THREADS``: ultralytics sets it to 1 when it is unset, and it always is in the method's environment (the
  runner's allow-list has no such variable); the backend sets it to 1 itself before the import, as a variable its
  runtime declares, so a run's provenance shows it and the shared code checks it (a value set before is replaced).
  It does not change this process's torch threads (torch is imported, and its thread pool made, before), but every
  child process started afterwards inherits it (the gateways' CLI children get an allow-listed environment without
  it);
- ``torch.save``: ``ultralytics.utils`` replaces it, for the whole process, with a wrapper that retries a failed save
  three times (``ultralytics.utils.patches.torch_save``).

The backend imports ultralytics only after setting ``YOLO_CONFIG_DIR`` to a new temporary folder (a location: not
recorded) and the variables its runtime declares (offline: no network probe, telemetry or update check; no package
installs; quiet; ``OMP_NUM_THREADS``), and refuses to load when ultralytics was imported before with other settings.
It avoids the library's ``YOLOWorld`` wrapper (it sets ``CUBLAS_WORKSPACE_CONFIG``) and its predictor (it selects the
CUDA device process-wide, and on the CPU sets torch's thread count; scripts/perception_parity.json records both in
its library arm).
"""
from __future__ import annotations

import atexit
from dataclasses import dataclass
import importlib.metadata
import io
import os
from pathlib import Path
import pickletools
import re
import shutil
import sys
import tempfile
import zipfile

from mapnav_toolkit.semantic_families import (DETECTION_ROLE, FamilyRuntime, ModelFamily, PerceptionCapabilityError,
                                              PerceptionInferenceError, all_finite, register, require_runtime)

NAME = "yolo_world"
CHECKPOINT_RE = re.compile(r"^yolov8[smlx]-worldv2\.pt$")
TEXT_ENCODER = "ViT-B-32.pt"
CHECKPOINT_CLASSES = ("ultralytics.nn.tasks WorldModel", "ultralytics.nn.modules.head WorldDetect")
IMAGE_SIZE, STRIDE, PAD_VALUE = 640, 32, 114        # LetterBox at predict: imgsz, model stride, padding value
CONTEXT_LENGTH = 77                                 # CLIP's positions, start and end tokens included
CV2_DISTRIBUTION = "opencv-python-headless"         # the one distribution that may provide cv2
SETTINGS = (("YOLO_OFFLINE", "1"), ("YOLO_AUTOINSTALL", "False"), ("YOLO_VERBOSE", "False"))   # ultralytics' own
RUNTIME = FamilyRuntime(
    label="ultralytics_local_files_only",
    packages=(("torch", "2.7.0"), ("torchvision", "0.22.0"), ("ultralytics", "8.4.170"),
              ("clip", "1.0@a13192f8cb767260d7dfd98c843b0716593169e7"), (CV2_DISTRIBUTION, "5.0.0.93")),
    environment=SETTINGS + (("OMP_NUM_THREADS", "1"),))     # what importing ultralytics sets when it is unset
_CONFIG_DIR: list = []                              # the YOLO_CONFIG_DIR this module set, once per process


def _files(directory: Path) -> tuple[Path, Path]:
    """The folder's checkpoint and text encoder; any other content is refused."""
    names = sorted(p.name for p in Path(directory).iterdir())
    checkpoints = [name for name in names if CHECKPOINT_RE.match(name)]
    if len(checkpoints) != 1 or sorted(set(names) - set(checkpoints)) != [TEXT_ENCODER]:
        raise PerceptionCapabilityError(f"object_detection {NAME} model folder must hold exactly one "
                                        f"yolov8{{s,m,l,x}}-worldv2.pt and {TEXT_ENCODER}, not {names}")
    return Path(directory) / checkpoints[0], Path(directory) / TEXT_ENCODER


STRING_OPCODES = ("SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE")


def pickled_classes(data: bytes) -> set[str]:
    """The ``module name`` of every class a pickle refers to, read with ``pickletools`` (nothing is unpickled):
    GLOBAL's argument, and STACK_GLOBAL's two strings, pushed just before it, fresh or from the memo."""
    out, strings, memo, last = set(), [], {}, None      # last: the string the previous opcode pushed, if one
    for op, arg, _ in pickletools.genops(data):
        if op.name == "GLOBAL":
            out.add(arg)                                # "module name"
            last = None
        elif op.name in STRING_OPCODES:
            strings.append(arg)
            last = arg
        elif op.name == "MEMOIZE":                      # memoizes the top of the stack, which stays
            memo[len(memo)] = last
        elif op.name in ("BINPUT", "LONG_BINPUT", "PUT"):
            memo[int(arg)] = last
        elif op.name in ("BINGET", "LONG_BINGET", "GET"):
            last = memo.get(int(arg))
            if isinstance(last, str):
                strings.append(last)
        else:
            if op.name == "STACK_GLOBAL" and len(strings) >= 2:
                out.add(f"{strings[-2]} {strings[-1]}")
            last = None
    return out


def declaration(directory: Path, family: ModelFamily) -> dict:
    """The ``metadata`` hook: the folder is a YOLO-World checkpoint and a CLIP text encoder, checked without
    unpickling anything: both torch zip archives, the checkpoint's ``data.pkl`` naming ``WorldModel`` and
    ``WorldDetect``, the encoder a TorchScript archive (its ``constants.pkl`` and ``code/``)."""
    checkpoint, encoder = _files(directory)
    try:
        with zipfile.ZipFile(checkpoint) as archive:
            pickles = [name for name in archive.namelist() if name.endswith("/data.pkl")]
            classes = pickled_classes(archive.read(pickles[0])) if len(pickles) == 1 else set()
        with zipfile.ZipFile(encoder) as archive:
            members = archive.namelist()
    except (OSError, zipfile.BadZipFile, ValueError) as exc:
        raise PerceptionCapabilityError(f"object_detection {NAME} model files are not torch archives "
                                        f"({type(exc).__name__})") from None
    missing = [name for name in CHECKPOINT_CLASSES if name not in classes]
    if missing:
        raise PerceptionCapabilityError(f"object_detection {checkpoint.name} is not a YOLO-World checkpoint: its "
                                        f"pickle names no {missing}")
    if not any(m.endswith("/constants.pkl") for m in members) or not any("/code/" in m for m in members):
        raise PerceptionCapabilityError(f"object_detection {TEXT_ENCODER} is not a TorchScript CLIP archive")
    return {}


@dataclass(frozen=True)
class YoloWorldPreparation:
    """ultralytics' predict preprocessing for one frame: ``LetterBox(image_size, auto=True, stride)`` with
    ``pad_value``, float32 / 255, channels first: ``pixel_values`` (1, 3, h_in, w_in) and the frame (H, W)."""
    image_size: int
    stride: int
    pad_value: int

    @classmethod
    def from_model(cls, directory: Path, family: ModelFamily) -> "YoloWorldPreparation":
        """The predict path's constants (the checkpoint's image size is checked when the backend loads it)."""
        return cls(IMAGE_SIZE, STRIDE, PAD_VALUE)

    def geometry(self, height: int, width: int) -> tuple[tuple[int, int], tuple[int, int, int, int]]:
        """LetterBox's resized size (width, height) and padding (top, bottom, left, right) for a frame."""
        r = min(self.image_size / height, self.image_size / width)
        new_unpad = round(width * r), round(height * r)
        dw = (self.image_size - new_unpad[0]) % self.stride / 2
        dh = (self.image_size - new_unpad[1]) % self.stride / 2
        return new_unpad, (round(dh - 0.1), round(dh + 0.1), round(dw - 0.1), round(dw + 0.1))

    def __call__(self, rgb_png: bytes):
        import numpy as np
        from PIL import Image
        with Image.open(io.BytesIO(rgb_png)) as opened:
            image = np.array(opened.convert("RGB"))
        height, width = image.shape[:2]
        (new_w, new_h), (top, bottom, left, right) = self.geometry(height, width)
        if (width, height) != (new_w, new_h):
            import cv2
            image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        padded = np.full((new_h + top + bottom, new_w + left + right, 3), self.pad_value, dtype=np.uint8)
        padded[top:top + new_h, left:left + new_w] = image
        pixel_values = np.ascontiguousarray(padded.transpose(2, 0, 1)[None]).astype(np.float32) / np.float32(255)
        return pixel_values, (height, width)


def query_tokens(tokenize, queries) -> None:
    """Refuse a query CLIP would cut: more than ``CONTEXT_LENGTH`` tokens with the start and end tokens (``tokenize``
    is ``clip.tokenize``, which raises RuntimeError past the context unless told to truncate)."""
    long = []
    for text in queries:
        try:
            tokenize([text], context_length=CONTEXT_LENGTH, truncate=False)
        except RuntimeError:
            long.append(text)
    if long:
        raise PerceptionCapabilityError(f"{NAME} queries longer than {CONTEXT_LENGTH} tokens (start and end "
                                        f"included): {long}")


def _normalized(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def require_one_cv2() -> None:
    """Refuse when a distribution other than ``CV2_DISTRIBUTION`` provides the ``cv2`` package (read with
    ``importlib.metadata``, importing nothing): they would share one ``cv2/`` folder."""
    others = sorted({_normalized(name) for name in importlib.metadata.packages_distributions().get("cv2", [])}
                    - {CV2_DISTRIBUTION})
    if others:
        raise PerceptionCapabilityError(f"{NAME}: cv2 must come from {CV2_DISTRIBUTION} alone, but {others} also "
                                        "provide it (uninstall them; configs/requirements/requirements-perception-yolo-world.txt)")


def _import_ultralytics():
    """ultralytics, imported once per process after its settings variables are set (``YOLO_CONFIG_DIR``: a new
    temporary folder; the runtime's environment); refused when it was imported before with other settings."""
    if "ultralytics" not in sys.modules:
        _CONFIG_DIR.append(tempfile.mkdtemp(prefix="mapnav-ultralytics-"))
        atexit.register(shutil.rmtree, _CONFIG_DIR[-1], True)          # its settings file goes with the process
        os.environ["YOLO_CONFIG_DIR"] = _CONFIG_DIR[-1]
        os.environ.update(dict(RUNTIME.environment))
    elif not _CONFIG_DIR:
        raise PerceptionCapabilityError(f"{NAME}: ultralytics was imported before its backend set its settings "
                                        "(offline, no installs, a configuration folder of its own)")
    import ultralytics.utils as settings
    config = Path(_CONFIG_DIR[-1]).resolve()
    if settings.ONLINE or settings.AUTOINSTALL or config not in Path(settings.SETTINGS_FILE).resolve().parents:
        raise PerceptionCapabilityError(f"{NAME}: ultralytics runs with other settings (online {settings.ONLINE}, "
                                        f"auto-install {settings.AUTOINSTALL}, settings file outside {config})")
    return settings


class UltralyticsYoloWorld:
    """Production backend: the queries are checked and encoded from the local text encoder, then the checkpoint is
    loaded and checked, before any frame."""

    def __init__(self, asset, device: str, queries: tuple[str, ...]):
        require_one_cv2()
        torch = require_runtime(device, ("torch", "ultralytics", "clip", "cv2"))
        _import_ultralytics()
        import clip
        from ultralytics.nn.autobackend import AutoBackend
        from ultralytics.nn.modules.head import WorldDetect
        from ultralytics.nn.tasks import WorldModel, load_checkpoint
        from ultralytics.nn.text_model import build_text_model
        query_tokens(clip.tokenize, queries)
        checkpoint, encoder = _files(Path(asset.model_dir))
        if ":" in str(encoder):                         # build_text_model splits "clip:<file>" at ":"
            raise PerceptionCapabilityError(f"{NAME}: the text encoder's path may not contain ':' ({encoder})")
        world, _ = load_checkpoint(str(checkpoint))     # CPU, float32, eval
        if (not isinstance(world, WorldModel) or not isinstance(world.model[-1], WorldDetect)
                or int(world.stride.max()) != STRIDE or world.args.get("imgsz") != IMAGE_SIZE):
            raise PerceptionCapabilityError(f"{NAME}: {checkpoint.name} is not a YOLO-World model of stride {STRIDE} "
                                            f"and image size {IMAGE_SIZE}")
        world.clip_model = build_text_model(f"clip:{encoder}", device=torch.device("cpu"))
        world.set_classes(list(queries))
        world.clip_model = None
        self._torch, self._device = torch, torch.device(device)
        self._net = AutoBackend(world, device=self._device, fp16=False, fuse=True, verbose=False,
                                channels_last=False).eval()
        model = self._net.backend.model                 # the fused model (``world``, unless AutoBackend copied it)
        model.txt_feats = model.txt_feats.to(self._device)        # a plain attribute: .to(device) did not move it

    def __call__(self, pixel_values):
        with self._torch.inference_mode():
            output = self._net(self._torch.from_numpy(pixel_values).to(self._device))[0]
        return output.detach().float().cpu().numpy(), tuple(int(v) for v in pixel_values.shape[2:])


def decode(output, queries: int, frame: tuple[int, int]):
    """``(y (1, 4 + queries, N), (h_in, w_in))`` of the one image as (query, score, box) per candidate: the best
    query, its score and the box's corners in frame pixels, the letterbox undone as ``scale_boxes`` does."""
    import numpy as np
    if not isinstance(output, tuple) or len(output) != 2:
        raise PerceptionInferenceError("detection output must be (predictions, input size)")
    y, size = output
    if (getattr(y, "ndim", None) != 3 or y.shape[0] != 1 or y.shape[1] != 4 + queries
            or not isinstance(size, tuple) or len(size) != 2
            or any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in size) or not all_finite(y)):
        raise PerceptionInferenceError("detection output does not match the configured queries")
    y = y[0].astype("float64")
    scores = y[4:]
    if np.any(scores < 0) or np.any(scores > 1) or np.any(y[2:4] < 0):
        raise PerceptionInferenceError("detection scores or box sizes are out of range")
    query = scores.argmax(axis=0)
    (h_in, w_in), (height, width) = size, frame
    gain = min(h_in / height, w_in / width)
    pad_x = round((w_in - round(width * gain)) / 2 - 0.1)
    pad_y = round((h_in - round(height * gain)) / 2 - 0.1)
    cx, cy, w, h = y[:4]
    box = np.stack(((cx - w / 2 - pad_x) / gain, (cy - h / 2 - pad_y) / gain, (cx + w / 2 - pad_x) / gain,
                    (cy + h / 2 - pad_y) / gain), axis=1)
    return query, scores[query, np.arange(len(query))], box


register(ModelFamily(
    role=DETECTION_ROLE, name=NAME, model_type="yolov8-worldv2", model_classes=("WorldModel",),
    processors=frozenset(), preprocessing_defaults={},
    source="ultralytics 8.4.170: predict's LetterBox (auto), WorldModel and WorldDetect output, scale_boxes; text "
           "encoded by the CLIP fork at a13192f8",
    module=__name__, backend=UltralyticsYoloWorld, decode=decode, metadata=declaration,
    preparation=YoloWorldPreparation.from_model, runtime=RUNTIME))
