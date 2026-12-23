"""Model families of the learned RGB semantics (``mapnav_toolkit.semantics``), registered by role.

A model family holds what is specific to one kind of pretrained model, and nothing else:

- what the model's own metadata must declare: its ``model_type`` and, in ``config.json`` ``architectures``, only
  the model classes the family accepts;
- the image processors it accepts (``preprocessor_config.json``) and their defaults, which the shared
  preprocessing reads (``PREPROCESSING_KEYS``);
- its production backend: a factory that loads the model from its local folder only, importing the heavy
  libraries when it is called, never when the family's module is imported;
- ``decode``: the backend's raw output for one image in the generic form the shared code consumes
  (``ModelFamily``);
- optionally, three hooks for models the shared defaults do not fit: ``metadata`` (the folder's own declaration
  instead of ``config.json``), ``preparation`` (the per-frame model inputs instead of the shared preprocessing) and
  ``runtime`` (exact package pins and the runtime's provenance label, ``FamilyRuntime``).

Everything else is shared, in ``mapnav_toolkit.semantics``: the configuration and the verification of the model
files, the preprocessing machinery, the ground labels (bilinear sampling, softmax and arg-max, the label map), the
thresholds, the per-category non-maximum suppression, the fusion with depth, the accounting and the provenance.

The semantics configuration names each model's family as its ``architecture``: ``semantics.ModelAsset`` refuses a
family that is not registered for its role, naming the registered ones, and ``semantics.SemanticPerception`` takes
each role's family from here. Built-ins: ``segformer`` (ground segmentation, ``segformer.py``) and, for object
detection, ``owlvit`` (``owlvit.py``), ``owlv2`` (``owlv2.py``) and ``grounding_dino`` (``grounding_dino.py``);
importing this package registers them. Any other module registers a family with ``register(ModelFamily(...))``
when it is imported (framework/toolkit/README.md, "Adding a model family"), and an installed distribution adds one
as an entry point of ``map2world.perception`` named ``<role>.<name>`` (``mapnav_eval.extensions``), loaded on the
registry's first use.
"""
from __future__ import annotations

from dataclasses import dataclass
import importlib.metadata
import importlib.util
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Callable, Mapping

from mapnav_eval.extensions import Group

from ..contracts import strict_json_loads
from ..runtime import ContractError, PerceptionCapabilityError

SEGMENTATION_ROLE, DETECTION_ROLE = "ground_segmentation", "object_detection"
ROLES = (SEGMENTATION_ROLE, DETECTION_ROLE)
# The image-processor settings the shared preprocessing reads (semantics.ImagePreprocessing): a family gives its
# processor's default for each, and the model's preprocessor_config.json overrides them.
PREPROCESSING_KEYS = frozenset({"do_resize", "size", "resample", "do_center_crop", "crop_size", "do_rescale",
                                "rescale_factor", "do_normalize", "image_mean", "image_std"})


class PerceptionInferenceError(ContractError):
    """A local perception model invocation failed; no fallback is attempted."""


@dataclass(frozen=True)
class FamilyRuntime:
    """A family's runtime, pinned: what its production backend needs beyond the shared default (torch and
    transformers present, in any version).

    - ``label``: what runs the model (e.g. "transformers_local_files_only"), recorded in its role's provenance and in
      the provenance's ``backend`` (``semantics.SemanticPerception``);
    - ``packages``: ((distribution, version), ...), each distribution once: it must be installed in exactly this
      version, as the distribution spells it (PEP 440 ``==``: a local label such as ``+cpu`` is ignored when the pin
      has none); a version written ``<version>@<40-hex commit>`` is a VCS install whose ``direct_url.json`` names that
      commit. Checked with ``importlib.metadata``, importing nothing (``require_packages``);
    - ``environment``: ((variable, value), ...): the process environment the backend sets for its library before it
      imports it. Recorded, and checked once the backend is made. A location (a path) is not identity and does not
      belong here.
    """
    label: str
    packages: tuple[tuple[str, str], ...]
    environment: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True, eq=False)
class ModelFamily:
    """One model family of one role, under the ``architecture`` name the semantics configuration gives it.

    - ``model_type``, ``model_classes``: the model's ``config.json`` must declare this ``model_type`` and only these
      classes in ``architectures`` (a tuple); a model of another family or with another head is refused, never
      reinterpreted;
    - ``processors``: the accepted ``image_processor_type`` (or legacy ``feature_extractor_type``) values;
      ``preprocessing_defaults``: that processor's default for each of ``PREPROCESSING_KEYS``;
    - ``source``: where the defaults and the decoding come from (the library and version whose code they follow);
    - ``module``: the module that defines the family (its ``__name__``); a family this package does not register
      itself is named in the perception provenance with the sha256 of that module's file;
    - ``backend``: the production backend's factory, ``backend(asset, device)`` for ground segmentation and
      ``backend(asset, device, queries)`` for object detection (``queries``: the configured query texts in order).
      It loads the model from ``asset.model_dir`` with local files only and returns a callable that takes
      ``pixel_values`` (float32, (1, 3, H, W), as the shared preprocessing prepares them), or the inputs of the
      family's ``preparation``, and returns the model's raw output. Offline tests inject factories with the same
      signatures instead;
    - ``decode(output, n, frame)``: one raw output in the generic form; ``n`` is the number of declared classes
      (ground segmentation) or of configured queries (object detection), ``frame`` the frame's (height, width).
      Ground segmentation: per-pixel class logits, an array (n, h, w) on a grid spanning the frame; the shared code
      samples it at frame pixels as bilinear upsampling with ``align_corners=False`` would and takes the softmax.
      Object detection: (query, score, box) over the model's candidates: each candidate's query index (integers,
      (N,)), its score in [0, 1] ((N,)) and its box as pixel corners (x0, y0, x1, y1) of the frame ((N, 4); a box
      may extend past the frame). An output without the family's documented form raises
      ``PerceptionInferenceError``; the shared code checks the generic form again.

    Optional hooks, for models the shared defaults do not fit (None, the default: the shared code's own step;
    ``segformer`` and ``owlvit`` set none, so their records stay as runs recorded them, and ``owlv2`` and
    ``grounding_dino`` set ``preparation`` and ``runtime``):

    - ``metadata(directory, family)``, instead of the shared ``config.json`` check (``semantics._model_config``):
      checks that the verified model folder declares this family, refuses (``PerceptionCapabilityError``) a model of
      another family and returns a mapping; a ground-segmentation family's carries ``id2label`` (the class names);
    - ``preparation(directory, family)``, instead of the shared preprocessing
      (``semantics.ImagePreprocessing.from_model``): reads what it needs from the folder, refuses what it does not
      reproduce and returns a frozen dataclass instance. Its fields are the settings (JSON numbers, strings and
      lists; the role's provenance records them as ``preprocessing``); its call, ``(rgb_png) -> (inputs, (height,
      width))``, decodes the PNG as the shared preprocessing does (``Image.open(...).convert("RGB")``) and returns
      the backend's inputs, deterministically, importing no model library. With it, ``processors`` may be empty and
      ``preprocessing_defaults`` may hold any keys (the hook reads them);
    - ``runtime``: a ``FamilyRuntime``. With production backends the shared code checks its package pins before the
      backend is made and its environment after; the role's provenance records it as ``runtime``.
    """
    role: str
    name: str
    model_type: str
    model_classes: tuple[str, ...]
    processors: frozenset[str]
    preprocessing_defaults: Mapping[str, Any]
    source: str
    module: str
    backend: Callable[..., Callable[[Any], Any]]
    decode: Callable[[Any, int, tuple[int, int]], Any]
    metadata: Callable[[Path, "ModelFamily"], Mapping[str, Any]] | None = None
    preparation: Callable[[Path, "ModelFamily"], Any] | None = None
    runtime: FamilyRuntime | None = None


# ------------------------------------------------------------------------------------------------- the registry
_REGISTRY: dict[str, dict[str, ModelFamily]] = {role: {} for role in ROLES}


def _names(value, containers) -> bool:
    return (isinstance(value, containers) and bool(value)
            and all(isinstance(name, str) and name.strip() == name and name for name in value))


PIN_RE = re.compile(r"^([0-9A-Za-z][0-9A-Za-z.+!_-]*)(?:@([0-9a-f]{40}))?$")   # <version>[@<commit>]


def _pairs(value, *, empty_values: bool) -> bool:
    """A tuple of (name, value) string pairs, each name once and without surrounding blanks."""
    return (isinstance(value, tuple)
            and all(isinstance(pair, tuple) and len(pair) == 2 and all(isinstance(s, str) for s in pair)
                    and pair[0] and pair[0].strip() == pair[0] and (empty_values or pair[1]) for pair in value)
            and len({pair[0] for pair in value}) == len(value))


def runtime_problems(runtime) -> list[str]:
    """Why ``runtime`` is not a usable ``FamilyRuntime`` (empty: it is)."""
    if not isinstance(runtime, FamilyRuntime):
        return [f"runtime {runtime!r} is not a FamilyRuntime"]
    out = []
    if not isinstance(runtime.label, str) or not runtime.label or runtime.label.strip() != runtime.label:
        out.append("runtime needs a label without surrounding blanks")
    if (not runtime.packages or not _pairs(runtime.packages, empty_values=False)
            or not all(PIN_RE.match(version) for _, version in runtime.packages)):
        out.append("runtime.packages must pin each distribution once: ((name, exact version or "
                   "version@commit), ...)")
    if not _pairs(runtime.environment, empty_values=True):
        out.append("runtime.environment must give each variable once: ((name, value), ...)")
    return out


def family_problems(family: ModelFamily, known: Mapping[str, Mapping[str, ModelFamily]]) -> list[str]:
    """Why ``family`` cannot be registered next to ``known`` (empty: it can)."""
    if not isinstance(family, ModelFamily):
        return [f"{family!r} is not a ModelFamily"]
    out = []
    if family.role not in ROLES:
        out.append(f"role {family.role!r} is not one of {ROLES}")
    if not isinstance(family.name, str) or not family.name or family.name.strip() != family.name:
        out.append("a family needs a name without surrounding blanks")
    elif family.role in ROLES and family.name in known.get(family.role, {}):
        out.append(f"a {family.role} family named {family.name!r} is already registered")
    for field in ("model_type", "source"):
        if not isinstance(getattr(family, field), str) or not getattr(family, field).strip():
            out.append(f"a family needs its {field}")
    if not _names(family.model_classes, tuple):
        out.append("model_classes must be a tuple of the model class names accepted in config.json architectures")
    prepared = family.preparation is not None                  # the hook owns the processor and its settings
    containers = (tuple, frozenset, set)
    if not (_names(family.processors, containers)
            or (prepared and isinstance(family.processors, containers) and not family.processors)):
        out.append("processors must name the accepted image processor types")
    if not prepared and (not isinstance(family.preprocessing_defaults, Mapping)
                         or set(family.preprocessing_defaults) != PREPROCESSING_KEYS):
        out.append(f"preprocessing_defaults must give exactly {sorted(PREPROCESSING_KEYS)}")
    elif prepared and not isinstance(family.preprocessing_defaults, Mapping):
        out.append("preprocessing_defaults must be a mapping")
    for field in ("backend", "decode"):
        if not callable(getattr(family, field)):
            out.append(f"{field} must be callable")
    for field in ("metadata", "preparation"):
        if getattr(family, field) is not None and not callable(getattr(family, field)):
            out.append(f"{field} must be callable (or None: the shared step)")
    if family.runtime is not None:
        out += runtime_problems(family.runtime)
    module = sys.modules.get(family.module) if isinstance(family.module, str) else None
    if not getattr(module, "__file__", None):
        out.append(f"module {family.module!r} is not an imported module with a file: a family names its own "
                   "module (__name__)")
    return out


def register(family: ModelFamily) -> ModelFamily:
    """Add a model family to the registry (a family's module calls this when it is imported). Refused
    (ContractError): a name already registered for the role, and the other problems of ``family_problems``."""
    problems = family_problems(family, _REGISTRY)
    if problems:
        raise ContractError(f"model family {getattr(family, 'name', family)!r} refused: " + "; ".join(problems))
    _REGISTRY[family.role][family.name] = family
    return family


def _registered(entry_name: str):
    role, _, name = entry_name.partition(".")
    return _REGISTRY.get(role, {}).get(name)


_PLUGINS = Group("perception", register, lookup=_registered,
                 name_of=lambda family: f"{getattr(family, 'role', None)}.{getattr(family, 'name', None)}")


def get(role: str, name: str) -> ModelFamily:
    """The family registered for ``role`` under ``name``; anything else is refused (ContractError), naming the
    families registered for the role."""
    _PLUGINS.ensure()
    if role not in _REGISTRY:
        raise ContractError("unsupported perception model role")
    if not isinstance(name, str) or name not in _REGISTRY[role]:
        raise ContractError(f"{role} model family {name!r} is not registered "
                            f"(registered: {sorted(_REGISTRY[role])})")
    return _REGISTRY[role][name]


def registry() -> dict[str, dict[str, ModelFamily]]:
    """Every registered family by role and name (a copy)."""
    _PLUGINS.ensure()
    return {role: dict(families) for role, families in _REGISTRY.items()}


def is_built_in(family: ModelFamily) -> bool:
    """Whether this package registered ``family`` itself (a built-in family's provenance names no module)."""
    return family in _BUILT_IN


# ------------------------------------------------------------------------------------------------- what families use
def require_runtime(device: str, modules: tuple[str, ...] = ("torch", "transformers")):
    """Dependency and device preflight of a production backend: the ``modules`` it imports (default: torch and
    transformers) are installed and the device exists; never falls back. Returns the ``torch`` module."""
    missing = [name for name in modules if importlib.util.find_spec(name) is None]
    if missing:
        raise PerceptionCapabilityError(
            f"local semantics requires installed {', '.join(missing)}; the primary method has no "
            "depth-only fallback (select the jev_geometry_local ablation explicitly instead)")
    import torch
    if device.startswith("cuda"):
        index = int(device.partition(":")[2] or 0)
        if not torch.cuda.is_available() or index >= torch.cuda.device_count():
            raise PerceptionCapabilityError(f"configured device {device} is unavailable")
    elif device == "mps" and not torch.backends.mps.is_available():
        raise PerceptionCapabilityError("configured device mps is unavailable")
    return torch


def _vcs_commit(distribution: str) -> str | None:
    """The commit a VCS install of ``distribution`` was made from (its ``direct_url.json``), else None."""
    try:
        text = importlib.metadata.distribution(distribution).read_text("direct_url.json")
        info = json.loads(text) if text else None
    except (importlib.metadata.PackageNotFoundError, ValueError):
        return None
    vcs = info.get("vcs_info") if isinstance(info, dict) else None
    return vcs.get("commit_id") if isinstance(vcs, dict) else None


def require_packages(packages: tuple[tuple[str, str], ...], who: str) -> None:
    """The exact versions of ``FamilyRuntime.packages``, checked without importing anything: each distribution is
    installed in its pinned version (PEP 440 ``==``: the installed version's local label, such as ``+cpu``, is
    ignored when the pin has none) and a ``<version>@<commit>`` pin is a VCS install of that commit. Anything else
    raises PerceptionCapabilityError naming every difference (``who``: what needs them)."""
    problems = []
    for name, pin in packages:
        version, _, commit = pin.partition("@")
        try:
            installed = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            problems.append(f"{name}=={pin} (not installed)")
            continue
        if installed != version and ("+" in version or installed.partition("+")[0] != version):
            problems.append(f"{name}=={pin} (installed: {installed})")
        elif commit and (found := _vcs_commit(name)) != commit:
            problems.append(f"{name}=={pin} (installed from commit {found})")
    if problems:
        raise PerceptionCapabilityError(f"{who} requires exactly " + ", ".join(problems))


def read_json(path: Path, what: str) -> dict:
    """A model file's JSON object (strict JSON); an unreadable file or another value is a PerceptionCapabilityError
    naming ``what``."""
    try:
        value = strict_json_loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError, ContractError) as exc:
        raise PerceptionCapabilityError(f"{what} is unreadable: {type(exc).__name__}") from None
    if not isinstance(value, dict):
        raise PerceptionCapabilityError(f"{what} must be a JSON object")
    return value


def processor_config(directory: Path, family: ModelFamily) -> dict:
    """The model's ``preprocessor_config.json``, refused unless its ``image_processor_type`` (or legacy
    ``feature_extractor_type``) is one of the family's ``processors``. The shared preprocessing and the families'
    ``preparation`` hooks read the settings of a model's image processor with this function and the three below,
    each refusing with a PerceptionCapabilityError that names the family."""
    config = read_json(Path(directory) / "preprocessor_config.json", f"{family.name} preprocessor config")
    kind = config.get("image_processor_type", config.get("feature_extractor_type"))
    if not isinstance(kind, str) or kind not in family.processors:
        raise PerceptionCapabilityError(f"image processor {kind!r} is not the documented {family.name} processor")
    return config


def resample_filter(value, family: ModelFamily) -> int:
    """A processor's ``resample``: a PIL filter, an integer 0 to 5."""
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 5:
        raise PerceptionCapabilityError(f"{family.name} resample must be a PIL filter (0-5)")
    return value


def rescale_factor(value, family: ModelFamily) -> float:
    """A processor's ``rescale_factor``: a positive finite number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value < math.inf:
        raise PerceptionCapabilityError(f"{family.name} rescale_factor must be a positive number")
    return float(value)


def normalization(mean, std, family: ModelFamily) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """A processor's ``image_mean`` and ``image_std``: each three finite numbers, or one for all three channels (as
    transformers' ``normalize`` takes it), the standard deviations positive."""
    def channels(value, what):
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            value = [value] * 3
        if (not isinstance(value, list) or len(value) != 3
                or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in value)):
            raise PerceptionCapabilityError(f"{family.name} {what} must be three finite numbers, or one for all three")
        return tuple(float(v) for v in value)
    mean, std = channels(mean, "image_mean"), channels(std, "image_std")
    if any(v <= 0 for v in std):
        raise PerceptionCapabilityError(f"{family.name} image_std must be positive")
    return mean, std


def all_finite(array) -> bool:
    """Whether every value of ``array`` is finite."""
    import numpy as np
    return bool(np.isfinite(array).all())


def box_corners(boxes, frame: tuple[int, int]):
    """A detector's boxes for one image, (N, 4) sigmoid-normalized ``(cx, cy, w, h)`` relative to a frame of
    ``frame`` (height, width), as the frame's pixel corners (x0, y0, x1, y1), float64. A value outside [0, 1] raises
    PerceptionInferenceError."""
    import numpy as np
    boxes = np.asarray(boxes).astype("float64")
    if np.any(boxes < 0) or np.any(boxes > 1):
        raise PerceptionInferenceError("detection boxes are not normalized")
    height, width = frame
    cx, cy, w, h = boxes.T
    return np.stack(((cx - w / 2) * width, (cy - h / 2) * height, (cx + w / 2) * width, (cy + h / 2) * height),
                    axis=1)


from . import grounding_dino, owlv2, owlvit, segformer  # noqa: E402  (registers the built-in families)

# The families the imports above registered; they are the toolkit's own code.
_BUILT_IN = frozenset(family for families in _REGISTRY.values() for family in families.values())

__all__ = ["DETECTION_ROLE", "PREPROCESSING_KEYS", "ROLES", "SEGMENTATION_ROLE", "FamilyRuntime", "ModelFamily",
           "PerceptionCapabilityError", "PerceptionInferenceError", "all_finite", "box_corners", "family_problems",
           "get", "is_built_in", "normalization", "processor_config", "read_json", "register", "registry",
           "require_packages", "require_runtime", "rescale_factor", "resample_filter", "runtime_problems"]
