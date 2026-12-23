"""Learned RGB local semantics fused with calibrated depth for the primary Jev profile.

A pretrained semantic-segmentation model infers ground regions and an
open-vocabulary detector infers generic objects from the current sanitized RGB
pixels. Both are explicit local assets with recorded fingerprints. Their outputs
are interpreted only through the model's declared label metadata and an explicit
mapping onto the small audited vocabulary below; anything unmapped, low-confidence
or unobserved stays unknown. Calibrated depth decides where a label lies and
whether a pixel shows the ground at all. The resulting typed record carries only
generic enums and numbers: no map labels, place names, OCR text, images or
simulator truth. It is uncertain perception evidence, not terrain or compliance
certification.

Each model belongs to a model family, named by its ``architecture`` in the
configuration and registered for its role in ``mapnav_toolkit.semantic_families``
(built-ins: ``segformer`` for ground segmentation; ``owlvit``, ``owlv2`` and
``grounding_dino`` for object detection). A family holds only what is specific
to its models: the metadata they must declare, their image processors'
defaults, the production backend and the decoding of the backend's raw output
into a generic form, and, where the shared steps do not fit its models, its own
metadata check, frame preparation and pinned runtime (the family's optional
hooks). Everything else is this module's: the configuration and the
verification of the model files, the preprocessing, the ground labels, the
thresholds, the per-category non-maximum suppression, the fusion with depth,
the accounting and the provenance.

Models execute through a backend: a family's production backend loads its model
from the local folder only (``local_files_only=True``); offline tests inject
deterministic backends that see exactly the same model inputs.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass
import hashlib
import io
import math
import os
from pathlib import Path
import re
import sys
from typing import Any, Callable, Mapping

from . import semantic_families
from .runtime import ContractError, PerceptionCapabilityError, fingerprint, finite
from .semantic_families import (DETECTION_ROLE, ROLES, SEGMENTATION_ROLE, ModelFamily, PerceptionInferenceError,
                                all_finite, normalization, processor_config, read_json, rescale_factor,
                                resample_filter)


GROUND_CLASSES = ("pedestrian_surface", "pedestrian_crossing", "vehicle_roadway",
                  "vegetation_or_soil", "other_surface")
NOT_GROUND = "not_ground"
OBJECT_CATEGORIES = ("person", "cyclist", "vehicle", "animal", "pole_or_post", "barrier",
                     "furniture", "plant", "other_object")
SEMANTIC_LIMIT = "learned_rgb_semantics_uncertain_not_terrain_or_compliance_certification"
VOCABULARY_VERSION = "mapnav_toolkit.local_semantics.v1"


def _count(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ContractError(f"{name} must be a nonnegative integer")
    return value


def _sha256(value: Any) -> bool:
    return (isinstance(value, str) and len(value) == 64
            and all(c in "0123456789abcdef" for c in value))


@dataclass(frozen=True)
class GroundComposition:
    """Counts of sampled ground points by observed generic ground class."""
    sample_count: int
    pedestrian_surface: int = 0
    pedestrian_crossing: int = 0
    vehicle_roadway: int = 0
    vegetation_or_soil: int = 0
    other_surface: int = 0
    unknown: int = 0

    def __post_init__(self):
        for name in ("sample_count", *GROUND_CLASSES, "unknown"):
            _count(getattr(self, name), name)
        if sum(getattr(self, name) for name in (*GROUND_CLASSES, "unknown")) != self.sample_count:
            raise ContractError("ground composition counts disagree")

    @classmethod
    def from_labels(cls, labels: list[str | None], sample_count: int) -> "GroundComposition":
        counts = {name: 0 for name in GROUND_CLASSES}
        for label in labels:
            if label is not None:
                if label not in counts:
                    raise ContractError("unsupported ground class")
                counts[label] += 1
        return cls(sample_count, **counts, unknown=sample_count - sum(counts.values()))

    def fractions(self) -> dict[str, float]:
        total = self.sample_count
        return {name: (getattr(self, name) / total if total else 0.0) for name in (*GROUND_CLASSES, "unknown")}



@dataclass(frozen=True)
class DetectedObject:
    """One generic detection with depth-measured position where depth supports it."""
    category: str
    confidence: float
    camera_id: str
    frame_t_s: float
    bearing_deg: float
    range_m: float | None
    width_m: float | None
    depth_points: int

    def __post_init__(self):
        if self.category not in OBJECT_CATEGORIES:
            raise ContractError("object category is outside the audited vocabulary")
        if not 0 <= finite(self.confidence, "object confidence") <= 1:
            raise ContractError("object confidence outside [0,1]")
        if not isinstance(self.camera_id, str) or not self.camera_id:
            raise ContractError("object detection requires its camera binding")
        finite(self.frame_t_s, "object frame time")
        if not -180 <= finite(self.bearing_deg, "object bearing") <= 180:
            raise ContractError("object bearing outside [-180,180]")
        for name in ("range_m", "width_m"):
            if getattr(self, name) is not None:
                finite(getattr(self, name), name, minimum=0)
        _count(self.depth_points, "depth_points")
        if (self.range_m is None) != (self.depth_points == 0):
            raise ContractError("an object range requires measured depth points; absent depth stays unknown")
        if self.range_m is None and self.width_m is not None:
            raise ContractError("an object width requires a measured range")

    def jev_dict(self) -> dict:
        # Camera handles and frame times stay in the local record.
        return {"category": self.category, "confidence": round(self.confidence, 3),
                "bearing_deg": round(self.bearing_deg, 1),
                "range_m": None if self.range_m is None else round(self.range_m, 2),
                "width_m": None if self.width_m is None else round(self.width_m, 2)}


@dataclass(frozen=True)
class CorridorGround:
    """Ground classes of one corridor; ``vetoes`` count samples of a declared blocking class.

    Vetoes exist only for a blocking class the robot capability maps to the
    segmentation model's own label names (for what depth cannot see).
    """
    bearing_deg: float
    distance_m: float
    composition: GroundComposition
    vetoes: tuple[tuple[str, int], ...] = ()

    def __post_init__(self):
        if not -180 <= finite(self.bearing_deg, "corridor bearing") <= 180:
            raise ContractError("invalid corridor bearing")
        if finite(self.distance_m, "corridor distance", minimum=0) == 0:
            raise ContractError("corridor distance must be positive")
        if not isinstance(self.composition, GroundComposition):
            raise ContractError("corridor ground requires a typed composition")
        rows = tuple(tuple(row) for row in self.vetoes)
        if (len({row[0] for row in rows}) != len(rows)
                or any(len(row) != 2 or not isinstance(row[0], str) or not row[0]
                       or _count(row[1], "veto count") == 0 or row[1] > self.composition.sample_count
                       for row in rows)):
            raise ContractError("corridor vetoes must be distinct classes with sampled positive counts")
        object.__setattr__(self, "vetoes", rows)


@dataclass(frozen=True)
class FrameBinding:
    camera_id: str
    t_s: float
    rgb_sha256: str
    depth_sha256: str

    def __post_init__(self):
        if not isinstance(self.camera_id, str) or not self.camera_id:
            raise ContractError("frame binding requires a camera id")
        finite(self.t_s, "frame time")
        if not _sha256(self.rgb_sha256) or not _sha256(self.depth_sha256):
            raise ContractError("frame bindings require SHA-256 fingerprints")


@dataclass(frozen=True)
class LocalSemantics:
    """Typed, bounded local semantic record bound to one observation."""
    observation_id: str
    frames: tuple[FrameBinding, ...]
    corridors: tuple[CorridorGround, ...]
    underfoot: GroundComposition
    objects: tuple[DetectedObject, ...]
    provenance_sha256: str
    limitation: str = SEMANTIC_LIMIT

    def __post_init__(self):
        for name in ("frames", "corridors", "objects"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        if not isinstance(self.observation_id, str) or not self.observation_id:
            raise ContractError("semantic record requires its observation id")
        if not self.frames or any(not isinstance(frame, FrameBinding) for frame in self.frames):
            raise ContractError("semantic record requires typed frame bindings")
        if len({frame.camera_id for frame in self.frames}) != len(self.frames):
            raise ContractError("semantic frame bindings must be unique per camera")
        if any(not isinstance(row, CorridorGround) for row in self.corridors):
            raise ContractError("semantic corridors must be typed")
        if len({(row.bearing_deg, row.distance_m) for row in self.corridors}) != len(self.corridors):
            raise ContractError("semantic corridors must be unique")
        if not isinstance(self.underfoot, GroundComposition):
            raise ContractError("underfoot ground requires a typed composition")
        cameras = {frame.camera_id: frame.t_s for frame in self.frames}
        for row in self.objects:
            if (not isinstance(row, DetectedObject) or row.camera_id not in cameras
                    or row.frame_t_s != cameras[row.camera_id]):
                raise ContractError("object detections must be typed and bound to a recorded frame")
        if not _sha256(self.provenance_sha256):
            raise ContractError("semantic provenance requires a SHA-256 fingerprint")
        if self.limitation != SEMANTIC_LIMIT:
            raise ContractError("unsupported semantic limitation enum")

    def corridor(self, bearing_deg: float, distance_m: float) -> GroundComposition | None:
        return next((row.composition for row in self.corridors
                     if row.bearing_deg == bearing_deg and row.distance_m == distance_m), None)

    def vetoes(self, bearing_deg: float, distance_m: float) -> tuple[str, ...]:
        """Declared blocking classes observed on a corridor's ground samples."""
        row = next((row for row in self.corridors
                    if row.bearing_deg == bearing_deg and row.distance_m == distance_m), None)
        return () if row is None else tuple(name for name, _ in row.vetoes)

    def jev_dict(self, maximum_objects: int | None = None) -> dict:
        objects = list(self.objects if maximum_objects is None else self.objects[:maximum_objects])
        return {"objects": [row.jev_dict() for row in objects],
                "underfoot_ground": {key: round(value, 3) for key, value in self.underfoot.fractions().items()},
                "semantic_limit": self.limitation}

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# Explicit model assets and configuration


_DEVICE = re.compile(r"cpu|mps|cuda(:[0-9]{1,2})?")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class ModelAsset:
    """An explicit local pretrained model directory and its complete file manifest.

    ``architecture`` names the model's family, which must be registered for
    its role (``semantic_families``).
    """
    role: str
    name: str
    architecture: str
    model_dir: str
    files_sha256: tuple[tuple[str, str], ...]

    def __post_init__(self):
        if self.role not in ROLES:
            raise ContractError("unsupported perception model role")
        if not isinstance(self.name, str) or not self.name.strip() or len(self.name) > 200:
            raise ContractError("a perception model requires a declared name and version")
        semantic_families.get(self.role, self.architecture)  # refused unless registered for the role
        if not isinstance(self.model_dir, str) or not Path(self.model_dir).is_absolute():
            raise ContractError("model_dir must be an explicit absolute local path")
        files = tuple(sorted((str(k), str(v)) for k, v in dict(self.files_sha256).items()))
        if not files or any(not name or name.startswith("/") or ".." in Path(name).parts or not _sha256(digest)
                            for name, digest in files):
            raise ContractError("files_sha256 must map every relative model file to its SHA-256")
        object.__setattr__(self, "files_sha256", files)

    @property
    def manifest_sha256(self) -> str:
        return fingerprint({"role": self.role, "name": self.name, "architecture": self.architecture,
                            "files": [list(row) for row in self.files_sha256]})

    @property
    def identity(self) -> str:
        return f"{self.name}#{self.manifest_sha256[:16]}"

    def verify(self) -> Path:
        """Every file present is declared and every declared file matches."""
        directory = Path(self.model_dir)
        if not directory.is_dir():
            raise PerceptionCapabilityError(f"{self.role} model directory is unavailable")
        present = {path.relative_to(directory).as_posix() for path in directory.rglob("*") if path.is_file()}
        declared = {name for name, _ in self.files_sha256}
        if present != declared:
            raise PerceptionCapabilityError(
                f"{self.role} model files differ from the declared manifest "
                f"(missing {sorted(declared - present)}, undeclared {sorted(present - declared)})")
        for name, digest in self.files_sha256:
            if _file_sha256(directory / name) != digest:
                raise PerceptionCapabilityError(f"{self.role} model file {name} does not match its fingerprint")
        return directory

    def summary(self) -> dict:
        return {"role": self.role, "name": self.name, "architecture": self.architecture,
                "manifest_sha256": self.manifest_sha256, "files": len(self.files_sha256)}


def _model_config(directory: Path, family: ModelFamily) -> dict:
    """The model's own metadata must declare the wrapper family it is loaded as."""
    role = family.role
    config = read_json(directory / "config.json", f"{role} model config")
    if config.get("model_type") != family.model_type:
        raise PerceptionCapabilityError(
            f"{role} model declares model_type {config.get('model_type')!r}, not the {family.name} family")
    architectures = config.get("architectures")
    if (not isinstance(architectures, list) or not architectures
            or any(name not in family.model_classes for name in architectures)):
        raise PerceptionCapabilityError(f"{role} model must declare architectures "
                                        f"[{', '.join(repr(name) for name in family.model_classes)}]")
    return config


def _labels(config: dict, role: str) -> tuple[str, ...]:
    """Class names in model index order, from the model's declared id2label."""
    id2label = config.get("id2label")
    if not isinstance(id2label, dict) or not id2label:
        raise PerceptionCapabilityError(f"{role} model config declares no id2label metadata")
    try:
        indexed = sorted((int(key), value) for key, value in id2label.items())
    except (TypeError, ValueError):
        raise PerceptionCapabilityError(f"{role} id2label keys must be class indices") from None
    if [index for index, _ in indexed] != list(range(len(indexed))):
        raise PerceptionCapabilityError(f"{role} id2label indices must be contiguous from zero")
    names = tuple(value for _, value in indexed)
    if any(not isinstance(name, str) or not name for name in names) or len(set(names)) != len(names):
        raise PerceptionCapabilityError(f"{role} id2label names must be unique strings")
    return names


def _size(value: Any, what: str) -> tuple[int, int] | None:
    if value is None:
        return None
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value, value
    if (isinstance(value, dict) and set(value) == {"height", "width"}
            and all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in value.values())):
        return value["height"], value["width"]
    raise PerceptionCapabilityError(f"unsupported {what}; only explicit height and width are supported")


@dataclass(frozen=True)
class ImagePreprocessing:
    """The model's documented image preprocessing, from its own processor config.

    Supported: a resize to an explicit height and width with a PIL resample
    filter, rescaling and normalization; padding, aspect-preserving resizing
    and a crop that changes the resized frame are refused.
    """
    size: tuple[int, int] | None
    resample: int
    rescale_factor: float | None
    mean: tuple[float, float, float] | None
    std: tuple[float, float, float] | None

    @classmethod
    def from_model(cls, directory: Path, family: ModelFamily) -> "ImagePreprocessing":
        """The family's processor defaults, overridden by the model's ``preprocessor_config.json``."""
        config = processor_config(directory, family)
        if config.get("do_pad"):
            raise PerceptionCapabilityError("padded image preprocessing is not supported")
        values = dict(family.preprocessing_defaults)
        if "rescale" in config and "do_rescale" not in config:  # legacy OWL-ViT flag
            config = config | {"do_rescale": config["rescale"]}
        values.update({key: config[key] for key in values if key in config})
        size = _size(values["size"], "resize size") if values["do_resize"] else None
        if values["do_center_crop"] and _size(values["crop_size"], "crop size") != size:
            raise PerceptionCapabilityError("center cropping that changes the resized frame is not supported")
        resample = resample_filter(values["resample"], family)
        factor = rescale_factor(values["rescale_factor"], family) if values["do_rescale"] else None
        mean, std = (normalization(values["image_mean"], values["image_std"], family) if values["do_normalize"]
                     else (None, None))
        return cls(size, resample, factor, mean, std)

    def __call__(self, rgb_png: bytes):
        """Return ``pixel_values`` of shape (1, 3, H, W), float32, and the frame (H, W)."""
        import numpy as np
        from PIL import Image
        with Image.open(io.BytesIO(rgb_png)) as opened:
            image = opened.convert("RGB")
        original = (image.height, image.width)
        if self.size is not None:
            height, width = self.size
            image = image.resize((width, height), resample=self.resample, reducing_gap=None)
        array = np.array(image)
        if self.rescale_factor is not None:
            array = (array.astype(np.float64) * self.rescale_factor).astype(np.float32)
        array = array.astype(np.float32)
        if self.mean is not None:
            array = (array - np.array(self.mean, dtype=np.float32)) / np.array(self.std, dtype=np.float32)
        return np.ascontiguousarray(array.transpose(2, 0, 1)[None]), original


SEGMENTATION_KEYS = frozenset({"name", "architecture", "model_dir", "files_sha256", "label_map", "minimum_probability"})
DETECTION_KEYS = frozenset({"name", "architecture", "model_dir", "files_sha256", "queries", "minimum_score", "nms_iou",
                            "maximum_objects"})


@dataclass(frozen=True)
class SemanticConfig:
    """Explicit shared perception configuration; nothing here is selected by a scene."""
    device: str
    segmentation: ModelAsset
    label_map: tuple[tuple[str, str], ...]
    minimum_ground_probability: float
    detection: ModelAsset
    queries: tuple[tuple[str, str], ...]
    minimum_object_score: float
    nms_iou: float
    maximum_objects: int

    @staticmethod
    def check_keys(value: Any) -> None:
        """The configuration's keys, the first check of ``from_mapping`` (and the runner's, before it reads a role):
        exactly device, segmentation and detection, each role an object with exactly its keys. Anything else is a
        ContractError."""
        if not isinstance(value, Mapping) or set(value) != {"device", "segmentation", "detection"}:
            raise ContractError("semantics requires exactly device, segmentation and detection")
        for role, keys in (("segmentation", SEGMENTATION_KEYS), ("detection", DETECTION_KEYS)):
            if not isinstance(value[role], Mapping) or set(value[role]) != keys:
                raise ContractError(f"semantics.{role} requires exactly {sorted(keys)}")

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "SemanticConfig":
        cls.check_keys(value)
        segmentation, detection = value["segmentation"], value["detection"]

        def asset(role, row):
            if not isinstance(row["files_sha256"], Mapping):
                raise ContractError("files_sha256 must be an object")
            return ModelAsset(role, row["name"], row["architecture"], row["model_dir"],
                              tuple(row["files_sha256"].items()))
        labels = segmentation["label_map"]
        if not isinstance(labels, Mapping) or not labels:
            raise ContractError("label_map must map model label names to the ground vocabulary")
        if any(not isinstance(k, str) or v not in (*GROUND_CLASSES, NOT_GROUND) for k, v in labels.items()):
            raise ContractError("label_map values must be generic ground classes or not_ground")
        queries = detection["queries"]
        if not isinstance(queries, list) or not queries:
            raise ContractError("detection queries must be a nonempty list")
        rows = []
        for query in queries:
            if (not isinstance(query, Mapping) or set(query) != {"text", "category"}
                    or not isinstance(query["text"], str) or not query["text"].strip()
                    or len(query["text"]) > 77 or not query["text"].isprintable()
                    or query["category"] not in OBJECT_CATEGORIES):
                raise ContractError("each query needs printable text and an audited object category")
            rows.append((query["text"], query["category"]))
        if len({text for text, _ in rows}) != len(rows):
            raise ContractError("detection query texts must be unique")
        maximum = detection["maximum_objects"]
        if isinstance(maximum, bool) or not isinstance(maximum, int) or not 1 <= maximum <= 32:
            raise ContractError("maximum_objects must be an integer in [1,32]")
        if not isinstance(value["device"], str) or not _DEVICE.fullmatch(value["device"]):
            raise ContractError("device must be cpu, mps, cuda or cuda:N")
        config = cls(value["device"], asset(SEGMENTATION_ROLE, segmentation),
                     tuple(sorted(labels.items())),
                     finite(segmentation["minimum_probability"], "minimum_probability", minimum=0),
                     asset(DETECTION_ROLE, detection), tuple(rows),
                     finite(detection["minimum_score"], "minimum_score", minimum=0),
                     finite(detection["nms_iou"], "nms_iou", minimum=0), maximum)
        if not 0 < config.minimum_ground_probability <= 1 or not 0 < config.minimum_object_score < 1:
            raise ContractError("probability thresholds must lie in (0,1]")
        if not 0 < config.nms_iou <= 1:
            raise ContractError("nms_iou must lie in (0,1]")
        return config


# ---------------------------------------------------------------------------
# Post-processing and fusion


def sample_bilinear(logits, height: int, width: int, rows, cols):
    """Logits at frame pixels as ``interpolate(bilinear, align_corners=False)`` would give."""
    import numpy as np

    def axis(coordinate, size_in, size_out):
        source = (coordinate + 0.5) * (size_in / size_out) - 0.5
        source = np.maximum(source, 0.0)
        low = np.minimum(np.floor(source).astype(int), size_in - 1)
        high = np.where(low < size_in - 1, low + 1, low)
        return low, high, source - low

    channels, rows_in, cols_in = logits.shape
    y0, y1, wy = axis(np.asarray(rows, dtype=float), rows_in, height)
    x0, x1, wx = axis(np.asarray(cols, dtype=float), cols_in, width)
    top = logits[:, y0, x0] * (1 - wx) + logits[:, y0, x1] * wx
    bottom = logits[:, y1, x0] * (1 - wx) + logits[:, y1, x1] * wx
    return (top * (1 - wy) + bottom * wy).T  # (pixels, channels)


def _softmax_argmax(values):
    import numpy as np
    shifted = values - values.max(axis=1, keepdims=True)
    probabilities = np.exp(shifted)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    index = probabilities.argmax(axis=1)
    return index, probabilities[np.arange(len(index)), index]


def _iou(a, b) -> float:
    width = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _bearing(direction) -> float:
    angle = math.degrees(math.atan2(-float(direction[1]), float(direction[0])))
    return 180.0 if angle <= -180 else angle


class SemanticPerception:
    """Preflighted local semantic models plus calibrated fusion for one rig.

    Each role's model family comes from the registry by its asset's
    ``architecture``; ``backends`` (role -> factory, the families' production
    backends when omitted) is how offline tests inject deterministic models.
    """

    def __init__(self, config: SemanticConfig, *, geometry, backends: Mapping[str, Callable] | None = None):
        self.config, self.geometry = config, geometry
        seg_dir, det_dir = config.segmentation.verify(), config.detection.verify()
        self.families = {asset.role: semantic_families.get(asset.role, asset.architecture)
                         for asset in (config.segmentation, config.detection)}
        segmentation, detection = self.families[SEGMENTATION_ROLE], self.families[DETECTION_ROLE]
        self.class_names = _labels(_declared(seg_dir, segmentation), SEGMENTATION_ROLE)
        _declared(det_dir, detection)
        missing = [name for name, _ in config.label_map if name not in self.class_names]
        if missing:
            raise PerceptionCapabilityError(f"label_map names are not model classes: {missing}")
        mapping = dict(config.label_map)
        self.class_ground = tuple(mapping.get(name) for name in self.class_names)
        self.segmentation_input = _prepared(seg_dir, segmentation)
        self.detection_input = _prepared(det_dir, detection)
        factories = dict({role: family.backend for role, family in self.families.items()}
                         if backends is None else backends)
        if set(factories) != set(ROLES):
            raise ContractError("semantic backends must cover segmentation and detection")
        pinned = [f for f in self.families.values() if f.runtime is not None] if backends is None else []
        for family in pinned:                     # a production runtime's exact packages, before any model loads
            semantic_families.require_packages(family.runtime.packages, f"{family.role} model family {family.name!r}")
        self.segment = factories[SEGMENTATION_ROLE](config.segmentation, config.device)
        self.detect = factories[DETECTION_ROLE](config.detection, config.device,
                                                tuple(text for text, _ in config.queries))
        for family in pinned:
            _check_environment(family)
        self.provenance = {
            "vocabulary": VOCABULARY_VERSION, "device": config.device,
            "backend": _backend_label(self.families.values()) if backends is None else "injected",
            "segmentation": config.segmentation.summary() | {
                "classes": len(self.class_names), "label_map": [list(row) for row in config.label_map],
                "minimum_probability": config.minimum_ground_probability,
                "preprocessing": asdict(self.segmentation_input)} | _family_provenance(segmentation)
            | _runtime_provenance(segmentation),
            "detection": config.detection.summary() | {
                "queries": [list(row) for row in config.queries],
                "minimum_score": config.minimum_object_score, "nms_iou": config.nms_iou,
                "maximum_objects": config.maximum_objects,
                "preprocessing": asdict(self.detection_input)} | _family_provenance(detection)
            | _runtime_provenance(detection),
            "limitation": SEMANTIC_LIMIT}
        self.provenance_sha256 = fingerprint(self.provenance)

    def _infer(self, accounting, role: str, asset: ModelAsset, frame, run, interpret):
        """One charged inference: the model call, output validation and post-processing.

        The attempt is recorded exactly once, as a success only if every step
        succeeded; a malformed output is a failed attempt, never a success.
        """
        operation = accounting.before_perception_inference(role, asset.identity)
        started = accounting.clock()
        record = {"role": role, "model": asset.identity, "camera_id": frame.camera_id,
                  "frame_t_s": frame.t_s, "rgb_sha256": frame.sha256,
                  "input_tokens": None, "output_tokens": None, "cost_usd": None}
        phase = "model_call"
        try:
            output = run()
            record["model_elapsed_s"] = accounting.clock() - started
            phase = "output_validation"
            result = interpret(output)
        except BaseException as exc:
            accounting.record_perception_inference(operation, record | {
                "elapsed_s": accounting.clock() - started,
                "error": {"type": type(exc).__name__, "phase": phase}})
            if isinstance(exc, Exception):
                raise PerceptionInferenceError(f"{role} inference failed during {phase} "
                                               f"({type(exc).__name__})") from exc
            raise
        accounting.record_perception_inference(operation, record | {
            "elapsed_s": accounting.clock() - started, "error": None})
        return result

    def _segmentation_output(self, output, frame_shape):
        """The family's decoded class logits, (classes, h, w), checked against the declared classes."""
        logits = self.families[SEGMENTATION_ROLE].decode(output, len(self.class_names), frame_shape)
        if (getattr(logits, "ndim", None) != 3 or logits.shape[0] != len(self.class_names)
                or min(logits.shape[1:]) < 1 or not all_finite(logits)):
            raise PerceptionInferenceError("segmentation output does not match the declared classes")
        return logits.astype("float64")

    def _detection_output(self, output, frame_shape):
        """The family's decoded candidates, checked: query indices of the configured queries, scores in
        [0, 1] and boxes as ordered pixel corners (x0 <= x1, y0 <= y1)."""
        import numpy as np
        decoded = self.families[DETECTION_ROLE].decode(output, len(self.config.queries), frame_shape)
        if not isinstance(decoded, tuple) or len(decoded) != 3:
            raise PerceptionInferenceError("decoded detections must be (query, score, box)")
        query, score, box = (np.asarray(value) for value in decoded)
        if (query.ndim != 1 or score.shape != query.shape or box.shape != (len(query), 4)
                or query.dtype.kind not in "iu" or score.dtype.kind not in "iuf" or box.dtype.kind not in "iuf"
                or np.any(query < 0) or np.any(query >= len(self.config.queries))
                or not all_finite(score) or np.any(score < 0) or np.any(score > 1) or not all_finite(box)
                or np.any(box[:, 0] > box[:, 2]) or np.any(box[:, 1] > box[:, 3])):
            raise PerceptionInferenceError("decoded detections do not match the configured queries")
        return query, score.astype("float64"), box.astype("float64")

    def _ground_labels(self, logits, frame_shape, pixels):
        import numpy as np
        if len(pixels) == 0:
            return {}
        rows = np.array([v for _, v in pixels])
        cols = np.array([u for u, _ in pixels])
        index, probability = _softmax_argmax(sample_bilinear(logits, *frame_shape, rows, cols))
        labels = {}
        for pixel, class_index, confidence in zip(pixels, index, probability):
            mapped = self.class_ground[int(class_index)]
            # Unmapped classes, not-ground classes where depth shows the
            # ground, and low confidence all remain unknown. The confident
            # model label name is kept for declared blocking classes only.
            confident = confidence >= self.config.minimum_ground_probability
            labels[pixel] = (mapped if confident and mapped in GROUND_CLASSES else None,
                             self.class_names[int(class_index)] if confident else None)
        return labels

    def _objects(self, detections, frame_shape, view, frame):
        import numpy as np
        query, scores, boxes = detections
        height, width = frame_shape
        candidates = []
        for index in np.argsort(-scores, kind="stable"):
            score = float(scores[index])
            if score < self.config.minimum_object_score:
                break
            corners = tuple(float(v) for v in boxes[index])
            category = self.config.queries[int(query[index])][1]
            if any(kept[0] == category and _iou(kept[2], corners) >= self.config.nms_iou for kept in candidates):
                continue
            candidates.append((category, score, corners))
        objects = []
        for category, score, (x0, y0, x1, y1) in candidates:
            c0, c1 = max(0, math.floor(x0)), min(width - 1, math.ceil(x1) - 1)
            r0, r1 = max(0, math.floor(y0)), min(height - 1, math.ceil(y1) - 1)
            if c1 < c0 or r1 < r0:
                continue  # entirely outside the frame
            mask = np.zeros((height, width), dtype=bool)
            mask[r0:r1 + 1, c0:c1 + 1] = True
            points = view.points(mask)[0] if view.usable else np.zeros((0, 3))
            points = points[points[:, 2] > self.geometry.ground_clearance_m]
            centre_v = (r0 + r1) / 2

            def direction(u):
                ray = np.array([(u - view.cx) / view.fx, (centre_v - view.cy) / view.fy, 1.0])
                return view.rotation @ ray
            if len(points):
                horizontal = np.hypot(points[:, 0], points[:, 1])
                distance = float(np.percentile(horizontal, 10))
                near = points[horizontal <= distance]
                bearing = _bearing(near[:, :2].mean(axis=0))
                left, right = direction(c0 - 0.5), direction(c1 + 0.5)
                spread = abs(math.radians(_bearing(right) - _bearing(left)))
                spread = min(spread, 2 * math.pi - spread)
                objects.append(DetectedObject(category, score, frame.camera_id, frame.t_s, bearing,
                                              distance, 2 * distance * math.tan(spread / 2), len(points)))
            else:
                objects.append(DetectedObject(category, score, frame.camera_id, frame.t_s,
                                              _bearing(direction((c0 + c1) / 2)), None, None, 0))
        return objects

    def fuse(self, analysis, rgb_frames, accounting, veto_labels: Mapping[str, tuple[str, ...]] | None = None
             ) -> LocalSemantics:
        """Infer and fuse semantics for exactly the frames of one depth capture.

        ``veto_labels`` maps a declared blocking class to this model's own label
        names; corridor samples carrying those labels are counted as vetoes.
        """
        if accounting is None or not callable(getattr(accounting, "before_perception_inference", None)):
            raise ContractError("local semantic inference requires the run ledger for accounting")
        rgb = {frame.camera_id: frame for frame in rgb_frames}
        depth = {frame.camera_id: frame for frame in analysis.frames}
        if len(rgb) != len(rgb_frames) or set(rgb) != set(depth) or any(
                rgb[key].t_s != depth[key].t_s or rgb[key].calibration != depth[key].calibration for key in depth):
            raise ContractError("semantic RGB frames do not match the depth capture")
        # Pixels where depth confirms each sampled ground point, per frame.
        observations = (*analysis.ground, analysis.underfoot)
        wanted = [set() for _ in analysis.frames]
        for observation in observations:
            for index, u, v in zip(observation.frame_index, observation.pixel_u, observation.pixel_v):
                if index >= 0:
                    wanted[int(index)].add((int(u), int(v)))
        labels, objects = [], []
        for index, (frame, view) in enumerate(zip(analysis.frames, analysis.evidence)):
            image = rgb[frame.camera_id]
            pixels, shape = self.segmentation_input(image.rgb_png)
            labels.append(self._infer(
                accounting, SEGMENTATION_ROLE, self.config.segmentation, image,
                lambda: self.segment(pixels),
                lambda output: self._ground_labels(self._segmentation_output(output, shape), shape,
                                                   sorted(wanted[index]))))
            pixels, shape = self.detection_input(image.rgb_png)
            objects.extend(self._infer(
                accounting, DETECTION_ROLE, self.config.detection, image,
                lambda: self.detect(pixels),
                lambda output: self._objects(self._detection_output(output, shape), shape, view, image)))

        def sampled(observation):
            return [labels[int(index)].get((int(u), int(v)), (None, None)) if index >= 0 else (None, None)
                    for index, u, v in zip(observation.frame_index, observation.pixel_u, observation.pixel_v)]

        def composition(observation):
            return GroundComposition.from_labels([row[0] for row in sampled(observation)], observation.sample_count)

        def vetoes(observation):
            names = [row[1] for row in sampled(observation)]
            counts = ((name, sum(label in set(labels) for label in names))
                      for name, labels in sorted((veto_labels or {}).items()))
            return tuple((name, count) for name, count in counts if count)
        corridors = tuple(CorridorGround(row.bearing_deg, row.distance_m, composition(observation),
                                         vetoes(observation))
                          for row, observation in zip(analysis.corridors, analysis.ground))
        objects.sort(key=lambda row: (row.range_m is None, row.range_m or 0.0, -row.confidence))
        frames = tuple(FrameBinding(frame.camera_id, frame.t_s, rgb[frame.camera_id].sha256, frame.sha256)
                       for frame in analysis.frames)
        return LocalSemantics(analysis.observation_id, frames, corridors, composition(analysis.underfoot),
                              tuple(objects[:self.config.maximum_objects]), self.provenance_sha256)


DEFAULT_BACKEND = "transformers_local_files_only"      # what runs a family that declares no runtime


def _declared(directory: Path, family: ModelFamily) -> Mapping[str, Any]:
    """The verified model folder's declaration of its family: the family's ``metadata`` hook, else the shared
    ``config.json`` check (``_model_config``)."""
    if family.metadata is None:
        return _model_config(directory, family)
    declared = family.metadata(directory, family)
    if not isinstance(declared, Mapping):
        raise PerceptionCapabilityError(f"{family.role} model family {family.name!r}: its metadata check must return "
                                        "a mapping")
    return declared


def _prepared(directory: Path, family: ModelFamily):
    """The role's per-frame preparation: the family's ``preparation`` hook, else the shared preprocessing
    (``ImagePreprocessing``). Either is a frozen dataclass (its fields are the provenance's ``preprocessing``) that
    turns a frame's PNG into (the backend's inputs, the frame's (height, width))."""
    if family.preparation is None:
        return ImagePreprocessing.from_model(directory, family)
    prepared = family.preparation(directory, family)
    if (not is_dataclass(prepared) or isinstance(prepared, type) or not type(prepared).__dataclass_params__.frozen
            or not callable(prepared)):
        raise PerceptionCapabilityError(f"{family.role} model family {family.name!r}: its preparation must return a "
                                        "frozen dataclass instance that prepares a frame when called")
    return prepared


def _check_environment(family: ModelFamily) -> None:
    """A production backend set the environment its family's runtime declares (``FamilyRuntime.environment``)."""
    wrong = [name for name, value in family.runtime.environment if os.environ.get(name) != value]
    if wrong:
        raise PerceptionCapabilityError(f"{family.role} model family {family.name!r}: its backend did not set "
                                        f"{wrong} as its runtime declares")


def _backend_label(families) -> str:
    """What runs the production models: each role's runtime label (``DEFAULT_BACKEND`` for a family without a
    runtime), in role order, each once; families without a runtime keep the label runs recorded."""
    return "+".join(dict.fromkeys(DEFAULT_BACKEND if family.runtime is None else family.runtime.label
                                  for family in families))


def _runtime_provenance(family: ModelFamily) -> dict:
    """A family's pinned runtime as its role's provenance records it (``runtime``); nothing for a family without
    one (its provenance stays as runs recorded it)."""
    if family.runtime is None:
        return {}
    return {"runtime": {"label": family.runtime.label, "packages": dict(family.runtime.packages),
                        "environment": dict(family.runtime.environment)}}


def _family_provenance(family: ModelFamily) -> dict:
    """What a family the toolkit does not register itself adds to its role's provenance: its module and the sha256
    of that module's file. A built-in family adds nothing (its provenance stays as runs recorded it)."""
    if semantic_families.is_built_in(family):
        return {}
    path = getattr(sys.modules.get(family.module), "__file__", None)
    if not path:
        raise PerceptionCapabilityError(f"{family.role} model family {family.name!r}: its module "
                                        f"{family.module!r} is not loaded")
    return {"family_module": {"name": family.module, "sha256": _file_sha256(Path(path))}}


def load_semantic_perception(config: Mapping[str, Any], *, geometry,
                             backends: Mapping[str, Callable] | None = None) -> SemanticPerception:
    """Validate configuration, verify assets and load the models before any global call."""
    return SemanticPerception(SemanticConfig.from_mapping(config), geometry=geometry, backends=backends)
