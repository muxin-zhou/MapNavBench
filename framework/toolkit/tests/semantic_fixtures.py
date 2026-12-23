"""Test-only local model assets and deterministic injected model backends.

The fake backends stand in for pretrained network weights only. They receive
exactly the model inputs production code prepares (normalized pixel tensors and
the configured query vocabulary) and decode the synthetic scene colours below
into logits. Colour decoding exists only here; production code interprets model
outputs solely through the model's declared ``id2label`` and the configured
mapping.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from analytic_depth import FLOOR, render_rig, small_config

# Synthetic surface ids and colours for rendered scenes.
WALKWAY, ROADWAY, LAWN, CROSSING, RARE, AMBIGUOUS = 10, 11, 12, 13, 14, 15
PERSON_BOX, WALL_BOX = 2, 3  # first and second rendered box
COLOURS = {0: (0, 0, 0), FLOOR: (200, 200, 200), WALKWAY: (200, 200, 200), ROADWAY: (60, 60, 60),
           LAWN: (40, 160, 40), CROSSING: (250, 250, 120), RARE: (255, 0, 255), AMBIGUOUS: (0, 120, 255),
           PERSON_BOX: (220, 40, 40), WALL_BOX: (120, 90, 60)}

# The test segmentation model's declared classes (index order = id2label).
SEGMENTATION_LABELS = ("sky", "paved walkway", "asphalt road", "lawn", "zebra crossing",
                       "person", "wall", "rare surface")
COLOUR_LABELS = {(0, 0, 0): "sky", (200, 200, 200): "paved walkway", (60, 60, 60): "asphalt road",
                 (40, 160, 40): "lawn", (250, 250, 120): "zebra crossing", (220, 40, 40): "person",
                 (120, 90, 60): "wall", (255, 0, 255): "rare surface"}
LABEL_MAP = {"sky": "not_ground", "paved walkway": "pedestrian_surface", "asphalt road": "vehicle_roadway",
             "lawn": "vegetation_or_soil", "zebra crossing": "pedestrian_crossing", "person": "not_ground",
             "wall": "not_ground"}  # "rare surface" is deliberately unmapped
QUERIES = [{"text": "a photo of a person", "category": "person"},
           {"text": "a photo of a wall or fence", "category": "barrier"},
           {"text": "a photo of a car", "category": "vehicle"}]
QUERY_COLOURS = {(220, 40, 40): 0, (120, 90, 60): 1}


def write_model(directory: Path, *, architecture: str, size: int, labels=None, extra=None) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    config = {"model_type": architecture, "architectures": [
        "SegformerForSemanticSegmentation" if architecture == "segformer" else "OwlViTForObjectDetection"]}
    if labels is not None:
        config["id2label"] = {str(i): name for i, name in enumerate(labels)}
        config["label2id"] = {name: i for i, name in enumerate(labels)}
    processor = {"image_processor_type": "SegformerImageProcessor" if architecture == "segformer"
                 else "OwlViTImageProcessor", "size": {"height": size, "width": size}}
    processor.update(extra or {})
    (directory / "config.json").write_text(json.dumps(config))
    (directory / "preprocessor_config.json").write_text(json.dumps(processor))
    (directory / "model.safetensors").write_bytes(b"test-only placeholder weights for " + architecture.encode())
    return {path.relative_to(directory).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(directory.rglob("*")) if path.is_file()}


def semantic_config(root: Path, *, labels=SEGMENTATION_LABELS, label_map=None, queries=None,
                    minimum_probability=0.6, minimum_score=0.3) -> dict:
    seg_dir, det_dir = root / "segmentation", root / "detection"
    seg_files = write_model(seg_dir, architecture="segformer", size=64, labels=labels,
                            extra={"resample": 2, "image_mean": [0.485, 0.456, 0.406],
                                   "image_std": [0.229, 0.224, 0.225]})
    det_files = write_model(det_dir, architecture="owlvit", size=96, extra={"resample": 3, "do_center_crop": False})
    return {"device": "cpu",
            "segmentation": {"name": "test-segformer@fixture", "architecture": "segformer",
                             "model_dir": str(seg_dir.resolve()), "files_sha256": seg_files,
                             "label_map": dict(LABEL_MAP if label_map is None else label_map),
                             "minimum_probability": minimum_probability},
            "detection": {"name": "test-owlvit@fixture", "architecture": "owlvit",
                          "model_dir": str(det_dir.resolve()), "files_sha256": det_files,
                          "queries": list(QUERIES if queries is None else queries),
                          "minimum_score": minimum_score, "nms_iou": 0.5, "maximum_objects": 8}}


def _denormalize(pixel_values, mean, std):
    image = pixel_values[0].transpose(1, 2, 0).astype(np.float64)
    return np.clip(np.rint((image * np.array(std) + np.array(mean)) * 255), 0, 255)


class FakeSegmentation:
    """Deterministic stand-in for SegFormer: per 4x4 input block, the nearest colour's class."""

    def __init__(self, asset, device, *, colour_labels=None, calls=None, fail_on=None):
        self.labels = [json.loads(Path(asset.model_dir, "config.json").read_text())["id2label"][str(i)]
                       for i in range(len(json.loads(Path(asset.model_dir, "config.json").read_text())["id2label"]))]
        self.colour_labels = colour_labels or COLOUR_LABELS
        self.calls = [] if calls is None else calls
        self.fail_on = fail_on

    def __call__(self, pixel_values):
        self.calls.append(("segmentation", pixel_values.shape, str(pixel_values.dtype)))
        if self.fail_on is not None and len(self.calls) == self.fail_on:
            raise RuntimeError("injected segmentation failure")
        rgb = _denormalize(pixel_values, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        height, width = rgb.shape[0] // 4, rgb.shape[1] // 4
        blocks = rgb[:height * 4, :width * 4].reshape(height, 4, width, 4, 3).mean(axis=(1, 3))
        logits = np.zeros((1, len(self.labels), height, width), dtype=np.float32)
        palette = np.array(list(self.colour_labels) + [COLOURS[AMBIGUOUS]], dtype=float)
        nearest = np.argmin(((blocks[:, :, None, :] - palette[None, None]) ** 2).sum(-1), axis=-1)
        for index, colour in enumerate(self.colour_labels):
            logits[0, self.labels.index(self.colour_labels[colour])][nearest == index] = 8.0
        ambiguous = nearest == len(self.colour_labels)
        # An ambiguous region splits evidence between two classes.
        logits[0, self.labels.index(self.colour_labels[(200, 200, 200)])][ambiguous] = 2.0
        logits[0, self.labels.index(self.colour_labels[(60, 60, 60)])][ambiguous] = 2.0
        return logits


class FakeDetection:
    """Deterministic stand-in for OWL-ViT: one patch per coloured object blob."""

    def __init__(self, asset, device, queries, *, calls=None, query_log=None, patches=12):
        self.queries, self.patches = queries, patches
        self.calls = [] if calls is None else calls
        if query_log is not None:
            query_log.append(tuple(queries))

    def __call__(self, pixel_values):
        self.calls.append(("detection", pixel_values.shape, str(pixel_values.dtype)))
        rgb = _denormalize(pixel_values, (0.48145466, 0.4578275, 0.40821073),
                           (0.26862954, 0.26130258, 0.27577711))
        height, width = rgb.shape[:2]
        logits = np.full((1, self.patches, len(self.queries)), -10.0, dtype=np.float32)
        boxes = np.tile(np.array([0.5, 0.5, 0.1, 0.1], dtype=np.float32), (1, self.patches, 1))
        patch = 0
        for colour, query in QUERY_COLOURS.items():
            mask = np.abs(rgb - np.array(colour)).max(axis=-1) <= 12
            if mask.sum() < 4:
                continue
            rows, cols = np.nonzero(mask)
            x0, x1 = cols.min() / width, (cols.max() + 1) / width
            y0, y1 = rows.min() / height, (rows.max() + 1) / height
            logits[0, patch, query] = 4.0  # sigmoid ~ 0.982
            boxes[0, patch] = ((x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0)
            patch += 1
            # A duplicate, weaker box of the same object exercises suppression.
            logits[0, patch, query] = 2.0
            boxes[0, patch] = ((x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) * 0.95, (y1 - y0) * 0.95)
            patch += 1
        return logits, boxes


def fake_backends(calls=None, query_log=None, *, colour_labels=None, fail_on=None):
    calls = [] if calls is None else calls
    return {"ground_segmentation": lambda asset, device: FakeSegmentation(
                asset, device, colour_labels=colour_labels, calls=calls, fail_on=fail_on),
            "object_detection": lambda asset, device, queries: FakeDetection(
                asset, device, queries, calls=calls, query_log=query_log)}


def street(x, y):
    """Synthetic ground: a walkway ahead, roadway to the right, lawn to the left."""
    return np.where(y < -1.0, ROADWAY, np.where(y > 1.0, LAWN, WALKWAY))


def render_street(*, boxes=(), floor=street, **kwargs):
    labels = {}
    frames = render_rig(config=kwargs.pop("config", small_config()), boxes=boxes, floor_label=floor,
                        palette=COLOURS, label_out=labels, **kwargs)
    return frames, labels
