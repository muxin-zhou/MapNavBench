"""A test-only family module whose two families use all three optional hooks (framework/toolkit/README.md, "Adding a model
family"), registered when it is imported, as a module outside the toolkit does.

Their model folders hold neither ``config.json`` nor ``preprocessor_config.json``: the folder's own declaration,
``toy_model.json``, names the family, the classes and the colours (the ``metadata`` hook reads it), and the frames
are prepared by the family (the ``preparation`` hook: every ``stride``-th pixel, uint8, with a validity mask, given
to the backend as one tuple, not the shared ``pixel_values``). The ``runtime`` hook pins numpy at its installed
version and declares the environment variable the backends set. The "model" of each family is its declared colour
table, so the production backends need numpy only: a production load (no injected backends) runs end to end offline,
through the shared runtime preflight. The detector's raw output gives its boxes in input pixels with the input's
size, which its decode needs (as a letterboxing detector's does).
"""
from __future__ import annotations

from dataclasses import dataclass
import importlib.metadata
import io
import json
import os
from pathlib import Path

import numpy as np

from mapnav_toolkit.runtime import PerceptionCapabilityError
from mapnav_toolkit.semantic_families import (DETECTION_ROLE, SEGMENTATION_ROLE, FamilyRuntime, ModelFamily,
                                              PerceptionInferenceError, register)

SEGMENTER, DETECTOR = "toy_hooked_segmenter", "toy_hooked_detector"
MODEL_FILE = "toy_model.json"                    # a toy model folder's only file: its declaration and colour table
MODE_VARIABLE, MODE = "MAPNAV_TOY_FAMILY_MODE", "offline"
RUNTIME = FamilyRuntime(label="toy_numpy_local_files_only", packages=(("numpy", importlib.metadata.version("numpy")),),
                        environment=((MODE_VARIABLE, MODE),))
CALLS: list = []                                 # what the production backends were given, for the tests


def declaration(directory: Path, family: ModelFamily) -> dict:
    """The ``metadata`` hook: the folder's toy_model.json must name this family; the segmenter's classes become
    ``id2label``."""
    try:
        declared = json.loads((Path(directory) / MODEL_FILE).read_text())
    except (OSError, ValueError):
        raise PerceptionCapabilityError(f"{family.role} model has no readable {MODEL_FILE}") from None
    if not isinstance(declared, dict) or declared.get("family") != family.name:
        raise PerceptionCapabilityError(f"{family.role} model declares family "
                                        f"{declared.get('family') if isinstance(declared, dict) else None!r}, not "
                                        f"{family.name}")
    if family.role == SEGMENTATION_ROLE:
        return {"id2label": {str(index): name for index, name in enumerate(declared["classes"])}}
    return {"query_colours": declared["query_colours"]}


@dataclass(frozen=True)
class StridePreparation:
    """The ``preparation`` hook's result: every ``stride``-th pixel of the frame (uint8, (1, h, w, 3)) and a
    validity mask ((h, w), bool), as one tuple, with the frame's (height, width)."""
    stride: int

    def __call__(self, rgb_png: bytes):
        from PIL import Image
        with Image.open(io.BytesIO(rgb_png)) as opened:
            image = np.array(opened.convert("RGB"))
        sampled = np.ascontiguousarray(image[::self.stride, ::self.stride])
        return (sampled[None], np.ones(sampled.shape[:2], dtype=bool)), image.shape[:2]


def prepare(directory: Path, family: ModelFamily) -> StridePreparation:
    """The ``preparation`` hook: the stride the folder declares, refused unless an integer in [1, 16]."""
    stride = json.loads((Path(directory) / MODEL_FILE).read_text()).get("stride")
    if isinstance(stride, bool) or not isinstance(stride, int) or not 1 <= stride <= 16:
        raise PerceptionCapabilityError(f"{family.name} stride must be an integer in [1, 16], not {stride!r}")
    return StridePreparation(stride)


def _load(asset, device):
    if device != "cpu":
        raise PerceptionCapabilityError("the toy families run on the cpu")
    os.environ[MODE_VARIABLE] = MODE                  # what the runtime declares, set before the "model" loads
    return json.loads(Path(asset.model_dir, MODEL_FILE).read_text())


class ColourSegmenter:
    """Production backend: per input pixel, logits 8 for the class whose declared colour is nearest, else 0,
    channels last (1, h, w, C)."""

    def __init__(self, asset, device):
        self.colours = np.array(_load(asset, device)["colours"], dtype=np.float64)

    def __call__(self, inputs):
        pixels, mask = inputs
        CALLS.append((SEGMENTATION_ROLE, pixels.shape, str(pixels.dtype), mask.shape, str(mask.dtype)))
        distance = ((pixels[0].astype(np.float64)[:, :, None, :] - self.colours[None, None]) ** 2).sum(-1)
        logits = np.zeros((1, *pixels.shape[1:3], len(self.colours)), dtype=np.float32)
        np.put_along_axis(logits[0], distance.argmin(-1)[..., None], 8.0, axis=-1)
        return logits


class ColourDetector:
    """Production backend: for each configured query with a declared colour, one candidate around the pixels of
    that colour (boxes in input pixels), with the input's size."""

    def __init__(self, asset, device, queries):
        colours = _load(asset, device)["query_colours"]
        self.targets = [(index, np.array(colours[text], dtype=np.float64)) for index, text in enumerate(queries)
                        if text in colours]

    def __call__(self, inputs):
        pixels, mask = inputs
        CALLS.append((DETECTION_ROLE, pixels.shape, str(pixels.dtype), mask.shape, str(mask.dtype)))
        image = pixels[0].astype(np.float64)
        rows = []
        for index, colour in self.targets:
            rows_, cols = np.nonzero((np.abs(image - colour).max(axis=-1) <= 12) & mask)
            if len(rows_) >= 2:
                rows.append({"query": index, "score": 0.9,
                             "box": [cols.min(), rows_.min(), cols.max() + 1, rows_.max() + 1]})
        return {"input_size": image.shape[:2], "rows": rows}


def decode_segmenter(output, classes, frame):
    """Channels-last class logits (1, h, w, C) as (C, h, w)."""
    if getattr(output, "ndim", None) != 4 or output.shape[0] != 1 or output.shape[3] != classes:
        raise PerceptionInferenceError("toy segmenter output is not (1, h, w, C)")
    return np.moveaxis(output[0], -1, 0)


def decode_detector(output, queries, frame):
    """Candidates with boxes in input pixels, scaled to the frame by the input's size."""
    if not isinstance(output, dict) or set(output) != {"input_size", "rows"}:
        raise PerceptionInferenceError("toy detector output is not {input_size, rows}")
    (h, w), (height, width) = output["input_size"], frame
    rows = output["rows"]
    query = np.array([row["query"] for row in rows], dtype=np.int64)
    score = np.array([row["score"] for row in rows], dtype=np.float64)
    box = np.array([row["box"] for row in rows], dtype=np.float64).reshape(len(rows), 4)
    return query, score, box * np.array([width / w, height / h, width / w, height / h])


SOURCE = "test-only toy family with all three hooks (framework/toolkit/tests)"
register(ModelFamily(
    role=SEGMENTATION_ROLE, name=SEGMENTER, model_type="toy_hooked", model_classes=("ToyColourTable",),
    processors=frozenset(), preprocessing_defaults={}, source=SOURCE, module=__name__, backend=ColourSegmenter,
    decode=decode_segmenter, metadata=declaration, preparation=prepare, runtime=RUNTIME))
register(ModelFamily(
    role=DETECTION_ROLE, name=DETECTOR, model_type="toy_hooked", model_classes=("ToyColourTable",),
    processors=frozenset(), preprocessing_defaults={}, source=SOURCE, module=__name__, backend=ColourDetector,
    decode=decode_detector, metadata=declaration, preparation=prepare, runtime=RUNTIME))
