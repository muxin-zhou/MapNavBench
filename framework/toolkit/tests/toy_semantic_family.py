"""A test-only family module: it registers two model families when it is imported, as a module outside the toolkit
does (framework/toolkit/README.md, "Adding a model family").

Their raw outputs differ from the built-ins': the segmenter gives channels-last class logits (1, h, w, C), the
detector a list of candidate rows with normalized corner boxes (a detector that post-processes itself). Each
``decode`` turns its output into the generic form. Neither family has a production runtime: they run only on
injected backends.
"""
from __future__ import annotations

import numpy as np

from mapnav_toolkit.runtime import PerceptionCapabilityError
from mapnav_toolkit.semantic_families import (DETECTION_ROLE, SEGMENTATION_ROLE, ModelFamily,
                                              PerceptionInferenceError, register)

SEGMENTER, DETECTOR = "toy_segmenter", "toy_detector"            # the families' names: the configuration's architecture
SEGMENTER_TYPE, DETECTOR_TYPE = "toy_segmenter", "toy-detector"  # the model_type their models declare
SEGMENTER_CLASS, DETECTOR_CLASS = "ToySegmenterForSegmentation", "ToyDetectorForDetection"
SEGMENTER_PROCESSOR, DETECTOR_PROCESSOR = "ToySegmenterImageProcessor", "ToyDetectorImageProcessor"
# Test-only defaults; a model's preprocessor_config.json that names only its processor type gets all of them.
SEGMENTER_DEFAULTS = {"do_resize": True, "size": {"height": 64, "width": 64}, "resample": 2,
                      "do_center_crop": False, "crop_size": None, "do_rescale": True, "rescale_factor": 1 / 255,
                      "do_normalize": True, "image_mean": [0.485, 0.456, 0.406], "image_std": [0.229, 0.224, 0.225]}
DETECTOR_DEFAULTS = {"do_resize": True, "size": {"height": 96, "width": 96}, "resample": 3,
                     "do_center_crop": False, "crop_size": None, "do_rescale": True, "rescale_factor": 1 / 255,
                     "do_normalize": True, "image_mean": [0.48145466, 0.4578275, 0.40821073],
                     "image_std": [0.26862954, 0.26130258, 0.27577711]}


def no_runtime(asset, device, *queries):
    raise PerceptionCapabilityError("the toy families run only on injected backends")


def decode_segmenter(output, classes, frame):
    """Channels-last class logits (1, h, w, C) as (C, h, w)."""
    if getattr(output, "ndim", None) != 4 or output.shape[0] != 1:
        raise PerceptionInferenceError("toy segmenter output is not (1, h, w, C)")
    return np.moveaxis(output[0], -1, 0)


def decode_detector(output, queries, frame):
    """Candidate rows {query, score, corners: normalized (x0, y0, x1, y1)} as (query, score, box in pixels)."""
    if not isinstance(output, list) or any(not isinstance(row, dict) or set(row) != {"query", "score", "corners"}
                                           for row in output):
        raise PerceptionInferenceError("toy detector output is not a list of candidate rows")
    height, width = frame
    query = np.array([row["query"] for row in output], dtype=np.int64)
    score = np.array([row["score"] for row in output], dtype=np.float64)
    corners = np.array([row["corners"] for row in output], dtype=np.float64).reshape(len(output), 4)
    return query, score, corners * np.array([width, height, width, height])


SEGMENTER_FAMILY = register(ModelFamily(
    role=SEGMENTATION_ROLE, name=SEGMENTER, model_type=SEGMENTER_TYPE, model_classes=(SEGMENTER_CLASS,),
    processors=frozenset({SEGMENTER_PROCESSOR}), preprocessing_defaults=SEGMENTER_DEFAULTS,
    source="test-only toy family (framework/toolkit/tests)", module=__name__, backend=no_runtime, decode=decode_segmenter))
DETECTOR_FAMILY = register(ModelFamily(
    role=DETECTION_ROLE, name=DETECTOR, model_type=DETECTOR_TYPE, model_classes=(DETECTOR_CLASS,),
    processors=frozenset({DETECTOR_PROCESSOR}), preprocessing_defaults=DETECTOR_DEFAULTS,
    source="test-only toy family (framework/toolkit/tests)", module=__name__, backend=no_runtime, decode=decode_detector))
