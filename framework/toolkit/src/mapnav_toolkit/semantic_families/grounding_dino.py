"""Grounding DINO (``grounding_dino``): open-vocabulary object detection by ``GroundingDinoForObjectDetection``.

Its documented pre- and post-processing, verified against the installed ``transformers`` 4.56.1 source (the slow
``GroundingDinoImageProcessor`` and ``GroundingDinoProcessor``; ``scripts/perception_parity.py`` compares this module
with them):

- the frame is resized with PIL to the aspect-preserving size of ``get_size_with_aspect_ratio`` (shortest edge 800,
  longest 1333: 1280 x 720 becomes 1333 x 750), rescaled (float64 product cast to float32) and normalized with the
  ImageNet statistics; the model also gets ``pixel_mask``, all ones for one image (``GroundingDinoPreparation``: the
  family's ``preparation``, so the per-frame path never imports transformers);
- the queries are lowercased and merged into one prompt, ``"q0. q1. ..."``, tokenized with the special tokens and
  without padding; each query's tokens are found from the tokenizer's character offsets. Refused when the backend
  loads, before the weights: a "." or "?" inside a query (the merging rule and the model's phrase delimiters), two
  queries equal once lowercased, a query with no token, and a prompt of more than 256 tokens (the model would cut it
  silently);
- the backend returns the finite part of the class logits, ``logits[:, :, :L]`` for a prompt of L tokens (the model
  writes -inf past the prompt), with the boxes and each query's token positions.

Scoring (``decode``) is the original GroundingDINO evaluation (its ``PostProcessCocoGrounding``): for each candidate
box and query, the mean probability (sigmoid of the logit) over the query's tokens, ``sum / (tokens + 1e-6)``; the
box takes the query with the highest mean, and that mean is its score, in [0, 1). The ``(cx, cy, w, h)`` box is
relative to the resized frame, so x scales by W and y by H.

Where it disagrees with transformers' ``post_process_grounded_object_detection`` (and the original repository's
``predict``): those score a box by its most probable token among ALL 256 positions, the prompt's ``[CLS]``,
``[SEP]`` and "." included, and label it with every token above a text threshold, so the label is a phrase, not a
query. The two agree, up to the factor 1 / (1 + 1e-6), only when every query is one token and the box's most probable
token is one of them. A query of several tokens differs: its mean is at most its tokens' maximum, which is at most
transformers' score. The committed configuration's queries are written for OWL-ViT ("a person", "a car", ...): under
BERT each is two tokens, the article and the noun, so every mean includes the probability of an "a" that all the
queries share, and transformers' maximum can land on such an "a", which names no query. The two scores are on
different scales, so ``minimum_score`` does not transfer between them.

The runtime is pinned (``RUNTIME``): the transformers stack the parity was checked with, and Pillow, whose resize makes
the preparation's pixels (as scipy's makes OWLv2's). ``mm_grounding_dino`` shares this code but not the family: its
models declare another ``model_type`` and class (``MMGroundingDinoForObjectDetection``) and calibrate their scores
differently; it is not registered.
"""
from __future__ import annotations

from dataclasses import dataclass
import io
from pathlib import Path

from . import (DETECTION_ROLE, FamilyRuntime, ModelFamily, PerceptionCapabilityError, PerceptionInferenceError,
               all_finite, box_corners, normalization, processor_config, read_json, register, require_runtime,
               resample_filter, rescale_factor)

MAX_TEXT_TOKENS = 256          # the model's max_text_len: the prompt, [CLS], [SEP] and the dots included
DELIMITERS = (".", "?")        # the model's phrase delimiters (token ids 1012, 1029), never inside a query
RUNTIME = FamilyRuntime(label="transformers_local_files_only", packages=(
    ("torch", "2.7.0"), ("transformers", "4.56.1"), ("tokenizers", "0.22.2"), ("safetensors", "0.8.0"),
    ("pillow", "12.3.0")))
DEFAULTS = {"do_resize": True, "size": {"shortest_edge": 800, "longest_edge": 1333}, "resample": 2,
            "do_rescale": True, "rescale_factor": 1 / 255, "do_normalize": True,
            "image_mean": [0.485, 0.456, 0.406], "image_std": [0.229, 0.224, 0.225], "pad_size": None}


def resized_size(height: int, width: int, shortest_edge: int, longest_edge: int) -> tuple[int, int]:
    """transformers' ``get_size_with_aspect_ratio((height, width), shortest_edge, longest_edge)``, as (height,
    width)."""
    raw_size, size = None, shortest_edge
    low, high = float(min(height, width)), float(max(height, width))
    if high / low * size > longest_edge:
        raw_size = longest_edge * low / high
        size = int(round(raw_size))
    if (height <= width and height == size) or (width <= height and width == size):
        return height, width
    if width < height:
        return (int(raw_size * height / width) if raw_size is not None else int(size * height / width)), size
    return size, (int(raw_size * width / height) if raw_size is not None else int(size * width / height))


def _positive_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


@dataclass(frozen=True)
class GroundingDinoPreparation:
    """``GroundingDinoImageProcessor.preprocess`` for one frame: PIL resize to the aspect-preserving size, rescale,
    normalize; ``(pixel_values float32 (1, 3, h, w), pixel_mask int64 (1, h, w) of ones)`` and the frame (H, W)."""
    shortest_edge: int
    longest_edge: int
    resample: int
    rescale_factor: float
    mean: list[float]
    std: list[float]

    @classmethod
    def from_model(cls, directory: Path, family: ModelFamily) -> "GroundingDinoPreparation":
        """The family's defaults overridden by the model's ``preprocessor_config.json``. Refused: another processor,
        a step turned off, a size other than shortest and longest edge, and a ``pad_size``."""
        config = processor_config(directory, family)
        values = dict(family.preprocessing_defaults)
        values.update({key: config[key] for key in values if key in config})
        if not all(values[key] is True for key in ("do_resize", "do_rescale", "do_normalize")):
            raise PerceptionCapabilityError("grounding_dino preprocessing reproduces only resize, rescale and "
                                            "normalize, each on")
        size = values["size"]
        if (not isinstance(size, dict) or set(size) != {"shortest_edge", "longest_edge"}
                or not all(_positive_int(v) for v in size.values()) or size["shortest_edge"] > size["longest_edge"]):
            raise PerceptionCapabilityError(f"grounding_dino resize size must be a shortest and a longest edge, not "
                                            f"{size!r}")
        if values["pad_size"] is not None:
            raise PerceptionCapabilityError("grounding_dino pad_size is not supported (one frame is never padded)")
        resample = resample_filter(values["resample"], family)
        factor = rescale_factor(values["rescale_factor"], family)
        mean, std = normalization(values["image_mean"], values["image_std"], family)
        return cls(size["shortest_edge"], size["longest_edge"], resample, factor, list(mean), list(std))

    def __call__(self, rgb_png: bytes):
        import numpy as np
        from PIL import Image
        with Image.open(io.BytesIO(rgb_png)) as opened:
            image = opened.convert("RGB")
        frame = (image.height, image.width)
        height, width = resized_size(*frame, self.shortest_edge, self.longest_edge)
        array = np.array(image.resize((width, height), resample=self.resample, reducing_gap=None))
        array = (array.astype(np.float64) * self.rescale_factor).astype(np.float32)
        array = (array - np.array(self.mean, dtype=np.float32)) / np.array(self.std, dtype=np.float32)
        return ((np.ascontiguousarray(array.transpose(2, 0, 1)[None]), np.ones((1, height, width), dtype=np.int64)),
                frame)


def prompt(queries) -> tuple[list[str], str]:
    """The queries lowercased (``GroundingDinoProcessor``'s labels) and merged into its prompt, ``". ".join + "."``;
    a query with a delimiter, or two queries equal once lowercased, is refused."""
    delimited = [text for text in queries if any(mark in text for mark in DELIMITERS)]
    if delimited:
        raise PerceptionCapabilityError(f"grounding_dino queries may not contain {' or '.join(DELIMITERS)}: "
                                        f"{delimited}")
    labels = [text.strip().lower() for text in queries]
    if len(set(labels)) != len(labels):
        raise PerceptionCapabilityError(f"grounding_dino queries must differ once lowercased: {list(queries)}")
    return labels, ". ".join(labels) + "."


def prompt_tokens(tokenizer, queries):
    """The merged prompt tokenized as ``GroundingDinoProcessor`` does (special tokens, no padding, token type ids;
    numpy) and each query's token positions, from the character offsets: (``input_ids``, ``token_type_ids``,
    ``attention_mask`` arrays (1, L), spans). Refused: a query no token covers and a prompt past
    ``MAX_TEXT_TOKENS``."""
    labels, text = prompt(queries)
    encoded = tokenizer(text, add_special_tokens=True, padding=False, return_token_type_ids=True,
                        return_offsets_mapping=True, return_tensors="np")
    offsets = [tuple(int(v) for v in pair) for pair in encoded["offset_mapping"][0]]
    if len(offsets) > MAX_TEXT_TOKENS:
        raise PerceptionCapabilityError(f"grounding_dino prompt has {len(offsets)} tokens, more than "
                                        f"{MAX_TEXT_TOKENS}: {text!r}")
    spans, start = [], 0
    for label in labels:
        end = start + len(label)
        spans.append(tuple(t for t, (s, e) in enumerate(offsets) if (s, e) != (0, 0) and start <= s and e <= end))
        start = end + 2                             # past ". "
    empty = [label for label, span in zip(labels, spans) if not span]
    if empty:
        raise PerceptionCapabilityError(f"grounding_dino queries without a token: {empty}")
    arrays = {key: encoded[key] for key in ("input_ids", "token_type_ids", "attention_mask")}
    return arrays, tuple(spans)


def check_model_config(config: dict) -> None:
    """The model builds from its folder alone and reads 256 text tokens: no timm or pretrained backbone (either
    would load other weights), no backbone named by checkpoint, ``max_text_len`` 256."""
    wrong = {key: config.get(key, "absent") for key, right in (
        ("use_timm_backbone", lambda v: v is False), ("use_pretrained_backbone", lambda v: v is False),
        ("backbone", lambda v: v is None), ("max_text_len", lambda v: type(v) is int and v == MAX_TEXT_TOKENS))
        if key not in config or not right(config[key])}
    if wrong:
        raise PerceptionCapabilityError(f"grounding_dino model config must declare use_timm_backbone false, "
                                        f"use_pretrained_backbone false, backbone null and max_text_len "
                                        f"{MAX_TEXT_TOKENS}: {wrong}")


class TransformersGroundingDino:
    """Production Grounding DINO backend: the model config and the prompt are checked, and the prompt tokenized,
    before the weights load."""

    def __init__(self, asset, device: str, queries: tuple[str, ...]):
        torch = require_runtime(device)
        from transformers import AutoTokenizer, GroundingDinoForObjectDetection
        check_model_config(read_json(Path(asset.model_dir) / "config.json", "object_detection model config"))
        self._torch, self._device = torch, torch.device(device)
        arrays, self.spans = prompt_tokens(AutoTokenizer.from_pretrained(asset.model_dir, local_files_only=True),
                                           queries)
        self._length = arrays["input_ids"].shape[1]
        self._text = {key: torch.from_numpy(value).to(self._device) for key, value in arrays.items()}
        self._model = GroundingDinoForObjectDetection.from_pretrained(
            asset.model_dir, local_files_only=True).to(self._device).eval()

    def __call__(self, inputs):
        pixel_values, pixel_mask = inputs
        with self._torch.inference_mode():
            output = self._model(pixel_values=self._torch.from_numpy(pixel_values).to(self._device),
                                 pixel_mask=self._torch.from_numpy(pixel_mask).to(self._device), **self._text)
        return (output.logits.detach().float().cpu().numpy()[:, :, :self._length],
                output.pred_boxes.detach().float().cpu().numpy(), self.spans)


def query_scores(logits, spans):
    """Per candidate and query, the mean token probability over the query's tokens (the original GroundingDINO
    evaluation): ``sum(sigmoid(logits[n, t]) for t in span) / (len(span) + 1e-6)``, float64, (N, queries)."""
    import numpy as np
    with np.errstate(over="ignore"):
        probability = 1.0 / (1.0 + np.exp(-np.asarray(logits, dtype=np.float64)))
    return np.stack([probability[:, list(span)].sum(axis=1) / (len(span) + 1e-6) for span in spans], axis=1)


def decode(output, queries: int, frame: tuple[int, int]):
    """``(logits (1, N, L), boxes (1, N, 4), spans)`` of the one image as (query, score, box) per candidate: the query
    whose tokens' mean probability is highest, that mean, and the box's corners in frame pixels."""
    import numpy as np
    if not isinstance(output, tuple) or len(output) != 3:
        raise PerceptionInferenceError("detection output must be (logits, boxes, spans)")
    logits, boxes, spans = output
    if (getattr(logits, "ndim", None) != 3 or logits.shape[0] != 1
            or getattr(boxes, "shape", None) != (1, logits.shape[1], 4)
            or not isinstance(spans, tuple) or len(spans) != queries
            or any(not isinstance(span, tuple) or not span
                   or any(isinstance(t, bool) or not isinstance(t, int) or not 0 <= t < logits.shape[2] for t in span)
                   for span in spans)
            or not all_finite(logits) or not all_finite(boxes)):
        raise PerceptionInferenceError("detection output does not match the configured queries")
    box = box_corners(boxes[0], frame)
    scores = query_scores(logits[0], spans)
    query = scores.argmax(axis=1)
    return query, scores[np.arange(len(query)), query], box


register(ModelFamily(
    role=DETECTION_ROLE, name="grounding_dino", model_type="grounding-dino",
    model_classes=("GroundingDinoForObjectDetection",), processors=frozenset({"GroundingDinoImageProcessor"}),
    preprocessing_defaults=DEFAULTS,
    source="transformers 4.56.1: GroundingDinoImageProcessor (slow) preprocessing, GroundingDinoProcessor prompt, "
           "GroundingDinoForObjectDetection logits and pred_boxes; scores as the original GroundingDINO evaluation "
           "(PostProcessCocoGrounding)",
    module=__name__, backend=TransformersGroundingDino, decode=decode,
    preparation=GroundingDinoPreparation.from_model, runtime=RUNTIME))
