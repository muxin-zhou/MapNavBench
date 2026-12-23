"""OWLv2 (``owlv2``): open-vocabulary object detection by ``Owlv2ForObjectDetection``.

Its documented pre- and post-processing, verified against the installed ``transformers`` 4.56.1 source (the slow
``Owlv2ImageProcessor``; ``scripts/perception_parity.py`` compares this module with it bit for bit):

- the frame is rescaled (float64 product cast to float32), padded to a square of side S = max(H, W) at the bottom
  and right with 0.5 (mid-gray), resized to the model's square input with scipy (a Gaussian anti-aliasing filter of
  sigma max(0, (factor - 1) / 2), mode "mirror", then a linear ``zoom``, ``grid_mode=True``), clipped to the padded
  frame's range and normalized with the CLIP statistics (``Owlv2Preparation``: the family's ``preparation``, so the
  per-frame path never imports transformers);
- the queries are tokenized as ``Owlv2Processor`` does, padded to 16 tokens; a query of more than 16 tokens (start
  and end included) is refused when the backend loads, since the text tower has 16 positions;
- per patch the best query logit is passed through a sigmoid; the ``(cx, cy, w, h)`` box is relative to the padded
  square, so its corners are scaled by S on both axes (transformers' ``post_process_object_detection`` for OWLv2).
  A box may lie partly or wholly in the gray padding; the shared code drops a box wholly outside the frame.

The runtime is pinned (``RUNTIME``): the preparation's pixels are scipy's ``ndimage`` arithmetic, so scipy is pinned
with the transformers stack.
"""
from __future__ import annotations

from dataclasses import dataclass
import io
from pathlib import Path

from . import (DETECTION_ROLE, FamilyRuntime, ModelFamily, PerceptionCapabilityError, normalization,
               processor_config, read_json, register, require_runtime, rescale_factor)
from .owlvit import decode as owlvit_decode

MAX_QUERY_TOKENS = 16          # the text tower's positions, start and end tokens included
PAD_VALUE = 0.5                # Owlv2ImageProcessor.pad: mid-gray, after rescaling
RUNTIME = FamilyRuntime(label="transformers_local_files_only", packages=(
    ("torch", "2.7.0"), ("transformers", "4.56.1"), ("tokenizers", "0.22.2"), ("safetensors", "0.8.0"),
    ("scipy", "1.15.3")))
DEFAULTS = {"do_rescale": True, "rescale_factor": 1 / 255, "do_pad": True, "do_resize": True,
            "size": {"height": 960, "width": 960}, "do_normalize": True,
            "image_mean": [0.48145466, 0.4578275, 0.40821073], "image_std": [0.26862954, 0.26130258, 0.27577711]}


@dataclass(frozen=True)
class Owlv2Preparation:
    """``Owlv2ImageProcessor.preprocess`` for one frame: rescale, pad to a square, scipy resize to ``size`` x
    ``size``, clip, normalize; ``pixel_values`` float32 (1, 3, size, size) and the frame (H, W)."""
    size: int
    rescale_factor: float
    pad_value: float
    mean: list[float]
    std: list[float]

    @classmethod
    def from_model(cls, directory: Path, family: ModelFamily) -> "Owlv2Preparation":
        """The family's defaults overridden by the model's ``preprocessor_config.json``. Refused: another processor
        (the fast one included), a step turned off, a non-square size and a size other than the vision tower's
        ``image_size`` (its position embeddings are fixed)."""
        config = processor_config(directory, family)
        values = dict(family.preprocessing_defaults)
        values.update({key: config[key] for key in values if key in config})
        if not all(values[key] is True for key in ("do_rescale", "do_pad", "do_resize", "do_normalize")):
            raise PerceptionCapabilityError("owlv2 preprocessing reproduces only rescale, pad, resize and normalize, "
                                            "each on")
        size = values["size"]
        if (not isinstance(size, dict) or set(size) != {"height", "width"} or size["height"] != size["width"]
                or isinstance(size["height"], bool) or not isinstance(size["height"], int) or size["height"] < 1):
            raise PerceptionCapabilityError(f"owlv2 resize size must be one square height and width, not {size!r}")
        vision = read_json(Path(directory) / "config.json", f"{family.role} model config").get("vision_config")
        image_size = vision.get("image_size") if isinstance(vision, dict) else None
        if image_size != size["height"]:
            raise PerceptionCapabilityError(f"owlv2 resize size {size['height']} differs from the vision tower's "
                                            f"image_size {image_size!r}")
        factor = rescale_factor(values["rescale_factor"], family)
        mean, std = normalization(values["image_mean"], values["image_std"], family)
        return cls(size["height"], factor, PAD_VALUE, list(mean), list(std))

    def __call__(self, rgb_png: bytes):
        import numpy as np
        from PIL import Image
        from scipy import ndimage
        with Image.open(io.BytesIO(rgb_png)) as opened:
            image = np.array(opened.convert("RGB"))
        height, width = image.shape[:2]
        side = max(height, width)
        padded = (image.astype(np.float64) * self.rescale_factor).astype(np.float32)
        padded = np.pad(padded, ((0, side - height), (0, side - width), (0, 0)), mode="constant",
                        constant_values=self.pad_value)
        factors = np.divide(padded.shape, (self.size, self.size, padded.shape[2]))
        filtered = ndimage.gaussian_filter(padded, np.maximum(0, (factors - 1) / 2), cval=0, mode="mirror")
        resized = ndimage.zoom(filtered, [1 / f for f in factors], order=1, mode="mirror", cval=0, grid_mode=True)
        resized = np.clip(resized, np.min(padded), np.max(padded))
        resized = (resized - np.array(self.mean, dtype=np.float32)) / np.array(self.std, dtype=np.float32)
        return np.ascontiguousarray(resized.transpose(2, 0, 1)[None]), (height, width)


def query_tokens(tokenizer, queries):
    """The queries as ``Owlv2Processor`` tokenizes them (padded to the tokenizer's 16 tokens, numpy); a query of
    more than ``MAX_QUERY_TOKENS`` tokens, start and end included, is refused (the processor would fail or cut it)."""
    long = [(text, count) for text in queries if (count := len(tokenizer(text)["input_ids"])) > MAX_QUERY_TOKENS]
    if long:
        raise PerceptionCapabilityError(f"owlv2 queries longer than {MAX_QUERY_TOKENS} tokens (start and end "
                                        f"included): {long}")
    return tokenizer(list(queries), padding="max_length", return_tensors="np")


class TransformersOwlv2:
    """Production OWLv2 backend: the queries are tokenized (and refused when too long) before the weights load."""

    def __init__(self, asset, device: str, queries: tuple[str, ...]):
        torch = require_runtime(device)
        from transformers import AutoTokenizer, Owlv2ForObjectDetection
        self._torch, self._device = torch, torch.device(device)
        encoded = query_tokens(AutoTokenizer.from_pretrained(asset.model_dir, local_files_only=True), queries)
        self._input_ids = torch.from_numpy(encoded["input_ids"]).to(self._device)
        self._attention_mask = torch.from_numpy(encoded["attention_mask"]).to(self._device)
        self._model = Owlv2ForObjectDetection.from_pretrained(
            asset.model_dir, local_files_only=True).to(self._device).eval()

    def __call__(self, pixel_values):
        with self._torch.inference_mode():
            output = self._model(input_ids=self._input_ids, attention_mask=self._attention_mask,
                                 pixel_values=self._torch.from_numpy(pixel_values).to(self._device))
        return (output.logits.detach().float().cpu().numpy(),
                output.pred_boxes.detach().float().cpu().numpy())


def decode(output, queries: int, frame: tuple[int, int]):
    """``(logits (1, P, queries), boxes (1, P, 4))`` of the one image as (query, score, box) per patch: OWL-ViT's
    decoding with the boxes scaled by the padded square's side, max(H, W), on both axes."""
    side = max(frame)
    return owlvit_decode(output, queries, (side, side))


register(ModelFamily(
    role=DETECTION_ROLE, name="owlv2", model_type="owlv2", model_classes=("Owlv2ForObjectDetection",),
    processors=frozenset({"Owlv2ImageProcessor"}), preprocessing_defaults=DEFAULTS,
    source="transformers 4.56.1: Owlv2ImageProcessor (slow) preprocessing, Owlv2ForObjectDetection logits and "
           "pred_boxes, post_process_object_detection's box scale",
    module=__name__, backend=TransformersOwlv2, decode=decode, preparation=Owlv2Preparation.from_model,
    runtime=RUNTIME))
