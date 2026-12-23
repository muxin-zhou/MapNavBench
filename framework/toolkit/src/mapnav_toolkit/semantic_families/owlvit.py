"""OWL-ViT (``owlvit``): open-vocabulary object detection by ``OwlViTForObjectDetection``.

Its documented pre- and post-processing, verified against the installed ``transformers`` 4.56.1 source:
``OwlViTImageProcessor`` (not OWLv2's padded variant) takes the same resize, rescale and normalize steps as SegFormer's
with CLIP statistics; per patch the best query logit is passed through a sigmoid, and the ``(cx, cy, w, h)`` box is
converted to corners and scaled by the frame size. Non-maximum suppression is the shared code's own step.
"""
from __future__ import annotations

from . import DETECTION_ROLE, ModelFamily, PerceptionInferenceError, all_finite, box_corners, register, require_runtime


class TransformersOwlViT:
    """Production OWL-ViT backend; the configured queries are tokenized once."""

    def __init__(self, asset, device: str, queries: tuple[str, ...]):
        torch = require_runtime(device)
        from transformers import AutoTokenizer, OwlViTForObjectDetection
        self._torch, self._device = torch, torch.device(device)
        tokenizer = AutoTokenizer.from_pretrained(asset.model_dir, local_files_only=True)
        # OwlViTProcessor pads text queries to the tokenizer's maximum length.
        encoded = tokenizer(list(queries), padding="max_length", return_tensors="np")
        self._input_ids = torch.from_numpy(encoded["input_ids"]).to(self._device)
        self._attention_mask = torch.from_numpy(encoded["attention_mask"]).to(self._device)
        self._model = OwlViTForObjectDetection.from_pretrained(
            asset.model_dir, local_files_only=True).to(self._device).eval()

    def __call__(self, pixel_values):
        with self._torch.inference_mode():
            output = self._model(input_ids=self._input_ids, attention_mask=self._attention_mask,
                                 pixel_values=self._torch.from_numpy(pixel_values).to(self._device))
        return (output.logits.detach().float().cpu().numpy(),
                output.pred_boxes.detach().float().cpu().numpy())


def decode(output, queries: int, frame: tuple[int, int]):
    """``(logits (1, P, queries), boxes (1, P, 4))`` of the one image as (query, score, box) per patch: the best
    query, the sigmoid of its logit, and the box's corners in frame pixels."""
    import numpy as np
    if not isinstance(output, tuple) or len(output) != 2:
        raise PerceptionInferenceError("detection output must be (logits, boxes)")
    logits, boxes = output
    if (getattr(logits, "ndim", None) != 3 or logits.shape[0] != 1 or logits.shape[2] != queries
            or getattr(boxes, "shape", None) != (1, logits.shape[1], 4)
            or not all_finite(logits) or not all_finite(boxes)):
        raise PerceptionInferenceError("detection output does not match the configured queries")
    box = box_corners(boxes[0], frame)              # OWL-ViT boxes are sigmoid-normalized (cx, cy, w, h) in [0, 1]
    logits = logits[0].astype("float64")
    query = logits.argmax(axis=1)
    score = 1.0 / (1.0 + np.exp(-logits[np.arange(len(query)), query]))
    return query, score, box


register(ModelFamily(
    role=DETECTION_ROLE, name="owlvit", model_type="owlvit",
    model_classes=("OwlViTForObjectDetection",),
    processors=frozenset({"OwlViTImageProcessor", "OwlViTFeatureExtractor"}),
    preprocessing_defaults={"do_resize": True, "size": {"height": 768, "width": 768}, "resample": 3,
                            "do_center_crop": False, "crop_size": {"height": 768, "width": 768}, "do_rescale": True,
                            "rescale_factor": 1 / 255, "do_normalize": True,
                            "image_mean": [0.48145466, 0.4578275, 0.40821073],
                            "image_std": [0.26862954, 0.26130258, 0.27577711]},
    source="transformers 4.56.1: OwlViTImageProcessor defaults, OwlViTForObjectDetection logits and pred_boxes",
    module=__name__, backend=TransformersOwlViT, decode=decode))
