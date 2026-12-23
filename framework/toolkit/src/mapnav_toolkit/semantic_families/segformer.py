"""SegFormer (``segformer``): ground segmentation by ``SegformerForSemanticSegmentation``.

Its documented pre- and post-processing, verified against the installed ``transformers`` 4.56.1 source:
``SegformerImageProcessor`` resizes with PIL to ``size`` with the configured resample filter, rescales (float64
product cast to float32), then normalizes ``(x - mean) / std``; the logits ``(1, C, h, w)`` are bilinearly upsampled
(``align_corners=False``) to the frame and the arg-max class is taken (the shared code's step).
"""
from __future__ import annotations

from . import SEGMENTATION_ROLE, ModelFamily, PerceptionInferenceError, register, require_runtime


class TransformersSegmentation:
    """Production SegFormer backend: local files only, inference mode, no downloads."""

    def __init__(self, asset, device: str):
        torch = require_runtime(device)
        from transformers import SegformerForSemanticSegmentation
        self._torch, self._device = torch, torch.device(device)
        self._model = SegformerForSemanticSegmentation.from_pretrained(
            asset.model_dir, local_files_only=True).to(self._device).eval()

    def __call__(self, pixel_values):
        with self._torch.inference_mode():
            output = self._model(pixel_values=self._torch.from_numpy(pixel_values).to(self._device))
        return output.logits.detach().float().cpu().numpy()


def decode(logits, classes: int, frame: tuple[int, int]):
    """The logits ``(1, C, h, w)`` of the one image, as ``(C, h, w)``."""
    if getattr(logits, "ndim", None) != 4 or logits.shape[0] != 1:
        raise PerceptionInferenceError("segmentation output does not match the declared classes")
    return logits[0]


register(ModelFamily(
    role=SEGMENTATION_ROLE, name="segformer", model_type="segformer",
    model_classes=("SegformerForSemanticSegmentation",),
    processors=frozenset({"SegformerImageProcessor", "SegformerFeatureExtractor"}),
    preprocessing_defaults={"do_resize": True, "size": {"height": 512, "width": 512}, "resample": 2,
                            "do_center_crop": False, "crop_size": None, "do_rescale": True,
                            "rescale_factor": 1 / 255, "do_normalize": True,
                            "image_mean": [0.485, 0.456, 0.406], "image_std": [0.229, 0.224, 0.225]},
    source="transformers 4.56.1: SegformerImageProcessor defaults, SegformerForSemanticSegmentation logits",
    module=__name__, backend=TransformersSegmentation, decode=decode))
