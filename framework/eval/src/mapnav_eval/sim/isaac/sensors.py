"""Isaac Sim's camera data types as rig channels (``sim.sensors``, fw-16): each camera channel reads one Replicator
annotator (``ChannelType.annotator``), and ``convert`` turns that annotator's output into the channel's declared
dtype and shape. Pure numpy: no Isaac import, so it is unit-tested with a fake annotator registry
(tests/test_sensors.py); ``IsaacGo2Backend.configure_camera`` attaches them with the camera and ``render_many`` reads
them after its render-stamp check, NOT RUN ON ISAAC (isaac51's ``sensor_kinds`` flag holds rgb and depth only).

Conversions: ``rgb`` drops the RGBA alpha; ``normals`` keeps x y z of the annotator's four; ``motion_vectors`` keeps
the two image-plane components; a segmentation annotator's ``{"data", "info"}`` gives its ``data`` (the id table in
``info`` is not a channel); every depth-like type is float32 H x W.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, Mapping

import numpy as np

from ..sensors import CAMERA, KINDS


def annotator_of(data_type: str) -> str:
    """The Replicator annotator a camera data type reads; KeyError for a data type the camera kind lacks."""
    ct = KINDS[CAMERA].channels[data_type]
    if ct.annotator is None:
        raise KeyError(f"camera data type {data_type!r} names no annotator")
    return ct.annotator


def convert(data_type: str, raw: Any) -> np.ndarray:
    """An annotator's output as the channel's array (its declared dtype; the trailing components the channel keeps)."""
    ct = KINDS[CAMERA].channels[data_type]
    if isinstance(raw, Mapping):                     # segmentation annotators: {"data": ..., "info": {...}}
        raw = raw["data"]
    a = np.asarray(raw)
    keep = ct.shape[2] if len(ct.shape) == 3 else None
    if keep is not None:
        if a.ndim != 3 or a.shape[2] < keep:
            raise ValueError(f"{data_type}: the annotator gave shape {list(a.shape)}, not H x W x >= {keep}")
        a = a[..., :keep]
    elif a.ndim == 3 and a.shape[2] == 1:
        a = a[..., 0]
    return np.ascontiguousarray(a.astype(ct.dtype, copy=False))


class CameraAnnotators:
    """The annotators of one camera's data types on its render product: one annotator per distinct name (``rgb``
    and ``rgba`` share one), attached once; ``shared``: {annotator name: one already on the render product}, used
    rather than attached again; ``read()`` gives {data type: array}. ``registry``: Replicator's
    ``AnnotatorRegistry`` (or a fake with ``get_annotator(name)`` returning objects with ``attach`` and
    ``get_data``)."""

    def __init__(self, registry, render_product, data_types: Iterable[str], shared: Mapping[str, Any] | None = None):
        self.data_types = tuple(data_types)
        self._anns: Dict[str, Any] = {}
        self._own: list = []
        shared = {k: v for k, v in (shared or {}).items() if v is not None}
        for dt in self.data_types:
            name = annotator_of(dt)
            if name in self._anns:
                continue
            if name in shared:                       # already on the render product (the camera's rgb or depth)
                self._anns[name] = shared[name]
                continue
            ann = registry.get_annotator(name)
            ann.attach([render_product])
            self._anns[name] = ann
            self._own.append(ann)

    def read(self, data_types: Iterable[str] | None = None) -> Dict[str, np.ndarray]:
        wanted = self.data_types if data_types is None else tuple(data_types)
        raw = {name: ann.get_data() for name, ann in self._anns.items()}
        return {dt: convert(dt, raw[annotator_of(dt)]) for dt in wanted}

    def detach(self) -> None:
        """Detach the annotators this attached (never a shared one: its camera detaches it)."""
        for ann in self._own:
            ann.detach()
        self._anns.clear()
        self._own.clear()


__all__ = ["CameraAnnotators", "annotator_of", "convert"]
