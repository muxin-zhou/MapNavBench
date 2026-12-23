"""Pixel -> relative bearing and range through a view's calibration.

Conventions (``mapnav_toolkit.runtime.CameraCalibration``):
- ``T_base_cam`` maps optical-frame points (x right, y down, z forward) to the base footprint frame
  (x forward, y left, z up; the origin is on the ground below the robot);
- bearings are degrees, clockwise-positive, relative to the robot heading at the capture: bearing = -atan2(y, x).

The range of a pixel comes from the measured depth at that pixel when the executor has it (optical-z depth of the
same view), else from the intersection of the pixel ray with level ground (z = 0). A pixel at or above the horizon
without depth has no range. Which source was used is reported with the result.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Literal

from .runtime import wrap_deg

RangeSource = Literal["depth", "ground_plane", "none"]


@dataclass(frozen=True)
class PixelTarget:
    """Where a pixel of a view lies relative to the robot at the capture."""
    view_id: str
    pixel: tuple[float, float]
    bearing_deg: float               # CW+ from the robot heading at the capture, in [-180, 180]
    range_m: float | None            # horizontal distance from the robot origin, when known
    range_source: RangeSource

    def to_dict(self) -> dict:
        return {"view_id": self.view_id, "pixel": list(self.pixel), "bearing_deg": round(self.bearing_deg, 2),
                "range_m": None if self.range_m is None else round(self.range_m, 3),
                "range_source": self.range_source}


def bearing_of(x: float, y: float) -> float:
    """CW+ bearing of a base-frame direction (x forward, y left)."""
    return wrap_deg(-math.degrees(math.atan2(y, x)))


def _field(calibration: Any, name: str):
    return calibration[name] if isinstance(calibration, dict) else getattr(calibration, name)


def pixel_ray(calibration: Any, u: float, v: float) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Camera centre and the (optical-z = 1) ray direction of pixel (u, v), both in the base frame.

    ``calibration`` is a ``mapnav_toolkit`` CameraCalibration or its ``to_dict()`` (as stored in ``memory.View``).
    A point at optical depth z along the pixel lies at ``centre + z * direction``.
    """
    transform = _field(calibration, "T_base_cam")
    optical = ((u - _field(calibration, "cx")) / _field(calibration, "fx"),
               (v - _field(calibration, "cy")) / _field(calibration, "fy"), 1.0)
    direction = tuple(sum(float(transform[i][j]) * optical[j] for j in range(3)) for i in range(3))
    centre = tuple(float(transform[i][3]) for i in range(3))
    return centre, direction


def depth_at(depth: Any, u: float, v: float, window_px: int) -> float | None:
    """Median finite positive optical-z depth in a (2 * window_px + 1)^2 window around (u, v), or None.

    ``depth`` is a ``mapnav_toolkit`` DepthFrame (its ``array()`` is H x W optical z, ``inf`` where nothing is hit).
    """
    import numpy as np
    array = depth.array()
    height, width = array.shape
    col, row = int(round(u)), int(round(v))
    if not (0 <= col < width and 0 <= row < height):
        return None
    patch = array[max(0, row - window_px):row + window_px + 1, max(0, col - window_px):col + window_px + 1]
    values = patch[np.isfinite(patch) & (patch > 0)]
    return float(np.median(values)) if values.size else None


def _pixel_ray_and_depth(view_id: str, calibration: Any, pixel: tuple[float, float], depth: Any,
                         depth_window_px: int) -> tuple[tuple[float, ...], tuple[float, ...], float | None, RangeSource]:
    """The one reading of a pixel that ``pixel_target`` and ``pixel_height`` share: (camera centre, ray direction, optical depth z
    along it or None, its source): measured depth first (the ray then through the pixel's centre, where depth is sampled), else the
    level-ground intersection, else none."""
    u, v = float(pixel[0]), float(pixel[1])
    width, height = _field(calibration, "width"), _field(calibration, "height")
    if not (-0.5 <= u <= width - 0.5 and -0.5 <= v <= height - 0.5):
        raise ValueError(f"pixel {pixel} lies outside view {view_id} ({width} x {height})")
    centre, direction = pixel_ray(calibration, u, v)
    z = None if depth is None else depth_at(depth, u, v, depth_window_px)
    source: RangeSource = "depth"
    if z is not None:
        # Depth is sampled at the pixel centre; place the point on that pixel's own ray.
        centre, direction = pixel_ray(calibration, round(u), round(v))
    if z is None and direction[2] < 0 < centre[2]:
        z, source = -centre[2] / direction[2], "ground_plane"
    if z is None:
        source = "none"
    return centre, direction, z, source


def pixel_target(view_id: str, calibration: Any, pixel: tuple[float, float], *, depth: Any = None,
                 depth_window_px: int = 1) -> PixelTarget:
    """Bearing and range of a pixel: measured depth first, else the level-ground intersection, else bearing only."""
    u, v = float(pixel[0]), float(pixel[1])
    centre, direction, z, source = _pixel_ray_and_depth(view_id, calibration, pixel, depth, depth_window_px)
    if z is None:
        return PixelTarget(view_id, (u, v), bearing_of(direction[0], direction[1]), None, "none")
    x, y = centre[0] + z * direction[0], centre[1] + z * direction[1]
    return PixelTarget(view_id, (u, v), bearing_of(x, y), math.hypot(x, y), source)


def pixel_height(view_id: str, calibration: Any, pixel: tuple[float, float], *, depth: Any = None,
                 depth_window_px: int = 1) -> float | None:
    """The height above the level ground (the base frame's z = 0, the ground ``pixel_target`` assumes) of the point a pixel shows, by
    the same reading as ``pixel_target`` (its ray and its depth); None when the measured depth gives no point there (a level-ground
    point is at 0 by construction, so only a depth point has a height worth telling)."""
    centre, direction, z, source = _pixel_ray_and_depth(view_id, calibration, pixel, depth, depth_window_px)
    if source != "depth":
        return None
    return centre[2] + z * direction[2]
