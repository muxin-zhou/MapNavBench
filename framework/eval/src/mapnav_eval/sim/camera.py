"""Camera calibration helpers (pure numpy): intrinsics and extrinsics of a CameraConfig, and the matching USD camera
(USD cameras look along -Z with +Y up; row-vector matrices). The USD camera is a world-level prim placed from the base
pose (the TRUNK origin) before each render; ``Extrinsics`` (the API) refer to the base FOOTPRINT (on the ground below
the trunk)."""
from __future__ import annotations

import math

import numpy as np

from .api import Extrinsics, Intrinsics
from .params import CameraConfig

USD_HORIZONTAL_APERTURE_MM = 20.955


def intrinsics_from_config(cfg: CameraConfig) -> Intrinsics:
    """A centred pinhole of the camera's HFOV, or its full pinhole intrinsics when it gives them."""
    if cfg.fx is not None:
        return Intrinsics(width=cfg.width, height=cfg.height, fx=float(cfg.fx), fy=float(cfg.fy), cx=float(cfg.cx),
                          cy=float(cfg.cy))
    return Intrinsics.from_hfov(cfg.width, cfg.height, cfg.hfov_deg)


def intrinsics_from_usd(width: int, height: int, focal_mm: float, h_aperture_mm: float, v_aperture_mm: float,
                        h_offset_mm: float = 0.0, v_offset_mm: float = 0.0) -> Intrinsics:
    """Pinhole intrinsics of a USD camera rendered at width x height: the principal point at the image centre, moved
    by the aperture offsets (``usd_camera_attrs``'s convention: + moves it right / down)."""
    return Intrinsics(width=width, height=height, fx=width * focal_mm / h_aperture_mm,
                      fy=height * focal_mm / v_aperture_mm,
                      cx=(width - 1) / 2.0 + h_offset_mm * width / h_aperture_mm,
                      cy=(height - 1) / 2.0 + v_offset_mm * height / v_aperture_mm)


def extrinsics_from_config(cfg: CameraConfig) -> Extrinsics:
    """Calibration extrinsics: the mount (forward, left) on the trunk at the calibration height above level ground,
    turned, pitched and rolled as the camera says."""
    return Extrinsics.from_mount(forward_m=cfg.forward_m, height_m=cfg.height_m, pitch_deg=cfg.pitch_deg,
                                 yaw_offset_deg=cfg.yaw_offset_deg, left_m=cfg.left_m, roll_deg=cfg.roll_deg)


def usd_camera_attrs(cfg: CameraConfig) -> dict:
    """The USD camera attributes of a camera: focal length and apertures (mm) giving its fx and fy at its resolution,
    and the aperture offsets that move the principal point to (cx, cy). A centred pinhole has no offsets (today's
    attributes, unchanged). UNTESTED ON ISAAC for a camera with full intrinsics (fx != fy or an off-centre principal
    point): the sign of USD's horizontalApertureOffset / verticalApertureOffset (here + moves the principal point
    right / down) is to be confirmed on Isaac Sim (framework/eval/README.md, "Cameras")."""
    if cfg.fx is None:
        f = USD_HORIZONTAL_APERTURE_MM / (2.0 * math.tan(math.radians(cfg.hfov_deg) / 2.0))
        return {"focalLength": f, "horizontalAperture": USD_HORIZONTAL_APERTURE_MM,
                "verticalAperture": USD_HORIZONTAL_APERTURE_MM * cfg.height / cfg.width}
    f = float(cfg.fx) * USD_HORIZONTAL_APERTURE_MM / cfg.width
    v_ap = cfg.height * f / float(cfg.fy)
    return {"focalLength": f, "horizontalAperture": USD_HORIZONTAL_APERTURE_MM, "verticalAperture": v_ap,
            "horizontalApertureOffset": (float(cfg.cx) - (cfg.width - 1) / 2.0) * USD_HORIZONTAL_APERTURE_MM / cfg.width,
            "verticalApertureOffset": (float(cfg.cy) - (cfg.height - 1) / 2.0) * v_ap / cfg.height}


def usd_local_transform(cfg: CameraConfig) -> np.ndarray:
    """Row-vector 4x4 USD transform of the camera prim under the base link (trunk origin). Rows 0-2 = the USD camera's
    X, Y, Z axes in the base frame (X right, Y up, camera looks along -Z), row 3 = position."""
    E = Extrinsics.from_mount(forward_m=cfg.forward_m, height_m=cfg.mount_up_m, pitch_deg=cfg.pitch_deg,
                              yaw_offset_deg=cfg.yaw_offset_deg, left_m=cfg.left_m,
                              roll_deg=cfg.roll_deg).matrix()                  # relative to the TRUNK origin
    R = E[:3, :3]
    x_usd, y_usd, z_usd = R[:, 0], -R[:, 1], -R[:, 2]     # optical x right / y down / z forward -> USD
    T = np.eye(4)
    T[0, :3], T[1, :3], T[2, :3] = x_usd, y_usd, z_usd
    T[3, :3] = E[:3, 3]
    return T
