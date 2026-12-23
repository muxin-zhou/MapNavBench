"""Test-only analytic rendering of calibrated depth rigs.

Production code never receives these scene inputs. It sees only what the
native harness provides: optical-z depth (``inf`` where nothing is hit), RGB,
calibration and the IMU roll/pitch at capture. Scene geometry, surface ids and
colours below exist only to synthesize those measurements.
"""
from __future__ import annotations

import math

import numpy as np

# Illustrative declared robot geometry for synthetic tests only. These are not
# measured capabilities of any robot and are not taken from an executor
# threshold, a curb or any scene; production must supply the robot's measured
# dimensions. The renderer tilts the body about the same declared pivot.
DECLARED_ROBOT = dict(footprint_radius_m=0.4, body_height_m=0.45, ground_clearance_m=0.08,
                      attitude_pivot_height_m=0.3)

SKY, FLOOR = 0, 1


def levelling(attitude_rp_deg, pivot_height_m):
    roll, pitch = (math.radians(a) for a in attitude_rp_deg)
    cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    return ry @ rx


def _box_hits(origin, directions, box):
    lower = np.array(box[0::2], dtype=float)
    upper = np.array(box[1::2], dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (lower - origin) / directions
        t2 = (upper - origin) / directions
    near = np.nanmax(np.where(np.isnan(t1), -np.inf, np.minimum(t1, t2)), axis=-1)
    far = np.nanmin(np.where(np.isnan(t2), np.inf, np.maximum(t1, t2)), axis=-1)
    return np.where((far >= near) & (near > 0), near, np.inf)


def ring_cameras(cfg):
    """The default rig's layout with ``cfg``'s intrinsics and mount: four cameras at clockwise bearings 0/90/180/270
    on the ring ``cfg``'s mount sweeps about the trunk (ids ``<camera_id>_bNNN``)."""
    import dataclasses
    out = []
    for b in (0, 90, 180, 270):
        yaw = math.radians(-b)
        out.append(dataclasses.replace(cfg, camera_id=f"{cfg.camera_id}_b{b:03d}", yaw_offset_deg=-float(b),
                                       forward_m=cfg.forward_m * math.cos(yaw), left_m=cfg.forward_m * math.sin(yaw)))
    return out


def render_rig(*, config=None, attitude=(0.0, 0.0), pivot_height_m=0.3, boxes=(),
               room_half_width_m=None, floor_label=None, palette=None, t=0.0, label_out=None,
               drop_off=None):
    """Render a rig of native frames over flat ground in the levelled base frame.

    ``boxes`` are axis-aligned (xmin, xmax, ymin, ymax, zmin, zmax) volumes;
    ``floor_label(x, y)`` returns integer surface ids for floor hits; ``palette``
    maps surface ids to RGB colours. ``drop_off=(x_edge, depth_m)`` lowers the
    ground beyond ``x_edge`` by ``depth_m`` (a step-down seen from its top). The
    body is tilted by ``attitude`` about the pivot, as the native IMU reports it.
    """
    from mapnav_eval.sim import api
    from mapnav_eval.sim.camera import extrinsics_from_config, intrinsics_from_config
    from mapnav_eval.sim.params import CameraConfig
    from mapnav_eval.sim.rig import bearing_of
    cfg = config or CameraConfig()
    level = levelling(attitude, pivot_height_m)
    pivot = np.array([0.0, 0.0, pivot_height_m])
    frames = []
    for camera in ring_cameras(cfg):
        intr, extr = intrinsics_from_config(camera), extrinsics_from_config(camera)
        y, x = np.indices((camera.height, camera.width))
        rays = np.stack(((x - intr.cx) / intr.fx, (y - intr.cy) / intr.fy, np.ones(x.shape)), axis=-1)
        transform = extr.matrix()
        rotation = level @ transform[:3, :3]
        origin = level @ (transform[:3, 3] - pivot) + pivot
        directions = rays @ rotation.T
        depth = np.full(x.shape, np.inf)
        labels = np.full(x.shape, SKY)
        with np.errstate(divide="ignore", invalid="ignore"):
            floor = np.where(directions[..., 2] < 0, -origin[2] / directions[..., 2], np.inf)
            if drop_off is not None:
                edge, drop = drop_off
                beyond = origin[0] + floor * directions[..., 0] > edge
                lower = np.where(directions[..., 2] < 0, (-drop - origin[2]) / directions[..., 2], np.inf)
                floor = np.where(beyond, lower, floor)
        hit = floor < depth
        depth[hit] = floor[hit]
        if floor_label is None:
            labels[hit] = FLOOR
        else:
            points = origin + floor[..., None] * directions
            labels[hit] = np.asarray(floor_label(points[..., 0], points[..., 1]))[hit]
        walls = []
        if room_half_width_m is not None:
            w = room_half_width_m
            walls = [(w, w + 1, -w - 1, w + 1, -1, 50), (-w - 1, -w, -w - 1, w + 1, -1, 50),
                     (-w - 1, w + 1, w, w + 1, -1, 50), (-w - 1, w + 1, -w - 1, -w, -1, 50)]
        for number, box in enumerate((*boxes, *walls)):
            distance = _box_hits(origin, directions, box)
            closer = distance < depth
            depth[closer] = distance[closer]
            labels[closer] = 2 + number
        rgb = np.zeros((camera.height, camera.width, 3), dtype=np.uint8)
        for surface, colour in (palette or {}).items():
            rgb[labels == surface] = colour
        if label_out is not None:
            label_out[camera.camera_id] = labels
        pose = api.OdomPose(t=t, x=0.0, y=0.0, yaw=0.0)
        frames.append(api.Frame(camera.camera_id, t, bearing_of(camera), rgb,
                                depth.astype(np.float32), intr, extr, pose,
                                attitude_rp_deg=tuple(float(a) for a in attitude)))
    return frames


def small_config(**overrides):
    """A reduced-resolution copy of the native rig for fast logic tests."""
    from mapnav_eval.sim.params import CameraConfig
    return CameraConfig(**({"width": 320, "height": 180} | overrides))


def depth_frames(raw):
    from mapnav_toolkit.adapter import _calibration
    from mapnav_toolkit.perception import DepthFrame
    return tuple(DepthFrame.from_native(frame, _calibration(frame)) for frame in raw)
