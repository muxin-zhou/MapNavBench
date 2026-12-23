"""What a run's ``tool_input`` (``config.tool_input_option``: the rig's data types its tools read, fw-16) hands a method's tools of a
look: one producer a data kind (``KINDS``), so that every harness hands its tools the same data, and a new data type a tool reads is one
producer here (O83).

``look_rows`` gives one row a view of a look, in the look's order (the views as ``ActionTools.look`` answers them, its value's
``views``): its ``view_id``, ``bearing_deg`` (the camera's axis, clockwise from the robot's heading) and ``calibration`` (the
camera's intrinsics and mount as the look stored them, ``CameraCalibration.to_dict``: ``width``, ``height``, ``fx``, ``fy``,
``cx``, ``cy``, ``T_base_cam``, ...), and what each kind asked adds:

- ``rgb``: ``rgb_path``, the view's picture as the look stored it (a PNG of the camera's own size, ``memory.store_views``);
- ``depth``: ``depth_path``, the camera's optical-z depth of that capture (raw little-endian float32 metres, row-major, the
  calibration's ``height`` rows of ``width``; a nonfinite sample is no return), and ``depth_sha256``. Its content is the reading
  the run recorded before anything read it (``perception.DepthHarnessAdapter``: ``sensors/<sha256>.depth.npz`` in the ledger's
  folder, compressed, ``mapnav_toolkit.depth_record``; an old run's raw ``sensors/<sha256>.depth.f32``, which is linked), written
  raw into the harness's folder; both are None when no depth was kept of that camera.

A harness makes the rows when the look is taken, since the executor keeps depth only of the capture the robot stands at, and only of
the kinds its run's type holds, so its tools can read nothing else. The rows are for its tools: what a model sees is its role's
channels (rule 5.16).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from mapnav_toolkit import depth_record
from mapnav_toolkit.perception import DEPTH_SUFFIX, SENSORS_DIR  # noqa: F401  (a recorded depth frame's name: its one home)
from mapnav_toolkit.records import atomic_bytes


def _rgb(view: Mapping[str, Any], **_: Any) -> dict:
    return {"rgb_path": str(view["image_path"])}


def _depth(view: Mapping[str, Any], *, depth_of: Callable[[str], Any], folder: str | Path | None,
           recorded: str | Path | None, **_: Any) -> dict:
    frame = depth_of(view["view_id"])
    if frame is None:
        return {"depth_path": None, "depth_sha256": None}
    calibration = view["calibration"]
    if (frame.calibration.width, frame.calibration.height) != (calibration["width"], calibration["height"]):
        raise ValueError(f"the depth of {view['view_id']} is {frame.calibration.width} x {frame.calibration.height}, its "
                         f"picture {calibration['width']} x {calibration['height']}")
    if folder is None:
        raise ValueError("depth needs a folder for its files")
    sha = frame.sha256
    path = Path(folder) / f"{sha}{DEPTH_SUFFIX}"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        if recorded is None:                      # a run that records no frames: the bytes themselves
            atomic_bytes(path, frame.depth_f32)
        else:
            source = depth_record.recorded(recorded, sha)
            if source is None:                    # perception records each frame before anything reads it: never made up here
                raise ValueError(f"the depth of {view['view_id']} was not recorded: {Path(recorded) / path.name} is not "
                                 f"there, nor its {depth_record.SUFFIX}")
            if not source.name.endswith(DEPTH_SUFFIX):    # the compressed record: its raw bytes, checked against its key
                atomic_bytes(path, depth_record.read(source, sha))
            else:
                try:                              # an old run's raw record itself: no second copy of the same bytes
                    os.link(source, path)
                except OSError:                   # another file system: the bytes themselves
                    atomic_bytes(path, frame.depth_f32)
    return {"depth_path": str(path), "depth_sha256": sha}


# One producer a data kind: (a look's view, depth_of, folder, recorded) -> the fields it adds to the view's row.
KINDS: dict[str, Callable[..., dict]] = {"rgb": _rgb, "depth": _depth}


def look_rows(views: Sequence[Mapping[str, Any]], kinds: Sequence[str], *,
              depth_of: Callable[[str], Any] = lambda view_id: None, folder: str | Path | None = None,
              recorded: str | Path | None = None) -> list:
    """The rows of a look's ``views`` with the data ``kinds`` (see the module text). ``depth_of(view_id)``: the view's
    ``DepthFrame`` of that capture, or None; ``folder``: where a kind's files go; ``recorded``: the run's folder of
    recorded sensor files, linked from rather than written again."""
    unknown = [kind for kind in kinds if kind not in KINDS]
    if unknown:
        raise ValueError(f"no producer of {unknown} (mapnav_agent.tool_inputs.KINDS: {sorted(KINDS)})")
    rows = []
    for view in views:
        row = {"view_id": view["view_id"], "bearing_deg": float(view["bearing_deg"]),
               "calibration": dict(view["calibration"])}
        for kind in kinds:
            row.update(KINDS[kind](view, depth_of=depth_of, folder=folder, recorded=recorded))
        rows.append(row)
    return rows
