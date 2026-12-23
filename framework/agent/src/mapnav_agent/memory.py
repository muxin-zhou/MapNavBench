"""What a harness keeps of the views it was shown: the stored views of a capture, view ids, the views' direction labels
(``direction_of``, one helper for every harness), the rig the words say (``rig_of``) and a role's choice of cameras
(``select_views``), and the records' JSON form.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from typing import Any, Iterable, Sequence

from mapnav_toolkit.records import atomic_bytes

# View id: camera id plus the camera bearing as whole degrees in [0, 360).
VIEW_BEARING_WRAP_DEG = 360

_BEARING_SUFFIX = re.compile(r"_b\d{3}$")


@dataclass(frozen=True)
class View:
    """One stored camera image of a stop."""
    view_id: str                 # e.g. "front_b000"
    bearing_deg: float           # camera axis, CW+ from the robot heading at the stop
    image_path: str              # PNG on disk (memory store); every view of a stop is kept
    calibration: dict            # shared CameraCalibration.to_dict()


def view_id_for(camera_id: str, bearing_deg: float) -> str:
    """e.g. ("front", 0.0) -> "front_b000"; ("left", -90) -> "left_b270".

    A camera id that already carries a bearing suffix (the native rig names its cameras ``front_bNNN``) is kept as is,
    so the id is never doubled (``front_b000_b000``).
    """
    if _BEARING_SUFFIX.search(camera_id):
        return camera_id
    return f"{camera_id}_b{round(bearing_deg) % VIEW_BEARING_WRAP_DEG:03d}"


# A view's direction for the models, by its bearing (CW+ from the robot heading): these four words at their exact
# bearings (the default rig's four cameras), "N° right/left of ahead" between them; a camera pitched down (or up) by a
# whole degree or more says so ("ahead, 60° down").
DIRECTION_OF_BEARING = {0: "ahead", 90: "right", 180: "behind", 270: "left"}
# The words ``direction_of`` says, as a pattern (a picture's mark holds one: ``pictures.check_mark``): a word of
# DIRECTION_OF_BEARING, or "N° right of ahead" / "N° left of ahead" (N from 1 to 179), then ", N° down" or ", N° up"
# (N from 1 to 90) for a pitched camera.
DIRECTION_RE = (rf"(?:{'|'.join(DIRECTION_OF_BEARING.values())}|(?:1[0-7][0-9]|[1-9][0-9]?)° (?:right|left) of ahead)"
                r"(?:, (?:90|[1-8][0-9]|[1-9])° (?:down|up))?")


def direction_of(bearing_deg: float, pitch_deg: float = 0.0) -> str:
    """The one direction label of a view (``DIRECTION_OF_BEARING``): "ahead" / "right" / "behind" / "left" at those
    bearings, "40° right of ahead" / "40° left of ahead" between them; ", N° down" / ", N° up" for a pitched camera."""
    whole = round(bearing_deg) % VIEW_BEARING_WRAP_DEG
    word = DIRECTION_OF_BEARING.get(whole)
    if word is None:
        signed = whole if whole <= 180 else whole - VIEW_BEARING_WRAP_DEG
        word = f"{abs(signed)}° {'right' if signed > 0 else 'left'} of ahead"
    tilt = round(pitch_deg)
    return word if not tilt else f"{word}, {abs(tilt)}° {'down' if tilt > 0 else 'up'}"


def nearest_direction(bearing_deg: float) -> str:
    """ahead / right / behind / left: the word whose bearing is nearest (a tie goes to the first of that order)."""
    whole = bearing_deg % VIEW_BEARING_WRAP_DEG
    return min(DIRECTION_OF_BEARING.items(),
               key=lambda item: abs((whole - item[0] + 180.0) % VIEW_BEARING_WRAP_DEG - 180.0))[1]


def view_direction(view: "View") -> str:
    """A stored view's label: its bearing, and its pitch from its calibration (``direction_of``)."""
    return direction_of(view.bearing_deg, float((view.calibration or {}).get("pitch_deg") or 0.0))


# The default rig's camera directions, in its order (bearings 0/90/180/270): what a static text says of the views when
# it is rendered without a capture (the goldens, the word-count tests); a trip renders it from its first capture.
DEFAULT_VIEW_DIRECTIONS = tuple(DIRECTION_OF_BEARING.values())


def frame_directions(observation: Any, cameras: Sequence[str] | None = None) -> tuple[str, ...]:
    """The direction labels (``direction_of``) of the views a role is shown of a capture (``cameras``: only those
    cameras', ``select_frames``), in the capture's order: the words a static text uses for the role's cameras."""
    return tuple(direction_of(float(frame.bearing_deg), float(getattr(frame.calibration, "pitch_deg", 0.0) or 0.0))
                 for frame in select_frames(observation.frames, cameras))


@dataclass(frozen=True)
class Rig:
    """What a harness's words say of the cameras, from a trip's first capture (rule 5.10): each view's direction label,
    their one width in whole degrees, the first view's camera height and its id (the channel ``camera_note:<id>``). Not
    the simulator's rig (``mapnav_eval.sim.rig``), which this side never imports."""
    labels: tuple[str, ...]
    width_deg: float
    height_m: float
    camera: str


def rig_of(observation: Any, cameras: Sequence[str] | None = None) -> Rig:
    """The rig as the trip's first capture shows it (``cameras``: the navigator's, None for all). ValueError for a
    capture with no view, or views of different widths (the words give one width)."""
    frames = select_frames(observation.frames, cameras)
    if not frames:
        raise ValueError("the capture holds no view for the navigator")
    widths = sorted({round(math.degrees(2 * math.atan(f.calibration.width / (2 * f.calibration.fx)))) for f in frames})
    if len(widths) != 1:
        raise ValueError(f"the words give one view width, and the navigator's views are {widths} degrees wide")
    first = frames[0]
    return Rig(labels=frame_directions(observation, cameras), width_deg=float(widths[0]),
               height_m=float(first.calibration.camera_height_m),
               camera=view_id_for(first.camera_id, float(first.bearing_deg)))


def camera_of_view(view_id: str, camera_ids: Iterable[str]) -> str | None:
    """The camera (of ``camera_ids``) a view id was stored from (``view_id_for``): the id itself, or the id plus its
    bearing suffix; None for none of them."""
    for camera_id in camera_ids:
        if view_id == camera_id or (view_id.startswith(camera_id + "_b")
                                    and _BEARING_SUFFIX.fullmatch(view_id[len(camera_id):])
                                    and not _BEARING_SUFFIX.search(camera_id)):
            return camera_id
    return None


def select_views(views: Sequence["View"], cameras: Sequence[str] | None) -> tuple["View", ...]:
    """The views a role uses (``mapnav_agent.config.camera_option``): every view for None ("all"), else the views of
    the named cameras in the capture's order; ValueError naming a camera the capture does not have."""
    if cameras is None:
        return tuple(views)
    by_camera = {}
    for view in views:
        camera = camera_of_view(view.view_id, cameras)
        if camera is not None:
            by_camera.setdefault(camera, view)
    missing = [c for c in cameras if c not in by_camera]
    if missing:
        raise ValueError(f"cameras {missing} are not in the capture (its views: {[v.view_id for v in views]})")
    chosen = {v.view_id for v in by_camera.values()}
    return tuple(v for v in views if v.view_id in chosen)


def select_frames(frames: Sequence[Any], cameras: Sequence[str] | None) -> tuple:
    """The frames of a capture a role uses: all for None ("all"), else the named cameras' in the capture's order;
    ValueError naming a camera the capture does not have."""
    frames = tuple(frames)
    if cameras is None:
        return frames
    have = [f.camera_id for f in frames]
    missing = [c for c in cameras if c not in have]
    if missing:
        raise ValueError(f"cameras {missing} are not in the capture (its cameras: {have})")
    return tuple(f for f in frames if f.camera_id in cameras)


def store_views(observation: Any, folder: Path, cameras: Sequence[str] | None = None) -> tuple[View, ...]:
    """Write a capture's frames (``cameras``: only those cameras', ``select_frames``) as PNGs into ``folder``
    (``<view_id>.png``) with their View list (``views.json``, so a stop can be reloaded); returns the Views."""
    folder.mkdir(parents=True, exist_ok=True)
    views = []
    for frame in select_frames(observation.frames, cameras):
        view_id = view_id_for(frame.camera_id, frame.bearing_deg)
        path = folder / f"{view_id}.png"
        atomic_bytes(path, frame.rgb_png)
        calibration = json.loads(record_json(frame.calibration.to_dict()))  # JSON form: loads back equal
        views.append(View(view_id, float(frame.bearing_deg), str(path), calibration))
    views = tuple(views)
    atomic_bytes(folder / "views.json", record_json([dataclasses.asdict(v) for v in views]).encode())
    return views


def record_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
