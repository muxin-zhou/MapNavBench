"""The map picture of a run told its start (setting K; a labelled oracle row whose channels hold ``start_pose``, mip_nav's
``oracle-start-route``, O105), made and checked before any run folder. EVALUATION SIDE: it reads the level's map and the
start pose the run is told, and the owner's pins.

- ``made``: the picture the run's harness sends by the framework's rule (``mapnav_agent.pictures.map_picture`` with the
  start pose: setting K's arrow), made in a folder of its own, and setting U's picture of the same map beside it (no
  arrow); its sha256 and the arrow check's counts near the start (``mapnav_agent.pictures.start_arrow_counts``).
- ``checked``: refused, a ``StartPictureError``, when the arrow check fails (START-ARROW-MISSING:
  ``mapnav_agent.pictures.start_arrow_problem``, at least ``ARROW_CHECK_MIN_PX`` pixels of the arrow's colour near the
  start and no more saturated red than U's picture), or when the picture is not the one the owner approved
  (``approved_problem``): a test-split episode's picture needs its pin in ``APPROVED``
  (``data/oracle_texts/start_pictures.json``, O27: the owner approves each picture a model reads), and any pinned
  picture must equal its pin.

The runner calls ``checked`` where a run is made ready (``episode.prepare``), before any folder: a full run is refused,
a dry run lists the reason among what a full run would need and records what it made (``start_picture``). The harness
checks the picture it actually wrote again before any model call (mip_nav's trip), and the pictures check after the run
recognises the map sent as this rule's picture (``picture_check``). Batch A's pack check (26 Nov 2026) found a pack
folder's JPEG kept from an earlier arrow beside a redrawn PNG; ``map_picture`` now writes every file of its picture
from what it drew."""
from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path
from typing import Dict, Mapping, Optional

from mapnav_agent.pictures import ARROW_RGB, map_picture, start_arrow_counts, start_arrow_problem

ARROW_MISSING = "START-ARROW-MISSING"
UNAPPROVED = "START-PICTURE-UNAPPROVED"
CHANGED = "START-PICTURE-CHANGED"


class StartPictureError(ValueError):
    """A run told its start would send a map picture without the start arrow, or one the owner did not approve."""


def _approved_path() -> Path:
    from .paths import REPO
    return REPO / "data" / "oracle_texts" / "start_pictures.json"


APPROVED = _approved_path()


def approved(path: Path = APPROVED) -> Dict[str, str]:
    """{episode id: the sha256 of the map picture the owner approved}, from ``path``'s ``pictures`` ({} without it)."""
    if not path.is_file():
        return {}
    doc = json.loads(path.read_text())
    return {str(k): str(v) for k, v in (doc.get("pictures") or {}).items()}


def made(map_path, start_pose: Mapping, blank: bool = False) -> dict:
    """The arrowed map picture a harness sends for ``start_pose`` (``map_picture``) and setting U's of the same map,
    made in a temporary folder: {"sha256", "size", "arrow_px", "red_px", "red_px_without_arrow", "arrow_problem"
    (``start_arrow_problem``, None when the arrow is there), "arrow_rgb"}."""
    pose = {key: float(start_pose[key]) for key in ("fx", "fy", "heading_map_deg")}
    with tempfile.TemporaryDirectory(prefix="mapnav_start_picture_") as tmp:
        sent = map_picture(map_path, pose, Path(tmp) / "start_arrow", blank=blank)["sent"]
        plain = map_picture(map_path, None, Path(tmp) / "as_sent", blank=blank)["sent"]
        got, base = start_arrow_counts(sent, pose["fx"], pose["fy"]), start_arrow_counts(plain, pose["fx"], pose["fy"])
        return {"sha256": hashlib.sha256(Path(sent).read_bytes()).hexdigest(), "size": got["size"],
                "arrow_px": got["arrow"], "red_px": got["red"], "red_px_without_arrow": base["red"],
                "arrow_problem": start_arrow_problem(sent, plain, pose), "arrow_rgb": list(ARROW_RGB)}


def approved_problem(episode_id: str, split: str, sha256: str, path: Path = APPROVED) -> Optional[str]:
    """Why this picture cannot be sent (None: it is the one the owner approved, or a dev-split episode's picture that
    no pin names)."""
    pins = approved(path)
    if episode_id not in pins:
        if split != "test":
            return None
        return (f"{UNAPPROVED}: {episode_id}'s map picture with its start arrow has no approved sha256 in {path.name} "
                f"(O27: the owner approves each picture a model reads)")
    if pins[episode_id] != sha256:
        return (f"{CHANGED}: {episode_id}'s map picture with its start arrow is {sha256[:12]}, the approved picture is "
                f"{pins[episode_id][:12]}: its map, its start pose or the arrow's rule changed since the owner's yes")
    return None


def checked(episode_id: str, split: str, map_path, start_pose: Mapping, blank: bool = False,
            path: Path = APPROVED) -> dict:
    """``made``, refused (``StartPictureError``) unless the arrow is there and the picture is the approved one; the
    record carries the pin it matched (``pin``, None for an unpinned dev-split picture)."""
    record = made(map_path, start_pose, blank=blank)
    if record["arrow_problem"]:
        raise StartPictureError(f"{ARROW_MISSING}: {episode_id}'s map picture: {record['arrow_problem']}")
    problem = approved_problem(episode_id, split, record["sha256"], path)
    if problem:
        raise StartPictureError(problem)
    record["pin"] = approved(path).get(episode_id)
    return record
