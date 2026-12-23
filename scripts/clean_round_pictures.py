"""The clean round's look check (decision fw-68): every run's first look is compared, by numbers, with a reference look
of the same trip, world and start, so that a run whose camera drew another scene never counts (fw-67: a renderer that
attached late drew the building's floor under the sky, and the run passed every other check).

    .venv/bin/python -I -B scripts/clean_round_pictures.py compare RUN_OR_FOLDER... [--plan PLAN] [--leave-out TEXT]
    .venv/bin/python -I -B scripts/clean_round_pictures.py check RUN --plan PLAN
    .venv/bin/python -I -B scripts/clean_round_pictures.py pin RUN... --plan PLAN
    .venv/bin/python -I -B scripts/clean_round_pictures.py pin RUN... --folder FOLDER [--out FILE]

``compare`` measures the noise the limits are set from: it reads run folders (a run, or a folder of runs, e.g. the
free stand-ins of several sites), groups them by trip and world, and prints for every pair of runs of a trip the
numbers of their first looks, then the largest per trip and world and per area (with ``--plan``, each pair's verdict
under the plan's limits too). ``check`` prints what the watcher records for one run under a plan's ``watch.looks``.
``pin`` copies the first look of one reference run per trip and world (the free stand-in on the pinned commit) into
the folder of ``watch.looks`` and adds its entry to the plan's block (``--plan``; the plan file is written again), or
makes a new block with no limits (``--folder``); it refuses a reference that is itself odd. Nothing here shows a
picture: it prints numbers, ids and file names only, so it may be used on the sealed areas' runs, whose pictures nobody
opens.

What a run's first look is. mip_nav's trip captures every camera of the rig once at its stop 0, before MIP's runner
starts and so before the model's first call (harnesses/ours/mip_nav/src/mip_nav/trip.py, ``first =
execute(self.executor.capture, ...)``), whatever the model does then. The run ledger keeps the pictures of every capture
(``method/ledger/images/<sha256 of the PNG>.png``) and lists them in its ``capture_completed`` events
(``method/ledger/events``, mapnav_toolkit.runtime): the first such event is the first look. The model's own first look
(``method/looks/L1``) comes later, where the model asks for it, after it moved if it moved first. Where a picture was
taken is the evaluation side's word, not the method's: the truth dump (``evaluation/trace/episode_truth.json``)
records every frame the simulator rendered with the sha256 of its pixels (``mapnav_eval.hashing.pixels_sha256``) and
the robot's true pose (``frames[*]``), and the run's ``start_pose``. A look is comparable when each of its pictures is a
frame the simulator rendered for this run of that camera at the start (within ``AT_START_M`` and ``AT_START_DEG``). The
evaluation side keeps no picture of its own: the runner starts every simulator server with ``--no-save-frames``.

A run's key is what its own records name (``run_key``): its trip (the area and slot of its episode, the same start at
every map level), its world (``W0``, or the world rung's sha256 that the scoring meta names, ``params.scene``) and,
beside the key, its loaded scene (``stage_sha256``) and its start (the start's hash its episode row carries), which
must be the reference's. The numbers of two looks, per camera: the mean absolute difference of the 8-bit RGB values
(of 255) and the share of pixels whose largest channel difference is above 24 (``PIXEL_OFF_BY``, the measure's
definition). The look is judged by three of them, each with its limit in the plan (``LIMIT_KEYS``): (a)
``mean_abs_diff``, the mean over the look's pictures of their mean absolute difference; (b) ``largest_abs_diff``, the
largest single picture's; (c) ``largest_share_off``, the largest single picture's share of pixels off. The limits are
the plan's data, per area or per trip (``watch.looks.limits``: {area or AREA-SLOT: {the three}}, a trip's own before
its area's), set from measured noise: no limit has a default here.

numpy and Pillow are imported only where pictures are read: the driver (standard library only) loads this file for
the plan check (``block_problems``, ``cell_key``); the watcher's helper (scripts/clean_round_check.py) runs the look
check in the checkout's interpreter, which holds both (uv.lock: numpy 2.5.4, pillow 12.3.0, dependencies of the
framework's packages).
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys

REPO = Path(__file__).resolve().parents[1]
LEDGER_EVENTS = Path("method") / "ledger" / "events"
LEDGER_IMAGES = Path("method") / "ledger" / "images"
TRUTH = Path("evaluation") / "trace" / "episode_truth.json"
SCORING = Path("evaluation") / "episode_scoring.json"
EPISODE = re.compile(r"^area_ml([A-Za-z0-9]+)-.+-(\d{4})$")    # area_ml<AREA>-<level>-<split>-<SLOT>
KEY = re.compile(r"^([A-Za-z0-9]+)-(\d{4})\|(W0|[0-9a-f]{64})$")   # a reference look's key: AREA-SLOT|world
SHA256 = re.compile(r"^[0-9a-f]{64}$")
CAMERA = re.compile(r"^[A-Za-z0-9_]+$")
AT_START_M, AT_START_DEG = 0.05, 1.0                        # a picture taken at the start: within these of start_pose
DARK_MEAN, DARK_STD = 8.0, 3.0                              # a black picture (the plan's watch.dark_mean, dark_std)
PIXEL_OFF_BY = 24                                           # a pixel is off when a channel differs by more
LIMIT_KEYS = ("mean_abs_diff", "largest_abs_diff", "largest_share_off")    # (a), (b), (c): each its limit in the plan
LIMITS_OF = re.compile(r"^[A-Za-z0-9]+(-\d{4})?$")             # limits are an area's (AREA) or a trip's (AREA-SLOT)
BLOCK_KEYS = ("folder", "limits", "refs")
REF_KEYS = ("run", "commit", "site", "scene", "start", "pictures")


class NotComparable(Exception):
    """The run's records do not let its first look be compared with a reference: a note, never a void."""


class Refused(Exception):
    """A reference or a block that cannot be used: the pin refuses it, the plan check names it, the watcher's check
    says ``error`` (a void that stops the lane)."""


# ----- what the driver reads (standard library only) -----------------------------------------------------------------
def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def entry_name(key: str) -> str:
    """The folder of a reference look under the block's folder: its key with ``|`` written ``__``."""
    return key.replace("|", "__")


def cell_key(cell: dict) -> str:
    """The key of a planned cell (scripts/clean_round.py's schedule): its trip, read from its episode as ``run_key``
    reads a run's, and its world (W0 but in a closure arm of the world ``closure``, whose world rung the closure record
    names). Every map level and setting of a trip reads the same start (its slot's row), so one reference serves them
    all."""
    m = EPISODE.match(str(cell.get("episode") or ""))
    area, slot = (m.group(1), m.group(2)) if m else (cell["area"], cell["slot"])
    world = cell["world_sha256"] if cell.get("world") == "closure" else "W0"
    return f"{area}-{slot}|{world}"


def png_size(path) -> tuple | None:
    """(width, height) from a PNG file's header, or None when it is no PNG."""
    try:
        with open(path, "rb") as fh:
            head = fh.read(24)
    except OSError:
        return None
    if len(head) < 24 or head[:8] != b"\x89PNG\r\n\x1a\n" or head[12:16] != b"IHDR":
        return None
    return int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big")


def _inside(path, folder) -> bool:
    p, f = os.path.realpath(path), os.path.realpath(folder)
    return p == f or p.startswith(f.rstrip(os.sep) + os.sep)


def limits_problems(limits) -> list:
    """Why ``watch.looks.limits`` is not {area or trip: {mean_abs_diff, largest_abs_diff, largest_share_off}}, each a
    finite positive number, the share at most 1, a single picture's difference at least the look's mean."""
    if not isinstance(limits, dict):
        return ["watch.looks.limits must be {area or AREA-SLOT: limits}"]
    out = []
    for of, lim in sorted(limits.items()):
        where = f"watch.looks.limits {of}"
        if not LIMITS_OF.match(str(of)):
            out.append(f"{where}: limits are an area's (AREA) or a trip's (AREA-SLOT)")
            continue
        if not isinstance(lim, dict) or set(lim) != set(LIMIT_KEYS):
            out.append(f"{where}: must hold exactly {list(LIMIT_KEYS)}")
            continue
        bad = [k for k in LIMIT_KEYS if isinstance(lim[k], bool) or not isinstance(lim[k], (int, float))
               or not math.isfinite(lim[k]) or lim[k] <= 0]
        if bad:
            out.append(f"{where}: {', '.join(bad)} not a positive number")
        elif lim["largest_share_off"] > 1 or lim["largest_abs_diff"] < lim["mean_abs_diff"]:
            out.append(f"{where}: a share is at most 1, and one picture's difference is at least the look's mean")
    return out


def limits_for(limits, key: str):
    """(whose, limits) that judge a key AREA-SLOT|world: its trip's own, else its area's; None when the plan sets
    neither (never a default)."""
    trip = str(key).split("|", 1)[0]
    for of in (trip, trip.rsplit("-", 1)[0]):
        if isinstance(limits, dict) and isinstance(limits.get(of), dict):
            return of, limits[of]
    return None


def block_problems(block, keys, checkouts=(), scene_pins=None) -> list:
    """The plan check of ``watch.looks`` (its folder already a path of this machine): the folder is outside every
    checkout named (the sealed areas' pictures are private: they never go into a repository or a package); the limits
    are an area's or a trip's three numbers (``limits_problems``); every reference is keyed AREA-SLOT|world, names its
    run, scene and start, and pins each picture by sha256, its file there with those bytes; every reference has the
    same cameras and every picture the same size; a reference's scene is the plan's pin for its area (``scene_pins``);
    and every key in ``keys`` (one per planned cell) has its reference and its limits (its trip's or its area's)."""
    if not isinstance(block, dict) or set(block) - set(BLOCK_KEYS) or not all(k in block for k in BLOCK_KEYS):
        return [f"watch.looks must be {{{', '.join(BLOCK_KEYS)}}}"]
    out = limits_problems(block["limits"])
    folder = Path(str(block["folder"]))
    if not folder.is_absolute() or not folder.is_dir():
        out.append(f"watch.looks.folder {folder} is not a folder of this machine")
    for co in checkouts:
        if co and _inside(folder, co):
            out.append(f"watch.looks.folder {folder} is inside {co}: reference pictures are private (the sealed areas') "
                       "and stay outside every checkout")
    refs = block["refs"]
    if not isinstance(refs, dict):
        return out + ["watch.looks.refs must be {key: reference}"]
    cameras, sizes = {}, {}
    for key in sorted(refs):
        ref = refs[key]
        where = f"watch.looks.refs {key}"
        m = KEY.match(str(key))
        if not m:
            out.append(f"{where}: a key is AREA-SLOT|W0 or AREA-SLOT|<the world's sha256>")
            continue
        if not isinstance(ref, dict) or set(ref) != set(REF_KEYS):
            out.append(f"{where}: a reference holds exactly {sorted(REF_KEYS)}")
            continue
        if not (isinstance(ref["scene"], str) and SHA256.match(ref["scene"])
                and isinstance(ref["start"], str) and SHA256.match(ref["start"])):
            out.append(f"{where}: its scene and its start are sha256 values")
        pin = ((scene_pins or {}).get(m.group(1)) or {}).get("stage_sha256")
        if pin and ref["scene"] != pin:
            out.append(f"{where}: made on scene {str(ref['scene'])[:12]}, the plan pins {pin[:12]} for {m.group(1)}")
        pics = ref["pictures"]
        if not isinstance(pics, dict) or not pics or not all(
                isinstance(c, str) and CAMERA.match(c) and isinstance(s, str) and SHA256.match(s) for c, s in pics.items()):
            out.append(f"{where}: pictures are {{camera: sha256}}, at least one")
            continue
        cameras.setdefault(tuple(sorted(pics)), []).append(key)
        for cam, want in sorted(pics.items()):
            path = folder / entry_name(key) / f"{cam}.png"
            if not path.is_file():
                out.append(f"{where}: {path} is missing")
            elif sha256_file(path) != want:
                out.append(f"{where}: {path} is not the pinned picture (sha256)")
            elif png_size(path) is None:
                out.append(f"{where}: {path} is no PNG picture")
            else:
                sizes.setdefault(png_size(path), []).append(f"{key} {cam}")
    if len(cameras) > 1:
        out.append(f"watch.looks.refs: the references do not hold the same cameras ({sorted(cameras)})")
    if len(sizes) > 1:
        out.append(f"watch.looks.refs: the reference pictures differ in size ({sorted(map(str, sizes))})")
    missing = sorted(set(keys) - set(refs))
    if missing:
        out.append(f"watch.looks: no reference look for {len(missing)} of the plan's trips and worlds, e.g. "
                   f"{', '.join(missing[:3])}")
    unjudged = sorted({k.split("|", 1)[0] for k in keys if limits_for(block["limits"], k) is None})
    if unjudged:
        out.append(f"watch.looks.limits: no limits for {len(unjudged)} of the plan's trips (their area's or their "
                   f"own), e.g. {', '.join(unjudged[:3])}")
    return out


# ----- a run's key and first look (the evaluation side's records) ----------------------------------------------------
def _json(path, what):
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise NotComparable(f"{what} ({Path(path).name}) cannot be read: {type(e).__name__}")
    if not isinstance(doc, dict):
        raise NotComparable(f"{what} ({Path(path).name}) is not a record")
    return doc


def run_key(folder) -> dict:
    """{key, scene, start} of a run from the evaluation side's records: the trip from its truth dump's episode id, the
    world from its scoring meta (``params.scene.world_sha256``: ``mapnav_eval.score.episode.scene_of`` names a world rung
    above W0 only), the loaded scene from the same, the start's hash from its episode row. NotComparable when they are
    missing."""
    folder = Path(folder)
    truth = _json(folder / TRUTH, "the truth dump")
    episode = truth.get("episode") if isinstance(truth.get("episode"), dict) else {}
    m = EPISODE.match(str(episode.get("episode_id") or ""))
    if not m:
        raise NotComparable("the truth dump names no episode of the form area_ml<AREA>-...-<SLOT>")
    start = (episode.get("start") or {}).get("hash") if isinstance(episode.get("start"), dict) else None
    if not (isinstance(start, str) and SHA256.match(start)):
        raise NotComparable("the truth dump's episode names no start hash")
    scene = ((_json(folder / SCORING, "the scoring meta").get("params") or {}).get("scene") or {})
    stage, world = scene.get("stage_sha256"), scene.get("world_sha256") or "W0"
    if not (isinstance(stage, str) and SHA256.match(stage)) or not (world == "W0" or SHA256.match(str(world))):
        raise NotComparable("the scoring meta names no loaded scene (params.scene)")
    return {"key": f"{m.group(1)}-{m.group(2)}|{world}", "scene": stage, "start": start}


def rgb(path):
    """A picture's 8-bit RGB values (H x W x 3)."""
    import numpy as np
    from PIL import Image
    with Image.open(path) as im:
        return np.ascontiguousarray(np.asarray(im.convert("RGB"), dtype=np.uint8))


def black(path) -> bool:
    """A black picture by the watcher's rule (scripts/clean_round_check.py): mean grey level below DARK_MEAN or its
    spread below DARK_STD, on 0-255."""
    from PIL import Image, ImageStat
    with Image.open(path) as im:
        st = ImageStat.Stat(im.convert("L"))
    return st.mean[0] < DARK_MEAN or st.stddev[0] < DARK_STD


def pixel_hash(px) -> str:
    """The simulator's hash of a frame's pixels (the truth dump's ``frames[*].rgb_sha256``)."""
    from mapnav_eval.hashing import pixels_sha256
    return pixels_sha256(px.shape[0], px.shape[1], px.tobytes())


def _away(pose, start: dict):
    """(metres, degrees) between a true pose and the start, or None when the pose is not told."""
    try:
        d_m = math.hypot(float(pose["x"]) - float(start["x"]), float(pose["y"]) - float(start["y"]))
        d_deg = abs((float(pose["yaw_deg"]) - float(start["yaw_deg"]) + 180.0) % 360.0 - 180.0)
    except (KeyError, TypeError, ValueError):
        return None
    return (d_m, d_deg) if math.isfinite(d_m) and math.isfinite(d_deg) else None


def first_look(folder) -> dict:
    """The run's first look: {"views": {camera: picture file}, "pixels": {camera: H x W x 3}, "frames": [the truth's
    frame index of each]}, the first capture the run ledger lists, each picture the bytes the ledger recorded and a frame
    the simulator rendered for this run of that camera at the start (a picture that equals frames at several poses, a
    black one, needs one of them at the start). NotComparable otherwise: no capture, a picture missing, the pose not
    told, or taken away from the start."""
    folder = Path(folder)
    found = None
    names = [p for p in (folder / LEDGER_EVENTS).glob("*.json") if p.stem.isdigit()]
    for path in sorted(names, key=lambda p: int(p.stem)):
        try:
            event = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise NotComparable(f"the run ledger's event {path.name} cannot be read")
        if isinstance(event, dict) and event.get("kind") == "capture_completed":
            found = event
            break
    if found is None:
        raise NotComparable("no look: the run ledger lists no capture (method/ledger/events)")
    frames = (((found.get("data") or {}).get("observation") or {}).get("frames")) or []
    views = {}
    for f in frames if isinstance(frames, list) else []:
        cam, sha = (f or {}).get("camera_id"), (f or {}).get("image_sha256")
        if not (isinstance(cam, str) and CAMERA.match(cam) and isinstance(sha, str) and SHA256.match(sha)) or cam in views:
            raise NotComparable("the first capture's event does not name one picture per camera")
        path = folder / LEDGER_IMAGES / f"{sha}.png"
        if not path.is_file():
            raise NotComparable(f"a picture of the first look is missing ({cam})")
        if sha256_file(path) != sha:
            raise NotComparable(f"a picture of the first look is not the one the ledger recorded ({cam})")
        views[cam] = path
    if not views:
        raise NotComparable("the first capture holds no picture")
    truth = _json(folder / TRUTH, "the truth dump")
    start = truth.get("start_pose")
    rendered = [f for f in truth.get("frames") or [] if isinstance(f, dict) and f.get("rgb_sha256")]
    if not isinstance(start, dict) or not all(isinstance(start.get(k), (int, float)) for k in ("x", "y", "yaw_deg")):
        raise NotComparable("the truth dump names no start pose")
    if not rendered:
        raise NotComparable("the truth dump holds no frame hashes: where the look was taken cannot be told")
    pixels, index = {}, []
    for cam, path in sorted(views.items()):
        px = rgb(path)
        h = pixel_hash(px)
        hits = [f for f in rendered if f.get("camera_id") == cam and f["rgb_sha256"] == h]
        if not hits:
            raise NotComparable(f"{cam}: the picture is no frame the simulator rendered for this run")
        away = [(a, f) for f in hits for a in [_away(f.get("true"), start)] if a is not None]
        at = [f for a, f in away if a[0] <= AT_START_M and a[1] <= AT_START_DEG]
        if not at:
            if not away:
                raise NotComparable(f"{cam}: the truth dump does not say where its frame was taken")
            d_m, d_deg = min(a for a, _ in away)
            raise NotComparable(f"{cam}: taken {d_m:.2f} m and {d_deg:.1f} degrees from the start, not at it")
        pixels[cam] = px
        index.append(min((f["index"] for f in at if isinstance(f.get("index"), int)), default=-1))
    return {"views": views, "pixels": pixels, "frames": sorted(index)}


# ----- the numbers -----------------------------------------------------------------------------------------------------
def numbers(ref: dict, run: dict, limits=None) -> dict:
    """The numbers of a look against its reference ({camera: H x W x 3}): per camera the mean absolute difference of
    the 8-bit values and the share of pixels whose largest channel difference is above PIXEL_OFF_BY (``per_view``); (a)
    their mean, (b) the largest difference and (c) the largest share (and the mean share, for the record); with
    ``limits``, the verdict: ``differs`` when one of the three is above its limit (``over``), or when the cameras or
    the sizes are not the reference's."""
    import numpy as np
    if set(ref) != set(run):
        return {"verdict": "differs", "why": f"its cameras {sorted(run)} are not the reference's {sorted(ref)}",
                "pictures": 0}
    sizes = {v: (ref[v].shape, run[v].shape) for v in ref if ref[v].shape != run[v].shape}
    if sizes:
        v = sorted(sizes)[0]
        return {"verdict": "differs", "pictures": 0, "why": f"sizes differ: {v} is {sizes[v][1][1]} x "
                                                            f"{sizes[v][1][0]}, the reference's {sizes[v][0][1]} x {sizes[v][0][0]}"}
    per = {}
    for v in sorted(ref):
        d = np.abs(ref[v].astype(np.int16) - run[v].astype(np.int16))
        per[v] = (float(d.mean()), float((d.max(axis=2) > PIXEL_OFF_BY).mean()))
    mads, shares = [m for m, _ in per.values()], [s for _, s in per.values()]
    got = {"pictures": len(per), "mean_abs_diff": round(sum(mads) / len(mads), 3), "largest_abs_diff": round(max(mads), 3),
           "largest_share_off": round(max(shares), 4), "mean_share_off": round(sum(shares) / len(shares), 4),
           "per_view": {v: [round(m, 3), round(s, 4)] for v, (m, s) in per.items()}}
    if limits is None:
        return got
    over = [k for k in LIMIT_KEYS if got[k] > float(limits[k])]
    return {**got, "over": over, "verdict": "differs" if over else "same"}


def reference_pixels(folder, key: str, ref: dict) -> dict:
    """{camera: H x W x 3} of a pinned reference look, each picture held to its sha256. Refused when one is missing or
    changed."""
    d = Path(folder) / entry_name(key)
    out = {}
    for cam, want in sorted((ref.get("pictures") or {}).items()):
        path = d / f"{cam}.png"
        if not path.is_file():
            raise Refused(f"the reference picture {path} is missing")
        if sha256_file(path) != want:
            raise Refused(f"the reference picture {path} is not the pinned one (sha256)")
        out[cam] = rgb(path)
    if not out:
        raise Refused(f"the reference of {key} pins no picture")
    return out


def look_check(folder, block: dict) -> dict:
    """What the watcher records of a run under ``watch.looks`` (its folder a path of this machine): {"state": compared
    (with the numbers and the verdict), not_comparable (the run's records do not let its first look be compared: a note)
    or error (no usable reference for its key, or the check failed: a void that stops the lane), "key", "why"}. Never
    raises."""
    key = None
    try:
        who = run_key(folder)
        key = who["key"]
        ref = (block.get("refs") or {}).get(key)
        if not isinstance(ref, dict):
            return {"state": "error", "key": key, "why": f"the plan pins no reference look for {key}"}
        if ref.get("scene") != who["scene"]:
            return {"state": "error", "key": key, "why": f"its scene {who['scene'][:12]} is not its reference's "
                                                         f"{str(ref.get('scene'))[:12]}"}
        if ref.get("start") != who["start"]:
            return {"state": "error", "key": key, "why": f"its start {who['start'][:12]} is not its reference's "
                                                         f"{str(ref.get('start'))[:12]}"}
        judged = limits_for(block.get("limits"), key)
        if judged is None:
            return {"state": "error", "key": key, "why": f"the plan sets no look limits for {key.split('|')[0]} or its "
                                                         "area"}
        whose, lim = judged
        problems = limits_problems({whose: lim})
        if problems:
            return {"state": "error", "key": key, "why": "; ".join(problems)}
        look = first_look(folder)
        got = numbers(reference_pixels(block["folder"], key, ref), look["pixels"], lim)
        return {"state": "compared", "key": key, "frames": look["frames"], **got,
                "limits": {"of": whose, **{k: lim[k] for k in LIMIT_KEYS}}}
    except NotComparable as e:
        return {"state": "not_comparable", "key": key, "why": str(e)}
    except Refused as e:
        return {"state": "error", "key": key, "why": str(e)}
    except Exception as e:                       # a fault of the check itself: the lane stops, a person looks
        return {"state": "error", "key": key, "why": f"the look check failed: {type(e).__name__}: {str(e)[:200]}"}


# ----- the pin --------------------------------------------------------------------------------------------------------
def folder_of(text: str, base=None) -> Path:
    """A folder the plan names, read as the driver reads a plan's path (``~`` and ``${VAR}`` expanded, then taken
    relative to ``base``, the plan's own folder). Refused when it names a variable that is not set."""
    expanded = os.path.expanduser(os.path.expandvars(str(text)))
    if "$" in expanded:
        raise Refused(f"the folder {text!r} names a variable that is not set on this machine")
    path = Path(expanded)
    if not path.is_absolute():
        if base is None:
            raise Refused(f"the folder {text!r} is not absolute")
        path = Path(base) / path
    return path.resolve()


def pin(runs, folder, have=None, repo=REPO) -> dict:
    """The references of ``watch.looks`` ({key: reference}) from one reference run per key, their pictures copied into
    ``folder``: each a completed run whose first look is comparable (at the start, every picture there and rendered for
    it), no picture black, its pictures of one size, and the same cameras and size as the other references', one run
    per key. ``have``: the plan's references already pinned, kept; a key among them may be pinned again only with the
    same reference. The folder is never inside ``repo`` (the sealed areas' pictures are private), and a picture already
    there is never overwritten by another. Refused before anything is written."""
    folder = Path(folder)
    if repo and _inside(folder, repo):
        raise Refused(f"{folder} is inside the repository {repo}: reference pictures are private (the sealed areas') "
                      "and stay outside every checkout")
    have = dict(have or {})
    entries, copies, shape, cams = {}, [], None, None
    if have:                                    # the references already pinned set the cameras and the size
        cams = set(next(iter(have.values())).get("pictures") or {})
        sizes = {png_size(folder / entry_name(k) / f"{c}.png") for k, r in have.items() for c in r.get("pictures") or {}}
        if len(sizes) == 1 and None not in sizes:
            shape = (next(iter(sizes))[1], next(iter(sizes))[0], 3)
    for run in map(Path, runs):
        try:
            rep = json.loads((run / "report.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise Refused(f"{run.name}: no report.json")
        if rep.get("status") != "COMPLETED":
            raise Refused(f"{run.name}: a reference is a completed run, this one is {rep.get('status')}")
        try:
            who, look = run_key(run), first_look(run)
        except NotComparable as e:
            raise Refused(f"{run.name}: {e}")
        key = who["key"]
        if key in entries:
            raise Refused(f"two reference runs of {key}: {entries[key]['run']} and {run.name}")
        shapes = {cam: px.shape for cam, px in look["pixels"].items()}
        one = next(iter(shapes.values()))
        if len(set(shapes.values())) != 1:
            raise Refused(f"{run.name}: the sizes of its pictures differ "
                          f"({', '.join(f'{c} {s[1]} x {s[0]}' for c, s in sorted(shapes.items()))})")
        if cams is not None and set(shapes) != cams:
            raise Refused(f"{run.name}: its cameras {sorted(shapes)} are not the other references' {sorted(cams)}")
        if shape is not None and one != shape:
            raise Refused(f"{run.name}: its pictures are {one[1]} x {one[0]}, the other references' {shape[1]} x {shape[0]}")
        shape, cams = one, set(shapes)
        for cam, path in sorted(look["views"].items()):
            if black(path):
                raise Refused(f"{run.name}: its picture {cam} is black")
        site = (rep.get("sim") or {}).get("site")
        entries[key] = {"run": run.name, "commit": (rep.get("method_source") or {}).get("commit"),
                        "site": (site.get("name") if isinstance(site, dict) else site) or None,
                        "scene": who["scene"], "start": who["start"],
                        "pictures": {cam: sha256_file(p) for cam, p in sorted(look["views"].items())}}
        if key in have and have[key] != entries[key]:
            raise Refused(f"{key} is pinned already, by {have[key].get('run')}: a pinned reference is never replaced "
                          "(to pin another, take its entry out of the plan and its pictures out of the folder by hand)")
        copies += [(folder / entry_name(key) / f"{cam}.png", src) for cam, src in look["views"].items()]
    for dst, src in copies:
        if dst.exists() and sha256_file(dst) != sha256_file(src):
            raise Refused(f"{dst} holds another picture: a pinned reference is never overwritten")
    for dst, src in copies:
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
    return dict(sorted({**have, **entries}.items()))


# ----- the command line ----------------------------------------------------------------------------------------------
def _pct(x: float) -> str:
    return f"{100 * x:.1f} %"


def _nums(got: dict) -> str:
    """(a), (b) and (c) of two looks, in words."""
    if not got.get("pictures"):
        return f"not compared: {got.get('why')}"
    return (f"(a) {got['mean_abs_diff']:.2f}, (b) {got['largest_abs_diff']:.2f} of 255, (c) "
            f"{_pct(got['largest_share_off'])}; {got['pictures']} pictures")


def run_folders(paths) -> tuple:
    """(the finished runs named, the folders left out): each path a run (it holds report.json) or a folder of runs; a
    folder without report.json is no finished run."""
    runs, left = [], []
    for p in map(Path, paths):
        for q in [p] if (p / "report.json").is_file() or not p.is_dir() or (p / "manifest.json").exists() else sorted(
                x for x in p.iterdir() if x.is_dir()):
            (runs if (q / "report.json").is_file() else left).append(q)
    return runs, left


def site_of(run) -> str:
    """The site whose simulator ran the run, as its report names it (``local``: this machine's own)."""
    try:
        site = (json.loads((Path(run) / "report.json").read_text(encoding="utf-8")).get("sim") or {}).get("site")
    except (OSError, ValueError):
        return "?"
    return str((site.get("name") if isinstance(site, dict) else site) or "local")


def compare_runs(paths, limits=None, leave_out=(), each=False, out=print) -> int:
    """``compare``: for every trip and world, every pair of its comparable runs and the numbers of their first looks
    ((a), (b), (c); with ``limits``, the plan's verdict); then the largest per trip and world and per area. Exit 0; 1
    when a pair differs; 2 when a run cannot be compared, or nothing was compared."""
    found, left = run_folders(paths)
    runs = [r for r in found if not any(t in r.name for t in leave_out)]
    for q in left:
        out(f"{q.name}: no report.json, not a finished run: left out")
    groups, worst, by_area = {}, 0, {}
    for run in runs:
        try:
            groups.setdefault(run_key(run)["key"], []).append(run)
        except NotComparable as e:
            out(f"{run.name}: not comparable: {e}")
            worst = 2
    for key in sorted(groups):                  # one trip and world at a time: its pictures only in memory
        looks, sites = {}, {}
        for run in groups[key]:
            try:
                looks[run.name], sites[run.name] = first_look(run)["pixels"], site_of(run)
            except NotComparable as e:
                out(f"{run.name}: not comparable: {e}")
                worst = 2
        if len(looks) < 2:
            out(f"{key}: {len(looks)} comparable of {len(groups[key])} runs, no pair")
            continue
        judged = limits_for(limits, key) if limits is not None else None
        if limits is not None and judged is None:
            out(f"{key}: the plan sets no look limits for its trip or its area")
            worst = 2
        pairs = []
        for a, b in itertools.combinations(sorted(looks), 2):
            got = numbers(looks[a], looks[b], judged[1] if judged else None)
            verdict = {"same": ": SAME", "differs": ": DIFFERENT"}.get(got.get("verdict"), "")
            out(f"  {a} ({sites[a]}) ~ {b} ({sites[b]}): {_nums(got)}{verdict}")
            if each:
                for v, (m, sh) in (got.get("per_view") or {}).items():
                    out(f"     {v}: mean abs difference {m:6.2f}, pixels off {_pct(sh):>7}")
            worst = max(worst, 1 if got.get("verdict") == "differs" else 0)
            if got.get("pictures"):
                pairs.append(got)
        if not pairs:
            out(f"{key}: {len(looks)} comparable runs, no pair compared")
            continue
        by_area.setdefault(key.split("-", 1)[0], []).append((key, pairs))
        out(f"{key}: {len(looks)} runs ({', '.join(sorted(set(sites.values())))}), {len(pairs)} pairs: (a) "
            f"{min(p['mean_abs_diff'] for p in pairs):.2f} to {max(p['mean_abs_diff'] for p in pairs):.2f}, (b) up to "
            f"{max(p['largest_abs_diff'] for p in pairs):.2f}, (c) up to {_pct(max(p['largest_share_off'] for p in pairs))}"
            + (f"; limits of {judged[0]}: (a) {judged[1]['mean_abs_diff']}, (b) {judged[1]['largest_abs_diff']}, (c) "
               f"{_pct(judged[1]['largest_share_off'])}" if judged else ""))
    for area, keyed in sorted(by_area.items()):
        pairs = [p for _, ps in keyed for p in ps]
        out(f"area {area}: {len(keyed)} trips and worlds, {len(pairs)} pairs: (a) up to "
            f"{max(p['mean_abs_diff'] for p in pairs):.2f}, (b) up to {max(p['largest_abs_diff'] for p in pairs):.2f}, "
            f"(c) up to {_pct(max(p['largest_share_off'] for p in pairs))}")
    if not by_area:
        out("no pair of comparable runs of one trip and world")
        worst = 2
    return worst


def plan_block(plan_file) -> dict:
    """A plan's ``watch.looks``, its folder read as the driver reads it (``folder_of``)."""
    path = Path(plan_file).resolve()
    block = (json.loads(path.read_text(encoding="utf-8")).get("watch") or {}).get("looks")
    if not isinstance(block, dict) or not isinstance(block.get("folder"), str):
        raise Refused(f"{path}: no watch.looks (the look check is off)")
    return {**block, "folder": str(folder_of(block["folder"], path.parent))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compare", help="the numbers of every pair of runs of a trip and world, per trip and per area")
    c.add_argument("paths", nargs="+", help="run folders, or folders of runs")
    c.add_argument("--plan", help="judge each pair by this plan's limits too")
    c.add_argument("--leave-out", action="append", default=[], help="leave out the runs whose folder name holds this")
    c.add_argument("--each", action="store_true", help="one line per picture")
    k = sub.add_parser("check", help="what the watcher records for RUN under PLAN's watch.looks")
    k.add_argument("run")
    k.add_argument("--plan", required=True)
    p = sub.add_parser("pin", help="the reference looks of watch.looks, from one reference run per trip and world")
    p.add_argument("runs", nargs="+")
    where = p.add_mutually_exclusive_group(required=True)
    where.add_argument("--plan", help="add them to this plan's watch.looks (its folder and limits; the file rewritten)")
    where.add_argument("--folder", help="a new block: its pictures here, outside every checkout (may name ${VAR})")
    p.add_argument("--out", help="with --folder: write the block here (default: print it)")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "compare":
            return compare_runs(a.paths, plan_block(a.plan).get("limits") if a.plan else None, a.leave_out, a.each)
        if a.cmd == "check":
            print(json.dumps(look_check(a.run, plan_block(a.plan)), indent=1, sort_keys=True))
            return 0
        if a.plan:                              # the plan's own block: its folder and limits kept, its references added
            path = Path(a.plan).resolve()
            doc = json.loads(path.read_text(encoding="utf-8"))
            block = plan_block(path)
            refs = pin(a.runs, block["folder"], have=block.get("refs"))
            doc["watch"]["looks"]["refs"] = refs
            path.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
            print(f"{path}: {len(refs)} reference looks ({len(refs) - len(block.get('refs') or {})} new), their pictures "
                  f"in {block['folder']}; the plan's sha256 changed: approve it again")
            return 0
        block = {"folder": a.folder, "limits": {}, "refs": pin(a.runs, folder_of(a.folder))}
        text = json.dumps(block, indent=1) + "\n"
        if a.out:
            Path(a.out).write_text(text, encoding="utf-8")
            print(f"wrote {a.out}: {len(block['refs'])} reference looks, their pictures in {folder_of(a.folder)}; no "
                  "limits yet: set them per area or trip from compare's numbers (the gates refuse a trip without)")
        else:
            print(text, end="")
        return 0
    except Refused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
