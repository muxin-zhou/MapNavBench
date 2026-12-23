"""The post-run picture check (evaluation side): is each picture a frontier model was sent the method's map or a
frame the simulator rendered, and nothing else?

The leak scan reads texts; pictures are inputs by design, so this check asks where each one came from. What is
covered, and how:

- the pictures: every distinct file (by sha256) a frontier call sent, as the gateway recorded it (``request.json``'s
  ``sent_image_paths`` in each ``calls/NNNN/`` folder of the method's records, at any depth). Pictures a decision
  model was sent (the blocked check, hm_rd's step check) are not covered: their requests hold no picture paths;
- ``map``: byte-identical to the method's input map (report.json ``inputs_sha256.map``), or to the map as a harness
  sends it by the framework's rule (``mapnav_agent.pictures.map_picture``: setting K's start arrow from the start
  pose the run gave, a blank run's white picture of the map's size, scaled to ``map_sent_size`` and encoded as the
  map JPEG), made again here from the run's input map (``map_path``; its row names the rule: ``map_rule``); and that
  map with the tracked position drawn on it (P35, mip_nav's position=tracked: ``mapnav_agent.pictures.mark_position``
  at the numbers kept beside the JPEG, ``position_file``), drawn again here on the map made again and encoded as the
  map JPEG (its row names the rule and the ``position``; a JPEG whose numbers are unreadable, or that the mark at them
  does not give, is unverified). The numbers are the method's own (its stated position carried by its odometry);
  the mark can carry nothing else;
- ``frame``: decoded, pixel-identical to a frame the simulator rendered (the truth dump's ``frames[*].rgb_sha256``,
  ``mapnav_eval.hashing.pixels_sha256``, written by the evaluation side, never by the method): a lossless picture
  (PNG) of a camera frame;
- ``frame_jpeg``: byte-identical to the framework's JPEG of such a frame (``mapnav_agent.pictures.jpeg_bytes`` at
  ``VIEW_JPEG_QUALITY``) made from a PNG in the method's records whose pixels are a rendered frame's (the PNG is
  checked against the simulator's hash first, so a method cannot vouch for its own picture), at the frame's size or
  fitted to the JPEG's by the framework's rule (``mapnav_agent.pictures.fit_image``: a harness's view size, mip_nav's
  640 x 360; its row names ``fitted``). The PNG is looked for by the JPEG's file stem first (in the JPEG's own folder
  first; a stem ending in the view size, ``front_b000.640x360``, also as the stem before it), then among the run
  ledger's captures
  (``ledger/images/*.png``) of the same size, nearest in time to the JPEG first, at most ``MAX_JPEG_TRIALS`` encodings
  per run (the order spends them on the likeliest sources, so a long run, whose ledger holds thousands of frames, is
  not cut off by the bound). A JPEG with a mark's words beside it (``mapnav_agent.pictures.mark_file``:
  a look and its direction drawn inside each camera picture, owner decision O55) is matched with that mark drawn
  on the frame (``mark_view``) before it is encoded, its words being a mark's (``check_mark``: "look N:" and a view's
  direction in the words of ``direction_of``, nothing else; the leak scan reads them too), and its row names the mark;
- ``unverified``: anything else: a zoom crop, a picture resized or drawn by another rule, a composed picture, a JPEG
  of another quality. Such a picture is listed (``unverified_files``, at most ``MAX_LISTED``). It never fails the run,
  but a record with one (or a ``missing`` one) is kept out of every comparison, as a leak hit is
  (``mapnav_eval.score.integrity_refusal``; J3, a default pending the owner's review), and a diagnostic run is warned
  (``announce``);
- ``missing``: a sent path that cannot be read any more.

A record keeps the counts (``integrity.pictures``: ``mapnav_eval.score.integrity_fields``); report.json keeps the whole
result (``pictures_check``). A run whose truth dump has no frame hashes (made before they were recorded, or a backend
that renders no RGB) can match only the map; ``frames_hashed`` says so."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Dict, Optional

import re
import sys
import tempfile

from mapnav_agent.pictures import (MAP_JPEG_QUALITY, POSITION_ROW_FIELDS, VIEW_JPEG_QUALITY, check_mark, check_position, fit_image,
                                   fit_size, jpeg_bytes, map_picture, mark_file, mark_position, mark_view, position_file,
                                   told_route_line)
from mapnav_eval.hashing import pixels_sha256
from mapnav_eval.jsonl import jsonl_lines

REQUEST_FILE = "request.json"          # a frontier call's request (mapnav_agent.gateways.base)
LEDGER_IMAGES = Path("ledger") / "images"   # the run ledger's captures, by their PNG's sha256 (mapnav_toolkit.runtime)
MAX_JPEG_TRIALS = 2000
MAX_LISTED = 20
KINDS = ("map", "frame", "frame_jpeg", "unverified", "missing")
VIEW_SIZE_STEM = re.compile(r"^(?P<stem>.+)\.\d+x\d+$")     # a fitted view's stem: <frame stem>.<W>x<H>


def sent_maps(map_path: Optional[Path], start_pose: Optional[dict], blank: bool,
              route: Optional[list] = None) -> Dict[str, str]:
    """{sha256: rule} of the map as a harness sends it by the framework's rule (``mapnav_agent.pictures.map_picture``),
    made again from the run's input map ``map_path`` in a folder of its own: ``as_sent`` (no arrow: setting U),
    ``start_arrow`` (the start pose ``start_pose`` the run gave: setting K), ``start_arrow_route`` (that arrow over the
    told route's line ``route``, Stage 2 Phase 0.5's arm A: ``told_route_line``) and ``blank`` (a blank run's white
    picture); {} without a map."""
    if map_path is None or not Path(map_path).is_file():
        return {}
    with tempfile.TemporaryDirectory(prefix="mapnav_map_check_") as tmp:
        return {_sha256(Path(made["sent"])): rule
                for rule, made in reversed(_made_maps(map_path, start_pose, blank, Path(tmp), route))}


def _made_maps(map_path: Path, start_pose: Optional[dict], blank: bool, folder: Path,
               route: Optional[list] = None) -> list:
    """[(rule, ``map_picture``'s record)] of the map as a harness sends it by each rule ``sent_maps`` names, made again in
    ``folder``; a rule that cannot be made is left out."""
    cases = [("as_sent", None, False, None)] + ([("start_arrow", start_pose, False, None)] if start_pose else []) + \
            ([("start_arrow_route", start_pose, False, route)] if start_pose and route else []) + \
            ([("blank", None, True, None)] if blank else []) + ([("blank_start_arrow", start_pose, True, None)]
                                                                 if blank and start_pose else [])
    out = []
    for rule, pose, white, line in cases:
        try:
            out.append((rule, map_picture(map_path, pose, folder / rule, blank=white, route=line)))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return out


def told_route_drawn(told_route_text: Optional[str], parse_path: Optional[Path],
                     start_pose: Optional[dict]) -> Optional[list]:
    """The line a run told ``told_route_text`` would draw on its map (``mapnav_agent.pictures.told_route_line``: the start
    pose's point, then the told route's points, its named nodes where the level's reading ``parse_path`` places them, the
    reading the method reads); None when the run was told no route or no start, or the words cannot be read back."""
    if not told_route_text or start_pose is None or parse_path is None or not Path(parse_path).is_file():
        return None
    try:
        nodes = json.loads(Path(parse_path).read_text()).get("nodes") or []
        return told_route_line(told_route_text, nodes, start_pose)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def position_of(path: Path) -> Optional[tuple]:
    """The position mark a sent map JPEG carries, as the numbers beside it say (``mapnav_agent.pictures.position_file``,
    P35): None when none are beside it; () when they cannot be read or are no mark's (``check_position``), which no
    picture matches."""
    numbers = position_file(path)
    if not numbers.is_file():
        return None
    try:
        return check_position(numbers.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        return ()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sent_pictures(method_dir: Path) -> Dict[str, Path]:
    """{sha256: one path} of every distinct picture the frontier calls under ``method_dir`` sent (a path that cannot be
    read is keyed "missing:<path>")."""
    out: Dict[str, Path] = {}
    for folder, _, names in os.walk(method_dir):
        if REQUEST_FILE not in names:
            continue
        try:
            request = json.loads((Path(folder) / REQUEST_FILE).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        names = request.get("sent_image_paths") if isinstance(request, dict) else None
        for name in names if isinstance(names, list) else []:
            path = Path(name)
            try:
                out.setdefault(_sha256(path), path)
            except OSError:
                out.setdefault(f"missing:{path}", path)
    return out


def mark_of(path: Path) -> Optional[str]:
    """The mark a sent JPEG carries, as the words beside it say (``mapnav_agent.pictures.mark_file``): None when no
    words are beside it; "" when they cannot be read or are no mark's (``check_mark``), which no picture matches."""
    words = mark_file(path)
    if not words.is_file():
        return None
    try:
        return check_mark(words.read_text(encoding="utf-8").removesuffix("\n"))
    except (OSError, UnicodeDecodeError, ValueError):
        return ""


def position_rows(method_dir: Path) -> Dict[str, list]:
    """{sha256: [the marks]} of the marked maps the method's event logs name (every ``events.jsonl`` under ``method_dir``:
    rows whose data hold ``POSITION_ROW_FIELDS``); a line that is not a JSON object is skipped (the events check judges
    the log)."""
    out: Dict[str, list] = {}
    for folder, _, names in os.walk(method_dir):
        if "events.jsonl" not in names:
            continue
        try:
            text = (Path(folder) / "events.jsonl").read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        for line in jsonl_lines(text):
            try:
                data = json.loads(line).get("data")
            except (ValueError, AttributeError):
                continue
            sha, mark = (data.get(POSITION_ROW_FIELDS[0]), data.get(POSITION_ROW_FIELDS[1])) if isinstance(data, dict) else (None, None)
            if isinstance(sha, str) and isinstance(mark, list):
                out.setdefault(sha, []).append(mark)
    return out


def frame_hashes(truth_file: Path) -> set:
    """The pixel hashes of the frames the simulator rendered (the truth dump's ``frames[*].rgb_sha256``)."""
    try:
        truth = json.loads(Path(truth_file).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return set()
    return {f["rgb_sha256"] for f in truth.get("frames") or [] if isinstance(f, dict) and f.get("rgb_sha256")}


class _Pictures:
    """Decoded pixel hashes and sizes, once per file."""

    def __init__(self):
        self._seen: Dict[Path, tuple] = {}

    def read(self, path: Path) -> Optional[tuple]:
        """(format, (width, height), pixel sha256) of a picture; None when it cannot be decoded."""
        if path not in self._seen:
            from PIL import Image
            import numpy as np
            try:
                with Image.open(path) as image:
                    fmt, size = image.format, image.size
                    pixels = np.ascontiguousarray(np.asarray(image.convert("RGB"), dtype=np.uint8))
                self._seen[path] = (fmt, size, pixels_sha256(size[1], size[0], pixels.tobytes()))
            except (OSError, ValueError):
                self._seen[path] = None
        return self._seen[path]


def check(method_dir, truth_file, map_sha256: Optional[str], *, map_path: Optional[Path] = None,
          start_pose: Optional[dict] = None, blank: bool = False, route: Optional[list] = None) -> dict:
    """The check of one run: {"counts": {sent, map, frame, frame_jpeg, unverified, missing, frames_hashed,
    unverified_files}, "pictures": [{file, sha256, kind}], "jpeg_quality", "jpeg_trials", "covered"}. ``map_path``,
    ``start_pose``, ``blank``: the run's input map, the start pose it gave (setting K) and whether it was a blank run,
    to make the map as sent again (``sent_maps``); ``route``: the told route's line a run of a row told its route may draw
    (``told_route_drawn``)."""
    method_dir = Path(method_dir)
    frames = frame_hashes(Path(truth_file))
    maps = sent_maps(map_path, start_pose, blank, route)
    pictures = _Pictures()
    pngs: Dict[str, list] = {}
    for folder, _, names in os.walk(method_dir):
        for name in names:
            if name.lower().endswith(".png"):
                pngs.setdefault(Path(name).stem, []).append(Path(folder) / name)
    ledger = sorted((method_dir / LEDGER_IMAGES).glob("*.png")) if (method_dir / LEDGER_IMAGES).is_dir() else []
    trials = {"n": 0}
    encoded: Dict[tuple, bytes] = {}      # a candidate's JPEG with its mark or none, by its sha256 (not its bytes: a
                                          # long run has thousands)
    mtimes: Dict[Path, float] = {}
    for capture in ledger:
        try:
            mtimes[capture] = capture.stat().st_mtime
        except OSError:
            pass

    def candidates(path: Path) -> list:
        """The PNGs that may be the source of ``path``, likeliest first, so the trials go to them: the same stem in
        the JPEG's own folder (a stored view beside its JPEG), the same stem elsewhere, then the ledger's captures
        nearest in time to the JPEG (a harness may write a capture's JPEGs just after the ledger keeps its PNGs). The order only spends the trials well; a match is still byte equality."""
        fitted_from = VIEW_SIZE_STEM.match(path.stem)
        stems = [path.stem] + ([fitted_from.group("stem")] if fitted_from else [])
        same_stem = sorted((c for stem in stems for c in pngs.get(stem, [])), key=lambda c: c.parent != path.parent)
        try:
            written = path.stat().st_mtime
        except OSError:
            return [*same_stem, *ledger]
        return [*same_stem, *sorted(ledger, key=lambda c: abs(mtimes.get(c, written) - written))]

    def is_frame_jpeg(path: Path, data: bytes, size, mark: Optional[str]) -> Optional[bool]:
        """``data`` is the framework's JPEG of a rendered frame among ``path``'s candidates, at the frame's size or
        fitted to ``size`` (``fit_size``, ``fit_image``), with ``mark`` drawn on it when it is not None: True (at the
        frame's size), "fitted", or False."""
        digest = hashlib.sha256(data).digest()
        for candidate in candidates(path):
            seen = pictures.read(candidate)
            if seen is None or seen[2] not in frames:
                continue
            fit = seen[1] != size
            if fit and fit_size(*seen[1], size) != tuple(size):
                continue
            key = (candidate, mark, tuple(size))
            if key not in encoded:
                if trials["n"] >= MAX_JPEG_TRIALS:
                    return False
                trials["n"] += 1
                from PIL import Image
                with Image.open(candidate) as opened:
                    picture = fit_image(opened, size) if fit else opened.convert("RGB")
                if mark is not None:
                    picture = mark_view(picture, mark)
                encoded[key] = hashlib.sha256(jpeg_bytes(picture, VIEW_JPEG_QUALITY)).digest()
            if encoded[key] == digest:
                return "fitted" if fit else True
        return False

    made: Dict[str, list] = {}                # the maps as sent, made again once, for a map with a position mark
    named: Dict[str, list] = {}               # the marked maps the event logs name, read once

    def positioned(sha: str, position: tuple) -> Optional[str]:
        """The rule of the map as sent that ``position`` drawn on (``mapnav_agent.pictures.mark_position``) and encoded as
        the map JPEG gives ``sha``, or None (P35: the tracked position on the map). The numbers beside the JPEG must be
        those an event row names for that sha256 (``position_rows``): a mismatch, or no row, is None."""
        if map_path is None or not Path(map_path).is_file() or len(position) != 3:
            return None
        if "rows" not in named:
            named["rows"] = position_rows(method_dir)
        if list(position) not in [[float(v) for v in mark] for mark in named["rows"].get(sha, []) if len(mark) == 3]:
            return None
        if "maps" not in made:
            tmp = tempfile.mkdtemp(prefix="mapnav_map_check_")
            made["tmp"] = [tmp]
            made["maps"] = [(rule, Path(record["png"])) for rule, record in _made_maps(Path(map_path), start_pose, blank, Path(tmp), route)]
        for rule, png in made["maps"]:
            if hashlib.sha256(jpeg_bytes(mark_position(png, *position), MAP_JPEG_QUALITY)).hexdigest() == sha:
                return rule
        return None

    rows = []
    try:
        rows = _rows(method_dir, maps, map_sha256, pictures, mark_of, is_frame_jpeg, positioned, frames)
    finally:
        for tmp in made.get("tmp", []):
            import shutil
            shutil.rmtree(tmp, ignore_errors=True)
    counts = {"sent": len(rows), **{k: sum(r["kind"] == k for r in rows) for k in KINDS},
              "frames_hashed": len(frames),
              "unverified_files": [r["file"] for r in rows if r["kind"] == "unverified"][:MAX_LISTED]}
    return {"counts": counts, "pictures": rows, "jpeg_quality": VIEW_JPEG_QUALITY, "jpeg_trials": trials["n"],
            "covered": "the pictures of the frontier calls (request.json sent_image_paths); not those of decision "
                       "models"}


def _rows(method_dir, maps, map_sha256, pictures, mark_of, is_frame_jpeg, positioned, frames) -> list:
    """One row per distinct picture sent (``check``)."""
    rows = []
    for sha, path in sorted(sent_pictures(method_dir).items(), key=lambda kv: str(kv[1])):
        mark, extra = None, {}
        position = None if sha.startswith("missing:") else position_of(path)
        if sha.startswith("missing:"):
            kind = "missing"
        elif map_sha256 and sha == map_sha256:
            kind = "map"
        elif sha in maps:
            kind, extra = "map", {"map_rule": maps[sha]}
        elif position is not None:
            rule = positioned(sha, position) if position else None
            kind, extra = ("map", {"map_rule": rule, "position": list(position)}) if rule else ("unverified", {})
        else:
            seen = pictures.read(path)
            mark = mark_of(path) if seen is not None and seen[0] == "JPEG" else None
            matched = (is_frame_jpeg(path, path.read_bytes(), seen[1], mark)
                       if seen is not None and seen[0] == "JPEG" and frames and mark != "" else False)
            if seen is None:
                kind = "unverified"
            elif seen[2] in frames and mark is None:
                kind = "frame"
            elif matched:
                kind = "frame_jpeg"
                extra = {"fitted": True} if matched == "fitted" else {}
            else:
                kind = "unverified"
        row = {"file": _relative(path, method_dir), "sha256": None if kind == "missing" else sha, "kind": kind,
               **extra}
        rows.append({**row, "mark": mark} if mark and kind == "frame_jpeg" else row)
    return rows


def announce(result: dict, stream=None) -> None:
    """Print a check's unverified or missing pictures loudly (nothing when every picture is verified)."""
    counts = (result or {}).get("counts") or {}
    bad = (counts.get("unverified") or 0) + (counts.get("missing") or 0)
    if bad:
        stream = stream or sys.stderr
        bar = "!" * 78
        print(f"{bar}\nPICTURES CHECK: {bad} of {counts.get('sent')} picture(s) a model was sent are neither the map "
              "nor a frame the simulator rendered (recorded in report.json pictures_check and the record's integrity; "
              "the run is not failed, but no comparison will take it)", file=stream)
        for name in counts.get("unverified_files") or []:
            print(f"  {name}", file=stream)
        print(bar, file=stream, flush=True)


def _relative(path: Path, root: Path) -> str:
    try:
        return Path(path).resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path)
