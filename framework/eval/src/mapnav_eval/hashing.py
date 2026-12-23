"""The repository's file and folder hashes, standard library only: ``file_sha256`` (a file's bytes),
``tree_sha256`` (a folder: its sorted lines ``<path relative to the folder><TAB><file_sha256>``, build leftovers
skipped: ``BUILD_DIRS``) and ``code_sha256`` (a method's code folders: owner decision O59). One definition for both
sides: the evaluation side (``mapnav_eval.provenance`` re-exports them; the remote
site checks folders with them) and the method side, which may import this module besides the simulator's client API
(the agent core's trip_start row hashes its prompt set with ``tree_sha256``). It reads no truth and imports nothing
of mapnav_eval."""
from __future__ import annotations

import hashlib
import os

BUILD_DIRS = ("__pycache__",)              # never hashed: what running or installing code leaves beside it
BUILD_DIR_SUFFIXES = (".egg-info",)
# Folders inside a method's code folders that hold data, not code, left out of its code hash (``code_sha256``, owner
# decision O59): the parse cache (``mapnav_toolkit.map_parse.CACHE``: one entry per key, and every run records the
# parse it read, its ``map_parse.json``), so a new map's parse changes no method's code. An entry was overwritten
# once: at the merge of framework-v1 and mip-code (2026-11-10, mapnav_eval 0.32.0), 20 keys both lines had parsed
# took mip-code's entries (docs/KNOWN_GAPS.md). Runs from before and after it still never share a row, because
# ``code_sha256`` covers the evaluation package's sources (``mapnav_runner.episode.method_identity``), which the merge
# changed: the code differs, so the condition does (``row_identity.code_of``). Since round 3 the parse a run reads is
# in its row identity (``planned_parse``: its key and its topology's sha256, one topology per key in a row,
# ``row_identity.check_readings``): runs before and after a commit that replaces an entry here keep one code, and
# a row that holds both, or a comparison that pairs them, is refused (``check_pair_readings``).
DATA_DIRS = ("map_parses",)


def file_sha256(path) -> str:
    """The sha256 (hex) of a file's bytes, read in 1 MiB chunks: the harness's one file hash, which the runner and the
    designs' evaluation tools use too (this module imports nothing outside the standard library, so the Isaac side
    can import it)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tree_sha256(root, suffixes=None, skip=()) -> str:
    """One sha256 over a folder: of its sorted lines ``<path relative to root><TAB><file_sha256>``, one per file
    under ``root`` (the folders ``BUILD_DIRS``, ``*BUILD_DIR_SUFFIXES`` and those ``skip`` names skipped; with
    ``suffixes``, only the files whose names end in one of them). A ``root`` that is not a folder is refused
    (NotADirectoryError): a missing folder has no hash."""
    if not os.path.isdir(root):
        raise NotADirectoryError(f"no folder to hash: {root}")
    rows = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames
                       if d not in BUILD_DIRS and d not in skip and not d.endswith(BUILD_DIR_SUFFIXES)]
        for name in filenames:
            if suffixes and not name.endswith(tuple(suffixes)):
                continue
            path = os.path.join(dirpath, name)
            if os.path.isfile(path):
                rows.append(f"{os.path.relpath(path, root)}\t{file_sha256(path)}")
    return hashlib.sha256("\n".join(sorted(rows)).encode()).hexdigest()


def code_sha256(root, folders) -> str:
    """One sha256 over a method's code (owner decision O59): of its sorted lines ``<folder><TAB><tree_sha256>``, one
    per folder of ``folders`` (paths relative to ``root``: report.json's ``method_source.code``), each folder hashed as
    it is on disk, local changes included, its data folders left out (``DATA_DIRS``); a folder that is not there is
    the line ``<folder><TAB>absent`` (its method cannot run, and the hash still says so)."""
    rows = [f"{folder}\t{tree_sha256(path, skip=DATA_DIRS) if os.path.isdir(path) else 'absent'}"
            for folder in folders for path in [os.path.join(root, folder)]]
    return hashlib.sha256("\n".join(sorted(rows)).encode()).hexdigest()


def pixels_sha256(height: int, width: int, data: bytes) -> str:
    """The sha256 (hex) of an 8-bit RGB picture's pixels: of ``b"rgb8 <height> <width>\\n"`` and its ``height`` x
    ``width`` x 3 bytes in row order (numpy's ``uint8`` C order). The simulator records it for every frame it renders
    (the truth dump's ``frames[*].rgb_sha256``); the runner's picture check (``mapnav_runner.picture_check``) hashes a
    picture a model was sent, decoded, the same way. A lossless encoding (PNG) of a frame has the frame's hash; a
    lossy one (JPEG) does not. ValueError when ``data`` is not height x width x 3 bytes."""
    height, width = int(height), int(width)
    if height <= 0 or width <= 0 or len(data) != height * width * 3:
        raise ValueError(f"{len(data)} bytes are not the pixels of a {height} x {width} RGB picture")
    digest = hashlib.sha256(f"rgb8 {height} {width}\n".encode("ascii"))
    digest.update(data)
    return digest.hexdigest()
