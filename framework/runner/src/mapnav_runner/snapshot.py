"""The code snapshot of a run (``code/`` in its folder): the checkout's commit and, beside it, the diff of every local
change to tracked files (``diff.patch``, with its sha256) and the untracked files' names, sizes and sha256s, so the
exact code a run ran can be rebuilt from its folder alone (MIP writes one per launch: snapshot.py). report.json's
``code_snapshot`` is ``snapshot.json``'s content. A checkout git cannot read is recorded as such (``error``), never
refused: the report's ``worktree`` already says why a sealed run may not start."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
from typing import Optional

SCHEMA = "mapnav.code_snapshot/1"
FOLDER, DIFF_FILE, SNAPSHOT_FILE = "code", "diff.patch", "snapshot.json"
UNTRACKED_LISTED = 200          # untracked files named (their count is always given)
HASHED_BYTES = 8 * 1024 * 1024  # an untracked file larger than this is named with its size, not hashed


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, timeout=120,
                          env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"})


def _file_facts(path: Path) -> tuple[Optional[int], Optional[str]]:
    """(size, sha256) of an untracked file: sha256 None when it is larger than HASHED_BYTES, both None when it is no
    file or is gone (a log rotated, a parallel run's temporary file, between ``git ls-files`` and here)."""
    try:
        if not path.is_file():
            return None, None
        size = path.stat().st_size
        return size, (None if size > HASHED_BYTES else hashlib.sha256(path.read_bytes()).hexdigest())
    except OSError:
        return None, None


def take(repo: Path) -> tuple[dict, bytes]:
    """(the snapshot record, the diff's bytes) of the checkout at ``repo``."""
    try:
        head = _git(repo, "rev-parse", "HEAD")
        diff = _git(repo, "diff", "HEAD", "--binary", "--no-color", "--no-ext-diff")
        others = _git(repo, "ls-files", "--others", "--exclude-standard", "-z")
    except (OSError, subprocess.SubprocessError) as exc:
        return {"schema": SCHEMA, "commit": None, "diff_sha256": None, "diff_bytes": None, "untracked": [],
                "untracked_count": None, "error": f"{type(exc).__name__}: {exc}"}, b""
    failed = next((p for p in (head, diff, others) if p.returncode != 0), None)
    if failed is not None:
        why = (failed.stderr.decode("utf-8", "replace").strip().splitlines() or [f"git exited {failed.returncode}"])[0]
        return {"schema": SCHEMA, "commit": None, "diff_sha256": None, "diff_bytes": None, "untracked": [],
                "untracked_count": None, "error": why}, b""
    names = [n for n in others.stdout.decode("utf-8", "replace").split("\0") if n]
    untracked = []
    for name in names[:UNTRACKED_LISTED]:
        size, sha = _file_facts(repo / name)
        untracked.append({"path": name, "bytes": size, "sha256": sha})
    return {"schema": SCHEMA, "commit": head.stdout.decode().strip(),
            "diff_sha256": hashlib.sha256(diff.stdout).hexdigest(), "diff_bytes": len(diff.stdout),
            "untracked": untracked, "untracked_count": len(names), "error": None}, diff.stdout


def write(run_dir: Path, repo: Path) -> dict:
    """Write ``code/`` into a run folder; returns the snapshot record (report.json ``code_snapshot``)."""
    record, diff = take(repo)
    folder = Path(run_dir) / FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    (folder / DIFF_FILE).write_bytes(diff)
    (folder / SNAPSHOT_FILE).write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    return record


__all__ = ["DIFF_FILE", "FOLDER", "SCHEMA", "SNAPSHOT_FILE", "take", "write"]
