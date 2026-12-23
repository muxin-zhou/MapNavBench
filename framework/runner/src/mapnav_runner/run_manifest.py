"""The run folder's manifest (``<run>/manifest.json``, ``mapnav.run_manifest/1``): every file of a finished run with
its sha256 and size, so a run that enters a comparison is the run that ran, byte for byte (review 1.3.3; ASPIRE's
``manifest.json`` of every finalized file is the model).

- ``open_manifest(run)``: written when the run folder is made, ``status`` "open": a run still running, or one whose
  runner died before it finished, says so.
- ``finalize(run)``: written last, after report.json, replacing the open one in one rename: ``status`` "finalized" and
  ``files`` {path relative to the run folder: {"sha256", "size"}} of every file but the manifest itself (a symbolic
  link is listed as {"link": its target}, never followed).
- ``verify(run)``: None when the folder is exactly what its finalized manifest lists, else the problem in words: no
  manifest, a manifest that is not finalized, unreadable or of another schema, a listed file missing or changed, a
  file the manifest does not list. ``./mapnav compare`` refuses every record whose run fails it
  (``compare_cli.load_records``).

A record is never patched (MAINTAINING.md rule 7.3): re-scoring a run in place (``python -m mapnav_eval.score
<run>/evaluation/score_inputs.json``) rewrites its record, so the folder no longer matches its manifest and compare
refuses it; a re-score for a comparison is a new run."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
from pathlib import Path
from typing import Optional

MANIFEST = "manifest.json"
SCHEMA = "mapnav.run_manifest/1"
OPEN, FINALIZED = "open", "finalized"


def _write(run: Path, doc: dict) -> None:
    tmp = run / (MANIFEST + ".tmp")
    tmp.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, run / MANIFEST)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def listing(run) -> dict:
    """{relative path: {"sha256", "size"} or {"link": target}} of every file under ``run`` but the manifest (and its
    temporary file), sorted by path."""
    run = Path(run)
    out = {}
    for folder, dirs, names in os.walk(run):
        dirs.sort()
        for name in names:
            path = Path(folder) / name
            rel = path.relative_to(run).as_posix()
            if rel in (MANIFEST, MANIFEST + ".tmp"):
                continue
            if path.is_symlink():
                out[rel] = {"link": os.readlink(path)}
            else:
                out[rel] = {"sha256": _sha256(path), "size": path.stat().st_size}
        for name in dirs:                       # a link to a folder is listed, never walked into
            path = Path(folder) / name
            if path.is_symlink():
                out[path.relative_to(run).as_posix()] = {"link": os.readlink(path)}
    return dict(sorted(out.items()))


def open_manifest(run, run_id: str) -> None:
    """The open manifest of a run folder just made."""
    _write(Path(run), {"schema": SCHEMA, "run_id": run_id, "status": OPEN, "files": None})


def finalize(run, run_id: str) -> dict:
    """The finalized manifest, written last (one rename); returns it."""
    files = listing(run)
    doc = {"schema": SCHEMA, "run_id": run_id, "status": FINALIZED, "files": files, "n_files": len(files),
           "finalized_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    _write(Path(run), doc)
    return doc


def enclosing_run(path) -> Optional[Path]:
    """The run folder ``path`` is or lies in (the nearest folder, itself first, that holds a manifest, open or
    finalized), else None. A tool that reads a run writes beside it, never into it (``beside``)."""
    path = Path(path).resolve()
    return next((folder for folder in (path, *path.parents) if (folder / MANIFEST).is_file()), None)


def beside(run, suffix: str) -> Path:
    """``<parent>/<name><suffix>`` of the run folder ``run`` is or lies in (else of ``run`` itself): where a file made
    from a run goes by default, outside the folder its manifest lists exactly (``./mapnav view``, ``replay``)."""
    folder = enclosing_run(run) or Path(run).resolve()
    return folder.parent / f"{folder.name}{suffix}"


def verify(run) -> Optional[str]:
    """None when ``run`` matches its finalized manifest; else what is wrong, in words."""
    run = Path(run)
    path = run / MANIFEST
    if not path.is_file():
        return f"{run}: no {MANIFEST} (a run made before manifests, or not by the runner)"
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return f"{run}: its {MANIFEST} is unreadable ({type(exc).__name__})"
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        return f"{run}: its {MANIFEST} is not {SCHEMA}"
    if doc.get("status") != FINALIZED or not isinstance(doc.get("files"), dict):
        return f"{run}: its {MANIFEST} is {doc.get('status')!r}, not finalized (the run did not finish)"
    listed, found = doc["files"], listing(run)
    missing = sorted(set(listed) - set(found))
    extra = sorted(set(found) - set(listed))
    changed = sorted(p for p in set(listed) & set(found) if listed[p] != found[p])
    if missing or extra or changed:
        parts = [f"{what} {names[:5]}" for what, names in (("missing", missing), ("not listed", extra),
                                                           ("changed", changed)) if names]
        return f"{run}: the folder does not match its {MANIFEST}: " + "; ".join(parts)
    return None
