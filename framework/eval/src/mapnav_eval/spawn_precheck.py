"""Spawn pre-check of every start of an episode file. EVAL SIDE: it reads the episode file (truth: world start poses)
and the GT raster.

    python -m mapnav_eval.spawn_precheck --episodes data/truth/area_C/episodes/<split>/episodes.jsonl \
        --area-manifest .../C/transplant_manifest.json --gt-dir data/truth/area_C/gt_graph --out precheck_area_C.json \
        [--body NAME] [--plugin MODULE ...]

One simulator server per area (Isaac under the GPU lock, ``sim.gpu.Hold``, taken before anything is written and
refused at once when another process holds it; launched once; every start is re-spawned in the loaded stage: it is a
check, not an episode) runs the harness spawn rule and the stance check (``sim.spawn``) of the body (``--body``, the
server's default without it; ``--plugin`` imports a module that registers one) at every start, and the results are
written to ``--out``. The server's log is ``server.log`` in the run's work folder (a temporary folder, named in a
refusal). At run time, give the file to the server (``--spawn-precheck``): a ``SpawnFailed`` on a start the pre-check
PASSED is raised as ``SpawnDrift`` (the stage or the spawn code changed): the batch stops. A busy GPU refuses with exit
status 75 (``sim.gpu.EXIT_BUSY``), a server that refuses its configuration with 2 (``exits.EXIT_REFUSED``), each in one
line.

Input: an episode JSONL (one episode per line; ``episode_id``, ``area``, ``start`` = {x, y, yaw_deg[, z]} in the Isaac
world frame), or a JSON list of such episodes, or {"episodes": [...]}.

Output (``mapnav-spawn-precheck-1``), one JSON document:
    {"schema_version": "mapnav-spawn-precheck-1", "created": ISO time,
     "harness": {version, tag, commit, dirty}, "spawn_code_sha256": sha256 of sim/spawn.py, "spawn_params": {...},
     "episode_file": {"path", "sha256", "schema_version"}, "area": ..., "area_manifest": ..., "gt_dir": ...,
     "backend": "isaac" | "kinematic", "body": the server's body record, "plugins": [{module, sha256}],
     "loaded_identity": {stage_sha256, policy_sha256, ...} (what the server loaded),
     "n": N, "n_pass": ..., "n_fail": ...,
     "results": [{"episode_id", "start_hash", "pass": bool, "z_ground" (null on failure), "msg",
                  "level", "candidates": [{z, normal_z, clearance_m, standable, rejected, eligible, chosen}, ...],
                  "verification": {base_above_spawn_m, roll_deg, pitch_deg, surface_below_z, room_m, headroom_m,
                                   overlaps, *_ok, ok} or null}, ...]}
``start_hash`` = sha256 of the canonical JSON {"x", "y", "yaw_deg", "z"} (rounded to 3 decimals; z null when absent),
keys sorted, no spaces: ``start_hash(x, y, yaw_deg, z)``. The file holds world coordinates: it is TRUTH (keep it under
data/truth/).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional

from .jsonl import jsonl_lines

SCHEMA_VERSION = "mapnav-spawn-precheck-1"


def start_hash(x: float, y: float, yaw_deg: float, z: Optional[float] = None) -> str:
    key = {"x": round(float(x), 3), "y": round(float(y), 3), "yaw_deg": round(float(yaw_deg), 3),
           "z": None if z is None else round(float(z), 3)}
    return hashlib.sha256(json.dumps(key, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read_episodes(path) -> List[dict]:
    text = Path(path).read_text()
    try:
        doc = json.loads(text)
        eps = doc if isinstance(doc, list) else (doc["episodes"] if "episodes" in doc else [doc])
    except json.JSONDecodeError:                                     # JSONL: one episode per line
        eps = [json.loads(l) for l in jsonl_lines(text) if l.strip()]
    out = []
    for e in eps:
        st = e.get("start") or {}
        if not all(k in st for k in ("x", "y", "yaw_deg")):
            raise ValueError(f"episode {e.get('episode_id')!r}: start needs x, y, yaw_deg (world frame)")
        out.append({"episode_id": e["episode_id"], "area": e.get("area"), "x": float(st["x"]), "y": float(st["y"]),
                    "yaw_deg": float(st["yaw_deg"]), "z": None if st.get("z") is None else float(st["z"]),
                    "schema_version": e.get("schema_version")})
    return out


class Precheck:
    """A loaded pre-check file, looked up by start pose."""

    def __init__(self, doc: dict, path: Optional[str] = None, sha256: Optional[str] = None):
        if doc.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"not a {SCHEMA_VERSION} file")
        self.doc, self.path, self.sha256 = doc, path, sha256
        self.by_hash: Dict[str, dict] = {r["start_hash"]: r for r in doc.get("results", [])}

    def lookup(self, x: float, y: float, yaw_deg: float, z: Optional[float] = None) -> Optional[dict]:
        return self.by_hash.get(start_hash(x, y, yaw_deg, z))

    def summary(self, loaded_identity: Optional[dict] = None) -> dict:
        li, mine = loaded_identity or {}, self.doc.get("loaded_identity") or {}
        stale = [k for k in ("stage_sha256", "policy_sha256") if li.get(k) != mine.get(k)] if loaded_identity else None
        return {"path": self.path, "sha256": self.sha256, "n": self.doc.get("n"), "n_pass": self.doc.get("n_pass"),
                "harness_commit": (self.doc.get("harness") or {}).get("commit"),
                "identity_differs_from_loaded": stale}


def load(path) -> Precheck:
    raw = Path(path).read_bytes()
    return Precheck(json.loads(raw), str(path), hashlib.sha256(raw).hexdigest())


def run(episodes_path, area_manifest: Optional[str], gt_dir: Optional[str], out_path, *, backend: str = "isaac",
        extra_server_args=(), python: Optional[str] = None, ready_timeout_s: float = 900.0) -> dict:
    """Spawn every start once (one server for the file's area) and write the pre-check file. An Isaac server runs under
    a GPU ``Hold`` taken here, before anything is written (``sim.gpu.GpuBusy`` at once when the lock is held); a
    kinematic server takes no lock. ``extra_server_args``: more server options (``--body``, ``--plugin``, ...)."""
    from contextlib import nullcontext
    from . import __version__
    from .episode_end import SpawnFailed
    from .provenance import file_sha256, harness_identity
    from .score import EvalChannel
    from .sim import spawn as sp
    from .sim.launch import ISAAC_PYTHON, launch_server
    from .sim.gpu import Hold, lock_path
    eps = read_episodes(episodes_path)
    areas = sorted({e["area"] for e in eps if e["area"]})
    if len(areas) > 1:
        raise ValueError(f"one area per pre-check run, the file has {areas}")
    starts = {start_hash(e["x"], e["y"], e["yaw_deg"], e["z"]): {"x": e["x"], "y": e["y"], "yaw_deg": e["yaw_deg"],
                                                                 "z": e["z"]} for e in eps}
    hold = (Hold(lock_path(), {"what": f"spawn pre-check of {Path(episodes_path).name}"}, log=lambda s: None)
            if backend == "isaac" else nullcontext())
    results = []
    with hold:                                        # before anything is written: GpuBusy leaves nothing behind
        work = Path(tempfile.mkdtemp(prefix="mapnav_precheck_"))
        (work / "starts.json").write_text(json.dumps(starts))
        args = ["--backend", backend, "--start-table", str(work / "starts.json"), "--runs-root", str(work / "runs"),
                "--no-save-frames"]
        if area_manifest:
            args += ["--area-manifest", str(area_manifest)]
        if gt_dir:
            args += ["--spawn-gt-dir", str(gt_dir)]
        args += list(extra_server_args)
        h = launch_server(args, python=python or (ISAAC_PYTHON if backend == "isaac" else sys.executable),
                          gpu_lock=hold if isinstance(hold, Hold) else None, log_path=str(work / "server.log"),
                          ready_timeout_s=ready_timeout_s)
        try:
            c = h.client()
            ev = EvalChannel(h)
            info = ev.info()                       # the full answer: the loaded identity is the evaluation side's
            for k, e in enumerate(eps):
                sh = start_hash(e["x"], e["y"], e["yaw_deg"], e["z"])
                t0 = time.time()
                try:
                    c.reset(sh, seed=0, run_id=f"precheck_{k:04d}")
                    ok, msg = True, None
                except SpawnFailed as exc:          # the public failure: the full one is the truth's
                    ok, msg = False, ev.spawn_failure(exc).msg
                tr = ev.truth().get("spawn") or {}
                pl = tr.get("plan") or {}
                results.append({"episode_id": e["episode_id"], "start_hash": sh,
                                "pass": bool(ok and tr.get("ok") is not False),
                                "z_ground": tr.get("z_ground") if ok else None, "msg": msg, "level": pl.get("level"),
                                "candidates": pl.get("candidates"), "verification": tr.get("verification"),
                                "wall_s": round(time.time() - t0, 2)})
            c.close()
        finally:
            h.stop(120)
    eraw = Path(episodes_path).read_bytes()
    doc = {"schema_version": SCHEMA_VERSION, "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           "harness": {**harness_identity(), "version": __version__},
           "spawn_code_sha256": file_sha256(Path(sp.__file__)), "spawn_params": sp.SpawnParams().as_dict(),
           "episode_file": {"path": str(episodes_path), "sha256": hashlib.sha256(eraw).hexdigest(),
                            "schema_version": eps[0]["schema_version"] if eps else None},
           "area": areas[0] if areas else None, "area_manifest": None if area_manifest is None else str(area_manifest),
           "gt_dir": None if gt_dir is None else str(gt_dir), "backend": backend, "body": info.get("body"),
           "plugins": info.get("plugins") or [], "loaded_identity": info.get("loaded_identity"), "n": len(results),
           "n_pass": sum(r["pass"] for r in results), "n_fail": sum(not r["pass"] for r in results),
           "results": results}
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, indent=1, default=str))
    os.replace(tmp, out)
    return doc


def main(argv=None) -> int:
    from .exits import RefusingParser
    ap = RefusingParser(prog="python -m mapnav_eval.spawn_precheck", description=__doc__.split("\n\n")[0])
    ap.add_argument("--episodes", required=True, help="the episode file (JSON lines with the world start poses), read on the eval side")
    ap.add_argument("--area-manifest", default=None, help="the area's transplant_manifest.json (Isaac)")
    ap.add_argument("--gt-dir", default=None, help="data/truth/<area>/gt_graph: the legal mask of the spawn height map")
    ap.add_argument("--out", required=True, help="the pre-check file to write (truth: keep it under data/truth/)")
    ap.add_argument("--backend", default="isaac", choices=("isaac", "kinematic"))
    ap.add_argument("--body", default=None, help="the robot body (sim.bodies; default: the server's)")
    ap.add_argument("--plugin", action="append", default=[], metavar="MODULE",
                    help="a module that registers bodies when imported (repeatable; the server's --plugin)")
    ap.add_argument("--kinematic-world", default=None, help="kinematic backend only (tests)")
    a = ap.parse_args(argv)
    extra = [x for module in a.plugin for x in ("--plugin", module)] + (["--body", a.body] if a.body else []) + \
        (["--kinematic-world", a.kinematic_world] if a.kinematic_world else [])
    from .exits import EXIT_REFUSED
    from .sim.client import SimRefused
    from .sim.gpu import EXIT_BUSY, GpuBusy
    try:
        doc = run(a.episodes, a.area_manifest, a.gt_dir, a.out, backend=a.backend, extra_server_args=extra)
    except GpuBusy as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return EXIT_BUSY
    except SimRefused as exc:                         # the server refused its configuration (its reason: in its log)
        print(f"refused: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    print(json.dumps({"out": a.out, "n": doc["n"], "n_pass": doc["n_pass"], "n_fail": doc["n_fail"],
                      "failed": [r["episode_id"] for r in doc["results"] if not r["pass"]]}))
    return 0 if doc["n_fail"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
