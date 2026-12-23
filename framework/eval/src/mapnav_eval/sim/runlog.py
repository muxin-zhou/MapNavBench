"""The run folder of one episode: a standard layout shared by every harness.

    <runs_root>/<run_id>/
      run.json          harness version, sim config + hash, seed, start id, the backend's PUBLIC description (robot,
                        policy, cameras, Kit; ``sim.public``: no stage, world rung, weather, light or loaded identity).
                        The full record is the EVAL side's: ``<eval_dir>/<run_id>/run_full.json``
                        (``public.FULL_RUN_FILE``); a run of before 2026-11-17 has none and its run.json is the full one.
      sim_log.jsonl     one line per primitive (reset / turn / walk / capture), with its report (no truth, no depth)
      odom.jsonl        the noisy odometry stream
      executor.jsonl    executor diagnostics: safety checks (corridor min depth), stuck/fell detections. EVAL side:
                        a method must not read it (it holds depth numbers). Written to the run's EVAL folder
                        (``<eval_dir>/<run_id>/executor.jsonl``) when the simulator has one (always in comparison runs:
                        ``EpisodeServers`` gives the server its eval-side log folder).
      frames/           captured frames: <index>_<camera>.png (+ .json meta, + _depth.npz when depth saving is on)
      method/           the method's own files

The TRUE trajectory is not written here during the run: the simulator keeps it in memory and the eval side dumps it
under its own truth directory after the runner returns (``mapnav_eval.score.EvalChannel``).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Optional

import numpy as np

from .api import Frame


def _json_default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


class RunLog:
    def __init__(self, run_dir: Optional[Path], save_frames: bool = True, save_depth: bool = False,
                 eval_dir: Optional[Path] = None):
        self.dir = None if run_dir is None else Path(run_dir)
        self.eval_dir = None if eval_dir is None else Path(eval_dir)      # the eval-only files
        if self.eval_dir is not None:
            self.eval_dir.mkdir(parents=True, exist_ok=True)
        self.save_frames, self.save_depth = save_frames, save_depth
        if self.dir is not None:
            for sub in ("frames", "method"):
                (self.dir / sub).mkdir(parents=True, exist_ok=True)
        self._fh = {}

    def _append(self, name: str, rec: dict, eval_side: bool = False) -> None:
        d = self.eval_dir if (eval_side and self.eval_dir is not None) else self.dir
        if d is None:
            return
        fh = self._fh.get(name)
        if fh is None:
            fh = self._fh[name] = open(d / name, "a", buffering=1)
        fh.write(json.dumps(rec, default=_json_default) + "\n")

    def write_json(self, name: str, obj: dict) -> None:
        if self.dir is None:
            return
        tmp = self.dir / (name + ".tmp")
        tmp.write_text(json.dumps(obj, indent=1, default=_json_default))
        os.replace(tmp, self.dir / name)

    def write_eval_json(self, name: str, obj: dict) -> None:
        """``write_json`` into the run's EVAL folder (nothing without one): a record the method must not read."""
        if self.eval_dir is None:
            return
        tmp = self.eval_dir / (name + ".tmp")
        tmp.write_text(json.dumps(obj, indent=1, default=_json_default))
        os.replace(tmp, self.eval_dir / name)

    def sim(self, rec: dict) -> None:
        rec = dict(rec)
        rec.setdefault("wall", round(time.time(), 3))
        self._append("sim_log.jsonl", rec)

    def odom(self, rec: dict) -> None:
        self._append("odom.jsonl", rec)

    def executor(self, rec: dict) -> None:
        self._append("executor.jsonl", rec, eval_side=True)

    def frame(self, fr: Frame) -> Optional[str]:
        if self.dir is None or not self.save_frames:
            return None
        stem = f"{fr.index:05d}_{fr.camera_id}"
        meta = fr.meta()
        if fr.rgb is not None:
            try:
                from PIL import Image
                Image.fromarray(fr.rgb).save(self.dir / "frames" / f"{stem}.png")
                meta["rgb"] = f"{stem}.png"
            except ImportError:
                np.save(self.dir / "frames" / f"{stem}_rgb.npy", fr.rgb)
                meta["rgb"] = f"{stem}_rgb.npy"
        if self.save_depth and fr.depth is not None:
            np.savez_compressed(self.dir / "frames" / f"{stem}_depth.npz", depth=fr.depth.astype(np.float32))
            meta["depth"] = f"{stem}_depth.npz"
        (self.dir / "frames" / f"{stem}.json").write_text(json.dumps(meta, default=_json_default))
        return stem

    def close(self) -> None:
        for fh in self._fh.values():
            fh.close()
        self._fh = {}
