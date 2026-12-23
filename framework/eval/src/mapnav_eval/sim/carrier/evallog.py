"""The carrier's eval-side log (JSON lines): placements, every refused move with its reason and colliders, and the pose,
the requested and executed motion and the supporting surface of moved steps at most every ``sample_s``. It holds world
coordinates and collider paths, so it belongs in the harness's eval-side folder (``--eval-dir``), never in the
method-visible run folder."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Optional


class EvalLog:
    def __init__(self, path: Optional[str], sample_s: float = 0.1):
        self.path = None if path is None else Path(path)
        self.sample_s = float(sample_s)
        self.t = 0.0
        self.pose_of: Optional[Callable[[], object]] = None
        self._next = 0.0
        self._fh = None

    def _write(self, row: dict) -> None:
        if self.path is None:
            return
        if self._fh is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = self.path.open("a", encoding="utf-8")
        self._fh.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        self._fh.flush()

    def carrier_record(self, rec: dict) -> None:
        op = rec.get("op")
        if op == "step" and not rec.get("reason"):
            if not rec.get("moved"):
                return                                   # idle (zero command): nothing to record
            if self.t < self._next - 1e-9:
                return
            self._next = self.t + self.sample_s
        pose = None if self.pose_of is None or self.pose_of() is None else self.pose_of().as_dict()
        self._write({"t": round(self.t, 4), **rec, **({"pose": pose} if op == "step" else {})})

    def note(self, kind: str, **data) -> None:
        self._write({"t": round(self.t, 4), "op": kind, **data})

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None
