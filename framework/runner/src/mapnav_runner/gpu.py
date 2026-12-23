"""The GPU lock as the runner uses it (the lock itself is the harness's: ``mapnav_eval.sim.gpu``), as a counting
semaphore.

The runner takes a slot BEFORE the simulator server starts (``Semaphore``: waiting in the queue is never counted as
start-up), refuses at once when every slot is held (exit status ``exits.EXIT_BUSY``) or waits for one with
``--wait-gpu``, saying who holds them, and hands the slot's locked descriptor to the server it starts, so the server
holds the same slot for its whole life, also if the runner dies first.

A slot is one harness lock file (``Hold``): slot 0 is the machine profile's lock file itself (``Machine.lock_path``;
default the harness's ``GPU_LOCK``), slot k is ``<lock>.slot<k>`` (``slot_paths``). The machine profile's
``gpu_slots`` (default 1) says how many servers may share the GPU. With one slot this is exactly the single lock of
before, and every other user of the lock file (``flock <lock> ...``, a server that takes the lock itself, the remote
host) holds slot 0 as it always did. With more slots, a user that needs the whole GPU takes every slot
(``whole_gpu``: the runner's Isaac trial, followers and scenes commands); an outside ``flock <lock>`` user still holds
slot 0 only, so episodes keep starting on the other slots beside it. ``python -m mapnav_runner gpu`` shows who holds
them (``status``).
"""
from __future__ import annotations

from pathlib import Path
import time
from typing import Callable, Dict, List, Optional

from mapnav_eval.sim import gpu as _harness_gpu
from mapnav_eval.sim.gpu import GpuBusy, default_lock, describe, record_path  # noqa: F401


class Hold(_harness_gpu.Hold):
    """The harness's GPU lock for one episode, recorded as the runner's."""
    role = "mapnav_runner"


def check_slots(slots) -> int:
    """``slots`` as a whole number from 1; ValueError otherwise (the machine profile's ``gpu_slots``)."""
    if isinstance(slots, bool) or not isinstance(slots, int) or slots < 1:
        raise ValueError(f"gpu_slots must be a whole number from 1, not {slots!r}")
    return slots


def slot_paths(path: Path, slots: int = 1) -> List[Path]:
    """The lock files of ``slots`` slots: the lock file itself, then ``<lock>.slot1`` ... ``<lock>.slot<n-1>``."""
    path = Path(path)
    return [path] + [path.with_name(f"{path.name}.slot{k}") for k in range(1, check_slots(slots))]


def _wait_for(take: Callable[[], Optional[object]], busy: Callable[[], str], *, what: str, wait_s: Optional[float],
              poll_s: float, report_every_s: float, log: Callable[[str], None]):
    """(what ``take`` gave, the seconds waited): ``take`` again every ``poll_s`` until it gives something; ``wait_s``
    0 refuses at once (``GpuBusy``, ``busy()``), None waits as long as it takes, saying who holds it now and then."""
    t0, last = time.monotonic(), None
    while (got := take()) is None:
        now = time.monotonic()
        if wait_s is not None and now - t0 >= wait_s:
            raise GpuBusy(busy())
        if last is None or now - last >= report_every_s:
            log(f"waiting for {what}: {busy()}")
            last = now
        time.sleep(poll_s)
    return got, time.monotonic() - t0


def _busy(paths: List[Path]) -> str:
    """Who holds each slot, in one line."""
    if len(paths) == 1:
        return f"the GPU lock {paths[0]} is {describe(paths[0])}"
    return f"all {len(paths)} GPU slots are held: " + "; ".join(f"{p} {describe(p)}" for p in paths)


class Semaphore:
    """One of ``slots`` GPU slots for one episode. ``wait_s`` 0: refuse at once when every slot is held (``GpuBusy``,
    naming each holder); None: wait as long as it takes. Entering returns the slot's ``Hold``, which the server
    launch takes as its ``gpu_lock`` (its descriptor, its ``env()``)."""

    def __init__(self, path: Path, info: Dict, *, slots: int = 1, wait_s: Optional[float] = 0.0, poll_s: float = 1.0,
                 report_every_s: float = 60.0, log: Callable[[str], None] = print):
        self.paths = slot_paths(path, slots)
        self.info, self.wait_s, self.poll_s, self.report_every_s, self.log = dict(info), wait_s, poll_s, \
            report_every_s, log
        self.hold: Optional[Hold] = None

    def _try(self) -> Optional[Hold]:
        for k, path in enumerate(self.paths):
            info = self.info if len(self.paths) == 1 else {**self.info, "slot": k, "slots": len(self.paths)}
            hold = Hold(path, info, wait_s=0.0, log=lambda line: None)
            try:
                return hold.__enter__()
            except GpuBusy:
                continue
        return None

    def busy(self) -> str:
        """Who holds each slot, in one line."""
        return _busy(self.paths)

    def __enter__(self) -> Hold:
        hold, hold.waited_s = _wait_for(self._try, self.busy, what="a GPU slot", wait_s=self.wait_s,
                                        poll_s=self.poll_s, report_every_s=self.report_every_s, log=self.log)
        self.hold = hold
        return hold

    def __exit__(self, *exc) -> None:
        if self.hold is not None:
            self.hold.__exit__(None, None, None)
            self.hold = None


# A whole-GPU job polls for its next slot this often: a slot is free only between two episodes of a stream, so a slow
# poll would miss it (a non-blocking flock attempt costs microseconds).
WHOLE_GPU_POLL_S = 0.05


class WholeGpu:
    """Every GPU slot, for a job that needs the whole GPU (an Isaac trial, the follower and scene tools), with a
    ``Hold``'s surface (``fd``, ``env()``, ``add_server``, ``waited_s``, ``record``) on slot 0, the lock its server
    checks. The slots are taken in index order and each one taken is KEPT while the job waits for the next: an episode
    holds one slot and never waits while holding it, and every multi-slot taker goes in index order, so nothing
    deadlocks, and the job is served once each slot's current episode ends (releasing a partial set before each try
    let back-to-back episodes starve it for ever). A job that gives up (``wait_s``) releases what it took."""

    def __init__(self, path: Path, info: Dict, *, slots: int, wait_s: Optional[float] = 0.0,
                 poll_s: float = WHOLE_GPU_POLL_S, report_every_s: float = 60.0, log: Callable[[str], None] = print):
        self.paths = slot_paths(path, slots)
        self.path, self.info, self.wait_s, self.poll_s, self.report_every_s, self.log = self.paths[0], dict(info), \
            wait_s, poll_s, report_every_s, log
        self.holds: List[Hold] = []
        self.waited_s = 0.0

    def _try(self) -> Optional[List[Hold]]:
        """The next slots in index order, kept as they are taken (``self._taken``); all of them once the last is free,
        else None."""
        for k in range(len(self._taken), len(self.paths)):
            try:
                info = {**self.info, "slot": k, "slots": len(self.paths), "whole_gpu": True}
                self._taken.append(Hold(self.paths[k], info, wait_s=0.0, log=lambda line: None).__enter__())
            except GpuBusy:
                return None
        return list(self._taken)

    def _release_taken(self) -> None:
        for hold in reversed(self._taken):
            hold.__exit__(None, None, None)
        self._taken = []

    def __enter__(self) -> "WholeGpu":
        self._taken: List[Hold] = []
        try:
            self.holds, self.waited_s = _wait_for(
                self._try, lambda: f"the whole GPU (all {len(self.paths)} slots): " + "; ".join(
                    f"{p} {describe(p)}" for p in self.paths), what="the whole GPU", wait_s=self.wait_s,
                poll_s=self.poll_s, report_every_s=self.report_every_s, log=self.log)
        except BaseException:
            self._release_taken()
            raise
        self._taken = []
        return self

    @property
    def fd(self) -> Optional[int]:
        return self.holds[0].fd if self.holds else None

    @property
    def record(self) -> Dict:
        return self.holds[0].record if self.holds else {}

    def env(self) -> Dict[str, str]:
        if not self.holds:
            raise RuntimeError("the GPU lock is not held (enter the WholeGpu first)")
        return self.holds[0].env()

    def add_server(self, pid: int) -> None:
        for hold in self.holds:
            hold.add_server(pid)

    def __exit__(self, *exc) -> None:
        for hold in reversed(self.holds):
            hold.__exit__(None, None, None)
        self.holds = []


def whole_gpu(path: Path, info: Dict, *, slots: int = 1, wait_s: Optional[float] = 0.0,
              log: Callable[[str], None] = print):
    """The lock a whole-GPU job takes: with one slot the single ``Hold`` of before (its bytes unchanged), with more
    every slot (``WholeGpu``)."""
    if check_slots(slots) == 1:
        return Hold(path, info, wait_s=wait_s, log=log)
    return WholeGpu(path, info, slots=slots, wait_s=wait_s, log=log)


def status(path: Path, slots: int = 1) -> dict:
    """Whether the lock is free and who holds it (the harness's ``status``); with several slots, {"slots": [each]}."""
    paths = slot_paths(path, slots)
    if len(paths) == 1:
        return _harness_gpu.status(paths[0])
    each = [_harness_gpu.status(p) for p in paths]
    return {"lock": str(paths[0]), "free": any(s["free"] for s in each), "free_slots": sum(s["free"] for s in each),
            "slots": each}


__all__ = ["GpuBusy", "Hold", "Semaphore", "WholeGpu", "check_slots", "default_lock", "record_path", "slot_paths",
           "status", "whole_gpu"]
