"""The GPU lock: refused at once when held, the holder named, and kept by a server that outlives the runner."""
import json
import subprocess
import sys

import pytest

from mapnav_runner import gpu


def test_hold_refuses_when_held_and_names_the_holder(tmp_path):
    lock = tmp_path / "gpu.lock"
    with gpu.Hold(lock, {"run_id": "r1", "design": "hm_rd", "what": "episode"}, log=lambda s: None) as first:
        assert json.loads(gpu.record_path(lock).read_text())["run_id"] == "r1"
        with pytest.raises(gpu.GpuBusy, match='"run_id": "r1"'):
            with gpu.Hold(lock, {"run_id": "r2"}, wait_s=0.0, log=lambda s: None):
                pass
        assert gpu.status(lock)["free"] is False and first.fd is not None
    assert gpu.status(lock)["free"] is True and not gpu.record_path(lock).exists()


def test_a_server_that_inherits_the_descriptor_keeps_the_lock(tmp_path):
    lock = tmp_path / "gpu.lock"
    hold = gpu.Hold(lock, {"run_id": "r1"}, log=lambda s: None).__enter__()
    child = subprocess.Popen([sys.executable, "-c", "import sys, time; sys.stdin.read()"], stdin=subprocess.PIPE,
                             pass_fds=(hold.fd,))
    try:
        hold.add_server(child.pid)
        hold.__exit__(None, None, None)              # the runner lets go (or dies): the server still holds it
        assert gpu.status(lock)["free"] is False
        assert gpu.status(lock)["holder"]["server_pids"] == [child.pid]   # the record names the live holder
    finally:
        child.communicate(b"")
    assert gpu.status(lock)["free"] is True


def test_one_slot_is_the_old_lock_and_a_flock_user_still_holds_it(tmp_path):
    """gpu_slots 1 (the default): the semaphore is the single lock file of before, its record unchanged, and a
    process holding that file (``flock <lock> ...``, a server that took it itself) keeps every runner out."""
    from mapnav_eval.sim.gpu import try_lock
    lock = tmp_path / "gpu.lock"
    assert gpu.slot_paths(lock) == [lock]
    with gpu.Semaphore(lock, {"run_id": "r1"}, log=lambda s: None) as hold:
        assert hold.path == lock and "slot" not in json.loads(gpu.record_path(lock).read_text())
    fd = try_lock(lock)                                  # an outside user of the old lock file
    try:
        with pytest.raises(gpu.GpuBusy, match=f"the GPU lock {lock} is held"):
            with gpu.Semaphore(lock, {"run_id": "r2"}, log=lambda s: None):
                pass
    finally:
        import os
        os.close(fd)


def test_two_slots_let_two_servers_share_the_gpu_and_refuse_a_third(tmp_path):
    lock = tmp_path / "gpu.lock"
    first = gpu.Semaphore(lock, {"run_id": "r1"}, slots=2, log=lambda s: None)
    second = gpu.Semaphore(lock, {"run_id": "r2"}, slots=2, log=lambda s: None)
    a, b = first.__enter__(), second.__enter__()
    try:
        assert (a.path, b.path) == (lock, tmp_path / "gpu.lock.slot1")
        assert json.loads(gpu.record_path(b.path).read_text())["slot"] == 1
        assert a.env()["MAPNAV_GPU_LOCK"] == str(lock) and b.env()["MAPNAV_GPU_LOCK"] == str(b.path)
        with pytest.raises(gpu.GpuBusy, match=r"all 2 GPU slots are held: .*\"run_id\": \"r1\".*\"run_id\": \"r2\""):
            with gpu.Semaphore(lock, {"run_id": "r3"}, slots=2, log=lambda s: None):
                pass
        shown = gpu.status(lock, 2)
        assert shown["free"] is False and shown["free_slots"] == 0 and len(shown["slots"]) == 2
    finally:
        second.__exit__(None, None, None)
    with gpu.Semaphore(lock, {"run_id": "r3"}, slots=2, log=lambda s: None) as c:   # a slot is free again
        assert c.path == tmp_path / "gpu.lock.slot1"
    first.__exit__(None, None, None)
    assert gpu.status(lock, 2)["free_slots"] == 2


@pytest.mark.parametrize("slots", [0, -1, 1.5, True, "2"])
def test_a_slot_count_that_is_not_a_whole_number_from_one_is_refused(slots):
    with pytest.raises(ValueError, match=f"gpu_slots must be a whole number from 1, not {slots!r}"):
        gpu.slot_paths("/tmp/x.lock", slots)


def test_a_whole_gpu_job_takes_every_slot_and_is_the_old_hold_at_one_slot(tmp_path):
    """``whole_gpu``: one slot is the single ``Hold`` of before; with more, every slot, all or none (a partial set is
    released before it refuses), its descriptor and record those of slot 0, the lock its server checks."""
    lock = tmp_path / "gpu.lock"
    assert type(gpu.whole_gpu(lock, {"run_id": "t"}, log=lambda s: None)) is gpu.Hold
    episode = gpu.Semaphore(lock, {"run_id": "ep"}, slots=2, log=lambda s: None)
    held = episode.__enter__()                               # an episode on slot 0
    try:
        with pytest.raises(gpu.GpuBusy, match=r"^the whole GPU \(all 2 slots\): .*\"run_id\": \"ep\""):
            with gpu.whole_gpu(lock, {"run_id": "trial"}, slots=2, log=lambda s: None):
                pass
        assert gpu.status(lock, 2)["free_slots"] == 1        # slot 1, taken on the way, was given back
    finally:
        episode.__exit__(None, None, None)
    assert held.path == lock
    with gpu.whole_gpu(lock, {"run_id": "trial"}, slots=2, log=lambda s: None) as whole:
        assert whole.env()["MAPNAV_GPU_LOCK"] == str(lock) and whole.fd is not None
        assert gpu.status(lock, 2)["free_slots"] == 0
        with pytest.raises(gpu.GpuBusy, match="all 2 GPU slots are held"):
            with gpu.Semaphore(lock, {"run_id": "ep2"}, slots=2, log=lambda s: None):
                pass
    assert gpu.status(lock, 2)["free_slots"] == 2


def test_a_whole_gpu_job_is_served_between_back_to_back_episodes(tmp_path):
    """Two streams of episodes (0.4 s each, 0.04 s between them, as a stream plans its next) keep the slots busy and
    rarely both free at one instant: the whole-GPU job keeps each slot it takes (in index order) and gets the GPU
    soon after each slot's episode ends, instead of starving."""
    import threading
    import time
    lock, stop = tmp_path / "gpu.lock", threading.Event()

    def stream():
        while not stop.is_set():
            try:
                with gpu.Semaphore(lock, {"run_id": "ep"}, slots=2, wait_s=None, poll_s=0.05, log=lambda s: None):
                    time.sleep(0.4)
            except gpu.GpuBusy:
                pass
            time.sleep(0.04)
    threads = [threading.Thread(target=stream, daemon=True) for _ in range(2)]
    for t in threads:              # half an episode apart: the two slots are never free at one instant
        t.start()
        time.sleep(0.2)
    time.sleep(0.3)
    try:
        t0 = time.monotonic()
        with gpu.whole_gpu(lock, {"run_id": "trial"}, slots=2, wait_s=10.0, log=lambda s: None):
            assert gpu.status(lock, 2)["free_slots"] == 0
        assert time.monotonic() - t0 < 4.0
    finally:
        stop.set()
        for t in threads:
            t.join(5)
