"""A failed call's reply to a caller without the eval token names no path and holds no traceback (round 3 T23,
``sim.public.error_reply``): the method, and an oracle row's relay, get ``public.ERROR_REPLY``'s keys alone, the message
only of a public error (the token rules', an ended episode's, the caller's own request refused), every word in it
with a slash marked out, and a spawn failure's public form. The caller with the eval token gets the full reply (the
message, ``info``, the traceback) and the server's log holds it for every failed call, whoever called.

The errors are made to name what stays on the evaluation side: a stage's file, a prim of the stage, a true pose, the
spawn plan. ``serve`` runs on a daemon thread with a stand-in simulator whose calls raise them (as in
test_server_accept: its SIGTERM handler is the main thread's, so ``signal.signal`` is a no-op here); a real kinematic
server shows the same of its own traceback (the harness's source files). Every wait has a deadline. CPU only."""
import json
import signal
import socket
import sys
import threading
import time

import pytest

from mapnav_eval.episode_end import EpisodeEnded, SpawnDrift, SpawnFailed
from mapnav_eval.sim import public, rpc
from mapnav_eval.sim.capabilities import SimRefusal
from mapnav_eval.sim.server import serve

EVAL = "eval-token-" + "e" * 20
ORACLE = "oracle-token-" + "o" * 20
DEADLINE_S = 10.0

STAGE = "/data/stages/ctr_secret/stage_ctr_secret.usd"           # a stage's file
PRIM = "/World/ctr_secret/Doors/door_g1rhix"                     # a prim of the stage
WINDOWS = r"C:\stages\ctr_secret\stage.usd"                      # the same, on another system
URL = "omniverse://nucleus.example/ctr_secret/stage.usd"         # and served
TRUE = {"x": 12.3456, "y": -7.6543, "yaw_deg": 91.25}            # a true pose
SECRETS = ("ctr_secret", "g1rhix", "12.3456", "7.6543", "nucleus", "Traceback", 'File "', "candidates")
WITHHELD = public.ERROR_WITHHELD.split("{method}")


def _strings(obj):
    """Every string of a JSON value, its keys too."""
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield str(k)
            yield from _strings(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _strings(v)


def _assert_public(reply: dict) -> None:
    """``reply`` is an allow-listed one: its keys are ``ERROR_REPLY``'s, no string in it holds a slash, a backslash, a
    traceback or a word of the evaluation side."""
    assert list(reply) == list(public.ERROR_REPLY) and reply["ok"] is False
    for text in _strings(reply):
        assert "/" not in text and "\\" not in text, f"a path in the public reply: {text!r}"
        for secret in SECRETS:
            assert secret not in text, f"{secret!r} in the public reply: {text!r}"


def _spawn_info():
    return {"stage": STAGE, "candidates": [{"z": 0.5, "prim": PRIM}], "rule": "the highest standable surface",
            "z_given": False, "details": {"n": 1}, "verification": {"ok": False, "overlaps": [PRIM]}}


# ------------------------------------------------------------------------------------------------- the reply itself
WITHHELD_CASES = [
    ("walk", RuntimeError(f"stage {STAGE} could not be stepped: {PRIM} has no collider")),
    ("sim_time", KeyError(STAGE)),
    ("follower_info", ValueError(f"no follower at {WINDOWS} nor {URL}")),
    ("odometry", PermissionError(13, "Permission denied", STAGE)),             # the system's, naming a file
    ("open_door", SimRefusal("SIM-DOOR", f"no prim {PRIM} on the stage", "the door list is not this stage's")),
    ("capture_views", SimRefusal("SENSOR-BACKEND", f"backend 'isaac51' at {STAGE} gives no depth", "use another")),
    ("turn", type("TokenLike", (PermissionError,), {})("a subclass is not the token rules' own")),
]


@pytest.mark.parametrize("method,exc", WITHHELD_CASES, ids=[m for m, _ in WITHHELD_CASES])
def test_an_error_from_inside_the_simulator_is_withheld_whatever_it_names(method, exc):
    reply = public.error_reply(exc, method)
    _assert_public(reply)
    assert reply["type"] == type(exc).__name__ and reply["end_reason"] is None
    assert reply["episode_ended"] is None and reply["spawn_failed"] is None
    told = reply["error"]
    assert all(part in told for part in WITHHELD) and repr(method) in told
    if isinstance(exc, SimRefusal):                         # a refusal keeps its code, never its words
        assert told == f"SimRefusal: {exc.code}: " + public.ERROR_WITHHELD.format(method=repr(method))
    else:
        assert told == f"{type(exc).__name__}: " + public.ERROR_WITHHELD.format(method=repr(method))


@pytest.mark.parametrize("exc,kept", [
    (PermissionError("eval-side method without the eval token"), "eval-side method without the eval token"),
    (PermissionError("oracle method without an enabled oracle channel"), "oracle method without an enabled oracle"),
    (PermissionError("shutdown needs the eval token"), "shutdown needs the eval token"),
    (SimRefusal("SENSOR-PRIVILEGE", "channel 'depth_gt' is eval-privileged: it never crosses the simulator socket",
                "do not read it"), "SENSOR-PRIVILEGE: channel 'depth_gt' is eval-privileged"),
    (SimRefusal("SENSOR-CHANNEL", "the rig has no channel 'seg'", "read one of ['front_b000']"),
     "SENSOR-CHANNEL: the rig has no channel 'seg'. Fix: read one of ['front_b000']"),
])
def test_a_public_error_keeps_its_message(exc, kept):
    reply = public.error_reply(exc, "read_channels")
    _assert_public(reply)
    assert reply["error"] == f"{type(exc).__name__}: {exc}" and kept in reply["error"]


def test_a_path_in_a_public_message_is_marked_out():
    exc = SimRefusal("SENSOR-CHANNEL", f"the rig has no channel {STAGE!r}", f"read one of {[PRIM, WINDOWS, URL]}")
    reply = public.error_reply(exc, "read_channels")
    _assert_public(reply)
    assert reply["error"].count(public.PATH_MARK) == 4 and reply["error"].startswith("SimRefusal: SENSOR-CHANNEL: ")
    assert public.scrub_paths(f"a {STAGE} b {PRIM}, c {WINDOWS} d {URL} e ~/x f m/s") == \
        "a <path> b <path> c <path> d <path> e <path> f <path>"
    assert public.scrub_paths("no path here: walk 2.5 m") == "no path here: walk 2.5 m"
    withheld = public.error_reply(RuntimeError("x"), "walk/../../etc")   # the caller's own words, if a path
    _assert_public(withheld)
    assert "'<path>'" in withheld["error"]


def test_an_ended_episode_keeps_its_end_and_only_its_public_info():
    exc = EpisodeEnded("out_of_area", 1, {"t": 3.5, "during": "turn", "true": TRUE, "stage": STAGE},
                       msg="the episode ended: out of the area")
    reply = public.error_reply(exc, "turn")
    _assert_public(reply)
    assert reply["end_reason"] == "out_of_area" and reply["type"] == "EpisodeEnded"
    assert reply["episode_ended"] == {"end_reason": "out_of_area", "rescues": 1,
                                      "info": {"t": 3.5, "during": "turn", "rescues": 1},
                                      "msg": "the episode ended: out of the area"}
    back = EpisodeEnded.from_dict(reply["episode_ended"])                  # what the client raises from it
    assert (back.end_reason, back.rescues, back.info["t"], str(back)) == ("out_of_area", 1, 3.5, str(exc))


@pytest.mark.parametrize("kind", [SpawnFailed, SpawnDrift])
def test_a_spawn_failure_is_its_public_form_raised_either_way(kind):
    exc = kind(f"no standable surface under the start on {STAGE}", _spawn_info())
    first = public.error_reply(exc, "reset")
    _assert_public(first)
    assert first["type"] == "SpawnFailed" and first["spawn_failed"] == public.spawn_failed(exc).as_dict()
    assert first["spawn_failed"]["drift"] is False and first["error"] == "SpawnFailed: " + public.SPAWN_FAILED_MSG
    public_one = public.spawn_failed(exc)                     # the form ``handle``'s reset raises: kept, key by key
    public_one.info["spawn"]["stage"] = STAGE                 # ... a key added to it is never passed on
    again = public.error_reply(public_one, "reset")
    _assert_public(again)
    assert again == first
    back = SpawnFailed.from_dict(again["spawn_failed"])
    assert type(back) is SpawnFailed and back.msg == public.SPAWN_FAILED_MSG and back.info["spawn"]["ok"] is False


# ------------------------------------------------------------------------------------------------- through the server
class _Sim:
    """A simulator whose calls raise what names the evaluation side (``handle`` dispatches to them)."""

    def __init__(self):
        self.session_meta = {}

    def walk(self, distance_m):
        raise WITHHELD_CASES[0][1]

    def sim_time(self):
        raise KeyError(STAGE)

    def open_door(self):
        raise SimRefusal("SIM-DOOR", f"no prim {PRIM} on the stage", "the door list is not this stage's")

    def turn(self, delta_yaw_deg):
        raise EpisodeEnded("out_of_area", 1, {"t": 3.5, "during": "turn", "true": TRUE}, msg="the episode ended")

    def reset(self, start, seed, run_id=None, run_meta=None):
        raise SpawnFailed(f"no standable surface under the start on {STAGE}", _spawn_info())

    def read_channels(self, channels):
        raise SimRefusal("SENSOR-CHANNEL", f"the rig has no channel {channels[0]!r}", "read one of ['front_b000']")

    def _eval_truth(self):
        raise RuntimeError(f"the truth of {STAGE} is gone")


CALLS = [("walk", {"distance_m": 1.0}), ("sim_time", {}), ("open_door", {}), ("turn", {"delta_yaw_deg": 10.0}),
         ("reset", {"start": {"x": 0.0, "y": 0.0, "yaw_deg": 0.0}, "seed": 1}),
         ("read_channels", {"channels": [PRIM]}), ("no_such_call", {}), ("eval_truth", {}), ("oracle_true_pose", {}),
         ("shutdown", {})]


def _client(path) -> socket.socket:
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(DEADLINE_S)
    sock.connect(path)
    return sock


def _ask(sock, method, args, **tokens):
    rpc.send(sock, {"method": method, "args": args, **tokens})
    return rpc.recv(sock)


def test_through_the_server_no_tokenless_reply_names_a_path_and_the_eval_side_keeps_everything(tmp_path, monkeypatch,
                                                                                             capsys):
    monkeypatch.setattr(signal, "signal", lambda *_args: None)
    path, ready = str(tmp_path / "s.sock"), tmp_path / "ready.json"
    ended, failed = threading.Event(), []

    def run():
        try:
            serve(_Sim(), path, EVAL, ORACLE, ready_file=str(ready))
        except BaseException as exc:  # noqa: BLE001 - shown by the assertion below
            failed.append(exc)
        finally:
            ended.set()

    threading.Thread(target=run, daemon=True).start()
    until = time.monotonic() + DEADLINE_S
    while not ready.exists() and time.monotonic() < until:
        time.sleep(0.02)
    assert ready.exists(), failed
    method, oracle, full = {}, {}, {}
    sock = _client(path)
    try:
        for m, args in CALLS:
            method[m] = _ask(sock, m, args)                                   # the method: no token
            oracle[m] = _ask(sock, m, args, oracle_token=ORACLE)              # an oracle row's relay
        for m, args in CALLS[:-1]:
            full[m] = _ask(sock, m, args, eval_token=EVAL)                    # the evaluation side
        assert _ask(sock, "shutdown", {}, eval_token=EVAL) == {"ok": True, "result": "bye"}
        assert ended.wait(DEADLINE_S), "the server did not end after its shutdown"
        assert not failed, failed
    finally:
        sock.close()
        if not ended.is_set():
            try:
                rescue = _client(path)
                _ask(rescue, "shutdown", {}, eval_token=EVAL)
                rescue.close()
            except OSError:
                pass
            ended.wait(DEADLINE_S)
    for replies in (method, oracle):
        assert set(replies) == {m for m, _ in CALLS}
        for m, reply in replies.items():
            _assert_public(reply)
    assert method["walk"]["error"] == "RuntimeError: " + public.ERROR_WITHHELD.format(method="'walk'")
    assert method["open_door"]["error"].startswith("SimRefusal: SIM-DOOR: the simulator could not answer")
    assert method["no_such_call"]["error"] == "ValueError: " + public.ERROR_WITHHELD.format(method="'no_such_call'")
    assert method["eval_truth"]["error"] == "PermissionError: eval-side method without the eval token"
    assert method["oracle_true_pose"]["error"] == "PermissionError: oracle method without an enabled oracle channel"
    assert method["shutdown"]["error"] == "PermissionError: shutdown needs the eval token"
    assert method["read_channels"]["error"] == ("SimRefusal: SENSOR-CHANNEL: the rig has no channel '<path>'. Fix: "
                                                "read one of ['front_b000']")
    assert method["turn"]["episode_ended"]["info"] == {"t": 3.5, "during": "turn", "rescues": 1}
    assert method["reset"]["spawn_failed"]["msg"] == public.SPAWN_FAILED_MSG
    # the evaluation side: the full reply (the reset's failure is the public one already: ``handle`` made it so)
    for m in ("walk", "sim_time", "open_door", "turn", "no_such_call", "eval_truth"):
        reply = full[m]
        assert set(reply) == set(public.ERROR_REPLY) | {"info", "trace"}
        assert "Traceback (most recent call last)" in reply["trace"] and 'File "' in reply["trace"]
    assert STAGE in full["walk"]["error"] and PRIM in full["open_door"]["error"]
    assert STAGE in full["eval_truth"]["error"] and full["turn"]["info"]["true"] == TRUE
    # the server's log: every failed call, whoever called, in full
    log = capsys.readouterr().err
    heads = [json.loads(line.split(" ", 1)[1]) for line in log.splitlines()
             if line.startswith(public.ERROR_LOG_PREFIX)]
    n_failed = sum(not r["ok"] for d in (method, oracle, full) for r in d.values())
    assert len(heads) == n_failed == 3 * len(CALLS) - 1
    assert log.count("Traceback (most recent call last)") == n_failed
    walks = [h for h in heads if h["method"] == "walk"]
    assert len(walks) == 3 and all(STAGE in h["error"] and "trace" not in h for h in walks)
    assert any(h["method"] == "turn" and h["info"]["true"] == TRUE for h in heads)


def test_a_real_kinematic_server_withholds_its_traceback_from_the_method_and_logs_it(tmp_path):
    from mapnav_eval.sim import SimError, launch_server
    starts = tmp_path / "starts.json"
    starts.write_text(json.dumps({"s0": {"x": 0.0, "y": 0.0, "yaw_deg": 0.0}}))
    log = tmp_path / "server.log"
    h = launch_server(["--backend", "kinematic", "--start-table", str(starts), "--runs-root", str(tmp_path / "runs")],
                      python=sys.executable, gpu_lock=None, log_path=str(log), ready_timeout_s=120)
    try:
        c = h.client()
        with pytest.raises(SimError) as told:                     # a walk before the reset: inside the simulator
            c._c.call("walk", distance_m=1.0)
        assert str(told.value) == "RuntimeError: " + public.ERROR_WITHHELD.format(method="'walk'")
        sock = _client(h.socket_path)
        try:
            method = _ask(sock, "walk", {"distance_m": 1.0})
            full = _ask(sock, "walk", {"distance_m": 1.0}, eval_token=h.eval_token)
        finally:
            sock.close()
        c.close()
    finally:
        assert h.stop(60) == 0
    _assert_public(method)
    assert full["error"] == "RuntimeError: call reset(start, seed) first"
    assert 'File "' in full["trace"] and "/" in full["trace"] and "backend_sim.py" in full["trace"]   # the control
    kept = log.read_text()
    heads = [json.loads(line.split(" ", 1)[1]) for line in kept.splitlines()
             if line.startswith(public.ERROR_LOG_PREFIX)]
    assert [(h["method"], h["error"]) for h in heads] == [("walk", "RuntimeError: call reset(start, seed) first")] * 3
    assert kept.count("Traceback (most recent call last)") == 3 and "backend_sim.py" in kept     # whole, uncut
