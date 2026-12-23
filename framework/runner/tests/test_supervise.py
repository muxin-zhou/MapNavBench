"""The supervisor: the live init gate stops a failed method at once, the watchdog, pending model calls, setting K."""
import json
import time

from mapnav_runner import supervise as sv

EDGES = [["a", "b"], ["b", "c"], ["c", "d"], ["d", "e"]]
# The level's node table: a to e 10 m apart on a line and five nodes far off, so the start check allows two of the ten;
# the settled true start is 2 m from b and 8 m from c, those two.
NODES_WORLD = {"edges": EDGES, "nodes": {**{n: {"x": 10.0 * i, "y": 0.0} for i, n in enumerate("abcde")},
                                         **{f"far{i}": {"x": 1000.0 + 10.0 * i, "y": 0.0} for i in range(5)}}}
START = (12.0, 0.0)


class FakeProc:
    def __init__(self, exits_after=None, on_poll=None):
        self.returncode, self.polls, self.exits_after, self.on_poll = None, 0, exits_after, on_poll

    def poll(self):
        self.polls += 1
        if self.on_poll:
            self.on_poll(self.polls)
        if self.exits_after is not None and self.polls >= self.exits_after:
            self.returncode = 0
        return self.returncode


def _write(path, *events):
    with path.open("a") as f:
        for e in events:
            f.write(json.dumps(e) + "\n")


def _decision(region):
    return {"kind": "stop_decision", "seq": 1, "data": {"decision": {"localize": [{"region": region, "rank": 1}]}}}


def _bounded_sleep(polls=2000):
    count = [0]

    def sleep(_):
        count[0] += 1
        assert count[0] < polls, "the supervisor never stopped polling"
    return sleep


def _run(tmp_path, proc, *, gate_on=(START, NODES_WORLD), pending=(), clock=None, stall_s=900.0, timer=time.monotonic,
         started=None):
    method = tmp_path / "method"
    method.mkdir(exist_ok=True)
    stopped = []
    out = sv.supervise(proc, method / "events.jsonl", method, gate_on=gate_on, pending_kinds=pending,
                       model_timeout_s=1500.0, wall_s=1e6, stall_s=stall_s,
                       started=time.monotonic() if started is None else started, truth=tmp_path,
                       stop=lambda p: stopped.append(p) or setattr(p, "returncode", -2),
                       clock=clock or time.time, timer=timer, sleep=_bounded_sleep())
    return out, stopped


def test_the_gate_records_when_it_was_detected_on_the_timer(tmp_path):
    """detected_wall_s: the timer's reading at the gate minus ``started`` (the timer the runner started, never the
    clock)."""
    (tmp_path / "method").mkdir()
    _write(tmp_path / "method" / "events.jsonl", {"kind": "trip_start"}, _decision("e"))
    readings = iter([50.0, 57.5])                    # the wall limit's deadline, then the gate
    (gate, _, _), stopped = _run(tmp_path, FakeProc(), timer=lambda: next(readings), started=40.0)
    assert gate["detected_wall_s"] == 17.5 and stopped


def test_a_failed_gate_stops_the_method_at_once(tmp_path):
    (tmp_path / "method").mkdir()
    _write(tmp_path / "method" / "events.jsonl", {"kind": "trip_start"}, _decision("e"))
    (gate, watchdog, wall), stopped = _run(tmp_path, FakeProc())
    assert gate["pass"] is False and gate["hops"] == 3 and stopped and watchdog is None and wall is False
    assert json.loads((tmp_path / "init_gate.json").read_text())["predicted_node"] == "e"


def test_a_passed_gate_lets_the_method_finish(tmp_path):
    (tmp_path / "method").mkdir()
    _write(tmp_path / "method" / "events.jsonl", _decision("c"))
    (gate, watchdog, _), stopped = _run(tmp_path, FakeProc(exits_after=5))
    assert gate["pass"] is True and gate["hops"] == 1 and not stopped and watchdog is None


def test_events_written_as_the_method_ends_still_count(tmp_path):
    (tmp_path / "method").mkdir()
    events = tmp_path / "method" / "events.jsonl"
    proc = FakeProc(exits_after=1, on_poll=lambda n: _write(events, _decision("b")))
    (gate, _, _), _ = _run(tmp_path, proc)
    assert gate["pass"] is True


def _point(seq, fx, fy):
    """A counted localization of mapnav.events/1 with a map point and no node (P24)."""
    return {"schema_version": "mapnav.events/1", "seq": seq, "kind": "localization",
            "data": {"source": "localize", "counted": True, "node": None, "facing": None, "hypotheses": None,
                     "trigger": "start", "loc_index": 0, "t_s": 0.0, "fallback": None, "map_point": [fx, fy]}}


def test_a_map_point_gate_is_judged_live_by_the_ground_share_rule(tmp_path):
    """P24 live: the first localization's map point, placed through the level's warp (here 1 m per px over a 100 m
    walkway on y = 0), passes within the radius holding the share of G* around the settled start (10 m around (50, 0)),
    on a level with no node table; beyond it the method is stopped at once."""
    from test_gate_scoring import LINE_JUDGE
    (tmp_path / "method").mkdir()
    _write(tmp_path / "method" / "events.jsonl", {"kind": "trip_start"}, _point(1, 0.56, 1.0))
    (gate, _, _), stopped = _run(tmp_path, FakeProc(exits_after=5), gate_on=((50.0, 0.0), None, LINE_JUDGE))
    assert (gate["rule"], gate["pass"], gate["predicted_m"], gate["r_m"]) == ("ground_share", True, 6.0, 10.0)
    assert not stopped
    (tmp_path / "method" / "events.jsonl").unlink()
    _write(tmp_path / "method" / "events.jsonl", {"kind": "trip_start"}, _point(1, 0.75, 1.0))
    (gate, _, _), stopped = _run(tmp_path, FakeProc(), gate_on=((50.0, 0.0), None, LINE_JUDGE))
    assert gate["pass"] is False and gate["predicted_m"] == 25.0 and stopped
    assert json.loads((tmp_path / "init_gate.json").read_text())["map_point"] == [0.75, 1.0]


def test_an_unjudged_gate_never_stops_the_method(tmp_path):
    """P24 review: a node with no point on a level with no node table is unjudged, and the method goes on."""
    (tmp_path / "method").mkdir()
    _write(tmp_path / "method" / "events.jsonl", {"kind": "trip_start"}, _decision("e"))
    (gate, _, _), stopped = _run(tmp_path, FakeProc(exits_after=5), gate_on=(START, None))
    assert gate["pass"] is None and gate["status"] == "unjudged" and not stopped


def test_setting_k_judges_no_live_gate(tmp_path):
    (tmp_path / "method").mkdir()
    _write(tmp_path / "method" / "events.jsonl", _decision("e"))
    (gate, _, _), stopped = _run(tmp_path, FakeProc(exits_after=3), gate_on=None)
    assert gate is None and not stopped and not (tmp_path / "init_gate.json").exists()


def _clock(step):
    t = [time.time()]

    def clock():
        t[0] += step
        return t[0]
    return clock


def test_the_watchdog_stops_a_silent_method(tmp_path):
    (gate, watchdog, _), stopped = _run(tmp_path, FakeProc(), clock=_clock(100.0))
    assert stopped and watchdog["limit_s"] == 900.0 and watchdog["model_call_pending"] is False and gate is None


def test_a_pending_model_call_gets_the_model_timeout(tmp_path):
    (tmp_path / "method").mkdir()
    _write(tmp_path / "method" / "events.jsonl", {"kind": "tool_round"})
    (_, watchdog, _), stopped = _run(tmp_path, FakeProc(), pending=("tool_round",), clock=_clock(100.0))
    assert stopped and watchdog["limit_s"] == 1800.0 and watchdog["model_call_pending"] is True
    assert sv.stall_limit_s("trip_start", ("tool_round",), 1500.0) == 900.0


def test_a_method_past_its_wall_limit_is_stopped(tmp_path, stop_disposition):
    """wall_s 0: the first poll is past the deadline, so the method (a real process that would sleep for 10 min,
    started as the runner starts a method: ``spawn.MethodLaunch``) is stopped (stop_method: SIGINT) at once and the
    wall timeout reported; the supervisor never polls again. So it is when the runner was started with SIGINT
    ignored (``stop_disposition``): the method gets the default disposition back, and its KeyboardInterrupt (which
    Python ends with the signal itself) ends it, not the terminate METHOD_STOP_WAIT_S later."""
    import os
    import signal
    import sys
    from mapnav_runner.spawn import MethodLaunch
    launch = MethodLaunch(argv=(sys.executable, "-c", "import time; print('ready', flush=True); time.sleep(600)"),
                          env=tuple(os.environ.items()), cwd=tmp_path, console=tmp_path / "console.log")
    began = time.monotonic()
    with launch.console.open("w") as stream:
        proc = launch.start(stream)
    try:
        while "ready" not in launch.console.read_text() and proc.poll() is None:   # its handler is set by then
            time.sleep(0.01)
        (tmp_path / "method").mkdir()
        gate, watchdog, wall = sv.supervise(proc, tmp_path / "method" / "events.jsonl", tmp_path / "method",
                                            gate_on=None, pending_kinds=(), model_timeout_s=1500.0, wall_s=0.0,
                                            stall_s=900.0, started=time.monotonic(), clock=_clock(1.0),
                                            timer=_clock(1.0), sleep=_bounded_sleep(1))
        assert wall is True and watchdog is None and gate is None
        assert proc.poll() is not None                                  # stopped, not left to sleep
        assert time.monotonic() - began < 30.0 and proc.returncode == -signal.SIGINT   # its SIGINT, no terminate
        assert "KeyboardInterrupt" in launch.console.read_text()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def test_the_wall_limit_is_kept_on_the_supervisors_timer(tmp_path):
    """A wall limit of an hour, on a timer that moves 1000 s a reading: the method is stopped at the first poll past
    the hour (the fourth), without waiting an hour (the watchdog's limit is out of reach). The watchdog's clock is not
    the wall limit's: a clock that stands still changes nothing."""
    method = tmp_path / "method"
    method.mkdir()
    proc, stopped = FakeProc(), []
    gate, watchdog, wall = sv.supervise(proc, method / "events.jsonl", method, gate_on=None, pending_kinds=(),
                                        model_timeout_s=1500.0, wall_s=3600.0, stall_s=1e9, started=time.monotonic(),
                                        stop=lambda p: stopped.append(p) or setattr(p, "returncode", -2),
                                        clock=_clock(0.0), timer=_clock(1000.0), sleep=_bounded_sleep(4))
    assert wall is True and stopped == [proc] and watchdog is None and proc.polls == 4


def test_the_event_watcher_reads_only_complete_lines(tmp_path):
    path = tmp_path / "events.jsonl"
    watcher = sv.EventWatcher(path)
    assert watcher.poll() == []
    path.write_text('{"kind":"trip_start","seq":0}\n{"kind":"loc_tu')
    assert [e["kind"] for e in watcher.poll()] == ["trip_start"]
    with path.open("a") as f:
        f.write('rn_start","seq":1}\nnot json\n')
    assert [e["kind"] for e in watcher.poll()] == ["loc_turn_start"] and watcher.last_kind == "loc_turn_start"


def test_a_row_of_an_unknown_format_is_no_pending_call_and_never_raises():
    """The watchdog reads a row of an unknown format version as no pending call (the post-run events check fails the
    method for it); it never raises inside the supervision loop."""
    future = {"schema_version": "mapnav.events/9", "kind": "model_call", "phase": "start", "seq": 3}
    assert sv.model_call_pending(future, ("model_call",)) is False
    assert sv.stall_limit_s(future, (), 1500.0, 900.0) == 900.0
