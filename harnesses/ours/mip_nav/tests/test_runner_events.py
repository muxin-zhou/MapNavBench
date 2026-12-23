"""What the runner's readers read of mip_nav's events (mapnav_runner.supervise, the init gate, the arrival check and the map-free breach check,
on the events its real trips write): a model call is pending from when its input is handed back until its reply is seen, so the watchdog gives
a long think the model timeout (MAINTAINING.md rule 3.6); a run offered no localize never localizes, and a default run's localization
(fw-19, P24's point form) is accepted by the events check and judged by ground_share; its own role, tools and termination names; a run that
withholds the map breaks no map-free declaration (the event format and the arrival contract are tier 1's, tests/test_harness_conformance.py)."""
from mapnav_agent.testing.command_contract import check_arrival_event
from mapnav_agent.testing.event_schema import assert_valid_events
from mapnav_agent.events import SCHEMA_MINOR, SCHEMA_VERSION
from mapnav_runner import event_rows, gate, post_checks, scoring, supervise, truth

from mip_nav.cli import CONTRACT, DEFAULT_STEP_ACTIONS

from standin import StandInOracle, kinds, run


def test_every_model_call_is_pending_for_the_watchdog(tmp_path):
    _, events, _ = run(tmp_path)
    starts = [i for i, e in enumerate(events) if e["kind"] == "model_call" and e["phase"] == "start"]
    assert len(starts) == len(kinds(events, "model_call")) / 2 == 7
    for i in starts:
        assert supervise.stall_limit_s(events[i], CONTRACT.pending_kinds, 1500.0) > supervise.WATCHDOG_STALL_S
    assert supervise.stall_limit_s(events[-1], CONTRACT.pending_kinds, 1500.0) == supervise.WATCHDOG_STALL_S
    assert gate.first_localization(events) is None
    assert scoring.scoring_gate(gate.k_gate(), "K")["pass"] is True


def test_a_tool_s_rows_lie_under_the_call_that_asked_and_before_the_next(tmp_path):
    """A call's start, the rows of the tools it asked for, its end (told when the first tool result is seen, when what it used is known), the next call's start."""
    _, events, _ = run(tmp_path)
    order = [e["kind"] + (":" + e["phase"] if e["kind"] == "model_call" else "") for e in events if e["kind"] in ("model_call", "tool_call")]
    assert order[:5] == ["model_call:start", "tool_call", "tool_call", "model_call:end", "model_call:start"]
    begun = 0
    for event in events:
        if event["kind"] == "model_call" and event["phase"] == "start":
            begun += 1
        elif event["kind"] == "tool_call":
            assert event["stop_id"] == begun


def test_its_trips_name_their_role_tools_prompt_set_and_termination(tmp_path):
    """What is mip_nav's own in its rows (tier 1, tests/test_harness_conformance.py, checks the event format and the arrival contract of
    every harness's trips): trip_start names its one role, its two tools and its prompt set, trip_end its calls, a declared arrival's
    termination is "declared_arrival", and a session that ends without arriving declares none."""
    arrived, events, _ = run(tmp_path, name="arrives")
    assert arrived["declared_arrival"] and check_arrival_event(tmp_path / "arrives")["data"]["termination"] == "declared_arrival"
    assert events[0]["kind"] == "trip_start" and set(events[0]["data"]["roles"]) == {"navigator"}
    assert [t["name"] for t in events[0]["data"]["tools"]] == ["observe", "step"]
    assert events[0]["data"]["prompt_set"]["name"] == "mip_nav/mip_code"
    assert events[-1]["kind"] == "trip_end" and events[-1]["data"]["usage_by_role"]["navigator"]["calls"] == 7
    ended, *_ = run(tmp_path, name="ended", cell="map2world_free_no_arrival")
    assert not ended["declared_arrival"] and check_arrival_event(tmp_path / "ended") is None


def test_the_map_free_breach_check_reads_its_calls(tmp_path):
    """Both trips ran their calls (a trip that failed before its first call would pass the withheld check with nothing read): the
    withheld run's breaks no map-free declaration, the shown run's map turn does."""
    for name, condition, moves in (("withheld", "withheld", [["observe", {"target": "map"}], ["step", {"actions": [{"declare_arrival": "here"}]}]]),
                                   ("shown", "shown", None)):
        result, *_ = run(tmp_path, name=name, map_condition=condition, moves=moves)
        log = tmp_path / name / "mip_runner.log"
        assert result["termination"] == "declared_arrival", (name, result["details"], log.read_text()[-3000:] if log.exists() else None)
    assert scoring.map_free_breach(tmp_path / "withheld" / "events.jsonl", {"counts": {"map": 0}}) is None
    assert "a model call was sent" in scoring.map_free_breach(tmp_path / "shown" / "events.jsonl", {"counts": {"map": 0}})


def test_the_oracle_level_never_localizes_and_its_start_is_given(tmp_path):
    _, events, _ = run(tmp_path, oracle=StandInOracle)
    rows = assert_valid_events(tmp_path / "trip" / "events.jsonl", "mip_nav")
    assert rows[0]["data"]["setting"] == "oracle-pose" and gate.first_localization(events) is None
    assert scoring.scoring_gate(gate.oracle_gate("oracle-pose", ("pose",)), "oracle-pose")["pass"] is True


def test_a_default_run_s_localization_carries_its_map_point_passes_the_events_check_and_is_judged_by_ground_share(tmp_path):
    """End to end, offline (P24, fw-19, fw-24): a trip with mip_nav's default step actions (localize on), its stand-in model localizing at
    the centre of the 400 x 300 map, writes a counted localization row whose ``map_point`` is [0.5, 0.5] under events minor 1.3; the
    runner's events check (report.json ``events_check``) accepts the stream; the runner's localization column carries the point, and the
    evaluation side's record of a localizing run judges it by ground_share (area C, L1's judge, the true position held where its warp
    places the point, so the error is 0 m and it passes)."""
    assert DEFAULT_STEP_ACTIONS == ("localize", "declare_unreachable") and SCHEMA_MINOR == "1.3"
    moves = [["observe", {"target": "map"}], ["step", {"actions": [{"localize": [200, 150]}]}], ["step", {"actions": [{"declare_arrival": "here"}]}]]
    result, events, _ = run(tmp_path, step_actions=DEFAULT_STEP_ACTIONS, moves=moves)
    assert result["termination"] == "declared_arrival" and result["step_actions"] == list(DEFAULT_STEP_ACTIONS)
    (row,) = kinds(events, "localization")
    assert row["schema_version"] == SCHEMA_VERSION and row["data"]["counted"] is True and row["data"]["map_point"] == [0.5, 0.5]
    assert assert_valid_events(tmp_path / "trip" / "events.jsonl", "mip_nav")
    checked = post_checks.events_check(tmp_path / "trip" / "events.jsonl", "mip_nav")
    assert checked["valid"] is True and checked["problems"] == [] and checked["format"] == SCHEMA_VERSION, checked
    (located,) = event_rows.localization_column(events)
    assert located["map_point"] == [0.5, 0.5] and located["t_s"] == row["data"]["t_s"]
    ground = gate.ground_judge("C", "L1")
    x, y = ground.place(located["map_point"])
    trajectory = truth.trajectory_array([{"t": 0.0, "x": float(x), "y": float(y)}, {"t": 1e6, "x": float(x), "y": float(y)}])
    record = scoring.recorded_localizations([located], trajectory, None, ground)
    assert scoring.localizations_judged_by(record) == record["judged_by"] == "ground_share"
    assert record["point_accuracy"]["rule"] == "ground_share" and record["point_accuracy"]["judged"] == 1
    assert record["point_accuracy"]["passed"] == 1.0 and record["localizations"][0]["error_m"] == 0.0 and record["first_wrong"] is False
