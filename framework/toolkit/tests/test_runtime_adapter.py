"""Offline contract tests: no simulator startup, network or model invocation."""
from __future__ import annotations

import dataclasses
import json
import math
from types import SimpleNamespace as NS

import pytest
from PIL import Image

from mapnav_toolkit.adapter import HarnessAdapter
from mapnav_toolkit.runtime import Action, BudgetExceeded, BudgetLimits, ContractError, Ledger, fingerprint, wrap_deg


class Clock:
    def __init__(self):
        self.value = 0.0

    def __call__(self):
        return self.value


class NativeShapeFake:
    """Native field names and signs, with forbidden channels as raising tripwires."""
    def __init__(self):
        self.pose = NS(t=0.0, x=0.0, y=0.0, yaw=0.0)
        self.commands = []
        self.depth = None
        self.mode = "rig"
        self.walk_ending = "done"
        self.walk_fraction = 1.0
        self.fail_capture = False
        self.fail_walk = False
        self.fail_odom = False
        self.rescued = False
        self.closed = False
        self.capture_hook = None
        self.walk_hook = None

    def reset(self, *args, **kwargs):
        raise AssertionError("navigator must not reset")

    def _eval_truth(self):               # the harness backends' truth and oracle accessors: never reached
        raise AssertionError("navigator must not read truth")

    _eval_true_pose = _oracle_true_pose = _eval_truth

    def run_log(self):
        raise AssertionError("navigator must not read simulator logs")

    def odometry(self):
        if self.fail_odom:
            raise ConnectionError("no odometry")
        return NS(**vars(self.pose))

    def capture_views(self, *, with_depth):
        assert with_depth is False
        self.commands.append(("capture", with_depth))
        if self.fail_capture:
            raise ConnectionError("unavailable")
        if self.capture_hook:
            self.capture_hook()
        frames = []
        for index, bearing in enumerate((0, 90, 180, 270)):
            # The native transform for a level optical camera looking forward.
            # Camera orientation metadata retains the native CCW yaw offset.
            theta = math.radians(-bearing)
            c, s = math.cos(theta), math.sin(theta)
            rotation = ((s, 0, c), (-c, 0, s), (0, -1, 0))
            transform = tuple(tuple(rotation[i]) + ((0.5 if i == 2 else 0.0),)
                              for i in range(3)) + ((0.0, 0.0, 0.0, 1.0),)
            frames.append(NS(camera_id=f"view-{index}", t=self.pose.t,
                             bearing_deg=bearing,
                             rgb=Image.new("RGB", (8, 6), (10 + index, 20, 30)),
                             depth=self.depth,
                             intrinsics=NS(width=8, height=6, fx=4.0, fy=4.0, cx=3.5, cy=2.5),
                             extrinsics=NS(T_base_cam=transform, camera_height_m=0.5,
                                           pitch_deg=0.0, yaw_offset_deg=-bearing),
                             odom_pose=self.odometry(),
                             # These may exist on an adversarial provider; they
                             # must never be copied to policy or model metadata.
                             true_pose={"secret": 99}, source_path="/private/secret"))
        return NS(frames=frames, odom_ref=self.odometry(), t_start=self.pose.t,
                  t_end=self.pose.t, mode=self.mode, turns=[], rescues=0,
                  evaluator_secret="private")

    def turn(self, delta_yaw_deg):
        self.commands.append(("turn", delta_yaw_deg))
        self.pose.yaw += math.radians(delta_yaw_deg)
        self.pose.t += 0.1
        return NS(commanded_deg=delta_yaw_deg, odom_turn_deg=delta_yaw_deg,
                  ending="done", sim_time_s=0.1, rescued=self.rescued)

    def walk(self, distance_m):
        self.commands.append(("walk", distance_m))
        distance = distance_m * self.walk_fraction
        self.pose.x += distance * math.cos(self.pose.yaw)
        self.pose.y += distance * math.sin(self.pose.yaw)
        self.pose.t += 1
        if self.walk_hook:
            self.walk_hook()
        if self.fail_walk:
            raise ConnectionError("lost after moving")
        return NS(commanded_m=distance_m, odom_distance_m=distance, net_turn_deg=0.0,
                  ending=self.walk_ending,
                  blocked_at_m=distance if self.walk_ending == "blocked" else None,
                  rescued=self.rescued, sim_time_s=1.0)

    def close(self):
        self.closed = True


def build(tmp_path=None, **limits):
    clock = Clock()
    ledger = Ledger(BudgetLimits(**limits), tmp_path, clock=clock)
    sim = NativeShapeFake()
    return sim, ledger, HarnessAdapter(sim, ledger), clock


def test_the_ledger_writes_sorted_json_documents(tmp_path):
    _, ledger, adapter, _ = build(tmp_path)
    adapter.capture()
    ledger.record("note", text="°", n=1.5)
    paths = [*sorted((tmp_path / "events").glob("*.json")), tmp_path / "summary.json"]
    assert len(paths) >= 3
    for path in paths:
        text = path.read_text(encoding="utf-8")
        assert text == json.dumps(json.loads(text), indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def test_native_clockwise_bearing_becomes_negative_ccw_turn_and_body_motion():
    sim, ledger, adapter, _ = build()
    observation = adapter.capture()
    result = adapter.execute(Action(90, 2, observation.id))
    assert sim.commands == [("capture", False), ("turn", -90), ("walk", 2)]
    assert result.odom_after.x_m == pytest.approx(0)
    assert result.odom_after.y_m == pytest.approx(-2)
    assert result.odom_after.yaw_rad == pytest.approx(-math.pi / 2)
    assert result.distance_m == pytest.approx(2)
    assert ledger.summary()["counts"] == {"actions": 2, "turns": 1, "walks": 1,
                                           "captures": 1, "views": 4,
                                           "model_calls": 0, "model_failures": 0}


def test_rgb_metadata_is_immutable_and_excludes_truth_source_and_depth():
    _, _, adapter, _ = build()
    observation = adapter.capture()
    safe = json.dumps(observation.policy_dict())
    assert all(word not in safe for word in ("secret", "source_path", "depth", "true_pose"))
    assert isinstance(observation.frames, tuple)
    assert isinstance(observation.frames[0].rgb_png, bytes)
    assert observation.frames[1].bearing_deg == 90
    assert observation.frames[1].calibration.yaw_offset_deg == -90
    with pytest.raises(dataclasses.FrozenInstanceError):
        observation.id = "replacement"


def test_depth_is_rejected_and_capture_failure_is_counted():
    sim, ledger, adapter, _ = build()
    sim.depth = [[1]]
    with pytest.raises(ContractError, match="forbidden depth"):
        adapter.capture()
    assert ledger.summary()["counts"]["captures"] == 1
    assert ledger.summary()["counts"]["views"] == 4
    assert ledger.events[-1]["kind"] == "capture_failed"


def test_turn_mode_rejected_without_issuing_an_additional_turn():
    sim, ledger, adapter, _ = build()
    sim.mode = "turn"
    with pytest.raises(ContractError, match="unaccounted motion"):
        adapter.capture()
    assert ledger.summary()["counts"]["actions"] == 0
    assert ledger.summary()["unexpected_capture_motion"] is True
    with pytest.raises(BudgetExceeded, match="unpermitted_capture_motion"):
        adapter.capture()


def test_misconfigured_capture_hidden_turns_are_accounted_then_rejected():
    sim, ledger, adapter, _ = build()
    original = adapter._capture

    def wrong_capture(**kwargs):
        result = original(**kwargs)
        result.mode = "turn"
        result.turns = [NS(commanded_deg=-90.0, odom_turn_deg=-90.0,
                           ending="done", sim_time_s=1.0, rescued=False)]
        return result

    adapter._capture = wrong_capture
    with pytest.raises(ContractError):
        adapter.capture()
    assert ledger.summary()["counts"]["actions"] == 1
    assert ledger.summary()["counts"]["turns"] == 1
    assert ledger.summary()["counts"]["views"] == 4


def test_grounding_cannot_be_replayed_and_new_failed_capture_invalidates_old():
    sim, _, adapter, _ = build()
    observation = adapter.capture()
    action = Action(0, 1, observation.id)
    adapter.execute(action)
    with pytest.raises(ContractError, match="unconsumed"):
        adapter.execute(action)
    observation = adapter.capture()
    sim.fail_capture = True
    with pytest.raises(ConnectionError):
        adapter.capture()
    with pytest.raises(ContractError):
        adapter.execute(Action(0, 1, observation.id))


def test_stale_observation_and_nonfinite_actions_rejected_before_effect():
    sim, ledger, adapter, clock = build()
    observation = adapter.capture()
    # Freshness is measured on the environment's public clock (odometry time).
    sim.pose.t = 121
    with pytest.raises(ContractError, match="stale"):
        adapter.execute(Action(0, 1, observation.id))
    for angle, distance in ((float("nan"), 1), (0, float("inf")), (0, -1), (181, 1)):
        with pytest.raises(ContractError):
            Action(angle, distance, observation.id)
    with pytest.raises(ContractError):
        adapter.execute({"bearing_deg": 0, "distance_m": 1, "depth": 1})
    assert ledger.summary()["counts"]["actions"] == 0


def test_paused_environment_clock_keeps_views_fresh_during_long_wall_inference():
    """Multi-minute reasoning under a paused sensor clock is not stale; wall bounds stay explicit."""
    sim, ledger, adapter, clock = build()
    observation = adapter.capture()
    clock.value = 240  # four minutes of wall-clock inference; the simulator did not advance
    result = adapter.execute(Action(0, 1, observation.id))
    assert result.ending == "done" and ledger.summary()["elapsed_s"] == 240
    assert ledger.summary()["environment_elapsed_s"] == pytest.approx(1.0)  # only the walk advanced it
    # A real-time environment clock ages the same views by measurement.
    observation = adapter.capture()
    sim.pose.t += 150
    with pytest.raises(ContractError, match="environment_age"):
        adapter.execute(Action(0, 1, observation.id))
    # An explicit wall-clock bound is enforced independently of the environment clock.
    sim2, ledger2, _, clock2 = build()
    walled = HarnessAdapter(sim2, ledger2, max_observation_wall_age_s=60)
    observation = walled.capture()
    clock2.value = 61
    with pytest.raises(ContractError, match="wall_age"):
        walled.execute(Action(0, 1, observation.id))
    assert [c for c in sim2.commands if c[0] != "capture"] == []
    with pytest.raises(ContractError):
        HarnessAdapter(sim2, ledger2, max_observation_wall_age_s=0)


def test_environment_time_is_tracked_separately_and_can_be_limited_explicitly():
    sim, ledger, adapter, clock = build(max_environment_s=5)
    adapter.capture()
    assert adapter.environment_time() == 0 and ledger.summary()["environment_elapsed_s"] == 0
    sim.pose.t = 4.0
    assert adapter.environment_time() == 4.0
    clock.value = 999  # wall time is a different quantity
    assert ledger.summary()["environment_elapsed_s"] == 4.0
    sim.pose.t = 6.0
    adapter.environment_time()
    with pytest.raises(BudgetExceeded, match="environment_time_limit"):
        adapter.capture()
    with pytest.raises(ContractError, match="backwards"):
        ledger.observe_environment_time(1.0)


def test_local_perception_inferences_are_charged_recorded_and_never_token_priced():
    ledger = Ledger()
    first = ledger.before_perception_inference("segmentation", "seg-asset-sha")
    ledger.record_perception_inference(first, {"role": "segmentation", "elapsed_s": 0.4, "error": None})
    second = ledger.before_perception_inference("segmentation", "seg-asset-sha")
    ledger.record_perception_inference(second, {"role": "segmentation", "elapsed_s": 0.1,
                                                "error": {"type": "RuntimeError"}})
    third = ledger.before_perception_inference("detection", "det-asset-sha")
    with pytest.raises(ContractError, match="previous perception"):
        ledger.before_perception_inference("detection", "det-asset-sha")
    ledger.record_perception_inference(third, {"elapsed_s": None})
    with pytest.raises(ContractError, match="two roles"):
        ledger.before_perception_inference("detection", "seg-asset-sha")
    summary = ledger.summary()["perception"]
    assert summary["inferences"] == 3 and summary["failures"] == 1 and summary["pending"] == 0
    seg = summary["by_model"]["seg-asset-sha"]
    assert seg["calls"] == 2 and seg["failures"] == 1 and seg["elapsed_s"] == pytest.approx(0.5)
    assert seg["input_tokens"] is None and seg["cost_usd"] is None
    assert summary["by_model"]["det-asset-sha"]["elapsed_s"] is None  # unreported latency is unknown
    # Perception never consumes the model-call budget or reported token usage.
    assert ledger.summary()["counts"]["model_calls"] == 0 and ledger.summary()["total_tokens"] == 0
    pending = Ledger()
    pending.before_perception_inference("detection", "det")
    pending.finish("interrupted_during_perception")
    assert pending.summary()["perception"]["by_model"]["det"]["elapsed_s"] is None
    with pytest.raises(ContractError, match="no charged"):
        Ledger().record_perception_inference("unknown", {})


def test_action_limit_counts_turn_and_prevents_unfunded_walk():
    sim, ledger, adapter, _ = build(max_actions=1)
    observation = adapter.capture()
    with pytest.raises(BudgetExceeded, match="action_limit"):
        adapter.execute(Action(30, 1, observation.id))
    assert sim.commands == [("capture", False), ("turn", -30)]
    assert ledger.summary()["counts"]["actions"] == 1


def test_distance_reservation_prevents_excess_command_and_records_actual_short_stop():
    sim, ledger, adapter, _ = build(max_distance_m=2)
    sim.walk_fraction = 0.25
    sim.walk_ending = "blocked"
    result = adapter.execute(Action(0, 2, adapter.capture().id))
    assert result.ending == "blocked"
    assert ledger.summary()["distance_m"] == pytest.approx(0.5)
    observation = adapter.capture()
    with pytest.raises(BudgetExceeded, match="distance_reservation"):
        adapter.execute(Action(0, 2, observation.id))
    assert len([c for c in sim.commands if c[0] == "walk"]) == 1


def test_failed_walk_is_charged_and_actual_motion_recovered():
    sim, ledger, adapter, _ = build()
    sim.fail_walk = True
    sim.walk_fraction = 0.4
    with pytest.raises(ConnectionError):
        adapter.execute(Action(0, 2, adapter.capture().id))
    assert ledger.summary()["counts"]["actions"] == 1
    assert ledger.summary()["distance_m"] == pytest.approx(0.8)
    assert ledger.events[-1]["kind"] == "primitive_failed"


def test_failed_walk_unknown_displacement_is_null_and_blocks_further_effects():
    sim, ledger, adapter, _ = build()
    sim.fail_walk = True
    sim.walk_hook = lambda: setattr(sim, "fail_odom", True)
    with pytest.raises(ConnectionError):
        adapter.execute(Action(0, 1, adapter.capture().id))
    assert ledger.summary()["distance_m"] is None
    with pytest.raises(BudgetExceeded, match="distance_usage_unknown"):
        adapter.capture()


def test_completed_capture_crossing_time_budget_not_double_counted():
    sim, ledger, adapter, clock = build(max_wall_s=1)
    sim.capture_hook = lambda: setattr(clock, "value", 2)
    with pytest.raises(BudgetExceeded, match="wall_time_limit"):
        adapter.capture()
    assert ledger.summary()["counts"]["views"] == 4
    assert [e["kind"] for e in ledger.events][-1] == "capture_completed"


def test_a_ledger_without_a_distance_limit_never_stops_a_walk_for_its_distance():
    """max_distance_m None, as under the runner's caps (the walk cap null: the episode's walk cap is the simulator's
    alone): no walk is refused or stopped for its distance; the distance is still counted and recorded, and a walk
    whose displacement is unknown still blocks the next effect."""
    sim, ledger, adapter, _ = build(max_distance_m=None)
    for _ in range(3):
        adapter.execute(Action(0, 400, adapter.capture().id))
    summary = ledger.summary()
    assert summary["distance_m"] == pytest.approx(1200) and summary["limits"]["max_distance_m"] is None
    assert len([c for c in sim.commands if c[0] == "walk"]) == 3
    sim.fail_walk = True
    sim.walk_hook = lambda: setattr(sim, "fail_odom", True)
    with pytest.raises(ConnectionError):
        adapter.execute(Action(0, 1, adapter.capture().id))
    with pytest.raises(BudgetExceeded, match="distance_usage_unknown"):
        adapter.capture()


def test_completed_walk_crossing_distance_budget_not_double_counted():
    sim, ledger, adapter, _ = build(max_distance_m=1)
    sim.walk_fraction = 1.2
    with pytest.raises(BudgetExceeded, match="distance_limit"):
        adapter.execute(Action(0, 1, adapter.capture().id))
    assert ledger.summary()["distance_m"] == pytest.approx(1.2)
    assert ledger.summary()["counts"]["actions"] == 1
    assert [e["kind"] for e in ledger.events][-1] == "primitive_completed"


def test_capture_failure_counts_attempt_and_budget_prevents_retry():
    sim, ledger, adapter, _ = build(max_captures=1)
    sim.fail_capture = True
    with pytest.raises(ConnectionError):
        adapter.capture()
    with pytest.raises(BudgetExceeded, match="capture_limit"):
        adapter.capture()
    assert ledger.summary()["counts"]["captures"] == 1


def test_fall_or_rescue_ends_episode_no_post_respawn_walk():
    sim, ledger, adapter, _ = build()
    sim.rescued = True
    with pytest.raises(ContractError, match="continuity"):
        adapter.execute(Action(30, 1, adapter.capture().id))
    assert not any(command[0] == "walk" for command in sim.commands)


def test_model_failures_reasks_exact_counters_and_null_usage():
    ledger = Ledger(BudgetLimits(max_model_calls=2))
    ledger.before_model_attempt("P-local", 0)
    ledger.record_model_attempt({"stage": "P-local", "attempt": 0,
                                 "usage": None, "error": "invalid_json"})
    ledger.before_model_attempt("P-local", 1)
    ledger.record_model_attempt({"stage": "P-local", "attempt": 1,
                                 "model": "reported-model", "effort": "high",
                                 "usage": {"input_tokens": 4, "output_tokens": 6,
                                           "total_tokens": 10, "cost_usd": 0.01}})
    summary = ledger.summary()
    assert summary["counts"]["model_calls"] == 2
    assert summary["counts"]["model_failures"] == 1
    assert summary["total_tokens"] is None and summary["known_total_tokens"] == 10
    assert summary["cost_usd"] is None and summary["known_cost_usd"] == 0.01
    with pytest.raises(BudgetExceeded, match="model_call_limit"):
        ledger.before_model_attempt("P-local", 2)


def test_a_session_s_rest_is_charged_and_counts_no_call():
    ledger = Ledger(BudgetLimits(max_cost_usd=1.0))
    ledger.before_model_attempt("frontier:navigator", 0)
    ledger.record_model_attempt({"stage": "frontier:navigator", "attempt": 0,
                                 "usage": {"input_tokens": 100, "output_tokens": 10, "cost_usd": 0.25}})
    ledger.record_session_rest("frontier:navigator", {"input_tokens": 40, "output_tokens": 5, "cost_usd": 0.85})
    summary = ledger.summary()
    assert summary["counts"]["model_calls"] == 1 and summary["input_tokens"] == 140 and summary["output_tokens"] == 15
    assert summary["total_tokens"] == 155 and summary["cost_usd"] == pytest.approx(1.10)
    stage = summary["model_usage_by_stage"]["frontier:navigator"]
    assert stage["calls"] == 1 and stage["input_tokens"] == 140 and stage["cost_usd"] == pytest.approx(1.10)
    assert ledger.events[-1]["kind"] == "model_session_rest"
    with pytest.raises(BudgetExceeded):                     # the caller's check after it sees the cap passed
        ledger.check()


def a_ledger_with_two_stages():
    """Two priced frontier calls of a client stage, one priced and one unpriced call of another stage."""
    ledger = Ledger(BudgetLimits())
    for attempt in range(2):
        ledger.before_model_attempt("frontier:navigator", attempt)
        ledger.record_model_attempt({"stage": "frontier:navigator", "attempt": attempt, "elapsed_s": 0.5,
                                     "usage": {"input_tokens": 3, "output_tokens": 0, "cost_usd": 0.01}})
    for attempt, cost in enumerate((0.25, None)):
        ledger.before_model_attempt("jev-tool", attempt)
        ledger.record_model_attempt({"stage": "jev-tool", "attempt": attempt, "elapsed_s": 0.5,
                                     "usage": {"input_tokens": 10, "output_tokens": 1, "cost_usd": cost}})
    return ledger


def test_a_usage_found_unknown_after_its_calls_turns_the_totals_and_the_stage_unknown_and_keeps_the_known_sums():
    """A client whose own record of its calls' usage was not there (mip_nav's Claude seat without the CLI's session file): the figures
    charged were a stream's, too low, so the totals and the stage become unknown, never low; the stage's partial cost leaves the priced
    sum, which then holds the other stage's priced call alone; its priced calls join the calls without a cost (beside the other stage's
    unpriced one); a later call and a session rest of the stage are never priced; the summary names the stage. The control before it."""
    ledger = a_ledger_with_two_stages()
    before = ledger.summary()
    assert before["known_cost_usd"] == pytest.approx(0.27) and before["calls_without_cost"] == 1 and before["usage_unknown_stages"] == []
    ledger.record_usage_unknown("frontier:navigator", "the client's session file was not there")
    summary = ledger.summary()
    assert (summary["input_tokens"], summary["output_tokens"], summary["total_tokens"], summary["cost_usd"]) == (None, None, None, None)
    assert summary["known_cost_usd"] == pytest.approx(0.25) and summary["calls_without_cost"] == 3
    assert summary["usage_unknown_stages"] == ["frontier:navigator"]
    stage = summary["model_usage_by_stage"]["frontier:navigator"]
    assert stage["cost_usd"] is None and stage["input_tokens"] is None and stage["elapsed_s"] is not None
    assert stage["known_cost_usd"] == pytest.approx(0.02)
    assert ledger.events[-1]["kind"] == "model_usage_unknown" and "session file" in ledger.events[-1]["data"]["reason"]
    ledger.before_model_attempt("frontier:navigator", 2)
    ledger.record_model_attempt({"stage": "frontier:navigator", "attempt": 2, "usage": {"input_tokens": 3, "cost_usd": 0.5}})
    ledger.record_session_rest("frontier:navigator", {"input_tokens": 1, "output_tokens": 1, "cost_usd": 0.5})
    ledger.record_usage_unknown("frontier:navigator", "again")          # once per stage
    after = ledger.summary()
    assert after["known_cost_usd"] == pytest.approx(0.25) and after["calls_without_cost"] == 4
    assert [e["kind"] for e in ledger.events].count("model_usage_unknown") == 1


def test_a_call_made_inside_another_stage_s_open_call_is_charged_beside_it_and_no_other():
    """One model attempt is open at a time, except one made inside another stage's open call (``within``, owner decision O85: a tool
    that asks a model while the call that asked for the tool is open); each result then names its own attempt, in either order."""
    ledger = Ledger(BudgetLimits(max_model_calls=3))
    ledger.before_model_attempt("frontier:navigator", 0)
    for stage, within in (("jev-tool", None), ("jev-tool", "frontier:other"), ("frontier:navigator", "frontier:navigator")):
        with pytest.raises(ContractError, match="finish previous model attempt"):
            ledger.before_model_attempt(stage, 0, within=within)
    ledger.before_model_attempt("jev-tool", 0, within="frontier:navigator")
    with pytest.raises(ContractError, match="finish previous model attempt"):      # never a third open attempt
        ledger.before_model_attempt("another-tool", 0, within="frontier:navigator")
    with pytest.raises(ContractError, match="does not match"):
        ledger.record_model_attempt({"stage": "P-local", "attempt": 0, "usage": None})
    ledger.record_model_attempt({"stage": "frontier:navigator", "attempt": 0,
                                 "usage": {"input_tokens": 5, "output_tokens": 1, "cost_usd": 0.02}})
    assert ledger.summary()["usage_pending"] == 1
    ledger.record_model_attempt({"stage": "jev-tool", "attempt": 0,
                                 "usage": {"input_tokens": 9, "output_tokens": 0, "cost_usd": 0.0}})
    summary = ledger.summary()
    assert summary["counts"]["model_calls"] == 2 and summary["usage_pending"] == 0 and summary["known_cost_usd"] == 0.02
    assert set(summary["model_usage_by_stage"]) == {"frontier:navigator", "jev-tool"}
    ledger.before_model_attempt("frontier:navigator", 0)                            # and then one at a time again
    with pytest.raises(BudgetExceeded, match="model_call_limit"):
        ledger.before_model_attempt("jev-tool", 0, within="frontier:navigator")


def test_a_charged_attempt_never_sent_is_cancelled():
    """cancel_model_attempt takes back the charge of an attempt that was never sent: the count and the stage's calls
    restored, nothing open, the cancellation an event of the chain; only a charged attempt can be cancelled."""
    ledger = Ledger(BudgetLimits(max_model_calls=1))
    ledger.before_model_attempt("frontier:navigator", 0)
    ledger.cancel_model_attempt("frontier:navigator", 0)
    summary = ledger.summary()
    assert summary["counts"]["model_calls"] == 0 and summary["usage_pending"] == 0
    assert summary["model_usage_by_stage"]["frontier:navigator"]["calls"] == 0
    assert ledger.events[-1]["kind"] == "model_attempt_cancelled"
    ledger.before_model_attempt("frontier:navigator", 0)          # the cap of 1 still has room
    with pytest.raises(ContractError, match="no charged model attempt"):
        ledger.cancel_model_attempt("step_check", 0)


def test_stage_accounting_separates_deciders_and_keeps_unknown_usage_null():
    ledger = Ledger()
    ledger.before_model_attempt("P-stop", 1)
    ledger.record_model_attempt({"stage": "P-stop", "attempt": 1, "elapsed_s": 2.5,
                                 "usage": {"input_tokens": 90, "output_tokens": 10, "cost_usd": 0.02}})
    ledger.before_model_attempt("jev-local", 0)
    ledger.record_model_attempt({"stage": "jev-local", "attempt": 0, "elapsed_s": 0.25, "error": None,
                                 "usage": {"input_tokens": 70, "output_tokens": 8, "cost_usd": None}})
    ledger.before_model_attempt("jev-local", 0)
    ledger.record_model_attempt({"stage": "jev-local", "attempt": 0, "error": {"type": "ValueError"},
                                 "usage": {"input_tokens": 5, "output_tokens": None}})
    ledger.before_model_attempt("P-refine", 1)
    ledger.finish("interrupted_during_inference")
    stages = ledger.summary()["model_usage_by_stage"]
    assert stages["P-stop"] == {"calls": 1, "failures": 0, "input_tokens": 90, "output_tokens": 10,
                                "total_tokens": 100, "cost_usd": 0.02, "elapsed_s": 2.5,
                                "known_total_tokens": 100, "known_cost_usd": 0.02}
    assert stages["jev-local"] == {"calls": 2, "failures": 1, "input_tokens": 75, "output_tokens": None,
                                   "total_tokens": None, "cost_usd": None, "elapsed_s": None,
                                   "known_total_tokens": 78, "known_cost_usd": 0.0}
    assert stages["P-refine"]["calls"] == 1 and stages["P-refine"]["total_tokens"] is None
    assert sum(row["calls"] for row in stages.values()) == ledger.summary()["counts"]["model_calls"] == 4


@pytest.mark.parametrize("limits,usage,reason", [
    ({"max_tokens": 10}, {"input_tokens": 4, "output_tokens": 6}, "token_threshold"),
    ({"max_cost_usd": 0.1}, {"cost_usd": 0.1}, "cost_threshold"),
])
def test_usage_threshold_recorded_once_before_terminal_exception(limits, usage, reason):
    ledger = Ledger(BudgetLimits(**limits))
    ledger.before_model_attempt("P-first", 0)
    with pytest.raises(BudgetExceeded, match=reason):
        ledger.record_model_attempt({"stage": "P-first", "attempt": 0, "usage": usage})
    assert ledger.summary()["counts"]["model_calls"] == 1
    assert ledger.summary()["usage_pending"] == 0
    assert sum(e["kind"] == "model_attempt_completed" for e in ledger.events) == 1


def test_the_cost_threshold_sums_the_priced_calls_and_counts_the_unpriced_ones():
    """An unpriced call is a gap in the usage, never a stop: the priced calls' sum alone reaches the threshold."""
    ledger = Ledger(BudgetLimits(max_cost_usd=0.1))
    for attempt, usage in enumerate(({}, {"cost_usd": None}, {"cost_usd": 0.06}, {"input_tokens": 3})):
        ledger.before_model_attempt("mixed", attempt)
        ledger.record_model_attempt({"stage": "mixed", "attempt": attempt, "usage": usage})
    summary = ledger.summary()
    assert summary["calls_without_cost"] == 3 and summary["known_cost_usd"] == 0.06 and summary["cost_usd"] is None
    ledger.before_model_attempt("mixed", 4)
    with pytest.raises(BudgetExceeded, match="cost_threshold"):
        ledger.record_model_attempt({"stage": "mixed", "attempt": 4, "usage": {"cost_usd": 0.05}})
    interrupted = Ledger(BudgetLimits(max_cost_usd=0.1))
    interrupted.before_model_attempt("mixed", 0)
    assert interrupted.finish("interrupted")["calls_without_cost"] == 1      # a call in flight: its cost unknown


def test_atomic_records_images_fingerprints_and_hash_chain(tmp_path):
    _, ledger, adapter, _ = build(tmp_path)
    observation = adapter.capture()
    adapter.execute(Action(0, 1, observation.id))
    ledger.finish("offline_test_complete", declaration=False)
    previous = "0" * 64
    for event_path in sorted((tmp_path / "events").glob("*.json")):
        event = json.loads(event_path.read_text())
        assert event["previous_sha256"] == previous
        previous = event.pop("sha256")
        assert fingerprint(event) == previous
    for frame in observation.frames:
        assert (tmp_path / "images" / f"{frame.sha256}.png").read_bytes() == frame.rgb_png
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["event_tail_sha256"] == previous
    assert summary["termination"] == "offline_test_complete"
    assert not list(tmp_path.rglob(".pending-*"))
    with pytest.raises(ContractError, match="empty"):
        Ledger(record_dir=tmp_path)


def test_close_is_idempotent_and_uses_explicit_stop_callback():
    sim, ledger, _, _ = build()
    stops = []
    adapter = HarnessAdapter(sim, ledger, own_client=True, stop=lambda: stops.append(True))
    adapter.close()
    adapter.close()
    assert stops == [True] and sim.closed
    with pytest.raises(ContractError, match="closed"):
        adapter.capture()


def test_invalid_camera_transform_cannot_act_as_map_warp():
    sim, _, adapter, _ = build()
    frame = adapter.capture().frames[0]
    transform = list(frame.calibration.T_base_cam)
    transform[0] = tuple(v * 2 for v in transform[0])
    with pytest.raises(ContractError, match="orthonormal"):
        dataclasses.replace(frame.calibration, T_base_cam=tuple(transform))


def test_native_harness_api_dataclasses_through_the_method_view():
    """The harness's own API dataclasses, served through its method view; its simulator is never started."""
    import numpy as np
    from mapnav_eval.sim import api

    class NativeTypedFake(NativeShapeFake):
        def capture_views(self, *, with_depth):
            assert with_depth is False
            pose = api.OdomPose(t=0, x=0, y=0, yaw=0)
            intr = api.Intrinsics.from_hfov(8, 6, 90)
            extr = api.Extrinsics.from_mount(forward_m=0, height_m=0.5)
            frame = api.Frame("camera", 0, 0, np.zeros((6, 8, 3), dtype=np.uint8),
                              None, intr, extr, pose)
            return api.Views([frame], pose, 0, 0)

    sim = NativeTypedFake()
    adapter = HarnessAdapter(api.method_view(sim), Ledger())
    observation = adapter.capture()
    result = adapter.execute(Action(90, 1, observation.id))
    assert result.odom_after.y_m == pytest.approx(-1)
    assert observation.frames[0].calibration.T_base_cam[1][0] == -1


def test_wrap_deg_maps_every_angle_into_minus_180_to_180():
    angles = (-540.0, -180.0, -179.5, 0.0, 179.5, 180.0, 360.0, 540.0, 725.25)
    assert [wrap_deg(a) for a in angles] == [-180.0, -180.0, -179.5, 0.0, 179.5, -180.0, 0.0, -180.0, 5.25]
    assert [wrap_deg(a, upper=True) for a in angles] == [180.0, 180.0, -179.5, 0.0, 179.5, 180.0, 0.0, 180.0, 5.25]


def test_the_door_action_passes_through_the_adapter_and_its_ledger_and_moves_nothing(tmp_path):
    """fw-27 (1): the adapter's ``open_door`` calls the simulator's door action (the body's door policy), answers
    {"opened", "reason"}, records it in the run ledger and counts it as no turn or walk; a simulator that offers none
    is a contract error."""
    sim, ledger, adapter, _ = build(tmp_path)
    with pytest.raises(ContractError, match="no door action"):
        adapter.open_door()
    sim2, ledger2, _, _ = build(tmp_path / "doors")
    answers = [NS(opened=False, reason="no_door_in_reach", sim_time_s=0.0), NS(opened=True, reason=None, sim_time_s=0.0)]
    sim2.open_door = lambda: answers.pop(0)
    adapter2 = HarnessAdapter(sim2, ledger2)
    assert adapter2.open_door() == {"opened": False, "reason": "no_door_in_reach"}
    assert adapter2.open_door() == {"opened": True, "reason": None}
    assert sim2.commands == [] and ledger2.summary()["counts"]["actions"] == 0
    kinds = [e["kind"] for e in ledger2.events]
    assert kinds.count("door_action") == 2
