"""The env's verbs with no CLI: its bounds on every action primitive, a model call's rows and record, a session's settled totals, the context
share and an undeclared channel. A public method is a verb (mip.core.envserver), so the list of them is pinned."""
import inspect
import json
from types import SimpleNamespace

from mapnav_toolkit.runtime import OdomPose

import pytest

from mapnav_agent.events import EventLog
from mapnav_agent.gateways import SESSION_WINDOW_TOKENS, session_limit_tokens
from mapnav_agent.gateways.ledger import LEDGER_FIELDS
from mapnav_agent.tools import REGISTRY
from mapnav_toolkit.runtime import BudgetLimits, Ledger

from mapnav_agent.pictures import map_picture
from mip_nav.env import ACTIONS, Map2WorldEnv
from mip_nav.trip import MipNavBudgets, MipNavTrip, nearest_node, quoted

# MIP's ledger row of a call
TOKENS = {"input": 3, "cache_read": 100, "cache_write_5m": 20, "cache_write_1h": 0, "output": 7}
VERBS = ["act", "answered", "ask_where_call", "called", "check", "closing", "configure", "evaluate", "info", "inputs", "jev", "look",
         "map", "map_call", "odometry_call", "place", "position", "replied", "routes", "settled", "told"]   # W6: odometry_call, ask_where_call


def an_env(tmp_path, *, ledger=None, sees=("request", "rgb:*", "tool_result:observe", "tool_result:step", "odometry"), first=("request",), calls=None,
           budgets=MipNavBudgets(), oracle=None, sent_map=None, tool_input="rgb", executor=None, step_actions=(), picture=None,
           routes_topo=None, aside=True):
    trip = SimpleNamespace(events=EventLog(tmp_path / "events.jsonl", lambda: 0.0, harness="mip_nav"), ledger=ledger, budgets=budgets, dir=tmp_path,
                           seat=SimpleNamespace(name="cc", backend="claude", model="claude-opus-5-5", effort="xhigh"), calls=0, request="Go to the cafe", view_size="640x360", start_pose=None,
                           parse_text=None, oracle=oracle, tells_pose=oracle is not None, reads=0, sees=sees, tool_input=tool_input, executor=executor,
                           step_actions=tuple(step_actions), picture=picture, routes_topo=routes_topo)
    trip.stop = lambda: MipNavTrip.stop(trip)
    trip.nearest_node = lambda point: nearest_node(None if routes_topo is None else routes_topo.topology, trip.picture, point)
    actions = SimpleNamespace(walked_m=0.0, looks=0, executor=executor)
    env = Map2WorldEnv(trip, actions, calls or SimpleNamespace(call=lambda request: pytest.fail(f"no action expected: {request}")), sent_map=sent_map,
                       first_channels=first, aside=aside)
    return env, trip


def rows(tmp_path, kind="model_call"):
    return [row for row in map(json.loads, (tmp_path / "events.jsonl").read_text().splitlines()) if row["kind"] == kind]


def test_the_verbs_are_these_and_every_helper_is_private():
    assert sorted(name for name, _ in inspect.getmembers(Map2WorldEnv, inspect.isfunction) if not name.startswith("_")) == VERBS


def test_the_actions_it_serves_are_the_framework_s_action_tools():
    assert ACTIONS.names == ("look", "walk", "turn", "declare_arrival") and all(name in REGISTRY for name in ACTIONS.names)


@pytest.mark.parametrize("kind, value, words", [("walk", 21, "walk takes meters"), ("walk", 0, "walk takes meters"), ("walk", True, "walk takes meters"),
                                                ("walk", "far", "walk takes meters"), ("turn", 181, "turn takes degrees"), ("turn", 0, "turn takes degrees"),
                                                ("fly", 1, "must be")])
def test_an_outside_tool_s_primitive_meets_the_same_bounds_as_the_model_s_and_moves_nothing(tmp_path, kind, value, words):
    env, _ = an_env(tmp_path)
    done = env.act(kind, value)
    assert words in done["entry"]["refused"] and done["episode_over"] is False


def test_a_walk_a_turn_and_an_arrival_reach_the_action_tools(tmp_path):
    asked = []

    def call(request):
        asked.append(request)
        if request.tool == "walk":
            return SimpleNamespace(ok=True, value={"walked_m": 2.04, "outcome": "done"})
        return SimpleNamespace(ok=True, value={"turned_deg": -180.0})

    env, _ = an_env(tmp_path, calls=SimpleNamespace(call=call))
    assert env.act("walk", 2)["entry"] == {"walk": 2, "walked_m": 2, "blocked": False}
    assert env.act("turn", 180)["entry"] == {"turn": 180, "turned_deg": 180}
    assert [(r.tool, dict(r.args)) for r in asked] == [("walk", {"bearing_deg": 0.0, "cap_m": 2.0}), ("turn", {"degrees": 180.0})]


@pytest.mark.parametrize("after, aside", [((2.2, 7.0), 1.2),          # 5 m ahead (+y, the way it faced), 1.2 m to its right (+x)
                                          ((-0.3, 7.0), -1.3),        # 1.3 m to its left
                                          ((1.4, 7.0), None),         # 0.4 m: under ASIDE_MIN_M, nothing said
                                          ((1.0, 7.0), None)])        # straight on: nothing said
def test_a_walk_that_ended_to_the_side_says_how_far_by_the_robot_s_own_odometry(tmp_path, after, aside):
    """Clean round W4, its words on as the code sets them: the walk's entry holds aside_m, the odometry's displacement across the heading
    the walk set out on (positive to the right, to one decimal), only from ASIDE_MIN_M; a turn's entry never. Read from the robot's
    odometry (the executor's last observation) before and after the walk, nothing else."""
    from mapnav_agent import tools as agent_tools
    from mip_nav.env import ASIDE_KEY
    assert agent_tools.ASIDE_WORDS_ON is True
    executor = SimpleNamespace(last_observation=SimpleNamespace(odom=OdomPose(t_s=0.0, x_m=1.0, y_m=2.0, yaw_rad=1.5707963267948966)))

    def call(request):
        if request.tool == "walk":
            executor.last_observation = SimpleNamespace(odom=OdomPose(t_s=5.0, x_m=after[0], y_m=after[1], yaw_rad=1.5))
            return SimpleNamespace(ok=True, value={"walked_m": 5.1, "outcome": "done"})
        return SimpleNamespace(ok=True, value={"turned_deg": 30.0})

    env, _ = an_env(tmp_path, calls=SimpleNamespace(call=call), executor=executor)
    entry = env.act("walk", 5)["entry"]
    assert entry == {"walk": 5, "walked_m": 5.1, "blocked": False, **({} if aside is None else {ASIDE_KEY: aside})}
    assert ASIDE_KEY not in env.act("turn", 30)["entry"]


def a_walk_3_m_to_the_right(tmp_path, **options):
    tmp_path.mkdir(parents=True, exist_ok=True)
    executor = SimpleNamespace(last_observation=SimpleNamespace(odom=OdomPose(t_s=0.0, x_m=0.0, y_m=0.0, yaw_rad=0.0)))

    def call(request):
        executor.last_observation = SimpleNamespace(odom=OdomPose(t_s=5.0, x_m=5.0, y_m=-3.0, yaw_rad=0.0))
        return SimpleNamespace(ok=True, value={"walked_m": 5.8, "outcome": "done"})

    env, _ = an_env(tmp_path, calls=SimpleNamespace(call=call), executor=executor, **options)
    return env.act("walk", 6)["entry"]


def test_control_with_the_aside_words_switched_off_a_walk_s_entry_is_as_before(tmp_path, monkeypatch):
    """The switch off (the words before W4): a walk 3 m to the right of its line says nothing of it; on, the same walk says 3 m."""
    from mapnav_agent import tools as agent_tools
    assert a_walk_3_m_to_the_right(tmp_path / "on") == {"walk": 6, "walked_m": 5.8, "blocked": False, "aside_m": 3}
    monkeypatch.setattr(agent_tools, "ASIDE_WORDS_ON", False)
    assert a_walk_3_m_to_the_right(tmp_path / "off") == {"walk": 6, "walked_m": 5.8, "blocked": False}


def test_a_trip_not_told_of_it_a_localizer_cell_s_says_nothing_of_it(tmp_path):
    """The env of a trip whose words do not hold the clause (trip.aside_told: the localizer cells, O108) adds no aside_m either."""
    from mip_nav.trip import LOCALIZER_CELLS, aside_told
    assert aside_told("map2world_minimal") and not any(aside_told(cell) for cell in LOCALIZER_CELLS)
    assert a_walk_3_m_to_the_right(tmp_path, aside=False) == {"walk": 6, "walked_m": 5.8, "blocked": False}


def test_a_call_s_rows_and_record(tmp_path):
    env, trip = an_env(tmp_path, ledger=Ledger(BudgetLimits()))
    env.told("the briefing", tools=[{"name": "observe"}], asks=True)
    assert trip.stop() == 1 and [r["phase"] for r in rows(tmp_path)] == ["start"]
    env.replied(TOKENS, 0.5, "s1", "its reply")
    (start, end) = rows(tmp_path)
    assert end["cause"] == start["seq"] and end["data"]["ok"] is True and end["data"]["record"] == "calls/0001"
    usage = end["data"]["usage"]
    assert (usage["input_tokens"], usage["cache_read_tokens"], usage["cache_write_tokens"], usage["output_tokens"], usage["context_tokens"]) == (123, 100, 20, 7, 130)
    assert usage["cost_usd"] == 0.5 and usage["cost_source"] == "price_table" and usage["session_id"] == "s1"
    assert set(LEDGER_FIELDS) <= set(usage) and isinstance(usage["elapsed_s"], float)     # the gateway's row, as every gateway writes it
    folder = tmp_path / "navigator" / "calls" / "0001"
    assert (folder / "prompt.txt").read_text() == "the briefing" and json.loads((folder / "tools.json").read_text()) == {"tools_offered": [{"name": "observe"}], "tools_used": []}
    assert json.loads((folder / "request.json").read_text())["sent_image_paths"] == []
    assert trip.ledger.summary()["counts"]["model_calls"] == 1 and trip.ledger.summary()["known_cost_usd"] == 0.5


@pytest.mark.parametrize("close", ["answered", "closing"])
def test_tool_event_context_survives_recorder_advancing_between_bridge_requests(tmp_path, close):
    env, trip = an_env(tmp_path)
    env.told("briefing", asks=True)
    env.replied(TOKENS, 0.5, "s1", "first reply")
    seq = env.called("step", {"actions": [{"turn": 90}]})["seq"]
    env.told("previous tool's result", asks=True)
    assert trip.calls == 2 and trip.stop() == 1  # child motion reads the same stop provider
    if close == "answered":
        env.answered(seq, "step", "done")
    else:
        env.closing()
    assert rows(tmp_path, "tool_call")[-1]["stop_id"] == rows(tmp_path, "tool_result")[-1]["stop_id"] == 1
    assert trip.stop() == 2


def test_each_call_records_its_client_s_version_and_the_model_snapshot_it_reported(tmp_path):
    """Rule 10.5, as the framework's CLI gateways record it: the client's version (the first dotted number of what its --version printed), the
    reported id and its snapshot (mapnav_toolkit.model_ids.model_snapshot); a seat that runs no CLI (mini) records neither, as an API call."""
    for seat in ("cli", "codex", "mini"):
        (tmp_path / seat).mkdir()
    env, _ = an_env(tmp_path / "cli", ledger=Ledger(BudgetLimits()))
    env.told("the briefing", tools=[], asks=True, client={"path": "/opt/claude", "sha256": "ab", "version": "2.1.312 (Claude Code)"})
    env.replied(TOKENS, 0.5, "s1", "its reply", model="claude-opus-5-5-20261101")
    env.told("views", asks=True)
    env.replied(TOKENS, 0.5, "s1", "another reply", model="claude-haiku-5,claude-opus-5-5")
    first, second = (row["data"]["usage"] for row in rows(tmp_path / "cli") if row["phase"] == "end")
    assert (first["client_version"], first["model_reported"], first["model_snapshot"]) == ("2.1.312", "claude-opus-5-5-20261101",
                                                                                          "claude-opus-5-5-20261101")
    assert (second["client_version"], second["model_snapshot"]) == ("2.1.312", "claude-opus-5-5")
    codex, _ = an_env(tmp_path / "codex")
    codex.told("the briefing", tools=[], asks=True, client={"path": "/opt/codex", "sha256": "cd", "version": "codex-cli 0.163.0"})
    codex.replied(TOKENS, 0.5, "t1", "its reply")
    (usage,) = (row["data"]["usage"] for row in rows(tmp_path / "codex") if row["phase"] == "end")
    assert (usage["client_version"], usage["model_reported"], usage["model_snapshot"]) == ("0.163.0", None, None)
    mini, _ = an_env(tmp_path / "mini")
    mini.told("the briefing", tools=[], asks=True)
    mini.replied(TOKENS, 0.5, "m1", "its reply")
    (usage,) = (row["data"]["usage"] for row in rows(tmp_path / "mini") if row["phase"] == "end")
    assert usage["model_reported"] is None and "client_version" not in usage and "model_snapshot" not in usage


def test_a_reply_with_no_input_before_it_is_still_one_call(tmp_path):
    env, _ = an_env(tmp_path)
    env.replied(TOKENS, 0.5, "s1", "a reply")
    assert [r["phase"] for r in rows(tmp_path)] == ["start", "end"] and len(env.rows) == 1


def test_a_second_input_while_a_call_is_open_opens_no_second_call(tmp_path):
    env, _ = an_env(tmp_path)
    env.told("a", asks=True)
    env.told("b", asks=True)
    assert [r["phase"] for r in rows(tmp_path)] == ["start"]


def test_the_session_s_totals_settle_on_its_last_call_so_the_rows_sum_to_them(tmp_path):
    """A stream's message may hold the output so far; the session's totals are exact."""
    env, trip = an_env(tmp_path, ledger=Ledger(BudgetLimits()))
    env.told("a", asks=True)
    env.replied(TOKENS, 0.5, "s1", "one")
    env.told("b", asks=True)
    env.settled({"input": 6, "cache_read": 300, "cache_write_5m": 20, "cache_write_1h": 5, "output": 40}, 1.25, "s1", "two")
    (first, last) = env.rows
    assert first["input_tokens"] + last["input_tokens"] == 331 and first["output_tokens"] + last["output_tokens"] == 40
    assert first["cache_read_tokens"] + last["cache_read_tokens"] == 300 and first["cost_usd"] + last["cost_usd"] == 1.25
    assert trip.ledger.summary()["known_cost_usd"] == 1.25 and env.unsettled is None


def test_a_seat_that_tells_tokens_at_the_end_counts_each_tool_call_and_settles_all_on_the_last(tmp_path):
    env, trip = an_env(tmp_path, ledger=Ledger(BudgetLimits()))
    env.told("a", asks=True)
    env.replied(None, None, None, "{}")
    env.told("b", asks=True)
    env.settled(TOKENS, 0.5, "t1", None)
    assert env.rows[0]["input_tokens"] is None and env.rows[0]["cost_usd"] is None and env.rows[0]["context_tokens"] is None
    assert env.rows[1]["input_tokens"] == 123 and env.rows[1]["cost_usd"] == 0.5
    assert trip.ledger.summary()["counts"]["model_calls"] == 2 and trip.ledger.summary()["known_cost_usd"] == 0.5


def test_totals_with_no_call_open_are_kept_not_lost(tmp_path):
    env, _ = an_env(tmp_path)
    env.settled(TOKENS, 0.5, "s1", None)
    assert env.unsettled == {"tokens": {"input_tokens": 123, "cache_read_tokens": 100, "cache_write_tokens": 20, "output_tokens": 7}, "cost_usd": 0.5,
                             "cost_source": "price_table"}
    assert env.rows == []


def test_a_session_s_rest_is_charged_counting_no_call_and_the_rows_stay_as_they_ended(tmp_path):
    env, trip = an_env(tmp_path, ledger=Ledger(BudgetLimits()))
    env.told("a", asks=True)
    env.replied(TOKENS, 0.5, "s1", "one")
    ended = dict(env.rows[0])
    env.settled({**TOKENS, "output": 9}, 0.75, "s1", None, stopped=True)
    assert env.rows == [ended] and env.unsettled["tokens"]["output_tokens"] == 2 and env.unsettled["cost_usd"] == 0.25
    summary = trip.ledger.summary()
    assert summary["counts"]["model_calls"] == 1 and summary["known_cost_usd"] == 0.75 and summary["output_tokens"] == 9


def test_a_cost_with_no_tokens_behind_it_is_a_price_s_rounding_not_spend(tmp_path):
    env, trip = an_env(tmp_path, ledger=Ledger(BudgetLimits()))
    env.told("a", asks=True)
    env.replied(TOKENS, 0.5, "s1", "one")
    env.settled(TOKENS, 0.500001, "s1", None, stopped=True)
    assert env.unsettled is None and trip.ledger.summary()["known_cost_usd"] == 0.5


def test_the_row_that_settles_on_the_cli_s_own_figure_says_so(tmp_path):
    env, _ = an_env(tmp_path, ledger=Ledger(BudgetLimits()))
    env.told("a", asks=True)
    env.replied(TOKENS, 0.5, "s1", "one")
    env.told("b", asks=True)
    env.settled({**TOKENS, "output": 9}, 1.0, "s1", "two", cost_source="cli")
    assert [row["cost_source"] for row in env.rows] == ["price_table", "cli"]


def test_the_mark_drawn_in_each_view_is_the_approved_one_word_for_word():
    from mip_nav.env import MARK
    assert MARK == "look {look}: {direction}"     # our_mip's approved mark (O55), drawn in each picture; a changed word fails here


def test_a_cap_past_the_session_s_settled_cost_ends_the_trip(tmp_path):
    env, trip = an_env(tmp_path, ledger=Ledger(BudgetLimits(max_cost_usd=1.0)))
    env.told("a", asks=True)
    env.settled(TOKENS, 1.5, "s1", "done")
    assert env.ended is not None and getattr(env.ended, "termination", None) == "execution_budget"
    assert [row["data"]["name"] for row in rows(tmp_path, "limit")] == ["max_cost_usd"]


def test_a_reply_seen_after_the_end_of_the_trip_closes_its_call_and_nothing_more(tmp_path):
    env, trip = an_env(tmp_path, ledger=Ledger(BudgetLimits(max_model_calls=5, max_cost_usd=1.0)))
    env.told("a", asks=True)
    env.ended = RuntimeError("a cap")
    env.replied(TOKENS, 2.0, "s1", "reply")
    assert env.rows[0]["output_tokens"] == 7 and env.rows[0]["cost_usd"] == 2.0 and env.rows[0]["error"] is None
    assert rows(tmp_path, "limit") == []                # its limit row is the one that ended the trip
    env.replied(TOKENS, 2.0, "s1", "another")           # no call is left to take it
    assert len(env.rows) == 1


def test_a_stopped_session_s_totals_close_its_open_call_and_with_none_closing_says_so(tmp_path):
    env, _ = an_env(tmp_path)
    env.told("a", asks=True)
    env.settled(TOKENS, 0.5, "s1", None, stopped=True)
    assert env.rows[0]["output_tokens"] == 7 and env.rows[0]["error"] is None
    env.told("b", asks=True)
    env.settled(TOKENS, 0.5, "s1", None, stopped=True)  # nothing more than the rows hold: its reply was never seen
    assert len(env.rows) == 1
    env.closing()
    assert env.rows[1]["error"] == "the trip ended before its reply" and env.rows[1]["output_tokens"] is None


@pytest.mark.parametrize("failure, kind, provider", [({"message": "API Error: 529", "status": 529}, "provider_outage", True),
                                                     ({"message": "API Error: 429", "status": 429}, "provider_account", True),
                                                     ({"message": "API Error: 400", "status": 400}, "failed", True),
                                                     ({"message": "flagged", "refusal": True}, "refusal", False),
                                                     ({"message": "the turn failed"}, "failed", False)])
def test_a_failed_session_is_recorded_as_the_frameworks_gateways_record_one(tmp_path, failure, kind, provider):
    from mapnav_runner.scoring import provider_failure

    env, _ = an_env(tmp_path)
    env.told("a", asks=True)
    env.settled(None, None, "s1", None, failure=failure)
    assert env.ended.termination == "gateway_error" and env.rows[0]["error"] == failure["message"]
    error = env.ended.details["error"]
    assert error["kind"] == kind and bool(error.get("provider")) is provider
    found = provider_failure({"termination": "gateway_error", "details": {"error": error}}, tmp_path)
    assert (found is not None) is (kind in ("provider_outage", "provider_account"))     # class D, counted for no method, and only those


ZERO = {"input": 0, "cache_read": 0, "cache_write_5m": 0, "cache_write_1h": 0, "output": 0}


@pytest.mark.parametrize("failure, status, kind", [
    ({"message": "Invalid API key", "status": 401}, "PROVIDER_FAILED", "provider_account"),
    ({"message": "API Error: 529 Overloaded", "status": 529}, "PROVIDER_FAILED", "provider_outage"),
    ({"message": "API Error: 400 Claude Code 2.1.191 does not support this model", "status": 400}, "METHOD_FAILED", None),
    ({"message": "API Error: 413 request too large", "status": 413}, "METHOD_FAILED", None),
    ({"message": "API Error: 402 credit balance too low", "status": 402, "api_error": "billing_error"}, "METHOD_FAILED", None)])
def test_a_first_request_the_provider_refused_is_excused_only_on_its_evidence(tmp_path, failure, status, kind):
    """J2 on mip_nav's own recorder: the first paid trip's shape of 10 Nov 2026 (one call refused, zero usage, no tool call). The seat (the
    Agent SDK's ResultMessage) reports the status alone, so the record carries no error type: a 401 and a 529 are class D by their status, and
    a 400, a 413 or any other status is the method's failure, flagged first_request_rejected (origin unknown), never excused; a type the seat's
    report does not carry (the 402 row's api_error) is not read."""
    from mapnav_runner import scoring
    env, _ = an_env(tmp_path)
    env.told("the briefing", tools=[], asks=True)
    env.settled(ZERO, 0.0, "s1", None, failure=failure)
    error = env.ended.details["error"]
    result = {"termination": "gateway_error", "details": {"error": error}}
    assert error["provider"] == {"api_error_status": failure["status"], "api_error": None, "api_error_origin": None}
    assert scoring.never_reached_the_model(tmp_path / "events.jsonl") is True       # the shape holds
    found, flag = scoring.provider_failure(result, tmp_path), scoring.first_request_rejected(result, tmp_path)
    assert (None if found is None else found["kind"]) == kind
    failed = "the method ended with termination 'gateway_error'"
    assert scoring.episode_status(gate={"pass": True}, method_failed=failed, provider_failed=found is not None) == status
    assert (flag is None) is (found is not None)
    if flag is not None:
        assert (flag["api_error_status"], flag["api_error"], flag["origin"]) == (failure["status"], None, "unknown")


def test_a_refusal_after_the_model_answered_is_never_excused_nor_flagged(tmp_path):
    from mapnav_runner import scoring
    env, _ = an_env(tmp_path)
    env.told("the briefing", tools=[], asks=True)
    env.replied(TOKENS, 0.5, "s1", "its reply")
    env.told("views", asks=True)
    env.settled({**TOKENS, "output": 9}, 0.75, "s1", None, failure={"message": "API Error: 400", "status": 400})
    result = {"termination": "gateway_error", "details": {"error": env.ended.details["error"]}}
    assert scoring.provider_failure(result, tmp_path) is None and scoring.first_request_rejected(result, tmp_path) is None


def test_a_call_open_when_the_trip_ends_is_closed_with_what_is_known_of_it(tmp_path):
    env, trip = an_env(tmp_path, ledger=Ledger(BudgetLimits()))
    env.told("a", asks=True)
    env.closing()
    (_, end) = rows(tmp_path)
    assert end["data"]["ok"] is False and end["data"]["error"]["message"] == "the trip ended before its reply"
    assert env.rows[0]["input_tokens"] is None and trip.ledger.summary()["calls_without_cost"] == 1
    env.closing()
    assert len(env.rows) == 1


def test_a_cap_reached_stops_the_runner_and_ends_the_trip_with_its_limit_row(tmp_path):
    env, trip = an_env(tmp_path, ledger=Ledger(BudgetLimits(max_model_calls=1)))
    env.told("a", asks=True)
    env.replied(TOKENS, 0.5, "s1", "one")
    assert env.ended is None
    env.told("b", asks=True)
    assert env.ended is not None and env.ended.termination == "execution_budget"
    assert [row["data"]["name"] for row in rows(tmp_path, "limit")] == ["max_model_calls"]


def test_a_trip_that_has_ended_goes_on_answering_and_records_no_more(tmp_path):
    """MIP's runner is stopped, and its finally may still call a verb: each answers at once, and the record takes only what the call left open used."""
    env, trip = an_env(tmp_path, ledger=Ledger(BudgetLimits(max_model_calls=1)))
    env.told("a", asks=True)
    env.replied(TOKENS, 0.5, "s1", "one")
    env.told("b", asks=True)
    before = len(rows(tmp_path))
    assert env.called("step", {"actions": []}) == {"seq": None} and env.answered(None, "step", "x") == {}
    assert env.look() == {"over": True} and env.map() == {"over": True} and env.position() == {"position": None}
    assert env.act("turn", 10)["episode_over"] is True and env.told("c", asks=True) == {} and len(rows(tmp_path)) == before
    assert env.replied(TOKENS, 0.5, "s1", "two") == {} and len(rows(tmp_path)) == before + 1
    assert env.settled(TOKENS, 0.5, "s1", None) == {} and len(rows(tmp_path)) == before + 1


def test_a_tool_call_cut_short_gets_its_result_row(tmp_path):
    env, _ = an_env(tmp_path)
    seq = env.called("step", {"actions": [{"walk": 1}]})["seq"]
    env.closing()
    (row,) = rows(tmp_path, "tool_result")
    assert row["cause"] == seq and row["data"]["status"] == "failed" and row["data"]["code"] == "trip_ended"


def test_past_an_arrival_a_cap_ends_nothing_and_the_last_call_keeps_its_rows(tmp_path):
    env, trip = an_env(tmp_path, ledger=Ledger(BudgetLimits(max_model_calls=1)))
    env.told("a", asks=True)
    env.replied(TOKENS, 0.5, "s1", "one")
    env.arrival = object()
    env.told("b", asks=True)
    env.settled(TOKENS, 0.5, "s1", "two")
    assert env.ended is None and len(env.rows) == 2


def test_the_context_share_ends_the_trip_session_full(tmp_path):
    env, _ = an_env(tmp_path, budgets=MipNavBudgets(session_percent=1))
    env.told("a", asks=True)
    env.replied({"input": 10_000, "cache_read": 0, "cache_write_5m": 0, "cache_write_1h": 0, "output": 7}, 0.5, "s1", "one")
    assert env.ended.termination == "session_full"
    assert rows(tmp_path, "limit")[0]["data"]["name"] == "session_context_tokens"


def test_every_seat_s_session_ends_at_the_same_number_of_tokens(tmp_path):
    """One session window for every model (0.9.3; decided by the lead of the repair):
    at the default 85 % the Claude seat and the Codex seat both end ``session_full`` at 231,200 context
    tokens (Claude's own window would have given 170,000), and one token below goes on."""
    assert session_limit_tokens(MipNavBudgets().session_percent) == 231_200 == SESSION_WINDOW_TOKENS * 85 // 100
    ended = {}
    for name, backend, model in (("cc", "claude", "claude-opus-5-5"), ("codex", "codex", "gpt-6-astra")):
        (tmp_path / name).mkdir()
        env, trip = an_env(tmp_path / name)
        trip.seat = SimpleNamespace(name=name, backend=backend, model=model, effort="xhigh")
        for text, context in (("a", 231_199), ("b", 231_200)):
            assert env.ended is None
            env.told(text, asks=True)
            env.replied({"input": context - 7, "cache_read": 0, "cache_write_5m": 0, "cache_write_1h": 0, "output": 7}, 0.5, "s1", text)
        assert env.ended.termination == "session_full"
        (limit,) = rows(tmp_path / name, "limit")
        ended[model] = (limit["data"]["name"], limit["data"]["value"], limit["data"]["limit"])
    assert ended == {"claude-opus-5-5": ("session_context_tokens", 231_200, 231_200),
                     "gpt-6-astra": ("session_context_tokens", 231_200, 231_200)}


def test_a_channel_its_role_does_not_declare_ends_the_trip_before_the_call_s_row(tmp_path):
    env, _ = an_env(tmp_path, first=("request", "map_image"))
    env.told("a", asks=True)
    assert type(env.ended).__name__ == "ChannelError" and "map_image" in str(env.ended) and rows(tmp_path) == []


def test_what_observe_would_answer_is_held_to_the_role_s_declaration_before_it_goes(tmp_path):
    """Rule 4.2, before the answer goes, not after the CLI has sent it: the map to a role that does not declare it, or the truth of the
    oracle level to one that does not declare true_pose (read not at all), ends the trip with nothing sent."""
    from PIL import Image
    plan = tmp_path / "map.jpg"
    Image.new("RGB", (64, 48), (240, 240, 240)).save(plan)
    env, _ = an_env(tmp_path, sent_map={"sent": str(plan)})              # its declaration holds no map_image
    assert env.map() == {"over": True}
    assert type(env.ended).__name__ == "ChannelError" and "map_image" in str(env.ended) and env._sent == []
    (tmp_path / "oracle").mkdir()
    oracle = SimpleNamespace(read=lambda name: pytest.fail("the truth is read for a role that does not declare it"))
    told, trip = an_env(tmp_path / "oracle", oracle=oracle)
    assert told.position() == {"position": None} and "true_pose" in str(told.ended) and trip.reads == 0


def test_the_session_s_picture_bound_ends_the_trip_before_the_picture_goes(tmp_path, monkeypatch):
    import mip_nav.env as module
    monkeypatch.setattr(module, "CLAUDE_MAX_SESSION_IMAGE_BYTES", 10)
    path = tmp_path / "map.png"
    from PIL import Image
    Image.new("RGB", (64, 64), (1, 2, 3)).save(path)
    sent = map_picture(path, None, tmp_path / "inputs")
    env, _ = an_env(tmp_path, sent_map=sent, sees=("request", "map_image"))
    assert env.map() == {"over": True} and env.ended.termination == "session_full"


def test_a_value_is_quoted_as_hydra_spells_a_string():
    assert quoted("ahead, right and it's") == "'ahead, right and it\\'s'"


# -- the optional step actions and the routes ablation (fw-19, fw-20, fw-22): each offered by its option ------------------------------

def _at(t_s):
    """An executor standing at a capture whose odometry clock reads ``t_s``."""
    return SimpleNamespace(last_observation=SimpleNamespace(odom=OdomPose(t_s, 0.0, 0.0, 0.0)))


def test_without_the_options_the_new_actions_are_refused_in_the_first_version_s_words(tmp_path):
    env, _ = an_env(tmp_path)
    for kind, value in (("localize", [1, 1]), ("declare_unreachable", "stairs only")):
        assert env.act(kind, value)["entry"]["refused"] == 'must be {"walk": m}, {"turn": d} or {"declare_arrival": "<what shows you are there>"}'
    assert env.check([{"localize": [1, 1]}])["problems"] == [
        'actions[0]: must be {"walk": m}, {"turn": d} or {"declare_arrival": "<what shows you are there>"}']
    assert rows(tmp_path, "localization") == [] and env.cant is None


def test_a_localize_names_a_pixel_of_the_picture_as_sent_and_writes_a_counted_localization_row_with_its_map_point(tmp_path):
    """P24 part C: a localize's [x, y], in pixels of the map picture as sent, is checked against the picture (refused in the page's
    words) and becomes a counted localization row with map_point [x / W, y / H] and no node; the edge pixel W is inside (fx 1.0)."""
    env, trip = an_env(tmp_path, step_actions=("localize",), picture=(872, 768), executor=_at(12.5))
    assert env.check([{"localize": [436, 192]}, {"walk": 2}])["problems"] == []
    assert env.check([{"localize": "n1"}])["problems"] == ["actions[0]: localize takes a point [x, y] of your map picture, in pixels"]
    assert env.check([{"localize": [900, 10]}])["problems"] == ["actions[0]: [x, y] is outside your map picture (872 x 768 pixels)"]
    seq = env.called("step", {"actions": [{"localize": [873, 9]}]})["seq"]
    assert env.act("localize", [873, 9]) == {"entry": {"localize": [873, 9], "refused": "[x, y] is outside your map picture (872 x 768 pixels)"},
                                             "walked_total_m": 0, "episode_over": False}
    for bad in ([float("nan"), 1], [1, float("inf")], [True, 1], [1, 2, 3], [10 ** 400, 1]):      # an int too large for a float too
        assert env.act("localize", bad)["entry"]["refused"] == "localize takes a point [x, y] of your map picture, in pixels"
    assert env.check([{"localize": [10 ** 400, 1]}, {"walk": 10 ** 400}, {"turn": -10 ** 400}])["problems"] == [
        "actions[0]: localize takes a point [x, y] of your map picture, in pixels", "actions[1]: walk takes meters, 0 < m <= 20",
        "actions[2]: turn takes degrees, 0 < |d| <= 180"]
    assert rows(tmp_path, "localization") == []              # a refused point is no localization
    env.answered(seq, "step", "refused", refused=True)
    seq = env.called("step", {"actions": [{"localize": [436, 192]}]})["seq"]
    assert env.act("localize", [436, 192])["entry"] == {"localize": [436, 192]}
    trip.executor = _at(20.0)
    env.act("localize", [872, 0])
    first, second = rows(tmp_path, "localization")
    assert first["cause"] == seq and first["data"] == {"source": "localize", "counted": True, "node": None, "facing": None, "hypotheses": None,
                                                       "trigger": None, "loc_index": 0, "t_s": 12.5, "fallback": None,
                                                       "map_point": [0.5, 0.25]}
    assert (second["data"]["map_point"], second["data"]["loc_index"], second["data"]["t_s"]) == ([1.0, 0.0], 1, 20.0)
    assert env.localized == [{"point": [436, 192], "map_point": [0.5, 0.25]}, {"point": [872, 0], "map_point": [1.0, 0.0]}]
    assert env.finished is None       # its rows are held to mapnav.events/1 (conftest, S7)


def test_a_declared_cant_ends_the_trip_with_its_reason_and_nothing_runs_after_it(tmp_path):
    env, trip = an_env(tmp_path, step_actions=("declare_unreachable",))
    assert env.check([{"declare_unreachable": ""}])["problems"] == ["actions[0]: declare_unreachable takes why the robot cannot get there"]
    seq = env.called("step", {"actions": [{"declare_unreachable": "every way up is stairs"}]})["seq"]
    done = env.act("declare_unreachable", " every way up is stairs ")
    assert done["entry"] == {"declare_unreachable": " every way up is stairs "} and done["episode_over"] is True
    assert env.cant.termination == "declared_unreachable" and env.finished is env.cant and env.ended is None
    assert env.cant.details == {"stop_id": 0, "reason": "every way up is stairs", "tool_call": seq}
    assert env.act("walk", 2)["over"] is True                # the episode is over: nothing reaches the action tools


def test_the_declared_cant_s_termination_is_the_word_the_evaluation_side_scores():
    from mapnav_agent.protocol import DECLARED_UNREACHABLE
    from mapnav_agent.tools import DECLARE_UNREACHABLE
    from mapnav_eval.score.embodiment import DECLARE_TOOL, END_DECLARED_UNREACHABLE
    assert (DECLARED_UNREACHABLE, DECLARE_UNREACHABLE) == (END_DECLARED_UNREACHABLE, DECLARE_TOOL)


@pytest.fixture
def routes_topo():
    from mapnav_toolkit.maps import MapTopology
    from mapnav_toolkit.testing.fixtures import ROUTES_TOPOLOGY
    from mapnav_toolkit.topo import TopoTools
    return TopoTools(MapTopology.from_dict(ROUTES_TOPOLOGY), (1000, 1000))


def test_the_routes_tool_starts_at_the_parse_s_node_nearest_the_last_localized_point_and_answers_in_node_ids_and_ways(tmp_path, routes_topo):
    """P22's routes start, P24: the node of mip_nav's own parse nearest the point last localized, on the picture (method side, no truth)."""
    sees = ("request", "rgb:*", "map_text", "tool_result:observe", "tool_result:step", "odometry")
    env, _ = an_env(tmp_path, sees=sees, step_actions=("localize",), picture=(1000, 1000), routes_topo=routes_topo,
                    executor=_at(1.0))
    from mapnav_agent.tools import BAD_ARGUMENTS, GATE
    assert env.routes({"to": "g_lib"}) == {"refused": 'routes: localize first, with step([{"localize": [x, y]}]): the routes start at the node '
                                                      'you last localized at'}
    assert env._call_code == GATE                         # a call-order refusal, not a bad target
    for bad in (None, "g_lib", {"to": ""}, {"to": "g_lib", "from": "c1"}):
        env._call_code = None
        assert env.routes(bad) == {"refused": 'value: target "routes" takes {"to": "<node id or place name>"}'}
        assert env._call_code == BAD_ARGUMENTS
    env.act("localize", [520, 470])                          # nearest s_start (0.5, 0.5)
    env._call_code = None
    assert env.routes({"to": "the moon"}) == {"refused": 'routes: "the moon" is neither a node id nor a place name of your topological map'}
    assert env._call_code == BAD_ARGUMENTS
    env._call_code = None
    text = env.routes({"to": "library"})["text"]           # a place name, as the parse lists it (case aside)
    assert text.splitlines()[:3] == ["Routes from s_start to library, cheapest first:", "Route A: s_start -> a_stair -> g_lib",
                                     '   uses: stairs (from "Foot of the stairs" to "Library")']
    assert [route["key"] for route in env._call_value["routes"]] == ["A", "B", "C"] and env._call_value["goal_nodes"] == ["g_lib"]
    assert env._call_value["from"] == "s_start" and env._call_value["from_map_point"] == [0.52, 0.47]
    env.act("localize", [480, 120])                          # nearest g_lib (0.5, 0.1)
    assert env.routes({"to": "s_start"})["text"].startswith("Routes from g_lib to s_start")


def test_the_routes_tool_refuses_a_destination_with_no_route(tmp_path):
    import copy
    from mapnav_toolkit.maps import MapTopology
    from mapnav_toolkit.testing.fixtures import ROUTES_TOPOLOGY
    from mapnav_toolkit.topo import TopoTools
    cut = copy.deepcopy(ROUTES_TOPOLOGY)
    cut["edges"] = [e for e in cut["edges"] if "g_lib" not in (e["u"], e["v"])]
    topo = TopoTools(MapTopology.from_dict(cut), (1000, 1000))
    env, _ = an_env(tmp_path, sees=("request", "map_text"), step_actions=("localize",), picture=(1000, 1000), routes_topo=topo,
                    executor=_at(1.0))
    env.act("localize", [500, 500])
    assert env.routes({"to": "g_lib"}) == {"refused": "routes: your topological map shows no route from s_start to g_lib"}
    from mapnav_agent.tools import BAD_ARGUMENTS
    assert env._call_code == BAD_ARGUMENTS


def test_the_routes_tool_needs_the_map_text_channel_and_answers_nothing_after_the_trip_is_finished(tmp_path, routes_topo):
    """routes' answer is made from the parse: a run whose navigator does not declare map_text ends with a ChannelError when it asks
    (nothing is answered); and after a declared "can't" (finished, not ended) routes answers {"over": True}, as step does."""
    env, _ = an_env(tmp_path, sees=("request",), step_actions=("localize",), picture=(1000, 1000),
                    routes_topo=routes_topo, executor=_at(1.0))
    env.act("localize", [500, 500])
    assert env.routes({"to": "g_lib"}) == {"over": True}
    assert type(env.ended).__name__ == "ChannelError" and "map_text" in str(env.ended) and env._call_value is None
    (tmp_path / "cant").mkdir()
    env, _ = an_env(tmp_path / "cant", sees=("request", "map_text"), step_actions=("localize", "declare_unreachable"),
                    picture=(1000, 1000), routes_topo=routes_topo, executor=_at(1.0))
    env.act("localize", [500, 500])
    env.act("declare_unreachable", "stairs only")
    assert env.finished is not None and env.ended is None
    assert env.routes({"to": "g_lib"}) == {"over": True} and env._call_value is None


def test_an_open_door_entry_carries_the_refusal_s_words_when_no_door_opens(tmp_path):
    """fw-27 (1): the step's entry of a refused door action carries its refusal's words (fw-32 (c), approved 2026-11-10);
    an opened door's entry is the action's echo alone."""
    from mapnav_agent import tools as T
    answers = [SimpleNamespace(ok=False, text=T.OPEN_DOOR_REFUSAL), SimpleNamespace(ok=True, text="opened")]
    env, _ = an_env(tmp_path, step_actions=("open_door",), calls=SimpleNamespace(call=lambda request: answers.pop(0)),
                    executor=_at(1.0))
    assert env.act("open_door", True)["entry"] == {"open_door": True, "refused": T.OPEN_DOOR_REFUSAL}
    assert env.act("open_door", True)["entry"] == {"open_door": True}


def test_a_call_holds_the_pictures_and_channels_of_the_results_told_when_it_began_whatever_ran_meanwhile(tmp_path):
    """On a fast endpoint the next reply's tool can run before MIP's recorder tells the env the results the client sent (the race of
    11 Nov: call 2's record took the map turn's picture too). Forced here without a clock: reply 1's step runs and is answered; reply
    2's map runs and is answered before the step's result is told. Call 2 holds the step's channels and no picture; call 3 the map:
    its picture, its channels, its tool result, in its record, its start row and trip_pictures alike."""
    from PIL import Image
    from mip_nav import client_text
    plan = tmp_path / "map.jpg"
    Image.new("RGB", (64, 48), (240, 240, 240)).save(plan)
    calls = SimpleNamespace(call=lambda request: SimpleNamespace(ok=True, problems=(), text="", value={}))
    env, trip = an_env(tmp_path, ledger=Ledger(BudgetLimits()), sent_map={"sent": str(plan)}, calls=calls,
                       sees=("request", "map_image", "tool_result:observe", "tool_result:step", "odometry"))
    env._run = lambda kind, value: {kind: value}          # the step's action, not the point controller's: no motion is held here
    trip.map_turn_text = None
    env.told("the briefing", tools=[], asks=True)
    env.replied(TOKENS, 0.5, "s1", "reply 1")
    step = env.called("step", {"actions": [{"walk": 1}]})["seq"]
    env.act("walk", 1)
    env.answered(step, "step", "walked")
    seen = env.called("observe", {"target": "map"})["seq"]          # reply 2's tool, before reply 1's result is told
    assert env.map()["jpeg"]
    env.told("walked", asks=True)                                    # the recorder tells the step's result: call 2 begins
    env.answered(seen, "observe", "your map:")
    env.replied(TOKENS, 0.5, "s1", "reply 2")
    env.told("your map:", asks=True)                                 # the map's result: call 3 begins
    starts = [row["data"] for row in rows(tmp_path) if row["phase"] == "start"]
    size = plan.stat().st_size
    assert [(s["images"], s["image_bytes"], s["session_image_bytes"]) for s in starts] == [(0, 0, 0), (0, 0, 0), (1, size, size)]
    assert starts[1]["channels"] == ["odometry", "tool_result:step"]
    assert starts[2]["channels"] == ["map_image", "tool_result:observe"]
    assert client_text.trip_pictures(tmp_path) == [[], [], [str(plan)]]
    used = [json.loads((tmp_path / "navigator" / "calls" / f"{n:04d}" / "tools.json").read_text())["tools_used"] for n in (1, 2, 3)]
    assert [[u["tool"] for u in call] for call in used] == [[], ["step"], ["observe"]]
