"""The run's ledger, and nothing of a CLI's own, ends a trip at each of its caps, on both seats alike (clean round W4).

No CLI is handed a money limit of its own (``trip.MipNavTrip._runner`` leaves MIP's ``task.max_budget_usd`` unset): given one, the Claude
CLI tells the model its budget in its environment message and after every tool result, which the Codex CLI never does. So the cost cap,
like every other cap, is the ledger's alone: it charges each call and checks at each call's start and reply.

On the real CLI of each seat and MIP's scripted endpoint (tests/standin.py), which reports no usage: each reply is charged a set price by
wrapping the env's ``replied`` verb (the figure MIP's recorder tells it, from the CLI's session file or Codex rollout on a paid trip), so the
ledger meets the cap after a known number of calls. The wall cap is met by the ledger's clock, moved on an hour at the second reply."""
import json
import time

import pytest
import yaml

from mapnav_toolkit.runtime import BudgetLimits, Ledger

from mip_nav import env as env_module

from standin import kinds, run, tool_rows

SEATS = ("cc", "codex")
LOOK = ["observe", {"target": "world"}]
ARRIVE = ["step", {"actions": [{"declare_arrival": "here"}]}]
MOVES = [LOOK] * 6 + [ARRIVE]
CAP_USD = 5.0                   # a comparison run's cost cap (mapnav_eval.run_config.COMPARISON_CAPS)
PRICE_USD = 2.0                 # what each reply is charged here: the third reaches the cap


def priced_replies(monkeypatch, price: float = PRICE_USD, then=None):
    """Each reply the env is told is charged ``price``; ``then(n)`` is called with the number of replies told so far."""
    told = []
    original = env_module.Map2WorldEnv.replied

    def replied(self, tokens, cost_usd, session_id, reply, model=None):
        told.append(cost_usd)
        if then is not None:
            then(len(told))
        return original(self, tokens, price, session_id, reply, model)

    monkeypatch.setattr(env_module.Map2WorldEnv, "replied", replied)
    return told


def mip_task(trip_dir):
    """The task section of the config MIP's runner resolved for this trip (kept under the trip's mip/)."""
    (config,) = (trip_dir / "mip").glob("*/config.yaml")
    return yaml.safe_load(config.read_text())["task"]


@pytest.mark.parametrize("seat", SEATS)
def test_no_cli_is_handed_a_money_limit_of_its_own(tmp_path, seat):
    """A trip under a comparison run's cost cap hands MIP's runner no task.max_budget_usd, so no CLI holds or tells a budget; the ledger
    keeps the cap (it is the run's: result.json's budgets are the trip's own, the cap the ledger's)."""
    ledger = Ledger(BudgetLimits(max_cost_usd=CAP_USD))
    result, _, _ = run(tmp_path, seat=seat, ledger=ledger, moves=[LOOK, ARRIVE])
    assert result["termination"] == "declared_arrival"
    assert mip_task(tmp_path / "trip").get("max_budget_usd") is None
    assert ledger.limits.max_cost_usd == CAP_USD


@pytest.mark.parametrize("seat", SEATS)
def test_the_ledger_ends_a_trip_at_its_cost_cap(tmp_path, seat, monkeypatch):
    """Each reply charged 2 USD under a 5 USD cap: the third reply brings the ledger to 6 USD and the trip ends there, by the ledger's
    limit row (max_cost_usd), as execution_budget; no fourth call is made, and the arrival the script holds is never reached."""
    told = priced_replies(monkeypatch)
    ledger = Ledger(BudgetLimits(max_cost_usd=CAP_USD))
    result, events, _ = run(tmp_path, seat=seat, ledger=ledger, moves=MOVES)
    assert result["termination"] == "execution_budget" and result["declared_arrival"] is False
    assert [e["data"]["name"] for e in kinds(events, "limit")] == ["max_cost_usd"]
    assert result["details"]["error"]["message"] == "cost_threshold"
    # three calls charged; the reply of a request the CLI sent before the end reached it may still be told, and is charged as no call
    # (env.Map2WorldEnv._reply: the trip has ended; the settle trues the ledger up to the session's totals): a cap is a stop threshold
    assert result["calls"] == 3 and len(told) >= 3
    assert ledger.summary()["cost_usd"] == pytest.approx(3 * PRICE_USD)
    assert len(tool_rows(events)) <= 4
    assert mip_task(tmp_path / "trip").get("max_budget_usd") is None


@pytest.mark.parametrize("seat", SEATS)
def test_control_under_the_cap_the_same_trip_arrives(tmp_path, seat, monkeypatch):
    """The same trip at 0.5 USD a reply stays under the cap (seven replies, 3.5 USD) and ends by its arrival."""
    told = priced_replies(monkeypatch, price=0.5)
    ledger = Ledger(BudgetLimits(max_cost_usd=CAP_USD))
    result, events, _ = run(tmp_path, seat=seat, ledger=ledger, moves=MOVES)
    assert result["termination"] == "declared_arrival" and kinds(events, "limit") == []
    assert ledger.summary()["cost_usd"] == pytest.approx(0.5 * len(told)) and ledger.summary()["cost_usd"] < CAP_USD


@pytest.mark.parametrize("seat", SEATS)
def test_the_ledger_ends_a_trip_at_its_wall_cap(tmp_path, seat, monkeypatch):
    """The ledger's clock moved on past the hour at the second reply: the trip ends there by the wall cap (max_wall_s), as
    execution_budget."""
    late = {"s": 0.0}
    priced_replies(monkeypatch, price=0.0, then=lambda n: late.update(s=7200.0) if n == 2 else None)
    ledger = Ledger(BudgetLimits(max_wall_s=3600.0), clock=lambda: time.monotonic() + late["s"])
    result, events, _ = run(tmp_path, seat=seat, ledger=ledger, moves=MOVES)
    assert result["termination"] == "execution_budget" and result["declared_arrival"] is False
    assert [e["data"]["name"] for e in kinds(events, "limit")] == ["max_wall_s"]
    assert result["details"]["error"]["message"] == "wall_time_limit" and result["calls"] == 2


@pytest.mark.parametrize("seat", SEATS)
def test_the_ledger_ends_a_trip_at_its_walk_cap(tmp_path, seat):
    """A walk of 6 m under a 2 m walk cap: the ledger ends the trip during the walk, as execution_budget, by its limit row."""
    ledger = Ledger(BudgetLimits(max_distance_m=2.0))
    result, events, _ = run(tmp_path, seat=seat, ledger=ledger, moves=[["step", {"actions": [{"walk": 6}]}], ARRIVE])
    assert result["termination"] == "execution_budget" and result["declared_arrival"] is False
    assert [e["data"]["name"] for e in kinds(events, "limit")] == ["max_walk_m"]
    assert json.loads((tmp_path / "trip" / "result.json").read_text())["termination"] == "execution_budget"
