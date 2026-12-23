"""What random_walk's command adds to every harness's command contract (mapnav_agent.command; the contract's own
cases, budgets, describe and the runner's pinned commands run over every registered harness in the root suite,
tests/test_harness_conformance.py): a design with no model role (no gateway, no key, no --allow-model-calls needed)
that runs in U and K and takes the run's seed, and its ledger under the run's caps. Its command (argv, stub) is its
conformance hook's (tests/conformance.py)."""
import json
from pathlib import Path

import pytest

import mapnav_agent.gateways
import mapnav_toolkit.controller
from mapnav_agent.testing.command_contract import Part, run
from mapnav_agent.testing.conformance_suite import load_hook
from mapnav_toolkit.blocked_check import RuleBlockedCheck
from mapnav_toolkit.decisions import PROVIDERS

import random_walk.trip
from random_walk import cli

_HOOK = load_hook(Path(__file__).with_name("conformance.py"), "random_walk_conformance")   # its hook
COMMAND, argv, no_gateway, stub = _HOOK.COMMAND, _HOOK.argv, _HOOK.no_gateway, _HOOK.stub


def test_it_declares_no_model_and_runs_u_and_k():
    described = cli.CONTRACT.describe()
    assert described["roles"] == [] and described["pending_kinds"] == [] and "oracle_channels" not in described
    assert described["settings"] == ["U", "K"] and described["inputs"] == ["start_pose_map", "seed"]


@pytest.mark.parametrize("setting", ["U", "K"])
def test_no_model_can_be_called_and_the_seed_reaches_the_trip(setting, tmp_path, monkeypatch):
    """No gateway is built and no provider key is read or needed (none is set); the controller gets the model-free
    stop rule and no blocked-check model; the trip gets the run's seed (a U run gives no start pose)."""
    for provider in PROVIDERS.values():
        monkeypatch.delenv(provider.key_env, raising=False)
    seen, trips = [], []
    stub(monkeypatch, [], dict, None)
    monkeypatch.setattr(mapnav_toolkit.controller, "connect",
                        lambda adapter_config, **kwargs: seen.append(kwargs) or Part("executor"))

    class Trip:
        def __init__(self, **kwargs):
            trips.append(kwargs)

        def run(self):
            return {"termination": "stopped", "declared_arrival": True}
    monkeypatch.setattr(random_walk.trip, "RandomWalkTrip", Trip)
    args = [a for a in argv(tmp_path) if a != "--allow-model-calls"]
    if setting == "U":
        at = args.index("--start-pose-map")
        args = args[:at] + args[at + 2:]
    assert cli.main(args) == 0
    (kwargs,) = seen
    assert "blocked_check" not in kwargs and isinstance(kwargs["checker"], RuleBlockedCheck)
    assert kwargs["checker"].rule == "stop" and kwargs["ledger"].limits == cli.ledger_limits(cli.CONTRACT.budgets_class())
    assert trips[0]["seed"] == 1863939646 and trips[0]["run_info"]["setting"] == setting


def test_navigate_needs_the_seed(tmp_path, monkeypatch, capsys):
    stub(monkeypatch, [], dict, None)
    args = argv(tmp_path)
    at = args.index("--seed")
    assert run(cli.main, args[:at] + args[at + 2:]) == 2 and not (tmp_path / "trip").exists()
    assert "--seed" in json.loads(capsys.readouterr().err)["message"]


def test_the_ledger_limits_never_end_a_trip_before_its_budgets():
    limits = cli.ledger_limits(cli.CONTRACT.budgets_class(max_actions=2000))
    assert limits.max_actions >= 4000 and limits.max_captures >= 4000


def test_under_caps_the_ledger_and_the_wall_check_take_the_caps():
    """--caps: the run ledger's wall time, distance, model calls and cost are the caps' (mapnav_agent.config.Caps), its
    action and capture counts still this harness's; a hand run keeps the ledger's defaults."""
    from mapnav_agent.config import Caps
    from mapnav_toolkit.runtime import BudgetLimits
    caps = Caps(max_wall_s=600.0, max_walk_m=50.0, max_model_calls=3, max_cost_usd=0.5)
    limits = cli.ledger_limits(cli.CONTRACT.budgets_class(), caps)
    assert (limits.max_wall_s, limits.max_distance_m, limits.max_model_calls, limits.max_cost_usd) == (
        600.0, 50.0, 3, 0.5)
    assert limits.max_actions == cli.ledger_limits(cli.CONTRACT.budgets_class()).max_actions
    assert cli.ledger_limits(cli.CONTRACT.budgets_class()).max_wall_s == BudgetLimits.max_wall_s
    assert "max_wall_s" not in cli.CONTRACT.budgets_class.__dataclass_fields__     # the wall time lives in the caps


def test_the_run_s_caps_reach_the_trip_through_the_command(tmp_path, monkeypatch, capsys):
    """Through the command's own build path (the real trip, the shared point controller over the toolkit's fake world
    on the command's run ledger): --caps max_walk_m below one step stops the first forward step before it moves
    (the ledger's distance reservation), and the trip ends execution_budget after the cap's limit row (the command
    passes its ledger to the trip); the ledger holds the caps."""
    from itertools import islice
    from mapnav_toolkit.controller import PointController
    from mapnav_toolkit.testing.fake_world import FakeAdapter
    adapters = []

    def connect(adapter_config, *, ledger, checker, limits, records_dir):
        adapters.append(FakeAdapter([], ledger=ledger))
        return PointController(adapters[-1], checker, limits)

    monkeypatch.setattr(mapnav_agent.gateways, "make_gateway", no_gateway)
    monkeypatch.setattr(mapnav_toolkit.controller, "connect", connect)
    seed = next(s for s in range(10_000) if next(islice(random_walk.trip.actions(s), 1)) == "forward")
    args = argv(tmp_path)
    args[args.index("--seed") + 1] = str(seed)
    caps = {"max_wall_s": 600.0, "max_walk_m": 0.1, "max_model_calls": 3, "max_cost_usd": 0.5}
    assert cli.main(args + ["--caps", json.dumps(caps)]) == 1, capsys.readouterr()
    result = json.loads((tmp_path / "trip" / "result.json").read_text())
    assert result["termination"] == "execution_budget"
    assert result["details"]["error"]["message"] == "distance_reservation" and adapters[0].sim.walked_m == 0.0
    events = [json.loads(line) for line in (tmp_path / "trip" / "events.jsonl").read_text().splitlines()]
    assert [e["kind"] for e in events][-2:] == ["limit", "trip_end"]     # the command gives the trip its ledger
    assert events[-2]["stop_id"] is None and events[-2]["data"] == {
        "name": "max_walk_m", "value": 0.0, "limit": 0.1, "effect": "ended_trip"}
    limits = json.loads((tmp_path / "trip" / "ledger" / "summary.json").read_text())["limits"]
    assert (limits["max_wall_s"], limits["max_distance_m"], limits["max_model_calls"], limits["max_cost_usd"]) == (
        600.0, 0.1, 3, 0.5)
