"""oracle_route's command (``COMMAND``, which its conformance hook takes) and what it adds to every harness's command
contract (mapnav_agent.command; the contract's own cases, budgets, describe and the runner's pinned commands run over
every registered harness in the root suite, tests/test_harness_conformance.py): a design with no model role (no
gateway, no key, no --allow-model-calls needed), its labelled oracle row (setting oracle-route, channels pose and map,
the relay's socket), and its ledger under the run's caps."""
import json
from pathlib import Path


import mapnav_agent.gateways
import mapnav_eval.sim.client
import mapnav_toolkit.controller
from mapnav_agent.testing.command_contract import Command, Part
from mapnav_toolkit.blocked_check import RuleBlockedCheck
from mapnav_toolkit.decisions import PROVIDERS

import oracle_route.trip
from oracle_route import cli

from mapnav_toolkit.testing.fixtures import area_c_map
from mapnav_toolkit.testing.siblings import sibling

ROOT = Path(__file__).resolve().parents[4]          # this checkout


def argv(folder):
    area_c_map(ROOT, folder)                                    # a map whose parse the parse cache holds
    (folder / "adapter.json").write_text(json.dumps({"socket_path": "/tmp/s"}))
    (folder / "oracle.sock").write_text("")                    # stands in for the relay's socket: it exists
    return ["navigate", "--map", str(folder / "map.png"), "--request", "Go to the cafe", "--oracle-socket", str(folder / "oracle.sock"),
            "--adapter-config", str(folder / "adapter.json"), "--records", str(folder / "trip"),
            "--execute", "--allow-model-calls"]


def no_gateway(*args, **kwargs):
    raise AssertionError("a reference bound builds no model gateway")


def stub(monkeypatch, parts, trip, connect_error):
    def oracle(path):
        parts.append(Part("oracle"))
        return parts[-1]

    def connect(adapter_config, **kwargs):
        if connect_error is not None:
            raise connect_error
        return Part("executor")

    class Trip:
        def __init__(self, **kwargs):
            pass

        def run(self):
            return trip()

    monkeypatch.setattr(mapnav_agent.gateways, "make_gateway", no_gateway)
    monkeypatch.setattr(mapnav_eval.sim.client, "OracleClient", oracle)
    monkeypatch.setattr(mapnav_toolkit.controller, "connect", connect)
    monkeypatch.setattr(oracle_route.trip, "OracleRouteTrip", Trip)


COMMAND = Command(main=cli.main, contract=cli.CONTRACT, argv=argv, stub=stub)


def test_it_declares_no_model_and_its_oracle_row():
    described = cli.CONTRACT.describe()
    assert described["roles"] == [] and described["pending_kinds"] == []
    assert described["settings"] == ["oracle-route"] and described["oracle_channels"] == ["pose", "map"]
    assert described["inputs"] == ["oracle"]


def test_no_model_can_be_called(tmp_path, monkeypatch, capsys):
    """No gateway is built and no provider key is read or needed (none is set); the controller gets the model-free
    go-around rule and no blocked-check model; the trip gets the relay's client, the map's size and the ledger's
    limits from the one function that makes them."""
    for provider in PROVIDERS.values():
        monkeypatch.delenv(provider.key_env, raising=False)
    seen, trips = [], []
    stub(monkeypatch, [], dict, None)
    monkeypatch.setattr(mapnav_toolkit.controller, "connect",
                        lambda adapter_config, **kwargs: seen.append(kwargs) or Part("executor"))
    monkeypatch.setattr(mapnav_eval.sim.client, "OracleClient", lambda path: Part(f"oracle {path}"))

    class Trip:
        def __init__(self, **kwargs):
            trips.append(kwargs)

        def run(self):
            return {"termination": "arrived", "declared_arrival": True}
    monkeypatch.setattr(oracle_route.trip, "OracleRouteTrip", Trip)
    args = [a for a in argv(tmp_path) if a != "--allow-model-calls"]
    assert cli.main(args) == 0
    (kwargs,) = seen
    assert "blocked_check" not in kwargs and isinstance(kwargs["checker"], RuleBlockedCheck)
    assert kwargs["checker"].rule == "feel_around"
    assert kwargs["ledger"].limits == cli.ledger_limits(cli.CONTRACT.budgets_class())
    assert trips[0]["oracle"].name == f"oracle {tmp_path / 'oracle.sock'}" and trips[0]["map_size_px"] == cli.map_size(tmp_path / "map.png")
    assert trips[0]["run_info"]["oracle_channels"] == ["pose", "map"]


def test_the_ledger_limits_never_end_a_trip_before_its_budgets():
    budgets = cli.CONTRACT.budgets_class(max_steps=1000)
    limits = cli.ledger_limits(budgets)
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
    on the command's run ledger, a stand-in relay over that world): --caps max_walk_m below one step stops the first
    step of the route before it moves (the ledger's distance reservation), and the trip ends execution_budget after
    the cap's limit row (the command passes its ledger to the trip, whose executor calls go through loop.execute
    with it); the ledger holds the caps."""
    from mapnav_toolkit.controller import PointController
    from mapnav_toolkit.testing.fake_world import FakeAdapter
    StandInOracle = sibling(__file__, "test_trip_offline").StandInOracle
    oracle = StandInOracle(None, [(0.0, 0.0), (20.0, 0.0)], (20.0, 0.0))
    adapters = []

    def connect(adapter_config, *, ledger, checker, limits, records_dir):
        adapters.append(FakeAdapter([], ledger=ledger))
        oracle.sim = adapters[-1].sim
        return PointController(adapters[-1], checker, limits)

    monkeypatch.setattr(mapnav_agent.gateways, "make_gateway", no_gateway)
    monkeypatch.setattr(mapnav_eval.sim.client, "OracleClient", lambda path: oracle)
    monkeypatch.setattr(mapnav_toolkit.controller, "connect", connect)
    caps = {"max_wall_s": 600.0, "max_walk_m": 0.1, "max_model_calls": 3, "max_cost_usd": 0.5}
    assert cli.main(argv(tmp_path) + ["--caps", json.dumps(caps)]) == 1, capsys.readouterr()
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
