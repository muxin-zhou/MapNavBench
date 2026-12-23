"""ideal_reader's command (``COMMAND``, which its conformance hook takes) and what it adds to every harness's command
contract (mapnav_agent.command; the contract's own cases, budgets, describe and the runner's commands run over every
registered harness in the root suite, tests/test_harness_conformance.py): a design with no model role (no gateway,
no key, no --allow-model-calls needed), its labelled oracle row (setting oracle-pose, channel pose, the relay's
socket), the map's reading it plans on (the run's cached parse) and the success radius it stops within."""
import json
from pathlib import Path

import mapnav_agent.gateways
import mapnav_eval.sim.client
import mapnav_toolkit.controller
from mapnav_agent.testing.command_contract import Command, Part
from mapnav_toolkit.blocked_check import RuleBlockedCheck
from mapnav_toolkit.decisions import PROVIDERS
from mapnav_toolkit.testing.fixtures import area_c_map

import ideal_reader.trip
from ideal_reader import cli

ROOT = Path(__file__).resolve().parents[4]          # this checkout


def argv(folder):
    area_c_map(ROOT, folder)                                    # a map whose parse the parse cache holds
    (folder / "adapter.json").write_text(json.dumps({"socket_path": "/tmp/s"}))
    (folder / "oracle.sock").write_text("")                    # stands in for the relay's socket: it exists
    return ["navigate", "--map", str(folder / "map.png"), "--request", "Go to the cafe", "--oracle-socket",
            str(folder / "oracle.sock"), "--success-radius-m", "3.0", "--adapter-config", str(folder / "adapter.json"),
            "--records", str(folder / "trip"), "--execute", "--allow-model-calls"]


def no_gateway(*args, **kwargs):
    raise AssertionError("a reference builds no model gateway")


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
    monkeypatch.setattr(ideal_reader.trip, "IdealReaderTrip", Trip)


COMMAND = Command(main=cli.main, contract=cli.CONTRACT, argv=argv, stub=stub)


def test_it_declares_no_model_and_its_oracle_row():
    described = cli.CONTRACT.describe()
    assert described["roles"] == [] and described["pending_kinds"] == []
    assert described["settings"] == ["oracle-pose"] and described["oracle_channels"] == ["pose"]
    assert described["inputs"] == ["oracle"]


def test_no_model_can_be_called_and_the_trip_gets_the_reading_the_request_and_the_radius(tmp_path, monkeypatch):
    """No gateway is built and no provider key is read; the controller gets the model-free go-around rule; the trip
    gets the relay's client, the run's cached parse (its topology), the request, the radius and the map's size."""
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
    monkeypatch.setattr(ideal_reader.trip, "IdealReaderTrip", Trip)
    args = [a for a in argv(tmp_path) if a != "--allow-model-calls"]
    assert cli.main(args) == 0
    (kwargs,) = seen
    assert isinstance(kwargs["checker"], RuleBlockedCheck) and kwargs["checker"].rule == "feel_around"
    (trip,) = trips
    assert trip["request"] == "Go to the cafe" and trip["success_radius_m"] == 3.0
    assert trip["map_size_px"] == cli.map_size(tmp_path / "map.png") and trip["reading"]["nodes"]
    assert trip["run_info"]["oracle_channels"] == ["pose"] and trip["run_info"]["map_reading"]["cached"] is True
    assert (tmp_path / "trip" / "map_parse.json").is_file()        # which parse the run planned on


def test_a_run_without_the_success_radius_is_refused(tmp_path, monkeypatch, capsys):
    stub(monkeypatch, [], dict, None)
    args = argv(tmp_path)
    k = args.index("--success-radius-m")
    assert cli.main(args[:k] + args[k + 2:]) == 2
    assert "--success-radius-m" in capsys.readouterr().err


def test_the_ledger_limits_never_end_a_trip_before_its_budgets():
    limits = cli.ledger_limits(cli.CONTRACT.budgets_class(max_steps=1000))
    assert limits.max_actions >= 16000 and limits.max_captures >= 16000
    assert "max_wall_s" not in cli.CONTRACT.budgets_class.__dataclass_fields__     # the wall time lives in the caps


def test_the_map_reader_chooses_whose_reading_it_follows(tmp_path, monkeypatch, capsys):
    """0.1.1: map_reader is the contract's reader_option, the switch mip_nav has. model (the default, as every run
    before the switch) reads the parse cache's model entry, drawn the map's exact text (map_parse.DRAWN_STEP). The
    run's map-reading stage asks for that reader's step; a map without that reader's text is refused before any
    record; the option makes no row of its own (the row identity names the reader). A reference follows the text the
    compared runs were sent: the clean round's arms read drawn."""
    import mapnav_toolkit.map_parse as map_parse
    from mapnav_toolkit.map_parse import DRAWN_STEP, PARSE_STEP
    contract, described = cli.CONTRACT, cli.CONTRACT.describe()
    assert contract.reader_option == "map_reader" and described["reader_option"] == "map_reader"
    assert [o["values"] for o in described["options"] if o["name"] == "map_reader"] == [["model", "drawn"]]
    assert contract.reading_step_in({}) == PARSE_STEP == contract.reading_step_in({"map_reader": "model"})
    assert contract.reading_step_in({"map_reader": "drawn"}) == DRAWN_STEP
    assert not described.get("ablations")
    stub(monkeypatch, [], lambda: {"termination": "arrived", "declared_arrival": True}, None)
    asked, real = [], map_parse.read_map
    monkeypatch.setattr(map_parse, "read_map",
                        lambda path, step=PARSE_STEP: asked.append(step) or real(path, step=PARSE_STEP))
    for name in ("a", "b", "c"):
        (tmp_path / name).mkdir()
    assert cli.main(argv(tmp_path / "a")) == 0 and asked == [PARSE_STEP]
    assert cli.main(argv(tmp_path / "b") + ["--map-reader", "drawn"]) == 0 and asked == [PARSE_STEP, DRAWN_STEP]
    monkeypatch.setattr(map_parse, "read_map", real)
    capsys.readouterr()
    # area C's map has a model's reading in the parse cache and no drawn text: refused, and nothing is recorded
    assert cli.main(argv(tmp_path / "c") + ["--map-reader", "drawn"]) == 2
    refused = capsys.readouterr().err
    assert "holds no parse of the map map.png" in refused and "by D-drawn at mapnav-drawn-text" in refused
    assert not (tmp_path / "c" / "trip").exists()
