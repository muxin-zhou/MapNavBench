"""The command contract every harness keeps (``mapnav_agent.command``), as checks a harness's tests run through
its own ``main``: the refusals before any record, the one-line messages and the exit statuses of ``navigate``, and the
``budgets`` and ``describe`` commands.

A harness describes its command for these checks once (``Command``): its ``main`` and ``Contract``, a valid navigate
argv for a test folder (with both authorization flags and a map the method's parse cache holds,
``mapnav_toolkit.testing.fixtures.area_c_map``; a trip that ran wrote which parse it used, ``map_parse.json``, when
the run reads one, ``Contract.reads_map_parse_in``, and none otherwise) and a ``stub`` that replaces its model
gateways, clients, executor and trip with stand-ins: each ``Part`` the harness opens is appended to ``parts``, the
executor's connection raises ``connect_error`` when one is given, and the trip returns ``trip()``. Its tests then run
``check_navigate(command, case, ...)`` for every case of ``NAVIGATE_CASES``, ``check_budgets(command, ...)`` and
``check_describe(command, ...)``. A navigate case runs with the keys of the providers the harness's roles use by
default set (``set_keys``) and no other provider's key.

The navigate cases stand in for the trip, so the records a real trip leaves are checked apart: a harness's suite runs
``check_arrival_event(records)`` on the records folder of its real trips, one that ends with a declared arrival and
one that does not: exactly one ``ARRIVAL_DECLARED`` event when ``result.json`` declares arrival, carrying the
termination, and none otherwise (the runner holds every run to the same rule: ``mapnav_runner.scoring.arrival_check``).
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Callable
import uuid

import pytest

from mapnav_toolkit import map_parse
from mapnav_toolkit.decisions import DECISION_FAMILIES, PROVIDERS
from ..config import CAP_FIELDS, Contract, Role, option_flags, providers_used
from ..gateways import MODEL_FAMILIES
from ..jsonl import jsonl_lines
from ..protocol import ARRIVAL_DECLARED, INTERRUPTED, RESULT_FILE

SECRET = "sk-contract-not-a-real-key"
CAPS = {"max_wall_s": 600.0, "max_walk_m": 50.0, "max_model_calls": 9, "max_cost_usd": 1.5}   # a run's --caps


class Part:
    """A stand-in gateway, client or executor: it only records that it was closed."""

    def __init__(self, name: str):
        self.name, self.closed = name, False

    def close(self) -> None:
        self.closed = True


@dataclass
class Command:
    main: Callable[[list], int]
    contract: Contract
    argv: Callable[[Path], list]            # a valid `navigate` argv in this folder, with --execute and
                                            # --allow-model-calls; its --records is ``records(folder)``
    stub: Callable[..., None]               # stub(monkeypatch, parts, trip, connect_error)
    records: Callable[[Path], Path] = lambda folder: folder / "trip"


def without(argv: list, flag: str) -> list:
    assert argv.count(flag) == 1, flag
    return [a for a in argv if a != flag]


def replaced(argv: list, flag: str, value: str) -> list:
    at = argv.index(flag)
    return argv[:at + 1] + [value] + argv[at + 2:]


def given(argv: list, flag: str, value: str) -> list:
    """The argv with ``flag value``: replaced where the flag is, appended where it is not."""
    return replaced(argv, flag, value) if flag in argv else argv + [flag, value]


def appended(argv: list, *extra: str) -> list:
    return argv + list(extra)


def used_records(folder: Path, argv: list, contract: Contract) -> list:
    records = Path(argv[argv.index("--records") + 1])
    records.mkdir(parents=True)
    (records / "earlier.txt").write_text("an earlier trip")
    return argv


def missing(flag: str) -> Callable[[Path, list, Contract], list]:
    return lambda folder, argv, contract: replaced(argv, flag, str(folder / "missing.file"))


def unparsed_map(folder: Path, argv: list, contract: Contract) -> list:
    """A map the method's parse cache does not hold (``mapnav_toolkit.map_parse``): no fallback to another parse."""
    (folder / "unparsed.png").write_bytes(b"a map nobody parsed")
    return replaced(argv, "--map", str(folder / "unparsed.png"))


def unparsed_picture(folder: Path, argv: list, contract: Contract) -> list:
    """A real picture of the map that the method's parse cache does not hold (the map with one pixel changed): a
    harness that reads no parse of the map runs on it."""
    from PIL import Image
    with Image.open(argv[argv.index("--map") + 1]) as image:
        picture = image.convert("RGB")
    picture.putpixel((0, 0), tuple(255 - value for value in picture.getpixel((0, 0))))
    picture.save(folder / "unparsed.png")
    return replaced(argv, "--map", str(folder / "unparsed.png"))


def cli_role(contract: Contract) -> Role:
    return next(role for role in contract.roles if role.cli)


def api_role(contract: Contract) -> Role:
    return next(role for role in contract.roles if not role.cli)


def last_api_role(contract: Contract) -> Role:
    return [role for role in contract.roles if not role.cli][-1]


def family_model(provider: str) -> str:
    """A model id that names ``provider`` by its family (``decisions.DECISION_FAMILIES``)."""
    return next(f"{family}-contract-test" for family, name in DECISION_FAMILIES.items() if name == provider)


def default_providers(contract: Contract) -> list:
    """The providers the harness's API roles run at by default (their keys are the ones a default run needs)."""
    return providers_used(contract.roles, {role.name: role.resolve() for role in contract.roles})


def set_keys(monkeypatch, contract: Contract, value: str = SECRET) -> None:
    """The key of every provider the harness's roles use by default, in its environment variable; no other key."""
    for provider in PROVIDERS.values():
        monkeypatch.delenv(provider.key_env, raising=False)
    for name in default_providers(contract):
        monkeypatch.setenv(PROVIDERS[name].key_env, value)


def other_provider(contract: Contract) -> str | None:
    """A provider no default role uses whose models a model id can name (its key is not set), or None."""
    return next((name for name in DECISION_FAMILIES.values() if name not in default_providers(contract)), None)


def without_the_key(folder: Path, argv: list, contract: Contract) -> tuple:
    """The argv as it is, with the key of the first API role's provider unset."""
    return argv, [PROVIDERS[api_role(contract).resolve()["backend"]].key_env]


def model_of_another_provider(folder: Path, argv: list, contract: Contract) -> list:
    """The first API role at its default model's provider, given a model whose id names another provider."""
    role = api_role(contract)
    provider = role.resolve()["backend"]
    other = next(name for name in DECISION_FAMILIES.values() if name != provider)
    return given(given(argv, role.flag("backend"), provider), role.flag("model"), family_model(other))


def model_whose_key_is_unset(folder: Path, argv: list, contract: Contract) -> list:
    """The last API role given a model of a provider no default role uses (that provider's key is not set): with
    several API roles, the first is the one the other cases spoil, and every role's provider needs its key."""
    role, provider = last_api_role(contract), other_provider(contract)
    return given(given(argv, role.flag("backend"), provider), role.flag("model"), family_model(provider))


def float_budget(contract: Contract) -> str | None:
    """The harness's first budget field that holds a float (None: its budgets are all counts)."""
    return next((f.name for f in dataclasses.fields(contract.budgets_class)
                 if isinstance(getattr(contract.budgets_class(), f.name), float)), None)


def capped_budget(contract: Contract) -> str | None:
    """The harness's budget field named like a cap (``config.CAP_FIELDS``), or None."""
    return next((f.name for f in dataclasses.fields(contract.budgets_class) if f.name in CAP_FIELDS), None)


def caps_with(**changed) -> str:
    """--caps: ``CAPS`` with ``changed`` (a value None: that cap left out)."""
    return json.dumps({k: v for k, v in {**CAPS, **changed}.items() if v is not None})


def model_of_another_backend(folder: Path, argv: list, contract: Contract) -> list:
    """The first CLI role on its default model's backend, given a model whose id names another backend."""
    role = cli_role(contract)
    backend = role.resolve()["backend"]
    prefix = next(p for p, family in MODEL_FAMILIES.items() if family.backend != backend)
    return given(given(argv, role.flag("backend"), backend), role.flag("model"), f"{prefix}contract-test")


# A refusal: how the argv is spoiled (a spoil may also return the environment variables it unsets), and the words the
# one-line message must hold (or a function of the contract giving them).
REFUSALS = {
    "without --execute": (lambda folder, argv, contract: without(argv, "--execute"), "--execute"),
    "without --allow-model-calls": (lambda folder, argv, contract: without(argv, "--allow-model-calls"),
                                    "--allow-model-calls"),
    "without a decision model's key": (without_the_key,
                                       lambda contract: PROVIDERS[api_role(contract).resolve()["backend"]].key_env),
    "with a model whose provider's key is unset": (model_whose_key_is_unset,
                                                   lambda contract: PROVIDERS[other_provider(contract)].key_env),
    "with a model of another provider": (model_of_another_provider, "contract-test' runs on"),
    "with a used records folder": (used_records, "not empty"),
    "with a missing map": (missing("--map"), "--map"),
    "with a map the parse cache does not hold": (unparsed_map, "parse cache holds no parse of the map unparsed.png"),
    "with a topology given": (lambda folder, argv, contract: appended(argv, "--topology", str(folder / "t.json")),
                              "unrecognized arguments: --topology"),
    "with a missing adapter configuration": (missing("--adapter-config"), "--adapter-config"),
    "with an empty request": (lambda folder, argv, contract: replaced(argv, "--request", "   "), "request is empty"),
    "with an empty level": (lambda folder, argv, contract: replaced(argv, "--level", " "), "--level is empty"),
    "with a start pose that is not numbers": (
        lambda folder, argv, contract: replaced(argv, "--start-pose-map",
                                                '{"fx": true, "fy": 0.5, "heading_map_deg": 90}'),
        "--start-pose-map needs numeric fx, fy and heading_map_deg"),
    "with a seed that is not an integer": (lambda folder, argv, contract: replaced(argv, "--seed", "1.5"),
                                           "--seed: invalid int value: '1.5'"),
    "with an episode id that is blank": (lambda folder, argv, contract: replaced(argv, "--episode-id", " "),
                                         "--episode-id is the episode's public id"),
    "with a repeat below zero": (lambda folder, argv, contract: replaced(argv, "--repeat", "-1"),
                                 "--repeat is a whole number from 0"),
    "with a missing oracle socket": (lambda folder, argv, contract: given(argv, "--oracle-socket",
                                                                          str(folder / "missing.file")),
                                     "--oracle-socket"),
    "with a robot card that does not load": (lambda folder, argv, contract: given(argv, "--robot-card",
                                                                                 str(folder / "missing_card.json")),
                                             "--robot-card"),
    "with a model of another backend": (model_of_another_backend, "contract-test' runs on"),
    "with a gateway option that is not KEY=VALUE": (
        lambda folder, argv, contract: appended(argv, cli_role(contract).flag("option"), "novalue"),
        "-option 'novalue' is not KEY=VALUE"),
    "with an unknown budget": (lambda folder, argv, contract: appended(argv, "--budgets", '{"no_such_budget": 1}'),
                               "unknown budget fields: ['no_such_budget']"),
    "with a budget of the wrong type": (
        lambda folder, argv, contract: appended(argv, "--budgets", json.dumps({float_budget(contract): "long"})),
        lambda contract: f"budget {float_budget(contract)} must be a non-negative float"),
    "with a negative budget": (
        lambda folder, argv, contract: appended(argv, "--budgets", json.dumps({float_budget(contract): -1})),
        lambda contract: f"budget {float_budget(contract)} must be a non-negative float"),
    "with budgets that are not JSON": (lambda folder, argv, contract: appended(argv, "--budgets", "{max_stops: 1}"),
                                       "--budgets is not a JSON object"),
    "with caps that are not JSON": (lambda folder, argv, contract: appended(argv, "--caps", "{max_wall_s: 1}"),
                                    "--caps is not a JSON object"),
    "with caps that are not an object": (lambda folder, argv, contract: appended(argv, "--caps", "[600]"),
                                         "--caps must be a JSON object"),
    "with an unknown cap": (lambda folder, argv, contract: appended(argv, "--caps", caps_with(max_stops=3)),
                            "--caps names exactly the caps ['max_wall_s', 'max_walk_m', 'max_model_calls', "
                            "'max_cost_usd'] (unknown ['max_stops'])"),
    "with a cap missing": (lambda folder, argv, contract: appended(argv, "--caps", caps_with(max_cost_usd=None)),
                           "(missing ['max_cost_usd'])"),
    "with a cap that is not positive": (
        lambda folder, argv, contract: appended(argv, "--caps", caps_with(max_walk_m=0)),
        "cap max_walk_m must be a positive number, not 0"),
    "with a fractional model-call cap": (
        lambda folder, argv, contract: appended(argv, "--caps", caps_with(max_model_calls=2.5)),
        "cap max_model_calls must be a positive integer, not 2.5"),
    "with a cap in the budgets under caps": (
        lambda folder, argv, contract: appended(argv, "--caps", caps_with(), "--budgets",
                                                json.dumps({capped_budget(contract): 60})),
        lambda contract: f"--budgets names the caps ['{capped_budget(contract)}']: under --caps a cap is given there "
                         "only"),
    "with a non-positive model timeout": (lambda folder, argv, contract: appended(argv, "--model-timeout-s", "0"),
                                          "--model-timeout-s must be positive"),
    "with a success radius that is not positive": (
        lambda folder, argv, contract: given(argv, "--success-radius-m", "0"),
        "--success-radius-m must be a positive number, not 0"),
    "with an unknown flag": (lambda folder, argv, contract: appended(argv, "--no-such-flag"),
                             "unrecognized arguments: --no-such-flag"),
    "with an abbreviated flag": (lambda folder, argv, contract: appended(argv, "--model-timeout", "60"),
                                 "unrecognized arguments: --model-timeout"),
    "with a plug-in that cannot be imported": (
        lambda folder, argv, contract: appended(argv, "--plugin", "no_such_plugin_module_anywhere"),
        "--plugin plugin.import_failed: no_such_plugin_module_anywhere: ModuleNotFoundError"),
}
# A trip that ran (or a setup that failed): what the stand-in trip does, and the exit status and message.
OUTCOMES = {
    "arrival": (lambda: {"termination": "arrival_declared", "declared_arrival": True}, 0, None),
    "ended without arrival": (lambda: {"termination": "max_stops", "declared_arrival": False}, 1, None),
    "interrupted trip": (lambda: {"termination": INTERRUPTED, "declared_arrival": False}, 130, None),
    "interrupted setup": ("interrupt", 130, "interrupted"),
    "setup error": ("error", 2, "error"),
    "arrival with a plug-in": ("plugin", 0, None),      # --plugin MODULE: imported before the trip
    "arrival under caps": ("caps", 0, None),            # --caps CAPS: the trip runs under them
    "arrival under the runner's caps": ("runner_caps", 0, None),   # --caps with the walk cap null, as the runner gives
    "arrival told the success radius": ("success_radius", 0, None),     # --success-radius-m, as the runner gives it
    # a harness that reads no parse of the map runs on a map the parse cache does not hold, and records none
    "arrival on a map the parse cache does not hold": ("unparsed_map", 0, None),
    # a harness that reads one runs on such a map too when the run shows none (owner decision O70), and records none
    "arrival on a map the parse cache does not hold, in a run that shows none": ("no_map_run", 0, None),
    # a harness with no role calls no model: --execute alone runs its trip
    "arrival without --allow-model-calls": ("no_model_flag", 0, None),
}
NAVIGATE_CASES = tuple(REFUSALS) + tuple(OUTCOMES)
# A case that applies only to a harness whose contract has what it spoils.
NEEDS = {"without --allow-model-calls": ("has no model role", lambda contract: bool(contract.roles)),
         "with a map the parse cache does not hold": ("reads no parse of the map",
                                                      lambda contract: contract.reads_map_parse),
         "arrival on a map the parse cache does not hold": ("reads a parse of the map",
                                                            lambda contract: not contract.reads_map_parse),
         "arrival on a map the parse cache does not hold, in a run that shows none": (
             "reads no parse of the map, or has no option whose runs show none",
             lambda contract: contract.reads_map_parse and bool(no_map_choices(contract))),
         "arrival without --allow-model-calls": ("has a model role", lambda contract: not contract.roles),
         "with a seed that is not an integer": ("takes no --seed", lambda contract: "seed" in contract.inputs),
         "with an episode id that is blank": ("takes no --episode-id", lambda contract: "episode" in contract.inputs),
         "with a repeat below zero": ("takes no --repeat", lambda contract: "episode" in contract.inputs),
         "with a missing oracle socket": ("takes no --oracle-socket", lambda contract: "oracle" in contract.inputs),
         "with a robot card that does not load": ("takes no --robot-card",
                                                  lambda contract: "robot_card" in contract.inputs),
         "with a budget of the wrong type": ("has no float budget",
                                             lambda contract: float_budget(contract) is not None),
         "with a negative budget": ("has no float budget", lambda contract: float_budget(contract) is not None),
         "with an empty level": ("takes no --level", lambda contract: "level" in contract.inputs),
         "with a start pose that is not numbers": ("takes no --start-pose-map",
                                                   lambda contract: "start_pose_map" in contract.inputs),
         "with a model of another backend": ("has no CLI role", lambda contract: any(r.cli for r in contract.roles)),
         "with a cap in the budgets under caps": ("has no budget named like a cap",
                                                  lambda contract: capped_budget(contract) is not None),
         "with a gateway option that is not KEY=VALUE": ("has no CLI role",
                                                         lambda contract: any(r.cli for r in contract.roles)),
         "without a decision model's key": ("has no API role",
                                            lambda contract: any(not r.cli for r in contract.roles)),
         "with a model of another provider": ("has no API role",
                                              lambda contract: any(not r.cli for r in contract.roles)),
         "with a model whose provider's key is unset": (
             "has no API role, or its roles use every provider by default",
             lambda contract: any(not r.cli for r in contract.roles) and other_provider(contract) is not None)}


def no_map_choices(contract: Contract) -> list:
    """The (option, value) pairs whose runs show no map: the contract's ``map_free_option`` and ``blank_map_option``."""
    return [chosen for chosen in (contract.map_free_option, contract.blank_map_option) if chosen is not None]


def _one_line(err: str) -> dict:
    lines = jsonl_lines(err.strip())
    assert len(lines) == 1, f"one line expected on stderr, got: {err!r}"
    return json.loads(lines[0])


def run(main: Callable[[list], int], argv: list) -> int:
    """The exit status ``python -m <harness>`` would give (an argument error exits from inside the parser)."""
    try:
        return main(argv)
    except SystemExit as exc:
        return exc.code


def _arm(command: Command, monkeypatch, behaviour, connect_error=None) -> tuple[list, list]:
    parts, trips = [], []

    def trip():
        trips.append(1)
        return behaviour()

    command.stub(monkeypatch, parts, trip, connect_error)
    return parts, trips


def check_navigate(command: Command, case: str, folder: Path, monkeypatch, capsys) -> None:
    """One case of the navigate contract, through the harness's own ``main``."""
    set_keys(monkeypatch, command.contract)
    argv = command.argv(folder)
    records = command.records(folder)
    assert argv.count("--execute") == argv.count("--allow-model-calls") == 1 and not records.exists()
    if case in NEEDS and not NEEDS[case][1](command.contract):
        pytest.skip(f"this design {NEEDS[case][0]}")
    if case in REFUSALS:
        spoil, words = REFUSALS[case]
        argv, unset = (lambda out: out if isinstance(out, tuple) else (out, []))(spoil(folder, argv, command.contract))
        for variable in unset:
            monkeypatch.delenv(variable)
        words = words(command.contract) if callable(words) else words
        before = sorted(p.relative_to(folder) for p in folder.rglob("*"))
        parts, trips = _arm(command, monkeypatch, lambda: {"termination": "arrival_declared",
                                                            "declared_arrival": True})
        assert run(command.main, argv) == 2
        out = capsys.readouterr()
        message = _one_line(out.err)
        assert message["status"] == "refused" and words in message["message"], message
        assert SECRET not in out.err + out.out
        assert sorted(p.relative_to(folder) for p in folder.rglob("*")) == before   # no record written
        assert not parts and not trips
        return
    behaviour, code, status = OUTCOMES[case]
    if behaviour == "no_model_flag":
        parts, trips = _arm(command, monkeypatch, lambda: {"termination": "arrival_declared", "declared_arrival": True})
        assert run(command.main, without(argv, "--allow-model-calls")) == code
        out = capsys.readouterr()
        assert trips == [1] and out.err == "" and json.loads(out.out)["termination"] == "arrival_declared"
        return
    if behaviour == "plugin":
        module = f"contract_plugin_{uuid.uuid4().hex}"
        (folder / "plugins").mkdir()
        (folder / "plugins" / f"{module}.py").write_text("IMPORTED = True\n")
        monkeypatch.syspath_prepend(str(folder / "plugins"))
        imported = []
        parts, trips = _arm(command, monkeypatch, lambda: imported.append(module in sys.modules) or {
            "termination": "arrival_declared", "declared_arrival": True})
        try:
            assert run(command.main, appended(argv, "--plugin", module)) == code
        finally:
            sys.modules.pop(module, None)
        out = capsys.readouterr()
        assert imported == [True] and out.err == "" and json.loads(out.out)["termination"] == "arrival_declared"
        return
    if behaviour == "unparsed_map":
        parts, trips = _arm(command, monkeypatch, lambda: {"termination": "arrival_declared", "declared_arrival": True})
        assert run(command.main, unparsed_picture(folder, argv, command.contract)) == code
        out = capsys.readouterr()
        assert trips == [1] and out.err == "" and json.loads(out.out)["termination"] == "arrival_declared"
        assert not (records / map_parse.RECORD).exists(), "a harness that reads no parse records none"
        return
    if behaviour == "no_map_run":
        for name, value in no_map_choices(command.contract):
            run_folder = folder / value
            run_folder.mkdir()
            option = next(o for o in command.contract.options if o.name == name)
            run_argv = unparsed_picture(run_folder, command.argv(run_folder), command.contract)
            parts, trips = _arm(command, monkeypatch, lambda: {"termination": "arrival_declared",
                                                                "declared_arrival": True})
            assert run(command.main, appended(run_argv, *option_flags((option,), {name: value}))) == code
            out = capsys.readouterr()
            assert trips == [1] and out.err == "" and json.loads(out.out)["termination"] == "arrival_declared"
            assert not (command.records(run_folder) / map_parse.RECORD).exists(), f"a run of {name}={value} reads none"
        return
    if behaviour in ("caps", "runner_caps", "success_radius"):     # the runner's: the walk cap null, the radius told
        parts, trips = _arm(command, monkeypatch, lambda: {"termination": "arrival_declared", "declared_arrival": True})
        caps = caps_with() if behaviour == "caps" else json.dumps({**CAPS, "max_walk_m": None})
        given_argv = (given(argv, "--success-radius-m", "3") if behaviour == "success_radius" else
                      appended(argv, "--caps", caps))
        assert run(command.main, given_argv) == code
        out = capsys.readouterr()
        assert trips == [1] and out.err == "" and json.loads(out.out)["termination"] == "arrival_declared"
        return
    if behaviour in ("interrupt", "error"):
        exc = KeyboardInterrupt() if behaviour == "interrupt" else RuntimeError("the executor could not connect")
        parts, trips = _arm(command, monkeypatch, dict, connect_error=exc)
        assert run(command.main, argv) == code
        message = _one_line(capsys.readouterr().err)
        assert message["status"] == status and not trips
        if status == "error":
            assert message == {"status": "error", "type": "RuntimeError", "message": "the executor could not connect"}
        # a harness with no role may open nothing before its executor (no gateway): then there is nothing to close
        assert (parts or not command.contract.roles) and all(part.closed for part in parts), \
            "the parts opened before the failure are closed"
        return
    parts, trips = _arm(command, monkeypatch, behaviour)
    assert run(command.main, argv) == code
    out = capsys.readouterr()
    assert trips == [1] and out.err == "" and json.loads(out.out)["termination"] == behaviour()["termination"]
    if not command.contract.reads_map_parse:                    # it was handed no parse, and records none
        assert not (records / map_parse.RECORD).exists(), "a harness that reads no parse records none"
        return
    used = json.loads((records / map_parse.RECORD).read_text())       # which parse of the map the trip used
    assert used["key"]["map_image_sha256"] == map_parse.sha256_of(argv[argv.index("--map") + 1])
    assert used["model_called"] is False and used["topology_sha256"]


def check_arrival_event(records: Path) -> dict | None:
    """A real trip's records folder keeps the arrival contract: ``result.json``'s ``declared_arrival`` true <=> exactly
    one ``ARRIVAL_DECLARED`` event in ``events.jsonl``, written before the trip's ``trip_end`` and carrying the
    result's termination. Returns that event (None when no arrival was declared)."""
    result = json.loads((records / RESULT_FILE).read_text())
    events = [json.loads(line) for line in jsonl_lines((records / "events.jsonl").read_text()) if line.strip()]
    arrivals = [i for i, e in enumerate(events) if e["kind"] == ARRIVAL_DECLARED]
    if not result["declared_arrival"]:
        assert arrivals == [], f"{len(arrivals)} {ARRIVAL_DECLARED} event(s) without a declared arrival"
        return None
    assert len(arrivals) == 1, f"{len(arrivals)} {ARRIVAL_DECLARED} event(s) for one declared arrival"
    event = events[arrivals[0]]
    assert event["data"]["termination"] == result["termination"], event
    ends = [i for i, e in enumerate(events) if e["kind"] == "trip_end"]
    assert ends and arrivals[0] < ends[-1], "the arrival event comes before the trip's end"
    return event


def runner_commands(golden: Path, design: str) -> list:
    """The navigate argv lists the runner builds for ``design`` (its A-vs-A data, which the runner's tests hold equal to
    what it builds): ``python -m <harness>`` stripped."""
    cases = json.loads(Path(golden).read_text())["cases"]
    out = [case["command"][3:] for case in cases if case["design"] == design]
    assert out and all(argv[0] == "navigate" for argv in out)
    return out


def check_budgets(command: Command, capsys) -> None:
    """``budgets`` prints the defaults; ``budgets --check`` the resolved budgets, or refuses in one line."""
    defaults = dataclasses.asdict(command.contract.budgets_class())
    assert run(command.main, ["budgets"]) == 0 and json.loads(capsys.readouterr().out) == defaults
    for name, value in defaults.items():
        changed = value + 1 if isinstance(value, int) else value + 0.5
        assert run(command.main, ["budgets", "--check", json.dumps({name: changed})]) == 0
        assert json.loads(capsys.readouterr().out) == {**defaults, name: changed}
        if isinstance(value, int):   # an int budget refuses a fraction; a float budget takes an int as it is
            assert run(command.main, ["budgets", "--check", json.dumps({name: 1.5})]) == 2
            assert f"budget {name} must be a non-negative int" in _one_line(capsys.readouterr().err)["message"]
    name = next(iter(defaults))
    for bad, words in (({"no_such_budget": 1}, "unknown budget fields"), ({name: "x"}, f"budget {name} must be"),
                       ({name: -1}, f"budget {name} must be"), ({name: True}, f"budget {name} must be"),
                       ([1], "--check must be a JSON object")):
        assert run(command.main, ["budgets", "--check", json.dumps(bad)]) == 2
        out = capsys.readouterr()
        message = _one_line(out.err)
        assert out.out == "" and message["status"] == "refused" and words in message["message"], message


def _refused(command: Command, argv: list, capsys) -> str:
    assert run(command.main, argv) == 2
    out = capsys.readouterr()
    message = _one_line(out.err)
    assert out.out == "" and message["status"] == "refused", message
    return message["message"]


def check_describe(command: Command, capsys) -> None:
    """``describe`` prints the contract (the runner rebuilds the same roles from it); ``describe --check-options``
    prints every option's value, the defaults filled in, or refuses in one line: not a JSON object, an unknown option,
    a value not in its option's list."""
    contract = command.contract
    assert run(command.main, ["describe"]) == 0
    described = json.loads(capsys.readouterr().out)
    assert described == json.loads(json.dumps(contract.describe()))
    assert [Role.from_dict(role) for role in described["roles"]] == list(contract.roles)
    defaults = {option["name"]: option["values"][0] for option in described["options"]}
    assert run(command.main, ["describe", "--check-options", "{}"]) == 0
    assert json.loads(capsys.readouterr().out) == defaults
    assert "--check-options must be a JSON object" in _refused(command, ["describe", "--check-options", "[1]"], capsys)
    assert "--check-options is not a JSON object" in _refused(command, ["describe", "--check-options", "{x"], capsys)
    assert "unknown options ['no_such_option']" in _refused(
        command, ["describe", "--check-options", '{"no_such_option": "x"}'], capsys)
    for option in described["options"]:
        assert "is not one of" in _refused(
            command, ["describe", "--check-options", json.dumps({option["name"]: "no-such-value"})], capsys)
