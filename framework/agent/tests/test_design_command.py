"""The command scaffold every design's CLI is built on (mapnav_agent.config, mapnav_agent.command), through a small
design that declares its contract the way hm4, hm_rd and hm_lg do, and its parts on their own: the roles' flags and
model rules, the options and how they reach the command, the contract's own checks, the start pose and the budgets."""
import dataclasses
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys

import pytest

from mapnav_toolkit import map_parse

from mapnav_agent import command, config, protocol
from mapnav_agent.config import CARD, NO_CARD, Contract, Option, Role
from mapnav_toolkit.method_plugins import import_plugins
from mapnav_toolkit.refusal import Refused
from mapnav_toolkit.testing.fixtures import area_c_map

from mapnav_agent.testing.command_contract import (NAVIGATE_CASES, Command, Part, check_budgets, check_describe,
                                                   check_navigate)

ROOT = Path(__file__).resolve().parents[3]          # this checkout


@dataclass(frozen=True)
class ToyBudgets:
    max_stops: int = 60
    max_wall_s: float = 10800.0


NAVIGATOR = Role("navigator", "nav", "the toy navigator", effort="high")
VISION = Role("toy_vision", "toy-vision", "a toy API model", model="jev-toy-1")


def toy_check(args) -> dict:
    if args.loud and args.tone == "calm":
        raise Refused("--loud needs a --tone other than calm")
    return {"checked_tone": args.tone}


CONTRACT = Contract(package="toy", summary="a toy design", settings=("K",), roles=(NAVIGATOR, VISION),
                    budgets_class=ToyBudgets, inputs=("level", "start_pose_map"),
                    options=(Option("tone", "--tone", "how it speaks", values=("calm", "brisk")),
                             Option.switch("loud", "--loud", "it speaks up")),
                    pending_kinds=("trip_start",), check_options=toy_check)


class Toy:
    """A design: a gateway and an executor opened inside closed_on_error, then the trip."""
    connect_error = None
    trip = None
    parts: list = []

    @classmethod
    def navigate(cls, args):
        checked = command.preflight(args, CONTRACT)
        reading = command.map_reading(args, CONTRACT)        # its own map-reading stage (P24): no parse is handed
        checked["records"].mkdir(parents=True)
        reading.parse.write_record(checked["records"])
        with command.closed_on_error() as opened:
            opened.append(Part("gateway"))
            cls.parts.append(opened[-1])
            if cls.connect_error is not None:
                raise cls.connect_error
        return cls.trip()

    @classmethod
    def main(cls, argv):
        return command.main(argv, CONTRACT, navigate=cls.navigate, summary_keys=("termination", "declared_arrival"))


def argv(folder):
    area_c_map(ROOT, folder)
    (folder / "adapter.json").write_text("{}")
    return ["navigate", "--map", str(folder / "map.png"),
            "--adapter-config", str(folder / "adapter.json"), "--records", str(folder / "trip"),
            "--request", "Go to the cafe", "--level", "L2",
            "--start-pose-map", '{"fx": 0.5, "fy": 0.5, "heading_map_deg": 90}', "--execute", "--allow-model-calls"]


def stub(monkeypatch, parts, trip, connect_error):
    monkeypatch.setattr(Toy, "parts", parts)
    monkeypatch.setattr(Toy, "trip", staticmethod(trip))
    monkeypatch.setattr(Toy, "connect_error", connect_error)


COMMAND = Command(main=Toy.main, contract=CONTRACT, argv=argv, stub=stub)


@pytest.mark.parametrize("case", NAVIGATE_CASES)
def test_the_scaffold_keeps_the_contract(case, tmp_path, monkeypatch, capsys):
    check_navigate(COMMAND, case, tmp_path, monkeypatch, capsys)


def test_the_budgets_command(capsys):
    check_budgets(COMMAND, capsys)


def test_the_describe_command(capsys):
    check_describe(COMMAND, capsys)
    assert command.main(["describe", "--check-options", '{"tone": "brisk", "loud": "yes"}'], CONTRACT, navigate=None,
                        summary_keys=()) == 0
    assert json.loads(capsys.readouterr().out) == {"tone": "brisk", "loud": "yes"}
    assert command.main(["describe", "--check-options", '{"loud": "yes"}'], CONTRACT, navigate=None,
                        summary_keys=()) == 2
    message = json.loads(capsys.readouterr().err)["message"]           # the design's own check, the combination named
    assert message == '--loud needs a --tone other than calm (options {"loud": "yes", "tone": "calm"})'


def test_navigate_imports_each_plugin_before_the_trip(tmp_path, monkeypatch, capsys):
    """--plugin MODULE (repeatable): each module once, in the order given, before navigate runs (its inputs may name
    what a plug-in registers); a module that fails to import is a one-line refusal, and navigate never runs."""
    plugins = tmp_path / "plugins"
    plugins.mkdir()
    (plugins / "scaffold_test_log.py").write_text("seen = []\n")
    for name in ("scaffold_test_first", "scaffold_test_second"):
        (plugins / f"{name}.py").write_text(f"import scaffold_test_log\nscaffold_test_log.seen.append({name!r})\n")
    (plugins / "scaffold_test_broken.py").write_text("raise RuntimeError('it registers nothing')\n")
    monkeypatch.syspath_prepend(str(plugins))
    names = ("scaffold_test_log", "scaffold_test_first", "scaffold_test_second", "scaffold_test_broken")
    calls = []

    def navigate(args):
        calls.append((list(sys.modules["scaffold_test_log"].seen), args.plugin))
        return {"termination": "arrival_declared", "declared_arrival": True}
    try:
        assert command.main(argv(tmp_path) + ["--plugin", "scaffold_test_second", "--plugin", "scaffold_test_first",
                                              "--plugin", "scaffold_test_second"], CONTRACT, navigate=navigate,
                            summary_keys=("termination",)) == 0
        assert calls == [(["scaffold_test_second", "scaffold_test_first"],
                          ["scaffold_test_second", "scaffold_test_first", "scaffold_test_second"])]
        capsys.readouterr()
        assert command.main(argv(tmp_path) + ["--plugin", "scaffold_test_broken"], CONTRACT, navigate=navigate,
                            summary_keys=("termination",)) == 2
        assert capsys.readouterr().err.splitlines() == [json.dumps({
            "status": "refused",
            "message": "--plugin plugin.import_failed: scaffold_test_broken: RuntimeError: it registers nothing; fix: "
                       "put the module on the path (PYTHONPATH), or install its distribution with a map2world.<kind> "
                       "entry point"})]
        assert len(calls) == 1
    finally:
        for name in names:
            sys.modules.pop(name, None)


def test_navigate_takes_no_plugin_unless_given():
    assert parse().plugin == [] and parse("--plugin", "a.b", "--plugin", "c").plugin == ["a.b", "c"]
    assert import_plugins([]) == []


def parse(*extra):
    return command.build_parser(CONTRACT).parse_args(["navigate", "--map", "m", "--request", "r",
                                                      "--level", "L1", "--start-pose-map", "{}", "--adapter-config",
                                                      "a", "--records", "d", *extra])


def test_each_role_gets_its_flags():
    """--<stem>-backend and --<stem>-model for every role (a CLI role's backend, an API role's provider);
    --<stem>-effort and --<stem>-option for a CLI role. Nothing is filled in by the parser: the role resolves its
    defaults."""
    args = parse("--nav-backend", "claude", "--nav-model", "claude-x", "--nav-effort", "low", "--nav-option", "a=1",
                 "--toy-vision-backend", "liquid", "--toy-vision-model", "d1-ultra")
    assert (args.nav_backend, args.nav_model, args.nav_effort, args.nav_option) == ("claude", "claude-x", "low",
                                                                                    ["a=1"])
    assert (args.toy_vision_backend, args.toy_vision_model) == ("liquid", "d1-ultra")
    assert (args.tone, args.loud) == ("calm", False)
    assert (parse().nav_backend, parse().nav_model, parse().nav_effort) == (None, None, None)
    assert (parse().toy_vision_backend, parse().toy_vision_model) == (None, None)
    for flag in ("--toy-vision-effort", "--toy-vision-option"):
        with pytest.raises(SystemExit):
            parse(flag, "x")
    for flag, value in (("--nav-backend", "gemini"), ("--nav-backend", "typesafe"), ("--toy-vision-backend", "codex"),
                        ("--toy-vision-backend", "nowhere")):
        with pytest.raises(SystemExit):
            parse(flag, value)


DEFAULT = config.DEFAULT_FRONTIER_MODEL                  # the framework's one default frontier model (gateways)
DEFAULT_BACKEND = config.backend_of(DEFAULT)


@pytest.mark.parametrize("given, expect", [
    ({}, {"model": DEFAULT, "backend": DEFAULT_BACKEND, "effort": "high"}),        # the shared default, its effort
    ({"backend": DEFAULT_BACKEND}, {"model": DEFAULT, "backend": DEFAULT_BACKEND, "effort": "high"}),
    ({"effort": "low"}, {"model": DEFAULT, "backend": DEFAULT_BACKEND, "effort": "low"}),
    ({"model": "gpt-toy"}, {"model": "gpt-toy", "backend": "codex", "effort": "high"}),          # by its id
    ({"model": "claude-toy"}, {"model": "claude-toy", "backend": "claude", "effort": "high"}),
    ({"model": "scripted", "backend": "codex", "effort": "max"}, {"model": "scripted", "backend": "codex",
                                                                  "effort": "max"}),     # no family: its backend
])
def test_a_role_resolves_its_model(given, expect):
    assert NAVIGATOR.resolve(**given) == expect


@pytest.mark.parametrize("given, expect", [
    ({}, {"model": "jev-toy-1", "backend": "typesafe"}),                                # its own default
    ({"backend": "typesafe"}, {"model": "jev-toy-1", "backend": "typesafe"}),
    ({"model": "jev-1.14.0"}, {"model": "jev-1.14.0", "backend": "typesafe"}),          # by its id
    ({"model": "d1"}, {"model": "d1", "backend": "liquid"}),
    ({"model": "d1-ultra"}, {"model": "d1-ultra", "backend": "liquid"}),
    ({"model": "d1-ultra", "backend": "liquid"}, {"model": "d1-ultra", "backend": "liquid"}),
    ({"model": "own-model", "backend": "liquid"}, {"model": "own-model", "backend": "liquid"}),   # no family
])
def test_an_api_role_resolves_its_model_and_provider(given, expect):
    assert VISION.resolve(**given) == expect


def test_an_api_role_takes_every_registered_provider(monkeypatch):
    """No provider list per role: a provider entered in decisions.PROVIDERS with its family in DECISION_FAMILIES runs
    for every API role, by the model's id or given explicitly."""
    from mapnav_toolkit import decisions
    assert VISION.backends == tuple(decisions.PROVIDERS) == ("typesafe", "liquid")
    monkeypatch.setitem(decisions.PROVIDERS, "local", decisions.DecisionProvider("local", "http://localhost:9",
                                                                                 "LOCAL_DECISIONS_KEY"))
    monkeypatch.setitem(decisions.DECISION_FAMILIES, "loc", "local")
    assert "local" in VISION.backends and NAVIGATOR.backends == ("claude", "codex", "jev")
    assert VISION.resolve(model="loc-1") == {"model": "loc-1", "backend": "local"}
    assert VISION.resolve(model="other-1", backend="local") == {"model": "other-1", "backend": "local"}


def test_the_providers_a_run_uses_are_its_api_roles_ones():
    models = {"navigator": NAVIGATOR.resolve(), "toy_vision": VISION.resolve()}
    assert config.providers_used(CONTRACT.roles, models) == ["typesafe"]
    models["toy_vision"] = VISION.resolve(model="d1-ultra")
    assert config.providers_used(CONTRACT.roles, models) == ["liquid"]
    second = Role("second_check", "second-check", "", model="d1")
    both = {**models, "second_check": second.resolve(), "toy_vision": VISION.resolve()}
    assert config.providers_used((NAVIGATOR, VISION, second), both) == ["typesafe", "liquid"]
    assert config.providers_used((NAVIGATOR,), {"navigator": NAVIGATOR.resolve()}) == []


def test_a_frontier_role_on_an_api_backend_needs_its_provider_s_key_and_no_cli():
    """Owner decision O79: a run on Jev's backend reads TypeSafe's key, as an API role's would, and no client: the
    machine's check asks it for the key file and no CLI of that name."""
    jev = {"navigator": NAVIGATOR.resolve(model="jev-1.14.0"), "toy_vision": VISION.resolve(model="d1")}
    assert config.providers_used(CONTRACT.roles, jev) == ["typesafe", "liquid"]
    assert config.cli_backends_used(CONTRACT.roles, jev) == []
    default = {"navigator": NAVIGATOR.resolve(), "toy_vision": VISION.resolve()}
    assert config.providers_used(CONTRACT.roles, default) == ["typesafe"]    # the vision role's alone
    assert config.cli_backends_used(CONTRACT.roles, default) == [DEFAULT_BACKEND]


def test_a_backend_that_takes_no_effort_has_none_and_gives_no_flag():
    """Jev's API has no effort: its resolved model says ``NO_EFFORT``, no flag carries it, and a real effort is refused;
    the word is no effort of a backend that takes one. Claude's and Codex's flags stay as they were."""
    resolved = NAVIGATOR.resolve(model="jev-1.14.0")
    assert resolved == {"model": "jev-1.14.0", "backend": "jev", "effort": config.NO_EFFORT}
    assert NAVIGATOR.resolve(model="jev-1.14.0", effort=config.NO_EFFORT) == resolved
    assert NAVIGATOR.argv(resolved) == ["--nav-backend", "jev", "--nav-model", "jev-1.14.0"]
    with pytest.raises(ValueError, match="backend jev takes no effort, not 'high'"):
        NAVIGATOR.resolve(model="jev-1.14.0", effort="high")
    with pytest.raises(ValueError, match="effort 'none' is not one of"):
        NAVIGATOR.resolve(model="claude-x", effort=config.NO_EFFORT)
    assert NAVIGATOR.argv(NAVIGATOR.resolve(model="gpt-x", effort="low"))[-2:] == ["--nav-effort", "low"]


def test_a_role_runs_the_shared_default_model_whatever_it_is(monkeypatch):
    """No design names a model for a CLI role: its default is the framework's, whichever model that is."""
    assert DEFAULT == "claude-opus-5-5" and NAVIGATOR.model is None
    monkeypatch.setattr(config, "DEFAULT_FRONTIER_MODEL", "gpt-shared-default")
    assert NAVIGATOR.resolve() == {"model": "gpt-shared-default", "backend": "codex", "effort": "high"}
    assert NAVIGATOR.argv(NAVIGATOR.resolve())[:4] == ["--nav-backend", "codex", "--nav-model", "gpt-shared-default"]


def test_a_role_takes_every_registered_backend(monkeypatch):
    """No backend list per role: a backend entered in gateways.BACKENDS with its family in MODEL_FAMILIES runs for
    every CLI role, by the model's id or given explicitly."""
    from mapnav_agent import gateways
    for backend in gateways.BACKENDS:
        prefix = next(p for p, family in gateways.MODEL_FAMILIES.items() if family.backend == backend)
        pinned = gateways.BACKENDS[backend].models         # a backend that runs its own ids alone (Jev's)
        assert NAVIGATOR.resolve(model=pinned[0] if pinned else f"{prefix}x")["backend"] == backend
        assert NAVIGATOR.resolve(model=pinned[0] if pinned else "no-family-x", backend=backend)["backend"] == backend
    monkeypatch.setitem(gateways.BACKENDS, "local", gateways.ClaudeCLIGateway)
    monkeypatch.setitem(gateways.MODEL_FAMILIES, "loc-", gateways.ModelFamily("local", 32_000))
    assert NAVIGATOR.backends == tuple(gateways.BACKENDS) and "local" in NAVIGATOR.backends
    assert NAVIGATOR.resolve(model="loc-7b") == {"model": "loc-7b", "backend": "local", "effort": "high"}
    assert NAVIGATOR.resolve(model="other-7b", backend="local")["backend"] == "local"
    assert "local" not in VISION.backends                     # an API role's backends are the decision providers


@pytest.mark.parametrize("role, given, words", [
    (NAVIGATOR, {"model": "claude-x", "backend": "codex"}, "model 'claude-x' runs on claude, not on codex"),
    (NAVIGATOR, {"model": "gpt-x", "backend": "claude"}, "runs on codex, not on claude"),
    (NAVIGATOR, {"model": "o5-pro"}, "names no backend by its id"),
    (NAVIGATOR, {"model": " "}, "the model id is empty"),
    (NAVIGATOR, {"backend": "gemini"}, "backend 'gemini' is not one of ['claude', 'codex', 'jev']"),
    (NAVIGATOR, {"backend": "codex"}, f"backend 'codex' needs a model of its own: the default model {DEFAULT!r} runs "
                                      f"on {DEFAULT_BACKEND}"),
    (NAVIGATOR, {"effort": "huge"}, "effort 'huge' is not one of"),
    (NAVIGATOR, {"model": "jev-latest"}, "backend jev runs ['jev-1.14.0'], not 'jev-latest'"),
    (NAVIGATOR, {"model": "jev-1.13.0"}, "backend jev runs ['jev-1.14.0'], not 'jev-1.13.0'"),
    (NAVIGATOR, {"model": "own", "backend": "jev"}, "backend jev runs ['jev-1.14.0'], not 'own'"),
    (VISION, {"effort": "high"}, "takes no effort"),
    (VISION, {"backend": "codex"}, "provider 'codex' is not one of ['typesafe', 'liquid']"),
    (VISION, {"model": "d1", "backend": "typesafe"}, "model 'd1' runs on liquid, not on typesafe"),
    (VISION, {"model": "jev-1.14.0", "backend": "liquid"}, "model 'jev-1.14.0' runs on typesafe, not on liquid"),
    (VISION, {"model": "own-model"}, "model 'own-model' names no provider by its id (jev, jev-*: typesafe; d1, d1-*: "
                                     "liquid): give its provider too (one of ['typesafe', 'liquid'])"),
    (VISION, {"model": "d10"}, "model 'd10' names no provider by its id"),
    (VISION, {"backend": "liquid"}, "provider 'liquid' needs a model of its own: the default model 'jev-toy-1' runs "
                                    "on typesafe"),
    (VISION, {"model": ""}, "the model id is empty"),
])
def test_a_role_refuses_a_model_it_cannot_run(role, given, words):
    with pytest.raises(ValueError, match=re.escape(words)):
        role.resolve(**given)


def test_a_model_runs_on_the_backend_its_id_names():
    assert config.backend_of("claude-opus-5-5") == "claude" and config.backend_of("gpt-6-astra") == "codex"
    assert config.backend_of("jev-1.14.0") == "jev" and config.backend_of("o5") is None
    from mapnav_agent.gateways import BACKENDS, MODEL_FAMILIES
    assert {family.backend for family in MODEL_FAMILIES.values()} <= set(BACKENDS)   # each family runs on a backend


def test_a_role_gives_the_command_its_flags():
    resolved = NAVIGATOR.resolve(model="claude-toy")
    assert NAVIGATOR.argv(resolved) == ["--nav-backend", "claude", "--nav-model", "claude-toy", "--nav-effort", "high"]
    assert NAVIGATOR.argv(resolved, "/opt/cli/claude")[-2:] == ["--nav-option", "executable=/opt/cli/claude"]
    assert VISION.argv(VISION.resolve()) == ["--toy-vision-backend", "typesafe", "--toy-vision-model", "jev-toy-1"]
    assert VISION.argv(VISION.resolve(model="d1")) == ["--toy-vision-backend", "liquid", "--toy-vision-model", "d1"]
    with pytest.raises(ValueError, match="only a CLI model takes an executable"):
        VISION.argv(VISION.resolve(), "/opt/cli/x")
    assert Role.from_dict(json.loads(json.dumps(NAVIGATOR.as_dict()))) == NAVIGATOR


@pytest.mark.parametrize("kwargs, words", [
    (dict(name="x", stem="x", help="", effort="low", model="b"), "default effort .* or its one model"),
    (dict(name="x", stem="x", help=""), "default effort .* or its one model"),
    (dict(name="x", stem="x", help="", effort="huge"), "effort 'huge'"),
    (dict(name="x", stem="x", help="", model=" "), "its model id is empty"),
    (dict(name="x", stem="x", help="", model="own-model"), "its model 'own-model' names no provider by its id"),
    (dict(name="X", stem="x", help="", model="jev-m"), "lower-case"),
    (dict(name="x", stem="x_y", help="", model="jev-m"), "lower-case"),
])
def test_a_role_is_declared_whole(kwargs, words):
    with pytest.raises(ValueError, match=words):
        Role(**kwargs)


def test_a_role_declares_no_model_table():
    """A CLI role declares its name, stem, help and default effort only (and what it sees, C9's roles table): no
    default model, no list of backends."""
    assert [f.name for f in dataclasses.fields(Role)] == ["name", "stem", "help", "effort", "model", "sees"]
    for extra in ({"models": {"codex": "gpt-a"}}, {"backend": "codex"}):
        with pytest.raises(TypeError):
            Role("x", "x", "", effort="low", **extra)


def test_an_option_reaches_the_command():
    tone, loud = CONTRACT.options
    assert tone.argv("brisk") == ["--tone", "brisk"] and tone.argv("calm") == ["--tone", "calm"]
    assert loud.argv("yes") == ["--loud"] and loud.argv("no") == []
    assert config.option_flags(CONTRACT.options, {"tone": "calm", "loud": "yes"}) == ["--tone", "calm", "--loud"]
    card = Option.card("robot_card", "--robot-card", "a card")
    from mapnav_toolkit.robot_card import CARDS_DIR
    assert card.argv(NO_CARD) == [] and card.argv("ideal_point") == ["--robot-card",
                                                                     str((CARDS_DIR / "ideal_point.json").resolve())]
    assert Option.from_dict(json.loads(json.dumps(card.as_dict()))).argv("ideal_point") == card.argv("ideal_point")


def test_every_harness_offers_the_blocked_note_option_with_its_own_default():
    """config.blocked_note_option (owner decision N9, 2026-10-21): one option, its default the harness's design's."""
    for default, other in (("measured", "range_free"), ("range_free", "measured")):
        option = config.blocked_note_option(default)
        assert (option.name, option.flag, option.reaches, option.values) == ("blocked_note", "--blocked-note",
                                                                            config.VALUE, (default, other))
        assert option.argv(other) == ["--blocked-note", other]
    with pytest.raises(ValueError, match="the default is one of"):
        config.blocked_note_option("metres")


def test_a_card_option_offers_the_cards_for_simulation(tmp_path, monkeypatch):
    from mapnav_toolkit import robot_card
    card = Option.card("robot_card", "--robot-card", "a card")
    values = card.allowed()
    assert values[0] == NO_CARD and "go2_harness" in values and "b2_unitree" not in values    # real world only
    assert values[1:] == tuple(p.stem for p in sorted(robot_card.CARDS_DIR.glob("*.json"))
                               if "simulation" in robot_card.load_card(p).environments)
    (tmp_path / "broken.json").write_text("{}")
    monkeypatch.setattr(robot_card, "CARDS_DIR", tmp_path)
    with pytest.raises(Refused, match="robot card 'broken'"):
        card.allowed()


@pytest.mark.parametrize("kwargs, words", [
    (dict(name="o", flag="--o", help="", values=()), "distinct values"),
    (dict(name="o", flag="--o", help="", values=("a", "a")), "distinct values"),
    (dict(name="o", flag="o", help="", values=("a",)), "--flag"),
    (dict(name="o", flag="--o", help="", reaches="sideways", values=("a",)), "reaches one of"),
    (dict(name="o", flag="--o", help="", reaches="switch", values=("off", "on")), "a switch takes"),
    (dict(name="o", flag="--o", help="", reaches=CARD, values=("ideal_point",)), "first value is 'none'"),
])
def test_an_option_is_declared_whole(kwargs, words):
    with pytest.raises(ValueError, match=words):
        Option(**kwargs)


@pytest.mark.parametrize("change, words", [
    (dict(settings=()), "its settings are some of"),
    (dict(settings=("X",)), "its settings are some of"),
    (dict(inputs=("level", "colour")), "its inputs are some of"),
    (dict(settings=("U",)), "exactly when it runs in setting K"),
    (dict(roles=(NAVIGATOR, NAVIGATOR)), "role names repeat"),
    (dict(roles=(NAVIGATOR, Role("other", "nav", "", model="jev-m"))), "role stems repeat"),
    (dict(options=(Option.switch("loud", "--loud", ""), Option.switch("loud", "--loud2", ""))), "option names repeat"),
    (dict(roles=()), "only when it has a model role"),
    (dict(settings=("oracle-toy",), inputs=("level",)), "takes the oracle input exactly when"),
    (dict(settings=("oracle-toy",), inputs=("level", "oracle")), "names its oracle channels"),
    (dict(settings=("K", "oracle-toy"), oracle_channels=("pose",)), "takes the oracle input exactly when"),
    (dict(settings=("K", "oracle-one", "oracle-two"), inputs=("level", "start_pose_map", "oracle"),
          oracle_channels=("pose",)), "names each row's channels"),
    (dict(oracle_channels=("pose",)), "exactly when it runs in a labelled oracle setting"),
    (dict(settings=("oracle-Toy",), inputs=("oracle",), oracle_channels=("pose",)), "labelled oracle rows"),
    (dict(settings=("oracle-toy",), inputs=("oracle",), oracle_channels=("pose", "pose")), "oracle channels repeat"),
])
def test_a_contract_is_declared_whole(change, words):
    from dataclasses import replace
    with pytest.raises(ValueError, match=words):
        replace(CONTRACT, **change)


def test_a_map_free_contract_shows_no_role_anything_of_the_map_and_takes_no_input_about_it():
    """``map_free`` (setting U then has no start check, mapnav_runner.gate): only a contract whose roles are shown
    nothing made from the map or placed on it (config.MAP_CHANNELS) and that takes no input about it (MAP_INPUTS). Not
    declared, it is False and absent from describe (the other harnesses' contracts read as before)."""
    from dataclasses import replace
    from mapnav_agent.config import MAP_CHANNELS, MAP_INPUTS, map_free_problems
    assert CONTRACT.map_free is False and "map_free" not in CONTRACT.describe()
    free = replace(CONTRACT, inputs=("start_pose_map",), map_free=True)        # the toy's roles see nothing declared
    assert free.describe()["map_free"] is True
    with pytest.raises(ValueError, match="it takes the input 'level', about the map"):
        replace(CONTRACT, map_free=True)
    for channel in MAP_CHANNELS:
        seen = Role("navigator", "nav", "the toy navigator", effort="high", sees=("request", channel))
        with pytest.raises(ValueError, match=f"its role 'navigator' is shown '{channel}'"):
            replace(free, roles=(seen, VISION))
    assert map_free_problems([{"name": "walker", "sees": ["request", "rgb:*", "message_from:navigator"]}], ()) == []
    assert [p.split(", about")[0] for p in map_free_problems([], MAP_INPUTS)] == [
        "it takes the input 'level'", "it takes the input 'oracle'"]
    with pytest.raises(ValueError, match="map_free is True or False"):
        replace(free, map_free="yes")


# Round V's review of the map-free lists (2026-10-22): every channel, input and registered tool, classified. A new one
# fails here until it is put on a list (config.MAP_CHANNELS / MAP_INPUTS / MAP_TOOLS) or below, with its reason.
NOT_MAP_CHANNELS = {"request", "robot_card", "odometry", "controller_note", "controller_state", "depth_numbers",
                    "depth_point",   # round 3 T5: a distance the depth camera measured to a point of a camera picture
                    "detections", "camera_note", "rgb", "depth", "landmark_snapshot", "own_history", "message_from",
                    "verdict_from", "skill", "memory", "budget",
                    "tool_result"}   # by tool: a map tool's result is refused by MAP_TOOLS (tool_result:<tool>, :*)
# start_pose_map: every K harness takes it (Contract), a map-free one leaves it unread and shows it to no role (the
# start_pose channel is on MAP_CHANNELS); seed: the run's seed; robot_card: the told robot's card, the body and
# its walking policy, never the map
NOT_MAP_INPUTS = {"start_pose_map", "seed", "robot_card", "episode"}
NOT_MAP_TOOLS = {"walk", "turn", "look", "declare_arrival", "note",   # cameras, moves, the trip
                 "observe", "step",  # observe's map picture is the map_image channel, which MAP_CHANNELS refuses
                 "open_door",        # the door action (fw-27 (1)) reads no map
                 "go_to",            # round 3 T5: an approach of a pixel of a camera picture, by its depth; it reads no map
                 "odometry",         # the clean round W6: the robot's pose by its own odometry from the start; no map
                 "ask_where"}        # the clean round W6: the true pose in the oracle row oracle-ask-where alone, the oracle
                                     # level's sentence that observe and step tell there; it reads neither the map nor a parse
# The registered tools made from the map (config.MAP_TOOLS): the owned map (P31), made from the method's reading
MAP_MADE_TOOLS = {"map"}


def test_the_map_free_lists_classify_every_channel_input_and_tool():
    from mapnav_agent.channels import CHANNELS
    from mapnav_agent.config import INPUTS, MAP_CHANNELS, MAP_INPUTS, MAP_TOOLS
    from mapnav_agent.tools import REGISTRY
    for listed, other, everything in ((MAP_CHANNELS, NOT_MAP_CHANNELS, set(CHANNELS)),
                                      (MAP_INPUTS, NOT_MAP_INPUTS, set(INPUTS))):
        assert not set(listed) & other and set(listed) | other == everything, (listed, everything)
    # MAP_TOOLS names map-made tools no longer registered (fw-1), so a declaration naming one is still refused, and the owned
    # map's (P31), which is registered
    assert not set(MAP_TOOLS) & NOT_MAP_TOOLS and set(REGISTRY.names()) == NOT_MAP_TOOLS | MAP_MADE_TOOLS
    assert MAP_MADE_TOOLS <= set(MAP_TOOLS)


def test_a_map_free_role_is_neither_shown_nor_offered_a_tool_made_from_the_map():
    """The route planner and "you are here" read the map's parse (config.MAP_TOOLS): a map-free contract whose role
    is shown their result (tool_result:routes, tool_result:you_are_here, or the wildcard tool_result:*) or is offered
    one is refused (until round V only the channel's base name was checked, so tool_result:routes passed); a role
    shown another tool's result passes."""
    from dataclasses import replace
    from mapnav_agent.config import MAP_TOOLS, map_free_problems
    free = replace(CONTRACT, inputs=("start_pose_map",), map_free=True)
    for entry in [f"tool_result:{tool}" for tool in MAP_TOOLS] + ["tool_result:*"]:
        seen = Role("navigator", "nav", "the toy navigator", effort="high", sees=("request", entry))
        words = re.escape(f"its role 'navigator' is shown '{entry}', the result of a tool made from the map")
        with pytest.raises(ValueError, match=words):
            replace(free, roles=(seen, VISION))
    assert map_free_problems([{"name": "navigator", "sees": ["request", "tool_result:zoom"]}], ()) == []
    assert map_free_problems([], (), {"navigator": ("zoom", "routes")}) == [
        "its role 'navigator' is offered the tool 'routes', made from the map"]


def test_a_map_free_option_makes_only_the_runs_that_choose_it_map_free():
    """``map_free_option`` (a harness that runs with or without the map, our_mip): the runs that choose that value of
    the option read no map (``map_free_in``); each role's declaration in them is narrowed (``sees_in``:
    ``map_free_sees`` drops the map's channels and the map tools' results), and the narrowed roles must pass
    ``map_free_problems``. The value must be one of the option's but its default (a run reads the map unless it
    chooses otherwise), the harness must not declare map_free, and describe names it only when declared."""
    from dataclasses import replace
    from mapnav_agent.config import map_free_sees
    seeing = Role("navigator", "nav", "the toy navigator", effort="high",
                  sees=("request", "map_image", "start_pose", "rgb:*", "tool_result:routes", "tool_result:zoom"))
    both = replace(CONTRACT, inputs=("start_pose_map",), roles=(seeing, VISION),
                   options=(Option("map", "--map-condition", "the map", values=("shown", "withheld")),),
                   check_options=None, map_free_option=("map", "withheld"))
    assert both.describe()["map_free_option"] == ["map", "withheld"] and "map_free_option" not in CONTRACT.describe()
    assert both.map_free is False and "map_free" not in both.describe()
    assert [both.map_free_in(o) for o in ({}, {"map": "shown"}, {"map": "withheld"})] == [False, False, True]
    assert both.sees_in("navigator", {"map": "shown"}) == seeing.sees
    assert both.sees_in("navigator", {"map": "withheld"}) == ("request", "rgb:*", "tool_result:zoom")
    assert map_free_sees(("tool_result:*", "map_text", "level", "harness_route", "own_history")) == (
        "tool_result:*", "own_history")
    assert CONTRACT.map_free_in({"tone": "brisk"}) is False and CONTRACT.sees_in("navigator", {}) == NAVIGATOR.sees
    for option, words in ((("map", "shown"), "not one of the option's values but its default"),
                          (("map", "hidden"), "not one of the option's values but its default"),
                          (("tone", "brisk"), "'tone' is not one of its options"), (("map",), "an option's name")):
        with pytest.raises(ValueError, match=re.escape(words)):
            replace(both, map_free_option=option)
    with pytest.raises(ValueError, match="takes the input 'level', about the map"):
        replace(both, inputs=("level", "start_pose_map"))
    wild = Role("navigator", "nav", "the toy navigator", effort="high", sees=("request", "tool_result:*"))
    with pytest.raises(ValueError, match=re.escape("would read the map: its role 'navigator' is shown "
                                                   "'tool_result:*'")):
        replace(both, roles=(wild, VISION))
    with pytest.raises(ValueError, match="offered the tool 'routes'"):
        replace(both, tools={"navigator": ("routes",)})
    with pytest.raises(ValueError, match="declares map_free: every run reads no map"):
        replace(both, roles=(Role("navigator", "nav", "", effort="high", sees=("request",)), VISION), map_free=True)


def test_a_blank_map_option_is_a_map_run_of_a_harness_that_names_no_place():
    """``blank_map_option`` (our_mip's no-map rung, O40): the option's value whose runs show the model a white map in
    place of the map, a map run in every other way, so the roles' declarations are a shown run's. It must be one of the
    option's values but its default and not the map_free_option, of a harness that names no place on the map (in setting
    U a white picture leaves none to name); describe names it only when declared. A harness that reads a parse of the
    map may have one: its blank run reads none (owner decision O70)."""
    from dataclasses import replace
    seeing = Role("navigator", "nav", "the toy navigator", effort="high", sees=("request", "map_image", "rgb:*"))
    blank = replace(CONTRACT, inputs=("start_pose_map",), roles=(seeing, VISION), check_options=None,
                    options=(Option("map", "--map-condition", "the map", values=("shown", "blank", "withheld")),),
                    map_free_option=("map", "withheld"), blank_map_option=("map", "blank"), localization_free=True)
    assert blank.describe()["blank_map_option"] == ["map", "blank"] and "blank_map_option" not in CONTRACT.describe()
    assert blank.reads_map_parse is True
    assert blank.map_free_in({"map": "blank"}) is False and blank.sees_in("navigator", {"map": "blank"}) == seeing.sees
    for change, words in (({"blank_map_option": ("map", "shown")}, "not one of the option's values but its default"),
                          ({"blank_map_option": ("tone", "brisk")}, "'tone' is not one of its options"),
                          ({"blank_map_option": ("map",)}, "an option's name"),
                          ({"blank_map_option": ("map", "withheld")}, "it is the harness's map_free_option"),
                          ({"localization_free": False}, "names places on the map (no localization_free)")):
        with pytest.raises(ValueError, match=re.escape(words)):
            replace(blank, **change)
    with pytest.raises(ValueError, match="declares map_free: it reads no map, so it has none to blank"):
        replace(blank, roles=(Role("navigator", "nav", "", effort="high", sees=("request",)), VISION), map_free=True,
                map_free_option=None, localization_free=False)


def test_a_design_with_model_roles_may_declare_no_pending_kinds():
    """A mapnav.events/1 stream needs no pending kinds (its pending call is a model_call start)."""
    from dataclasses import replace
    assert replace(CONTRACT, pending_kinds=()).describe()["pending_kinds"] == []


@pytest.mark.parametrize("pose, words", [
    ('{"fx": 0.5, "fy": 0.5, "heading_map_deg": 90}', None),
    ('{"fx": 1, "fy": 0, "heading_map_deg": -30.5}', None),
    ('{"fx": true, "fy": 0.5, "heading_map_deg": 90}', "needs numeric"),
    ('{"fx": 0.5, "fy": false, "heading_map_deg": 90}', "needs numeric"),
    ('{"fx": 0.5, "fy": 0.5}', "needs numeric"),
    ('{"fx": "0.5", "fy": 0.5, "heading_map_deg": 90}', "needs numeric"),
    ('[0.5, 0.5, 90]', "needs numeric"),
    ('{"fx": NaN, "fy": 0.5, "heading_map_deg": 90}', "is not JSON"),
    ('{', "is not JSON"),
])
def test_the_start_pose_holds_numbers(pose, words):
    if words is None:
        assert command.read_start_pose(pose) == json.loads(pose)
        return
    with pytest.raises(Refused, match=words):
        command.read_start_pose(pose)


def test_preflight_returns_the_inputs_checked(tmp_path, monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "k")
    monkeypatch.delenv("LIQUID_API_KEY", raising=False)          # a provider no role uses needs no key
    args = command.build_parser(CONTRACT).parse_args(argv(tmp_path) + ["--nav-model", "gpt-toy", "--nav-option",
                                                                       "executable=/x/codex", "--tone", "brisk"])
    checked = command.preflight(args, CONTRACT)
    assert checked["models"] == {"navigator": {"model": "gpt-toy", "backend": "codex", "effort": "high"},
                                 "toy_vision": {"model": "jev-toy-1", "backend": "typesafe"}}
    assert checked["role_options"] == {"navigator": {"executable": "/x/codex"}}
    assert checked["start_pose_map"] == {"fx": 0.5, "fy": 0.5, "heading_map_deg": 90}
    assert checked["checked_tone"] == "brisk" and checked["budgets"] == ToyBudgets()
    other = command.build_parser(CONTRACT).parse_args(argv(tmp_path) + ["--nav-backend", "codex", "--nav-model",
                                                                        "claude-toy"])
    with pytest.raises(Refused) as refused:          # the refusal names the flag to change
        command.preflight(other, CONTRACT)
    assert str(refused.value) == "--nav-model: navigator: model 'claude-toy' runs on claude, not on codex"


def test_preflight_refuses_an_openai_tile_rule_model_before_any_record(tmp_path, monkeypatch):
    """One map size for every seat (P24, fw-24): a role naming an OpenAI tile-based model (another resize rule) is
    refused with its reason; a patch-based one runs."""
    monkeypatch.setenv("TYPESAFE_API_KEY", "k")
    args = command.build_parser(CONTRACT).parse_args(argv(tmp_path) + ["--nav-model", "gpt-4o"])
    with pytest.raises(Refused, match="role navigator: the model 'gpt-4o' is an OpenAI tile-based model"):
        command.preflight(args, CONTRACT)
    assert not (tmp_path / "trip").exists()
    ok = command.build_parser(CONTRACT).parse_args(argv(tmp_path) + ["--nav-model", "gpt-5.5"])
    assert command.preflight(ok, CONTRACT)["models"]["navigator"]["model"] == "gpt-5.5"


def test_preflight_returns_the_caps_given_and_none_without(tmp_path, monkeypatch):
    """--caps gives the trip its benchmark caps (``config.Caps``); a hand run without it has none (its ledger keeps the
    defaults). The describe output says that the design takes them."""
    monkeypatch.setenv("TYPESAFE_API_KEY", "k")
    caps = {"max_wall_s": 900, "max_walk_m": 120.5, "max_model_calls": 40, "max_cost_usd": 2.0}
    args = command.build_parser(CONTRACT).parse_args(argv(tmp_path) + ["--caps", json.dumps(caps)])
    assert command.preflight(args, CONTRACT)["caps"] == config.Caps(**caps)
    (tmp_path / "caps.json").write_text(json.dumps(caps))                  # or a file holding them
    args = command.build_parser(CONTRACT).parse_args(argv(tmp_path) + ["--caps", str(tmp_path / "caps.json")])
    assert command.preflight(args, CONTRACT)["caps"].as_dict() == caps
    assert command.preflight(command.build_parser(CONTRACT).parse_args(argv(tmp_path)), CONTRACT)["caps"] is None
    assert CONTRACT.describe()["caps"] == list(config.CAP_FIELDS) == list(caps)


def test_describe_names_the_version_the_trip_start_row_will_name():
    """fw-9: the runner puts the harness version in the row identity before the run, from describe; it is the one
    ``events.harness_version`` gives trip_start (null for a package that declares none, as the toy here)."""
    from dataclasses import replace
    from mapnav_agent import __version__
    from mapnav_agent.events import harness_version
    assert replace(CONTRACT, package="mapnav_agent").describe()["harness_version"] == __version__ == \
        harness_version("mapnav_agent")
    assert CONTRACT.describe()["harness_version"] is None


@pytest.mark.parametrize("changed, words", [
    ({"roles": (dataclasses.replace(NAVIGATOR, sees=("request", "harness_route")),)},
     "its role 'navigator' is shown 'harness_route', which names the map's places"),
    ({"roles": (dataclasses.replace(NAVIGATOR, sees=("request", "tool_result:*")),)},
     "its role 'navigator' is shown 'tool_result:*', the result of a tool made from the map's parse"),
    ({"tools": {"navigator": ("you_are_here",)}},
     "its role 'navigator' is offered the tool 'you_are_here', made from the map's parse"),
    ({"map_free": True, "roles": (), "inputs": ()}, "it declares map_free too"),
    ({"localization_free": "yes"}, "localization_free is True or False, not 'yes'"),
])
def test_a_localization_free_declaration_is_checked_against_the_roles(changed, words):
    """A harness that names no place on the map declares ``localization_free``: none of its roles is shown a route on
    the map or a parse tool's result, none is offered such a tool, and it is not map-free as well; anything else is
    refused when the contract is made. A harness that declares nothing names places (the start check applies). It may
    read its own parse (owner decision O70): it still has no way to name a place."""
    with pytest.raises(ValueError, match=re.escape(words)):
        dataclasses.replace(CONTRACT, **{"localization_free": True, "settings": ("U", "K"), **changed})
    declared = dataclasses.replace(CONTRACT, settings=("U", "K"), localization_free=True)
    assert declared.describe()["localization_free"] is True and "localization_free" not in CONTRACT.describe()
    assert CONTRACT.localization_free is False
    reads_its_parse = dataclasses.replace(NAVIGATOR, sees=("request", "map_image", "map_text"))
    assert dataclasses.replace(declared, roles=(reads_its_parse,)).localization_free is True
    assert config.PLACE_CHANNELS == ("harness_route",) and "map_text" in config.MAP_CHANNELS


def test_the_map_reading_stage_refuses_a_map_the_cache_lacks_only_for_a_harness_that_reads_one(tmp_path, monkeypatch):
    """The owner's choice (a), 28 Oct, and P24 (fw-24): a harness declares whether it reads a parse of the map
    (``reads_map_parse``, True unless declared, so the demand is never dropped by omission). Preflight hands no run a
    parse (the benchmark serves the map alone); the harness's own map-reading stage (``command.map_reading``) refuses a
    map the parse cache does not hold only for one that reads one, and reads none, reader "none", for the others."""
    monkeypatch.setenv("TYPESAFE_API_KEY", "k")
    (tmp_path / "unparsed.png").write_bytes(b"a map nobody parsed")
    unparsed = argv(tmp_path)
    unparsed[unparsed.index("--map") + 1] = str(tmp_path / "unparsed.png")
    args = command.build_parser(CONTRACT).parse_args(unparsed)
    checked = command.preflight(args, CONTRACT)
    assert "map_parse" not in checked and "topology" not in checked          # no parse is a run input
    with pytest.raises(Refused, match="parse cache holds no parse of the map unparsed.png"):
        command.map_reading(args, CONTRACT)
    assert CONTRACT.reads_map_parse is True and "reads_map_parse" not in CONTRACT.describe()
    parse_free = dataclasses.replace(CONTRACT, reads_map_parse=False)
    args = command.build_parser(parse_free).parse_args(unparsed)
    command.preflight(args, parse_free)
    reading = command.map_reading(args, parse_free)
    assert reading.parse is None and reading.record["reader"] == "none"
    assert parse_free.describe()["reads_map_parse"] is False
    with pytest.raises(ValueError, match="reads_map_parse is True or False, not 'no'"):
        dataclasses.replace(CONTRACT, reads_map_parse="no")


def _parse_reader_with_runs_that_show_no_map():
    """A harness that reads a parse of the map, and whose runs can withhold the map or show a white one."""
    seeing = Role("navigator", "nav", "the toy navigator", effort="high", sees=("request", "map_image", "rgb:*"))
    return dataclasses.replace(
        CONTRACT, inputs=("start_pose_map",), roles=(seeing, VISION), check_options=None,
        options=(Option("map", "--map-condition", "the map", values=("shown", "blank", "withheld")),),
        map_free_option=("map", "withheld"), blank_map_option=("map", "blank"), localization_free=True)


def _argv_without_the_level(folder):
    args = argv(folder)
    at = args.index("--level")
    return args[:at] + args[at + 2:]


@pytest.mark.parametrize("options, reads", [({}, True), ({"map": "shown"}, True), ({"map": "blank"}, False),
                                            ({"map": "withheld"}, False)])
def test_a_run_that_shows_no_map_reads_no_parse(options, reads):
    """Owner decision O70: ``reads_map_parse_in`` is ``reads_map_parse`` unless the run chooses the option whose runs
    withhold the map or the one whose runs show a white picture."""
    assert _parse_reader_with_runs_that_show_no_map().reads_map_parse_in(options) is reads
    assert dataclasses.replace(_parse_reader_with_runs_that_show_no_map(),
                               reads_map_parse=False).reads_map_parse_in(options) is False


def test_a_map_free_harness_with_no_such_option_is_as_it_was():
    """``map_free`` alone does not answer the question: a map-free harness with no option reads a parse unless it
    declares ``reads_map_parse`` False (MapGPT does, since P24: no run is handed a parse)."""
    free = dataclasses.replace(CONTRACT, inputs=(), map_free=True, settings=("U",), check_options=None,
                               roles=(Role("navigator", "nav", "", effort="high", sees=("request",)), VISION))
    assert free.map_free_in({}) is True and free.reads_map_parse_in({}) is True


@pytest.mark.parametrize("value, handed", [("shown", True), ("blank", False), ("withheld", False)])
def test_the_map_reading_stage_reads_a_parse_only_when_the_run_reads_one(value, handed, tmp_path, monkeypatch):
    """Owner decision O70 and P24, on a map the parse cache holds: a shown run reads its parse (cached, its reader the
    parse step's); a run that shows none reads none (reader "none")."""
    monkeypatch.setenv("TYPESAFE_API_KEY", "k")
    harness = _parse_reader_with_runs_that_show_no_map()
    args = command.build_parser(harness).parse_args(_argv_without_the_level(tmp_path) + ["--map-condition", value])
    command.preflight(args, harness)
    reading = command.map_reading(args, harness)
    assert (reading.parse is not None) is handed and reading.record["cached"] is handed
    assert reading.record["reader"] == (map_parse.PARSE_STEP.reader if handed else "none")


@pytest.mark.parametrize("value, refused", [("shown", True), ("blank", False), ("withheld", False)])
def test_preflight_refuses_a_map_the_cache_lacks_only_for_a_run_that_reads_its_parse(value, refused, tmp_path,
                                                                                     monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "k")
    harness = _parse_reader_with_runs_that_show_no_map()
    (tmp_path / "unparsed.png").write_bytes(b"a map nobody parsed")
    unparsed = _argv_without_the_level(tmp_path) + ["--map-condition", value]
    unparsed[unparsed.index("--map") + 1] = str(tmp_path / "unparsed.png")
    args = command.build_parser(harness).parse_args(unparsed)
    command.preflight(args, harness)                 # preflight reads no parse, whatever the map
    if refused:
        with pytest.raises(Refused, match="parse cache holds no parse of the map unparsed.png"):
            command.map_reading(args, harness)
    else:
        assert command.map_reading(args, harness).parse is None


def test_a_parse_free_option_value_shows_the_map_and_reads_no_parse():
    """P24 B2 (mip_nav's map_text=none): a run that chooses one of the contract's ``parse_free`` values reads no parse
    although it shows the map; the declaration names an option and its values, and only a harness that reads a parse
    makes it."""
    harness = dataclasses.replace(_parse_reader_with_runs_that_show_no_map(),
                                  options=(Option("map", "--map-condition", "the map", values=("shown", "blank", "withheld")),
                                           Option("text", "--text", "its parse", values=("parse", "none"))),
                                  parse_free={"text": ("none",)})
    assert harness.reads_map_parse_in({}) and not harness.reads_map_parse_in({"text": "none"})
    assert not harness.reads_map_parse_in({"map": "shown", "text": "none"}) and harness.map_free_in({"text": "none"}) is False
    assert harness.describe()["parse_free"] == {"text": ["none"]}
    with pytest.raises(ValueError, match="parse_free"):
        dataclasses.replace(harness, parse_free={"text": ("nothing",)})
    with pytest.raises(ValueError, match="only a harness that reads a parse"):
        dataclasses.replace(harness, reads_map_parse=False)


def test_preflight_returns_the_success_radius_given_and_none_without(tmp_path, monkeypatch):
    """--success-radius-m gives the trip the episode's headline success radius (owner decision O33: the runner always
    gives it, from the scorer config); a hand run without it has none; one that is not a positive number is refused."""
    monkeypatch.setenv("TYPESAFE_API_KEY", "k")
    args = command.build_parser(CONTRACT).parse_args(argv(tmp_path) + ["--success-radius-m", "1"])
    assert command.preflight(args, CONTRACT)["success_radius_m"] == 1.0
    plain = command.build_parser(CONTRACT).parse_args(argv(tmp_path))
    assert command.preflight(plain, CONTRACT)["success_radius_m"] is None
    for bad in ("-3", "nan", "inf"):
        args = command.build_parser(CONTRACT).parse_args(argv(tmp_path) + ["--success-radius-m", bad])
        with pytest.raises(Refused, match="--success-radius-m must be a positive number"):
            command.preflight(args, CONTRACT)


def test_the_caps_set_the_run_ledgers_limits_and_a_hand_run_keeps_its_defaults():
    from mapnav_toolkit.runtime import BudgetLimits
    caps = config.Caps(max_wall_s=900, max_walk_m=120.5, max_model_calls=40, max_cost_usd=2.0)
    limits = config.ledger_limits(caps, max_actions=3000)
    assert (limits.max_wall_s, limits.max_distance_m, limits.max_model_calls, limits.max_cost_usd) == (900, 120.5, 40,
                                                                                                         2.0)
    assert limits.max_actions == 3000 and limits.max_captures == BudgetLimits().max_captures
    assert config.ledger_limits(None) == BudgetLimits()                   # a hand run: the ledger's defaults
    assert config.ledger_limits(None, max_wall_s=60.0).max_wall_s == 60.0  # with the harness's own over them
    for field in ("max_wall_s", "max_distance_m", "max_model_calls", "max_cost_usd"):
        with pytest.raises(ValueError, match="the caps set the ledger's"):
            config.ledger_limits(caps, **{field: 1})


def test_a_null_walk_cap_leaves_the_run_ledger_without_a_distance_limit(tmp_path, monkeypatch):
    """--caps may hold the walk cap null, as the runner gives it: the episode's walk cap is the simulator's alone and
    never told the method, since its value tells the episode's frozen length (owner decision O31). preflight hands the
    trip caps whose walk cap is None, and the run ledger takes the other three and no distance limit; a harness still
    sets no cap's field of the ledger itself."""
    monkeypatch.setenv("TYPESAFE_API_KEY", "k")
    caps = {"max_wall_s": 900, "max_walk_m": None, "max_model_calls": 40, "max_cost_usd": 2.0}
    args = command.build_parser(CONTRACT).parse_args(argv(tmp_path) + ["--caps", json.dumps(caps)])
    checked = command.preflight(args, CONTRACT)["caps"]
    assert checked == config.Caps(**caps) and checked.max_walk_m is None and checked.as_dict() == caps
    limits = config.ledger_limits(checked, max_actions=3000)
    assert limits.max_distance_m is None and limits.max_actions == 3000
    assert (limits.max_wall_s, limits.max_model_calls, limits.max_cost_usd) == (900, 40, 2.0)
    with pytest.raises(ValueError, match="the caps set the ledger's"):
        config.ledger_limits(checked, max_distance_m=500.0)


@pytest.mark.parametrize("values, words", [
    ({"max_wall_s": 900, "max_walk_m": 50, "max_model_calls": 4}, "(missing ['max_cost_usd'])"),
    ({"max_wall_s": 900, "max_walk_m": 50, "max_model_calls": 4, "max_cost_usd": 1, "max_steps": 2},
     "(unknown ['max_steps'])"),
    ({"max_wall_s": 0, "max_walk_m": 50, "max_model_calls": 4, "max_cost_usd": 1}, "cap max_wall_s must be a positive"),
    ({"max_wall_s": 900, "max_walk_m": True, "max_model_calls": 4, "max_cost_usd": 1}, "cap max_walk_m must be"),
    ({"max_wall_s": 900, "max_walk_m": 50, "max_model_calls": 4.0, "max_cost_usd": 1},
     "cap max_model_calls must be a positive integer, not 4.0"),
    ({"max_wall_s": 900, "max_walk_m": 50, "max_model_calls": 4, "max_cost_usd": None},
     "cap max_cost_usd must be a positive number, not null"),
    ({"max_wall_s": None, "max_walk_m": None, "max_model_calls": 4, "max_cost_usd": 1},
     "cap max_wall_s must be a positive number, not null"),
    ({"max_wall_s": 900, "max_walk_m": None, "max_model_calls": None, "max_cost_usd": 1},
     "cap max_model_calls must be a positive integer, not null"),
    ({"max_wall_s": 900, "max_walk_m": "50", "max_model_calls": 4, "max_cost_usd": 1}, "cap max_walk_m must be"),
])
def test_each_cap_is_a_positive_number_and_only_the_walk_cap_may_be_null(values, words):
    with pytest.raises(Refused) as refused:
        config.Caps.from_mapping(values)
    assert words in str(refused.value)


def test_preflight_needs_the_key_of_each_provider_the_roles_use(tmp_path, monkeypatch):
    """The key checked is that of the provider the API role's model runs at, given or named by its id."""
    monkeypatch.setenv("TYPESAFE_API_KEY", "k")
    monkeypatch.delenv("LIQUID_API_KEY", raising=False)
    d1 = command.build_parser(CONTRACT).parse_args(argv(tmp_path) + ["--toy-vision-model", "d1-ultra"])
    with pytest.raises(Refused) as refused:
        command.preflight(d1, CONTRACT)
    assert str(refused.value) == "the liquid key's environment variable LIQUID_API_KEY is unset or empty"
    monkeypatch.setenv("LIQUID_API_KEY", "l")
    monkeypatch.delenv("TYPESAFE_API_KEY")                       # the default's provider is no longer used
    assert command.preflight(d1, CONTRACT)["models"]["toy_vision"] == {"model": "d1-ultra", "backend": "liquid"}
    default = command.build_parser(CONTRACT).parse_args(argv(tmp_path))
    with pytest.raises(Refused, match="TYPESAFE_API_KEY"):
        command.preflight(default, CONTRACT)


def test_preflight_needs_the_key_of_every_provider_whichever_role_comes_first(tmp_path, monkeypatch):
    """Two API roles at two providers: a run needs both keys; either one missing is refused by name."""
    second = Role("second_check", "second-check", "a second toy API model", model="d1")
    contract = dataclasses.replace(CONTRACT, roles=(NAVIGATOR, VISION, second))
    args = command.build_parser(contract).parse_args(argv(tmp_path))
    for present, missing in (("TYPESAFE_API_KEY", "LIQUID_API_KEY"), ("LIQUID_API_KEY", "TYPESAFE_API_KEY")):
        monkeypatch.setenv(present, "k")
        monkeypatch.delenv(missing, raising=False)
        with pytest.raises(Refused, match=f"environment variable {missing} is unset"):
            command.preflight(args, contract)
    monkeypatch.setenv("TYPESAFE_API_KEY", "k")
    checked = command.preflight(args, contract)["models"]
    assert (checked["toy_vision"]["backend"], checked["second_check"]["backend"]) == ("typesafe", "liquid")


def test_a_json_object_is_read_from_text_or_a_file(tmp_path):
    long_text = json.dumps({f"field_{i:02d}_with_a_long_name": i for i in range(20)})
    assert len(long_text) > 255 and command.read_json_object(long_text, "--budgets")["field_19_with_a_long_name"] == 19
    (tmp_path / "b.json").write_text('{"max_stops": 3}')
    assert command.read_json_object(str(tmp_path / "b.json"), "--budgets") == {"max_stops": 3}
    for text, words in (('{"a": 1, "a": 2}', "duplicate JSON key"), ('{"a": NaN}', "nonfinite"), ("[1]", "must be"),
                        (str(tmp_path / "missing.json"), "is not a JSON object")):
        with pytest.raises(Refused, match=words):
            command.read_json_object(text, "--budgets")


def test_budgets_take_values_of_their_types():
    assert config.budgets_from(ToyBudgets, {"max_wall_s": 600}) == ToyBudgets(max_wall_s=600)
    assert config.budgets_from(ToyBudgets, {"max_stops": 0}).max_stops == 0
    for values in ({"max_stops": 2.5}, {"max_stops": True}, {"max_wall_s": False}, {"max_stops": "3"},
                   {"max_wall_s": -0.5}, {"max_stops": None}):
        with pytest.raises(Refused, match="must be a non-negative"):
            config.budgets_from(ToyBudgets, values)
    assert command.resolve_budgets(ToyBudgets, '{"max_stops": 7}') == ToyBudgets(max_stops=7)

    @dataclass(frozen=True)
    class Odd:
        name: str = "x"
    with pytest.raises(TypeError, match="budgets hold ints and floats"):
        config.budgets_from(Odd, {"name": "y"})


def test_options_are_key_value_pairs():
    assert command.parse_options(["a=1", "b=x", "c={\"d\": [1]}", "e="], "--opt") == {"a": 1, "b": "x", "c": {"d": [1]},
                                                                            "e": ""}
    for item in ("novalue", "=1"):
        with pytest.raises(Refused, match=f"--opt '{item}' is not KEY=VALUE"):
            command.parse_options([item], "--opt")


def test_the_trip_exit():
    assert protocol.trip_exit({"declared_arrival": True, "termination": "arrival_declared"}) == 0
    assert protocol.trip_exit({"declared_arrival": False, "termination": "max_stops"}) == 1
    assert protocol.trip_exit({"declared_arrival": True, "termination": "interrupted"}) == 130
    assert protocol.trip_exit({}) == 1


# ----- a design that calls no model, with a seed and a labelled oracle row's socket (a reference bound) ---------------
ZERO = Contract(package="zero", summary="a toy reference bound", settings=("oracle-toy",), roles=(),
                budgets_class=ToyBudgets, inputs=("seed", "oracle"), oracle_channels=("pose", "map"),
                reads_map_parse=False)     # it reads no parse of the map: handed none, it records none


class Zero:
    trip = None
    parts: list = []
    connect_error = None
    checked: list = []

    @classmethod
    def navigate(cls, args):
        cls.checked.append(command.preflight(args, ZERO))
        cls.checked[-1]["records"].mkdir(parents=True)
        with command.closed_on_error() as opened:
            opened.append(Part("executor"))
            cls.parts.append(opened[-1])
            if cls.connect_error is not None:
                raise cls.connect_error
        return cls.trip()

    @classmethod
    def main(cls, argv):
        return command.main(argv, ZERO, navigate=cls.navigate, summary_keys=("termination", "declared_arrival"))


def zero_argv(folder):
    area_c_map(ROOT, folder)
    (folder / "adapter.json").write_text("{}")
    (folder / "oracle.sock").write_text("")                  # stands in for the relay's socket: it exists
    return ["navigate", "--map", str(folder / "map.png"),
            "--adapter-config", str(folder / "adapter.json"), "--records", str(folder / "trip"),
            "--request", "Go to the cafe", "--seed", "1863939646", "--oracle-socket", str(folder / "oracle.sock"),
            "--execute", "--allow-model-calls"]


def zero_stub(monkeypatch, parts, trip, connect_error):
    monkeypatch.setattr(Zero, "parts", parts)
    monkeypatch.setattr(Zero, "trip", staticmethod(trip))
    monkeypatch.setattr(Zero, "connect_error", connect_error)


ZERO_COMMAND = Command(main=Zero.main, contract=ZERO, argv=zero_argv, stub=zero_stub)


@pytest.mark.parametrize("case", NAVIGATE_CASES)
def test_a_design_that_calls_no_model_keeps_the_contract(case, tmp_path, monkeypatch, capsys):
    check_navigate(ZERO_COMMAND, case, tmp_path, monkeypatch, capsys)


def test_a_design_that_calls_no_model_describes_itself(tmp_path, monkeypatch, capsys):
    """No role, no pending kind, its oracle row's channels; the seed and the socket reach its trip, checked; its
    navigate has no role flags."""
    check_describe(ZERO_COMMAND, capsys)
    check_budgets(ZERO_COMMAND, capsys)
    described = ZERO.describe()
    assert described["roles"] == [] and described["pending_kinds"] == [] and described["oracle_channels"] == [
        "pose", "map"] and described["settings"] == ["oracle-toy"]
    assert "oracle_channels" not in CONTRACT.describe()                 # a design of no oracle row: as before
    assert described["reads_map_parse"] is False                        # it reads no parse of the map
    monkeypatch.setattr(Zero, "checked", [])
    zero_stub(monkeypatch, [], lambda: {"termination": "arrival_declared", "declared_arrival": True}, None)
    assert Zero.main(zero_argv(tmp_path)) == 0
    checked = Zero.checked[0]
    assert checked["seed"] == 1863939646 and checked["oracle_socket"] == str(tmp_path / "oracle.sock")
    assert checked["models"] == {} and checked["role_options"] == {}
    assert "map_parse" not in checked and "topology" not in checked      # handed no parse of the map (P24)
    flags = command.build_parser(ZERO)._subparsers._group_actions[0].choices["navigate"]._option_string_actions
    assert not any(flag.endswith(("-model", "-backend", "-effort")) for flag in flags)


def test_a_design_that_runs_u_and_k_takes_the_start_pose_in_k_runs_only(tmp_path, monkeypatch):
    """Its --start-pose-map is optional (a run in U has none: preflight gives None), and checked when given; a design
    that runs K only still requires it."""
    both = dataclasses.replace(CONTRACT, settings=("U", "K"))
    monkeypatch.setenv("TYPESAFE_API_KEY", "k")
    pose_at = argv(tmp_path).index("--start-pose-map")
    without_pose = argv(tmp_path)[:pose_at] + argv(tmp_path)[pose_at + 2:]
    assert command.preflight(command.build_parser(both).parse_args(without_pose), both)["start_pose_map"] is None
    given = command.preflight(command.build_parser(both).parse_args(argv(tmp_path)), both)
    assert given["start_pose_map"] == {"fx": 0.5, "fy": 0.5, "heading_map_deg": 90}
    bad = argv(tmp_path)
    bad[pose_at + 1] = '{"fx": true}'
    with pytest.raises(Refused, match="needs numeric"):
        command.preflight(command.build_parser(both).parse_args(bad), both)
    with pytest.raises(SystemExit):                              # K only: required, an argument error (a refusal)
        command.build_parser(CONTRACT).parse_args(without_pose)


# ----- a design that runs U, K and one labelled oracle row (our_mip's oracle-pose: docs/DECISIONS.md, O75) -------------
ROW_NAVIGATOR = Role("navigator", "nav", "the toy navigator", effort="high",
                     sees=("request", "map_image", "start_pose", "true_pose", "rgb:*"))
ROW = dataclasses.replace(CONTRACT, settings=("U", "K", "oracle-toy"), inputs=("start_pose_map", "oracle"),
                          roles=(ROW_NAVIGATOR,), oracle_channels=("pose",), check_options=None,
                          options=(Option("map", "--map-condition", "the map", values=("shown", "withheld")),),
                          map_free_option=("map", "withheld"))
ROW_POSE = ["--start-pose-map", '{"fx": 0.5, "fy": 0.5, "heading_map_deg": 90}']


def row_argv(folder):
    area_c_map(ROOT, folder)
    (folder / "adapter.json").write_text("{}")
    (folder / "oracle.sock").write_text("")                  # stands in for the relay's socket: it exists
    return ["navigate", "--map", str(folder / "map.png"), "--adapter-config", str(folder / "adapter.json"),
            "--records", str(folder / "trip"), "--request", "Go to the cafe", "--execute", "--allow-model-calls"]


def test_an_oracle_row_beside_u_and_k_is_named_by_its_socket_alone(tmp_path):
    """The socket reaches that row alone: without it a run is in U or K as before and preflight gives None; the setting
    each input implies is the one the method's own config_sha256 holds, so a run the runner configured as another row
    cannot pass as this one (the runner's config check)."""
    from mapnav_agent import harness_config as hc
    socket = ["--oracle-socket", str(tmp_path / "oracle.sock")]
    parser, base = command.build_parser(ROW), row_argv(tmp_path)
    defaults = dataclasses.asdict(ToyBudgets())
    for extra, setting in (([], "U"), (ROW_POSE, "K"), (socket, "oracle-toy")):
        args = parser.parse_args(base + extra)
        assert command.navigate_setting(ROW, args) == setting
        checked = command.preflight(args, ROW)
        assert checked["oracle_socket"] == (socket[1] if setting == "oracle-toy" else None)
        resolved, _ = hc.resolve(ROW.describe(), defaults, flags=hc.flags_overlay(ROW.describe(), setting=setting))
        assert checked["config_sha256"] == hc.config_sha256(resolved)
    one = dataclasses.replace(ROW, settings=("U", "oracle-toy"), inputs=("oracle",))
    assert command.navigate_setting(one, parser.parse_args(base)) == "U"
    assert command.navigate_setting(one, parser.parse_args(base + socket)) == "oracle-toy"


def test_a_design_of_oracle_rows_alone_still_requires_its_socket(tmp_path):
    """A reference bound's every run is its oracle row: its socket stays required, an argument error (a refusal), and of
    two rows the inputs cannot tell which."""
    at = zero_argv(tmp_path).index("--oracle-socket")
    without = zero_argv(tmp_path)[:at] + zero_argv(tmp_path)[at + 2:]
    with pytest.raises(SystemExit):
        command.build_parser(ZERO).parse_args(without)
    two = dataclasses.replace(ZERO, settings=("oracle-one", "oracle-two"))
    assert command.navigate_setting(two, command.build_parser(two).parse_args(zero_argv(tmp_path))) is None


@pytest.mark.parametrize("extra, words", [
    (["--oracle-socket", "missing.sock"], "--oracle-socket missing.sock does not exist"),
    (["--oracle-socket", "{socket}", *ROW_POSE], "comes with no --start-pose-map"),
    (["--oracle-socket", "{socket}", "--map-condition", "withheld"], "a run that reads none takes no oracle input"),
])
def test_an_oracle_row_s_socket_is_refused_where_that_row_cannot_run(extra, words, tmp_path):
    """A missing relay, a row told the start pose too (a run is in one setting) and a row that reads no map (MAP_INPUTS:
    the channel hands truth about the map) are refused before any record."""
    args = row_argv(tmp_path) + [word.format(socket=tmp_path / "oracle.sock") if word == "{socket}" else word
                                 for word in extra]
    with pytest.raises(Refused, match=re.escape(words)):
        command.preflight(command.build_parser(ROW).parse_args(args), ROW)
    assert not (tmp_path / "trip").exists()


def test_the_channels_only_an_oracle_row_shows_stay_out_of_every_other_run_s_declaration():
    """A role declares them once (``Role.sees``, the widest, as K's start pose); a run's gateway is given them in that
    row alone (``sees_in``), so a gateway in U or K refuses them, and a run without the map shows none in any setting."""
    from mapnav_agent.config import ORACLE_ROW_CHANNELS, setting_sees
    plain = ("request", "map_image", "start_pose", "rgb:*")
    assert ORACLE_ROW_CHANNELS == ("true_pose", "told_route")
    for options, setting in (({}, None), ({}, "U"), ({"map": "shown"}, "K")):
        assert ROW.sees_in("navigator", options, setting=setting) == plain
    assert ROW.sees_in("navigator", {}) == plain
    assert ROW.sees_in("navigator", {"map": "shown"}, setting="oracle-toy") == ROW_NAVIGATOR.sees
    for setting in (None, "U", "oracle-toy"):
        assert ROW.sees_in("navigator", {"map": "withheld"}, setting=setting) == ("request", "rgb:*")
    assert setting_sees(("request", "true_pose"), "oracle-toy") == ("request", "true_pose")
    assert setting_sees(("request", "true_pose"), "K") == setting_sees(("request", "true_pose"), None) == ("request",)
    assert CONTRACT.sees_in("navigator", {}, setting="K") == NAVIGATOR.sees      # a role that declares none: as before


# A harness of several labelled oracle rows beside U and K (O105): each row named with its own channels.
ROWS_NAVIGATOR = Role("navigator", "nav", "the toy navigator", effort="high",
                      sees=("request", "map_image", "start_pose", "true_pose", "told_route", "rgb:*"))
ROWS = dataclasses.replace(ROW, settings=("U", "K", "oracle-toy", "oracle-told"), roles=(ROWS_NAVIGATOR,),
                           oracle_channels={"oracle-toy": ("pose",), "oracle-told": ("start_pose", "route")})


def test_several_oracle_rows_beside_u_and_k_each_name_their_own_channels():
    """One list for several rows beside U and K is refused (the rows would read one another's channels); a mapping names
    each row and no other setting, each with its own channels, none empty, none repeated. A run opens its own row's
    channels alone, and ``describe`` keeps the mapping (one row's contract reads as before: a list)."""
    with pytest.raises(ValueError, match="names each row's channels"):
        dataclasses.replace(ROWS, oracle_channels=("pose",))
    for channels, words in (({"oracle-toy": ("pose",)}, "no other setting"),
                            ({"oracle-toy": ("pose",), "oracle-told": ("route",), "oracle-x": ("map",)},
                             "no other setting"),
                            ({"oracle-toy": ("pose",), "oracle-told": ()}, "a tuple of names"),
                            ({"oracle-toy": ("pose",), "oracle-told": "route"}, "a tuple of names"),
                            ({"oracle-toy": ("pose", "pose"), "oracle-told": ("route",)}, "repeat")):
        with pytest.raises(ValueError, match=words):
            dataclasses.replace(ROWS, oracle_channels=channels)
    assert ROWS.oracle_rows == ("oracle-toy", "oracle-told")
    assert ROWS.oracle_channels_of("oracle-told") == ("start_pose", "route")
    assert ROWS.oracle_channels_of("oracle-toy") == ("pose",)
    assert ROWS.oracle_channels_of("U") == ROWS.oracle_channels_of("K") == ROWS.oracle_channels_of(None) == ()
    assert ROW.oracle_channels_of("oracle-toy") == ("pose",)
    assert ROWS.describe()["oracle_channels"] == {"oracle-toy": ["pose"], "oracle-told": ["start_pose", "route"]}
    assert ROW.describe()["oracle_channels"] == ["pose"]


def test_each_of_several_oracle_rows_shows_only_its_own_row_channels():
    """In a harness of several rows, a row's declaration holds the row channels its own relay channels carry and no
    other row's (``ORACLE_ROW_SHOWS``): the pose row shows its pose, not the told route; the told row its route, not
    the pose. U and K show neither, as before."""
    from mapnav_agent.config import ORACLE_ROW_SHOWS, setting_sees
    assert ORACLE_ROW_SHOWS == {"pose": "true_pose", "route": "told_route"}
    shown = {"map": "shown"}
    assert ROWS.sees_in("navigator", shown, setting="oracle-toy") == (
        "request", "map_image", "start_pose", "true_pose", "rgb:*")
    assert ROWS.sees_in("navigator", shown, setting="oracle-told") == (
        "request", "map_image", "start_pose", "told_route", "rgb:*")
    for setting in ("U", "K", None):
        assert ROWS.sees_in("navigator", shown, setting=setting) == ("request", "map_image", "start_pose", "rgb:*")
    assert setting_sees(("request", "true_pose", "told_route"), "oracle-told", ("route",)) == ("request", "told_route")


def test_of_several_oracle_rows_the_socket_comes_with_the_row_it_serves(tmp_path):
    """The socket alone names one row; of several beside U and K, ``--oracle-row`` names which, and preflight refuses
    a socket without it and a row without the socket, before any record. Without either a run is in U or K."""
    socket = ["--oracle-socket", str(tmp_path / "oracle.sock")]
    parser, base = command.build_parser(ROWS), row_argv(tmp_path)
    for extra, setting in (([], "U"), (ROW_POSE, "K"), (socket + ["--oracle-row", "oracle-toy"], "oracle-toy"),
                           (socket + ["--oracle-row", "oracle-told"], "oracle-told")):
        args = parser.parse_args(base + extra)
        assert command.navigate_setting(ROWS, args) == setting
        checked = command.preflight(args, ROWS)
        assert checked["oracle_socket"] == (socket[1] if setting.startswith("oracle-") else None)
    with pytest.raises(Refused, match="comes with --oracle-row"):
        command.preflight(parser.parse_args(base + socket), ROWS)
    with pytest.raises(Refused, match="comes with --oracle-socket"):
        command.preflight(parser.parse_args(base + ["--oracle-row", "oracle-told"]), ROWS)
    with pytest.raises(SystemExit):              # a row it does not run is an argument error
        parser.parse_args(base + socket + ["--oracle-row", "oracle-nope"])
    with pytest.raises(SystemExit):              # one row: the socket alone names it, and no --oracle-row is taken
        command.build_parser(ROW).parse_args(base + socket + ["--oracle-row", "oracle-toy"])


def test_a_run_without_the_map_still_takes_no_oracle_input():
    """A map-free option is checked on the runs that can choose it: a harness that also runs U or K gives those no
    socket (``every_run_inputs``), and its oracle row without the map is refused when it is asked for. A harness whose
    every run takes the socket reads the map: neither ``map_free_option`` nor ``map_free`` can stand there."""
    from mapnav_agent.config import every_run_inputs
    assert every_run_inputs(("start_pose_map", "oracle"), ("U", "K", "oracle-toy")) == ("start_pose_map",)
    assert every_run_inputs(("seed", "oracle"), ("oracle-toy",)) == ("seed", "oracle")
    assert every_run_inputs(("level",), ("U",)) == ("level",)
    with pytest.raises(ValueError, match="would read the map: it takes the input 'oracle', about the map"):
        dataclasses.replace(ROW, settings=("oracle-toy",), inputs=("oracle",))
    with pytest.raises(ValueError, match="declares map_free, but it takes the input 'oracle', about the map"):
        dataclasses.replace(ROW, roles=(Role("navigator", "nav", "the toy", effort="high", sees=("request",)),),
                            map_free_option=None, map_free=True)


# ----- the method's own config_sha256 (C9: trip_start carries it; the runner compares it after the run) -------------
@pytest.mark.parametrize("extra, flags", [
    ([], {}),
    (["--budgets", '{"max_stops": 7, "max_wall_s": 60}', "--tone", "brisk", "--model-timeout-s", "99"],
     {"budgets": {"max_stops": 7, "max_wall_s": 60}, "options": {"tone": "brisk"}, "model_timeout_s": 99.0}),
    (["--nav-model", "gpt-5.5", "--nav-effort", "low", "--tone", "brisk", "--loud"],
     {"models": {"navigator": {"model": "gpt-5.5", "effort": "low"}}, "options": {"tone": "brisk", "loud": "yes"}}),
])
def test_preflight_computes_the_config_sha256_the_runner_resolves_from_the_same_run(extra, flags, tmp_path,
                                                                                      monkeypatch):
    from mapnav_agent import harness_config as hc
    from mapnav_toolkit.decisions import PROVIDERS
    for provider in PROVIDERS.values():
        monkeypatch.setenv(provider.key_env, "set")
    args = command.build_parser(CONTRACT).parse_args(argv(tmp_path) + extra)
    checked = command.preflight(args, CONTRACT)
    defaults = dataclasses.asdict(ToyBudgets())
    resolved, _ = hc.resolve(CONTRACT.describe(), defaults,
                             flags=hc.flags_overlay(CONTRACT.describe(), setting="K", **flags))
    assert checked["config_sha256"] == hc.config_sha256(resolved)
    (tmp_path / "plain").mkdir()
    plain = command.preflight(command.build_parser(CONTRACT).parse_args(argv(tmp_path / "plain")), CONTRACT)
    assert (plain["config_sha256"] == checked["config_sha256"]) == (not extra)


def test_the_setting_and_a_card_option_are_read_back_from_the_flags(tmp_path):
    both = dataclasses.replace(CONTRACT, settings=("U", "K"),
                               options=(Option.card("robot_card", "--robot-card", "a card"),))
    parser = command.build_parser(both)
    base = argv(tmp_path)
    without = [a for i, a in enumerate(base) if a != "--start-pose-map" and (i == 0 or base[i - 1] != "--start-pose-map")]
    assert command.navigate_setting(both, parser.parse_args(without)) == "U"
    assert command.navigate_setting(both, parser.parse_args(base)) == "K"
    from mapnav_toolkit.robot_card import card_ids, card_path
    card = card_ids(config.CARD_ENVIRONMENT)[0]
    assert command.option_values(both, parser.parse_args(base + ["--robot-card", str(card_path(card))])) == \
        {"robot_card": card}
    assert command.option_values(both, parser.parse_args(base)) == {"robot_card": NO_CARD}
    other = tmp_path / "card.json"
    other.write_text("{}")
    assert command.option_values(both, parser.parse_args(base + ["--robot-card", str(other)])) is None


def test_a_run_whose_option_calls_a_provider_needs_that_key_and_no_other_run_does(tmp_path, monkeypatch):
    """A contract's option_providers (owner decision O85: a tool behind one of a harness's functions that asks a decision model):
    a run with that option's value needs the provider's key, a run with another value does not, and the description says which."""
    contract = dataclasses.replace(CONTRACT, option_providers={"tone": {"brisk": ("liquid",)}})
    assert contract.providers_in({"tone": "brisk"}) == ["liquid"] and contract.providers_in({}) == []
    assert contract.describe()["option_providers"] == {"tone": {"brisk": ["liquid"]}}
    assert "option_providers" not in CONTRACT.describe()
    monkeypatch.setenv("TYPESAFE_API_KEY", "k")
    monkeypatch.delenv("LIQUID_API_KEY", raising=False)
    (tmp_path / "calm").mkdir()
    (tmp_path / "brisk").mkdir()
    calm = command.build_parser(contract).parse_args(argv(tmp_path / "calm"))
    assert command.preflight(calm, contract)["models"]["toy_vision"]["backend"] == "typesafe"
    brisk = command.build_parser(contract).parse_args(argv(tmp_path / "brisk") + ["--tone", "brisk"])
    with pytest.raises(Refused) as refused:
        command.preflight(brisk, contract)
    assert str(refused.value) == "the liquid key's environment variable LIQUID_API_KEY is unset or empty"


@pytest.mark.parametrize("declared, words", [
    ({"pitch": {"high": ("liquid",)}}, "'pitch' is not one of its options"),
    ({"tone": {"shrill": ("liquid",)}}, "tone: 'shrill' is not one of its values"),
    ({"tone": {"brisk": ("openai",)}}, "tone=brisk: its providers are some of"),
    ({"tone": {"brisk": ("liquid", "liquid")}}, "each once"),
    ({"tone": {"brisk": "liquid"}}, "tone=brisk: its providers are some of"),
    ({"tone": {}}, "tone: an object of its values"),
])
def test_an_option_provider_is_a_value_of_one_of_its_options_calling_known_providers(declared, words):
    with pytest.raises(ValueError) as refused:
        dataclasses.replace(CONTRACT, option_providers=declared)
    assert "its option_providers: " in str(refused.value) and words in str(refused.value)



def test_a_contract_names_the_option_values_whose_runs_are_told_no_card():
    """``card_free`` (fw-1): option values of a harness taking the robot_card input whose runs read no card; it is
    refused for a harness without the input or for a value none of its options has, and recorded in ``describe``."""
    told = dataclasses.replace(CONTRACT, inputs=("level", "start_pose_map", "robot_card"), card_free={"tone": ("brisk",)})
    assert told.describe()["card_free"] == {"tone": ["brisk"]} and "card_free" not in CONTRACT.describe()
    with pytest.raises(ValueError, match="only a harness taking the robot_card input"):
        dataclasses.replace(CONTRACT, card_free={"tone": ("brisk",)})
    with pytest.raises(ValueError, match=r"its card_free: tone: some of its values"):
        dataclasses.replace(told, card_free={"tone": ("shouting",)})


def test_a_contract_names_the_option_values_whose_runs_localize():
    """``localizing`` (fw-19): option values of a localization-free harness whose runs name places on the map (mip_nav's
    ``localize=yes``); refused for a harness that does not declare localization_free or for a value none of its options
    has, and recorded in ``describe``."""
    free = dataclasses.replace(CONTRACT, settings=("U", "K"), localization_free=True)
    told = dataclasses.replace(free, localizing={"tone": ("brisk",)})
    assert told.describe()["localizing"] == {"tone": ["brisk"]} and "localizing" not in free.describe()
    with pytest.raises(ValueError, match="only a harness that declares localization_free names the runs that localize"):
        dataclasses.replace(CONTRACT, localizing={"tone": ("brisk",)})
    with pytest.raises(ValueError, match=r"its localizing: tone: some of its values"):
        dataclasses.replace(free, localizing={"tone": ("shouting",)})


def test_a_contract_names_the_option_values_whose_runs_are_an_ablation():
    """``ablations`` (fw-22): option values whose runs are a row of their own (mip_nav's routes cells); refused for a
    value none of its options has, and recorded in ``describe``."""
    told = dataclasses.replace(CONTRACT, ablations={"tone": ("brisk",)})
    assert told.describe()["ablations"] == {"tone": ["brisk"]} and "ablations" not in CONTRACT.describe()
    with pytest.raises(ValueError, match=r"its ablations: tone: some of its values"):
        dataclasses.replace(CONTRACT, ablations={"tone": ("shouting",)})


def test_a_contract_declares_the_runs_that_offer_open_door_and_refuses_a_contradiction():
    """fw-27 (1): every run (``opens_doors``, a harness that calls it itself) or the runs choosing some option values
    (``door_options``), recorded in ``describe``; both at once, or a value none of its options has, refused. Its words
    are approved (fw-32), so a contract with model roles may declare either, as one with no model role (a reference
    bound, oracle_route) may."""
    assert CONTRACT.roles
    no_model = dataclasses.replace(CONTRACT, roles=(), pending_kinds=(), tools={}, opens_doors=True)
    assert no_model.describe()["opens_doors"] is True
    every = dataclasses.replace(CONTRACT, opens_doors=True)
    assert every.describe()["opens_doors"] is True and "door_options" not in every.describe()
    some = dataclasses.replace(CONTRACT, door_options={"tone": ("brisk",)})
    assert some.describe()["door_options"] == {"tone": ["brisk"]} and "opens_doors" not in some.describe()
    assert "opens_doors" not in CONTRACT.describe() and "door_options" not in CONTRACT.describe()
    with pytest.raises(ValueError, match="names no option"):
        dataclasses.replace(CONTRACT, opens_doors=True, door_options={"tone": ("brisk",)})
    with pytest.raises(ValueError, match="its door_options"):
        dataclasses.replace(CONTRACT, door_options={"tone": ("shouting",)})
    with pytest.raises(ValueError, match="opens_doors is True or False"):
        dataclasses.replace(CONTRACT, opens_doors="yes")
