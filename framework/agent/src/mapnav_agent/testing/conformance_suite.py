"""The conformance suite: the checks every harness's own tests run, run against any harness from outside it, with no
framework pin edited. `./mapnav conformance --harness NAME` (``mapnav_runner.conformance``) runs this module under
pytest in a process of its own, on the harness's PYTHONPATH, and turns each failed test into one line of its report.

What it checks, through the harness's conformance hook:
- the command contract (``command_contract``): every case of ``NAVIGATE_CASES`` (a case the contract does not have is
  skipped, as in every harness's suite), ``budgets`` and ``describe``, through the harness's own ``main``;
- the commands the runner builds for the harness's episodes parse with its own parser;
- the hook's real offline trips: every events.jsonl is mapnav.events/1 (``event_check``, the stream rules with the
  hook's counted localization sources), the arrival contract holds (``check_arrival_event``) with at least one trip
  that declares arrival and one that does not, and each role's calls carry only its declared channels and render every
  one of them (``channels.declaration_problems``, with the hook's allowlist: the golden rule, MAINTAINING.md 4.3).

The hook is the harness's ``tests/conformance.py`` (test code; no module under any src/ imports it). It defines:
- ``COMMAND``: a ``command_contract.Command`` (its ``main``, its ``CONTRACT``, a valid navigate argv for a test folder,
  the stub that replaces its gateways, clients, executor and trip);
- ``trips(folder)``: runs its real trips offline (stand-in models, the toolkit's fake world: no model call, no
  simulator) into records folders under ``folder`` and returns them;
- optionally ``COUNTED_SOURCES`` (default: none; the localization sources that count, event rule S7),
  ``CHANNEL_ALLOWLIST`` (default: none; {role: {declared entry: reason}} for entries no trip renders) and, for a
  harness with model roles, ``OFFLINE_RUN``: the run options ({option: value}) under which a full run of it calls no
  model (mip_nav: a cell on MIP's scripted endpoint), so the runner's trip runs it on the CPU world too.
The hook's folder goes first on ``sys.path`` (it may import its own test modules, as its suite does; one whose name
another suite also holds by file, ``mapnav_toolkit.testing.siblings.sibling``).
``harnesses/reference/random_walk/tests/conformance.py`` is the template ``./mapnav new-harness`` copies.

The runner passes, by environment: ``HOOK_ENV`` the hook's file, ``COMMANDS_ENV`` a JSON file of the navigate argv
lists it builds for the harness (``python -m <harness>`` stripped), ``TRIPS_ENV`` an empty folder for the trips; the
suite writes ``TRIPS_MANIFEST`` there (the records folders), which the runner then reads with its own readers.

The same checks run over every registered harness in the offline tests (tier 1, root tests/test_harness_conformance.py),
through the functions below (``event_format_problems``, ``arrival_problems``, ``channel_problems``,
``commands_problems``), so the two never differ.
"""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import sys

import pytest

from ..command import build_parser
from .channels import Observed, declaration_problems
from .command_contract import NAVIGATE_CASES, check_arrival_event, check_budgets, check_describe, check_navigate
from .event_schema import assert_valid_events

HOOK_ENV = "MAPNAV_CONFORMANCE_HOOK"
COMMANDS_ENV = "MAPNAV_CONFORMANCE_COMMANDS"
TRIPS_ENV = "MAPNAV_CONFORMANCE_TRIPS"
TRIPS_MANIFEST = "conformance_trips.json"
HOOK_NAMES = ("COMMAND", "trips")            # what every hook defines


def _given(name: str) -> Path:
    value = os.environ.get(name)
    if not value:
        pytest.fail(f"{name} is not set: run this suite through ./mapnav conformance --harness NAME")
    return Path(value)


def load_hook(path: Path, name: str = "conformance"):
    """The hook module at ``path`` (as the module ``name``, its folder first on sys.path); a hook without
    ``HOOK_NAMES`` fails, naming them. A harness's own tests load theirs as ``<harness>_conformance``: one pytest
    process runs every harness's suite (the root conftest.py), and each hook is a ``tests/conformance.py``."""
    path = Path(path)
    if not path.is_file():
        pytest.fail(f"no conformance hook at {path} (harnesses/reference/random_walk/tests/conformance.py is the "
                    "template)")
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    missing = [name for name in HOOK_NAMES if not hasattr(module, name)]
    if missing:
        pytest.fail(f"the conformance hook {path} defines no {missing}")
    return module


def offline_run(hook):
    """The hook's ``OFFLINE_RUN`` (a dict of the harness's own option names and values), None without one; anything
    else fails, naming it."""
    value = getattr(hook, "OFFLINE_RUN", None)
    if value is not None and not (isinstance(value, dict) and all(isinstance(k, str) and isinstance(v, str)
                                                                   for k, v in value.items())):
        pytest.fail(f"the hook's OFFLINE_RUN is {value!r}: give a dict of option names to values, or leave it out")
    return value


@pytest.fixture(scope="module")
def hook():
    return load_hook(_given(HOOK_ENV))


@pytest.fixture(scope="module")
def trips(hook):
    """The hook's trips, run once into ``TRIPS_ENV``, listed in ``TRIPS_MANIFEST`` for the runner."""
    folder = _given(TRIPS_ENV)
    records = [Path(r) for r in hook.trips(folder)]
    (folder / TRIPS_MANIFEST).write_text(json.dumps({"records": [str(r) for r in records],
                                                     "offline_run": offline_run(hook)}, indent=2))
    if not records:
        pytest.fail("the hook's trips(folder) returned no records folder")
    return records


def _label(records: Path) -> str:
    """A trip's records folder as its report names it: relative to the trips folder."""
    try:
        return str(records.relative_to(_given(TRIPS_ENV)))
    except ValueError:
        return str(records)


def _first_line(exc: BaseException) -> str:
    return (str(exc).strip().splitlines() or [type(exc).__name__])[0]


# ----- the checks, as functions: this suite's tests below and the root's parametrized suite over every registered
# harness (tests/test_harness_conformance.py) both call them
def event_format_problems(hook, trips, label=str) -> list:
    """Each trip's events.jsonl that is not mapnav.events/1 (the stream rules with the hook's counted localization
    sources), one line each."""
    sources = getattr(hook, "COUNTED_SOURCES", ())
    problems = []
    for records in trips:
        try:
            assert_valid_events(records / "events.jsonl", hook.COMMAND.contract.package, counted_sources=sources)
        except (AssertionError, OSError, ValueError) as exc:
            problems.append(f"{label(records)}: {_first_line(exc)}")
    return problems


def arrival_problems(trips, label=str) -> list:
    """The arrival contract (``check_arrival_event``) broken by a trip, or the trips not holding one that declares
    arrival and one that does not."""
    problems, declared = [], set()
    for records in trips:
        try:
            declared.add(check_arrival_event(records) is not None)
        except (AssertionError, OSError, ValueError, KeyError) as exc:
            problems.append(f"{label(records)}: {_first_line(exc) or 'arrival contract broken'}")
    if not problems and declared != {True, False}:
        problems.append("the hook's trips must hold one that declares arrival and one that does not (they "
                        f"{'all' if declared == {True} else 'never'} declare arrival)")
    return problems


def channel_problems(hook, trips, label=str) -> list:
    """Each role's calls that carry a channel it does not declare, or a declared channel no trip renders (the hook's
    ``CHANNEL_ALLOWLIST`` excepted)."""
    observed, problems = Observed(), []
    for records in trips:
        try:
            observed.add_events(records / "events.jsonl")
        except (AssertionError, OSError, ValueError, KeyError) as exc:
            problems.append(f"{label(records)}: {_first_line(exc)}")
    return problems + declaration_problems(hook.COMMAND.contract, observed, getattr(hook, "CHANNEL_ALLOWLIST", None))


def commands_problems(contract, commands) -> list:
    """The navigate argv lists (``python -m <harness>`` stripped) its own parser refuses or reads as another command."""
    if not commands:
        return ["the runner built no command for this harness"]
    parser = build_parser(contract)
    problems = []
    for argv in commands:
        try:
            parsed = parser.parse_args(argv)
        except SystemExit:
            problems.append(f"its parser refuses the command the runner builds: {' '.join(argv)}")
            continue
        if parsed.command != "navigate":
            problems.append(f"the command the runner builds parses as {parsed.command!r}: {' '.join(argv)}")
    return problems


@pytest.mark.parametrize("case", NAVIGATE_CASES)
def test_navigate_keeps_the_contract(hook, case, tmp_path, monkeypatch, capsys):
    check_navigate(hook.COMMAND, case, tmp_path, monkeypatch, capsys)


def test_budgets_command(hook, capsys):
    check_budgets(hook.COMMAND, capsys)


def test_describe_command(hook, capsys):
    check_describe(hook.COMMAND, capsys)


def test_the_runner_s_commands_parse(hook):
    problems = commands_problems(hook.COMMAND.contract, json.loads(_given(COMMANDS_ENV).read_text()))
    assert not problems, "; ".join(problems)


def test_its_trips_keep_the_event_format(hook, trips):
    problems = event_format_problems(hook, trips, _label)
    assert not problems, "; ".join(problems)


def test_its_trips_keep_the_arrival_contract(trips):
    problems = arrival_problems(trips, _label)
    assert not problems, "; ".join(problems)


def test_its_trips_send_each_role_exactly_its_channels(hook, trips):
    problems = channel_problems(hook, trips, _label)
    assert not problems, "; ".join(problems)
