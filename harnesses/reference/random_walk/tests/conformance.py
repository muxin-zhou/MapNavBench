"""random_walk's conformance hook: what `./mapnav conformance --harness random_walk` (mapnav_runner.conformance) and
this suite's own tests run the shared checks against (mapnav_agent.testing.conformance_suite says what a hook holds):

- ``COMMAND``: its command for the command-contract checks (mapnav_agent.testing.command_contract): its own ``main``
  and ``CONTRACT``, a valid navigate argv in a test folder, and the stub that replaces its executor and trip;
- ``trips(folder)``: the records folders of its real offline trips (the real RandomWalkTrip and the shared point
  controller over the toolkit's fake box world), one that declares arrival and one that does not;
- ``COUNTED_SOURCES``: the localization sources that count (none: a reference bound never localizes).

It is test code: no module under any src/ imports it. `./mapnav new-harness` copies it into every new harness."""
import json
from pathlib import Path

import mapnav_agent.gateways
import mapnav_toolkit.controller
from mapnav_agent.testing.command_contract import Command, Part
from mapnav_toolkit.testing.fixtures import area_c_map
from mapnav_toolkit.testing.siblings import sibling

import random_walk.trip
from random_walk import cli

ROOT = Path(__file__).resolve().parents[4]          # this checkout

START_POSE = json.dumps({"fx": 0.5, "fy": 0.5, "heading_map_deg": 90.0})
COUNTED_SOURCES = ()            # its localization sources that count (mapnav.events/1 rule S7): it never localizes


def argv(folder):
    area_c_map(ROOT, folder)                                    # a map whose parse the parse cache holds
    (folder / "adapter.json").write_text(json.dumps({"socket_path": "/tmp/s"}))
    return ["navigate", "--map", str(folder / "map.png"), "--request", "Go to the cafe", "--start-pose-map", START_POSE, "--seed", "1863939646",
            "--adapter-config", str(folder / "adapter.json"), "--records", str(folder / "trip"),
            "--execute", "--allow-model-calls"]


def no_gateway(*args, **kwargs):
    raise AssertionError("a reference bound builds no model gateway")


def stub(monkeypatch, parts, trip, connect_error):
    def connect(adapter_config, **kwargs):
        if connect_error is not None:
            raise connect_error
        parts.append(Part("executor"))
        return parts[-1]

    class Trip:
        def __init__(self, **kwargs):
            pass

        def run(self):
            return trip()

    monkeypatch.setattr(mapnav_agent.gateways, "make_gateway", no_gateway)
    monkeypatch.setattr(mapnav_toolkit.controller, "connect", connect)
    monkeypatch.setattr(random_walk.trip, "RandomWalkTrip", Trip)


COMMAND = Command(main=cli.main, contract=cli.CONTRACT, argv=argv, stub=stub)


def trips(folder):
    """Two real trips under ``folder``: a seed whose walk stops (a declared arrival) and a seed whose first three
    actions hold no stop under a three-action budget (the trip ends ``action_budget``, no arrival)."""
    offline = sibling(__file__, "test_trip_offline")      # its offline trips (another suite has one too)
    first_seed_with, run = offline.first_seed_with, offline.run
    folder = Path(folder)
    run(folder, first_seed_with(lambda a: "stop" in a and a.index("stop") >= 2), name="arrives")
    run(folder, first_seed_with(lambda a: "stop" not in a, length=3),
        budgets=random_walk.trip.RandomWalkBudgets(max_actions=3), name="ends")
    return [folder / "arrives", folder / "ends"]
