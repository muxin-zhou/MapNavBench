"""mip_nav's conformance hook: what `./mapnav conformance --harness mip_nav` (mapnav_runner.conformance) and this suite's own tests run the
shared checks against (mapnav_agent.testing.conformance_suite says what a hook holds):

- ``COMMAND``: its command for the command-contract checks: its own ``main`` and ``CONTRACT``, a valid navigate argv in a test folder
  (setting K, told the Go2's card), and the stub that replaces its executor and trip;
- ``trips(folder)``: real trips offline (tests/standin.py: the real MipNavTrip over the box world, MIP's runner, the real CLI on MIP's
  scripted endpoint), in U (the briefing's first version), K (told the Go2's card), the oracle level, the start and its route row
  (O105), a withheld map and a session that ends without arriving: together they render every channel the navigator declares. Without MIP's interpreter they fail, naming the fix (standin.needs_mip);
- ``COUNTED_SOURCES``: ``localize``, its localize action's rows (under the localize option, fw-19), ``map_at``, the owned map's
  ``at`` (under working_map graph, P31), and ``position_fix``, the tracked position's fix (under position tracked, P35; its
  ``position_tracked`` rows count not); ``CHANNEL_ALLOWLIST``: none;
- ``OFFLINE_RUN``: the cell its runner trip runs (``./mapnav conformance``, a ``--sim kinematic`` run): MIP's scripted endpoint, the real
  CLI and bridge, no model and no tokens.

It is test code: no module under any src/ imports it."""
import json
from pathlib import Path

import mapnav_toolkit.controller
from mapnav_agent.testing.command_contract import Command, Part
from mapnav_toolkit.testing.fake_world import FAKE_GEOMETRY
from mapnav_toolkit.robot_card import card_path, load_card
from mapnav_toolkit.testing.fixtures import area_c_map

import mip_nav.trip
from mip_nav import cli
from mip_nav.env import LOCALIZE_SOURCE
from mip_nav.trip_graph import MAP_AT_SOURCE
from mip_nav.trip_position import FIX_SOURCE

ROOT = Path(__file__).resolve().parents[4]          # this checkout

START_POSE = json.dumps({"fx": 0.5, "fy": 0.5, "heading_map_deg": 90.0})
COUNTED_SOURCES = (LOCALIZE_SOURCE, MAP_AT_SOURCE, FIX_SOURCE)    # its localization sources that count (rule S7): the localize
                                                      # option's (fw-19), the owned map's at (P31), the tracked position's fix (P35)
CHANNEL_ALLOWLIST = {}
OFFLINE_RUN = {"cell": "map2world_free_walk"}     # a full run that calls no model (cli.FREE_CELLS)


def argv(folder):
    area_c_map(ROOT, folder)                                    # a map whose parse the parse cache holds
    (folder / "adapter.json").write_text(json.dumps({"socket_path": "/tmp/s", "geometry": dict(FAKE_GEOMETRY)}))
    return ["navigate", "--map", str(folder / "map.png"), "--request", "Go to the cafe", "--start-pose-map", START_POSE,
            "--robot-card", str(card_path("go2_harness")), "--episode-id", "area_C-L2-dev-0029", "--repeat", "0",
            "--adapter-config", str(folder / "adapter.json"), "--records", str(folder / "trip"),
            "--success-radius-m", "3", "--execute", "--allow-model-calls"]


def stub(monkeypatch, parts, trip, connect_error):
    def seat(**kwargs):
        parts.append(Part("navigator"))
        return parts[-1]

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

    monkeypatch.setattr(mapnav_toolkit.controller, "connect", connect)
    monkeypatch.setattr(mip_nav.trip, "MipNavTrip", Trip)
    monkeypatch.setattr(mip_nav.trip, "Seat", seat)


COMMAND = Command(main=cli.main, contract=cli.CONTRACT, argv=argv, stub=stub)


def trips(folder):
    from standin import START_POSE as POSE, StandInOracle, StandInRouteOracle, run
    folder = Path(folder)
    run(folder, name="u")
    run(folder, name="k", start_pose=POSE, card=load_card(card_path("go2_harness")))      # the card version, the default; u the first
    run(folder, name="oracle", oracle=StandInOracle)
    run(folder, name="start_route", oracle=StandInRouteOracle, oracle_row="oracle-start-route")      # O105: told_route
    run(folder, name="withheld", map_condition="withheld", moves=[["observe", {"target": "map"}], ["step", {"actions": [{"declare_arrival": "here"}]}]])
    run(folder, name="ends", cell="map2world_free_no_arrival")
    return [folder / name for name in ("u", "k", "oracle", "start_route", "withheld", "ends")]
