"""mip_nav's trips with no simulator and no model: the real MipNavTrip and the shared point controller over the toolkit's box world, MIP's own
runner, the real CLI of the seat on MIP's scripted endpoint (a cell's ``api: fake``), MIP's bridge and the tools of mip/tools/map2world.
Each needs MIP's interpreter (``trip.mip_python``): a test fails without it (``needs_mip``), naming the fix, since these
tests pin what a model is sent and must never go quietly unrun."""
import json
from pathlib import Path
import shutil

from PIL import Image
import pytest

from mapnav_agent.jsonl import jsonl_lines
from mapnav_toolkit.blocked_check import GO_AROUND, RuleBlockedCheck
from mapnav_toolkit.controller import PointController, WalkLimits
from mapnav_toolkit.refusal import Refused
from mapnav_toolkit.testing.fake_world import Box, FakeAdapter

from mip_nav.trip import READING_TEXTS, MipNavBudgets, MipNavTrip, Seat, mip_python

REQUEST = "Take me to the bus shelter by the park."
START_POSE = {"fx": 0.25, "fy": 0.5, "heading_map_deg": 90.0}
PARSE = '{\n "schema_version": "a stand-in",\n "nodes": [\n  {"id": "n1", "name": "the $5 cafe"}\n ],\n "edges": []\n}\n'
WALL = Box(1.0, 1.5, -10.0, 10.0)            # a wall across the way ahead, 1 m off the start (it faces +x)
SEATS = {"cc": ("claude", "claude-opus-5-5"), "codex": ("codex", "gpt-6-astra"), "mini": ("mini", "claude-opus-5-5")}


MIP_FIX = "run scripts/setup.sh (it builds MIP's interpreter when it is missing and uv is there)"


def needs_mip() -> str:
    """MIP's interpreter (``trip.mip_python``); the calling test FAILS without it, with the reason and the fix (a test
    that pins what a model is sent is never skipped for a missing interpreter: one command sets a machine up)."""
    try:
        return mip_python()
    except Refused as refused:
        pytest.fail(f"{refused}; fix: {MIP_FIX}", pytrace=False)


def a_map(folder, size=(400, 300)) -> Path:
    path = Path(folder) / "map.png"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", size, (240, 236, 220)).save(path)
    return path


def a_parse(folder, parse=None) -> Path:
    """The parse a shown map's turn sends: the stand-in's, or ``parse`` (a raw parse, as JSON; or a reading's ``topology.json`` bytes,
    written as they are)."""
    path = Path(folder) / "topology.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(PARSE.encode("utf-8") if parse is None else parse if isinstance(parse, bytes)
                     else json.dumps(parse, indent=1).encode("utf-8"))
    return path


class StandInOracle:
    """The oracle level's channel on the box world, as the method reads it; its extras reach no text."""

    def __init__(self, adapter):
        self.adapter, self.reads, self.closed = adapter, [], False

    def read(self, channel):
        assert channel == "pose"
        pose = {"fx": 0.5, "fy": 0.25, "heading_map_deg": 270.0, "node": "n-secret", "goal_distance_m": 123.25}
        self.reads.append(pose)
        return pose

    def close(self):
        self.closed = True


class StandInRouteOracle:
    """The start and its route row's two channels (oracle-start-route, O105) on the box world, as the method reads them: setting
    K's start pose and the told route, each read once, at the start. Its pose channel is not open: a read of it fails the test."""
    ROUTE = "n1 (Main gate); a point 50% across and 20% down the map; n7 (Cafe)"

    def __init__(self, adapter):
        self.adapter, self.reads, self.closed = adapter, [], False

    def read(self, channel):
        assert channel in ("start_pose", "route"), channel
        self.reads.append(channel)
        return dict(START_POSE) if channel == "start_pose" else self.ROUTE

    def close(self):
        self.closed = True


# The door world (fw-27 (1), its words approved: fw-32): a wall across the way at x 3.0 to 3.2 with a doorway |y| < 0.6 shut by a door leaf
# (a box), the robot placed 0.5 m short of it, facing it (+x).
DOOR_LEAF, DOOR_START = Box(3.0, 3.2, -0.6, 0.6), (2.5, 0.0, 0.0)


def door_adapter(ledger=None, params=None):
    """The stand-in's adapter with a door action, as oracle_route's offline tests build one (harnesses/reference/oracle_route/tests/
    test_trip_offline.py, ``door_run``): the toolkit's FakeAdapter has none, so its ``open_door`` is the real placeholder rule
    (``mapnav_eval.sim.doors.OracleDoor``: reach, the cone in front, the line of sight over the world's boxes less the judged door's leaf)
    over the one closed door, which takes the leaf out of the world when it opens. ``adapter.door_calls``: (x, y, yaw degrees, the door
    opened or None, why not) per call. It replaces the adapter's ``open_door`` on the instance, so the measured adapter's own
    (``HarnessAdapter.open_door``: its ledger row ``door_action`` and its report's conversion) is not on such a trip's path; the toolkit's
    test_runtime_adapter.py::test_the_door_action_passes_through_the_adapter_and_its_ledger_and_moves_nothing holds that one."""
    import math
    from mapnav_eval.sim.carrier.boxworld import Solid
    from mapnav_eval.sim.doors import Door, DoorState, OracleDoor, solids_clear
    leaf = DOOR_LEAF
    adapter = FakeAdapter([Box(3.0, 3.2, -5.0, -0.6), Box(3.0, 3.2, 0.6, 5.0), leaf], ledger=ledger, params=params)
    adapter.place(*DOOR_START)
    corners = ((leaf.x_min, leaf.y_min), (leaf.x_max, leaf.y_min), (leaf.x_max, leaf.y_max), (leaf.x_min, leaf.y_max))
    closed = [Door("d", (corners,), ((leaf.x_min + leaf.x_max) / 2, 0.0), 0.0, 2.0)]
    adapter.door_calls = []

    def clear(door_id, segments):                  # the world's boxes as they stand, the judged door's leaf left out
        return solids_clear([Solid("b", ((b.x_min + b.x_max) / 2, (b.y_min + b.y_max) / 2, b.height_m / 2),
                                   ((b.x_max - b.x_min) / 2, (b.y_max - b.y_min) / 2, b.height_m / 2))
                             for b in adapter.sim.boxes if not (door_id == "d" and b is leaf)], segments)

    def open_door():
        sim = adapter.sim
        out = OracleDoor().open(DoorState(sim.x, sim.y, 0.0, sim.yaw, adapter.sim.params.robot_radius_m, tuple(closed), clear=clear))
        adapter.door_calls.append((round(sim.x, 2), round(sim.y, 2), round(math.degrees(sim.yaw), 1), out.door, out.detail.get("why")))
        if out.door is None:
            return {"opened": False, "reason": out.reason}
        closed.clear()
        sim.boxes = tuple(b for b in sim.boxes if b is not leaf)
        return {"opened": True, "reason": None}
    adapter.open_door = open_door
    return adapter


def script(*moves) -> str:
    """A scripted endpoint's script, as an override of the runner's command line."""
    return "api.gateway_script='" + json.dumps([[tool, args] for tool, args in moves]) + "'"


def run(folder, *, name="trip", cell="map2world_free_walk", seat="cc", moves=None, overrides=(), boxes=(), budgets=MipNavBudgets(),
        map_condition="shown", start_pose=None, oracle=None, ledger=None, arrival_m=3.0, view_size="640x360", params=None, card=None,
        step_actions=(), parse=None, map_text="parse", executable=None, working_map=False, doors=False, show_limits=False,
        map_size=(400, 300), working_graph=False, position="off", odometry="off", place=None, go_to="off", limits=None, rig=None,
        arrival_mark="off", map_gap="off", trip_rules="untold", oracle_row=None, route_form="list", ask_where=0):
    """One trip into ``folder/name``: returns (result, events, the fake adapter). ``executable``: the seat's CLI (None: the seat's own;
    a test's wire relay, ``wire_capture.Relay.cli``). ``working_map``: the option on (P30, give its three actions in
    ``step_actions``); ``working_graph``: the option graph (the owned map, P31). ``doors``: the door world (``door_adapter``; ``boxes`` unused), for a
    trip offered open_door. ``show_limits``: the card's declared limits told too (give ``card``). ``map_size``: the stand-in map
    picture's size. ``position``: the option position (P35: tracked, give ``at`` in ``step_actions``). ``odometry``: the option
    odometry (round 3 T3: line). ``place``: (x, y, yaw degrees), the robot's pose (its odometry) before the first capture
    (the box world's own default: none). ``go_to``: the option go_to (round 3 T5: point, give ``go_to`` in ``step_actions``).
    ``limits``: the point controller's ``WalkLimits`` (None: its own defaults). ``rig``: the box world's cameras (None: the default
    rig; not with ``doors``). ``arrival_mark``: the option arrival_mark (round 3 T8: depth). ``map_gap``: the option map_gap (round 3
    T12: stated or stated_reading). ``trip_rules``: the option trip_rules (round 3 T22: told; its trip refuses a ledger that bounds the
    walk, so give ``ledger`` with its walk cap null). ``oracle_row``: the labelled oracle row ``oracle`` serves (None: the oracle
    level's, as before). ``route_form``: the option route_form (Stage 2 Phase 0.5's arms: drawn, suggested, checkpoints; their
    trip refuses them while their switch is off). ``ask_where``: the option ask_where (W6: the questions the robot may ask, in the
    row oracle-ask-where; give ``oracle`` and ``oracle_row``)."""
    needs_mip()
    backend, model = SEATS[seat]
    if seat == "codex":
        executable = shutil.which("codex")
        if executable is None:
            pytest.skip("the codex seat needs the codex CLI")
    trip_dir = Path(folder) / name
    adapter = door_adapter(ledger=ledger, params=params) if doors else FakeAdapter(boxes, ledger=ledger, params=params, rig=rig)
    if place is not None:
        adapter.place(*place)
    controller = PointController(adapter, RuleBlockedCheck(GO_AROUND), limits or WalkLimits())
    shown = map_condition != "withheld"
    result = MipNavTrip(request=REQUEST, seat=Seat(backend=backend, model=model, effort="xhigh", executable=executable), cell=cell, executor=controller,
                        trip_dir=trip_dir, budgets=budgets, map_path=(a_map(folder) if map_size == (400, 300) else a_map(folder, size=map_size)) if shown else None,
                        map_blank=map_condition == "blank", map_text=map_text,
                        map_topology=a_parse(folder, parse) if map_condition == "shown" and map_text in READING_TEXTS else None,
                        start_pose=start_pose, arrival_m=arrival_m, view_size=view_size, ledger=ledger,
                        oracle=None if oracle is None else oracle(adapter), oracle_row=oracle_row, card=card, show_limits=show_limits,
                        step_actions=step_actions, working_map=working_map,
                        **({"working_graph": True} if working_graph else {}), **({"position": position} if position != "off" else {}),
                        **({"odometry": odometry} if odometry != "off" else {}), **({"go_to": go_to} if go_to != "off" else {}),
                        **({"arrival_mark": arrival_mark} if arrival_mark != "off" else {}),
                        **({"map_gap": map_gap} if map_gap != "off" else {}),
                        **({"trip_rules": trip_rules} if trip_rules != "untold" else {}),
                        **({"route_form": route_form} if route_form != "list" else {}),
                        **({"ask_where": ask_where} if ask_where else {}),
                        overrides=[*overrides, *([script(*moves)] if moves else [])]).run()
    events = [json.loads(line) for line in jsonl_lines((trip_dir / "events.jsonl").read_text())]
    assert json.loads((trip_dir / "result.json").read_text()) == result
    return result, events, adapter


def kinds(events, kind):
    return [e for e in events if e["kind"] == kind]


def prompts(trip_dir) -> list:
    return [(folder / "prompt.txt").read_text() for folder in sorted((Path(trip_dir) / "navigator" / "calls").iterdir())]


def tool_rows(events, by="model"):
    return [e["data"]["tool"] for e in kinds(events, "tool_result") if (e.get("x") or {}).get("by") == by]
