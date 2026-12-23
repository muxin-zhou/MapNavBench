"""A labelled oracle row on the evaluation side: what the runner gives its oracle channel and the relay its method
reads the channel through (``mapnav_eval.sim.oracle``: ``OracleChannel``, ``OracleRelay``; the method's side is
``mapnav_eval.sim.client.OracleClient``). EVALUATION SIDE: it reads the episode row and the level's warp (truth).

What each channel gives (``mapnav_eval.run_config.ORACLE_CHANNELS``; a channel the run does not enable is refused by
the channel, and one this module gives no data for is refused by the source):

- ``pose``: the true pose now on the map ({fx, fy, heading_map_deg}), the topology node nearest the true position by
  the scorer's rule (``nearest_node``) and the scorer's own headline arrival verdict (``goal_distance_m``,
  ``goal_arrived``, ``goal_side``: ``mapnav_eval.score.goal_arrival`` over the row's goal members and ``goal.walls``,
  or walked on its room zone for a room goal). Its frame (``pose_frame``): where the
  level's drawing draws the pose (``mapnav_eval.score.LevelDrawing``, clean round W1b, replacing O102's hub point: the
  warp's own numbers on a plain drawing, L0 to L2; on a sketch, L3 and L4, a rubber sheet that lies on the drawn ways
  and at the labelled things' marks, the heading read against the drawn ways round the robot), the nearest node with
  the parse placed in the same frame; every place a row is told on the map shares it (the route, the goal, setting K's
  start: ``MAP_PLACED``), so that oracle_route steers between its route's points and its pose in one frame, the
  drawing's (``MAP_PLACED_IN_WARP`` keeps O102's split, the warp's for a row told one of them); through the level's
  evaluation-side warp on a level without a drawn graph (area C's, a building floor's plan);
- ``map``: the route (``route_payload``): the episode row's reference route (the shortest legal path from the start to
  the goal's success region, its polyline) and then the front node of its oracle goal (on the ground-truth walkway
  graph, at the goal) when that point is an arrival place by the scorer's own test (``mapnav_eval.score.goal_arrival``),
  each point on the map with its distance along the route in metres, and the radius of the
  episode's headline zone (its area's success zones, ``mapnav_eval.score.success_zones``: owner decision O25); and,
  for a row whose route crosses doors (``doors_on_route``, fw-27 (1)), each door's crossing point on the map with its
  distance along the route and its id (``doors``: the id an oracle pose's ``doors_opened`` names, so oracle_route
  checks the door it opened is its route's); a row without doors keeps the payload's bytes;
- ``start_pose``: at t = 0 only, setting K's pinned start pose (``gate.k_start_pose_map``, worked out before any
  folder by ``episode.oracle_told``): the very pose a run in K is shown, never a second reading of it (O105);
- ``route``: the told route's text (``told_route``: the map's own route, its points in the reading's words or as
  places on the map), worked out before any folder and refused there unless it is the text the owner approved for
  the episode (O27; O105).

Every read is logged, as the channel logs it, to the run's evaluation folder (``READS_FILE``); report.json counts
them by channel."""
from __future__ import annotations

from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import secrets
from typing import Iterator, Optional


READS_FILE = "oracle_reads.jsonl"
ROUTE_SOURCE = ("episode row: reference_route.polyline (the shortest legal path from the start to the goal's success "
                "region), then goal.oracle_goal.front_world when it is an arrival place by mapnav_eval.score.goal_arrival")
DOORS_SOURCE = ("episode row: doors_on_route (the door elements the reference walk crosses, each where it first meets "
                "the door and its distance along the reference polyline; mapnav_runner.bim_episodes.doors_on_route)")
GOAL_RULE = ("mapnav_eval.score.goal_arrival: the scorer's headline arrival test (footprint distance within "
             "headline_m and no wall between on goal.walls; walked distance on a room zone for a room goal)")


# A room goal's distance is walked (fw-27 (4)); its words for ``goal_rule`` are not approved (MAINTAINING 9.3), so a
# labelled oracle row of a room goal is refused before it starts (``episode.prepare``).
ROOM_GOAL_UNWORDED = "ORACLE-ROOM-GOAL-UNWORDED"
# The channels that tell a place on the map: since W1b in the level's drawing's frame, as the pose (``pose_frame``).
MAP_PLACED = ("map", "goal", "start_pose")
# O102's split, kept as a switch (an owner question of the clean round's W1b): True tells a row told one of
# ``MAP_PLACED`` its places, and its pose, through the warp.
MAP_PLACED_IN_WARP = False
# A labelled oracle row's relay places its level's parse (its pose's nearest node), so a level with none is refused
# before the run (``parse_problem``).
ORACLE_LEVEL_UNPARSED = "ORACLE-LEVEL-UNPARSED"


def is_oracle_setting(setting: str) -> bool:
    """A labelled oracle row's setting, ``oracle-<what>`` (``mapnav_eval.run_config.SETTING_RE``)."""
    return setting.startswith("oracle-")


def check_contract(setting: str, channels) -> None:
    """A labelled oracle row's setting and channels as mapnav_eval's run config takes them (ValueError otherwise)."""
    from mapnav_eval.run_config import ORACLE_CHANNELS, SETTING_RE
    if not SETTING_RE.match(setting) or not is_oracle_setting(setting):
        raise ValueError(f"{setting!r} is not a labelled oracle row's setting (oracle-<what>)")
    unknown = sorted(set(channels) - set(ORACLE_CHANNELS))
    if not channels or unknown:
        raise ValueError(f"oracle row {setting}: its channels are some of {list(ORACLE_CHANNELS)}, not {unknown}")


def route_points(row: dict, zone=None) -> list:
    """The route in the world, [[x, y], ...]: the row's reference route polyline, then its oracle goal's front node
    when it is not the polyline's last point AND it is an arrival place by the scorer's own test
    (``mapnav_eval.score.goal_arrival``: within the headline radius and on the goal's own side of any wall; for a
    room goal, measured by walking on its ``zone`` with no walls check)."""
    from mapnav_eval.score import goal_arrival as scorer_arrival
    points = [[float(x), float(y)] for x, y in row["reference_route"]["polyline"]]
    front = [float(c) for c in row["goal"]["oracle_goal"]["front_world"]]
    if math.dist(points[-1], front) > 1e-6:
        arrival = scorer_arrival(row, zone)
        z = row["goal"].get("floor_level_m") if zone is not None else None
        _, _, ok = arrival(front[0], front[1], z)
        if ok:
            points.append(front)
    return points


def route_payload(row: dict, warp, zone=None) -> dict:
    """The ``map`` channel's route: its points on the map ({fx, fy} through the level's frame ``warp``: its drawing, a
    ``mapnav_eval.score.LevelDrawing``, as the oracle source tells the pose, or its evaluation-side warp, an
    ``eval.warp.Warp``) with their distance along the route in metres
    (``along_m``), the radius of the episode's headline zone (``success_radius_m``: its area's success zones) and the
    source."""
    from mapnav_eval.score import success_zones
    radius = success_zones(row.get("area"))["headline_m"]
    width, height = (float(v) for v in warp.map_size_px)
    points, along, waypoints = route_points(row, zone=zone), 0.0, []
    for i, (x, y) in enumerate(points):
        if i:
            along += math.dist(points[i - 1], (x, y))
        u, v = warp.world_to_map([x, y])
        waypoints.append({"fx": float(u) / width, "fy": float(v) / height, "along_m": round(along, 3)})
    out = {"kind": "route", "frame": "map: fx, fy are fractions of the map image's width and height",
           "waypoints": waypoints, "success_radius_m": radius, "source": ROUTE_SOURCE}
    if row.get("doors_on_route"):       # fw-27 (1): the closed doors the route crosses, where and how far along it
        doors = []
        for d in row["doors_on_route"]:
            u, v = warp.world_to_map([float(d["xy"][0]), float(d["xy"][1])])
            doors.append({"fx": float(u) / width, "fy": float(v) / height, "along_m": float(d["along_m"]),
                          "id": str(d["id"])})
        out["doors"] = doors
        out["doors_source"] = DOORS_SOURCE
    return out


def goal_distance(row: dict, zone=None):
    """``distance(x, y)``: the scorer's own goal distance of a world position (``mapnav_eval.score.goal_distance``:
    footprint distance, or walked on its ``zone`` for a room goal, fw-27 (4), its level unknown to the oracle's
    pose)."""
    from mapnav_eval.score import goal_distance as scorer_distance
    distance = scorer_distance(row, zone)
    return lambda x, y: float(distance(float(x), float(y)))


def goal_arrival(row: dict, zone=None):
    """``arrival(x, y) -> (distance_m, side, arrived)``: the scorer's own headline arrival test of a world position
    (``mapnav_eval.score.goal_arrival``: footprint distance plus ``goal.walls`` side check, or walked on its ``zone``
    for a room goal with no walls check)."""
    from mapnav_eval.score import goal_arrival as scorer_arrival
    arrival = scorer_arrival(row, zone)
    return lambda x, y: arrival(float(x), float(y))


def pose_frame(channels) -> str:
    """The frame a labelled oracle row's pose and places are told in (W1b): "drawing" (where the level's drawing draws
    them, ``mapnav_eval.score.LevelDrawing``: the warp's own numbers on a plain drawing), for every row; with
    ``MAP_PLACED_IN_WARP`` (O102's rule), "warp" for a row also told one of ``MAP_PLACED``."""
    return "warp" if MAP_PLACED_IN_WARP and set(channels) & set(MAP_PLACED) else "drawing"


def drawing_extras(level_files: dict) -> dict:
    """What a level's drawing reads beside its warp, drawn graph and labels: its drawn marks (``marks``: W3's
    ``marks.json`` beside its warp, when there is one; none, the zero correction, otherwise), the map's body its marks
    are cut to (``body``: the level's ``georef.json`` beside its warp, when there is one) and the area's landmarks
    (``landmarks``: ``area.json`` in the truth folder above it, each landmark's footprint pieces, when there is one)."""
    warp = Path(level_files["warp"])
    marks = Path(level_files.get("marks") or warp.parent / "marks.json")
    georef = Path(level_files.get("georef") or warp.parent / "georef.json")
    area = Path(level_files.get("area") or warp.parent.parent / "area.json")
    return {"marks": marks if marks.is_file() else None, "landmarks": area if area.is_file() else None,
            "body": georef if georef.is_file() else None}


def level_drawing(level_files: dict, gstar, r0_m: Optional[float] = None):
    """The level's drawing (``mapnav_eval.score.LevelDrawing``) from its warp, its drawn graph, its labels (when it has
    them), its drawn marks and the area's landmarks (``drawing_extras``) and the area's G* (``gstar``: the file), its
    sketch read at ``r0_m`` (the episode's headline radius), or None for a level without a drawn graph (area C's
    levels, a building floor's plan)."""
    if not level_files.get("drawn_graph") or gstar is None:
        return None
    from mapnav_eval.score import LevelDrawing
    labels = level_files.get("labels")
    return LevelDrawing.from_files(level_files["warp"], level_files["drawn_graph"], gstar,
                                   labels=labels if labels and Path(labels).is_file() else None, r0_m=r0_m,
                                   **drawing_extras(level_files))


def parse_problem(level_files: dict, area: str, level: str):
    """Why a labelled oracle row cannot run on this level, or None: its relay places the level's parse
    (``nearest_node``), so a level without one is refused before the run, naming the parse to make. The inputs' goal
    places are not needed (a level whose parse names a goal twice is built with its map alone and still runs, O102)."""
    parse = level_files.get("parse")
    if parse is not None and Path(parse).is_file():
        return None
    return (f"{ORACLE_LEVEL_UNPARSED}: area {area}'s level {level} has no parse; a labelled oracle row's relay places "
            f"its nodes (its pose's nearest node): ./mapnav parse-map --map {level_files.get('map')}")


def socket_path() -> str:
    """A fresh relay socket path (short: a Unix socket path holds at most 107 bytes)."""
    return f"/tmp/mapnav_oracle_{os.getuid()}_{secrets.token_hex(4)}.sock"


def told_record(told: dict) -> dict:
    """What report.json keeps of a row's told start and route: the start pose told, and the route's text with its
    sha256, its points (named from the reading, given as places), its drawn route and its rule."""
    out = {}
    if told.get("start_pose_map") is not None:
        out["start_pose_map"] = dict(told["start_pose_map"])
    route = told.get("route")
    if route is not None:
        out["route"] = {"text": route["text"], "sha256": route["sha256"], "points": len(route["points"]),
                        "named": route["named"], "by_position": route["by_position"],
                        "drawn_route": list(route["drawn_route"]), "rule": route["rule"]}
    return out


@contextmanager
def relay(server, run_config, row: dict, level_files: dict, evaluation: Path, socket: str,
          zone=None, gstar=None, told: Optional[dict] = None) -> Iterator[dict]:
    """The run's oracle channel served on ``socket`` while the method runs; yields the record report.json keeps
    (its channels, socket, reads file, the frame its pose is told in, and once the relay has stopped the reads counted
    by channel). ``gstar``: the area's G* file, which the level's drawing reads (``level_drawing``). ``told``: what the
    episode worked out before any folder for a row told its start or its route (``episode.oracle_told``): setting K's
    pinned start pose, which ``start_pose`` tells, and the approved told route, whose text ``route`` tells; the route
    checked again here, before the method starts, to hold nothing its level's map does not draw
    (``told_route.level_files_problem``: refused with ToldRouteError otherwise)."""
    from mapnav_eval.score import EvalChannel, load_eval_warp
    from mapnav_eval.sim.oracle import OracleRelay, make_oracle
    told = dict(told or {})
    if told.get("route") is not None:       # checked again as the run starts: nothing its level's map does not draw
        from . import told_route
        problem = told_route.level_files_problem(told["route"], row, level_files, told.get("route_start"))
        if problem:
            raise told_route.ToldRouteError(problem)
    from mapnav_eval.score import success_zones
    topology = json.loads(Path(level_files["parse"]).read_text())
    drawing = (level_drawing(level_files, gstar, r0_m=success_zones(row.get("area"))["headline_m"])
               if pose_frame(run_config.oracle_channels) == "drawing" else None)
    payload = route_payload(row, drawing if drawing is not None else load_eval_warp(level_files["warp"]),
                            zone=zone)
    route = told.get("route")
    source = EvalChannel(server).oracle_source(
        warp=level_files["warp"], topology=topology, map_payload=payload, drawing=drawing,
        start_pose_map=told.get("start_pose_map"), route_text=None if route is None else route["text"],
    ).with_goal_arrival(goal_arrival(row, zone), GOAL_RULE)
    reads_file = Path(evaluation) / READS_FILE
    counts: dict = {}

    def log(read: dict) -> None:
        counts[read["channel"]] = counts.get(read["channel"], 0) + 1
        with reads_file.open("a") as stream:
            stream.write(json.dumps(read, default=str) + "\n")
    record = {"channels": list(run_config.oracle_channels), "socket": socket, "reads_file": str(reads_file),
              "route_source": ROUTE_SOURCE, "goal_rule": GOAL_RULE, "source_info": dict(source.info),
              **({"told": told_record(told)} if told else {})}
    with OracleRelay(make_oracle(run_config, source, log), socket):
        yield record
    record["reads"] = dict(counts)
