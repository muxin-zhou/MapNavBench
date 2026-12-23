"""The evaluation suite's shared helpers (its fixtures are in conftest.py): small cameras and rigs, a simulator
configuration, followers, a run folder's files, the comparison caps and the out-of-area frame the tests use."""
import dataclasses
from pathlib import Path

from mapnav_eval.jsonl import jsonl_lines
from mapnav_eval.run_config import table_caps
from mapnav_eval.sim import ExecutorParams, OdometryNoise, SimConfig

SMALL_CAM = dict(width=64, height=36)
# The benchmark caps of the tests' comparison runs: the cap table of an episode whose row froze 52.33 m (area C's
# area_C-L2-dev-0029), its walk cap the episode's own (``run_config.table_caps``).
EXAMPLE_REF_LENGTH_M = 52.33
CAPS = table_caps(EXAMPLE_REF_LENGTH_M)


def rig_of(cameras, name="test"):
    """A rig (``mapnav_eval.sim.rig``) of these camera dicts (mapnav.rig/1 cameras)."""
    from mapnav_eval.sim.rig import from_document
    return from_document({"schema": "mapnav.rig/1", "name": name, "cameras": list(cameras)}, "test")


def small_rig(**size):
    """The default rig's cameras at a small resolution (``SMALL_CAM``), for speed."""
    import copy
    from mapnav_eval.sim.rig import default_rig
    cams = copy.deepcopy(default_rig().document["cameras"])
    for c in cams:
        c.update(size or SMALL_CAM)
    return rig_of(cams, "small")


def small_config(noise=True, rig=None, **ex):
    return SimConfig(executor=dataclasses.replace(ExecutorParams(), **ex),
                     odom_noise=OdometryNoise(enabled=noise), rig=rig or small_rig())


def follower(name="navverse_waypoint", route=False, **params):
    from mapnav_eval.sim.followers import FollowerConfig
    return FollowerConfig(name=name, params=params, route_primitives=route)


def run_files(sim) -> dict:
    """The run folder's files: JSON lines parsed, wall-clock stamps dropped (run.json "wall_start", sim_log "wall"),
    frames as bytes."""
    import json as _json
    out = {}
    for p in sorted(Path(sim.run_dir).rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(sim.run_dir).as_posix()
        if p.suffix == ".jsonl":
            out[rel] = [{k: v for k, v in _json.loads(x).items() if k != "wall"}
                        for x in jsonl_lines(p.read_text()) if x.strip()]
        elif p.suffix == ".json":
            d = _json.loads(p.read_text())
            d.pop("wall_start", None)
            out[rel] = d
        else:
            out[rel] = p.read_bytes()
    return out


# Every comparison run enforces the out-of-area rule (owner decision 2026-10-14); tests use this broad eval-side frame.
AREA_FRAME = {"frame_carla": {"x0": -1000.0, "x1": 1000.0, "y0": -1000.0, "y1": 1000.0},
              "carla_to_isaac": {"M": [[1, 0, 0], [0, -1, 0], [0, 0, 1]], "t": [0, 0, 0]}, "margin_m": 20.0}


def area_rule(frame=None):
    from mapnav_eval.provenance import area_rule_identity
    return area_rule_identity(AREA_FRAME if frame is None else frame)["area_rule_sha256"]


AREA_RULE = area_rule()                     # the identity of AREA_FRAME given in-process (as a dict)


def area_frame_file(tmp_path):
    """The frame as an eval-side FILE (what a server gets) and its rule identity."""
    import json as _json
    p = Path(tmp_path) / "area_frame.json"
    p.write_text(_json.dumps(AREA_FRAME))
    return str(p), area_rule(str(p))


# A world's door states on the CPU box world (``sim.world.WorldDoors``, ``sim.doors.DoorSlot``): a wall at x 3.1 with two
# doorways, each with its leaf, a door (a at y 0, b at y 3), and a third door, c, a leaf standing free at x -2. Each door
# is named by an element path, as a stage's door reads (the stage smoke's twin, ``sim.smoke_stage``, does the same).
DOOR_A, DOOR_B, DOOR_C = "/World/Doors/a", "/World/Doors/b", "/World/Doors/c"


def doors_box_world():
    from mapnav_eval.sim.carrier.boxworld import BoxWorld, Solid

    def plate(name, x, y0, y1, half_x):
        return Solid(name, (x, (y0 + y1) / 2, 1.0), (half_x, (y1 - y0) / 2, 1.0))
    return BoxWorld([plate("wall_1", 3.1, -4.0, -0.5, 0.05), plate("wall_2", 3.1, 0.5, 2.5, 0.05),
                     plate("wall_3", 3.1, 3.5, 5.0, 0.05), plate("leaf_a", 3.1, -0.5, 0.5, 0.03),
                     plate("leaf_b", 3.1, 2.5, 3.5, 0.03), plate("leaf_c", -2.0, -0.5, 0.5, 0.03)],
                    doors={DOOR_A: ["leaf_a"], DOOR_B: ["leaf_b"], DOOR_C: ["leaf_c"]})


def doors_world(rung="W1", open_=(DOOR_A,), shut=(DOOR_B,), **more):
    """A ``mapnav.world/1`` document whose doors block opens the doors ``open_`` and shuts ``shut``, each door made of
    its one element (its id); a door named in neither is as without the block."""
    doc = {"schema": "mapnav.world/1", "rung": rung, "summary": "a doorway shut for the trip", "layers": [],
           "events": [], "doors": {"rule": "the trip's closure: one doorway shut, the other doors open",
                                   "open": [{"id": d, "elements": [d]} for d in open_],
                                   "shut": [{"id": d, "elements": [d]} for d in shut]}}
    doc.update(more)
    return doc
