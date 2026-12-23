"""Test data the suites share: the area C L2 map (which the method's parse cache holds) with its topology as an
hm3-map-1 wrapper (what the trips' loaders also take), and a robot card."""
from __future__ import annotations

import atexit
import json
from pathlib import Path
import shutil
import tempfile

from ..robot_card import CARD_SCHEMA

AREA_C_MAP = Path("data/maps/area_C/L2/map.png")                     # relative to the repository root
AREA_C_TOPOLOGY = Path("data/areas/area_C/L2/prior/topology.json")   # the parse itself


def area_c_map_dir(root: str | Path, prefix: str = "area_c_map_") -> Path:
    """A temporary folder (removed at exit) with the area C L2 map (``map.png``) and its parse wrapped as an hm3-map-1
    topology (``topology.json``, which the trips' loaders take as they take the method's own raw parse). The wrapper's
    ``source_hash`` and ``provenance``, which no reader uses, are left empty."""
    out = Path(tempfile.mkdtemp(prefix=prefix))
    atexit.register(shutil.rmtree, out, True)
    shutil.copyfile(Path(root) / AREA_C_MAP, out / "map.png")
    wrapped = {"schema_version": "hm3-map-1", "level": "L2",
               "topology": json.loads((Path(root) / AREA_C_TOPOLOGY).read_text()), "source_hash": None,
               "provenance": {}}
    (out / "topology.json").write_text(json.dumps(wrapped, indent=2))
    return out


def area_c_map(root: str | Path, folder: str | Path) -> Path:
    """``folder/map.png``: a copy of the area C L2 map, a map the method's parse cache holds (``map_parse``)."""
    out = Path(folder) / "map.png"
    shutil.copyfile(Path(root) / AREA_C_MAP, out)
    return out


# A small wheeled test robot (schema mapnav.robot_card/1): two body facts, one policy fact, three declared limits.
TEST_CARD = {
    "schema": CARD_SCHEMA, "id": "test_wheels", "name": "Test Wheels", "kind": "wheeled",
    "summary": "A small two-wheeled test robot.",
    "environments": {"value": ["simulation"], "source": "a test card"},
    "body": [{"text": "Two drive wheels 66 mm across and a ball caster.", "source": "maker's sheet p.1"},
             {"text": "About 1 cm of clearance under the base.", "source": "asset measurement"}],
    "policy": {"name": "differential drive controller",
               "facts": [{"text": "Wheel speeds are commanded directly; no terrain model.", "source": "asset config"}]},
    "limits": {"stairs": {"value": False, "source": "maker's sheet"},
               "max_step_up_m": {"value": 0.01, "source": "asset measurement"},
               "doors": {"value": "open_doorways_only", "source": "no arm"}},
}


def _node(nid, label, kind, fx, fy, desc=""):
    return {"id": nid, "label": label, "kind": kind, "fx": fx, "fy": fy, "names": [], "description": desc,
            "visible_landmarks": [], "floor": None}


def _edge(eid, u, v, kind="walkway"):
    return {"id": eid, "u": u, "v": v, "kind": kind, "length": {"value": 0.1, "unit": "relative", "source": "estimated"},
            "status": "supported", "description": ""}


# A raw parse (wg-topology-1) whose routes from the square to the library differ in what they need (the routes
# ablation, fw-22; from hm_rd's route tests): stairs (cheapest), a ramp, a lift, and a plain way round by the west gate.
#                g_lib (0.5, 0.1)
#   e (0.1,0.1)   /  |   \   c2 (0.7, 0.2) lift exit
#      |     ramp/   |stairs \
#   d (0.1,0.5)  b   a        c1 (0.7, 0.4) lift lobby
#        \       \   |       /
#         ------- s_start (0.5, 0.5)
ROUTES_TOPOLOGY = {
    "schema_version": "wg-topology-1",
    "map_notes": {"style": "test sketch", "scale_bar": {"present": False}, "north_arrow": {"present": False},
                  "legend_items": [], "frame_semantics": "", "floors": [], "distortion_warnings": []},
    "nodes": [
        _node("s_start", "Main square", "junction", 0.5, 0.5, "A paved square with a fountain."),
        _node("a_stair", "Foot of the stairs", "waypoint", 0.5, 0.3),
        _node("b_ramp", "Foot of the ramp", "waypoint", 0.3, 0.3),
        _node("c1", "Lift lobby", "vertical_connector", 0.7, 0.4, "Glass lift up to the terrace."),
        _node("c2", "Lift exit", "vertical_connector", 0.7, 0.2),
        _node("d_west", "West path", "junction", 0.1, 0.5),
        _node("e_west", "West gate", "junction", 0.1, 0.1),
        _node("g_lib", "Library", "place", 0.5, 0.1, "A library with wide doors."),
    ],
    "edges": [
        _edge("e1", "s_start", "a_stair"), _edge("e2", "a_stair", "g_lib", kind="stairs"),
        _edge("e3", "s_start", "b_ramp"), _edge("e4", "b_ramp", "g_lib", kind="ramp"),
        _edge("e5", "s_start", "c1"), _edge("e6", "c1", "c2", kind="unknown"), _edge("e7", "c2", "g_lib"),
        _edge("e8", "s_start", "d_west"), _edge("e9", "d_west", "e_west"), _edge("e10", "e_west", "g_lib"),
    ],
    "places": [{"name": "Library", "nodes": ["g_lib"]}, {"name": "Main square", "nodes": ["s_start"]}],
}
