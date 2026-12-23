"""Hand-checkable readings for the working map's tests (``mapnav_toolkit.working_map``), and two cached readings
pinned by their topology's sha256.

PLAZA, on a 1600 x 800 picture: node fractions are sixteenths, so every pixel is exact (x = 100 k, y = 50 k).

    cafe (400,150)                                       island (1200,700) - shed (1100,700)   [a second component]
      | e2 25 m, uncertain
    gate (100,400) - e1 30 m - j1 (400,400) - e3 30 m stairs - stairs_top (700,400) - e4 20 m - terrace (900,400)
                                  | e5 25 m door
                                kiosk (400,650)

Places: a name given twice ("Toilets": cafe, then terrace), a name with a comma and a slash, non-ASCII names
(Café Müller; the kiosk's other name 売店)."""
import copy
import hashlib
from importlib.resources import files
from pathlib import Path

from mapnav_toolkit.records import canonical_json
from mapnav_toolkit.working_map import load_base, make_base

PICTURE = (1600, 800)


def node(nid, label, kind, sx, sy, names=(), description="", landmarks=()):
    return {"id": nid, "label": label, "kind": kind, "fx": sx / 16, "fy": sy / 16, "names": list(names),
            "description": description, "visible_landmarks": list(landmarks), "floor": None}


def edge(eid, u, v, metres, kind="walkway", status="supported", description="", sides=()):
    row = {"id": eid, "u": u, "v": v, "kind": kind, "length": {"value": metres, "unit": "m", "source": "scale_bar"},
           "status": status, "description": description}
    if sides:
        row["landmark_sides"] = [dict(s) for s in sides]
    return row


PLAZA = {
    "schema_version": "wg-topology-1",
    "map_notes": {"style": "A hand-drawn test plaza.", "scale_bar": {"present": True, "text": "10 m"},
                  "north_arrow": {"present": False}, "legend_items": ["red line = path", "steps = stairs"],
                  "frame_semantics": "Arrows at the frame lead out.", "floors": [],
                  "distortion_warnings": ["The stairs are drawn shorter than they are."],
                  "metric_annotations": ["30 m to the stairs"]},
    "nodes": [
        node("gate", "Main gate", "entrance", 1, 8, ["Main gate"], "The plaza's west gate.", ["iron arch"]),
        node("j1", "Crossroads", "junction", 4, 8),
        node("cafe", "Café Müller", "place", 4, 3, ["Café Müller"], "A small café.\nOpen in the morning."),
        node("stairs_top", "Top of the stairs", "junction", 7, 8),
        node("terrace", "Terrace, upper / east", "place", 9, 8),
        node("kiosk", "Kiosk", "place", 4, 13, ["Kiosk", "売店"], "", ["newspapers", "a red | sign"]),
        node("island", "Island", "place", 12, 14),
        node("shed", "Shed", "place", 11, 14),
    ],
    "edges": [
        edge("e1", "gate", "j1", 30, description="A paved path.", sides=[{"name": "fountain", "side": "left"}]),
        edge("e2", "j1", "cafe", 25, status="uncertain"),
        edge("e3", "j1", "stairs_top", 30, kind="stairs"),
        edge("e4", "stairs_top", "terrace", 20),
        edge("e5", "j1", "kiosk", 25, kind="door"),
        edge("e6", "island", "shed", 10),
    ],
    "places": [
        {"name": "Café Müller", "nodes": ["cafe"]},
        {"name": "Toilets", "nodes": ["cafe"], "description": "Behind the café."},
        {"name": "Terrace, upper / east", "nodes": ["terrace"]},
        {"name": "Toilets", "nodes": ["terrace"]},
        {"name": "Kiosk", "nodes": ["kiosk"]},
        {"name": "Island", "nodes": ["island", "shed"]},
    ],
}


def reading_bytes(data):
    """A fixture reading as the bytes of its topology.json (canonical JSON, so its sha256 is fixed)."""
    return canonical_json(data).encode("utf-8")


PLAZA_SHA256 = hashlib.sha256(reading_bytes(PLAZA)).hexdigest()      # pinned in test_working_map.py


def plaza(change=None, picture=PICTURE):
    """The PLAZA base (``change``: a function given a deep copy of the reading to alter first)."""
    data = copy.deepcopy(PLAZA)
    if change is not None:
        change(data)
    return make_base(reading_bytes(data), None, picture)


def star(leaves=12, metres=10.0):
    """A hub with ``leaves`` leaves at one distance (the candidates' bound): hub at the centre, leaves on a circle."""
    import math
    nodes = [node("hub", "Hub", "junction", 8, 8)]
    edges = []
    for k in range(leaves):
        a = 2 * math.pi * k / leaves
        nodes.append({**node(f"leaf{k:02d}", f"Leaf {k}", "place", 8, 8), "fx": 0.5 + 0.3 * math.sin(a),
                      "fy": 0.5 - 0.3 * math.cos(a)})
        edges.append(edge(f"s{k:02d}", "hub", f"leaf{k:02d}", metres))
    data = {**copy.deepcopy(PLAZA), "nodes": nodes, "edges": edges, "places": []}
    return make_base(reading_bytes(data), None, PICTURE)


MAP_PARSES = Path(str(files("mapnav_toolkit"))) / "map_parses"
# Two cached readings, pinned by their topology's sha256: one that repeats place names (7637ae96..., "Sculpture" and
# "Zebra crossing" four times each) and one whose lengths are relative (39b92b93..., no scale bar).
REPEATING = ("7637ae96520aced4746b29e510c298b44a9a88d314091406143c71bdc3fe774d",
             "dc0142dc2c57592b016b15a40c382de660daead6a41c708f98105ffe0cbe96e7")
RELATIVE = ("39b92b935319c19df776059f615a319f6aaabf3cb20a3210c409e65395bbad39",
            "83f47e711dfdee3dab79ec3ffe7ed7ed1a52fd002601fb7d973b11929769e461")
CACHED_PICTURE = (1568, 1102)


def cached(key, sha256=None, picture=CACHED_PICTURE):
    """The base of a cached reading, its file's sha256 checked when given."""
    path = MAP_PARSES / key / "topology.json"
    if sha256 is not None:
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sha256, "the cached reading is not the one pinned"
    return load_base(path, picture)


def every_cached_key():
    return sorted(p.name for p in MAP_PARSES.iterdir() if (p / "topology.json").is_file())
