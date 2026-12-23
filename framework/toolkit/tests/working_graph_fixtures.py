"""A reading written for the owner's example (page P31 section 3), for the working graph's tests
(``mapnav_toolkit.working_graph``). On a 1600 x 800 picture; node fractions are sixteenths, so every pixel is exact
(x = 100 k, y = 50 k).

    gate (100,400) - w1 walkway 30 m - yard (500,400) - w2 stairs 20 m - hall (900,400)
                                          \\ w3 walkway 25 m             / w4 walkway 25 m
                                               store (700,650) --------

The stairs (w2, 400 px) are the short way from the yard to the hall; the walkway round by the store (w3 and w4,
about 320 px each) is the long one."""
from working_map_fixtures import edge, node, reading_bytes

from mapnav_toolkit.working_map import make_base

PICTURE = (1600, 800)

YARD = {
    "schema_version": "wg-topology-1",
    "map_notes": {"style": "A made-up yard for the owner's example.", "scale_bar": {"present": True, "text": "10 m"},
                  "north_arrow": {"present": False}, "legend_items": [], "frame_semantics": "", "floors": [],
                  "distortion_warnings": [], "metric_annotations": []},
    "nodes": [
        node("gate", "Gate", "entrance", 1, 8, ["Gate"]),
        node("yard", "Yard", "place", 5, 8, ["Yard"]),
        node("hall", "Hall", "place", 9, 8, ["Hall"]),
        node("store", "Store", "place", 7, 13, ["Store"]),
    ],
    "edges": [
        edge("w1", "gate", "yard", 30),
        edge("w2", "yard", "hall", 20, kind="stairs"),
        edge("w3", "yard", "store", 25),
        edge("w4", "store", "hall", 25),
    ],
    "places": [
        {"name": "Gate", "nodes": ["gate"]},
        {"name": "Yard", "nodes": ["yard"]},
        {"name": "Hall", "nodes": ["hall"]},
        {"name": "Store", "nodes": ["store"]},
    ],
}


def yard_base():
    return make_base(reading_bytes(YARD), None, PICTURE)
