"""The topology tools on the real prebuilt C17 map (read-only): routes, legs, listing, places, loading."""
import math
from pathlib import Path

import pytest

from mapnav_toolkit.contracts import ContractError
from mapnav_toolkit.topo import TopoTools, load_topo, resolve_place

from toolkit_support import ROOT, C17_MAP, C17_MAP_DIR as MAP_DIR, C17_RAW_TOPOLOGY  # noqa: E402  (area C, this repository)


@pytest.fixture(scope="module")
def topo():
    return TopoTools.load(str(MAP_DIR / "topology.json"), str(MAP_DIR / "map.png"))


def drawn(topo, a, b):
    (ax, ay), (bx, by) = topo.pixel(a), topo.pixel(b)
    return math.hypot(bx - ax, by - ay)


def test_load(topo):
    assert len(topo.nodes) == 58 and topo.image_size == (2000, 1760)
    assert topo.places["Bus stop shelter"] == ("bus_stop",)
    assert topo.kinds["a_jog"] == "waypoint" and topo.kinds["carpark"] == "place"


def test_route_cost_is_drawn_length(topo):
    r = topo.route("carpark", ["bus_stop"])
    assert r["cost_basis"] == "drawn_length_px"
    assert r["nodes"][0] == "carpark" and r["nodes"][-1] == "bus_stop" and r["goal"] == "bus_stop"
    assert r["hops"] == len(r["nodes"]) - 1 == len(r["edges"])
    # An edge that is not supported (d0) costs an extra median edge length (topo.py: uncertainty_penalty).
    plain = sum(drawn(topo, a, b) for a, b in zip(r["nodes"], r["nodes"][1:]))
    uncertain = [e for e in r["edges"] if not topo.topology.edges[e].supported]
    assert r["cost"] > plain if uncertain else r["cost"] == pytest.approx(plain)
    assert topo.route("bus_stop", ["bus_stop"])["nodes"] == ["bus_stop"]
    with pytest.raises(KeyError):
        topo.route("nowhere", ["bus_stop"])


def test_route_without_map_image_uses_hops():
    hop_topo = TopoTools.load(str(MAP_DIR / "topology.json"), None)
    r = hop_topo.route("carpark", ["bus_stop"])
    assert r["cost_basis"] == "hops" and r["cost"] >= r["hops"] == hop_topo.hops("carpark", "bus_stop")


def test_legs_merge_waypoints(topo):
    r = topo.route("carpark", ["bus_stop"])
    first = r["legs"][0]
    assert (first["from"], first["to"], first["via"], first["hops"]) == ("carpark", "a_south_end",
                                                                         ["a_jog", "a_mid"], 3)
    assert [leg["from"] for leg in r["legs"][1:]] == [leg["to"] for leg in r["legs"][:-1]]
    assert r["legs"][-1]["to"] == "bus_stop"
    assert sum(leg["hops"] for leg in r["legs"]) == r["hops"]
    assert sum(leg["cost"] for leg in r["legs"]) == pytest.approx(r["cost"])
    ends = {leg["to"] for leg in r["legs"]}
    assert all(not topo.is_shape_point(n) for n in ends)
    assert all(topo.is_shape_point(n) for leg in r["legs"] for n in leg["via"])


def test_routes_text_format(topo):
    text = topo.routes_text(["d_start", "carpark", "d_start"], topo.places["Bus stop shelter"])
    lines = text.splitlines()
    assert len(lines) == 3 and lines[0].startswith("Routes to bus_stop")
    assert lines[1].startswith(f"from d_start ({topo.label('d_start')}): d_start -> bus_stop (legs: bus_stop [")
    assert lines[2].startswith("from carpark (Large car park): carpark -> a_jog -> a_mid -> a_south_end ->")
    assert "a_south_end [junction, 3 hops]" in lines[2] and "hops, drawn " in lines[2]
    assert "uncertain link" in lines[2]


def test_cyclic_order_clockwise_from_map_up(topo):
    order = topo.cyclic_order("rb_w_jn")
    angles = [topo.drawn_angle("rb_w_jn", n) for n in order]
    assert set(order) == set(topo.neighbours("rb_w_jn")) and len(order) == 3
    assert angles == sorted(angles) and all(0 <= a < 360 for a in angles)
    # Convention check on pixels: a neighbour drawn to the right (east) of a node is near 90 deg.
    east = max(topo.neighbours("rb_w_jn"), key=lambda n: topo.pixel(n)[0])
    dx, dy = (topo.pixel(east)[0] - topo.pixel("rb_w_jn")[0], topo.pixel(east)[1] - topo.pixel("rb_w_jn")[1])
    assert topo.drawn_angle("rb_w_jn", east) == pytest.approx(math.degrees(math.atan2(dx, -dy)) % 360)
    # Exits are counted from the left for a walker arriving over one neighbour.
    arrive = order[0]
    assert [topo.exit_index("rb_w_jn", arrive, n) for n in order[1:]] == [(1, 2), (2, 2)]


def test_hops_and_neighbours(topo):
    assert topo.hops("carpark", "carpark") == 0
    assert topo.hops("carpark", "a_jog") == 1
    assert topo.hops("carpark", "a_south_end") == 3
    assert topo.hops("carpark", "bus_stop") <= topo.route("carpark", ["bus_stop"])["hops"]
    assert set(topo.neighbours("a_jog")) == {"carpark", "a_mid"}


def test_listing_text(topo):
    text = topo.listing_text()
    assert "carpark | place | Large car park | Large car park" in text
    assert "a1: exit_n_carpark_walk - carpark, walkway" in text
    assert "Bus stop shelter: bus_stop" in text
    assert len(text.split()) < 1500  # a few thousand tokens for ~60 nodes
    assert "fx" not in text  # no page coordinates in the listing


def test_a_raw_parse_loads_with_its_level_as_the_wrapped_topology(topo):
    raw = load_topo(C17_RAW_TOPOLOGY, C17_MAP, "L2")
    assert raw.topology.level == "L2" and raw.image_size == topo.image_size
    assert raw.listing_text() == topo.listing_text() and raw.places == topo.places
    assert load_topo(MAP_DIR / "topology.json", C17_MAP, "L2").listing_text() == topo.listing_text()
    assert TopoTools.load(C17_RAW_TOPOLOGY, None, level="L2").topology.level == "L2"


def test_a_topology_with_a_repeated_key_is_refused(tmp_path):
    text = Path(C17_RAW_TOPOLOGY).read_text(encoding="utf-8")
    assert text.startswith("{")
    (tmp_path / "topology.json").write_text('{"map_notes": {}, ' + text[1:], encoding="utf-8")
    assert '"map_notes"' in text   # so the key is now given twice
    with pytest.raises(ContractError, match="duplicate JSON key: map_notes"):
        load_topo(tmp_path / "topology.json", C17_MAP, "L2")


def test_places_resolve_exactly_then_ignoring_case_and_spaces(topo):
    places = {"Bus stop shelter": ("a",), "Zebra crossing": ("b", "c")}
    assert resolve_place(places, "Zebra crossing") == ("b", "c")
    assert resolve_place(places, "  bus STOP   shelter ") == ("a",)
    with pytest.raises(KeyError):
        resolve_place(places, "Bus stop")
    assert topo.resolve_place("bus stop SHELTER") == ("bus_stop",)


def test_the_listing_takes_a_design_s_places_and_metre_lengths(topo):
    listing = topo.listing_text(places={"Merged place": ("a", "b")}, metre_lengths=True)
    assert listing.splitlines()[-1] == "Merged place: a, b" and "PLACES (name: goal nodes):" in listing
    assert "[, length from the map's scale bar]):" in listing
    assert "[, length from the map's scale bar]" not in topo.listing_text()
    l1 = load_topo(ROOT / "data/areas/area_C/L1/prior/topology.json", ROOT / "data/maps/area_C/L1/map.png", "L1")
    edges = l1.listing_text(metre_lengths=True).split("EDGES")[1].split("PLACES")[0].splitlines()[1:]
    assert len(edges) == 53 and all(line.endswith(" m") and ", ~" in line for line in edges)   # scale-bar metres
    assert " m" not in l1.listing_text().split("EDGES")[1].split("PLACES")[0]


# A cached reading (mapnav_toolkit/map_parses/, pinned by its topology's sha256) whose places repeat two names:
# "Sculpture" (four places, one node each) and "Zebra crossing" (four places, two nodes each).
REPEATING_KEY = "7637ae96520aced4746b29e510c298b44a9a88d314091406143c71bdc3fe774d"
REPEATING_SHA256 = "dc0142dc2c57592b016b15a40c382de660daead6a41c708f98105ffe0cbe96e7"


def cached_reading(key, sha256):
    import hashlib
    from importlib.resources import files
    path = Path(str(files("mapnav_toolkit"))) / "map_parses" / key / "topology.json"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == sha256, "the cached reading is not the one pinned"
    return TopoTools.load(path, None)


def test_a_repeated_place_name_keeps_every_entry_and_routes_to_any_of_them():
    topo = cached_reading(REPEATING_KEY, REPEATING_SHA256)
    # Control: a name given once is its one entry's nodes, as before.
    assert [p.nodes for p in topo.place_entries if p.name == "Bus shelter"] == [topo.places["Bus shelter"]]
    sculptures = [p for p in topo.place_entries if p.name == "Sculpture"]
    crossings = [p for p in topo.place_entries if p.name == "Zebra crossing"]
    assert len(sculptures) == 4 and len(crossings) == 4 and len(topo.place_entries) == len(topo.topology.places)
    assert topo.places["Sculpture"] == ("sculpt_c", "sculpt_ne", "sculpt_e", "sculpt_s")
    assert topo.places["Zebra crossing"] == ("nw_x_ne", "nw_x_sw", "ne_x_n", "ne_x_s", "sw_x_n", "sw_x_s",
                                             "tl_x_ne", "w_exit_b")
    assert topo.resolve_place("zebra CROSSING") == topo.places["Zebra crossing"]
    # A route to the name goes to the nearest of all its entries: from a node of the first entry, that entry, which
    # the old last-entry-only mapping never offered.
    assert topo.route("nw_x_ne", topo.places["Zebra crossing"])["goal"] == "nw_x_ne"
    assert "nw_x_ne" not in crossings[-1].nodes
    assert topo.listing_text().count("\nZebra crossing: ") == 1
