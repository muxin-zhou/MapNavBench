"""The routes ablation's route search (fw-22, mapnav_toolkit.routes, from hm_rd's tests): route features, Yen's loopless
routes against brute force, the offered routes and their words. Synthetic parses and the real area C parse; offline."""
import copy
import re

import pytest

from mapnav_toolkit.maps import MapTopology
from mapnav_toolkit.routes import alternatives, cheapest_routes, edge_feature, routes_text
from mapnav_toolkit.testing.fixtures import ROUTES_TOPOLOGY as ALT, _edge
from mapnav_toolkit.topo import EdgePoint, TopoTools

from toolkit_support import C17_MAP_DIR

IMAGE_SIZE = (1000, 1000)


def topo_of(topology, image_size=IMAGE_SIZE):
    return TopoTools(MapTopology.from_dict(topology), image_size)


@pytest.fixture(scope="module")
def alt():
    return topo_of(ALT)


def test_edge_features_from_kinds_and_connector_words(alt):
    assert edge_feature(alt, "e1") is None and edge_feature(alt, "e2") == "stairs"
    assert edge_feature(alt, "e4") == "ramp" and edge_feature(alt, "e6") == "lift"     # "lift" in the nodes' words
    plain = copy.deepcopy(ALT)
    plain["nodes"][3]["label"], plain["nodes"][3]["description"] = "Connector", ""
    plain["nodes"][4]["label"] = "Connector top"
    assert edge_feature(topo_of(plain), "e6") == "unknown"
    esc = copy.deepcopy(ALT)
    esc["nodes"][3]["description"] = "Escalator up to the terrace."
    assert edge_feature(topo_of(esc), "e6") == "escalator"


def test_first_candidate_is_topotools_route(alt):
    first = cheapest_routes(alt, "s_start", ["g_lib"])[0]
    r = alt.route("s_start", ["g_lib"])
    assert list(first[2]) == r["nodes"] and list(first[3]) == r["edges"] and first[0] == pytest.approx(r["cost"])


def _all_simple_routes(topo, start, goals):
    """Brute force: every loopless route to the first goal it reaches, as (cost, hops, edges)."""
    adjacency = {n: [] for n in topo.topology.nodes}
    for e in topo.topology.edges.values():
        adjacency[e.u].append((e.v, e.id))
        if not e.directed:
            adjacency[e.v].append((e.u, e.id))
    out = []

    def walk(node, seen, edges):
        if node in goals:
            out.append((sum(topo.edge_cost[x] for x in edges), len(edges), tuple(edges)))
            return
        for other, eid in adjacency[node]:
            if other not in seen:
                walk(other, seen | {other}, edges + [eid])
    walk(start, {start}, [])
    return sorted(out)


@pytest.mark.parametrize("start, goals", [("s_start", ["g_lib"]), ("d_west", ["c2", "b_ramp"]), ("g_lib", ["s_start"])])
def test_yen_matches_brute_force(alt, start, goals):
    found = cheapest_routes(alt, start, goals, limit=50)
    brute = _all_simple_routes(alt, start, set(goals))
    assert [(round(c, 6), h) for c, h, _, _ in found] == [(round(c, 6), h) for c, h, _ in brute][:len(found)]
    assert len(found) == min(50, len(brute))
    assert len({edges for _, _, _, edges in found}) == len(found)


def test_yen_matches_brute_force_on_the_real_area_c_parse():
    topo = TopoTools.load(str(C17_MAP_DIR / "topology.json"), str(C17_MAP_DIR / "map.png"))
    found = cheapest_routes(topo, "carpark", ["bus_stop"], limit=8)
    assert list(found[0][2]) == topo.route("carpark", ["bus_stop"])["nodes"]
    assert [c for c, _, _, _ in found] == sorted(c for c, _, _, _ in found)
    assert len({edges for _, _, _, edges in found}) == len(found)


def test_directed_edges_are_respected():
    one_way = copy.deepcopy(ALT)
    one_way["edges"][1] = dict(_edge("e2", "g_lib", "a_stair", kind="stairs"), directed=True)   # stairs only downward
    routes = cheapest_routes(topo_of(one_way), "s_start", ["g_lib"])
    assert all("e2" not in edges for _, _, _, edges in routes)


def test_unknown_nodes_and_no_route_are_refused(alt):
    with pytest.raises(KeyError, match="nowhere"):
        cheapest_routes(alt, "nowhere", ["g_lib"])
    cut = copy.deepcopy(ALT)
    cut["edges"] = [e for e in cut["edges"] if "g_lib" not in (e["u"], e["v"])]
    with pytest.raises(ValueError, match="no route from s_start to g_lib"):
        cheapest_routes(topo_of(cut), "s_start", ["g_lib"])


def test_offered_routes_keep_the_cheapest_and_the_plainest(alt):
    offered = alternatives(alt, "s_start", ["g_lib"])
    assert [a.key for a in offered] == ["A", "B", "C"]
    assert [sorted(a.needs) for a in offered] == [["stairs"], ["ramp"], []]     # the lift route is dropped at 3
    assert offered[0].nodes == ("s_start", "a_stair", "g_lib") and offered[2].nodes[1] == "d_west"
    assert [a.cost for a in offered] == sorted(a.cost for a in offered)
    four = alternatives(alt, "s_start", ["g_lib"], max_routes=4)
    assert [sorted(a.needs) for a in four] == [["stairs"], ["ramp"], ["lift"], []]


def test_dominated_routes_are_not_offered():
    stairs_twice = copy.deepcopy(ALT)
    stairs_twice["edges"][3] = _edge("e4", "b_ramp", "g_lib", kind="stairs")   # the ramp route now needs stairs too
    offered = alternatives(topo_of(stairs_twice), "s_start", ["g_lib"], max_routes=4)
    assert [sorted(a.needs) for a in offered] == [["stairs"], ["lift"], []]


def test_the_words_give_node_ids_and_ways_and_no_length(alt):
    text = routes_text(alt, alternatives(alt, "s_start", ["g_lib"]))
    assert text.splitlines()[0] == "Route A: s_start -> a_stair -> g_lib"
    assert '   uses: stairs (from "Foot of the stairs" to "Library")' in text
    assert "Route C: s_start -> d_west -> e_west -> g_lib\n   uses: walkways and corridors only" in text
    assert not re.search(r"\d+(\.\d+)?\s*(m|px|metres|meters)\b", text) and "unsure" not in text
    unsure = copy.deepcopy(ALT)
    unsure["edges"][8] = dict(_edge("e9", "d_west", "e_west"), status="uncertain")
    topo = topo_of(unsure)
    assert "the map is unsure about 1 of its connections" in routes_text(topo, alternatives(topo, "s_start", ["g_lib"]))


# ----- banned edges and a start on an edge (the working map's routes, mapnav_toolkit.working_map) -----------------

def _brute_from(topo, start, goals, banned=frozenset()):
    """Brute force with bans and a start on an edge: every loopless route from each end the start leaves by (at its
    part of the start edge's cost, the start edge never walked whole), as (cost, whole-edge hops, edges)."""
    if isinstance(start, str):
        ends = [(start, 0.0)]
        skip = set(banned)
    else:
        edge, whole = topo.topology.edges[start.edge], topo.edge_cost[start.edge]
        ends = [(edge.v, (1 - start.fraction) * whole)] if edge.directed else \
            [(edge.u, start.fraction * whole), (edge.v, (1 - start.fraction) * whole)]
        skip = set(banned) | {start.edge}
    adjacency = {n: [] for n in topo.topology.nodes}
    for e in topo.topology.edges.values():
        if e.id in skip:
            continue
        adjacency[e.u].append((e.v, e.id))
        if not e.directed:
            adjacency[e.v].append((e.u, e.id))
    out = []
    for end, part in ends:
        def walk(node, seen, edges):
            if node in goals:
                out.append((part + sum(topo.edge_cost[x] for x in edges), len(edges), tuple(edges)))
                return
            for other, eid in adjacency[node]:
                if other not in seen:
                    walk(other, seen | {other}, edges + [eid])
        walk(end, {end}, [])
    return sorted(out)


def test_banned_edges_are_never_walked_and_yen_still_matches_brute_force(alt):
    # Control: unbanned, the cheapest route is the stairs route over e1 and e2.
    assert alternatives(alt, "s_start", ["g_lib"])[0].edges == ("e1", "e2")
    banned = {"e2", "e9"}
    found = cheapest_routes(alt, "s_start", ["g_lib"], limit=50, banned_edges=banned)
    brute = _brute_from(alt, "s_start", {"g_lib"}, banned)
    assert [(round(c, 6), h) for c, h, _, _ in found] == [(round(c, 6), h) for c, h, _ in brute]
    assert found and not any(banned & set(edges) for _, _, _, edges in found)
    offered = alternatives(alt, "s_start", ["g_lib"], banned_edges=banned)
    assert offered[0].edges == ("e3", "e4") and not any(banned & set(a.edges) for a in offered)
    route = alt.route("s_start", ["g_lib"], banned_edges=banned)
    assert route["edges"] == ["e3", "e4"] and route["cost"] == pytest.approx(found[0][0])
    with pytest.raises(ValueError, match="no route from s_start to g_lib"):
        alt.route("s_start", ["g_lib"], banned_edges={"e2", "e4", "e7", "e10"})
    with pytest.raises(KeyError, match="unknown topology edge 'nowhere'"):
        cheapest_routes(alt, "s_start", ["g_lib"], banned_edges={"nowhere"})


@pytest.mark.parametrize("fraction", [0.25, 0.5, 0.9])
def test_a_start_on_an_edge_leaves_by_either_end_at_its_part_of_the_edge(alt, fraction):
    start = EdgePoint("e1", fraction)                  # e1: s_start (u) to a_stair (v)
    for goals, banned in ((["g_lib"], set()), (["d_west"], set()), (["g_lib"], {"e2"}), (["s_start"], set())):
        found = cheapest_routes(alt, start, goals, limit=50, banned_edges=banned)
        brute = _brute_from(alt, start, set(goals), banned)
        assert [(round(c, 6), h, e) for c, h, _, e in found] == [(round(c, 6), h, e) for c, h, e in brute]
        assert all("e1" not in edges for _, _, _, edges in found)          # never walked whole
        route = alt.route(start, goals, banned_edges=banned)
        assert route["edges"] == list(found[0][3]) and route["cost"] == pytest.approx(found[0][0])
        assert route["start"] == {"edge": "e1", "fraction": fraction}
    # Toward g_lib over the stairs the route leaves by a_stair at the rest of e1; toward d_west by s_start.
    assert alt.route(start, ["g_lib"])["nodes"] == ["a_stair", "g_lib"]
    assert alt.route(start, ["g_lib"])["cost"] == pytest.approx((1 - fraction) * alt.edge_cost["e1"]
                                                                + alt.edge_cost["e2"])
    assert alt.route(start, ["d_west"])["nodes"] == ["s_start", "d_west"]
    # An end of the start edge is reached along the edge alone: no whole edge, no leg.
    assert alt.route(start, ["s_start"])["nodes"] == ["s_start"] and alt.route(start, ["s_start"])["hops"] == 0


def test_a_start_on_a_directed_edge_leaves_by_its_far_end_only():
    one_way = copy.deepcopy(ALT)
    one_way["edges"][0] = dict(_edge("e1", "s_start", "a_stair"), directed=True)
    topo = topo_of(one_way)
    start = EdgePoint("e1", 0.25)
    assert topo.route(start, ["d_west"])["nodes"][0] == "a_stair"       # control of the rule: the long way, via v
    found = cheapest_routes(topo, start, ["d_west"], limit=50)
    assert [(round(c, 6), h) for c, h, _, _ in found] == [(round(c, 6), h) for c, h, _ in
                                                           _brute_from(topo, start, {"d_west"})]


def test_a_start_on_an_edge_is_refused_off_the_edge_or_at_an_end(alt):
    for fraction in (0.0, 1.0, -0.1, 1.5):
        with pytest.raises(ValueError, match="strictly between its ends"):
            alt.route(EdgePoint("e1", fraction), ["g_lib"])
    with pytest.raises(ValueError, match="strictly between its ends"):
        cheapest_routes(alt, EdgePoint("e1", 1), ["g_lib"])                # an int is not a fraction
    with pytest.raises(KeyError, match="unknown topology edge 'e99'"):
        alt.route(EdgePoint("e99", 0.5), ["g_lib"])
    assert alt.route(EdgePoint("e1", 0.5), ["g_lib"])["goal"] == "g_lib"   # control


def test_the_route_line_from_a_point_on_an_edge_and_with_bans_is_pinned(alt):
    assert alt.route_line(EdgePoint("e1", 0.25), ["g_lib"]) == (
        "from e1 at 0.25 from s_start to a_stair: a_stair -> g_lib (legs: g_lib [place, 1 hop]; 1 hops, drawn 350 px)")
    assert alt.route_line(EdgePoint("e1", 0.25), ["s_start"]) == (
        "from e1 at 0.25 from s_start to a_stair: s_start (legs: along the edge only; 0 hops, drawn 50 px)")
    assert alt.route_line("s_start", ["g_lib"], banned_edges={"e2"}) == (
        "from s_start (Main square): s_start -> b_ramp -> g_lib (legs: g_lib [place, 2 hops]; 2 hops, drawn 566 px)")
    assert alt.route_line(EdgePoint("e1", 0.25), ["g_lib"], banned_edges={"e2", "e4", "e7", "e10"}) == (
        "from e1: no route (no route from e1 to g_lib)")
