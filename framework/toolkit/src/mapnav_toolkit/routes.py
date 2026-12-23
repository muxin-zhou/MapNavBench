"""Alternative routes on the method's own parse of the map, for the routes ablation cell (fw-22; moved from hm_rd's
``plan/alternatives.py``, whose idea it keeps: routes that differ in the kinds of way they need).

**Route features** come from the map's own words: the parse's edge kinds (stairs, ramp, lift, escalator, door,
crossing, open_area, unknown) and, for an ``unknown`` way between two vertical-connector nodes (the parse files a lift
or an escalator so), the connector nodes' words. Walkways and corridors need nothing.

**Candidates** are the loopless routes from a node to the first goal node they reach, in ``TopoTools``' cost order
(drawn length plus the uncertainty penalty, or hops; ties by hops), found with Yen's algorithm over the topology's own
adjacency. The first candidate is exactly ``TopoTools.route``.

**Offered routes.** A candidate is kept only when no cheaper kept route needs a subset of its features: every robot
able to use it could then use that cheaper route as well. At most ``MAX_ROUTES`` are offered: the cheapest route and
the one needing the fewest kinds of way always, then the others in cost order; they are keyed A, B, ... in cost order.

**Bans and starts on an edge.** ``cheapest_routes`` and ``alternatives`` take ``banned_edges`` (edges never walked) and
a start that is a node or a ``topo.EdgePoint`` (a point on an edge, left by either end at its part of the edge's cost,
the edge never walked whole), as ``TopoTools.route`` does; a route from an EdgePoint lists its nodes from the end it
leaves by, its cost includes the part of the start edge, and its hops, features and uncertain edges count whole edges
only (the agent is already on the start edge). Without either, every result is as it was.

Nothing here is a length the model reads: costs order the routes and stay in the records (``RouteAlternative.to_dict``);
the words (``routes_text``) give each route's node ids and the ways it needs.
"""
from __future__ import annotations

from dataclasses import dataclass
import heapq
from itertools import count
import re
from typing import Iterable, Sequence

from .topo import EdgePoint, TopoTools, cheapest_path

MAX_ROUTES = 3             # routes offered at most
YEN_CANDIDATES = 40        # loopless routes searched, cheapest first
FEATURE_KINDS = ("stairs", "ramp", "lift", "escalator", "door", "crossing", "open_area", "unknown")
PLAIN_KINDS = ("walkway", "corridor")
CONNECTOR_KIND = "vertical_connector"
# Words of a vertical connector's nodes that name what an ``unknown`` way between them is. The first match wins.
CONNECTOR_WORDS = (("escalator", re.compile(r"\bescalators?\b", re.IGNORECASE)),
                   ("lift", re.compile(r"\b(?:lifts?|elevators?)\b", re.IGNORECASE)),
                   ("stairs", re.compile(r"\b(?:stairs?|stairways?|staircases?|steps)\b", re.IGNORECASE)),
                   ("ramp", re.compile(r"\bramps?\b", re.IGNORECASE)))
FEATURE_WORDS = {"stairs": "stairs", "ramp": "a ramp", "lift": "a lift", "escalator": "an escalator",
                 "door": "a door", "crossing": "a road crossing",
                 "open_area": "open ground straight across an open space", "unknown": "a way the map does not name"}
KEYS = "ABCDEFGH"


@dataclass(frozen=True)
class RouteFeature:
    kind: str                        # one of FEATURE_KINDS
    edge_id: str
    between: tuple[str, str]         # node ids in walking order


@dataclass(frozen=True)
class RouteAlternative:
    key: str                         # "A", "B", ... in offered order (A = the cheapest)
    nodes: tuple[str, ...]
    edges: tuple[str, ...]
    cost: float                      # records only
    hops: int
    features: tuple[RouteFeature, ...]
    uncertain_edges: int

    @property
    def needs(self) -> frozenset[str]:
        return frozenset(f.kind for f in self.features)

    def to_dict(self) -> dict:
        return {"key": self.key, "nodes": list(self.nodes), "edges": list(self.edges), "cost": self.cost,
                "hops": self.hops, "needs": sorted(self.needs), "uncertain_edges": self.uncertain_edges,
                "features": [{"kind": f.kind, "edge_id": f.edge_id, "between": list(f.between)}
                             for f in self.features]}


def _node_words(topo: TopoTools, node_id: str) -> str:
    node = topo.topology.nodes[node_id]
    return " ".join([node.label, *node.names, node.description])


def edge_feature(topo: TopoTools, edge_id: str) -> str | None:
    """The feature an edge needs, or None for a walkway or corridor."""
    edge = topo.topology.edges[edge_id]
    if edge.kind in PLAIN_KINDS:
        return None
    if edge.kind == "unknown" and all(topo.kinds[n] == CONNECTOR_KIND for n in (edge.u, edge.v)):
        words = _node_words(topo, edge.u) + " " + _node_words(topo, edge.v)
        for kind, pattern in CONNECTOR_WORDS:
            if pattern.search(words):
                return kind
    return edge.kind if edge.kind in FEATURE_KINDS else "unknown"


def route_features(topo: TopoTools, nodes: Sequence[str], edges: Sequence[str]) -> tuple[RouteFeature, ...]:
    out = []
    for i, eid in enumerate(edges):
        kind = edge_feature(topo, eid)
        if kind is not None:
            out.append(RouteFeature(kind, eid, (nodes[i], nodes[i + 1])))
    return tuple(out)


# ----- Yen's loopless k cheapest routes ---------------------------------------------------------------------------

def cheapest_routes(topo: TopoTools, from_node: "str | EdgePoint", goal_nodes: Sequence[str],
                    limit: int = YEN_CANDIDATES, *, banned_edges: Iterable[str] = ()
                    ) -> list[tuple[float, int, tuple[str, ...], tuple[str, ...]]]:
    """Up to ``limit`` loopless routes (cost, hops, nodes, edges), cheapest first; each ends at the first goal node
    it reaches. Raises KeyError for an unknown node and ValueError when no goal is reachable, as TopoTools.route.
    ``banned_edges`` and an EdgePoint start: the module docstring (TopoTools' one search, ``topo.cheapest_path``,
    on ``TopoTools.search_graph``)."""
    for node in (from_node, *goal_nodes):
        if not isinstance(node, EdgePoint) and node not in topo.nodes:
            raise KeyError(f"unknown topology node {node!r}")
    goals = frozenset(goal_nodes)
    if not goals:
        raise ValueError("no goal nodes")
    graph = topo.search_graph(from_node, banned_edges)
    adjacency, cost, source, banned = graph.adjacency, graph.cost, graph.source, set(graph.banned_edges)

    def priced(nodes, edges):
        return (sum(cost[e] for e in edges), len(edges), tuple(nodes), tuple(edges))

    first = cheapest_path(adjacency, cost, source, goals, set(), banned)
    if first is None:
        where = from_node.edge if isinstance(from_node, EdgePoint) else from_node
        raise ValueError(f"no route from {where} to {', '.join(goal_nodes)}")
    found = [priced(*first)]
    pending: list = []
    seen = {found[0][3]}
    tie = count()
    while len(found) < limit:
        _, _, prev_nodes, prev_edges = found[-1]
        for i in range(len(prev_nodes) - 1):
            root_nodes, root_edges = prev_nodes[:i + 1], prev_edges[:i]
            spur_banned = {edges[i] for _, _, nodes, edges in found if nodes[:i + 1] == root_nodes and len(edges) > i}
            spur = cheapest_path(adjacency, cost, prev_nodes[i], goals, set(root_nodes[:-1]), spur_banned | banned)
            if spur is None:
                continue
            route = priced(root_nodes[:-1] + tuple(spur[0]), root_edges + tuple(spur[1]))
            if route[3] not in seen:
                seen.add(route[3])
                heapq.heappush(pending, (route[0], route[1], next(tie), route))
        if not pending:
            break
        found.append(heapq.heappop(pending)[3])
    if not isinstance(from_node, EdgePoint):
        return found
    out = []
    for c, _, nodes, edges in found:
        nodes, edges = graph.strip(nodes, edges)
        out.append((c, len(edges), nodes, edges))
    return out


def alternatives(topo: TopoTools, from_node: "str | EdgePoint", goal_nodes: Sequence[str], *,
                 max_routes: int = MAX_ROUTES, search: int = YEN_CANDIDATES,
                 banned_edges: Iterable[str] = ()) -> tuple[RouteAlternative, ...]:
    """The offered routes (module docstring). Undominated candidates are kept in cost order; past ``max_routes``, the
    cheapest route and the route that needs the fewest kinds of way (the cheapest such) are always kept, and the rest
    are filled in cost order. Keys follow cost order: A is the cheapest. ``banned_edges`` and an EdgePoint start: as
    ``cheapest_routes``."""
    kept: list[tuple] = []           # (cost, hops, nodes, edges, features, needs), cheapest first
    for cost, hops, nodes, edges in cheapest_routes(topo, from_node, goal_nodes, search, banned_edges=banned_edges):
        features = route_features(topo, nodes, edges)
        needs = frozenset(f.kind for f in features)
        if not any(k[5] <= needs for k in kept):
            kept.append((cost, hops, nodes, edges, features, needs))
    if len(kept) > max_routes:
        fewest = min(range(len(kept)), key=lambda i: (len(kept[i][5]), i))
        picked = {0} if max_routes == 1 else {0, fewest}
        for i in range(len(kept)):
            if len(picked) >= max_routes:
                break
            picked.add(i)
        kept = [kept[i] for i in sorted(picked)]
    return tuple(RouteAlternative(KEYS[i], nodes, edges, cost, hops, features,
                                  sum(1 for e in edges if not topo.topology.edges[e].supported))
                 for i, (cost, hops, nodes, edges, features, _) in enumerate(kept))


# ----- words ------------------------------------------------------------------------------------------------------

def feature_words(topo: TopoTools, feature: RouteFeature) -> str:
    a, b = feature.between
    return f'{FEATURE_WORDS[feature.kind]} (from "{topo.label(a)}" to "{topo.label(b)}")'


def routes_text(topo: TopoTools, offered: Sequence[RouteAlternative]) -> str:
    """The offered routes in words, in cost order: each route's node ids in walking order, and every way it uses
    that needs more than a walkway or a corridor. No lengths."""
    blocks = []
    for alt in offered:
        uses = "; ".join(feature_words(topo, f) for f in alt.features)
        lines = [f"Route {alt.key}: {' -> '.join(alt.nodes)}",
                 f"   uses: {uses}" if uses else "   uses: walkways and corridors only"]
        if alt.uncertain_edges:
            lines.append(f"   the map is unsure about {alt.uncertain_edges} of its connections")
        blocks.append("\n".join(lines))
    return "\n".join(blocks)


__all__ = ["FEATURE_KINDS", "MAX_ROUTES", "RouteAlternative", "RouteFeature", "alternatives", "cheapest_routes",
           "edge_feature", "feature_words", "route_features", "routes_text"]
