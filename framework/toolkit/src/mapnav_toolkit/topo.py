"""Topology tools: routes, neighbours, cyclic order, places and the compact listing. mip_nav's routes ablation cell
(fw-22) reads the topology through them (``mapnav_toolkit.routes``: alternative routes over ``TopoTools``' costs).

The method's topology, its own parse of the map (``mapnav_toolkit.map_parse``), is loaded with the shared
``mapnav_toolkit.maps`` (``TopoTools.load``; ``load_topo`` for a harness that names its level). Node positions are
fractions (fx, fy) of the map image; the image size turns them into map pixels.

Route cost is the drawn length in map pixels: each edge is the straight segment between its
endpoint markers (the parser places ``waypoint`` nodes along curved ways, so the polyline follows
the drawing). Drawn length is monotone even on a distorted (L2+) map, which is all a shortest-route
search needs. Ties break on hop count. Without node positions (no map image) the cost falls back
to hops.

Usable edges: no edge is skipped; an edge whose status is not ``supported`` costs an extra ``uncertainty_penalty``
(in units of the median edge cost), and directed edges are walked u -> v only.

A place name the reading gives several places (a map with four "Sculpture" places, say) keeps every one:
``TopoTools.places`` maps each name to the nodes of all its entries, in the reading's order without a repeat (a route
to the name goes to any of them), and ``TopoTools.place_entries`` keeps each entry as the reading gives it. A harness
may pass its own mapping to ``resolve_place`` and ``listing_text``.

A search may ban edges (``banned_edges``: never walked) and may start on an edge (``EdgePoint``: an edge and a
fraction along it from ``u``): it then leaves by either end (a directed edge's ``v`` only), each at its part of the
edge's cost (the fraction of it toward that end), and never walks the edge it starts on whole. Without either, every search is as it was.
"""
from __future__ import annotations

from dataclasses import dataclass
import heapq
from itertools import count
import math
from pathlib import Path
import statistics
from typing import Any, Iterable, Mapping, Sequence

from PIL import Image

from .contracts import strict_json_loads
from .maps import MapTopology

# Pure shape points: a node of this kind with exactly this many neighbours is merged into its leg.
SHAPE_POINT_KIND = "waypoint"
SHAPE_POINT_DEGREE = 2
# Nodes with at least this many neighbours get a cyclic-order exit instruction in the route text.
BRANCHING_DEGREE = 3
# Angle convention of cyclic_order / drawn_angle: degrees clockwise from map-up, in [0, 360).
FULL_TURN_DEG = 360.0


@dataclass(frozen=True)
class EdgePoint:
    """A point on an edge: ``fraction`` of the way from the edge's ``u`` (0) to its ``v`` (1), strictly between."""
    edge: str
    fraction: float


# The start of a search from an EdgePoint: a node and two edges no reading can name (objects, not strings).
_START, _TO_U, _TO_V = object(), object(), object()


def cheapest_path(adjacency: Mapping[Any, Sequence[tuple[Any, Any]]], cost: Mapping[Any, float], source: Any,
                  goals: frozenset, banned_nodes: set, banned_edges: set):
    """(nodes, edges) of the cheapest route from source to the first goal it reaches, or None: Dijkstra on (cost,
    hops), ties by the order nodes were reached, never entering a banned node or walking a banned edge. The one
    search of ``TopoTools.route`` and of ``routes.cheapest_routes``' spurs."""
    tie = count()
    best = {source: (0.0, 0)}
    parent: dict[Any, tuple[Any, Any] | None] = {source: None}
    queue = [(0.0, 0, next(tie), source)]
    while queue:
        c, hops, _, node = heapq.heappop(queue)
        if (c, hops) != best[node]:
            continue
        if node in goals:
            nodes, edges = [node], []
            while parent[nodes[-1]] is not None:
                prev, eid = parent[nodes[-1]]
                nodes.append(prev)
                edges.append(eid)
            return nodes[::-1], edges[::-1]
        for other, eid in adjacency[node]:
            if other in banned_nodes or eid in banned_edges:
                continue
            candidate = (c + cost[eid], hops + 1)
            if other not in best or candidate < best[other]:
                best[other] = candidate
                parent[other] = (node, eid)
                heapq.heappush(queue, (*candidate, next(tie), other))
    return None


def shortest_tree(adjacency: Mapping[Any, Sequence[tuple[Any, Any]]], cost: Mapping[Any, float], source: Any,
                  banned_edges: set) -> tuple[dict[Any, float], dict[Any, tuple[Any, Any] | None]]:
    """The cheapest cost from source to every node it reaches, and each node's (previous node, edge) on its cheapest
    route: the same Dijkstra as ``cheapest_path`` (ties by hops, then by the order nodes were reached), run to the
    end. The working map's candidate positions read metres from it."""
    tie = count()
    best = {source: (0.0, 0)}
    parent: dict[Any, tuple[Any, Any] | None] = {source: None}
    queue = [(0.0, 0, next(tie), source)]
    done: dict[Any, float] = {}
    while queue:
        c, hops, _, node = heapq.heappop(queue)
        if (c, hops) != best[node] or node in done:
            continue
        done[node] = c
        for other, eid in adjacency[node]:
            if eid in banned_edges:
                continue
            candidate = (c + cost[eid], hops + 1)
            if other not in best or candidate < best[other]:
                best[other] = candidate
                parent[other] = (node, eid)
                heapq.heappush(queue, (*candidate, next(tie), other))
    return done, {node: parent[node] for node in done}


@dataclass(frozen=True)
class SearchGraph:
    """What a search walks (``TopoTools.search_graph``): the adjacency and costs, its source, and the edges it may
    never walk. From an ``EdgePoint`` the source is a start no reading can name, joined to the edge's ends by two
    part edges; ``strip`` takes them off a found route."""
    adjacency: Mapping[Any, Sequence[tuple[Any, Any]]]
    cost: Mapping[Any, float]
    source: Any
    banned_edges: frozenset
    start: "str | EdgePoint"

    def strip(self, nodes: Sequence, edges: Sequence) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """A found route's nodes and edges from its first node of the reading (the start's part edge taken off)."""
        if isinstance(self.start, EdgePoint):
            return tuple(nodes[1:]), tuple(edges[1:])
        return tuple(nodes), tuple(edges)


@dataclass(frozen=True)
class Leg:
    """One landmark leg of a route: from a decision point / landmark to the next one."""
    start: str
    end: str
    via: tuple[str, ...]          # merged shape points between start and end
    hops: int
    cost: float
    uncertain: bool               # the leg uses an edge whose status is not "supported"
    exit_text: str | None         # cyclic-order instruction at `start` (branching nodes only)

    def to_dict(self) -> dict:
        return {"from": self.start, "to": self.end, "via": list(self.via), "hops": self.hops,
                "cost": self.cost, "uncertain": self.uncertain, "exit": self.exit_text}


class TopoTools:
    """Harness-side queries over the prebuilt topology (the model never path-finds over text)."""

    def __init__(self, topology: MapTopology, image_size: tuple[int, int] | None,
                 *, uncertainty_penalty: float = 1.0):
        self.topology = topology
        self.image_size = image_size
        self.uncertainty_penalty = uncertainty_penalty
        self.nodes: set[str] = set(topology.nodes)
        self.kinds: dict[str, str] = {nid: node.kind for nid, node in topology.nodes.items()}
        self.place_entries = tuple(topology.places)
        merged: dict[str, dict[str, None]] = {}
        for place in topology.places:
            merged.setdefault(place.name, {}).update(dict.fromkeys(place.nodes))
        self.places: dict[str, tuple[str, ...]] = {name: tuple(nodes) for name, nodes in merged.items()}
        self._order = {nid: i for i, nid in enumerate(topology.nodes)}
        self._adjacency: dict[str, list[tuple[str, str]]] = {nid: [] for nid in topology.nodes}
        for edge in topology.edges.values():
            self._adjacency[edge.u].append((edge.v, edge.id))
            if not edge.directed:
                self._adjacency[edge.v].append((edge.u, edge.id))
        self.edge_cost, self.cost_basis = self._edge_costs()

    @classmethod
    def load(cls, topology_path: str | Path, map_path: str | Path | None, *, level: str | None = None,
             **kwargs) -> "TopoTools":
        """Load a wrapped (hm3-map-1) topology, which carries its own level, or a raw parse (the method's own,
        ``map_parse``), which carries none: ``level`` names it when given. ``map_path`` gives the image size (None ->
        hop costs)."""
        data = strict_json_loads(Path(topology_path).read_text(encoding="utf-8"))
        topology = MapTopology.from_dict(data, level=None if data.get("schema_version") == "hm3-map-1" else level)
        size = None
        if map_path is not None:
            with Image.open(map_path) as image:
                size = image.size
        return cls(topology, size, **kwargs)

    # ----- geometry -------------------------------------------------------------------------
    def pixel(self, node: str) -> tuple[float, float] | None:
        """Map-pixel position of a node (None without a map image)."""
        if self.image_size is None:
            return None
        n = self.topology.nodes[node]
        return n.fx * self.image_size[0], n.fy * self.image_size[1]

    def drawn_angle(self, a: str, b: str) -> float | None:
        """Drawn direction a -> b in degrees clockwise from map-up, [0, 360)."""
        pa, pb = self.pixel(a), self.pixel(b)
        if pa is None or pb is None:
            return None
        # Image y grows downward, so map-up is -y; atan2(dx, -dy) is clockwise from up.
        return math.degrees(math.atan2(pb[0] - pa[0], -(pb[1] - pa[1]))) % FULL_TURN_DEG

    def _edge_costs(self) -> tuple[dict[str, float], str]:
        edges = self.topology.edges
        if self.image_size is None:
            base = {eid: 1.0 for eid in edges}
            basis = "hops"
        else:
            base = {}
            for eid, edge in edges.items():
                (ux, uy), (vx, vy) = self.pixel(edge.u), self.pixel(edge.v)
                base[eid] = math.hypot(vx - ux, vy - uy)
            basis = "drawn_length_px"
        unit = statistics.median(base.values()) if base else 1.0
        penalty = self.uncertainty_penalty * unit
        return ({eid: c + (0.0 if edges[eid].supported else penalty) for eid, c in base.items()}, basis)

    # ----- graph queries --------------------------------------------------------------------
    def _check(self, node: str) -> None:
        if node not in self.nodes:
            raise KeyError(f"unknown topology node {node!r}")

    def neighbours(self, node: str) -> tuple[str, ...]:
        """Distinct nodes reachable over one edge (topology edge order)."""
        self._check(node)
        return tuple(dict.fromkeys(other for other, _ in self._adjacency[node]))

    def cyclic_order(self, node: str) -> tuple[str, ...]:
        """Neighbours sorted by drawn angle, clockwise from map-up (falls back to edge order)."""
        neighbours = self.neighbours(node)
        if self.image_size is None:
            return neighbours
        return tuple(sorted(neighbours, key=lambda other: self.drawn_angle(node, other)))

    def exit_index(self, node: str, arrived_from: str, leave_to: str) -> tuple[int, int]:
        """(k, n): leaving `node` toward `leave_to` is exit k of n counted from the left, for a
        walker arriving from `arrived_from`. Clockwise from the arrival direction is left-to-right."""
        order = list(self.cyclic_order(node))
        if arrived_from not in order or leave_to not in order:
            raise KeyError("arrival and exit must be neighbours of the node")
        i = order.index(arrived_from)
        exits = order[i + 1:] + order[:i]
        return exits.index(leave_to) + 1, len(exits)

    def hops(self, a: str, b: str) -> int | None:
        """Fewest edges from a to b (None when unreachable)."""
        self._check(a)
        self._check(b)
        seen, frontier, depth = {a}, [a], 0
        while frontier:
            if b in frontier:
                return depth
            nxt = []
            for node in frontier:
                for other, _ in self._adjacency[node]:
                    if other not in seen:
                        seen.add(other)
                        nxt.append(other)
            frontier, depth = nxt, depth + 1
        return None

    def search_graph(self, start: "str | EdgePoint", banned_edges: Iterable[str] = (), *,
                     cost: Mapping[str, float] | None = None) -> SearchGraph:
        """The graph a search from ``start`` walks with ``banned_edges`` never walked (module docstring), on
        ``cost`` (default: the route cost ``edge_cost``; the working map's candidates pass metres). KeyError for an
        unknown node or edge, ValueError for an EdgePoint whose fraction is not strictly between 0 and 1."""
        edge_cost = self.edge_cost if cost is None else cost
        banned = frozenset(banned_edges)
        for eid in sorted(banned):
            if eid not in self.topology.edges:
                raise KeyError(f"unknown topology edge {eid!r}")
        if not isinstance(start, EdgePoint):
            self._check(start)
            return SearchGraph(self._adjacency, edge_cost, start, banned, start)
        if start.edge not in self.topology.edges:
            raise KeyError(f"unknown topology edge {start.edge!r}")
        if not (isinstance(start.fraction, float) and 0.0 < start.fraction < 1.0):
            raise ValueError(f"a point on an edge lies strictly between its ends, not at fraction {start.fraction!r}")
        edge = self.topology.edges[start.edge]
        whole = edge_cost[start.edge]
        adjacency = dict(self._adjacency)
        adjacency[_START] = [(edge.v, _TO_V)] if edge.directed else [(edge.u, _TO_U), (edge.v, _TO_V)]
        parts = {**edge_cost, _TO_U: start.fraction * whole, _TO_V: (1.0 - start.fraction) * whole}
        return SearchGraph(adjacency, parts, _START, banned | {start.edge}, start)

    def route(self, from_node: "str | EdgePoint", goal_nodes: Sequence[str], *,
              banned_edges: Iterable[str] = ()) -> dict:
        """Cheapest route to any goal node: dict(nodes, edges, legs, cost, hops, cost_basis, goal).

        `legs` are Leg dicts between consecutive decision points / landmarks; shape points are
        merged into the leg they lie on. Raises KeyError for unknown nodes, ValueError when
        no goal is reachable. ``banned_edges`` are never walked; from an ``EdgePoint`` the route's nodes start at
        the end it leaves by, ``cost`` includes the part of the start edge and ``hops`` counts whole edges, and the
        dict adds ``start`` {edge, fraction}."""
        graph = self.search_graph(from_node, banned_edges)
        goals = tuple(dict.fromkeys(goal_nodes))
        if not goals:
            raise ValueError("no goal nodes")
        for goal in goals:
            self._check(goal)
        found = cheapest_path(graph.adjacency, graph.cost, graph.source, frozenset(goals), set(), set(graph.banned_edges))
        if found is None:
            where = from_node.edge if isinstance(from_node, EdgePoint) else from_node
            raise ValueError(f"no route from {where} to {', '.join(goals)}")
        cost = 0.0
        for eid in found[1]:
            cost += graph.cost[eid]
        nodes, edges = (list(part) for part in graph.strip(*found))
        out = {"nodes": nodes, "edges": edges, "legs": [leg.to_dict() for leg in self.legs(nodes, edges)],
               "cost": cost, "hops": len(edges), "cost_basis": self.cost_basis, "goal": nodes[-1]}
        if isinstance(from_node, EdgePoint):
            out["start"] = {"edge": from_node.edge, "fraction": from_node.fraction}
        return out

    def is_shape_point(self, node: str) -> bool:
        return self.kinds[node] == SHAPE_POINT_KIND and len(self.neighbours(node)) == SHAPE_POINT_DEGREE

    def legs(self, nodes: list[str], edges: list[str]) -> list[Leg]:
        """The landmark legs of a route given as its nodes and edges (shape points merged into their leg)."""
        legs, start, via, cost, uncertain = [], 0, [], 0.0, False
        for i, eid in enumerate(edges):
            cost += self.edge_cost[eid]
            uncertain |= not self.topology.edges[eid].supported
            node = nodes[i + 1]
            if i + 1 < len(nodes) - 1 and self.is_shape_point(node):
                via.append(node)
                continue
            legs.append(Leg(nodes[start], node, tuple(via), i + 1 - start, cost, uncertain,
                            self._exit_text(nodes, start)))
            start, via, cost, uncertain = i + 1, [], 0.0, False
        return legs

    def _exit_text(self, nodes: list[str], i: int) -> str | None:
        node = nodes[i]
        if i == 0 or len(self.neighbours(node)) < BRANCHING_DEGREE or self.image_size is None:
            return None
        k, n = self.exit_index(node, nodes[i - 1], nodes[i + 1])
        return f"exit {k} of {n} from the left"

    # ----- text -----------------------------------------------------------------------------
    def label(self, node: str) -> str:
        return self.topology.nodes[node].label

    def route_line(self, from_node: "str | EdgePoint", goal_nodes: Sequence[str], *,
                   banned_edges: Iterable[str] = (), show_cost: bool = True) -> str:
        """One compact line: full node path, then the landmark legs, hops and cost (``show_cost`` False: no cost, for
        a view that holds no drawn lengths). From an ``EdgePoint`` the line names the edge, the fraction and the edge's
        two ends, then the path from the end the route leaves by."""
        where = from_node.edge if isinstance(from_node, EdgePoint) else from_node
        try:
            r = self.route(from_node, goal_nodes, banned_edges=banned_edges)
        except (KeyError, ValueError) as exc:
            return f"from {where}: no route ({exc.args[0] if exc.args else exc})"
        legs = []
        for leg in r["legs"]:
            notes = [self.kinds[leg["to"]], f"{leg['hops']} hop" + ("s" if leg["hops"] != 1 else "")]
            if leg["exit"]:
                notes.insert(0, f"at {leg['from']} take {leg['exit']}")
            if leg["uncertain"]:
                notes.append("uncertain link")
            legs.append(f"{leg['to']} [{', '.join(notes)}]")
        cost = f", drawn {r['cost']:.0f} px" if r["cost_basis"] == "drawn_length_px" and show_cost else ""
        if isinstance(from_node, EdgePoint):
            edge = self.topology.edges[from_node.edge]
            return (f"from {from_node.edge} at {from_node.fraction:g} from {edge.u} to {edge.v}: "
                    f"{' -> '.join(r['nodes'])} (legs: {'; '.join(legs) or 'along the edge only'}; "
                    f"{r['hops']} hops{cost})")
        return (f"from {from_node} ({self.label(from_node)}): {' -> '.join(r['nodes'])} "
                f"(legs: {'; '.join(legs) or 'already at goal'}; {r['hops']} hops{cost})")

    def routes_text(self, from_nodes: Sequence[str], goal_nodes: Sequence[str]) -> str:
        """One route line per distinct from-node."""
        lines = [self.route_line(node, goal_nodes) for node in dict.fromkeys(from_nodes)]
        header = (f"Routes to {', '.join(goal_nodes)} (cost: drawn map length; exits counted "
                  "from the left on arrival, by drawn order):")
        return "\n".join([header, *lines]) if lines else header + "\n(no from-nodes given)"

    def listing_text(self, *, places: Mapping[str, Sequence[str]] | None = None, metre_lengths: bool = False) -> str:
        """Compact nodes, edges and places for the static prefix (``places``: default ``self.places``). With
        ``metre_lengths`` an edge whose parse gives its length in metres (read from a scale bar) shows it; relative
        length estimates are never shown."""
        lines = ["NODES (id | kind | label | names):"]
        for nid, node in self.topology.nodes.items():
            names = f" | {'; '.join(node.names)}" if node.names else ""
            lines.append(f"{nid} | {node.kind} | {node.label}{names}")
        lines.append("EDGES (id: u - v, kind[, status][, one-way u->v]"
                     + ("[, length from the map's scale bar]" if metre_lengths else "") + "):")
        for eid, edge in self.topology.edges.items():
            extra = ("" if edge.supported else f", {edge.status}") + (", one-way" if edge.directed else "")
            length = edge.length or {}
            if metre_lengths and length.get("unit") == "m" and isinstance(length.get("value"), (int, float)):
                extra += f", ~{length['value']:.0f} m"
            lines.append(f"{eid}: {edge.u} - {edge.v}, {edge.kind}{extra}")
        lines.append("PLACES (name: goal nodes):")
        lines += [f"{name}: {', '.join(nodes)}" for name, nodes in (self.places if places is None else places).items()]
        return "\n".join(lines)

    def resolve_place(self, place: str) -> tuple[str, ...]:
        """Goal nodes of a place name in ``self.places`` (``resolve_place``). KeyError if unknown."""
        return resolve_place(self.places, place)


def resolve_place(places: Mapping[str, Sequence[str]], place: str) -> tuple[str, ...]:
    """Goal nodes of a place name (exact, then case/space-insensitive). KeyError if unknown."""
    if place in places:
        return places[place]
    key = " ".join(place.split()).casefold()
    for name, nodes in places.items():
        if " ".join(name.split()).casefold() == key:
            return nodes
    raise KeyError(place)


def load_topo(topology_path: str | Path, map_path: str | Path, level: str) -> TopoTools:
    """``TopoTools.load`` for a harness that names its level (used for a raw parse; a wrapped topology carries its
    own)."""
    return TopoTools.load(topology_path, map_path, level=level)

