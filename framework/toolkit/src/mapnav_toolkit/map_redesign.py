"""Goal/closure-agnostic Stage-2 map passes, redesign_a/1 and redesign_b/1.

Input is a *public drawn scene*, in picture pixels, never an engine PRIVATE graph:
{schema: "mapnav.drawn_scene/1", size: [W,H], vertices: [{id,xy,label?,label_xy?,
 entrance?,exit?,frame_exit?}], ways: [{id,u,v,points?,name?,door?,width_px?,open?}],
 m_per_px?: positive scale-bar reading, environment?: "outdoor" | "indoor"}.
Way polylines include their endpoint vertices; labels/widths are only those drawn;
``open`` marks a way the picture draws as a path across open floor (not a walkway).
Unknown fields are refused. No trips, starts, goals, closures or world inputs exist.
A redraws this scene; B can overlay an existing PNG, preserving every other pixel.
Legends and glyph semantics are approved (O108, MAINTAINING 9.3): LEGENDS at the sha256 the row names.
No legend reaches a prompt by this module; a run that shows one is its own change.
Thresholds are the 8 Dec 2026 Stage-2 master spec §5.4–5.5, not fitted on test areas; B's d_min
(``D_MIN_M``) and its walkway-graph contraction were calibrated on the development areas alone
(mlA, mlC, mlH2, mlN02; Stage 4A, 9 Dec 2026, DECISIONS O115).
"""
from __future__ import annotations

import base64
from dataclasses import dataclass
import heapq
import html
import io
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

SCHEMA = "mapnav.drawn_scene/1"
A_RULE, B_RULE = "redesign_a/1", "redesign_b/1"
LEGENDS = {
    A_RULE: "Dots mark junctions; pips count the ways out. A name at a junction is the first named place along that way. Short unnamed dead ends are not drawn.",
    B_RULE: "Eye: a long passage with another way round; look along it before you go in. Hatching: a door or narrow passage that may be shut.",
}


def _keys(obj, allowed, required):
    if not isinstance(obj, dict) or set(obj) - set(allowed) or set(required) - set(obj):
        raise ValueError(f"expected fields {required}; allowed fields {allowed}")


def _num(value, positive=False):
    try:
        finite = type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite or (positive and value <= 0):
        raise ValueError("expected a finite number" + (" > 0" if positive else ""))
    return float(value)


def _xy(value, size):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError("expected a pixel pair")
    point = tuple(_num(x) for x in value)
    if not all(0 <= v <= bound for v, bound in zip(point, size)):
        raise ValueError("point outside picture")
    return point


def _text(value):
    if not isinstance(value, str) or not value or any(ord(c) < 32 for c in value):
        raise ValueError("expected nonempty printable text")
    return value


@dataclass(frozen=True)
class Vertex:
    id: str
    xy: tuple
    label: str | None = None
    label_xy: tuple | None = None
    entrance: bool = False
    exit: bool = False
    frame_exit: bool = False

    @property
    def protected(self):
        return bool(self.label or self.entrance or self.exit or self.frame_exit)


@dataclass(frozen=True)
class Way:
    id: str
    u: str
    v: str
    points: tuple
    name: str | None = None
    door: bool = False
    width_px: float | None = None
    open: bool = False

    @property
    def length(self):
        return math.fsum(math.dist(a, b) for a, b in zip(self.points, self.points[1:]))

    def other(self, vertex):
        return self.v if vertex == self.u else self.u

    def oriented(self, vertex):
        return self.points if vertex == self.u else tuple(reversed(self.points))


@dataclass(frozen=True)
class Scene:
    size: tuple
    vertices: tuple[Vertex, ...]
    ways: tuple[Way, ...]
    m_per_px: float | None = None
    environment: str = "outdoor"

    @classmethod
    def from_dict(cls, value):
        _keys(value, ("schema", "size", "vertices", "ways", "m_per_px", "environment"), ("schema", "size", "vertices", "ways"))
        if value["schema"] != SCHEMA:
            raise ValueError(f"expected {SCHEMA}")
        size = value["size"]
        if not isinstance(size, list) or len(size) != 2 or any(type(v) is not int or v <= 0 for v in size):
            raise ValueError("size must hold two positive integers")
        if not isinstance(value["vertices"], list) or not isinstance(value["ways"], list):
            raise ValueError("vertices and ways must be arrays")
        nodes = {}
        for row in value["vertices"]:
            _keys(row, ("id", "xy", "label", "label_xy", "entrance", "exit", "frame_exit"), ("id", "xy"))
            name = _text(row["id"])
            if name in nodes:
                raise ValueError("duplicate vertex")
            flags = {key: row.get(key, False) for key in ("entrance", "exit", "frame_exit")}
            if any(type(v) is not bool for v in flags.values()):
                raise ValueError("vertex flags must be booleans")
            label = _text(row["label"]) if "label" in row else None
            if "label_xy" in row and label is None:
                raise ValueError("label_xy needs a label")
            nodes[name] = Vertex(name, _xy(row["xy"], size), label,
                                 _xy(row["label_xy"], size) if "label_xy" in row else None, **flags)
        edges = {}
        for row in value["ways"]:
            _keys(row, ("id", "u", "v", "points", "name", "door", "width_px", "open"), ("id", "u", "v"))
            name, u, v = _text(row["id"]), _text(row["u"]), _text(row["v"])
            if name in edges or u not in nodes or v not in nodes or u == v:
                raise ValueError("duplicate way or invalid endpoints")
            points = row.get("points", [nodes[u].xy, nodes[v].xy])
            if not isinstance(points, (list, tuple)) or len(points) < 2:
                raise ValueError("way needs a polyline")
            points = tuple(_xy(p, size) for p in points)
            if points[0] != nodes[u].xy or points[-1] != nodes[v].xy:
                raise ValueError("polyline endpoints must equal its vertices")
            if any(a == b for a, b in zip(points, points[1:])):
                raise ValueError("way has a zero-length segment")
            if type(row.get("door", False)) is not bool or type(row.get("open", False)) is not bool:
                raise ValueError("door and open must be boolean")
            edges[name] = Way(name, u, v, points, _text(row["name"]) if "name" in row else None,
                              row.get("door", False), _num(row["width_px"], True) if "width_px" in row else None,
                              row.get("open", False))
        environment = value.get("environment", "outdoor")
        if environment not in ("outdoor", "indoor"):
            raise ValueError("environment must be outdoor or indoor")
        return cls(tuple(size), tuple(nodes[k] for k in sorted(nodes)), tuple(edges[k] for k in sorted(edges)),
                   _num(value["m_per_px"], True) if "m_per_px" in value else None, environment)

    def to_dict(self):
        return {"schema": SCHEMA, "size": list(self.size), "environment": self.environment,
                **({"m_per_px": self.m_per_px} if self.m_per_px is not None else {}),
                "vertices": [{"id": n.id, "xy": list(n.xy),
                              **({"label": n.label} if n.label else {}),
                              **({"label_xy": list(n.label_xy)} if n.label_xy else {}),
                              **{k: True for k in ("entrance", "exit", "frame_exit") if getattr(n, k)}} for n in self.vertices],
                "ways": [{"id": w.id, "u": w.u, "v": w.v, "points": [list(p) for p in w.points],
                          **({"name": w.name} if w.name else {}), **({"door": True} if w.door else {}),
                          **({"open": True} if w.open else {}),
                          **({"width_px": w.width_px} if w.width_px is not None else {})} for w in self.ways]}


def _graph(scene, removed=frozenset()):
    graph = {n.id: [] for n in scene.vertices}
    for way in scene.ways:
        if way.id not in removed:
            graph[way.u].append(way)
            graph[way.v].append(way)
    return graph


def _distances(graph, start, *, forbidden=frozenset()):
    distance, queue = {start: 0.0}, [(0.0, start)]
    while queue:
        d, node = heapq.heappop(queue)
        if d != distance[node]:
            continue
        for edge in graph[node]:
            other = edge.other(node)
            if other in forbidden:
                continue
            new = d + edge.length
            if new < distance.get(other, math.inf):
                distance[other] = new
                heapq.heappush(queue, (new, other))
    return distance


def protected_distances(scene):
    """T2's distances, including disconnected pairs (infinity)."""
    protected = sorted(n.id for n in scene.vertices if n.protected)
    graph = _graph(scene)
    result = {}
    for i, start in enumerate(protected):
        distances = _distances(graph, start)
        for end in protected[i + 1:]:
            result[(start, end)] = distances.get(end, math.inf)
    return result


def junction_bits(scene):
    return math.fsum(math.log2(len(edges) - 1) for edges in _graph(scene).values() if len(edges) >= 3)


def _chain(graph, start, edge, protected=frozenset()):
    nodes, edges = [start], []
    while edge.id not in {w.id for w in edges}:
        edges.append(edge)
        node = edge.other(nodes[-1])
        nodes.append(node)
        if node == start or node in protected or len(graph[node]) != 2:
            break
        edge = next(w for w in graph[node] if w.id != edge.id)
    return nodes, edges


def _segment_distance(p, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    t = max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy)))
    return math.dist(p, (a[0] + t * dx, a[1] + t * dy))


def _along(points, distance):
    for a, b in zip(points, points[1:]):
        length = math.dist(a, b)
        if distance <= length:
            return (a[0] + (b[0] - a[0]) * distance / length, a[1] + (b[1] - a[1]) * distance / length)
        distance -= length
    return points[-1]


def _numbered_junctions(scene, graph):
    """Number each named way component from its lexicographically first endpoint.

    A branching named way is ordered by drawn distance, then vertex id; a cycle
    starts at its least id. Disconnected parts are numbered independently.
    """
    numbers = []
    for name in sorted({w.name for w in scene.ways if w.name}):
        subset = Scene(scene.size, scene.vertices, tuple(w for w in scene.ways if w.name == name))
        named = _graph(subset)
        todo = {n for n in named if named[n]}
        while todo:
            component = set(_distances(named, min(todo)))
            todo -= component
            ends = [n for n in component if len(named[n]) == 1]
            origin = min(ends or component)
            distance = _distances(named, origin)
            junctions = sorted((n for n in component if len(graph[n]) >= 3), key=lambda n: (distance[n], n))
            numbers.extend({"way": name, "vertex": n, "number": i + 1} for i, n in enumerate(junctions))
    return numbers


@dataclass(frozen=True)
class Redesign:
    rule: str
    scene: Scene
    glyphs: tuple
    metrics: dict


def redesign_a(scene: Scene) -> Redesign:
    diag = math.hypot(*scene.size)
    protected = {n.id for n in scene.vertices if n.protected}
    anchors = [n.label_xy or n.xy for n in scene.vertices if n.label]
    anchors += [_along(w.points, w.length / 2) for w in scene.ways if w.name]
    before = protected_distances(scene)
    current, removed, pruned = scene, [], 0
    while True:
        graph = _graph(current)
        changed = False
        for leaf in sorted(graph):
            if leaf in protected or len(graph[leaf]) != 1:
                continue
            nodes, edges = _chain(graph, leaf, graph[leaf][0], protected)
            if nodes[-1] not in protected and len(graph[nodes[-1]]) < 3:
                continue
            if math.fsum(w.length for w in edges) >= 0.05 * diag:
                continue
            if any(_segment_distance(p, a, b) <= 0.02 * diag
                   for p in anchors for w in edges for a, b in zip(w.points, w.points[1:])):
                continue
            edge_ids, node_ids = {w.id for w in edges}, set(nodes[:-1])
            candidate = Scene(scene.size, tuple(n for n in current.vertices if n.id not in node_ids),
                              tuple(w for w in current.ways if w.id not in edge_ids), scene.m_per_px, scene.environment)
            after = protected_distances(candidate)
            if any(after[pair] != d and abs(after[pair] - d) > 1e-9 for pair, d in before.items()):
                continue  # T2: undo any deletion that changes a protected shortest path.
            current = candidate
            removed.extend(sorted(edge_ids))
            pruned += 1
            changed = True
            break
        if not changed:
            break
    graph, vertices = _graph(current), {n.id: n for n in current.vertices}
    glyphs, callouts = [], 0
    for node in sorted(graph):
        if len(graph[node]) < 3:
            continue
        glyphs.append({"kind": "junction", "vertex": node, "xy": vertices[node].xy, "branches": len(graph[node])})
        for edge in sorted(graph[node], key=lambda w: w.id):
            other = edge.other(node)
            distance = _distances(graph, other, forbidden={node})
            labels = [(d + edge.length, n) for n, d in distance.items()
                      if vertices[n].label and d + edge.length <= 0.25 * diag]
            if not labels:
                continue
            _, target = min(labels)
            glyphs.append({"kind": "callout", "vertex": node, "way": edge.id, "target": target,
                           "xy": _along(edge.oriented(node), min(16.0, edge.length * 0.4)), "text": vertices[target].label[:12]})
            callouts += 1
    for number in _numbered_junctions(current, graph):
        glyphs.append({"kind": "number", **number, "xy": vertices[number["vertex"]].xy})
    return Redesign(A_RULE, current, tuple(glyphs),
                    {"stubs_pruned": pruned, "ways_pruned": sorted(removed), "junction_bits_before": junction_bits(scene),
                     "junction_bits_after": junction_bits(current), "callouts_added": callouts,
                     "protected_paths_unchanged": protected_distances(current) == before,
                     "protected_vertices": sorted(protected)})


# B's chain length threshold d_min, by environment: the smallest value on a 0.5 m grid at which every development
# area of that environment has at most 0.5 eye marks per junction of its contracted graph (Stage 4A calibration, O115:
# outdoors mlC sets it, 8 marks on 14 junctions below 3.5 m, 4 from 4 m; mlA's 2 marks on 5 junctions meet it at any
# value below 34 m; indoors mlN02 sets it, 36 marks on 25 junctions at 0.5 m, 8 at 1 m; mlH2 has no avoidable
# chain). The spec's estimates (10 m outdoors, 5 m indoors) were for the uncontracted graph.
D_MIN_M = {"outdoor": 3.5, "indoor": 1.0}
DETOUR_MAX = 3.0                    # (iii): the way round is at most this many times the chain's length


def contraction(scene, graph=None):
    """The open-area meshes, each one node: every way the picture draws as a path across open floor (``open``) whose
    two ends both have degree >= 3 is contracted (its ends merged), so a room's mesh of paths becomes one node while
    a walkway, a junction of walkways and any vertex of degree <= 2 stays. Returns vertex -> its node's id (the least
    vertex id in it); a scene with no open way maps every vertex to itself."""
    graph = _graph(scene) if graph is None else graph
    parent = {n.id: n.id for n in scene.vertices}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for way in scene.ways:
        if way.open and len(graph[way.u]) >= 3 and len(graph[way.v]) >= 3:
            a, b = find(way.u), find(way.v)
            if a != b:
                parent[max(a, b)] = min(a, b)
    return {n.id: find(n.id) for n in scene.vertices}


def _inside(ways, start, end):
    """The shortest drawn path from ``start`` to ``end`` over ``ways`` (one node's own ways): (length, way ids)."""
    if start == end:
        return 0.0, []
    adjacency = {}
    for way in ways:
        adjacency.setdefault(way.u, []).append(way)
        adjacency.setdefault(way.v, []).append(way)
    distance, path, queue = {start: 0.0}, {start: []}, [(0.0, start)]
    while queue:
        d, node = heapq.heappop(queue)
        if d != distance[node]:
            continue
        for way in sorted(adjacency.get(node, []), key=lambda w: w.id):
            other, new = way.other(node), d + way.length
            if new < distance.get(other, math.inf):
                distance[other], path[other] = new, path[node] + [way.id]
                heapq.heappush(queue, (new, other))
    return distance.get(end, math.inf), path.get(end, [])


def redesign_b(scene: Scene) -> Redesign:
    """B1 over the contracted walkway graph (``contraction``): for each junction J (a node with >= 3 ways out) and each
    way b out of it, chain(J, b) runs along b through nodes with two ways out (its length counts their own shortest
    drawn crossing) to the next junction or an end; both of b's entries get an eye when (i) the chain is at least
    ``D_MIN_M`` long, (ii) it is not a bridge, (iii) the drawn way round (the picture's graph without the chain's
    ways, between the vertices where it leaves J and meets its other end) is at most ``DETOUR_MAX`` times as long,
    and (iv) it holds a way the picture draws as a walkway (a chain of paths across open floor is no passage).
    B2 hatches every drawn door and passage narrower than 1.2 m. The scene is returned unchanged."""
    if scene.m_per_px is None:
        raise ValueError("redesign_b/1 needs the drawn scale bar's m_per_px")
    graph = _graph(scene)
    node_of = contraction(scene, graph)
    d_min = D_MIN_M[scene.environment]
    outer = [w for w in scene.ways if node_of[w.u] != node_of[w.v]]
    inner = {}
    for way in scene.ways:
        if node_of[way.u] == node_of[way.v]:
            inner.setdefault(node_of[way.u], []).append(way)
    ways_out = {}
    for way in outer:
        ways_out.setdefault(node_of[way.u], []).append(way)
        ways_out.setdefault(node_of[way.v], []).append(way)

    def far(way, node):                   # the way's other node, and the vertex where it meets each
        return node_of[way.v] if node_of[way.u] == node else node_of[way.u]

    def at(way, node):
        return way.u if node_of[way.u] == node else way.v
    visited, glyphs, chains = set(), [], []
    junctions = sorted(n for n in ways_out if len(ways_out[n]) >= 3)
    for start in junctions:
        for edge in sorted(ways_out[start], key=lambda w: w.id):
            nodes, edges, crossing, length = [start], [], [], 0.0
            node, way = start, edge
            while way.id not in {w.id for w in edges}:
                edges.append(way)
                length += way.length
                nxt = far(way, node)
                nodes.append(nxt)
                if nxt == start or len(ways_out[nxt]) != 2:
                    break
                after = next(w for w in ways_out[nxt] if w.id != way.id)
                d, path = _inside(inner.get(nxt, []), at(way, nxt), at(after, nxt))
                length, crossing = length + d, crossing + path
                node, way = nxt, after
            ids = tuple(sorted(w.id for w in edges))
            if ids in visited:
                continue
            visited.add(ids)
            if nodes[-1] == start or length * scene.m_per_px < d_min or all(w.open for w in edges):
                continue
            first, last = at(edges[0], start), at(edges[-1], nodes[-1])
            alternate = _distances(_graph(scene, set(ids)), first).get(last, math.inf)
            if not math.isfinite(alternate) or alternate > DETOUR_MAX * length:
                continue
            chains.append({"ways": list(ids), "crossing": sorted(crossing), "length_m": length * scene.m_per_px,
                           "detour_m": alternate * scene.m_per_px})
            for vertex, w in ((first, edges[0]), (last, edges[-1])):
                glyphs.append({"kind": "eye", "vertex": vertex, "way": w.id,
                               "xy": _along(w.oriented(vertex), min(10.0, w.length * 0.25))})
    hatched = []
    for way in scene.ways:
        if way.door or (way.width_px is not None and way.width_px * scene.m_per_px < 1.2):
            glyphs.append({"kind": "hatch", "way": way.id, "xy": _along(way.points, way.length / 2)})
            hatched.append(way.id)
    marks = sum(g["kind"] == "eye" for g in glyphs)
    return Redesign(B_RULE, scene, tuple(glyphs),
                    {"eye_marks": marks, "junctions": len(junctions), "mark_density_per_junction": marks / len(junctions) if junctions else 0.0,
                     "hatched_passage_count": len(hatched), "hatched_ways": hatched, "marked_chains": chains,
                     "d_min_m": d_min, "density_dev_target_met": marks <= 0.5 * len(junctions),
                     "contracted_vertices": sum(1 for v, n in node_of.items() if v != n),
                     "vertex_junctions": sum(1 for edges in graph.values() if len(edges) >= 3)})


# Both renderers use the same primitive list, so SVG and PNG have identical geometry.
# Pillow's bundled font is deterministic on the repository's pinned Pillow release.
def _primitives(scene, glyphs=None):
    if glyphs is None:
        for way in scene.ways:
            yield ("line", way.points, "#666666", 2)
            if way.name:
                yield ("text", _along(way.points, way.length / 2), way.name, "#444444")
        for node in scene.vertices:
            if node.label:
                yield ("text", node.label_xy or node.xy, node.label, "#111111")
            if node.entrance or node.exit or node.frame_exit:
                x, y = node.xy
                yield ("rect", (x - 3, y - 3, x + 3, y + 3), "#111111", None)
        return
    font = ImageFont.load_default(size=10)
    occupied = []
    for kind, coords, text, _ in _primitives(scene):
        if kind == "text":
            left, top, right, bottom = font.getbbox(text)
            occupied.append((coords[0] + left, coords[1] + top, coords[0] + right, coords[1] + bottom))
    for glyph in glyphs:
        x, y = glyph["xy"]
        if glyph["kind"] == "junction":
            yield ("ellipse", (x - 2, y - 2, x + 2, y + 2), "#164b66", None)
            for i in range(glyph["branches"]):
                angle = i * 2 * math.pi / glyph["branches"]
                px, py = x + 7 * math.cos(angle), y + 7 * math.sin(angle)
                yield ("ellipse", (px - 1, py - 1, px + 1, py + 1), "#164b66", None)
        elif glyph["kind"] in ("callout", "number"):
            text = glyph["text"] if glyph["kind"] == "callout" else str(glyph["number"])
            left, top, right, bottom = font.getbbox(text)
            width = right - left
            candidates = [(x + 3, y - 14), (x + 3, y + 4), (x - width - 3, y - 14),
                          (x - width - 3, y + 4), (x + 3, y - 28), (x + 3, y + 18)]
            # Keep captions on the picture and away from original names and earlier captions.
            boxes = [(max(0, min(tx, scene.size[0] - right)), max(0, min(ty, scene.size[1] - bottom)))
                     for tx, ty in candidates]
            def overlap(point):
                tx, ty = point
                box = (tx + left, ty + top, tx + right, ty + bottom)
                return sum(max(0, min(box[2] + 2, b[2]) - max(box[0] - 2, b[0])) *
                           max(0, min(box[3] + 2, b[3]) - max(box[1] - 2, b[1])) for b in occupied)
            tx, ty = min(boxes, key=overlap)
            occupied.append((tx + left, ty + top, tx + right, ty + bottom))
            yield ("text", (tx, ty), text, "#164b66")
        elif glyph["kind"] == "eye":
            yield ("ellipse", (x - 6, y - 3, x + 6, y + 3), None, "#76511b")
            yield ("ellipse", (x - 1.5, y - 1.5, x + 1.5, y + 1.5), "#76511b", None)
        elif glyph["kind"] == "hatch":
            for offset in (-6, -3, 0, 3, 6):
                yield ("line", ((x + offset - 2, y + 4), (x + offset + 2, y - 4)), "#76511b", 1)


def _draw(image, primitives, *, mask=False):
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=10)
    for kind, coords, a, b in primitives:
        if kind == "line":
            draw.line(coords, fill=255 if mask else a, width=b)
        elif kind == "text":
            draw.text(coords, a, fill=255 if mask else b, font=font)
        else:
            getattr(draw, "rectangle" if kind == "rect" else kind)(coords, fill=(255 if mask else a) if a is not None else None,
                                outline=(255 if mask else b) if b is not None else None)


def _png_bytes(image):
    out = io.BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()


def _svg(primitives):
    elements = []
    for kind, coords, a, b in primitives:
        if kind == "line":
            points = " ".join(f"{x:.6f},{y:.6f}" for x, y in coords)
            elements.append(f'<polyline points="{points}" fill="none" stroke="{a}" stroke-width="{b}"/>')
        elif kind == "text":
            x, y = coords
            elements.append(f'<text x="{x:.6f}" y="{y + 10:.6f}" font-family="sans-serif" font-size="10" fill="{b}">{html.escape(a)}</text>')
        else:
            x0, y0, x1, y1 = coords
            attrs = (f'cx="{(x0+x1)/2:.6f}" cy="{(y0+y1)/2:.6f}" rx="{(x1-x0)/2:.6f}" ry="{(y1-y0)/2:.6f}"' if kind == "ellipse"
                     else f'x="{x0:.6f}" y="{y0:.6f}" width="{x1-x0:.6f}" height="{y1-y0:.6f}"')
            elements.append(f'<{kind} {attrs} fill="{a or "none"}" stroke="{b or "none"}"/>')
    return "\n".join(elements)


def render(redesign: Redesign, *, base_image: Image.Image | None = None):
    """Return PNG, SVG, glyph-mask PNG and metrics. B's pixel diff stays inside the mask.

    A is a vector redraw: an existing flattened bitmap cannot erase a fork safely.
    B accepts an original map bitmap of exactly the scene's size; its SVG embeds it.
    Legends remain draft metadata, not extra map facts or automatic prompt changes.
    """
    scene = redesign.scene
    if base_image is not None and redesign.rule != B_RULE:
        raise ValueError("only redesign_b/1 can overlay a flattened base image")
    if base_image is not None and base_image.size != scene.size:
        raise ValueError("base image size differs from drawn scene")
    if base_image is not None and base_image.mode not in ("RGB", "RGBA"):
        raise ValueError("base image must be RGB or RGBA for pixel-preserving overlay")
    image = base_image.copy() if base_image is not None else Image.new("RGB", scene.size, "white")
    base_primitives = list(_primitives(scene)) if base_image is None else []
    _draw(image, base_primitives)
    background = _png_bytes(image)
    primitives = list(_primitives(scene, redesign.glyphs))
    _draw(image, primitives)
    mask = Image.new("L", scene.size, 0)
    _draw(mask, primitives, mask=True)
    w, h = scene.size
    svg_base = (f'<image width="{w}" height="{h}" href="data:image/png;base64,{base64.b64encode(background).decode()}"/>'
                if base_image is not None else f'<rect width="{w}" height="{h}" fill="white"/>\n' + _svg(base_primitives))
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">\n{svg_base}\n{_svg(primitives)}\n</svg>\n'
    metrics = {"rule": redesign.rule, "status": "APPROVED", **redesign.metrics,
               "legend": LEGENDS[redesign.rule], "glyphs": list(redesign.glyphs)}
    return {"png": _png_bytes(image), "svg": svg.encode(), "mask": _png_bytes(mask),
            "metrics": (json.dumps(metrics, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()}


def write(redesign: Redesign, folder, *, base_image=None):
    """Write a reviewable bundle, with the resulting scene as well as pictures and metrics."""
    assets = render(redesign, base_image=base_image)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for key, name in (("png", "map.png"), ("svg", "map.svg"), ("mask", "glyph_mask.png"), ("metrics", "metrics.json")):
        (folder / name).write_bytes(assets[key])
    (folder / "scene.json").write_text(json.dumps(redesign.scene.to_dict(), sort_keys=True, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
