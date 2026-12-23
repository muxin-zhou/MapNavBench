"""The ideal map reader's rules (README.md, "The rules"): a model-free reader of the map's reading.

It reads only what a model reads in setting oracle-pose: the reading of the map (the run's cached parse: nodes at map
fractions, edges between them, places with their nodes), the request, the told pose after every step as its words give
it (percent of the map's width and height to one decimal, whole degrees clockwise from map-up:
``mapnav_agent.prompt_text.start_pose_words``), how far each walk went, and the success radius. Pure: no file, no
executor, no channel; ``trip.py`` feeds it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import heapq
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import unicodedata


@dataclass(frozen=True)
class Lengths:
    """The reader's lengths in metres: LOOK (R4), STEP (R6), FIRST (R5), MIN (R6), DETOUR (R8)."""
    look_m: float
    step_m: float
    first_walk_m: float
    min_walk_m: float
    detour_walk_m: float


# Outdoors and indoors differ only in their lengths, chosen by the success radius (R0).
OUTDOOR = Lengths(look_m=2.0, step_m=3.0, first_walk_m=1.0, min_walk_m=0.25, detour_walk_m=1.0)
INDOOR = Lengths(look_m=0.5, step_m=0.75, first_walk_m=0.3, min_walk_m=0.1, detour_walk_m=0.3)
INDOOR_RADIUS_M = 1.5          # R0: a success radius at most this is an indoor trip's
ARRIVE_DIGITS = 1.5            # R7
STALL_WALKS = 2                # R7
MIN_SCALE_WALK_M = 0.2         # R5
BLOCKED_SHARE = 0.5            # R8
DETOUR_TURNS = (30.0, -30.0, 60.0, -60.0, 90.0, -90.0, 120.0, -120.0, 150.0, -150.0, 180.0)   # R8
DETOUR_KEEP = 2                # R8
DETOUR_KEEP_MAX = 16           # R8
DETOUR_RECENT = 4              # R8
REACH_STEPS = 2.0              # R3: its place on the plan it has is looked for this many STEPs along it, never behind
NO_PROGRESS_LEGS = 40          # R10


def lengths_for(success_radius_m: float) -> Lengths:
    """R0: the indoor lengths for a success radius of at most INDOOR_RADIUS_M, else the outdoor ones."""
    return INDOOR if float(success_radius_m) <= INDOOR_RADIUS_M else OUTDOOR


def bearing(a, b) -> float:
    """Map bearing (degrees clockwise from map-up) from map point a to b (pixels)."""
    return math.degrees(math.atan2(float(b[0]) - float(a[0]), -(float(b[1]) - float(a[1])))) % 360.0


def wrap180(a: float) -> float:
    return (float(a) + 180.0) % 360.0 - 180.0


# ----- the goal: the request's place in the reading (G1, G2) ----------------------------------------------------------
def name_key(name: Any) -> str:
    """A name as the goal lookup compares names (owner decision O100): Unicode NFKC, case folded, every punctuation or
    symbol character a space, whitespace collapsed."""
    folded = unicodedata.normalize("NFKC", str(name)).casefold()
    spaced = "".join(" " if unicodedata.category(ch)[0] in "PS" else ch for ch in folded)
    return " ".join(spaced.split())


def goal_nodes(reading: Mapping[str, Any], request: str) -> Tuple[List[str], str]:
    """(the goal's nodes, how they were found). G1: the places of the reading whose name, as ``name_key`` reads it,
    stands in the request as whole words; the longest such name wins, and every place of that name gives its nodes
    (their order kept, each once). G2, when no place's name stands there: the nodes whose label or one of whose names
    stands there, the longest the same way. ([], "none") when neither finds one."""
    said = f" {name_key(request)} "
    known = {str(n.get("id")) for n in reading.get("nodes") or []
             if n.get("fx") is not None and n.get("fy") is not None}

    def longest(items):
        hits = [(len(k), k) for k, _ in items if k and f" {k} " in said]
        if not hits:
            return None
        best = max(hits)[1]
        out: List[str] = []
        for k, nodes in items:
            if k == best:
                out.extend(n for n in nodes if n in known and n not in out)
        return out or None

    places = [(name_key(p.get("name") or ""), [str(n) for n in p.get("nodes") or []])
              for p in reading.get("places") or []]
    found = longest(places)
    if found:
        return found, "place"
    labelled = [(name_key(x), [str(n["id"])]) for n in reading.get("nodes") or []
                for x in [n.get("label") or "", *(n.get("names") or [])]]
    found = longest(labelled)
    if found:
        return found, "node"
    return [], "none"


# ----- the reading's graph (R1-R3) ------------------------------------------------------------------------------------
class ReadingGraph:
    """R1: the reading's nodes at (fx W, fy H) on the map picture, its edges straight between their nodes, each as long
    as it is on the map, every one a way both ways."""

    def __init__(self, reading: Mapping[str, Any], size: Sequence[float]):
        W, H = float(size[0]), float(size[1])
        self.size = (W, H)
        self.pos: Dict[str, Tuple[float, float]] = {}
        for n in reading.get("nodes") or []:
            if n.get("fx") is None or n.get("fy") is None:
                continue
            self.pos[str(n["id"])] = (float(n["fx"]) * W, float(n["fy"]) * H)
        self.edges: List[Tuple[str, str]] = []
        seen = set()
        for e in reading.get("edges") or []:
            u, v = str(e.get("u")), str(e.get("v"))
            if u == v or u not in self.pos or v not in self.pos or (min(u, v), max(u, v)) in seen:
                continue
            seen.add((min(u, v), max(u, v)))
            self.edges.append((u, v))
        self.adj: Dict[str, List[Tuple[str, float]]] = {n: [] for n in self.pos}
        for u, v in self.edges:
            d = math.dist(self.pos[u], self.pos[v])
            self.adj[u].append((v, d))
            self.adj[v].append((u, d))
        self.digit = 0.001 * max(W, H)        # one told digit: 0.1 % of the map's width or height

    def locate(self, p) -> Tuple[Tuple[float, float], Optional[Tuple[str, str]], Optional[str]]:
        """R2: (the nearest point f of any edge, its edge, the node when f is one)."""
        best: Tuple[float, Any, Any, Any] = (math.inf, None, None, None)
        for u, v in self.edges:
            (ax, ay), (bx, by) = self.pos[u], self.pos[v]
            dx, dy = bx - ax, by - ay
            L2 = dx * dx + dy * dy
            t = 0.0 if L2 <= 0 else min(1.0, max(0.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / L2))
            f = (ax + t * dx, ay + t * dy)
            d = math.dist(p, f)
            if d < best[0] - 1e-9:
                best = (d, f, (u, v), u if t <= 0.0 else v if t >= 1.0 else None)
        if best[1] is None:
            if not self.pos:
                return (float(p[0]), float(p[1])), None, None
            n = min(self.pos, key=lambda k: math.dist(self.pos[k], p))
            return self.pos[n], None, n
        return best[1], best[2], best[3]

    def route(self, p, goals: Sequence[str]) -> Optional[List[Tuple[float, float]]]:
        """R2, R3: a plan made anew: f -> nodes -> the goal node nearest by the graph's length, f the nearest point of
        any edge to p; None when no goal node is reachable from there."""
        goals = [g for g in goals if g in self.pos]
        if not goals:
            return None
        f, edge, node = self.locate(p)
        starts: Dict[str, float] = {}
        if node is not None:
            starts[node] = 0.0
        elif edge is not None:
            for n in edge:
                starts[n] = math.dist(self.pos[n], f)
        dist = dict(starts)
        prev: Dict[str, Optional[str]] = {n: None for n in starts}
        heap = [(d, n) for n, d in starts.items()]
        heapq.heapify(heap)
        while heap:
            d, a = heapq.heappop(heap)
            if d > dist.get(a, math.inf):
                continue
            for b, w in self.adj[a]:
                if d + w < dist.get(b, math.inf) - 1e-12:
                    dist[b], prev[b] = d + w, a
                    heapq.heappush(heap, (d + w, b))
        reach = [g for g in goals if g in dist]
        if not reach:
            return None
        g = min(reach, key=lambda k: (dist[k], k))
        chain = [g]
        while prev.get(chain[-1]) is not None:
            chain.append(prev[chain[-1]])
        return joined([f] + [self.pos[n] for n in reversed(chain)])

    def plan(self, p, goals: Sequence[str]) -> Optional[List[Tuple[float, float]]]:
        """A plan made anew, from p: p -> f -> nodes -> the goal node (``route`` with p before it)."""
        route = self.route(p, goals)
        return None if route is None else joined([(float(p[0]), float(p[1]))] + route)


def joined(points: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """A path's points, each once where two in a row are one point."""
    out = [(float(points[0][0]), float(points[0][1]))]
    for q in points[1:]:
        if math.dist(q, out[-1]) > 1e-6:
            out.append((float(q[0]), float(q[1])))
    return out


def length(path: Sequence[Tuple[float, float]]) -> float:
    return sum(math.dist(a, b) for a, b in zip(path[:-1], path[1:]))


def way_left(p, route: Sequence[Tuple[float, float]]) -> float:
    """The way left from p by a plan (R3, R10): the told distance from p to the plan's first point, and the plan's
    length from there to its goal node."""
    return math.dist(p, route[0]) + length(route)


def place_on(path: Sequence[Tuple[float, float]], p, reach: float) -> Tuple[Tuple[float, float], int]:
    """R3: the reader's place on the plan it has: (the point nearest p on the first ``reach`` of ``path``, followed
    from its start; the index of the stretch that point lies on). The plan from there on is that point and
    ``path[index + 1:]``. Of two points as near, the one earlier on the path."""
    best: Tuple[float, Tuple[float, float], int] = (math.dist(p, path[0]), path[0], 0)
    left = float(reach)
    for i, (a, b) in enumerate(zip(path[:-1], path[1:])):
        if left <= 0:
            break
        dx, dy = b[0] - a[0], b[1] - a[1]
        L2 = dx * dx + dy * dy
        if L2 <= 0:
            continue
        seg = math.sqrt(L2)
        t = min(1.0, left / seg, max(0.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / L2))
        q = (a[0] + t * dx, a[1] + t * dy)
        d = math.dist(p, q)
        if d < best[0] - 1e-9:
            best = (d, q, i)
        left -= seg
    return best[1], best[2]


def along(path: Sequence[Tuple[float, float]], s: float) -> Tuple[float, float]:
    """R4: the point ``s`` along ``path`` from its start; the path's end when the path is no longer than that."""
    left = float(s)
    for a, b in zip(path[:-1], path[1:]):
        seg = math.dist(a, b)
        if seg > 0 and left < seg:
            t = max(0.0, left) / seg
            return a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])
        left -= seg
    return path[-1]


# ----- the reader (R3-R10) --------------------------------------------------------------------------------------------
@dataclass
class Reader:
    """One trip's reader. ``next(fx_pct, fy_pct, heading_deg, walked_m)`` after every told pose (``walked_m``: how far
    the last walk went, None before the first) returns {"turn": degrees clockwise, "walk": metres},
    {"arrive": why}, {"give_up": why} (no way in the reading) or {"stop": why} (R10: it gets no nearer). ``note``
    says of the last answer what the trip's events keep beside it: the way left in map pixels, the legs since that
    was last shorter, and whether the plan is the one it had ("kept") or one made anew ("new")."""
    graph: ReadingGraph
    goals: Sequence[str]
    lengths: Lengths
    radius_m: float
    steps: int = 0
    ppm: List[float] = field(default_factory=list)
    last_p: Optional[Tuple[float, float]] = None
    asked_m: Optional[float] = None
    stall: int = 0
    last_goal_d: Optional[float] = None
    detour_i: int = -1
    detour_kept: int = 0
    detour_keep: int = DETOUR_KEEP
    detour_run: int = 0
    free_walks: int = 99
    kept: Optional[List[Tuple[float, float]]] = None      # R3: the plan it has, from its place on it to the goal node
    least_left: float = math.inf                          # R10: the shortest the way left has been (map pixels)
    idle: int = 0                                         # R10: legs since the way left was last shorter
    note: Dict[str, Any] = field(default_factory=dict)

    def scale(self) -> Optional[float]:
        """R5: pixels per metre, the median of what the walks so far showed (None before one did)."""
        if not self.ppm:
            return None
        s = sorted(self.ppm)
        k = len(s) // 2
        return s[k] if len(s) % 2 else 0.5 * (s[k - 1] + s[k])

    def next(self, fx_pct: float, fy_pct: float, heading_deg: float, walked_m: Optional[float]) -> dict:
        g = self.graph
        p = (float(fx_pct) / 100.0 * g.size[0], float(fy_pct) / 100.0 * g.size[1])
        if self.last_p is not None and walked_m is not None and walked_m >= MIN_SCALE_WALK_M:
            moved = math.dist(p, self.last_p)
            if moved > 0.5 * g.digit:
                self.ppm.append(moved / float(walked_m))
        blocked = self.asked_m is not None and walked_m is not None and walked_m < BLOCKED_SHARE * self.asked_m
        self.last_p = p
        self.steps += 1
        ppm = self.scale()
        route, plan_is = g.route(p, self.goals), "new"                           # R2, R3: a plan made anew
        if self.kept:                                                            # R3: the plan it has, from its place
            reach = REACH_STEPS * max(self.lengths.step_m * (ppm or 0.0), 3.0 * g.digit)
            f, i = place_on(self.kept, p, reach)
            held = joined([f] + list(self.kept[i + 1:]))
            if route is None or way_left(p, route) >= way_left(p, held) - 0.5 * g.digit:
                route, plan_is = held, "kept"                                    # changed only for a shorter one
        if route is None:
            return {"give_up": "no way to the goal in the reading"}
        self.kept = route
        left = way_left(p, route)
        self.note = {"left_px": round(left, 1), "idle": self.idle, "plan": plan_is}
        goal_d = math.dist(route[-1], p)
        if goal_d <= ARRIVE_DIGITS * g.digit:                                    # R7, at the mark
            return {"arrive": "at the mark"}
        self.stall = self.stall + 1 if self.last_goal_d is not None and goal_d > self.last_goal_d - 0.5 * g.digit \
            else 0
        self.last_goal_d = goal_d
        if ppm and goal_d / ppm <= self.radius_m and self.stall >= STALL_WALKS:   # R7, as near as it comes
            return {"arrive": "nearest the mark"}
        if left < self.least_left - 0.5 * g.digit:                                # R10
            self.least_left, self.idle = left, 0
        else:
            self.idle += 1
        self.note["idle"] = self.idle
        if self.idle >= NO_PROGRESS_LEGS:
            return {"stop": f"no nearer in {NO_PROGRESS_LEGS} legs"}
        target = along(route, max(self.lengths.look_m * (ppm or 0.0), 3.0 * g.digit))   # R4
        if math.dist(target, p) < 1e-6:
            target = route[-1]
        turn = wrap180(bearing(p, target) - float(heading_deg))
        walk = (min(self.lengths.step_m, max(self.lengths.min_walk_m, math.dist(target, p) / ppm)) if ppm
                else self.lengths.first_walk_m)                                   # R6
        if blocked:                                                               # R8
            if self.detour_i < 0:
                if self.free_walks < DETOUR_RECENT:
                    self.detour_run += 1
                    self.detour_keep = min(DETOUR_KEEP_MAX, 2 * self.detour_keep)
                else:
                    self.detour_run, self.detour_keep = 0, DETOUR_KEEP
            self.detour_i = (self.detour_i + 1) % len(DETOUR_TURNS)
            self.detour_kept = 0
        elif self.detour_i >= 0:
            self.detour_kept += 1
            if self.detour_kept >= self.detour_keep:
                self.detour_i, self.detour_kept, self.free_walks = -1, 0, 0
        else:
            self.free_walks += 1
            if self.free_walks >= DETOUR_RECENT:
                self.detour_run, self.detour_keep = 0, DETOUR_KEEP
        if self.detour_i >= 0:
            side = -1.0 if self.detour_run % 2 else 1.0
            turn = wrap180(turn + side * DETOUR_TURNS[self.detour_i])
            walk = self.lengths.detour_walk_m
        self.asked_m = walk
        return {"turn": round(turn, 1), "walk": round(walk, 2)}
