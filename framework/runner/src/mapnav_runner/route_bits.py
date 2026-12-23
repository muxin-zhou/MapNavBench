"""Route-decision bits (I_world) of one walk on an area's ground-truth walkway graph G*, by the study's rules
(area_scale_study/AREA_RECOUNT.md, section 1, decided by the owner on 26 Oct 2026); evaluation side: it reads truth.

- Outdoors, "R* on the walk": the junctions of the road-level graph R* of degree 3 or more whose footprint (the widest
  incident road's width / 2 plus the sidewalk band, ``road_params.sidewalk_band_u`` x u) the G* walk passes, in order,
  a junction counted again only after the walk has passed another; the goal's own junction is not counted (the
  arrival); a junction costs log2(R* degree - 1) bits.
- Indoors, the room graph (``room_graph``): places are the rooms and open areas (the area spec's plazas that hold G*),
  the corridor places (junctions outside every outline, merged within ``ROOM_MERGE_U`` along G*) and the entrances;
  ways are the G* chains that join two places. Every place the walk passes costs log2(ways - 1) bits, the goal's own
  place not counted.

``bits_rule(...)`` gives the rule for one area; ``rule.bits(path)`` gives (bits, [(place, options)]) of a walk (a list
of G* node ids from the start to the goal); ``rule.bits(path, start=(x, y))`` that of the walk from a start off its
first node (a start the owner shifted, O101): its straight step to that node first, sampled outdoors as the walk is
(indoors the room graph reads a walk as its G* nodes, so the step is read as its first node). The outdoor rule is a
line-for-line port of ``rwalk`` in ``area_run`` of the
study's ``scripts/area_recount/recount.py`` and the indoor one of its ``room_graph.py``. Their equivalence was shown
on the six areas first chosen for Stage 1 when the port was made (the study's own code run on every candidate walk),
and again on the 36 episodes of the six Stage-1 areas (27 Oct 2026: indoors the study's ``room_graph.py`` itself;
outdoors the draft generator's port of ``rwalk``, which was checked against ``recount.py``'s own ``area_run``). The area
check counts every episode's bits again (``episode_checks``): outdoors from R* and the area spec read again, indoors
from this module's room graph's written ways. One rule is the port's own: where
G* joins two nodes by several edges, the walk, and the corridor places' merge distance, take the shortest
(``episode_draw.walk_edges``), where the study's code takes the last of them; of the Stage-1 areas only N02 has such
edges, each longer than the merge distance, so its places and ways are the study's rule's.
"""
from __future__ import annotations

import collections
import math
import statistics
from typing import Dict, List, Sequence, Tuple

ROOM_MERGE_U = 10.0       # corridor junctions within this many u along G* are one place (AREA_RECOUNT.md, section 1)
OUTDOOR_BASIS = "R* on the walk"
INDOOR_BASIS = "room graph"
RULE = "area_scale_study/AREA_RECOUNT.md section 1 (owner, 26 Oct 2026): log2(options) per decision place, the goal's " \
       "own place not counted"


def _graph():
    import networkx as nx
    return nx


class OutdoorBits:
    """"R* on the walk" for one area (its spec, G* and R*)."""

    basis = OUTDOOR_BASIS

    def __init__(self, spec: dict, gstar: dict, rstar: dict):
        nx = _graph()
        u = float(spec.get("scale", {}).get("unit_m") or 1.0)
        self.u = u
        band = float((spec.get("road_params") or {}).get("sidewalk_band_u", 12.0)) * u
        self.pos = {n["id"]: (n["x"], n["y"]) for n in gstar["nodes"]}
        self.gpoly = {}                 # two nodes joined by several edges: the walk's, the shortest (the first of equal)
        shortest: Dict[frozenset, float] = {}
        for e in gstar["edges"]:
            k = frozenset((e["u"], e["v"]))
            if k not in shortest or e["length_m"] < shortest[k]:
                shortest[k] = e["length_m"]
                self.gpoly[k] = e.get("polyline") or [self.pos[e["u"]], self.pos[e["v"]]]
        rpos = {n["id"]: (n["x"], n["y"]) for n in rstar["nodes"]}
        RG = nx.MultiGraph()
        RG.add_nodes_from(rpos)
        for e in rstar["edges"]:
            RG.add_edge(e["u"], e["v"], key=e["id"], w=float(e["length_m"]))
        self.rdeg = dict(RG.degree())
        widths = [r["width_m"] for r in (spec.get("roads") or []) if r.get("width_m")]
        wmed = statistics.median(widths) if widths else 0.0
        edge_w = {}
        for r in spec.get("roads") or []:
            for i in r.get("r_star_chain") or []:
                if 0 <= i < len(rstar["edges"]):
                    edge_w[rstar["edges"][i]["id"]] = r.get("width_m") or wmed
        inc = collections.defaultdict(list)
        for e in rstar["edges"]:
            inc[e["u"]].append(e["id"])
            inc[e["v"]].append(e["id"])
        self.rj = {n["id"]: rpos[n["id"]] for n in rstar["nodes"] if n["kind"] == "junction"}
        self.foot = {j: max([edge_w.get(eid, wmed) for eid in inc[j]] or [wmed]) / 2 + band for j in self.rj}
        self.rjd = [j for j in self.rj if self.rdeg.get(j, 0) >= 3]

    def walk_points(self, path: Sequence[str], start=None) -> List[Tuple[float, float]]:
        """The walk sampled about every u along its edges' polylines, then its last node; from a ``start`` off its
        first node (O101), its straight step to that node first, sampled the same way."""
        pts = []
        u, pos = self.u, self.pos
        if start is not None and path:
            a, b = (float(start[0]), float(start[1])), pos[path[0]]
            n = max(1, int(math.dist(a, b) / u))
            pts += [(a[0] + (b[0] - a[0]) * t / n, a[1] + (b[1] - a[1]) * t / n) for t in range(n)]
        for i in range(len(path) - 1):
            pl = list(self.gpoly[frozenset((path[i], path[i + 1]))])
            if math.dist(pl[0], pos[path[i]]) > math.dist(pl[-1], pos[path[i]]):
                pl = pl[::-1]
            for j in range(len(pl) - 1):
                a, b = pl[j], pl[j + 1]
                n = max(1, int(math.dist(a, b) / u))
                for t in range(n):
                    pts.append((a[0] + (b[0] - a[0]) * t / n, a[1] + (b[1] - a[1]) * t / n))
        if path:
            pts.append(pos[path[-1]])
        return pts

    def places(self, path: Sequence[str], start=None) -> List[str]:
        """The R* junctions (degree 3 or more) the walk passes, in order, the goal's own junction dropped (``start``:
        ``walk_points``'s)."""
        if not self.rjd:
            return []
        rj, foot, pos = self.rj, self.foot, self.pos
        seqj = []
        for p in self.walk_points(path, start):
            best = None
            for j in self.rjd:
                d = math.dist(p, rj[j])
                if d <= foot[j] and (best is None or d - foot[j] < best[0]):
                    best = (d - foot[j], j)
            jj = best[1] if best else None
            if not seqj or seqj[-1] != jj:
                seqj.append(jj)
        out: List[str] = []
        for j in (j for j in seqj if j is not None):
            if not out or out[-1] != j:
                out.append(j)
        gj = None
        for j in self.rjd:
            dj = math.dist(pos[path[-1]], rj[j])
            if dj <= foot[j] and (gj is None or dj - foot[j] < gj[0]):
                gj = (dj - foot[j], j)
        if gj and out and out[-1] == gj[1]:
            out = out[:-1]
        return out

    def bits(self, path: Sequence[str], start=None) -> Tuple[float, List[Tuple[str, int]]]:
        """(bits, [(junction id, options)]) of one G* walk (``start``: ``walk_points``'s)."""
        out = self.places(path, start)
        return float(sum(math.log2(self.rdeg[j] - 1) for j in out)), [(j, self.rdeg[j] - 1) for j in out]


# ----- indoors: the room graph ----------------------------------------------------------------------------------------
def outline_polygon(plaza: dict):
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    ow = plaza.get("outline_world") or []
    rings = ow if ow and isinstance(ow[0][0], (list, tuple)) else [ow]
    polys = [Polygon(r).buffer(0) for r in rings if len(r) >= 3]
    return unary_union(polys) if polys else Polygon()


def contain_tol_u(spec: dict) -> float:
    """A node lies in an outline when it is within the outline's own error: the outline simplification plus the
    distance a floor walk may leave the floor (the engine's ``plaza_outline_simplify_u`` + ``pull_tolerance_u``)."""
    p = spec.get("params_all") or {}
    return float(p.get("plaza_outline_simplify_u", 0.3)) + float(p.get("pull_tolerance_u", 0.35))


def room_graph(spec: dict, gstar: dict) -> dict:
    """The room graph of one indoor area: {"json": its record (places with their ways and G* members, ways with their
    G* chains, checks), "member_of": {G* node: place}, "on_way": {G* node: way}, "ways": {place: ways}}."""
    nx = _graph()
    from shapely.geometry import Point
    u = float(spec["scale"]["unit_m"])
    tol = contain_tol_u(spec) * u
    crumb_m2 = float((spec.get("params_all") or {}).get("min_component_u2", 50.0)) * u * u
    order = {n["id"]: i for i, n in enumerate(gstar["nodes"])}
    pos = {n["id"]: (n["x"], n["y"]) for n in gstar["nodes"]}
    G = nx.Graph()
    G.add_nodes_from(pos)
    M = nx.MultiGraph()
    M.add_nodes_from(pos)
    for e in gstar["edges"]:
        if not G.has_edge(e["u"], e["v"]) or e["length_m"] < G[e["u"]][e["v"]]["w"]:   # several edges: the shortest
            G.add_edge(e["u"], e["v"], w=e["length_m"])
        M.add_edge(e["u"], e["v"], key=e["id"])
    deg = dict(G.degree())
    eord = {e["id"]: i for i, e in enumerate(gstar["edges"])}

    def by_n(ns):
        return sorted(ns, key=lambda n: order[n])

    def by_e(es):
        return sorted(es, key=lambda e: eord[e])
    exits = by_n({x["node"] for x in (spec.get("exits") or []) if x.get("node") in pos})
    exset = set(exits)
    # rooms and open areas: the plazas that hold G* (the spec's flag in_gstar)
    plz = [(pz, outline_polygon(pz)) for pz in spec.get("plazas") or [] if pz.get("in_gstar")]
    entry_of, opening_at = {}, {}
    for pz, _ in plz:
        for en in pz.get("entries") or []:
            n = en.get("node")
            if n in pos and n not in exset:
                entry_of.setdefault(n, pz["id"])
                opening_at[(n, pz["id"])] = en.get("opening")
    room_of, near = {}, []
    for n in by_n(pos):
        if n in exset:
            continue
        if n in entry_of:
            room_of[n] = entry_of[n]
            continue
        best = None
        for pz, P in plz:
            if P.is_empty:
                continue
            d = P.distance(Point(pos[n]))
            if d <= tol and (best is None or (d, float(pz.get("area_m2") or 0.0), pz["id"]) < best):
                best = (d, float(pz.get("area_m2") or 0.0), pz["id"])
        if best:
            room_of[n] = best[2]
            if best[0] > 0:
                near.append(n)
    # corridor places: junctions outside every outline, merged within ROOM_MERGE_U along G*
    jn = sorted([n for n in pos if deg[n] >= 3 and n not in room_of and n not in exset],
                key=lambda n: (-deg[n], order[n]))
    jset, cor, k = set(jn), {}, 0
    for n in jn:
        if n in cor:
            continue
        for m in by_n(nx.single_source_dijkstra_path_length(G, n, cutoff=ROOM_MERGE_U * u, weight="w")):
            if m in jset and m not in cor:
                cor[m] = "c%d" % k
        k += 1
    place_of = dict(room_of)
    place_of.update(cor)
    xid = {x: "x%d" % i for i, x in enumerate(exits)}
    place_of.update(xid)
    # chains: the pieces of G* outside every place (paths: their nodes have degree <= 2)
    member_of = dict(place_of)
    on_way_pair = {}
    pairs: Dict[frozenset, dict] = collections.OrderedDict()
    unassigned = []
    rest = [n for n in pos if n not in place_of]
    comps = sorted((set(c) for c in nx.connected_components(M.subgraph(rest))), key=lambda c: min(order[n] for n in c))
    chains = []
    for comp in comps:
        att, edges = [], set()
        for n in by_n(comp):
            for a, b, key in M.edges(n, keys=True):
                o = b if a == n else a
                edges.add(key)
                if o not in comp:
                    att.append((o, key))
        ends = sorted({place_of[o] for o, _ in att})
        if not att:
            unassigned.extend(by_n(comp))
        elif len(ends) == 1:            # a spur or a loop of one place: part of that place
            for n in comp:
                member_of[n] = ends[0]
        else:
            if len(att) != 2:
                raise ValueError(f"the room graph's chain {by_n(comp)} joins {len(att)} places; a chain joins two")
            chains.append((comp, edges, att))
    for a, b, key in M.edges(keys=True):  # an edge straight from one place to another
        if a in place_of and b in place_of and place_of[a] != place_of[b]:
            chains.append((set(), {key}, [(a, key), (b, key)]))
    for comp, edges, att in chains:
        pr = frozenset(place_of[o] for o, _ in att)
        w = pairs.setdefault(pr, {"edges": set(), "nodes": set(), "openings": set(), "chains": 0})
        w["edges"] |= edges
        w["nodes"] |= comp
        w["chains"] += 1
        for o, _ in att:
            op = opening_at.get((o, place_of[o]))
            if op:
                w["openings"].add(op)
        for n in comp:
            on_way_pair[n] = pr
    # the record
    kind_of_pz = {pz["id"]: ("room" if pz["kind"] == "enclosed" else "open_area") for pz, _ in plz}
    pzrec = {pz["id"]: (pz, P) for pz, P in plz}
    mem = collections.defaultdict(list)
    for n in by_n(member_of):
        mem[member_of[n]].append(n)
    pz_ids = [pz["id"] for pz, _ in plz if mem.get(pz["id"])]
    cor_ids = ["c%d" % i for i in range(k)]
    place_ids = pz_ids + cor_ids + [xid[x] for x in exits]
    rank = {p: i for i, p in enumerate(place_ids)}
    nb = collections.defaultdict(set)
    for pr in pairs:
        a, b = sorted(pr, key=rank.get)
        nb[a].add(b)
        nb[b].add(a)
    nodes = []
    for p in place_ids:
        if p in pzrec:
            pz, P = pzrec[p]
            if P.is_empty:
                c = Point(sum(pos[n][0] for n in mem[p]) / len(mem[p]), sum(pos[n][1] for n in mem[p]) / len(mem[p]))
            else:
                c = P.centroid if P.contains(P.centroid) else P.representative_point()
            rec = {"id": p, "kind": kind_of_pz[p], "x": round(c.x, 4), "y": round(c.y, 4), "plaza_id": p,
                   "area_m2": pz.get("area_m2")}
        elif p in xid.values():
            x = [n for n in exits if xid[n] == p][0]
            rec = {"id": p, "kind": "entrance", "x": pos[x][0], "y": pos[x][1]}
        else:
            js = [n for n in mem[p] if cor.get(n) == p]
            rec = {"id": p, "kind": "corridor", "x": round(sum(pos[n][0] for n in js) / len(js), 4),
                   "y": round(sum(pos[n][1] for n in js) / len(js), 4)}
        rec["ways"] = len(nb[p])
        rec["gstar_members"] = mem[p]
        nodes.append(rec)
    edges_out, way_of_pair = [], {}
    for i, pr in enumerate(sorted(pairs, key=lambda pr: sorted(rank[p] for p in pr))):
        a, b = sorted(pr, key=rank.get)
        w = pairs[pr]
        roomish = any(kind_of_pz.get(p) for p in (a, b))
        edges_out.append({"id": "w%d" % i, "u": a, "v": b, "kind": "doorway" if roomish else "corridor",
                          "openings": sorted(w["openings"], key=lambda o: (len(o), o)), "chains": w["chains"],
                          "gstar_edges": by_e(w["edges"]), "gstar_nodes": by_n(w["nodes"])})
        way_of_pair[pr] = "w%d" % i
    on_way = {n: way_of_pair[pr] for n, pr in on_way_pair.items()}
    RG = nx.Graph()
    RG.add_nodes_from(place_ids)
    for e in edges_out:
        RG.add_edge(e["u"], e["v"])
    split = []
    for comp in nx.connected_components(G):
        ps = {member_of[n] for n in comp if n in member_of}
        if len(ps) > 1 and not nx.is_connected(RG.subgraph(ps)):
            split.append(sorted(ps, key=rank.get))
    checks = {"connected_where_gstar_is": not split, "split_gstar_components": split,
              "every_gstar_node_assigned": not unassigned, "unassigned_nodes": unassigned,
              "places": len(place_ids), "places_by_kind": dict(collections.Counter(n["kind"] for n in nodes)),
              "ways": len(edges_out), "ways_by_kind": dict(collections.Counter(e["kind"] for e in edges_out)),
              "rooms_under_min_component": [n["id"] for n in nodes if n["kind"] in ("room", "open_area")
                                            and (n.get("area_m2") or 0) < crumb_m2],
              "nodes_within_tolerance_only": near, "contain_tol_u": round(contain_tol_u(spec), 3),
              "merge_u": ROOM_MERGE_U}
    record = {"world_frame": gstar.get("world_frame"), "unit_m": u, "nodes": nodes, "edges": edges_out,
              "checks": checks}
    return {"json": record, "member_of": member_of, "on_way": on_way, "ways": {n["id"]: n["ways"] for n in nodes}}


def trip_places(rg: dict, path: Sequence[str]) -> List[str]:
    """The places a G* walk passes, in order (a node on a way's chain lies between two places)."""
    seq: List[str] = []
    for n in path:
        p = rg["member_of"].get(n)
        if p is not None and (not seq or seq[-1] != p):
            seq.append(p)
    return seq


class IndoorBits:
    """The room graph's rule for one area: every place passed costs log2(ways - 1) bits, the goal's own place not
    counted."""

    basis = INDOOR_BASIS

    def __init__(self, spec: dict, gstar: dict):
        self.rg = room_graph(spec, gstar)

    def bits(self, path: Sequence[str], start=None) -> Tuple[float, List[Tuple[str, int]]]:
        """(bits, [(place id, options)]) of one G* walk; a ``start`` off its first node (O101) is read as that node:
        the room graph reads a walk as its G* nodes."""
        seq = trip_places(self.rg, path)
        ways = self.rg["ways"]
        goal_place = self.rg["member_of"].get(path[-1])
        counted = seq[:-1] if seq and seq[-1] == goal_place else seq
        return (float(sum(math.log2(max(ways[p] - 1, 1)) for p in counted)),
                [(p, max(ways[p] - 1, 1)) for p in counted])


def bits_rule(scale: str, spec: dict, gstar: dict, rstar: dict):
    """The area's bits rule: R* on the walk outdoors, the room graph indoors (``scale``: the area's success-zone
    setting, outdoor or indoor)."""
    if scale == "outdoor":
        return OutdoorBits(spec, gstar, rstar)
    if scale == "indoor":
        return IndoorBits(spec, gstar)
    raise ValueError(f"no bits rule for the setting {scale!r} (outdoor or indoor)")
