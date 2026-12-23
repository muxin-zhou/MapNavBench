"""G*, the walkway graph of a floor, derived from map2world's own truth (P26 part A, fw-26): one rule for every
building, read off a body's walkable field (``mapnav_eval.stage_truth.query.walkable_field``) and written in the form
of MapLadder's ``truth/gt_graph/gt_graph.json``, so the start check (``ground_share`` over G*'s walkway length), the
blind bar and the episode draw (``episode_draw``) read it unchanged. Evaluation side: it reads truth.

The rule (``RULE``), each step with its constant:

1. **The building.** The field's standable nodes whose cell lies inside the building's footprint, which the caller
   gives (``footprint``: a BIM area's comes from its own design plan, ``bim_episodes.plan_footprint``); the ground
   outside it (a yard, the street at grade) is never the floor's.
2. **The floor's level.** Among those nodes, the ones in the band from the body's step down below the storey's
   elevation up to one step up (``max_step_up_m``) over the plan's cut plane (the section the plan shows: a level the
   plan draws whose floor sits just over it is the storey's), the level window one step down and one step up wide
   (``max_step_down_m + max_step_up_m``) that holds the most of them (the lowest of equal ones): the floor's own
   dominant level. The floor is the building's nodes in that window, and every other level the body reaches from it
   by its own moves (each within a step, both ways) without leaving the band: a level is a set of nodes joined by moves rising at most ``FLAT_M``, of at least ``MIN_COMPONENT_M2`` (a
   split level, a sunken room); a run between levels (the rest: a stair, a ramp) is the floor's when it joins two of
   them (the window counts as one). A level joined to a run that leaves the band (a stair's half-landing on a flight
   to the next storey) is vertical circulation, kept only when it is the own level of a place the plan draws (the
   level holding most of the place's floor). Not the floor's: a run that joins only one level (a flight to the next storey,
   cut off at the band's top; a dead-end stair), a surface the body cannot reach (a table top, a mezzanine with no
   way up), anything over the band's top, a terrace below.
3. **Its components.** The floor's nodes joined by the body's moves both ways (the field's eight neighbour moves; a
   knight move is two of them; a step the body climbs but cannot come back down does not join), as connected
   components; a component smaller than ``MIN_COMPONENT_M2`` is left out (counted): it can hold no indoor episode (a
   start more than 3 m from its goal). A component with two of its nodes over one cell is flagged (``stacked``).
   A floor whose rooms are closed by door leaves that collide is several components: G* then has several components,
   and a start and a goal in two of them are never paired (the draw's reachability screen).
4. **The skeleton.** Each component's cells (a cell holding one of its nodes) thinned to a line one cell wide by Zhang
   and Suen's thinning (Comm. ACM 27(3), 1984), run to its end, after filling its holes under ``HOLE_FILL_M2`` (a
   post, chair legs: a walkway passes a small obstacle on one side, not round it).
5. **The graph.** Skeleton cells joined as neighbours (the four sides; a diagonal only where no side cell joins the
   two); its nodes are the line's ends (``dead_end``) and its junctions (``junction``: touching junction cells are one
   node, placed on the cell nearest their centroid), each edge the chain of cells between two nodes; a closed ring
   with no node is cut into two edges at two ``waypoint`` nodes (its first cell and the one half way round).
6. **Pruning.** A branch from a junction to a dead end is the trace of the space's corner, not a walkway, when it
   reaches no further than the corner of the junction's clear disc and narrows to its end: its length is at most
   ``CORNER_RATIO`` (sqrt 2) times the junction's clearance (the distance from it to the component's edge) plus one
   body width (``2 * reach``) of slack, and its end's clearance at most ``END_RATIO`` (half) of the junction's (a
   corner's trace runs out into its corner; a stub of a corridor to a door, a recess or a branch into a room keeps its
   width and stays), and its end no wider than its narrowest point plus ``WAIST_CELLS`` cell (a branch through a
   door into a closet narrows to a waist and widens again: it leads into a space and stays). Such branches are removed, round after round, and the nodes left with two edges are merged away,
   until none is left; the last edge of a component is never removed. So a corridor is one edge, a T junction three, a
   room a spine (or a loop round an island), whatever their size.
7. **On the walkable space.** Every node and every polyline point is a cell of the component: a node the thinning
   put inside a filled hole moves to the component's nearest cell, and an edge's run through a filled hole is replaced
   by the shortest way round it on the component's cells (8 neighbours, as the field's moves joined them). So every
   node is a place the body can stand. Two nodes moved onto one cell are one node (``join_coincident``: the edge of
   no length between them goes).
8. **Coordinates.** Polylines through cell centres, simplified by Douglas and Peucker within ``SIMPLIFY_CELLS`` cells
   (a simplified segment departs from the cells by at most that), in world metres (the stage's frame: x, y
   horizontal). Where two edges leave a node along one ray, the stretch they share is an edge of its own, from the
   node to a new junction where they part (``part_shared_starts``): a junction's cells are one node, and every edge
   leaving them begins at the node's cell, so two edges leaving through one cell would count one walkway twice (the
   start check refuses such a G*). An edge's ``length_m`` is its polyline's length; ids in a fixed order (components
   by area, then nodes by x, then y), so a field always gives the same bytes.
9. **Waypoints.** An edge longer than ``WAYPOINT_SPACING_M`` is cut into the fewest equal pieces (by length along
   it) no longer than that, at ``waypoint`` nodes (each moved to its nearest cell of the component where its point
   lies off it): G*'s walkways are unchanged, and a start (a G* node, ``episode_draw``) can lie anywhere along a
   walkway, not only at its ends and junctions.

The file is MapLadder's ``gt_graph.json`` form, planar: its nodes and edges name no height (the start check refuses a
G* whose nodes name a z, floor or level, ``mapnav_eval.score.start_check.FLOOR_KEYS``); each node's standing height is
kept beside them, in ``node_levels`` ({node id: m}), for the evaluation side's own L*.

numpy and scipy only (``scipy.ndimage`` for the distance to the component's edge, ``scipy.sparse.csgraph`` for the
components); no geometry library decides a pinned byte.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

GENERATOR = "mapnav_runner.gstar/1"
MIN_COMPONENT_M2 = 4.0           # a floor component smaller than a 2 m x 2 m room is left out, counted
HOLE_FILL_M2 = 1.0               # a hole in a component smaller than this is filled before thinning (no ring round it)
CORNER_RATIO = math.sqrt(2.0)    # a corner of a clear disc lies sqrt(2) times its radius from its centre
FLAT_M = 0.05                    # a level: nodes joined by moves rising or falling at most this (a stair tread rises more)
WAIST_CELLS = 1.0                # a branch widening past its waist by more than this leads into a space (a closet)
END_RATIO = 0.5                  # a corner's trace ends where the space has narrowed to under half its junction's
SIMPLIFY_CELLS = 1.0             # Douglas-Peucker tolerance, in cells
WAYPOINT_SPACING_M = 2.0         # an edge longer than this is cut into equal pieces no longer than it (waypoint nodes)
NODE_KINDS = ("dead_end", "junction", "waypoint")
# what G*'s file records of the field: what its bytes depend on
FIELD_KEYS = ("cell_m", "rule_cell_m", "layers", "columns", "nodes", "body", "body_sha256")
RULE = ("the building's standable nodes (inside its footprint); of them, the level window one step down and one step "
        "up wide holding the most nodes from a step under the storey's elevation to a step over the plan's cut plane, "
        "with every "
        f"level (moves rising at most {FLAT_M:g} m, at least {MIN_COMPONENT_M2:g} m2) the body reaches from it inside "
        "that band and every run joining two of them (a level on a run leaving the band only as a place's own level), "
        "is the floor; "
        f"its components by the body's moves both ways, at least {MIN_COMPONENT_M2:g} m2; each component's cells, "
        f"holes under {HOLE_FILL_M2:g} m2 filled, thinned to a one-cell line (Zhang-Suen 1984); nodes at its ends and "
        "junctions, a ring with none cut at two waypoints; a dead-end branch no longer than sqrt(2) x the clearance "
        "at its junction + one body width, ending in under half its junction's clearance, pruned, round after round "
        "(never a component's last edge, never one widening past its waist); nodes and points moved onto the "
        "component's cells, two nodes on one cell joined; polylines through cell "
        f"centres, Douglas-Peucker within {SIMPLIFY_CELLS:g} cell; an edge cut into equal pieces of at most "
        f"{WAYPOINT_SPACING_M:g} m at waypoint nodes (mapnav_runner.gstar)")


class GstarError(ValueError):
    """A field that gives no G* (a refusal in one line)."""


# ----- 1, 2: the floor and its components -------------------------------------------------------------------------
def floor_window(wf, inside: np.ndarray, elevation_m: float, cut_plane_z_m: float) -> Tuple[float, float]:
    """The floor's level window (rule step 2): of the nodes in ``inside`` in the band (``band``), the window
    ``max_step_down_m + max_step_up_m`` high holding the most (the lowest of equal ones), as (bottom, top); GstarError
    when none stands there."""
    lo, hi = band(wf, elevation_m, cut_plane_z_m)
    with np.errstate(invalid="ignore"):
        lv = wf.level[inside & (wf.level >= lo) & (wf.level <= hi)].astype(np.float64)
    if not len(lv):
        raise GstarError(f"the building has no standable node from a step below the storey's elevation {elevation_m} "
                         f"m to a step over the plan's cut plane {cut_plane_z_m} m")
    lv = np.sort(lv)
    height = float(wf.body.max_step_down_m) + float(wf.body.max_step_up_m)
    count = np.searchsorted(lv, lv + height + 1e-9, side="right") - np.arange(len(lv))
    k = int(np.argmax(count))
    return float(lv[k]), float(lv[k]) + height


def band(wf, elevation_m: float, cut_plane_z_m: float) -> Tuple[float, float]:
    """The floor's band (rule step 2): from the body's step down under the storey's elevation to its step up over the
    plan's cut plane; GstarError when the cut plane is not over the band's foot."""
    lo = float(elevation_m) - float(wf.body.max_step_down_m)
    if not float(cut_plane_z_m) > lo:
        raise GstarError(f"the plan's cut plane {cut_plane_z_m} m is not above the floor window's foot {lo} m")
    return lo, float(cut_plane_z_m) + float(wf.body.max_step_up_m)


def floor_nodes(wf, elevation_m: float, cut_plane_z_m: float, footprint: Optional[np.ndarray] = None,
                rooms: Sequence[np.ndarray] = ()) -> np.ndarray:
    """The floor (rule steps 1 and 2): the building's standable nodes (``footprint``: a (ny, nx) mask of the grid, None:
    every cell) in the floor's level window, and the levels the body reaches from it by its own moves inside the band
    with the stairs between them (``reached_levels``)."""
    inside = wf.standable if footprint is None else wf.standable & np.asarray(footprint, bool)[None]
    bottom, top = floor_window(wf, inside, elevation_m, cut_plane_z_m)
    lo, hi = band(wf, elevation_m, cut_plane_z_m)
    with np.errstate(invalid="ignore"):
        in_band = inside & (wf.level >= lo) & (wf.level <= hi)
        window = in_band & (wf.level >= bottom) & (wf.level <= top)
    return window | reached_levels(wf, in_band, window, inside, rooms)


def reached_levels(wf, band: np.ndarray, window: np.ndarray, inside: Optional[np.ndarray] = None,
                   rooms: Sequence[np.ndarray] = ()) -> np.ndarray:
    """Rule step 2's other levels: of the ``band``'s nodes outside the ``window`` that the body reaches from it by its
    own moves both ways inside the band, every level (a set of them joined by moves rising at most ``FLAT_M``, of at
    least ``MIN_COMPONENT_M2``) and every run between levels (the rest, joined by moves: a stair, a ramp) that joins
    two kept parts (the window counts as one); a run that joins only one (a flight to the next storey, cut off at the
    band's top, a dead-end stair) is not the floor's. A level joined to a run that leaves the band (a move from it to a
    standable node of the building, ``inside``, over or under the band) is vertical circulation (a stair's
    half-landing; so is a level with such a move of its own) and is kept only when it is a room's own level: of the parts in one of ``rooms`` (each a (ny, nx)
    mask of a place the plan draws), the one holding the most of its nodes."""
    lab = components(wf, band)
    reached = band & ~window & np.isin(lab, np.unique(lab[window]))
    if not reached.any():
        return reached
    cell2 = float(wf.grid.cell_m) ** 2
    flat = components(wf, reached, flat_m=FLAT_M)
    ids, counts = np.unique(flat[flat >= 0], return_counts=True)
    levels = np.isin(flat, ids[counts * cell2 >= MIN_COMPONENT_M2]) & reached
    runs = reached & ~levels
    if not runs.any():
        return levels
    run_lab = components(wf, runs)
    part = np.where(levels, flat, np.where(window, -2, -1))      # -2: the window; a level's own label; -1: neither

    def joins_of(parts):
        r, c = _mutual_moves(wf, runs | (parts >= 0) | (parts == -2))
        r_run, c_part = run_lab.ravel()[r], parts.ravel()[c]
        hit = (r_run >= 0) & (c_part != -1)
        out: Dict[int, set] = {}
        for a, b in zip(r_run[hit].tolist(), c_part[hit].tolist()):
            out.setdefault(a, set()).add(b)
        return out
    joins = joins_of(part)
    if inside is not None:
        out_of_band = inside & ~band
        r, c = _mutual_moves(wf, runs | levels | out_of_band)
        r, c = r[out_of_band.ravel()[c]], None
        leaving = set(run_lab.ravel()[r][run_lab.ravel()[r] >= 0].tolist())
        landing = {b for a in leaving for b in joins.get(a, ()) if b >= 0}
        landing |= set(np.where(levels.ravel()[r], flat.ravel()[r], -1).tolist()) - {-1}
        own = set()
        for room in rooms:
            inroom = part[:, np.asarray(room, bool)]
            vals, n = np.unique(inroom[inroom != -1], return_counts=True)
            if len(vals):
                own.add(int(vals[int(np.argmax(n))]))
        drop = sorted(landing - own)
        if drop:
            levels &= ~np.isin(flat, drop)
            part = np.where(levels, flat, np.where(window, -2, -1))
            joins = joins_of(part)
    keep = [a for a, b in joins.items() if len(b) >= 2]
    return levels | (np.isin(run_lab, keep) & runs)


def _mutual_moves(wf, mask: np.ndarray, flat_m: Optional[float] = None):
    """(from, to) flat indices of the field's eight neighbour moves between nodes of ``mask`` that the body can also
    make back (``flat_m``: only moves rising or falling at most that)."""
    from scipy.sparse import coo_matrix
    K, ny, nx = mask.shape
    size = K * ny * nx
    rows, cols = [], []
    for (di, dj), mv in wf.moves.items():
        if abs(di) > 1 or abs(dj) > 1:
            continue                                    # a knight move is two neighbour moves
        k, j, i = np.nonzero((mv >= 0) & mask)
        t = mv[k, j, i].astype(np.int64)
        ok = mask[t, j + dj, i + di]
        if flat_m is not None:
            with np.errstate(invalid="ignore"):
                ok &= np.abs(wf.level[t, j + dj, i + di] - wf.level[k, j, i]) <= flat_m
        rows.append(((k * ny + j) * nx + i)[ok])
        cols.append(((t * ny + (j + dj)) * nx + (i + di))[ok])
    r = np.concatenate(rows) if rows else np.zeros(0, np.int64)
    c = np.concatenate(cols) if cols else np.zeros(0, np.int64)
    a = coo_matrix((np.ones(len(r), np.int8), (r, c)), shape=(size, size)).tocsr()
    both = a.multiply(a.T).tocoo()                      # a move counts only where the body can come back
    return both.row.astype(np.int64), both.col.astype(np.int64)


def components(wf, mask: np.ndarray, flat_m: Optional[float] = None) -> np.ndarray:
    """Labels (K, ny, nx) of the nodes in ``mask`` joined by the field's eight neighbour moves both ways (``flat_m``:
    only moves rising or falling at most that); -1 outside the mask; labels 0.. in no particular order (``derive``
    orders them)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    K, ny, nx = mask.shape
    size = K * ny * nx
    r, c = _mutual_moves(wf, mask, flat_m)
    both = coo_matrix((np.ones(len(r), np.int8), (r, c)), shape=(size, size)).tocsr()
    _, lab = connected_components(both, directed=False)
    lab = lab.reshape(K, ny, nx)
    return np.where(mask, lab, -1)


# ----- 4: thinning ----------------------------------------------------------------------------------------------------
def thin(mask: np.ndarray) -> np.ndarray:
    """Zhang-Suen thinning of a 2-D boolean image, run until nothing changes (rule step 4)."""
    img = np.pad(np.asarray(mask, bool), 1).astype(np.uint8)
    while True:
        changed = False
        for step in (0, 1):
            p2, p3, p4 = img[:-2, 1:-1], img[:-2, 2:], img[1:-1, 2:]
            p5, p6, p7 = img[2:, 2:], img[2:, 1:-1], img[2:, :-2]
            p8, p9 = img[1:-1, :-2], img[:-2, :-2]
            seq = (p2, p3, p4, p5, p6, p7, p8, p9, p2)
            b = sum(x.astype(np.int16) for x in seq[:-1])
            a = sum(((seq[k] == 0) & (seq[k + 1] == 1)).astype(np.int16) for k in range(8))
            if step == 0:
                c1, c2 = p2 * p4 * p6, p4 * p6 * p8
            else:
                c1, c2 = p2 * p4 * p8, p2 * p6 * p8
            core = img[1:-1, 1:-1]
            delete = (core == 1) & (b >= 2) & (b <= 6) & (a == 1) & (c1 == 0) & (c2 == 0)
            if delete.any():
                core[delete] = 0
                changed = True
        if not changed:
            return img[1:-1, 1:-1].astype(bool)


def fill_small_holes(mask: np.ndarray, cell_m: float) -> np.ndarray:
    """The mask with every hole (a region outside it that the mask encloses, 8-connected walls) under
    ``HOLE_FILL_M2`` filled (rule step 4)."""
    from scipy.ndimage import binary_fill_holes, label
    holes = binary_fill_holes(mask) & ~mask
    if not holes.any():
        return mask
    lab, n = label(holes)
    size = np.bincount(lab.ravel(), minlength=n + 1) * cell_m * cell_m
    small = size < HOLE_FILL_M2
    small[0] = False
    return mask | small[lab]


# ----- 5: the pixel graph -------------------------------------------------------------------------------------------
_SIDES = ((0, 1), (0, -1), (1, 0), (-1, 0))
_DIAGS = ((1, 1), (1, -1), (-1, 1), (-1, -1))


def _neighbours(skel: np.ndarray) -> Dict[Tuple[int, int], List[Tuple[int, int]]]:
    """Each skeleton cell's neighbours: the side cells, and a diagonal cell only where neither side cell between the
    two is a skeleton cell (a staircase is one line, not a chain of triangles)."""
    ny, nx = skel.shape

    def on(j, i):
        return 0 <= j < ny and 0 <= i < nx and bool(skel[j, i])
    out = {}
    for j, i in zip(*np.nonzero(skel)):
        j, i = int(j), int(i)
        nb = [(j + dj, i + di) for dj, di in _SIDES if on(j + dj, i + di)]
        nb += [(j + dj, i + di) for dj, di in _DIAGS
               if on(j + dj, i + di) and not on(j + dj, i) and not on(j, i + di)]
        out[(j, i)] = sorted(nb)
    return out


def pixel_graph(skel: np.ndarray):
    """(nodes {node: {"cell", "kind"}}, edges [{"u", "v", "cells"}]) of a skeleton (rule step 4); ``cells`` run from
    the u node's cell to the v node's cell (rule step 5)."""
    nb = _neighbours(skel)
    deg = {p: len(q) for p, q in nb.items()}
    # junction clusters: touching cells of degree 3 or more are one node
    cluster: Dict[Tuple[int, int], int] = {}
    clusters: List[List[Tuple[int, int]]] = []
    for p in sorted(nb):
        if deg[p] < 3 or p in cluster:
            continue
        stack, members = [p], []
        cluster[p] = len(clusters)
        while stack:
            q = stack.pop()
            members.append(q)
            for r in nb[q]:
                if deg[r] >= 3 and r not in cluster:
                    cluster[r] = len(clusters)
                    stack.append(r)
        clusters.append(sorted(members))
    nodes: Dict[int, dict] = {}
    node_of: Dict[Tuple[int, int], int] = {}
    for c, members in enumerate(clusters):
        cj = sum(m[0] for m in members) / len(members)
        ci = sum(m[1] for m in members) / len(members)
        cell = min(members, key=lambda m: ((m[0] - cj) ** 2 + (m[1] - ci) ** 2, m))
        nodes[len(nodes)] = {"cell": cell, "kind": "junction"}
        for m in members:
            node_of[m] = len(nodes) - 1
    for p in sorted(nb):
        if deg[p] <= 1:
            nodes[len(nodes)] = {"cell": p, "kind": "dead_end" if deg[p] == 1 else "isolated"}
            node_of[p] = len(nodes) - 1
    edges, used = [], set()
    for p in sorted(node_of):
        for q in nb[p]:
            if (p, q) in used or (q in node_of and node_of[q] == node_of[p]):
                continue
            chain, prev, cur = [p, q], p, q
            used.add((p, q))
            while cur not in node_of:
                nxt = [r for r in nb[cur] if r != prev]
                if not nxt:
                    break
                prev, cur = cur, nxt[0]
                chain.append(cur)
            used.add((chain[-1], chain[-2]))
            u, v = node_of[p], node_of.get(chain[-1])
            if v is None:
                continue
            cells = chain
            if nodes[u]["cell"] != cells[0]:
                cells = [nodes[u]["cell"]] + cells
            if nodes[v]["cell"] != cells[-1]:
                cells = cells + [nodes[v]["cell"]]
            edges.append({"u": u, "v": v, "cells": cells})
    seen = {c for e in edges for c in e["cells"]} | set(node_of)
    for p in sorted(nb):                               # rings with no node: cut at two waypoints
        if p in seen:
            continue
        ring, prev, cur = [p], None, p
        while True:
            nxt = [r for r in nb[cur] if r != prev and (r == p or r not in ring)]
            if not nxt:
                break
            prev, cur = cur, nxt[0]
            if cur == p:
                break
            ring.append(cur)
        seen.update(ring)
        if len(ring) < 4:
            continue
        half = len(ring) // 2
        a, b = len(nodes), len(nodes) + 1
        nodes[a] = {"cell": ring[0], "kind": "waypoint"}
        nodes[b] = {"cell": ring[half], "kind": "waypoint"}
        edges.append({"u": a, "v": b, "cells": ring[:half + 1]})
        edges.append({"u": b, "v": a, "cells": ring[half:] + [ring[0]]})
    return nodes, edges


# ----- 6: pruning ---------------------------------------------------------------------------------------------------
def _cells_length(cells, cell_m: float) -> float:
    return math.fsum(math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(cells[:-1], cells[1:])) * cell_m


def _degrees(nodes, edges) -> Dict[int, int]:
    deg = {n: 0 for n in nodes}
    for e in edges:
        deg[e["u"]] += 1
        deg[e["v"]] += 1
    return deg


def _merge(nodes, edges) -> None:
    """Merge away every node left with exactly two edge ends of two different edges (not a ring's only node)."""
    while True:
        deg = _degrees(nodes, edges)
        two = [n for n in sorted(nodes) if deg[n] == 2]
        done = True
        for n in two:
            ends = [e for e in edges if n in (e["u"], e["v"])]
            if len(ends) != 2 or ends[0] is ends[1]:
                continue
            a, b = ends
            ca = a["cells"] if a["v"] == n else a["cells"][::-1]          # ends at n
            cb = b["cells"] if b["u"] == n else b["cells"][::-1]          # starts at n
            u = a["u"] if a["v"] == n else a["v"]
            v = b["v"] if b["u"] == n else b["u"]
            if u == v:                                  # a ring keeps its two waypoints (no self-loop)
                continue
            edges.remove(a)
            edges.remove(b)
            edges.append({"u": u, "v": v, "cells": ca + cb[1:]})
            del nodes[n]
            done = False
            break
        if done:
            return


def prune(nodes, edges, clearance: np.ndarray, cell_m: float, slack_m: float) -> int:
    """Remove the corner branches (rule step 6); returns how many were removed."""
    removed = 0
    _merge(nodes, edges)
    while True:
        deg = _degrees(nodes, edges)
        cand = []
        for e in edges:
            if e["u"] == e["v"]:
                continue
            for end, other in ((e["u"], e["v"]), (e["v"], e["u"])):
                if deg[end] == 1 and deg[other] >= 3:
                    c_junction = float(clearance[nodes[other]["cell"]])
                    c_end = float(clearance[nodes[end]["cell"]])
                    waist = min(float(clearance[c]) for c in e["cells"])
                    if (_cells_length(e["cells"], cell_m) <= CORNER_RATIO * c_junction + slack_m
                            and c_end <= END_RATIO * c_junction and c_end <= waist + WAIST_CELLS * cell_m):
                        cand.append(e)
                    break
        if cand and len(cand) >= len(edges):            # the component's last edge stays: the longest
            keep = max(cand, key=lambda e: (_cells_length(e["cells"], cell_m), -edges.index(e)))
            cand = [e for e in cand if e is not keep]
        if not cand:
            break
        for e in cand:
            edges.remove(e)
            removed += 1
        for n in [n for n, d in _degrees(nodes, edges).items() if d == 0]:
            del nodes[n]
        _merge(nodes, edges)
    return removed


# ----- 7, 8, 9: on the walkable space, coordinates, waypoints -------------------------------------------------------
def simplify(pts: Sequence[Tuple[float, float]], tol: float) -> List[Tuple[float, float]]:
    """Douglas-Peucker: the polyline's points kept where dropping them would move it by more than ``tol``."""
    pts = list(pts)
    if len(pts) <= 2:
        return pts
    keep = [False] * len(pts)
    keep[0] = keep[-1] = True
    stack = [(0, len(pts) - 1)]
    while stack:
        a, b = stack.pop()
        (x0, y0), (x1, y1) = pts[a], pts[b]
        dx, dy = x1 - x0, y1 - y0
        seg = math.hypot(dx, dy)
        best, k = -1.0, None
        for m in range(a + 1, b):
            x, y = pts[m]
            d = (abs(dy * (x - x0) - dx * (y - y0)) / seg) if seg > 0 else math.hypot(x - x0, y - y0)
            if d > best:
                best, k = d, m
        if k is not None and best > tol:
            keep[k] = True
            stack += [(a, k), (k, b)]
    return [p for p, kept in zip(pts, keep) if kept]


def split_polyline(pts, spacing: float) -> List[List[Tuple[float, float]]]:
    """A polyline cut into the fewest equal pieces (by length) no longer than ``spacing`` (rule step 7)."""
    total = polyline_length(pts)
    n = max(1, int(math.ceil(total / spacing - 1e-9)))
    if n == 1:
        return [list(pts)]
    cuts = [total * k / n for k in range(1, n)]
    out, cur, s, k = [], [tuple(pts[0])], 0.0, 0
    for a, b in zip(pts[:-1], pts[1:]):
        seg = math.dist(a, b)
        while k < len(cuts) and s + seg >= cuts[k] - 1e-12:
            t = 0.0 if seg == 0 else (cuts[k] - s) / seg
            q = (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
            if math.dist(q, cur[-1]) > 0:
                cur.append(q)
            out.append(cur)
            cur = [q]
            k += 1
        if math.dist(tuple(b), cur[-1]) > 0:
            cur.append(tuple(b))
        s += seg
    out.append(cur)
    return out


# Every sum of floats whose result a pinned file holds (G*, the manifest's gstar record) is math.fsum, exactly
# rounded: Python 3.12 made the built-in sum() of floats compensated, 3.11 and older add left to right, and the two
# differ in the last bits, which a rounding can flip (G*'s components_left_out_m2 differed by 0.001 between 3.11 and
# 3.13). A left-to-right += loop is the same on every interpreter.
def left_out_m2(areas) -> float:
    """The floor area of the components left out (G* ``provenance.components_left_out_m2``, before rounding)."""
    return math.fsum(areas)


def polyline_length(pts) -> float:
    return math.fsum(math.dist(a, b) for a, b in zip(pts[:-1], pts[1:]))


def onto_mask(nodes, edges, mask: np.ndarray) -> int:
    """Rule step 7: every node moved to the mask's nearest cell where the thinning put it off the mask, and every edge's
    run through cells off the mask replaced by the shortest way round on the mask (its 8 neighbours: the field's moves
    joined the component's cells, a diagonal one included); returns how many cells were off the mask."""
    from scipy.ndimage import distance_transform_edt
    off = ~mask
    if not off.any():
        return 0
    _, (nj, ni) = distance_transform_edt(off, return_indices=True)
    moved = 0
    for d in nodes.values():
        c = d["cell"]
        if off[c]:
            d["cell"] = (int(nj[c]), int(ni[c]))
            moved += 1
    for e in edges:
        cells = [nodes[e["u"]]["cell"], *e["cells"][1:-1], nodes[e["v"]]["cell"]]
        out = [cells[0]]
        for c in cells[1:]:
            if off[c]:
                moved += 1
                continue
            if max(abs(c[0] - out[-1][0]), abs(c[1] - out[-1][1])) > 1:
                out += _way_round(mask, out[-1], c)[1:]
            elif c != out[-1]:
                out.append(c)
        e["cells"] = out
    return moved


def join_coincident(nodes, edges) -> int:
    """Rule step 7's end: two nodes moved onto one cell are one node. An edge joining two different nodes on one cell
    (two junctions of a filled hole both moved to its nearest cell: an edge of no length, which no route can read) is
    removed and its second node joined into its first (its other edges now end there); returns how many were joined.
    A ring's self-edge is kept."""
    joined = 0
    while True:
        e = next((e for e in edges if e["u"] != e["v"] and nodes[e["u"]]["cell"] == nodes[e["v"]]["cell"]), None)
        if e is None:
            return joined
        u, v = e["u"], e["v"]
        edges.remove(e)
        for f in edges:
            if f["u"] == v:
                f["u"] = u
            if f["v"] == v:
                f["v"] = u
        del nodes[v]
        joined += 1


def _way_round(mask: np.ndarray, a, b) -> List[Tuple[int, int]]:
    """The shortest way on the mask from cell ``a`` to cell ``b`` (Dijkstra, 8 neighbours), in a window round the two
    grown until it holds one."""
    import heapq
    ny, nx = mask.shape
    pad = 20
    while True:
        j0, j1 = max(0, min(a[0], b[0]) - pad), min(ny, max(a[0], b[0]) + pad + 1)
        i0, i1 = max(0, min(a[1], b[1]) - pad), min(nx, max(a[1], b[1]) + pad + 1)
        dist, prev, heap = {a: 0.0}, {}, [(0.0, a)]
        while heap:
            d, c = heapq.heappop(heap)
            if c == b:
                path = [b]
                while path[-1] != a:
                    path.append(prev[path[-1]])
                return path[::-1]
            if d > dist[c]:
                continue
            for dj in (-1, 0, 1):
                for di in (-1, 0, 1):
                    q = (c[0] + dj, c[1] + di)
                    if (dj or di) and j0 <= q[0] < j1 and i0 <= q[1] < i1 and mask[q]:
                        nd = d + math.hypot(dj, di)
                        if nd < dist.get(q, math.inf):
                            dist[q], prev[q] = nd, c
                            heapq.heappush(heap, (nd, q))
        if j0 == 0 and i0 == 0 and j1 == ny and i1 == nx:
            raise GstarError(f"no way on the component from cell {a} to cell {b}")
        pad *= 4


SHARED_TOL_M = 1e-6          # two first pieces on one ray from a node within this, sharing more: one walkway twice


def _ends(edges, n):
    """Each end of an edge at node ``n`` as (edge, "u" or "v"), a ring's two ends both."""
    out = []
    for e in edges:
        if e["u"] == n:
            out.append((e, "u"))
        if e["v"] == n:
            out.append((e, "v"))
    return out


def _outward(e, side):
    """Edge ``e``'s polyline read from its ``side`` node outward."""
    return list(e["polyline"]) if side == "u" else list(e["polyline"])[::-1]


def _set_outward(e, side, pts) -> None:
    e["polyline"] = list(pts) if side == "u" else list(pts)[::-1]


def _shared(p, a, b) -> float:
    """The length the first pieces p->a and p->b share when they lie on one ray from p (each end within
    ``SHARED_TOL_M`` of the other's line, the same way out), else 0."""
    da, db = (a[0] - p[0], a[1] - p[1]), (b[0] - p[0], b[1] - p[1])
    la, lb = math.hypot(*da), math.hypot(*db)
    if la <= SHARED_TOL_M or lb <= SHARED_TOL_M:
        return 0.0
    cross = da[0] * db[1] - da[1] * db[0]
    if abs(cross) / la > SHARED_TOL_M or abs(cross) / lb > SHARED_TOL_M or da[0] * db[0] + da[1] * db[1] <= 0:
        return 0.0
    return min(la, lb)


def _merge_at(nodes, edges, x) -> bool:
    """Merge node ``x`` away when it holds exactly two ends of two different edges whose other ends differ (rule step
    6's merge, on polylines); returns whether it did."""
    ends = _ends(edges, x)
    if len(ends) != 2 or ends[0][0] is ends[1][0]:
        return False
    (e1, s1), (e2, s2) = ends
    u = e1["v"] if s1 == "u" else e1["u"]
    v = e2["v"] if s2 == "u" else e2["u"]
    if u == v:
        return False
    edges.remove(e1)
    edges.remove(e2)
    edges.append({"u": u, "v": v, "cells": [], "polyline": _outward(e1, s1)[::-1] + _outward(e2, s2)[1:]})
    del nodes[x]
    return True


def part_shared_starts(nodes, edges, xy, cell_of) -> int:
    """Rule step 8's end: where two edges leave a node along one ray (a junction's cluster of cells is one node, and
    ``pixel_graph`` joins each edge to the node's cell, so two edges leaving one other cell of the cluster both begin
    with the step from the node to it), the stretch they share becomes an edge of its own, from the node to where
    they part (the nearer of their first points: a cell's centre), and a node it leaves with two edges is merged away;
    an edge it leaves with no length joins its two nodes. So no walkway is counted twice (the start check refuses a G*
    whose walkways overlap), and a G* with no such node is unchanged. Returns how many stretches were split off."""
    split = 0
    while True:
        hit = None
        for n in sorted(nodes):
            p = xy(nodes[n]["cell"])
            ends = _ends(edges, n)
            for i in range(len(ends)):
                for j in range(i + 1, len(ends)):
                    if ends[i][0] is ends[j][0]:            # a ring's own two ends: never one walkway twice here
                        continue
                    a, b = _outward(*ends[i]), _outward(*ends[j])
                    if len(a) > 1 and len(b) > 1 and _shared(p, a[1], b[1]) > SHARED_TOL_M:
                        hit = (n, ends[i], ends[j])
                        break
                if hit:
                    break
            if hit:
                break
        if hit is None:
            return split
        n, (ea, sa), (eb, sb) = hit
        p = xy(nodes[n]["cell"])
        pa, pb = _outward(ea, sa), _outward(eb, sb)
        q = pa[1] if math.dist(p, pa[1]) <= math.dist(p, pb[1]) else pb[1]
        m = max(nodes) + 1
        nodes[m] = {"cell": cell_of(q), "kind": "junction"}
        q = xy(nodes[m]["cell"])
        for e, side, pts in ((ea, sa, pa), (eb, sb, pb)):
            _set_outward(e, side, pts[1:] if math.dist(pts[1], q) <= SHARED_TOL_M else [q] + pts[1:])
            e[side] = m
        edges.append({"u": n, "v": m, "cells": [], "polyline": [p, q]})
        split += 1
        for e in [e for e in edges if e["u"] != e["v"] and len(e["polyline"]) < 2]:
            keep, gone = (e["u"], e["v"]) if e["u"] == m else (e["v"], e["u"])
            edges.remove(e)
            for f in edges:
                f["u"] = keep if f["u"] == gone else f["u"]
                f["v"] = keep if f["v"] == gone else f["v"]
            del nodes[gone]
        for x in (n, m):
            if x in nodes:
                _merge_at(nodes, edges, x)


def graph_of_mask(mask: np.ndarray, x0: float, y0: float, cell_m: float, slack_m: float):
    """(nodes, edges, removed) of one component's cells (``mask`` [j, i], cell (i, j) centred at x0 + (i + 1/2) c,
    y0 + (j + 1/2) c): rule steps 4 to 9, positions in world metres; edges as {"u", "v", "polyline", "length_m"};
    every node's ``cell`` is a cell of the mask."""
    from scipy.ndimage import distance_transform_edt
    clearance = distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1] * cell_m
    nodes, edges = pixel_graph(thin(fill_small_holes(mask, cell_m)))
    nodes = {n: d for n, d in nodes.items() if d["kind"] != "isolated" or not edges}
    removed = prune(nodes, edges, clearance, cell_m, slack_m)
    onto_mask(nodes, edges, mask)
    join_coincident(nodes, edges)

    def xy(c):
        return (x0 + (c[1] + 0.5) * cell_m, y0 + (c[0] + 0.5) * cell_m)

    def cell_of(q):
        return (min(mask.shape[0] - 1, max(0, int(math.floor((q[1] - y0) / cell_m)))),
                min(mask.shape[1] - 1, max(0, int(math.floor((q[0] - x0) / cell_m)))))
    near = distance_transform_edt(~mask, return_indices=True)[1] if (~mask).any() else None
    for e in edges:
        e["polyline"] = simplify([xy(c) for c in e["cells"]], SIMPLIFY_CELLS * cell_m)
    part_shared_starts(nodes, edges, xy, cell_of)
    deg = _degrees(nodes, edges)
    out_edges, extra = [], {}
    nxt = max(nodes, default=-1) + 1
    for e in edges:
        pl = e["polyline"]
        pieces = split_polyline(pl, WAYPOINT_SPACING_M)
        ends = [e["u"]]
        for k in range(len(pieces) - 1):
            q = pieces[k][-1]
            c = cell_of(q)
            if not mask[c]:                              # a cut off the cells: the waypoint moves to the nearest
                c = (int(near[0][c]), int(near[1][c]))
                q = xy(c)
                pieces[k] = pieces[k][:-1] + [q]
                pieces[k + 1] = [q] + pieces[k + 1][1:]
            extra[nxt] = {"xy": q, "cell": c, "kind": "waypoint", "clearance_m": float(clearance[c])}
            ends.append(nxt)
            nxt += 1
        ends.append(e["v"])
        for a, b, piece in zip(ends[:-1], ends[1:], pieces):
            out_edges.append({"u": a, "v": b, "polyline": piece, "length_m": polyline_length(piece)})
    out_nodes = {}
    for n, d in nodes.items():
        kind = d["kind"] if d["kind"] == "waypoint" and deg[n] == 2 else (
            "dead_end" if deg[n] <= 1 else "junction" if deg[n] >= 3 else "waypoint")
        out_nodes[n] = {"xy": xy(d["cell"]), "cell": d["cell"], "kind": kind,
                        "clearance_m": float(clearance[d["cell"]])}
    out_nodes.update(extra)
    return out_nodes, out_edges, removed


# ----- the whole rule -----------------------------------------------------------------------------------------------
def _r(v, nd=4):
    return round(float(v), nd)


def derive(wf, elevation_m: float, cut_plane_z_m: float, footprint: Optional[np.ndarray] = None,
           rooms: Sequence[np.ndarray] = (), out: Optional[dict] = None) -> dict:
    """G* of a floor from its walkable field (module docstring): the gt_graph.json document (``nodes``, ``edges``,
    ``destinations`` empty: the area family adds its places; ``node_levels``: each node's standing height), with
    ``components`` and ``provenance``. ``footprint``: the building's (ny, nx) mask of the field's grid (None: all);
    ``rooms``: the places the plan draws, as (ny, nx) masks (``reached_levels``); ``out``: given, receives the
    floor's nodes as ``floor``."""
    floor = floor_nodes(wf, elevation_m, cut_plane_z_m, footprint, rooms)
    if out is not None:
        out["floor"] = floor                            # the floor's nodes, for the area family's places
    bottom, top = floor_window(wf, wf.standable if footprint is None else wf.standable & np.asarray(footprint)[None],
                               elevation_m, cut_plane_z_m)
    lab = components(wf, floor)
    g = wf.grid
    cell = g.cell_m
    ids, counts = np.unique(lab[lab >= 0], return_counts=True)
    first = {int(c): int(np.flatnonzero((lab == c).any(axis=0).ravel())[0]) for c in ids}
    order = sorted(((int(n) * cell * cell, int(c)) for c, n in zip(ids, counts)),
                   key=lambda t: (-t[0], first[t[1]]))
    kept = [c for a, c in order if a >= MIN_COMPONENT_M2]
    dropped = [a for a, c in order if a < MIN_COMPONENT_M2]
    if not kept:
        raise GstarError(f"no floor component holds {MIN_COMPONENT_M2} m2 or more")
    slack = 2.0 * float(wf.body.reach_m)
    all_nodes, all_edges, comps, levels = [], [], [], {}
    for k, c in enumerate(kept):
        m3 = lab == c
        m2 = m3.any(axis=0)
        jj, ii = np.nonzero(m2)
        j0, j1, i0, i1 = int(jj.min()), int(jj.max()) + 1, int(ii.min()), int(ii.max()) + 1
        sub = m2[j0:j1, i0:i1]
        with np.errstate(all="ignore"):
            low = np.min(np.where(m3[:, j0:j1, i0:i1], wf.level[:, j0:j1, i0:i1], np.inf), axis=0)
        nodes, edges, removed = graph_of_mask(sub, g.x0 + i0 * cell, g.y0 + j0 * cell, cell, slack)
        area = _r(float(m2.sum()) * cell * cell, 3)
        stacked = int((m3.sum(axis=0) > 1).sum())
        if not edges:
            comps.append({"component": k, "area_m2": area, "nodes": 0, "edges": 0, "length_m": 0.0,
                          "pruned_branches": removed, "stacked_cells": stacked,
                          "left_out": "its skeleton has no edge"})
            continue
        keyed = sorted(nodes, key=lambda n: (_r(nodes[n]["xy"][0]), _r(nodes[n]["xy"][1])))
        name = {}
        for n in keyed:
            name[n] = f"n{len(all_nodes)}"
            d = nodes[n]
            all_nodes.append({"id": name[n], "x": _r(d["xy"][0]), "y": _r(d["xy"][1]), "kind": d["kind"],
                              "component": k, "names": [], "clearance_m": _r(d["clearance_m"], 3)})
            levels[name[n]] = _r(low[d["cell"]])
        rank = {name[n]: i for i, n in enumerate(keyed)}
        es = []
        for e in edges:
            u, v = name[e["u"]], name[e["v"]]
            pl = [[_r(x), _r(y)] for x, y in e["polyline"]]
            if (rank[v], pl[::-1]) < (rank[u], pl):
                u, v, pl = v, u, pl[::-1]
            es.append((rank[u], rank[v], polyline_length(pl), pl, u, v))
        es.sort(key=lambda t: (t[0], t[1], t[2], t[3]))
        for ru, rv, length, pl, u, v in es:
            all_edges.append({"id": f"e{len(all_edges)}", "u": u, "v": v, "kind": "walkway",
                              "length_m": _r(length), "polyline": pl})
        comps.append({"component": k, "area_m2": area, "nodes": len(keyed), "edges": len(es),
                      "length_m": _r(math.fsum(t[2] for t in es), 3), "pruned_branches": removed,
                      "stacked_cells": stacked, "stacked": bool(stacked)})
    if not all_edges:
        raise GstarError("no floor component's skeleton has an edge")
    return {"world_frame": "isaac", "nodes": all_nodes, "edges": all_edges, "destinations": [],
            "node_levels": levels, "generator": GENERATOR, "rule": RULE, "components": comps,
            "provenance": {"elevation_m": _r(elevation_m), "cut_plane_z_m": _r(cut_plane_z_m),
                           "floor_window_m": [_r(bottom), _r(top)], "band_m": [_r(v) for v in band(wf, elevation_m, cut_plane_z_m)], "footprint": footprint is not None,
                           "cell_m": cell, "slack_m": _r(slack), "min_component_m2": MIN_COMPONENT_M2,
                           "floor_nodes": int(floor.sum()), "components_left_out": len(dropped),
                           "components_left_out_m2": _r(left_out_m2(dropped), 3),
                           "field": {k: wf.provenance[k] for k in FIELD_KEYS if k in wf.provenance}}}


def summary(gstar: dict) -> dict:
    """What a manifest and a check show of a G*: its nodes, edges, total length and components."""
    comps = [c for c in gstar.get("components") or [] if c.get("edges")]
    return {"nodes": len(gstar["nodes"]), "edges": len(gstar["edges"]),
            "length_m": round(math.fsum(e["length_m"] for e in gstar["edges"]), 2), "components": len(comps),
            "largest_component_m2": max((c["area_m2"] for c in comps), default=0.0),
            "components_left_out": (gstar.get("provenance") or {}).get("components_left_out"),
            "stacked_components": sum(1 for c in comps if c.get("stacked"))}


__all__ = ["GENERATOR", "GstarError", "MIN_COMPONENT_M2", "RULE", "components", "derive", "floor_nodes",
           "floor_window", "graph_of_mask", "onto_mask", "part_shared_starts", "pixel_graph", "prune", "simplify",
           "summary", "thin"]
