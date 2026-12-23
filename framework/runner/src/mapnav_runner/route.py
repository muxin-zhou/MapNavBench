"""``./mapnav route``: a route's profile, from its rows (one per map level of its area) and its area's manifest (owner
decision O48); it writes nothing and has no file of its own. An area of any family (``area_families``: a MapLadder
area's five levels from the MapLadder dataset, a BIM area's one level, its design plan, from the corpus's archive) is
read through its family: its manifest, its dataset as shown, each map's source, its levels.

    ./mapnav route area_mlC-dev-0003 [--json] [--machine PROFILE]

A route is a MapLadder episode slot, ``area_<A>-<split>-<NNNN>`` (its rows' ``ladder_episode``): one episode row per map
level, ``area_<A>-L<k>-<split>-<NNNN>``, the rows equal but for their level's own fields, read and checked as the
ladder reads them (``ladder.route_rows``). Its profile: the area and its dataset pin (MapLadder's version, the Hub tag,
the dataset's area and config); each level's row and its map with its pin (the manifest's, ``ladder.route_maps``) and
the Hub's file a prepare downloads it from (``areas.hub_path``); the start, the goal (its name on each level's map), the
request, the frozen length L* and the seed (``ladder.route_facts``); the success zones (the scorer config's,
``mapnav_eval.score.success_zones``: the headline zone and the further columns) and the walk cap
(``mapnav_eval.run_config.walk_cap_m``, never told to the method); the ladder's rungs (``ladder.RUNGS``: none, the
blank map on the ``ladder.BLANK_LEVEL`` row, then L0 to L4); and whether the area is prepared on this machine.

The rows live in the area's store (the truth reader's, the command's machine profile: ``areas.use_machine``). Where the
area is not prepared the profile gives what the manifest and the scorer config tell and names the commands that
prepare it (exit 0); where it is prepared but its rows cannot be read (not drawn, or not as pinned) it says why (exit
1). A route of the test split, whether its id names that split or its area's manifest does, is refused in one line
before anything of its area is read but its manifest (exit 2): the test areas stay untouched until the runs (owner
decisions O24, O30).
"""
from __future__ import annotations

import json

COMMAND = "route"


def add_parser(sub) -> None:
    p = sub.add_parser(COMMAND)
    p.add_argument("route", metavar="area_<A>-<split>-<NNNN>")
    p.add_argument("--json", action="store_true")
    p.add_argument("--machine")


def refused_test_split(route: str) -> str:
    return (f"route {route} is of the test split: the test areas stay untouched until the runs (owner decisions O24, "
            "O30)")


def profile(route: str, machine=None, *, row_of=None) -> dict:
    """A route's profile (module docstring); ValueError (``areas.AreaRefused`` among them) for a route it refuses: a
    route whose id names the test split, or whose area's manifest does. ``row_of(episode id)`` gives an episode row
    (default the truth reader's)."""
    from mapnav_eval.run_config import WALK_CAP_RULE, row_walk_cap
    from mapnav_eval.score import SuccessZonesError, success_zones
    from . import areas, ladder
    from .area_families import FAMILIES, family_of
    area, split, _ = ladder.route_parts(route)
    if split == "test":
        raise ValueError(refused_test_split(route))
    fam = family_of(area) or FAMILIES["mapladder"]          # an id no family holds: MapLadder's refusal names it
    manifest = fam.manifest(area)
    if manifest["split"] == "test":
        raise ValueError(refused_test_split(route))
    dataset = fam.dataset(manifest)
    levels = ladder.route_levels(route)
    maps = ladder.route_maps(area, manifest, levels)
    try:
        zones = success_zones(f"area_{area}")
    except SuccessZonesError:
        zones = None
    if fam.NAME == "mapladder":
        try:
            store, prepared, missing = str(areas.prepared_root(area, machine)), True, None
        except areas.AreaRefused as exc:
            store, prepared, missing = None, False, str(exc)
    else:
        from . import bim_areas
        folder = bim_areas.root(area, machine, manifest)
        prepared = (folder / bim_areas.RECORD).is_file()
        store, missing = (str(folder), None) if prepared else (
            None, f"area {area} is not prepared on this machine ({folder}): ./mapnav area prepare {area}")
    rows = None
    if prepared:
        try:
            rows = ladder.route_rows(route, row_of)
        except ValueError as exc:
            missing = str(exc)
    facts = {} if rows is None else ladder.route_facts(rows)
    names = facts.get("goal_names") or {}
    length = facts.get("ref_length_m")
    cap, cap_rule = (None, WALK_CAP_RULE) if length is None else row_walk_cap(rows[ladder.BLANK_LEVEL])
    return {"route": route, "area": area, "split": manifest["split"], "dataset": dataset,
            "prepared": prepared, "store": store, "rows_missing": missing,
            "rows": {level: {"episode_id": ladder.rung_episode(route, level), "goal_name": names.get(level),
                             "map": {**maps[level], "hub": fam.map_source(manifest, maps[level]["file"])}}
                     for level in levels},
            **{k: facts.get(k) for k in ("start", "goal", "request", "ref_length_m", "seed")},
            "request_source": None if rows is None else rows[ladder.BLANK_LEVEL].get("request_source"),
            "walk_cap_m": cap, "walk_cap_rule": cap_rule,
            "success_zones": zones, "rungs": ["none", *levels], "blank_level": ladder.BLANK_LEVEL}


def print_profile(doc: dict, out=print) -> None:
    d, zones = doc["dataset"], doc["success_zones"]
    out(f"route {doc['route']}: area {doc['area']} ({'a development' if doc['split'] == 'dev' else 'a test'} area), "
        f"{d['name']} {d['version']} (Hub tag {d['hub_tag']}), its area {d['area']} (config {d['config']})")
    if not doc["prepared"]:
        out(f"  on this machine: not prepared ({doc['rows_missing']}); its rows (the start, goal, request, L* and seed) "
            f"live in its store, drawn there by ./mapnav area draw {doc['area']} once it is prepared")
    else:
        out(f"  on this machine: prepared in {doc['store']}"
            + (f"; its rows cannot be read: {doc['rows_missing']}" if doc["rows_missing"] else ""))
    for level, row in doc["rows"].items():
        m = row["map"]
        out(f"  {level} {row['episode_id']}: {m['file']} sha256 {m['sha256'][:16]} (the Hub's {m['hub']['path']})"
            + ("" if row["goal_name"] is None else f"; the goal on its map: {row['goal_name']!r}"))
    if doc["start"] is not None:
        s = doc["start"]
        request = (repr(doc["request"]) if doc["request"] is not None else
                   f"none yet ({doc['request_source'] or 'no request sentence'})")
        out(f"  start ({s['x']}, {s['y']}), heading {s['yaw_deg']} deg; goal {doc['goal']}; request {request}")
        out(f"  L* {doc['ref_length_m']} m (the frozen length: SPL divides by it); walk cap {doc['walk_cap_m']} m "
            f"({doc['walk_cap_rule']}, never told to the method); seed {doc['seed']}")
    if zones is None:
        out(f"  success zones: none (the scorer config names no setting for area_{doc['area']}): its runs are refused")
    else:
        out(f"  success zones ({zones['scale']}): a declared arrival within {zones['headline_m']} m of the goal's "
            f"footprint (the headline zone); further columns {zones['middle_m']} m and {zones['outer_m']} m")
    out(f"  rungs: none (the {doc['blank_level']} row with an all-white picture of its map's size), "
        + ", ".join(r for r in doc["rungs"] if r != "none"))


def run(args, machine, out=print) -> int:
    from .areas import AreaRefused
    from .exits import EXIT_FAILED, EXIT_OK, say_refused
    try:
        doc = profile(args.route, machine)
    except (AreaRefused, ValueError) as exc:
        return say_refused(exc)
    if args.json:
        out(json.dumps(doc, indent=2, ensure_ascii=False))
    else:
        print_profile(doc, out)
    return EXIT_FAILED if doc["prepared"] and doc["rows_missing"] else EXIT_OK
