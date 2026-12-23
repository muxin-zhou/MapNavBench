"""``./mapnav ladder``: one route's map-ladder test, its rungs run one after another, only the map (and, for a harness
that reads one, its parse) changing.

    ./mapnav ladder plan --harness H --route ROUTE [--repeats N] [--rungs none,L0,...] [--machine PROFILE]
                         [RUN OPTIONS] [--json]
    ./mapnav ladder run  ... [--log PATH] [--allow-model-calls] [--max-total-usd X] [--count-unknown-usd X]
                             [--wait-gpu SECONDS]

A route is an episode slot of an area of any family (``area_families``; its levels its family's: a BIM area has the one
level L1, so its ladder is ``none`` and ``L1``), ``area_<A>-<split>-<NNNN>`` (its rows' ``ladder_episode``), with one episode row
per map level, ``area_<A>-L<k>-<split>-<NNNN>``. Its rungs are the ladder's conditions (``RUNGS``): ``none``, the
route's ``BLANK_LEVEL`` row with the harness's ``blank_map_option`` (an all-white picture of the map's size in place of
the map, owner decision O40), and L0 to L4, each level's row with its own map. Between two rungs only the map and, for
a harness that reads one, its parse change (owner decisions O38, O40, O70); ``plan`` checks it before anything starts
and refuses otherwise:
- the rows: one per level, each the others' but for the level's own fields (``LEVEL_FIELDS``: its id and level, the
  goal's name on its map, setting K's start pose on its map), so every rung has the same start, goal, request, seed,
  frozen length L* (the same walk cap and SPL) and area;
- the runs: each rung's RunSpec (``./mapnav run``'s, resolved in this process; nothing starts) is the others' but for
  its episode, its run name and, for ``none``, the blank-map option and no map reader option (W7: a blank map sends no
  reading, so the no-map rung runs without the harness's ``reader_option``, ``without_option``; the map rungs share
  one reader), and so is its resolved harness config: the same
  models, efforts and backends, setting, purpose, mode, body, rig, budgets, caps (the cap table's,
  ``mapnav_eval.run_config.table_caps``: its fixed caps and the episode's walk cap, never told to the method) and
  success radius (the headline zone, told to the method: owner decisions R5, O31, O33); the map rungs share one
  config_sha256;
- the maps: each level's map is the area manifest's pinned file, downloaded from the MapLadder dataset on the Hub at
  the manifest's Hub tag (``./mapnav area prepare``, owner decision O48); after each run, its report.json's input map
  is checked against that pin;
- the parses: a harness that reads a parse of the map reads its rung's map's own, from the method's parse cache, in a
  full run (``rung_parse``; the no-map rung reads none, ``Design.reads_map_parse_in``, owner decision O70): the plan
  names each and refuses a map the cache lacks, since a trip never parses and the ladder would stop at that rung; after
  each run, the parse its report.json names (``method_map_parse``) is checked against the plan's (``parse_problem``);
- the code: every rung runs the checkout's one commit (``checkout_code``); a paid ladder runs only on a clean checkout,
  the rule a comparison run is sealed by (``episode.worktree_problem``), and before each rung checks again that the
  checkout is still clean at that commit; after each run, its report.json's ``method_source`` must name that commit
  and its ``config_sha256`` the rung's planned config, a paid ladder's run must say it ran with no local changes
  (``local_changes``: report.json's ``worktree`` and ``method_source.dirty_files``), and the checkout is asked again:
  a run it changed under (``checkout_moved``) is no sample;
- the machine: the plan names the machine its runs run on (``machine_of``: the profile, the experiments folder, the
  simulator the profile names, the method's Python and the CLIs), and every run must have run on the simulator, the
  CLI versions and the model snapshots of the ladder's done runs (``ran_on``).

``plan`` prints the rungs and their commands, the success rule and the start check, the caps, the code, the machine,
each map's provenance and parse and an estimate: the mean cost and wall time of the harness's earlier runs of the same
mode, of the rungs' configs and of their cap table found in the experiments folder (``sweep.earlier_runs``: a run of
another config, or of theirs under another cap table, is left out, and counted) times the runs, and, for a paid ladder,
the worst case, every run at the cap table's cost cap; it writes nothing.

``run`` starts each rung, repeat by repeat in the order of ``RUNGS``, as its own ``./mapnav run`` process (``run
--harness H --episode E --repeat K --name N <run options>``, the blank rung's option last; N in the runner's default
form, ``episode.default_run_name``) and records every attempt in the ladder's log (JSON, ``LOG_SCHEMA``, written whole
and atomically after every change; by default ``<experiments>/ladders/<harness>/<route>-<setting>.json``). A rung's
attempt ends:
- ``done``: its folder is finalized (``run_manifest.verify``) with a scored record that validates, its status none
  of the system's (``SYSTEM_STATUSES``), its input map the pinned one, its parse the plan's, its code the ladder's
  commit, unchanged while it ran, its config the rung's and what it ran on the done runs': a sample, whatever its
  outcome (a success, a failed trip, the method's own class-C failure, which is never re-run: MAINTAINING.md rule 3.16);
  a placement ladder's: PLACEMENT_ONLY_OK;
- ``lost``: the system ended it (``SIMULATOR_FAILED``: its simulator crashed, or hung and the runner killed it, owner
  decision O41; ``PROVIDER_FAILED``, class D) or it ended without a scored record: it counts for no method, is never
  a result and is not run again on its own (owner decision O47): the ladder stops (exit 1) and says why, which time
  the rung is lost and the evidence its folder holds (``evidence``), for the owner to check the cause and decide when
  to start again;
- ``rejected``: its start was rejected (``PLACEMENT_REJECTED``), its input map is not the pinned one, it read another
  parse than the plan's, it ran another commit or config, with local changes (a paid ladder) or on a checkout that
  changed under it, or on another simulator, CLI version or model snapshot than the ladder's done runs: the ladder stops
  (exit 1);
- ``refused`` (exit 2: nothing started; the ladder stops, as every rung would be refused alike), ``busy`` (exit 75:
  the GPU lock held; with ``--wait-gpu`` the ladder waits and retries, otherwise it stops with exit 75) or
  ``interrupted`` (Ctrl-C: never a result either; the ladder stops, exit 130, with what its folder holds).
RESUME: the same command with the same log. A done rung whose folder still checks is skipped; an attempt a killed
ladder left running is read again from its folder (a loss found so stops the ladder as above), unless its run still
goes (the GPU lock's holder names it, ``still_running``): then the ladder stops (exit 75, as for a held GPU lock) and
never judges it or runs it again while it runs. A run on a remote site (the profile's ``sim_site``) holds no lock of
this machine, so the ladder cannot see it go. A lost or interrupted rung runs again as a new run, with ``--rerun-of``
its folder when the rung left a finalized, scored class-D record (a provider's failure: its one re-run, owner decision
O2, which pairing reads; ``next_rerun``); a rung whose one re-run ended class D too, or whose class-D folder an earlier
attempt's config.json names already (a re-run that did not end: the runner counts every attempt,
``reruns.superseded``, and would refuse another), stops the ladder (exit 1) for the owner. One process runs a log: a
second ``run`` of a log another process holds is refused (exit 2). A log of another plan (another harness, route,
rung, repeat, run option, mode, row, map, parse, config, cap, success zone, body, rig, commit or machine:
``PLAN_FIELDS``) is refused, so every run of one ladder shares one config, one code and one machine; a checkout that
changes while a ladder runs stops it before its next rung (exit 2).

MONEY: a ladder of a harness with a model role is paid when its runs are full runs: it needs ``--allow-model-calls``
(the owner's yes after the plan's estimate, owner decision O5), and each of its runs stops at the cap table's cost
cap. ``--max-total-usd X`` adds a money stop (owner decision O46): before each run the ladder sums the
list-equivalent cost of every attempt (``sweep.spent``) and stops once the sum reaches X, so the last run it starts
may pass X by up to its cost cap; with a limit, an attempt whose cost nothing tells holds the ladder until
``--count-unknown-usd`` counts it. Without one there is no money stop, and every cost is still recorded. A ladder
runs ``--purpose diagnostic`` only: no comparison sweep yet (owner decision R3).
"""
from __future__ import annotations

import datetime as dt
import fcntl
import json
from pathlib import Path
import re
import time
from typing import Callable, List, Optional, Sequence, Tuple

from .exits import EXIT_FAILED, EXIT_OK, EXIT_REFUSED, say_refused
from .run_records import read_json
from . import sweep

LOG_SCHEMA = "mapnav-ladder-1"
LEVELS = ("L0", "L1", "L2", "L3", "L4")
RUNGS = ("none",) + LEVELS                 # the ladder's order: no map, then the levels from the most detailed
BLANK_LEVEL = "L1"     # the row the no-map rung runs on: its white picture takes that map's size (MapLadder's levels
                       # share one, 2000 px), as the white-map run of 28 Oct did (owner decision O40)
# A row's fields of its own level, the only ones two rows of one route may differ in: its ids, the goal's name on its
# map and setting K's start pose on its map (the rows the episode draw writes, ``episode_draw``).
LEVEL_FIELDS = ("episode_id", "map_level", "public.episode_id", "public.map_level", "goal.name",
                "settings.K.start_pose_map")
OWNED_FLAGS = sweep.OWNED_FLAGS + ("--rerun-of", "--caps", "--start-override")
ROUTE_RE = re.compile(r"^area_([A-Za-z0-9]+)-(dev|test)-(\d{4})$")       # area, split, slot
MAP_FILE = "maps/{level}/map.png"          # a level's map in the area manifest's files
RECORD = Path("evaluation") / "episode_record.json"
SYSTEM_STATUSES = ("SIMULATOR_FAILED", "PROVIDER_FAILED")     # class D: the system ended the run
RunExecutor = Callable[[List[str]], int]


def add_parser(sub) -> None:
    p = sub.add_parser("ladder")
    s = p.add_subparsers(dest="ladder_command", required=True)
    for name in ("plan", "run"):
        q = s.add_parser(name)
        q.add_argument("--harness", required=True)
        q.add_argument("--route", required=True, metavar="area_<A>-<split>-<NNNN>")
        q.add_argument("--repeats", type=int, default=1)
        q.add_argument("--rungs", default=None, metavar="none,L0,...")       # default: none and every level of its area
        q.add_argument("--allow-model-calls", action="store_true")
        q.add_argument("--machine")
        if name == "plan":
            q.add_argument("--json", action="store_true")
        else:
            q.add_argument("--log", metavar="PATH")
            q.add_argument("--max-total-usd", type=float)
            q.add_argument("--wait-gpu", type=float, metavar="SECONDS")
            q.add_argument("--count-unknown-usd", type=float, metavar="X")


def route_parts(route: str) -> tuple:
    """(area, split, slot) of a route, a MapLadder episode slot ``area_<A>-<split>-<NNNN>``; ValueError otherwise."""
    match = ROUTE_RE.match(route)
    if not match:
        raise ValueError(f"route {route!r}: expected a MapLadder episode slot, area_<A>-dev|test-NNNN (the rows' "
                         "ladder_episode)")
    return match.groups()


def rung_episode(route: str, rung: str) -> str:
    """The episode row a rung runs: the route's row of its level (the no-map rung's: ``BLANK_LEVEL``'s)."""
    area, split, slot = route_parts(route)
    return f"area_{area}-{BLANK_LEVEL if rung == 'none' else rung}-{split}-{slot}"


def route_levels(route: str) -> Tuple[str, ...]:
    """The map levels of a route's area (its family's: a MapLadder area's five, a BIM area's one; ``area_families``),
    else ``LEVELS``."""
    from .area_families import levels_of
    return tuple(levels_of(route_parts(route)[0], LEVELS))


def route_rows(route: str, row_of=None) -> dict:
    """{level: row} of a route: its episode row of every level of its area (``route_levels``; ``row_of(episode id)``,
    default the truth reader's),
    each naming the route as its ``ladder_episode`` and all equal but for their level's own fields (``LEVEL_FIELDS``);
    ValueError, naming what is wrong, otherwise."""
    from . import truth
    row_of = row_of or truth.episode
    try:
        rows = {level: row_of(rung_episode(route, level)) for level in route_levels(route)}
    except (OSError, ValueError) as exc:
        raise ValueError(f"route {route}: {' '.join(str(exc).split())}") from None
    strays = [level for level, row in rows.items() if row.get("ladder_episode") != route]
    if strays:
        raise ValueError(f"route {route}: the rows of {', '.join(strays)} are not its rows (their ladder_episode "
                         "differs)")
    differ = row_differences(rows)
    if differ:
        raise ValueError(f"route {route}: its rows differ beyond their level's own fields, in " + "; ".join(differ[:4]))
    return rows


def route_maps(area: str, manifest: dict, levels: Sequence[str] = LEVELS) -> dict:
    """{level: its map} of the levels of a route's area: the area manifest's pin of each level's map (``MAP_FILE``:
    the store file, its sha256 and the dataset file it was pinned from); ValueError for a level it pins no map of."""
    maps = {}
    for level in levels:
        pin = (manifest.get("files") or {}).get(MAP_FILE.format(level=level))
        if not pin or not pin.get("sha256"):
            raise ValueError(f"area {area}'s manifest pins no map of {level} ({MAP_FILE.format(level=level)})")
        maps[level] = {"file": MAP_FILE.format(level=level), "sha256": pin["sha256"], "from": pin.get("from")}
    return maps


def route_facts(rows: dict) -> dict:
    """What every row of a route shares (``route_rows``), read off its ``BLANK_LEVEL`` row: the request, the start,
    the goal (and its name on each level's map), the frozen length L* and the seed."""
    row = rows[BLANK_LEVEL]
    return {"request": row.get("request"), "start": {k: (row.get("start") or {}).get(k) for k in ("x", "y", "yaw_deg")},
            "goal": (row.get("goal") or {}).get("destination_id"),
            "goal_names": {level: (r.get("goal") or {}).get("name") for level, r in rows.items()},
            "ref_length_m": row.get("ref_length_m"), "seed": row.get("odom_seed")}


def option_values(options: Sequence[str], flag: str) -> List[str]:
    """Every value of a repeated ``flag`` among the run options (``--flag V`` or ``--flag=V``)."""
    out = []
    for i, token in enumerate(options):
        if token == flag and i + 1 < len(options):
            out.append(options[i + 1])
        elif token.startswith(flag + "="):
            out.append(token.split("=", 1)[1])
    return out


def without_option(options: Sequence[str], name: str) -> List[str]:
    """The run options less every ``--option name=V`` (``--option name=V`` or ``--option=name=V``)."""
    out, skip = [], False
    for i, token in enumerate(options):
        if skip:
            skip = False
            continue
        if token == "--option" and i + 1 < len(options) and options[i + 1].split("=", 1)[0] == name:
            skip = True
            continue
        if token.startswith("--option=") and token[len("--option="):].split("=", 1)[0] == name:
            continue
        out.append(token)
    return out


def rungs_of(text: str) -> List[str]:
    """The rungs of ``--rungs`` in the ladder's order (``RUNGS``)."""
    asked = [x.strip() for x in text.split(",") if x.strip()]
    unknown = sorted(set(asked) - set(RUNGS))
    if unknown or not asked or len(set(asked)) != len(asked):
        raise ValueError(f"--rungs {text!r}: some of {', '.join(RUNGS)}, each once")
    return [r for r in RUNGS if r in asked]


def leaves(doc, path: str = "") -> dict:
    """{dotted path: canonical JSON} of a document's leaves (a list is one leaf)."""
    if isinstance(doc, dict) and doc:
        out = {}
        for key, value in doc.items():
            out.update(leaves(value, f"{path}.{key}" if path else str(key)))
        return out
    return {path: json.dumps(doc, sort_keys=True)}


def row_differences(rows: dict) -> List[str]:
    """The fields outside ``LEVEL_FIELDS`` in which a route's rows ({level: row}) differ ([]: none), each with its
    values."""
    def own(path):
        return any(path == f or path.startswith(f + ".") for f in LEVEL_FIELDS)
    flat = {level: {p: v for p, v in leaves(row).items() if not own(p)} for level, row in rows.items()}
    paths = sorted(set().union(*flat.values()))
    out = []
    for p in paths:
        values = {level: f.get(p, "<absent>") for level, f in flat.items()}
        if len(set(values.values())) > 1:
            out.append(f"{p} (" + ", ".join(f"{level} {v[:60]}" for level, v in values.items()) + ")")
    return out


def rung_parse(design, options, map_sha256: str, rung: str) -> Optional[dict]:
    """The parse a rung's full run reads on the method's side (owner decision O70), {key_id, topology_sha256}: its map's
    own entry in the method's parse cache, by the map's pin (``episode.planned_parse``, the reading every run plans);
    None for a run that reads none (``Design.reads_map_parse_in``: a harness that reads none, or the no-map rung).
    ValueError when the cache holds none or refuses its entry: a trip never parses, so the ladder would stop at that
    rung, with the rungs before it paid."""
    from . import episode
    try:
        return episode.planned_parse(design, options, map_sha256)
    except ValueError as exc:
        raise ValueError(f"rung {rung}: {exc}") from None


def parse_problem(report: dict, planned: Optional[dict]) -> Optional[str]:
    """Why the parse a run's report.json names (``method_map_parse``: its records' ``map_parse.json``) is not its rung's
    plan (``rung_parse``): another parse, or one in a rung that reads none; None when it is, or when the run left no
    record of one (a stopped run says nothing, as a report with no input map does). The one comparison every run's
    post check makes (``post_checks.parse_problem``)."""
    from .post_checks import parse_problem as compared
    return compared(report.get("method_map_parse"), planned, where="rung")


def run_differences(specs: dict, option: Optional[str], reader: Optional[str] = None) -> List[str]:
    """The fields in which the rungs' runs ({rung: (spec record, harness config)}) differ beyond their episode, run
    name and the blank-map option ``option`` ([]: none), and, between the no-map rung and the others, the map reader
    option ``reader`` (W7: a blank map sends no reading, so the no-map rung takes no reader, ``without_option``): the
    spec records and the resolved harness configs compared."""
    def plain(rung, record, config):
        skip = {option} | ({reader} if "none" in specs else set())
        record = {k: v for k, v in record.items() if k not in ("episode_id", "run_name")}
        record["options"] = {k: v for k, v in (record.get("options") or {}).items() if k not in skip}
        resolved = dict(config.get("resolved") or {})
        resolved["options"] = {k: v for k, v in (resolved.get("options") or {}).items() if k not in skip}
        return {**{f"run.{p}": v for p, v in leaves(record).items()},
                **{f"config.{p}": v for p, v in leaves(resolved).items()}}
    flat = {rung: plain(rung, *pair) for rung, pair in specs.items()}
    if reader is not None:                          # the map rungs among themselves: one reader
        chosen = {rung: (pair[0].get("options") or {}).get(reader) for rung, pair in specs.items() if rung != "none"}
        if len(set(chosen.values())) > 1:
            return [f"run.options.{reader} (" + ", ".join(f"{r} {v}" for r, v in chosen.items()) + ")"]
    paths = sorted(set().union(*flat.values()))
    return [f"{p} (" + ", ".join(f"{rung} {f.get(p, '<absent>')[:60]}" for rung, f in flat.items()) + ")"
            for p in paths if len({f.get(p) for f in flat.values()}) > 1]


def make_plan(args, run_options: Sequence[str], machine, *, resolve=None, row_of=None, manifest_of=None) -> dict:
    """The plan of a ladder request (ValueError for a request the ladder refuses). ``resolve(run argv)`` gives the
    RunSpec ``./mapnav run`` would run (default ``__main__.run_spec``), ``row_of(episode id)`` an episode row (default
    the truth reader's) and ``manifest_of(area)`` an area's manifest (default its family's, ``area_families``)."""
    from . import areas, designs, episode
    from .__main__ import run_spec
    from .inputs import parse_episode_id
    resolve = resolve or (lambda argv: run_spec(argv, machine))
    manifest_of = manifest_of or _family_manifest
    if args.repeats < 1:
        raise ValueError(f"--repeats must be 1 or more, not {args.repeats}")
    owned = sorted({t.split("=", 1)[0] for t in run_options if t.split("=", 1)[0] in OWNED_FLAGS})
    if owned:
        raise ValueError(f"the ladder sets {', '.join(owned)} itself or not at all (its runs run under the cap table): "
                         "not a run option of a ladder")
    mode = sweep.option_value(run_options, "--mode") or "dry-run"
    if mode not in sweep.SWEEP_MODES:
        raise ValueError(f"a ladder runs --mode full or --mode placement, not {mode} (a dry run writes no record; "
                         "ladder plan lists the runs)")
    levels = route_levels(args.route)
    rungs = rungs_of(",".join(("none",) + levels) if args.rungs is None else args.rungs)   # default: every rung
    absent = [r for r in rungs if r != "none" and r not in levels]
    if absent:
        raise ValueError(f"route {args.route}'s area has no map level {', '.join(absent)} (its levels: "
                         f"{', '.join(levels)})")
    design = designs.get(args.harness)
    if design.map_free:
        raise ValueError(f"{design.name} reads no map (its contract declares map_free): every rung would be the same "
                         "run")
    blank = design.blank_map_option
    if "none" in rungs and blank is None:
        raise ValueError(f"{design.name}'s contract declares no blank_map_option, so it has no no-map rung: leave it "
                         f"out (--rungs {','.join(r for r in rungs if r != 'none')})")
    if blank is not None and any(t.split("=", 1)[0] == blank[0] for t in option_values(run_options, "--option")):
        raise ValueError(f"the ladder chooses --option {blank[0]} itself (its no-map rung {blank[0]}={blank[1]}, every "
                         "other rung the option's default)")
    episodes = {r: rung_episode(args.route, r) for r in rungs}
    area = parse_episode_id(episodes[rungs[0]])[0]
    rows = route_rows(args.route, row_of)
    manifest = manifest_of(area)
    maps = route_maps(area, manifest, sorted({BLANK_LEVEL if r == "none" else r for r in rungs}))
    specs, argvs, parses = {}, {}, {}
    reader = design.reader_option
    for r in rungs:
        # the no-map rung reads no map, so it takes no map reader (W7: a blank map sends no reading to choose)
        own = without_option(run_options, reader) if r == "none" and reader is not None else list(run_options)
        argv = ["--harness", design.name, "--episode", episodes[r], *own]
        if blank is not None and r == "none":
            argv += ["--option", f"{blank[0]}={blank[1]}"]
        try:
            spec = resolve(argv)
        except ValueError as exc:
            raise ValueError(f"rung {r}: ./mapnav run would refuse it: {' '.join(str(exc).split())}") from None
        if spec.purpose != "diagnostic":
            raise ValueError("a ladder runs --purpose diagnostic: no comparison sweep yet (owner decision R3)")
        if design.map_free_in(spec.options):
            raise ValueError(f"rung {r} reads no map ({design.map_free_words(spec.options)}): the ladder's no-map "
                             "rung is the blank map (owner decision O40)")
        if blank is not None and design.blank_map_in(spec.options) != (r == "none"):
            raise ValueError(f"rung {r}: {'not ' if r == 'none' else ''}a blank-map run ({blank[0]}="
                             f"{spec.options.get(blank[0])})")
        specs[r], argvs[r] = (episode.spec_record(spec), spec.harness_config), argv
        parses[r] = (rung_parse(design, spec.options, maps[BLANK_LEVEL if r == "none" else r]["sha256"], r)
                     if mode == "full" else None)     # a placement run starts no method
    differ = run_differences(specs, None if blank is None else blank[0], reader)
    if differ:
        raise ValueError("the rungs' runs differ beyond their map and its parse, in " + "; ".join(differ[:4]))
    first = specs[rungs[0]][0]
    configs = {r: specs[r][1]["config_sha256"] for r in rungs}
    if len({configs[r] for r in rungs if r != "none"}) > 1:
        raise ValueError(f"the map rungs' configs differ: {configs}")
    row, code = rows[BLANK_LEVEL], checkout_code()
    runs = [{"key": f"{r}/r{k}", "rung": r, "episode": episodes[r], "repeat": k,
             "option": f"{blank[0]}={blank[1]}" if r == "none" and blank is not None else None,
             "map": maps[BLANK_LEVEL if r == "none" else r]}      # the file handed: the blank rung's too, unshown
            for k in range(args.repeats) for r in rungs]
    return {"harness": design.name, "route": args.route, "area": area, "dataset": _family_dataset(area, manifest),
            "rungs": rungs, "repeats": args.repeats, "run_options": list(run_options), "mode": mode,
            "paid": (mode == "full" or bool(args.allow_model_calls)) and bool(design.roles),
            "machine": machine_of(machine, area, first.get("executables")), "setting": first["setting"],
            "purpose": first["purpose"],
            "episodes": episodes, "maps": maps, "parses": parses,
            "blank_map_option": None if blank is None else list(blank),
            "blank_map": {"level": BLANK_LEVEL, "file": maps.get(BLANK_LEVEL, {}).get("file")} if "none" in rungs
            else None,
            "configs": configs, "commit": code["commit"], "unclean": code["unclean"],
            "start_check": start_check_of(design, first["setting"], first.get("options")), "models": first["models"],
            "caps": first["caps"],
            "walk_cap_rule": first["walk_cap_rule"], "success_radius_m": first["success_radius_m"],
            "success_zones": success_zones(row),
            "budgets": (specs[rungs[0]][1].get("resolved") or {}).get("budgets"), "body": first["body"],
            "rig": (first.get("rig") or {}).get("name"), **route_facts(rows),
            "commands": {r: ["./mapnav", "run", *argvs[r]] for r in rungs}, "runs": runs}


def _family_manifest(area: str) -> dict:
    from .area_families import family_of
    from . import areas
    fam = family_of(area)
    return fam.manifest(area) if fam is not None else areas.read_manifest(area)


def _family_dataset(area: str, manifest: dict) -> Optional[dict]:
    from .area_families import family_of
    fam = family_of(area)
    return fam.dataset(manifest) if fam is not None else manifest.get("dataset")


def checkout_code(repo: Optional[Path] = None) -> dict:
    """The code a ladder's runs run: the commit of the checkout ``repo`` (default the one the runner runs from,
    ``paths.REPO``; ``inputs.repo_identity``) and, when it is not clean, why (``episode.worktree_problem``, the rule a
    comparison run is sealed by; None for a clean checkout)."""
    from .episode import worktree_problem, worktree_state
    from .inputs import repo_identity
    from .paths import REPO
    repo = REPO if repo is None else Path(repo)
    return {"commit": repo_identity(repo)["commit"], "unclean": worktree_problem(worktree_state(repo))}


def code_problem(code: dict) -> Optional[str]:
    """None for a clean checkout at a known commit (``checkout_code``, or a plan); else why a paid ladder may not run
    on it."""
    if not code.get("commit"):
        return "git cannot tell the checkout's commit"
    return code.get("unclean")


def checkout_moved(plan: dict, now: dict) -> Optional[str]:
    """Why the checkout as it is now (``now``: ``checkout_code``) is no longer the code the ladder runs: another commit
    than the plan's or, in a paid ladder, local changes; None while it still is. Asked before each run and after it."""
    if now["commit"] != plan["commit"]:
        return f"it is at commit {now['commit']}"
    return code_problem(now) if plan["paid"] else None


def machine_of(machine, area: str, executables: Optional[dict] = None) -> dict:
    """The machine a ladder's runs run on, as far as its plan can know it (a log of another machine is another plan:
    ``PLAN_FIELDS``): the profile it is read from (null: the empty profile), the experiments folder its runs go into,
    the simulator that profile names for the area (its Isaac Python, the area's Isaac stage, the Go2 asset, a remote
    site), the method's Python and each CLI role's executable (the RunSpec's ``executables``)."""
    def text(path):
        return None if path is None else str(path)
    site = machine.sim_site
    return {"profile": None if machine.profile is None else str(Path(machine.profile).resolve()),
            "experiments": str(Path(machine.experiments).resolve()), "isaac_python": text(machine.isaac_python),
            "stage": text(machine.area_manifest(area)), "go2_usd": text(machine.go2_usd),
            "sim_site": site if site is None or isinstance(site, dict) else str(site),
            "method_python": text(machine.method_python), "executables": dict(executables or {})}


def start_check_of(design, setting: str, options=None) -> str:
    """What a rung's success needs besides its declared arrival within the radius: in setting U, the start check
    (``mapnav_runner.gate``: the method's first localization, a point on the map judged by ground_share, P24) for a
    harness that localizes on the map; nothing more for a run that names no place on it or whose localizations are recorded only
    (``options``: the run's, ``designs.Design.place_free_in``, ``localizing_in``); in K the start is given."""
    if setting != "U":
        return f"given: setting {setting} gives the start on the map"
    if design.localizing_in(options):
        return ("not applicable: its localizations are optional and recorded, each judged at its own time, none "
                "gated (fw-19)")
    if design.place_free_in(options):
        return "not applicable: the harness names no place on the map (its contract declares localization_free)"
    return ("required: in setting U its first localization, a point on the map within the radius around the true start "
            "holding a share of G* (ground_share), must pass, or the trip fails")


def success_zones(row: dict) -> Optional[dict]:
    """The episode's success zones (the scorer config's, by the area its row names), or None when it has none."""
    from mapnav_eval.score import SuccessZonesError, success_zones as zones
    try:
        return dict(zones(row.get("area")))
    except SuccessZonesError:
        return None


def log_path(machine, plan: dict, given: Optional[str]) -> Path:
    """The ladder's log: ``--log``, else ``<experiments>/ladders/<harness>/<route>-<setting>.json``."""
    if given:
        return Path(given)
    return Path(machine.experiments) / "ladders" / plan["harness"] / f"{plan['route']}-{plan['setting']}.json"


def print_plan(plan: dict, est: dict, path: Path, out=print) -> None:
    d, caps = plan["dataset"] or {}, plan["caps"]
    zones = plan["success_zones"] or {}
    out(f"ladder: {plan['harness']} on route {plan['route']} (area {plan['area']}; {d.get('name')} {d.get('version')}, "
        f"Hub tag {d.get('hub_tag')}, its area {d.get('area')}), setting {plan['setting']}, {len(plan['rungs'])} "
        f"rung(s) x {plan['repeats']} repeat(s) = {len(plan['runs'])} runs, mode {plan['mode']}, "
        f"{'PAID' if plan['paid'] else 'free'}")
    out(f"  request: {plan['request']!r}; start ({plan['start']['x']}, {plan['start']['y']}), heading "
        f"{plan['start']['yaw_deg']} deg; goal {plan['goal']} (on the maps: "
        + ", ".join(f"{level} {name!r}" for level, name in plan["goal_names"].items()) + ")")
    out(f"  success: a declared arrival within {zones.get('headline_m')} m of the goal's footprint (the headline zone; "
        f"the method is told {plan['success_radius_m']} m)"
        + (", its start check passed" if plan["start_check"].startswith("required") else "")
        + f"; zones {zones.get('headline_m')} / {zones.get('middle_m')} / {zones.get('outer_m')} m; SPL over L* = "
        f"{plan['ref_length_m']} m")
    out(f"  start check: {plan['start_check']}")
    out(f"  stops (the cap table, never told to the method): wall {caps['max_wall_s']} s, {caps['max_model_calls']} "
        f"model calls, {caps['max_cost_usd']} USD, walk {caps['max_walk_m']} m ({plan['walk_cap_rule']})")
    models = ", ".join(f"{role}={m.get('model')} ({m.get('backend')}, effort {m.get('effort')})"
                       for role, m in plan["models"].items())
    out(f"  the same in every rung: {models}; purpose {plan['purpose']}, body {plan['body']}, rig {plan['rig']}, "
        f"the harness's own limits (its budgets) {json.dumps(plan['budgets'], sort_keys=True)}, seed {plan['seed']}; "
        "config_sha256 " + ", ".join(f"{r} {c[:12]}" for r, c in plan["configs"].items()))
    unsealed = code_problem(plan)
    out(f"  code: commit {plan['commit'] or 'unknown'}, the same for every rung; "
        + (f"not a clean checkout: {unsealed} (a paid ladder refuses it)" if unsealed else "a clean checkout"))
    mc = plan["machine"]
    site = mc["sim_site"]
    out(f"  machine: profile {mc['profile'] or 'none (the empty profile)'}; experiments folder {mc['experiments']}; "
        f"the area's Isaac stage {mc['stage'] or 'none named'}"
        + ("" if site is None else f"; the simulator on the remote site "
                                   f"{site.get('name') if isinstance(site, dict) else site}"))
    for r in plan["rungs"]:
        m = plan["maps"][plan["blank_map"]["level"] if r == "none" else r]
        where = f"{m['file']} sha256 {m['sha256'][:16]} (from {m['from']})"
        if r == "none":
            where = (f"an all-white picture the size of {where}; the model is never shown that map "
                     f"({plan['blank_map_option'][0]}={plan['blank_map_option'][1]})")
        parse = plan["parses"][r]
        if parse is not None:
            where += f"; its parse {parse['key_id'][:16]}, topology.json sha256 {parse['topology_sha256'][:16]}"
        out(f"  {r:5s} {plan['episodes'][r]}: {where}")
        out(f"        {' '.join(plan['commands'][r])}")
    e, ea = est, est["earlier"]
    found = f"earlier {plan['mode']} run(s) of {plan['harness']} under the rungs' configs found in {e['from']}"
    left = sweep.left_out(ea, f"{plan['mode']} ", "the rungs' configs")
    if ea["n"] == 0:
        out(f"{plan['harness']}: {e['runs']} runs; estimate: none (no {found}){left}")
    else:
        usd = ("cost unknown" if e["estimate_usd"] is None else
               f"{e['estimate_usd']:.2f} USD (mean {ea['mean_usd']:.3f} USD/run, n={ea['n_cost']})")
        wall = ("wall unknown" if e["estimate_wall_s"] is None else
                f"{e['estimate_wall_s'] / 3600:.2f} h (mean {ea['mean_wall_s']:.0f} s/run, n={ea['n_wall']})")
        out(f"{plan['harness']}: {e['runs']} runs; estimate from the mean of the {ea['n']} {found} (any episode): "
            f"{usd}; {wall}{left}")
    if e["worst_case_usd"] is not None:
        out(f"  worst case: {e['worst_case_usd']:.2f} USD, each of the {e['runs']} runs at the cap table's cost cap of "
            f"{e['cap_usd']} USD (a run stops calling once its cost reaches it, so its last call may pass it by that "
            f"call's cost), and up to {e['cap_usd']} USD more for each rung run again after a stop")
    out(f"log: {path}")


def estimate(plan: dict, experiments: Path) -> dict:
    """The plan's estimate: the mean list-equivalent cost and wall time of the harness's earlier runs of the plan's
    mode, of one of its rungs' configs (``configs``) and of its cap table (``mapnav_eval.run_config.cap_table`` of
    its ``caps`` and ``walk_cap_rule``, its rungs') found under ``<experiments>/runs/<harness>/``
    (``sweep.earlier_runs``: its scored runs, of any episode) times the plan's runs; and, for a paid plan, its worst
    case: every run at the cap table's cost cap."""
    from mapnav_eval.run_config import cap_table
    e = sweep.earlier_runs(experiments, plan["harness"], plan["mode"], plan["configs"].values(),
                           cap_table(plan["caps"], plan["walk_cap_rule"]))
    k, cap = len(plan["runs"]), plan["caps"]["max_cost_usd"]
    return {"runs": k, "earlier": e, "from": str(Path(experiments) / "runs" / plan["harness"]),
            "estimate_usd": None if e["mean_usd"] is None else e["mean_usd"] * k,
            "estimate_wall_s": None if e["mean_wall_s"] is None else e["mean_wall_s"] * k,
            "cap_usd": cap, "worst_case_usd": cap * k if plan["paid"] else None}


# ----- the log --------------------------------------------------------------------------------------------------------
PLAN_FIELDS = ("harness", "route", "area", "dataset", "rungs", "repeats", "run_options", "mode", "paid", "machine",
               "setting", "purpose", "episodes", "maps", "parses", "configs", "blank_map_option", "commit",
               "start_check",
               "models", "caps", "walk_cap_rule", "success_radius_m", "success_zones", "budgets", "body", "rig",
               "request", "start", "goal", "goal_names", "ref_length_m",
               "seed")      # every fact of the plan but its runs and printouts


def new_log(plan: dict) -> dict:
    return {"schema": LOG_SCHEMA, "created_utc": sweep.utc_now(),
            "plan": {k: v for k, v in plan.items() if k != "runs"},
            "runs": [{**r, "status": "pending", "run_dir": None, "exit_status": None, "usd_list_equiv": None,
                      "wall_s": None, "start_utc": None, "end_utc": None, "attempts": []} for r in plan["runs"]],
            "stops": []}


def load_log(path: Path, plan: dict) -> dict:
    """The log at ``path`` for this plan: a new one when there is none; a log of another plan (or not a ladder log)
    is refused (ValueError)."""
    if not path.exists():
        return new_log(plan)
    log = read_json(path)
    if log.get("schema") != LOG_SCHEMA:
        raise ValueError(f"{path}: not a ladder log ({LOG_SCHEMA})")
    old = log.get("plan") or {}
    differ = [k for k in PLAN_FIELDS if old.get(k) != plan[k]]
    if differ:
        raise ValueError(f"{path} holds another ladder (it differs in {', '.join(differ)}): its runs would not share "
                         "one plan; name another --log")
    return log


def report_of(run_dir: Path) -> Optional[dict]:
    """A run folder's report.json, or None (none there, or unreadable)."""
    try:
        return read_json(Path(run_dir) / "report.json", default=None)
    except (OSError, ValueError):
        return None


def local_changes(report: dict) -> Optional[str]:
    """Why a run's report.json says it ran with local changes, or None: the checkout's state the runner took before
    the run (``worktree``, ``episode.worktree_state``: not clean, or git could not tell) or changed files under the
    method's code (``method_source.dirty_files``, counted when the run was started)."""
    from .episode import worktree_problem
    worktree = report.get("worktree")
    if isinstance(worktree, dict) and not worktree.get("clean"):
        return worktree_problem(worktree)
    dirty = (report.get("method_source") or {}).get("dirty_files")
    return f"{dirty} changed file(s) under its method's code (method_source.dirty_files)" if dirty else None


def ran_on(report: Optional[dict]) -> dict:
    """What a run ran on beyond its code and config, the same for every rung of a ladder: {fact: value} of the
    simulator it loaded (report.json's ``loaded_identity``, the stage's and the policy's sha256, and ``backend``, the
    simulator backend: the scene pairing compares, ``mapnav_eval.score.episode.scene_of``), the version of each CLI
    role's executable (config.json's ``executable_versions``, probed before the run) and the model snapshots each CLI
    role's client reported (report.json's ``models.<role>.snapshots``). A fact the report does not tell is left out."""
    report = report or {}
    loaded = report.get("loaded_identity") or {}
    facts = {"stage_sha256": loaded.get("stage_sha256"), "policy_sha256": loaded.get("policy_sha256"),
             "simulator backend": (report.get("backend") or {}).get("backend")}
    for role, probe in sorted(((report.get("config") or {}).get("executable_versions") or {}).items()):
        facts[f"{role}'s CLI version"] = (probe or {}).get("version")
    for role, model in sorted((report.get("models") or {}).items()):
        snapshots = (model or {}).get("snapshots")
        facts[f"{role}'s model snapshots"] = sorted(snapshots) if snapshots else None
    return {fact: value for fact, value in facts.items() if value is not None}


def ran_before(log: dict) -> dict:
    """{fact: (value, run key)} of what the log's done runs ran on (``ran_on``), each fact as the first done run in the
    log's order that tells it."""
    out: dict = {}
    for run in log["runs"]:
        if run["status"] == "done" and run.get("run_dir"):
            for fact, value in ran_on(report_of(Path(run["run_dir"]))).items():
                out.setdefault(fact, (value, run["key"]))
    return out


def ran_elsewhere(facts: dict, before: dict) -> Optional[str]:
    """Why a run's ``facts`` (``ran_on``) are not what the ladder's done runs ran on (``before``: ``ran_before``),
    fact by fact; None when every fact both tell agrees."""
    differ = [f"{fact} {json.dumps(value)}, not {json.dumps(before[fact][0])} as {before[fact][1]}"
              for fact, value in facts.items() if fact in before and before[fact][0] != value]
    return "; ".join(differ) or None


def attempt_outcome(run_dir: Path, plan: dict, run: dict, done_before: Optional[dict] = None) -> dict:
    """What a finished attempt of the log's ``run`` left (``sweep.run_outcome``, its cost and whether its method
    started) and its state: done, lost or rejected (module text), with why. Its report.json must name the rung's
    pinned map, the rung's planned parse (``parse_problem``), the ladder's commit (``method_source``) and the rung's
    planned config (``config_sha256``), a paid
    ladder's no local changes (``local_changes``), and what it ran on (``ran_on``) must be what the ladder's done runs
    ran on (``done_before``: ``ran_before``). ``class_d_record``: it left a finalized, scored class-D record, which a
    re-run supersedes (``--rerun-of``)."""
    from .run_manifest import verify
    mode, pinned_map = plan["mode"], (run.get("map") or {}).get("sha256")
    commit, config = plan["commit"], plan["configs"][run["rung"]]
    found = sweep.run_outcome(run_dir, mode)
    report = report_of(run_dir)
    status = (report or {}).get("status")
    given = ((report or {}).get("inputs_sha256") or {}).get("map")
    ran = ((report or {}).get("method_source") or {}).get("commit")
    ran_config = (report or {}).get("config_sha256")
    other_parse = parse_problem(report or {}, plan["parses"][run["rung"]])
    local = local_changes(report or {}) if plan["paid"] else None
    elsewhere = ran_elsewhere(ran_on(report), done_before or {})
    try:
        record = read_json(run_dir / RECORD, default=None)
    except (OSError, ValueError):
        record = None
    unsealed = verify(run_dir)
    if status == "PLACEMENT_REJECTED":
        state, why = "rejected", "its start was rejected (PLACEMENT_REJECTED)"
    elif pinned_map is not None and given is not None and given != pinned_map:
        state, why = "rejected", f"its input map {given[:16]} is not the pinned {pinned_map[:16]}"
    elif other_parse:
        state, why = "rejected", other_parse
    elif commit is not None and ran is not None and ran != commit:
        state, why = "rejected", f"it ran commit {ran[:12]}, not the ladder's {commit[:12]}"
    elif config is not None and ran_config is not None and ran_config != config:
        state, why = "rejected", f"it ran config {ran_config[:12]}, not the rung's {config[:12]}"
    elif local:
        state, why = "rejected", f"it ran with local changes: {local}"
    elif elsewhere:
        state, why = "rejected", ("it ran on another simulator, CLI or model snapshot than the ladder's done runs: "
                                  + elsewhere)
    elif status in SYSTEM_STATUSES:
        state, why = "lost", f"the system ended it ({status})"
    elif unsealed:
        state, why = "lost", f"not finalized ({unsealed})"
    elif not found["done"]:
        state, why = "lost", ("no scored record" if mode == "full" else f"status {status}")
    else:
        state, why = "done", None
    class_d = bool(found["done"] and not unsealed and (record or {}).get("failure_class") == "D")
    return {**found, "state": state, "why": why, "status": status, "class_d_record": class_d}


def losses(run: dict) -> int:
    """How often the system ended the rung's attempts (``lost``)."""
    return sum(a.get("state") == "lost" for a in run["attempts"])


def times(n: int) -> str:
    return f"the {({1: 'first', 2: 'second', 3: 'third'}).get(n, f'{n}th')} time"


def next_rerun(run: dict) -> tuple:
    """(the folder the rung's next attempt re-runs with ``--rerun-of``, or None; why the rung may not run again, or
    None): the latest attempt that left a finalized, scored class-D record (a provider's failure), which its one re-run
    supersedes (owner decision O2). The rung may not run again when that attempt was itself the re-run (a class-D
    episode is re-run at most once), or when an earlier attempt's config.json names that folder already (its re-run
    started and did not end, interrupted: the runner counts every attempt, ``reruns.superseded``, and refuses
    another)."""
    from .reruns import CONFIG
    target = next((a for a in reversed(run["attempts"]) if a.get("state") == "lost" and a.get("class_d_record")), None)
    if target is None:
        return None, None
    if target.get("rerun_of"):
        return None, (f"its one re-run, {target['run_dir']}, ended class D too (it re-ran {target['rerun_of']}): a "
                      "class-D episode is re-run at most once (owner decision O2)")
    named = [a for a in run["attempts"] if a.get("rerun_of") == target["run_dir"]
             and (Path(a["run_dir"]) / CONFIG).is_file()]
    if named:
        return None, (f"the one re-run of {target['run_dir']} (owner decision O2) was started already: the config.json "
                      f"of the earlier attempt {named[-1]['run_dir']} ({named[-1].get('state')}) names that folder, so "
                      "the runner refuses another --rerun-of it")
    return target["run_dir"], None


def still_running(machine, name: str) -> Optional[dict]:
    """The GPU lock's live holder (``gpu.status``: the record the runner's ``Hold`` writes beside the machine's lock,
    its ``run_id`` the run's name) when it is the run ``name``: that run still goes (its runner, or the simulator
    server that holds the lock for it); None otherwise. A run on a remote site holds no lock of this machine, and a run
    holds none before it takes it: neither is seen here."""
    from .gpu import slot_paths, status
    for path in slot_paths(machine.lock_path(), machine.gpu_slots):     # every GPU slot (gpu.Semaphore)
        try:
            holder = status(path).get("holder") or {}
        except OSError:                   # a lock file no run could have taken either
            continue
        if holder.get("run_id") == name:
            return holder
    return None


ERROR_WORDS = re.compile(r"error|exception|traceback|crash|killed|fatal", re.IGNORECASE)
SHOWN = 240                    # characters of one piece of evidence the ladder prints


def short(text) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= SHOWN else text[:SHOWN - 3] + "..."


def error_words(error) -> str:
    """An error the runner recorded (``{"type", "message"}``) in one short line."""
    return short(f"{error.get('type')}: {error.get('message')}" if isinstance(error, dict) else error)


def last_error_line(run_dir: Path) -> Optional[str]:
    """The last line of the run's simulator server logs (``evaluation/harness/server_*.log``) that names an error,
    or None."""
    from mapnav_eval.sim.launch import SERVER_LOG_GLOB
    for server_log in sorted((Path(run_dir) / "evaluation" / "harness").glob(SERVER_LOG_GLOB), reverse=True):
        try:
            lines = server_log.read_text(errors="replace").splitlines()
        except OSError:
            continue
        line = next((line for line in reversed(lines) if ERROR_WORDS.search(line)), None)
        if line is not None:
            return short(line)
    return None


def evidence(run_dir: Path, exit_status: Optional[int]) -> str:
    """What a lost or interrupted attempt's folder holds of its end, in one line, for the owner to check its cause
    before the ladder runs the rung again: the run's status, its record's failure class, its exit status and the
    method's, the simulator's end (a hung server the runner killed, the truth dump's error, the server log's last
    error line), the provider's HTTP status and the runner's own error."""
    report = report_of(run_dir)
    if report is None:
        return ("its folder holds no report.json: its run ended before it wrote one (killed)" if Path(run_dir).is_dir()
                else "its run made no folder")
    try:
        record = read_json(Path(run_dir) / RECORD, default=None)
    except (OSError, ValueError):
        record = None
    out = [f"status {report.get('status')}"]
    if (record or {}).get("failure_class"):
        out.append(f"class {record['failure_class']} {(record.get('failure') or {}).get('type')}")
    if exit_status is not None or report.get("method_exit_status") is not None:
        out.append(f"exit status {exit_status} (the method's {report.get('method_exit_status')})")
    dump = report.get("truth_dump") or {}
    if dump.get("server_killed"):
        out.append("the runner killed its hung simulator server (server_killed)")
    if dump.get("error"):
        out.append("the truth dump: " + error_words(dump["error"]))
    line = last_error_line(run_dir)
    if line is not None:
        out.append(f"the simulator's last error line: {line}")
    failed = report.get("provider_failure") or {}
    if (failed.get("provider") or {}).get("api_error_status") is not None:
        out.append(f"the provider's api_error_status {failed['provider']['api_error_status']} ({failed.get('kind')})")
    if report.get("error"):
        out.append("the runner's error: " + error_words(report["error"]))
    return "; ".join(out)


def lost_words(run: dict, attempt: dict, exit_status: Optional[int]) -> str:
    """Why the ladder stops at a rung the system ended (owner decisions O41, O47: never a result, never run again on
    its own): which time it is lost, why, the evidence its folder holds, and what the same command does next."""
    rerun_of, blocked = next_rerun(run)
    then = ("the owner decides: " + blocked if blocked else
            f"the same command runs it again with --rerun-of {rerun_of} (its one re-run, owner decision O2)" if rerun_of
            else "the same command runs it again as a new run")
    return (f"{run['key']} was lost, {times(losses(run))} ({attempt['why']}): it counts for no method (owner decision "
            f"O47); {evidence(Path(attempt['run_dir']), exit_status)}; check the cause, then {then}")


def execute(args, run_options: Sequence[str], machine, *, executor: Optional[RunExecutor] = None,
            sleep: Optional[Callable[[float], None]] = None, out=print, **plan_inject) -> int:
    """``ladder run`` (module docstring); returns the ladder's exit status. ``executor`` starts one run (default
    ``sweep.subprocess_executor``, looked up when called), ``sleep`` waits for the GPU (default ``time.sleep``);
    ``plan_inject`` goes to ``make_plan``."""
    executor = executor or sweep.subprocess_executor
    sleep = sleep or time.sleep
    try:
        plan = make_plan(args, run_options, machine, **plan_inject)
    except ValueError as exc:
        return say_refused(exc)
    if plan["paid"] and not args.allow_model_calls:
        return say_refused("a paid ladder (full runs call paid models) needs --allow-model-calls, given only with the "
                           "owner's approval after its plan's estimate")
    if plan["paid"] and code_problem(plan):
        return say_refused(f"a paid ladder runs on a clean checkout, one commit for every rung: {code_problem(plan)}; "
                           "commit them or set them aside first")
    path = log_path(machine, plan, args.log)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_name(path.name + ".lock"), "a") as lock:      # one process runs a ladder's log
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return say_refused(f"another process is running this ladder (its log {path} is locked): wait for it to "
                               "end, or name another --log")
        return run_logged(args, plan, path, machine, executor, sleep, out)


def run_logged(args, plan: dict, path: Path, machine, executor: RunExecutor, sleep: Callable[[float], None],
               out=print) -> int:
    """``ladder run`` once ``execute`` holds its log's lock: the log loaded (or made), what it says checked against
    the disk, then each rung's attempts."""
    from .episode import default_run_name
    from .exits import EXIT_BUSY
    try:
        log = load_log(path, plan)
    except (OSError, ValueError) as exc:
        return say_refused(exc)
    log["max_total_usd"] = args.max_total_usd
    extra = (["--allow-model-calls"] if args.allow_model_calls else []) + (
        ["--machine", args.machine] if args.machine else [])

    def stop(why: str, before: str, status: int = EXIT_FAILED) -> int:
        """Stop before ``before``, logged: a rung the owner must decide on (exit 1), else a refusal line (exit
        ``status``: 2, or 75 for a held GPU lock)."""
        log["stops"].append({"utc": sweep.utc_now(), "before": before, "why": why})
        sweep.write_manifest(path, log)
        if status == EXIT_FAILED:
            out(f"ladder stopped: {why}")
            return EXIT_FAILED
        return say_refused(why, status)

    for run in log["runs"]:                            # what the log says, checked against the disk
        last = run["attempts"][-1] if run["attempts"] else None
        if run["status"] == "running" and last is not None and last.get("state") is None:     # a killed ladder's
            holder = still_running(machine, last["name"])
            if holder is not None:                     # its run goes on: never judged, never run again, while it runs
                return stop(f"{run['key']}: its attempt {last['name']} still runs (the GPU lock "
                            f"{machine.lock_path()} is held for it, pid {holder.get('pid')}): it is never run again "
                            "while it runs; resume with the same command once it has ended", run["key"],
                            status=EXIT_BUSY)
            found = attempt_outcome(Path(last["run_dir"]), plan, run, ran_before(log))
            made = Path(last["run_dir"]).exists()
            state, why = (found["state"], found["why"]) if made else ("interrupted", "the ladder ended before its run "
                                                                                     "made a folder")
            moved = checkout_moved(plan, checkout_code()) if state == "done" else None
            if moved:                                  # the checkout after the run: it may have changed under it
                state, why = "rejected", (f"the checkout is no longer the ladder's code ({moved}), so it may not have "
                                          "run it")
            last.update(state=state, why=why, status=found["status"], end_utc=sweep.utc_now(),
                        usd_list_equiv=found["usd_list_equiv"], method_started=found["method_started"],
                        class_d_record=found["class_d_record"])
            run.update(status=state, usd_list_equiv=last["usd_list_equiv"], end_utc=last["end_utc"])
            out(f"{run['key']}: its attempt {last['name']} was left running; its folder says {state}")
            if state == "lost":                        # a loss the ladder learns of here stops it too (O47)
                return stop(lost_words(run, last, None), run["key"])
        if run["status"] == "done":
            if attempt_outcome(Path(run["run_dir"]), plan, run)["state"] != "done":
                out(f"{run['key']}: logged done, but {run['run_dir']} no longer checks: run again")
                run["status"] = "pending"
    sweep.write_manifest(path, log)

    for run in log["runs"]:
        if run["status"] == "done":
            continue
        if run["status"] == "rejected":
            return stop(f"{run['key']} was rejected before ({run['attempts'][-1].get('why')}): the owner decides",
                        run["key"])
        rerun_of, blocked = next_rerun(run)
        if blocked:                                    # the runner would refuse it: never asked again and again
            return stop(f"{run['key']}: {blocked}: the owner decides", run["key"])
        if run["status"] != "pending":
            out(f"{run['key']}: {run['status']} before; running it again")
        while True:
            moved = checkout_moved(plan, checkout_code())
            if moved:
                return stop(f"the checkout is no longer the code the ladder runs (commit {plan['commit']}): {moved}; "
                            f"{run['key']} and the runs after it are not started", run["key"], status=EXIT_REFUSED)
            if plan["paid"] and args.max_total_usd is not None:      # the money stop: only with a limit
                total, unknown = sweep.spent(log, args.count_unknown_usd)
                why = None
                if unknown:
                    why = (f"the cost of {', '.join(unknown)} is unknown (its method started, no usage recorded): the "
                           "limit cannot be kept; check the run, then resume with --count-unknown-usd X to count "
                           "each such run at X USD")
                elif total >= args.max_total_usd:
                    why = (f"this ladder's runs cost {total:.4f} USD (list-equivalent), which reaches --max-total-usd "
                           f"{args.max_total_usd}: {run['key']} and the runs after it are not started")
                if why:
                    return stop(why, run["key"], status=EXIT_REFUSED)
            n = len(run["attempts"]) + 1
            name = default_run_name(run["episode"], run["repeat"])
            while (Path(machine.experiments) / "runs" / plan["harness"] / name).exists():   # its second's name taken
                time.sleep(1.0)
                name = default_run_name(run["episode"], run["repeat"])
            run_dir = Path(machine.experiments) / "runs" / plan["harness"] / name
            argv = ["run", "--harness", plan["harness"], "--episode", run["episode"], "--repeat", str(run["repeat"]),
                    "--name", name, *plan["run_options"], *(["--option", run["option"]] if run["option"] else []),
                    *(["--rerun-of", rerun_of] if rerun_of else []), *extra]
            attempt = {"name": name, "run_dir": str(run_dir), "argv": argv, "rerun_of": rerun_of,
                       "start_utc": sweep.utc_now(), "end_utc": None, "exit_status": None, "usd_list_equiv": None,
                       "method_started": None, "wall_s": None, "state": None, "why": None, "status": None,
                       "class_d_record": None}
            run["attempts"].append(attempt)
            run.update(status="running", run_dir=str(run_dir), start_utc=attempt["start_utc"], end_utc=None,
                       exit_status=None)
            sweep.write_manifest(path, log)
            out(f"{run['key']}: attempt {n} -> {run_dir}")
            started = time.monotonic()
            try:
                code = executor(argv)
            except KeyboardInterrupt:
                code = None
            found = attempt_outcome(run_dir, plan, run, ran_before(log))
            attempt.update(end_utc=sweep.utc_now(), exit_status=code, usd_list_equiv=found["usd_list_equiv"],
                           method_started=found["method_started"], status=found["status"],
                           class_d_record=found["class_d_record"],
                           wall_s=round(found["report_wall_s"] or (time.monotonic() - started), 3))
            if code is None:
                state = "interrupted"
            elif code == EXIT_BUSY:
                state = "busy"
            elif code == EXIT_REFUSED:
                state = "refused"
            else:
                state = found["state"]
                attempt["why"] = found["why"]
                moved = checkout_moved(plan, checkout_code()) if state == "done" else None
                if moved:                              # the checkout after the run: a run it changed under is no sample
                    state = "rejected"
                    attempt["why"] = (f"the checkout changed while it ran ({moved}): it may not have run the ladder's "
                                      f"code (commit {plan['commit']})")
            attempt["state"] = state
            run.update(status=state, exit_status=code, usd_list_equiv=attempt["usd_list_equiv"],
                       wall_s=attempt["wall_s"], end_utc=attempt["end_utc"])
            sweep.write_manifest(path, log)
            if state == "interrupted":                 # never a result, never run again on its own (O47)
                why = f"{run['key']} was interrupted (Ctrl-C) while it ran: it is no result; {evidence(run_dir, None)}"
                log["stops"].append({"utc": sweep.utc_now(), "before": run["key"], "why": why})
                sweep.write_manifest(path, log)
                out(why)
                out(f"interrupted: the log {path} is consistent; the same command runs {run['key']} again")
                return sweep.EXIT_INTERRUPTED
            if state == "refused":
                return stop(f"{run['key']} was refused (exit 2; its line above says why): the ladder stops",
                            run["key"], status=EXIT_REFUSED)
            if state == "busy":
                if args.wait_gpu is None:
                    return stop(f"{run['key']}: the GPU lock is held; resume with the same command (or add "
                                "--wait-gpu SECONDS to wait and retry)", run["key"], status=EXIT_BUSY)
                out(f"{run['key']}: the GPU lock is held; waiting {args.wait_gpu:.0f} s, then retrying")
                try:
                    sleep(args.wait_gpu)
                except KeyboardInterrupt:
                    out(f"interrupted: the log {path} is consistent; the same command resumes the ladder")
                    return sweep.EXIT_INTERRUPTED
                continue
            if state == "rejected":
                return stop(f"{run['key']}: {attempt['why']}: the owner decides", run["key"])
            if state == "lost":                        # every loss stops the ladder, for the owner (O47)
                return stop(lost_words(run, attempt, code), run["key"])
            break
    total, _ = sweep.spent(log, args.count_unknown_usd)
    print_results(log, out)
    out(f"ladder: {sum(r['status'] == 'done' for r in log['runs'])}/{len(log['runs'])} runs done, {total:.4f} USD "
        f"list-equivalent; log {path}")
    return EXIT_OK


def print_results(log: dict, out=print) -> None:
    """One line per run of the log: its rung, status, folder and, for a scored one, its outcome."""
    for run in log["runs"]:
        line = f"  {run['key']:9s} {run['status']:9s} {Path(run['run_dir']).name if run['run_dir'] else '-'}"
        if run["status"] == "done" and log["plan"]["mode"] == "full":
            try:
                o = (read_json(Path(run["run_dir"]) / RECORD) or {}).get("outcome") or {}
            except (OSError, ValueError):
                o = {}
            line += (f"  success {o.get('success')}, d_F {o.get('d_footprint_m')} m, SPL {o.get('spl')}, path "
                     f"{o.get('path_length_m')} m, {run['usd_list_equiv']} USD")
        out(line)


def main(args, run_options: Sequence[str], machine, **inject) -> int:
    """``./mapnav ladder plan|run``: ``run_options`` are the arguments the ladder's parser did not take."""
    if args.ladder_command == "plan":
        try:
            plan = make_plan(args, run_options, machine, **{k: v for k, v in inject.items()
                                                            if k in ("resolve", "row_of", "manifest_of")})
        except ValueError as exc:
            return say_refused(exc)
        est = estimate(plan, machine.experiments)
        if args.json:
            print(json.dumps({"plan": plan, "estimate": est, "log": str(log_path(machine, plan, None))}, indent=2,
                             default=str))
        else:
            print_plan(plan, est, log_path(machine, plan, None))
        return EXIT_OK
    return execute(args, run_options, machine, **inject)
