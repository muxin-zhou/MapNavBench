"""The static texts' leak scan, before any paid run (the coordinator, 18 Dec 2026; the driver's gate
``gates.static_leak_scan``): every static text a cell will send, scanned against its trip's true points with the
post-run scan's own function (``mapnav_runner.leak_scan.scan_text``: coordinate rule 2, the truth keys, the goal's
footprint ids), with no hit. The cells and their keys come from the driver itself (``make_schedule``, ``cells_of``,
``static_key``, ``static_sources`` of the checkout's ``scripts/clean_round.py``), never rebuilt here.

    python analysis/clean_round/cr_static_scan.py --plan PLAN --driver CHECKOUT/scripts/clean_round.py \\
        --rendered INDEX.json --out RESULT.json          kind "rendered": every cell's sent texts (W4's texts.py)
    python analysis/clean_round/cr_static_scan.py --plan PLAN --driver ... --sources SOURCES.json --commit SHA \\
        --out RESULT.json                                kind "sources": the pinned sources they are made from

Two kinds, as decided (the coordinator, 18 Dec): "rendered", this round's gate, each cell's texts made without a run
by the round's own functions (W4's index, schema ``mip_nav.static_texts/1``: every cell's folder, one file per text
with its sha256; the cell named by the driver's cell id, with its static key), a cell whose robot reads a level text
covered only when one of its rendered texts holds that text whole (``run_level_text``); and "sources" (kept for a
round without a render, not this round's gate): (1) every level text, by its pinned reading,
(2) every request sentence and every model-facing form of the words, (3) the start text of every K cell; a JSON
{"commit", "sources": {<the driver's source key>: [{"file", "sha256"}, ...]}}, files relative to it. A text is read
whole as UTF-8 and checked against its sha256 (else it is not scanned and its cells or sources are not covered).

The truth: per trip, what the post-run scan reads from its cells' truth dumps (``leak_scan.truth_items``) that
exists before the run, from the evaluation side's own files: every episode row of the trip's cells
(``mapnav_runner.truth.episode``: its start, the goal's members, front nodes and position, its footprint ids) and
each cell's node table, the one its run places, by the cell's own pinned reading (``run_nodes``: the run's own calls,
``episode.prepare``'s: the harness's design resolves the cell's options and names the run's reader,
``Design.eval_reader_in``, and the area's built inputs give that reader's level, ``inputs.Inputs.level``, so a
drawn-reader cell gets the drawn text's nodes, a silent level its own; ``lease.world_nodes`` keeps their positions as
the truth dump does; a level without a node table has none, as its truth dump has none; the coordinator, 18 Dec,
Gemini's SS1); the final pose does not exist before a run (the run-by-run scan reads it). A trip whose truth cannot
be read whole (an episode row, or a cell's node table: the area's inputs not built, a reading not pinned) is named,
and its cells are not covered. The scan runs in the round's checkout: its packages (the scan's function, the truth
module, the design, the inputs) and its area manifests are put first (``--checkout``, default the driver's
repository), and the texts' commit must be the checkout's, all 40 characters. ``--truth FILE`` gives the truth
instead ({trip: {"ids", "coords", "missing"}}, the tests). A rendered text is scanned against its cell's trip (the
union of its cells' truths: never less than the post-run scan reads for the cell); a level text or a form against
every trip whose cells send it; a request or a K start text against its trip.

The result (the gate's form, W5 cr/driver 363995cf): {"kind", "coordinate_rule" (``leak_scan.COORD_RULE``),
"commit" (the round's code the texts were made from: the index's ``round``, or ``--commit``), "hits" (a count), and
"cells" (kind rendered: the static key of every cell whose cells were all scanned whole) or "sources" (kind sources:
every source key scanned whole)}; beside them, for the reader: "hit_places" (text, trip, what; never the matched
text or numbers, the test areas are sealed), "not_covered" (key and why), "texts", "trips", "not_texts" (pictures
and what exists only at run time, by count). Hits are printed loudly; the command ends 0 only with no hit and
everything covered."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, Optional

HERE = Path(__file__).resolve().parent
INDEX_SCHEMA = "mip_nav.static_texts/1"
KINDS = {"rendered": "cells", "sources": "sources"}       # the driver's STATIC_SCAN_KINDS


def use_checkout(checkout: Path) -> Optional[str]:
    """Put the checkout's packages first (every ``framework/*/src`` and harness ``src``, before any import of them),
    so the scan's function, its coordinate rule, the truth module (with the checkout's area manifests), the designs
    and the inputs are the round's; refused, in one sentence, when one of its packages was imported from elsewhere
    already (``foreign_packages``). Its HEAD commit (None when it is not a git checkout)."""
    srcs = [p for p in sorted(checkout.glob("framework/*/src")) + sorted(checkout.glob("harnesses/*/*/src"))
            if p.is_dir()]
    for src in reversed(srcs):
        sys.path.insert(0, str(src))
    foreign = foreign_packages(srcs)
    if foreign:
        name, where, src = foreign[0]
        raise SystemExit(f"refused: {name} was already loaded from {where}, not from this checkout's {src}: run with "
                         "this checkout's packages first (its own .venv, or nothing of them imported before)")
    if not (checkout / ".git").exists():
        return None
    got = subprocess.run(["git", "-C", str(checkout), "rev-parse", "HEAD"], capture_output=True, text=True)
    return got.stdout.strip() or None


def foreign_packages(srcs: Iterable[Path]) -> List[tuple]:
    """[(package, the file it was loaded from, the src folder it should come from)]: every package of ``srcs`` (a
    folder with ``__init__.py``) already imported from another place."""
    out = []
    for src in srcs:
        for pkg in sorted(src.iterdir()):
            mod = sys.modules.get(pkg.name)
            where = getattr(mod, "__file__", None)
            if (pkg / "__init__.py").is_file() and where and src.resolve() not in Path(where).resolve().parents:
                out.append((pkg.name, where, src))
    return out


def load_driver(path: Path):
    """The checkout's driver module (``scripts/clean_round.py``), loaded from its file."""
    spec = importlib.util.spec_from_file_location("clean_round_driver", str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def plan_cells(driver, plan_path: Path) -> List[dict]:
    """The plan's cells as the driver schedules them, with their static key and source keys (the driver's own) and
    the harness the runner is called with (the plan's ``run_flags`` ``--harness``: ``_harness``, None if not named)."""
    plan = driver.load_plan(plan_path)
    flags = list(plan.get("run_flags") or [])
    harness = flags[flags.index("--harness") + 1] if "--harness" in flags[:-1] else None
    sched = driver.make_schedule(plan, driver.data_root(plan)[0])
    return [{**c, "_key": driver.static_key(c), "_sources": sorted(driver.static_sources(c)), "_harness": harness}
            for c in driver.cells_of(sched)]


def run_level(machine=None) -> Callable[[Mapping], dict]:
    """``level(cell)``: the level files the cell's run reads (``inputs.Inputs.level``'s dict: its map, its "parse"
    and its "nodes_world", the node table the evaluation side places; either None where the run has none), with
    "robot_reader", the reader whose parse the robot itself reads (``Design.reader_in``: None for a run that reads
    no parse, as with the map withheld, whose evaluation side still places the model's), by the run's own calls
    (``episode.make_spec`` and ``episode.prepare``): the cell's harness design resolves the cell's options
    (``Design.resolve_options``) and names the run's reader (``Design.eval_reader_in``), and the area's built inputs
    (``inputs.load``, this machine's profile) give that reader's level (``inputs.Inputs.level``,
    ``episode.PARSE_NEEDED``). Never a copy of their logic: a drawn-reader cell gets what its run gets, a silent
    level its own. Cached by harness, options, area, level and reader."""
    from mapnav_runner import designs, episode as E, inputs as I
    from mapnav_runner import machine as M
    readers: Dict[tuple, tuple] = {}
    levels: Dict[tuple, dict] = {}
    built: Dict[str, object] = {}
    state = {"machine": machine}

    def level(cell: Mapping) -> dict:
        if not cell.get("_harness"):
            raise ValueError("the plan's run_flags name no --harness")
        options = json.dumps(cell.get("options") or {}, sort_keys=True)
        if (cell["_harness"], options) not in readers:
            design = designs.get(cell["_harness"])
            resolved = design.resolve_options(dict(cell.get("options") or {}))
            readers[(cell["_harness"], options)] = (design.eval_reader_in(resolved), design.reader_in(resolved))
        reader, robot_reader = readers[(cell["_harness"], options)]
        area, lv = I.parse_episode_id(cell["episode"])[:2]
        if (area, lv, reader) not in levels:
            if area not in built:
                if state["machine"] is None:
                    state["machine"] = M.load()
                built[area] = I.load(area, state["machine"])
            levels[(area, lv, reader)] = built[area].level(lv, parse_needed=E.PARSE_NEEDED, reader=reader)
        return {**levels[(area, lv, reader)], "robot_reader": robot_reader}
    return level


def run_nodes(machine=None, *, level: Optional[Callable] = None) -> Callable[[Mapping], Optional[dict]]:
    """``nodes(cell)``: the node table the cell's run places, {node id: [x, y]} as its truth dump keeps it
    (``lease.world_nodes``), or None (no node table: none in the dump either), from the cell's level files
    (``run_level``)."""
    from mapnav_runner import lease
    level = level or run_level(machine)
    tables: Dict[str, Optional[dict]] = {}

    def nodes(cell: Mapping) -> Optional[dict]:
        path = level(cell)["nodes_world"]
        if path is None:
            return None
        if str(path) not in tables:
            tables[str(path)] = lease.world_nodes(json.loads(Path(path).read_text(encoding="utf-8")))
        return tables[str(path)]
    return nodes


def run_level_text(machine=None, *, level: Optional[Callable] = None) -> Callable[[Mapping], Optional[str]]:
    """``text(cell)``: the level text the cell's robot reads, the bytes of its run's "parse" file (``run_level``)
    as UTF-8, outer blank space stripped, or None (a robot that reads no parse, ``robot_reader`` None: the map
    withheld; a level without a parse)."""
    level = level or run_level(machine)
    texts: Dict[str, str] = {}

    def text(cell: Mapping) -> Optional[str]:
        files = level(cell)
        path = files["parse"] if files.get("robot_reader") is not None else None
        if path is None:
            return None
        if str(path) not in texts:
            texts[str(path)] = Path(path).read_text(encoding="utf-8").strip()
        return texts[str(path)]
    return text


def trip_truth(cells: Iterable[Mapping], *, episode: Optional[Callable] = None,
               nodes: Optional[Callable] = None) -> Dict[str, dict]:
    """{trip: {"ids", "coords", "missing"}}: what ``leak_scan.truth_items`` would read of the trip's truth dumps that
    exists before a run: every episode row of its cells, its start, goal and footprint id (``episode``:
    ``mapnav_runner.truth.episode``), and every cell's node table, by the cell's own reading (``nodes(cell)``:
    ``run_nodes``). What cannot be read is named in "missing" (anything raised: the scan fails closed)."""
    from mapnav_runner import leak_scan as L
    if episode is None:
        from mapnav_runner import truth as RT
        episode = RT.episode
    if nodes is None:
        nodes = run_nodes()
    out: Dict[str, dict] = {}
    for c in cells:
        t = out.setdefault(c["trip"], {"ids": set(), "coords": set(), "missing": [], "_rows": {}, "_tables": set()})
        if c["episode"] not in t["_rows"]:
            try:
                t["_rows"][c["episode"]] = episode(c["episode"])
            except Exception as e:               # noqa: BLE001 -- unread is not covered, whatever the cause
                t["_rows"][c["episode"]] = None
                t["missing"].append(f"episode {c['episode']}: {type(e).__name__}")
        row = t["_rows"][c["episode"]]
        if row is None:
            continue
        try:
            got = nodes(c)
            world = None if got is None else {str(k): list(v) for k, v in got.items()}
        except Exception as e:                   # noqa: BLE001
            t["missing"].append(f"nodes of {c['episode']} (cell {c.get('id', '?')}): {type(e).__name__}")   # never
            world = None                         # its words: a refusal may name a sealed goal's place
        seen = (c["episode"], json.dumps(world, sort_keys=True))
        if seen in t["_tables"]:
            continue
        t["_tables"].add(seen)
        items = L.truth_items({"start_pose": row.get("start"), "goal": row.get("goal"), "nodes_world": world,
                               "ref_footprint_id": row.get("ref_footprint_id")})
        t["ids"].update(items["ids"])
        t["coords"].update(tuple(x) for x in items["coords"])
    return {k: {"ids": sorted(v["ids"]), "coords": sorted(v["coords"]), "missing": sorted(set(v["missing"]))}
            for k, v in out.items()}


def items_of(truths: Mapping[str, dict], trips: Iterable[str]) -> dict:
    """The scan's items (``leak_scan.truth_items``' form) over ``trips``: the truth keys, their ids and points."""
    from mapnav_runner import leak_scan as L
    ids, coords = set(), set()
    for t in trips:
        ids.update(truths[t]["ids"])
        coords.update(tuple(x) for x in truths[t]["coords"])
    return {"keys": list(L.TRUTH_KEYS), "ids": sorted(ids), "coords": sorted(coords)}


def read_text(base: Path, entry: Mapping) -> str:
    """A text file of the input, read whole as UTF-8, its bytes checked against its sha256 (ValueError if not)."""
    data = (base / entry["file"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != entry.get("sha256"):
        raise ValueError(f"{entry['file']}: not the bytes its sha256 names")
    return data.decode("utf-8")


def scan(kind: str, cells: List[dict], truths: Mapping[str, dict], texts: List[dict], commit: str,
         level_text: Optional[Callable[[Mapping], Optional[str]]] = None) -> dict:
    """The result (module docstring). ``texts``: [{"id", "unit" (a cell id, kind rendered; a source key, kind
    sources), "trips" (whose truth it is scanned against), "read" (a callable giving the text)}]. ``level_text``
    (kind rendered; ``run_level_text``): a cell whose run reads a level text is covered only when one of its rendered
    texts holds that text whole (the coordinator, 18 Dec: so "covered" means the level text was scanned as sent)."""
    from mapnav_runner import leak_scan as L
    bad_trips = {t for t, v in truths.items() if v["missing"]}
    hits, not_covered, scanned = [], {}, {}
    by_id = {c["id"]: c for c in cells}
    levels: Dict[str, tuple] = {}            # cell id: (its level text or None, why it could not be read)
    held: Dict[str, bool] = {}               # cell id: one of its rendered texts holds its level text whole
    for tx in texts:
        unit = tx["unit"]
        scanned.setdefault(unit, True)
        lacking = sorted(set(tx["trips"]) - set(truths))
        if lacking or set(tx["trips"]) & bad_trips:
            scanned[unit] = False
            not_covered.setdefault(unit, f"the truth of {', '.join(sorted((set(tx['trips']) & bad_trips) | set(lacking)))}"
                                         " was not read whole")
            continue
        try:
            text = tx["read"]()
        except (OSError, ValueError, UnicodeDecodeError) as e:
            scanned[unit] = False
            not_covered.setdefault(unit, f"{tx['id']} not read: {e}")
            continue
        for h in L.scan_text(text, items_of(truths, tx["trips"])):
            hits.append({"text": tx["id"], "trips": sorted(tx["trips"]), "what": h["what"],
                         **({"key": h["match"]} if h["what"] == "truth_key" else {})})
        if kind == "rendered" and level_text is not None and unit in by_id:
            if unit not in levels:
                try:
                    got = level_text(by_id[unit])
                    # an empty level text is refused as unread, never held by every text ("" is in any; Gemini)
                    levels[unit] = (got, None) if got is None or got.strip() else (None, "an empty level text")
                except Exception as e:        # noqa: BLE001 -- unread is not covered; its words are not kept
                    levels[unit] = (None, type(e).__name__)
            want = levels[unit][0]
            held[unit] = held.get(unit, False) or (want is not None and want in text)
    if kind == "rendered":
        whole: Dict[str, bool] = {}
        for c in cells:
            ok = scanned.get(c["id"], False)
            if not ok:
                not_covered.setdefault(c["id"], "no text of this cell in the index")
            elif level_text is not None:
                want, why = levels.get(c["id"], (None, "no text read"))
                if why:
                    ok = False
                    not_covered.setdefault(c["id"], f"its level text could not be read: {why}")
                elif want is not None and not held.get(c["id"]):
                    ok = False
                    not_covered.setdefault(c["id"], "its level text is in none of its rendered texts")
            whole[c["_key"]] = whole.get(c["_key"], True) and ok
        covered = sorted(k for k, ok in whole.items() if ok)
    else:
        want = sorted({s for c in cells for s in c["_sources"]})
        for s in want:
            if not scanned.get(s, False):
                not_covered.setdefault(s, "no file of this source")
        covered = [s for s in want if scanned.get(s, False)]
    return {"kind": kind, "coordinate_rule": L.COORD_RULE, "commit": commit, "hits": len(hits), KINDS[kind]: covered,
            "hit_places": hits, "not_covered": [{"key": k, "why": v} for k, v in sorted(not_covered.items())],
            "texts": len(texts), "trips": len(truths)}


def rendered_texts(index_path: Path, cells: List[dict]) -> tuple:
    """(texts, commit, not texts) of W4's index: each cell's texts, scanned against its trip's truth; a cell the plan
    does not hold is refused (another plan's render)."""
    index = json.loads(index_path.read_text(encoding="utf-8"))
    if index.get("schema") != INDEX_SCHEMA:
        raise SystemExit(f"refused: {index_path} is not a {INDEX_SCHEMA} index")
    by_id = {c["id"]: c for c in cells}
    base, texts, others = index_path.parent, [], {"pictures": 0, "at_run_time": 0}
    for ic in index.get("cells") or []:
        cell = by_id.get(ic.get("cell"))
        if cell is None:
            raise SystemExit(f"refused: the index renders cell {ic.get('cell')!r}, which the plan does not hold")
        if ic.get("trip") not in (None, cell["trip"]) or ic.get("episode") not in (None, cell["episode"]):
            raise SystemExit(f"refused: the index's cell {ic['cell']} names another trip or episode than the plan's")
        if ic.get("static_key") != cell["_key"]:          # W4: every entry carries its static key (the driver's)
            raise SystemExit(f"refused: the index's cell {ic['cell']} has the static key {ic.get('static_key')!r}, "
                             f"the driver's is {cell['_key']!r}")
        for t in ic.get("texts") or []:
            texts.append({"id": f"{ic['cell']}/{t['name']}", "unit": ic["cell"], "trips": [cell["trip"]],
                          "read": (lambda t=t: read_text(base, t))})
        others["pictures"] += len(ic.get("pictures") or [])
        others["at_run_time"] += len(ic.get("at_run_time") or [])
    return texts, index.get("round"), others


def source_texts(path: Path, cells: List[dict]) -> tuple:
    """(texts, commit) of a sources file: each source's files, scanned against the truth of every trip whose cells
    have that source (a level text or a form: all of them; a request or a K start text: its own)."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    trips: Dict[str, set] = {}
    for c in cells:
        for s in c["_sources"]:
            trips.setdefault(s, set()).add(c["trip"])
    texts = []
    for key, files in (doc.get("sources") or {}).items():
        if key not in trips:
            raise SystemExit(f"refused: the sources file names {key!r}, a source no cell of the plan has")
        for k, entry in enumerate(files if isinstance(files, list) else [files]):
            texts.append({"id": f"{key}#{k}", "unit": key, "trips": sorted(trips[key]),
                          "read": (lambda e=entry: read_text(path.parent, e))})
    return texts, doc.get("commit")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--driver", type=Path, required=True, help="the checkout's scripts/clean_round.py")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--rendered", type=Path, help="W4's index.json (kind rendered)")
    group.add_argument("--sources", type=Path, help="the sources file (kind sources)")
    ap.add_argument("--commit", help="the round's code the texts were made from (kind sources; checked otherwise)")
    ap.add_argument("--truth", type=Path, help="the trips' truth as JSON (default: read by mapnav_runner.truth)")
    ap.add_argument("--checkout", type=Path, help="the round's checkout (default: the driver's repository)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    head = use_checkout((a.checkout or a.driver.resolve().parent.parent).resolve())
    from mapnav_runner import leak_scan as L
    if getattr(L, "COORD_RULE", None) is None:
        raise SystemExit(f"refused: the checkout's leak scan ({L.__file__}) names no coordinate rule: it is older than "
                         "rule 2, so its texts would be scanned by another rule than the round's runs")
    cells = plan_cells(load_driver(a.driver), a.plan)
    level = run_level()                   # one lookup of the run's level files, for the nodes and the level texts
    truths = (json.loads(a.truth.read_text(encoding="utf-8")) if a.truth
              else trip_truth(cells, nodes=run_nodes(level=level)))
    level_text = None
    if a.rendered:
        texts, commit, others = rendered_texts(a.rendered, cells)
        if a.commit and commit != a.commit:
            raise SystemExit(f"refused: the index was made on {commit}, not {a.commit}")
        kind, level_text = "rendered", run_level_text(level=level)
    else:
        (texts, commit), others = source_texts(a.sources, cells), {}
        commit = a.commit or commit
        kind = "sources"
    if not commit:
        raise SystemExit("refused: no commit names the round's code the texts were made from")
    if not re.fullmatch(r"[0-9a-f]{40}", str(commit)):
        raise SystemExit(f"refused: the texts' commit {commit!r} is not a whole commit id (40 hex characters): a "
                         "prefix could name two commits")
    if head is None:
        raise SystemExit("refused: the checkout whose truth is read is not a git checkout: its commit cannot be "
                         "matched to the texts'")
    if head != commit:
        raise SystemExit(f"refused: the texts were made on {commit}, the checkout whose truth is read is at {head}")
    doc = {**scan(kind, cells, truths, texts, commit, level_text), "not_texts": others}
    a.out.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    field = KINDS[kind]
    want = len({c["_key"] for c in cells}) if kind == "rendered" else len({s for c in cells for s in c["_sources"]})
    print(f"static leak scan, kind {kind}: {doc['texts']} texts of {len(cells)} cells over {doc['trips']} trips; "
          f"{field} scanned whole {len(doc[field])} of {want}; hits {doc['hits']}")
    if doc["hits"]:
        print(f"STATIC LEAK SCAN: {doc['hits']} HIT(S): " + "; ".join(f"{h['text']} ({h['what']})"
                                                                      for h in doc["hit_places"][:10]), file=sys.stderr)
    for nc in doc["not_covered"][:10]:
        print(f"not covered: {nc['key']}: {nc['why']}", file=sys.stderr)
    return 0 if not doc["hits"] and len(doc[field]) == want else 1


if __name__ == "__main__":
    sys.exit(main())
