"""``./mapnav compare``: the statistics of scored runs (the numbers are ``mapnav_eval.score``'s: ``row_summaries``,
``pair_records``, ``paired_difference``; this command finds the records and prints them).

    ./mapnav compare --runs DIR [--runs DIR ...] [--setting S] [--split dev|test] [--json]
    ./mapnav compare --runs DIR ... --a CONDITION --b CONDITION [--setting S] [--split dev|test] [--json]

The records are every scored episode record (``evaluation/episode_record.json``, written only by the scorer) under
each ``--runs`` folder, each file once (a folder named twice, or inside another named, is read once); one run is
counted once: two record files that claim one run id (a folder and a copy of it, a record copied and edited) are
refused, naming both paths and saying whether their bytes are the same (the same run given twice) or differ (two
different records claim one run id), never one of them kept (``duplicate_run_refusal``); their scoring meta
(``episode_scoring.json``) is read for the rows' cap tables and for pairing. A record that is there but unreadable is
refused, naming it, never skipped, and so is, first, a file that is no episode record a row can hold (no ids or
outcome object, or a run id that is missing, null, not a string or empty: ``mapnav_eval.score.record_refusal``, the
check ``./mapnav arrivals`` makes). So is, in both modes, a
record whose run folder does not match its finalized ``manifest.json`` (``run_manifest.verify``: no manifest, an open
one, a missing, changed or unlisted file), and a record of a comparison run whose leak scan found truth, was
incomplete or is not recorded (``mapnav_eval.score.integrity_refusals``); a diagnostic record with a leak hit is
warned about on stderr.

Each setting is its own table (owner decision R2 c, MAINTAINING.md rule 7.12), in a fixed order (``TABLES``): setting U
(unknown start) first, the primary table; then setting K, the localization upper bound (the same method with the start
pose on the map as an extra input, owner 2026-10-22); then each labelled oracle row (a reference bound, or a harness
told part of the truth; named with its channels); a row never joins another setting's. ``--setting S`` keeps only that
setting's records. The development and
the test areas are reported apart (owner decision O24): a record's split is its episode id's (``inputs.EPISODE_RE``),
the development areas' tables come first, then the test areas' (each heading names its split), a row never joins
records of the other split, and a paired comparison whose rows span both is refused until ``--split`` names one; a
record whose episode id names no split (an older record) is tabled as before, under no split.

Without ``--a``/``--b``: one table per setting, each headed by its line, and in it one block per row (a condition, owner
decision O59: its method, code, variant and row label, named as ``mapnav_eval.score.condition_names`` names it, at one
setting and map level) with n episodes and n runs, the success rate, SPL, the false-arrival rate (with its runs
"not recorded") and their intervals, the start check (its runs passed, failed, given, not applicable: setting U of a
map-free harness, ``gate.not_applicable_gate``, never counted as passed; or not recorded), in setting U the blind bar
beside it (``blind_bars``, P24, P25: per area, level and share the best single fixed point's pass rate over the
level's episodes, held out: chosen on one half of the episodes and tested on the other, both ways, the halves fixed by
each requested start; with the row's raw pass rate there and the chance-corrected score (pass - bar) / (1 - bar); the
in-sample bar kept as a diagnostic; read from this machine's truth, or why not), in setting K the pointing check (``pointing_summary``, P24: report.json's
``pointing_check`` of each run, the first localization's error against the given start), the inputs the row's method
read (map, start pose) as each of its runs recorded them (report.json's ``inputs_used``, written from the harness's
contract when the run ran: ``designs.Design.inputs_used``; an old row is described by its own runs, never by the
contract in this checkout; "not recorded" for a run whose report.json keeps none, and the counts when the row's runs
differ), the mean list-equivalent cost and the end-reason counts; every row's runs share one identity (config,
perception, skill library, camera rig) and one cap table (``mapnav_eval.run_config.cap_table``, which their scoring
metas' run rules hold: ``mapnav_eval.score.check_record_row``), else the command refuses in one line, naming the row
and, for cap tables, each table; a record whose scoring meta records no cap table (made before run rules were
recorded) is refused as one without a config_sha256 is. A condition and its name are read over every record read,
before ``--setting`` or ``--split`` keeps some (``mapnav_eval.score.known_snapshots``, ``condition_names``), so no
filter changes either. With ``--a`` and ``--b`` (each a condition: its name as the tables print it, or METHOD or
METHOD/LABEL when that names one condition of the records the filters keep, ``condition_arg``; no label is the null
label): the paired comparison, inside one setting: when the two rows' records span more than one
setting the command refuses and asks for ``--setting`` (pairing joins on the setting, but one difference over several
settings' pairs would join their tables); pairing's refusals are passed on in one line, and a difference without
enough paired episodes for its interval is refused (``stats.MIN_PAIRED_EPISODES``); a record that can never be paired
(an older schema, a seed or repeat not recorded) is set aside, never refusing the others, and the comparison says how
many and why (``set_aside`` in the JSON). The bootstrap's seed and resample count are printed with every interval and
recorded in the JSON.

A row is of one purpose (``mapnav_eval.score.run_purpose``: its runs' scoring metas' ``params.purpose``, comparison
when one names none; one that names a purpose not in ``mapnav_eval.run_config.PURPOSES`` is refused; round 1, B1): the comparison rows are printed as above, and the rows of diagnostic runs (and of
any other purpose but comparison) after all of them, under a heading that says they are diagnostic and never part of
a comparison, each such row's line naming its purpose; a diagnostic run is never averaged into the comparison row of
its condition, setting and level. The JSON carries each row's ``purpose`` and each table's. With ``--a``/``--b``, a
condition whose runs are of comparison and of another purpose is paired on its comparison runs only; the others are
not paired, and the comparison lists them (``one_purpose_per_side``; ``other_purpose`` in the JSON). A condition of
one purpose pairs as before.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import List, Optional, Tuple

from .exits import EXIT_OK, say_refused
from .run_records import read_json

RECORD_GLOB = "**/evaluation/episode_record.json"
# The tables, in order: (the table's id, which settings it holds, its heading). Setting U is the primary table; K is the
# localization upper bound (the same method with the start pose given, owner 2026-10-22); a labelled oracle row is a
# reference bound or a harness told part of the truth; any other setting (an old record's) comes last, under its own
# name.
PRIMARY, UPPER_BOUND, ORACLE, OTHER = "primary", "localization_upper_bound", "oracle_row", "other"
TABLE_TITLES = {
    PRIMARY: ("setting U (unknown start: the method locates itself; the start check: its first localization's map "
              "point within the radius holding a share of G* around the true start, an old record's one of the nodes "
              "nearest it): the primary table"),
    UPPER_BOUND: ("setting K (the start pose on the map given at t = 0): the localization upper bound, the same "
                  "method with the start pose as an extra input; never joined with setting U"),
    ORACLE: ("setting {setting}: a labelled oracle row (it reads truth through its oracle channels: a reference bound, "
             "or a harness told part of the truth)"),
    OTHER: "setting {setting}"}


SPLITS = ("dev", "test")                        # the order of the splits' tables (owner decision O24)
SPLIT_TITLES = {"dev": "development areas", "test": "test areas (reported apart from the development areas)"}


def split_of(record: dict) -> Optional[str]:
    """A record's split (dev or test): its episode id's (``inputs.parse_episode_id``); None for an id that names
    none."""
    from .inputs import parse_episode_id
    try:
        return parse_episode_id(str((record.get("ids") or {}).get("episode_id")))[2]
    except ValueError:
        return None


def by_split(records) -> List[Tuple[Optional[str], List[dict]]]:
    """The records grouped by split, in the tables' order (``SPLITS``, then no split)."""
    groups: dict = {}
    for r in records:
        groups.setdefault(split_of(r), []).append(r)
    return [(s, groups[s]) for s in (*SPLITS, None) if s in groups]


def table_of(setting) -> Tuple[int, str]:
    """(its place in the order, the table's id) of a setting."""
    if setting == "U":
        return 0, PRIMARY
    if setting == "K":
        return 1, UPPER_BOUND
    if isinstance(setting, str) and setting.startswith("oracle-"):
        return 2, ORACLE
    return 3, OTHER


def add_parser(sub) -> None:
    p = sub.add_parser("compare")
    p.add_argument("--runs", action="append", default=[], metavar="DIR")
    p.add_argument("--results", action="append", default=[], metavar="FILE",
                   help="an experiment's <stem>.results.jsonl: the run folders of its done runs (``experiment``)")
    p.add_argument("--a", metavar="CONDITION")
    p.add_argument("--b", metavar="CONDITION")
    p.add_argument("--setting", metavar="S", help="only the records of this setting (U, K or oracle-<what>)")
    p.add_argument("--split", choices=SPLITS, help="only the records of the development (dev) or the test areas")
    p.add_argument("--json", action="store_true")


def row_of(text: str) -> Tuple[str, Optional[str]]:
    method, sep, label = text.partition("/")
    if not method or (sep and not label):
        raise ValueError(f"a row is METHOD or METHOD/LABEL, not {text!r}")
    return method, (label if sep else None)


def condition_arg(names: dict, text: str, present: Optional[set] = None) -> tuple:
    """The condition ``--a`` or ``--b`` names (owner decision O59): one of ``names`` ({condition: name},
    ``mapnav_eval.score.condition_names`` of every record read, so a name never depends on a filter), or METHOD or
    METHOD/LABEL (``row_of``) when that names one condition among ``present`` (the conditions of the records the
    filters keep; default every one of ``names``); ValueError when it names none or several (each named)."""
    by_name = {name: cond for cond, name in names.items()}
    if text in by_name:
        return by_name[text]
    method, label = row_of(text)
    among = list(names) if present is None else [c for c in names if c in present]
    found = sorted((c for c in among if c[0] == method and c[3] == label), key=str)
    if len(found) == 1:
        return found[0]
    if not found:
        raise ValueError(f"{text!r} names no condition of these records; they are: "
                         + "; ".join(sorted(names[c] for c in among)))
    raise ValueError(f"{text!r} names {len(found)} conditions (owner decision O59: one condition's runs share their "
                     "code and their models): " + "; ".join(names[c] for c in found) + "; give one of these names")


def duplicate_run_refusal(found) -> Optional[str]:
    """Why the record files ``found`` ([(path, record)], each file once) cannot be read together, or None: two files
    or more claim one run id (``mapnav_eval.score.duplicate_runs``), so one run would be counted twice. Each such run id
    is named with every path, and whether the files' bytes are the same ("the same run given twice": a folder and a
    copy of it) or differ ("two different records claim one run id"). Both are refused; neither file is kept."""
    from mapnav_eval.score import duplicate_runs
    found = list(found)
    twice = duplicate_runs([record for _, record in found])
    if not twice:
        return None
    words = []
    for rid, idx in twice[:5]:
        paths = sorted((Path(found[i][0]) for i in idx), key=str)
        same = len({p.read_bytes() for p in paths}) == 1
        what = ("the same run given twice (their bytes are the same)" if same else
                "two different records claim one run id (their bytes differ)")
        words.append(f"run_id {rid!r} in {len(paths)} files, {what}: " + ", ".join(map(str, paths)))
    return (f"{len(twice)} run id(s) claimed by two record files or more; one run is counted once: "
            + " | ".join(words))


def load_records(dirs) -> Tuple[List[dict], dict]:
    """(records, {run_id: scoring meta}) of every scored record under ``dirs``, each file once. ValueError for a
    missing folder, an unreadable record, a file that is no episode record a row can hold (``mapnav_eval.score.
    record_refusal``, the check ``./mapnav arrivals`` makes: no ids or outcome object, no run id; checked first, naming
    the file), a run folder that does not match its manifest (each named), two record files that claim one run id
    (``duplicate_run_refusal``), a run whose scoring meta names an unknown purpose (``run_purpose``) or a comparison
    record that no comparison takes (``mapnav_eval.score.integrity_refusals``: a leak scan not clean, an unverified
    picture, an unpinned client text, a parse cache entry changed under its run, ...), each named with its own reason
    first."""
    from mapnav_eval.score import integrity_refusals, record_refusal, run_purpose, scoring_meta_index
    from .run_manifest import verify
    files, meta = {}, {}
    for d in dirs:
        d = Path(d)
        if not d.is_dir():
            raise ValueError(f"--runs {d}: not a folder")
        for f in sorted(d.glob(RECORD_GLOB)):
            files.setdefault(f.resolve(), f)
    records = [read_json(f) for f in files.values()]
    for f, r in zip(files.values(), records):    # first: a file that is no record is named as such
        why = record_refusal(r)
        if why:
            raise ValueError(f"{f}: {why}")
    for d in dirs:
        meta.update(scoring_meta_index(Path(d)))
    unsealed = [why for f in files.values() for why in [verify(f.parent.parent)] if why]
    if unsealed:
        raise ValueError(f"{len(unsealed)} run(s) not as they were finalized: " + " | ".join(unsealed[:5]))
    twice = duplicate_run_refusal(zip(files.values(), records))
    if twice:
        raise ValueError(twice)
    refused = integrity_refusals(records, meta)
    if refused:
        raise ValueError("; ".join(f"{r['run_id']}: {r['why']}" for r in refused[:5])
                         + f" ({len(refused)} comparison record(s) that no comparison takes, each for its own reason: "
                         "mapnav_eval.score.integrity_refusal)")
    from .run_records import scoring_refused_runs
    unscored, unreadable = scoring_refused_runs(dirs)   # round 3, R: a run never scored is in no row; say how many
    if unreadable:
        print(f"warning: {len(unreadable)} run folder(s) under the folders read have a report.json that cannot be read "
              "(a run still being written, or one killed while it wrote): " + "; ".join(
                  u["run_folder"] for u in unreadable[:5]), file=sys.stderr)
    if unscored:
        print(f"warning: {len(unscored)} run folder(s) under the folders read were refused for scoring and are in no "
              f"row (./mapnav arrivals lists them): " + "; ".join(f"{u['run_folder']} ({u['type']})"
                                                       for u in unscored[:5]), file=sys.stderr)
    for r in records:
        integrity = r.get("integrity") or {}
        if run_purpose(r, meta) == "comparison":
            continue
        if integrity.get("leak_scan") == "hits":
            print(f"warning: diagnostic run {(r.get('ids') or {}).get('run_id')}: its leak scan found truth in "
                  "what the method sent its models", file=sys.stderr)
        if integrity.get("channel_reads") == "hits":
            print(f"warning: diagnostic run {(r.get('ids') or {}).get('run_id')}: the simulator served it a channel "
                  "above the method's privilege", file=sys.stderr)
        if integrity.get("parse_cache_changed") is not None or integrity.get("parse_cache_unchecked") is not None:
            print(f"warning: diagnostic run {(r.get('ids') or {}).get('run_id')}: the parse cache entry its map reading "
                  "was planned from changed under it, or its check raised: the reading its identity names may not be "
                  "the one it ran on", file=sys.stderr)
    return records, meta


def bodies_apart(records: List[dict]) -> List[dict]:
    """The records with one condition per body: where one condition's records ran on two bodies or more (the execution
    ladder's rungs, fw-15: E0 point, E1 capsule, E3 go2 share a config), each of them gets its body in its row
    label ("<label>, body <body>"), so compare never pools a route-only run with a robot's and ``--a``/``--b`` can pair
    two rungs. A condition on one body keeps its label: such records read and are named as before."""
    from mapnav_eval.score import condition_of, known_snapshots
    known = known_snapshots(records)
    bodies: dict = {}
    for r in records:
        bodies.setdefault(condition_of(r, known), set()).add((r.get("ids") or {}).get("body"))
    out = []
    for r in records:
        if len(bodies[condition_of(r, known)]) > 1:
            ids = r.get("ids") or {}
            label = ", ".join(str(x) for x in (ids.get("row_label"), f"body {ids.get('body')}") if x)
            r = {**r, "ids": {**ids, "row_label": label}}
        out.append(r)
    return out


def _row_key(record: dict, meta: dict, known=None) -> tuple:
    """The row a record joins (``mapnav_eval.score.row_purpose_key``: its row key and its run's purpose)."""
    from mapnav_eval.score import row_purpose_key
    return row_purpose_key(record, meta, known)


def start_checks(records) -> dict:
    """{start check: runs} over records that are not class D (``row_summaries`` counts the same runs), from each
    record's ``localization.initial.gate`` (``gate.start_check``: passed, failed, given, not_applicable,
    not_recorded)."""
    from .gate import START_CHECKS, start_check
    counts = dict.fromkeys(START_CHECKS, 0)
    for r in records:
        if r.get("failure_class") == "D":
            continue
        counts[start_check(((r.get("localization") or {}).get("initial") or {}).get("gate"))] += 1
    return counts


def start_check_reasons(records) -> list:
    """The reasons of the not-applicable start checks over records that are not class D, as ``start_checks`` counts
    them (map-free, or localization-free: ``gate.not_applicable_gate``), sorted, each once."""
    from .gate import is_not_applicable
    gates = [((r.get("localization") or {}).get("initial") or {}).get("gate") for r in records
             if r.get("failure_class") != "D"]
    return sorted({str(g.get("reason")) for g in gates if is_not_applicable(g) and g.get("reason")})


def blind_bars(records) -> list:
    """The blind bars (P24, P25: ``gate.level_blind_bar``) beside a setting-U row's start check, for the row's records
    judged by ground_share (``mapnav_eval.score.record_start_check_rule``) that are not class D: one per area, map level
    and share, keyed on each record's ``ids.map_level`` (its label and its warp's floor; the starts are the requested
    starts of the episode rows its episode ids name, so a ladder rung run from another level's episodes is that rung's
    bar over those starts) and on the share its records were judged at (``record_start_check_share``: a row never holds
    two, ``check_start_check_rules``); a run that never localized fails ground_share's start check and counts with them
    (``_never_localized_share``), so the raw pass rate's runs are ``start_check_passed``'s. The bars are over every
    episode of the levels the records' episode ids name (the area's episode rows of those levels, not only the episodes
    the row ran); the raw pass rate is over the row's runs. Each carries the held-out bar (the one printed beside the
    start check), the in-sample bar (a diagnostic), the start check's raw pass rate over those records (``start_check``:
    passed over passed and failed; null when none was either) and the chance-corrected score (``mapnav_eval.score.chance_corrected``
    with the held-out bar). One whose truth this machine cannot read (an area not prepared, a level with no warp, a
    record whose episode id names no area) says why, never a number. A row judged by another rule, or whose start check
    does not apply, has none ([])."""
    from mapnav_eval.score import GROUND_SHARE_RULE, chance_corrected, record_start_check_rule, record_start_check_share
    from .gate import level_blind_bar, start_check
    from .inputs import parse_episode_id
    mine_u = [r for r in records if r.get("failure_class") != "D" and (r.get("ids") or {}).get("setting") == "U"]
    judged = {record_start_check_share(r) for r in mine_u if record_start_check_rule(r) == GROUND_SHARE_RULE}
    keys: dict = {}
    for r in mine_u:
        ids = r.get("ids") or {}
        if record_start_check_rule(r) == GROUND_SHARE_RULE:
            share = record_start_check_share(r)
        else:
            share = _never_localized_share(r, judged)
            if share is None:
                continue
        try:
            area, ep_level, split = parse_episode_id(str(ids.get("episode_id")))
        except ValueError:
            keys.setdefault((None, ids.get("map_level"), None, share), ([], set()))[1].add(str(ids.get("episode_id")))
            continue
        mine = keys.setdefault((area, ids.get("map_level") or ep_level, split, share), ([], set()))
        mine[0].append(r)
        mine[1].add(ep_level)
    out = []
    for (area, level, split, share), (mine, seen) in sorted(keys.items(), key=lambda kv: str(kv[0])):
        if area is None:
            out.append({"area": None, "level": level, "share": share, "status": "not computed",
                        "why": f"episode id {sorted(seen)[0]!r} names no area"})
            continue
        words = [start_check(((r.get("localization") or {}).get("initial") or {}).get("gate")) for r in mine]
        judged = words.count("passed") + words.count("failed")
        check = {"passed": words.count("passed"), "judged": judged,
                 "pass_rate": words.count("passed") / judged if judged else None}
        try:
            bar = level_blind_bar(area, level, split, episode_levels=tuple(sorted(seen)), share=share)
        except (OSError, ValueError) as exc:          # no truth on this machine, a G* the rule refuses
            why = " ".join(str(exc).split())
            corrected = chance_corrected(check["pass_rate"], None)
            if check["pass_rate"] is not None:
                corrected["why"] = f"no held-out blind bar: its truth cannot be read here ({why})"
            out.append({"area": area, "level": level, "share": share, "status": "not computed", "why": why,
                        "start_check": check, "chance_corrected": corrected})
            continue
        corrected = chance_corrected(check["pass_rate"], bar["held_out"]["bar"])
        if bar["held_out"]["bar"] is None and check["pass_rate"] is not None:
            corrected["why"] = f"no held-out blind bar: {bar['held_out']['why']}"
        out.append({**bar, "status": "computed", "start_check": check, "chance_corrected": corrected})
    return out


def _never_localized_share(record, judged: set):
    """The share a setting-U run that never localized counts at beside the blind bar: it failed the start check under
    ground_share (``scoring.scoring_gate``: the rule it never met; ``start_check_passed`` counts it failed), so it joins
    the row's share (``judged``, the shares of the row's ground_share records: one at most, ``check_start_check_rules``),
    else its own gate's share (P24's 0.2 when it names none). None for any other record."""
    from mapnav_eval.score import GROUND_SHARE_RULE, NEVER_LOCALIZED_REASON, P24_GROUND_SHARE
    gate = ((record.get("localization") or {}).get("initial") or {}).get("gate")
    if not isinstance(gate, dict) or gate.get("reason") != NEVER_LOCALIZED_REASON \
            or gate.get("rule") != GROUND_SHARE_RULE:
        return None
    if len(judged) == 1:
        return next(iter(judged))
    share = gate.get("share")
    return float(share) if isinstance(share, (int, float)) and not isinstance(share, bool) else P24_GROUND_SHARE


def recorded_pointing(dirs) -> dict:
    """{run_id: report.json's pointing_check} for every scored record under ``dirs`` whose run recorded one (setting K,
    P24: ``scoring.pointing_check``)."""
    out = {}
    for d in dirs:
        for f in sorted(Path(d).glob(RECORD_GLOB)):
            check = read_json(f.parent.parent / "report.json", default={}).get("pointing_check")
            if isinstance(check, dict):
                out[(read_json(f).get("ids") or {}).get("run_id")] = check
    return out


def pointing_summary(records, recorded: dict) -> dict:
    """Setting K's pointing check over a row's records that are not class D (``recorded_pointing``): the runs judged,
    their mean error in metres and in map fractions, the largest error in metres, and the runs with no localization
    with a map point, unjudged or not recorded."""
    checks = [recorded.get((r.get("ids") or {}).get("run_id")) for r in records if r.get("failure_class") != "D"]
    judged = [c for c in checks if c and c.get("status") == "judged"]
    m = [c["error_m"] for c in judged]
    return {"runs": len(checks), "judged": len(judged),
            "mean_error_m": round(sum(m) / len(m), 2) if m else None, "max_error_m": max(m) if m else None,
            "mean_error_frac": (round(sum(c["error_frac"]["norm"] for c in judged) / len(judged), 5)
                                if judged else None),
            "no_map_point": sum(1 for c in checks if c and c.get("status") == "no_map_point"),
            "unjudged": sum(1 for c in checks if c and c.get("status") == "unjudged"),
            "not_recorded": sum(1 for c in checks if not c)}


INPUT_KEYS = ("map", "start_pose")                   # report.json's inputs_used (designs.Design.inputs_used)


def recorded_inputs(dirs) -> dict:
    """{run_id: what the run recorded its method read} for every scored record under ``dirs``: report.json's
    ``inputs_used`` ({map, start_pose}) in the record's run folder, None when the run's report.json keeps none (an older
    run). ValueError, naming the file, for a report.json that is unreadable or whose
    ``inputs_used`` is not {map: bool, start_pose: bool} (MAINTAINING.md rule 3.7: never read as missing)."""
    out = {}
    for d in dirs:
        for f in sorted(Path(d).glob(RECORD_GLOB)):
            run = f.parent.parent
            report = read_json(run / "report.json", default={})
            used = report.get("inputs_used")
            if used is not None and not (isinstance(used, dict) and set(used) == set(INPUT_KEYS)
                                         and all(isinstance(used[k], bool) for k in INPUT_KEYS)):
                raise ValueError(f"{run / 'report.json'}: inputs_used is not {{map, start_pose}} of booleans: "
                                 f"{used!r}")
            out[(read_json(f).get("ids") or {}).get("run_id")] = None if used is None else dict(used)
    return out


def inputs_used(records, recorded: dict) -> dict:
    """What a row's runs recorded their method read: ``inputs_used`` (the one value every run recorded; None when
    they differ or none recorded it) and ``inputs_used_runs`` ([{inputs_used, n_runs}], each value with its runs,
    None for not recorded), over the row's records that are not class D."""
    counts: dict = {}
    for r in records:
        if r.get("failure_class") == "D":       # as start_checks: the runs row_summaries counts
            continue
        used = recorded.get((r.get("ids") or {}).get("run_id"))
        key = None if used is None else tuple(used[k] for k in INPUT_KEYS)
        counts[key] = counts.get(key, 0) + 1
    if not counts:
        return {"inputs_used": None, "inputs_used_runs": []}
    runs = [{"inputs_used": None if key is None else dict(zip(INPUT_KEYS, key)), "n_runs": n}
            for key, n in sorted(counts.items(), key=lambda kv: (kv[0] is None, str(kv[0])))]
    one = runs[0]["inputs_used"] if len(runs) == 1 else None
    return {"inputs_used": one, "inputs_used_runs": runs}


def tabled(summaries, records, recorded: Optional[dict] = None, known=None, pointing: Optional[dict] = None, *,
           meta: dict) -> list:
    """The row summaries in table order (``table_of``; within a table, ``row_summaries``' order), each with its table
    (``table``), its start checks (``start_check``), in setting U the blind bar beside them (``blind_bar``:
    ``blind_bars``), in setting K the pointing check (``pointing_check``: ``pointing_summary`` of ``pointing``,
    ``recorded_pointing``' map) and the inputs its runs recorded their method read (``inputs_used``,
    ``inputs_used_runs``: ``recorded`` is ``recorded_inputs``' map; none given: not recorded), each record's row read
    with ``known`` (``mapnav_eval.score.known_snapshots`` of every record read) and its purpose with ``meta`` (the
    records' scoring metas, as ``row_summaries`` was given them; required, since without it every run would read as a
    comparison run), so a row's start checks and inputs are its own purpose's runs only."""
    by_row = {}
    for r in records:
        by_row.setdefault(_row_key(r, meta, known), []).append(r)
    from mapnav_eval.score import COMPARISON_PURPOSE, ROW_KEY
    out = []
    for i, row in enumerate(summaries):
        key = tuple(row.get(k) for k in ROW_KEY) + (row.get("purpose", COMPARISON_PURPOSE),)
        order, table = table_of(row.get("setting"))
        mine = by_row.get(key, [])
        bars = blind_bars(mine) if row.get("setting") == "U" else []
        beside = ({"blind_bar": bars} if bars else
                  {"pointing_check": pointing_summary(mine, pointing or {})} if row.get("setting") == "K" else {})
        out.append((order, str(row.get("setting")), i, {**row, "table": table,
                                                         "start_check": start_checks(mine),
                                                         "start_check_reasons": start_check_reasons(mine),
                                                         **beside, **inputs_used(mine, recorded or {})}))
    return [row for *_, row in sorted(out, key=lambda t: t[:3])]


def one_purpose_per_side(records: List[dict], rows, meta: dict, known, names) -> Tuple[List[dict], List[dict]]:
    """For ``--a``/``--b``: (the records to pair, the runs taken out). A paired comparison is of comparison runs: a side
    (one of the two conditions ``rows``) whose runs are of comparison and of another purpose (``run_purpose``: a
    diagnostic run in the same folder, round 1 B1) keeps its comparison runs, and its other runs are taken out and
    listed (run id, condition, purpose), never paired and never pooled; they are rows of their own in the tables. A
    side of one purpose keeps all its runs, so pairing reads it as it did before (two diagnostic sides pair; a
    diagnostic side against a comparison side is refused by ``like_key``); a side mixing two purposes neither of which
    is comparison is left to pairing, which refuses it (``check_record_row``). Other conditions' records are kept."""
    from mapnav_eval.score import COMPARISON_PURPOSE, condition_of, run_purpose
    mixed = set()
    for row in rows:
        purposes = {run_purpose(r, meta) for r in records if condition_of(r, known) == row}
        if COMPARISON_PURPOSE in purposes and len(purposes) > 1:
            mixed.add(row)
    keep, apart = [], []
    for r in records:
        row = condition_of(r, known)
        if row in mixed and run_purpose(r, meta) != COMPARISON_PURPOSE:
            apart.append({"run_id": (r.get("ids") or {}).get("run_id"), "condition": names.get(row),
                          "purpose": run_purpose(r, meta)})
        else:
            keep.append(r)
    return keep, apart


def _yes(flag) -> str:
    return "unknown" if flag is None else ("yes" if flag else "no")


def _inputs_line(row: dict) -> str:
    """The inputs-used line: one value for the row's runs, "not recorded", or each value with its runs."""
    def words(used):
        return ("not recorded in the run's report.json" if used is None
                else f"map {_yes(used['map'])}, start pose {_yes(used['start_pose'])}")
    runs = row.get("inputs_used_runs")
    if runs is None:
        runs = [{"inputs_used": row.get("inputs_used"), "n_runs": row["n_runs"]}]
    if not runs:
        return "no run that is not class D"
    if len(runs) == 1:
        used = runs[0]["inputs_used"]
        return (f"{words(used)}" + ("" if used is None else " (as every run recorded it)")
                + f" (n={runs[0]['n_runs']} runs)")
    return "the runs differ: " + "; ".join(f"{words(x['inputs_used'])} in {x['n_runs']} run(s)" for x in runs)


def _start_check_line(counts: dict, reasons=None) -> str:
    from .gate import MAP_FREE_REASON, NOT_APPLICABLE
    n = sum(counts.values())
    shown = [f"{counts[k]} {k.replace('_', ' ')}" for k in counts if counts[k]]
    note = f" ({'; '.join(reasons or [MAP_FREE_REASON])})" if counts.get(NOT_APPLICABLE) else ""
    return (", ".join(shown) or "none") + note + f" (n={n} runs)"


def _blind_bar_line(bars) -> str:
    """The blind-bar line: each area and level's start check pass rate, its held-out bar and the chance-corrected
    score, then the in-sample bar as a diagnostic, or why the bar is not computed."""
    if not bars:
        return "no setting-U run that is not class D (n=0 levels)"

    def rate(c):
        return ("no start check passed or failed" if not c or c.get("pass_rate") is None else
                f"start check {c['pass_rate']:.3f} ({c['passed']} of {c['judged']} runs)")

    def corrected(c):
        return (f"chance-corrected {c['value']:+.3f}" if c.get("value") is not None else
                f"chance-corrected none ({c.get('why')})")

    def one(b):
        if b.get("status") != "computed":
            head = f"area {b.get('area')} {b.get('level')}: not computed ({b.get('why')})"
            return head + (f"; {rate(b['start_check'])}; {corrected(b['chance_corrected'])}"
                           if "start_check" in b else "")
        source = "" if b["episode_levels"] == [b["level"]] else f" of {'/'.join(b['episode_levels'])}"
        ho, ins = b["held_out"], b["in_sample"]
        held = (f"held-out bar {ho['bar']:.3f} (chosen on one half of the episodes, tested on the other, both ways; "
                f"halves of {b['split']['episodes'][0]} and {b['split']['episodes'][1]} episodes by requested start)"
                if ho.get("bar") is not None else f"held-out bar none ({ho.get('why')})")
        return (f"area {b['area']} {b['level']} ({b['rule']} at {b['share']:g}): {rate(b.get('start_check'))}, "
                f"{held}, {corrected(b['chance_corrected'])}; in-sample bar {ins['pass_rate']:.3f} (a diagnostic: "
                f"{ins['passes']} of {ins['episodes']} episodes{source}, requested starts, the best of "
                f"{ins['candidates']} fixed points on G*)")
    return "; ".join(one(b) for b in bars) + f" (n={len(bars)} area level(s))"


def _pointing_line(p: dict) -> str:
    """The pointing-check line (setting K)."""
    if not p.get("judged"):
        head = "none judged"
    else:
        head = (f"mean error {p['mean_error_m']:.2f} m ({p['mean_error_frac']:.4f} of the map), largest "
                f"{p['max_error_m']:.2f} m over {p['judged']} judged run(s)")
    return (f"{head}; no map point in {p['no_map_point']}, unjudged {p['unjudged']}, not recorded "
            f"{p['not_recorded']} (n={p['runs']} runs)")


def _ci(block: dict, fmt="{:.3f}") -> str:
    if block.get("estimate") is None:
        return f"n/a (n={block['n']})"
    est = fmt.format(block["estimate"])
    if block.get("lo") is None:
        return f"{est} [{block['interval']}] (n={block['n']})"
    return (f"{est} [{fmt.format(block['lo'])}, {fmt.format(block['hi'])}] {block['interval']} "
            f"(n={block['n']} episodes, {block['n_runs']} runs)")


def _per_declared(block) -> str:
    """The false arrivals over the declared arrivals (``score.stats.false_arrival_per_declared``), named apart from the
    share of all runs printed before it (clean round, W8); nothing for a row summary that carries none."""
    if not block:
        return ""
    if block["rate"] is None:
        return "; a share of all runs (per declared arrival: none declared)"
    return f"; a share of all runs (per declared arrival: {block['false']}/{block['declared']} = {block['rate']:.3f})"


def purpose_of(row: dict) -> str:
    """A row summary's purpose (``row_summaries``' ``purpose``; comparison for a summary without one)."""
    from mapnav_eval.score import COMPARISON_PURPOSE
    return row.get("purpose") or COMPARISON_PURPOSE


def by_purpose(rows: list) -> list:
    """The rows with the comparison rows first, in their order, then each other purpose's, in sorted order of purpose
    (a stable sort: within a purpose the order is the tables')."""
    from mapnav_eval.score import COMPARISON_PURPOSE
    return sorted(rows, key=lambda r: (purpose_of(r) != COMPARISON_PURPOSE, purpose_of(r)))


def _heading_key(r: dict) -> tuple:
    return purpose_of(r), r.get("split"), r.get("table") or table_of(r["setting"])[1], r["setting"]


def print_rows(rows, boot, out=print) -> None:
    """The rows as text: the bootstrap line, then each table under its heading; the rows of a purpose other than
    comparison (``by_purpose`` puts them last) under a heading of their own that says they are never part of a
    comparison, each table and row line naming the purpose. Comparison rows print as they did before purposes were
    kept apart."""
    from mapnav_eval.score import COMPARISON_PURPOSE, registered_metrics
    out(f"bootstrap: seed {boot['seed']}, {boot['resamples']} resamples over episodes, percentile 95 %, at least "
        f"{boot['min_episodes']} episodes")
    heading, shown = None, COMPARISON_PURPOSE   # the purpose whose rows are being printed
    for r in rows:
        purpose = purpose_of(r)
        if purpose != shown:
            shown = purpose
            members = [x for x in rows if purpose_of(x) == purpose]
            out(f"=== {purpose} runs: rows of their own, never part of a comparison and never pooled with the "
                f"comparison rows of their condition, setting and level (n={len(members)} rows, "
                f"{sum(x['n_runs'] for x in members)} runs) ===")
        table = r.get("table") or table_of(r["setting"])[1]
        if _heading_key(r) != heading:
            heading = _heading_key(r)
            members = [x for x in rows if _heading_key(x) == heading]
            split = f"{SPLIT_TITLES[r['split']]}: " if r.get("split") else ""
            what = "" if purpose == COMPARISON_PURPOSE else f"{purpose} runs, "
            out(f"== {what}{split}{TABLE_TITLES[table].format(setting=r['setting'])} (n={len(members)} rows, "
                f"{sum(x['n_runs'] for x in members)} runs) ==")
        tag = "" if purpose == COMPARISON_PURPOSE else f" ({purpose} runs)"
        out(f"{r['condition']} setting {r['setting']} {r['map_level']}{tag}: n={r['n_episodes']} episodes, "
            f"{r['n_runs']} runs, {r['n_class_d']} class D")
        out(f"  success        {_ci(r['success'])}")
        out(f"  SPL            {_ci(r['spl'])}")
        if "spl_world" in r:                  # Stage 2: against the world's own L* (W0's frozen one in W0)
            sw = r["spl_world"]
            out(f"  SPL (world L*) {_ci(sw)}; not recorded in {sw['not_recorded_runs']} run(s)")
        fa = r["false_arrival"]
        out(f"  false arrival  {_ci(fa)}; not recorded in {fa['not_recorded_runs']} run(s)"
            + _per_declared(r.get("false_arrival_per_declared")))
        ba = r["blind_arrival"]               # beside it: declared with no look since the last motion (fw-21)
        out(f"  blind arrival  {_ci(ba)}; not recorded in {ba['not_recorded_runs']} run(s)")
        if "start_check" in r:
            out(f"  start check    {_start_check_line(r['start_check'], r.get('start_check_reasons'))}")
        if "blind_bar" in r:                  # P24, P25: the held-out bar and the chance-corrected score beside it
            out(f"  blind bar      {_blind_bar_line(r['blind_bar'])}")
        if "pointing_check" in r:             # P24: setting K's first localization against the given start
            out(f"  pointing check {_pointing_line(r['pointing_check'])}")
        rest = [m.name for m in registered_metrics()       # the rest of the ladder (mapnav_eval.score.metrics); an
                if m.name not in ("success", "spl", "spl_world", "false_arrival", "blind_arrival")   # optional metric
                and m.name in r]                                                                    # where recorded
        width = max([15] + [len(name) + 1 for name in rest])  # every name clear of its value
        for name in rest:
            block = r[name]
            out(f"  {name:<{width}s}{_ci(block)}; not recorded in {block['not_recorded_runs']} run(s)")
        out(f"  failure reasons {json.dumps(r['failure_reasons'], sort_keys=True)} (n={r['n_runs']} runs + class D)")
        if "nav_failure_modes" in r:          # Stage 2: how the walk failed (score.failure), where recorded
            out(f"  failure modes  {json.dumps(r['nav_failure_modes'], sort_keys=True)} (the walk's, n={r['n_runs']} "
                "runs)")
        if "inputs_used" in r:
            out(f"  inputs used    {_inputs_line(r)}")
        c = r["cost_usd_mean"]
        out(f"  cost           " + ("unknown" if c["mean"] is None else f"{c['mean']:.4f} USD/run") +
            f" (n={c['n_runs']} runs with a known cost)")
        out(f"  end reasons    {json.dumps(r['end_reasons'], sort_keys=True)} (n={r['n_runs']} runs + class D)")


def run(args) -> int:
    from mapnav_eval.score import (PairingRefused, RowIdentityRefused, TooFewEpisodes, bootstrap_settings,
                                   condition_names, condition_of, known_snapshots, pair_records, paired_difference,
                                   row_summaries)
    from .experiment import done_run_dirs
    if (args.a is None) != (args.b is None):
        return say_refused("a paired comparison takes both --a and --b")
    try:
        args.runs = list(args.runs) + [d for f in getattr(args, "results", []) for d in done_run_dirs(Path(f))]
        if not args.runs:
            return say_refused("compare reads --runs DIR or --results FILE (an experiment's results table with a "
                               "done run)")
        records, meta = load_records(args.runs)
        recorded = recorded_inputs(args.runs)
        pointing = recorded_pointing(args.runs)
    except (OSError, ValueError) as exc:
        return say_refused(exc)
    records = bodies_apart(records)            # one row per body, never an execution rung pooled with another
    known = known_snapshots(records)           # over every record read, before any filter: a run's condition and
    names = condition_names(records, known)    # its name (O59) never depend on --setting or --split
    setting = getattr(args, "setting", None)
    if setting is not None:
        records = [r for r in records if (r.get("ids") or {}).get("setting") == setting]
    split = getattr(args, "split", None)
    if split is not None:
        records = [r for r in records if split_of(r) == split]
    present = {condition_of(r, known) for r in records}
    try:
        rows = (condition_arg(names, args.a, present), condition_arg(names, args.b, present)) if args.a else None
    except ValueError as exc:
        return say_refused(exc)
    boot = bootstrap_settings()
    if rows is None:
        try:                                  # a row whose runs mix configs or cap tables (or lack one) is refused
            summaries = [{**row, "split": s} for s, group in by_split(records)  # (C4); each split its own tables (O24)
                         for row in tabled(row_summaries(group, meta, names, known), group, recorded, known,
                                           pointing, meta=meta)]
            summaries = by_purpose(summaries)  # comparison rows as before; a diagnostic run's rows after them (B1)
        except RowIdentityRefused as exc:
            return say_refused(" ".join(str(exc).split()))
        if args.json:
            tables = []
            for r in summaries:
                if not tables or (tables[-1]["purpose"], tables[-1]["split"], tables[-1]["table"],
                                  tables[-1]["setting"]) != (purpose_of(r), r["split"], r["table"], r["setting"]):
                    tables.append({"split": r["split"], "table": r["table"], "setting": r["setting"],
                                   "title": TABLE_TITLES[r["table"]].format(setting=r["setting"]), "rows": 0,
                                   "purpose": purpose_of(r)})
                tables[-1]["rows"] += 1
            print(json.dumps({"tables": tables, "rows": summaries, "bootstrap": boot, "n_records": len(records)},
                             indent=2))
        else:
            print_rows(summaries, boot)
        return EXIT_OK
    spans = sorted({str((r.get("ids") or {}).get("setting")) for r in records if condition_of(r, known) in rows})
    if len(spans) > 1:                        # one difference over several settings would join their tables (R2 c)
        return say_refused(f"the rows' records span the settings {spans}: each setting is its own table, so a paired "
                           f"comparison runs inside one; give --setting")
    splits = sorted({str(split_of(r)) for r in records if condition_of(r, known) in rows})
    if len(splits) > 1:                       # the development and test areas are reported apart (O24)
        return say_refused(f"the rows' records span the splits {splits}: the development and test areas are reported "
                           f"apart (owner decision O24); give --split dev or --split test")
    records, apart = one_purpose_per_side(records, rows, meta, known, names)   # comparison runs pair (B1)
    try:
        paired = pair_records(records, rows[0], rows[1], meta, names=names, known=known)
        diff = paired_difference(paired)
    except (PairingRefused, RowIdentityRefused, TooFewEpisodes, ValueError) as exc:   # pairing's and the rows'
        # identity refusals, too few pairs: one line
        return say_refused(" ".join(str(exc).split()))
    if args.json:
        print(json.dumps({"a": list(rows[0]), "b": list(rows[1]), "name_a": names[rows[0]],
                          "name_b": names[rows[1]], **diff, "set_aside": paired["set_aside"],
                          "other_purpose": apart}, indent=2, default=str))
        return EXIT_OK
    a, b = (names[r] for r in rows)
    print(f"{a} - {b}: {diff['n_paired_episodes']} paired episodes ({diff['n_pairs']} paired runs); only a "
          f"{diff['only_a']}, only b {diff['only_b']}, lost to class D {diff['lost_class_d']}")
    if paired["set_aside"]:                   # records of an older schema, or without a seed or repeat
        whys = sorted({x["why"] for x in paired["set_aside"]})
        print(f"set aside: {len(paired['set_aside'])} record(s) that can never be paired ({'; '.join(whys)})")
    if apart:                                 # a side's diagnostic runs beside its comparison runs (B1)
        print(f"not paired: {len(apart)} run(s) made for another purpose than comparison, beside the comparison runs "
              f"of their condition (a paired comparison is of comparison runs; they are rows of their own in the "
              f"tables): " + "; ".join(f"{x['run_id']} ({x['condition']}, {x['purpose']})" for x in apart[:5])
              + (", ..." if len(apart) > 5 else ""))
    print(f"bootstrap: seed {boot['seed']}, {boot['resamples']} resamples over paired episodes, percentile 95 %")
    for name, m in diff["metrics"].items():
        if m["mean_difference"] is None:      # a ladder metric without enough paired episodes for its interval
            print(f"  {name:8s} {m['interval']}")
            continue
        print(f"  {name:8s} mean difference {m['mean_difference']:+.3f} [{m['lo']:+.3f}, {m['hi']:+.3f}] "
              f"(n={m['n']} episodes, {m['n_pairs']} paired runs)")
    return EXIT_OK
