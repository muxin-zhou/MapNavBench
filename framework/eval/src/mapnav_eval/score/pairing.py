"""Pairing: the comparison of two rows of scored episodes, like with like. EVALUATION SIDE ONLY."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple

from .record import ADAPTED_VERSIONS, SCHEMA_VERSION
from .row_identity import (CONDITION_KEY, RecordRefused, check_pair_readings, check_record_row, check_start_check_rules,
                           condition_names, record_identity,
                           condition_of, known_snapshots, record_refusal, run_purpose)   # run_purpose: moved to row_identity (round 1), kept here

JOIN_KEY = ("episode_id", "seed", "repeat", "setting", "map_level", "trip_index")
# The schemas of records made before the seed and the repeat were recorded (their ids.seed is null and they have no
# ids.repeat): readable for diagnostics, never paired.
SCHEMAS_WITHOUT_SEED_AND_REPEAT = ("mapnav-episode-1", "mapnav-episode-2")


class PairingRefused(ValueError):
    """Two rows would be paired although they were not scored or run alike."""


PER_EPISODE_PARAMS = ("front_nodes_source", "goal_destination_id", "goal_area", "goal_members", "nearest_member",
                      "room_zone")


# The scene keys pairing compares. ``world_sha256`` (``scene_of`` records it for a rung above W0) is left out on
# purpose: the same episode in W0 and in W1 pairs across rows, and the row identity keeps the rungs' rows apart.
SCENE_KEYS = ("stage_sha256", "policy_sha256", "backend")


def episode_area(episode_id) -> Optional[str]:
    """The area of an episode id (``area_<A>-<level>-<split>-<slot>``), or None."""
    if not isinstance(episode_id, str) or not episode_id.startswith("area_") or "-" not in episode_id:
        return None
    return episode_id[len("area_"):].split("-", 1)[0] or None


WEATHER_PART = "weather "      # a weather row's row label part ("weather <name>@<catalogue sha8>", mapnav_runner)
WEATHER_RULE = "weather_sha256"      # its run rule (the rung's identity: condition, catalogue and drawn values)


def weather_part(row_label) -> Optional[str]:
    """The weather part of a record's row label ("weather <name>@<sha8>"), or None for today's light."""
    parts = [p for p in (row_label or "").split(", ") if p.startswith(WEATHER_PART)] if isinstance(row_label, str) \
        else []
    return parts[0] if len(parts) == 1 else (None if not parts else ", ".join(parts))


def _across_weather(la: dict, lb: dict) -> Tuple[dict, dict]:
    """The two like keys of a pair whose rows are of two weathers (round 3 T19: a condition against today's light, or
    two conditions, the question a condition exists to answer): without the weather rung's run rule, which differs
    between them by definition; every other rule still compared. Within one weather the rule stays: the two arms of
    one condition pair only on the same draw."""
    def without(x):
        rules = {k: v for k, v in (x["params"].get("run_rules") or {}).items() if k != WEATHER_RULE}
        return {**x, "params": {**x["params"], "run_rules": rules}}
    return without(la), without(lb)


def ladder_stage_pair(stage_a, stage_b, episode_id, ladders: Mapping[str, dict]) -> Optional[str]:
    """The ladder two different loaded stages share, or None (P26 part B, DECISIONS fw-26): a baseline row and a rung's
    row of a BIM area run in different stages (the rung is a whole stage) and still pair, by area and episode, when
    both stages are pinned stages of the episode's area in one ladder's group (``ladders``:
    ``scenes.bim_rungs.ladder_stages``, {stage sha256: {area, ladder, rung, group, baseline}}): the construction group
    is the area's W0 (its baseline) and its construction rungs; the earthquake group is that ladder's own PGA 0 stage
    (its baseline) and its other levels. Never across the groups: an earthquake rung never pairs with W0, nor with a
    construction rung. Returns the area; None when the two do not pair this way."""
    a, b = ladders.get(stage_a), ladders.get(stage_b)
    area = episode_area(episode_id)
    if a is None or b is None or area is None or a["area"] != area or b["area"] != area:
        return None
    if a.get("group") is None or a.get("group") != b.get("group"):
        return None
    return area


def _ladder_stages() -> Dict[str, dict]:
    """The pinned ladder stages of this checkout (``scenes.bim_rungs.ladder_stages`` over ``paths.REPO``); pins that
    cannot be read refuse the pairing (``PairingRefused``), never pair or skip silently."""
    from ..paths import REPO
    from ..scenes.base import SceneError
    from ..scenes.bim_rungs import ladder_stages
    try:
        return ladder_stages(REPO)
    except SceneError as exc:
        raise PairingRefused(f"the BIM ladders' pins cannot be read: {exc}") from None


def unpairable_reason(record: dict) -> Optional[str]:
    """Why a record can never be paired, in words, or None when it can: a schema that is neither the current one
    (``record.SCHEMA_VERSION``) nor one read as it (``record.ADAPTED_VERSIONS``; one made before the seed and repeat
    were recorded says so), or a null ``ids.seed`` or ``ids.repeat`` (the join key could not tell two of its runs apart). Such a record stays readable for diagnostics
    (``./mapnav arrivals``)."""
    version = record.get("schema_version")
    if version in SCHEMAS_WITHOUT_SEED_AND_REPEAT:
        return f"made before the seed and repeat were recorded (schema {version}): diagnostics only"
    if version != SCHEMA_VERSION and version not in ADAPTED_VERSIONS:
        return f"schema {version} is not the current {SCHEMA_VERSION}: diagnostics only"
    ids = record.get("ids") or {}
    missing = [k for k in ("seed", "repeat") if ids.get(k) is None]
    if missing:
        verb = "is" if len(missing) == 1 else "are"
        return f"its {' and '.join(missing)} {verb} not recorded (null): diagnostics only"
    return None


# integrity.leak_scan values a comparison takes (record.LEAK_STATES): every text read and clean, or no records folder
# and no model call reported (nothing went through the gateways). "hits", "incomplete" and null (not recorded) are refused.
COMPARABLE_LEAK_STATES = ("clean", "no_records")
# integrity.usage_source of a record whose harness found no record of what its model calls used (result.json
# usage_source "missing", mapnav_agent.protocol): its usage and cost are unknown, and no comparison takes it. A record
# without the field (every record before it) is read as before.
USAGE_UNKNOWN = "missing"
# integrity.client_text of a record whose harness puts a client between it and the model: the verdict on what the
# client added of its own (result.json client_text_pin, mapnav_agent.protocol): only CLIENT_TEXT_COMPARABLE enters a
# comparison. A record without the field (every other harness, every record before it) is read as before.
CLIENT_TEXT_COMPARABLE = "pinned"


def integrity_refusal(record: dict, purpose: str = "comparison") -> Optional[str]:
    """Why a record cannot enter a table or a pairing of ``purpose`` runs, in words, or None. A comparison takes a
    record only when its post-run leak scan is recorded and clean (``integrity.leak_scan`` in
    COMPARABLE_LEAK_STATES): a hit of truth in what the method sent its models, an incomplete scan (a model-facing
    file it could not read; model calls the records do not hold; no model call count reported by a harness with model
    roles, or none for one of its contract's roles; a count that is not an integer or is negative; no truth dump), or
    no recorded scan (a record without ``integrity``) is refused, and so is one whose picture check left a picture unverified or
    missing (``integrity.pictures``: a picture a model was sent that is neither the method's map nor a frame the
    simulator rendered; J3, a default pending the owner's review), or whose picture check raised
    (``integrity.pictures_error``, as an errored leak scan is incomplete); a record whose check did not run (every
    record before it), ``pictures`` null and no ``pictures_error``, is read as before. A record whose usage is unknown
    (``integrity.usage_source`` USAGE_UNKNOWN) is refused too, and so is one whose client text is not pinned
    (``integrity.client_text`` other than CLIENT_TEXT_COMPARABLE), and so is one whose planned map reading's cache
    entry changed under its run (``integrity.parse_cache_changed``, round 3, R) or whose map-reading check raised
    (``integrity.parse_cache_unchecked``). A diagnostic record is never refused here (``compare`` warns about it)."""
    if purpose != "comparison":
        return None
    integrity = record.get("integrity") if isinstance(record.get("integrity"), dict) else {}
    if integrity.get("usage_source") == USAGE_UNKNOWN:
        return ("its harness found no record of what its model calls used (result.json usage_source missing: the "
                "client's own record of the session was not there), so its usage and cost are unknown: no comparison "
                "takes it")
    if "client_text" in integrity and integrity.get("client_text") != CLIENT_TEXT_COMPARABLE:
        reasons = "; ".join(str(r) for r in integrity.get("client_text_reasons") or []) or "no reason recorded"
        return (f"what its seat's client added of its own to the model's requests is {integrity.get('client_text')}, not "
                f"pinned ({reasons}): no comparison takes it")
    changed = integrity.get("parse_cache_changed")
    if changed is not None:
        changed = changed if isinstance(changed, dict) else {}
        after = changed.get("after_topology_sha256")
        return (f"the parse cache's entry its map reading was planned from changed while it ran (key "
                f"{str(changed.get('key_id'))[:12]}: topology {str(changed.get('planned_topology_sha256'))[:12]} planned, "
                f"{str(after)[:12] + ' after the run' if after else 'none readable after the run'}), so the reading its "
                "row identity names may not be the one it ran on, an evaluation-side fault: no comparison takes it")
    if integrity.get("parse_cache_unchecked") is not None:      # "" too: the check did not judge the run
        return (f"the post check of its map reading raised ({integrity['parse_cache_unchecked'] or 'no error type'}), "
                "so whether it ran on the reading its row identity names is unknown: no comparison takes it")
    if integrity.get("channel_reads") == "hits":
        return ("the simulator served it a channel above the method's privilege outside a labelled oracle row "
                "(report.json channel_reads names which): no comparison takes it")
    if integrity.get("pictures_error") is not None:
        return (f"its picture check raised ({integrity['pictures_error']}; report.json pictures_check.error), so no "
                "picture a model was sent is verified: no comparison takes it")
    pictures = integrity.get("pictures") if isinstance(integrity.get("pictures"), dict) else {}
    unproven = sum(n for n in (pictures.get("unverified"), pictures.get("missing"))
                   if isinstance(n, int) and not isinstance(n, bool))
    if unproven:
        files = ", ".join(pictures.get("unverified_files") or []) or "files not named"
        return (f"its picture check verified {unproven} picture(s) a model was sent as neither the method's map nor a "
                f"frame the simulator rendered ({files}; report.json pictures_check): no comparison takes it")
    state = integrity.get("leak_scan")
    if state in COMPARABLE_LEAK_STATES:
        return None
    if state == "hits":
        hits = integrity.get("leak_hits") or {}
        return (f"its leak scan found {hits.get('count')} hit(s) of truth in what the method sent its models "
                f"({', '.join(hits.get('files') or []) or 'files not named'}): no comparison takes it")
    if state == "incomplete":
        return ("its leak scan is incomplete (an unreadable model-facing file, more model calls in its usage than call "
                "records, no model call count in its usage from a harness with model roles or none for one of its "
                "contract's roles, a call count that is not an integer or is negative, or no truth dump: report.json "
                "leak_scan names which): no comparison takes an unscanned text")
    return "its leak scan is not recorded (integrity.leak_scan null): a comparison takes only scanned records"


def integrity_refusals(records: Iterable[dict], meta: Dict[str, dict]) -> list:
    """[{method, row_label, run_id, purpose, why}] of every record ``integrity_refusal`` refuses for its run's purpose
    (``run_purpose``); [] when every record may be compared."""
    out = []
    for r in records:
        purpose = run_purpose(r, meta)
        why = integrity_refusal(r, purpose)
        if why:
            ids = r.get("ids") or {}
            out.append({"method": ids.get("method"), "row_label": ids.get("row_label"), "run_id": ids.get("run_id"),
                        "purpose": purpose, "why": why})
    return out


def like_key(meta: dict) -> dict:
    """What must be IDENTICAL for two scored episodes to be paired: the scorer (version, the sha256 over its modules,
    ``episode.SCORER_FILES``), the harness tag + commit, the scoring parameters (``compliance_raster_sha256``,
    purpose, scorer config included), the run's rules (out-of-area rule, executor, odometry noise, camera parameters,
    episode caps, the rule of the walk cap and what it counts: ``run_rules``) and the LOADED scene (``stage_sha256``,
    ``policy_sha256``, the simulator ``backend`` and its release, ``sim_backend``): rows of different scenes, backends
    or releases never pair. The world rung is not in it (``SCENE_KEYS``): a W0 row and a W1 row of the same episode
    pair, which is the world ladder's comparison."""
    params = {k: v for k, v in (meta.get("params") or {}).items() if k not in PER_EPISODE_PARAMS and k != "scene"}
    scene = (meta.get("params") or {}).get("scene") or {}
    release = {"sim_backend": scene["sim_backend"]} if scene.get("sim_backend") else {}   # absent: a first release
    return {"scorer": meta.get("scorer"), "scorer_sha256": meta.get("sha256"), "harness": meta.get("harness"),
            **{k: scene.get(k) for k in SCENE_KEYS}, **release, "params": params}


def _diff(a, b, path=""):
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            out += _diff(a.get(k), b.get(k), f"{path}.{k}" if path else k)
        return out
    return [] if a == b else [path]


def scoring_meta_index(truth_root: Path) -> Dict[str, dict]:
    """{run_id: scoring meta} of every scored truth dump under ``truth_root`` (``episode_scoring.json`` next to its
    ``episode_record.json``; a meta without a record beside it is keyed by its folder's name). A record beside a meta
    that names no run (``row_identity.record_refusal``: a null, missing, non-string or empty run id, or no ids object)
    raises ``RecordRefused``, naming the file: keyed by such a value, every null-id record would read one meta, and
    the ids 1 and true one slot."""
    out = {}
    for p in Path(truth_root).rglob("episode_scoring.json"):
        rec = p.parent / "episode_record.json"
        if rec.exists():
            doc = json.loads(rec.read_text())
            why = record_refusal(doc)
            if why:
                raise RecordRefused(f"{rec}: {why}")
            rid = doc["ids"]["run_id"]
        else:
            rid = p.parent.name
        out[rid] = json.loads(p.read_text())
    return out


def _condition(records: list, row: tuple, names: Mapping, known: Mapping, aside: Sequence = ()) -> tuple:
    """The condition ``row`` names among ``records`` (``pair_records``): a condition (``CONDITION_KEY``) as it is, or
    the one condition of (method, row_label); PairingRefused when (method, row_label) names several, or when the row's
    only records are among ``aside`` ((record, why) of the records set aside, ``unpairable_reason``: each named, with
    its reason); an empty side when it names none."""
    row = tuple(row)
    whole = len(row) == len(CONDITION_KEY)

    def named(c):
        return c == row if whole else (c[0], c[3]) == row

    found = sorted({c for c in (condition_of(r, known) for r in records) if named(c)}, key=str)
    if len(found) > 1:
        raise PairingRefused(f"the row {row[0]}/{row[1]} names {len(found)} conditions (owner decision O59: one "
                             "condition's runs share their code and their models): "
                             + "; ".join(names.get(c, str(c)) for c in found) + "; name one")
    barred = [((r.get("ids") or {}).get("run_id"), why) for r, why in aside if named(condition_of(r, known))]
    if not found and barred:
        runs = [str(run) for run, _ in barred]
        raise PairingRefused(f"the row {names.get(row) or '/'.join(str(x) for x in row if x is not None)} holds only "
                             f"records that can never be paired ({len(runs)}: {', '.join(runs[:5])}"
                             f"{', ...' if len(runs) > 5 else ''}): " + "; ".join(sorted({why for _, why in barred})))
    return found[0] if found else row if whole else (row[0], None, None, row[1])


def pair_records(records: Iterable[dict], row_a: tuple, row_b: tuple, meta: Dict[str, dict],
                 names: Optional[Mapping] = None, known: Optional[Mapping] = None,
                 ladders: Optional[Mapping[str, dict]] = None) -> dict:
    """Paired comparison of two ROWS. A row is a condition (``row_identity.condition_of``, owner decision O59: method,
    code, variant and row label; ``names`` and ``known``: the conditions' names and the snapshots they are read with,
    default those of ``records``), or (method, row_label) when that names one condition among ``records`` (several:
    ``PairingRefused``, naming them). A record that can never be paired (``unpairable_reason``: not the current
    schema, or a seed or repeat not recorded) is set aside: it takes no part (no row, no class-D loss) and is listed
    with the reason in words (``set_aside``); a row whose only records are set aside is refused (``PairingRefused``,
    naming them and the reasons). Every record of a comparison run (``run_purpose``) must have a recorded, clean leak
    scan (``integrity_refusal``); otherwise ``PairingRefused`` lists them. Every record of the two rows must have its
    scoring meta in ``meta``; otherwise
    ``PairingRefused`` lists them. Each row's records share one
    identity (``row_identity.check_record_row``: config, perception, skill library, camera rig, owner decision C4;
    re-runs and class-D records included) and one cap table (the three fixed caps, the walk cap's rule and what it
    counts, of their metas' run rules, owner decisions R5, O42 and O68) and one purpose (``run_purpose``: a side that
    mixes a diagnostic run with comparison runs is refused, round 1 B1), and the two rows' records one start-check rule
    (``row_identity.check_start_check_rules``, P24), and one reading of each map one step read on both sides
    (``row_identity.check_pair_readings``, round 3: one parse key, one topology); otherwise ``RowIdentityRefused``.
    Records of the two rows are
    joined on ``JOIN_KEY`` = (episode_id, seed, repeat, setting, map_level, trip_index): only identical episodes, seeds,
    repeats, settings, map levels and trip indices (a repeat reuses the row's seed, so its index tells it apart). Like
    with like: every pair must also have identical ``like_key`` of its scoring meta (``meta``: {run_id: episode_scoring.json},
    ``scoring_meta_index``): the same scorer file, harness tag + commit, scoring parameters with the same compliance
    raster, the same run rules and the same loaded scene, but for a BIM area's world ladder: two stages of the
    episode's area's ladders (its W0 and a rung, or two rungs of one ladder) pair although their stage sha256 differs
    (``ladder_stage_pair``; ``ladders`` default: this checkout's pins), and for two rows of two weathers (round 3 T19:
    their row labels' weather parts differ, ``weather_part``, a condition against today's light or two conditions):
    their weather rung's run rule (``weather_sha256``) is left out, every other rule compared (within one weather it
    stays, so the arms of one condition pair only on one draw). A pair that differs is REFUSED
    (``PairingRefused``, listing every such pair). An episode lost to class D (``failure_class`` "D") in either of the
    two rows counts for neither: it is excluded from both sides and listed. A class-D record of another row given
    takes nothing from these two (clean round, W8: before, a third row's loss dropped their good pair, so a
    comparison's numbers changed with the rows beside it). Nothing is dropped silently. A row with two records
    for one key is refused. Every class-D record given must carry its failure evidence (``failure`` from
    ``episode_end.failure_class_of``) with a type on the D list (``episode_end.check_d_evidence``); otherwise
    ``PairingRefused`` lists them.
    Re-runs: a re-run (``outcome.rerun`` true) names in ``outcome.supersedes`` the run_id of the
    class-D record it replaces; the superseded record is DROPPED and the re-run takes its place (if the re-run ends
    class D too, the episode is lost for every method). REFUSED: a re-run whose superseded record is not given, is not
    class D (only class-D episodes are re-run; a changed adapter re-runs the whole row) or is of another episode,
    method or setting; a re-run of a re-run; two re-runs of one (method, row, episode, setting): at most ONE D re-run
    per episode and method; a ``supersedes`` without ``rerun``. The D re-runs per method are in ``summary``.
    A record that names no run (``row_identity.record_refusal``) raises ``RecordRefused`` before anything.
    Returns {"pairs": [(rec_a, rec_b)], "only_a": [...], "only_b": [...], "lost_class_d": [...], "d_reruns": [...],
    "set_aside": [...], "summary": {...}}."""
    from ..episode_end import check_d_evidence
    records = list(records)
    unnamed = [(i, why) for i, r in enumerate(records) for why in [record_refusal(r)] if why]
    if unnamed:                                    # a record that names no run: its meta and its pair unknowable
        raise RecordRefused(f"{len(unnamed)} record(s) that can never be paired: "
                            + "; ".join(f"record {i}: {why}" for i, why in unnamed[:5]))
    known = known_snapshots(records) if known is None else known
    names = condition_names(records, known) if names is None else names

    def key(r):
        return tuple(r["ids"].get(k) for k in JOIN_KEY)

    def rkey(r):                                     # the episode of one condition
        return condition_of(r, known) + key(r)

    def who(r):
        return {"key": dict(zip(JOIN_KEY, key(r))), "condition": names.get(condition_of(r, known)),
                "method": r["ids"].get("method"), "row_label": r["ids"].get("row_label"),
                "run_id": r["ids"].get("run_id")}

    aside = [(r, why) for r in records for why in [unpairable_reason(r)] if why]
    records = [r for r in records if unpairable_reason(r) is None]     # an older record never blocks the others
    leaked = integrity_refusals(records, meta)
    if leaked:
        raise PairingRefused(f"{len(leaked)} comparison record(s) whose leak scan is not clean: "
                             + json.dumps(leaked[:10], default=str)[:3000])
    row_a, row_b = (_condition(records, row, names, known, aside) for row in (row_a, row_b))
    given = {row: [r for r in records if condition_of(r, known) == row] for row in (row_a, row_b)}
    unscored = [who(r) for side in given.values() for r in side if meta.get(r["ids"].get("run_id")) is None]
    if unscored:                                 # its meta holds the run rules pairing compares, the cap table too
        raise PairingRefused(f"{len(unscored)} record(s) of the two rows with no scoring meta (it holds the run rules "
                             "pairing compares, the cap table among them): "
                             + json.dumps(unscored[:10], default=str)[:3000])
    for row, side in given.items():
        if side:
            check_record_row(side, meta, row=f"row {names.get(row, row)}")
    check_start_check_rules([r for side in given.values() for r in side],      # P24: two rules never pair either
                            row=f"the rows {names.get(row_a, row_a)} and {names.get(row_b, row_b)}")
    check_pair_readings(*([{**record_identity(r), "run": r["ids"].get("run_id")} for r in given[row]]   # round 3, R
                          for row in (row_a, row_b)),
                        rows=f"the rows {names.get(row_a, row_a)} and {names.get(row_b, row_b)}")
    bad_d = []
    for r in records:
        if r.get("failure_class") == "D":
            why = check_d_evidence(r.get("failure"))
            if why:
                bad_d.append({**who(r), "why": why})
    if bad_d:
        raise PairingRefused(f"{len(bad_d)} class-D record(s) without acceptable failure evidence (class D comes "
                             "only from the declared exception types): " + json.dumps(bad_d[:10], default=str)[:3000])
    by_run: Dict[str, dict] = {}
    for r in records:
        rid = r["ids"].get("run_id")
        if rid in by_run:
            raise PairingRefused(f"two records with run_id {rid!r}")
        by_run[rid] = r
    bad_rr, reruns, superseded = [], {}, set()
    for r in records:
        o = r.get("outcome") or {}
        sid = o.get("supersedes")
        if not o.get("rerun"):
            if sid:
                bad_rr.append({**who(r), "why": f"outcome.supersedes {sid!r} without outcome.rerun"})
            continue
        old = by_run.get(sid) if sid else None
        why = None
        if not sid:
            why = "a re-run without outcome.supersedes (the run_id of the class-D record it replaces)"
        elif old is None:
            why = f"its superseded record {sid!r} is not given"
        elif old.get("failure_class") != "D":
            why = (f"it supersedes {sid!r}, which is class {old.get('failure_class')!r}, not D: only class-D episodes "
                   "are re-run (a changed design re-runs the whole row)")
        elif (old.get("outcome") or {}).get("rerun"):
            why = f"a re-run of a re-run ({sid!r} is itself a re-run): at most ONE D re-run per episode and method"
        elif rkey(old) != rkey(r):
            why = f"it supersedes {sid!r} of another episode, condition, setting, map level or trip"
        if why:
            bad_rr.append({**who(r), "why": why})
            continue
        reruns.setdefault(rkey(r), []).append(r)
        superseded.add(sid)
    for k, v in reruns.items():
        if len(v) > 1:
            bad_rr.append({**who(v[0]), "why": f"{len(v)} re-runs of one episode ({[x['ids'].get('run_id') for x in v]}): "
                                               "at most ONE D re-run per episode, method and setting"})
    if bad_rr:
        raise PairingRefused(f"{len(bad_rr)} re-run problem(s) (a class-D episode is re-run at most once): "
                             + json.dumps(bad_rr[:10], default=str)[:3000])
    d_reruns = [{**who(v[0]), "supersedes": (v[0].get("outcome") or {}).get("supersedes"),
                 "failure_class": v[0].get("failure_class")} for v in reruns.values()]
    records = [r for r in records if r["ids"].get("run_id") not in superseded]
    lost = {}
    for r in records:
        if r.get("failure_class") == "D" and condition_of(r, known) in (row_a, row_b):   # the two rows' losses only
            lost.setdefault(key(r), []).append({"method": r["ids"].get("method"), "row_label": r["ids"].get("row_label"),
                                                "run_id": r["ids"].get("run_id"),
                                                "type": (r.get("failure") or {}).get("type")})
    sides = {}
    for name, row in (("a", row_a), ("b", row_b)):
        rows = {}
        for r in records:
            if condition_of(r, known) == row:
                k = key(r)
                if k in rows:
                    raise ValueError(f"row {names.get(row, row)} has two records for {dict(zip(JOIN_KEY, k))}")
                rows[k] = r
        sides[name] = {k: v for k, v in rows.items() if k not in lost}
    a, b = sides["a"], sides["b"]
    both = sorted(set(a) & set(b), key=str)
    refused = []
    for k in both:
        ra, rb = a[k]["ids"].get("run_id"), b[k]["ids"].get("run_id")
        la, lb = like_key(meta[ra]), like_key(meta[rb])     # every record of the two rows has its meta (above)
        noscene = [x for x, l_ in ((ra, la), (rb, lb)) if l_["stage_sha256"] is None or l_["backend"] is None]
        if noscene:                                  # a meta without its loaded scene cannot be matched
            refused.append({"key": dict(zip(JOIN_KEY, k)), "why": f"no loaded stage or backend in the scoring meta of "
                                                                  f"{noscene}"})
            continue
        if la["stage_sha256"] != lb["stage_sha256"]:        # a world ladder's stages pair by area and episode
            ladders = _ladder_stages() if ladders is None else ladders
            area = ladder_stage_pair(la["stage_sha256"], lb["stage_sha256"], k[0], ladders)
            if area is not None:
                la, lb = (dict(x, stage_sha256=f"ladder of area {area}") for x in (la, lb))
        if weather_part(a[k]["ids"].get("row_label")) != weather_part(b[k]["ids"].get("row_label")):
            la, lb = _across_weather(la, lb)        # two weathers of one episode pair, as the world ladder's rungs do
        d = _diff(la, lb)
        if d:
            refused.append({"key": dict(zip(JOIN_KEY, k)), "runs": [ra, rb], "differ": d})
    if refused:
        raise PairingRefused(f"{len(refused)} pair(s) not scored or run alike; refusing to pair: "
                             + json.dumps(refused[:5], default=str)[:2000])
    out = {"pairs": [(a[k], b[k]) for k in both],
           "only_a": [a[k] for k in sorted(set(a) - set(b), key=str)],
           "only_b": [b[k] for k in sorted(set(b) - set(a), key=str)],
           "lost_class_d": [{"key": dict(zip(JOIN_KEY, k)), "rows": v} for k, v in sorted(lost.items(), key=str)],
           "d_reruns": d_reruns, "set_aside": [{**who(r), "why": why} for r, why in aside]}
    per_method: Dict[str, list] = {}
    for x in d_reruns:
        per_method.setdefault(x["method"], []).append(x["key"].get("episode_id"))
    out["summary"] = {"row_a": list(row_a), "row_b": list(row_b), "name_a": names.get(row_a),
                      "name_b": names.get(row_b), "pairs": len(out["pairs"]),
                      "only_a": [r["ids"].get("episode_id") for r in out["only_a"]],
                      "only_b": [r["ids"].get("episode_id") for r in out["only_b"]],
                      "lost_class_d": [x["key"].get("episode_id") for x in out["lost_class_d"]],
                      "d_reruns_per_method": {m: sorted(v) for m, v in sorted(per_method.items())},
                      "set_aside": len(aside)}
    return out


def end_reason_counts(records: Iterable[dict]) -> Dict[str, Dict[str, int]]:
    """Per-design counts of ``outcome.end_reason`` (e.g. the "out_of_area" column)."""
    out: Dict[str, Dict[str, int]] = {}
    for r in records:
        m = (r.get("ids") or {}).get("method") or "?"
        e = (r.get("outcome") or {}).get("end_reason") or "none"
        out.setdefault(m, {})
        out[m][e] = out[m].get(e, 0) + 1
    return out
