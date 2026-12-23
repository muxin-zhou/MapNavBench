"""Row identity (C9, owner decision C4): every run in one result row shares ONE harness configuration
(``config_sha256``, the run folder's config.resolved.json), ONE perception (``perception_sha256``: the semantics
configuration's file, the method plug-ins' files and the installed perception families), ONE skill library
(``skill_bundle_sha256``; null for a run that loads none), ONE camera rig (``rig_sha256``, ``mapnav_eval.sim.rig``: every method in one result table
shares one rig, any declared rig, owner request 2026-10-22; null when unknown), ONE sandbox level
(``sandbox_level``, fw-5: L0 or L1, ``mapnav_runner.sandbox``; a run of 2026-11-03 or earlier records none and reads as
``pre-L0``, a level of its own) and ONE harness version (``harness_version``, the version its contract declares;
fw-9; a record of 2026-11-04 or earlier reads its ``ids.harness_version``). This is the row's identity, not the pairing
like-key (``pairing.like_key``, which compares the two rows of a comparison): a row that mixes any of them is refused,
never averaged. The episode record carries it as its ``identity`` object (``record.new_record``). Every run of a row
also ran under ONE cap table (``mapnav_eval.run_config.cap_table``: the three fixed caps, the walk cap's rule and
what it counts, owner decisions R5, O42 and O68), which the record does not carry: a row built from records reads it from each record's
scoring meta (``episode_scoring.json``, its ``params.run_rules``: the run rules pairing compares). EVALUATION SIDE ONLY.

- ``perception_sha256(semantics, method_plugins, installed)``: the perception checksum of one run, from what its
  report.json records (``inputs.semantics`` {file, sha256}, ``config.method_plugins`` [{module, sha256}] and the
  installed perception families, ``plugin_groups["map2world.perception"]``).
- ``run_identity(report)``: ``ROW_IDENTITY_KEYS`` of one report.json (its ``row_identity`` block when the runner
  wrote one).
- ``record_identity(record)``: the identity an episode record carries (all null for a record without one).
- ``record_cap_table(record, meta)``: the cap table a record's run ran under, from its scoring meta (None when none is
  recorded).
- ``condition_of(record, known)``: the record's condition (owner decision O59, ``CONDITION_KEY``): its method, its
  code (``code_of``: ``ids.code_sha256``, or the commit of a record made before it), its variant (``variant_of``: each
  role's model, effort and reported snapshot; a snapshot its client did not report read as the one the condition's
  other runs report, ``known_snapshots(records)``) and its row label; a result row is one condition at one setting and
  map level (``stats.ROW_KEY``), and two conditions are two rows, never pooled. ``condition_names(records)``: each
  condition's name, as compare prints it and takes it.
- ``check_row(identities)``: the row's one identity, or ``RowIdentityRefused`` naming each mixed key and its values;
  the planned reading (``planned_parse``, round 3) is held per map instead (``check_readings``: one topology per parse
  key, since a row spans areas), and a comparison's two rows by ``check_pair_readings`` (``pairing.pair_records``);
  ``check_cap_tables(tables)``: the row's one cap table, or ``RowIdentityRefused`` naming each table;
  ``check_record_row(records, meta)``: both over episode records and their scoring metas (``stats.row_summaries``,
  ``pairing.pair_records`` and a resumed sweep call it for every row they read), and ``check_start_check_rules``: a
  row's records judged by two start-check rules (``ground_share`` and the old records' ``nearest_nodes``, P24) or by
  ground_share at two shares (P24's 0.2 and P25's 0.05: ``record_start_check_share``) are refused, never pooled.
  ``check_backends``: a row's records ran on one backend name (their scoring metas' loaded scene,
  ``scene.backend``), so a body name whose meaning changed (fw-26: ``point`` was O73's capsule, ``isaac_point``, and
  now ignores geometry, ``isaac_free_point``) never pools its old and new runs. ``check_purposes``: a row's records
  were made for one purpose (``run_purpose``: their scoring metas' ``params.purpose``, "comparison" when a meta names
  none), so a diagnostic run never joins a comparison row (round 1, B1); a purpose that is there and is not one of
  ``run_config.PURPOSES`` is refused, never read as comparison. ``check_scorers``: a row's records were scored by one
  scorer (``record_scorer``: their scoring metas' ``scorer`` version and ``sha256``), so numbers of two scorers never
  pool; a record whose meta names none is refused.
- ``record_refusal(record)``: why a file's JSON can never join a row (no ``ids`` or ``outcome`` object, or no run id: a
  missing, null, non-string or empty ``ids.run_id``), or None. Every episode record schema the framework has written
  (``mapnav-episode-3`` to ``-6``, and the records of ``-2`` the tests keep) holds ``ids.run_id`` as a string, the run
  folder's name, so nothing else is a run id; every reader that makes rows of records refuses such a record first
  (``RecordRefused``), since a meta index keyed by run id would put every null-id record in one slot.
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from ..run_config import PURPOSES, cap_table, cap_table_words

ROW_IDENTITY_KEYS = ("config_sha256", "perception_sha256", "skill_bundle_sha256", "rig_sha256", "robot_told",
                     "robot_executed", "world_sha256", "sandbox_level", "harness_version")
# The episode axes (fw-15): the robot the method is told about, the robot that executes, and the world rung. A run
# that records none of them told and ran its body (``ids.body``) in W0, the area as mapped (``axis_defaults``).
AXIS_KEYS = ("robot_told", "robot_executed", "world_sha256")
# The method's sandbox level (fw-5, ``mapnav_runner.sandbox``). A run that records none ran before the sandbox, when
# the goal and the truth sat in the run folder while the method ran and the tokens were in the server's environment:
# it is not an L0 run, so it reads as a level of its own (``sandbox_default``) and never shares a row with an L0 or L1
# run (runs before the sandbox still share rows with each other).
SANDBOX_DEFAULT = "pre-L0"
# Keys a run carries only when they are set, so a record or report without one keeps its bytes; an absent key reads
# as null, and a row still holds one value of each: isaac_image_sha256 is the Isaac image the run's server ran in,
# robot_card_sha256 the robot card its method was told (report.json ``robot_card``; a run told none, and every run made
# before mip_nav told one, carries none, so a card row never pools with a "small robot" one); seat and
# seat_client_sha256 are its model roles' seats and the clients they ran (fw-4, ``mapnav_agent.seats.identity``,
# report.json ``seats_planned``: "navigator=mip:cc" and the sha256 of {role: client binary sha256}), so runs on two
# seats or two builds of one CLI never pool; a run with no model role, and every run from before seats entered the
# identity, has none. map_reader is the run's map-reading stage (P24, fw-24: report.json ``map_reader``,
# "<seat>:<model>:<prompt version>" of the parse it read, or "none"): written only for a harness that reads a parse,
# so a record made before P24 keeps its identity, and runs of two readers never pool.
# door_policy is the door policy the run's body opened doors with (fw-27 (1), ``mapnav_eval.sim.doors``: report.json
# ``door_policy``), written only for a run whose area has door elements (its episode row lists ``doors_on_route``), so
# a record of an area without doors keeps its identity, and runs under two door policies never pool.
# planned_parse is the reading the run's method was planned to read (round 3, R): {key_id, topology_sha256} of its
# level's map's entry in the method's parse cache (``mapnav_toolkit.map_parse.cached`` of the map's sha256 by the
# parse step, ``mapnav_runner.episode.planned_parse``), known before the method starts (report.json
# ``planned_parse``); written only for a run that reads a parse, so a record of a run that reads none, and every
# record made before it, keeps its identity. ``map_reader`` names who read the map; this key names which reading.
# A row spans areas, so maps and parse keys: this key has a rule of its own (``check_readings``: one topology per
# parse key), never the one-value rule of the other keys.
PLANNED_PARSE = "planned_parse"
OPTIONAL_IDENTITY_KEYS = ("robot_card_sha256", "seat", "seat_client_sha256", "isaac_image_sha256", "map_reader",
                          "door_policy", PLANNED_PARSE)
IDENTITY_KEYS = ROW_IDENTITY_KEYS + OPTIONAL_IDENTITY_KEYS
# The keys ``check_row`` holds to one value per row: every identity key but the planned reading.
ONE_VALUE_KEYS = tuple(k for k in IDENTITY_KEYS if k != PLANNED_PARSE)
# The map reader of a run that reads no parse of its map (``mapnav_toolkit.map_parse.NO_READER``; mapnav_eval imports
# nothing above it, so the word is written out here and a test holds the two equal).
NO_MAP_READER = "none"
_SHA256 = re.compile(r"[0-9a-f]{64}")
# What a row's returned identity holds for its readings: {parse key id: topology sha256}, sorted by key id, written
# only when a run of the row names a reading.
ROW_READINGS = "planned_parses"


def with_optional_keys(identity: Dict[str, Any], source: Mapping) -> dict:
    """``identity`` plus each optional key ``source`` sets (not null)."""
    return {**identity, **{k: source[k] for k in OPTIONAL_IDENTITY_KEYS if source.get(k) is not None}}
# What one condition's runs share besides their setting and map level (owner decision O59): a result row is one
# condition at one setting and map level (``stats.ROW_KEY``); two conditions are two rows, never pooled.
CONDITION_KEY = ("method", "code", "variant", "row_label")
# A role's snapshot a run's client did not report, where the runs it is read with report several for that role:
# which one it ran cannot be told, so the run is a condition of its own, named so (``known_snapshots``).
SNAPSHOT_NOT_KNOWN = "?"


class RowIdentityRefused(ValueError):
    """The runs of one result row do not share one config, perception, skill library, camera rig and cap table."""


class RecordRefused(RowIdentityRefused):
    """A record that can never join a row (``record_refusal``): it names no run, so its scoring meta, its purpose and
    whether it is counted once cannot be told."""


def record_refusal(record) -> Optional[str]:
    """Why ``record`` is no episode record a row can hold, in words, or None: not an object with an ``ids`` and an
    ``outcome`` object, or an ``ids.run_id`` that is missing, null, not a string or empty (every record schema names
    its run by a non-empty string, the run folder's name: module docstring)."""
    ids = record.get("ids") if isinstance(record, Mapping) else None
    outcome = record.get("outcome") if isinstance(record, Mapping) else None
    if not isinstance(ids, Mapping) or not isinstance(outcome, Mapping):
        return "not an episode record (no ids or outcome)"
    run_id = ids.get("run_id")
    if isinstance(run_id, str) and run_id:
        return None
    what = ("its ids hold no run_id" if "run_id" not in ids
            else f"its ids.run_id is {json.dumps(run_id, default=str)}, not a run id")
    return (f"{what} (a non-empty string, its run folder's name): a record that names no run is never tabled or "
            "paired")


PERCEPTION_GROUP = "map2world.perception"


def perception_sha256(semantics: Optional[Mapping], method_plugins: Sequence[Mapping] = (),
                      installed: Sequence[Mapping] = ()) -> Optional[str]:
    """sha256 of the canonical JSON {semantics sha256, [(module, sha256)] of the method plug-ins}; None for a run with
    no semantics configuration and no plug-in (a placement run). ``installed``: the run's ``map2world.perception``
    entry points (report.json ``plugin_groups``), each one in the plug-in list as (``map2world.perception:<name>
    <distribution>``, its distribution's sha256), so two versions of an installed family never share a row; a run
    without one keeps its checksum."""
    semantics_sha = (semantics or {}).get("sha256")
    plugins = sorted([(str(p["module"]), str(p["sha256"])) for p in method_plugins or ()]
                     + [(f"{PERCEPTION_GROUP}:{p['name']} {p['distribution']}", str(p["sha256"]))
                        for p in installed or ()])
    if semantics_sha is None and not plugins:
        return None
    text = json.dumps({"semantics_sha256": semantics_sha, "method_plugins": plugins}, sort_keys=True,
                      separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def axis_defaults(identity: Mapping, body: Optional[str]) -> dict:
    """``identity`` with each episode axis it leaves null read as its default: executed = the run's body, told = the
    executed robot, world = W0's sha256 (``sim.world.BASE_SHA256``). Old records and reports read through this."""
    from ..sim.world import BASE_SHA256
    out = dict(identity)
    out["robot_executed"] = out.get("robot_executed") or body
    out["robot_told"] = out.get("robot_told") or out["robot_executed"]
    out["world_sha256"] = out.get("world_sha256") or BASE_SHA256
    return out


def sandbox_default(identity: Mapping) -> dict:
    """``identity`` with its sandbox level read as ``SANDBOX_DEFAULT`` when it records none (old records, reports)."""
    return {**identity, "sandbox_level": identity.get("sandbox_level") or SANDBOX_DEFAULT}


def run_identity(report: Mapping) -> dict:
    """One run's row identity from its report.json (``robots``: {told, executed}, ``world``: {sha256}, when the run
    declared them, else ``axis_defaults`` from its body; its sandbox level from ``sandbox``, ``sandbox_default``;
    ``harness_version``: the version the harness's contract declared, null in a report written before it was
    recorded), with each optional key it sets (``robot_card``'s sha256 as ``robot_card_sha256``)."""
    config = report.get("config") or {}
    body = config.get("body") or (report.get("body") or {}).get("name")
    if isinstance(report.get("row_identity"), Mapping):
        block = report["row_identity"]
        return with_optional_keys(axis_defaults(sandbox_default({k: block.get(k) for k in ROW_IDENTITY_KEYS}), body),
                                  block)
    robots = report.get("robots") or {}
    return with_optional_keys(axis_defaults(sandbox_default({
        "config_sha256": report.get("config_sha256"),
        "perception_sha256": perception_sha256((report.get("inputs") or {}).get("semantics"),
                                               config.get("method_plugins") or (),
                                               (report.get("plugin_groups") or {}).get(PERCEPTION_GROUP) or ()),
        "skill_bundle_sha256": (report.get("skills") or {}).get("bundle_sha256"),
        "rig_sha256": report.get("rig_sha256"), "robot_told": robots.get("told"),
        "robot_executed": robots.get("executed"), "world_sha256": (report.get("world") or {}).get("sha256"),
        "sandbox_level": (report.get("sandbox") or {}).get("level"),
        "harness_version": report.get("harness_version")}), body),
        {**report, "robot_card_sha256": (report.get("robot_card") or {}).get("sha256")})


def record_identity(record: Mapping) -> dict:
    """The identity an episode record carries (its ``identity`` object); every key null for a record without one. A
    record written before the harness version entered the identity reads it from ``ids.harness_version`` (the
    version its trip_start row named), so it pools with a new record of the same version."""
    identity = record.get("identity") if isinstance(record, Mapping) else None
    identity = identity if isinstance(identity, Mapping) else {}
    body = ((record.get("ids") or {}).get("body")) if isinstance(record, Mapping) else None
    if not identity:
        return {k: None for k in ROW_IDENTITY_KEYS}       # a record without an identity never joins a row
    out = with_optional_keys(axis_defaults(sandbox_default({k: identity.get(k) for k in ROW_IDENTITY_KEYS}), body),
                             identity)
    out["harness_version"] = out.get("harness_version") or (record.get("ids") or {}).get("harness_version")
    return out


def record_cap_table(record: Mapping, meta: Mapping) -> Optional[dict]:
    """The cap table a record's run ran under (``run_config.cap_table``), read from its scoring meta (``meta``:
    {run_id: episode_scoring.json}, ``pairing.scoring_meta_index``): the meta's ``params.run_rules``, the run rules
    pairing compares, their ``episode_caps``, ``walk_cap_rule`` (not there, as in a run of 0.9.0 or earlier: none) and
    ``walk_cap_counts`` (not there, as in a run of 0.14.0 or earlier: none; its cap counted the odometer). None when
    no cap table is recorded: ``meta`` holds no scoring meta of the record, or its run
    rules hold no ``episode_caps`` (made before run rules were recorded)."""
    run_id = (record.get("ids") or {}).get("run_id") if isinstance(record, Mapping) else None
    found = meta.get(run_id) if isinstance(meta, Mapping) else None
    params = found.get("params") if isinstance(found, Mapping) else None
    rules = params.get("run_rules") if isinstance(params, Mapping) else None
    if not isinstance(rules, Mapping) or not isinstance(rules.get("episode_caps"), Mapping):
        return None
    return cap_table(rules["episode_caps"], rules.get("walk_cap_rule"), rules.get("walk_cap_counts"))


def check_cap_tables(tables: Iterable[Tuple[Any, Optional[Mapping]]], *, row: str = "the row") -> dict:
    """The one cap table every run of a result row ran under, from (run, its cap table) pairs (``record_cap_table``);
    RowIdentityRefused when a run has none recorded (made before run rules were recorded: it never joins a result row,
    as a run without a config_sha256 never does) or the runs ran under two tables or more (each named, with its runs).
    Tables are compared by value."""
    items = [(run, None if table is None else dict(table)) for run, table in tables]
    if not items:
        raise RowIdentityRefused(f"{row} holds no run")
    unrecorded = [run for run, table in items if table is None]
    if unrecorded:
        raise RowIdentityRefused(f"{row}: runs {unrecorded} record no cap table (no scoring meta beside the record, or "
                                 "run rules without episode_caps: made before run rules were recorded); they never "
                                 "join a result row")
    groups: List[Tuple[dict, list]] = []
    for run, table in items:
        same = next((runs for one, runs in groups if one == table), None)
        if same is None:
            groups.append((table, [run]))
        else:
            same.append(run)
    if len(groups) > 1:
        words = "; ".join(f"[{cap_table_words(table)}] in {len(runs)} run(s) ({', '.join(map(str, runs[:3]))}"
                          f"{', ...' if len(runs) > 3 else ''})" for table, runs in groups)
        raise RowIdentityRefused(f"{row} mixes {len(groups)} cap tables: {words}; every run of a row runs under one "
                                 "cap table, its three fixed caps, its walk cap's rule and what it counts (owner "
                                 "decisions R5, O42 and O68; one row, one identity: C4)")
    return groups[0][0]


def check_record_row(records: Iterable[Mapping], meta: Mapping, *, row: str = "the row") -> dict:
    """``check_row`` over episode records (each named by its run_id), then ``check_cap_tables`` over their cap tables
    (``record_cap_table``: each from its scoring meta in ``meta``, {run_id: episode_scoring.json}); returns the row's
    identity. A record without an identity has no config_sha256, and one whose scoring meta records no cap table has
    none: either is refused with the rest. Its records must also share one purpose (``check_purposes``), one start-check
    rule, one scorer (``check_scorers``), one backend and one success-zone measure."""
    records = list(records)
    identity = check_row([{**record_identity(r), "run": ((r.get("ids") or {}).get("run_id"))} for r in records],
                         row=row)
    check_cap_tables([((r.get("ids") or {}).get("run_id"), record_cap_table(r, meta)) for r in records], row=row)
    check_purposes(records, meta, row=row)
    check_start_check_rules(records, row=row)
    check_scorers(records, meta, row=row)
    check_backends(records, meta, row=row)
    check_zone_measures(records, meta, row=row)
    return identity


def run_purpose(record: Mapping, meta: Mapping) -> str:
    """The purpose a record's run was scored for (its scoring meta's ``params.purpose``); "comparison" (the default
    purpose) when its meta is missing or names none (absent or null: an older scorer's), so such a run is held to the
    comparison's rules. A purpose that is there and is not one of ``run_config.PURPOSES`` (another word, "", false, a
    list), and a meta or a ``params`` that is there and is not an object, raise ``RowIdentityRefused``, naming the run
    and the value: never read as comparison, never a crash."""
    run_id = (record.get("ids") or {}).get("run_id")
    found = meta.get(run_id)
    if found is not None and not isinstance(found, Mapping):
        raise RowIdentityRefused(f"run {run_id!r}: its scoring meta is {json.dumps(found, default=str)[:80]}, not an "
                                 "object; a run whose meta cannot be read is never tabled or paired")
    params = (found or {}).get("params")
    if params is not None and not isinstance(params, Mapping):
        raise RowIdentityRefused(f"run {run_id!r}: its scoring meta's params is {json.dumps(params, default=str)[:80]}, "
                                 "not an object; a run whose meta cannot be read is never tabled or paired")
    purpose = (params or {}).get("purpose")
    if purpose is None:
        return "comparison"
    if not isinstance(purpose, str) or purpose not in PURPOSES:
        raise RowIdentityRefused(f"run {run_id!r}: its scoring meta's params.purpose is {json.dumps(purpose, default=str)}, not one "
                                 f"of {list(PURPOSES)}; a run of an unknown purpose is never tabled or paired")
    return purpose


def check_purposes(records: Iterable[Mapping], meta: Mapping, *, row: str = "the row") -> None:
    """RowIdentityRefused when a row's records were made for two purposes or more (``run_purpose``: comparison,
    diagnostic, ...), naming each with its runs: a diagnostic run is never pooled with the comparison runs of its
    condition, setting and map level, it is a row of its own (``stats.row_summaries`` keeps them apart)."""
    groups: Dict[str, list] = {}
    for r in records:
        groups.setdefault(run_purpose(r, meta), []).append((r.get("ids") or {}).get("run_id"))
    if len(groups) > 1:
        words = "; ".join(f"{p} in {len(runs)} run(s) ({', '.join(map(str, runs[:3]))}"
                          f"{', ...' if len(runs) > 3 else ''})" for p, runs in sorted(groups.items()))
        raise RowIdentityRefused(f"{row} mixes runs made for {len(groups)} purposes: {words}; a row holds the runs of "
                                 "one purpose, and a diagnostic run is never part of a comparison")


def record_scorer(record: Mapping, meta: Mapping) -> Optional[Tuple[str, str]]:
    """The scorer a record was scored by: its scoring meta's (``episode.scoring_meta``) ``scorer``, the version, and
    ``sha256``, the hash over the scorer's modules; None when its meta is missing or either is not a non-empty string.
    Every meta the scorer has written holds both (since the first commit, 2026-10-22)."""
    run_id = (record.get("ids") or {}).get("run_id") if isinstance(record, Mapping) else None
    found = meta.get(run_id) if isinstance(meta, Mapping) else None
    if not isinstance(found, Mapping):
        return None
    version, sha = found.get("scorer"), found.get("sha256")
    if not (isinstance(version, str) and version and isinstance(sha, str) and sha):
        return None
    return version, sha


def check_scorers(records: Iterable[Mapping], meta: Mapping, *, row: str = "the row") -> None:
    """RowIdentityRefused when a row's records were scored by two scorers or more (``record_scorer``: two versions,
    or one version with two sha256 over the scorer's modules, as framework-v1's and mip-code's ``mapnav-score-6``),
    naming each with its runs: numbers of two scorers never pool in one row, and a comparison's two rows, each of one
    scorer, pair only when their scorers are equal (``pairing.like_key``), so its pairs share one scorer too. A record
    whose meta names no scorer (no meta, or no ``scorer`` or ``sha256``) is refused, as one without a cap table is
    (``check_cap_tables``), never read as joining either (as ``check_backends`` reads a missing backend): nothing
    else in a record names the scorer that made its numbers."""
    records = list(records)
    unnamed = [(r.get("ids") or {}).get("run_id") for r in records if record_scorer(r, meta) is None]
    if unnamed:
        raise RowIdentityRefused(f"{row}: runs {unnamed[:5]}{' ...' if len(unnamed) > 5 else ''} ({len(unnamed)}) "
                                 "name no scorer in their scoring meta (its scorer version or its sha256 missing); "
                                 "they never join a result row")
    groups: Dict[Tuple[str, str], list] = {}
    for r in records:
        groups.setdefault(record_scorer(r, meta), []).append((r.get("ids") or {}).get("run_id"))
    if len(groups) > 1:
        words = "; ".join(f"{v} (sha256 {sha[:12]}) in {len(runs)} run(s) ({', '.join(map(str, runs[:3]))}"
                          f"{', ...' if len(runs) > 3 else ''})" for (v, sha), runs in sorted(groups.items()))
        raise RowIdentityRefused(f"{row} mixes runs scored by {len(groups)} scorers: {words}; a row holds the runs of "
                                 "one scorer, its version and the sha256 over its modules (episode.SCORER_VERSION)")


def record_backend(record: Mapping, meta: Mapping) -> Optional[str]:
    """The backend name a record's run reported (its scoring meta's ``params.scene.backend``, ``episode.scene_of``);
    None when its meta records none."""
    run_id = (record.get("ids") or {}).get("run_id") if isinstance(record, Mapping) else None
    found = meta.get(run_id) if isinstance(meta, Mapping) else None
    params = found.get("params") if isinstance(found, Mapping) else None
    scene = params.get("scene") if isinstance(params, Mapping) else None
    backend = scene.get("backend") if isinstance(scene, Mapping) else None
    return str(backend) if backend else None


def check_backends(records: Iterable[Mapping], meta: Mapping, *, row: str = "the row") -> None:
    """RowIdentityRefused when a row's records ran on two backend names or more (``record_backend``), naming each with
    its runs. Every body reports backend names of its own (``mapnav_eval.sim.bodies``), so a row is one body on one
    backend; a body name that changed its meaning took new backend names (fw-26), and its old and new runs never pool,
    as pairing never pairs them (``pairing.SCENE_KEYS``). Records whose meta names no backend join either. Why that is
    safe: the backend comes from the truth dump's ``world.backend`` (``episode.scene_of``), which the eval channel
    writes from the backend's ``describe()`` (``score.channel``), the name ``sim.bodies.build`` checks, so a scene
    without one is a dump without that block, not a run of another body; such a record still carries
    its body (``robot_executed``) in the row identity, and pairing compares the scene's backend key
    (``pairing.SCENE_KEYS``) and refuses a pair whose backends differ, so it never pairs across the change either."""
    groups: Dict[str, list] = {}
    for r in records:
        backend = record_backend(r, meta)
        if backend is not None:
            groups.setdefault(backend, []).append((r.get("ids") or {}).get("run_id"))
    if len(groups) > 1:
        words = "; ".join(f"{b} in {len(runs)} run(s) ({', '.join(map(str, runs[:3]))}"
                          f"{', ...' if len(runs) > 3 else ''})" for b, runs in sorted(groups.items()))
        raise RowIdentityRefused(f"{row} mixes runs on {len(groups)} backends: {words}; a row is one body on one backend "
                                 "and records pair by it (fw-26)")


def record_zone_measure(record: Mapping, meta: Mapping) -> Optional[str]:
    """How a record's success zones were measured (its scoring meta's ``params.success_zones``): "walk" for a room goal
    scored by walking (fw-27 (4), ``room_zone.MEASURE``), "footprint" for every other zone (O25's straight line, which
    names no measure), a walked one with the code its zone was measured by (``room_zone_code``); None when its meta
    records no zones."""
    from .room_zone import FOOTPRINT_MEASURE
    run_id = (record.get("ids") or {}).get("run_id") if isinstance(record, Mapping) else None
    found = meta.get(run_id) if isinstance(meta, Mapping) else None
    params = found.get("params") if isinstance(found, Mapping) else None
    zones = params.get("success_zones") if isinstance(params, Mapping) else None
    if not isinstance(zones, Mapping):
        return None
    measure = str(zones.get("measure") or FOOTPRINT_MEASURE)
    code = params.get("room_zone_code")
    if isinstance(code, Mapping):        # a walked zone names the code it was measured by: other code, another measure
        measure += (f" (room-zone code {str(code.get('code_sha256'))[:12]}, stage-truth code "
                    f"{str(code.get('truth_code_sha256'))[:12]})")
    return measure


def check_zone_measures(records: Iterable[Mapping], meta: Mapping, *, row: str = "the row") -> None:
    """RowIdentityRefused when a row's records were scored under two zone measures (``record_zone_measure``: a room
    goal walked, fw-27 (4), and a zone measured from the footprint), naming each with its runs: success and SPL under
    two zone rules never pool. Records whose meta names no zones join either."""
    groups: Dict[str, list] = {}
    for r in records:
        measure = record_zone_measure(r, meta)
        if measure is not None:
            groups.setdefault(measure, []).append((r.get("ids") or {}).get("run_id"))
    if len(groups) > 1:
        words = "; ".join(f"{m} in {len(runs)} run(s) ({', '.join(map(str, runs[:3]))}"
                          f"{', ...' if len(runs) > 3 else ''})" for m, runs in sorted(groups.items()))
        raise RowIdentityRefused(f"{row} mixes success zones measured {len(groups)} ways: {words}; a room goal's zone "
                                 "is walked (fw-27 (4)), every other goal's measured from its footprint (O25), and "
                                 "their success and SPL never pool")


def record_start_check_rule(record: Mapping) -> Optional[str]:
    """The rule a record's localizations were judged by: its start check's (``localization.initial.gate.rule``:
    ``ground_share`` or ``nearest_nodes``, ``start_check``), or for a localizing run (fw-19: its gate not applicable)
    the rule its recorded localizations met (the gate's ``localizations_judged_by``: ``ground_share`` or ``node``; an
    older localizing record holds none and was judged by node, unless its failure reason says it never localized; an
    older one that succeeded without localizing reads as node too, which errs toward refusing a pool). None when its
    gate names none (setting K, an oracle row, a start check that does not apply) or judged nothing (a method that
    never localized: ``start_check.NEVER_LOCALIZED_REASON``; an ``unjudged`` gate)."""
    from .start_check import (GATE_NOT_APPLICABLE, GATE_UNJUDGED, LOCALIZATIONS_JUDGED_BY, LOCALIZING_REASON,
                              NEVER_LOCALIZED_REASON, NODE_JUDGED)
    gate = ((record.get("localization") or {}).get("initial") or {}).get("gate")
    if not isinstance(gate, Mapping) or gate.get("reason") == NEVER_LOCALIZED_REASON \
            or gate.get("status") == GATE_UNJUDGED:
        return None
    if gate.get("status") == GATE_NOT_APPLICABLE:
        if LOCALIZATIONS_JUDGED_BY in gate:          # a localizing run of P24 on: the rule its localizations met
            judged = gate.get(LOCALIZATIONS_JUDGED_BY)
            return str(judged) if judged else None
        if gate.get("reason") == LOCALIZING_REASON:  # an older localizing run: node rows only, unless it never localized
            reason = ((record.get("metrics") or {}).get("failure_reason") or {}).get("reason")
            return None if reason == "never_localized" else NODE_JUDGED
        return None
    rule = gate.get("rule")
    return str(rule) if rule else None


def record_start_check_share(record: Mapping) -> Optional[float]:
    """The share a record's localizations were judged at (P25), beside its rule (``record_start_check_rule``): the
    share its gate records (``share``; a ground_share gate that records none, which no runner wrote, reads as P24's
    0.2, a nearest_nodes one as ``NEAREST_NODES_SHARE``); for a localizing run judged by ground_share, the share beside
    ``localizations_judged_by`` (``LOCALIZATIONS_SHARE``; a P24 record holds none and was judged at
    ``P24_GROUND_SHARE``, 0.2). None where the rule is None or names no share (a localizing run judged by node)."""
    from .start_check import (GATE_NOT_APPLICABLE, GROUND_SHARE_RULE, LOCALIZATIONS_SHARE, NEAREST_NODES_RULE,
                              NEAREST_NODES_SHARE, P24_GROUND_SHARE)
    rule = record_start_check_rule(record)
    if rule is None:
        return None
    gate = ((record.get("localization") or {}).get("initial") or {}).get("gate") or {}
    if gate.get("status") == GATE_NOT_APPLICABLE:
        if rule != GROUND_SHARE_RULE:
            return None
        share = gate.get(LOCALIZATIONS_SHARE)
        return float(share) if _is_share(share) else P24_GROUND_SHARE
    share = gate.get("share")
    if _is_share(share):
        return float(share)
    return {GROUND_SHARE_RULE: P24_GROUND_SHARE, NEAREST_NODES_RULE: NEAREST_NODES_SHARE}.get(rule)


def _is_share(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def start_check_judge(record: Mapping) -> Optional[str]:
    """The rule and the share a record's localizations were judged by, as one label ("ground_share at 0.05"; the rule
    alone where it names no share), None where it judged nothing: what ``check_start_check_rules`` keeps apart."""
    rule = record_start_check_rule(record)
    if rule is None:
        return None
    share = record_start_check_share(record)
    return rule if share is None else f"{rule} at {share:g}"


def check_start_check_rules(records: Iterable[Mapping], *, row: str = "the row") -> None:
    """RowIdentityRefused when a row's records were judged by two start-check rules, or by one rule at two shares
    (``start_check_judge``; P24: an old record keeps ``nearest_nodes``, a new one ``ground_share``; P25: a ground_share
    record of P24 keeps its share, 0.2, a new one 0.05; none of them pool), naming each rule and share with its runs.
    Records whose gate names no rule or judged nothing join either."""
    groups: Dict[str, list] = {}
    for r in records:
        judge = start_check_judge(r)
        if judge is not None:
            groups.setdefault(judge, []).append((r.get("ids") or {}).get("run_id"))
    if len(groups) > 1:
        words = "; ".join(f"{judge} in {len(runs)} run(s) ({', '.join(map(str, runs[:3]))}"
                          f"{', ...' if len(runs) > 3 else ''})" for judge, runs in sorted(groups.items()))
        raise RowIdentityRefused(f"{row} mixes start checks judged by {len(groups)} rules or shares: {words}; a record "
                                 "keeps the rule and the share it was judged by, and records of two never pool (P24, "
                                 "P25, O21)")


def code_of(ids: Mapping) -> Optional[str]:
    """A record's code (owner decision O59): its ``ids.code_sha256``, a content hash of the folders its method ran; a
    record made before it holds none and is a condition of its own commit, ``commit:<method_commit>``, or of its own
    run, ``commit:<method_commit>:<run_id>``, when that commit had local changes (``+dirty``: the record does not say
    which, so two such runs cannot be told to have run one code); None when it holds neither."""
    code = ids.get("code_sha256")
    if code:
        return str(code)
    commit = ids.get("method_commit")
    if not commit:
        return None
    return f"commit:{commit}:{ids.get('run_id')}" if str(commit).endswith("+dirty") else f"commit:{commit}"


def _role_base(ids: Mapping, role, m: Mapping) -> tuple:
    """What a role's snapshot is known under (``known_snapshots``): the record's method, code and row label, the role,
    its model and its effort."""
    return (ids.get("method"), code_of(ids), ids.get("row_label"), str(role), m.get("model"), m.get("effort"))


def known_snapshots(records: Iterable[Mapping]) -> Dict[tuple, str]:
    """{(method, code, row label, role, model, effort): the one snapshot the clients of those runs reported} over
    ``records`` (owner decision O59): ``variant_of`` reads a role whose client reported none (a run killed before its
    result, a role that made no call) as that one, so the run stays in its condition's row; ``SNAPSHOT_NOT_KNOWN``
    where the runs report several (of which one a run without one ran cannot be told). A role no run reported a
    snapshot of is left out: its runs' snapshot stays empty (every Codex CLI run's). Every caller reads it over all the
    records it reads, so a run's condition never depends on a filter."""
    seen: Dict[tuple, set] = {}
    for r in records:
        ids = (r.get("ids") if isinstance(r, Mapping) else None) or {}
        models = ids.get("models") if isinstance(ids.get("models"), Mapping) else {}
        for role, m in models.items():
            if isinstance(m, Mapping) and m.get("snapshot"):
                seen.setdefault(_role_base(ids, role, m), set()).add(str(m["snapshot"]))
    return {base: next(iter(found)) if len(found) == 1 else SNAPSHOT_NOT_KNOWN for base, found in seen.items()}


def variant_of(ids: Mapping, known: Optional[Mapping] = None) -> Optional[str]:
    """A record's variant (owner decision O59): each role's model, effort and the snapshot its client reported
    (``ids.models``), in role order, as ``role=model/effort@snapshot`` joined by "; " (an effort not recorded left
    empty; a snapshot not recorded is the one ``known``, ``known_snapshots`` of the records it is read with, holds for
    its role, else empty); None for a run with no model role."""
    models = ids.get("models") if isinstance(ids.get("models"), Mapping) else {}
    if not models:
        return None
    parts = []
    for role, m in sorted(models.items()):
        m = m if isinstance(m, Mapping) else {}
        snapshot = m.get("snapshot") or (known or {}).get(_role_base(ids, role, m)) or ""
        parts.append(f"{role}={m.get('model') or ''}/{m.get('effort') or ''}@{snapshot}")
    return "; ".join(parts)


def condition_of(record: Mapping, known: Optional[Mapping] = None) -> tuple:
    """A record's condition (``CONDITION_KEY``): its method, its code (``code_of``), its variant (``variant_of``, a
    snapshot its client did not report read from ``known``, ``known_snapshots`` of the records it is read with) and its
    row label."""
    ids = (record.get("ids") if isinstance(record, Mapping) else None) or {}
    return (ids.get("method"), code_of(ids), variant_of(ids, known), ids.get("row_label"))


def _variant_words(variant: Optional[str]) -> str:
    """A variant in words: per role "navigator claude-opus-5-5 xhigh", its snapshot named only where it is not the
    model's id ("snapshot not reported" where it is ``SNAPSHOT_NOT_KNOWN``)."""
    words = []
    for part in (variant or "").split("; "):
        if not part:
            continue
        role, _, rest = part.partition("=")
        model, _, rest = rest.partition("/")
        effort, _, snapshot = rest.partition("@")
        tail = (" (snapshot not reported)" if snapshot == SNAPSHOT_NOT_KNOWN
                else f" (snapshot {snapshot})" if snapshot and snapshot != model else "")
        words.append(" ".join(x for x in (role, model, effort) if x) + tail)
    return ", ".join(words)


def condition_names(records: Iterable[Mapping], known: Optional[Mapping] = None) -> Dict[tuple, str]:
    """{condition: its name} over ``records`` (owner decision O59; each record's condition read with ``known``, default
    ``known_snapshots(records)``), as compare prints a row and takes ``--a`` and ``--b``: the method and its harness
    version (``ids.harness_version``), the commit of a record made before O59 (its first 8 characters; "local changes"
    and its run when that commit had them), the code's first 8 characters only when two codes share one method and
    version, the variant in words and the row label, joined by ", "; a name two conditions would share takes a short
    hash of its condition."""
    records = list(records)
    known = known_snapshots(records) if known is None else known
    versions: Dict[tuple, Optional[str]] = {}
    for r in records:
        cond = condition_of(r, known)
        version = ((r.get("ids") or {}).get("harness_version")) if isinstance(r, Mapping) else None
        if versions.get(cond) is None:
            versions[cond] = version
    codes: Dict[tuple, set] = {}
    for (method, code, _, _), version in versions.items():
        codes.setdefault((method, version), set()).add(code)
    names = {}
    for cond, version in versions.items():
        method, code, variant, label = cond
        head = " ".join(str(x) for x in (method, version) if x)
        if code and code.startswith("commit:"):
            commit, _, run = code[len("commit:"):].partition(":")
            head += f" (commit {commit[:8]}, local changes, run {run})" if run else f" (commit {commit[:8]})"
        elif code and len(codes[(method, version)]) > 1:
            head += f" (code {code[:8]})"
        names[cond] = ", ".join(x for x in (head, _variant_words(variant), label) if x)
    taken: Dict[str, int] = {}
    for name in names.values():
        taken[name] = taken.get(name, 0) + 1
    return {cond: name if taken[name] == 1 else f"{name} #{hashlib.sha256(json.dumps(cond).encode()).hexdigest()[:6]}"
            for cond, name in names.items()}


def check_row(identities: Iterable[Mapping], *, row: str = "the row") -> dict:
    """The one identity every run of a result row shares; RowIdentityRefused when any key but the planned reading takes
    two values (``ONE_VALUE_KEYS``: a null and a hash are two values) or a run has no config_sha256 (made before
    configs: it never joins a row). The planned reading (``planned_parse``) has its own, per-map rule
    (``check_readings``); the returned identity holds the row's readings as ``planned_parses`` {key id: topology
    sha256} when a run names one, and no ``planned_parse`` (a row's runs name one per map)."""
    items = [dict(i) for i in identities]
    if not items:
        raise RowIdentityRefused(f"{row} holds no run")
    unconfigured = [i.get("run", n) for n, i in enumerate(items) if not i.get("config_sha256")]
    if unconfigured:
        raise RowIdentityRefused(f"{row}: runs {unconfigured} have no config_sha256 (made before configuration v1); "
                                 "they never join a result row")
    mixed = {}
    for key in ONE_VALUE_KEYS:                # "run" names a run in a refusal; it is not part of the identity
        values = sorted({json.dumps(i.get(key)) for i in items})
        if len(values) > 1:
            mixed[key] = [json.loads(v) for v in values]
    if mixed:
        words = "; ".join(f"{k}: {v}" for k, v in mixed.items())
        raise RowIdentityRefused(f"{row} mixes {sorted(mixed)} ({words}); every run of a row shares one config, "
                                 "perception, skill library, camera rig, harness version, seat, client binary, Isaac image and map reader (owner "
                                 "decision C4; the rig: owner request 2026-10-22)")
    readings = check_readings(items, row=row)
    out = with_optional_keys({k: items[0].get(k) for k in ROW_IDENTITY_KEYS},
                             {k: v for k, v in items[0].items() if k != PLANNED_PARSE})
    if readings:
        out[ROW_READINGS] = readings
    return out


def _reading_of(item: Mapping, row: str) -> Optional[Tuple[str, str]]:
    """(key_id, topology_sha256) of the planned reading one identity names, None when it names none (absent or null);
    RowIdentityRefused when it names one that is not exactly {key_id, topology_sha256}, each 64 lower-case hex (the
    record schema's form: a reader that skips the schema, ``stats.row_summaries`` over loaded records, still never
    reads "AAAA..." and "aaaa..." as two maps)."""
    reading = item.get(PLANNED_PARSE)
    if reading is None:
        return None
    shaped = isinstance(reading, Mapping) and set(reading) == {"key_id", "topology_sha256"}
    key, topology = (reading.get("key_id"), reading.get("topology_sha256")) if shaped else (None, None)
    if not (shaped and all(isinstance(v, str) and _SHA256.fullmatch(v) for v in (key, topology))):
        raise RowIdentityRefused(f"{row}: run {item.get('run')!r} names the planned reading "
                                 f"{json.dumps(reading, default=str)[:120]}, not {{key_id, topology_sha256}}, each 64 "
                                 "lower-case hex (the record schema's form); a reading that cannot be read is never "
                                 "pooled")
    return key, topology


def _readings_by_key(items: Sequence[Mapping], row: str) -> Dict[str, Dict[str, list]]:
    """{parse key id: {topology sha256: [runs]}} over the identities that name a planned reading."""
    out: Dict[str, Dict[str, list]] = {}
    for n, i in enumerate(items):
        reading = _reading_of(i, row)
        if reading is not None:
            out.setdefault(reading[0], {}).setdefault(reading[1], []).append(i.get("run", n))
    return out


def _two_topologies(by_key: Mapping[str, Mapping[str, list]]) -> List[str]:
    """Each parse key under which two topologies or more are named, in words: the key, each topology's first 12 hex
    and its runs."""
    return [f"parse key {key[:12]} names {len(topos)} topologies: "
            + "; ".join(f"{topo[:12]} in run(s) {', '.join(map(str, runs[:3]))}{', ...' if len(runs) > 3 else ''}"
                        for topo, runs in sorted(topos.items()))
            for key, topos in sorted(by_key.items()) if len(topos) > 1]


def check_readings(identities: Iterable[Mapping], *, row: str = "the row") -> Dict[str, str]:
    """The row's readings, {parse key id: topology sha256} sorted by key ({} when no run names one); the rule of the
    ``planned_parse`` key (round 3, R), per map: a row spans areas, so maps, and its runs may name different parse keys,
    but one parse key (one map read by one step) names ONE topology, else RowIdentityRefused naming the key, both
    topologies' first 12 hex and their runs (the cache entry under that key was replaced between them). A run that names
    no reading beside runs that name one is refused when its ``map_reader`` says its method read a parse (which
    reading cannot be known: a record made before the key, or a run that planned none), and one that names a reading
    while its reader read none ("none" or no reader) is refused too; a run whose reader is none beside them is fine."""
    items = [dict(i) for i in identities]
    by_key = _readings_by_key(items, row)
    two = _two_topologies(by_key)
    if two:
        raise RowIdentityRefused(f"{row}: " + "; ".join(two) + "; one map read by one step is one reading in a row: "
                                 "its parse cache entry changed between these runs (round 3, R): re-run the older runs on the "
                                 "current reading, or table the runs of each reading apart")
    if not by_key:
        return {}
    unread = [i.get("run", n) for n, i in enumerate(items) if i.get(PLANNED_PARSE) is None
              and i.get("map_reader") not in (None, NO_MAP_READER)]
    if unread:
        raise RowIdentityRefused(f"{row}: run(s) {unread[:5]}{' ...' if len(unread) > 5 else ''} read a parse (their "
                                 "map_reader) but name no planned reading, beside runs that name one: which reading "
                                 "they read cannot be known, so they never pool with them (round 3, R): re-run them on the "
                                 "current code, or table them apart")
    no_reader = [i.get("run", n) for n, i in enumerate(items) if i.get(PLANNED_PARSE) is not None
                 and i.get("map_reader") in (None, NO_MAP_READER)]
    if no_reader:
        raise RowIdentityRefused(f"{row}: run(s) {no_reader[:5]}{' ...' if len(no_reader) > 5 else ''} name a planned "
                                 "reading but their map_reader read none: a reading no reader made is never pooled "
                                 "(round 3, R)")
    return {key: next(iter(topos)) for key, topos in sorted(by_key.items())}


def check_pair_readings(side_a: Iterable[Mapping], side_b: Iterable[Mapping], *,
                        rows: str = "the two rows") -> None:
    """RowIdentityRefused when a comparison's two rows (each a list of identities, ``record_identity`` with its
    ``run``) name one parse key with two topologies (round 3, R: the same map read by the same step, so the same
    reader, read as two readings: the cache changed between the two conditions' runs, which would confound the
    comparison), naming the key, both topologies and their runs. Rows whose runs name different keys (two readers, or
    other maps), or name none, pass; each row's own rule is ``check_readings``."""
    items = [dict(i) for i in side_a] + [dict(i) for i in side_b]
    two = _two_topologies(_readings_by_key(items, rows))
    if two:
        raise RowIdentityRefused(f"{rows}: " + "; ".join(two) + "; a pair of one reader on one map shares one "
                                 "reading: the parse cache entry changed between the two conditions' runs (round 3, R): "
                                 "re-run one condition's episodes on the other's reading before comparing them")
