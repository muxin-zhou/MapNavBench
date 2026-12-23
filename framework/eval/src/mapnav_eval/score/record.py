"""The episode record (``mapnav-episode-6``, ``episode_record.schema.json``): one per episode of one harness.

The runner fills the run fields (ids, declared arrival, end reason, cost, failure class); ``score.episode.score_episode``
fills the evaluation fields from the truth dump. Unknown is null, never 0. ``validate`` checks a record against the
schema (jsonschema is a dependency of the harness: there is no lenient fallback).

``identity`` is the run's row identity (``row_identity.ROW_IDENTITY_KEYS``: config_sha256, perception_sha256,
skill_bundle_sha256, rig_sha256, the episode axes robot_told, robot_executed and world_sha256, which a record
of 2026-11-03 or earlier lacks and is read through ``row_identity.axis_defaults``, sandbox_level, which it also
lacks and is read as ``pre-L0`` through ``row_identity.sandbox_default``, and harness_version, which a record of
2026-11-04 or earlier lacks and is read from its ``ids.harness_version``; null when unknown), copied from
report.json's ``row_identity``: every record of one result row shares it (``row_identity.check_record_row``), or the
row is refused.

``integrity`` is what the post-run checks found in what the method sent its models: ``leak_scan`` (``LEAK_STATES``:
clean, hits, incomplete, no_records; null when not recorded), ``leak_hits`` ({count, files}) and ``pictures`` (the
picture check's counts) and ``channel_reads`` (``CHANNEL_READ_STATES``: the privilege audit of the simulator's channel
reads, fw-16; null when not recorded, as in every record before it); ``integrity_fields`` builds it from report.json's
``leak_scan``, ``pictures_check`` and ``channel_reads``, and ``score.pairing.integrity_refusal`` keeps a record with
hits of either, an incomplete scan or none out of every comparison.

``ids.models`` names per role the requested model, its backend and effort, and the ``snapshot`` its command-line
client reported (null when there is none to name: report.json ``models.<role>.snapshot``).

``ids.code_sha256`` is a content hash of the folders the method ran (report.json's ``method_source``,
``mapnav_eval.hashing.code_sha256``) and ``ids.harness_version`` the version its harness reported in its trip_start
row (null when it wrote none): with the models they make the run's condition (owner decision O59,
``row_identity.condition_of``). Records of ``mapnav-episode-4`` carry neither: they stay readable, each a condition of
its own commit, and pairing refuses them.

``ids.seed`` is the seed the simulator was reset with, ``ids.repeat`` the repeat index of the run (``./mapnav run
--repeat K``): every repeat of an episode resets with the row's same seed, so repeats are told apart by ``repeat`` alone
and measure the method's own variation, not the simulator's. ``outcome.false_arrival`` is the scorer's
(``score.episode.false_arrival``). Records of ``mapnav-episode-2`` and earlier carry neither the seed nor the repeat:
they stay readable for diagnostics, and pairing refuses them (``score.pairing.unpairable_reason``).

The success columns are named by their zone (owner decision O25: the zones have a scale per setting): ``success`` the
headline zone, ``success_middle_zone`` and ``success_outer_zone`` the secondary columns, and ``outcome.success_zones``
the zones the outcome was scored at (its scale and three radii). Records of ``mapnav-episode-3`` named the columns by
their outdoor radii (``success_footprint_5m``, ``success_footprint_10m``): they stay readable for diagnostics, and
pairing refuses them.

``metrics`` (new in ``mapnav-episode-6``) is the scorer's metrics block (``score.metrics``). A record of
``mapnav-episode-5`` has the same fields without it: it is read as the current schema (``upgrade``, which ``validate``
and the scorer apply), and pairs as it did, since its scoring meta names the scorer that scored it.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..provenance import file_sha256
from .row_identity import IDENTITY_KEYS, ROW_IDENTITY_KEYS, with_optional_keys
from ..paths import resource

SCHEMA_PATH = resource(__package__, "episode_record.schema.json")
SCHEMA_VERSION = "mapnav-episode-6"
# Older schemas read as the current one (``upgrade``): mapnav-episode-5 is mapnav-episode-6 without the metrics block.
ADAPTED_VERSIONS = ("mapnav-episode-5",)
RUN_FIELDS = {
    "ids": ["method", "method_commit", "code_sha256", "harness_version", "harness_tag", "episode_set_key", "episode_id",
            "seed", "repeat", "setting", "area", "body", "map_level", "trip_sequence_id", "trip_index", "memory_mode",
            "models", "run_id", "t_start", "t_end", "oracle_channels", "row_label"],
    "outcome": ["declared_arrival", "end_reason", "rescues", "rerun", "supersedes", "success", "false_arrival",
                "success_middle_zone", "success_outer_zone", "success_zones", "success_goal_node", "d_footprint_m",
                "d_goal_node_m", "spl", "path_length_m", "ref_length_m", "success_oracle_autostop",
                "carriageway_off_crossing_m", "unmarked_crossings", "goal_side", "goal_before"],
    "localization": ["initial", "moving_steps"],
    "cost": ["calls", "tokens_in", "tokens_out", "latency_s", "sim_time_s", "wall_time_s", "usd_list_equiv"],
    # the run's row identity (score.row_identity.ROW_IDENTITY_KEYS): the runner fills rig_sha256 (the camera rig);
    # null when unknown
    "identity": list(ROW_IDENTITY_KEYS),
    # what the post-run checks found in what the method sent its models (the runner fills it from report.json's
    # leak_scan and pictures_check: ``integrity_fields``); null when not recorded, which a comparison refuses
    "integrity": ["leak_scan", "leak_hits", "pictures", "channel_reads"],
}
LEAK_STATES = ("clean", "hits", "incomplete", "no_records")   # integrity.leak_scan (null: not recorded)
CHANNEL_READ_STATES = ("clean", "hits")      # integrity.channel_reads (null: not recorded, as in records before fw-16)


def load_schema() -> dict:
    return json.loads(SCHEMA_PATH.read_text())


def new_record(identity=None, **ids) -> dict:
    """A record with every field null, the ids filled from the keyword arguments and the row identity from
    ``identity`` (``ROW_IDENTITY_KEYS``; a key left out is null). Defaults: setting "U", memory_mode "none",
    oracle_channels [], models {}."""
    unknown = set(ids) - set(RUN_FIELDS["ids"])
    if unknown:
        raise KeyError(f"not record ids: {sorted(unknown)}")
    unknown = set(identity or {}) - set(IDENTITY_KEYS)
    if unknown:
        raise KeyError(f"not identity keys: {sorted(unknown)}")
    rec: Dict[str, Any] = {"schema_version": SCHEMA_VERSION}
    for group, keys in RUN_FIELDS.items():
        rec[group] = {k: None for k in keys}
    rec["ids"].update({"setting": "U", "memory_mode": "none", "oracle_channels": [], "models": {}})
    rec["ids"].update(ids)
    rec["identity"] = with_optional_keys({k: (identity or {}).get(k) for k in ROW_IDENTITY_KEYS}, identity or {})
    rec["failure_class"] = None
    rec["failure"] = None
    return rec


def integrity_fields(leak: Optional[dict], pictures: Optional[dict] = None,
                     channel_reads: Optional[dict] = None) -> dict:
    """The record's ``integrity`` from report.json's ``leak_scan`` (``mapnav_runner.leak_scan.scan``'s result, or
    {"error": ..., "clean": None} when the scan raised) and ``pictures_check`` (its ``counts``; None: not run;
    ``pictures_error``, the error's type, added only when the check raised, which a comparison refuses).
    ``leak_scan``: "hits" when the scan found any, "clean" when it read every file and found none, "no_records" when
    it was skipped for want of the method's records folder and no model call is reported, "incomplete" otherwise (an
    unreadable file, an error, a missing truth dump, more model calls in the usage than call records found, or a call
    count the harness did not report as the scan requires, for every role of its contract, an integer of 0 or more:
    the scan's ``incomplete``); null for no scan at all. ``channel_reads`` (report.json's, ``leak_scan.channel_reads``):
    "hits" when a channel above the method's privilege was served outside a labelled oracle row, "clean" when the
    audit read the truth dump and found none, null when it did not run."""
    if leak is None:
        state, hits = None, None
    elif leak.get("hits_total"):
        state = "hits"
    elif leak.get("clean") is True and not leak.get("incomplete"):
        state = "clean"
    elif leak.get("skip") == "no_records" and not leak.get("incomplete"):
        state = "no_records"
    else:
        state = "incomplete"
    if leak is not None:
        count = leak.get("hits_total")
        hits = ({"count": int(count), "files": sorted(leak.get("files_with_hits") or [])}
                if isinstance(count, int) and not isinstance(count, bool) else None)
    counts = (pictures or {}).get("counts") if isinstance(pictures, dict) else None
    reads = (channel_reads or {}).get("clean") if isinstance(channel_reads, dict) else None
    out = {"leak_scan": state, "leak_hits": hits, "pictures": dict(counts) if isinstance(counts, dict) else None,
           "channel_reads": None if reads is None else ("clean" if reads else "hits")}
    error = pictures.get("error") if isinstance(pictures, dict) and not isinstance(counts, dict) else None
    if error is not None:                     # the check ran and raised: not "did not run" (optional field, J3)
        out["pictures_error"] = str(error.get("type") if isinstance(error, dict) else error) or "error"
    return out


def upgrade(record: dict) -> dict:
    """A copy of ``record`` as the current schema: a record of an ``ADAPTED_VERSIONS`` schema without a metrics block
    takes the current version (its fields are the same); any other record is copied as it is."""
    rec = copy.deepcopy(record)
    if isinstance(rec, dict) and rec.get("schema_version") in ADAPTED_VERSIONS and "metrics" not in rec:
        rec["schema_version"] = SCHEMA_VERSION
    return rec


def validate(record: dict) -> List[str]:
    """Errors against the schema (empty list = valid), of the record as ``upgrade`` reads it."""
    import jsonschema
    v = jsonschema.Draft202012Validator(load_schema())
    return [f"{'/'.join(str(p) for p in e.absolute_path) or '(top)'}: {e.message}"
            for e in v.iter_errors(upgrade(record))]


def episode_set_key(path) -> str:
    """The identity of an episode file: "es-" + the first 16 hex of its sha256."""
    return "es-" + file_sha256(path)[:16]
