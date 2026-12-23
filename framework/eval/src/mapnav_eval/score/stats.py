"""The comparison statistics of scored episode records. EVALUATION SIDE ONLY; numpy and the standard library.

The unit is the EPISODE (an episode id at one setting, map level and trip index): the repeats of one episode are
kept together. Every rate and mean of a row is the mean over its episodes of the per-episode mean over that episode's
runs, n is the number of episodes, and every bootstrap resamples EPISODES with all their runs (a cluster bootstrap),
never runs.

- ``wilson``: the Wilson score interval of k successes in n trials.
- ``cluster_bootstrap``: the percentile interval of the mean of per-episode means, episodes resampled, with the fixed
  ``BOOTSTRAP_SEED`` and ``BOOTSTRAP_RESAMPLES`` (both printed by every caller and recorded in its JSON). Fewer than
  ``MIN_BOOTSTRAP_EPISODES`` episodes give no interval (``TooFewEpisodes``), never a degenerate one.
- ``row_summaries``: per row (``ROW_KEY``: a condition, ``row_identity.condition_of``: method, code, variant and row
  label, owner decision O59; at one setting and map level; each with its ``condition`` name) n episodes, n runs, every
  metric of the registry (``metrics.registered``: success, SPL, false arrival and the rest of the ladder) with its
  interval and its ``not_recorded_runs`` (a record without the value, or with null, is "not recorded" and left out of
  that metric, never guessed), the mean list-equivalent cost, the end-reason counts (``pairing.end_reason_counts``)
  and the failure-reason counts (``failure_reason_counts``); the navigation failure modes' counts
  (``nav_failure_mode_counts``, ``nav_failure_modes``) only in a row one of whose runs recorded a mode, so a row of
  records scored before them reads as before.
  The false arrival is a share of ALL the row's runs (a run that never declared counts as no false arrival), per
  episode as every rate; beside it, ``false_arrival_per_declared`` counts the false arrivals over the runs that
  declared an arrival (false, declared, rate; no interval), the figure ``./mapnav arrivals`` reports: the two answer
  different questions, and every table names which it gives.
  A success or false-arrival rate takes the Wilson interval when every episode has exactly one run (k of n episodes);
  with repeats the outcome is no longer one Bernoulli trial per episode, and the rate takes the cluster bootstrap
  interval instead (``interval`` names which). Class-D records count for no method (``pairing``) and are left out of
  every rate, counted in ``n_class_d``. Every record of a row shares one identity (``row_identity.check_record_row``:
  config, perception, skill library, camera rig; owner decision C4), given as the row's ``identity``, and one cap
  table (the three fixed caps and the walk cap's rule, read from each record's scoring meta: ``row_summaries`` takes
  the records' metas, {run_id: episode_scoring.json}); a row that mixes either, or holds a record without one, raises
  ``RowIdentityRefused``. A row is also of one purpose (``row_identity.run_purpose``, read from the same metas;
  round 1, B1): the records of one condition, setting and map level made for two purposes are two rows, each with
  its ``purpose``, the comparison rows first, never one row; and a run is counted once: two records with one run id
  (a folder read twice, a copied record) raise ``DuplicateRunRefused`` (``duplicate_runs``; B2), never a row whose
  n_runs counts one run twice. A record that names no run (``row_identity.record_refusal``: no ids or outcome object,
  or a missing, null, non-string or empty run id) raises ``RecordRefused`` before any row: its scoring meta could not
  be told from another's, so it would join a row it was never checked for.
- ``paired_difference``: the paired comparison of two rows from ``pairing.pair_records``'s result: per episode the
  mean over its paired repeats on each side, then the per-episode difference (a - b), its mean and cluster bootstrap
  interval over episodes, for every registered metric. Fewer than ``MIN_PAIRED_EPISODES`` paired episodes raise
  ``TooFewEpisodes`` for success and SPL (``Metric.paired``); any other metric then carries no difference and says why.
  No difference is reported without its interval.
"""
from __future__ import annotations

import json
import math
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .failure import FAILURE_REASON_VERSION, NAV_FAILURE_MODE_VERSION
from .metrics import registered
from .pairing import end_reason_counts
from .row_identity import (CONDITION_KEY, RecordRefused, RowIdentityRefused, check_record_row, condition_names,
                           condition_of, known_snapshots, record_refusal, run_purpose)

Z95 = 1.959963984540054          # the two-sided 95 % normal quantile
BOOTSTRAP_SEED = 20261021        # fixed: the same records give the same interval on every machine
BOOTSTRAP_RESAMPLES = 10000
# The fewest episodes a percentile bootstrap interval is given for: with fewer, the resampled means take too few
# distinct values for the 2.5 and 97.5 percentiles to mean anything (with 5 episodes, 1 in 3125 resamples repeats one
# episode five times). A paired difference needs this many PAIRED episodes.
MIN_BOOTSTRAP_EPISODES = 10
MIN_PAIRED_EPISODES = MIN_BOOTSTRAP_EPISODES
EPISODE_KEY = ("episode_id", "setting", "map_level", "trip_index")   # what one episode is: its repeats share it
ROW_KEY = CONDITION_KEY + ("setting", "map_level")   # a result row: one condition at one setting and map level
COMPARISON_PURPOSE = "comparison"   # its rows come first (``run_purpose``'s default); every other purpose's follow


class TooFewEpisodes(ValueError):
    """Fewer episodes than an interval needs: no interval, and no difference without one."""


class DuplicateRunRefused(RowIdentityRefused):
    """Two records claim one run id: one run would be counted twice (its n_runs doubled, its interval changed). It is a
    ``RowIdentityRefused`` so that every caller that refuses a row which cannot be tabled (compare, a library reader)
    refuses this row too; its message names the run ids and says "one run is counted once", never "mixes"."""


def bootstrap_settings() -> dict:
    """The fixed bootstrap settings, as every output records them."""
    return {"seed": BOOTSTRAP_SEED, "resamples": BOOTSTRAP_RESAMPLES, "unit": "episode",
            "interval": "percentile 95 %", "min_episodes": MIN_BOOTSTRAP_EPISODES}


def wilson(k: int, n: int, z: float = Z95) -> Tuple[Optional[float], Optional[float]]:
    """The Wilson score interval of ``k`` successes in ``n`` trials ((None, None) for n = 0)."""
    if n <= 0:
        return None, None
    if not 0 <= k <= n:
        raise ValueError(f"wilson: k={k} is not within 0..n={n}")
    p, z2 = k / n, z * z
    centre = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def cluster_bootstrap(clusters: Sequence[Sequence[float]], *, seed: int = BOOTSTRAP_SEED,
                      resamples: int = BOOTSTRAP_RESAMPLES,
                      min_clusters: int = MIN_BOOTSTRAP_EPISODES) -> Tuple[float, float, float]:
    """(estimate, lo, hi): the mean of per-cluster means and its percentile 95 % interval, CLUSTERS resampled with
    replacement (each with all its values: an episode with all its repeats). Raises TooFewEpisodes below
    ``min_clusters``, ValueError for an empty cluster."""
    if any(len(c) == 0 for c in clusters):
        raise ValueError("cluster_bootstrap: an empty cluster")
    if len(clusters) < min_clusters:
        raise TooFewEpisodes(f"{len(clusters)} episode(s); a bootstrap interval needs at least {min_clusters}")
    means = np.array([float(np.mean(np.asarray(c, dtype=float))) for c in clusters])
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(means), size=(resamples, len(means)))
    boot = means[draws].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(means.mean()), float(lo), float(hi)


def _known(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _episode(r: dict) -> tuple:
    return tuple((r.get("ids") or {}).get(k) for k in EPISODE_KEY)


def row_key(r: dict, known: Optional[Mapping] = None) -> tuple:
    """A record's result row (``ROW_KEY``): its condition (``row_identity.condition_of``, read with ``known``), its
    setting and its map level."""
    ids = r.get("ids") or {}
    return condition_of(r, known) + (ids.get("setting"), ids.get("map_level"))


def row_purpose_key(r: dict, meta: Mapping, known: Optional[Mapping] = None) -> tuple:
    """The row a record joins in ``row_summaries``: its ``row_key`` and its run's purpose (``run_purpose``, from
    ``meta``): a diagnostic run is a row of its own beside the comparison row of its condition, setting and level."""
    return row_key(r, known) + (run_purpose(r, meta),)


def _run_key(run_id) -> tuple:
    """A run id as a key that tells 1 from "1" (records are JSON: no coercion between them)."""
    return type(run_id).__name__, json.dumps(run_id, sort_keys=True, default=str)


def duplicate_runs(records: Sequence[dict]) -> List[Tuple[object, List[int]]]:
    """[(run id, [the indices of its records])] of every run id that two records of ``records`` or more claim, in the
    order first met; [] when each run is there once. A record that names no run (``row_identity.record_refusal``: no
    ids object, a missing, null, non-string or empty run id) claims none here: every caller refuses it before it asks
    (``row_summaries`` raises ``RecordRefused``; ``./mapnav compare`` and ``./mapnav arrivals`` name its file)."""
    seen: Dict[tuple, Tuple[object, List[int]]] = {}
    for i, r in enumerate(records):
        ids = r.get("ids") if isinstance(r, dict) else None
        rid = ids.get("run_id") if isinstance(ids, dict) else None
        if rid is not None:
            seen.setdefault(_run_key(rid), (rid, []))[1].append(i)
    return [(rid, idx) for rid, idx in seen.values() if len(idx) > 1]


def _by_episode(records: Iterable[dict], value) -> List[List[float]]:
    """The known values of ``value(record)`` grouped by episode (episodes with no known value left out)."""
    groups: Dict[tuple, List[float]] = {}
    for r in records:
        v = value(r)
        if v is not None:
            groups.setdefault(_episode(r), []).append(float(v))
    return [groups[k] for k in sorted(groups, key=str)]


def _interval(clusters: List[List[float]], kind: str = "auto") -> dict:
    """A rate or mean over episodes with its interval: with ``kind`` "auto", Wilson when every episode is one 0/1 run,
    else (and always with "cluster_bootstrap") the cluster bootstrap; ``n`` episodes, ``n_runs`` runs. Too few episodes
    for the bootstrap: the estimate, no interval."""
    n, n_runs = len(clusters), sum(len(c) for c in clusters)
    out = {"n": n, "n_runs": n_runs, "estimate": None, "lo": None, "hi": None, "interval": None}
    if n == 0:
        return out
    out["estimate"] = float(np.mean([np.mean(c) for c in clusters]))
    binary = all(v in (0.0, 1.0) for c in clusters for v in c)
    if kind == "auto" and binary and n_runs == n:
        k = int(sum(c[0] for c in clusters))
        out.update(zip(("lo", "hi"), wilson(k, n)), interval="wilson", k=k)
        return out
    try:
        _, out["lo"], out["hi"] = cluster_bootstrap(clusters)
        out["interval"] = "cluster bootstrap"
    except TooFewEpisodes as exc:
        out["interval"] = f"none: {exc}"
    return out


def failure_reason_counts(records: Iterable[dict]) -> Dict[str, int]:
    """{failure reason: runs} over ``records`` (``score.failure``; successful runs have none and are not counted), with
    "not_recorded" for the runs scored without the reason at this version of its rules."""
    counts: Dict[str, int] = {}
    for r in records:
        stored = (r.get("metrics") or {}).get("failure_reason")
        recorded = isinstance(stored, dict) and stored.get("version") == FAILURE_REASON_VERSION
        reason = stored.get("reason") if recorded else "not_recorded"
        if reason is not None:                 # None: a successful run
            counts[reason] = counts.get(reason, 0) + 1
    return dict(sorted(counts.items()))


def nav_failure_mode_counts(records: Iterable[dict]) -> Optional[Dict[str, int]]:
    """{navigation failure mode: runs} over ``records`` (``failure.nav_failure_mode``; a run with no mode, a success or
    a class-D run among them, is not counted), with "not_recorded" for the runs scored without the mode at this version
    of its rules; None when no run of ``records`` recorded it (a row scored before it carries no count)."""
    counts: Dict[str, int] = {}
    recorded_any = False
    for r in records:
        stored = (r.get("metrics") or {}).get("nav_failure_mode")
        recorded = isinstance(stored, dict) and stored.get("version") == NAV_FAILURE_MODE_VERSION
        recorded_any = recorded_any or recorded
        if not recorded and (r.get("failure_class") == "D" or (r.get("outcome") or {}).get("success") is True):
            continue                           # no mode to record: never counted as not recorded
        mode = stored.get("mode") if recorded else "not_recorded"
        if mode is not None:
            counts[mode] = counts.get(mode, 0) + 1
    return dict(sorted(counts.items())) if recorded_any else None


def false_arrival_per_declared(records: Iterable[dict]) -> dict:
    """The false arrivals over the runs that declared an arrival (module docstring): {"false": runs whose
    ``outcome.false_arrival`` is true, "declared": runs that declared an arrival with a known false arrival, "rate":
    false / declared, None when none declared}. Class-D records are the caller's to leave out."""
    false = declared = 0
    for r in records:
        out = r.get("outcome") or {}
        if out.get("declared_arrival") is True and isinstance(out.get("false_arrival"), bool):
            declared += 1
            false += out["false_arrival"]
    return {"false": false, "declared": declared, "rate": false / declared if declared else None}


def row_summaries(records: Iterable[dict], meta: Mapping, names: Optional[Mapping] = None,
                  known: Optional[Mapping] = None) -> List[dict]:
    """One summary per row (``ROW_KEY``) of scored records (module docstring), rows in sorted order; ``meta``: the
    records' scoring metas ({run_id: episode_scoring.json}, ``pairing.scoring_meta_index``), whose run rules give each
    record's cap table; ``names`` and ``known``: the conditions' names and the snapshots they are read with
    (``row_identity.condition_names``, ``known_snapshots``; default: those of ``records``). A caller that tables a part
    of what it read gives both of all it read, so a run's condition and its name never depend on the part.
    The records of one row (``ROW_KEY``) made for two purposes are two rows (``row_purpose_key``), each with its
    ``purpose``: the comparison rows first, in sorted order, then every other purpose's. A record that names no run
    raises ``RecordRefused`` (``record_refusal``, each named by its place in ``records``); two records with one run id
    raise ``DuplicateRunRefused``, naming the run ids."""
    records = list(records)
    unnamed = [(i, why) for i, r in enumerate(records) for why in [record_refusal(r)] if why]
    if unnamed:
        raise RecordRefused(f"{len(unnamed)} record(s) that can never join a row: "
                            + "; ".join(f"record {i}: {why}" for i, why in unnamed[:5]))
    twice = duplicate_runs(records)
    if twice:
        raise DuplicateRunRefused(f"{len(twice)} run id(s) claimed by two records or more: "
                                  + "; ".join(f"{rid!r} by {len(idx)} records" for rid, idx in twice[:5])
                                  + "; one run is counted once (a folder read twice, or a record copied, would count "
                                  "it twice and change its row's n_runs and interval)")
    known = known_snapshots(records) if known is None else known
    names = condition_names(records, known) if names is None else names
    rows: Dict[tuple, List[dict]] = {}
    for r in records:
        rows.setdefault(row_purpose_key(r, meta, known), []).append(r)
    out = []
    for full in sorted(rows, key=lambda k: (k[-1] != COMPARISON_PURPOSE, k[-1], str(k[:-1]))):
        allr, key, purpose = rows[full], full[:-1], full[-1]
        condition = names.get(key[:len(CONDITION_KEY)])
        identity = check_record_row(allr, meta, row=f"row {condition} setting {key[-2]} {key[-1]}"
                                                    + ("" if purpose == COMPARISON_PURPOSE else f", {purpose} runs"))
        recs = [r for r in allr if r.get("failure_class") != "D"]
        costs = [(r.get("cost") or {}).get("usd_list_equiv") for r in recs]
        costs = [float(c) for c in costs if _known(c)]
        modes = nav_failure_mode_counts(allr)
        out.append({
            **dict(zip(ROW_KEY, key)), "purpose": purpose, "condition": condition,
            "harness_version": next((v for r in allr for v in [(r.get("ids") or {}).get("harness_version")] if v),
                                    None),
            "identity": identity,
            "n_episodes": len({_episode(r) for r in recs}), "n_runs": len(recs), "n_class_d": len(allr) - len(recs),
            **{m.name: {**_interval(_by_episode(recs, m.read), m.interval),
                        "not_recorded_runs": sum(m.read(r) is None for r in recs)} for m in registered()
               if not m.optional or any(m.read(r) is not None for r in recs)},   # an optional one: where recorded
            "false_arrival_per_declared": false_arrival_per_declared(recs),    # beside the share of all runs (W8)
            "failure_reasons": failure_reason_counts(allr),
            **({} if modes is None else {"nav_failure_modes": modes}),     # where a run recorded one
            "cost_usd_mean": {"mean": float(np.mean(costs)) if costs else None, "n_runs": len(costs)},
            "end_reasons": next(iter(end_reason_counts(allr).values()), {}),
        })
    return out


def paired_difference(paired: dict) -> dict:
    """The paired comparison of ``pairing.pair_records``'s result (module docstring): per metric (success, SPL) the
    mean per-episode difference a - b with its cluster bootstrap interval over the paired episodes, the number of
    paired episodes and runs, and pairing's own counts (only_a, only_b, class-D losses). Raises TooFewEpisodes when a
    metric has fewer than ``MIN_PAIRED_EPISODES`` paired episodes: no difference without its interval."""
    episodes: Dict[tuple, List[tuple]] = {}
    for ra, rb in paired["pairs"]:
        episodes.setdefault(_episode(ra), []).append((ra, rb))
    out = {}
    for metric in registered():
        name, value = metric.name, metric.read
        diffs, n_runs = [], 0
        for key in sorted(episodes, key=str):
            both = [(value(a), value(b)) for a, b in episodes[key]]
            both = [(x, y) for x, y in both if x is not None and y is not None]
            if both:
                n_runs += len(both)
                diffs.append([float(np.mean([x for x, _ in both]) - np.mean([y for _, y in both]))])
        if metric.optional and not diffs:     # reported only where recorded (metrics module docstring)
            continue
        if len(diffs) < MIN_PAIRED_EPISODES:
            why = (f"{name}: {len(diffs)} paired episode(s) with a known value on both sides; a difference is given "
                   f"only with its bootstrap interval, which needs at least {MIN_PAIRED_EPISODES}")
            if metric.paired:
                raise TooFewEpisodes(why)
            out[name] = {"mean_difference": None, "lo": None, "hi": None, "n": len(diffs), "n_pairs": n_runs,
                         "interval": f"none: {why}"}
            continue
        est, lo, hi = cluster_bootstrap(diffs, min_clusters=MIN_PAIRED_EPISODES)
        out[name] = {"mean_difference": est, "lo": lo, "hi": hi, "n": len(diffs), "n_pairs": n_runs}
    return {"metrics": out, "n_paired_episodes": len(episodes), "n_pairs": len(paired["pairs"]),
            "only_a": len(paired["only_a"]), "only_b": len(paired["only_b"]),
            "lost_class_d": len(paired["lost_class_d"]), "summary": paired.get("summary"),
            "bootstrap": bootstrap_settings()}
