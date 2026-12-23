"""Stage 2's per-level attribution of a model's arrivals on the map ladder (H2): what a level's content costs, what
grounding costs, and what reading and planning leave. Each is a contrast of two rows on the same trips, with a trip
bootstrap's interval. Also: the within-model partial Spearman correlation of a trip's world decision load with its
success rate, route length held out. EVALUATION SIDE ONLY: statistics over scored outcomes, no truth read.

The rows of a ladder level Mk (one value per run; the metric is success unless another is named) are ``CONDITIONS``:

- ``ideal``: the ideal navigator's. It reads the level's map exactly, knows its pose and walks without error; it is
  model-free (a reference planner, run or computed offline: a table's rows). No row of the framework is one yet:
  oracle_route walks the frozen route whatever the level, so its runs taken as ``ideal`` make every content loss zero
  by construction (docs/KNOWN_GAPS.md).
- ``true_pose``: the model told its true pose on the level's map at every step (O102's labelled oracle row,
  ``oracle-pose``).
- ``plain``: the model alone (the paper's row, setting U).

The trips T(m, k) of a model m at a level k are those with a value in all four of Ideal(M0), Ideal(Mk),
TruePose(m, k) and Plain(m, k). Over them:

    content_loss(Mk)              = Ideal(M0) - Ideal(Mk)
    grounding_loss(Mk)            = TruePose(Mk) - Plain(Mk)
    reading_planning_residual(Mk) = Ideal(Mk) - TruePose(Mk)

Each term is the mean over T(m, k) of the per-trip difference of per-trip means (a trip's repeats are averaged
first). So the three add up, trip by trip and in the mean, to total(Mk) = Ideal(M0) - Plain(Mk).

A trip missing one of the four is left out of every term and named in ``trips_left_out``. No term is measured on
other trips than another, and no term depends on the order the factors are taken in. A sequential decomposition
(Stage 1's Eq. (2)) has that leak: each step's baseline is the previous step's row, measured on that row's own trips.

The intervals are the percentile 95 % interval of the trip bootstrap. The trips of T(m, k) are resampled with
replacement, and every term (and total) is computed from the same draws: ``resamples`` draws from a generator seeded
with ``seed``, a new one for each (model, level). The defaults are ``stats.BOOTSTRAP_SEED`` and
``stats.BOOTSTRAP_RESAMPLES``, so the same runs give the same interval on every machine. There is no interval below
``min_trips`` trips (``stats.MIN_BOOTSTRAP_EPISODES``): its ``interval`` says why.

``within_model_partial_spearman`` gives r_s(I_world, SR | L*) for each model. Over its trips, it is Spearman's partial
correlation of the trip's world decision load I_world with its success rate SR, controlling for its route length L*.
SR is the mean of the trip's runs in the rows and levels chosen (default: ``plain`` at every level). The statistic is
the Pearson partial correlation of the three ranks, ties ranked by their mean rank. Its interval comes from the same
trip bootstrap; a resample whose correlation is undefined (a constant rank) is left out, and the count of those is
reported.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .stats import BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED, MIN_BOOTSTRAP_EPISODES

SCHEMA = "mapnav.stage2_attribution/1"
CONDITIONS = ("ideal", "true_pose", "plain")
TERMS = ("content_loss", "grounding_loss", "reading_planning_residual")
LEVELS = ("M0", "M1", "M2", "M3", "M4")
BASE_LEVEL = "M0"
INTERVAL = "percentile 95 % of the trip bootstrap"


@dataclass(frozen=True)
class Run:
    """One run's value: its trip, ladder level (``LEVELS``), row (``CONDITIONS``), model (None for ``ideal``) and the
    metric's value; the trip's route length L* and world decision load I_world where known."""
    trip: str
    level: str
    condition: str
    model: Optional[str]
    value: float
    ref_length_m: Optional[float] = None
    i_world: Optional[float] = None


def level_name(level) -> str:
    """A ladder level as ``LEVELS`` names it: "M2", the framework's "L2", or 2. ValueError for anything else."""
    text = str(level).strip()
    if text.isdigit():
        text = f"M{text}"
    elif text[:1] in ("L", "l", "m"):
        text = "M" + text[1:]
    if text not in LEVELS:
        raise ValueError(f"not a ladder level: {level!r} (one of {list(LEVELS)}, or L0 to L4)")
    return text


def _number(v) -> Optional[float]:
    """``v`` as a finite float (a bool as 0 or 1; a numeric string too), or None."""
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, str):
        text = v.strip().lower()
        if text in ("true", "false"):
            return 1.0 if text == "true" else 0.0
        try:
            v = float(text)
        except ValueError:
            return None
    if isinstance(v, (int, float, np.integer, np.floating)) and math.isfinite(float(v)):
        return float(v)
    return None


def runs_from_rows(rows: Iterable[Mapping], metric: str = "success") -> Tuple[List[Run], int]:
    """(runs, not_recorded) of table rows, each a mapping with ``trip``, ``level``, ``condition``, ``model`` (not
    needed for ``ideal``, and ignored there) and the metric's column (a bool, 0/1 or a number), optional
    ``ref_length_m`` and ``i_world``. A row whose value is empty or not a number is not recorded: counted, never
    guessed. ValueError naming the row (its index) for a row without a trip, a level, a known row or a model."""
    out, skipped = [], 0
    for i, row in enumerate(rows):
        trip, condition = row.get("trip"), str(row.get("condition") or "").strip()
        if trip in (None, ""):
            raise ValueError(f"row {i}: no trip")
        if condition not in CONDITIONS:
            raise ValueError(f"row {i}: condition {row.get('condition')!r} is not one of {list(CONDITIONS)}")
        try:
            level = level_name(row.get("level"))
        except ValueError as exc:
            raise ValueError(f"row {i}: {exc}") from None
        model = None if condition == "ideal" else (str(row.get("model") or "").strip() or None)
        if condition != "ideal" and model is None:
            raise ValueError(f"row {i}: a {condition} row names its model")
        value = _number(row.get(metric))
        if value is None:
            skipped += 1
            continue
        out.append(Run(str(trip), level, condition, model, value, _number(row.get("ref_length_m")),
                       _number(row.get("i_world"))))
    return out, skipped


# The row of a scored run's setting (``ids.setting``): the paper's row and O102's labelled oracle row. Any other
# setting (K, the start-and-route row, a reference harness's own) is no row of the decomposition unless named.
SETTING_CONDITIONS = {"U": "plain", "oracle-pose": "true_pose"}


def model_of(record: Mapping) -> str:
    """A scored run's model, as the within-model analysis keys it: its method and each role's model,
    "<method>:<role>=<model>[,...]" ("<method>:-" for a model-free method)."""
    ids = record.get("ids") or {}
    roles = [f"{role}={(spec or {}).get('model') if isinstance(spec, Mapping) else spec}"
             for role, spec in sorted((ids.get("models") or {}).items())]
    return f"{ids.get('method')}:" + (",".join(roles) if roles else "-")


def runs_from_records(records: Iterable[Mapping], *, metric: str = "success",
                      setting_conditions: Optional[Mapping[str, str]] = None) -> Tuple[List[Run], int]:
    """(runs, not_recorded) of scored episode records: the trip is the episode id, the level the map level, the row
    by the run's setting (``SETTING_CONDITIONS`` unless given: a record of another setting is left out), the model
    ``model_of`` (none for ``ideal``), the value ``outcome[metric]`` (a metric of the record's ``metrics`` block when
    the outcome has none), L* the record's frozen ``outcome.ref_length_m``. A class-D record counts for no method and is
    left out; a record without the value is not recorded."""
    rows = []
    rules = dict(SETTING_CONDITIONS if setting_conditions is None else setting_conditions)
    for rec in records:
        ids, out = rec.get("ids") or {}, rec.get("outcome") or {}
        condition = rules.get(ids.get("setting"))
        if condition is None or rec.get("failure_class") == "D":
            continue
        value = out.get(metric) if metric in out else \
            (((rec.get("metrics") or {}).get("values") or {}).get(metric) or {}).get("value")
        rows.append({"trip": ids.get("episode_id"), "level": ids.get("map_level"), "condition": condition,
                     "model": None if condition == "ideal" else model_of(rec), metric: value,
                     "ref_length_m": out.get("ref_length_m")})
    return runs_from_rows(rows, metric)


def with_trips(runs: Iterable[Run], trips: Mapping[str, Mapping]) -> List[Run]:
    """``runs`` with each trip's ``i_world`` and ``ref_length_m`` from ``trips`` ({trip: {i_world, ref_length_m}})
    where a run does not give them; ValueError where a run gives another value than the trip table."""
    out = []
    for r in runs:
        known = trips.get(r.trip) or {}
        fill = {}
        for key in ("i_world", "ref_length_m"):
            given = _number(known.get(key))
            if given is None:
                continue
            if getattr(r, key) is not None and abs(getattr(r, key) - given) > 1e-9:
                raise ValueError(f"trip {r.trip!r}: a run gives {key} {getattr(r, key)}, the trip table {given}")
            fill[key] = given
        out.append(Run(r.trip, r.level, r.condition, r.model, r.value, fill.get("ref_length_m", r.ref_length_m),
                       fill.get("i_world", r.i_world)))
    return out


def _per_trip(runs: Iterable[Run]) -> Dict[tuple, Dict[str, float]]:
    """{(condition, model, level): {trip: the mean of its runs' values}}."""
    acc: Dict[tuple, Dict[str, List[float]]] = {}
    for r in runs:
        acc.setdefault((r.condition, r.model, r.level), {}).setdefault(r.trip, []).append(r.value)
    return {cell: {t: float(np.mean(v)) for t, v in trips.items()} for cell, trips in acc.items()}


def trip_bootstrap(columns: Mapping[str, Sequence[float]], *, seed: int = BOOTSTRAP_SEED,
                   resamples: int = BOOTSTRAP_RESAMPLES, min_trips: int = MIN_BOOTSTRAP_EPISODES) -> Dict[str, dict]:
    """{name: {estimate, lo, hi, interval}} of per-trip ``columns`` (each one value per trip, the trips in one order):
    each column's mean and its percentile 95 % interval, the trips resampled together (one draw of trip indices
    serves every column). Below ``min_trips`` trips: no interval, ``interval`` says why; no trip: no estimate."""
    arrays = {name: np.asarray(col, float) for name, col in columns.items()}
    sizes = {len(a) for a in arrays.values()}
    if len(sizes) > 1:
        raise ValueError(f"trip_bootstrap: columns of different lengths {sorted(sizes)}")
    n = sizes.pop() if sizes else 0
    out = {name: {"estimate": None if n == 0 else round(float(a.mean()), 6), "lo": None, "hi": None,
                  "interval": INTERVAL} for name, a in arrays.items()}
    if n < min_trips:
        for block in out.values():
            block["interval"] = f"none: {n} trip(s); an interval needs at least {min_trips}"
        return out
    draws = np.random.default_rng(seed).integers(0, n, size=(resamples, n))
    for name, a in arrays.items():
        lo, hi = np.percentile(a[draws].mean(axis=1), [2.5, 97.5])
        out[name].update(lo=round(float(lo), 6), hi=round(float(hi), 6))
    return out


def decompose(runs: Iterable[Run], *, levels: Sequence[str] = LEVELS, seed: int = BOOTSTRAP_SEED,
              resamples: int = BOOTSTRAP_RESAMPLES, min_trips: int = MIN_BOOTSTRAP_EPISODES) -> dict:
    """The decomposition (module docstring): {"ideal": {level: per-trip means' summary}, "models": {model: {level:
    {n_trips, trips, trips_left_out, means, content_loss, grounding_loss, reading_planning_residual, total}}}}. A
    (model, level) with no value in any of its four rows is left out."""
    levels = [level_name(k) for k in levels]
    cells = _per_trip(runs)
    ideal = {k: cells.get(("ideal", None, k), {}) for k in sorted(set(levels) | {BASE_LEVEL})}
    out_ideal = {k: {"n_trips": len(v), "mean": None if not v else round(float(np.mean(list(v.values()))), 6)}
                 for k, v in ideal.items() if v}
    models = sorted({model for (cond, model, _) in cells if cond != "ideal"})
    out_models: Dict[str, dict] = {}
    for m in models:
        per: Dict[str, dict] = {}
        for k in levels:
            base, ik = ideal[BASE_LEVEL], ideal[k]
            tp, pl = cells.get(("true_pose", m, k), {}), cells.get(("plain", m, k), {})
            if not tp and not pl:
                continue
            seen = set(base) | set(ik) | set(tp) | set(pl)
            trips = sorted(set(base) & set(ik) & set(tp) & set(pl))
            columns = {"content_loss": [base[t] - ik[t] for t in trips],
                       "grounding_loss": [tp[t] - pl[t] for t in trips],
                       "reading_planning_residual": [ik[t] - tp[t] for t in trips],
                       "total": [base[t] - pl[t] for t in trips]}
            means = {name: None if not trips else round(float(np.mean([cell[t] for t in trips])), 6)
                     for name, cell in (("ideal_m0", base), ("ideal", ik), ("true_pose", tp), ("plain", pl))}
            per[k] = {"n_trips": len(trips), "trips": trips, "trips_left_out": sorted(seen - set(trips)),
                      "means": means, **trip_bootstrap(columns, seed=seed, resamples=resamples, min_trips=min_trips)}
        out_models[m] = per
    return {"ideal": out_ideal, "models": out_models}


# ------------------------------------------------------------------------------------------------- partial Spearman
def ranks(values: Sequence[float]) -> np.ndarray:
    """The ranks of ``values`` from 1, ties given their mean rank."""
    a = np.asarray(values, float)
    order = np.argsort(a, kind="mergesort")
    out = np.empty(len(a), float)
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and a[order[j + 1]] == a[order[i]]:
            j += 1
        out[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return out


def _pearson(a: np.ndarray, b: np.ndarray) -> Optional[float]:
    da, db = a - a.mean(), b - b.mean()
    denom = math.sqrt(float(da @ da) * float(db @ db))
    return None if denom == 0 else float(da @ db) / denom


def partial_spearman(x: Sequence[float], y: Sequence[float], z: Sequence[float]) -> Optional[float]:
    """Spearman's partial correlation of ``x`` and ``y`` controlling for ``z``: the Pearson partial correlation of
    their ranks, (r_xy - r_xz r_yz) / sqrt((1 - r_xz^2)(1 - r_yz^2)). None where it is undefined (fewer than three
    values, a constant rank, or ``z`` explaining ``x`` or ``y`` whole)."""
    if len(x) < 3 or not len(x) == len(y) == len(z):
        return None
    rx, ry, rz = ranks(x), ranks(y), ranks(z)
    r_xy, r_xz, r_yz = _pearson(rx, ry), _pearson(rx, rz), _pearson(ry, rz)
    if r_xy is None or r_xz is None or r_yz is None:
        return None
    denom = math.sqrt(max(0.0, (1.0 - r_xz ** 2) * (1.0 - r_yz ** 2)))
    if denom < 1e-12:
        return None
    return max(-1.0, min(1.0, (r_xy - r_xz * r_yz) / denom))


def _trip_value(runs: Sequence[Run], key: str, trip: str) -> Optional[float]:
    """The trip's one value of ``key`` (``ref_length_m``, ``i_world``) over its runs; ValueError if two disagree."""
    found = {getattr(r, key) for r in runs if getattr(r, key) is not None}
    if len(found) > 1:
        raise ValueError(f"trip {trip!r}: its runs give {key} {sorted(found)}")
    return found.pop() if found else None


def within_model_partial_spearman(runs: Iterable[Run], *, conditions: Sequence[str] = ("plain",),
                                  levels: Sequence[str] = LEVELS, seed: int = BOOTSTRAP_SEED,
                                  resamples: int = BOOTSTRAP_RESAMPLES,
                                  min_trips: int = MIN_BOOTSTRAP_EPISODES) -> Dict[str, dict]:
    """{model: {r_s, lo, hi, interval, n_trips, trips_left_out, undefined_resamples, conditions, levels}}: r_s(I_world,
    SR | L*) over each model's trips (module docstring). A trip whose I_world or L* is unknown is left out, named."""
    levels = {level_name(k) for k in levels}
    bad = [c for c in conditions if c not in CONDITIONS or c == "ideal"]
    if bad:
        raise ValueError(f"conditions {bad}: a model's rows are {[c for c in CONDITIONS if c != 'ideal']}")
    by_model: Dict[str, Dict[str, List[Run]]] = {}
    for r in runs:
        if r.condition in conditions and r.level in levels:
            by_model.setdefault(r.model, {}).setdefault(r.trip, []).append(r)
    out = {}
    for m in sorted(by_model):
        trips, left, rows = [], [], []
        for t in sorted(by_model[m]):
            rs = by_model[m][t]
            i_world, length = _trip_value(rs, "i_world", t), _trip_value(rs, "ref_length_m", t)
            if i_world is None or length is None:
                left.append(t)
                continue
            trips.append(t)
            rows.append((i_world, float(np.mean([r.value for r in rs])), length))
        a = np.asarray(rows, float).reshape(-1, 3)
        block = {"r_s": None if len(trips) < 3 else partial_spearman(a[:, 0], a[:, 1], a[:, 2]), "lo": None,
                 "hi": None, "interval": INTERVAL, "n_trips": len(trips), "trips_left_out": left,
                 "undefined_resamples": 0, "conditions": list(conditions), "levels": sorted(levels)}
        if block["r_s"] is not None:
            block["r_s"] = round(block["r_s"], 6)
        if len(trips) < min_trips:
            block["interval"] = f"none: {len(trips)} trip(s); an interval needs at least {min_trips}"
        else:
            draws = np.random.default_rng(seed).integers(0, len(trips), size=(resamples, len(trips)))
            got = [partial_spearman(a[d, 0], a[d, 1], a[d, 2]) for d in draws]
            ok = [g for g in got if g is not None]
            block["undefined_resamples"] = len(got) - len(ok)
            if ok:
                lo, hi = np.percentile(ok, [2.5, 97.5])
                block.update(lo=round(float(lo), 6), hi=round(float(hi), 6))
            else:
                block["interval"] = "none: the correlation is undefined in every resample"
        out[m] = block
    return out


def attribution(runs: Sequence[Run], *, metric: str = "success", levels: Sequence[str] = LEVELS,
                sr_conditions: Sequence[str] = ("plain",), seed: int = BOOTSTRAP_SEED,
                resamples: int = BOOTSTRAP_RESAMPLES, min_trips: int = MIN_BOOTSTRAP_EPISODES,
                not_recorded: int = 0) -> dict:
    """The whole document (``SCHEMA``): the bootstrap's settings, the decomposition (``decompose``) and the partial
    Spearman correlations (``within_model_partial_spearman``) of ``runs``."""
    runs = list(runs)
    return {"schema": SCHEMA, "metric": metric, "n_runs": len(runs), "not_recorded_runs": not_recorded,
            "bootstrap": {"seed": seed, "resamples": resamples, "min_trips": min_trips, "unit": "trip",
                          "interval": INTERVAL},
            "terms": {"content_loss": "Ideal(M0) - Ideal(Mk)", "grounding_loss": "TruePose(Mk) - Plain(Mk)",
                      "reading_planning_residual": "Ideal(Mk) - TruePose(Mk)", "total": "Ideal(M0) - Plain(Mk)"},
            **decompose(runs, levels=levels, seed=seed, resamples=resamples, min_trips=min_trips),
            "partial_spearman": within_model_partial_spearman(runs, conditions=sr_conditions, levels=levels,
                                                              seed=seed, resamples=resamples, min_trips=min_trips)}
