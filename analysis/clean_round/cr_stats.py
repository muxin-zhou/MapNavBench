"""The clean round's statistics (the plan: README.md in this folder). numpy and scipy only; no model, no network.

The unit of every test is the GOAL: trips that share a goal are not independent, so a run's repeats are averaged
first, a contrast is taken inside each trip (``trip_contrasts``), the trips of a goal are averaged (``goal_values``),
and the test runs over goals:

- ``paired_t``: the mean of the goal values, its 95 % t interval and two-sided p (df = goals - 1);
- ``sign_flip``: the two-sided sign-flip (randomisation) p of the same mean, exact up to ``EXACT_MAX`` units
  (2**units sign vectors), else ``DRAWS`` random ones under ``SEED`` (p = (hits + 1) / (draws + 1));
- ``bootstrap_ci``: a percentile interval over goals (``BOOT`` resamples, ``SEED``), a check on the t interval;
- the same over the six areas (``area_values``: the mean of an area's goal values; t with 5 df and the exact sign flip,
  whose smallest two-sided p is 2/64);
- ``holm``: Holm's step-down adjusted p over a family;
- ``equivalent``: "no difference" only when the 90 % t interval lies inside +-margin (two one-sided tests at 5 %).

Nothing here reads a run; ``cr_tables.py`` does, and gives these functions plain numbers."""
from __future__ import annotations

import math
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import stats as _st

SEED = 20261218            # every random draw of the analysis (sign flips beyond EXACT_MAX units, bootstrap)
EXACT_MAX = 22             # up to 2**22 sign vectors are enumerated
DRAWS = 200_000            # random sign vectors beyond it
BOOT = 10_000              # bootstrap resamples over units
ALPHA = 0.05


def t_quantile(q: float, df: int) -> float:
    return float(_st.t.ppf(q, df))


def paired_t(values: Sequence[float], alpha: float = ALPHA) -> dict:
    """The one-sample t test of ``values`` (one per unit: goal or area) against 0: n, mean, sd, se, the (1 - alpha)
    interval, t, df and the two-sided p. Fewer than 2 units: no test (None fields); sd 0: p 1 when the mean is 0,
    else 0, and the interval is the point."""
    d = np.asarray([v for v in values if v is not None and np.isfinite(v)], float)
    n = len(d)
    out = {"n": n, "mean": float(d.mean()) if n else None, "sd": None, "se": None, "lo": None, "hi": None,
           "t": None, "df": n - 1 if n else None, "p": None}
    if n < 2:
        return out
    sd = float(d.std(ddof=1))
    se = sd / math.sqrt(n)
    out.update(sd=sd, se=se)
    if se == 0.0:
        out.update(lo=out["mean"], hi=out["mean"], t=None, p=1.0 if out["mean"] == 0 else 0.0)
        return out
    tq = t_quantile(1 - alpha / 2, n - 1)
    t = out["mean"] / se
    out.update(lo=out["mean"] - tq * se, hi=out["mean"] + tq * se, t=t, p=float(2 * _st.t.sf(abs(t), n - 1)))
    return out


def sign_flip(values: Sequence[float], *, seed: int = SEED, exact_max: int = EXACT_MAX, draws: int = DRAWS) -> dict:
    """The two-sided sign-flip p of the mean of ``values``: the share of sign vectors whose |mean| is at least the
    observed one (the observed one among them). Exact enumeration up to ``exact_max`` units, chunked; beyond it
    ``draws`` random vectors under ``seed`` with p = (hits + 1) / (draws + 1)."""
    d = np.asarray([v for v in values if v is not None and np.isfinite(v)], float)
    n = len(d)
    if n == 0:
        return {"n": 0, "p": None, "method": "none"}
    observed = abs(d.sum()) - 1e-12 * max(1.0, abs(d).sum())     # ties count as at least as extreme
    if n <= exact_max:
        total, hits, chunk = 1 << n, 0, 1 << 16
        bits = np.arange(n, dtype=np.int64)
        for start in range(0, total, chunk):
            idx = np.arange(start, min(total, start + chunk), dtype=np.int64)
            signs = 1.0 - 2.0 * ((idx[:, None] >> bits) & 1)
            hits += int(np.count_nonzero(np.abs(signs @ d) >= observed))
        return {"n": n, "p": hits / total, "method": f"exact, {total} sign vectors"}
    rng = np.random.default_rng(seed)
    hits, left = 0, draws
    while left:
        k = min(left, 50_000)
        signs = rng.choice((-1.0, 1.0), size=(k, n))
        hits += int(np.count_nonzero(np.abs(signs @ d) >= observed))
        left -= k
    return {"n": n, "p": (hits + 1) / (draws + 1), "method": f"{draws} random sign vectors, seed {seed}"}


def stratified_permutation(options: Sequence[Sequence[float]], *, seed: int = SEED, exact_max: int = EXACT_MAX,
                           draws: int = DRAWS) -> dict:
    """The two-sided p of a sum over independent strata, each stratum's labels permuted inside it alone: ``options``,
    per stratum, the equally likely values of its term (the observed one first; for a pair of runs whose labels are
    swapped, +x and -x, a sign flip; for a block of four, the value under each of the 24 orders). The share of the
    stratum draws whose |sum| is at least the observed one (ties count). Exact when the strata that can change
    (more than one distinct value) allow at most 2**``exact_max`` draws, enumerated with their multiplicities;
    beyond it ``draws`` random draws under ``seed`` with p = (hits + 1) / (draws + 1)."""
    terms = [np.asarray(o, float) for o in options]
    fixed = float(sum(t[0] for t in terms if np.all(t == t[0])))
    moving = [t for t in terms if not np.all(t == t[0])]
    observed = fixed + float(sum(t[0] for t in moving))
    bar = abs(observed) - 1e-12 * max(1.0, abs(observed), sum(float(np.abs(t).max()) for t in terms))
    if not moving:
        return {"strata": len(terms), "moving": 0, "p": 1.0, "method": "no stratum can change"}
    sizes = [len(t) for t in moving]
    total = math.prod(sizes)            # an exact int: a float product is infinite from 224 strata of 24 on (Gemini)
    if total <= (1 << exact_max):
        hits, chunk = 0, 1 << 16
        for start in range(0, total, chunk):
            idx = np.arange(start, min(total, start + chunk), dtype=np.int64)
            acc = np.full(len(idx), fixed)
            for t, k in zip(moving, sizes):
                idx, digit = np.divmod(idx, k)
                acc += t[digit]
            hits += int(np.count_nonzero(np.abs(acc) >= bar))
        return {"strata": len(terms), "moving": len(moving), "p": hits / total,
                "method": f"exact, {total} draws of the strata"}
    rng = np.random.default_rng(seed)
    hits, left = 0, draws
    while left:
        k = min(left, 50_000)
        acc = np.full(k, fixed)
        for t, size in zip(moving, sizes):
            acc += t[rng.integers(0, size, size=k)]
        hits += int(np.count_nonzero(np.abs(acc) >= bar))
        left -= k
    return {"strata": len(terms), "moving": len(moving), "p": (hits + 1) / (draws + 1),
            "method": f"{draws} random draws of the strata, seed {seed}"}


def bootstrap_ci(values: Sequence[float], *, seed: int = SEED, resamples: int = BOOT,
                 alpha: float = ALPHA) -> Tuple[Optional[float], Optional[float]]:
    d = np.asarray([v for v in values if v is not None and np.isfinite(v)], float)
    if len(d) < 2:
        return None, None
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(resamples, len(d)))].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def holm(pvalues: Mapping[str, Optional[float]]) -> Dict[str, Optional[float]]:
    """Holm's step-down adjusted p of a family {name: p}; a None p stays None and takes no part."""
    known = sorted(((p, k) for k, p in pvalues.items() if p is not None), key=lambda x: (x[0], x[1]))
    m, out, running = len(known), {k: None for k in pvalues}, 0.0
    for i, (p, k) in enumerate(known):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def equivalent(values: Sequence[float], margin: float) -> dict:
    """Two one-sided tests at 5 %: the 90 % t interval of the mean of ``values`` inside (-margin, margin)."""
    t90 = paired_t(values, alpha=0.10)
    inside = t90["lo"] is not None and -margin < t90["lo"] and t90["hi"] < margin
    return {"margin": margin, "lo90": t90["lo"], "hi90": t90["hi"], "equivalent": bool(inside)}


# --------------------------------------------------------------------------------------------- from runs to units
def cell_means(rows: Iterable[Mapping], value: str) -> Dict[Tuple[str, str, str], Tuple[float, int]]:
    """{(model, trip, arm): (mean of ``value`` over the cell's runs, runs)}: the repeats averaged. A row is a run (its
    keys ``model``, ``trip``, ``arm`` and ``value``); a run whose value is None is left out."""
    sums: Dict[tuple, list] = {}
    for r in rows:
        v = r.get(value)
        if v is None:
            continue
        s = sums.setdefault((r["model"], r["trip"], r["arm"]), [0.0, 0])
        s[0] += float(v)
        s[1] += 1
    return {k: (s / n, n) for k, (s, n) in sums.items()}


def trip_contrasts(cells: Mapping[tuple, Tuple[float, int]], weights: Mapping[str, float]) -> Dict[tuple, float]:
    """{(model, trip): sum over arms of weight x the cell mean} for every model and trip that has every arm of
    ``weights``; a trip missing an arm gives no contrast (``cr_tables.py`` lists it)."""
    out: Dict[tuple, float] = {}
    for model, trip in sorted({(m, t) for m, t, _ in cells}):
        got = [cells.get((model, trip, arm)) for arm in weights]
        if all(g is not None for g in got):
            out[(model, trip)] = float(sum(w * g[0] for w, g in zip(weights.values(), got)))
    return out


def goal_values(per_trip: Mapping[tuple, float], goal_of: Mapping[str, str], models: Sequence[str]) -> Dict[str, float]:
    """{goal: value}: per model the mean of its trips' values in the goal, then the mean over ``models``; a goal is
    kept only when every model of ``models`` has a value there (a pooled value of one model alone would weigh the
    goal differently)."""
    by: Dict[tuple, List[float]] = {}
    for (model, trip), v in per_trip.items():
        if model in models:
            by.setdefault((model, goal_of[trip]), []).append(v)
    goals = sorted({g for _, g in by})
    out = {}
    for g in goals:
        if all((m, g) in by for m in models):
            out[g] = float(np.mean([np.mean(by[(m, g)]) for m in models]))
    return out


def area_values(per_goal: Mapping[str, float], area_of_goal: Mapping[str, str]) -> Dict[str, float]:
    by: Dict[str, List[float]] = {}
    for g, v in per_goal.items():
        by.setdefault(area_of_goal[g], []).append(v)
    return {a: float(np.mean(v)) for a, v in sorted(by.items())}


def test_units(values: Mapping[str, float], *, margin: Optional[float] = None) -> dict:
    """Everything the tables give for one contrast over its units: the t test, the sign flip, the bootstrap check
    and, with ``margin``, the equivalence verdict."""
    v = list(values.values())
    out = {"t": paired_t(v), "sign_flip": sign_flip(v), "bootstrap_95": bootstrap_ci(v)}
    if margin is not None:
        out["equivalence"] = equivalent(v, margin)
    return out


# --------------------------------------------------------------------------------------------- power
def mde(sd: float, units: int, *, alpha: float = ALPHA, power: float = 0.80) -> float:
    """The smallest true mean difference a two-sided paired t test over ``units`` finds with ``power``, for a unit
    value of standard deviation ``sd`` (the usual approximation (t_{1-a/2} + t_{power}) sd / sqrt(n), df = n - 1)."""
    df = units - 1
    return (t_quantile(1 - alpha / 2, df) + t_quantile(power, df)) * sd / math.sqrt(units)


def power_at(delta: float, sd: float, units: int, *, alpha: float = ALPHA) -> float:
    """The power of the two-sided paired t test over ``units`` for a true mean ``delta`` (noncentral t)."""
    df = units - 1
    nc = delta / (sd / math.sqrt(units))
    tq = t_quantile(1 - alpha / 2, df)
    p = float(_st.nct.sf(tq, df, nc) + _st.nct.cdf(-tq, df, nc))
    return p if math.isfinite(p) else 1.0          # scipy's nct gives nan far out in the tail, where power is 1
