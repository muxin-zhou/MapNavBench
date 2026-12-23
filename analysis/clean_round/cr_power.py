"""``python analysis/clean_round/cr_power.py --runs-csv RUNS.csv [--closure-pairs W9_TABLE] [--out FILE]``: the smallest differences the clean round
can find (80 % power, two-sided 5 %), at one and at two runs per cell, from the old runs' table that ``cr_tables.py``
writes (``runs.csv``, success under the repaired goals: ``cr_tables.py --verdicts``). README.md says how to read it.

For a contrast (weights over arms, ``cr_plan``) and the models it pools, the goal value is the mean over the models of
the mean over the goal's trips of the contrast of the cell means (repeats averaged). Its variance has two parts:
the true differences between goals, and the runs' own noise, which shrinks with more runs per cell:

    var(goal value | r runs per cell) = tau2 + mean over goals of sum over models, trips, cells of
                                        (w / (M m_g))**2 * v_cell / r

where v_cell is the cell's within-trip Bernoulli variance p(1 - p), estimated without bias from its repeats
(k (n - k) / (n (n - 1))), a cell of one run taking its arm's mean of those (an arm never repeated: ``rho`` times
p(1 - p) at the arm's rate, rho the U arms' ratio of the two). tau2 is the observed variance of the goal values less
their mean noise at the repeats they had (never below 0). Then MDE = (t_.975 + t_.80) sd / sqrt(G), df = G - 1, for
the clean round's G goals (21) and for its 6 areas.

The skill arms (may ask once where it is, ask_where; told once at the start, K) were never run: their contrasts take
the told-always arm (oracle-pose) in their place, a proxy of the same form (two settings, the same trips). The old
rounds never withheld the map: the no-map arm reads the old blank map in its place (``cr_tables.py
--old-blank-as-none`` names it ``none`` already; else ``U/blank`` is read for ``U/none``). The blocked-way arm's old
pilot ran another design (position not told, M0- in the open world never): its MDE is given over the closures for a
range of standard deviations (``closure_mde``).

The main family (``main_sequence``, the report's ``main_sequence``): a fixed order, M1 > F > C > I, each step at 5 %
with both tests, stopping at the first that does not read "difference" (``cr_plan.MAIN_CHANGE``). At 20 to 22 goals
(``--goal-counts``; 21 the headline) and one run per cell: each step's smallest findable difference, and the chance that each step
reads "difference" (the t p and the sign-flip p both under 5 %, two-sided, with the expected sign, and every step
before it too) at the expected effects (``EXPECTED``, decided by the lead of the repair;
C at ``C_SHARES`` of the told gain), from ``--draws``
made-up studies of normal goal values with the old spread and correlation (``sequence_chance``). C was never run: its
goal values are F's with the told runs' own noise replaced by independent noise of the same size (``c_model``); the
share 0.7 is a weaker skill arm, one that asks in 70 % of the sketch runs while the others behave as not told.
The design before 18 Dec (Holm over M1, M2, M3 at 22 and 27 goals) is ``cr_power.py`` at 73c96aa7, on
reports/W8/old_all/runs.csv."""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cr_plan as P  # noqa: E402
import cr_stats as S  # noqa: E402

GOALS, AREAS, CLOSURES = 21, 6, 6        # W2's final rows: 33 trips, 21 goals (goals.csv)
PROXY = {P.K: P.TOLD, P.ASK: P.TOLD}    # the skill arms' contrasts read the told-always arm in their place
# The expected effects for the main family (decided by the lead of the repair, 18 Dec,
# from the old runs counted again): told minus
# not told, +0.24 in success on sketches (F) and +0.13 on detailed maps, so I (the difference of differences) +0.11;
# C (a skill arm against U on sketches) at most the whole told gain, 0.8 of it as in the paper (one told start gave
# back +24.0 of told always' +30.2), and 0.7 for a skill arm that asks in only 70 % of the sketch runs; M1 the old
# rounds' own estimate (+0.239, reports/W8/power_plan_all.json).
TOLD_GAIN = {"sketch": 0.24, "detailed": 0.13}
EXPECTED = {"M1": 0.24, "F": TOLD_GAIN["sketch"], "I": TOLD_GAIN["sketch"] - TOLD_GAIN["detailed"]}
SEQUENCE = ("M1", "F", "C", "I")
C_SHARES = (1.0, 0.8, 0.7)
GOAL_COUNTS = (20, 21, 22)   # the coordinator (18 Dec): plan for 20 to 22 goals, 21 the headline
CHANCE_DRAWS, CHANCE_FLIPS = 4000, 4000
SKETCH_HALVES = {"T": {f"{P.TOLD}/L3": 0.5, f"{P.TOLD}/L4": 0.5}, "U": {f"{P.U}/L3": -0.5, f"{P.U}/L4": -0.5}}


def read_runs_csv(path: Path, *, drop: Sequence[str] = ()) -> List[dict]:
    with Path(path).open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    out = []
    for r in rows:
        if r["class_d"] == "True" or r["excluded"] or r["success"] == "" or r["arm"] in drop:
            continue
        out.append({**r, "success": 1.0 if r["success"] == "True" else 0.0})
    return out


def proxied(weights: Mapping[str, float], arms: Optional[set] = None) -> Dict[str, float]:
    """The contrast's weights on the arms the old runs have: a skill arm read as the told-always arm (its label
    dropped), and the no-map arm as the old blank map when ``arms`` has no ``none``."""
    out: Dict[str, float] = {}
    for a, w in weights.items():
        setting, rest = a.split("/", 1)
        level = rest.split("[", 1)[0]
        if level == "none" and arms is not None and f"{setting}/none" not in arms:
            level = "blank"
        key = f"{PROXY.get(setting, setting)}/{level}"
        out[key] = out.get(key, 0.0) + w
    return {k: v for k, v in out.items() if v != 0.0}


def cell_stats(rows: List[dict]):
    """{(model, trip, arm): (mean, n, v or None)} and the fallback {(model, arm): v}."""
    by: Dict[tuple, list] = {}
    for r in rows:
        by.setdefault((r["model"], r["trip"], r["arm"]), []).append(r["success"])
    cells = {}
    for k, ys in by.items():
        n, s = len(ys), sum(ys)
        cells[k] = (s / n, n, (s * (n - s)) / (n * (n - 1)) if n >= 2 else None)
    arm_v: Dict[tuple, list] = {}
    arm_p: Dict[tuple, list] = {}
    for (m, t, a), (p, n, v) in cells.items():
        arm_p.setdefault((m, a), []).append(p)
        if v is not None:
            arm_v.setdefault((m, a), []).append(v)
    ratios: Dict[str, list] = {}
    for (m, a), vs in arm_v.items():
        pbar = float(np.mean(arm_p[(m, a)]))
        if 0 < pbar < 1:
            ratios.setdefault(m, []).append(float(np.mean(vs)) / (pbar * (1 - pbar)))
    rho = {m: float(np.mean(v)) for m, v in ratios.items()}
    fallback = {}
    for (m, a), ps in arm_p.items():
        if (m, a) in arm_v:
            fallback[(m, a)] = float(np.mean(arm_v[(m, a)]))
        else:
            pbar = float(np.mean(ps))
            fallback[(m, a)] = rho.get(m, 1.0) * pbar * (1 - pbar)
    return cells, fallback, rho


def contrast_variance(rows: List[dict], weights: Mapping[str, float], goal_of: Mapping[str, str],
                      models: Sequence[str]) -> Optional[dict]:
    by_goal, rho = goal_table(rows, weights, goal_of, models)
    values = [v[0] for v in by_goal.values()]
    noise_obs = [v[1] for v in by_goal.values()]
    noise_1 = [v[2] for v in by_goal.values()]
    if len(values) < 3:
        return None
    observed = float(np.var(values, ddof=1))
    tau2 = max(0.0, observed - float(np.mean(noise_obs)))
    t = S.paired_t(values)
    out = {"goals_in_data": len(values), "estimate": t["mean"], "lo": t["lo"], "hi": t["hi"],
           "sd_observed": math.sqrt(observed), "tau": math.sqrt(tau2), "rho": rho,
           "noise_r1": float(np.mean(noise_1))}
    for r in (1, 2):
        sd = math.sqrt(tau2 + float(np.mean(noise_1)) / r)
        out[f"sd_r{r}"] = sd
        out[f"mde_goals_r{r}"] = S.mde(sd, GOALS)
        # an area's value averages its goals (21 / 6 of them): its sd shrinks with them, tau's area part unknown
        out[f"mde_areas_r{r}"] = S.mde(sd / math.sqrt(GOALS / AREAS), AREAS)
    return out


def goal_table(rows: List[dict], weights: Mapping[str, float], goal_of: Mapping[str, str],
               models: Sequence[str]):
    """({goal: (value, its noise at the repeats it had, its noise at one run per cell)}, rho): the goals every model
    has, as ``contrast_variance`` reads them."""
    cells, fallback, rho = cell_stats(rows)
    per = {}
    for model in models:
        for trip in sorted({t for m, t, _ in cells if m == model}):
            got = [cells.get((model, trip, a)) for a in weights]
            if any(g is None for g in got):
                continue
            c = sum(w * g[0] for w, g in zip(weights.values(), got))
            vs = [g[2] if g[2] is not None else fallback[(model, a)] for a, g in zip(weights, got)]
            noise_obs = sum(w * w * v / g[1] for w, v, g in zip(weights.values(), vs, got))
            noise_1 = sum(w * w * v for w, v in zip(weights.values(), vs))
            per[(model, trip)] = (c, noise_obs, noise_1)
    goals: Dict[str, dict] = {}
    for (model, trip), (c, n_obs, n_1) in per.items():
        g = goals.setdefault(goal_of[trip], {})
        g.setdefault(model, []).append((c, n_obs, n_1))
    out = {}
    for g, by_model in sorted(goals.items()):
        if not all(m in by_model for m in models):
            continue
        M = len(models)
        out[g] = (float(np.mean([np.mean([x[0] for x in by_model[m]]) for m in models])),
                  sum(sum(x[1] for x in by_model[m]) / len(by_model[m]) ** 2 for m in models) / M ** 2,
                  sum(sum(x[2] for x in by_model[m]) / len(by_model[m]) ** 2 for m in models) / M ** 2)
    return out, rho


def _holm_rows(p: np.ndarray) -> np.ndarray:
    """Holm's adjusted p of each row of ``p`` (one study a row, one family member a column): ``cr_stats.holm``."""
    k = p.shape[1]
    order = np.argsort(p, axis=1, kind="stable")
    adj = np.maximum.accumulate(np.minimum(1.0, np.take_along_axis(p, order, axis=1) * (k - np.arange(k))), axis=1)
    out = np.empty_like(adj)
    np.put_along_axis(out, order, adj, axis=1)
    return out


def verdict_chance(means: Sequence[float], sds: Sequence[float], corr, goals: int, *, draws: int = CHANCE_DRAWS,
                   flips: int = CHANCE_FLIPS, seed: int = S.SEED, alpha: float = S.ALPHA,
                   margin: float = P.MARGIN["success"]) -> List[dict]:
    """How often each member of a family would read each of ``cr_tables.verdict``'s words: "difference" (the t p
    and the sign-flip p each under ``alpha`` after Holm over the family), "no difference" (else, the 90 % interval
    inside +-``margin``), "inconclusive" (the rest). ``draws`` made-up studies, each of ``goals`` goal values drawn
    normal with these means, standard deviations and correlation. The sign flip uses ``flips`` random sign vectors,
    shared by the studies, where the analysis enumerates them up to 22 goals: the same p within about 0.004 at 5 %.
    ``t_alone``: the share whose t test alone, before Holm, is under ``alpha`` (the power the smallest differences
    are given at)."""
    from scipy import stats as st
    rng = np.random.default_rng(seed)
    means, sds = np.asarray(means, float), np.asarray(sds, float)
    k, df = len(means), goals - 1
    x = rng.multivariate_normal(means, np.asarray(corr, float) * np.outer(sds, sds), size=(draws, goals))
    mean, se = x.mean(axis=1), x.std(axis=1, ddof=1) / math.sqrt(goals)
    p_t = 2.0 * st.t.sf(np.abs(mean / se), df)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(goals, flips))
    p_sf = np.empty_like(p_t)
    for j in range(k):
        for lo in range(0, draws, 500):
            block = x[lo:lo + 500, :, j]
            observed = np.abs(block.sum(axis=1)) - 1e-12 * np.maximum(1.0, np.abs(block).sum(axis=1))
            hits = (np.abs(block @ signs) >= observed[:, None]).sum(axis=1)
            p_sf[lo:lo + 500, j] = (hits + 1) / (flips + 1)
    found = (_holm_rows(p_t) < alpha) & (_holm_rows(p_sf) < alpha)
    half = st.t.ppf(0.95, df) * se
    within = ~(_holm_rows(p_t) < alpha) & (mean - half > -margin) & (mean + half < margin)
    return [{"mean": float(means[j]), "sd": float(sds[j]), "goals": goals,
             "difference": float(found[:, j].mean()), "no_difference": float(within[:, j].mean()),
             "inconclusive": float(1.0 - found[:, j].mean() - within[:, j].mean()),
             "t_alone": float((p_t[:, j] < alpha).mean())} for j in range(k)]


def sequence_chance(means: Sequence[float], cov, goals: int, *, draws: int = CHANCE_DRAWS,
                    flips: int = CHANCE_FLIPS, seed: int = S.SEED, alpha: float = S.ALPHA) -> List[dict]:
    """How often each step of a fixed order reads "difference": its t p and its sign-flip p both under ``alpha``
    (two-sided), its estimate of the expected sign, and the same for every step before it (``cr_tables``:
    ``sequence_family``, ``gate_sequence``). ``alone``: the step's own chance, were it tested first. ``draws``
    made-up studies of ``goals`` goal values, normal with these means and covariance; the sign flip as in
    ``verdict_chance``."""
    from scipy import stats as st
    rng = np.random.default_rng(seed)
    means = np.asarray(means, float)
    k, df = len(means), goals - 1
    x = rng.multivariate_normal(means, np.asarray(cov, float), size=(draws, goals))
    mean, se = x.mean(axis=1), x.std(axis=1, ddof=1) / math.sqrt(goals)
    p_t = 2.0 * st.t.sf(np.abs(mean / se), df)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(goals, flips))
    p_sf = np.empty_like(p_t)
    for j in range(k):
        for lo in range(0, draws, 500):
            block = x[lo:lo + 500, :, j]
            observed = np.abs(block.sum(axis=1)) - 1e-12 * np.maximum(1.0, np.abs(block).sum(axis=1))
            hits = (np.abs(block @ signs) >= observed[:, None]).sum(axis=1)
            p_sf[lo:lo + 500, j] = (hits + 1) / (flips + 1)
    alone = (p_t < alpha) & (p_sf < alpha) & (np.sign(mean) == np.sign(means))
    reached = np.cumprod(alone, axis=1).astype(bool)
    wrong = (p_t < alpha) & (p_sf < alpha) & (np.sign(mean) != np.sign(means))
    return [{"mean": float(means[j]), "sd": float(math.sqrt(cov[j][j])), "goals": goals,
             "difference": float(reached[:, j].mean()), "alone": float(alone[:, j].mean()),
             "wrong_sign": float(wrong[:, j].mean())} for j in range(k)]


def c_model(cov3, n_t: float, n_u: float, share: float) -> np.ndarray:
    """The covariance of (M1, F, C, I) from that of (M1, F, I) (``cov3``) when C is F with the told runs' own noise
    (``n_t``, at one run per cell) replaced by independent noise of the same size, its true part ``share`` of F's:
    var C = share^2 tauF^2 + n_t + n_u, cov(F, C) = share tauF^2 + n_u, cov(M1, C) = share (cov(M1, F) - n_u) + n_u,
    cov(I, C) = share (cov(I, F) - n_t - n_u) + n_u, with tauF^2 = var F - n_t - n_u (the U sketch runs' noise
    ``n_u`` is shared by M1, F, C and I; the told sketch runs' by F and I alone)."""
    c3 = np.asarray(cov3, float)
    tau_f2 = max(0.0, c3[1, 1] - n_t - n_u)
    var_c = share ** 2 * tau_f2 + n_t + n_u
    c_m1 = share * (c3[0, 1] - n_u) + n_u
    c_f = share * tau_f2 + n_u
    c_i = share * (c3[2, 1] - n_t - n_u) + n_u
    out = np.zeros((4, 4))
    idx = [0, 1, 3]
    for a in range(3):
        for b in range(3):
            out[idx[a], idx[b]] = c3[a, b]
    out[2, :] = out[:, 2] = [c_m1, c_f, var_c, c_i]
    w, v = np.linalg.eigh(out)               # the correlations are estimates: keep the matrix a covariance
    return (v * np.clip(w, 1e-12, None)) @ v.T


def noise_scale(trips_per_goal: Sequence[int], old_trips_per_goal: Sequence[int]) -> float:
    """How a goal value's run-to-run noise changes from the old runs' goals to a design's: a goal's noise at one run
    per cell is its trips' noise over its trip count, so the mean over goals scales with the mean of 1 / trips."""
    new = float(np.mean([1.0 / n for n in trips_per_goal]))
    old = float(np.mean([1.0 / n for n in old_trips_per_goal]))
    return new / old


def main_sequence(rows: List[dict], goal_of: Mapping[str, str], models: Sequence[str], *,
                  goal_counts: Sequence[int] = GOAL_COUNTS, shares: Sequence[float] = C_SHARES,
                  draws: int = CHANCE_DRAWS, flips: int = CHANCE_FLIPS,
                  trip_counts: Optional[Mapping[int, Sequence[int]]] = None) -> Optional[dict]:
    """The main family as a fixed order (module docstring) at ``goal_counts`` goals, one run per cell: the spread of
    M1, F and I from the old runs (C read through ``c_model`` at each of ``shares``), each step's smallest findable
    difference (80 %, its own 5 %) and its chance of reading "difference" (``sequence_chance``). ``trip_counts``:
    for a goal count, the trips of each of its goals (W2's table for that end): every noise part of the spread is
    scaled by ``noise_scale`` against the old runs' goals, the goals' true spread (tau) kept, the correlations kept;
    without it the old runs' trips per goal stand."""
    arms = {r["arm"] for r in rows}
    weights = {name.split(" ", 1)[0]: proxied(w, arms) for name, w in P.MAIN.items()}
    found, values = {}, {}
    for n in ("M1", "F", "I"):
        res = contrast_variance(rows, weights[n], goal_of, models)
        if res is None:
            return None
        found[n], values[n] = res, goal_table(rows, weights[n], goal_of, models)[0]
    common = sorted(set.intersection(*(set(values[n]) for n in found)))
    old_trips = [len({r["trip"] for r in rows if goal_of.get(r["trip"]) == g}) for g in common]
    noise = {}
    for half, w in SKETCH_HALVES.items():
        table = goal_table(rows, proxied(w, arms), goal_of, models)[0]
        noise[half] = float(np.mean([table[g][2] for g in common if g in table]))
    corr = np.corrcoef(np.array([[values[n][g][0] for g in common] for n in found]))
    sds = np.array([found[n]["sd_r1"] for n in found])
    taus = np.array([found[n]["tau"] for n in found])
    out = {"models": "+".join(models), "goals_in_data": len(common), "correlation_M1_F_I": corr.round(3).tolist(),
           "old_trips_per_goal": old_trips,
           "noise_r1": {"told_sketch": noise["T"], "not_told_sketch": noise["U"]},
           "spread": {n: {"sd_r1": found[n]["sd_r1"], "tau": found[n]["tau"],
                          "between_goals": found[n]["tau"] ** 2 / found[n]["sd_r1"] ** 2} for n in found},
           "c_model": {}, "designs": []}
    for share in shares:
        cov = c_model(corr * np.outer(sds, sds), noise["T"], noise["U"], share)
        sd = np.sqrt(np.diag(cov))
        out["c_model"][f"{share:g}"] = {"expected": share * EXPECTED["F"], "sd_r1": float(sd[2]),
                                       "corr_with_F": float(cov[1, 2] / (sd[1] * sd[2]))}
        means = [EXPECTED["M1"], EXPECTED["F"], share * EXPECTED["F"], EXPECTED["I"]]
        for g in goal_counts:
            design = (trip_counts or {}).get(g)
            k = noise_scale(design, old_trips) if design else 1.0
            sds_k = np.sqrt(taus ** 2 + (sds ** 2 - taus ** 2) * k)
            cov_g = c_model(corr * np.outer(sds_k, sds_k), noise["T"] * k, noise["U"] * k, share)
            sd_g = np.sqrt(np.diag(cov_g))
            got = sequence_chance(means, cov_g, g, draws=draws, flips=flips)
            out["designs"].append({"goals": g, "runs_per_cell": 1, "c_share": share,
                                   "trips": int(sum(design)) if design else None,
                                   "trips_per_goal": list(design) if design else None, "noise_scale": k,
                                   "mde": {n: S.mde(float(x), g) for n, x in zip(SEQUENCE, sd_g)},
                                   "chance": dict(zip(SEQUENCE, got))})
    return out


def closure_pairs(path: Optional[Path]) -> List[int]:
    """Pairs per closure of the blocked-way arm: from W9's pair table (a JSON with ``pairs``, each naming its
    ``closure``, or a CSV with a ``closure`` column), else the old design's 6 closures of 3 pairs."""
    if path is None:
        return [3] * CLOSURES
    if Path(path).suffix == ".json":
        pairs = json.loads(Path(path).read_text())["pairs"]
    else:
        with Path(path).open(newline="", encoding="utf-8") as fh:
            pairs = list(csv.DictReader(fh))
    counts: Dict[str, int] = {}
    for p in pairs:
        counts[str(p["closure"])] = counts.get(str(p["closure"]), 0) + 1
    return [counts[c] for c in sorted(counts)]


def closure_mde(pairs_per_closure: Sequence[int] = (3,) * CLOSURES, sds=(0.08, 0.12, 0.17), taus=(0.0, 0.05, 0.10),
                models: int = 2) -> List[dict]:
    """The blocked-way arm over its closures: a closure's value averages its m pairs x 2 models (each pair-model
    effect of sd s at one run per cell, s / sqrt(2) at two) plus a true between-closure sd tau, so its variance is
    tau^2 + s^2 / (r 2 m); the test's sd is the root of the mean of those over the closures, and the MDE is over the
    C closures (df C - 1). ``sign_flip_smallest_p``: 2 / 2^C, the sign flip's best p before Holm."""
    out = []
    n = len(pairs_per_closure)
    for s in sds:
        for tau in taus:
            row = {"closures": n, "pairs": int(sum(pairs_per_closure)), "pair_model_sd": s, "closure_tau": tau}
            for r in (1, 2):
                var = [tau ** 2 + s ** 2 / (r * models * m) for m in pairs_per_closure]
                row[f"mde_closures_r{r}"] = S.mde(math.sqrt(float(np.mean(var))), n)
            row["sign_flip_smallest_p"] = 2.0 / 2 ** n
            out.append(row)
    return out


def pair_mde(pairs=(10, 8), sds=(0.08, 0.12, 0.17), taus=(0.0, 0.05, 0.10), models: int = 2) -> List[dict]:
    """The blocked-way arm with its pairs as units (closures fixed, fewer than ``cr_plan.CLOSURE_TEST_MIN``): a
    pair's value averages its 2 models' effects (each of sd s at one run per cell, s / sqrt(2) at two) plus a true
    between-pair sd tau, so its sd is sqrt(tau^2 + s^2 / (r 2)); the MDE is over the pairs (df pairs - 1)."""
    out = []
    for n in pairs:
        for s in sds:
            for tau in taus:
                row = {"pairs": n, "pair_model_sd": s, "pair_tau": tau}
                for r in (1, 2):
                    row[f"mde_pairs_r{r}"] = S.mde(math.sqrt(tau ** 2 + s ** 2 / (r * models)), n)
                out.append(row)
    return out


# The blocked-way arm's designs, (pairs of each detour, runs per cell): the count of detours and pairs is W9's
# branch file's, never a fixed word. W10's final screen (the coordinator, 18 Dec): four detours of 3, 3, 2 and 2
# pairs, at most 10 (one detour has no sound pair; the two new ones two each), each cell run once or twice (the
# pair's value the mean of its runs); three detours of 3, 3, 2 if a new closure fails at the build; four of 3, 2, 2
# and 1 if a join gate takes two pairs of one detour (W7, 18 Dec: two of e24's three are not joined from start to
# goal on today's drawn text); three of 3, 2 and 2 since e24 left the set (the coordinator, 18 Dec: its silent map
# text cannot be made stable, and W7's writer refuses it by a rule fixed for all units; no result was seen). Below 6
# detours the pairs are the units. The old effects: the pilot's (the submitted paper's; W9's report F4) gain 14.3 and
# cost 7.0 points of SPL, and round 1's 2.2, the low end.
CLOSURE_DESIGNS = (((3, 3, 2, 2), 1), ((3, 3, 2, 2), 2), ((3, 3, 2), 1), ((3, 3, 2), 2), ((3, 2, 2, 1), 1),
                   ((3, 2, 2, 1), 2), ((3, 2, 2), 1), ((3, 2, 2), 2))
OLD_CLOSURE_EFFECTS = {"the pilot's gain": 0.143, "the pilot's cost": 0.070, "round 1": 0.022}
CLOSURE_SPREADS = {"s": (P.CLOSURE_ASSUMED_S_RANGE[0], P.CLOSURE_ASSUMED_S, P.CLOSURE_ASSUMED_S_RANGE[1]),
                   "tau": (0.0, 0.05, 0.10)}     # the middle: 0.12 and 0.05


def sign_flip_p(d) -> float:
    """``cr_stats.sign_flip``'s exact p (its tie rule too), counted by halves: the signed sums of each half, one half
    sorted, every sum of the other looked up in it (2 x 2^(n/2) sums for 2^n sign vectors), for the made-up rounds."""
    d = np.asarray(d, dtype=float)
    observed = abs(d.sum()) - 1e-12 * max(1.0, abs(d).sum())
    if observed <= 0:
        return 1.0
    def sums(part):
        out = np.zeros(1)
        for v in part:
            out = np.concatenate([out + v, out - v])
        return out
    h = len(d) // 2
    a, b = sums(d[:h]), np.sort(sums(d[h:]))
    hits = (len(b) - np.searchsorted(b, observed - a, side="left")) + np.searchsorted(b, -observed - a, side="right")
    return float(hits.sum()) / 2.0 ** len(d)


def closure_chances(design: Sequence[int], effect: float, *, s: float = 0.12, tau: float = 0.05, models: int = 2,
                    factors: Sequence[int] = (9, 1), draws: int = CHANCE_DRAWS, seed: int = S.SEED,
                    runs: int = 1) -> Dict[int, float]:
    """{factor: the chance that B1 or B2 reads "difference, the first side higher" (``cr_tables.verdict``) at a true
    mean ``effect``}, by made-up rounds: ``design`` gives the pairs of each detour; each detour's true effect is
    ``effect`` plus the detour's own N(0, tau^2), each pair's plus its own N(0, tau^2), and each pair and model's
    measured effect plus N(0, s^2 / runs) (``runs`` per cell, the pair's value the mean of its runs: s is the spread
    of one pair and model's difference between runs at one run per cell); the units are the pairs below ``cr_plan.CLOSURE_TEST_MIN``
    detours, else the detours (``cr_closures.unit_rule``), each the mean of its pairs' model means. "Difference":
    the mean above 0, the t p and the exact sign-flip p, each times the factor, under 5 % (Holm over nine: 9 at its
    strictest step, the member with the smallest p; 1 once every other member has read difference), or the t test
    alone where the sign flip cannot get under 5 % (``cr_tables.sign_flip_can_decide``). It decides nothing: it says
    what the arm can show."""
    rng = np.random.default_rng(seed)
    design = np.asarray(design, dtype=int)
    detours, n_pairs = len(design), int(design.sum())
    of = np.repeat(np.arange(detours), design)
    by_pairs = detours < P.CLOSURE_TEST_MIN
    n_units = n_pairs if by_pairs else detours
    can = {f: n_units > 60 or 2.0 / 2 ** n_units * max(1, f) < S.ALPHA for f in factors}
    hits = dict.fromkeys(factors, 0)
    for _ in range(draws):
        pair = (effect + rng.normal(0.0, tau, detours)[of] + rng.normal(0.0, tau, n_pairs)
                + rng.normal(0.0, s / math.sqrt(runs), (n_pairs, models)).mean(axis=1))
        units = pair if by_pairs else np.bincount(of, weights=pair) / design
        t = S.paired_t(units)
        if t["p"] is None or t["mean"] <= 0 or t["p"] * min(factors) >= S.ALPHA:
            continue
        p_sf = sign_flip_p(units) if n_units <= S.EXACT_MAX else S.sign_flip(units)["p"]
        for f in factors:
            if t["p"] * f < S.ALPHA and (not can[f] or p_sf * f < S.ALPHA):
                hits[f] += 1
    return {f: h / draws for f, h in hits.items()}


def closure_chance(design: Sequence[int], effect: float, *, factor: int = 9, **kw) -> float:
    """``closure_chances`` at one Holm factor."""
    return closure_chances(design, effect, factors=(factor,), **kw)[factor]


def closure_chance_lines(draws: int = CHANCE_DRAWS) -> List[str]:
    """One line per design: the chance that B1 or B2 reads difference at each old effect, at Holm's strictest step,
    in the middle spread with the range over ``CLOSURE_SPREADS``, and at its loosest step in the middle."""
    lines = []
    for design, runs in CLOSURE_DESIGNS:
        detours, n_pairs = len(design), sum(design)
        n = n_pairs if detours < P.CLOSURE_TEST_MIN else detours
        tests = ("the t test alone at Holm's strictest step" if n <= 60 and 2.0 / 2 ** n * 9 >= S.ALPHA else
                 "t and sign flip")
        each = "/".join(map(str, design)) if len(set(design)) > 1 else f"{design[0]} each"
        words = []
        for name, effect in OLD_CLOSURE_EFFECTS.items():
            got = {(s, tau): closure_chances(design, effect, s=s, tau=tau, draws=draws, runs=runs)
                   for s in CLOSURE_SPREADS["s"] for tau in CLOSURE_SPREADS["tau"]}
            strict = [v[9] for v in got.values()]
            words.append(f"+{effect:.3f} ({name}) {100 * got[(0.12, 0.05)][9]:.0f} % ({100 * min(strict):.0f} to "
                         f"{100 * max(strict):.0f} %; loosest step {100 * got[(0.12, 0.05)][1]:.0f} %)")
        lines.append(f"{detours} detours, pairs {each} ({n} {'pairs' if detours < P.CLOSURE_TEST_MIN else 'detours'} "
                     f"as units, {tests}), each cell run {'once' if runs == 1 else 'twice' if runs == 2 else f'{runs} times'}"
                     ": " + "; ".join(words))
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs-csv", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--closure-pairs", type=Path, help="W9's pair table (JSON with pairs, or CSV): pairs per closure")
    ap.add_argument("--goal-counts", type=int, nargs="+", default=list(GOAL_COUNTS),
                    help="the main family's table at these goal counts (default: 20 21 22)")
    ap.add_argument("--draws", type=int, default=CHANCE_DRAWS, help="made-up studies per design for the verdicts' chance")
    ap.add_argument("--closure-chance", action="store_true",
                    help="only the blocked-way arm's chance to confirm B1 or B2 at the old effects, per design "
                         "(pairs per independent detour)")
    a = ap.parse_args(argv)
    if a.closure_chance:
        print("\n".join(closure_chance_lines(draws=a.draws)))
        return 0
    if not a.runs_csv:
        ap.error("give --runs-csv (or --closure-chance)")
    scenarios = {"with the old told-position L4 runs": (), "without them": ("oracle-pose/L4",)}
    contrasts = {**P.MAIN, **P.SECONDARY}
    per_closure = closure_pairs(a.closure_pairs)
    report = {"goals": GOALS, "areas": AREAS, "closures": len(per_closure), "closure_pairs": per_closure,
              "closure_table": str(a.closure_pairs) if a.closure_pairs else "the old design: 6 closures of 3 pairs",
              "contrasts": {}, "closures_mde": closure_mde(per_closure), "pairs_mde": pair_mde()}
    for scen, drop in scenarios.items():
        rows = read_runs_csv(a.runs_csv, drop=drop)
        goal_of = {r["trip"]: r["goal"] for r in rows}
        models = [m for m in P.MODELS if any(r["model"] == m for r in rows)]
        for name, w in contrasts.items():
            weights = proxied(w, {r["arm"] for r in rows})
            if drop:                 # without the told L4 runs: the told sketch is L3 alone (L4's weight moves to L3)
                for gone in drop:
                    if gone in weights:
                        to = gone.replace("/L4", "/L3")
                        weights[to] = weights.get(to, 0.0) + weights.pop(gone)
                weights = {k: v for k, v in weights.items() if v != 0.0}
            for scope in [models] + [[m] for m in models]:
                res = (contrast_variance(rows, weights, goal_of, scope) if weights else
                       {"note": "no proxy: told always against a skill arm reads one arm twice"})
                if res is not None:
                    res["arms_read"] = weights
                report["contrasts"].setdefault(name, {}).setdefault(scen, {})["+".join(scope)] = res
    rows = read_runs_csv(a.runs_csv)
    models = [m for m in P.MODELS if any(r["model"] == m for r in rows)]
    report["main_sequence"] = main_sequence(rows, {r["trip"]: r["goal"] for r in rows}, models,
                                            goal_counts=a.goal_counts, draws=a.draws)
    text = json.dumps(report, indent=1, default=float)
    if a.out:
        a.out.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
