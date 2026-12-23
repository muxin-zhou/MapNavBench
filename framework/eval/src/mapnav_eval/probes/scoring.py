"""The scores of a probe replay (hm_rd Stage 0's ``score_jev``, generalised over question kinds).

Per question kind (state, steer), phase (search, approach) and role (current, probe, all): the number of answered
questions, the accuracy, the confusion matrix (truth x answer, an answer outside the options counted as "other")
with each class's recall and precision, and for the state questions the "wake" errors a walker depends on: a
continuing state (``CONTINUING``: search not_seen, approach approaching) keeps walking, any other wakes it;
``missed_wake``: truth would wake, the tool continued; ``false_wake``: truth continues, the tool woke. Latency and
tokens over the answered questions. Errors and questions whose truth was not offered are counted apart and left out
of every accuracy.
"""
from __future__ import annotations

import statistics
from collections import Counter
from typing import Mapping, Optional, Sequence

from .replay import OPTIONS

CONTINUING = ("not_seen", "approaching")
ROLES = ("current", "probe", "all")


def confusion(rows: Sequence[Mapping], labels: Sequence[str]) -> dict:
    m = {t: {a: 0 for a in (*labels, "other")} for t in labels}
    for r in rows:
        if r["truth"] in m:
            m[r["truth"]][r["answer"] if r["answer"] in labels else "other"] += 1
    return m


def class_metrics(matrix: Mapping) -> dict:
    out = {}
    for c in matrix:
        tp, support = matrix[c].get(c, 0), sum(matrix[c].values())
        predicted = sum(matrix[t].get(c, 0) for t in matrix)
        out[c] = {"support": support, "recall": tp / support if support else None,
                  "precision": tp / predicted if predicted else None}
    return out


def wake(rows: Sequence[Mapping]) -> dict:
    wakes = [r for r in rows if r["truth"] not in CONTINUING]
    conts = [r for r in rows if r["truth"] in CONTINUING]
    missed = sum(r["answer"] in CONTINUING for r in wakes)
    false = sum(r["answer"] not in CONTINUING for r in conts)
    return {"truth_wake": len(wakes), "missed_wake": missed, "missed_wake_rate": missed / len(wakes) if wakes else None,
            "truth_continue": len(conts), "false_wake": false,
            "false_wake_rate": false / len(conts) if conts else None}


def _percentile(values, q) -> Optional[float]:
    values = sorted(values)
    return values[min(len(values) - 1, max(0, int(round(q * (len(values) - 1)))))] if values else None


def latency_tokens(rows: Sequence[Mapping]) -> dict:
    lat = [float(r["elapsed_s"]) for r in rows if isinstance(r.get("elapsed_s"), (int, float))]
    tin = [int((r.get("usage") or {}).get("input_tokens") or 0) for r in rows if r.get("usage")]
    tout = [int((r.get("usage") or {}).get("output_tokens") or 0) for r in rows if r.get("usage")]
    return {"answers": len(rows),
            "latency_s": {"mean": statistics.fmean(lat) if lat else None,
                          "median": statistics.median(lat) if lat else None, "p90": _percentile(lat, 0.9),
                          "max": max(lat) if lat else None},
            "tokens": {"input_total": sum(tin), "output_total": sum(tout)}}


def score(rows: Sequence[Mapping]) -> dict:
    """The scores of a replay's answer rows (module docstring)."""
    answered = [r for r in rows if not r.get("error") and r.get("answer") is not None]
    scorable = [r for r in answered if r.get("truth_offered", True)]
    out = {"questions": len(rows), "answered": len(answered), "errors": len(rows) - len(answered),
           "truth_not_offered": len(answered) - len(scorable), "latency_tokens": latency_tokens(answered),
           "tools": dict(Counter(str(r.get("tool")) for r in answered)), "by": {}}
    for (kind, phase), labels in OPTIONS.items():
        for role in ROLES:
            sel = [r for r in scorable if r["kind"] == kind and r["phase"] == phase
                   and (role == "all" or r.get("role") == role)]
            if not sel:
                continue
            m = confusion(sel, labels)
            block = {"n": len(sel), "accuracy": sum(r["truth"] == r["answer"] for r in sel) / len(sel),
                     "confusion": m, "classes": class_metrics(m)}
            if kind == "state":
                block["wake"] = wake(sel)
            out["by"].setdefault(f"{kind}/{phase}", {})[role] = block
    return out
