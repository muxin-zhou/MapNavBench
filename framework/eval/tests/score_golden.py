"""The generator of ``tests/data/score/golden.json``: the scorer's golden outputs, which ``test_score.py`` compares with
today's scorer, every field of the record it fills.

    cd framework/eval && PYTHONPATH=src python -B tests/score_golden.py            # (re)writes tests/data/score/golden.json
    cd framework/eval && PYTHONPATH=src python -B tests/score_golden.py --check    # exit status 1 when the file differs

The cases: the three truth dumps of ``data/score/truth/`` (the Isaac and kinematic smoke dumps with frozen reference
fields added, the runner's Isaac placement dump), each under the labels ``CASES`` gives it (declared arrival and purpose,
``LABELS``), scored against this repository's ``data/truth/area_C/gt_graph``; a scoring refusal is pinned as its exception's
name. The compliance columns: 12 trajectories, legal -> carriageway -> legal through cell centres sampled (seed 0) from
the frame-only raster, every third one with a rescue jump, scored over the frame + 20 m band raster. Re-pin only for a
scorer change that is meant to change these outputs, and list in the CHANGELOG which values changed and why.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from mapnav_eval import paths, score
from mapnav_eval.score import compliance as C
from mapnav_eval.score import episode as E
from mapnav_eval.score.cli import REFUSALS

DATA = Path(__file__).resolve().parent / "data" / "score"
GOLDEN_FILE = DATA / "golden.json"
MADE_BY = "harness/tests/score_golden.py"
LABELS = {"diagnostic, declared": (True, "diagnostic"), "diagnostic, not declared": (False, "diagnostic"),
          "comparison": (True, "comparison"), "comparison, not declared": (False, "comparison")}
CASES = {"isaac-placement": ("comparison, not declared", "diagnostic, declared"),
         "isaac-smoke": ("comparison", "diagnostic, declared", "diagnostic, not declared"),
         "kinematic-smoke": ("comparison", "diagnostic, declared", "diagnostic, not declared")}
COMPLIANCE_SEED = 0


def gt_dir() -> Path:
    return paths.require_repo() / "data" / "truth" / "area_C" / "gt_graph"


def golden_record(name: str, declared: bool) -> dict:
    """The record a golden case is scored into."""
    rec = score.new_record(method="design", episode_id="e", area="C", body="point", run_id=name, seed=1)
    rec["outcome"]["declared_arrival"] = declared
    return rec


def score_case(name: str, label: str, gt: Path) -> dict:
    """One case as the scorer sees it: the record's outcome and localization, the parameters and the record's schema
    errors; or the scoring refusal's name."""
    declared, purpose = LABELS[label]
    try:
        rec, P = E.score_episode(golden_record(name, declared), DATA / "truth" / name, gt_dir=gt, purpose=purpose)
    except REFUSALS as exc:
        return {"refused": type(exc).__name__}
    return {"outcome": rec["outcome"], "localization": rec["localization"], "P": P, "errors": score.validate(rec)}


def cell_centres_world(fr, rc) -> np.ndarray:
    """World (x, y) of raster cells' centres given as (row, col) rows (``fr``: their ``score.RasterFrame``)."""
    rc = np.asarray(rc, float).reshape(-1, 2)
    return fr.px_to_world(np.column_stack([rc[:, 1] + 0.5, rc[:, 0] + 0.5]))


def compliance_fixtures(gt: Path, seed: int = COMPLIANCE_SEED) -> list:
    """The 12 compliance trajectories: (rows t, x, y, yaw_deg; rescue mask)."""
    cls, fr = C.gt_raster(gt, band=False)
    rng = np.random.default_rng(seed)
    rr, cc = np.nonzero(cls == C.CARRIAGEWAY_CLASS)
    lr, lc = np.nonzero(np.isin(cls, C.LEGAL_CLASSES))
    fx = []
    for k in range(12):
        a = cell_centres_world(fr, [[lr[i], lc[i]] for i in rng.integers(0, len(lr), 2)])
        b = cell_centres_world(fr, [[rr[i], cc[i]] for i in rng.integers(0, len(rr), 1)])
        pts = np.vstack([a[0], b[0], a[1]])
        t = np.arange(len(pts), dtype=float) * 5.0
        rows = np.column_stack([t, pts, np.zeros(len(pts))])
        rescue = np.zeros(len(pts), bool)
        if k % 3 == 1:
            rows = np.vstack([rows[:2], [t[1], *(pts[1] + 30.0), 0.0], rows[2:]])
            rescue = np.r_[rescue[:2], True, rescue[2:]]
        fx.append((rows, rescue))
    return fx


def compliance_results(gt: Path, seed: int = COMPLIANCE_SEED) -> list:
    return [list(C.carriageway_compliance(rows, rescue, gt)) for rows, rescue in compliance_fixtures(gt, seed)]


def build(gt: Path) -> dict:
    return {"made_by": MADE_BY,
            "cases": {name: {label: score_case(name, label, gt) for label in labels} for name, labels in CASES.items()},
            "compliance": {"seed": COMPLIANCE_SEED, "results": compliance_results(gt)}}


def text(doc: dict) -> str:
    """The file's text: one form, so the file and a fresh build compare byte for byte."""
    return json.dumps(doc, indent=1, sort_keys=True) + "\n"


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv not in ([], ["--check"]):
        print("refused: usage: score_golden.py [--check]", file=sys.stderr)
        return 2
    new = text(build(gt_dir()))
    if argv == ["--check"]:
        same = GOLDEN_FILE.is_file() and GOLDEN_FILE.read_text() == new
        print(f"{GOLDEN_FILE}: {'the scorer reproduces it' if same else 'differs from what the scorer gives now'}")
        return 0 if same else 1
    GOLDEN_FILE.write_text(new)
    print(f"wrote {GOLDEN_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
