"""The clean-round watcher's checks that need the checkout's packages (scripts/clean_round.py calls it after each
finished run, in the checkout's interpreter):

    .venv/bin/python -I -B scripts/clean_round_check.py RUN_FOLDER [--rescore] [--framework] [--dark-mean M]
                                                        [--dark-std S] [--pictures-max N] [--looks-stdin]

It prints one JSON line:
- with ``--framework``: the framework's own rules on the run's record and scoring meta, as ``./mapnav compare`` applies
  them: ``integrity`` {``refusal``: ``pairing.integrity_refusal(record, "comparison")`` (None: comparable), ``code``:
  which of its checks refused, in its order: usage_unknown, client_text, map_reading_changed, channel_reads, pictures,
  leak_scan}, ``unpairable``: ``pairing.unpairable_reason(record)``, ``like_key``: ``pairing.like_key(meta)`` of
  ``evaluation/episode_scoring.json`` (None without it), ``record``: whether ``evaluation/episode_record.json`` exists;
- ``pictures``: how many of the camera views the model was sent were checked (the files under ``method/looks`` named
  ``<camera>_b<bearing>.<W>x<H>.<jpg|png>``, at most N, spread over the trip), ``dark``: how many of them are black
  (mean grey level below M, or its spread below S, on 0-255);
- with ``--rescore``: ``rescore_equal`` and ``rescore_diff``: the episode scored again in memory from
  ``evaluation/score_inputs.json`` by the same calls ``mapnav_eval.score.cli.score_inputs`` makes, against the record
  the run wrote (``evaluation/episode_record.json``), field by field of its outcome.
- with ``--looks-stdin``: ``look``, the run's first look against its trip's reference look (fw-68): the plan's
  ``watch.looks`` (its folder a path of this machine) read as JSON from stdin, checked by ``look_check`` of
  scripts/clean_round_pictures.py (beside this file): ``state`` compared (with the numbers and the ``verdict``),
  not_comparable or error, the reference's ``key``, ``why``.
It writes nothing anywhere (``score_inputs`` itself would rewrite the record beside its inputs, which would break the
run folder's manifest).
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

SENT = re.compile(r"_b\d+\.\d+x\d+\.(jpg|png)$")
OUTCOME_KEYS = ("declared_arrival", "end_reason", "success", "false_arrival", "success_zones", "success_outer_zone",
                "d_footprint_m", "spl", "path_length_m", "ref_length_m")


def pictures(folder: Path, dark_mean: float, dark_std: float, most: int) -> dict:
    from PIL import Image, ImageStat
    files = sorted(p for p in (folder / "method" / "looks").rglob("*") if p.is_file() and SENT.search(p.name))
    if len(files) > most:
        step = len(files) / most
        files = [files[int(i * step)] for i in range(most)]
    dark, worst = 0, None
    for p in files:
        with Image.open(p) as im:
            st = ImageStat.Stat(im.convert("L"))
        mean, std = st.mean[0], st.stddev[0]
        if mean < dark_mean or std < dark_std:
            dark += 1
        if worst is None or mean < worst[1]:
            worst = (p.name, round(mean, 1), round(std, 1))
    return {"pictures": len(files), "dark": dark, "darkest": worst}


def same(a, b) -> bool:
    if isinstance(a, float) or isinstance(b, float):
        if a is None or b is None:
            return a is b
        return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-6)
    return a == b


def rescore(folder: Path) -> dict:
    from mapnav_eval.score.cli import read_score_inputs
    from mapnav_eval.score.episode import score_episode
    from mapnav_eval.score.events import read_events
    path = folder / "evaluation" / "score_inputs.json"
    spec = read_score_inputs(path)

    def resolve(p):
        return None if p is None else (path.parent / p).resolve()

    topology = resolve(spec.get("topology"))
    rec, _ = score_episode(spec["record"], resolve(spec["truth_dir"]), gt_dir=resolve(spec.get("gt_dir")),
                           topology=None if topology is None else json.loads(topology.read_text()),
                           purpose=spec.get("purpose", "comparison"), init_gate=spec.get("init_gate"),
                           committed_node=spec.get("committed_node"), localizations=spec.get("localizations"),
                           events=None if spec.get("events") is None else read_events(resolve(spec["events"])),
                           localization_record=spec.get("localization_record"),
                           room_zone=resolve(spec.get("room_zone")),
                           room_zone_geometry=spec.get("room_zone_geometry"))
    return rec


def compare(new: dict, recorded: dict) -> dict:
    """{key: [recorded, computed]} of each outcome field that differs (empty: the same)."""
    a, b = recorded.get("outcome") or {}, new.get("outcome") or {}
    return {k: [a.get(k), b.get(k)] for k in OUTCOME_KEYS if not same(a.get(k), b.get(k))}


def integrity_codes(integ: dict, pairing) -> list:
    """Every integrity fault of a record, in pairing's order: ``pairing.integrity_refusal`` names only the first, so a
    run whose client text is not pinned would hide a leak hit or a channel read behind it."""
    pics = integ.get("pictures") if isinstance(integ.get("pictures"), dict) else {}
    out = []
    if integ.get("usage_source") == pairing.USAGE_UNKNOWN:
        out.append("usage_unknown")
    if "client_text" in integ and integ.get("client_text") != pairing.CLIENT_TEXT_COMPARABLE:
        out.append("client_text")
    if integ.get("parse_cache_changed") is not None or integ.get("parse_cache_unchecked") is not None:
        out.append("map_reading_changed")
    if integ.get("channel_reads") == "hits":
        out.append("channel_reads")
    if integ.get("pictures_error") is not None or any(isinstance(pics.get(k), int) and not isinstance(pics.get(k), bool)
                                                      and pics.get(k) for k in ("unverified", "missing")):
        out.append("pictures")
    if integ.get("leak_scan") not in pairing.COMPARABLE_LEAK_STATES:
        out.append("leak_scan")
    return out


def framework_rules(folder: Path) -> dict:
    from mapnav_eval.score import pairing
    rec_path, meta_path = folder / "evaluation" / "episode_record.json", folder / "evaluation" / "episode_scoring.json"
    if not rec_path.exists():
        return {"record": False, "integrity": None, "unpairable": None, "like_key": None}
    record = json.loads(rec_path.read_text(encoding="utf-8"))
    why = pairing.integrity_refusal(record, "comparison")
    codes = []
    if why:                                             # pairing decides whether; the codes say every reason
        codes = integrity_codes(record.get("integrity") if isinstance(record.get("integrity"), dict) else {}, pairing)
        codes = codes or ["integrity"]
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else None
    return {"record": True, "integrity": {"refusal": why, "code": codes[0] if codes else None, "codes": codes},
            "unpairable": pairing.unpairable_reason(record),
            "like_key": None if meta is None else pairing.like_key(meta)}


def look(folder: Path, block) -> dict:
    """The run's first look against its reference: ``look_check`` of scripts/clean_round_pictures.py, loaded by its
    path (``-I`` puts no script folder on the module path). An error, never an exception."""
    if not isinstance(block, dict):
        return {"state": "error", "why": "no watch.looks was given on stdin"}
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("_clean_round_pictures",
                                                      Path(__file__).resolve().parent / "clean_round_pictures.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.look_check(folder, block)
    except Exception as e:
        return {"state": "error", "why": f"the look check could not run: {type(e).__name__}: {str(e)[:300]}"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folder")
    ap.add_argument("--rescore", action="store_true")
    ap.add_argument("--framework", action="store_true")
    ap.add_argument("--dark-mean", type=float, default=8.0)
    ap.add_argument("--dark-std", type=float, default=3.0)
    ap.add_argument("--pictures-max", type=int, default=48)
    ap.add_argument("--looks-stdin", action="store_true")
    a = ap.parse_args(argv)
    folder = Path(a.folder)
    out = pictures(folder, a.dark_mean, a.dark_std, a.pictures_max)
    if a.framework:
        out.update(framework_rules(folder))
    if a.rescore:
        try:
            recorded = json.loads((folder / "evaluation" / "episode_record.json").read_text(encoding="utf-8"))
            diff = compare(rescore(folder), recorded)
            out.update(rescore_equal=not diff, rescore_diff=diff)
        except Exception as e:          # its inputs are missing or cannot be read: it cannot be scored again
            out.update(rescore_equal=None, rescore_error=f"{type(e).__name__}: {str(e)[:300]}")
    if a.looks_stdin:
        try:
            block = json.loads(sys.stdin.read())
        except ValueError:
            block = None
        out["look"] = look(folder, block)
    print(json.dumps(out, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
