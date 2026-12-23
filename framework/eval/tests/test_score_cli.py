"""``python -m mapnav_eval.score SCORE_INPUTS.json [--results F]`` (``score.cli.score_inputs``): the scored record and
its scoring meta written next to the inputs, a results file appended once per run_id and only with one set of
parameters, a scoring refusal that is no episode outcome, and pairing on the written scoring metas. CPU only, on the
golden truth dumps (``data/score/truth``) and this repository's ``data/truth/area_C/gt_graph``."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from mapnav_eval import __version__, paths, score
from mapnav_eval.score import episode as E
from mapnav_eval.score.cli import META_FILE, RECORD_FILE, score_inputs
from mapnav_eval.exits import EXIT_REFUSED

DATA = Path(__file__).resolve().parent / "data" / "score"
GT = paths.require_repo() / "data" / "truth" / "area_C" / "gt_graph"
SRC = Path(score.__file__).resolve().parents[2]           # the harness source under test (<src>/mapnav_eval/score)
GATE = {"pass": True, "hops": 1, "max_hops": 1, "given": False}


def _topology(nodes_world: dict) -> dict:
    """A topology over the dump's nodes: a chain in their order."""
    ids = list(nodes_world)
    return {"nodes": [{"id": i} for i in ids], "edges": [{"u": a, "v": b} for a, b in zip(ids, ids[1:])]}


def _inputs(root: Path, name="kinematic-smoke", run_id="r1", method="hm4", purpose="diagnostic", **over) -> Path:
    """A run folder as the runner leaves it: the truth dump, a topology and evaluation/score_inputs.json (relative
    paths, relative to that file)."""
    run = root / run_id
    (run / "evaluation").mkdir(parents=True)
    shutil.copytree(DATA / "truth" / name, run / "truth")
    nodes = json.loads((run / "truth" / "episode_truth.json").read_text()).get("nodes_world") or {}
    (run / "topology.json").write_text(json.dumps(_topology(nodes)))
    rec = score.new_record(method=method, episode_id="area_C-dev-0001", area="C", body="point", run_id=run_id, seed=1, repeat=0,
                           identity={"config_sha256": "c" * 64})
    rec["outcome"]["declared_arrival"] = True
    rec["integrity"]["leak_scan"] = "clean"
    ids = list(nodes)
    spec = {"record": rec, "truth_dir": "../truth", "gt_dir": str(GT), "topology": "../topology.json",
            "purpose": purpose, "init_gate": GATE, "committed_node": ids[1] if len(ids) > 1 else None,
            "localizations": [{"t_s": 0.0, "node": ids[1] if ids else None}, {"t_s": 10.0, "node": ids[0] if ids else None},
                              {"t_s": 20.0, "node": ids[2] if len(ids) > 2 else None}]}
    spec.update(over)
    p = run / "evaluation" / "score_inputs.json"
    p.write_text(json.dumps(spec))
    return p


def test_score_inputs_writes_the_record_and_its_meta(tmp_path):
    p = _inputs(tmp_path)
    rec = score_inputs(p)
    spec = json.loads(p.read_text())
    written = json.loads((p.parent / RECORD_FILE).read_text())
    assert written == rec and score.validate(rec) == []
    # the same scoring as a direct call with the resolved inputs: every input reaches the scorer
    direct, P = E.score_episode(spec["record"], p.parent.parent / "truth", gt_dir=GT,
                                topology=json.loads((p.parent.parent / "topology.json").read_text()),
                                purpose="diagnostic", init_gate=GATE, committed_node=spec["committed_node"],
                                localizations=spec["localizations"])
    assert rec == json.loads(json.dumps(direct))
    ini = rec["localization"]["initial"]
    assert ini["committed_node"] == spec["committed_node"] and ini["gate"] == GATE and ini["hops"] is not None
    assert rec["localization"]["moving_steps"]["n"] == 2                       # the first localization is the initial
    meta = json.loads((p.parent / META_FILE).read_text())
    assert meta["scorer"] == E.SCORER_VERSION and meta["harness_version"] == __version__ == "0.32.0"
    assert meta["files"]["mapnav_eval/score/episode.py"] == hashlib.sha256(Path(E.__file__).read_bytes()).hexdigest()
    assert meta["sha256"] == E.scorer_sha256(meta["files"]) and set(meta["files"]) == set(E.scorer_files())
    assert meta["params"] == json.loads(json.dumps(P)) and meta["params"]["purpose"] == "diagnostic"
    assert set(meta["harness"]) == {"tag", "commit"}


def test_the_results_file_takes_each_run_once_with_one_set_of_parameters(tmp_path):
    results = tmp_path / "results" / "rows.jsonl"
    score_inputs(_inputs(tmp_path / "a", run_id="r1"), results)
    side = results.parent / (results.name + ".scorer.json")
    assert len(results.read_text().splitlines()) == 1 and side.exists()
    fixed = json.loads(side.read_text())["params"]
    assert "nearest_member" not in fixed and "goal_destination_id" not in fixed and fixed["purpose"] == "diagnostic"
    with pytest.raises(ValueError, match="already in"):                        # the same run_id again
        score_inputs(_inputs(tmp_path / "b", run_id="r1"), results)
    with pytest.raises(ValueError, match="other parameters"):                  # another loaded scene (backend)
        score_inputs(_inputs(tmp_path / "c", name="isaac-smoke", run_id="r2"), results)
    score_inputs(_inputs(tmp_path / "d", run_id="r3"), results)
    assert [json.loads(l)["ids"]["run_id"] for l in results.read_text().splitlines()] == ["r1", "r3"]


def test_append_result_refuses_a_record_that_does_not_validate(tmp_path):
    rec, P = E.score_episode(score.new_record(method="hm4", episode_id="e", area="C", body="point", run_id="r1", seed=1),
                             DATA / "truth" / "kinematic-smoke", gt_dir=GT, purpose="diagnostic")
    rec["failure_class"] = "D"                                                  # class D without its evidence
    results = tmp_path / "rows.jsonl"
    with pytest.raises(ValueError, match="does not validate"):
        E.append_result(rec, results, P)
    assert not results.exists() and not (tmp_path / "rows.jsonl.scorer.json").exists()


def _cli(*args):
    env = {**os.environ, "PYTHONPATH": str(SRC), "PYTHONDONTWRITEBYTECODE": "1"}
    return subprocess.run([sys.executable, "-B", "-m", "mapnav_eval.score", *map(str, args)], capture_output=True,
                          text=True, env=env, cwd=str(SRC))


def test_the_command_line(tmp_path):
    p = _inputs(tmp_path, run_id="cli1")
    results = tmp_path / "rows.jsonl"
    out = _cli(p, "--results", results)
    assert out.returncode == 0, out.stderr[-2000:]
    line = json.loads(out.stdout.strip().splitlines()[-1])
    rec = json.loads((p.parent / RECORD_FILE).read_text())
    assert line == {"run_id": "cli1", "success": rec["outcome"]["success"], "d_footprint_m": 10.144,
                    "false_arrival": rec["outcome"]["false_arrival"], "declared_arrival": True, "blind_arrival": None,
                    "spl": rec["outcome"]["spl"], "initial": rec["localization"]["initial"]}
    assert (rec["outcome"]["success"], rec["outcome"]["false_arrival"]) == (False, True)    # declared, 10.144 m off
    assert json.loads(results.read_text())["ids"]["run_id"] == "cli1"


def test_a_scoring_refusal_is_not_an_episode_outcome(tmp_path):
    """The command line refuses in one line with exit status 2 and writes nothing: the episode is not scored until the
    scoring is fixed. An inputs file that is missing or unreadable is refused the same way."""
    for i, (over, what) in enumerate((({"purpose": "comparison"}, "AreaRuleError"),          # a run without the rule
                                      ({"purpose": "comparison", "gt_dir": None}, "BandRasterError"))):
        p = _inputs(tmp_path / str(i), **over)
        out = _cli(p)
        assert out.returncode == EXIT_REFUSED == 2 and out.stderr.startswith("refused: not scored")
        assert out.stderr.count("\n") == 1 and what in out.stderr and "Traceback" not in out.stderr
        assert not (p.parent / RECORD_FILE).exists() and not (p.parent / META_FILE).exists()
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    for p in (tmp_path / "missing.json", bad):
        out = _cli(p)
        assert out.returncode == 2 and out.stderr.startswith(f"refused: {p}: ") and out.stderr.count("\n") == 1


RECORD = score.new_record(method="hm4", episode_id="area_C-dev-0001", area="C", body="point", run_id="r1", seed=1)


@pytest.mark.parametrize("doc, words", [
    ({}, "missing ['record', 'truth_dir']"),
    ([1], "not a JSON object of score inputs but a list"),
    ("score me", "not a JSON object of score inputs but a str"),
    ({"record": RECORD, "truth_dir": "../truth", "purpse": "diagnostic"}, "unknown ['purpse']"),
    ({"record": RECORD, "truth_dir": 5}, "values of the wrong type: truth_dir (int)"),
    ({"record": [], "truth_dir": "../truth", "init_gate": "yes"}, "values of the wrong type: record (list), init_gate"),
    ({"record": {}, "truth_dir": "../truth"}, "its record does not validate: (top): 'schema_version' is a required"),
    ({"record": RECORD, "truth_dir": "../truth", "purpose": "paper"}, "purpose must be one of ['comparison', 'diag"),
    ({"record": RECORD, "truth_dir": "../truth", "localizations": [1]}, "localizations must be objects"),
    ({"record": RECORD, "truth_dir": "../truth", "localization_record": {"first_wrong": True}},
     "localization_record must hold never_localized (true or false)"),
    ({"record": RECORD, "truth_dir": "../truth", "localization_record": {"never_localized": False, "first_wrong": 1}},
     "localization_record must hold never_localized (true or false) and first_wrong (true, false or null)"),
    # round V: a gate whose pass is null or missing would score as passed (success fails only on pass false); only
    # setting U's not-applicable start check of a map-free harness has a null pass
    ({"record": RECORD, "truth_dir": "../truth", "init_gate": {"pass": None, "setting": "U"}},
     "init_gate's pass must be true or false, or null with status 'not_applicable'"),
    ({"record": RECORD, "truth_dir": "../truth", "init_gate": {"hops": 1}}, "not None with status None"),
    ({"record": RECORD, "truth_dir": "../truth", "init_gate": {"pass": 1}}, "not 1 with status None"),
])
def test_a_document_that_is_not_score_inputs_is_refused_in_one_line(tmp_path, doc, words):
    """Valid JSON of the wrong shape: refused before anything is scored or written, in one line, exit status 2."""
    p = tmp_path / "evaluation" / "score_inputs.json"
    p.parent.mkdir()
    p.write_text(json.dumps(doc))
    out = _cli(p)
    assert out.returncode == EXIT_REFUSED and out.stderr.startswith(f"refused: {p}: ScoreInputsError: "), out.stderr
    assert words in out.stderr and out.stderr.count("\n") == 1 and out.stdout == "", out.stderr
    assert sorted(p.parent.iterdir()) == [p]


def test_the_not_applicable_start_check_is_scored_and_never_fails_success(tmp_path):
    """Setting U's start check of a map-free harness (status not_applicable, pass null: mapnav_runner.gate) is the one
    gate with a null pass the score inputs take (``read_score_inputs``), and the scorer does not fail success on it:
    with the goal's footprint under the dump's final pose, it succeeds as with a passed gate and unlike a failed one."""
    from mapnav_eval.score.cli import read_score_inputs
    na = {"pass": None, "hops": None, "max_hops": None, "setting": "U", "given": False, "status": "not_applicable",
          "reason": "map-free: no localization on a map"}
    p = _inputs(tmp_path, run_id="na", init_gate=na)
    spec = read_score_inputs(p)
    base = p.parent
    truth_file = (base / spec["truth_dir"]).resolve() / "episode_truth.json"
    doc = json.loads(truth_file.read_text())
    x, y = doc["final_pose"]["x"], doc["final_pose"]["y"]                # the goal moved under the end: 0 m from it
    doc["goal"]["footprint_rings"] = [[[x - 1.0, y - 1.0], [x + 1.0, y - 1.0], [x + 1.0, y + 1.0], [x - 1.0, y + 1.0]]]
    truth_file.write_text(json.dumps(doc))

    def success(gate):
        rec, _ = E.score_episode(spec["record"], truth_file.parent, gt_dir=GT,
                                 topology=json.loads((base / spec["topology"]).read_text()), purpose="diagnostic",
                                 init_gate=gate)
        assert rec["outcome"]["d_footprint_m"] == 0.0
        return rec["outcome"]["success"]
    assert (success(na), success(GATE), success({**GATE, "pass": False})) == (True, True, False)


def test_a_flag_is_taken_only_as_written(tmp_path):
    p = _inputs(tmp_path, run_id="flag")
    out = _cli(p, "--result", tmp_path / "rows.jsonl")
    assert out.returncode == EXIT_REFUSED and out.stderr == ("refused: python -m mapnav_eval.score: unrecognized "
                                                             f"arguments: --result {tmp_path / 'rows.jsonl'}\n")
    assert not (p.parent / RECORD_FILE).exists() and not (tmp_path / "rows.jsonl").exists()


def test_scored_runs_pair_through_their_scoring_metas(tmp_path):
    """Two designs' comparison scorings of the placement dump (it enforced the pinned out-of-area rule) pair like
    with like; a diagnostic scoring of one side does not."""
    root = tmp_path / "runs"
    for method in ("hm4", "hm_rd"):
        score_inputs(_inputs(root / method, name="isaac-placement", run_id=f"{method}-1", method=method,
                             purpose="comparison"))
    meta = score.scoring_meta_index(root)
    assert set(meta) == {"hm4-1", "hm_rd-1"}
    recs = [json.loads(p.read_text()) for p in sorted(root.rglob(RECORD_FILE))]
    out = score.pair_records(recs, ("hm4", None), ("hm_rd", None), meta)
    assert out["summary"]["pairs"] == 1 and out["summary"]["only_a"] == [] and out["summary"]["only_b"] == []
    score_inputs(_inputs(tmp_path / "diag", name="isaac-placement", run_id="hm_rd-1", method="hm_rd"))
    meta["hm_rd-1"] = json.loads((tmp_path / "diag" / "hm_rd-1" / "evaluation" / META_FILE).read_text())
    with pytest.raises(score.PairingRefused, match="purpose"):
        score.pair_records(recs, ("hm4", None), ("hm_rd", None), meta)


def test_the_runner_imports_its_scorer_functions_from_the_package():
    """``mapnav_eval.score`` exports what the runner uses (never a module path): the modules' own objects."""
    from mapnav_eval.score import cli, compliance, warp
    assert (score.score_inputs, score.REFUSALS) == (cli.score_inputs, cli.REFUSALS)
    assert score.pose_at is E.pose_at and score.band_raster_path is compliance.band_raster_path
    assert score.nodes_world_from_eval_warp is warp.nodes_world_from_eval_warp
    assert (score.success_zones, score.SuccessZonesError) == (E.success_zones, E.SuccessZonesError)
    assert (score.frozen_reference, score.check_front_nodes, score.check_goal_eligible) == (    # the area check's
        E.frozen_reference, E.check_front_nodes, E.check_goal_eligible)
    assert score.comparison_unpinned is E.comparison_unpinned
    assert {"score_inputs", "REFUSALS", "pose_at", "band_raster_path", "nodes_world_from_eval_warp", "success_zones",
            "SuccessZonesError", "frozen_reference", "check_front_nodes", "check_goal_eligible",
            "comparison_unpinned"} <= set(score.__all__)


def test_an_area_without_its_comparison_pins_is_named_before_a_run():
    """``comparison_unpinned``: what the scorer config lacks before a comparison episode of an area can be scored
    (area C has every pin: its band raster's pixels, grid and sources, and its out-of-area rule; an area none until its
    rasters are made, D8: ``./mapnav area rasters <A> --pin``)."""
    assert score.comparison_unpinned("area_C") == []
    assert score.comparison_unpinned("area_mlX") == ["band raster", "band raster grid", "band raster sources",
                                                     "out-of-area rule"]
    cfg = {**score.load_scorer_config(), "area_rule_sha256": {"area_mlX": "0" * 64}}
    assert score.comparison_unpinned("area_mlX", cfg) == ["band raster", "band raster grid", "band raster sources"]
    assert score.comparison_unpinned("area_C", {**cfg, "band_raster_sha256": {}}) == ["band raster",
                                                                                     "out-of-area rule"]
    assert score.comparison_unpinned("area_C", {**score.load_scorer_config(), "band_raster_grid": {}}) == [
        "band raster grid"]


def test_a_gate_judged_at_p24_s_share_is_scored_and_reported_at_it(tmp_path):
    """P25: a stored ground_share gate keeps the share it was judged at; the scorer never rejudges it at 0.05: a P24
    gate at 0.2 that passed scores as passed with its share and radius, and the row guard reads 0.2."""
    gate = {"pass": True, "rule": "ground_share", "share": 0.2, "share_radius_m": 59.8, "warp_floor_m": None,
            "r_m": 59.8, "predicted_m": 40.0, "map_point": [0.5, 0.5], "hops": None, "setting": "U", "given": False}
    rec = score_inputs(_inputs(tmp_path, init_gate=gate, committed_node=None))
    stored = rec["localization"]["initial"]["gate"]
    assert {k: stored[k] for k in gate} == gate
    assert rec["metrics"]["values"]["start_check_passed"] == {"version": 3, "value": True}
    assert score.record_start_check_share(rec) == 0.2
