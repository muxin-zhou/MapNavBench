"""How an episode ends (``mapnav_eval.episode_end``): the ONE shared episode-end type, the declared exception names,
THE failure classifier (class D only from SpawnFailed, SpawnDrift and SimCrashed, matched by their exact class;
``EpisodeEnded`` a scored outcome; the scoring and pairing refusals re-raised; everything else class C) and the
evidence it writes. CPU only."""
import hashlib
import importlib
import json
import pickle
import subprocess
import sys
from pathlib import Path

import pytest

from mapnav_eval import episode_end as EE
from mapnav_eval import score
from mapnav_eval.episode_end import (END_RESCUE_LIMIT, EpisodeEnded, ProviderUnavailable, SpawnDrift, SpawnFailed,
                                     failure_class_of)
from mapnav_eval.score import episode as E
from mapnav_eval.sim import SimCrashed, SimError, SimRefused


def test_episode_ended_is_one_shared_type():
    from mapnav_eval import sim
    assert sim.EpisodeEnded is EpisodeEnded and sim.END_RESCUE_LIMIT == END_RESCUE_LIMIT
    e = EpisodeEnded(END_RESCUE_LIMIT, 3, {"t": 4.5, "report": {"ending": "fell"}})
    assert (e.end_reason, e.reason, e.rescues, e.info["rescues"], e.report) == ("rescue_limit", "rescue_limit", 3, 3,
                                                                                 {"ending": "fell"})
    e2 = pickle.loads(pickle.dumps(e))
    assert e2.as_dict() == e.as_dict() and EpisodeEnded.from_dict(e.as_dict()).as_dict() == e.as_dict()
    assert "rescue_limit" in str(e)


def test_the_declared_names_are_the_harness_classes():
    declared = list(EE.D_TYPES) + list(EE.OUTCOME_TYPES) + list(EE.SCORING_REFUSALS)
    for q in declared:
        mod, name = q.rsplit(".", 1)
        cls = getattr(importlib.import_module(mod), name)
        assert f"{cls.__module__}.{cls.__qualname__}" == q, q
    assert sorted(EE.D_FAILURE_TYPES) == sorted(q.rsplit(".", 1)[1] for q in EE.D_TYPES)
    assert set(EE.D_FAILURE_TYPES) == {"SpawnFailed", "SpawnDrift", "SimCrashed", "ProviderUnavailable"}
    assert "mapnav_eval.score.pairing.PairingRefused" in EE.SCORING_REFUSALS


class DesignSpawnFailed(SpawnFailed):
    """A method's own subclass of a harness type: never class D."""


@pytest.mark.parametrize("exc,want", [(SpawnFailed("no standable surface"), "D"), (SpawnDrift("changed stage"), "D"),
                                      (SimCrashed("lost", -9, None), "D"), (ProviderUnavailable("429"), "D"),
                                      (ValueError("x"), "C"),
                                      (SimError("error reply"), "C"), (SimRefused("refused", 78, None), "C"),
                                      (DesignSpawnFailed("mine"), "C"), (RuntimeError("wrapped"), "C")])
def test_the_failure_classes(exc, want):
    fc, ev = failure_class_of(exc)
    assert fc == want and ev["type"] == type(exc).__name__ and ev["trace_file"] is None


def test_an_episode_end_is_a_scored_outcome_and_refusals_are_re_raised():
    for reason in ("rescue_limit", "out_of_area", "budget:walk_m", "budget:sim_time"):
        assert failure_class_of(EpisodeEnded(reason)) == (None, None)
    for exc in (E.BandRasterError("b"), E.AreaRuleError("a"), E.FrozenReferenceError("f"), E.TruthSourceError("t"),
                E.GoalIneligibleError("g"), score.PairingRefused("p"), KeyboardInterrupt()):
        with pytest.raises(type(exc)) as ei:
            failure_class_of(exc)
        assert ei.value is exc


def test_the_classifier_writes_the_trace_and_the_truth_side_record(tmp_path):
    try:
        raise SpawnFailed("no standable surface", {"candidates": 2})
    except SpawnFailed as exc:
        fc, ev = failure_class_of(exc, trace_dir=tmp_path / "run", truth_dir=tmp_path / "truth")
        fc2, ev2 = failure_class_of(exc, trace_dir=tmp_path / "run", truth_dir=tmp_path / "truth")
    t = Path(ev["trace_file"])
    assert fc == "D" and t.name == "failure_trace.txt" and Path(ev2["trace_file"]).name == "failure_trace_2.txt"
    text = t.read_text()
    assert "mapnav_eval.episode_end.SpawnFailed" in text and "Traceback" in text and "raise SpawnFailed" in text
    assert hashlib.sha256(t.read_bytes()).hexdigest() == ev["trace_sha256"]
    d = json.loads((tmp_path / "truth" / "episode_failure.json").read_text())
    assert d["details"]["info"] == {"candidates": 2} and (tmp_path / "truth" / "episode_failure_2.json").exists()
    assert EE.check_d_evidence(ev) is None
    rec = score.new_record(method="hm4", episode_id="e1", area="C", body="point", run_id="r1", seed=1)
    rec.update(failure_class=fc, failure=ev)
    assert score.validate(rec) == []


@pytest.mark.parametrize("kind,want", [("SimCrashed", "D"), ("SpawnFailed", "D"), ("SpawnDrift", "D"),
                                       ("ProviderUnavailable", "D"), ("WatchdogStall", "C"), ("WallTimeout", "C"),
                                       ("MethodFailed", "C")])
def test_an_observed_failure_is_classified_by_the_same_d_list(kind, want, tmp_path):
    log = tmp_path / "server.log"
    log.write_text("server died\n")
    fc, ev = EE.failure_record(kind, problems=["exit status -9", 3], message="m" * 5000, trace_file=log)
    assert fc == want and ev["type"] == kind and ev["problems"] == ["exit status -9", "3"]
    assert ev["message"] == "m" * 4000 and ev["trace_file"] == str(log)
    assert ev["trace_sha256"] == hashlib.sha256(log.read_bytes()).hexdigest()
    assert (EE.check_d_evidence(ev) is None) == (want == "D")


def test_an_observed_failure_without_its_log_has_no_trace(tmp_path):
    for trace in (None, tmp_path / "missing.log"):
        fc, ev = EE.failure_record("SimCrashed", trace_file=trace)
        assert fc == "D" and ev == {"type": "SimCrashed", "problems": [], "message": "", "trace_file": None,
                                    "trace_sha256": None}
        assert EE.check_d_evidence(ev) == "no trace file with its sha256"


def test_the_classifier_needs_no_other_harness_module():
    code = ("import sys; from mapnav_eval.episode_end import failure_class_of; "
            "print(failure_class_of(ValueError('x'))[0]); "
            "print(sorted(m for m in sys.modules if m.startswith('mapnav_eval')))")
    out = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, check=True,
                         env={"PYTHONPATH": str(Path(EE.__file__).resolve().parents[1]), "PATH": "/usr/bin:/bin"})
    lines = out.stdout.split("\n")
    assert lines[0] == "C" and lines[1] == "['mapnav_eval', 'mapnav_eval.episode_end']"
