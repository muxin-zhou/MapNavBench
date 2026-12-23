"""The post-run leak scan's call count through the real binding (G1): ``post_checks`` requires result.json's usage to
report a model call count of a run whose harness has model roles, and a whole trip whose result.json lacks it ends
with ``integrity.leak_scan`` incomplete, which ``compare`` refuses. A harness with no model roles is expected to
report none (its conformance runner trip stays clean: test_conformance.py)."""
import json

import pytest

from mapnav_runner import designs, episode, post_checks
from mapnav_runner.__main__ import main

from test_episode import STAND_IN_METHOD, TRUE_START_NODE, cpu_run  # noqa: F401  (cpu_run: the fixture)

# the stand-in's result.json for the outcome "arrived" reports its usage (2 calls, both recorded); without it the
# result holds no usage at all
USAGE = '"usage": {"calls": 2, "input_tokens": 30, "output_tokens": 3, "cost_usd": 0.01, "elapsed_s": 0.5}'
assert STAND_IN_METHOD.count(USAGE) == 1


@pytest.fixture
def sealed(monkeypatch):
    """A comparison run here: the checkout read as clean and tagged (the seal and the tag are tested elsewhere)."""
    from mapnav_eval import provenance
    monkeypatch.setattr(episode, "worktree_state", lambda repo=None: {"clean": True, "changed": [], "n_changed": 0,
                                                                       "error": None})
    monkeypatch.setattr(provenance, "harness_identity", lambda: {"version": "0.5.0", "tag": "v0.5.0",
                                                                 "commit": "abc", "dirty": False})


def _record(trial):
    return json.loads((trial / "evaluation" / "episode_record.json").read_text())


def test_a_whole_trip_without_a_call_count_is_incomplete_and_refused_by_compare(cpu_run, sealed, tmp_path, capsys):
    """Control: the stand-in (a model role, blocked_check) reports 2 calls with 2 call records: complete and clean, and
    compare takes it. The same trip whose result.json carries no usage: incomplete, the reason in report.json, and
    compare refuses it in its own words."""
    status, report, trial = cpu_run(TRUE_START_NODE, purpose="comparison", run_name="counted")
    assert status == episode.EXIT_OK, report.get("error")
    leaks = report["leak_scan"]
    assert (leaks["calls_reported"], leaks["calls_expected"], leaks["call_records"], leaks["incomplete"]) == \
        (2, True, 2, None), leaks
    assert leaks["clean"] is True and _record(trial)["integrity"]["leak_scan"] == "clean"
    assert main(["compare", "--runs", str(trial.parent)]) == 0, capsys.readouterr().err
    capsys.readouterr()

    script = tmp_path / "stand_in_method.py"               # the fixture's script: the same trip, no usage reported
    script.write_text(STAND_IN_METHOD.replace(", " + USAGE, "").replace(",\n     " + USAGE, ""))
    assert USAGE not in script.read_text()
    status, report, trial = cpu_run(TRUE_START_NODE, purpose="comparison", run_name="uncounted")
    assert status == episode.EXIT_OK, report.get("error")
    assert "usage" not in report["method_result"] and "usage_by_role" not in report["method_result"]
    leaks = report["leak_scan"]
    assert leaks["calls_reported"] is None and leaks["calls_expected"] is True and leaks["call_records"] == 2
    assert leaks["clean"] is None and leaks["incomplete"] == (
        "the run's harness has model roles but result.json's usage does not report a model call count for each of "
        "them: the scan cannot know it saw every call the method made")
    assert _record(trial)["integrity"]["leak_scan"] == "incomplete"
    assert main(["compare", "--runs", str(trial)]) == 2
    err = capsys.readouterr().err
    assert err.startswith("refused: ") and "uncounted: its leak scan is incomplete" in err, err


def test_a_count_is_expected_of_a_harness_with_model_roles_that_wrote_its_result():
    """mip_nav (a navigator role; its free cells report their calls too) is expected to report a count; oracle_route
    and random_walk (no model roles) are not; a method that wrote no result.json has failed or was stopped
    (scoring.method_failure) and is not asked for one."""
    by = designs.DESIGNS_BY_NAME
    assert by["mip_nav"].roles and post_checks.calls_expected(by["mip_nav"], {"termination": "arrival_confirmed"})
    assert not post_checks.calls_expected(by["mip_nav"], None)
    for name in ("oracle_route", "random_walk"):
        assert not by[name].roles and not post_checks.calls_expected(by[name], {"termination": "arrival_confirmed"})


def test_the_registered_check_reads_the_count_as_written(tmp_path):
    """The leak_scan check as registered (post_checks.CHECKS) on a trip with 2 call records: a usage of 2 calls is
    complete; 2.4 calls (which scoring.usage_cost, rounding for its cost totals, reads as 2) is incomplete, named; no
    usage at all from a harness with model roles is incomplete, from one without is complete."""
    import types
    from mapnav_runner import leak_scan
    check = next(c for c in post_checks.CHECKS if c.name == "leak_scan")
    trace = tmp_path / "truth" / "trace"
    trace.mkdir(parents=True)
    (trace / leak_scan.TRUTH_FILE).write_text(json.dumps({"ref_footprint_id": "fp_nowhere_00"}))
    for n in ("0001", "0002"):
        (tmp_path / "method" / "calls" / n).mkdir(parents=True)
        (tmp_path / "method" / "calls" / n / "prompt.txt").write_text("look around")
    with_roles = types.SimpleNamespace(roles=(types.SimpleNamespace(name="navigator"),), contract={})
    two_roles = types.SimpleNamespace(roles=(types.SimpleNamespace(name="navigator"),
                                             types.SimpleNamespace(name="blocked_check")), contract={})
    without = types.SimpleNamespace(roles=(), contract={})

    def scanned(result, design=with_roles):
        return check.compute(types.SimpleNamespace(method=tmp_path / "method", truth=tmp_path / "truth",
                                                   result=result, design=design))
    counted = scanned({"usage_by_role": {"navigator": {"calls": 2}}})
    assert counted["clean"] is True and counted["calls_reported"] == 2 and counted["calls_expected"] is True
    fractional = scanned({"usage_by_role": {"navigator": {"calls": 2.4}}})
    assert fractional["calls_reported"] == 2.4 and "model call count 2.4, which is not an integer" in \
        fractional["incomplete"]
    assert "does not report a model call count" in scanned({"termination": "arrival_confirmed"})["incomplete"]
    # every role of the contract: control both reported; one left out, or under a name it does not have, incomplete
    both = scanned({"usage_by_role": {"navigator": {"calls": 2}, "blocked_check": {"calls": 0}}}, design=two_roles)
    assert both["clean"] is True and both["calls_reported"] == 2
    for usage in ({"navigator": {"calls": 2}}, {"other": {"calls": 2}}):
        assert "does not report a model call count for each" in \
            scanned({"usage_by_role": usage}, design=two_roles)["incomplete"]
    # the same under the old key, or usage_by_role null beside it: control both roles reported, complete; a role left
    # out, or with a count that is null or missing, or a top-level calls beside the roles' totals: incomplete
    reason = ("the run's harness has model roles but result.json's usage does not report a model call count for each "
              "of them: the scan cannot know it saw every call the method made")
    for result in ({"usage": {"navigator": {"calls": 2}, "blocked_check": {"calls": 0}}},
                   {"usage_by_role": None, "usage": {"navigator": {"calls": 2}, "blocked_check": {"calls": 0}}},
                   {"usage": {"calls": 2}}):
        old = scanned(result, design=two_roles)
        assert old["clean"] is True and old["calls_reported"] == 2 and old["incomplete"] is None, result
    for result in ({"usage": {"navigator": {"calls": 2}}},
                   {"usage_by_role": None, "usage": {"navigator": {"calls": 2}}},
                   {"usage": {"navigator": {"calls": 2}, "blocked_check": {"calls": None}}},
                   {"usage": {"navigator": {"calls": 2}, "blocked_check": {"input_tokens": 3}}},
                   {"usage_by_role": {"navigator": {"calls": 2}, "blocked_check": {"calls": None}}},
                   {"usage_by_role": {"calls": 2, "navigator": {"calls": 2}, "blocked_check": {"calls": 7}}}):
        hole = scanned(result, design=two_roles)
        assert hole["calls_reported"] is None and hole["clean"] is None and hole["incomplete"] == reason, result
    assert "-3, which is negative" in scanned({"usage_by_role": {"navigator": {"calls": -3}}})["incomplete"]
    model_free = scanned({"termination": "arrival_confirmed", "usage_by_role": {}}, design=without)
    assert model_free["clean"] is True and model_free["calls_expected"] is False
