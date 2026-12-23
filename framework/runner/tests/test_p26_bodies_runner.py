"""fw-26 (P26 decisions D and C phase 1), the method side: the default run body is the capsule, the point is told the
ideal point's card and the capsules none, and the framework's carrier-body records (``mapnav_eval/sim/carrier/bodies``)
are read in place of the older ``data/robots/bodies/point`` record, which stays as the record of the point runs before
fw-26 (the evaluation side's tests: ``framework/eval/tests/test_p26_bodies.py``)."""
from __future__ import annotations

import json

import pytest

from mapnav_eval.sim import execution
from mapnav_eval.sim.carrier import capsules
from mapnav_runner import robots

SHAPED = ("capsule_go2", "capsule_spot", "capsule_anymal_c", "capsule_humanoid_g1")


def test_the_ladder_is_point_capsule_capsule_follower_go2_and_default_runs_take_the_capsule():
    got = [(r.id, r.name, r.body, r.follower) for r in sorted(execution.registry().values(), key=lambda r: r.id)]
    assert got == [("E0", "point", "point", "harness"), ("E1", "capsule", "capsule", "harness"),
                   ("E2", "capsule_follower", "capsule", "nav2_rpp"), ("E3", "go2", "go2", "harness")]
    assert robots.DEFAULT_RUN_BODY == "capsule" == execution.get("E1").body
    assert execution.for_body("isolation_point") is None                 # readable and runnable, on no rung


def test_the_point_is_told_the_ideal_point_card_and_the_capsules_none():
    assert robots.told_card("point")["id"] == "ideal_point"
    assert all(robots.told_card(b) is None for b in ("capsule", *SHAPED, "isolation_point"))
    assert "ideal_point" in robots.robots() and robots.robot_record("ideal_point")["sim"] is None   # still told by name
    assert robots.told_card("go2", "ideal_point")["id"] == "ideal_point"


def test_the_point_and_capsule_records_are_the_framework_s_and_the_old_point_record_is_shadowed():
    for body in ("capsule", "point", *SHAPED):
        assert robots.body_folder(body) == capsules.BODIES_DIR / body
    assert robots.body_folder("isolation_point") == robots.BODIES / "isolation_point"
    assert set(robots.shadowed()) == {"point"}
    assert robots.method_files("point")["geometry"] == robots.method_files("capsule")["geometry"] \
        == robots.method_files("isolation_point")["geometry"]          # the method is told what it was told before


@pytest.mark.parametrize("body", SHAPED)
def test_each_shaped_capsule_starts_with_its_own_backend_name_and_parameters(body):
    run = robots.run_body(body, "kinematic")
    assert run.expected["backend"] == f"cpu_{body}" and run.config["params_sha256"] == \
        json.loads((capsules.BODIES_DIR / body / capsules.CONFIG_NAME).read_text())["params_sha256"]
    assert robots.run_body(body, "isaac").expected["backend"] == f"isaac_{body}"
    assert robots.method_files(body)["capability"] is None           # no step limits told to the method (O67)
    assert robots.told_card(body) is None and robots.robot_record(body)["sim"]["execution_rung"] is None


def test_the_capsule_starts_as_the_earlier_point_did_but_under_its_own_backend_name():
    run = robots.run_body("capsule", "kinematic")
    assert run.expected == {"backend": "cpu_capsule", "locomotion.params_sha256":
                            "4eddad196adf7de6bc1d45852c053ceb1255e7cdb4ee8979c7035b899b4edeee"}
    assert run.server_args[:2] == ("--body", "capsule")
    assert robots.body_rig("capsule") == robots.body_rig("point") == "centre"
