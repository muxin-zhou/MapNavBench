"""The robot record (``mapnav.robot/1``, ``robots.robot_record``) and a run's told and executed robots."""
import jsonschema
import pytest

from mapnav_eval.score import run_identity
from mapnav_eval.sim.world import BASE_SHA256
from mapnav_runner import robots


def _schema():
    return robots.robot_schema()


def test_every_robot_record_follows_the_schema_in_three_parts():
    for name in robots.robots():
        jsonschema.validate(robots.robot_record(name), _schema())
    assert set(robots.robots()) == {"capsule", "capsule_go2", "capsule_spot", "capsule_anymal_c", "capsule_humanoid_g1",
                                    "point", "isolation_point", "go2", "ideal_point", "spot_navverse",
                                    "g1_isaaclab_rough", "b2_unitree"}


def test_a_body_robot_runs_is_measured_and_has_its_card():
    go2 = robots.robot_record("go2")
    assert go2["sim"] == {"body": "go2", "backend_names": {"isaac": "isaac_go2", "kinematic": "kinematic"},
                          "label": None, "execution_rung": "E3"}
    assert go2["limits"]["capability"]["max_step_up_m"] == 0.26 and go2["card"]["id"] == "go2_harness"
    assert robots.robot_record("capsule")["sim"]["execution_rung"] == "E1"
    assert robots.robot_record("point")["sim"]["execution_rung"] == "E0"          # fw-26: the point ignores geometry
    assert robots.robot_record("point")["card"]["id"] == "ideal_point"            # its card (owner decision D)
    assert robots.robot_record("isolation_point")["card"] is None        # no truthful card yet (DECISIONS fw-1)
    assert robots.robot_record("capsule")["card"] is None
    assert robots.robot_record("ideal_point")["sim"] is None             # the ideal point: still told by name


def test_a_card_only_robot_can_be_told_but_not_executed():
    spot = robots.robot_record("spot_navverse")
    assert spot["sim"] is None and spot["limits"] is None and spot["card"]["id"] == "spot_navverse"
    assert robots.run_robots("spot_navverse", "point") == {"told": "spot_navverse", "executed": "point"}
    with pytest.raises(robots.RobotRefused) as e:
        robots.run_robots(None, "spot_navverse")
    assert e.value.code == "ROBOT-NOT-EXECUTABLE" and "is a card only" in e.value.problem


def test_an_unknown_robot_is_refused_with_its_code():
    with pytest.raises(robots.RobotRefused) as e:
        robots.run_robots("hal", "point")
    assert e.value.code == "ROBOT-UNKNOWN" and "no robot 'hal'" in e.value.problem


def test_told_defaults_to_executed_and_both_enter_the_row_identity():
    assert robots.run_robots(None, "go2") == {"told": "go2", "executed": "go2"}
    plain = run_identity({"config_sha256": "a" * 64, "config": {"body": "point"}})
    assert (plain["robot_told"], plain["robot_executed"], plain["world_sha256"]) == ("point", "point", BASE_SHA256)
    told = run_identity({"config_sha256": "a" * 64, "config": {"body": "point"},
                         "robots": robots.run_robots("g1_isaaclab_rough", "point"), "world": {"sha256": "b" * 64}})
    assert (told["robot_told"], told["robot_executed"], told["world_sha256"]) == ("g1_isaaclab_rough", "point",
                                                                                   "b" * 64)
    assert {k for k in plain if plain[k] != told[k]} == {"robot_told", "world_sha256"}


def test_the_listing_names_every_robot():
    assert set(robots.describe()["robots"]) == set(robots.robots())
