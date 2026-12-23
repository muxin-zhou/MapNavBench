"""The execution ladder (``mapnav_eval.sim.execution``): named rungs, each a body plus its controller stack."""
import pytest

from mapnav_eval.sim import backends, execution
from mapnav_eval.sim.capabilities import SimRefusal


def test_the_four_rungs_are_registered_in_order_with_their_bodies():
    rungs = sorted(execution.registry().values(), key=lambda r: r.id)
    assert [(r.id, r.name, r.body, r.follower) for r in rungs] == [
        ("E0", "point", "point", "harness"), ("E1", "capsule", "capsule", "harness"),          # fw-26
        ("E2", "capsule_follower", "capsule", "nav2_rpp"), ("E3", "go2", "go2", "harness")]


def test_a_rung_gives_the_server_its_body_and_follower_and_names_what_it_needs():
    assert execution.get("E1").server_args() == ("--body", "capsule")
    assert execution.get("capsule_follower").server_args() == ("--body", "capsule", "--follower", "nav2_rpp")
    assert execution.get("E2").needs() == {"followers": True} and execution.get("E3").needs() == {}
    backends.get("kinematic").require(execution.get("E2").needs(), why="E2")


def test_the_follower_rung_is_not_a_comparison_rung_while_other_followers_are_diagnostic():
    assert not execution.get("E2").comparison
    assert all(execution.get(i).comparison for i in ("E0", "E1", "E3"))


def test_an_unknown_rung_is_refused_with_its_code():
    with pytest.raises(SimRefusal) as e:
        execution.get("E9")
    assert e.value.code == execution.UNKNOWN_RUNG and "no execution rung 'E9'" in e.value.problem


@pytest.mark.parametrize("rung, why", [
    (execution.ExecutionRung("E1", "x", "point", "harness", (), "x", True), "is taken"),
    (execution.ExecutionRung("E7", "spot", "spot", "harness", (), "x", True), "no body 'spot'"),
    (execution.ExecutionRung("E7", "pf", "point", "teleport", (), "x", True), "no follower 'teleport'"),
])
def test_register_refuses_a_rung_with_its_reason(rung, why):
    with pytest.raises(ValueError, match=why):
        execution.register(rung)


def test_for_body_finds_the_rung_a_run_is_on():
    assert execution.for_body("go2").id == "E3" and execution.for_body("capsule", "nav2_rpp").id == "E2"
    assert execution.for_body("capsule", "navverse_waypoint") is None and execution.for_body("point").id == "E0"
