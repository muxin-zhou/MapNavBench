"""The declared robot capability (offline).

The values below are illustrative, not a validated robot's; they show that a declaration reads back as declared and
holds robot fields only.
"""
from __future__ import annotations

import copy

import pytest

from mapnav_toolkit.robot import robot_capability
from mapnav_toolkit.runtime import ContractError


DECLARED = {"max_step_up_m": 0.12, "max_step_down_m": 0.18, "body_length_m": 0.7, "body_width_m": 0.4,
            "semantic_blocking": {"water": ["water", "pool"]}, "source": "illustrative test declaration"}


def test_a_declaration_reads_back_as_declared():
    capability = robot_capability(DECLARED)
    assert (capability.max_step_up_m, capability.max_step_down_m) == (0.12, 0.18)
    assert capability.to_dict() == DECLARED
    assert robot_capability(None) is None


@pytest.mark.parametrize("mutate", [
    lambda value: value.update(scene="the planted side of the crossing"),
    lambda value: value.update(kerb_positions_m=[[1.0, 2.0]]),
    lambda value: value.pop("source"),
    lambda value: value.update(source="  "),
    lambda value: value.update(max_step_up_m=0),
    lambda value: value.update(max_step_down_m=-0.1),
    lambda value: value.update(body_width_m=True),
    lambda value: value.update(semantic_blocking={"water": ["water"], "ice": []}),
    lambda value: value.update(semantic_blocking={}),
    lambda value: value.update(semantic_blocking={"water": ["water", "water"]}),
    lambda value: value.update(semantic_blocking={"water": "water"}),
], ids=["scene_field", "kerb_positions_field", "missing_source", "blank_source", "zero_step_up", "negative_step_down",
        "boolean_width", "extra_blocking_class", "no_blocking_class", "duplicate_label", "labels_not_a_list"])
def test_a_capability_has_robot_fields_only(mutate):
    value = copy.deepcopy(DECLARED)
    mutate(value)
    with pytest.raises(ContractError):
        robot_capability(value)


def test_step_crossing_is_an_optional_mode_that_changes_no_decision_input():
    default = robot_capability(DECLARED)
    assert default.step_crossing == "whole_body" and "step_crossing" not in default.to_dict()
    assert robot_capability(DECLARED | {"step_crossing": "whole_body"}).to_dict() == DECLARED
    continuous = robot_capability(DECLARED | {"step_crossing": "continuous"})
    assert continuous.step_crossing == "continuous"
    assert continuous.to_dict() == DECLARED | {"step_crossing": "continuous"}
    for bad in ("rolling", None, ["continuous"], ""):
        with pytest.raises(ContractError):
            robot_capability(DECLARED | {"step_crossing": bad})


def test_an_empty_label_list_states_that_no_configured_label_means_water():
    capability = robot_capability(DECLARED | {"semantic_blocking": {"water": []}})
    assert capability.semantic_blocking == {"water": ()} and capability.to_dict()["semantic_blocking"] == {"water": []}

