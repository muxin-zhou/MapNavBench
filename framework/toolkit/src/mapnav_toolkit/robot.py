"""Declared robot locomotion capability: hardware configuration, never scene data.

The values come from the robot's own locomotion validation and travel with its
other measured properties in the adapter configuration, as ``capability`` next
to ``geometry``. They state which level changes the body steps over as normal
walking. They are not perception results and certify no particular ground;
solid objects and drops are measured by the local layer.

``step_crossing`` (optional) states how the robot crosses a level change
within capability: ``"whole_body"`` (the default; a legged robot) as one move
that carries the whole body past it, checked by odometry; ``"continuous"`` (a
body that follows the ground) as ordinary ground, every move executing as
chosen. It changes no decision input and no eligibility.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

from .runtime import ContractError, finite

CAPABILITY_FIELDS = frozenset({"max_step_up_m", "max_step_down_m", "body_length_m", "body_width_m",
                               "semantic_blocking", "source"})
OPTIONAL_CAPABILITY_FIELDS = frozenset({"step_crossing"})
STEP_CROSSING_MODES = ("whole_body", "continuous")
# Ground the robot cannot walk on whatever its height; each class lists the
# local-semantics label names that mean it, possibly none.
BLOCKING_CLASSES = frozenset({"water"})


@dataclass(frozen=True)
class RobotCapability:
    max_step_up_m: float
    max_step_down_m: float
    body_length_m: float
    body_width_m: float
    semantic_blocking: Mapping[str, tuple[str, ...]]
    # The validation record the values come from.
    source: str
    step_crossing: str = "whole_body"

    def __post_init__(self):
        for name in ("max_step_up_m", "max_step_down_m", "body_length_m", "body_width_m"):
            if finite(getattr(self, name), name, minimum=0) == 0:
                raise ContractError(f"{name} must be positive")
        if not isinstance(self.source, str) or not self.source.strip():
            raise ContractError("a robot capability must cite its validation record in source")
        if not isinstance(self.semantic_blocking, Mapping) or set(self.semantic_blocking) != BLOCKING_CLASSES:
            raise ContractError(f"semantic_blocking must define exactly {sorted(BLOCKING_CLASSES)}")
        for blocking, labels in self.semantic_blocking.items():
            if (not isinstance(labels, tuple) or len(set(labels)) != len(labels)
                    or any(not isinstance(label, str) or not label.strip() for label in labels)):
                raise ContractError(f"semantic_blocking.{blocking} must list distinct label names")
        if not isinstance(self.step_crossing, str) or self.step_crossing not in STEP_CROSSING_MODES:
            raise ContractError(f"step_crossing must be one of {list(STEP_CROSSING_MODES)}")

    def to_dict(self) -> dict:
        out = asdict(self) | {"semantic_blocking": {key: list(value) for key, value in self.semantic_blocking.items()}}
        if self.step_crossing == "whole_body":
            del out["step_crossing"]                # the default declaration keeps its original form
        return out


def robot_capability(value: Any) -> RobotCapability | None:
    """Validate a declared capability; an absent declaration stays None."""
    if value is None:
        return None
    if (not isinstance(value, Mapping)
            or not CAPABILITY_FIELDS <= set(value) <= CAPABILITY_FIELDS | OPTIONAL_CAPABILITY_FIELDS):
        raise ContractError(f"a robot capability has exactly the fields {sorted(CAPABILITY_FIELDS)}, "
                            f"optionally {sorted(OPTIONAL_CAPABILITY_FIELDS)}")
    blocking = value["semantic_blocking"]
    if not isinstance(blocking, Mapping) or any(not isinstance(labels, list) for labels in blocking.values()):
        raise ContractError("semantic_blocking maps each blocking class to a list of label names")
    return RobotCapability(max_step_up_m=value["max_step_up_m"], max_step_down_m=value["max_step_down_m"],
                           body_length_m=value["body_length_m"], body_width_m=value["body_width_m"],
                           semantic_blocking={key: tuple(labels) for key, labels in blocking.items()},
                           source=value["source"], step_crossing=value.get("step_crossing", "whole_body"))
