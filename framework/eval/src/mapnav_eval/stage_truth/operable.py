"""Operable elements: what an action can open (the owner's ruling fw-27 (1), 2026-11-10: opening a door is a callable
action; a placeholder door policy opens it until a real one exists).

One rule for every stage, on the shared census's element (``census.element_of``: the nearest prim at or above a shape
that holds a class label, its labels and its ``ifc:category``):

- **operable** (``operable_of``): an element whose class labels name a class of ``OPERABLE`` (case-insensitively), else
  whose ``ifc:category`` is one of ``OPERABLE_CATEGORIES``; never one any of whose labels ``census.NOT_PHYSICAL`` names.
  A door is the one operable class.
- **in the stage, not in the truth**: an operable element stays in the stage at a run's start, closed, and collides
  there through its own colliders; the truth never counts it as an obstacle, because the action ``open_door`` can
  always open it (the truth is "every door can be opened"). ``stage_truth.extract`` keeps its collider triangles in the
  geometry product, each owner marked with its door (``door``), lists the door elements beside the triangles
  (``GeometryProduct.doors``: id, footprint in the floor plane, centre, level), and the walkable field leaves them out
  (``GeometryProduct.truth_triangles``). An operable element is never a census obstacle (the extractor asks this rule
  first), whatever category a model files it under.

Kept apart from ``census`` so the BIM stage check's code identity (``scenes.bim.tool_sha256``, over ``census.py``, pinned
in every floor's crawl) is unchanged: the stage check counts no operable element. The extractor's identity
(``extract.extractor_sha256``) covers this module.
"""
from __future__ import annotations

from typing import Optional, Sequence

from .census import NOT_PHYSICAL

OPERABLE = {"doors": ("IfcDoor", "IfcDoorStandardCase")}
OPERABLE_CATEGORIES = {"doors": ("doors",)}
_NOT_PHYSICAL = {k.lower() for k in NOT_PHYSICAL}


def operable_of(labels: Sequence[str], category: Optional[str] = None) -> Optional[str]:
    """The operable class of an element (module docstring), or None."""
    low = {str(x).lower() for x in labels}
    if low & _NOT_PHYSICAL:
        return None
    for kind, names in OPERABLE.items():
        if low & {x.lower() for x in names}:
            return kind
    if category is not None:
        for kind, cats in OPERABLE_CATEGORIES.items():
            if category.lower() in cats:
                return kind
    return None


__all__ = ["OPERABLE", "OPERABLE_CATEGORIES", "operable_of"]
