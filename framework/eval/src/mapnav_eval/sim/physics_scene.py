"""The physics scene a stage runs with: one rule for every stage (P26 part B, fw-26).

PhysX needs a ``UsdPhysics.Scene``. A stage that authors one keeps it: the first ``UsdPhysics.Scene`` prim in the
composed stage's traversal, as the Isaac backend has always taken (CARLA's area C and NavVerse's exports author
``/World/physicsScene``), so nothing changes for them. A stage with none (the four BIM floors and their rungs: the
corpus authors none) gets a standard scene **in the session layer** at load, ``SESSION_PATH``, gravity along the
stage's down axis (-Z for a Z-up stage) of 9.81 m/s^2 in the stage's units (9.81 / metersPerUnit), no other attribute
(PhysX's defaults). The session layer is never saved, so no stage file changes, and the scene's identity (its stage
sha256) is the files', as before. What was used is recorded (``ensure``'s answer: into the backend's description, the
run's provenance): where the scene came from (``source``: ``stage``, the stage's own, or ``session``, added by this
rule), its path, the gravity and this rule. A stage's own scene that leaves its gravity unauthored runs on
UsdPhysics' fallbacks, direction (0, 0, 0) ("the stage's down axis") and magnitude -inf ("earth gravity in stage
units"): those fields are recorded as null, never as a non-finite number, and ``gravity_unauthored`` names them with
``UNAUTHORED_MEANS`` beside it, so a null in the record says what it means (J5). The 10 Nov 2026 hand-off read a
null for area C in report.json, which carries no physics scene at all (the backend's description, with this record,
is in the harness's run record): the case is guarded here for any stage, not one a run is known to have met.

Needs ``pxr`` (Isaac's at run time; usd-core in the tests). Nothing here starts a simulator.
"""
from __future__ import annotations

from typing import Optional

RULE = ("physics_scene/1: the stage's first UsdPhysics.Scene in traversal; with none, a standard scene authored in "
        "the session layer at load (never saved): /mapnavPhysicsScene, gravity along the stage's down axis, 9.81 m/s^2 "
        "in stage units, PhysX defaults otherwise")
SESSION_PATH = "/mapnavPhysicsScene"
GRAVITY_M_S2 = 9.81
NO_SCENE = "PHYSICS_SCENE_REFUSED"
UNAUTHORED_MEANS = ("UsdPhysics' fallbacks, which PhysX applies: gravity along the stage's down axis (an unauthored "
                    "direction, (0, 0, 0)) at earth gravity in the stage's units (an unauthored magnitude, -inf)")


class PhysicsSceneError(RuntimeError):
    """The rule cannot give the stage a scene (``SESSION_PATH`` taken by another prim, an unknown up axis)."""


def find(stage) -> Optional[str]:
    """The path of the stage's own physics scene (the first in traversal), or None."""
    from pxr import UsdPhysics
    return next((str(p.GetPath()) for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)), None)


def ensure(stage) -> dict:
    """The stage's physics scene by the rule (module docstring), authored in its session layer when it has none.
    Returns {source: stage | session, path, gravity_direction, gravity_magnitude, rule}, and
    gravity_unauthored with unauthored_means for a stage's own scene that leaves its gravity to the fallbacks."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
    import math
    own = find(stage)
    if own is not None:
        scene = UsdPhysics.Scene(stage.GetPrimAtPath(own))
        d_attr, m_attr = scene.GetGravityDirectionAttr(), scene.GetGravityMagnitudeAttr()
        d, m = d_attr.Get(), m_attr.Get()
        authored = own == SESSION_PATH and not any(                  # found again: this rule's session scene
            layer.GetPrimAtPath(own) for layer in stage.GetLayerStack(includeSessionLayers=False))
        direction = None if d is None else [float(v) for v in d]
        magnitude = None if m is None else float(m)
        unauthored = [name for name, attr, value, fallback in (
            ("gravity_direction", d_attr, direction, direction is None or not any(direction)),
            ("gravity_magnitude", m_attr, magnitude, magnitude is None or not math.isfinite(magnitude)))
            if not attr.HasAuthoredValue() or fallback]
        out = {"source": "session" if authored else "stage", "path": own,
               "gravity_direction": None if "gravity_direction" in unauthored else direction,
               "gravity_magnitude": None if "gravity_magnitude" in unauthored else magnitude, "rule": RULE}
        if unauthored:
            out.update(gravity_unauthored=unauthored, unauthored_means=UNAUTHORED_MEANS)
        return out
    up = UsdGeom.GetStageUpAxis(stage)
    down = {"Z": (0.0, 0.0, -1.0), "Y": (0.0, -1.0, 0.0)}.get(up)
    if down is None:
        raise PhysicsSceneError(f"{NO_SCENE}: the stage's up axis {up!r} is neither Z nor Y")
    if stage.GetPrimAtPath(SESSION_PATH).IsValid():
        raise PhysicsSceneError(f"{NO_SCENE}: {SESSION_PATH} is another prim on this stage, and the stage has no "
                                "physics scene of its own")
    mpu = UsdGeom.GetStageMetersPerUnit(stage) or 1.0
    magnitude = GRAVITY_M_S2 / mpu
    with Usd.EditContext(stage, Usd.EditTarget(stage.GetSessionLayer())):
        scene = UsdPhysics.Scene.Define(stage, Sdf.Path(SESSION_PATH))
        scene.CreateGravityDirectionAttr(Gf.Vec3f(*down))
        scene.CreateGravityMagnitudeAttr(magnitude)
    return {"source": "session", "path": SESSION_PATH, "gravity_direction": list(down),
            "gravity_magnitude": magnitude, "rule": RULE}


__all__ = ["GRAVITY_M_S2", "NO_SCENE", "PhysicsSceneError", "RULE", "SESSION_PATH", "UNAUTHORED_MEANS", "ensure",
           "find"]
