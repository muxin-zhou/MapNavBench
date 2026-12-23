"""The point carrier: the robot body of the harnesses' runs (``server --body point``; ``config.py``), and the isolation
point robot built on it (``server --body isolation_point``; ``isolation.py``).

A collision-aware point with no robot in the simulator, under the shared executor (``mapnav_eval.sim.backend_sim``): it
cannot fall, slip or stumble. Its upright capsule walks ramps, kerbs and stairs, up and down, and stops only at solids,
gaps and drops, and a refused move ends the walk. The level cameras keep their configured height over the surface it
stands on. Cameras, sensors, the executor's primitives and its odometry noise stay those of the shared harness.
``paint.py`` says what on a stage is paint and no solid. ``course.py`` is its terrain course, on the CPU and in Isaac
Sim, which is also its demonstration.

Results of such a run are never a legged-robot result (``LABEL``).

This package belongs to the simulator side. No design imports it, and it reads no goal, route, map or evaluation
data: its only scene input is the physics scene queries of its capsule and support rays.
"""
from .carrier import LABEL, Carrier, CarrierError, CarrierParams, Pose

__all__ = ["LABEL", "Carrier", "CarrierError", "CarrierParams", "Pose"]
