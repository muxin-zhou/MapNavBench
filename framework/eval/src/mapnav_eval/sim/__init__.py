"""mapnav_eval.sim: the navigation-facing simulator API, the simulator server and its robot bodies.

Read the conventions in ``mapnav_eval.sim.api`` first (REP-103 odometry, yaw counter-clockwise, view bearings
clockwise, OpenCV cameras, extrinsics to the base footprint, pitch + = down).

- ``Sim`` / ``MethodSim``: the protocols; ``method_view(sim)``: what a method holds (``method_view(sim, EXTENDED_API)``
  adds the extended calls, ``method_view(sim, FOLLOWER_API)`` the follower calls as well).
- ``BackendSim``: in-process implementation on a ``RobotBackend`` (``KinematicBackend`` on CPU; ``IsaacGo2Backend``
  and the point carrier, ``sim.carrier``, inside the Isaac env).
- ``SimClient`` / ``launch_server`` / ``EpisodeServers``: the same API from any Python env, the simulator in its own
  process (``sim.server``); the client is ``sim.client``, the launch ``sim.launch``.
- ``rig``: the method's cameras as data (``mapnav.rig/1``: any number of cameras; the default rig is today's four).
- ``followers``: the lower layer between a motion request and the velocity commands (``FollowerSim``; the default is
  the harness executor itself); ``bodies``: the robot bodies the server runs (``--body``); ``gpu``: the GPU lock.

Importing this package loads only the eval client's names (``mapnav_eval.layers``): the API types and ``sim.client``.
The evaluator's names (the configuration, the rig, ``BackendSim``, the launch) load on first use, so a method that
imports ``mapnav_eval.sim.client`` never loads the evaluator.
"""
import importlib

from .api import (END_RESCUE_LIMIT, EXTENDED_API, FOLLOWER_API, METHOD_API, EpisodeEnded, Extrinsics, FollowReport,
                  Frame, Intrinsics, MethodSim, OdomPose, Pose2D, SegmentReport, Sim, TurnReport, Views, WalkReport,
                  corridor_min_depth, method_view, wrap_deg, yaw_to_bearing)
from .client import SimClient, SimCrashed, SimError, SimRefused

# the evaluator's names this package exports, by the module that defines them (PEP 562: loaded on first use)
_EVALUATOR = {**dict.fromkeys(("CameraConfig", "ExecutorParams", "OdometryNoise", "RobotConfig", "SimConfig",
                               "params_hash"), "params"),
              "Rig": "rig", "RigError": "rig", "BackendSim": "backend_sim",
              **dict.fromkeys(("EpisodeServers", "ServerHandle", "launch_server"), "launch")}


def __getattr__(name):
    module = _EVALUATOR.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = globals()[name] = getattr(importlib.import_module(f".{module}", __name__), name)
    return value


def __dir__():
    return sorted(set(globals()) | set(_EVALUATOR))


__all__ = ["END_RESCUE_LIMIT", "EXTENDED_API", "FOLLOWER_API", "METHOD_API", "EpisodeEnded", "Extrinsics",
           "FollowReport", "Frame", "Intrinsics", "MethodSim", "OdomPose", "Pose2D", "SegmentReport", "Sim",
           "TurnReport", "Views", "WalkReport", "corridor_min_depth", "method_view", "wrap_deg", "yaw_to_bearing",
           "Rig", "RigError", "CameraConfig", "ExecutorParams", "OdometryNoise", "RobotConfig",
           "SimConfig", "params_hash", "BackendSim", "EpisodeServers", "ServerHandle", "SimClient", "SimCrashed",
           "SimError", "SimRefused", "launch_server"]
