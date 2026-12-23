"""``EvalChannel``: the evaluation side's access to a simulator's truth. EVALUATION SIDE ONLY.

Built around the simulator the eval side launched (an in-process ``BackendSim`` or a ``ServerHandle``); a method never
sees it. ``dump_truth`` writes the truth dump the scorer reads; ``oracle_source`` builds the source of a labelled
oracle row's channel (``sim.oracle``).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

from .episode import d_goal, goal_members, path_length
from .warp import WARP_SOURCE, load_eval_warp, nodes_world_from_eval_warp, world_to_map_from_eval_warp

TRUTH_SCHEMA = "mapnav-truth-3"   # 2: start_pose and final_pose carry z and base_h (a room goal's level); 3: a world
#  with doors, or a stage not yet scanned for them, adds "doors" (the door policy, its count and each opening, fw-27 (1))


def _path_length_rows(traj: Sequence[dict]) -> float:
    """The true path length of trajectory rows ``{t, x, y[, rescue]}`` by the scorer's rule (rescue jumps and
    teleports excluded)."""
    if len(traj) < 2:
        return 0.0
    arr = np.array([[r["t"], r["x"], r["y"], r.get("yaw_deg", 0.0)] for r in traj], float)
    rescue = np.array([bool(r.get("rescue", False)) for r in traj])
    return path_length(arr, rescue)


class _OracleOnlyAccess:
    """What an oracle source needs from the simulator, and nothing more: the LOGGED oracle read of the true pose and
    the simulated time. A server's eval token is not kept (only its socket path and oracle token)."""

    __slots__ = ("_pose", "_time")

    def __init__(self, sim):
        if hasattr(sim, "_oracle_true_pose"):                  # in-process BackendSim
            self._pose, self._time = sim._oracle_true_pose, sim.sim_time
            return
        sock, tok = sim.socket_path, getattr(sim, "oracle_token", "")
        probe = getattr(sim, "_probe", None)                    # a lost server raises SimCrashed (class D)
        if not tok:
            raise ValueError("the simulator server has no oracle channel: launch it with enable_oracle=True")

        def call(method: str):
            from ..sim.client import Connection
            c = Connection(sock, 10.0, probe=probe)
            try:
                return c.call(method, {"oracle_token": tok})
            finally:
                c.close()
        self._pose = lambda: call("oracle_true_pose")
        self._time = lambda: float(call("sim_time"))

    def _oracle_true_pose(self) -> dict:
        return self._pose()

    def sim_time(self) -> float:
        return float(self._time())


def _pose_of(row: dict) -> dict:
    """A truth dump's pose from a trajectory row: x, y, yaw, and the base's height ``z`` and its height over the surface
    it stands on ``base_h`` where the backend gives them (a room goal's resting level, ``room_zone.resting_level``)."""
    out = {"x": row["x"], "y": row["y"], "yaw_deg": row["yaw_deg"]}
    for k in ("z", "base_h"):
        if row.get(k) is not None:
            out[k] = row[k]
    return out


class EvalChannel:
    """Eval-side access to a simulator's truth. ``sim`` is a ``BackendSim`` (in-process) or a ``ServerHandle``
    (``sim.launch.launch_server``)."""

    def __init__(self, sim):
        self._sim = sim

    def truth(self) -> dict:
        if hasattr(self._sim, "_eval_truth"):
            return self._sim._eval_truth()
        return self._sim._eval_call("eval_truth")

    def info(self) -> dict:
        """The server's full description of itself (``eval_info``; in process, ``BackendSim._eval_info``)."""
        if hasattr(self._sim, "_eval_info"):
            return self._sim._eval_info()
        return self._sim._eval_call("eval_info")

    def spawn_failure(self, told):
        """The full ``SpawnFailed`` (or ``SpawnDrift``) of the last reset, from the truth (``spawn.failure``), for the
        public one a tokenless reset raised (``told``, ``sim.public.spawn_failed``); ``told`` itself when the truth
        holds none (a server of before T20)."""
        from ..episode_end import SpawnFailed
        failure = (self.truth().get("spawn") or {}).get("failure")
        return told if not failure else SpawnFailed.from_dict(failure)

    def true_pose(self) -> dict:
        if hasattr(self._sim, "_eval_true_pose"):
            return self._sim._eval_true_pose()
        return self._sim._eval_call("eval_true_pose")

    def oracle_source(self, *, warp, topology: Optional[dict] = None, route_text: Optional[str] = None,
                      goal_map: Optional[dict] = None, map_payload=None, drawing=None,
                      start_pose_map: Optional[dict] = None):
        """The ``OracleSource`` of a labelled oracle row's channel (``sim.oracle.make_oracle(run_config, source)``).
        Built here because it needs truth (the warp lives under data/truth/, the simulator handle holds the eval token):
        positions convert through the eval-side warp (similarity AND piecewise levels), or, given the level's
        ``drawing`` (a ``drawing.LevelDrawing`` of this warp; clean round W1b, replacing O102's hub point), to where
        the drawing draws them (``drawing.world_to_map_from_drawing``: the warp's own numbers on a plain drawing); with
        ``topology`` (the parse), ``pose()`` adds ``nearest_node``, the topology node nearest the true position by the
        scorer's rule, the topology placed in the frame the pose is told in (the drawing's, ``LevelDrawing``'s
        ``frac_to_world``, when one is given: the warp's own numbers on a plain drawing). The
        true pose is read ONCE per ``pose()``, through the simulator's logged oracle read; the source holds no eval
        token. ``info`` names the frame the pose is told in (``pose_frame``: "warp" or "drawing", with the drawing's
        summary). ``start_pose_map``: the start pose the ``start_pose`` channel tells, setting K's pinned one (the
        runner's ``gate.k_start_pose_map``), so that a row told its start is told the very pose a run in K is shown;
        None: the true pose at t = 0 through the warp."""
        from ..sim.oracle import NEAREST_NODE_RULE, SimOracleSource
        from .drawing import POSE_RULE, world_to_map_from_drawing
        w = load_eval_warp(warp)
        info = {"warp_type": getattr(w, "type_name", None), "warp_module": dict(WARP_SOURCE),
                "nearest_node_rule": NEAREST_NODE_RULE if topology is not None else None,
                "pose_frame": "warp" if drawing is None else "drawing"}
        if drawing is not None:
            info.update(pose_rule=POSE_RULE, drawing=drawing.summary())
        return SimOracleSource(_OracleOnlyAccess(self._sim),
                               world_to_map_from_eval_warp(w) if drawing is None else world_to_map_from_drawing(drawing),
                               route_text=route_text, goal_map=goal_map, map_payload=map_payload,
                               nodes_world=None if topology is None else nodes_world_from_eval_warp(
                                   topology, w if drawing is None else drawing),
                               info=info, start_pose_map=start_pose_map)

    def dump_truth(self, truth_dir: Path, *, episode: Optional[dict] = None, goal: Optional[dict] = None,
                   nodes_world: Optional[dict] = None, ref_length_m: Optional[float] = None,
                   ref_length_to_goal_node_m: Optional[float] = None, map_transform: Optional[dict] = None,
                   every_s: Optional[float] = None, ref_footprint_id: Optional[str] = None,
                   ref_front_node: Optional[str] = None, world_truth: Optional[dict] = None) -> List[Path]:
        """Write the run's truth into ``truth_dir`` AFTER the method ended: ``trajectory.jsonl`` (rows {t, x, y,
        yaw_deg, ...}; a rescue jump is two rows with the same t, the second with "rescue": true) and
        ``episode_truth.json``. The episode-level truth the simulator does not know (the goal's footprints and front
        nodes, the topology nodes in the world {id: [x, y]}, reference lengths) is passed in by the eval side; missing
        items are null. The FROZEN reference fields the scorer requires (``ref_length_m``, ``ref_footprint_id``,
        ``ref_front_node``) and the goal are taken from the episode row unless given; an explicit value that differs
        from the row's is refused. The loaded identity, the run rules and the simulator's end reason go in too.
        ``world_truth``: a world rung's planned truth (``mapnav_runner.world_truth``: reachable, its L* or None),
        joined to the server's record of the rung in ``world_rung``."""
        ep = episode or {}
        ref = {}
        for k, v in (("ref_length_m", ref_length_m), ("ref_footprint_id", ref_footprint_id),
                     ("ref_front_node", ref_front_node)):
            if v is not None and ep.get(k) is not None and ep[k] != v:
                raise ValueError(f"{k}={v!r} differs from the episode row's {ep[k]!r} (the reference is frozen)")
            ref[k] = v if v is not None else ep.get(k)
        if goal is None and isinstance(ep.get("goal"), dict):
            goal = ep["goal"]
        tr = self.truth()
        d = Path(truth_dir)
        d.mkdir(parents=True, exist_ok=True)
        rows = tr["trajectory"]
        keep, last = [], -1e9
        for i, r in enumerate(rows):
            nxt_rescue = i + 1 < len(rows) and rows[i + 1].get("rescue")
            if every_s is None or r["t"] - last >= every_s - 1e-9 or r.get("rescue") or nxt_rescue or i == len(rows) - 1:
                keep.append(r)
                last = r["t"]
        p_traj = d / "trajectory.jsonl"
        p_traj.write_text("".join(json.dumps(r) + "\n" for r in keep))
        plen = _path_length_rows(rows)
        x0, xe = rows[0], rows[-1]
        fronts = (goal or {}).get("front_nodes_world") or {}
        has_fp = bool(goal) and any((goal or {}).get(k) for k in ("members", "footprint", "footprint_rings",
                                                                     "footprint_polygon", "position"))
        if fronts and (goal or {}).get("front_nodes_source") != "gt_graph":
            raise ValueError("goal.front_nodes_world must come from the independent GT graph (front_nodes_source "
                             "'gt_graph')")
        rescues = [{"t": e["t"], "during": e.get("during"), "restored_to_t": e.get("restored_to_t")}
                   for e in tr["events"] if e.get("event") == "rescue"]
        be = tr.get("backend") or {}
        doc = {
            "schema_version": TRUTH_SCHEMA, "run_id": tr["run_id"], "episode": episode,
            "world": {"name": be.get("stage") or be.get("backend"), "backend": be.get("backend"),
                      "frame": "simulator world: right-handed, z up, metres (Isaac: p_isaac = M p_carla + t)"},
            "map_transform": map_transform,
            "start_pose": _pose_of(x0), "final_pose": _pose_of(xe),
            "goal": goal, "nodes_world": nodes_world, "edges_world_blocked": None,
            "ref_length_m": ref["ref_length_m"], "ref_footprint_id": ref["ref_footprint_id"],
            "ref_front_node": ref["ref_front_node"], "ref_length_to_goal_node_m": ref_length_to_goal_node_m,
            "path_length_m": round(plen, 3),
            "d_footprint_final_m": None if not has_fp else round(d_goal(goal_members({"goal": goal}),
                                                                        (xe["x"], xe["y"])), 3),
            "d_goal_node_final_m": None if not fronts else round(
                math.hypot(xe["x"] - fronts[ref["ref_front_node"]][0], xe["y"] - fronts[ref["ref_front_node"]][1])
                if ref["ref_front_node"] in fronts else
                min(math.hypot(xe["x"] - v[0], xe["y"] - v[1]) for v in fronts.values()), 3),
            "rescues": rescues, "contacts": None, "sim_time_s": xe["t"], "trajectory_file": p_traj.name,
            "end_reason": tr.get("end_reason"),
            "odom_noise": tr.get("odom_noise"), "frames": [e for e in tr["events"] if e.get("event") == "frame"],
            "spawn": tr.get("spawn"), "loaded_identity": tr.get("loaded_identity"),
            "out_of_area_rule": tr.get("out_of_area_rule"), "run_rules": tr.get("run_rules"),
            "out_of_area": [e for e in tr["events"] if e.get("event") == "out_of_area"] or None,
        }
        if tr.get("world"):                      # a world rung above W0 (sim.world): its sha256 and its events' times
            doc["world_rung"] = dict(tr["world"])
            if world_truth:                      # the plan's truth of the rung (never overriding what the server ran)
                if world_truth.get("sha256") not in (None, doc["world_rung"].get("sha256")):
                    raise ValueError(f"the planned world truth is for rung sha256 {world_truth['sha256']}, the server "
                                     f"ran {doc['world_rung'].get('sha256')}")
                doc["world_rung"].update({k: v for k, v in world_truth.items() if k not in doc["world_rung"]})
        doors = tr.get("doors") or {}
        if doors and doors.get("doors") != 0:    # a world with doors, or not yet scanned (an Isaac stage, fw-27 (1)):
            doc["doors"] = dict(doors)           # the policy and each opening
        reads = [e for e in tr["events"] if e.get("event") == "channel_read"]
        if reads:                                # each read_channels (sim.sensors): privilege, channels, content sha256
            doc["channel_reads"] = reads
        motions = [{"op": e["op"], "t0": e["t0"], "t": e["t"]} for e in tr["events"] if e.get("event") == "motion"]
        if motions:                              # the primitives' sim-time spans (score.geodesic); none: no key
            doc["motions"] = motions
        p_doc = d / "episode_truth.json"
        p_doc.write_text(json.dumps(doc, indent=1) + "\n")
        return [p_traj, p_doc]
