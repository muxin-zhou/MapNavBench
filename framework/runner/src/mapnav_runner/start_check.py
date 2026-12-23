"""The start-check stage: reset the leased server at the episode's start and check where the body settled.

``start_check(ep)`` resets the server with the episode row's seed, records its loaded identity (which the server's
pool admits or refuses, ``ServerPool.admit``) and backend, checks the
settled start (``verify_start``, owner decision O26) and writes the start verification. A rejected start, or a
placement run, ends the episode here (``ep.ended``) with the truth dumped. Otherwise the gate the run starts with is
recorded: not applicable (U, a map-free or localization-free run, or one whose localizations are recorded only), K's, or a labelled oracle row's; setting U's live
gate is the supervise stage's.

Nothing here imports ``episode``.
"""
from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING, Sequence, Tuple

from . import gate as gates, robots, scoring, truth as truth_mod
from .lease import world_nodes

if TYPE_CHECKING:
    from .pipeline import Episode

SETTLED_START_MAX_M = 1.0        # settled true start vs requested start


def verify_start(backend: dict, channel, start: dict, row: dict, nodes_world: dict, body: robots.RunBody,
                 plugins: Tuple[Sequence, Sequence] = ((), ()), plugin_groups: Tuple[dict, dict] = ({}, {}),
                 zone=None):
    """The settled start; returns (verification, d_foot0, true_node, spawn). The start rule (owner decision O26): the
    requested start lies more than the episode's outer zone plus SETTLED_START_MAX_M from the goal's footprint (its
    area's success zones, ``mapnav_eval.score.success_zones``: more than 11 m outdoors, more than 3 m indoors) and
    the settled start within SETTLED_START_MAX_M of it, so the settled start lies outside every zone. ``backend``: the
    backend's description (``info()["backend"]``), which must report every value the run's body requires
    (``RunBody.expected``). ``plugins``: (the runner's, the server's) plug-in modules with their files' sha256, which
    must be the same. ``plugin_groups``: (the runner's, the server's) installed entry-point plug-ins
    (``mapnav_eval.extensions.describe``: report.json ``plugin_groups``, the server's ``info()``) of the kinds the
    server's registries read (``SERVER_PLUGIN_KINDS``), which must be the same names, distributions, versions and
    hashes; recorded only when either side has one. ``nodes_world`` None: no start node is looked up (a tool that
    needs none). The distances are the scorer's (``mapnav_eval.score.goal_distance``): a room goal's by walking on its
    run's room zone (``zone``, fw-27 (4); the requested start at its ``z``, its node's resting level, the settled pose
    at its resting level, ``score.resting_level``: its z less its base_h; recorded as
    ``measure`` "walk"; a start with no walk to the room is recorded as null and is far from every zone)."""
    from mapnav_eval.extensions import fingerprint
    from mapnav_eval.sim.server import SERVER_PLUGIN_KINDS
    from mapnav_eval.score import goal_distance, resting_level, success_zones
    zones = success_zones(row.get("area"))
    distance = goal_distance(row, zone)
    pose, spawn = channel.true_pose(), channel.truth().get("spawn") or {}
    d_start = math.hypot(pose["x"] - start["x"], pose["y"] - start["y"])
    d_requested = distance(start["x"], start["y"], start.get("z"))
    d_foot0 = distance(pose["x"], pose["y"], resting_level(pose))   # the pose's z is its base: less its base_h
    more_than_m = zones["outer_m"] + SETTLED_START_MAX_M
    true_node, true_node_d = (None, None) if nodes_world is None else truth_mod.nearest_node(nodes_world, pose["x"],
                                                                                             pose["y"])
    reported = body.reported(backend)
    verification = {"true_pose": pose, "requested_start": start, "distance_to_requested_start_m": d_start,
                    "d_footprint_m": d_foot0 if math.isfinite(d_foot0) else None,
                    "requested_d_footprint_m": d_requested if math.isfinite(d_requested) else None,
                    "requested_d_footprint_more_than_m": more_than_m, "success_zones": zones,
                    "spawn_ok": spawn.get("ok"), "true_start_node": true_node,
                    "true_start_node_distance_m": true_node_d,
                    "body": {"name": body.name, "expected": body.expected, "reported": reported},
                    "plugins": {"expected": list(plugins[0]), "reported": list(plugins[1])},
                    "max_settled_distance_m": SETTLED_START_MAX_M}
    if zone is not None:                     # a room goal walked (fw-27 (4)); every other run keeps the record's bytes
        verification["measure"] = "walk"
    groups = [fingerprint(side, SERVER_PLUGIN_KINDS) for side in plugin_groups]
    if any(groups):                          # a run without installed server plug-ins keeps the record's bytes
        verification["plugin_groups"] = {"expected": groups[0], "reported": groups[1]}
    verification["accepted"] = bool(d_start <= SETTLED_START_MAX_M and d_requested > more_than_m
                                    and spawn.get("ok") is not False and reported == body.expected
                                    and list(plugins[0]) == list(plugins[1]) and groups[0] == groups[1])
    return verification, (d_foot0 if math.isfinite(d_foot0) else None), true_node, spawn


def start_check(ep: "Episode") -> None:
    from mapnav_eval.episode_end import SpawnFailed
    from mapnav_eval.score import EvalChannel
    spec, report, truth = ep.spec, ep.report, ep.truth
    ep.client = ep.server.client()
    ep.seed = ep.row["public"]["seed"]           # the one value the reset gets and the record keeps (ids.seed)
    ep.channel = EvalChannel(ep.server)
    try:
        ep.client.reset("initial", seed=ep.seed, run_id=spec.run_name)
    except SpawnFailed as told:                  # a tokenless reset's failure is the public one: the full one is the
        raise ep.channel.spawn_failure(told) from None     # truth's (its type, SpawnDrift among them, and message)
    info = ep.channel.info()                     # the full answer (eval_info): the method's info is the public part
    report["loaded_identity"] = info.get("loaded_identity")
    ep.pool.admit(ep.pool_key, report["loaded_identity"])       # a warm server must report what it first loaded
    described = info.get("backend") or {}
    report["backend"] = {k: described.get(k) for k in ("backend", "locomotion", "legged_policy", "policy_sha256")}
    if described.get("weather") is not None:     # the weather the server composed, its exposure as read back (T19)
        report["weather"] = described["weather"]
    verification, ep.d_foot0, _node, spawn = verify_start(described, ep.channel, ep.ready["start"], ep.row,
                                                          ep.nodes_world, ep.body,
                                                          (report["plugins"], info.get("plugins") or []),
                                                          (report.get("plugin_groups") or {},
                                                           info.get("plugin_groups") or {}),
                                                          ep.ready.get("room_zone"))
    if ep.ready.get("room_zone") is not None:   # the scorer's copy: the run's episode and the backend it reported
        from mapnav_eval.score import ROOM_ZONE_FILE
        ep.ready["room_zone"].bound(ep.row["episode_id"], described.get("backend")).save(truth / ROOM_ZONE_FILE)
    (truth / "start_verification.json").write_text(json.dumps({**verification, "spawn": spawn}, indent=2,
                                                              default=str))
    report["start_verification"] = ep.verification = verification
    placement_only = spec.mode == "placement"
    if not verification["accepted"] or placement_only:
        report["status"] = scoring.episode_status(verification_ok=verification["accepted"],
                                                  placement_only=placement_only)
        ep.channel.dump_truth(truth / "trace", episode=ep.row, nodes_world=world_nodes(ep.nodes_world),
                              world_truth=ep.ready.get("world_truth"))
        ep.client.close()
        ep.ended = True
        return
    if ep.no_start_check:                    # U, a map-free or localization-free run: not applicable, never passed
        ep.gate = gates.not_applicable_gate(localization_free=ep.place_free, localizing=ep.localizing)
        (truth / "init_gate.json").write_text(json.dumps(ep.gate, indent=2))
    elif spec.setting != "U":
        ep.gate = gates.k_gate() if spec.setting == "K" else gates.oracle_gate(spec.setting, ep.oracle_channels)
        (truth / "init_gate.json").write_text(json.dumps(ep.gate, indent=2))
