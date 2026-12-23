"""The simulator server: one process owns the backend (Isaac Sim, or the CPU kinematic backend) with its robot body
(``--body``: the Go2, the point carrier, the isolation point robot, or a plug-in's; ``sim.bodies``) and serves the
simulator API (``Sim`` and the extended calls), plus the follower calls (``follow_path``, ``follower_info``;
``sim.followers``), to ONE client at a time over a Unix socket (``SimClient``), so navigation code runs in any Python
env.

    MAPNAV_TOKEN_FD=<fd> python -m mapnav_eval.sim.server --socket /tmp/x.sock \
        --backend isaac [--body point] --area-manifest <root>/C/transplant_manifest.json --runs-root <dir> \
        [--start-table starts.json] [--follower NAME [--follower-params JSON] [--route-primitives]] [--plugin MODULE]

Tokens come through an inherited pipe whose descriptor MAPNAV_TOKEN_FD names (``sim.tokens``: never the environment
or the command line, which the same user can read in /proc; a site's server, started by the remote host, takes them
from MAPNAV_EVAL_TOKEN and MAPNAV_ORACLE_TOKEN of the launch spec):
- the EVAL token unlocks ``eval_*`` (true trajectory, true pose, ``eval_info``: the server's full description of
  itself) and ``shutdown``: the eval side keeps it, a method never gets it; ``info`` without it answers the public
  part only (``sim.public``: no stage, world rung, weather, light, loaded identity, spawn pre-check or plug-in);
- the ORACLE token unlocks ``oracle_*`` (true pose for an enabled oracle channel, e.g. setting K); every
  oracle read is written to the run log. Without an oracle token the oracle methods are disabled.
A failed call's full reply (the error's message, its ``info``, its traceback) goes to a caller with the eval token
and to the server's log (the eval side's: ``launch``), one ``public.ERROR_LOG_PREFIX`` entry each; any other caller
(the method, an oracle row's relay) gets the allow-listed one, ``public.error_reply`` (round 3 T23: no traceback, no
path of the stage, the message only of a public error).
An Isaac server must hold the GPU lock (``sim.gpu.server_lock``, before any backend starts): launch it through
``launch_server(gpu_lock=hold)``; one started while another process holds the lock is refused, naming the holder. A
kinematic server never takes the lock.
"""
from __future__ import annotations

import dataclasses
import json
import os
import socket
import traceback
from pathlib import Path
from typing import Optional


def _refuse(msg: str):
    """A refused configuration: the message on stderr, exit status ``launch.EXIT_SERVER_REFUSED``, so the client
    raises ``SimRefused`` (a configuration error, class C) and never ``SimCrashed`` (class D)."""
    import sys
    from .launch import EXIT_SERVER_REFUSED
    print(msg, file=sys.stderr, flush=True)
    raise SystemExit(EXIT_SERVER_REFUSED)


def _inside(a, b) -> bool:
    """Whether path ``a`` is ``b`` or lies inside it."""
    ra, rb = Path(a).resolve(), Path(b).resolve()
    return ra == rb or rb in ra.parents


def handle(sim, m: str, args: dict, req: dict, eval_token: str, oracle_token: str):
    from . import wire
    from .api import Pose2D
    if m.startswith("eval_") and req.get("eval_token") != eval_token:
        raise PermissionError("eval-side method without the eval token")
    if m.startswith("oracle_") and (not oracle_token or req.get("oracle_token") != oracle_token):
        raise PermissionError("oracle method without an enabled oracle channel")
    if m == "reset":
        iso = sim.session_meta.get("episode_isolation")
        if iso == "process" and sim.session_meta.get("episodes_served", 0) >= 1:
            raise RuntimeError("episode_isolation 'process': one episode per simulator process (owner decision Q13); "
                               "launch a new server for the next episode")
        sim.session_meta["episodes_served"] = sim.session_meta.get("episodes_served", 0) + 1
        st = args["start"]
        start = Pose2D(**st) if isinstance(st, dict) else st
        from ..episode_end import SpawnFailed
        from . import public
        try:
            sim.reset(start, int(args["seed"]), run_id=args.get("run_id"), run_meta=args.get("run_meta"))
        except SpawnFailed as e:              # a reset needs no token: the public failure (the full one: eval_truth)
            raise public.spawn_failed(e) from None
        return {"run_id": sim.run_id, "run_dir": None if sim.run_dir is None else str(sim.run_dir)}
    if m == "capture_views":
        return wire.views_out(sim.capture_views(with_depth=bool(args.get("with_depth", True))))
    if m == "capture_frame":
        return wire.frame_out(sim.capture_frame(args.get("camera_id") or None,
                                                with_depth=bool(args.get("with_depth", True))))
    if m == "capture_frames":
        return [wire.frame_out(f) for f in sim.capture_frames(list(args["camera_ids"]),
                                                              with_depth=bool(args.get("with_depth", True)))]
    if m == "read_channels":
        return [wire.payload_out(p) for p in sim.read_channels([str(c) for c in args["channels"]])]
    if m == "oracle_read_channels":
        return [wire.payload_out(p) for p in sim._oracle_read_channels([str(c) for c in args["channels"]])]
    if m == "turn":
        return sim.turn(float(args["delta_yaw_deg"])).as_dict()
    if m == "turn_to":
        return sim.turn_to(float(args["yaw_odo_deg"])).as_dict()
    if m == "walk":
        return sim.walk(float(args["distance_m"])).as_dict()
    if m == "open_door":
        return sim.open_door().as_dict()
    if m == "follow_segments":
        return wire.segments_out(sim.follow_segments([tuple(s) for s in args["segments"]]))
    if m == "follow_path":
        final = args.get("final_yaw_deg")
        return sim.follow_path([[float(x), float(y)] for x, y in args["waypoints"]],
                               final_yaw_deg=None if final is None else float(final)).as_dict()
    if m == "follower_info":
        return sim.follower_info()
    if m == "odometry":
        return sim.odometry().as_dict()
    if m == "odometry_stream":
        return [o.as_dict() for o in sim.odometry_stream(args.get("since_t"))]
    if m == "camera_rig":
        return {k: {"intrinsics": i.as_dict(), "extrinsics": e.as_dict()} for k, (i, e) in sim.camera_rig().items()}
    if m == "set_walk_capture":
        sim.set_walk_capture(args.get("every_s"), tuple(args.get("camera_ids") or ()) or None)
        return None
    if m == "drain_walk_frames":
        return [wire.frame_out(f) for f in sim.drain_walk_frames()]
    if m == "sim_time":
        return sim.sim_time()
    if m == "run_log":
        return sim.run_log()
    if m == "info":                           # no token: the public part only (sim.public)
        from . import public
        return public.info(sim._eval_info(bool(oracle_token)))
    if m == "eval_info":                      # the eval token (checked above): the full answer
        return sim._eval_info(bool(oracle_token))
    if m == "eval_truth":
        return sim._eval_truth()
    if m == "eval_true_pose":
        return sim._eval_true_pose()
    if m == "oracle_true_pose":
        return sim._oracle_true_pose()
    raise ValueError(f"unknown method {m!r}")


def _log_error(method, full: dict, trace: str) -> None:
    """A failed call's full reply in the server's log (its output: the eval side's log, ``launch``), whoever called:
    a ``public.ERROR_LOG_PREFIX`` line (the method and the reply but its traceback, as JSON), then the whole
    traceback ``trace``."""
    import sys
    from .public import ERROR_LOG_PREFIX
    head = {"method": str(method), **{k: v for k, v in full.items() if k != "trace"}}
    try:
        line = json.dumps(head, sort_keys=True, default=str)
    except (TypeError, ValueError):                          # a reply JSON cannot hold (a circular info): its words
        line = repr(head)
    try:
        print(f"{ERROR_LOG_PREFIX}{line}\n{trace}", file=sys.stderr, flush=True)
    except (OSError, ValueError):                            # a closed log never stops the reply
        pass


def _stop_on_signal(signum, frame):
    """SIGTERM (``ServerHandle.stop`` after a shutdown that did not come, or any kill but SIGKILL): leave through
    ``serve``'s cleanup, exit status 128 + the signal number."""
    raise SystemExit(128 + signum)


def serve(sim, sock_path: str, eval_token: str, oracle_token: str = "", ready_file: str = None) -> None:
    """Serve requests from any number of connections (the method's client, the eval side, an oracle channel), one
    request at a time: the simulator itself is single-threaded and never steps between requests. The socket and the
    ready file are removed however the server ends: a shutdown request, SIGTERM, Ctrl-C or an error."""
    import selectors
    import signal
    from . import public, rpc
    from ..episode_end import EpisodeEnded, SpawnFailed
    signal.signal(signal.SIGTERM, _stop_on_signal)
    if os.path.exists(sock_path):
        os.unlink(sock_path)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sel = selectors.DefaultSelector()
    try:
        srv.bind(sock_path)
        os.chmod(sock_path, 0o600)
        srv.listen(8)
        srv.setblocking(False)      # a connection the selector reported may be gone at the accept: the accept must not wait
        sel.register(srv, selectors.EVENT_READ, None)
        if ready_file:
            Path(ready_file).write_text(json.dumps({"socket": sock_path, "pid": os.getpid()}))
        print(f"MAPNAV_SIM_READY {sock_path}", flush=True)
        running = True
        while running:
            for key, _ in sel.select():
                if key.data is None:                       # a new connection
                    try:
                        conn, _ = srv.accept()
                    except (BlockingIOError, InterruptedError):    # gone since the select: nothing there
                        continue
                    conn.setblocking(True)                 # rpc.recv reads a whole message
                    sel.register(conn, selectors.EVENT_READ, "conn")
                    continue
                conn = key.fileobj
                try:
                    req = rpc.recv(conn)
                except (ConnectionError, OSError, ValueError):
                    sel.unregister(conn)
                    conn.close()
                    continue
                m, args = req.get("method") or "", req.get("args") or {}
                try:
                    if m == "shutdown":
                        if req.get("eval_token") != eval_token:
                            raise PermissionError("shutdown needs the eval token")
                        res, running = "bye", False
                    else:
                        res = handle(sim, m, args, req, eval_token, oracle_token)
                    rpc.send(conn, {"ok": True, "result": res})
                except Exception as e:                     # report to the client, keep serving
                    trace = traceback.format_exc()
                    full = {"ok": False, "error": f"{type(e).__name__}: {e}", "type": type(e).__name__,
                            "end_reason": getattr(e, "end_reason", None), "info": getattr(e, "info", None),
                            "episode_ended": e.as_dict() if isinstance(e, EpisodeEnded) else None,
                            "spawn_failed": e.as_dict() if isinstance(e, SpawnFailed) else None,
                            "trace": trace[-3000:]}
                    _log_error(m, full, trace)             # the eval side's copy: the server's log
                    try:                                   # T23: the full reply only with the eval token
                        rpc.send(conn, full if req.get("eval_token") == eval_token else public.error_reply(e, m))
                    except OSError:
                        pass
                if not running:
                    break
    finally:
        for key in list(sel.get_map().values()):
            try:
                key.fileobj.close()
            except OSError:
                pass
        sel.close()
        srv.close()
        for f in (sock_path, ready_file):
            if f and os.path.exists(f):
                os.unlink(f)


DEFAULT_BACKEND = "isaac"

# What the value of each option of ``build_parser`` is, for a launcher that starts this server on another machine
# (``mapnav_eval.remote``, a remote site):
# - "run_file": a file the caller wrote for this run (the start table, the run config, the simulator configuration,
#   a kinematic world): always copied into the launch's folder, whatever mirror covers it (no site has a copy of a
#   file written for this run);
# - "input_file", "input_tree": a file or folder of the repository or the machine (truth, robots, a stage manifest):
#   the site's copy, checked by sha256 there, or the site's own version, or copied when the site mirrors no folder of it;
# - "output_dir": a folder of the launch, copied back (an output folder inside another keeps its place in it);
# - "plugin": a module found on the folders the launcher checks; "value", "flag": passed on unchanged;
# - "socket", "ready_file": the launcher's own.
# Every option of the parser is here and nothing else (the remote tests check both ways), so a new option is decided
# here before any remote site can start a server that takes it.
OPTION_KINDS = {
    "--socket": "socket", "--ready-file": "ready_file",
    "--backend": "value", "--body": "value", "--body-config": "input_file", "--follower": "value",
    "--follower-params": "value", "--route-primitives": "flag", "--plugin": "plugin",
    "--runs-root": "output_dir", "--config": "run_file", "--start-table": "run_file",
    "--area-manifest": "input_file", "--kinematic-world": "run_file", "--area-frame": "input_file",
    "--spawn-precheck": "input_file", "--spawn-gt-dir": "input_tree", "--no-save-frames": "flag",
    "--run-config": "run_file", "--eval-dir": "output_dir", "--world": "run_file", "--weather": "run_file",
}


def configuration_parser():
    """The parser class of a command whose arguments are a server's configuration (this server's, the remote shim's):
    an argument error is a refused configuration, exit status ``launch.EXIT_SERVER_REFUSED``."""
    from ..exits import RefusingParser

    class ConfigurationParser(RefusingParser):
        """The server's arguments are its configuration: one it does not take is a refused configuration (``_refuse``:
        SimRefused, class C), never a crash, as a ``--plugin`` without a module is (owner, 2026-10-20)."""

        def error(self, message: str):
            _refuse(f"refused: {self.prog}: {message}")
    return ConfigurationParser


def build_parser():
    """The server's argument parser (``OPTION_KINDS`` says what each option's value is). ``--body`` and ``--follower``
    take what the registries hold when it is built: after the ``--plugin`` modules are imported."""
    from . import backends, bodies
    ap = configuration_parser()(prog="python -m mapnav_eval.sim.server")
    ap.add_argument("--socket", required=True)
    ap.add_argument("--backend", choices=backends.names(), default=DEFAULT_BACKEND,
                    help="the simulator backend (mapnav_eval.sim.backends: isaac51, kinematic; isaac = isaac51)")
    ap.add_argument("--body", choices=sorted(bodies.registry()), default=bodies.DEFAULT_SERVER_BODY,
                    help="the robot body (mapnav_eval.sim.bodies): go2 (the Go2), capsule (O73's point carrier: a "
                         "collision-aware point with no robot in the simulator; needs executor.safety_enabled false and "
                         "odom_noise.enabled false), capsule_<shape> (the capsule in a robot's shape; the same), point "
                         "(ignores geometry, to test a plan in isolation; the same), isolation_point (global-planning "
                         "isolation; needs the first), or one a --plugin module registered")
    ap.add_argument("--body-config", default=None,
                    help="the body's config file (capsule: sim/carrier/point-carrier.json by default; capsule_<shape>: "
                         "sim/carrier/bodies/<body>/carrier.json; point: sim/carrier/point.json; isolation_point: "
                         "sim/carrier/isolation-point.json); a body without a config refuses it")
    ap.add_argument("--follower", default=None,
                    help="the follower (mapnav_eval.sim.followers; default harness: the harness executor itself). "
                         "Any other is diagnostic only: a comparison run refuses it")
    ap.add_argument("--follower-params", default=None, help="a JSON object of overrides of the follower's constants")
    ap.add_argument("--route-primitives", action="store_true",
                    help="turn / turn_to / walk / follow_segments go through the follower too (not only follow_path)")
    ap.add_argument("--plugin", action="append", default=[], metavar="MODULE",
                    help="a module that registers followers or bodies when imported (repeatable)")
    ap.add_argument("--runs-root", default=None)
    ap.add_argument("--config", default=None, help="SimConfig JSON (see params.SimConfig.as_dict)")
    ap.add_argument("--start-table", default=None,
                    help="JSON {start_id: {x, y, yaw_deg, z}} in the WORLD frame (truth side)")
    ap.add_argument("--area-manifest", default=None)
    ap.add_argument("--kinematic-world", default=None)
    ap.add_argument("--ready-file", default=None)
    ap.add_argument("--area-frame", default=None,
                    help="EVAL SIDE: the area frame JSON (frame_carla + carla_to_isaac[, margin_m], or the band "
                         "classes file data/truth/<area>/gt_graph/band_20m/band_20m_classes.json, whose frame is derived "
                         "from its grid: provenance.parse_area_frame): the episode ends out_of_area once the TRUE "
                         "position is more than 20 m past it. Never given to a method")
    ap.add_argument("--spawn-precheck", default=None,
                    help="a spawn pre-check file (mapnav_eval.spawn_precheck): a SpawnFailed on a start it passed is "
                         "raised as SpawnDrift (the stage or the spawn code changed: the batch stops)")
    ap.add_argument("--spawn-gt-dir", default=None,
                    help="data/truth/<area>/gt_graph: the legal-ground mask of the spawn height map (EVAL SIDE "
                         "input); a folder without its classes raster is refused (without the option: no mask)")
    ap.add_argument("--no-save-frames", action="store_true",
                    help="do not save the frames under --runs-root (default: saved, for diagnostics; a runner that "
                         "keeps its own copies turns it off). The run logs and run.json are still written")
    ap.add_argument("--run-config", default=None,
                    help="run_config.RunConfig JSON: purpose, split, episode isolation, camera, episode caps")
    ap.add_argument("--world", default=None,
                    help="a world rung (mapnav.world/1, mapnav_eval.sim.world): layers and timed events over the "
                         "area's stage (the world_events flag), or a whole pinned stage loaded as the run's own (its "
                         "--area-manifest; the world_stages flag). Without it: W0, the area as "
                         "mapped")
    ap.add_argument("--weather", default=None,
                    help="a weather rung (mapnav.weather/2, mapnav_eval.sim.weather): a condition of the conditions "
                         "catalogue it names, composed in the session layer with the values drawn for the run (Isaac "
                         "bodies only; its files are checked by sha256 again here). Without it: today's light, nothing "
                         "composed")
    ap.add_argument("--eval-dir", default=None,
                    help="EVAL SIDE: the harness's eval-only files of each run (<eval-dir>/<run_id>/"
                         "executor.jsonl, run_full.json: the full run record); required for a comparison run, never "
                         "inside --runs-root")
    return ap


def check_capabilities(backend_spec, body: str, follower, world: Optional[str], rig=None):
    """What the run needs of its (backend, body) flags (``sim.backends``): a non-default follower needs
    ``followers``, a world rung's layers and events ``world_events``, its stage (P26 part B) ``world_stages``, its
    doors block ``world_doors`` (``world.capability_needs``), the rig's sensors their ``sensor_kinds``
    (``sensors.kinds_needed``). Returns the rung of ``world`` (None without one); ``SimRefusal`` before any backend
    starts otherwise."""
    if rig is not None:
        from .sensors import kinds_needed
        backend_spec.require({"sensor_kinds": sorted(kinds_needed(rig.sensors))}, why=f"the rig {rig.name!r}",
                             body=body)
    if not follower.is_default:
        backend_spec.require({"followers": True}, why=f"follower {follower.name!r}", body=body)
    if not world:
        return None
    from .capabilities import SimRefusal
    from .world import capability_needs, load as load_world
    try:
        rung = load_world(world)
        for needs, why in capability_needs(rung):      # its stage, its layers and events, its doors
            backend_spec.require(needs, why=why, body=body)
    except SimRefusal as e:
        raise SimRefusal(e.code, f"--world {world}: {e.problem}", e.fix) from e
    return rung


def weather_not_composed(backend, rung, body: str) -> Optional[str]:
    """Why a built backend did not compose the weather rung ``rung`` (its ``describe()["weather"]["sha256"]`` is not
    the rung's), or None: a body whose builder does not pass the rung on (``sim.bodies.weather_kwargs``) would run
    under today's light with the condition's name."""
    composed = (backend.describe().get("weather") or {}).get("sha256")
    if composed == rung.sha256:
        return None
    return (f"body {body!r} built a backend that reports the weather {composed}, not the rung's {rung.sha256[:12]} "
            "(its builder does not pass the rung on: sim.bodies.weather_kwargs)")


# The plug-in groups the server's own registries take (``build_parser`` installs them): read from the server's path,
# which for an Isaac server is the Isaac env, not the runner's venv that report.json's ``plugin_groups`` describes.
SERVER_PLUGIN_KINDS = ("bodies", "followers", "sim_backends", "sensor_kinds")


def server_plugin_groups() -> dict:
    """{group: [plug-in]} of ``SERVER_PLUGIN_KINDS`` with at least one entry point on this process's path
    (``mapnav_eval.extensions.describe``), as the full run record (``run_full.json``, eval side) records them
    (``session.plugin_groups``)."""
    from ..extensions import describe
    return {group: found for group, found in describe(kinds=SERVER_PLUGIN_KINDS).items() if found}


def main(argv=None):
    import sys
    from . import backends, bodies, followers
    from ..extensions import PluginError as ExtensionError
    from .capabilities import SimRefusal
    from .plugins import PluginError, from_argv, load as load_plugins
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        plugins = load_plugins(from_argv(argv))
    except PluginError as e:
        _refuse(f"refused: --plugin {e}")
    try:
        ap = build_parser()                       # the registries install their entry-point plug-ins here
    except ExtensionError as e:
        _refuse(f"refused: {e}")
    a = ap.parse_args(argv)
    backend_spec = backends.get(a.backend)
    from .tokens import TokenPipeError, read_tokens
    try:
        token, oracle_token = read_tokens(os.environ)      # the inherited pipe (launch_server), or a site's spec
    except TokenPipeError as e:
        _refuse(f"refused: {e}")
    if not token:
        print("no eval token was passed: eval-side methods are disabled", flush=True)
        token = os.urandom(16).hex() + "-unset"
    from .api import Pose2D
    from .followers.sim import FollowerSim
    from .params import SimConfig
    config_file = json.loads(Path(a.config).read_text()) if a.config else {}
    try:
        cfg = SimConfig.from_dict(config_file)
    except (ValueError, TypeError) as e:                 # a malformed rig, an unknown key: before the backend
        _refuse(f"refused: invalid --config {a.config}: {e}")
    run_config, session = None, {"server_pid": os.getpid(), "episode_isolation": None, "episodes_served": 0}
    if a.run_config:
        from ..run_config import RunConfig
        try:
            run_config = RunConfig.from_dict(json.loads(Path(a.run_config).read_text()))   # validates
        except (ValueError, TypeError, KeyError) as e:
            _refuse(f"refused: invalid run config {a.run_config}: {type(e).__name__}: {e}")
        # the run config's rig; a --config file that names a rig must name the same one (refused before the backend)
        if not config_file.get("rig"):
            cfg = dataclasses.replace(cfg, rig=run_config.camera_rig())
        elif cfg.rig.sha256 != run_config.rig_sha256:
            _refuse(f"refused: the --config file's rig ({cfg.rig.name}) is not the run config's "
                    f"({run_config.rig['name']}): rig_sha256 {cfg.rig.sha256} != {run_config.rig_sha256}")
        session["episode_isolation"] = run_config.episode_isolation
    starts = {}
    if a.start_table:
        starts = {k: Pose2D(float(v["x"]), float(v["y"]), float(v["yaw_deg"]),
                            None if v.get("z") is None else float(v["z"]))
                  for k, v in json.loads(Path(a.start_table).read_text()).items()}
    from .params import stop_camera_problems
    probs = stop_camera_problems(cfg)
    if probs:
        _refuse("refused: " + "; ".join(probs))
    if a.spawn_gt_dir:
        from ..score.compliance import has_gt_raster
        if not has_gt_raster(a.spawn_gt_dir):
            _refuse(f"refused: --spawn-gt-dir {a.spawn_gt_dir} has no classes raster (walkable_classes.png and the "
                    "raster section of its gt_graph.json): give it only for an area that has one")
    area_frame = None                                  # every refusal comes BEFORE the backend (the Isaac start)
    if a.area_frame:
        from ..provenance import AreaFrameError, area_rule_identity, parse_area_frame
        try:
            parse_area_frame(a.area_frame)             # THE parser: frame_carla, or the classes file's grid
            ident = area_rule_identity(a.area_frame)
        except AreaFrameError as e:
            _refuse(f"refused: --area-frame: {e}")
        area_frame = json.loads(Path(a.area_frame).read_text())
        area_frame = {**area_frame, "margin_m": ident["margin_m"], "identity": ident["area_rule_sha256"]}
    if run_config is not None and run_config.purpose == "comparison":
        if area_frame is None:
            _refuse("refused: a comparison run enforces the out-of-area rule; give the eval-side --area-frame")
        if area_frame["identity"] != run_config.area_rule_sha256:
            _refuse("refused: --area-frame is not the run config's out-of-area rule (area_rule_sha256)")
        if not a.eval_dir:
            _refuse("refused: a comparison run writes the harness's eval-only files (executor.jsonl) to the eval side: "
                    "give --eval-dir")
        if a.runs_root and _inside(a.eval_dir, a.runs_root):
            _refuse("refused: --eval-dir lies inside --runs-root, the run folder the method side may read")
    try:
        follower = followers.FollowerConfig.from_args(a.follower, a.follower_params, a.route_primitives)
        followers.check(follower, cfg.executor)
    except (ValueError, KeyError, TypeError) as e:
        _refuse(f"refused: follower: {e}")
    if run_config is not None and run_config.purpose == "comparison" and not follower.is_default:
        _refuse("refused: a comparison run uses the harness executor as its lower layer (owner decision 2026-10-19: "
                f"other followers are diagnostic only); follower {follower.name!r} is for diagnostic runs only")
    body = bodies.get(a.body)
    try:
        rung = check_capabilities(backend_spec, body.name, follower, a.world, rig=cfg.rig)
    except SimRefusal as e:
        _refuse(f"refused: {e}")
    if rung is not None:
        session["world"] = {"rung": rung.rung, "sha256": rung.sha256}
        if rung.stage is not None:            # the rung's stage is the run's: its manifest must be the pinned one
            from .world import stage_manifest_problem
            why = stage_manifest_problem(rung, a.area_manifest)
            if why:
                _refuse(f"refused: --world {a.world}: {why}")
            session["world"]["stage"] = {"scene": rung.stage.scene, "stage_sha256": rung.stage.stage_sha256}
    weather = None
    if a.weather:                             # a run's condition (sim.weather): checked before any backend starts
        from .weather import WeatherRefused, load_rung
        if backend_spec.family != "isaac":
            _refuse(f"refused: --weather {a.weather}: a weather condition is composed on an Isaac stage, and the "
                    f"{backend_spec.name} backend has none")
        try:
            weather = load_rung(a.weather)
        except WeatherRefused as e:
            _refuse(f"refused: --weather {a.weather}: {e}")
        if run_config is not None and run_config.purpose == "comparison":   # its catalogue must be a pinned release
            from .. import paths as eval_paths
            from .weather import pinned_catalogues, unpinned_words
            try:
                why = unpinned_words(weather.catalogue_sha256, weather.document["catalogue"]["folder"],
                                     pinned_catalogues(eval_paths.REPO))
            except (OSError, ValueError) as e:
                why = f"the repository's conditions pin cannot be read ({e})"
            if why:
                _refuse(f"refused: --weather {a.weather}: {why}")
        session["weather"] = {"condition": weather.condition, "sha256": weather.sha256}
    try:
        body_config = bodies.load_body_config(body, a.body_config)
    except ValueError as e:
        _refuse(f"refused: {e}")
    if backend_spec.family == "isaac" and a.area_manifest:     # a BIM stage whose obstacles do not collide (fw-26)
        from .. import paths as eval_paths
        from ..scenes.bim import run_refusal
        why = run_refusal(a.area_manifest, eval_paths.REPO)
        if why:
            _refuse(f"refused: {why}")
    request = bodies.BodyRequest(backend=backend_spec.family, sim_config=cfg, config=body_config,
                                 area_manifest=a.area_manifest, kinematic_world=a.kinematic_world, eval_dir=a.eval_dir,
                                 weather=weather, barriers=None if rung is None else rung.barriers)
    wrong = bodies.request_problems(body, request)
    if wrong:
        _refuse(f"refused: body {body.name!r}: " + "; ".join(wrong))
    session["body"] = body.record(request)
    session["backend"] = backend_spec.record(body.name)
    if plugins:
        session["plugins"] = plugins
    installed = server_plugin_groups()
    if installed:                                      # a server with no installed plug-ins keeps the record's bytes
        session["plugin_groups"] = installed
    from .gpu import GpuBusy, server_lock
    try:                                               # the last check: the GPU lock, held for the process's life
        session["gpu"] = server_lock(backend_spec.family, info={"what": f"simulator server (body {body.name})"})
    except GpuBusy as e:
        _refuse(f"refused: {e}")
    print("MAPNAV_SIM " + json.dumps({"body": session["body"], "follower": follower.as_dict(), "gpu": session["gpu"],
                                      "plugins": plugins}, sort_keys=True), flush=True)
    from .run_lights import RunLightsRefused
    from .weather import WeatherRefused
    try:                                     # a stage the run's lights or weather refuse: a refusal, never a crash
        backend = bodies.build(body, request)
    except (WeatherRefused, RunLightsRefused) as e:
        _refuse(f"refused: --area-manifest {a.area_manifest}: {e}" if weather is None
                else f"refused: --weather {a.weather}: {e}")
    if weather is not None:
        why = weather_not_composed(backend, weather, body.name)
        if why:                                  # a body that did not pass the rung on: refused, never today's light
            backend.close()
            _refuse(f"refused: --weather {a.weather}: {why}")
    if backend_spec.family == "isaac" and a.area_manifest:     # a pinned BIM stage: the one loaded must be the pin's
        from .. import paths as eval_paths
        from ..scenes.bim import pinned_identity
        from .world import loaded_stage_problem
        pin = pinned_identity(a.area_manifest, eval_paths.REPO)
        why = None if pin is None else loaded_stage_problem(backend, f"bim:{pin[0]}", pin[1])
        if why:
            backend.close()
            _refuse(f"refused: --area-manifest {a.area_manifest}: {why}")
    if rung is not None and not rung.is_base:       # W0 runs the area as loaded: nothing to wrap
        from .world import WorldDriver
        try:
            backend = WorldDriver(backend, rung)
        except SimRefusal as e:
            backend.close()
            _refuse(f"refused: --world {a.world}: {e}")
    legal, legal_src = (None, None)
    if a.spawn_gt_dir:
        from .spawn import legal_from_gt
        legal, legal_src = legal_from_gt(a.spawn_gt_dir)
    precheck = None
    if a.spawn_precheck:
        from ..spawn_precheck import load as _load_precheck
        precheck = _load_precheck(a.spawn_precheck)
    sim = FollowerSim(backend, cfg, start_table=starts, runs_root=a.runs_root, save_frames=not a.no_save_frames,
                      area_frame=area_frame,
                      spawn_legal=legal, spawn_legal_source=legal_src, spawn_precheck=precheck,
                      run_config=run_config, session_meta=session, eval_dir=a.eval_dir, follower=follower)
    try:
        serve(sim, a.socket, token, oracle_token, a.ready_file)
    finally:
        sim.close()


if __name__ == "__main__":
    main()
