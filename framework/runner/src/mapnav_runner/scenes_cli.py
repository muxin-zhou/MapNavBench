"""``./mapnav scenes``: scenes by name (``mapnav_eval.scenes``) with this machine's facts from the machine profile,
and the runner's GPU lock around what runs Isaac. Free: no model. A NavVerse scene whose export is stale (or forced)
and every probe use the GPU; the rest is CPU, disk and, for fetch, the network.

    scenes list [--source SOURCE] [--json] [-v]              every scene: ready, or what it needs
    scenes check NAME... [--json]                             exit 1 unless every named scene is ready
    scenes fetch carla [--area A ...]                         the CARLA transfer bundle from HF (token: HF_TOKEN)
    scenes fetch navverse [-- ARGS]                           NavVerse's release by NavVerse's downloader (~310 GB)
    scenes fetch navverse-exports                             the pinned NavVerse export bundle from HF
    scenes fetch grscenes                                     not built: says what to get and where to unpack it
    scenes fetch vcplus                                       not built: says where the city and the overlays come from
    scenes fetch isaac_envs [--scene ID ...]                  the pinned Isaac Sim environments from NVIDIA's server
    scenes prepare NAME... | --all SOURCE [--force] [--keep-going] [--wait-gpu [S]]
    scenes probe NAME [--start x,y,z|auto,yaw_deg ...] [--starts K] [--auto-z] [--walk M] [--frames] [--scan M]
                 [--feet L,W] [--body L,W] [--weather COND[,elevation=..,azimuth=..,strength=..,sky=ID]]
                 [--out DIR] [--wait-gpu [S]]
    scenes pack --out DIR [ID ...]                            the prepared NavVerse exports as a transfer bundle
    scenes unpack DIR                                         a NavVerse export bundle into the store

Every subcommand takes ``--machine PROFILE``. A request that needs a profile key this machine's profile does not set
(or the HF token, from ``HF_TOKEN`` only) is refused with exit status 2 before anything starts, naming what is
missing; nothing is looked up anywhere else. A held GPU lock refuses at once (exit status 75) unless ``--wait-gpu``
waits for it (no value: as long as it takes).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Callable, List, Optional

from .exits import EXIT_BUSY, EXIT_FAILED, EXIT_OK, EXIT_REFUSED, say_refused
from .gpu import GpuBusy, whole_gpu
from .machine import HF_TOKEN_ENV, Machine, default_profile
from .paths import REPO

def _text(value) -> Optional[str]:
    return None if value is None else str(value)


def episode_starts(area: str) -> List[dict]:
    """The ``start`` (x, y, z, yaw_deg) of each of an area's episode rows, in file order, read by the runner's truth
    reader (``truth.read_episodes``: for a BIM area, only the episode file its manifest pins, checked and not stale,
    ``bim_areas.truth_files``), in the area store of this command's machine profile (``areas.use_machine``). The
    harness's ``SceneEnv.episode_starts``: a BIM floor's probe starts (``mapnav_eval.scenes.bim.labelled_starts``).
    Truth: nothing here prints them. An area the reader refuses is refused, with its reason."""
    from mapnav_eval.scenes import SceneError
    from . import truth
    from .areas import AreaRefused
    try:
        rows = truth.read_episodes(area)
    except (AreaRefused, ValueError) as exc:
        raise SceneError(f"the episodes of {area}: {exc}") from None
    return [{k: r["start"].get(k) for k in ("x", "y", "z", "yaw_deg")} for r in rows]


def scene_env(machine: Machine):
    """The harness's ``SceneEnv`` for this machine: the store, NavVerse's, GRScenes', MapLadder's VC+ overlays' and
    the Isaac Sim environments' paths, the Isaac Python and the Go2 asset from the machine profile, this repository,
    the HF token from ``HF_TOKEN``, and the runner's reader of an area's episode starts (``episode_starts``)."""
    from mapnav_eval.scenes import SceneEnv
    nv, gr, vc, ie = machine.navverse, machine.grscenes, machine.vcplus, machine.isaac_envs
    return SceneEnv(store=machine.scene_store_dir(), repo=REPO, navverse_data=nv.get("data"),
                    navverse_repo=nv.get("repo"), navverse_python=_text(nv.get("python")),
                    usd_python=_text(nv.get("usd_python")), isaac_python=_text(machine.isaac_python),
                    go2_usd=machine.go2_usd, hf_token=machine.hf_token(), grscenes_data=gr.get("data"),
                    grscenes_usd_python=_text(gr.get("usd_python")), vcplus_overlays=vc.get("overlays"),
                    vcplus_usd_python=_text(vc.get("usd_python")), isaac_envs_data=ie.get("data"),
                    isaac_envs_usd_python=_text(ie.get("usd_python")), episode_starts=episode_starts)


def gpu_hold(machine: Machine, wait_s: Optional[float] = 0.0, log: Callable[[str], None] = print):
    """The GPU hold the harness runs Isaac under: the runner's lock on every GPU slot of this machine (``whole_gpu``;
    ``wait_s`` 0: refuse at once when held; None: wait as long as it takes)."""
    return lambda info: whole_gpu(machine.lock_path(), info, slots=machine.gpu_slots, wait_s=wait_s, log=log)


def _names_of(args, source: str) -> bool:
    names = list(getattr(args, "names", None) or []) + ([args.name] if getattr(args, "name", None) else [])
    return getattr(args, "all", None) == source or any(str(n).startswith(f"{source}:") for n in names)


def missing(args, machine: Machine) -> List[str]:
    """What the request needs from this machine and does not get, one line per kind (empty: nothing)."""
    nv, gr, vc, ie, need, out = machine.navverse, machine.grscenes, machine.vcplus, machine.isaac_envs, [], []
    if args.scenes_command == "fetch":
        if args.source == "navverse":
            need += [("navverse.data", nv.get("data")), ("navverse.repo", nv.get("repo")),
                     ("navverse.python", nv.get("python"))]
        elif args.source == "isaac_envs":
            need += [("isaac_envs.data", ie.get("data"))]           # NVIDIA's server is public: no token
        elif args.source not in ("grscenes", "vcplus") and not machine.hf_token():
            out.append(f"the HF token of the private scene dataset is not in the {HF_TOKEN_ENV} environment variable")
    if args.scenes_command in ("prepare", "probe") and _names_of(args, "navverse"):
        need += [("navverse.data", nv.get("data")),
                 ("navverse.usd_python or navverse.python", nv.get("usd_python") or nv.get("python"))]
    if args.scenes_command in ("prepare", "probe") and _names_of(args, "grscenes"):
        need += [("grscenes.data", gr.get("data")), ("grscenes.usd_python", gr.get("usd_python"))]
    if args.scenes_command in ("prepare", "probe") and _names_of(args, "vcplus"):
        need += [("navverse.data", nv.get("data")), ("vcplus.overlays", vc.get("overlays")),
                 ("vcplus.usd_python", vc.get("usd_python"))]
    if args.scenes_command in ("prepare", "probe") and _names_of(args, "isaac_envs"):
        need += [("isaac_envs.data", ie.get("data")), ("isaac_envs.usd_python", ie.get("usd_python"))]
    if args.scenes_command == "probe":
        need += [("isaac_python", machine.isaac_python), ("go2_usd", machine.go2_usd)]
    keys = list(dict.fromkeys(key for key, value in need if not value))     # each once (navverse.data: two sources)
    if keys:
        out.append(f"the machine profile ({machine.profile or f'{default_profile()}, absent'}) does not set "
                   + ", ".join(keys))
    return out


def _source(name: Optional[str]) -> Optional[str]:
    """A scene source the harness knows (its built-in sources and those a plug-in registered), or None for none."""
    import mapnav_eval.scenes as sc
    if name is not None and name not in sc.sources():
        raise sc.SceneError(f"unknown scene source {name!r} (sources: {', '.join(sorted(sc.sources()))})")
    return name


def _row(s) -> str:
    flag = "ready" if s.state == "ready" else s.state.upper()
    return f"{s.name:34s} {flag:14s} {s.kind}" + "".join(f"\n{'':34s}   - {p}" for p in s.problems)


def _list(args, env, hold, machine) -> int:
    import mapnav_eval.scenes as sc
    rows = sc.list_scenes(env, _source(args.source))
    if args.json:
        print(json.dumps([r.as_dict() for r in rows], indent=1))
        return EXIT_OK
    print(f"scene store: {env.store}")
    for r in rows:
        print(_row(r) if (args.verbose or r.state == "ready" or r.source == "carla")
              else f"{r.name:34s} {r.state.upper():14s} {r.kind}")
    for name in ([args.source] if args.source else list(sc.sources())):
        source = sc.sources()[name]
        if not any(r.source == name for r in rows) and callable(getattr(source, "catalog_problems", None)):
            for why in source.catalog_problems(env):
                print(f"{name}: no scenes listed: {why}")
    counts = {}
    for r in rows:
        counts[r.state] = counts.get(r.state, 0) + 1
    print(f"{len(rows)} scenes: " + ", ".join(f"{v} {k}" for k, v in sorted(counts.items())))
    return EXIT_OK


def _check(args, env, hold, machine) -> int:
    import mapnav_eval.scenes as sc
    bad = 0
    for name in args.names:
        s = sc.get(name, env)
        bad += s.state != "ready"
        print(json.dumps(s.as_dict(), indent=1) if args.json else _row(s))
    return EXIT_OK if not bad else EXIT_FAILED


def _fetch(args, env, hold, machine) -> int:
    import mapnav_eval.scenes as sc
    if args.source == "carla":
        print(json.dumps(sc.fetch("carla", env, areas=args.area or None), indent=1))
        return EXIT_OK
    if args.source == "navverse-exports":
        print(json.dumps(sc.navverse.pull(env), indent=1))
        return EXIT_OK
    if args.source in ("grscenes", "vcplus"):
        print(json.dumps(sc.fetch(args.source, env), indent=1))         # refused: not built (its message says why)
        return EXIT_OK
    if args.source == "isaac_envs":
        print(json.dumps(sc.fetch("isaac_envs", env, scene_ids=args.scene or None), indent=1))
        return EXIT_OK
    extra = args.extra[1:] if args.extra[:1] == ["--"] else args.extra
    res = sc.fetch("navverse", env, extra_args=extra)
    print(json.dumps(res, indent=1))
    return EXIT_OK if res["downloader_exit"] == 0 else EXIT_FAILED     # its own status is in the printed record


def _prepare(args, env, hold, machine) -> int:
    import mapnav_eval.scenes as sc
    names = list(args.names)
    if args.all:
        names += [s.name for s in sc.list_scenes(env, _source(args.all))]
    if not names:
        raise sc.SceneError("name the scenes to prepare, or give --all SOURCE")
    failed, prepared = [], 0
    for name in names:
        try:
            print(f"{name}: {sc.prepare(name, env, force=args.force, gpu_hold=hold)}")
            prepared += 1
        except sc.SceneError as exc:
            failed.append(name)
            print(f"{name}: refused: {exc}", file=sys.stderr)
            if not args.keep_going:
                break
    if failed:
        print(f"{len(failed)} of {len(names)} refused: {', '.join(failed)}", file=sys.stderr)
    # nothing prepared: refused (2); some prepared and some refused: done, and it failed (1)
    return EXIT_OK if not failed else (EXIT_FAILED if prepared else EXIT_REFUSED)


GIVEN_START = "given"                  # a start named on the command line (--start)
STANCE_CHECKS = ("base_ok", "tilt_ok", "surface_ok", "overlap_ok")     # the spawn's stance checks (sim.spawn.verify)


def start_line(k: int, row: dict) -> dict:
    """What the operator's terminal shows of one probed start (``probe.json``'s row ``k``): its index and kind,
    whether the robot stood (the stance checks that failed, by name), the error, the walk's ending, commanded and
    walked distance, and whether the views differ. An episode start is truth (``mapnav_eval.scenes.EPISODE_START``:
    a BIM floor's, CARLA's, NavVerse's): its pose, its spawn height, the robot's true poses and the error's words (an
    exception may name a position) stay in ``probe.json`` and ``probe.log`` on the evaluation side, and the line names
    the error's class only. A start typed with ``--start`` (``GIVEN_START``) or a room point (manifest data) is echoed
    with its spawn height. The pictures' measure (``mapnav_eval.scenes.probe``: ``dark`` and each view's
    ``brightness``, and the same of the pictures saved where the robot did not stand, ``failed_dark`` and
    ``failed_brightness``) is shown for every kind, an episode start's too (a brightness is not a position), when the
    row holds it."""
    from mapnav_eval.scenes import EPISODE_START
    kind = row.get("kind") or EPISODE_START                      # no kind: never shown, as an episode start
    checks = row.get("spawn_checks") or {}
    failed = [c for c in STANCE_CHECKS if checks.get(c) is False]
    error = row.get("error")
    w = row.get("walk") or {}
    line = {"index": k, "kind": kind}
    if kind != EPISODE_START:
        line.update(start=row.get("start"), spawn_z=row.get("spawn_z"))
    line.update(stood=error is None or (bool(checks) and not failed and all(checks.get(c) for c in STANCE_CHECKS)),
                stance_failed=failed,
                error=(error if kind != EPISODE_START or error is None else error.split(":", 1)[0]),
                walk=w.get("ending"), commanded_m=w.get("commanded_m"), walked_m=row.get("true_walked_m"),
                views_distinct=row.get("views_distinct"))
    for key in ("dark", "brightness", "failed_dark", "failed_brightness"):
        if key in row:
            line[key] = row[key]
    return line


def start_dark(row: dict) -> Optional[bool]:
    """Whether a probed start's pictures are dark: its views' ``dark``, else (it never stood) its failed pictures'
    ``failed_dark``; None when neither was measured."""
    return row.get("dark") if "dark" in row else row.get("failed_dark")


def dark_words(rows: List[dict]) -> str:
    """How many probed starts are dark, for the probe's last line (``start_dark``)."""
    dark = sum(1 for r in rows if start_dark(r) is True)
    unmeasured = sum(1 for r in rows if start_dark(r) is None)
    return f"{dark} of {len(rows)} probed starts dark" + (f" ({unmeasured} without pictures)" if unmeasured else "")


def _probe(args, env, hold, machine) -> int:
    import mapnav_eval.scenes as sc
    starts = []
    for s in args.start or []:
        try:
            x, y, z, yaw = s.split(",")
            starts.append((float(x), float(y), None if z == "auto" else float(z), float(yaw)))
        except ValueError:
            raise sc.SceneError(f"--start takes x,y,z|auto,yaw_deg, not {s!r}") from None
    kinds = [GIVEN_START] * len(starts)
    if not starts:
        labelled = sc.labelled_starts(args.name, env, args.starts)
        starts = [(x, y, None if args.auto_z else z, yaw) for (x, y, z, yaw), _ in labelled]
        kinds = [kind for _, kind in labelled]
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(args.out) if args.out else machine.experiments / "scene-probe" / f"{args.name.replace(':', '_')}-{stamp}"
    weather_file = probe_weather(args.weather, machine, out) if args.weather else None
    rep = sc.run_probe(args.name, starts, out, env, gpu_hold=hold, walk_m=args.walk, frames=args.frames,
                       scan_m=args.scan, feet_m=args.feet or sc.GO2_FEET_M, body_m=args.body or sc.GO2_BODY_M,
                       kinds=kinds, **({} if weather_file is None else {"weather": weather_file}))
    for k, r in enumerate(rep["starts"]):
        print(json.dumps(start_line(k, r)))
    print(f"loaded in {rep['load_s']} s; {dark_words(rep.get('starts') or [])}; report {out / 'probe.json'}")
    return EXIT_OK


def probe_weather(text: str, machine, out: Path) -> Path:
    """The probe's ``--weather COND[,elevation=..,azimuth=..,strength=..,sky=ID,lamp=on|off,exposure=comparable]`` as
    a weather rung file in the report folder (``out/weather.json``), made as a diagnostic run's (``episode.run_weather``:
    a rung of the weather axis, this machine's conditions catalogue, pinned or not, each value not given its default);
    ``SceneError`` for one refused, before the probe starts."""
    import mapnav_eval.scenes as sc
    from mapnav_eval.sim.weather import WeatherRung, write_rung
    from .episode import run_weather
    try:
        made = run_weather(text, machine, "isaac")
    except ValueError as exc:
        raise sc.SceneError(f"refused: {exc}") from None
    out.mkdir(parents=True, exist_ok=True)
    return write_rung(WeatherRung(made["rung"]), out / "weather.json")


def _pack(args, env, hold, machine) -> int:
    import mapnav_eval.scenes as sc
    ids = [n.split(":", 1)[1] if n.startswith("navverse:") else n for n in args.names]
    print(json.dumps(sc.navverse.pack(env, Path(args.out), ids or None), indent=1))
    return EXIT_OK


def _unpack(args, env, hold, machine) -> int:
    import mapnav_eval.scenes as sc
    print(json.dumps(sc.navverse.unpack(env, Path(args.bundle)), indent=1))
    return EXIT_OK


COMMANDS = {"list": _list, "check": _check, "fetch": _fetch, "prepare": _prepare, "probe": _probe, "pack": _pack,
            "unpack": _unpack}


def _pair(text: str) -> tuple:
    try:
        values = tuple(float(v) for v in text.split(","))
    except ValueError:
        values = ()
    if len(values) != 2:
        raise argparse.ArgumentTypeError(f"give length,width in m, not {text!r}")
    return values


def add_parser(sub) -> argparse.ArgumentParser:
    """``scenes`` and its subcommands on the runner's subparsers (each subcommand takes ``--machine``)."""
    from mapnav_eval.scenes import GO2_BODY_M, GO2_FEET_M
    parser = sub.add_parser("scenes", help="scenes by name: the CARLA areas, NavVerse's and GRScenes' scenes, "
                                           "the Isaac Sim environments")
    ss = parser.add_subparsers(dest="scenes_command", required=True)

    def command(name: str, text: str, gpu: bool = False, within=ss) -> argparse.ArgumentParser:
        q = within.add_parser(name, help=text)
        q.add_argument("--machine")
        if gpu:
            q.add_argument("--wait-gpu", nargs="?", type=float, const=-1.0, default=0.0, metavar="SECONDS",
                           help="wait for a held GPU lock (no value: as long as it takes; default: refuse at once)")
        return q

    q = command("list", "every scene: ready, or what it needs")
    q.add_argument("--source", metavar="SOURCE", help="one scene source (default: every source)")
    q.add_argument("--json", action="store_true")
    q.add_argument("-v", "--verbose", action="store_true", help="the reasons for every scene that is not ready")
    q = command("check", "whether the named scenes are ready, and why not (exit 1 when one is not)")
    q.add_argument("names", nargs="+")
    q.add_argument("--json", action="store_true")
    fs = ss.add_parser("fetch", help="get a source's data from where its owner keeps it").add_subparsers(
        dest="source", required=True)
    q = command("carla", "the CARLA transfer bundle from HF (the token: HF_TOKEN)", within=fs)
    q.add_argument("--area", nargs="+", help="only these areas (default: all)")
    q = command("navverse", "NavVerse's release by NavVerse's own downloader, in its env (about 310 GB)", within=fs)
    q.add_argument("extra", nargs=argparse.REMAINDER, help="after --: passed to NavVerse's downloader")
    command("navverse-exports", "the pinned NavVerse export bundle from HF (prepare then checks each scene)",
            within=fs)
    command("grscenes", "GRScenes-100's release: not built (says what to get and where to unpack it)", within=fs)
    command("vcplus", "a VC+ area's inputs: not built (says where NavVerse's city and MapLadder's overlays come "
                      "from)", within=fs)
    q = command("isaac_envs", "the pinned Isaac Sim 5.1 environments' files from NVIDIA's public asset server",
                within=fs)
    q.add_argument("--scene", nargs="+", help="only these scenes' files, by id (default: every pinned scene)")
    q = command("prepare", "make the scenes' manifests from the fetched data (each source's own code)", gpu=True)
    q.add_argument("names", nargs="*")
    q.add_argument("--all", metavar="SOURCE", help="every scene of a source")
    q.add_argument("--force", action="store_true", help="rebuild (navverse, on the GPU), re-check every byte (carla) "
                   "or make the stage's layer again (grscenes, vcplus)")
    q.add_argument("--keep-going", action="store_true", help="go on after a refused scene")
    q = command("probe", "the Go2 in a ready scene through the harness (Isaac, GPU): spawn, views, a walk", gpu=True)
    q.add_argument("name")
    q.add_argument("--start", action="append", help="x,y,z|auto,yaw_deg (default: the scene's episode starts; a BIM "
                   "floor's, then its room points)")
    q.add_argument("--starts", type=int, default=3, help="how many of the scene's starts (default 3)")
    q.add_argument("--auto-z", action="store_true", help="let the harness's spawn rule choose the height")
    q.add_argument("--walk", type=float, default=2.0, help="the straight walk at each start, m (default 2.0)")
    q.add_argument("--frames", action="store_true", help="save the camera pictures")
    q.add_argument("--scan", type=float, default=0.0, help="the floor around each start on a 5 cm grid of this "
                   "half-width (m): heights, what they belong to, a picture")
    q.add_argument("--feet", type=_pair, help="the feet rectangle the scan reports, length,width in m (default "
                   f"{GO2_FEET_M[0]},{GO2_FEET_M[1]}, the Go2's)")
    q.add_argument("--body", type=_pair, help="the body outline on the scan picture, length,width in m (default "
                   f"{GO2_BODY_M[0]},{GO2_BODY_M[1]}, the Go2's)")
    q.add_argument("--weather", metavar="COND[,KEY=V]", help="compose a weather condition of the machine's conditions "
                   "catalogue (mapnav_eval.sim.weather) with these values (elevation, azimuth, strength, sky; each not "
                   "given: its default) and choices (lamp=on|off, exposure=comparable) and measure the pictures under "
                   "it")
    q.add_argument("--out", help="the report folder (default: <experiments>/scene-probe/<scene>-<UTC time>)")
    q = command("pack", "the prepared NavVerse exports as a transfer bundle (the HF dataset's format)")
    q.add_argument("--out", required=True)
    q.add_argument("names", nargs="*", help="scene ids (default: every prepared one)")
    q = command("unpack", "a NavVerse export bundle into the store (verified file by file)")
    q.add_argument("bundle")
    return parser


def run(args, machine: Machine, log: Callable[[str], None] = print) -> int:
    """One ``scenes`` subcommand on this machine: refused before anything starts when the profile lacks what it
    needs; the harness's refusals print as ``refused: ...`` with exit status 2; a held GPU lock gives 75."""
    import mapnav_eval.scenes as sc
    lacking = missing(args, machine)
    if lacking:
        return say_refused("; ".join(lacking))
    wait = getattr(args, "wait_gpu", 0.0)
    hold = gpu_hold(machine, None if wait is not None and wait < 0 else wait, log=log)
    try:
        return COMMANDS[args.scenes_command](args, scene_env(machine), hold, machine)
    except sc.SceneError as exc:
        return say_refused(exc)
    except GpuBusy as exc:
        return say_refused(exc, EXIT_BUSY)
