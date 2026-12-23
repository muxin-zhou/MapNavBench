"""Measure a registered robot body in Isaac Sim, as the harness runs it. No model call; it writes records only.

    <isaac python> -m mapnav_eval.sim.isaac.probe_body OUT_DIR [--body go2] [--body-config FILE] [--plugin MODULE]
        [--heights 0.06,0.08,...] [--starts 1.5:0,1.2:-5,...] [--directions up,down] [--skip-geometry]
        [--fell-height-frac F] [--record NAME]

``--plugin MODULE`` (repeatable) imports a module that registers bodies (``sim.plugins``), so ``--body`` can name a body
a plug-in registers; the records' identity names the modules with the sha256 of their files.

(``./mapnav probe-body`` runs it with this machine's paths, under the GPU lock.) Two records, written to OUT_DIR, that
the runner turns into a body's method files (``mapnav_runner.robots``, the ``measured`` kind):

- ``geometry-record.json`` (``mapnav.body_geometry_record/1``): every link's bounds (its visual meshes and its
  collision shapes), from the link poses the physics engine reports while the robot stands, and then walks, on flat
  ground under its own policy. Bounds are in the base frame and as heights above the ground. Only a body that walks
  with its own links has them: a carrier body (the point carrier, the isolation point robot) has no robot in the
  simulator, so it needs ``--skip-geometry``;
- the step record (``mapnav.body_step_record/1``, ``--record``, default ``step-record.json``): walks straight up onto,
  and down off, platforms of rising height on the probe course, through the harness's own executor walk with its safety
  stop and odometry noise off, so only the locomotion is tested. A trial succeeds by ``trial_success``; the limit for
  each direction is ``step_limit`` (``STEP_RULE``).

The probe course is generated here (``course_usda``: flat ground plus one platform per height, one lane each). Nothing
is taken from a scene, a map or an episode. The harness's fall detector is part of the robot as run: a walk it ends
"fell" fails. ``--fell-height-frac 0`` turns off its height rule (the trunk below that fraction of its nominal height
above the ground straight under it, which can fire while the trunk passes over a step edge) and keeps its tilt rule,
to measure the locomotion alone.

The course, the success rule and the limit rule run on the CPU (the tests reproduce the committed records); the
rest needs Isaac Sim. The probe holds the GPU lock like a simulator server (``sim.gpu.server_lock``).
"""
from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path
import sys
import time
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ...provenance import file_sha256

RECORD_SCHEMAS = {"geometry": "mapnav.body_geometry_record/1", "step": "mapnav.body_step_record/1"}
DEFAULT_PROBE_BODY = "go2"    # the body the probe measures unless --body names another (./mapnav probe-body's too)
DEFAULT_HEIGHTS = (0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.22, 0.24, 0.26)
LANE_SPACING_M = 5.0          # lane k runs along +x at y = k * LANE_SPACING_M; lane 0 is flat (the geometry lane)
PLATFORM_X_M = (2.0, 6.0)     # every platform's near and far edge
PLATFORM_WIDTH_M = 2.5
PAST_EDGE_M = 1.5             # each walk ends this far past the edge it crosses
ON_TARGET_M = 0.8             # success: the base ends at least this far past the edge ...
GROUND_TOL_M = 0.03           # ... over ground within this of the target level, and the walk ended "done"
# (distance before the edge m, start yaw deg) per trial: three gait phases at the edge, three approach angles
TRIAL_STARTS = tuple((d, yaw) for d in (1.2, 1.5, 1.8) for yaw in (-5.0, 0.0, 5.0))
STAND_STEPS, WALK_STEPS, WALK_SKIP, SAMPLE_EVERY = 100, 150, 50, 4
STEP_RULE = ("the highest tested height at which every trial at that height and at every lower tested height "
             "succeeded; a trial succeeds when the walk ends 'done' with the base at least "
             f"{ON_TARGET_M} m past the edge over ground within {GROUND_TOL_M} m of the target level")
COURSE_NAME = "probe_course.usda"
MANIFEST_NAME = "probe_course_manifest.json"
PURPOSE = "body probe course: flat ground and one platform per tested height (mapnav_eval.sim.isaac.probe_body)"


# ------------------------------------------------------------------------------------------- the course (CPU)
def course_usda(heights: Sequence[float]) -> str:
    """The probe course: a flat ground slab (top at z = 0) and, on lane k >= 1, a platform of heights[k-1]. With no
    heights it is a flat stage."""
    prims = ["""    def Cube "Ground" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
        double size = 1
        float3 xformOp:scale = (400, 400, 1)
        double3 xformOp:translate = (0, 0, -0.5)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
    }"""]
    x0, x1 = PLATFORM_X_M
    for k, h in enumerate(heights, start=1):
        prims.append(f"""    def Cube "Platform_{k:02d}" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {{
        double size = 1
        float3 xformOp:scale = ({x1 - x0}, {PLATFORM_WIDTH_M}, {h})
        double3 xformOp:translate = ({(x0 + x1) / 2}, {k * LANE_SPACING_M}, {h / 2})
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
    }}""")
    body = "\n\n".join(prims)
    return f"""#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 1
    upAxis = "Z"
)

def Xform "World"
{{
    def PhysicsScene "PhysicsScene"
    {{
        vector3f physics:gravityDirection = (0, 0, -1)
        float physics:gravityMagnitude = 9.81
    }}

{body}

    def DistantLight "Sun"
    {{
        float inputs:intensity = 3000
    }}
}}
"""


def course_paths(folder: Path) -> Tuple[Path, Path]:
    """Where ``write_course`` puts the course and its stage manifest in ``folder``: (usda, manifest)."""
    return Path(folder) / COURSE_NAME, Path(folder) / MANIFEST_NAME


def write_course(folder: Path, heights: Sequence[float], purpose: str) -> Tuple[Path, Path]:
    """The course and its stage manifest (what the Isaac backend loads) in ``folder``: (usda, manifest)."""
    course, manifest = course_paths(folder)
    course.parent.mkdir(parents=True, exist_ok=True)
    course.write_text(course_usda(heights), encoding="utf-8")
    manifest.write_text(json.dumps({"isaac_stage": str(course), "purpose": purpose}), encoding="utf-8")
    return course, manifest


def trial_target(direction: str, height_m: float) -> Tuple[float, float, float]:
    """(edge x, start ground z, target ground z) of a walk up onto (``up``) or down off (``down``) a platform."""
    if direction == "up":
        return PLATFORM_X_M[0], 0.0, float(height_m)
    if direction == "down":
        return PLATFORM_X_M[1], float(height_m), 0.0
    raise ValueError(f"direction {direction!r}: up or down")


def trial_success(ending: Optional[str], past_edge_m: Optional[float], ground_under_m: Optional[float],
                  target_m: float, rescues) -> bool:
    """A trial succeeds when the walk ended "done", the base ends at least ``ON_TARGET_M`` past the edge, over ground
    within ``GROUND_TOL_M`` of the target level, and nothing was rescued."""
    return bool(ending == "done" and past_edge_m is not None and past_edge_m >= ON_TARGET_M
                and ground_under_m is not None and abs(ground_under_m - target_m) <= GROUND_TOL_M and not rescues)


def step_limit(trials: Iterable[dict], direction: str) -> Tuple[Optional[float], Optional[float]]:
    """``STEP_RULE`` over the trials of one direction: (limit or None, first failing height or None)."""
    trials = [t for t in trials if t["direction"] == direction]
    heights = sorted({t["height_m"] for t in trials})
    best = None
    for h in heights:
        if all(t["success"] for t in trials if t["height_m"] == h):
            best = h
        else:
            return best, h
    return best, None


def parse_starts(text: str) -> List[Tuple[float, float]]:
    """``DISTANCE:YAW,...`` (metres before the edge : degrees)."""
    out = []
    for pair in text.split(","):
        d, yaw = (float(x) for x in pair.split(":"))
        if d <= 0:
            raise ValueError(f"a trial starts before the edge: {pair}")
        out.append((d, yaw))
    return out


# ------------------------------------------------------------------------------------------- geometry (Isaac)
def quat_xyzw_to_R(q) -> np.ndarray:
    x, y, z, w = (float(c) for c in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def shape_box(g):
    """(lo, hi) of a gprim in its own frame, from its own attributes: mesh points, cube size, sphere radius,
    cylinder / capsule radius and height along its axis. Never the authored `extent`: the Go2 asset's collision
    shapes carry extents in another convention (cubes pre-scaled, cylinders with the axis swapped)."""
    from pxr import UsdGeom
    if g.IsA(UsdGeom.Mesh):
        pts = np.asarray(UsdGeom.Mesh(g).GetPointsAttr().Get(), float)
        return pts.min(axis=0), pts.max(axis=0)
    if g.IsA(UsdGeom.Cube):
        s = float(UsdGeom.Cube(g).GetSizeAttr().Get())
        return np.full(3, -s / 2), np.full(3, s / 2)
    if g.IsA(UsdGeom.Sphere):
        r = float(UsdGeom.Sphere(g).GetRadiusAttr().Get())
        return np.full(3, -r), np.full(3, r)
    for kind, capped in ((UsdGeom.Cylinder, False), (UsdGeom.Capsule, True)):
        if g.IsA(kind):
            c = kind(g)
            r, h = float(c.GetRadiusAttr().Get()), float(c.GetHeightAttr().Get())
            half = np.full(3, r)
            half["XYZ".index(c.GetAxisAttr().Get())] = h / 2 + (r if capped else 0.0)
            return -half, half
    raise ValueError(f"{g.GetPath()}: unsupported shape {g.GetTypeName()}")


def local_corners(stage, link_path: str) -> dict:
    """Each link's geometry as corners in the link frame: its visual meshes (purpose default) and its collision
    shapes (purpose guide), separately; a nested rigid body is another link's geometry and is skipped."""
    import itertools
    from pxr import Usd, UsdGeom, UsdPhysics
    link = stage.GetPrimAtPath(link_path)
    xf = UsdGeom.XformCache(Usd.TimeCode.Default())
    out = {"visual": [], "collision": []}
    it = iter(Usd.PrimRange(link, Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate)))
    for g in it:
        if g != link and g.HasAPI(UsdPhysics.RigidBodyAPI):
            it.PruneChildren()
            continue
        if not g.IsA(UsdGeom.Gprim):
            continue
        purpose = UsdGeom.Imageable(g).ComputePurpose()
        kind = "visual" if purpose == UsdGeom.Tokens.default_ else "collision" if purpose == UsdGeom.Tokens.guide \
            else None
        if kind is None:
            continue
        lo, hi = shape_box(g)
        corners = np.array(list(itertools.product(*zip(lo, hi))), float)
        m, _ = xf.ComputeRelativeTransform(g, link)                      # row vectors: p' = [p 1] M
        out[kind].append((np.c_[corners, np.ones(len(corners))] @ np.array(m))[:, :3])
    return {k: np.vstack(v) for k, v in out.items() if v}


def snapshot(view, names, local) -> dict:
    """Every link's bounds in the base frame and its height range above the ground (z = 0), from the physics
    engine's link poses now."""
    tf = np.asarray(view.get_link_transforms())[0]
    poses = {n: (tf[i, :3].astype(float), quat_xyzw_to_R(tf[i, 3:7])) for i, n in enumerate(names)}
    pb, Rb = poses["base"]
    links = {}
    for n, kinds in local.items():
        p, R = poses[n]
        rec = {}
        for kind, corners in kinds.items():
            world = corners @ R.T + p
            base = (world - pb) @ Rb
            rec[kind] = {"min": base.min(axis=0).tolist(), "max": base.max(axis=0).tolist(),
                         "z_min": float(world[:, 2].min()), "z_max": float(world[:, 2].max())}
        links[n] = rec
    tilt = float(math.degrees(math.acos(max(-1.0, min(1.0, Rb[2, 2])))))
    return {"base_origin_z_m": float(pb[2]), "base_tilt_deg": tilt, "links": links}


def summarize(samples) -> dict:
    """Union over the samples (min of minima, max of maxima) per link and kind, plus the base origin height."""
    links = {}
    for n in samples[0]["links"]:
        links[n] = {}
        for kind in samples[0]["links"][n]:
            rows = [s["links"][n][kind] for s in samples]
            links[n][kind] = {"min": np.min([r["min"] for r in rows], axis=0).round(5).tolist(),
                              "max": np.max([r["max"] for r in rows], axis=0).round(5).tolist(),
                              "z_min": round(min(r["z_min"] for r in rows), 5),
                              "z_max": round(max(r["z_max"] for r in rows), 5)}
    z = [s["base_origin_z_m"] for s in samples]
    tilt = [s["base_tilt_deg"] for s in samples]
    return {"samples": len(samples), "base_origin_z_m": {"mean": round(float(np.mean(z)), 5),
                                                          "min": round(min(z), 5), "max": round(max(z), 5)},
            "base_tilt_deg_max": round(max(tilt), 3), "links": links}


def has_link_geometry(backend) -> bool:
    """Whether the robot's articulation links ARE the body (a carrier body has no robot in the simulator)."""
    return getattr(backend, "carrier", None) is None


def robot_identity(backend, described: dict) -> dict:
    """What a record names of the robot it measured: a body with its own links, its checked asset, mass and policy
    (RuntimeError when the asset is not the checked local copy); a carrier body loads none, and its config identifies it
    (``identity["body_config"]``)."""
    if not has_link_geometry(backend):
        return dict.fromkeys(("robot_usd", "robot_usd_sha256", "robot_mass_kg", "policy", "policy_sha256"))
    usd = described.get("robot_usd") or {}          # the harness's asset record: requested path, sha256, used
    if usd.get("used") != "local" or not usd.get("sha256"):
        raise RuntimeError(f"the robot asset is not the checked local copy: {usd}")
    return {"robot_usd": usd.get("requested"), "robot_usd_sha256": usd["sha256"],
            "robot_mass_kg": described.get("robot_mass_kg"), "policy": described.get("policy"),
            "policy_sha256": described.get("policy_sha256")}


def measure_geometry(out: Path, be, sim, cfg, view, identity: dict, stage) -> None:
    """Stand, then walk, on the flat lane (lane 0); write geometry-record.json."""
    from ..api import Pose2D
    paths = list(view.link_paths[0])
    names = [p.rsplit("/", 1)[-1] for p in paths]
    local = {n: local_corners(stage, p) for n, p in zip(names, paths)}
    sim.reset(Pose2D(0.0, 0.0, 0.0, z=0.0), seed=0, run_id="geometry")
    standing, walking = [], []
    be.set_command(0.0, 0.0, 0.0)
    for i in range(STAND_STEPS):
        be.step()
        if i % SAMPLE_EVERY == 0:
            standing.append(snapshot(view, names, local))
    be.set_command(cfg.executor.walk_speed_m_s, 0.0, 0.0)
    for i in range(WALK_STEPS):
        be.step()
        if i >= WALK_SKIP and i % SAMPLE_EVERY == 0:
            walking.append(snapshot(view, names, local))
    be.set_command(0.0, 0.0, 0.0)
    geometry = {"schema": RECORD_SCHEMAS["geometry"], "identity": identity,
                "method": ("link poses from the physics engine (get_link_transforms) applied to each link's own "
                           "geometry from the USD (visual: purpose default; collision: purpose guide), each shape's "
                           "box from its own attributes (mesh points; cube size; sphere radius; cylinder and capsule "
                           "radius and height along the axis), never the authored extent; bounds in the "
                           "base frame and heights above the flat ground (z = 0); standing: zero command after the "
                           f"harness reset and settle, {STAND_STEPS} control steps; walking: forward at the executor's "
                           f"walk speed {cfg.executor.walk_speed_m_s} m/s, {WALK_STEPS} control steps, the first "
                           f"{WALK_SKIP} skipped; a sample every {SAMPLE_EVERY} control steps"),
                "link_names": names, "standing": summarize(standing), "walking": summarize(walking)}
    (out / "geometry-record.json").write_text(json.dumps(geometry, indent=1), encoding="utf-8")
    print(f"geometry: {len(standing)} standing and {len(walking)} walking samples", flush=True)


# ------------------------------------------------------------------------------------------- the probe (Isaac)
def parse_args(argv=None):
    """The probe's options, after importing its ``--plugin`` modules (``sim.plugins.PluginError`` when one is refused);
    ``plugins``: [{module, sha256}]."""
    from ...exits import RefusingParser
    from .. import bodies, plugins
    argv = list(sys.argv[1:] if argv is None else argv)
    loaded = plugins.load(plugins.from_argv(argv))
    ap = RefusingParser(prog="python -m mapnav_eval.sim.isaac.probe_body", description=__doc__.split("\n\n")[0])
    ap.add_argument("out_dir")
    ap.add_argument("--plugin", action="append", default=[], metavar="MODULE",
                    help="a module that registers bodies when imported (repeatable)")
    ap.add_argument("--body", choices=sorted(b for b, s in bodies.registry().items() if "isaac" in s.backend_names),
                    default=DEFAULT_PROBE_BODY,
                    help="the registered body to measure (sim.bodies, or one a --plugin module registers)")
    ap.add_argument("--body-config", default=None, help="the body's config file (a carrier body; default: its own)")
    ap.add_argument("--heights", default=",".join(f"{h:g}" for h in DEFAULT_HEIGHTS))
    ap.add_argument("--starts", default=",".join(f"{d:g}:{y:g}" for d, y in TRIAL_STARTS),
                    help="trial starts as DISTANCE:YAW pairs (m before the edge : degrees)")
    ap.add_argument("--directions", default="up,down")
    ap.add_argument("--skip-geometry", action="store_true")
    ap.add_argument("--fell-height-frac", type=float, default=None,
                    help="the executor's fall height rule (default: the harness's); 0 turns it off")
    ap.add_argument("--record", default="step-record.json", help="the step record's file name")
    a = ap.parse_args(argv)
    a.plugins = loaded
    a.heights = [round(float(v), 4) for v in a.heights.split(",") if v]
    a.starts = parse_starts(a.starts)
    a.directions = [d for d in a.directions.split(",") if d]
    if not a.directions or not set(a.directions) <= {"up", "down"}:
        ap.error("--directions takes up and/or down")
    if not a.heights or sorted(set(a.heights)) != a.heights or a.heights[0] <= 0:
        ap.error("--heights: rising positive heights")
    return a


def probe_config(fell_height_frac: Optional[float]):
    """The simulator configuration of the probe: the shared one with the safety stop and odometry noise off, and the
    fall height rule as given (None: the harness's)."""
    from ..params import SimConfig
    base = SimConfig()
    executor = dataclasses.replace(base.executor, safety_enabled=False)
    if fell_height_frac is not None:
        executor = dataclasses.replace(executor, fell_height_frac=fell_height_frac)
    return dataclasses.replace(base, executor=executor, odom_noise=dataclasses.replace(base.odom_noise, enabled=False))


def main(argv=None) -> int:
    """Every refusal (exit 2; a busy GPU: ``gpu.EXIT_BUSY``) comes before anything is written or Isaac starts."""
    from ...exits import EXIT_REFUSED
    from ..plugins import PluginError
    try:
        a = parse_args(argv)
    except PluginError as exc:
        print(f"refused: --plugin {exc}", file=sys.stderr)
        return EXIT_REFUSED
    from .. import bodies, gpu
    spec = bodies.get(a.body)
    cfg = probe_config(a.fell_height_frac)
    out = Path(a.out_dir)
    course, manifest = course_paths(out / "course")
    try:
        body_config = bodies.load_body_config(spec, a.body_config)
    except ValueError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    request = bodies.BodyRequest(backend="isaac", sim_config=cfg, config=body_config, area_manifest=str(manifest),
                                 eval_dir=str(out / "eval"))
    problems = bodies.request_problems(spec, request)
    if problems:
        print(f"refused: body {a.body!r}: " + "; ".join(problems), file=sys.stderr)
        return EXIT_REFUSED
    try:
        held = gpu.server_lock("isaac", info={"what": f"body probe ({a.body})"})
    except gpu.GpuBusy as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return gpu.EXIT_BUSY
    print(f"gpu: {json.dumps(held, sort_keys=True)}", flush=True)
    write_course(out / "course", a.heights, PURPOSE)

    t0 = time.time()
    be = bodies.build(spec, request)                                    # starts the SimulationApp
    if not a.skip_geometry and not has_link_geometry(be):
        be.close()
        print(f"refused: body {a.body!r} has no robot in the simulator, so no links to measure: give --skip-geometry",
              file=sys.stderr)
        return EXIT_REFUSED
    import mapnav_eval
    import omni.usd
    from ..backend_sim import BackendSim
    from ..api import Pose2D
    sim = BackendSim(be, cfg, runs_root=None, save_frames=False)
    described = be.describe()
    identity = {"body": a.body, "backend": described.get("backend"), "isaacsim": described.get("isaacsim"),
                "harness_version": mapnav_eval.__version__, **robot_identity(be, described),
                "physics_dt": described.get("physics_dt"), "decimation": described.get("decimation")}
    if spec.record(request).get("config"):
        identity["body_config"] = spec.record(request)["config"]
    if a.plugins:
        identity["plugins"] = a.plugins
    print(f"loaded in {time.time() - t0:.1f} s: {identity}", flush=True)

    if not a.skip_geometry:
        measure_geometry(out, be, sim, cfg, be.go2._articulation_view._physics_view, identity,
                         omni.usd.get_context().get_stage())

    trials = []
    for k, h in enumerate(a.heights, start=1):
        lane_y = k * LANE_SPACING_M
        for direction in a.directions:
            edge, z0, target = trial_target(direction, h)
            for trial, (d0, yaw) in enumerate(a.starts):
                start = Pose2D(edge - d0, lane_y, yaw, z=z0)
                rec = {"direction": direction, "height_m": h, "trial": trial, "start": dataclasses.asdict(start),
                       "walk_m": round(d0 + PAST_EDGE_M, 3)}
                try:
                    sim.reset(start, seed=trial, run_id=f"{direction}-{k:02d}-{trial}")
                    report = sim.walk(d0 + PAST_EDGE_M)
                    st = be.true_state()
                    truth = sim._eval_truth()
                    ground = None if st.base_height_m is None else st.z - st.base_height_m
                    rec.update(ending=report.ending, end={"x": round(st.x, 3), "y": round(st.y, 3),
                                                          "z": round(st.z, 3), "base_h": None if st.base_height_m
                                                          is None else round(st.base_height_m, 3)},
                               ground_under_m=None if ground is None else round(ground, 3),
                               rescues=truth.get("rescues"),
                               rescue_events=[e for e in truth.get("events") or [] if e.get("event") == "rescue"],
                               past_edge_m=round(st.x - edge, 3))
                    rec["success"] = trial_success(report.ending, st.x - edge, ground, target, truth.get("rescues"))
                except Exception as exc:                      # a failed reset or walk is a failed trial, recorded
                    rec.update(error=f"{type(exc).__name__}: {exc}"[:300], success=False)
                trials.append(rec)
                print(json.dumps({k_: rec.get(k_) for k_ in ("direction", "height_m", "trial", "ending",
                                                               "past_edge_m", "ground_under_m", "success", "error")}),
                      flush=True)
    limits = {d: step_limit(trials, d) for d in a.directions}
    step = {"schema": RECORD_SCHEMAS["step"], "identity": identity, "rule": STEP_RULE,
            "course": {"usda": course.name, "usda_sha256": file_sha256(course), "heights_m": a.heights,
                       "platform_x_m": list(PLATFORM_X_M), "platform_width_m": PLATFORM_WIDTH_M,
                       "past_edge_m": PAST_EDGE_M, "trial_starts": [list(s) for s in a.starts]},
            "executor": {"safety_enabled": False, "odometry_noise": False,
                         "walk_speed_m_s": cfg.executor.walk_speed_m_s,
                         "fell_height_frac": cfg.executor.fell_height_frac,
                         "fell_tilt_deg": cfg.executor.fell_tilt_deg,
                         "nominal_base_height_m": cfg.executor.nominal_base_height_m},
            "trials": trials,
            "max_step_up_m": limits.get("up", (None, None))[0], "first_failed_up_m": limits.get("up", (None, None))[1],
            "max_step_down_m": limits.get("down", (None, None))[0],
            "first_failed_down_m": limits.get("down", (None, None))[1],
            "wall_s": round(time.time() - t0, 1)}
    (out / a.record).write_text(json.dumps(step, indent=1), encoding="utf-8")
    print(f"steps (limit, first failure): {limits}; {time.time() - t0:.0f} s", flush=True)
    be.close()
    return 0


__all__ = ["COURSE_NAME", "DEFAULT_HEIGHTS", "GROUND_TOL_M", "MANIFEST_NAME", "ON_TARGET_M", "PLATFORM_X_M",
           "RECORD_SCHEMAS", "STEP_RULE", "TRIAL_STARTS", "course_paths", "course_usda", "has_link_geometry", "main",
           "parse_starts", "probe_config", "robot_identity", "step_limit", "trial_success", "trial_target",
           "write_course"]


if __name__ == "__main__":
    raise SystemExit(main())
