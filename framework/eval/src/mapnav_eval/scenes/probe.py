"""The Go2 in a scene through the harness's own Isaac backend (unchanged): load time, the spawn at each start with
the harness's stance check (a failed one is reported with its checks, and what the cameras see there with
``--frames``), the camera rig (non-empty and distinct pictures, depth range), a straight harness walk (odometry vs
truth, how it ended). Collision and the safety stop stay on. ``./mapnav scenes probe`` runs it
(``mapnav_eval.scenes.run_probe``):

    <isaac python> -B probe.py MANIFEST OUT_DIR --start=x,y,z|auto,yaw_deg [--start=...] [--walk 2.0] [--frames]
        [--scan HALF_WIDTH_M] [--feet L,W] [--body L,W] [--rays] [--bbox PRIM] [--weather RUNG_FILE]

z is the floor height at the start; ``auto`` lets the harness's spawn rule choose it. ``--rays`` lists every collider
a downward ray at each start crosses (the harness's own scene query), before any spawn. ``--scan`` maps the first
surface below z + 1 m on a 5 cm grid around each start: the heights at the corners of the feet rectangle ``--feet``
and a picture with the body outline ``--body`` (length, width in m, centred on the base; default: the Go2's,
``scenes.base.GO2_FEET_M`` and ``GO2_BODY_M``).

The pictures are measured whether or not ``--frames`` is given: each start's row holds each view's brightness (its
mean luminance on a 0 to 255 scale, by camera, rounded to 0.1: ``brightness``) and ``dark`` (``pictures_dark``: every
view's unrounded luminance under ``DARK_MEAN``),
and, for a start where the robot did not stand and ``--frames`` saved the "failed" pictures, the same of those
(``failed_brightness``, ``failed_dark``). The report's top level holds what the pictures were made under, read from the
session that rendered them after the last start: the renderer settings read back (``render_settings_read``: each with
the value asked and the value read, the auto exposure's included), the composed stage's own lights by type
(``stage_lights``) and the run lights the scene added (``run_lights``, None for none); either read that raises leaves
``{"error": "<class>: <words>"}`` under its key, and the report is still written. A dark start is a finding: the
probe's exit status does not change for it. ``--weather`` composes a weather rung (``mapnav_eval.sim.weather``, a
``mapnav.weather/2`` file: a condition with its values, lamp and exposure) as a run under it would (``IsaacGo2Backend``'s ``weather``),
so the pictures are measured under that condition; the report's ``weather`` holds the rung's record, what was composed
and its exposure as read back (None without one).
"""
import argparse
import json
import math
import os
import time

from mapnav_eval.exits import RefusingParser                          # plain Python: no Isaac import yet
from mapnav_eval.scenes.base import GO2_BODY_M, GO2_FEET_M           # plain Python: no Isaac import yet


# A view is dark when its mean luminance (``luminance``: PIL's "L" conversion, 0.299 R + 0.587 G + 0.114 B per pixel
# as PIL rounds it, averaged over the whole frame, 0 to 255; computed here in numpy, PIL is not imported) is under
# this; a start is dark when every view is (``pictures_dark``). The same measure the coordinator and the BIM-USD
# corpus's maintainer use: the first Isaac opening of three BIM floors (17 Nov 2026) found starts whose four views all
# had means under 12 and showed nothing. The unrounded value is compared (a true 11.967 is dark).
DARK_MEAN = 12.0
# PIL's integer weights of its RGB to "L" conversion (Pillow's Convert.c: L24), so the mean equals PIL's exactly.
_L_WEIGHTS = (19595, 38470, 7471)


def luminance(rgb) -> float:
    """A picture's mean luminance, unrounded: per pixel PIL's "L" of its first three channels, averaged over the
    frame. Refused (``ValueError``, one sentence) for a picture that is not uint8 with at least three channels."""
    import numpy as np
    a = np.asarray(rgb)
    if a.dtype != np.uint8 or a.ndim != 3 or a.shape[2] < 3 or a.size == 0:
        raise ValueError(f"refused: a picture to measure must be uint8 of height x width x 3 or more channels, not "
                         f"{a.dtype} of shape {a.shape}")
    c = a[..., :3].astype(np.int64)
    lum = (c[..., 0] * _L_WEIGHTS[0] + c[..., 1] * _L_WEIGHTS[1] + c[..., 2] * _L_WEIGHTS[2] + 0x8000) >> 16
    return float(lum.mean())


def brightness(lum: float) -> float:
    """A luminance as the report gives it: rounded to 0.1."""
    return round(float(lum), 1)


def pictures_dark(by_view) -> "bool | None":
    """Whether every view of ``by_view`` ({camera: unrounded luminance}) is under ``DARK_MEAN``; None when there is no
    view (nothing was measured, which is not dark)."""
    values = list(by_view.values())
    if not values:
        return None
    return all(v < DARK_MEAN for v in values)


def _size(text: str) -> tuple:
    """``L,W`` in m, both positive."""
    try:
        length, width = (float(v) for v in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"give length,width in m, not {text!r}") from None
    if not (length > 0 and width > 0):
        raise argparse.ArgumentTypeError(f"length and width must be positive, not {text!r}")
    return length, width


def main(argv=None) -> None:
    ap = RefusingParser()
    ap.add_argument("manifest")
    ap.add_argument("out")
    ap.add_argument("--start", action="append", required=True, help="x,y,z|auto,yaw_deg in the stage frame (z: floor)")
    ap.add_argument("--walk", type=float, default=3.0)
    ap.add_argument("--frames", action="store_true", help="save the rig pictures as PNG")
    ap.add_argument("--bbox", help="a prim path: print its world bounds in the loaded stage (scale check)")
    ap.add_argument("--rays", action="store_true", help="before the spawns: every collider a downward ray at each "
                    "start crosses")
    ap.add_argument("--scan", type=float, default=0.0, help="before the spawns: the first surface below z+1 m on a "
                    "5 cm grid of this half-width (m) around each start, and what it belongs to (a picture with the "
                    "body)")
    ap.add_argument("--feet", type=_size, default=GO2_FEET_M, help="the feet rectangle the scan reports, length,width "
                    f"in m (default {GO2_FEET_M[0]},{GO2_FEET_M[1]})")
    ap.add_argument("--body", type=_size, default=GO2_BODY_M, help="the body outline on the scan picture, length,width "
                    f"in m (default {GO2_BODY_M[0]},{GO2_BODY_M[1]})")
    ap.add_argument("--weather", help="a weather rung file (mapnav.weather/2): the condition the pictures are made under")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    weather = None
    if a.weather:                                                        # checked before the app starts
        from mapnav_eval.sim.weather import load_rung
        weather = load_rung(a.weather)

    t0 = time.time()
    from mapnav_eval.sim.isaac.backend import IsaacGo2Backend       # starts the SimulationApp
    from mapnav_eval.sim.params import SimConfig                    # noqa: E402
    cams = SimConfig().cameras                                         # the default rig
    be = IsaacGo2Backend(area_manifest=a.manifest, cameras=cams, **({} if weather is None else {"weather": weather}))
    load_s = round(time.time() - t0, 1)
    print(f"loaded in {load_s} s (app {be.app_start_s} s, stage setup {be.stage_setup_s} s)", flush=True)

    import numpy as np                                                   # noqa: E402
    from mapnav_eval.score import EvalChannel                         # noqa: E402
    from mapnav_eval.sim import Pose2D                                # noqa: E402
    from mapnav_eval.sim.backend_sim import BackendSim                # noqa: E402

    cfg = SimConfig()
    report = {"manifest": a.manifest, "load_s": load_s, "feet_m": list(a.feet), "body_m": list(a.body), "starts": []}
    if a.bbox:
        from pxr import Usd, UsdGeom
        r = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(
            be.stage.GetPrimAtPath(a.bbox)).ComputeAlignedRange()
        report["bbox"] = {"prim": a.bbox, "min": [round(v, 3) for v in r.GetMin()],
                          "max": [round(v, 3) for v in r.GetMax()]}
        print("bounds in the loaded stage:", report["bbox"], flush=True)
    if a.rays:                                                           # the backend's own scene query, as rays_down
        report["rays"] = []
        for s in a.start:
            x, y = (float(v) for v in s.split(",")[:2])
            hits = []
            be._sq.raycast_all(be._carb.Float3(x, y, 1000.0), be._carb.Float3(0.0, 0.0, -1.0), 2000.0,
                               lambda h: hits.append((round(float(h.position[2]), 3), round(float(h.normal[2]), 2),
                                                      str(h.collision))) or True)
            hits.sort(key=lambda t: -t[0])
            report["rays"].append({"xy": [x, y], "hits": hits})
            print(f"rays at ({x}, {y}): {len(hits)} hits", flush=True)
            for h in hits[:12]:
                print("   ", h, flush=True)
    if a.scan > 0:                                                      # the floor around each start, robot parked
        report["scans"] = []
        half_l, half_w = a.feet[0] / 2, a.feet[1] / 2
        body_l, body_w = a.body[0] / 2, a.body[1] / 2
        for k, s in enumerate(a.start):
            xs_, ys_, zs_, yaws_ = s.split(",")
            x0, y0, yaw0 = float(xs_), float(ys_), float(yaws_)
            z0 = float(zs_) if zs_ != "auto" else None
            z_from = (z0 if z0 is not None else 0.0) + 1.0
            g = np.arange(-a.scan, a.scan + 1e-9, 0.05)
            hz = np.full((len(g), len(g)), np.nan)
            owner = {}
            for i, dy in enumerate(g):
                for j, dx in enumerate(g):
                    h = be._sq.raycast_closest(be._carb.Float3(x0 + dx, y0 + dy, z_from),
                                               be._carb.Float3(0.0, 0.0, -1.0), 5.0)
                    if h and h.get("hit"):
                        hz[i, j] = float(h["position"][2])
                        key = "/".join(str(h["collision"]).split("/")[:6])
                        owner.setdefault(key, []).append(float(h["position"][2]))
            ref = z0 if z0 is not None else float(np.nanmedian(hz))
            rows = sorted(({"prim": key, "cells": len(v), "z_min": round(min(v) - ref, 3),
                            "z_max": round(max(v) - ref, 3)} for key, v in owner.items()), key=lambda r: -r["cells"])
            foot = []                                                    # the feet rectangle's corners
            c, s_ = math.cos(math.radians(yaw0)), math.sin(math.radians(yaw0))
            for fx, fy in ((half_l, half_w), (half_l, -half_w), (-half_l, half_w), (-half_l, -half_w)):
                jx, iy = int(round((fx * c - fy * s_ + a.scan) / 0.05)), int(round((fx * s_ + fy * c + a.scan) / 0.05))
                if 0 <= iy < len(g) and 0 <= jx < len(g):
                    foot.append(round(float(hz[iy, jx] - ref), 3) if np.isfinite(hz[iy, jx]) else None)
            sc_row = {"start": [x0, y0, z0, yaw0], "z_from": z_from, "half_width_m": a.scan, "ref_z": ref,
                      "no_hit_frac": round(float(np.isnan(hz).mean()), 3), "owners": rows, "feet_rel_z": foot,
                      "center_rel_z": round(float(hz[len(g) // 2, len(g) // 2] - ref), 3)
                      if np.isfinite(hz[len(g) // 2, len(g) // 2]) else None}
            report["scans"].append(sc_row)
            print(json.dumps({k2: sc_row[k2] for k2 in ("start", "ref_z", "center_rel_z", "feet_rel_z",
                                                        "no_hit_frac")}), flush=True)
            for r in rows[:8]:
                print("    ", r, flush=True)
            try:
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt
                fig, ax = plt.subplots(figsize=(6, 5))
                im = ax.imshow(hz - ref, origin="lower", extent=[-a.scan, a.scan, -a.scan, a.scan], cmap="viridis",
                               vmin=-0.3, vmax=0.5)
                fig.colorbar(im, ax=ax, label="height above the start's z (m)")
                corners = [(body_l, body_w), (body_l, -body_w), (-body_l, -body_w), (-body_l, body_w),
                           (body_l, body_w)]
                ax.plot([fx * c - fy * s_ for fx, fy in corners], [fx * s_ + fy * c for fx, fy in corners], "r-",
                        lw=1.5)
                ax.arrow(0, 0, 0.4 * c, 0.4 * s_, color="r", head_width=0.06)
                ax.set_title(f"start {k}: first surface below z+1 m (Go2 body in red)")
                ax.set_xlabel("x - start (m)")
                ax.set_ylabel("y - start (m)")
                fig.savefig(os.path.join(a.out, f"scan_start{k}.png"), dpi=110, bbox_inches="tight")
                plt.close(fig)
            except Exception as e2:
                print("scan picture failed:", e2, flush=True)
    for k, s in enumerate(a.start):
        xs, ys, zs_, yaws = s.split(",")
        x, y, yaw = float(xs), float(ys), float(yaws)
        z = None if zs_ == "auto" else float(zs_)                       # auto: the harness's own spawn rule picks z
        row = {"start": [x, y, z, yaw]}
        try:
            sim = BackendSim(be, cfg, runs_root=None, save_frames=False)
            sim.reset(Pose2D(x, y, yaw, z=z), seed=k, run_id=f"probe-{k}")
            ev = EvalChannel(sim)
            p0 = ev.true_pose()
            row["after_reset_true"] = p0
            st0 = getattr(sim, "_spawn_truth", None) or {}
            row["spawn_z"] = st0.get("z_ground")
            row["spawn_z_given"] = st0.get("z_given")
            views = sim.capture_views(with_depth=True)
            pics, lums = [], {}
            for f in views.frames:
                rgb = f.rgb.astype(np.float32)
                d = f.depth
                fin = d[np.isfinite(d)] if d is not None else np.array([])
                lums[f.camera_id] = luminance(f.rgb)
                pics.append({"camera": f.camera_id, "rgb_mean": round(float(rgb.mean()), 1),
                             "rgb_std": round(float(rgb.std()), 1),
                             "depth_finite_frac": round(float(fin.size / d.size), 3) if d is not None else None,
                             "depth_p05_p50": [round(float(np.percentile(fin, 5)), 2),
                                               round(float(np.percentile(fin, 50)), 2)] if fin.size else None})
                if a.frames:
                    from PIL import Image
                    Image.fromarray(f.rgb).save(os.path.join(a.out, f"start{k}_{f.camera_id}.png"))
            row["views"] = pics
            row["brightness"] = {cam: brightness(v) for cam, v in lums.items()}
            row["dark"] = pictures_dark(lums)
            row["views_distinct"] = len({(p["rgb_mean"], p["rgb_std"]) for p in pics}) == len(pics)
            w = sim.walk(a.walk).as_dict()
            p1 = ev.true_pose()
            row["walk"] = w
            row["after_walk_true"] = p1
            row["true_walked_m"] = round(math.hypot(p1["x"] - p0["x"], p1["y"] - p0["y"]), 3)
            tr = ev.truth()["trajectory"]
            row["trajectory_keys"] = sorted(tr[0]) if tr else []
            zs = [r.get("z") for r in tr if r.get("z") is not None]
            row["base_z_min_max"] = [round(min(zs), 3), round(max(zs), 3)] if zs else None
        except Exception as e:                                           # report, keep probing the other starts
            row["error"] = f"{type(e).__name__}: {e}"
            st = getattr(sim, "_spawn_truth", None) or {}
            v = st.get("verification") or {}
            row["spawn_checks"] = {k: v.get(k) for k in ("base_height_m", "base_above_spawn_m", "roll_deg",
                                                         "pitch_deg", "surface_below_z", "surface_below_minus_spawn_m",
                                                         "overlaps", "headroom_m", "room_m", "base_ok", "tilt_ok",
                                                         "surface_ok", "overlap_ok")}
            if a.frames:                                                 # what the robot sees where it failed to stand
                try:
                    from PIL import Image
                    failed, failed_lums = {}, {}
                    for cam, img in be.render_many(list(be._cams), rgb=True, depth=False).items():
                        if img.rgb is not None:
                            Image.fromarray(img.rgb).save(os.path.join(a.out, f"start{k}_failed_{cam}.png"))
                            failed_lums[cam] = luminance(img.rgb)
                            failed[cam] = brightness(failed_lums[cam])
                    row["failed_frames"] = sorted(be._cams)
                    row["failed_brightness"] = failed
                    row["failed_dark"] = pictures_dark(failed_lums)
                except Exception as e2:
                    row["failed_frames"] = f"{type(e2).__name__}: {e2}"
        report["starts"].append(row)
        print(json.dumps({k2: row.get(k2) for k2 in ("start", "spawn_z", "error", "views_distinct", "brightness", "dark",
                                                     "true_walked_m", "base_z_min_max", "spawn_checks", "failed_frames",
                                                     "failed_brightness", "failed_dark")
                          if row.get(k2) is not None}), flush=True)
        if "walk" in row:
            print("  walk:", {k2: row["walk"].get(k2) for k2 in ("ending", "commanded_m", "odom_distance_m",
                                                                "blocked_at_m", "rescued", "sim_time_s")}, flush=True)
    for key, read in (("render_settings_read", be.read_render_settings), ("stage_lights", be.stage_lights)):
        try:                                                       # the session that rendered, after its renders
            report[key] = read()
        except Exception as e3:                                    # noqa: BLE001 - never lose the report for it
            report[key] = {"error": f"{type(e3).__name__}: {e3}"}
    report["run_lights"] = be._run_lights_record().get("run_lights")
    report["weather"] = be._weather_record().get("weather")
    dark = sum(1 for r in report["starts"] if (r.get("dark") if "dark" in r else r.get("failed_dark")) is True)
    print(f"{dark} of {len(report['starts'])} starts dark (every view under {DARK_MEAN:g} of 255)", flush=True)
    with open(os.path.join(a.out, "probe.json"), "w") as f:
        f.write(json.dumps(report, indent=1, default=str) + "\n")
    print("wall", round(time.time() - t0, 1), flush=True)
    be.close()


if __name__ == "__main__":
    main()
