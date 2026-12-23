#!/usr/bin/env python3
"""Export one NavVerse scene as NavVerse's own loader builds it, so the harness can open it as a stage file.

NavVerse ships its scenes unfinished and finishes them in memory at every load (``VLNEnvWrapper.reset``): Isaac Lab's
TerrainImporter references the scene at /World/ground/terrain, the embedded sky is switched off and CloudySky added,
the colliders are set up for the scene type (cities: stripped, a walkable surface built from the terrain, then turned
back on for the physical subtrees), the scale is set and city ground is lowered to z = -20. The harness opens a stage
file as it is, so this runs those steps once with NavVerse's own code, unchanged, and saves the result.

Ours is only the glue: NavVerse's functions called in the order of its reset (navverse/vln_env_wrapper.py, ``reset``,
the default-lighting branch: ``load_scene`` -> ``disable_embedded_scene_lighting`` -> ``configure_runtime_lighting``
-> ``_configure_terrain_collision`` -> the scale and the ground alignment), then the save:

- the saved layer holds /World/ground and /World/sky as NavVerse built them, plus a plain physics scene (gravity
  only, as in every harness stage: the robot's physics stays the harness's);
- its asset paths are relative to the layer, through the store's ``_data`` link to the local NavVerse data, so the
  same bytes work on every machine (``mapnav_bench.scenes``);
- nothing in the layer depends on the clock, so two exports of one scene are byte-identical.

Refused before anything is written: episodes of the scene that disagree on its load settings; a scene whose NavVerse
task config does not exist (NavVerse would then read the run's own config, which an export does not have); a
file-backed layer that NavVerse changed in memory, or anything it put in the session layer (neither would reach the
file). After the save the file is opened again and its composed scene must equal the live one (``composed_digest``).

Run with NavVerse's conda env (Isaac Lab, Isaac Sim 5.1), from any directory:

    python -I navverse_export.py export --navverse-repo R --data LINK --episodes E.json --out S.usdc --record S.json
    python -I navverse_export.py verify --stage S.usdc --record S.json      # plain pxr (usd-core): no Isaac
"""
import argparse
import contextlib
import hashlib
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

SCHEMA = "mapnav_bench.navverse_export/1"
ROOTS = ("/World/ground", "/World/sky")
DIGEST_ATTRS = ("physics:collisionEnabled", "physics:approximation", "visibility", "purpose")
LOAD_KEYS = ("scene_id", "scene_type", "path", "config", "scene_scale", "align_ground", "collider")
# NavVerse's reset, the steps this export calls (navverse/vln_env_wrapper.py @ the recorded commit)
STEPS = ["load_scene: env_cfg.load_usd -> isaaclab TerrainImporter at /World/ground/terrain",
         "disable_embedded_scene_lighting(stage)",
         "configure_runtime_lighting(stage, scene_folder)",
         "VLNEnvWrapper._configure_terrain_collision(terrain_prim, scene_type) if episode collider",
         "terrain xformOp:scale = scene_scale",
         "if episode align_ground: terrain xformOp:translate = (0, 0, -bbox_min_z - 20) (get_prim_bounding_box)"]


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_episodes(path):
    doc = json.loads(Path(path).read_text())
    return doc["episodes"] if isinstance(doc, dict) else doc


def load_settings(eps) -> dict:
    """The scene's load settings: every episode of the scene must carry the same ones (NavVerse loads per episode)."""
    seen = {tuple(json.dumps(e.get(k), sort_keys=True) for k in LOAD_KEYS) for e in eps}
    if len(seen) != 1:
        raise SystemExit(f"refused: the episodes of this scene disagree on its load settings ({len(seen)} variants)")
    return {k: eps[0].get(k) for k in LOAD_KEYS}


def relative_asset(path: str, prefixes, rel: str) -> str:
    """An absolute asset path under the NavVerse data (any spelling in ``prefixes``) as ``rel`` + the rest."""
    for pre in prefixes:
        pre = pre.rstrip("/")
        if path == pre or path.startswith(pre + "/"):
            return rel + path[len(pre):]
    return path


def composed_digest(stage):
    """sha256 over every prim under ROOTS as composed (inactive prims and instance proxies included): path, type,
    active, the authored API schemas, the collision and visibility attributes, the local transform, NavVerse's
    collision role; plus the geometry of every mesh whose points are authored in the stage's root layer (the surface
    NavVerse builds at load). Returns (digest, prim count)."""
    import numpy as np
    from pxr import Usd, UsdGeom
    h, n = hashlib.sha256(), 0
    root_layer = stage.GetRootLayer()
    pred = Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate)
    for root in ROOTS:
        top = stage.GetPrimAtPath(root)
        if not top:
            h.update(f"missing {root}\n".encode())
            continue
        for p in Usd.PrimRange(top, pred):
            schemas = ",".join(p.GetPrimTypeInfo().GetAppliedAPISchemas())
            vals = []
            for name in DIGEST_ATTRS:
                at = p.GetAttribute(name)
                vals.append(repr(at.Get()) if at and at.HasAuthoredValue() else "-")
            xf = UsdGeom.Xformable(p)
            m = xf.GetLocalTransformation() if xf else None
            mat = ",".join(f"{m[i][j]:.9g}" for i in range(4) for j in range(4)) if m is not None else "-"
            role = p.GetCustomDataByKey("navverse_collision_role") or ""
            h.update(f"{p.GetPath()}|{p.GetTypeName()}|{int(p.IsActive())}|{schemas}|{'|'.join(vals)}|{mat}|{role}\n"
                     .encode())
            if p.IsA(UsdGeom.Mesh) and root_layer.GetAttributeAtPath(p.GetPath().AppendProperty("points")):
                g = UsdGeom.Mesh(p)
                for arr, dt in ((g.GetPointsAttr().Get(), np.float32), (g.GetFaceVertexIndicesAttr().Get(), np.int32),
                                (g.GetFaceVertexCountsAttr().Get(), np.int32)):
                    h.update(np.asarray(arr if arr is not None else [], dtype=dt).tobytes())
            n += 1
    return h.hexdigest(), n


def absolute_assets(layer):
    """Every absolute asset path left in ``layer`` (references, payloads, sublayers, asset attributes)."""
    from pxr import UsdUtils
    found = []
    UsdUtils.ModifyAssetPaths(layer, lambda p: (found.append(p) if p.startswith("/") else None) or p)
    return sorted(set(found))


def git_head(repo: Path) -> dict:
    def run(*cmd):
        return subprocess.run(["git", "-C", str(repo), *cmd], capture_output=True, text=True).stdout.strip()
    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain", "--untracked-files=no"))}


def plain(v):
    """A NavVerse config value as plain JSON (OmegaConf containers included)."""
    try:
        from omegaconf import OmegaConf
        if OmegaConf.is_config(v):
            return OmegaConf.to_container(v, resolve=True)
    except ImportError:
        pass
    return v


def cmd_export(a) -> int:
    t0 = time.time()
    eps = load_episodes(a.episodes)
    settings = load_settings(eps)
    ep = dict(eps[0])
    data = os.path.abspath(a.data)                       # NavVerse's SCENE_FOLDER as given (the store's link): kept
    out_path = os.path.abspath(a.out)
    out_dir = os.path.dirname(out_path)
    rel = os.path.relpath(data, out_dir)

    from isaaclab.app import AppLauncher                 # the app first, as in NavVerse
    app = AppLauncher(headless=True).app
    repo = Path(a.navverse_repo).resolve()
    sys.path.insert(0, str(repo))

    import omni.usd
    from pxr import Gf, Sdf, Usd, UsdUtils

    import isaaclab
    import isaaclab.sim as sim_utils
    from isaaclab.terrains import TerrainImporter
    from navverse.config import resolve_task_config_path
    from navverse.robots.base_env_cfg import BaseEnvCfg
    from navverse.vln_env_wrapper import VLNEnvWrapper, configure_runtime_lighting, disable_embedded_scene_lighting

    cfg_path = resolve_task_config_path(ep.get("config"), scene_id=ep.get("scene_id"), scene_type=ep.get("scene_type"))
    if not Path(cfg_path).exists():
        raise SystemExit(f"refused: NavVerse's task config for this scene does not exist ({cfg_path})")

    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        # NavVerse's load_scene -> env_cfg.load_usd -> TerrainImporter (vln_env_wrapper.py load_scene, reset)
        env_cfg = BaseEnvCfg()
        env_cfg.load_usd(str(Path(data) / ep["path"]))
        sim_utils.SimulationContext(env_cfg.sim)
        TerrainImporter(env_cfg.scene.terrain)
        stage = omni.usd.get_context().get_stage()
        # NavVerse's reset, in its order
        disable_embedded_scene_lighting(stage)
        configure_runtime_lighting(stage, data)
        loader = VLNEnvWrapper.__new__(VLNEnvWrapper)    # its methods, without NavVerse's robot env
        loader.scene = SimpleNamespace(stage=stage)
        loader.episode = ep
        loader.args = SimpleNamespace(navverse=None, scene_folder=data)
        loader._terrain_collision_config_cache = {}
        loader._static_prim_bounding_box_cache = {}
        terrain_prim = stage.GetPrimAtPath("/World/ground/terrain")
        collider = ep.get("collider", True)
        scene_scale = ep.get("scene_scale", 1.0)
        align_ground = ep.get("align_ground", True)
        if collider:
            loader._configure_terrain_collision(terrain_prim, ep.get("scene_type"))
        terrain_prim.GetAttribute("xformOp:scale").Set(Gf.Vec3f(scene_scale, scene_scale, scene_scale))
        bbox = None
        if align_ground:
            bbox = [float(v) for v in loader.get_prim_bounding_box(terrain_prim.GetPrimPath())]
            terrain_prim.GetAttribute("xformOp:translate").Set(Gf.Vec3f(0, 0, -bbox[2] - 20))
        terrain_collision = plain(loader._terrain_collision_config(ep.get("scene_type")))
    navverse_log = [ln for ln in log.getvalue().splitlines() if ln.strip()]
    for ln in navverse_log:
        print(ln, flush=True)

    # what would not reach the file
    root, session = stage.GetRootLayer(), stage.GetSessionLayer()
    changed = [lyr.identifier for lyr in stage.GetUsedLayers()
               if lyr.dirty and not lyr.anonymous and lyr not in (root, session)]
    if changed:
        raise SystemExit(f"refused: NavVerse changed file-backed layers in memory: {changed[:5]}")
    if session.GetPrimAtPath("/World"):
        raise SystemExit("refused: NavVerse's steps put specs under /World in the session layer")
    live_digest, live_prims = composed_digest(stage)

    # the save: the scene part of what NavVerse built, asset paths relative through the data link
    os.makedirs(out_dir, exist_ok=True)
    tmp = out_path + ".part" + os.path.splitext(out_path)[1]
    if os.path.exists(tmp):
        os.remove(tmp)
    out = Sdf.Layer.CreateNew(tmp)
    out.pseudoRoot.SetInfo("metersPerUnit", 1.0)
    out.pseudoRoot.SetInfo("upAxis", "Z")
    out.defaultPrim = "World"
    world = Sdf.CreatePrimInLayer(out, "/World")
    world.specifier, world.typeName = Sdf.SpecifierDef, "Xform"
    for path in ROOTS:
        if not Sdf.CopySpec(root, path, out, path):
            raise SystemExit(f"could not copy {path}")
    scene_spec = Sdf.CreatePrimInLayer(out, "/World/physicsScene")
    scene_spec.specifier, scene_spec.typeName = Sdf.SpecifierDef, "PhysicsScene"
    Sdf.AttributeSpec(scene_spec, "physics:gravityDirection", Sdf.ValueTypeNames.Vector3f).default = Gf.Vec3f(0, 0, -1)
    Sdf.AttributeSpec(scene_spec, "physics:gravityMagnitude", Sdf.ValueTypeNames.Float).default = 9.81
    prefixes = sorted({data, os.path.realpath(data)}, key=len, reverse=True)
    UsdUtils.ModifyAssetPaths(out, lambda p: relative_asset(p, prefixes, rel))
    left = absolute_assets(out)
    if left:
        raise SystemExit(f"refused: absolute asset paths left after the rewrite: {left[:5]}")
    head = git_head(repo)
    markers = sorted(Path(data).glob("NAVVERSE_DATA_RELEASE_*.json"))   # NavVerse's release marker, as installed
    marker = json.loads(markers[0].read_text()) if len(markers) == 1 else {}
    data_release = {"marker": markers[0].name if len(markers) == 1 else None, "archive": marker.get("archive"),
                    "sha256": marker.get("sha256")}
    out.customLayerData = {"mapnav_navverse_export": {
        "scene_id": settings["scene_id"], "scene_type": settings["scene_type"], "path": settings["path"],
        "navverse_commit": head["commit"], "data_link": rel}}
    out.Save()
    os.replace(tmp, out_path)

    # the file, opened again, must compose to the live scene
    reopened = Usd.Stage.Open(out_path)
    file_digest, file_prims = composed_digest(reopened)
    if (file_digest, file_prims) != (live_digest, live_prims):
        raise SystemExit(f"refused: the saved file composes differently from the live scene "
                         f"({file_prims} prims {file_digest[:12]} vs {live_prims} prims {live_digest[:12]})")

    def version(mod):
        return getattr(mod, "__version__", None)
    try:
        from importlib.metadata import version as dist_version
        isaacsim_v = dist_version("isaacsim")
    except Exception:
        isaacsim_v = None
    tr = terrain_prim.GetAttribute("xformOp:translate").Get()
    record = {
        "schema": SCHEMA,
        "scene_id": settings["scene_id"], "scene_type": settings["scene_type"],
        "load_settings": settings,
        "navverse": {**head, "task_config": os.path.relpath(str(cfg_path), str(repo)),
                     "task_config_sha256": sha256_file(cfg_path), "terrain_collision": terrain_collision},
        "episodes": {"file": os.path.basename(a.episodes), "sha256": sha256_file(a.episodes), "count": len(eps)},
        "data_release": data_release,
        "steps": STEPS,
        "navverse_log": navverse_log,
        "exporter_sha256": sha256_file(__file__),
        "software": {"isaacsim": isaacsim_v, "isaaclab": version(isaaclab), "usd": ".".join(map(str, Usd.GetVersion()))},
        "terrain": {"translate": [float(v) for v in tr], "scale": scene_scale, "bbox_before_alignment": bbox},
        "stage": {"file": os.path.basename(out_path), "sha256": sha256_file(out_path),
                  "bytes": os.path.getsize(out_path), "data_link": rel},
        "composition": {"digest": live_digest, "prims": live_prims, "file_equals_live": True},
        "export_s": round(time.time() - t0, 1),
        "exported_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    Path(a.record).write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"scene_id": settings["scene_id"], "stage_sha256": record["stage"]["sha256"],
                      "digest": live_digest, "prims": live_prims, "export_s": record["export_s"]}), flush=True)
    app.close()
    return 0


def cmd_verify(a) -> int:
    """The stage file from disk, with plain pxr: its bytes and its composed scene must be the record's."""
    from pxr import Sdf, Usd
    rec = json.loads(Path(a.record).read_text())
    problems = []
    if rec.get("schema") != SCHEMA:
        problems.append(f"record schema {rec.get('schema')!r}, expected {SCHEMA!r}")
    sha = sha256_file(a.stage)
    if sha != rec["stage"]["sha256"]:
        problems.append(f"stage sha256 {sha[:12]} is not the record's {rec['stage']['sha256'][:12]}")
    left = absolute_assets(Sdf.Layer.FindOrOpen(a.stage))
    if left:
        problems.append(f"absolute asset paths in the stage: {left[:3]}")
    digest, prims = composed_digest(Usd.Stage.Open(a.stage))
    if (digest, prims) != (rec["composition"]["digest"], rec["composition"]["prims"]):
        problems.append(f"composes to {prims} prims {digest[:12]}, the record says {rec['composition']['prims']} "
                        f"prims {rec['composition']['digest'][:12]}")
    print(json.dumps({"ok": not problems, "problems": problems, "digest": digest, "prims": prims,
                      "usd": ".".join(map(str, Usd.GetVersion()))}), flush=True)
    return 0 if not problems else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("export", help="build the scene with NavVerse's loader and save it (NavVerse's env, Isaac)")
    sp.add_argument("--navverse-repo", required=True, help="a NavVerse-Benchmark checkout (its code is imported)")
    sp.add_argument("--data", required=True, help="the NavVerse data as the stage will reach it (the store's link)")
    sp.add_argument("--episodes", required=True, help="the scene's episode file (episodes/<family>/<scene_id>.json)")
    sp.add_argument("--out", required=True, help="the stage file to write")
    sp.add_argument("--record", required=True, help="the export record to write (JSON)")
    sp = sub.add_parser("verify", help="check a saved stage against its record (plain pxr, no Isaac)")
    sp.add_argument("--stage", required=True)
    sp.add_argument("--record", required=True)
    a = ap.parse_args(argv)
    return {"export": cmd_export, "verify": cmd_verify}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
