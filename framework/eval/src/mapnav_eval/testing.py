"""Test support, which no module of the harness imports: the Isaac stand-in plug-in, a module that registers an
``isaac`` body whose backend is the CPU kinematic stand-in, so the Isaac paths (the GPU lock, the spawn pre-check, the
body probe) run without Isaac Sim. The harness's tests (``tests/conftest.py``, ``isaac_stand_in``) and the runner's
(a plug-in body through ``./mapnav probe-body``) use it. And ``reap``: what a test left running (a remote site's shim,
host and server through the loopback path) is ended at its teardown, whatever the code under test did. And a small
camera rig for fast CPU tests (``small_rig_document``, ``write_small_rig``). And installed distributions written by
hand for the plug-in tests (``fake_distribution``, ``mapnav_eval.extensions``)."""
from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time
from typing import Mapping, Optional

ISAAC_STAND_IN_MODULE = "isaac_stand_in"        # the plug-in module (``--plugin``)
ISAAC_STAND_IN_BODY = "test_isaac_stand_in"     # the body it registers (``--body``); its backend reports the same name
ISAAC_STAND_IN_SOURCE = f'''"""A test plug-in: an Isaac-backend body whose backend is the CPU kinematic stand-in (no Isaac Sim)."""
from mapnav_eval.sim.bodies import BodySpec, register
from mapnav_eval.sim.kinematic import KinematicBackend


class StandIn(KinematicBackend):
    BACKEND_NAME = "{ISAAC_STAND_IN_BODY}"


register(BodySpec(name="{ISAAC_STAND_IN_BODY}", description="the kinematic stand-in in an Isaac server's place",
                  backend_names={{"isaac": "{ISAAC_STAND_IN_BODY}"}}, build=lambda r: StandIn()))
'''


def small_rig_document(width: int = 64, height: int = 36, rig: str = "default") -> dict:
    """A rig's cameras (the default rig's four unless told; a mapnav.rig/2 rig's camera sensors) at a small resolution, as a recorded rig
    (``sim.rig.Rig.as_dict``): a CPU test's rig (the run config's ``rig``, a runner test's ``--rig`` file) that renders
    fast. Not that rig: its rig_sha256 differs."""
    import copy
    from .sim.rig import from_document, load
    doc = copy.deepcopy(load(rig).document)
    doc["name"] = "small_test"
    cams = doc["cameras"] if "cameras" in doc else [s for s in doc["sensors"] if s["kind"] == "camera"]  # rig/1, rig/2
    for cam in cams:
        cam.update(width=width, height=height)
    return from_document(doc, "test").as_dict()


def point_sim_config(width: int = 64, height: int = 36) -> dict:
    """A CPU test's simulator configuration for a point server: the point's run rig (``centre``, from its ``body.json``)
    at a small resolution, and the settings the body needs (its refused move is the walk's stop, its odometer has no
    noise, ``sim.bodies``)."""
    return {"rig": small_rig_document(width, height, "centre"), "executor": {"safety_enabled": False},
            "odom_noise": {"enabled": False}}


def write_small_rig(folder, width: int = 64, height: int = 36) -> Path:
    """``small_rig_document`` as a rig file (``<folder>/small_rig.json``, without the computed rig_sha256)."""
    import json
    doc = {k: v for k, v in small_rig_document(width, height).items() if k != "rig_sha256"}
    path = Path(folder) / "small_rig.json"
    path.write_text(json.dumps(doc, indent=1))
    return path


def write_isaac_stand_in(folder) -> Path:
    """The plug-in module written into ``folder`` (made if needed), which is returned: put it on PYTHONPATH (a server
    or a probe this process starts inherits it) or on ``sys.path`` (this process)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{ISAAC_STAND_IN_MODULE}.py").write_text(ISAAC_STAND_IN_SOURCE)
    return folder


def forget_isaac_stand_in() -> None:
    """Undo this process's import of the plug-in: its module and its body's registration."""
    from .sim import bodies
    sys.modules.pop(ISAAC_STAND_IN_MODULE, None)
    bodies._REGISTRY.pop(ISAAC_STAND_IN_BODY, None)


def _processes() -> dict:
    """{pid: (ppid, state, command line)} of this user's processes (Linux /proc)."""
    out, uid = {}, os.getuid()
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            if os.stat(f"/proc/{name}").st_uid != uid:
                continue
            with open(f"/proc/{name}/stat") as f:
                fields = f.read().rsplit(")", 1)[1].split()
            with open(f"/proc/{name}/cmdline", "rb") as f:
                cmd = f.read().replace(b"\0", b" ").decode(errors="replace").strip()
        except (OSError, IndexError):
            continue
        out[int(name)] = (int(fields[1]), fields[0], cmd)
    return out


def left_running(marker: str) -> list:
    """This user's live processes whose command line names ``marker`` (a test's own folder), with all their
    descendants (a host and its server under a shim), never this process or one of its ancestors. A remote host
    whose shim died names no test folder (its command line holds the site's copy only): it is found as the ancestor
    of a server that names it (``remote.plan.HOST_MODULE`` in its command line), then its other descendants."""
    from .remote.plan import HOST_MODULE
    procs = _processes()
    mine, pid = set(), os.getpid()
    while pid > 1 and pid not in mine:
        mine.add(pid)
        pid = procs.get(pid, (1,))[0]
    found = {p for p, (_, state, cmd) in procs.items() if marker in cmd and state != "Z" and p not in mine}
    for p in list(found):
        up = procs.get(p, (1,))[0]
        while up > 1 and up not in mine and up in procs:
            if HOST_MODULE in procs[up][2] and procs[up][1] != "Z":
                found.add(up)
            up = procs[up][0]
    grown = True
    while grown:
        children = {p for p, (pp, state, _) in procs.items() if pp in found and state != "Z" and p not in mine}
        grown = not children <= found
        found |= children
    return sorted(found)


def _gone(pid: int) -> bool:
    """Ended: no such process, or a zombie (a child of the test is left for its own Popen to reap: its exit status
    stays the test's to read)."""
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] == "Z"
    except (OSError, IndexError):
        return True


def reap(marker: str, grace_s: float = 5.0) -> list:
    """End what a test left running (``left_running``): ``grace_s`` for it to end on its own, then SIGKILL (to a
    process group of its own as a whole: a server's children too) and wait. Returns what had to be killed, as
    "pid command line"."""
    deadline = time.monotonic() + grace_s
    while (alive := [p for p in left_running(marker) if not _gone(p)]) and time.monotonic() < deadline:
        time.sleep(0.1)
    if not alive:
        return []
    procs, own_group = _processes(), os.getpgrp()
    killed = [f"{p} {procs.get(p, (0, '', '?'))[2][:200]}" for p in alive]
    for p in alive:
        try:
            group = os.getpgid(p)
            if group == p and group != own_group:
                os.killpg(group, signal.SIGKILL)
            else:
                os.kill(p, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    until = time.monotonic() + 10.0
    while any(not _gone(p) for p in alive) and time.monotonic() < until:
        time.sleep(0.05)
    return killed


def fake_distribution(site: Path, name: str, version: str = "1.0", *,
                      entry_points: Mapping[str, Mapping[str, str]] = (), project: Optional[Path] = None,
                      editable: bool = True, files: Mapping[str, bytes] = ()) -> Path:
    """Write ``<site>/<name>-<version>.dist-info``: entry points {group: {name: value}}; ``project`` makes it a local
    install of that folder (editable or not); ``files`` {relative path: bytes} are written under ``site`` and listed
    in RECORD with their hashes (a wheel install). Nothing is built or installed; a test passes ``site`` as ``path`` (or
    puts it on ``sys.path``). Returns the dist-info folder."""
    site = Path(site)
    info = site / f"{name.replace('-', '_')}-{version}.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
    lines = []
    for group, eps in dict(entry_points).items():
        lines.append(f"[{group}]")
        lines += [f"{k} = {v}" for k, v in eps.items()]
    (info / "entry_points.txt").write_text("\n".join(lines) + "\n")
    if project is not None:
        (info / "direct_url.json").write_text(json.dumps({"url": Path(project).resolve().as_uri(),
                                                           "dir_info": {"editable": editable}}))
    record = []
    for rel, data in dict(files).items():
        (site / rel).parent.mkdir(parents=True, exist_ok=True)
        (site / rel).write_bytes(data)
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
        record.append(f"{rel},sha256={digest},{len(data)}")
    record.append(f"{info.name}/RECORD,,")
    (info / "RECORD").write_text("\n".join(record) + "\n")
    return info


# ------------------------------------------------------------------------------------------------- made conditions
# A conditions catalogue in the BIM-USD corpus's released format (v0.2.2, ``bim-usd.light-conditions/1``:
# ``mapnav_eval.sim.weather``), made for the weather tests: a ROOT with ``CONDITIONS.json``, the layers under
# ``r3/assets/looks/conditions/`` written with pxr in the release's shape (``over "World"``, the Scope ``Condition``, the
# Xform ``<name>`` with ``xformOp:rotateZ:sun_azimuth`` and the variant set "sky", the dome in each variant with its
# picture, intensity and rotation and the sun's intensity at the default elevation, the sun with the maintainer's op
# stack) and the sky pictures, made 2x1 PNGs, under ``r3/assets/looks/hdri/`` (with one unreferenced source picture,
# as the release ships the sources of its sun-masked skies). Nothing of the corpus is read; every number is made up
# except the release's key names, its exposure settings' names and its lamp's.
MADE_EXPOSURE = {"mode": "on", "status": "made", "settings": {"/rtx/post/histogram/enabled": True,
                                                             "/rtx/post/histogram/useExposureClamping": True,
                                                             "/rtx/post/histogram/minEV": 50.0},
                 "read_back": "per rendered frame: the histogram's three settings", "never": None,
                 "comparable_across_conditions": {
                     "mode": "off", "use": "made",
                     "settings": {"/rtx/post/histogram/enabled": False, "/rtx/post/tonemap/op": 6,
                                  "/rtx/post/tonemap/filmIso": 100.0, "/rtx/post/tonemap/cameraShutter": 50.0,
                                  "/rtx/post/tonemap/fNumber": 5.0, "/rtx/post/tonemap/whitepoint": [1.0, 1.0, 1.0]},
                     "note": "made"}}
MADE_LAMP = {"prim_type": "SphereLight", "inputs:intensity": 250000.0, "inputs:radius": 0.1, "inputs:normalize": False,
             "inputs:color": [1.0, 1.0, 1.0], "inputs:enableColorTemperature": False, "shaping": None,
             "mount_frame": "robot base link", "mount_offset_m": [0.0, 0.0, 0.3], "follows": "made",
             "power_rule": "made", "source": "made"}
OPTIONAL_LAMP = "optional (on in rooms with no daylight)"
# Each made condition: its skies {id: (dome intensity, the sun's intensity at the default elevation or None)}, its sun
# ranges (default, low, high) or None, its lamp policy.
MADE_CONDITIONS = {
    "clear_noon": {"skies": {"made_noon": (500.0, 2400.0)}, "sun": {"elevation_deg": (50.0, 40.0, 65.0),
                                                                   "azimuth_deg": (0.0, 0.0, 360.0),
                                                                   "strength": (1.0, 0.8, 1.2)},
                   "lamp": OPTIONAL_LAMP},
    "low_sun": {"skies": {"made_dawn": (450.0, 800.0), "made_dusk": (420.0, 900.0)},
                "sun": {"elevation_deg": (10.0, 6.0, 18.0), "azimuth_deg": (0.0, 0.0, 360.0),
                        "strength": (1.0, 0.8, 1.2)}, "lamp": OPTIONAL_LAMP},
    "overcast": {"skies": {"made_overcast": (300.0, None)}, "sun": None, "lamp": OPTIONAL_LAMP},
    "night": {"skies": {}, "sun": None, "lamp": "required"},
}
MADE_SOURCE_PICTURE = "made_source.png"          # listed in hdri_files, named by no condition
LOOKS = "r3/assets/looks"


def made_png(width: int = 2, height: int = 1, rgb=(120, 160, 220)) -> bytes:
    """A small RGB PNG (a made sky picture)."""
    import struct
    import zlib

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    raw = b"".join(b"\x00" + bytes(rgb) * width for _ in range(height))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def write_condition_layer(path: Path, name: str, skies: Mapping[str, float], sun: bool, sky_files: Mapping[str, str],
                          rotate_deg: float = 15.0, fixed_sun_ops: bool = True,
                          sun_at_default: Optional[Mapping[str, float]] = None) -> Path:
    """A condition layer in the release's shape, written with pxr at ``path`` (``sky_files``: each sky's picture,
    relative to the layer; ``sun_at_default``: the sun intensity each sky variant sets). The op stacks are the corpus
    maintainer's: the pivot ``/World/Condition/<name>`` has ``[rotateZ:sun_azimuth]``; the sun ``[rotateZ:to_x = -90,
    rotateX:elevation, rotateX:horizon = -90]`` (USD applies the last op first: the light shines along local -Z,
    horizon turns it to -Y, the elevation e gives the direction to the sun (0, cos e, sin e), to_x turns that to
    (cos e, 0, sin e), the pivot's azimuth a turns it counter-clockwise from +X); the dome ``[rotateZ:hdri_sun_to_x]``.
    ``fixed_sun_ops`` False leaves the two fixed ops out (a layer whose sun then points elsewhere: 90 - e above the
    plane, a - 90)."""
    from pxr import Sdf, Usd, UsdGeom, UsdLux
    layer = Sdf.Layer.CreateNew(str(path))
    stage = Usd.Stage.Open(layer)
    stage.OverridePrim("/World")
    UsdGeom.Scope.Define(stage, "/World/Condition")
    cond = UsdGeom.Xform.Define(stage, f"/World/Condition/{name}")
    cond.AddRotateZOp(opSuffix="sun_azimuth").Set(0.0)
    if sun:
        light = UsdLux.DistantLight.Define(stage, f"/World/Condition/{name}/sun")
        light.CreateIntensityAttr(1.0)
        light.CreateAngleAttr(0.53)
        light.CreateColorTemperatureAttr(5800.0)
        light.CreateEnableColorTemperatureAttr(True)
        xf = UsdGeom.Xformable(light.GetPrim())
        if fixed_sun_ops:
            xf.AddRotateZOp(opSuffix="to_x").Set(-90.0)
        xf.AddRotateXOp(opSuffix="elevation").Set(0.0)
        if fixed_sun_ops:
            xf.AddRotateXOp(opSuffix="horizon").Set(-90.0)
    if skies:
        vset = cond.GetPrim().GetVariantSets().AddVariantSet("sky")
        for sid, intensity in skies.items():
            vset.AddVariant(sid)
            vset.SetVariantSelection(sid)
            with vset.GetVariantEditContext():
                dome = UsdLux.DomeLight.Define(stage, f"/World/Condition/{name}/sky")
                dome.CreateIntensityAttr(float(intensity))
                dome.CreateTextureFileAttr(Sdf.AssetPath(sky_files[sid]))
                dome.CreateTextureFormatAttr("latlong")
                UsdGeom.Xformable(dome.GetPrim()).AddRotateZOp(opSuffix="hdri_sun_to_x").Set(rotate_deg)
                if sun and sun_at_default and sun_at_default.get(sid) is not None:
                    UsdLux.DistantLight(stage.OverridePrim(f"/World/Condition/{name}/sun")).CreateIntensityAttr(
                        float(sun_at_default[sid]))
        vset.SetVariantSelection(next(iter(skies)))
    layer.Save()
    return path


def made_sun_table(at_default: float, default: float, lo: float, hi: float) -> list:
    """The informative table of a made sky as the release makes its own: the formula at the 2-degree grid of the
    elevation range, rounded to 0.1 (``mapnav_eval.sim.weather.sun_intensity``)."""
    from .sim.weather import sun_intensity
    grid = [lo + 2.0 * k for k in range(int((hi - lo) // 2.0) + 1)]
    return [[e, round(sun_intensity(at_default, default, e, 1.0), 1)] for e in grid]


def write_conditions_catalogue(folder, conditions: Optional[Mapping] = None, exposure: Optional[Mapping] = None,
                               lamp: Mapping = MADE_LAMP, fixed_sun_ops: bool = True) -> Path:
    """A made conditions catalogue at the ROOT ``folder``: ``CONDITIONS.json``, ``r3/assets/looks/conditions/
    <name>.<sha8>.usda`` and ``r3/assets/looks/hdri/<sky>.png``, each pinned by its sha256, every path relative to
    ROOT (``MADE_CONDITIONS`` by default; ``exposure``: every condition's exposure block; ``lamp``: the top-level robot
    lamp block). Returns the folder."""
    folder = Path(folder)
    (folder / LOOKS / "conditions").mkdir(parents=True, exist_ok=True)
    (folder / LOOKS / "hdri").mkdir(exist_ok=True)
    source = folder / LOOKS / "hdri" / MADE_SOURCE_PICTURE
    source.write_bytes(made_png(rgb=(9, 9, 9)))
    hdri = {MADE_SOURCE_PICTURE: {"sha256": hashlib.sha256(source.read_bytes()).hexdigest(), "licence": "CC0 (made)",
                                  "referenced": False}}
    out = {}
    for n, (name, spec) in enumerate((conditions or MADE_CONDITIONS).items()):
        files = {}
        for k, sid in enumerate(spec["skies"]):
            pic = folder / LOOKS / "hdri" / f"{sid}.png"
            pic.write_bytes(made_png(rgb=(100 + k, 150, 200 + n)))
            files[sid] = f"../hdri/{sid}.png"
            hdri[pic.name] = {"sha256": hashlib.sha256(pic.read_bytes()).hexdigest(), "licence": "CC0 (made)",
                              "referenced": True}
        tmp = folder / LOOKS / "conditions" / f"{name}.usda"
        tmp.unlink(missing_ok=True)
        write_condition_layer(tmp, name, {sid: v[0] for sid, v in spec["skies"].items()}, spec["sun"] is not None,
                              files, fixed_sun_ops=fixed_sun_ops,
                              sun_at_default={sid: v[1] for sid, v in spec["skies"].items()})
        sha = hashlib.sha256(tmp.read_bytes()).hexdigest()
        layer = tmp.rename(folder / LOOKS / "conditions" / f"{name}.{sha[:8]}.usda")
        entry = {"layer": layer.relative_to(folder).as_posix(), "layer_sha256": sha, "doc": f"made {name}"}
        if spec["skies"]:
            allowed = {}
            for sid, (dome, at) in spec["skies"].items():
                pic = folder / LOOKS / "hdri" / f"{sid}.png"
                allowed[sid] = {"file": f"{LOOKS}/hdri/{sid}.png", "sha256": hashlib.sha256(pic.read_bytes()).hexdigest(),
                                "licence": "CC0 (made)", "page": None, "derived_from": None, "dome_intensity": dome,
                                "dome_rotateZ_hdri_sun_to_x_deg": 15.0,
                                "sun_intensity_by_elevation": None if spec["sun"] is None else made_sun_table(
                                    at, *spec["sun"]["elevation_deg"]),
                                "sun_intensity_at_default_elevation": at}
            entry["sky"] = {"default": next(iter(spec["skies"])), "allowed": allowed}
        else:
            entry["sky"] = None
        if spec["sun"] is not None:
            entry["sun"] = {k: {"default": v[0], "range": [v[1], v[2]]} for k, v in spec["sun"].items()}
            entry["sun"].update(colour_temperature_k=5800.0, angle_deg=0.53,
                                intensity_default=spec["skies"][entry["sky"]["default"]][1],
                                intensity_per_sky_at_default_elevation={sid: v[1] for sid, v in spec["skies"].items()})
        else:
            entry["sun"] = None
        entry["robot_lamp"] = spec["lamp"]
        entry["exposure"] = json.loads(json.dumps(exposure or MADE_EXPOSURE))
        out[name] = entry
    doc = {"schema": "bim-usd.light-conditions/1", "spec": "made for the tests",
           "paths_relative_to": "ROOT = the folder that holds this CONDITIONS.json",
           "sun_intensity_rule": {"normative": "formula", "formula": "made: the release's"},
           "robot_lamp": dict(lamp), "conditions": out,
           "hdri_files": {"note": "made", "files": dict(sorted(hdri.items()))}}
    (folder / "CONDITIONS.json").write_text(json.dumps(doc, indent=1) + "\n")
    return folder
