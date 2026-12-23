#!/usr/bin/env python3
"""The three jobs of the BIM scene source that need ``pxr``, run in-process with the framework's own locked usd-core
(the venv's ``pxr``; one pxr for every step, DECISIONS fw-26):

    crawl(job)   the composition closure of a W0 root, from local files
    check(job)   what can be checked of an installed stage without Isaac
    remap(job)   binary layers' lab-prefixed asset paths made relative, saved as crate again

Each takes a job dict and returns a dict; they read the corpus's files as data only (layers opened with ``Sdf`` /
``UsdUtils`` / ``Usd.Stage.Open``, never executed), download nothing and write only where ``remap`` is told.

``crawl``: from the root's lab-relative logical path, every sublayer, reference, payload and asset path
(``UsdUtils.ExtractExternalReferences``) is followed, each logical path mapped to the file it names through the
corpus's own links (``links``: the ladder's SYMLINKS.tsv and the asset release's HOPS.tsv, longest prefix first, as the
lab's file system resolves them) and that file checked against its sha256 (``sha``) before it is parsed. An MDL file is
read as text for the textures and the relative modules it names (its ``import``/``using`` of ``.::`` modules and its
string literals that end in an image suffix), which ``ExtractExternalReferences`` does not follow. The answer names
every logical path visited and the file behind it, the files it needs but did not find (``need``: to be extracted and
the crawl run again), the paths it could not resolve (with the layer that named them), and per layer the asset paths
that carry the lab prefix (the remap rewrites those: a text layer by plain text in the scene source, a binary layer
by ``remap``).

``remap``: a binary layer whose asset paths carry the lab prefix, rewritten with ``UsdUtils.ModifyAssetPaths`` to the
same relative paths as the text remap and saved as crate again; the bytes depend on the pxr version, so the pin
records the version and the install refuses another.

``check``: the installed root opened as a stage (every payload loaded): metres per unit, up axis, default prim, the
composition errors, the ``UsdPhysics.Scene`` prims, the enabled colliders, at each probe point (x, y, z_floor) whether
a collider's world box covers (x, y) with its top within ``tolerance_m`` of the floor, and the obstacle census
(``mapnav_eval.stage_truth.census.stage_census``: per class, the elements with no collider).
"""
import hashlib
import os
import re

USD_SUFFIXES = (".usd", ".usda", ".usdc")
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".exr", ".hdr", ".tga", ".tif", ".tiff", ".dds", ".bmp")
MDL_TEXTURE = re.compile(r'"([^"\n]+\.(?:' + "|".join(s[1:] for s in IMAGE_SUFFIXES) + r'))"', re.IGNORECASE)
MDL_MODULE = re.compile(r"\b(?:import|using)\s+((?:\.\.?::)+[A-Za-z_][\w:]*)")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def physical(logical, links):
    """The file a lab-relative logical path names, through the corpus's links (longest prefix first, repeatedly)."""
    p = os.path.normpath(logical)
    for _ in range(64):
        parts = p.split("/")
        for i in range(len(parts), 0, -1):
            pre = "/".join(parts[:i])
            if pre in links:
                rest = parts[i:]
                p = os.path.normpath(links[pre] + ("/" + "/".join(rest) if rest else ""))
                break
        else:
            return p
    raise ValueError(f"link loop at {logical}")


def crawl(job):
    from pxr import UsdUtils
    lab, links, sha, dirs = job["lab"].rstrip("/") + "/", job["links"], job["sha"], job["dirs"]
    found, bad = {}, []

    def locate(phys):
        if phys in found:
            return found[phys]
        for d in dirs:
            p = os.path.join(d, phys)
            if os.path.isfile(p):
                if sha.get(phys) is not None and sha256(p) != sha[phys]:
                    bad.append(phys)
                    continue
                found[phys] = p
                return p
        found[phys] = None
        return None

    visited, need, absent, unresolved, lab_assets, arcs = {}, set(), [], [], {}, {"sub": 0, "ref": 0, "pay": 0, "mdl": 0}
    queue = [(job["start"], None)]
    while queue:
        logical, named_by = queue.pop()
        if logical in visited:
            continue
        phys = physical(logical, links)
        visited[logical] = phys
        if phys not in sha:
            absent.append([logical, phys, named_by])
            continue
        path = locate(phys)
        if path is None:
            need.add(phys)
            continue
        here = os.path.dirname(logical)
        names = []
        if phys.lower().endswith(USD_SUFFIXES):
            try:
                subs, refs, pays = UsdUtils.ExtractExternalReferences(path)
            except Exception as exc:                        # a layer pxr cannot read: reported, never skipped silently
                unresolved.append([logical, f"parse error: {str(exc)[:120]}", named_by])
                continue
            for kind, lst in (("sub", subs), ("ref", refs), ("pay", pays)):
                for a in lst:
                    arcs[kind] += 1
                    names.append(a)
            hits = sorted({a for a in names if a.startswith(lab)})
            if hits:
                with open(path, "rb") as f:
                    binary = f.read(8).startswith(b"PXR-USDC")
                lab_assets[logical] = {"binary": binary, "paths": hits}
        elif phys.lower().endswith(".mdl"):
            with open(path, "r", errors="replace") as f:
                text = f.read()
            for t in MDL_TEXTURE.findall(text):
                arcs["mdl"] += 1
                names.append(t)
            for m in MDL_MODULE.findall(text):
                arcs["mdl"] += 1
                m = m.rstrip(":")                           # "import .::mod::*" names the module mod
                ups = 0
                while m.startswith(".."):
                    ups, m = ups + 1, m[4:] if m.startswith("..::") else m[2:]
                m = m[3:] if m.startswith(".::") else m
                names.append("../" * ups + m.replace("::", "/") + ".mdl" if ups else "./" + m.replace("::", "/") + ".mdl")
        for a in names:
            if not a or a.startswith("@"):
                continue
            if "<UDIM>" in a or "<" in a:
                unresolved.append([logical, a, "a templated path (not followed)"])
                continue
            if a.startswith(lab):
                nl = a[len(lab):]
            elif a.startswith("/") or "://" in a or a.startswith("omniverse:"):
                unresolved.append([logical, a, "an absolute path outside the lab tree"])
                continue
            else:
                nl = os.path.normpath(os.path.join(here, a))
            if nl.startswith(".."):
                unresolved.append([logical, a, "climbs out of the lab tree"])
                continue
            queue.append((nl, logical))
    return {"start": job["start"], "visited": visited, "need": sorted(need), "absent": absent,
            "unresolved": unresolved, "lab_assets": lab_assets, "arcs": arcs, "sha_mismatch": sorted(set(bad))}


def relative_to(lab, here, path):
    """A lab-prefixed asset path as a path relative to the layer's logical folder (``./`` or ``../`` first): the
    rule of the scene source's text remap (``mapnav_eval.scenes.bim.remap_text``)."""
    target = os.path.normpath(path[len(lab):])
    rel = os.path.relpath(target, here or ".")
    return rel if rel.startswith("../") else "./" + rel


def remap(job):
    """Binary layers whose asset paths carry the lab prefix, rewritten with ``UsdUtils.ModifyAssetPaths`` to paths
    relative to each layer's logical folder and saved as crate again (``format=usdc``) at ``dest``."""
    from pxr import Sdf, UsdUtils
    lab = job["lab"].rstrip("/") + "/"
    out = []
    for f in job["files"]:
        layer = Sdf.Layer.OpenAsAnonymous(f["src"])
        if layer is None:
            raise RuntimeError(f"pxr cannot open {f['src']}")
        here, found = os.path.dirname(f["logical"]), []

        def fn(a, here=here, found=found):
            if a.startswith(lab):
                found.append(a)
                return relative_to(lab, here, a)
            return a
        UsdUtils.ModifyAssetPaths(layer, fn)
        os.makedirs(os.path.dirname(f["dest"]), exist_ok=True)
        if not layer.Export(f["dest"], args={"format": "usdc"}):
            raise RuntimeError(f"pxr cannot write {f['dest']}")
        out.append({"logical": f["logical"], "sha256": sha256(f["dest"]), "found": sorted(set(found))})
    return {"files": out}


def check(job):
    from mapnav_eval.stage_truth.census import stage_census
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    stage = Usd.Stage.Open(job["root"], Usd.Stage.LoadAll)
    if stage is None:
        return {"opened": False}
    errors = []
    try:
        errors = [str(e)[:200] for e in stage.GetCompositionErrors()]
    except AttributeError:                               # an older pxr without the call
        errors = None
    physics, colliders, disabled = [], [], 0
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    boxes = []
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Scene):
            physics.append(str(prim.GetPath()))
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            on = UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
            if on is False:
                disabled += 1
                continue
            colliders.append(str(prim.GetPath()))
            if prim.IsA(UsdGeom.Imageable):
                r = cache.ComputeWorldBound(prim).ComputeAlignedRange()
                if not r.IsEmpty():
                    boxes.append((r.GetMin(), r.GetMax()))
    tol = float(job.get("tolerance_m", 0.3))
    probes = []
    for x, y, z in job.get("probes", []):
        hit = [b for b in boxes if b[0][0] <= x <= b[1][0] and b[0][1] <= y <= b[1][1] and abs(b[1][2] - z) <= tol]
        probes.append({"x": x, "y": y, "z_floor": z, "covered": bool(hit)})
    dp = stage.GetDefaultPrim()
    return {"opened": True, "meters_per_unit": UsdGeom.GetStageMetersPerUnit(stage),
            "up_axis": str(UsdGeom.GetStageUpAxis(stage)), "default_prim": str(dp.GetPath()) if dp else None,
            "composition_errors": errors, "physics_scenes": physics, "colliders": len(colliders),
            "colliders_disabled": disabled, "probes": probes, "tolerance_m": tol,
            "obstacle_colliders": stage_census(stage)}


def pxr_version() -> str:
    from pxr import Usd
    return ".".join(str(v) for v in Usd.GetVersion())


def run(command: str, job: dict) -> dict:
    """One job (``crawl``, ``check``, ``remap``) with the pxr version that ran it."""
    out = {"crawl": crawl, "check": check, "remap": remap}[command](job)
    out["pxr_version"] = pxr_version()
    return out
