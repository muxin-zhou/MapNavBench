"""Stage reading shared by the MapLadder exporter and the stage scan (pure OpenUSD: no Kit, no GPU).

Nothing here names an area, a place or a class: classes are whatever labels the stage carries (USD semantics of a
given type, `class` by default), objects are the prims that carry such a label, and every number comes from the
stage. Used by `export_isaac.py` (inside Isaac Sim) and by `scan_stage.py` (the bundled OpenUSD python).
"""
import hashlib
import json
import math
import os
import re

from pxr import Gf, Usd, UsdGeom

# PROMPT.md G.1, quoted in the table's order: the rows of class names and their roles (the document's vocabulary, not
# an area's). A name is normalised (lower case, letters only, a final "s" dropped) and takes the role of the first row
# that lists it; every other name is an occluder (G.1's last row, "every other name (no match)"). G.1 has two occluder
# rows (the listed names below and "no match"); the class table writes `occluder` for both and the engine tells them
# apart by the name.
G1_ROWS = [
    (('road', 'street', 'carriageway', 'roadway'), 'road'),
    (('parking', 'parkinglot', 'carpark', 'parkingspace'), 'parking'),
    (('roadline', 'road line', 'lane', 'lanemarking', 'marking'), 'road_line'),
    (('sidewalk', 'pavement', 'footway', 'walkway', 'footpath', 'path', 'plaza', 'floor', 'flooring'), 'sidewalk'),
    (('grass', 'lawn', 'turf', 'green', 'greenarea', 'greenspace'), 'lawn'),
    (('ground', 'terrain', 'soil', 'gravel', 'sand'), 'open_ground'),
    (('door', 'doorway', 'gate', 'gateway', 'opening'), 'opening'),
    (('ceiling',), 'occluder'),
    (('exterior', 'outside', 'void'), 'none'),
    (('building', 'house', 'roof'), 'building'),
    (('wall', 'partition', 'window'), 'wall'),
    (('fence', 'guardrail', 'guard rail', 'railing'), 'fence'),
    (('water', 'waterbody', 'river', 'lake', 'pond', 'sea'), 'water'),
    (('bridge',), 'bridge'),
    (('railtrack', 'rail track'), 'barrier'),
    (('vegetation', 'tree', 'plant', 'foliage', 'shrub', 'bush'), 'vegetation'),
    (('pole', 'traffic light', 'traffic sign', 'static', 'dynamic', 'other', 'vehicles', 'vehicle', 'car', 'truck',
      'bus', 'train', 'motorcycle', 'bicycle', 'pedestrian', 'person', 'rider', 'sky', 'unlabeled'), 'occluder'),
]
OCCLUDER = 'occluder'
NONE_ROLE = 'none'   # not part of the area (G.1: exterior, outside, void)
OPENING_ROLE = 'opening'   # G.1: door, doorway, gate, gateway, opening (painted into the class raster, 1.2 item 4)
# 1.2 item 3: "prims of the `ceiling` role and the sky hidden" (the G.1 names, normalised)
HIDDEN_CLASS_NAMES = ('ceiling', 'sky')
# the roles an opening's footprint is extended through (exporter 1.3.1): the barriers of G.1 a door stands in
OPENING_THROUGH_ROLES = ('wall', 'building', 'fence', 'barrier')
# the roles painted into the class raster where their prims stand at a walker's height (exporter 1.3.4, 1.2 item 4):
# the same barriers of G.1
BARRIER_ROLES = OPENING_THROUGH_ROLES
# the class of the pixels where the camera meets no geometry (1.2 items 3-4; G.1 row `none`); exporter 1.3
VOID_CLASS = 'void'
# roles that are ground surfaces, not objects (1.3: env_objects lists scene objects standing on the ground)
SURFACE_ROLES = ('road', 'parking', 'road_line', 'sidewalk', 'lawn', 'open_ground')
# roles whose labelled prims are not objects: the ground surfaces and what is not part of the area
NOT_OBJECT_ROLES = SURFACE_ROLES + (NONE_ROLE,)


def norm_class_name(s):
    s = re.sub(r'[^a-z]', '', str(s).lower())
    return s[:-1] if s.endswith('s') and len(s) > 1 else s


def g1_role(name):
    n = norm_class_name(name)
    for names, role in G1_ROWS:
        if n in {norm_class_name(x) for x in names}:
            return role
    return OCCLUDER


# ---------------------------------------------------------------------------------------------------------------------
def class_label(prim, sem_type='class'):
    """The prim's own label of the given semantic type: UsdSemantics LabelsAPI (`semantics:labels:<type>`) or the
    legacy SemanticsAPI (`semantic:<instance>:params:semanticType` == type). None when the prim carries none."""
    schemas = prim.GetAppliedSchemas()
    if not schemas:
        return None
    if ('SemanticsLabelsAPI:' + sem_type) in schemas:
        a = prim.GetAttribute('semantics:labels:' + sem_type)
        v = a.Get() if a else None
        if v:
            return str(v[0])
    for s in schemas:
        if s.startswith('SemanticsAPI:'):
            inst = s.split(':', 1)[1]
            t = prim.GetAttribute('semantic:%s:params:semanticType' % inst)
            if t and t.Get() == sem_type:
                d = prim.GetAttribute('semantic:%s:params:semanticData' % inst).Get()
                if d:
                    return str(d)
    return None


def _is_hidden(prim):
    img = UsdGeom.Imageable(prim)
    if not img:
        return False
    vis = img.GetVisibilityAttr().Get()
    pur = img.GetPurposeAttr().Get()
    return vis == UsdGeom.Tokens.invisible or pur in (UsdGeom.Tokens.guide, UsdGeom.Tokens.proxy)


def scan_labels(stage, root_path='/', sem_type='class', hidden_paths=()):
    """Walk the stage once. Returns (labelled, instancers): labelled = [(prim, label)] for every visible prim that
    carries its own label of `sem_type` (instance proxies included); instancers = every visible PointInstancer (its
    prototypes are not placed objects and are not walked)."""
    root = stage.GetPrimAtPath(root_path) if root_path != '/' else stage.GetPseudoRoot()
    pred = Usd.TraverseInstanceProxies(Usd.PrimIsActive & Usd.PrimIsDefined & ~Usd.PrimIsAbstract)
    it = iter(Usd.PrimRange(root, pred))
    labelled, instancers = [], []
    hidden = tuple(str(h) for h in hidden_paths)
    for prim in it:
        p = str(prim.GetPath())
        if hidden and any(p == h or p.startswith(h + '/') for h in hidden):
            it.PruneChildren()
            continue
        if _is_hidden(prim):
            it.PruneChildren()
            continue
        if prim.IsA(UsdGeom.PointInstancer):
            instancers.append(prim)
            it.PruneChildren()
            continue
        lab = class_label(prim, sem_type)
        if lab:
            labelled.append((prim, lab))
    return labelled, instancers


def _arc_assets(prim):
    """Asset names of the reference and payload arcs authored on this prim itself (file stems; for an internal
    reference, the referenced prim's name)."""
    out = []
    # every spec of the prim stack belongs to this prim (in whatever namespace its layer uses), so every reference or
    # payload list found there is an arc that targets this prim; arcs of ancestors are in their own stacks
    for spec in prim.GetPrimStack():
        for lst in (spec.referenceList, spec.payloadList):
            try:
                items = lst.ApplyOperations([])
            except Exception:  # noqa
                items = list(lst.GetAddedOrExplicitItems())
            for r in items or []:
                if r.assetPath:
                    out.append(os.path.splitext(os.path.basename(r.assetPath))[0])
                elif r.primPath and not r.primPath.isEmpty:
                    out.append(r.primPath.name)
    return out


class AssetNamer:
    """name = the asset that the labelled prim (or its nearest ancestor that holds no other labelled prim)
    references; else the prim's own name. An ancestor holding several labelled prims is a container of placed
    assets (a level, a group, the scene itself), and its reference names no single asset."""

    def __init__(self, labelled_paths):
        self.count = {}
        for p in labelled_paths:
            q = p
            while True:
                self.count[q] = self.count.get(q, 0) + 1
                if q.IsRootPrimPath() or q.IsAbsoluteRootPath():
                    break
                q = q.GetParentPath()

    def name(self, prim):
        q = prim
        while q and q.IsValid() and not q.IsPseudoRoot():
            if self.count.get(q.GetPath(), 0) > 1:
                break
            arcs = _arc_assets(q)
            if arcs:
                return arcs[0]
            q = q.GetParent()
        return prim.GetName()


def stable_id(key):
    """A unique, stable id string for a prim path (or an instancer path with an instance index)."""
    return hashlib.sha256(key.encode('utf-8')).hexdigest()[:16]


def _rot_angles(axes):
    """[pitch, yaw, roll] in degrees from three orthogonal world axis vectors of a box (x, y, z, unit length):
    yaw turns +x toward +y (about +z), pitch raises the box's x axis above the horizontal, roll turns its y axis
    about its x axis; R = Rz(yaw) Ry(-pitch) Rx(roll) in column-vector form."""
    x, y, z = axes
    yaw = math.degrees(math.atan2(x[1], x[0]))
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, x[2]))))
    roll = math.degrees(math.atan2(y[2], z[2]))
    return [pitch, yaw, roll]


def oriented_box(local_range, l2w):
    """Centre, half extents (metres in the box's own axes) and [pitch, yaw, roll] of a local range under a
    local-to-world matrix (row-vector USD convention: row i is the image of axis i)."""
    mid = local_range.GetMidpoint()
    size = local_range.GetSize()
    c = l2w.Transform(mid)
    axes, ext = [], []
    for i in range(3):
        v = Gf.Vec3d(0, 0, 0)
        v[i] = 1.0
        w = l2w.TransformDir(v)
        n = w.GetLength()
        ext.append(0.5 * size[i] * n)
        axes.append(w / n if n > 0 else w)
    # a mirrored transform keeps a right-handed box: flip y so that x, y, z stay right-handed
    if Gf.Dot(Gf.Cross(axes[0], axes[1]), axes[2]) < 0:
        axes[1] = -axes[1]
    return [c[0], c[1], c[2]], ext, _rot_angles(axes)


def mesh_points(prim, xf, time=Usd.TimeCode.Default(), to_frame=None):
    """Points of the visible meshes under prim (guide and proxy purposes excluded), in world coordinates or, with
    to_frame (a matrix), in that frame (point * L2W(mesh) * to_frame): an (n, 3) float64 array, or None."""
    import numpy as np
    out = []
    it = iter(Usd.PrimRange(prim, Usd.TraverseInstanceProxies(
        Usd.PrimIsActive & Usd.PrimIsDefined & ~Usd.PrimIsAbstract)))
    for q in it:
        if q.IsA(UsdGeom.Imageable):
            im = UsdGeom.Imageable(q)
            if im.GetVisibilityAttr().Get(time) == UsdGeom.Tokens.invisible or \
                    im.GetPurposeAttr().Get(time) in (UsdGeom.Tokens.guide, UsdGeom.Tokens.proxy):
                it.PruneChildren()
                continue
        if not q.IsA(UsdGeom.Mesh):
            continue
        pts = UsdGeom.Mesh(q).GetPointsAttr().Get(time)
        if pts is None or len(pts) == 0:
            continue
        M = xf.GetLocalToWorldTransform(q)
        if to_frame is not None:
            M = M * to_frame
        A = np.array(M, dtype=np.float64)
        out.append(np.asarray(pts, dtype=np.float64) @ A[:3, :3] + A[3, :3])
    return np.concatenate(out) if out else None


def hull_points(P):
    """The vertices of the 3D convex hull of P (all of P when it is small or degenerate): an affine map keeps them
    the extreme points, so a box fitted to them after any instance transform is the box of all points."""
    if P is None or len(P) <= 64:
        return P
    try:
        from scipy.spatial import ConvexHull
        return P[ConvexHull(P, qhull_options='QJ').vertices]
    except Exception:  # noqa
        return P


def _rect_at(h, a):
    import numpy as np
    c, s = math.cos(a), math.sin(a)
    q = h @ np.array([[c, -s], [s, c]])
    lo, hi = q.min(0), q.max(0)
    return float((hi - lo).prod()), lo, hi


def fit_upright_box(xy, prior_yaw_deg, prefer_prior_within=0.05):
    """The upright box of a set of XY points: the minimum-area rectangle (rotating calipers over the convex hull),
    unless it is less than prefer_prior_within smaller than the tightest rectangle at the prior yaw (near-symmetric
    things: trees, round or square props), in which case the prior yaw is kept. Of the two equivalent descriptions
    (yaw, yaw + 90 with the half sizes swapped) the one nearer the prior yaw is returned.
    Returns centre (x, y), half sizes (along the box's x and y), yaw in degrees in (-90, 90], and 'min_area' or
    'prior_yaw'."""
    import numpy as np
    c0 = xy.mean(0)
    p = xy - c0
    try:
        from scipy.spatial import ConvexHull
        h = p[ConvexHull(p).vertices]
    except Exception:  # noqa  (collinear or too few points)
        h = p
    best = None
    if len(h) >= 3:
        e = np.diff(np.vstack([h, h[:1]]), axis=0)
        for a in np.unique(np.round(np.arctan2(e[:, 1], e[:, 0]) % (math.pi / 2), 9)):
            area, lo, hi = _rect_at(h, a)
            if best is None or area < best[0]:
                best = (area, a, lo, hi)
    pa = math.radians(prior_yaw_deg)
    parea, plo, phi = _rect_at(h, pa)
    if best is None or best[0] >= (1.0 - prefer_prior_within) * parea:
        area, a, lo, hi, how = parea, pa, plo, phi, 'prior_yaw'
    else:
        area, a, lo, hi = best
        how = 'min_area'
    mid = 0.5 * (lo + hi)
    half = 0.5 * (hi - lo)
    c, s = math.cos(a), math.sin(a)
    centre = c0 + mid[0] * np.array([c, s]) + mid[1] * np.array([-s, c])
    yaw = math.degrees(a)
    # the description nearest the prior yaw (a box is the same box turned by 90 degrees with its sizes swapped)
    cands = []
    for k in range(4):
        y = (yaw + 90.0 * k + 90.0) % 180.0 - 90.0
        hx, hy = (half[0], half[1]) if k % 2 == 0 else (half[1], half[0])
        d = abs((y - prior_yaw_deg + 90.0) % 180.0 - 90.0)
        cands.append((round(d, 9), y, hx, hy))
    d, y, hx, hy = min(cands)
    if y <= -90.0:
        y += 180.0
    return [float(centre[0]), float(centre[1])], [float(hx), float(hy)], float(y), how


def yaw_change(a, b):
    """Smallest difference of two box yaws in degrees, boxes being symmetric under a half turn: 0..90."""
    d = abs((a - b) % 180.0)
    return min(d, 180.0 - d) if d <= 180.0 else d


def world_aabb(local_range, l2w):
    r = Gf.BBox3d(local_range, l2w).ComputeAlignedRange()
    return [r.GetMin()[i] for i in range(3)], [r.GetMax()[i] for i in range(3)]


def display_name(prim):
    """1.3.3 (PROMPT.md 1.2 item 5): the thing's own name as the stage gives it: the prim's USD displayName metadata,
    else a string or token attribute `name` or `displayName` authored on the prim, else '' (empty)."""
    if prim is None or not prim.IsValid():
        return ''
    v = None
    try:
        v = prim.GetMetadata('displayName')
    except Exception:
        v = None
    if not v and hasattr(prim, 'GetDisplayName'):
        try:
            v = prim.GetDisplayName()
        except Exception:
            v = None
    if v and str(v).strip():
        return str(v).strip()
    for nm in ('name', 'displayName'):
        a = prim.GetAttribute(nm)
        if a and a.HasAuthoredValue():
            val = a.Get()
            if isinstance(val, str) and val.strip():
                return val.strip()
    return ''


def collect_objects(stage, labelled, instancers, sem_type='class', time=Usd.TimeCode.Default(),
                    skip_roles=NOT_OBJECT_ROLES, keep=None, mpu=1.0, box_fit='prim', stats=None):
    """One record per labelled prim (not a ground surface) and per point instance whose prototype carries a label.
    `keep(aabb_min, aabb_max) -> bool` filters by the world box (e.g. within a margin of a frame).
    Lengths are converted to metres with the stage's metersPerUnit `mpu`.
    box_fit 'prim': the box of the prim's own axes (its untransformed bound under its world transform).
    box_fit 'mesh': an upright box fitted to the XY points of the thing's meshes in the world frame (fit_upright_box:
    minimum-area rectangle, the prim's yaw kept for near-symmetric things), z from the world bounds, pitch = roll = 0;
    the prim box when the thing has no mesh points. `stats` (a dict) receives the counts."""
    if stats is None:
        stats = {}
    stats.update({'box_fit': box_fit, 'objects': 0, 'min_area': 0, 'prior_yaw': 0, 'no_mesh_points_prim_box': 0,
                  'empty_bound_from_mesh_points': 0,
                  'yaw_changed_over_5deg': 0, 'yaw_changed_over_5deg_by_class': {}, 'largest_changes': []})
    cache = UsdGeom.BBoxCache(time, [UsdGeom.Tokens.default_, UsdGeom.Tokens.render], useExtentsHint=True)
    xf = UsdGeom.XformCache(time)
    namer = AssetNamer([p.GetPath() for p, _ in labelled])
    out = []

    def rec(key, name, label, rng, l2w, path, kind, points_fn=None, display=''):
        if rng.IsEmpty():
            # 1.3: an empty USD bound with mesh points below (a Mesh prim nested in a Mesh prim: BBoxCache does not
            # descend into a gprim's children) takes the bound of those points (--box-fit mesh only)
            P = points_fn() if (box_fit == 'mesh' and points_fn is not None) else None
            if P is None or len(P) < 3:
                return
            import numpy as np
            inv = l2w.GetInverse()
            A = np.array(inv, dtype=np.float64)
            L = P @ A[:3, :3] + A[3, :3]
            rng = Gf.Range3d(Gf.Vec3d(*L.min(0).tolist()), Gf.Vec3d(*L.max(0).tolist()))
            stats['empty_bound_from_mesh_points'] = stats.get('empty_bound_from_mesh_points', 0) + 1
        lo, hi = world_aabb(rng, l2w)
        lo = [v * mpu for v in lo]
        hi = [v * mpu for v in hi]
        if keep is not None and not keep(lo, hi):
            return
        c, e, rot = oriented_box(rng, l2w)
        t = l2w.ExtractTranslation()
        ent = {'id': stable_id(key), 'name': name, 'display_name': display or '', 'type': label,
               'bbox_centre': [round(v * mpu, 4) for v in c], 'bbox_extent': [round(v * mpu, 4) for v in e],
               'bbox_rotation': [round(v, 3) for v in rot],
               'transform': {'x': round(t[0] * mpu, 4), 'y': round(t[1] * mpu, 4), 'z': round(t[2] * mpu, 4),
                             'pitch': round(rot[0], 3), 'yaw': round(rot[1], 3), 'roll': round(rot[2], 3)},
               'prim_path': path, 'source': kind}
        stats['objects'] += 1
        if box_fit == 'mesh':
            P = points_fn() if points_fn is not None else None
            if P is None or len(P) < 3:
                stats['no_mesh_points_prim_box'] += 1
            else:
                cxy, hxy, yaw, how = fit_upright_box(P[:, :2], rot[1])
                stats[how] += 1
                ent['bbox_centre'] = [round(cxy[0] * mpu, 4), round(cxy[1] * mpu, 4), round(0.5 * (lo[2] + hi[2]), 4)]
                ent['bbox_extent'] = [round(hxy[0] * mpu, 4), round(hxy[1] * mpu, 4), round(0.5 * (hi[2] - lo[2]), 4)]
                ent['bbox_rotation'] = [0.0, round(yaw, 3), 0.0]
                d = yaw_change(yaw, rot[1])
                if d > 5.0:
                    stats['yaw_changed_over_5deg'] += 1
                    byc = stats['yaw_changed_over_5deg_by_class']
                    byc[label] = byc.get(label, 0) + 1
                    stats['largest_changes'].append(
                        (round(d, 2), ent['id'], name, round(rot[1], 2), round(yaw, 2),
                         [round(2 * v * mpu, 2) for v in e[:2]], [round(2 * v * mpu, 2) for v in hxy]))
        out.append(ent)

    for prim, label in labelled:
        if g1_role(label) in skip_roles:
            continue
        rng = cache.ComputeUntransformedBound(prim).ComputeAlignedRange()
        rec(str(prim.GetPath()), namer.name(prim), label, rng, xf.GetLocalToWorldTransform(prim),
            str(prim.GetPath()), 'prim', points_fn=(lambda p=prim: mesh_points(p, xf, time)),
            display=display_name(prim))

    for inst in instancers:
        pi = UsdGeom.PointInstancer(inst)
        protos = [stage.GetPrimAtPath(t) for t in pi.GetPrototypesRel().GetTargets()]
        pinfo = []
        for pr in protos:
            lab = None
            if pr and pr.IsValid():
                for q in Usd.PrimRange(pr):
                    lab = class_label(q, sem_type)
                    if lab:
                        break
            if not lab or g1_role(lab) in skip_roles:
                pinfo.append(None)
                continue
            arcs = []
            q = pr
            for q in Usd.PrimRange(pr):
                arcs = _arc_assets(q)
                if arcs:
                    break
            nm = arcs[0] if arcs else pr.GetName()
            hull = None
            if box_fit == 'mesh':   # the prototype's points in its root's frame (instance matrices act on them)
                hull = hull_points(mesh_points(pr, xf, time, to_frame=xf.GetLocalToWorldTransform(pr).GetInverse()))
            pinfo.append((lab, nm, cache.ComputeUntransformedBound(pr).ComputeAlignedRange(), hull,
                          display_name(pr)))
        idx = pi.GetProtoIndicesAttr().Get(time)
        if idx is None or len(idx) == 0:
            continue
        mats = pi.ComputeInstanceTransformsAtTime(time, time)
        w = xf.GetLocalToWorldTransform(inst)
        mask = pi.ComputeMaskAtTime(time)
        for k, (pidx, m) in enumerate(zip(idx, mats)):
            if mask is not None and len(mask) and not mask[k]:
                continue
            info = pinfo[pidx] if 0 <= pidx < len(pinfo) else None
            if info is None:
                continue
            lab, nm, rng, hull, dn = info
            M = Gf.Matrix4d(m) * w

            def pts(h=hull, M=M):
                if h is None:
                    return None
                import numpy as np
                A = np.array(M, dtype=np.float64)
                return h @ A[:3, :3] + A[3, :3]

            rec('%s[%d]' % (inst.GetPath(), k), nm, lab, rng, M, '%s[%d]' % (inst.GetPath(), k), 'point_instance',
                points_fn=pts, display=dn)
    ids = [o['id'] for o in out]
    if len(set(ids)) != len(ids):
        raise RuntimeError('object ids are not unique')
    stats['largest_changes'] = sorted(stats['largest_changes'], reverse=True)[:12]
    return out


# ---------------------------------------------------------------------------------------------------------------------
def opening_prims(stage_path, sem_type='class', time=Usd.TimeCode.Default()):
    """1.2 item 4 (exporter 1.3.1): every prim whose class label normalises to a name of G.1's opening row (door,
    doorway, gate, gateway, opening), ACTIVE OR INACTIVE, with its footprint from its mesh points. The stage is opened
    on its own (never the capture stage): the traversal drops the active predicate (instance proxies included), so an
    inactive prim is found by its own label; its children are not composed while it is inactive, so the session layer of
    this stage makes every inactive opening prim active before its meshes are read. Neither the stage file nor the
    rendered stage changes. An opening prim below an inactive ancestor is not composed at all and is not found.
    Returns [{path, label, active, centre_m, size_m [long, short], long_axis_deg, corners_m, points}] sorted by path, and
    the number of inactive prims met (their subtrees not composed)."""
    import numpy as np
    from pxr import Sdf
    st = Usd.Stage.Open(stage_path)
    mpu = UsdGeom.GetStageMetersPerUnit(st)
    pred = Usd.TraverseInstanceProxies(Usd.PrimIsDefined & ~Usd.PrimIsAbstract)
    found, inactive = [], 0
    for p in Usd.PrimRange(st.GetPseudoRoot(), pred):
        if not p.IsActive():
            inactive += 1
        lab = class_label(p, sem_type)
        if lab and g1_role(lab) == OPENING_ROLE:
            found.append((str(p.GetPath()), lab, bool(p.IsActive())))
    sess = st.GetSessionLayer()
    with Sdf.ChangeBlock():
        for path, lab, act in found:
            if not act:
                Sdf.CreatePrimInLayer(sess, path).active = True
    xf = UsdGeom.XformCache(time)
    out = []
    for path, lab, act in sorted(found):
        P = mesh_points(st.GetPrimAtPath(path), xf, time)
        rec = {'path': path, 'label': lab, 'active': act}
        if P is None or len(P) < 3:
            rec['points'] = 0
            out.append(rec)
            continue
        xy = P[:, :2] * mpu
        c, h, yaw, _ = fit_upright_box(xy, 0.0, prefer_prior_within=0.0)
        a = math.radians(yaw)
        ex = np.array([math.cos(a), math.sin(a)])
        ey = np.array([-math.sin(a), math.cos(a)])
        if h[0] >= h[1]:
            el, es, hl, hs = ex, ey, h[0], h[1]
        else:
            el, es, hl, hs = ey, ex, h[1], h[0]
        cc = np.array(c)
        corners = [cc + sl * hl * el + ss * hs * es for sl, ss in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        rec.update({'centre_m': [round(float(c[0]), 4), round(float(c[1]), 4)],
                    'size_m': [round(2 * float(hl), 4), round(2 * float(hs), 4)],
                    'long_axis_deg': round(math.degrees(math.atan2(el[1], el[0])) % 180.0, 3),
                    'corners_m': [[round(float(q[0]), 4), round(float(q[1]), 4)] for q in corners],
                    'z_m': [round(float(P[:, 2].min() * mpu), 3), round(float(P[:, 2].max() * mpu), 3)],
                    'points': int(len(P))})
        out.append(rec)
    return out, inactive


# ---------------------------------------------------------------------------------------------------------------------
def subtree_triangles(prim, xf, time=Usd.TimeCode.Default(), prune_paths=(), to_frame=None):
    """The triangles of the visible meshes under prim (guide and proxy purposes excluded, as mesh_points; the subtrees
    of the prims in prune_paths other than prim itself left out), fan-triangulated, in world coordinates (stage units)
    or, with to_frame (a matrix), in that frame (point * L2W(mesh) * to_frame): an (n, 3, 3) float64 array. A mesh
    whose indices name a point it does not hold is left out."""
    import numpy as np
    out = []
    it = iter(Usd.PrimRange(prim, Usd.TraverseInstanceProxies(
        Usd.PrimIsActive & Usd.PrimIsDefined & ~Usd.PrimIsAbstract)))
    for q in it:
        if q != prim and q.GetPath() in prune_paths:
            it.PruneChildren()
            continue
        if q.IsA(UsdGeom.Imageable):
            im = UsdGeom.Imageable(q)
            if im.GetVisibilityAttr().Get(time) == UsdGeom.Tokens.invisible or \
                    im.GetPurposeAttr().Get(time) in (UsdGeom.Tokens.guide, UsdGeom.Tokens.proxy):
                it.PruneChildren()
                continue
        if not q.IsA(UsdGeom.Mesh):
            continue
        m = UsdGeom.Mesh(q)
        pts, cnt, idx = (m.GetPointsAttr().Get(time), m.GetFaceVertexCountsAttr().Get(time),
                         m.GetFaceVertexIndicesAttr().Get(time))
        if pts is None or not len(pts) or cnt is None or not len(cnt) or idx is None or not len(idx):
            continue
        cnt = np.asarray(cnt, dtype=np.int64)
        idx = np.asarray(idx, dtype=np.int64)
        if int(cnt.sum()) != len(idx) or int(idx.min()) < 0 or int(idx.max()) >= len(pts):
            continue
        M = xf.GetLocalToWorldTransform(q)
        if to_frame is not None:
            M = M * to_frame
        A = np.array(M, dtype=np.float64)
        P = np.asarray(pts, dtype=np.float64) @ A[:3, :3] + A[3, :3]
        start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
        tris = []
        for k in sorted(int(v) for v in np.unique(cnt) if v >= 3):
            f = start[cnt == k]
            for j in range(1, k - 1):
                tris.append(np.stack([idx[f], idx[f + j], idx[f + j + 1]], 1))
        if tris:
            out.append(P[np.concatenate(tris)])
    return np.concatenate(out) if out else np.zeros((0, 3, 3))


def barrier_triangles(stage, labelled, frame, mpu=1.0, material_labels=(), realise=(), sem_type='class',
                      time=Usd.TimeCode.Default()):
    """1.2 item 4 (exporter 1.3.4): the surfaces of every thing of a barrier role (G.1: wall, building, fence, barrier)
    whose triangles meet the frame, as the class raster names its meshes: each labelled prim's visible meshes (the
    subtrees of the other labelled prims below it left out: they carry their own label), each mesh the material map
    labels (`material_labels`: [(mesh path, label, material)]), and each realised point instance (`realise`: [(the
    instancer's path, the instance's index, the prototype's path, the instance's matrix)]) whose prototype carries a
    barrier label (its first label, as the object list takes it), its prototype's meshes under the instance's matrix.
    Returns [{'path', 'label', 'tris': (n, 3, 3) world metres}] in the order of the paths."""
    import numpy as np
    x0, y0, x1, y1 = frame
    xf = UsdGeom.XformCache(time)
    paths = {p.GetPath() for p, _ in labelled}

    def meets(T):
        T = T * mpu
        if not len(T):
            return T
        lo, hi = T[..., :2].min(1), T[..., :2].max(1)
        return T[(hi[:, 0] >= x0) & (lo[:, 0] <= x1) & (hi[:, 1] >= y0) & (lo[:, 1] <= y1)]

    out = []
    for prim, lab in labelled:
        if g1_role(lab) in BARRIER_ROLES:
            out.append((str(prim.GetPath()), lab, meets(subtree_triangles(prim, xf, time, paths))))
    for path, lab, _ in material_labels:
        if g1_role(lab) in BARRIER_ROLES:
            out.append((str(path), lab, meets(subtree_triangles(stage.GetPrimAtPath(path), xf, time, paths))))
    labels = {}
    for ipath, k, proto, M in realise:
        if proto not in labels:
            pr = stage.GetPrimAtPath(proto)
            labels[proto] = next((lab for lab in (class_label(q, sem_type) for q in Usd.PrimRange(pr)) if lab),
                                 None) if pr else None
        lab = labels[proto]
        if lab and g1_role(lab) in BARRIER_ROLES:
            pr = stage.GetPrimAtPath(proto)
            T = subtree_triangles(pr, xf, time, to_frame=xf.GetLocalToWorldTransform(pr).GetInverse() * M)
            out.append(('%s[%d]' % (ipath, k), lab, meets(T)))
    return [{'path': p, 'label': lab, 'tris': T} for p, lab, T in sorted(out, key=lambda r: r[0]) if len(T)]


# ---------------------------------------------------------------------------------------------------------------------
def _entry_names(e):
    return [e] if isinstance(e, str) else [e.get('name', '')] + list(e.get('aliases', []) or [])


def build_class_table(labels, template=None, source=None, void=True):
    """class_table.json (PROMPT.md 1.3) for the given label names: id 0 = unlabelled; a label whose normalised name
    equals a name or alias of a template entry keeps that entry's id (and the template's spellings as aliases when
    they differ); every other label gets the next free id. Every class gets its G.1 role explicitly.
    void (exporter 1.3): the class `void` (role none) of the pixels where the camera meets no geometry, with the next
    free id after every label; a stage label that normalises to `void` is that class (no second entry)."""
    ct = _build_class_table(labels, template, source)
    if void and void_class_id(ct) is None:
        nxt = max(int(k) for k in ct['classes']) + 1
        ct['classes'][str(nxt)] = {'name': VOID_CLASS, 'aliases': [], 'role': NONE_ROLE}
    return ct


def void_class_id(class_table):
    """The id of the class `void` (a name or alias that normalises to "void"), or None."""
    for k, e in sorted(class_table['classes'].items(), key=lambda kv: int(kv[0])):
        if any(norm_class_name(n) == VOID_CLASS for n in _entry_names(e)):
            return int(k)
    return None


def label_chains(labelled):
    """The label chains of the stage: for every labelled prim, the labels of its labelled ancestors and its own
    (root first). Returns {frozenset of the chain's normalised labels: {the normalised own labels of the prims with
    that chain}}: Replicator gives a mesh the labels of its prim and of every ancestor joined by commas, so the set
    of a semantic id's labels names the chain, and the chain names the label that the prim itself carries."""
    own = {}
    for p, lab in labelled:
        own[p.GetPath()] = lab
    out = {}
    for path, lab in own.items():
        chain = [own[q] for q in path.GetPrefixes() if q in own]
        out.setdefault(frozenset(norm_class_name(x) for x in chain), set()).add(norm_class_name(lab))
    return out


def choose_label(tokens, known, chains):
    """The class label of one semantic id whose Replicator label list is `tokens` (the labels of a prim and of its
    ancestors, comma-separated; the list order is NOT the hierarchy: Isaac Sim 5.1 listed a mesh's own label before
    its parent's in the exporter test and an ancestor's first in the indoor probe; both fit alphabetical order). Only
    labels of the class table count (`known(name) -> bool`). Deterministic, in this order:
    1. one label of the class table: that label;
    2. several: the label that the prim itself carries, i.e. the own (deepest) label of the stage's label chain
       whose label set equals these labels (label_chains), when that is unique;
    3. else the own label of the longest chains whose label sets lie within these labels, when that is unique;
    4. else the last listed label of the class table (1.2's rule; only a fixed tie-break).
    Returns (label or None, rule)."""
    ks = []
    for t in tokens:
        if known(t) and t not in ks:
            ks.append(t)
    if not ks:
        return None, 'no label of the class table'
    if len(ks) == 1:
        return ks[0], 'single label'
    norms = frozenset(norm_class_name(t) for t in ks)

    def pick(own, rule):
        if own and len(own) == 1:
            o = next(iter(own))
            for t in ks:
                if norm_class_name(t) == o:
                    return t, rule
        return None

    hit = pick(chains.get(norms) if chains else None,
               "the prim's own label (the deepest label of the stage's label chain with exactly these labels)")
    if hit:
        return hit
    if chains:
        subs = [k for k in chains if k <= norms]
        if subs:
            n = max(len(k) for k in subs)
            hit = pick(set().union(*[chains[k] for k in subs if len(k) == n]),
                       "the prim's own label (the deepest label of the longest stage label chain within these labels)")
            if hit:
                return hit
    return ks[-1], 'the last listed label of the class table (no unique label chain; a fixed tie-break)'


def _build_class_table(labels, template=None, source=None):
    tmpl = {}
    if template:
        with open(template) as f:
            tmpl = {int(k): v for k, v in json.load(f)['classes'].items()}
    classes = {}
    unl = ['unlabelled'] + [n for n in _entry_names(tmpl.get(0, 'Unlabeled')) if n.lower() != 'unlabelled']
    classes[0] = {'name': unl[0], 'aliases': unl[1:] + ['BACKGROUND', 'UNLABELLED'], 'role': OCCLUDER}
    used = {0}
    pending = []
    for lab in sorted(set(labels), key=lambda s: (norm_class_name(s), s)):
        tid = next((i for i, e in sorted(tmpl.items()) if i != 0 and i not in used and
                    any(norm_class_name(n) == norm_class_name(lab) for n in _entry_names(e))), None)
        if tid is None:
            pending.append(lab)
            continue
        used.add(tid)
        aliases = [n for n in _entry_names(tmpl[tid]) if n != lab]
        classes[tid] = {'name': lab, 'aliases': aliases, 'role': _role_of_names([lab] + aliases)}
    nxt = max(list(tmpl) + [0]) + 1
    for lab in pending:
        while nxt in used:
            nxt += 1
        used.add(nxt)
        classes[nxt] = {'name': lab, 'aliases': [], 'role': _role_of_names([lab])}
    return {'source': source or 'class labels of the stage', 'classes': {str(k): classes[k] for k in sorted(classes)}}


def _role_of_names(names):
    for n in names:
        r = g1_role(n)
        if r != OCCLUDER:
            return r
    return OCCLUDER


def label_to_id(class_table):
    out = {}
    for k, e in class_table['classes'].items():
        for n in _entry_names(e):
            out.setdefault(n, int(k))
    return out


def frame_meta(x0, y0, x1, y1, mpp, ground_z, extra=None):
    """topdown_meta.json (1.3) of a north-up capture in the stage's world frame: image right = +X, image down = -Y,
    pixel centres at u + 0.5, v + 0.5."""
    n = int(round((x1 - x0) / mpp))
    meta = {'x0': x0, 'y0': y0, 'x1': x1, 'y1': y1, 'metres_per_pixel': mpp, 'N': n,
            'image_axes': 'image right = world +X, image down = world -Y (north up; Z up, right-handed)',
            'pixel_to_world': 'x = x0 + (u + 0.5) * metres_per_pixel ; y = y1 - (v + 0.5) * metres_per_pixel '
                              '(u = column, v = row, pixel centres at u + 0.5, v + 0.5)',
            'ground_z': round(float(ground_z), 3), 'world_frame': 'isaac', 'road_paint': 'present'}
    if extra:
        meta.update(extra)
    return meta
