"""MapLadder exporter for a NATIVE Isaac Sim stage: the input files of one square frame (PROMPT.md 1.2 items 1-9,
formats of 1.3), captured in the stage's own world frame ("isaac"; no transplant manifest).

    <isaac python> export_isaac.py --stage S --x0 X0 --y0 Y0 --x1 X1 --y1 Y1 --out <inputs/area> --area ID
        [--mpp SIDE/3200] [--margin-m 0.6*SIDE] [--log-dir DIR] [--class-template T] [--sem-type class]
        [--ground tiles|single] [--tile-m 50] [--exposure-file F | --exposure-iso ISO] [--keep-sun]
        [--cull-beyond-m 300] [--realise-margin-m 25] [--hide-unlabelled] [--clearance-m 20] [--warmup 60]
        [--subframes 32] [--box-fit mesh|prim] [--opening-reach-m 0.75] [--opening-doorway on|off]
        [--barrier-min-m 0.2]
        [--cut off|auto|on (EXPERIMENTAL, default off)] [--cut-height-m 1.7] [--enclosed-share 0.5] [--objects-only]

Writes into --out only the files of 1.3: topdown_rgb.png, topdown_tags.png, class_table.json, topdown_meta.json,
env_objects.json (made read-only). Into --log-dir: capture_stage.usda (the stage as a sublayer plus every capture-time
override; the source stage file is never written), capture.json (camera, renderer settings, remap, the cut, timings),
validation.json (1.2 item 9), export.log, tags_uncut.png and tags_cut.png (the two class rasters of THE CUT, 8-bit,
on the RGB grid), tags_before_barriers.png (the kept raster before the barriers are painted), tags_before_openings.png
(the kept raster before the openings are painted), depth_m.npy and depth_cut_m.npy (distance to the image plane in
metres, inf where nothing is hit).

Version 1.3.4 (from 1.3.3): every thing of a barrier role (wall, building, fence, barrier) is painted into the class
raster where it stands at a walker's height, before the openings (PROMPT.md 1.2 item 4, BARRIERS below; meta
`barriers_painted`): the camera classes a pixel by the first surface it meets from above, so wall pieces made with an
open top (to meet a ceiling) or thinner than a pixel showed the floor and the ways ran through them. A thing nowhere
--barrier-min-m (0.2 m) thick there (a bare wall plane, a pane) is painted as a wall that thick: the engine resolves no
thinner barrier (about 0.18 m indoors), so its ways crossed a wall drawn one pixel wide. An opening's footprint deeper
than the wall it stands in (a leaf drawn open, a frame standing out of the wall) is cut to that wall, the DOORWAY
(OPENINGS below; --opening-doorway): painted whole, it made the floor beside the wall an opening, which no plaza grows
across (engine 1.5.0), so the rooms were cut there and a way strip ran along the leaf.
Version 1.3.3 (from 1.3.2): every object of env_objects.json carries `display_name` (PROMPT.md 1.2 item 5): the prim's USD
displayName metadata, else a string/token attribute `name` or `displayName` on the prim, else "" (usd_scene.display_name).
Version 1.3.2 (from 1.3.1): --objects-only and validate_export.py stand-alone start Kit headless before importing pxr when the
python has no OpenUSD of its own (pip Isaac Sim 5.1; kit_boot.py); the validator's raster refuses a code above 255.
Version 1.3.1 (from 1.3): prims whose class is `ceiling` or `sky` are hidden (1.2 item 3); every prim of the opening
role (door, doorway, gate, gateway, opening), ACTIVE OR INACTIVE, is painted into the class raster at its footprint
after everything else, the footprint extended through the barrier pixels it stands in (1.2 item 4; meta
`openings_painted`); THE CUT is experimental and off by default (--cut off); G.1 rows of the revised PROMPT.md (floor
and flooring are sidewalk; vehicle, car, truck, bus, train, motorcycle, bicycle, person are listed occluders).
Version 1.3 (from 1.2): the class `void` (no geometry); the G.1 rows of PROMPT.md with opening, none and the indoor
names; THE CUT (1.2 item 4); depth in metres on every stage (the annotator already returns metres: 1.2 multiplied by
metersPerUnit, wrong on a metersPerUnit 0.01 stage); the exposure on the labelled pixels only; class ids above 255
refused instead of wrapped; comma-joined Replicator labels resolved to the prim's own label.

Every fact comes from the stage: its class labels (USD semantics of --sem-type), its prims and their world boxes, its
lights. No area, place, class name or coordinate is written in this file: the frame and the folders are arguments,
and the class rules are the G.1 rows of PROMPT.md (usd_scene.py).

Item by item (PROMPT.md 1.2):
 1 FRAME        the square [x0, x1] x [y0, y1] in world metres (stage units * metersPerUnit), north (+y) up.
 2 LABELS       the stage's `class` labels; class_table.json gives an id per label name (ids of --class-template where a
                name agrees, with the template's spellings as aliases), the class `void` (role none; the next free id
                after the labels) and the G.1 role of every class (usd_scene.G1_ROWS, PROMPT.md G.1 in its order). An
                unlabelled mesh whose bound material is bound only to meshes of one class gets that class (material
                map, logged).
 3 RGB          a USD orthographic camera straight down over the frame centre, --clearance-m above the tallest thing
                in the frame, apertures 10 x the side in stage units, rotation identity: image right = +X, image up =
                +Y; Replicator `rgb`; distant lights turned to shine straight down (unless --keep-sun); RTX auto-
                exposure (histogram), lens flares / bloom, motion blur, depth of field, fog, film noise off; one fixed
                exposure (film ISO), calibrated once on the frame's own render on its LABELLED pixels only (void, sky
                and unlabelled pixels excluded) and stored in --exposure-file for reuse; people and moving vehicles
                hidden; prims whose class is `ceiling` or `sky` hidden; placed objects beyond --cull-beyond-m switched off; point instances within --realise-margin-m
                written as ordinary prims (same prototypes, same world transforms; Replicator's semantic segmentation
                crashed on point instancers with labelled prototypes); with --hide-unlabelled, meshes still without a
                class near the frame hidden. The RGB is always the uncut render.
 4 CLASS RASTER the same render product's `semantic_segmentation` (colorize=False, filtered to --sem-type), ids
                remapped to class_table ids, single-channel 8-bit PNG; class 0 = unlabelled geometry. A semantic id
                whose Replicator label list joins several labels (a prim's and its ancestors', comma-separated; the
                list order is not the hierarchy) takes usd_scene.choose_label: the one label of the class table; else
                the label the prim itself carries (the deepest label of the stage's label chain with exactly these
                labels, else of the longest chain within them, when unique); else the last listed (a fixed
                tie-break). A class id above 255 in the kept raster is refused with an error (never wrapped).
                VOID: a pixel where the camera meets no geometry is the class `void`, from the depth annotator
                (distance_to_image_plane) of the same render: no hit is +inf there (also taken as no hit: not finite,
                <= 0, or at or beyond the far clipping distance).
                BARRIERS (1.3.4): after the class render (and THE CUT) and before the openings, every thing whose class
                has a role of G.1's barriers (wall, building, fence, barrier: a labelled prim's visible meshes, the
                subtrees of other labelled prims below it left out; a mesh the material map labels; a realised point
                instance of a labelled prototype) is painted as its class id where it stands at a walker's height:
                the part of its triangles between the ground under it (the z_ref of the ground tile, item 6, of the
                raster before this step, that holds the triangle) and --cut-height-m above it (1.7 m, the walker's
                eye level), projected straight down; every pixel that projection touches (faces filled, outlines
                drawn 4-connected: a panel thinner than a pixel is an unbroken line no 8-connected way crosses);
                things in path order. A lintel or a soffit above the band is not painted, so a doorway or an archway
                stays open. MINIMUM THICKNESS: a thing whose painted pixels are nowhere --barrier-min-m thick (0.2 m;
                a bare wall plane, a pane, a thin partition, the outline of a hollow box) is a wall that thick: the
                pixels of these things together are closed by a disc of that diameter (a narrower gap between them,
                such as the cavity between the two planes of a hollow wall, is wall), and every pixel within half of
                it of the medial line of a part still thinner is added, painted with the class of the nearest such
                thing's pixel and only over pixels of no barrier role (the engine's walk grid, cells of 0.3125 u, and
                its taut walks, which may leave their surface by 0.35 u, cross a barrier thinner than about 0.18 m
                indoors, u = 0.25 m). topdown_meta.json `barriers_painted` counts the things painted, its `capture`
                the setting; capture.json `barriers` holds each thing's record (its thickness, thin or not) and the
                thickening's (`min_thickness`).
                OPENINGS (1.3.1): after the class render, every prim whose class normalises to a name of G.1's opening
                row (door, doorway, gate, gateway, opening), ACTIVE OR INACTIVE (found on a separate OpenUSD stage
                whose session layer activates the inactive ones so that their meshes compose; the rendered stage is
                not changed), is painted as its class id at its footprint: the minimum-area rectangle of its mesh
                points, EXTENDED along its depth axis (the rectangle's short axis), on each side, through the rows of
                pixels parallel to its face that are at least half of the barrier roles (wall, building, fence,
                barrier), from the face outwards, up to --opening-reach-m (0.75 m, the walker's width of PROMPT.md
                1.5), their barrier pixels painted, so that a door leaf thinner than its wall opens the doorway;
                topdown_meta.json `openings_painted` counts the prims painted. DOORWAY (1.3.4, --opening-doorway on):
                a footprint deeper than the wall it stands in is cut along its depth to that wall first: the rows
                parallel to its face within its depth whose continuation beyond either end of its width (up to
                --opening-reach-m) is at least half barrier are the wall's rows, and the footprint keeps the depth from
                the first of them to the last (a near-square footprint, a leaf open at a right angle, is tried with its
                axes the other way round when its long side finds no wall row, and kept so only when the wall found is
                narrower than it); a footprint beside no wall row is painted whole; capture.json records the cut
                (`doorway_m`).
                THE CUT (EXPERIMENTAL, off by default): the class raster is rendered twice from the same camera: as it is (uncut) and with the
                camera's near clipping plane at floor + --cut-height-m (1.7 m, metres, never scaled), the floor being
                the median world height of the uncut raster's floor pixels (roles sidewalk, open_ground, lawn; the
                ground roles of item 6 when there are none). The ENCLOSED SHARE is the share of the cut raster's
                walkable pixels (roles sidewalk, open_ground, lawn, opening, bridge) that the uncut raster covers from
                above (shows a class that is neither walkable nor of role none there). --cut auto keeps the cut raster
                when that share exceeds --enclosed-share (0.5; an interior), else the uncut one (a street under
                trees); --cut on / off keep the cut / uncut raster (the share and the auto decision are still
                measured and recorded). topdown_meta.json carries `cut_height_m` exactly when the cut raster is kept;
                capture.json and export.log record the floor, the cut plane, the pixel counts, the share and the
                decision; both rasters are saved in --log-dir.
 5 OBJECTS      one entry per prim carrying a class label (ground surfaces excepted) and per labelled point instance,
                whose world box meets the frame grown by --margin-m: id (hash of the prim path), name (the referenced
                asset's name, else the prim's own), type, type_id, bbox_centre, bbox_extent (half sizes),
                bbox_rotation [pitch, yaw, roll] (degrees, yaw turning +x toward +y). --box-fit mesh (default): an
                upright box fitted to the XY points of the thing's meshes in the world frame (minimum-area rectangle;
                the prim's yaw kept when that is within 5 % of the minimum area), z from the world bounds, pitch and
                roll 0, so a mesh baked rotated in an unrotated prim gets its real yaw and size; --box-fit prim: the
                box of the prim's own axes (its untransformed bound under its world transform).
 6 META         x0, y0, x1, y1, metres_per_pixel, image_axes, pixel_to_world (pixel centres at u + 0.5); the ground:
                --ground tiles (default): tiles of --tile-m with z_ref = the median height of the tile's ground
                pixels (roles road, road_line, parking, sidewalk, open_ground, lawn) of the kept class raster, from
                the depth of the same render (height = camera z - depth; the depth annotator returns metres on every
                stage, metersPerUnit 1 and 0.01 alike: tested, see README.md), capture_fov_deg 0 and
                max_lean_at_tile_edge 0 (orthographic: nothing leans); --ground single: ground_z = that median over
                the frame; world_frame "isaac"; road_paint "present" when the road-line class covers pixels, else
                "absent"; cut_height_m when the cut raster is kept; every capture setting in `capture`.
 7 MANIFEST     none: a native stage's capture frame is its world frame.
 8 EVIDENCE     not produced (optional files).
 9 VALIDATE     validate_export.py: kerbs (class edges vs RGB edges, offset search), building boxes on their roofs,
                road paint as its own class (and lighter than the road), north up (the rendered raster against an
                independent USD rasterisation of the same frame, offset and flip search; both "untested" when the
                frame has no road class), unlabelled share of the non-void pixels (the void share reported apart).
"""
import argparse
import collections
import hashlib
import json
import math
import os
import re
import stat
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

EXPORTER_VERSION = '1.3.4'
RTX_SETTINGS = {  # 1.2 item 3: no auto-exposure, bloom / lens flares, motion blur, fog; no other lens effects
    '/rtx/post/histogram/enabled': False,
    '/rtx/post/lensFlares/enabled': False,
    '/rtx/post/motionblur/enabled': False,
    '/rtx/fog/enabled': False,
    '/rtx/post/dof/enabled': False,
    '/rtx/post/dof/overrideEnabled': False,
    '/rtx/post/chromaticAberration/enabled': False,
    '/rtx/post/tvNoise/enabled': False,
    '/rtx/post/aa/op': 4,  # native-resolution anti-aliasing (no upscaling)
}
RECORD_SETTINGS = list(RTX_SETTINGS) + [
    '/rtx/rendermode', '/rtx/post/tonemap/op', '/rtx/post/tonemap/filmIso', '/rtx/post/tonemap/fNumber',
    '/rtx/post/tonemap/exposureTime', '/rtx/post/tonemap/cm2Factor', '/rtx/post/tonemap/whiteScale',
    '/rtx/post/tonemap/enableSrgbToGamma', '/rtx-transient/resourcemanager/enableTextureStreaming',
    '/omni/replicator/captureOnPlay', '/app/renderer/resolution/width', '/app/renderer/resolution/height']
HIDE_LABELS = ('pedestrian', 'rider', 'person', 'people', 'human', 'character', 'walker')
VEHICLE_LABELS = ('car', 'truck', 'bus', 'motorcycle', 'bicycle', 'vehicle', 'van', 'trailer')
GROUND_ROLES = ('road', 'road_line', 'parking', 'sidewalk', 'open_ground', 'lawn')   # the ground tiles (item 6)
FLOOR_ROLES = ('sidewalk', 'open_ground', 'lawn')   # the floor of THE CUT (1.2 item 4)
WALKABLE_ROLES = ('sidewalk', 'open_ground', 'lawn', 'opening', 'bridge')   # the enclosed-share test of THE CUT
OPENING_ROW_BARRIER_SHARE = 0.5   # openings (1.3.1): a row beyond a face is wall when this share of it is barrier
EXPOSURE_TARGET = (225.0, 245.0)   # the 99th percentile of 8-bit luminance over the labelled pixels after calibration
PX_ACROSS = 3200            # 1.2 item 3 (at least 2000 px across): the default capture is 3200 px across the frame
OBJECTS_MARGIN_FRAC = 0.6   # 1.2 item 5: the objects whose box lies within 0.6 x the frame's side of the frame


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--stage', required=True)
    for k in ('x0', 'y0', 'x1', 'y1'):
        ap.add_argument('--' + k, type=float, required=True, help='frame bound, world metres')
    ap.add_argument('--mpp', type=float, default=None,
                    help='metres per pixel (default: the side / %d, %d px across; 0.078125 for 250 m)' % (PX_ACROSS, PX_ACROSS))
    ap.add_argument('--out', required=True, help='the area folder to write (inputs/<area>/)')
    ap.add_argument('--area', required=True, help='the area id (recorded only)')
    ap.add_argument('--margin-m', type=float, default=None,
                    help='objects whose box lies within this of the frame (default: %g x the side; 150 m for 250 m)'
                    % OBJECTS_MARGIN_FRAC)
    ap.add_argument('--box-fit', choices=('mesh', 'prim'), default='mesh',
                    help='object boxes: upright boxes fitted to the XY points of the meshes (default), or the box of '
                         'the prim\'s own axes')
    ap.add_argument('--log-dir', default=None, help='capture records (default: ./logs/<area>)')
    ap.add_argument('--class-template', default=None, help='a class table whose ids to reuse where names agree')
    ap.add_argument('--sem-type', default='class', help='the USD semantic type of the class labels')
    ap.add_argument('--ground', choices=('tiles', 'single'), default='tiles')
    ap.add_argument('--tile-m', type=float, default=50.0)
    ap.add_argument('--hide-labels', default=','.join(HIDE_LABELS), help='classes to hide (people)')
    ap.add_argument('--vehicle-labels', default=','.join(VEHICLE_LABELS),
                    help='classes hidden when they carry an enabled, non-kinematic rigid body (moving vehicles)')
    ap.add_argument('--keep-sun', action='store_true', help='keep distant lights as authored (default: from above)')
    ap.add_argument('--exposure-iso', type=float, default=None, help='fixed /rtx/post/tonemap/filmIso')
    ap.add_argument('--exposure-file', default=None,
                    help='JSON with the calibrated exposure: read when it exists, else calibrated here and written')
    ap.add_argument('--cull-beyond-m', type=float, default=300.0,
                    help='switch off placed objects whose box lies farther than this from the frame (0: never)')
    ap.add_argument('--clearance-m', type=float, default=20.0, help='camera height above the tallest thing')
    ap.add_argument('--realise-margin-m', type=float, default=25.0,
                    help='point instances whose box lies within this of the frame are written as ordinary prims')
    ap.add_argument('--warmup', type=int, default=60, help='render updates before the capture')
    ap.add_argument('--subframes', type=int, default=32, help='RTX subframes accumulated by each capture step')
    ap.add_argument('--texture-streaming', action='store_true', help='keep RTX texture streaming on')
    ap.add_argument('--no-material-labels', action='store_true', help='do not label unlabelled meshes by material')
    ap.add_argument('--hide-unlabelled', action='store_true',
                    help='hide the meshes still without a class (after the material map) within --realise-margin-m of '
                         'the frame, so that the RGB shows only what the class raster can classify')
    ap.add_argument('--opening-reach-m', type=float, default=0.75,
                    help='openings (1.2 item 4): an opening\'s footprint is extended along its depth axis through '
                         'the barrier pixels that continue from its faces, up to this many METRES each way (default '
                         '0.75: the walker\'s width of PROMPT.md 1.5)')
    ap.add_argument('--opening-doorway', choices=('on', 'off'), default='on',
                    help='openings (1.2 item 4): on (default): a footprint deeper than the wall it stands in is cut '
                         'along its depth to that wall (the doorway); off: every footprint painted whole (exporter '
                         '1.3.3)')
    ap.add_argument('--barrier-min-m', type=float, default=0.2,
                    help='barriers (1.2 item 4): a barrier thing nowhere this many METRES thick at a walker\'s height '
                         '(a bare wall plane, a pane, a thin partition) is painted as a wall this thick (default 0.2: '
                         'the engine resolves no barrier thinner than about 0.18 m indoors; 0 paints every thing as '
                         'it is)')
    ap.add_argument('--cut', choices=('off', 'auto', 'on'), default='off',
                    help='THE CUT, EXPERIMENTAL (no longer in PROMPT.md 1.2): which class raster to keep. off '
                         '(default): the uncut raster; auto: the cut raster when more than --enclosed-share of its '
                         'walkable pixels are covered from above in the uncut raster, else the uncut one; on: the cut '
                         'raster. Both rasters are rendered, measured and saved in --log-dir in every mode')
    ap.add_argument('--cut-height-m', type=float, default=1.7,
                    help='the cut: the near clipping plane at the floor + this many METRES (a walker\'s eye level, '
                         'a physical constant, never scaled; default 1.7)')
    ap.add_argument('--enclosed-share', type=float, default=0.5,
                    help='the cut raster is kept (--cut auto) when more than this share of its walkable pixels is '
                         'covered from above in the uncut raster (default 0.5)')
    ap.add_argument('--objects-only', action='store_true',
                    help='write env_objects.json and class_table.json only (bundled OpenUSD, no Kit, no GPU)')
    ap.add_argument('--no-read-only', action='store_true')
    ap.add_argument('--no-validate', action='store_true')
    a = ap.parse_args(argv)
    if abs((a.x1 - a.x0) - (a.y1 - a.y0)) > 1e-9:
        ap.error('the frame must be square')
    if a.mpp is None:
        a.mpp = (a.x1 - a.x0) / PX_ACROSS
    if a.margin_m is None:
        a.margin_m = OBJECTS_MARGIN_FRAC * (a.x1 - a.x0)
    if not a.cut_height_m > 0:
        ap.error('--cut-height-m must be positive')
    if not a.barrier_min_m >= 0:
        ap.error('--barrier-min-m must not be negative')
    a.opening_doorway = a.opening_doorway == 'on'
    if not 0.0 <= a.enclosed_share <= 1.0:
        ap.error('--enclosed-share must lie in [0, 1]')
    a.log_dir = os.path.abspath(a.log_dir or os.path.join(os.getcwd(), 'logs', a.area))
    a.out = os.path.abspath(a.out)
    a.stage = os.path.abspath(a.stage)
    return a


def rec_path(p):
    """A path as a record writes it: relative to the working folder (the current folder) when it lies inside it,
    else its bare file name, so that no output names a local absolute path."""
    p = os.path.abspath(p)
    rel = os.path.relpath(p, os.getcwd())
    return os.path.basename(p) if rel == os.pardir or rel.startswith(os.pardir + os.sep) else rel


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def write_json(path, obj, indent=1):
    with open(path, 'w') as f:
        json.dump(obj, f, indent=indent)
        f.write('\n')


def jsonable(v):
    if isinstance(v, (list, tuple)):
        return [jsonable(x) for x in v]
    if isinstance(v, dict):
        return {str(k): jsonable(x) for k, x in v.items()}
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    try:
        return float(v)
    except Exception:  # noqa
        return str(v)


# ---------------------------------------------------------------------------------------------------------------------
# the scene facts (OpenUSD only)
# ---------------------------------------------------------------------------------------------------------------------
def scene_facts(a, log):
    """Labels, class table, objects, material labels, hidden prims, culled prims, the tallest thing in the frame."""
    from pxr import Gf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade
    import usd_scene as U
    stage = Usd.Stage.Open(a.stage)
    mpu = UsdGeom.GetStageMetersPerUnit(stage)
    x0, y0, x1, y1 = a.x0, a.y0, a.x1, a.y1
    labelled, instancers = U.scan_labels(stage, '/', a.sem_type)
    labels = {lab for _, lab in labelled}
    # 1.2 item 4 (1.3.1): every opening prim, active or inactive, with its footprint (its label joins the class table
    # even when every prim of it is inactive)
    openings, n_inactive = U.opening_prims(a.stage, a.sem_type)
    labels |= {o['label'] for o in openings}
    log('openings: %d prims of the opening role (%d inactive, activated in a separate stage\'s session layer to read '
        'their meshes); %d inactive prims met in the traversal' % (
            len(openings), sum(not o['active'] for o in openings), n_inactive))
    for inst in instancers:
        for t in UsdGeom.PointInstancer(inst).GetPrototypesRel().GetTargets():
            pr = stage.GetPrimAtPath(t)
            for q in (Usd.PrimRange(pr) if pr else []):
                lab = U.class_label(q, a.sem_type)
                if lab:
                    labels.add(lab)
                    break
    ct = U.build_class_table(sorted(labels), a.class_template,
                             source='USD semantics (type "%s") of %s; ids of %s where a name agrees; every role by '
                                    'PROMPT.md G.1' % (a.sem_type, rec_path(a.stage),
                                                       os.path.basename(a.class_template) if a.class_template
                                                       else 'no template'))
    lid = U.label_to_id(ct)
    m = a.margin_m

    def keep(lo, hi):
        return hi[0] >= x0 - m and lo[0] <= x1 + m and hi[1] >= y0 - m and lo[1] <= y1 + m

    box_stats = {}
    objs = U.collect_objects(stage, labelled, instancers, sem_type=a.sem_type, keep=keep, mpu=mpu,
                             box_fit=a.box_fit, stats=box_stats)
    for o in objs:
        o['type_id'] = lid[o['type']]
        o.pop('source', None)
    objs.sort(key=lambda o: o['id'])
    log('object boxes (%s): %d objects, %d minimum-area rectangles, %d kept at the prim yaw (near-symmetric), %d '
        'prim boxes (no mesh points); yaw changed by more than 5 deg: %d %s' % (
            a.box_fit, box_stats['objects'], box_stats['min_area'], box_stats['prior_yaw'],
            box_stats['no_mesh_points_prim_box'], box_stats['yaw_changed_over_5deg'],
            box_stats['yaw_changed_over_5deg_by_class']))
    facts = {'mpu': mpu, 'class_table': ct, 'label_id': lid, 'objects': objs, 'labels': sorted(labels),
             'box_stats': box_stats, 'label_chains': U.label_chains(labelled), 'openings': openings,
             'inactive_prims_met': n_inactive}
    if a.objects_only:
        return facts
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render'], useExtentsHint=True)
    labelled_paths = {p.GetPath() for p, _ in labelled}
    # -- the material map (1.2 item 2): material name -> the classes of the labelled meshes it is bound to
    mat_classes = {}
    for p, lab in labelled:
        for q in Usd.PrimRange(p):
            if q.IsA(UsdGeom.Mesh):
                mat, _ = UsdShade.MaterialBindingAPI(q).ComputeBoundMaterial()
                if mat:
                    mat_classes.setdefault(mat.GetPrim().GetName(), set()).add(lab)
    material_labels = []
    unlabelled_near, unlabelled_proxies = [], 0   # meshes left without a class, near the frame (--hide-unlabelled)
    rm = a.realise_margin_m
    if not a.no_material_labels or a.hide_unlabelled:
        it = iter(Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies(
            Usd.PrimIsActive & Usd.PrimIsDefined & ~Usd.PrimIsAbstract)))
        for q in it:
            if q.GetPath() in labelled_paths or q.IsA(UsdGeom.PointInstancer):
                it.PruneChildren()
                continue
            if not q.IsA(UsdGeom.Mesh):
                continue
            mat, _ = UsdShade.MaterialBindingAPI(q).ComputeBoundMaterial()
            cls = mat_classes.get(mat.GetPrim().GetName()) if mat else None
            if cls and len(cls) == 1 and not a.no_material_labels:
                material_labels.append((str(q.GetPath()), next(iter(cls)), mat.GetPrim().GetName()))
            elif a.hide_unlabelled:
                r = cache.ComputeWorldBound(q).ComputeAlignedRange()
                if r.IsEmpty():
                    continue
                lo, hi = r.GetMin() * mpu, r.GetMax() * mpu
                if hi[0] >= x0 - rm and lo[0] <= x1 + rm and hi[1] >= y0 - rm and lo[1] <= y1 + rm:
                    if q.IsInstanceProxy():
                        unlabelled_proxies += 1
                    else:
                        unlabelled_near.append((str(q.GetPath()), q.GetParent().GetName(),
                                                mat.GetPrim().GetName() if mat else None))
    # -- people and moving vehicles (1.2 item 3)
    hide_l = {U.norm_class_name(s) for s in a.hide_labels.split(',') if s}
    veh_l = {U.norm_class_name(s) for s in a.vehicle_labels.split(',') if s}
    hidden = []
    hidden_cls = {U.norm_class_name(x) for x in U.HIDDEN_CLASS_NAMES}
    for p, lab in labelled:
        n = U.norm_class_name(lab)
        if n in hidden_cls:
            hidden.append((str(p.GetPath()), lab, 'ceiling or sky class (1.2 item 3)'))
        elif n in hide_l:
            hidden.append((str(p.GetPath()), lab, 'person class'))
        elif n in veh_l:
            q = p
            while q and not q.IsPseudoRoot():
                if q.HasAPI(UsdPhysics.RigidBodyAPI):
                    rb = UsdPhysics.RigidBodyAPI(q)
                    if rb.GetRigidBodyEnabledAttr().Get() is not False and not rb.GetKinematicEnabledAttr().Get():
                        hidden.append((str(p.GetPath()), lab, 'vehicle with a dynamic rigid body'))
                    break
                q = q.GetParent()
    # -- culling far placed objects (never the ground surfaces) and the tallest thing over the frame
    cull = []
    ztop, zbot = -1e30, 1e30
    cb = a.cull_beyond_m

    def far(lo, hi):
        return hi[0] < x0 - cb or lo[0] > x1 + cb or hi[1] < y0 - cb or lo[1] > y1 + cb

    for p, lab in labelled:
        r = cache.ComputeWorldBound(p).ComputeAlignedRange()
        if r.IsEmpty():
            continue
        lo, hi = r.GetMin() * mpu, r.GetMax() * mpu
        if hi[0] >= x0 and lo[0] <= x1 and hi[1] >= y0 and lo[1] <= y1:
            ztop, zbot = max(ztop, hi[2]), min(zbot, lo[2])
        if cb > 0 and U.g1_role(lab) not in U.SURFACE_ROLES and far(lo, hi):
            cull.append(str(p.GetPath()))
    # point instancers: far ones are switched off; every other one is switched off too and its instances whose box
    # meets the frame grown by --realise-margin-m are written as ordinary prims (realised) that reference the
    # instance's prototype with the instance's world transform: the same geometry for the RGB, and Replicator's
    # semantic segmentation crashed (SIGSEGV in its post-process graph) on point instancers with labelled prototypes
    xfc = UsdGeom.XformCache(Usd.TimeCode.Default())
    realise, realised_instancers = [], []
    for inst in instancers:
        r = cache.ComputeWorldBound(inst).ComputeAlignedRange()
        if r.IsEmpty():
            continue
        lo, hi = r.GetMin() * mpu, r.GetMax() * mpu
        if cb > 0 and far(lo, hi):
            cull.append(str(inst.GetPath()))
            continue
        realised_instancers.append(str(inst.GetPath()))
        pi = UsdGeom.PointInstancer(inst)
        protos = list(pi.GetPrototypesRel().GetTargets())
        idx = pi.GetProtoIndicesAttr().Get()
        if idx is None or len(idx) == 0:
            continue
        t0 = Usd.TimeCode.Default()
        mats = pi.ComputeInstanceTransformsAtTime(t0, t0)   # prototype root transform included (USD default)
        mask = pi.ComputeMaskAtTime(t0)
        w = xfc.GetLocalToWorldTransform(inst)
        rngs = [cache.ComputeUntransformedBound(stage.GetPrimAtPath(t)).ComputeAlignedRange() for t in protos]
        for k, (pidx, mk) in enumerate(zip(idx, mats)):
            if (mask is not None and len(mask) and not mask[k]) or not 0 <= pidx < len(protos) or rngs[pidx].IsEmpty():
                continue
            M = Gf.Matrix4d(mk) * w
            blo, bhi = U.world_aabb(rngs[pidx], M)
            blo, bhi = [v * mpu for v in blo], [v * mpu for v in bhi]
            if bhi[0] >= x0 - rm and blo[0] <= x1 + rm and bhi[1] >= y0 - rm and blo[1] <= y1 + rm:
                realise.append((str(inst.GetPath()), k, str(protos[pidx]), M))
                if bhi[0] >= x0 and blo[0] <= x1 and bhi[1] >= y0 and blo[1] <= y1:
                    ztop = max(ztop, bhi[2])
    lights = [p for p in stage.Traverse() if p.IsA(UsdLux.DistantLight)]
    # 1.2 item 4 (1.3.4): the surfaces of the things of a barrier role, painted where they stand at a walker's height
    barriers = U.barrier_triangles(stage, labelled, (x0, y0, x1, y1), mpu, material_labels=material_labels,
                                   realise=realise, sem_type=a.sem_type)
    log('barriers: %d things of roles %s with %d triangles meeting the frame' % (
        len(barriers), ', '.join(U.BARRIER_ROLES), sum(len(b['tris']) for b in barriers)))
    facts.update({'material_labels': material_labels, 'hidden': hidden, 'cull': cull, 'ztop': ztop, 'zbot': zbot,
                  'barriers': barriers,
                  'realise': realise, 'realised_instancers': realised_instancers,
                  'hidden_unlabelled': unlabelled_near, 'unlabelled_instance_proxies_not_hidden': unlabelled_proxies,
                  'distant_lights': [str(p.GetPath()) for p in lights],
                  'ambiguous_materials': {k: sorted(v) for k, v in mat_classes.items() if len(v) > 1}})
    log('scene: %d labelled prims, %d instancers, %d labels, %d objects within %g m, %d material labels, %d hidden, '
        '%d switched off beyond %g m, %d point instances of %d instancers realised within %g m, %d unlabelled meshes '
        'hidden; tallest top in the frame %.2f m' % (
            len(labelled), len(instancers), len(labels), len(objs), m, len(material_labels), len(hidden), len(cull),
            cb, len(realise), len(realised_instancers), rm, len(unlabelled_near), ztop))
    return facts


def write_capture_layer(a, facts, path, log):
    """capture_stage.usda: the source stage as a sublayer plus the capture overrides (camera, material labels, hidden
    and switched-off prims, distant lights from above). The source stage file is never written."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdSemantics, Vt
    src = Usd.Stage.Open(a.stage)
    mpu = facts['mpu']
    lay = Sdf.Layer.CreateNew(path)
    lay.subLayerPaths = [a.stage]
    lay.comment = ('MapLadder capture overrides for area %s (export_isaac.py %s); the source stage is a sublayer and '
                   'is not modified' % (a.area, EXPORTER_VERSION))
    root = src.GetRootLayer()
    if root.HasDefaultPrim():
        lay.defaultPrim = root.defaultPrim
    st = Usd.Stage.Open(lay)
    UsdGeom.SetStageMetersPerUnit(st, mpu)
    UsdGeom.SetStageUpAxis(st, UsdGeom.GetStageUpAxis(src))
    st.SetEditTarget(lay)
    holder = st.DefinePrim('/MapLadderCapture/PointInstances', 'Scope').GetPath()
    with Sdf.ChangeBlock():
        for p in facts['cull'] + facts['realised_instancers']:
            Sdf.CreatePrimInLayer(lay, p).active = False
        hs = lay.GetPrimAtPath(holder)
        for n, (ipath, k, proto, M) in enumerate(facts['realise']):
            ps = Sdf.PrimSpec(hs, 'I%06d' % n, Sdf.SpecifierDef, 'Xform')
            ps.referenceList.Prepend(Sdf.Reference('', proto))   # internal reference to the prototype
            at = Sdf.AttributeSpec(ps, 'xformOp:transform', Sdf.ValueTypeNames.Matrix4d)
            at.default = M
            at = Sdf.AttributeSpec(ps, 'xformOpOrder', Sdf.ValueTypeNames.TokenArray,
                                   variability=Sdf.VariabilityUniform)
            at.default = Vt.TokenArray(['xformOp:transform'])
            ps.customData = {'mapladder_point_instance': '%s[%d]' % (ipath, k)}
        for p, lab, why in facts['hidden'] + [(q, None, 'unlabelled') for q, _, _ in facts['hidden_unlabelled']]:
            ps = Sdf.CreatePrimInLayer(lay, p)
            at = Sdf.AttributeSpec(ps, 'visibility', Sdf.ValueTypeNames.Token, variability=Sdf.VariabilityUniform)
            at.default = UsdGeom.Tokens.invisible
    for p, lab, mat in facts['material_labels']:
        UsdSemantics.LabelsAPI.Apply(st.GetPrimAtPath(p), a.sem_type).CreateLabelsAttr().Set([lab])
    lights = []
    xf = UsdGeom.XformCache()
    for lp in facts['distant_lights']:
        p = st.GetPrimAtPath(lp)
        if not p or not p.IsActive():
            continue
        w = xf.GetLocalToWorldTransform(p)
        rec = {'path': lp, 'direction_authored': list(-Gf.Vec3d(w.TransformDir(Gf.Vec3d(0, 0, 1))).GetNormalized()),
               'intensity': UsdLux.LightAPI(p).GetIntensityAttr().Get(),
               'angle_deg': UsdLux.DistantLight(p).GetAngleAttr().Get()}
        if not a.keep_sun:
            # world rotation identity: a distant light shines along its -Z, i.e. straight down
            par = xf.GetParentToWorldTransform(p)
            par_rot = Gf.Matrix4d(par.ExtractRotationMatrix(), Gf.Vec3d(0, 0, 0))
            local = par_rot.GetInverse() if abs(par_rot.GetDeterminant()) > 1e-12 else Gf.Matrix4d(1)
            xa = UsdGeom.Xformable(p)
            xa.ClearXformOpOrder()
            xa.AddTransformOp(opSuffix='mapladderDown').Set(local)
            rec['direction_capture'] = [0.0, 0.0, -1.0]
        lights.append(rec)
    side_m = a.x1 - a.x0
    cx, cy = 0.5 * (a.x0 + a.x1), 0.5 * (a.y0 + a.y1)
    cam_z = facts['ztop'] + a.clearance_m
    cam = UsdGeom.Camera.Define(st, '/MapLadderCapture/TopDown')
    cam.CreateProjectionAttr(UsdGeom.Tokens.orthographic)
    aperture = 10.0 * side_m / mpu   # USD apertures are tenths of a stage unit
    cam.CreateHorizontalApertureAttr(aperture)
    cam.CreateVerticalApertureAttr(aperture)
    cam.CreateHorizontalApertureOffsetAttr(0.0)
    cam.CreateVerticalApertureOffsetAttr(0.0)
    cam.CreateFocalLengthAttr(50.0)
    near = 0.5 / mpu
    far = (cam_z - min(facts['zbot'], cam_z - 1.0) + 50.0) / mpu
    cam.CreateClippingRangeAttr(Gf.Vec2f(near, far))
    UsdGeom.Xformable(cam).AddTranslateOp().Set(Gf.Vec3d(cx / mpu, cy / mpu, cam_z / mpu))  # identity rotation
    lay.Save()
    log('capture layer %s: camera at (%.3f, %.3f, %.3f) m, apertures %.1f (tenths of a stage unit), clipping '
        '%.2f-%.2f stage units; %d distant lights %s' % (rec_path(path), cx, cy, cam_z, aperture, near, far, len(lights),
                                                         'as authored' if a.keep_sun else 'turned straight down'))
    return {'camera_path': '/MapLadderCapture/TopDown', 'camera_xyz_m': [cx, cy, cam_z], 'aperture': aperture,
            'clipping_range_stage_units': [near, far], 'far_m': far * mpu, 'projection': 'orthographic',
            'rotation': 'identity', 'lights': lights}


# ---------------------------------------------------------------------------------------------------------------------
# rendering (Kit)
# ---------------------------------------------------------------------------------------------------------------------
def luminance(rgb):
    import numpy as np
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2] if rgb.ndim == 3 else np.asarray(rgb)


def capture(rep, annotators, subframes, steps=6, tol=0.25):
    """Step the renderer (each step accumulates `subframes` RTX subframes) until two successive captures differ by
    less than tol (mean abs, 8-bit RGB) or the difference stops falling (what is left is the renderer's frame-to-frame
    noise); the last capture is kept."""
    import numpy as np
    prev, conv = None, []
    for _ in range(steps):
        rep.orchestrator.step(rt_subframes=subframes, delta_time=0.0, pause_timeline=True)
        img = np.asarray(annotators['rgb'].get_data())[..., :3].astype(np.int16)
        if prev is not None:
            d = float(np.abs(img - prev).mean())
            conv.append(round(d, 3))
            if d < tol or (len(conv) >= 3 and conv[-1] > 0.95 * conv[-2]):
                break
        prev = img
    return conv


def no_hit(depth, far_m):
    """VOID (1.2 items 3-4): the pixels where the camera meets no geometry. distance_to_image_plane returns +inf there
    (tested on metersPerUnit 1 and 0.01 stages, README.md); not finite, <= 0, or at or beyond the far clipping
    distance (metres) are taken as no hit too."""
    import numpy as np
    d = np.asarray(depth, dtype=np.float64)
    with np.errstate(invalid='ignore'):
        return ~np.isfinite(d) | (d <= 0.0) | (d >= far_m)


class SemanticMap:
    """Replicator semantic ids -> the class ids of class_table.json (1.2 item 4): the label of a semantic id is chosen
    by usd_scene.choose_label (the one label of the class table; else the prim's own label from the stage's label
    chains; else the last listed); labels outside the class table and ids without a label give class 0 (unlabelled);
    the no-hit pixels (void) give the class `void`."""

    def __init__(self, ct, chains, sem_type):
        import usd_scene as U
        self.U = U
        self.sem_type = sem_type
        self.chains = chains
        self.lid = U.label_to_id(ct)
        self.lid_norm = {}
        for n, k in self.lid.items():
            self.lid_norm.setdefault(U.norm_class_name(n), k)
        self.void_id = U.void_class_id(ct)
        self.names = {int(k): e['name'] if isinstance(e, dict) else e for k, e in ct['classes'].items()}
        self.role_of = {int(k): e['role'] for k, e in ct['classes'].items()}
        self.sky_ids = [k for k, e in ct['classes'].items() if any(
            U.norm_class_name(n) == 'sky' for n in U._entry_names(e))]

    def cid(self, name):
        k = self.lid.get(name)
        return k if k is not None else self.lid_norm.get(self.U.norm_class_name(name))

    def resolve(self, labs):
        s = labs.get(self.sem_type) if isinstance(labs, dict) else labs
        toks = [t.strip() for t in str(s or '').split(',') if t.strip()]
        name, rule = self.U.choose_label(toks, lambda t: self.cid(t) is not None, self.chains)
        return name, toks, rule

    def raster(self, sem, id_to_labels, void=None):
        """(class ids as int64, record) for a semantic id raster; void (bool raster) -> the void class."""
        import numpy as np
        ids, inv = np.unique(np.asarray(sem), return_inverse=True)
        lut = np.zeros(len(ids), np.int64)
        remap, unknown, several = {}, {}, {}
        for i, sid in enumerate(ids):
            key = str(int(sid))
            labs = id_to_labels.get(key)
            if labs is None:
                unknown[key] = '(no idToLabels entry)'
                remap[int(sid)] = 0
                continue
            name, toks, rule = self.resolve(labs)
            if name is None:
                unknown[key] = toks
                cid = 0
            else:
                cid = int(self.cid(name))
                if len(set(toks)) > 1:
                    several[key] = {'labels': toks, 'chosen': name, 'class_id': cid, 'rule': rule}
            lut[i] = cid
            remap[int(sid)] = cid
        tags = lut[inv].reshape(np.asarray(sem).shape)
        rec = {'semantic_remap': remap, 'semantic_ids_unmapped': unknown, 'semantic_ids_with_several_labels': several}
        if void is not None:
            if self.void_id is None:
                raise RuntimeError('the class table has no class "void"')
            rec['void_px'] = int(void.sum())
            rec['void_px_with_a_labelled_semantic_id'] = int((void & (tags != 0)).sum())
            rec['hit_px_with_background_id'] = int((~void & (tags == 0)).sum())
            tags[void] = self.void_id
        return tags, rec

    def labelled_mask(self, tags):
        """Pixels of a class of the stage's labels: not unlabelled (0), not void, not sky."""
        import numpy as np
        drop = [0] + ([self.void_id] if self.void_id is not None else []) + [int(k) for k in self.sky_ids]
        return ~np.isin(tags, drop)

    def to_u8(self, tags, what):
        """The 8-bit raster, or an error when a class id exceeds 255 (never wrapped)."""
        import numpy as np
        over = sorted(int(v) for v in np.unique(tags[tags > 255])) if (tags > 255).any() else []
        if over:
            raise RuntimeError(
                '%s: %d class ids above 255 occur in the frame and do not fit the 8-bit topdown_tags.png (1.3): %s; the '
                'class table has %d classes. Refusing to wrap them. Give the frame\'s classes ids up to 255: fewer '
                'class labels on the stage (one class word per label chain) or a --class-template that fixes the ids' % (
                    what, len(over), ', '.join('%d %s (%d px)' % (k, self.names.get(k), int((tags == k).sum()))
                                               for k in over[:20]), len(self.names)))
        return tags.astype(np.uint8)


def read_render(anns, smap, far_m, sub=1):
    """The semantic raster (class ids, every `sub`-th pixel), its record and the depth (metres) of the last capture."""
    import numpy as np
    sd = anns['sem'].get_data()
    sem = np.asarray(sd['data'])[::sub, ::sub].copy()
    id_to_labels = {str(k): v for k, v in sd['info']['idToLabels'].items()}
    depth = np.asarray(anns['depth'].get_data()).astype(np.float64)[::sub, ::sub].copy()
    void = no_hit(depth, far_m)
    tags, rec = smap.raster(sem, id_to_labels, void)
    rec['id_to_labels'] = id_to_labels
    return tags, rec, depth, void


def calibrate_exposure(a, app, rep, settings, anns, log, smap, far_m):
    """One fixed exposure for every frame: bisection of the film ISO on the render product of this frame (the RGB
    annotator of the capture itself; a second render product is not used) until the 99th percentile of 8-bit
    luminance OVER THE LABELLED PIXELS (void, sky and unlabelled excluded: the class raster and the depth of the same
    render) lies in EXPOSURE_TARGET (bright paving and roofs just below white)."""
    import numpy as np
    iso = float(settings.get('/rtx/post/tonemap/filmIso') or 100.0)
    lo_iso, hi_iso = None, None
    trace = []
    for it in range(12):
        settings.set('/rtx/post/tonemap/filmIso', iso)
        for _ in range(4):
            app.update()
        capture(rep, anns, max(4, a.subframes // 4), steps=3, tol=0.5)
        img = np.asarray(anns['rgb'].get_data())[..., :3]
        lum = luminance(img[::4, ::4].astype(np.float32))
        tags, _, _, void = read_render(anns, smap, far_m, sub=4)
        lab = smap.labelled_mask(tags)
        if lab.sum() >= 100:
            sel, over = lum[lab], 'labelled pixels'
        elif (~void).sum() >= 100:
            sel, over = lum[~void], 'non-void pixels (fewer than 100 labelled pixels)'
        else:
            sel, over = lum.ravel(), 'all pixels (fewer than 100 non-void pixels)'
        p99, p50 = float(np.percentile(sel, 99)), float(np.percentile(sel, 50))
        trace.append({'film_iso': round(iso, 4), 'p50': round(p50, 1), 'p99': round(p99, 1), 'over': over,
                      'share_of_frame': round(float(sel.size) / lum.size, 4)})
        log('exposure calibration: ISO %.4g -> luminance p50 %.1f, p99 %.1f over the %s (%.1f %% of the frame)' % (
            iso, p50, p99, over, 100.0 * sel.size / lum.size))
        if EXPOSURE_TARGET[0] <= p99 <= EXPOSURE_TARGET[1]:
            break
        if p99 > EXPOSURE_TARGET[1]:
            hi_iso = iso
        else:
            lo_iso = iso
        if lo_iso is not None and hi_iso is not None:
            iso = math.sqrt(lo_iso * hi_iso)
        elif hi_iso is not None:
            iso = iso / 2.0
        else:
            iso = iso * 2.0
    return {'film_iso': iso, 'target_p99_luminance': list(EXPOSURE_TARGET), 'calibration_px': int(img.shape[0]),
            'calibrated_on': {'area': a.area, 'frame': [a.x0, a.y0, a.x1, a.y1]}, 'trace': trace,
            'exporter': 'export_isaac.py %s' % EXPORTER_VERSION,
            'rule': 'bisection of /rtx/post/tonemap/filmIso until the 99th percentile of 8-bit luminance (every 4th '
                    'pixel) over the labelled pixels of the render of the frame (void, sky and unlabelled pixels '
                    'excluded) lies in the target; histogram (auto) exposure off'}


def ground_tiles(a, tags, zmap, role_of):
    """Tiles of a.tile_m from the frame's south-west corner (i west to east, j south to north); z_ref = the median
    height of the tile's ground pixels; a tile with fewer than 50 ground pixels takes the 5th percentile of its
    visible heights, a tile with none the frame's ground median."""
    import numpy as np
    N = tags.shape[0]
    side = a.x1 - a.x0
    gids = [k for k, v in role_of.items() if v in GROUND_ROLES]
    gm = np.isin(tags, gids) & np.isfinite(zmap)
    zmed = float(np.median(zmap[gm])) if gm.any() else float(np.nanmedian(zmap))
    nt = max(1, int(math.ceil(side / a.tile_m - 1e-9)))
    tiles = []
    for j in range(nt):          # j: south to north (image rows run north to south)
        for i in range(nt):      # i: west to east
            c0, c1 = int(round(i * a.tile_m / a.mpp)), min(N, int(round((i + 1) * a.tile_m / a.mpp)))
            r0 = max(0, int(round((side - (j + 1) * a.tile_m) / a.mpp)))
            r1 = int(round((side - j * a.tile_m) / a.mpp))
            g = gm[r0:r1, c0:c1]
            z = zmap[r0:r1, c0:c1]
            if g.sum() >= 50:
                zr, src = float(np.median(z[g])), 'ground pixels'
            elif np.isfinite(z).any():
                zr, src = float(np.nanpercentile(z, 5)), 'few ground pixels: 5th percentile of the visible heights'
            else:
                zr, src = zmed, 'frame median'
            tiles.append({'i': i, 'j': j, 'cx': round(a.x0 + (i + 0.5) * a.tile_m, 4),
                          'cy': round(a.y0 + (j + 0.5) * a.tile_m, 4), 'z_ref': round(zr, 3),
                          'ground_px': int(g.sum()), 'z_ref_from': src})
    return tiles, zmed


def _clip_z(poly, z, keep_above):
    """One Sutherland-Hodgman pass of a polygon (a list of 3-vectors) against the plane at height z: the part at or
    above it (keep_above) or at or below it."""
    out = []
    for k in range(len(poly)):
        p, q = poly[k], poly[(k + 1) % len(poly)]
        p_in = p[2] >= z if keep_above else p[2] <= z
        q_in = q[2] >= z if keep_above else q[2] <= z
        if p_in:
            out.append(p)
        if p_in != q_in:
            out.append(p + (z - p[2]) / (q[2] - p[2]) * (q - p))
    return out


def band_polygons(T, lo, hi):
    """The parts of the triangles T (n, 3, 3) between the heights lo and hi (one pair per triangle), as convex
    polygons of their XY points; a triangle with no part between them gives none."""
    import numpy as np
    zmin, zmax = T[..., 2].min(1), T[..., 2].max(1)
    inside = (zmin >= lo) & (zmax <= hi)
    cross = ~inside & (zmax >= lo) & (zmin <= hi)
    polys = [P[:, :2] for P in T[inside]]
    for P, l, h in zip(T[cross], lo[cross], hi[cross]):
        Q = _clip_z(_clip_z(list(P), l, True), h, False)
        if Q:
            polys.append(np.array(Q)[:, :2])
    return polys


def _dist_inside(m):
    """Each pixel of the boolean mask m: its distance in pixels (between pixel centres, exact Euclidean) to the nearest
    pixel outside m; 0 outside m. The frame's edge is not outside."""
    import numpy as np
    import cv2
    return cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


def paint_barriers(a, tags, barriers, tiles, ct, role_of, log):
    """1.2 item 4 (exporter 1.3.4): every thing of a barrier role (usd_scene.BARRIER_ROLES: wall, building, fence,
    barrier) painted over the class raster as its class id where it stands at a walker's height, before the openings:
    the part of its surfaces (usd_scene.barrier_triangles) between the ground under it (the z_ref of the ground tile of
    item 6 that holds the triangle's centroid, from the raster before this step) and --cut-height-m above it (the
    walker's eye level), projected straight down; every pixel that projection touches: each part's faces filled and its
    outline drawn 4-connected, so that a panel thinner than a pixel is an unbroken line that no 8-connected way crosses.
    WHY: the camera classes a pixel by the first surface its ray meets from above, so a wall whose top is open (wall
    pieces made to meet a ceiling) or that is thinner than a pixel shows the floor beside or inside it, and the ways ran
    through it; its own surfaces at a walker's height show where it stands. A lintel or a soffit wholly above the band
    is not painted, so a doorway or an archway stays open; the openings are painted after (paint_openings). Things in
    path order (a later thing's pixels over an earlier one's). A thing nowhere --barrier-min-m thick (its painted
    pixels' greatest thickness, twice the largest distance of one of them to the nearest pixel outside, less one) is
    THIN: the thin things are then made walls of that thickness (thicken_barriers). Returns the painted raster, the
    records (each thing's, then the thickening's) and the count of things painted."""
    import numpy as np
    import cv2
    import usd_scene as U
    N = tags.shape[0]
    mpp = a.mpp
    lid = U.label_to_id(ct)
    nt = max(1, int(math.ceil((a.x1 - a.x0) / a.tile_m - 1e-9)))
    zref = {(t['i'], t['j']): float(t['z_ref']) for t in tiles}
    shift = 8
    fx = float(1 << shift)
    out = tags.copy()
    recs, n = [], 0
    thin = {}
    for b in barriers:
        T = b['tris']
        rec = {'path': b['path'], 'label': b['label'], 'triangles': int(len(T))}
        cid = lid.get(b['label'])
        if cid is None:
            rec.update({'painted_px': 0, 'why': 'no class id'})
            recs.append(rec)
            continue
        c = T[..., :2].mean(1)
        ti = np.clip(np.floor((c[:, 0] - a.x0) / a.tile_m).astype(np.int64), 0, nt - 1)
        tj = np.clip(np.floor((c[:, 1] - a.y0) / a.tile_m).astype(np.int64), 0, nt - 1)
        g = np.array([zref[(int(i), int(j))] for i, j in zip(ti, tj)], np.float64)
        polys = band_polygons(T, g, g + a.cut_height_m)
        rec.update({'class_id': int(cid), 'band_parts': len(polys),
                    'ground_z_m': sorted({round(float(v), 3) for v in g})})
        pix = [np.round(np.stack([(Q[:, 0] - a.x0) / mpp - 0.5, (a.y1 - Q[:, 1]) / mpp - 0.5], 1) * fx
                        ).astype(np.int64) for Q in polys]
        if not pix:
            rec.update({'painted_px': 0, 'why': 'no surface between the ground and the cut height'})
            recs.append(rec)
            continue
        allp = np.concatenate(pix)
        u0 = max(0, int(math.floor(allp[:, 0].min() / fx)) - 1)
        u1 = min(N, int(math.ceil(allp[:, 0].max() / fx)) + 2)
        v0 = max(0, int(math.floor(allp[:, 1].min() / fx)) - 1)
        v1 = min(N, int(math.ceil(allp[:, 1].max() / fx)) + 2)
        if u1 <= u0 or v1 <= v0:
            rec.update({'painted_px': 0, 'why': 'outside the frame'})
            recs.append(rec)
            continue
        mask = np.zeros((v1 - v0, u1 - u0), np.uint8)
        off = np.array([u0, v0], np.int64) * (1 << shift)
        lines = []
        for P in pix:
            Q = (P - off).astype(np.int32)
            if len(Q) >= 3:
                cv2.fillConvexPoly(mask, Q, 1, lineType=cv2.LINE_4, shift=shift)
            if len(Q) >= 2:
                lines.append(Q)
        if lines:
            cv2.polylines(mask, lines, True, 1, lineType=cv2.LINE_4, shift=shift)
        m = mask.astype(bool)
        sub = out[v0:v1, u0:u1]
        thick_px = max(0.0, 2.0 * float(_dist_inside(np.pad(m, 1)).max()) - 1.0)
        thin_ = bool(m.any()) and a.barrier_min_m > 0 and thick_px * mpp < a.barrier_min_m
        rec.update({'painted_px': int(m.sum()), 'changed_px': int((sub[m] != cid).sum()),
                    'window_px': [int(u0), int(v0), int(u1), int(v1)], 'thickness_m': round(thick_px * mpp, 4),
                    'thin': thin_})
        sub[m] = cid
        if thin_:
            if cid not in thin:
                thin[cid] = np.zeros((N, N), bool)
            thin[cid][v0:v1, u0:u1] |= m
        if m.any():
            n += 1
        recs.append(rec)
    changed = int((out != tags).sum())
    log('barriers (1.2 item 4): %d of %d things of roles %s painted between the ground and %g m above it; %d px '
        'changed in the class raster' % (n, len(barriers), ', '.join(U.BARRIER_ROLES), a.cut_height_m, changed))
    out, trec = thicken_barriers(a, out, thin, role_of, log)
    trec['thin_things'] = sum(1 for r_ in recs if r_.get('thin'))
    return out, recs, n, trec


def thicken_barriers(a, out, thin, role_of, log):
    """1.2 item 4 (exporter 1.3.4), MINIMUM THICKNESS: the thin things of paint_barriers (each nowhere --barrier-min-m
    thick: a bare wall plane, a pane, a thin partition) are walls --barrier-min-m thick. Their pixels together (thin:
    {class id: mask}) are closed by a disc of diameter --barrier-min-m (a gap narrower than that between them is wall:
    the cavity between the two planes of a hollow wall, a joint), and every pixel within half that of the medial line of
    a part still thinner (a pixel of the closed mask at least as far from the outside as its eight neighbours, its
    thickness twice that distance less one) is added; an added pixel takes the class of the nearest thin thing's pixel
    (ties: the lower class id) and is painted only where the raster is of no barrier role, so a thicker thing keeps its
    own pixels and the things thick enough are painted as they are. WHY: the engine resolves no barrier thinner than
    about 0.18 m indoors (its walk grid's cells are 0.3125 u and its taut walks may leave their surface by 0.35 u; u =
    0.25 m), so its ways ran through a pane or a bare plane drawn one pixel wide. Returns the raster and the record."""
    import numpy as np
    import cv2
    import usd_scene as U
    N = out.shape[0]
    r = 0.5 * a.barrier_min_m / a.mpp
    rec = {'rule': 'thin things (nowhere barrier_min_m thick) closed by a disc of diameter barrier_min_m and grown to '
                   'half of it about the medial line of every part still thinner; painted only over pixels of no '
                   'barrier role', 'barrier_min_m': a.barrier_min_m, 'radius_px': round(r, 4),
           'classes': sorted(int(k) for k in thin), 'closed_px': 0, 'medial_px': 0, 'added_px': 0}
    if not thin or r < 0.5:
        return out, rec
    Um = np.zeros((N, N), bool)
    for k in sorted(thin):
        Um |= thin[k]
    dil = _dist_inside(~Um) <= r                       # within r of a thin thing's pixel
    closed = (_dist_inside(dil) > r) | Um              # and that eroded by r: the closing
    d = _dist_inside(closed)
    medial = closed & (d >= cv2.dilate(d, np.ones((3, 3), np.uint8))) & (2.0 * d - 1.0 < 2.0 * r)
    grown = (_dist_inside(~medial) <= r) if medial.any() else np.zeros_like(Um)
    bar_ids = [k for k, v in role_of.items() if v in U.BARRIER_ROLES]
    add = (closed | grown) & ~Um & ~np.isin(out, bar_ids)
    best = np.full((N, N), np.inf, np.float32)
    cls = np.zeros((N, N), out.dtype)
    for k in sorted(thin):
        dk = _dist_inside(~thin[k])
        better = dk < best
        best[better] = dk[better]
        cls[better] = k
    out = out.copy()
    out[add] = cls[add]
    rec.update({'closed_px': int((closed & ~Um).sum()), 'medial_px': int(medial.sum()), 'added_px': int(add.sum())})
    log('barriers (1.2 item 4): thin things made walls %g m thick: %d px added (%d of them closing gaps narrower than '
        'that)' % (a.barrier_min_m, rec['added_px'], int((closed & ~Um & add).sum())))
    return out, rec


def doorway_rows(sl, tl, hl, hs, bar, reach, mpp):
    """1.2 item 4 (exporter 1.3.4) DOORWAY: the depth range of the wall an opening's footprint stands in. sl, tl: each
    window pixel's offset (metres) along the footprint's width and its depth; hl, hs: their half sizes; bar: the window's
    barrier pixels. The rows parallel to the face, one pixel apart within the footprint's depth, whose continuation
    beyond either end of its width (up to `reach`) is at least OPENING_ROW_BARRIER_SHARE barrier are the wall's rows;
    returns the depth range from the first of them to the last (pixel edges, inside the footprint), or None when no
    row is."""
    import numpy as np
    beyond = (np.abs(sl) > hl) & (np.abs(sl) <= hl + reach) & (np.abs(tl) <= hs)
    if not beyond.any():
        return None
    rows = np.rint(tl[beyond] / mpp).astype(np.int64)
    r0 = int(rows.min())
    n = int(rows.max()) - r0 + 1
    pos = sl[beyond] > 0
    walled = np.zeros(n, bool)
    for side in (pos, ~pos):
        if not side.any():
            continue
        tot = np.bincount(rows[side] - r0, minlength=n)
        nbar = np.bincount(rows[side] - r0, weights=bar[beyond][side].astype(np.float64), minlength=n)
        walled |= (tot > 0) & (nbar >= OPENING_ROW_BARRIER_SHARE * np.maximum(tot, 1))
    if not walled.any():
        return None
    k = np.nonzero(walled)[0]
    return max(-hs, (r0 + int(k.min()) - 0.5) * mpp), min(hs, (r0 + int(k.max()) + 0.5) * mpp)


def paint_openings(a, tags, openings, ct, role_of, log):
    """1.2 item 4 (exporter 1.3.1): every opening prim (active or inactive) painted over the class raster as its class
    id, after everything else, at its footprint: the minimum-area rectangle of its mesh points (pixel centres inside
    it; its short side at least one pixel). EXTENSION (an exporter rule): a door leaf is thinner than the wall it stands
    in, so the footprint alone leaves wall pixels on both faces of the wall and the doorway closed; on each side of the
    rectangle along its depth axis (the short axis), the rows of pixels parallel to the face (one pixel apart, across
    the opening's width) are taken from the face outwards while at least OPENING_ROW_BARRIER_SHARE of a row is of the
    barrier roles (U.OPENING_THROUGH_ROLES), never farther than --opening-reach-m, and their barrier pixels painted.
    Returns the painted raster, the records and the count of prims painted."""
    import numpy as np
    import usd_scene as U
    N = tags.shape[0]
    mpp = a.mpp
    lid = U.label_to_id(ct)
    bar_ids = [k for k, v in role_of.items() if v in U.OPENING_THROUGH_ROLES]
    is_bar = np.isin(tags, bar_ids)
    out = tags.copy()
    recs, n = [], 0
    reach = float(a.opening_reach_m)
    for o in openings:
        rec = {k: o.get(k) for k in ('path', 'label', 'active', 'centre_m', 'size_m', 'long_axis_deg', 'corners_m',
                                     'z_m', 'points')}
        cid = lid.get(o['label'])
        if cid is None or not o.get('points'):
            rec['painted_px'] = 0
            rec['why'] = 'no class id' if cid is None else 'no mesh points'
            recs.append(rec)
            continue
        c = np.array(o['centre_m'], float)
        ang = math.radians(o['long_axis_deg'])
        el = np.array([math.cos(ang), math.sin(ang)])
        es = np.array([-math.sin(ang), math.cos(ang)])
        hl = 0.5 * o['size_m'][0]
        hs = max(0.5 * o['size_m'][1], 0.5 * mpp)
        R = math.hypot(hl + reach, hs + reach) + 2 * mpp
        # pixel window around it (pixel centres: x = x0 + (u + 0.5) mpp, y = y1 - (v + 0.5) mpp)
        u0 = max(0, int(math.floor((c[0] - R - a.x0) / mpp)))
        u1 = min(N, int(math.ceil((c[0] + R - a.x0) / mpp)) + 1)
        v0 = max(0, int(math.floor((a.y1 - c[1] - R) / mpp)))
        v1 = min(N, int(math.ceil((a.y1 - c[1] + R) / mpp)) + 1)
        if u1 <= u0 or v1 <= v0:
            rec['painted_px'] = 0
            rec['why'] = 'outside the frame'
            recs.append(rec)
            continue
        uu, vv = np.meshgrid(np.arange(u0, u1), np.arange(v0, v1))
        x = a.x0 + (uu + 0.5) * mpp - c[0]
        y = a.y1 - (vv + 0.5) * mpp - c[1]
        sl = x * el[0] + y * el[1]          # along the opening's width (long axis)
        tl = x * es[0] + y * es[1]          # along its depth (short axis)
        across = np.abs(sl) <= hl
        bar = is_bar[v0:v1, u0:u1]
        # 1.3.4 DOORWAY (doorway_rows): a footprint deeper than the wall it stands in (a leaf drawn open, a frame or a
        # sill that stands out of the wall) is cut along its depth to that wall, so the doorway is the gap in the wall
        # and the floor beside it stays floor; a near-square footprint (a leaf open at a right angle) may have its
        # width along its short side: when its long side finds no wall row, its axes are taken the other way round, if
        # that finds a wall narrower than the footprint. Otherwise (a door standing in no wall) it is painted whole.
        lo_t, hi_t = -hs, hs
        cut = None
        if a.opening_doorway:
            got = doorway_rows(sl, tl, hl, hs, bar, reach, mpp)
            if got is None:
                got = doorway_rows(tl, sl, hs, hl, bar, reach, mpp)
                if got is not None and got[1] - got[0] < 2 * hl - mpp:
                    sl, tl, hl, hs = tl, sl, hs, hl
                    across = np.abs(sl) <= hl
                else:
                    got = None
            if got is not None:
                lo_t, hi_t = got
                cut = [round(lo_t, 4), round(hi_t, 4)]
        foot = across & (tl >= lo_t) & (tl <= hi_t)
        ext = np.zeros_like(foot)
        depth_m = [0.0, 0.0]
        for k, sign in enumerate((1.0, -1.0)):
            d = sign * tl - (hi_t if sign > 0 else -lo_t)   # distance beyond the (doorway's) face on this side
            band = across & (d > 0) & (d <= reach)
            if not band.any():
                continue
            # rows parallel to the face, one pixel apart: a row is part of the wall the opening stands in when at
            # least half of its pixels across the opening are barrier; the extension takes the barrier pixels of the
            # rows from the face up to the first row that is not (a wall running across the face at the opening's
            # edge is one or two columns of a row: it never carries the extension along itself)
            row = np.ceil(d[band] / mpp).astype(np.int64)
            nrow = int(row.max()) + 1
            tot = np.bincount(row, minlength=nrow)
            nbar = np.bincount(row, weights=bar[band].astype(np.float64), minlength=nrow)
            ok = (tot > 0) & (nbar >= OPENING_ROW_BARRIER_SHARE * np.maximum(tot, 1))
            last = 0
            for r_ in range(1, nrow):
                if tot[r_] == 0:
                    continue
                if not ok[r_]:
                    break
                last = r_
            if last:
                rr = np.zeros(band.shape, np.int64)
                rr[band] = row
                ext |= band & bar & (rr <= last)
                depth_m[k] = round(last * mpp, 4)
        paint = foot | ext
        sub = out[v0:v1, u0:u1]
        sub[paint] = cid
        rec.update({'class_id': int(cid), 'footprint_px': int(foot.sum()), 'extension_px': int((ext & ~foot).sum()),
                    'extension_m': depth_m, 'doorway_m': cut,
                    'painted_px': int(paint.sum()), 'window_px': [int(u0), int(v0), int(u1), int(v1)]})
        if paint.any():
            n += 1
        recs.append(rec)
        log('opening %s (%s, %s): footprint %.3f x %.3f m at (%.3f, %.3f), long axis %.1f deg; painted %d px '
            '(footprint %d, extension through barrier pixels %d: %.3f m and %.3f m beyond its faces)' % (
                o['path'], o['label'], 'active' if o['active'] else 'INACTIVE', o['size_m'][0], o['size_m'][1],
                c[0], c[1], o['long_axis_deg'], rec['painted_px'], rec['footprint_px'], rec['extension_px'],
                depth_m[0], depth_m[1]))
    return out, recs, n


def main(argv=None):
    a = parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.log_dir, exist_ok=True)
    logf = open(os.path.join(a.log_dir, 'export.log'), 'a')
    t_start = time.time()

    def log(s):
        line = '%s %s' % (time.strftime('%Y-%m-%dT%H:%M:%S'), s)
        print(line, flush=True)
        logf.write(line + '\n')
        logf.flush()

    log('export_isaac.py %s: area %s, frame [%g, %g, %g, %g], mpp %g, stage %s, pid %d' % (
        EXPORTER_VERSION, a.area, a.x0, a.y0, a.x1, a.y1, a.mpp, rec_path(a.stage), os.getpid()))
    obj_files = ('class_table.json', 'env_objects.json')
    for f in (obj_files if a.objects_only else os.listdir(a.out)):   # objects only: the render files stay untouched
        p = os.path.join(a.out, f)
        if os.path.isfile(p):
            os.chmod(p, os.stat(p).st_mode | stat.S_IWUSR)
    if a.objects_only:   # OpenUSD only, no capture (Kit started headless first when pxr needs it: kit_boot.py)
        import kit_boot
        app0 = kit_boot.ensure_pxr()
        if app0 is not None:
            log('objects only: pxr needs Kit under this python: started headless (no capture)')
        try:
            facts = scene_facts(a, log)
        except Exception:
            if app0 is not None:
                app0.close()
            raise
        write_json(os.path.join(a.out, 'class_table.json'), facts['class_table'])
        write_json(os.path.join(a.out, 'env_objects.json'), objects_file(facts), indent=None)
        write_json(os.path.join(a.log_dir, 'objects_only.json'), {
            'area': a.area, 'frame': [a.x0, a.y0, a.x1, a.y1], 'stage': rec_path(a.stage),
            'exporter': 'export_isaac.py %s --objects-only' % EXPORTER_VERSION, 'objects': len(facts['objects']),
            'object_boxes': facts['box_stats'],
            'sha256': {f: sha256_file(os.path.join(a.out, f)) for f in obj_files}})
        if not a.no_read_only:
            for f in obj_files:
                os.chmod(os.path.join(a.out, f), 0o444)
        log('objects only: %d objects written' % len(facts['objects']))
        if app0 is not None:
            logf.close()
            app0.close()
        return 0
    from isaacsim import SimulationApp
    extra = ['--/omni/replicator/captureOnPlay=false']
    if not a.texture_streaming:
        extra.append('--/rtx-transient/resourcemanager/enableTextureStreaming=false')
    app = SimulationApp({'headless': True, 'renderer': 'RaytracedLighting', 'anti_aliasing': 4, 'multi_gpu': False,
                         'width': 1280, 'height': 720, 'sync_loads': True, 'extra_args': extra})
    rc = 1
    try:
        rc = run(a, app, log, t_start)
    except Exception as e:  # noqa
        import traceback
        log('FAILED: %s\n%s' % (e, traceback.format_exc()))
        rc = 1
    finally:
        log('closing Isaac Sim (exit code %d), %.1f s in all' % (rc, time.time() - t_start))
        logf.close()
        app.close()
    return rc


def objects_file(facts):
    return {'n': len(facts['objects']), 'frame': 'isaac (the stage world frame, metres)',
            'box_convention': 'bbox_centre world metres; bbox_extent half sizes along the box axes; bbox_rotation '
                              '[pitch, yaw, roll] degrees, yaw turning +x toward +y; the box axes are those of the '
                              'labelled prim (or point instance) itself',
            'objects': facts['objects']}


def run(a, app, log, t_start):
    import numpy as np
    import cv2
    import carb
    import omni.usd
    import omni.replicator.core as rep
    from isaacsim.core.utils.stage import is_stage_loading
    import usd_scene as U
    t0 = time.time()
    facts = scene_facts(a, log)
    cap_layer = os.path.join(a.log_dir, 'capture_stage.usda')
    if os.path.exists(cap_layer):
        os.remove(cap_layer)
    cam_info = write_capture_layer(a, facts, cap_layer, log)
    t_facts = time.time() - t0
    settings = carb.settings.get_settings()
    for k, v in RTX_SETTINGS.items():
        settings.set(k, v)
    settings.set('/omni/replicator/captureOnPlay', False)
    rep.orchestrator.set_capture_on_play(False)   # captures happen only on explicit steps
    if not a.texture_streaming:
        settings.set('/rtx-transient/resourcemanager/enableTextureStreaming', False)
    ctx = omni.usd.get_context()
    t1 = time.time()
    if not ctx.open_stage(cap_layer):
        raise RuntimeError('could not open %s' % cap_layer)
    for _ in range(10):
        app.update()
    while is_stage_loading():
        app.update()
    for k, v in RTX_SETTINGS.items():   # a stage open may reset render settings: set them again
        settings.set(k, v)
    t_open = time.time() - t1
    log('capture stage opened in %.1f s' % t_open)
    # exposure: the stored calibration, a given ISO, or a calibration on this frame (then stored)
    expo = None
    if a.exposure_iso is not None:
        expo = {'film_iso': a.exposure_iso, 'rule': 'given on the command line'}
    elif a.exposure_file and os.path.isfile(a.exposure_file):
        expo = json.load(open(a.exposure_file))
        log('exposure from %s: film ISO %.4g (calibrated on %s)' % (rec_path(a.exposure_file), expo['film_iso'],
                                                                    expo.get('calibrated_on')))
    # one render product for the whole run (creating and destroying render products crashed Kit's post-process
    # graph in a test): exposure calibration, the capture and the cut use the same annotators
    N = int(round((a.x1 - a.x0) / a.mpp))
    rp = rep.create.render_product(cam_info['camera_path'], (N, N))
    anns = {'rgb': rep.AnnotatorRegistry.get_annotator('rgb'),
            'sem': rep.AnnotatorRegistry.get_annotator('semantic_segmentation',
                                                       init_params={'colorize': False,
                                                                    'semanticTypes': [a.sem_type]}),
            'depth': rep.AnnotatorRegistry.get_annotator('distance_to_image_plane')}
    for an in anns.values():
        an.attach([rp])
    rep.orchestrator.set_capture_on_play(False)
    ct = facts['class_table']
    smap = SemanticMap(ct, facts['label_chains'], a.sem_type)
    far_m = cam_info['far_m']
    t2 = time.time()
    for _ in range(a.warmup):
        app.update()
    if expo is None:
        expo = calibrate_exposure(a, app, rep, settings, anns, log, smap, far_m)
        if a.exposure_file:
            write_json(a.exposure_file, expo)
    settings.set('/rtx/post/tonemap/filmIso', float(expo['film_iso']))
    t_cal = time.time() - t2
    t3 = time.time()
    for _ in range(4):
        app.update()
    conv = capture(rep, anns, a.subframes)
    t_render = time.time() - t3
    log('rendered %dx%d: %d capture steps, mean abs change between steps %s, %.1f s' % (
        N, N, len(conv) + 1, conv, t_render))
    rgb = np.asarray(anns['rgb'].get_data())[..., :3].astype(np.uint8).copy()
    rec_settings = {k: jsonable(settings.get(k)) for k in RECORD_SETTINGS}
    # -- the class raster (1.2 item 4), uncut: semantic ids -> class ids; no hit -> void. The depth annotator
    # returns metres on every stage (metersPerUnit 1 and 0.01 tested, README.md): height = camera z - depth.
    tags_u, rec_u, depth, void_u = read_render(anns, smap, far_m)
    id_to_labels = rec_u.pop('id_to_labels')
    if tags_u.shape != (N, N) or rgb.shape[:2] != (N, N):
        raise RuntimeError('unexpected raster sizes %s %s' % (tags_u.shape, rgb.shape))
    for k in ('semantic_ids_with_several_labels', 'semantic_ids_unmapped'):
        if rec_u[k]:
            log('%s: %s' % (k.replace('_', ' '), rec_u[k]))
    role_of = {int(k): e['role'] for k, e in ct['classes'].items()}
    mpu = facts['mpu']
    cam_z = cam_info['camera_xyz_m'][2]
    zlow = min(facts['zbot'], cam_z - 1.0)   # the lowest labelled bottom in the frame
    zmap_u = cam_z - depth
    zmap_u[void_u] = np.nan
    hit = ~void_u
    depth_check = {'hit_px': int(hit.sum()), 'void_px': int(void_u.sum()),
                   'no_hit_values': sorted({str(v) for v in np.unique(depth[void_u])[:5]}) if void_u.any() else [],
                   'hit_depth_m_min_max': [round(float(depth[hit].min()), 4), round(float(depth[hit].max()), 4)]
                   if hit.any() else None,
                   'expected_hit_depth_m': [round(a.clearance_m, 4), round(cam_z - zlow, 4)],
                   'rule': 'depth (distance_to_image_plane) is read as metres on every stage; height = camera z - '
                           'depth; a hit nearer than the clearance above the tallest thing or farther than the lowest '
                           'labelled bottom would mean other units'}
    if hit.any() and (depth[hit].min() < a.clearance_m - 0.5 or depth[hit].max() > cam_z - zlow + 0.5):
        depth_check['warning'] = 'hit depths outside the expected range in metres: check the depth units'
        log('WARNING: depth annotator values %s outside the expected %s (metres)' % (
            depth_check['hit_depth_m_min_max'], depth_check['expected_hit_depth_m']))
    log('depth: %d hit px (%.2f-%.2f m from the camera), %d void px (annotator value %s)' % (
        depth_check['hit_px'], *(depth_check['hit_depth_m_min_max'] or [float('nan')] * 2), depth_check['void_px'],
        depth_check['no_hit_values']))
    # -- THE CUT (1.2 item 4): the class raster again with the near clipping plane at floor + cut_height_m
    t4 = time.time()
    floor_ids = [k for k, v in role_of.items() if v in FLOOR_ROLES]
    ground_ids = [k for k, v in role_of.items() if v in GROUND_ROLES]
    walk_ids = [k for k, v in role_of.items() if v in WALKABLE_ROLES]
    none_ids = [k for k, v in role_of.items() if v == U.NONE_ROLE]
    from pxr import Gf, UsdGeom
    camp = UsdGeom.Camera(ctx.get_stage().GetPrimAtPath(cam_info['camera_path']))
    near0, far0 = cam_info['clipping_range_stage_units']

    def measure_floor(tg, zm):
        """The floor: the median height of the floor-role pixels, else of the ground-role pixels."""
        for ids, how in ((floor_ids, 'roles %s' % ', '.join(FLOOR_ROLES)),
                         (ground_ids, 'roles %s (no pixel of roles %s)' % (', '.join(GROUND_ROLES),
                                                                           ', '.join(FLOOR_ROLES)))):
            m = np.isin(tg, ids) & np.isfinite(zm)
            if m.any():
                return float(np.median(zm[m])), how, int(m.sum())
        return None, 'no pixel of roles %s' % ', '.join(GROUND_ROLES), 0

    def render_cut(z_plane):
        near_m = cam_z - z_plane
        if near_m <= near0 * mpu:
            raise RuntimeError('the cut plane %.3f m lies above the camera\'s near plane' % z_plane)
        camp.GetClippingRangeAttr().Set(Gf.Vec2f(near_m / mpu, far0))
        for _ in range(4):
            app.update()
        cv = capture(rep, anns, a.subframes)
        tg, rc, dp, vd = read_render(anns, smap, far_m)
        rc.pop('id_to_labels')
        zm = cam_z - dp
        zm[vd] = np.nan
        return {'tags': tg, 'rec': rc, 'depth': dp, 'void': vd, 'zmap': zm, 'conv': cv, 'near_m': near_m,
                'plane_z': z_plane}

    floor_z, floor_from, floor_px = measure_floor(tags_u, zmap_u)
    floor_from = 'the uncut raster, ' + floor_from
    cut = {'mode': a.cut, 'cut_height_m': a.cut_height_m, 'enclosed_share_threshold': a.enclosed_share,
           'floor_roles': list(FLOOR_ROLES), 'walkable_roles': list(WALKABLE_ROLES),
           'covered_rule': 'a walkable pixel of the cut raster is covered when the uncut raster shows there a class '
                           'that is neither walkable nor of role none'}
    rc_ = None
    if floor_z is None and zlow < cam_z - 1.0:
        # no floor seen from above (a ceiling or a roof over all of it): a provisional cut at the lowest labelled
        # bottom in the frame + the cut height, and the floor measured in that render
        rc_ = render_cut(zlow + a.cut_height_m)
        floor_z, how, floor_px = measure_floor(rc_['tags'], rc_['zmap'])
        floor_from = 'no floor pixel in the uncut raster; a provisional cut at the lowest labelled bottom %.3f m + ' \
                     '%g m: %s' % (zlow, a.cut_height_m, how)
        cut['provisional_cut'] = {'plane_z_m': round(zlow + a.cut_height_m, 4),
                                  'floor_z_m': None if floor_z is None else round(floor_z, 4), 'floor_px': floor_px}
        if floor_z is not None and abs(floor_z + a.cut_height_m - rc_['plane_z']) > 0.05:
            rc_ = None   # render again at the measured floor
    cut.update({'floor_from': floor_from, 'floor_px': floor_px})
    tags_c, depth_c, rec_c, conv_c = None, None, None, []
    if floor_z is not None:
        cut_z = floor_z + a.cut_height_m
        rc_ = rc_ or render_cut(cut_z)
        cut_z = rc_['plane_z']
        tags_c, rec_c, depth_c, void_c, conv_c = rc_['tags'], rc_['rec'], rc_['depth'], rc_['void'], rc_['conv']
        camp.GetClippingRangeAttr().Set(Gf.Vec2f(near0, far0))   # the capture layer on disk keeps the uncut range
        cut.update({'floor_z_m': round(floor_z, 4), 'cut_plane_z_m': round(cut_z, 4),
                    'near_clip_m': round(rc_['near_m'], 4), 'near_clip_stage_units': round(rc_['near_m'] / mpu, 4)})
        for k in ('semantic_ids_with_several_labels', 'semantic_ids_unmapped'):
            if rec_c[k]:
                log('cut render, %s: %s' % (k.replace('_', ' '), rec_c[k]))
        walk = np.isin(tags_c, walk_ids)
        covered = walk & ~np.isin(tags_u, walk_ids + none_ids)
        share = float(covered.sum()) / float(walk.sum()) if walk.any() else None
        with np.errstate(invalid='ignore'):
            above = walk & ((cam_z - depth) > cut_z) & ~void_u
        cut.update({'walkable_px_cut': int(walk.sum()), 'covered_px': int(covered.sum()),
                    'enclosed_share': None if share is None else round(share, 4),
                    'auto_keeps': 'cut' if (share is not None and share > a.enclosed_share) else 'uncut',
                    'diagnostic_walkable_px_under_a_surface_above_the_cut_plane': int(above.sum()),
                    'diagnostic_share_under_a_surface_above_the_cut_plane':
                        round(float(above.sum()) / float(walk.sum()), 4) if walk.any() else None,
                    'void_px_cut': int(void_c.sum()), 'convergence_cut': conv_c})
    else:
        cut.update({'floor_z_m': None, 'enclosed_share': None, 'auto_keeps': 'uncut',
                    'note': 'no floor or ground pixel (uncut raster and provisional cut): the cut is not rendered'})
    if a.cut == 'on' and tags_c is None:
        raise RuntimeError('--cut on, but the cut could not be rendered: %s' % cut.get('note'))
    keep_cut = {'auto': cut['auto_keeps'] == 'cut', 'on': True, 'off': False}[a.cut]
    cut['kept'] = 'cut' if keep_cut else 'uncut'
    cut['seconds'] = round(time.time() - t4, 1)
    log('THE CUT: floor z %s m (%s, %d px), cut plane z %s m; walkable px of the cut raster %s, covered from above '
        'in the uncut raster %s, enclosed share %s (threshold %g): auto keeps the %s raster; --cut %s: the %s raster '
        'is kept' % (cut.get('floor_z_m'), floor_from, cut['floor_px'], cut.get('cut_plane_z_m'),
                     cut.get('walkable_px_cut'), cut.get('covered_px'), cut.get('enclosed_share'), a.enclosed_share,
                     cut['auto_keeps'], a.cut, cut['kept']))
    tags = smap.to_u8(tags_c if keep_cut else tags_u, 'the %s class raster' % cut['kept'])
    zmap = (cam_z - depth_c) if keep_cut else zmap_u
    if keep_cut:
        zmap[no_hit(depth_c, far_m)] = np.nan
    t_cut = time.time() - t4
    # -- barriers (1.2 item 4, 1.3.4): every thing of a barrier role painted where it stands at a walker's height,
    # the ground under it from the ground tiles of the raster before this step
    tags_before_barriers = tags.copy()
    band_tiles, _ = ground_tiles(a, tags, zmap, role_of)
    tags, barrier_recs, barriers_painted, barrier_thick = paint_barriers(a, tags, facts['barriers'], band_tiles, ct,
                                                                         role_of, log)
    # -- openings (1.2 item 4, 1.3.1): every opening prim, active or inactive, painted after everything else
    tags_before_openings = tags.copy()
    tags, opening_recs, openings_painted = paint_openings(a, tags, facts['openings'], ct, role_of, log)
    log('openings painted: %d of %d opening prims (%d px changed in the class raster)' % (
        openings_painted, len(facts['openings']), int((tags != tags_before_openings).sum())))
    cv2.imwrite(os.path.join(a.out, 'topdown_rgb.png'), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    cv2.imwrite(os.path.join(a.out, 'topdown_tags.png'), tags)
    for nm, tg in (('tags_uncut.png', tags_u), ('tags_cut.png', tags_c),
                   ('tags_before_barriers.png', tags_before_barriers), ('tags_before_openings.png', tags_before_openings)):
        if tg is not None:
            cv2.imwrite(os.path.join(a.log_dir, nm), tg.astype(np.uint8) if tg.max() <= 255 else tg.astype(np.uint16))
    # -- meta (1.2 item 6)
    tiles, zmed = ground_tiles(a, tags, zmap, role_of)
    paint = [k for k, v in role_of.items() if v == 'road_line']
    paint_share = float(np.isin(tags, paint).mean()) if paint else 0.0
    void_id = smap.void_id
    void_share = float((tags == void_id).mean())
    nonvoid = tags != void_id
    unl_share = float((tags[nonvoid] == 0).mean()) if nonvoid.any() else 0.0
    meta = U.frame_meta(a.x0, a.y0, a.x1, a.y1, a.mpp, zmed)
    if a.ground == 'tiles':
        del meta['ground_z']
        meta.update({'tile_m': a.tile_m, 'nx': len({t['i'] for t in tiles}), 'ny': len({t['j'] for t in tiles}),
                     'capture_fov_deg': 0.0, 'max_lean_at_tile_edge': 0.0,
                     'ground_note': 'one orthographic capture; tiles carry only the ground height: z_ref = the '
                                    'median height of the tile\'s ground pixels (classes of role %s) from the depth '
                                    'of the same render; nothing leans (orthographic), so max_lean_at_tile_edge is '
                                    '0 and capture_fov_deg 0' % ', '.join(GROUND_ROLES),
                     'ground_z_median': round(zmed, 3), 'tiles': tiles})
    meta['road_paint'] = 'present' if paint_share > 0 else 'absent'
    meta['barriers_painted'] = int(barriers_painted)
    meta['openings_painted'] = int(openings_painted)
    if keep_cut:
        meta['cut_height_m'] = a.cut_height_m
    meta['capture'] = {
        'source': 'native Isaac Sim stage; no transplant manifest (the capture frame is the stage world frame)',
        'stage': rec_path(a.stage), 'area': a.area, 'exporter': 'export_isaac.py %s' % EXPORTER_VERSION,
        'renderer': 'Isaac Sim 5.1 headless, RTX RaytracedLighting, Replicator render product %d x %d' % (N, N),
        'camera': {'projection': 'orthographic', 'position_m': [round(v, 4) for v in cam_info['camera_xyz_m']],
                   'rotation': 'identity (looks along -Z; image right = +X, image up = +Y)',
                   'horizontal_aperture': cam_info['aperture'], 'vertical_aperture': cam_info['aperture'],
                   'aperture_units': 'tenths of a stage unit (10 x the frame side)',
                   'clipping_range_stage_units': [round(v, 3) for v in cam_info['clipping_range_stage_units']],
                   'height_above_tallest_m': a.clearance_m, 'metersPerUnit': mpu},
        'annotators': {'rgb': 'rgb (LdrColor, 8-bit), the uncut render',
                       'class': 'semantic_segmentation colorize=False, semantic type "%s"; ids remapped to '
                                'class_table.json; no hit (distance_to_image_plane +inf) -> class void (id %s); the '
                                '%s render (see capture.json "cut")' % (a.sem_type, void_id, cut['kept']),
                       'height': 'distance_to_image_plane, metres (ground tiles: camera z - depth)'},
        'lights': cam_info['lights'], 'sun': 'as authored' if a.keep_sun else 'every distant light turned to shine '
                                                                             'straight down (no cast shadows seen)',
        'exposure': expo, 'rtx_settings': rec_settings,
        'subframes_per_step': a.subframes, 'warmup_updates': a.warmup, 'convergence_mean_abs_change': conv,
        'hidden': {'rule': 'classes %s; classes %s with an enabled non-kinematic rigid body' % (
            a.hide_labels, a.vehicle_labels), 'prims': len(facts['hidden'])},
        'switched_off': {'rule': 'placed objects (not ground surfaces) whose box lies more than %g m outside the '
                                 'frame' % a.cull_beyond_m, 'prims': len(facts['cull'])},
        'point_instances': {'rule': 'every point instancer not switched off is switched off and its instances whose '
                                    'box meets the frame grown by %g m are written as ordinary prims referencing their '
                                    'prototype with the same world transform (Replicator semantic segmentation '
                                    'crashed on point instancers with labelled prototypes)' % a.realise_margin_m,
                            'instancers': len(facts['realised_instancers']), 'instances': len(facts['realise'])},
        'barriers': {'rule': 'things of roles %s painted where they stand, between the ground and %g m above it; '
                             'the things nowhere %g m thick made walls that thick' % (
                                 ', '.join(U.BARRIER_ROLES), a.cut_height_m, a.barrier_min_m),
                     'cut_height_m': a.cut_height_m, 'min_thickness_m': a.barrier_min_m,
                     'painted': int(barriers_painted), 'thin': barrier_thick['thin_things'],
                     'added_px': barrier_thick['added_px']},
        'material_labels': {'rule': 'an unlabelled mesh whose bound material is bound only to meshes of one class',
                            'meshes': [[p, lab] for p, lab, _ in facts['material_labels']]},
        'unlabelled_hidden': {'rule': ('meshes without a class after the material map, within %g m of the frame, '
                                       'hidden (--hide-unlabelled)' % a.realise_margin_m) if a.hide_unlabelled
                              else 'none hidden', 'prims': len(facts['hidden_unlabelled']),
                              'by_name': dict(collections.Counter(re.sub(r'(_Inst)?_?[0-9]+$', '', n)
                                                                  for _, n, _ in facts['hidden_unlabelled'])),
                              'by_material_count': len({m for _, _, m in facts['hidden_unlabelled']})},
        'unlabelled_share': round(unl_share, 5), 'unlabelled_share_note': 'of the non-void pixels',
        'void_share': round(void_share, 5), 'road_paint_share': round(paint_share, 5),
        'object_boxes': {'fit': a.box_fit, 'rule': (
            'upright box fitted to the XY points of the thing\'s meshes in the world frame (point instances: the '
            'prototype\'s convex-hull points under the instance transform): the minimum-area rectangle, unless it is '
            'less than 5 % smaller than the tightest rectangle at the prim\'s own yaw (then that yaw is kept); z from '
            'the world bounds; pitch = roll = 0; the prim box when there are no mesh points') if a.box_fit == 'mesh'
            else 'the box of the prim\'s own axes', **{k: v for k, v in facts['box_stats'].items()
                                                         if k not in ('largest_changes', 'box_fit')}},
        'semantic_ids_unmapped': rec_u['semantic_ids_unmapped'],
        'semantic_ids_with_several_labels': rec_u['semantic_ids_with_several_labels'],
        'capture_layer': rec_path(cap_layer),
        'seconds': {'scene_facts': round(t_facts, 1), 'open_stage': round(t_open, 1),
                    'warmup_and_exposure': round(t_cal, 1), 'render': round(t_render, 1), 'cut': round(t_cut, 1)}}
    write_json(os.path.join(a.out, 'topdown_meta.json'), meta)
    write_json(os.path.join(a.out, 'class_table.json'), ct)
    write_json(os.path.join(a.out, 'env_objects.json'), objects_file(facts), indent=None)
    pix = {}
    for k in sorted(int(v) for v in np.unique(tags)):
        pix[str(k)] = {'name': smap.names.get(k), 'role': role_of.get(k), 'px': int((tags == k).sum()),
                       'share': round(float((tags == k).mean()), 5)}
    cap = {'area': a.area, 'exporter_version': EXPORTER_VERSION, 'frame': [a.x0, a.y0, a.x1, a.y1], 'mpp': a.mpp,
           'N': N, 'camera': cam_info, 'cut': cut, 'depth_units_check': depth_check,
           'barriers': {'rule': 'every thing whose class has a role of %s (a labelled prim\'s meshes, a mesh the material '
                                'map labels, a realised point instance of a labelled prototype), painted as its class id '
                                'before the openings where it stands at a walker\'s height: the part of its surfaces '
                                'between the ground under it (the z_ref of the ground tile of the raster before this step '
                                'that holds the triangle) and %g m above it, projected straight down; every pixel the '
                                'projection touches (faces filled, outlines drawn 4-connected); things in path order; '
                                'the things nowhere %g m thick made walls that thick' % (
                                    ', '.join(U.BARRIER_ROLES), a.cut_height_m, a.barrier_min_m),
                        'painted': int(barriers_painted), 'band_tiles': band_tiles,
                        'changed_px': int((tags_before_openings != tags_before_barriers).sum()),
                        'min_thickness': barrier_thick, 'prims': barrier_recs},
           'openings': {'rule': 'every prim whose class normalises to a name of G.1\'s opening row, active or '
                                'inactive, painted as its class id after everything else: the minimum-area rectangle '
                                'of its mesh points, extended along its short (depth) axis on each side through the '
                                'rows parallel to its face (across its width) of which at least %g are pixels of roles '
                                '%s, from the face outwards up to %g m (their barrier pixels)' % (
                                    OPENING_ROW_BARRIER_SHARE, ', '.join(U.OPENING_THROUGH_ROLES), a.opening_reach_m),
                        'painted': int(openings_painted), 'prims': opening_recs,
                        'inactive_prims_met': facts['inactive_prims_met']},
           'class_pixels_kept_raster': pix,
           'semantic_remap': rec_u['semantic_remap'], 'semantic_remap_cut': rec_c['semantic_remap'] if rec_c else None,
           'semantic_label_choice': {
               'rule': 'usd_scene.choose_label: the one label of the class table; else the label the prim itself '
                       'carries (the deepest label of the stage\'s label chain with exactly these labels, else of the '
                       'longest chain within them, when unique); else the last listed label of the class table (a '
                       'fixed tie-break: Replicator\'s list order is not the hierarchy)',
               'uncut': rec_u['semantic_ids_with_several_labels'],
               'cut': rec_c['semantic_ids_with_several_labels'] if rec_c else None},
           'void': {'rule': 'distance_to_image_plane not finite (+inf), <= 0 or >= the far clipping distance %.3f m'
                            % far_m, 'class_id': void_id,
                    'uncut': {k: rec_u.get(k) for k in ('void_px', 'void_px_with_a_labelled_semantic_id',
                                                         'hit_px_with_background_id')},
                    'cut': {k: rec_c.get(k) for k in ('void_px', 'void_px_with_a_labelled_semantic_id',
                                                       'hit_px_with_background_id')} if rec_c else None},
           'id_to_labels': id_to_labels, 'material_labels': facts['material_labels'],
           'ambiguous_materials': facts['ambiguous_materials'], 'hidden': facts['hidden'],
           'switched_off': len(facts['cull']), 'exposure': expo, 'rtx_settings': rec_settings,
           'point_instances_realised': [['%s[%d]' % (ip, k), pr] for ip, k, pr, _ in facts['realise']],
           'unlabelled_hidden': facts['hidden_unlabelled'],
           'object_boxes': facts['box_stats'],
           'convergence': conv, 'tiles': tiles, 'ground_from': 'the %s raster and its depth' % cut['kept'],
           'stage_sha256': sha256_file(a.stage), 'labels': facts['labels'],
           'seconds': meta['capture']['seconds']}
    write_json(os.path.join(a.log_dir, 'capture.json'), cap)
    np.save(os.path.join(a.log_dir, 'depth_m.npy'), depth.astype(np.float32))
    if depth_c is not None:
        np.save(os.path.join(a.log_dir, 'depth_cut_m.npy'), depth_c.astype(np.float32))
    log('wrote %s (the %s class raster; void %.3f %%, unlabelled %.3f %% of the non-void pixels, road paint %.3f %%, '
        'ground z median %.3f m)' % (rec_path(a.out), cut['kept'], 100 * void_share, 100 * unl_share, 100 * paint_share, zmed))
    log('classes of topdown_tags.png: %s' % ', '.join('%s %s (%s) %.2f %%' % (k, v['name'], v['role'],
                                                                              100 * v['share'])
                                                        for k, v in pix.items()))
    # -- validation (1.2 item 9)
    t5 = time.time()
    if not a.no_validate:
        import validate_export as V
        val = V.validate(a, facts, tags, rgb, ct, log, zmax=cut.get('cut_plane_z_m') if keep_cut else None,
                         tags_rgb=tags_u if keep_cut else None)
        write_json(os.path.join(a.log_dir, 'validation.json'), val)
    else:
        val = {'passed': None}
    if not a.no_read_only:
        for f in ('topdown_rgb.png', 'topdown_tags.png', 'class_table.json', 'topdown_meta.json', 'env_objects.json'):
            os.chmod(os.path.join(a.out, f), 0o444)
    log('done: %s (validation %s), %.1f s (validation %.1f s)' % (
        rec_path(a.out), {True: 'passed', False: 'FLAGGED', None: 'not run'}[val.get('passed')], time.time() - t_start,
        time.time() - t5))
    return 0


if __name__ == '__main__':
    sys.exit(main())
