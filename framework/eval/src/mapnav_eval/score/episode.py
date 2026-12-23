"""THE episode scorer: every harness's episodes are scored by this code. EVALUATION SIDE ONLY.

    rec, params = score_episode(record, truth_dir, gt_dir=..., topology=..., init_gate=..., committed_node=...,
                                localizations=...)

``record`` is the episode record with its run fields filled (``score.record.new_record``); ``truth_dir`` holds the truth
dump the eval side wrote after the run (``score.channel.EvalChannel.dump_truth``):

* ``trajectory.jsonl``: one row per sample ``{t, x, y, yaw_deg}`` in the world frame (a rescue jump is a row with
  ``"rescue": true``);
* ``episode_truth.json``: ``start_pose``, ``final_pose``, ``goal`` (its footprints and front nodes, from the
  INDEPENDENT ground-truth graph: ``goal.front_nodes_source`` must be "gt_graph", never a method's parse),
  ``nodes_world`` {topology node id: [x, y]}, the frozen reference (``ref_length_m``, ``ref_footprint_id``,
  ``ref_front_node``, from the episode row; there is no recompute path), the episode row itself (``episode``: its
  ``area`` names the episode's success zones), ``run_rules`` and ``loaded_identity``.

Goals may have SEVERAL footprints (``goal.members[]``): every distance to the goal is the minimum over its footprints;
the SPL reference and the goal node are the row's frozen ``ref_length_m`` and ``ref_front_node`` (the footprint nearest
along the legal path, never the straight-line nearest); the oracle auto-stop fires at ANY footprint. A hub
(``goal_kind`` "hub": its members are a junction's branch nodes) is ONE area (owner decision O89, rule 2 of O74): the
convex hull of its members' footprints (``hub_area``), so every distance to it is to that area, 0 anywhere inside, and
the headline zone reaches around its edge; its members keep their front nodes and the frozen reference.

Evaluation fields, at the episode's success zones (owner decision O25; outdoors R6): success zones have a scale per
setting, outdoor or indoor (``ZONE_SCALES``), each zone a radius measured from the goal's footprint and closed (a
distance equal to its radius is inside). The setting is that of the episode's area (its truth dump's episode row,
``episode.area``): the area's ``success_zones`` entry in the scorer config (``success_zones``); an episode whose area
has none is refused (``SuccessZonesError``), never scored at another area's zones.
A room goal (an episode row's goal whose ``goal_kind`` is a place: a BIM area's room) is measured by walking (the
owner's ruling fw-27 (4), O25 amended for rooms; ``room_zone``): its distance is the run body's shortest walk on its
walkable field over the run's stage to the room's floor, from the run's room zone file (score inputs ``room_zone``,
checked against the truth dump's episode, stage and backend; a room goal without one is refused, ``RoomZoneError``);
``d_footprint_m``, the success columns, the false arrival and the auto-stop read that distance (``d_footprint_m`` null
where the position meets no walk to the room), and the parameters' ``success_zones`` carry ``measure`` "walk", so its
records never pool with the footprint's (``row_identity.check_zone_measures``). ``goal_distance`` is the one
distance for the scorer, the runner's start rule and the episode draw.
* ``success`` = declared arrival AND ``d_footprint_m`` within the headline zone AND the init gate did not fail (an
  ``unjudged`` gate, P24: the evaluation side lacked what to judge it on, makes every success column null, not
  recorded: the method is neither failed nor passed for it);
  ``success_middle_zone`` / ``success_outer_zone`` the same within the middle / outer zone, secondary columns;
  ``success_zones`` the zones it was scored at (the scale and its three radii); ``success_goal_node`` = declared
  arrival AND ``d_goal_node_m`` <= ``goal_node_radius`` (10 m from the frozen front node, in both settings) AND the
  init gate did not fail. An unknown declaration gives null.
* ``false_arrival`` (``false_arrival``): arrival declared AND ``d_footprint_m`` beyond the headline zone: the method
  said it had arrived and was not within it. False without a declared arrival or within the zone; null when arrival
  was declared and the distance is unknown (and when the declaration is unknown). The init gate plays no part.
* The walls rule (``walls``; clean round W2): a row whose goal stores the wall cells near it (``goal.walls``,
  indoors) arrives only where no wall stands between the end and the goal: ``success`` and ``false_arrival`` at the
  headline zone (and SPL with them) count an end within the zone whose straight line to the zone's nearest point
  crosses a wall as not arrived; ``goal_side`` records the end's side ("own", "far": a wall between; null beyond the
  headline zone or without stored walls). The distance and the columns built on distances (the middle and outer
  zones, the auto-stop, the ladder's zone entries) stay distances. A row without ``goal.walls`` is scored as before.
* ``goal_before`` (the second score; clean round W2): a row whose goal was changed by the goal zone rule keeps the
  goal as it was (``goal.before``: its pieces and their frozen length); the scorer reports success and SPL on it too,
  at the headline zone by distance, as side numbers no table uses by default: {rule, success, spl, d_footprint_m,
  ref_length_m}; null without ``goal.before``.
* ``d_footprint_m``: final true position to the goal (0 inside); ``d_goal_node_m``: to the frozen front node.
* ``path_length_m``: the true path, rescue jumps excluded; ``ref_length_m``: the frozen reference;
  ``spl`` = success * ref / max(path, ref).
* ``success_oracle_autostop``: the true path ever came within ``autostop_radius`` (default the headline zone) of a
  footprint (a diagnostic, not gated).
* compliance: ``carriageway_off_crossing_m`` and ``unmarked_crossings`` (``score.compliance``).
* ``localization.initial``: ``committed_node`` (the harness's first localization, e.g. the init gate's leading region),
  ``true_nearest_node`` (the topology node nearest the true start), their ``hops`` on the topology graph,
  ``graph_error_m`` (true start to the committed node), and the init ``gate``.
* ``localization.moving_steps``: every localization after the first (``localizations``: ``[{"t_s", "node"}]`` in time
  order, ``t_s`` on the simulator clock): ``node_acc`` (node = the true nearest node then), ``nbr_acc`` (it or a
  topology neighbour), ``err_m_mean`` (true position to the node), and ``per_metre`` binned by the true distance walked.
  A diagnostic of the rows that carry a node (P24): a localization that is a map point with no node is judged in metres
  on the runner's localization record (``mapnav_runner.scoring.recorded_localizations``), not here.

* ``metrics`` (a block of its own, ``score.metrics``): the metric ladder's stored values, the run's failure reason
  (``score.failure``) and its goal result (``score.goals``) on the true trace. An episode row may declare its goal as a
  tree (``goal_spec``, ``mapnav.goal/1``); then ``success`` is the tree's (every stage in order, the last at the final
  pose, a declared arrival, a passed gate) and SPL follows it. A row without one has the default goal, whose success is
  the rule above: old rows score as they did.

An area's zone setting and comparison pins come from its manifest's ``scoring`` block when it has one, else from the
scorer config (``score.area_scoring``); a manifest-scored run records ``area_scoring`` in its parameters.

Comparison scoring (``purpose`` "comparison", the default) REQUIRES the band raster of the episode's area as the
scorer config pins it (``require_band_raster``: its decoded pixels, its grid, and of what the config names its sources
the G* beside it; ``BandRasterError`` otherwise), a truth dump whose loaded stage is the one its band was captured from
where the config names one (``require_band_stage``), and whose ``run_rules`` show the out-of-area rule the config pins
for that area (``AreaRuleError`` otherwise); "diagnostic" scores without them. The parameters record the purpose, the
scorer config's sha256, the raster's pixels' sha256, the run rules and the loaded scene, so ``score.pairing`` pairs only
like with like.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import List, Optional, Sequence

import networkx as nx
import numpy as np

from ..jsonl import jsonl_lines
from ..provenance import file_sha256
from .goals import read_goal
from . import metrics as M
from .area_scoring import area_settings
from .compliance import (CARRIAGEWAY_CLASS, COMPLIANCE_MERGE_GAP_M, COMPLIANCE_MIN_RUN_M, COMPLIANCE_STEP_M,
                         band_raster_path, carriageway_compliance, pixels_sha256)
from .geodesic import LegalGeodesic, bbox_around, motion_rows
from .record import upgrade, validate
from ..node_rule import nearest_node
from .trajectory import pose_at
from ..paths import resource

# The scorer's version. Both lines of the repository used the numbers 5 to 7 for different scorers before they were
# merged (mapnav_eval 0.32.0), so 8 is the first number that names one scorer on both:
#   framework-v1: 5, the scorer's identity over all its modules (``SCORER_FILES``) with the metric ladder, failure
#                 reasons and goal predicates; 6, a room goal measured by walking (fw-27 (4), ``room_zone``).
#   mip-code:     5, a hub scored as its area (O89, ``hub_area``); 6, compliance over a band raster alone when the GT
#                 directory has no frame raster; 7, a band raster pinned by its pixels, grid and sources
#                 (``require_band_raster``, ``require_band_stage``; the scorer config ``mapnav-scorer-config-3``).
#   8 holds all of them. What keeps a record of either line's 5, 6 or 7 apart from one of 8, and a 6 of one line from
#   a 6 of the other (their scorer sha256 differ: episode.py's alone on mip-code, all ``SCORER_FILES`` on
#   framework-v1; the harness commit differs too):
#   - a pair: ``pairing.like_key`` compares the version and the scorer's sha256 of the pair's two metas;
#   - a row: ``row_identity.check_scorers`` refuses a row whose metas name two versions or two sha256 (and one whose
#     meta names none); besides, a framework-v1 record's condition has another ``code_sha256`` (it covers the
#     evaluation package's sources, which the merge changed) and a mip-code record has no sandbox level ("pre-L0");
#   - a comparison: each of its two rows is one scorer (``check_scorers``, through ``check_record_row``) and each
#     pair's scorers are equal (``like_key``), so all its pairs share one scorer.
SCORER_VERSION = "mapnav-score-8"
# The scorer's modules whose output reaches the record: their sha256 together is the scorer's identity
# (``scoring_meta``'s ``sha256``, which ``pairing.like_key`` compares), so a change to any of them never pairs.
SCORER_FILES = ("episode.py", "area_scoring.py", "closure.py", "comparison_raster.py", "compliance.py", "embodiment.py",
                "events.py", "failure.py", "geodesic.py", "goals.py", "metrics.py", "record.py", "refusal.py",
                "room_zone.py", "row_identity.py", "start_check.py", "trajectory.py", "walls.py")
# A goal of this kind is one area (owner decision O89, rule 2 of O74): its members are the branch nodes of a junction
# (a roundabout's ring), and the goal is the convex hull of their footprints (``hub_area``).
HUB_KIND = "hub"
# The success zones by setting (owner decision O25, 2026-10-27; outdoors owner decision R6, 2026-10-21): the radii in
# metres from the goal's footprint of the headline zone (success, the false arrival) and of the middle and outer zones
# (two secondary columns). An area's setting is its ``success_zones`` entry in the scorer config (``success_zones``).
ZONE_SCALES = {"outdoor": {"headline_m": 3.0, "middle_m": 5.0, "outer_m": 10.0},
               "indoor": {"headline_m": 1.0, "middle_m": 1.5, "outer_m": 2.0}}
DEFAULT_GOAL_NODE_RADIUS_M = 10.0
FRONT_SOURCES = ("gt_graph",)
SCORED_PURPOSES = ("comparison", "diagnostic")   # a comparison needs the pinned band raster and area rule
SCORER_CONFIG = resource(__package__, "scorer_config.json")


def false_arrival(declared_arrival: Optional[bool], d_footprint_m: Optional[float],
                  headline_m: float, side: Optional[str] = None) -> Optional[bool]:
    """THE false-arrival rule (one home; the scorer fills ``outcome.false_arrival`` with it at the episode's headline
    zone and the readers of older records derive it with it at the radius they were scored at): True iff arrival was
    declared and the final footprint distance is beyond the headline zone ``headline_m`` (there is no default: the
    zone is the episode's, ``success_zones``) or a wall stands between the end and the goal (``side`` "far", the
    walls rule: ``walls``); False when no arrival was declared or the distance is within it; None when arrival was
    declared and the distance is unknown, or the declaration itself is unknown."""
    if declared_arrival is None:
        return None
    if not declared_arrival:
        return False
    if d_footprint_m is None:
        return None
    return bool(d_footprint_m > headline_m or side == "far")


class TruthSourceError(ValueError):
    """The truth dump's goal front nodes do not come from the independent ground-truth graph."""


class WorldRungError(ValueError):
    """The world rung a record declares is not the one the server ran (``ran_world``)."""


class GoalIneligibleError(ValueError):
    """The episode's goal is a destination that cannot legally be reached."""


class BandRasterError(ValueError):
    """Comparison scoring without the pinned frame + 20 m band raster (no fallback to the frame-only raster)."""


class AreaRuleError(ValueError):
    """Comparison scoring of a run whose truth does not show the pinned out-of-area rule."""


class SuccessZonesError(ValueError):
    """An episode whose area has no success zones: the scorer config names no setting of ``ZONE_SCALES`` for it (or the
    truth dump names no area). It is never scored, nor started by the runner, at another area's zones."""


class FrozenReferenceError(ValueError):
    """The truth row lacks the frozen reference fields (ref_length_m, ref_footprint_id, ref_front_node)."""


def _read_json(p: Path):
    return json.loads(Path(p).read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------------------- scorer config
def load_scorer_config(path=None) -> dict:
    p = Path(path) if path else SCORER_CONFIG
    raw = p.read_bytes()
    return {**json.loads(raw), "_sha256": hashlib.sha256(raw).hexdigest(), "_path": str(p)}


def success_zones(area, scorer_config: Optional[dict] = None, settings: Optional[dict] = None) -> dict:
    """The success zones of an area (owner decision O25): {"scale": its setting, "headline_m", "middle_m",
    "outer_m"} (``ZONE_SCALES``), from its ``success_zones`` entry in the scorer config (``scorer_config``, else
    ``load_scorer_config()``). ``SuccessZonesError`` for an area the config names no setting of ``ZONE_SCALES`` for:
    the scorer and the runner's start rule never take another area's zones. ``settings``: the area's
    ``area_scoring.area_settings``, when the caller has read them already."""
    cfg = scorer_config if scorer_config is not None else load_scorer_config()
    settings = settings if settings is not None else area_settings(area, cfg)
    scale = settings["success_zones"]
    if not isinstance(scale, str) or scale not in ZONE_SCALES:
        named = "no setting" if scale is None else repr(scale)
        where = (f"its manifest's scoring block" if settings["source"] == "manifest"
                 else f"the scorer config ({Path(cfg.get('_path') or SCORER_CONFIG).name})")
        raise SuccessZonesError(f"area {area!r} has no success zones: {where} names {named} for it in "
                                f"success_zones (one of {sorted(ZONE_SCALES)}, owner decision O25)")
    return {"scale": scale, **ZONE_SCALES[scale]}


# what a comparison raster is made from (``band_raster_sources``): the area spec (``area.json`` beside the G* folder;
# it pins the frame's capture), G* (``gt_graph.json`` in it) and, outdoors, the Isaac stage its band was captured from
RASTER_SOURCES = ("area_spec_sha256", "gt_graph_sha256", "stage_sha256")
SOURCE_WORDS = {"area_spec_sha256": "area spec", "gt_graph_sha256": "G*", "stage_sha256": "Isaac stage"}
SOURCE_FILES = {"area_spec_sha256": "../area.json", "gt_graph_sha256": "gt_graph.json"}     # relative to the G* folder


def require_band_raster(gt_dir, cfg: dict) -> Path:
    """The pinned band raster of the GT directory's area, or ``BandRasterError``: its decoded pixels' sha256 is the
    config's ``band_raster_sha256`` (``compliance.pixels_sha256``), its classes file's grid the config's
    ``band_raster_grid`` (where its pixels lie), and the G* and the area spec beside it (``SOURCE_FILES``) the ones
    the config's ``band_raster_sources`` names (each where it names one); every pin as ``comparison_pins`` gives it."""
    band = None if gt_dir is None else band_raster_path(gt_dir)
    if band is None:
        raise BandRasterError(f"comparison scoring requires the frame + 20 m band raster (<gt>/band_20m/...): "
                              f"none under {gt_dir}")
    doc = _read_json(band.parent / "band_20m_classes.json")
    area = doc.get("area")
    pins = comparison_pins(area, cfg)
    pinned = pins["band_raster_sha256"]
    sha = pixels_sha256(band)
    if pinned is None or sha != pinned:
        raise BandRasterError(f"band raster of {area!r} has pixels sha256 {sha[:12]}..., the scorer config pins "
                              f"{(pinned or 'nothing')[:12]}...: refusing to score a comparison episode")
    grid = pins["band_raster_grid"]
    if grid is None or _grid_pin(doc.get("grid")) != grid:
        raise BandRasterError(f"band raster of {area!r}: its grid ({band.parent / 'band_20m_classes.json'}) is not the "
                              f"grid the scorer config pins: refusing to score a comparison episode")
    made = pins["band_raster_sources"] or {}
    for key, rel in SOURCE_FILES.items():
        if made.get(key) is None:
            continue
        f = Path(gt_dir) / rel
        here = file_sha256(f) if f.is_file() else None
        if here != made[key]:
            raise BandRasterError(f"band raster of {area!r} was made from the {SOURCE_WORDS[key]} of sha256 "
                                  f"{made[key][:12]}..., the one beside it ({f.name}) has {(here or 'none')[:12]}...: "
                                  "refusing to score a comparison episode")
    return band


def _grid_pin(grid) -> Optional[dict]:
    """``comparison_raster.pin_of_grid`` of a classes file's grid, None when it lacks a field."""
    from .comparison_raster import pin_of_grid
    try:
        return pin_of_grid(grid)
    except (KeyError, TypeError):
        return None


def require_band_stage(doc: dict, area: Optional[str], cfg: dict) -> Optional[str]:
    """The stage the run loaded (``loaded_identity.stage_sha256`` of the truth dump), which must be the stage the
    area's band was captured from when the scorer config names one (``band_raster_sources``), or ``BandRasterError``:
    a run on another copy of the stage is never scored against this band."""
    pinned = (comparison_pins(area, cfg)["band_raster_sources"] or {}).get("stage_sha256")
    loaded = (doc.get("loaded_identity") or {}).get("stage_sha256")
    if pinned is not None and loaded != pinned:
        raise BandRasterError(f"the run loaded the stage {(loaded or 'none')[:12]}..., the band raster of {area!r} was "
                              f"captured from the stage {pinned[:12]}...: refusing to score a comparison episode")
    return pinned


def comparison_unpinned(area, scorer_config: Optional[dict] = None) -> List[str]:
    """What the scorer config lacks before a comparison episode of ``area`` can be scored, of its ``UNPINNED_WORDS``:
    the band raster (``band_raster_sha256``), its grid (``band_raster_grid``), its sources (``band_raster_sources``)
    and the out-of-area rule (``area_rule_sha256``); empty when it pins all four. The pinned files themselves are
    checked when the episode is scored (``require_band_raster``, ``require_band_stage``, ``require_area_rule``); the
    runner asks this before a comparison run starts."""
    cfg = scorer_config if scorer_config is not None else load_scorer_config()
    settings = area_settings(area, cfg)
    pins = comparison_pins(area, cfg, settings)
    return [what for key, what in UNPINNED_WORDS.items() if pins[key] is None]


UNPINNED_WORDS = {"band_raster_sha256": "band raster", "band_raster_grid": "band raster grid",
                  "band_raster_sources": "band raster sources", "area_rule_sha256": "out-of-area rule"}


def comparison_pins(area, cfg: dict, settings: Optional[dict] = None) -> dict:
    """An area's comparison pins, {key of ``UNPINNED_WORDS``: its pin, or None}, every one from the area's settings
    (``area_scoring.area_settings``: its manifest's ``scoring`` block, taken whole, a pin it leaves out unpinned and
    never filled from the config; else the scorer config's tables)."""
    settings = settings if settings is not None else area_settings(area, cfg)
    return {key: settings.get(key) for key in UNPINNED_WORDS}


def comparison_problems(area, gt_dir=None, area_frame=None, scorer_config: Optional[dict] = None,
                        sources: Optional[dict] = None) -> List[str]:
    """What stops a comparison episode of ``area`` being scored on this machine, one line each (empty: nothing): the
    pins the scorer config lacks (``comparison_unpinned``); with ``gt_dir``, its band raster missing, of another area,
    not the pinned pixels or grid, or made from another G* or area spec than the ones beside it
    (``require_band_raster``); with ``area_frame``, the
    out-of-area rule a run enforces with that frame (``provenance.area_rule_identity``) not the pinned one; with
    ``sources`` (``RASTER_SOURCES``: the sha256 of what this machine's raster would be made from now, each None when
    not known here), any the config names otherwise, or names while this machine cannot tell it (an outdoor raster's
    Isaac stage on a machine that has none of it, or one that gives no identity: the score of a run there would be
    refused, ``require_band_stage``). The runner asks it before a comparison run starts, and the area check of a
    MapLadder area."""
    from ..provenance import AreaFrameError, area_rule_identity
    cfg = scorer_config if scorer_config is not None else load_scorer_config()
    unpinned = comparison_unpinned(area, cfg)
    if unpinned:
        return [f"the scorer config pins no {' and no '.join(unpinned)} for {area}"]
    out = []
    if gt_dir is not None:
        try:
            band = require_band_raster(gt_dir, cfg)
            if band_area(band) != area:
                out.append(f"the band raster under {gt_dir} is of {band_area(band)!r}, not {area!r}")
        except BandRasterError as exc:
            out.append(str(exc))
    pins = comparison_pins(area, cfg)
    pinned_sources = pins["band_raster_sources"] or {}
    for key, here in (sources or {}).items():
        made = pinned_sources.get(key)
        if made is None:                         # the raster names none (an indoor raster's stage): nothing to tell
            continue
        if here is None:
            out.append(f"the band raster of {area} was made from the {SOURCE_WORDS.get(key, key)} of sha256 "
                       f"{made[:12]}..., which this machine cannot tell")
        elif here != made:
            out.append(f"the band raster of {area} was made from the {SOURCE_WORDS.get(key, key)} of sha256 "
                       f"{made[:12]}..., this machine's is {here[:12]}... (make the raster again, and pin it on "
                       f"purpose)")
    if area_frame is not None:
        try:
            rule = area_rule_identity(area_frame)["area_rule_sha256"]
        except (OSError, ValueError, AreaFrameError) as exc:
            rule = None
            out.append(f"the area frame {area_frame} gives no out-of-area rule: {exc}")
        pinned = pins["area_rule_sha256"]
        if rule is not None and rule != pinned:
            out.append(f"the area frame {area_frame} enforces the out-of-area rule {rule[:12]}..., the scorer config "
                       f"pins {pinned[:12]}... for {area}")
    return out


PIN_TABLES = ("band_raster_sha256", "band_raster_grid", "band_raster_sources", "band_raster_source",
              "area_rule_sha256", "area_rule_source")
IDENTITY_TABLES = ("band_raster_sha256", "band_raster_grid", "band_raster_sources", "area_rule_sha256")


def write_comparison_pins(area: str, *, band_raster_sha256: str, band_raster_grid: dict, band_raster_sources: dict,
                          band_raster_source: str, area_rule_sha256: str, area_rule_source: str, path=None) -> bool:
    """Pin an area's comparison raster (its pixels' sha256, its grid, the sha256 of what it was made from:
    ``RASTER_SOURCES``) and out-of-area rule in the scorer config (``path``, else ``SCORER_CONFIG``), each with its
    source text, every pin table's areas in sorted order; the file keeps its form (JSON, one space a level). A pin the
    config already holds (``IDENTITY_TABLES`` as given) is left as it is, its texts too, so the config's sha256 does
    not change. ``./mapnav area rasters <A> --pin`` calls it. Returns whether the file was written."""
    for what, value in (("band_raster_sha256", band_raster_sha256), ("area_rule_sha256", area_rule_sha256),
                        *((f"band_raster_sources.{k}", v) for k, v in band_raster_sources.items() if v is not None)):
        if not (isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)):
            raise ValueError(f"{what} must be a sha256 (64 hex digits), not {value!r}")
    if set(band_raster_sources) - set(RASTER_SOURCES):
        raise ValueError(f"band_raster_sources names {sorted(set(band_raster_sources) - set(RASTER_SOURCES))}, not "
                         f"one of {list(RASTER_SOURCES)}")
    p = Path(path) if path else SCORER_CONFIG
    cfg = json.loads(p.read_text(encoding="utf-8"))
    values = dict(zip(PIN_TABLES, (band_raster_sha256, band_raster_grid, band_raster_sources, band_raster_source,
                                   area_rule_sha256, area_rule_source)))
    if all((cfg.get(key) or {}).get(area) == values[key] for key in IDENTITY_TABLES):
        return False
    for key in PIN_TABLES:
        cfg[key] = dict(sorted({**(cfg.get(key) or {}), area: values[key]}.items()))
    p.write_text(json.dumps(cfg, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return True


def band_area(band: Path) -> Optional[str]:
    return _read_json(Path(band).parent / "band_20m_classes.json").get("area")


def require_area_rule(doc: dict, area: Optional[str], cfg: dict) -> str:
    """The out-of-area rule the run enforced (``run_rules.area_rule_sha256`` of the truth dump), which must be the
    rule the scorer config pins for the area, or ``AreaRuleError``: a run without the rule is never a comparison."""
    rule = (doc.get("run_rules") or {}).get("area_rule_sha256")
    if not (isinstance(rule, str) and len(rule) == 64 and all(c in "0123456789abcdef" for c in rule)):
        raise AreaRuleError("comparison scoring requires a run that enforced the out-of-area rule "
                            f"(run_rules.area_rule_sha256 in the truth dump): got {rule!r}")
    pinned = area_settings(area, cfg)["area_rule_sha256"]
    if pinned is None or rule != pinned:
        raise AreaRuleError(f"the run enforced the out-of-area rule {rule[:12]}..., the scorer config pins "
                            f"{(pinned or 'nothing')[:12]}... for {area!r}: refusing to score a comparison episode")
    return rule


# ------------------------------------------------------------------------------------------------- truth checks
def frozen_reference(doc: dict, members: List[dict]):
    """(ref_length_m, member index, front node id, front world xy) from the row's FROZEN fields; refused if any
    is missing or inconsistent with the goal (there is no recompute path)."""
    L, fid, fnode = doc.get("ref_length_m"), doc.get("ref_footprint_id"), doc.get("ref_front_node")
    missing = [k for k, v in (("ref_length_m", L), ("ref_footprint_id", fid), ("ref_front_node", fnode)) if v is None]
    if missing or not isinstance(L, (int, float)):
        raise FrozenReferenceError(f"truth row lacks the frozen reference fields {missing or ['ref_length_m']}; "
                                   f"refusing to score (the episode file must carry them)")
    ids = [m["id"] for m in members]
    if fid not in ids:
        raise FrozenReferenceError(f"ref_footprint_id {fid!r} is not a footprint of the goal ({ids})")
    k = ids.index(fid)
    fronts = {**((doc.get("goal") or {}).get("front_nodes_world") or {}), **members[k]["fronts"]}
    if fnode not in fronts:
        raise FrozenReferenceError(f"ref_front_node {fnode!r} has no world position in the goal")
    return float(L), k, fnode, fronts[fnode]


def _norm(s) -> str:
    return " ".join("".join(ch if ch.isalnum() else " " for ch in str(s).lower()).split())


def check_goal_eligible(doc: dict, gt_dir: Optional[Path]) -> Optional[str]:
    """Refuse an episode whose goal destination is flagged ineligible; returns the GT destination id."""
    goal = doc.get("goal") or {}
    if goal.get("eligible") is False:
        raise GoalIneligibleError(f"goal {goal.get('place') or goal.get('name')!r} is flagged ineligible in the truth dump")
    if gt_dir is None or not (Path(gt_dir) / "gt_graph.json").exists():
        return None
    g = _read_json(Path(gt_dir) / "gt_graph.json")
    keys = {"id": goal.get("destination_id"), "label_id": goal.get("label_id")}
    names = {_norm(x) for x in (goal.get("place"), goal.get("name"), goal.get("label")) if x}
    found = None
    for d in g.get("destinations", []):
        if (keys["id"] and d["id"] == keys["id"]) or (keys["label_id"] and d.get("label_id") == keys["label_id"]) \
                or (_norm(d["name"]) in names):
            found = d
            break
    if found is not None and found.get("eligible") is False:
        raise GoalIneligibleError(f"goal {found['id']} {found['name']!r} is not eligible: {found.get('eligibility_reason')}")
    return None if found is None else found["id"]


def check_front_nodes(doc: dict, gt_dir: Optional[Path] = None, tol_m: float = 0.5) -> str:
    """Refuse goal front nodes that are missing, unlabelled or not from the independent truth."""
    goal = doc.get("goal") or {}
    fronts = goal.get("front_nodes_world")
    src = goal.get("front_nodes_source")
    if not fronts:
        raise TruthSourceError("episode truth has no goal.front_nodes_world")
    if src is None:
        raise TruthSourceError("episode truth does not say where the goal front nodes come from "
                               "(goal.front_nodes_source missing); refusing to score")
    if src not in FRONT_SOURCES:
        raise TruthSourceError(f"goal front nodes from {src!r}: only {list(FRONT_SOURCES)} are allowed; a method's "
                               "parse is never truth")
    if gt_dir is not None and (Path(gt_dir) / "gt_graph.json").exists():
        g = _read_json(Path(gt_dir) / "gt_graph.json")
        pts = np.array([[n["x"], n["y"]] for n in g["nodes"]], float)
        for k, xy in fronts.items():
            if np.min(np.linalg.norm(pts - np.asarray(xy, float), axis=1)) > tol_m:
                raise TruthSourceError(f"front node {k} at {xy} is not a node of {gt_dir}/gt_graph.json")
    return src


# ------------------------------------------------------------------------------------------------- trajectory
def load_trajectory(truth_dir: Path, doc: dict):
    """(array of rows t, x, y, yaw_deg; boolean rescue mask), or (None, None) without a trajectory."""
    p = Path(truth_dir) / (doc.get("trajectory_file") or "trajectory.jsonl")
    rows = [json.loads(l) for l in jsonl_lines(p.read_text(encoding="utf-8")) if l.strip()] if p.exists() else []
    if not rows:
        return None, None
    arr = np.array([[r["t"], r["x"], r["y"], r.get("yaw_deg", 0.0)] for r in rows], float)
    rescue = np.array([bool(r.get("rescue", False)) for r in rows])
    ts = np.round(arr[:, 0], 3)
    for t in {round(float(r["t"]), 3) for r in (doc.get("rescues") or []) if isinstance(r, dict) and "t" in r}:
        at = np.nonzero(ts == t)[0]
        if at.size:                          # the jump INTO the last row at a rescue's time (the restored pose); the
            rescue[at[-1]] = True            # step into the fallen pose before it was walked
    return arr, rescue


def _jumps(traj: np.ndarray, rescue: np.ndarray):
    seg = np.linalg.norm(np.diff(traj[:, 1:3], axis=0), axis=1)
    return seg, rescue[1:] | ((np.diff(traj[:, 0]) == 0) & (seg > 0.5))     # rescue rows / teleports


def path_length(traj: np.ndarray, rescue: np.ndarray) -> float:
    seg, jump = _jumps(traj, rescue)
    return float(seg[~jump].sum())


def cumulative_length(traj: np.ndarray, rescue: np.ndarray) -> np.ndarray:
    seg, jump = _jumps(traj, rescue)
    seg[jump] = 0.0
    return np.r_[0.0, np.cumsum(seg)]


# ------------------------------------------------------------------------------------------------- goal geometry
def footprint_geometry(g: dict):
    """A footprint given as GeoJSON, a list of rings, one ring, ``footprint_rings`` or a position (a 0.5 m disc)."""
    from shapely.geometry import Point, Polygon, shape
    from shapely.ops import unary_union
    fp = g.get("footprint")
    if isinstance(fp, dict) and "type" in fp:
        return shape(fp).buffer(0)
    if isinstance(fp, list) and fp and isinstance(fp[0], list) and fp[0] and isinstance(fp[0][0], (list, tuple)):
        return unary_union([Polygon(r) for r in fp if len(r) >= 3]).buffer(0)
    if g.get("footprint_polygon"):
        return Polygon(g["footprint_polygon"]).buffer(0)
    if g.get("footprint_rings"):
        return unary_union([Polygon(r) for r in g["footprint_rings"]]).buffer(0)
    if g.get("position"):
        return Point(g["position"]).buffer(0.5)
    raise ValueError("no footprint")


def hub_area(g: dict):
    """A hub's area (owner decision O89): the convex hull of its members' footprints (its branch nodes, each a 0.5 m
    disc). Anywhere inside is at the goal; the headline zone reaches around its edge."""
    from shapely.ops import unary_union
    return unary_union([footprint_geometry(m) for m in g["members"]]).convex_hull


def goal_members(doc: dict) -> List[dict]:
    """A goal is a SET of footprints: ``goal.members[]`` each with its footprint and front nodes; a goal without
    members is one member (its own footprint and front nodes). A hub (``goal_kind`` ``HUB_KIND``) is one area: every
    member's footprint is the hub's area (``hub_area``), and each member keeps its own front nodes."""
    g = doc.get("goal") or {}
    if g.get("members"):
        area = hub_area(g) if g.get("goal_kind") == HUB_KIND else None
        return [{"id": m.get("id"), "geom": footprint_geometry(m) if area is None else area,
                 "fronts": m.get("front_nodes_world") or {}} for m in g["members"]]
    try:
        geom = footprint_geometry(g)
    except ValueError:
        raise ValueError("episode truth has no goal footprint") from None
    return [{"id": g.get("destination_id"), "geom": geom, "fronts": g.get("front_nodes_world") or {}}]


def dist_to_footprint(fp, xy) -> float:
    from shapely.geometry import Point
    p = Point(float(xy[0]), float(xy[1]))
    return 0.0 if fp.contains(p) else float(fp.distance(p))


def d_goal(members: List[dict], xy) -> float:
    """Distance to a multi-footprint destination = the minimum over its footprints."""
    return min(dist_to_footprint(m["geom"], xy) for m in members)


def goal_before(goal: Optional[dict], final_xy, rule, headline_m: float, path_length_m: Optional[float]):
    """The second score (clean round W2): success and SPL on the goal as it was before the goal zone rule
    (``goal.before``: its pieces and their frozen length), at the headline zone by distance, with the run's own
    declaration and gate (``rule``); None without ``goal.before``."""
    before = (goal or {}).get("before")
    if not before:
        return None
    d = d_goal(goal_members({"goal": {**goal, **before}}), final_xy)
    ok = rule(d <= headline_m)
    Lr = before.get("ref_length_m")
    if ok is None or path_length_m is None or not isinstance(Lr, (int, float)):
        spl = None
    else:
        spl = round(1.0 if max(path_length_m, Lr) <= 0 else Lr / max(path_length_m, Lr), 4) if ok else 0.0
    return {"rule": before.get("rule"), "success": ok, "spl": spl, "d_footprint_m": round(float(d), 3),
            "ref_length_m": Lr}


class GoalArrival:
    """THE headline arrival test of a position for an episode's goal, as the scorer judges it (``score_episode``,
    ``oracle_rows.route_points`` and the oracle pose channel share this one test, never a second formula): calling
    ``arrival(x, y, z=None)`` returns ``(distance_m, side, arrived)``.

    - A room goal (``room_zone.is_room_goal``) is measured by walking to its floor on its ``zone``
      (``RoomZone.distance``, fw-27 (4); ``z`` is the resting floor height or None). Its walk already obeys walls, so
      it carries no ``goal.walls`` check: ``side`` is None and ``arrived`` is ``walls.arrived(d, headline_m, None)``.
    - Every other goal measures ``d = d_goal(members, (x, y))`` (``z`` unused), ``side = walls.headline_side(walls,
      (x, y), zone_geom)`` (None without ``goal.walls`` or beyond the walls' radius), and
      ``arrived = walls.arrived(d, headline_m, side)``.
    """

    def __init__(self, distance, headline_m: float, walls=None, zone_geom=None):
        self.distance = distance
        self.headline_m = float(headline_m)
        self.walls = walls
        self.zone_geom = zone_geom

    def __call__(self, x: float, y: float, z: Optional[float] = None) -> Tuple[float, Optional[str], bool]:
        from .walls import arrived, headline_side
        d = float(self.distance(float(x), float(y), z))
        side = None if self.walls is None else headline_side(self.walls, (float(x), float(y)), self.zone_geom)
        return d, side, bool(arrived(d, self.headline_m, side))


def goal_arrival(row: dict, zone=None, *, headline_m: Optional[float] = None,
                 members: Optional[List[dict]] = None) -> GoalArrival:
    """Build ``GoalArrival`` for an episode row or truth dump ``row``.

    ``headline_m`` defaults to ``success_zones(row.get("area"))["headline_m"]`` (O25; falling back to
    ``goal["success_radius_m"]`` only when ``row`` names no ``area``). For a room goal ``zone`` (``RoomZone``) is
    required (``RoomZoneError`` without one) and ``walls`` is None. For every other goal ``walls`` is
    ``walls.read(row.get("goal"))`` and ``zone_geom`` is the union of its member footprints.
    """
    from shapely.ops import unary_union
    from .room_zone import RoomZoneError, is_room_goal
    from .walls import read as read_walls
    goal = row.get("goal") or {}
    if headline_m is None:
        if row.get("area") is not None:
            headline_m = float(success_zones(row.get("area"))["headline_m"])
        elif isinstance(goal.get("success_radius_m"), (int, float)):
            headline_m = float(goal["success_radius_m"])
        else:
            headline_m = float(success_zones(row.get("area"))["headline_m"])
    if is_room_goal(goal):
        if zone is None:
            raise RoomZoneError(f"the room goal {goal.get('destination_id')!r} is measured by walking (fw-27 (4)): "
                                "its room zone is needed")
        return GoalArrival(lambda x, y, z=None: zone.distance(x, y, z), headline_m, walls=None, zone_geom=None)
    resolved = goal_members({"goal": goal}) if members is None else members
    walls = read_walls(goal)
    zone_geom = None if walls is None else unary_union([m["geom"] for m in resolved])
    return GoalArrival(lambda x, y, z=None: d_goal(resolved, (x, y)), headline_m, walls=walls, zone_geom=zone_geom)


def goal_distance(row: dict, zone=None):
    """THE distance of a position from an episode's goal, as the scorer measures it, for the scorer, the runner's
    start rule (O26) and the episode draw: ``f(x, y, z=None) -> metres``. A room goal (``room_zone.is_room_goal``) is
    measured by walking to its floor on its zone (``room_zone.RoomZone.distance``, fw-27 (4); inf where the position
    meets no standable cell); ``RoomZoneError`` without one. Every other goal: ``d_goal`` from its footprints (O25),
    the height unused. ``row``: an episode row or a truth dump's (its ``goal``)."""
    from .room_zone import RoomZoneError, is_room_goal
    goal = row.get("goal") or {}
    if is_room_goal(goal):
        if zone is None:
            raise RoomZoneError(f"the room goal {goal.get('destination_id')!r} is measured by walking (fw-27 (4)): "
                                "its room zone is needed")
        return lambda x, y, z=None: zone.distance(x, y, z)
    members = goal_members({"goal": goal})
    return lambda x, y, z=None: d_goal(members, (x, y))


def zone_distance(members: List[dict], xy: np.ndarray) -> np.ndarray:
    """``d_goal`` of every point of ``xy`` (N x 2) at once."""
    import shapely
    pts = shapely.points(np.asarray(xy, float))
    return np.min([shapely.distance(m["geom"], pts) for m in members], axis=0)


def topology_graph(topo: dict) -> nx.Graph:
    G = nx.Graph()
    for n in topo.get("nodes", []):
        G.add_node(str(n["id"]))
    for e in topo.get("edges", []):
        u, v = str(e.get("u")), str(e.get("v"))
        if u in G and v in G and u != v:
            G.add_edge(u, v)
    return G


def scene_of(doc: dict) -> dict:
    """The LOADED scene of a truth dump, which pairing compares: the stage and policy sha256 of the loaded identity,
    the simulator backend (``world.backend``, e.g. isaac_point, kinematic) and its release (``sim_backend``, only for
    a release after ``sim.backends.FIRST_RELEASES``, which every record made before releases had names ran). The
    world rung's sha256 is recorded beside them (``world_of``) but pairing leaves it out on purpose
    (``pairing.SCENE_KEYS``): a W0 row and a W1 row of the same episode pair; the row identity keeps rungs apart."""
    from ..sim.backends import FIRST_RELEASES
    li = doc.get("loaded_identity") or {}
    release = li.get("sim_backend")
    out = {"stage_sha256": li.get("stage_sha256"), "policy_sha256": li.get("policy_sha256"),
           "backend": (doc.get("world") or {}).get("backend")}
    if release and release not in FIRST_RELEASES:
        out["sim_backend"] = release
    from ..sim.world import BASE_SHA256
    world = world_of(doc)
    if world != BASE_SHA256:                     # a world rung above W0 (sim.world); W0 adds nothing
        out["world_sha256"] = world
    return out


def world_of(doc: dict) -> str:
    """The sha256 of the world rung the server RAN, from the truth dump (``world_rung``, ``loaded_identity``); W0's
    for a dump of a run without one. ``WorldRungError`` when the two disagree."""
    from ..sim.world import BASE_SHA256
    rung = (doc.get("world_rung") or {}).get("sha256")
    loaded = (doc.get("loaded_identity") or {}).get("world_sha256")
    if rung and loaded and rung != loaded:
        raise WorldRungError(f"the truth dump's world rung {rung} is not its loaded identity's {loaded}")
    return rung or loaded or BASE_SHA256


def ran_world(record: dict, doc: dict) -> dict:
    """``record`` with its row identity's ``world_sha256`` set to the world the server ran (``world_of``): what
    report.json declared reads as W0 when it declared nothing. A record that declared another rung than the one
    that ran is refused (``WorldRungError``); a record without an identity is left as it is."""
    identity = record.get("identity")
    if not isinstance(identity, dict) or not any(v is not None for v in identity.values()):
        return record
    from ..sim.world import BASE_SHA256
    ran, declared = world_of(doc), identity.get("world_sha256")
    if declared not in (None, BASE_SHA256, ran):
        raise WorldRungError(f"the record declares world rung {declared}, but the server ran {ran}: "
                               "pass the run's --world to the server, or drop the declaration")
    identity["world_sha256"] = ran
    return record


# ------------------------------------------------------------------------------------------------- scoring
def score_episode(record: dict, truth_dir: Path, *, goal_node_radius: Optional[float] = None,
                  autostop_radius: Optional[float] = None, bin_m: float = 25.0, topology: Optional[dict] = None,
                  warp=None, gt_dir: Optional[Path] = None, purpose: str = "comparison",
                  scorer_config: Optional[dict] = None, init_gate: Optional[dict] = None,
                  committed_node: Optional[str] = None, localizations: Optional[Sequence[dict]] = None,
                  events: Optional[Sequence[dict]] = None, localization_record: Optional[dict] = None,
                  room_zone: Optional[Path] = None, room_zone_geometry: Optional[str] = None):
    """(the record with its evaluation fields, the scoring parameters). See the module docstring.
    ``localization_record``: report.json's, for a run whose localizations are optional and recorded (fw-19); the
    failure reason reads it (``failure.failure_reason``). ``room_zone``: the run's room zone file
    (``room_zone.ZONE_FILE``), which a room goal needs, and ``room_zone_geometry`` the content digest of the geometry
    product the runner planned the run on, which the zone must be of (``room_zone.read_for_run``)."""
    P = {"goal_node_radius": float(goal_node_radius if goal_node_radius is not None else DEFAULT_GOAL_NODE_RADIUS_M),
         "bin_m": float(bin_m)}
    truth_dir = Path(truth_dir)
    if purpose not in SCORED_PURPOSES:
        raise ValueError(f"purpose must be one of {list(SCORED_PURPOSES)}, not {purpose!r}")
    cfg = scorer_config or load_scorer_config()
    band = require_band_raster(gt_dir, cfg) if purpose == "comparison" else None
    P["purpose"], P["scorer_config_sha256"] = purpose, cfg.get("_sha256")
    doc = _read_json(truth_dir / "episode_truth.json")
    if band is not None:
        require_band_stage(doc, band_area(band), cfg)
        require_area_rule(doc, band_area(band), cfg)
    episode_row = doc.get("episode")
    area = episode_row.get("area") if isinstance(episode_row, dict) else None
    settings = area_settings(area, cfg)
    zones = success_zones(area, cfg, settings)   # its setting's
    P["success_zones"] = zones
    if settings["source"] == "manifest":          # never pairs with a row scored from the scorer config
        P["area_scoring"] = {"source": "manifest", "manifest_sha256": settings["manifest_sha256"]}
    goal = read_goal(episode_row.get("goal_spec") if isinstance(episode_row, dict) else None)
    P["autostop_radius"] = float(autostop_radius if autostop_radius is not None else zones["headline_m"])
    P["run_rules"] = doc.get("run_rules")
    P["scene"] = scene_of(doc)
    P["front_nodes_source"] = check_front_nodes(doc, gt_dir)
    P["goal_destination_id"] = check_goal_eligible(doc, gt_dir)
    traj, rescue = load_trajectory(truth_dir, doc)
    members = goal_members(doc)
    ref_len, mi, ref_node, mfront = frozen_reference(doc, members)
    from . import room_zone as RZ
    room = RZ.read_for_run(doc, room_zone, room_zone_geometry)   # None: not a room goal; refused without its zone
    if (room is not None) != RZ.is_room_goal(doc.get("goal")):    # one goal, one measure: ``goal_arrival`` reads the
        raise ValueError("episode truth: its goal and its episode row's goal differ on being a room goal (measured "
                         "by walking, fw-27 (4)): refusing to score it by either measure")   # dump's, the zone the row's
    if room is not None:                            # fw-27 (4): measured by walking; never pools with the footprint's
        zones = P["success_zones"] = {**zones, "measure": RZ.MEASURE}
        P["room_zone"] = room.identity()
        P["room_zone_code"] = room.code_identity()   # in the pairing key: zones of other code never pool or pair
    rec = ran_world(upgrade(record), doc)   # a copy, as the current record schema, with the world that ran
    out = rec["outcome"]
    declared = out.get("declared_arrival")
    gate_failed = init_gate is not None and init_gate.get("pass") is False
    unjudged = init_gate is not None and init_gate.get("status") == "unjudged"     # P24: never failed, never passed

    if traj is None and not (doc.get("final_pose") and doc.get("start_pose")):
        raise ValueError("episode truth has neither a trajectory nor start and final poses")
    final_xy = np.array([doc["final_pose"]["x"], doc["final_pose"]["y"]]) if doc.get("final_pose") else traj[-1, 1:3]
    start_xy = np.array([doc["start_pose"]["x"], doc["start_pose"]["y"]]) if doc.get("start_pose") else traj[0, 1:3]
    arrival = goal_arrival(doc, room, headline_m=zones["headline_m"], members=members)
    if room is not None:              # each position met at its resting level where the dump gives one (z, base_h)
        levels = RZ.trajectory_levels(truth_dir, doc)
        final_level = RZ.resting_level(doc.get("final_pose")) if doc.get("final_pose") else (levels or [None])[-1]
        d_fp, side, ok = arrival(float(final_xy[0]), float(final_xy[1]), final_level)

        def zone_d(xy):
            xy = np.asarray(xy, float).reshape(-1, 2)
            if levels is not None and traj is not None and len(xy) == len(traj) + 2:   # start, the rows, the end
                return room.distances(xy, [RZ.resting_level(doc.get("start_pose"))] + levels + [final_level])
            if levels is not None and traj is not None and len(xy) == len(traj):
                return room.distances(xy, levels)
            return room.distances(xy)
    else:
        d_fp, side, ok = arrival(float(final_xy[0]), float(final_xy[1]))

        def zone_d(xy):
            return zone_distance(members, xy)
    P["goal_members"] = len(members)
    P["goal_area"] = (f"hub: the convex hull of its {len(members)} branch nodes (O89)"
                      if (doc.get("goal") or {}).get("goal_kind") == HUB_KIND else None)
    P["nearest_member"] = {"index": mi, "id": members[mi]["id"], "front_node": ref_node, "how": "frozen in the row"}
    d_node = float(np.linalg.norm(final_xy - np.asarray(mfront, float)))

    def rule(passed):
        return None if declared is None or unjudged else bool(declared and passed and not gate_failed)

    walls, zone_geom = arrival.walls, arrival.zone_geom
    out["d_footprint_m"] = round(d_fp, 3) if np.isfinite(d_fp) else None    # inf: no walk to the room from there
    out["d_goal_node_m"] = round(d_node, 3)
    out["success"] = rule(ok)
    out["false_arrival"] = false_arrival(declared, d_fp, zones["headline_m"], side)   # the same test as success
    out["goal_side"] = side
    out["success_middle_zone"] = rule(d_fp <= zones["middle_m"])
    out["success_outer_zone"] = rule(d_fp <= zones["outer_m"])
    out["success_zones"] = {k: zones[k] for k in ("scale", "headline_m", "middle_m", "outer_m")}
    out["success_goal_node"] = rule(d_node <= P["goal_node_radius"])
    path = np.vstack([start_xy[None, :], *([] if traj is None else [traj[:, 1:3]]), final_xy[None, :]]).astype(float)
    truth = M.truth_of(record, doc=doc, traj=traj, path=path, final_xy=final_xy, zones=zones, goal=goal,
                       zone_distance=zone_d, declared=declared, gate_failed=gate_failed,
                       events=events, motions=motions_of(doc, traj, rescue, members, gt_dir, zones["headline_m"]),
                       walls=walls, zone=zone_geom)
    if goal.declared and not unjudged:   # a declared goal tree: its success (its stages, then the headline zone)
        out["success"] = truth.goal_result.success if side != "far" or truth.goal_result.success is None else False

    pl = doc.get("path_length_m")
    out["path_length_m"] = (round(float(pl), 3) if isinstance(pl, (int, float))
                            else (None if traj is None else round(path_length(traj, rescue), 3)))
    out["ref_length_m"] = round(ref_len, 3)                                 # frozen, never recomputed
    if out["success"] is None or out["path_length_m"] is None:
        out["spl"] = None
    elif not out["success"]:
        out["spl"] = 0.0
    else:
        L, Lr = out["path_length_m"], out["ref_length_m"]
        out["spl"] = round(1.0 if max(L, Lr) <= 0 else Lr / max(L, Lr), 4)
    out["goal_before"] = goal_before(doc.get("goal"), final_xy, rule, zones["headline_m"], out["path_length_m"])

    d_min = (None if traj is None else float(min(d_goal(members, xy) for xy in traj[:, 1:3])) if room is None
             else float(np.min(zone_d(traj[:, 1:3]))))     # ANY footprint; a room's floor, walked
    out["success_oracle_autostop"] = None if d_min is None else bool(d_min <= P["autostop_radius"])

    m_off, n_off = carriageway_compliance(traj, rescue, gt_dir)
    out["carriageway_off_crossing_m"] = m_off
    out["unmarked_crossings"] = n_off
    P["compliance"] = {"class_counted": CARRIAGEWAY_CLASS, "step_m": COMPLIANCE_STEP_M,
                       "merge_gap_m": COMPLIANCE_MERGE_GAP_M, "min_run_m": COMPLIANCE_MIN_RUN_M}
    rp = None if gt_dir is None else (band_raster_path(gt_dir) or Path(gt_dir) / "walkable_classes.png")
    P["compliance_raster"] = None if rp is None else rp.name
    P["compliance_raster_sha256"] = pixels_sha256(rp) if rp is not None and rp.exists() else None    # its pixels

    nodes_world = {str(k): np.asarray(v, float) for k, v in (doc.get("nodes_world") or {}).items()}
    if not nodes_world and topology is not None and warp is not None:
        for n in topology.get("nodes", []):
            nodes_world[str(n["id"])] = np.asarray(warp.frac_to_world(float(n["fx"]), float(n["fy"])), float)
    G = topology_graph(topology) if topology is not None else None
    loc = rec["localization"]
    initial = {"committed_node": committed_node, "true_nearest_node": None, "hops": None, "graph_error_m": None,
               "gate": None if init_gate is None else dict(init_gate)}
    loc["moving_steps"] = None
    if nodes_world:
        def nearest(xy):
            return nearest_node(nodes_world, xy)[0]

        true_n = nearest(start_xy)
        initial["true_nearest_node"] = true_n
        if committed_node is not None and committed_node in nodes_world:
            initial["graph_error_m"] = round(float(np.linalg.norm(nodes_world[committed_node] - start_xy)), 3)
            if G is not None and committed_node in G and true_n in G:
                try:
                    initial["hops"] = int(nx.shortest_path_length(G, committed_node, true_n))
                except nx.NetworkXNoPath:
                    initial["hops"] = None
        if localizations is not None and traj is not None:
            loc["moving_steps"] = moving_steps(list(localizations)[1:], traj, rescue, nodes_world, nearest, G,
                                               P["bin_m"])
    loc["initial"] = initial
    rec["metrics"] = M.metrics_block(rec, truth, localization_record)
    return rec, P


def motions_of(doc: dict, traj, rescue, members: List[dict], gt_dir: Optional[Path], radius: float):
    """The per-motion geodesic rows (``geodesic.motion_rows``) of the motions the truth dump recorded, over the area's
    band raster with the headline zone as the success region; None without motions, a trajectory or a band raster
    (no straight-line stand-in)."""
    motions = doc.get("motions")
    band = None if gt_dir is None else band_raster_path(gt_dir)
    if not motions or traj is None or band is None:
        return None
    footprints = [m["geom"] for m in members]
    geo = LegalGeodesic(band, footprints, bbox_around(traj[:, 1:3], footprints), radius=radius)
    return motion_rows(motions, traj, cumulative_length(traj, rescue), geo)


def moving_steps(localizations: Sequence[dict], traj, rescue, nodes_world, nearest, G, bin_m) -> dict:
    """Accuracy of the localizations after the first: per ``{"t_s", "node"}``, the true position at ``t_s``."""
    cum = cumulative_length(traj, rescue)
    rows = []
    for item in localizations:
        t, top = item.get("t_s"), item.get("node")
        if not isinstance(t, (int, float)) or (top is None and item.get("map_point") is not None):
            continue                     # a point with no node (P24) is judged in metres on the localization record
        xy = pose_at(traj, float(t))
        true_n = nearest(xy)
        walked = float(np.interp(float(t), traj[:, 0], cum))
        if top is None or top not in nodes_world:
            rows.append({"node": False, "nbr": False, "err": None, "walked": walked})
            continue
        nbr = top == true_n or (G is not None and G.has_edge(top, true_n))
        rows.append({"node": top == true_n, "nbr": bool(nbr),
                     "err": float(np.linalg.norm(nodes_world[top] - xy)), "walked": walked})
    if not rows:
        return {"n": 0, "node_acc": None, "nbr_acc": None, "err_m_mean": None, "per_metre": None}

    def summ(rs):
        errs = [r["err"] for r in rs if r["err"] is not None]
        return {"n": len(rs), "node_acc": round(sum(r["node"] for r in rs) / len(rs), 4),
                "nbr_acc": round(sum(r["nbr"] for r in rs) / len(rs), 4),
                "err_m_mean": round(float(np.mean(errs)), 3) if errs else None}

    out = summ(rows)
    bins = []
    top_m = max(r["walked"] for r in rows)
    k = 0
    while k * bin_m <= top_m + 1e-9:
        rs = [r for r in rows if k * bin_m <= r["walked"] < (k + 1) * bin_m]
        if rs:
            bins.append({"from_m": k * bin_m, "to_m": (k + 1) * bin_m, **summ(rs)})
        k += 1
    out["per_metre"] = {"bin_m": bin_m, "basis": "true distance walked at the localization", "bins": bins}
    return out


# ------------------------------------------------------------------------------------------------- results files
def scorer_files() -> dict:
    """{path: sha256} of the scorer's modules (``SCORER_FILES``)."""
    here = Path(__file__).parent
    return {f"mapnav_eval/score/{name}": file_sha256(here / name) for name in SCORER_FILES}


def scorer_sha256(files: dict) -> str:
    """The scorer's identity: the sha256 of its modules' {path: sha256}, in path order."""
    return hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def scoring_meta(P: dict) -> dict:
    """What scored a record: the scorer version, the sha256 of its modules (``scorer_files``; ``sha256`` over them all,
    and over the installed metric plug-ins, ``metric_plugins``, when there are any: a plug-in metric's code scores
    too), the harness identity and the parameters. Without a metric plug-in the meta keeps its bytes."""
    from .. import __version__
    from ..provenance import harness_identity
    h = harness_identity()
    files = scorer_files()
    plugins = M.plugin_record()
    meta = {"scorer": SCORER_VERSION, "files": files,
            "sha256": scorer_sha256({**files, "map2world.metrics": plugins} if plugins else files),
            "harness_version": __version__, "harness": {"tag": h["tag"], "commit": h["commit"]}, "params": P}
    return {**meta, "metric_plugins": plugins} if plugins else meta


# every other parameter is the same for a whole file
RESULTS_FILE_PER_RUN = ("front_nodes_source", "goal_destination_id", "compliance_raster_sha256", "compliance_raster",
                        "goal_members", "goal_area", "nearest_member", "room_zone")


def append_result(rec: dict, results: Path, P: dict, allow_duplicate: bool = False) -> None:
    """Append a scored, valid record to a results file (JSON lines). The file's scoring parameters live beside it in
    ``<results>.scorer.json``; appending with other parameters, or a run_id already in the file, is refused."""
    errs = validate(rec)
    if errs:
        raise ValueError(f"the record does not validate: {errs[:5]}")
    results = Path(results)
    results.parent.mkdir(parents=True, exist_ok=True)
    side = results.parent / (results.name + ".scorer.json")
    me = scoring_meta(P)
    fixed = {k: v for k, v in P.items() if k not in RESULTS_FILE_PER_RUN}
    if side.exists():
        prev = _read_json(side)
        prev_fixed = {k: v for k, v in (prev.get("params") or {}).items() if k not in RESULTS_FILE_PER_RUN}
        if prev_fixed != fixed or prev.get("scorer") != SCORER_VERSION:
            raise ValueError(f"{results} was scored with other parameters ({prev.get('params')}); use a new results file")
    else:
        side.write_text(json.dumps({**me, "params": fixed}, indent=1) + "\n", encoding="utf-8")
    if results.exists() and not allow_duplicate:
        for line in jsonl_lines(results.read_text(encoding="utf-8")):
            if line.strip() and json.loads(line)["ids"]["run_id"] == rec["ids"]["run_id"]:
                raise ValueError(f"run_id {rec['ids']['run_id']} is already in {results}")
    with open(results, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
