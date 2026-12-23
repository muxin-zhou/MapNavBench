"""A BIM area's world ladders (P26 part B, fw-26): stage rungs, their truth per body, and the "no effect" rungs.

    ./mapnav area rungs <A>                                   the ladder report: each ladder apart against its own
                                                              baseline, each rung per body
    ./mapnav area rungs <A> --pin --dataset COPY [--ladder L] the rungs' pins (a maintainer's job; files a copy lacks
                                                              from the Hub with HF_TOKEN; --only ID[,ID]: those
                                                              rungs, merged into the committed record)
    ./mapnav area rungs <A> --install [--dataset COPY]        every rung's stage into the scene store (shared files)
    ./mapnav area rungs <A> --truth                           every rung's truth per body, and the verdicts
    ./mapnav area rungs <A> --gc [--force]                    the content store's files no pin names (listed;
                                                              removed with --force)

A rung is a whole pinned stage of the floor (``mapnav_eval.scenes.bim_rungs``: the construction ladder's other
snapshots, the earthquake ladder's levels); the map, the design plan, is the same at every rung. **Each ladder has its
own baseline** (the coordinator's decision, 2026-11-09): the construction ladder's is the area's W0 (its finished,
intact floor); the earthquake ladder's is its own PGA 0 stage (the corpus composes it otherwise than W0: compared with
W0 only as a composition diagnostic). A rung is judged and paired against its ladder's baseline, never across.
Each rung has a world file (``data/bim/worlds/<A>/<rung>.json``, ``mapnav.world/1`` with its ``stage`` pin), which
``./mapnav run --world`` and an experiment's world axis take; the run's stage is then the rung's
(``stage_manifest``), its truth the rung's own beside its baseline's (``truth_inputs``).

**Truth per rung and per body** (principle T): every stage's collision geometry is extracted in the one floor box the
episodes use (``mapnav_runner.bim_episodes.floor_box``; W0's product is the episodes' own, ``bim_episodes.geometry``),
cached by stage identity, extractor, pxr and census (``product``); each body's walkable field gives reachability and L*
of the measuring episodes (``measuring_episodes``: the area's pinned episodes, one per trip, else probe pairs on the
nodes of its pinned G*, which lies inside the building's footprint). An episode is re-validated on each ladder's
baseline for each body (its start standable, its goal reachable): one that is not is reported and does not measure that
ladder. **The measuring key** (``measuring_key``) is what the verdicts measure, not the episodes file: the sha256 of
each trip's measured content (``measuring_sha256``: its id, start, goal and goal zone, ``measuring_episode``), which
the draw pins with the episodes (the manifest's ``episodes.measuring_sha256``), so a change that leaves every trip as
it is (another map level's rows, a request sentence, a goal's name on a map) leaves the verdicts current (the
coordinator's option B, 20 Nov 2026).

**The goal's zone** (``measuring_episode``, ``answers``): an episode whose goal is a room goal is measured to the zone
the scorer scores, its headline zone (the room's floor plus its area's headline radius walked, by the body on the
stage judged, each stage its own: ``mapnav_eval.sim.world.truth_zone``, fw-27 (4)); every other goal, and every G*
probe (a probe has no room), to its point. The ladder file names the rule of each measuring episode (``goal_zone``) and
counts them per rule (``measured_on.goal_zones``).

**No effect**: a rung whose truth equals its baseline's on every valid measuring episode for a body (the same
reachable flag, both L* within one cell of the truth grid: baseline and rung are on the identical grid and metric) has
no effect for that body: reported and left out of the ladder's rows for that body (``./mapnav experiment`` lists what it
left out). A body with no valid episode on a ladder gets "not measurable" (kept); a rung that reaches none of the valid
episodes is "effect". The verdicts are pinned in ``data/bim/ladder_<A>.json`` (``LADDER_SCHEMA``) with every key they
depend on (``current_keys``); a verdict whose keys differ is "stale", and an experiment refuses to drop rows on it.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from .paths import DATA, REPO

LADDER_SCHEMA = "mapnav.bim_ladder_truth/2"
WORLDS = DATA / "bim" / "worlds"
EFFECT, NO_EFFECT, UNMEASURED = "effect", "no effect", "not measured"
NOT_MEASURABLE = "not measurable"   # no measuring episode is valid on the baseline for the body: kept, never "no effect"
STALE = "stale"                     # measured under other keys (``current_keys``): never acted on
BASELINE = "baseline"               # the earthquake ladder's PGA 0 stage: its ladder's baseline, not judged
TOLERANCE_CELLS = 1                 # two L* on one grid and metric are equal within one cell
PROBES = 8                          # probe points when the area has no episodes: 8 G* nodes, 28 pairs


class RungsRefused(ValueError):
    """A ladder request refused, with its reason."""


def truth_bodies() -> Tuple[str, ...]:
    """The bodies a rung's truth is computed for: the capsule and the shaped capsules (the point ignores geometry, E0;
    the Go2 has no carrier configuration the truth can read)."""
    from mapnav_eval.sim.carrier import capsules
    return ("capsule", *capsules.shaped_bodies())


def carrier_config(body: str) -> dict:
    """The executed body's carrier configuration (the document its run loads), or RungsRefused."""
    from . import robots
    doc = robots.body_doc(body)
    if doc.get("kind") != "carrier":
        raise RungsRefused(f"body {body!r} has no carrier configuration: the stage truth cannot place it")
    return json.loads((robots._relative_to(doc) / doc["carrier_config"]).read_text())


# ----- world files ----------------------------------------------------------------------------------------------------
def world_doc(area: str, ladder: str, entry: dict, number: int) -> dict:
    """The world file of a pinned rung: ``W<number>``, its stage pin, no layers or events. Every stage rung may cut a
    goal off (``goal_may_be_unreachable``): a missing floor or a blocked route is what the ladders measure."""
    from mapnav_eval.scenes import bim_rungs
    if not entry.get("stage_sha256"):
        raise RungsRefused(f"{area}@{entry['id']}: its stage identity is not pinned yet (./mapnav area rungs {area} "
                           "--install measures it)")
    what = (f"{ladder} rung {entry['id']} of {area}: the corpus's {entry['corpus_rung']} as the whole stage, "
            "the map unchanged")
    return {"schema": "mapnav.world/1", "rung": f"W{number}", "summary": what, "layers": [], "events": [],
            "goal_may_be_unreachable": True,
            "stage": {"scene": bim_rungs.scene_name(area, entry["id"]), "area": area, "ladder": ladder,
                      "rung": entry["id"], "root_sha256": entry["root_sha256"], "stage_sha256": entry["stage_sha256"]}}


def world_files(area: str) -> Dict[Path, bytes]:
    """{path: bytes} of every rung's world file with a pinned identity: ``W<n>`` numbered within its ladder in the
    ladder's order (construction by k, earthquake by PGA), so each ladder reads W1, W2, ... and W0 is the area."""
    from mapnav_eval.scenes import bim_rungs
    doc = bim_rungs.read_rungs(REPO, area)
    out = {}
    for ladder, block in doc["ladders"].items():
        for n, e in enumerate(block["rungs"], 1):
            if e.get("stage_sha256"):
                out[WORLDS / area / f"{e['id']}.json"] = (json.dumps(world_doc(area, ladder, e, n), indent=1)
                                                          + "\n").encode()
    return out


def write_world_files(area: str) -> List[Path]:
    files = world_files(area)
    for p, raw in files.items():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(raw)
    return sorted(files)


# ----- the run's stage and truth --------------------------------------------------------------------------------------
def stage_rung(spec):
    """The world rung of a run spec when it is a stage rung, else None."""
    if spec.world is None:
        return None
    from mapnav_eval.sim import world
    rung = world.load(spec.world["file"])
    return rung if rung.stage is not None else None


def stage_manifest(rung, machine) -> Path:
    """The Isaac area manifest of a stage rung's scene on this machine (its prepared manifest), or RungsRefused."""
    from mapnav_eval.scenes import SceneError, manifest
    from .scenes_cli import scene_env
    try:
        return Path(manifest(rung.stage.scene, scene_env(machine)))
    except SceneError as exc:
        raise RungsRefused(f"world rung {rung.rung}: its stage {rung.stage.scene} is not ready here: {exc}") from None


def _floor(area: str, machine) -> Tuple[dict, Path, dict, tuple, tuple]:
    """(manifest, store folder, plan, region, band) of an area: the one floor box of its episodes and G*
    (``bim_episodes.floor_box`` of the store's plan and area frame, both checked against the manifest)."""
    from . import bim_areas, bim_episodes
    try:
        manifest = bim_areas.read_manifest(area)
        folder = bim_areas.root(area, machine, manifest)
        plan = json.loads(bim_areas.checked(folder, bim_areas.PLAN, manifest).read_text())
        frame = json.loads(bim_areas.checked(folder, bim_areas.AREA_FRAME, manifest).read_text())
    except bim_areas.AreaRefused as exc:
        raise RungsRefused(str(exc)) from None
    region, band = bim_episodes.floor_box(plan, frame)
    return manifest, folder, plan, region, band


def w0_product(area: str, machine, *, log=print):
    """W0's geometry product: the episodes package's own (``bim_episodes.geometry``: the area store's cache, keyed by
    stage, box, extractor, pxr and census)."""
    from . import bim_areas, bim_episodes
    manifest, folder, plan, _, _ = _floor(area, machine)
    try:
        return bim_episodes.geometry(area, manifest, folder, plan, machine, log=log)
    except bim_areas.AreaRefused as exc:
        raise RungsRefused(str(exc)) from None


def product(env, scene: str, root_layer: Path, stage_sha256: str, region, band, *, log=print):
    """A rung stage's geometry product in the floor's box, cached under the release's ``_truth`` folder by the same
    key the episodes package keys W0's by (``bim_episodes.cache_key``: stage, box, extractor, pxr, census); made again
    when missing, of another key, or unreadable."""
    from mapnav_eval.scenes import bim_rungs
    from mapnav_eval.stage_truth import geometry
    from mapnav_eval.stage_truth.extract import ExtractError, extract
    from .bim_episodes import cache_key, current_key
    path = bim_rungs.release_dir(env) / "_truth" / f"{stage_sha256}.npz"
    if path.is_file():
        try:
            p = geometry.load(path)
            if cache_key(p) == current_key(stage_sha256, region, band):
                return p
        except Exception:                               # noqa: BLE001 - an unreadable cache is made again, never used
            pass
        log(f"{scene}: the cached geometry product is of another key or unreadable: made again")
    t0 = time.time()
    try:
        p = extract(root_layer, region, band)
    except ExtractError as exc:
        raise RungsRefused(f"{scene}: the stage's geometry: {exc}") from None
    if p.provenance["stage"]["stage_sha256"] != stage_sha256:
        raise RungsRefused(f"{scene}: the stage extracted has identity {p.provenance['stage']['stage_sha256'][:12]}, "
                           f"not the pinned {stage_sha256[:12]}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    p.save(path)
    log(f"{scene}: geometry product {p.digest[:12]} ({len(p.triangles)} triangles, {time.time() - t0:.1f} s)")
    return p


def _stage_of(env, area: str, rid: str, pinned: Optional[str]):
    """(scene, root layer, stage sha256) of a rung as prepared here, its identity the pinned one (``pinned``)."""
    from mapnav_eval.scenes import bim_rungs
    return _scene_of(env, bim_rungs.scene_name(area, rid), pinned, f"./mapnav area rungs {area} --install")


def _scene_of(env, scene: str, pinned: Optional[str], how: str):
    """(scene, root layer, stage sha256) of a BIM stage scene (``bim:<id>``) as prepared here, its identity the pinned
    one (``pinned``); ``how`` says how it is prepared."""
    from mapnav_eval.scenes import bim
    from mapnav_eval.scenes.base import read_json
    sid = scene.split(":", 1)[1]
    man = read_json(bim.scene_dir(env, sid) / "manifest.json")
    if man is None:
        raise RungsRefused(f"bim:{sid} is not prepared here ({how})")
    sha = man["mapnav_scene"]["stage_sha256"]
    if pinned is not None and sha != pinned:
        raise RungsRefused(f"bim:{sid} is prepared with stage {sha[:12]}, the pin is {pinned[:12]}")
    return f"bim:{sid}", Path(man["isaac_stage"]), sha


def baseline(rec: dict, ladder: str) -> Optional[dict]:
    """The rungs-record entry of a ladder's own baseline (the earthquake ladder's PGA 0 stage), or None when the
    ladder's baseline is the area's W0 (the construction ladder); RungsRefused for an earthquake ladder without exactly
    one PGA 0 stage."""
    from mapnav_eval.scenes import bim_rungs
    rungs = rec["ladders"][ladder]["rungs"]
    bid = bim_rungs.baseline_of(ladder, rungs)
    if bid is None:
        if ladder == "earthquake":
            raise RungsRefused(f"{rec['area']}: the earthquake ladder has no single PGA 0 stage, its baseline")
        return None
    return next(e for e in rungs if e["id"] == bid)


def _baseline_product(env, area: str, rec: dict, ladder: str, machine, region, band, *, log=print):
    """(baseline id, stage sha256, product) of a ladder's baseline: ``W0`` or the ladder's PGA 0 rung."""
    from . import bim_areas
    entry = baseline(rec, ladder)
    if entry is None:
        return "W0", bim_areas.read_manifest(area)["stage"]["stage_sha256"], w0_product(area, machine, log=log)
    scene, root, sha = _stage_of(env, area, entry["id"], entry.get("stage_sha256"))
    return entry["id"], sha, product(env, scene, root, sha, region, band, log=log)


def truth_inputs(spec, machine, *, log=print) -> Optional[dict]:
    """What ``world_truth.plan`` needs for a stage rung's run: the rung's product (its own stage), its ladder's
    baseline's product (``base_geometry``: W0's for the construction ladder, the PGA 0 stage's for the earthquake
    ladder) and the body's carrier config; None for a run that is not on a BIM stage rung. A plated world
    (``mapnav_eval.scenes.bim_plates``, its own W0 among them) has its own stage's product beside the construction
    ladder's baseline's, W0's: its plates hold no collider, so the two baselines' truths are one."""
    rung = stage_rung(spec)
    if rung is None:
        return None
    from mapnav_eval.scenes import SceneError, bim_plates, bim_rungs
    from .scenes_cli import scene_env
    env = scene_env(machine)
    area = rung.stage.area
    if spec.area != area:
        raise RungsRefused(f"world rung {rung.rung} is a stage of area {area}; the run's episode is of area {spec.area}")
    _, _, _, region, band = _floor(area, machine)
    try:
        carrier = carrier_config(spec.body)
    except (RungsRefused, KeyError, ValueError):
        carrier = None
    try:
        plated = bim_plates.split(rung.stage.scene.split(":", 1)[1])
    except SceneError as exc:
        raise RungsRefused(f"world rung {rung.rung}: {exc}") from None
    try:
        rec = bim_rungs.read_rungs(REPO, area)
        if plated is not None:
            entry = bim_plates.world_entry(bim_plates.read_record(REPO, area), plated[1])
            if plated != (area, rung.stage.rung) or entry.get("stage_sha256") != rung.stage.stage_sha256:
                raise SceneError(f"{rung.stage.scene} is not pinned with stage {rung.stage.stage_sha256[:12]}")
            ladder = bim_plates.LADDER
        else:
            ladder, _ = bim_rungs.rungs_of(rec)[rung.stage.rung]
    except (SceneError, KeyError):
        raise RungsRefused(f"world rung {rung.rung}: {area} pins no {'plated world' if plated else 'rung'} "
                           f"{rung.stage.rung}") from None
    scene, root, sha = _scene_of(env, rung.stage.scene, rung.stage.stage_sha256,
                                 f"./mapnav area plates {area}" if plated else f"./mapnav area rungs {area} --install")
    _, _, base = _baseline_product(env, area, rec, ladder, machine, region, band, log=log)
    return {"geometry": product(env, scene, root, sha, region, band, log=log), "base_geometry": base,
            "carrier": carrier, "stage_sha256": sha}


# ----- measuring episodes ---------------------------------------------------------------------------------------------
PROBE_RULE = (f"{PROBES} nodes of the pinned G*'s largest component (it lies inside the building's footprint): the "
              "node nearest the component's centroid, then each next the node farthest (straight line) from those "
              "taken; every pair (i < j) a probe, its start z the node's level")


def gstar_probes(gstar: dict, k: int = PROBES) -> List[dict]:
    """Probe pairs on a G* (``PROBE_RULE``): {id, start [x, y, z], goal [x, y], nodes}. Deterministic; probes, not
    episodes (no sentence, no success zone)."""
    import numpy as np
    comps = [c for c in gstar.get("components") or [] if c.get("nodes")]
    if not comps:
        return []
    big = max(comps, key=lambda c: (c["area_m2"], -c["component"]))["component"]
    nodes = [n for n in gstar["nodes"] if n["component"] == big]
    x = np.array([n["x"] for n in nodes], float)
    y = np.array([n["y"] for n in nodes], float)
    first = int(np.argmin(np.hypot(x - x.mean(), y - y.mean())))
    taken = [first]
    d = np.hypot(x - x[first], y - y[first])
    while len(taken) < min(k, len(nodes)):
        nxt = int(np.argmax(d))
        taken.append(nxt)
        d = np.minimum(d, np.hypot(x - x[nxt], y - y[nxt]))
    pts = [(nodes[t]["id"], [float(x[t]), float(y[t]), float(gstar["node_levels"][nodes[t]["id"]])]) for t in taken]
    return [{"id": f"probe-{pts[a][0]}-{pts[b][0]}", "start": pts[a][1], "goal": pts[b][1][:2],
             "nodes": [pts[a][0], pts[b][0]]} for a in range(len(pts)) for b in range(a + 1, len(pts))]


def measuring_key(manifest: dict) -> Tuple[str, str]:
    """(source, sha256) of what an area's verdicts are measured on: its pinned episodes' measured content when it has
    any (``measuring_sha256``, as the draw pinned it: the manifest's ``episodes.measuring_sha256``), else probe pairs on
    its pinned G* (the sha256 of the G* pin, ``PROBES`` and ``PROBE_RULE``); RungsRefused when it pins neither, or pins
    episodes without their measured content (drawn before the key: pin them again, ``./mapnav area draw <A> --pin
    --requests FILE``)."""
    ep = manifest.get("episodes") or {}
    if ep.get("rows"):
        if not ep.get("measuring_sha256"):
            raise RungsRefused(f"the manifest of {manifest['area']} pins episodes without their measured content "
                               "(episodes.measuring_sha256): pin them again (./mapnav area draw "
                               f"{manifest['area']} --pin --requests FILE)")
        return "episodes", ep["measuring_sha256"]
    g = manifest.get("gstar")
    if not g:
        raise RungsRefused(f"area {manifest['area']} pins no G* yet: ./mapnav area draw {manifest['area']} --pin")
    return "G* probes", hashlib.sha256(f"{g['sha256']}\n{PROBES}\n{PROBE_RULE}".encode()).hexdigest()


def measured_rows(rows: Sequence[dict]) -> List[dict]:
    """The rows the verdicts measure, in file order: one per trip, its row at the design plan's level (``bim_areas.LEVEL``,
    every floor's); a trip's rows at its other levels (M0's) are the same trip, start and goal, measured once. A row
    that names no level is measured. A closure trip's rows (``closure``, ``bim_closures``: RQ3's trips, which run in
    W0 and their own closure world, never in a stage rung) are not, nor an added trip's (``trips``, ``bim_trips``: the
    verdicts stay as measured on the floor's own trips; an added trip's worlds are chosen by its own level)."""
    from .bim_areas import LEVEL
    return [r for r in rows if r.get("map_level", LEVEL) == LEVEL and not r.get("closure") and not r.get("trips")]


def measuring_sha256(episodes: Sequence[dict]) -> str:
    """The measuring key of pinned episodes: the sha256 of the measured content (each ``measuring_episode`` of
    ``measured_rows``, in their order) as canonical JSON (keys sorted, no spaces)."""
    return _sha_bytes(json.dumps(list(episodes), sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode())


def rows_measuring_sha256(rows: Sequence[dict]) -> str:
    """``measuring_sha256`` of episode rows (what the draw pins as ``episodes.measuring_sha256``)."""
    return measuring_sha256([measuring_episode(r) for r in measured_rows(rows)])


def measuring_episode(row: dict) -> dict:
    """A pinned episode as the verdicts measure it: {id, start [x, y, z], goal (its reference point), goal_zone, and
    for a room goal its room (``world_truth.truth_goal``: outline, floor height and the headline radius walked)}."""
    from mapnav_eval.sim.world import goal_zone_rule
    from .world_truth import truth_goal
    goal = truth_goal(row)
    out = {"id": row["episode_id"], "start": [row["start"]["x"], row["start"]["y"], row["start"].get("z")],
           "goal": goal["point"], "goal_zone": goal_zone_rule(goal)}
    if goal.get("room"):
        out["room"] = goal["room"]
    return out


def measuring_episodes(area: str, machine=None) -> Tuple[str, str, List[dict]]:
    """(source, sha256, episodes) the area's verdicts are measured on (``measuring_key``), the same for every body:
    the pinned episodes, one per trip (``measured_rows``; ``measuring_episode``: a room goal's headline zone, else the
    reference point), refused unless they are the measured content the manifest pins; else ``gstar_probes`` of the
    pinned G* (its bytes checked), each to its point."""
    from mapnav_eval.sim.world import POINT_ZONE
    from . import bim_areas, bim_episodes
    manifest = bim_areas.read_manifest(area)
    source, sha = measuring_key(manifest)
    if source == "episodes":
        from . import truth as truth_mod
        episodes = [measuring_episode(r) for r in measured_rows(truth_mod.read_episodes(area))]
        if measuring_sha256(episodes) != sha:
            raise RungsRefused(f"the episodes of {area} measure {measuring_sha256(episodes)}, its manifest pins {sha} "
                               f"(./mapnav area draw {area})")
        return source, sha, episodes
    path = bim_areas.root(area, machine, manifest) / bim_episodes.GSTAR
    raw = path.read_bytes() if path.is_file() else b""
    if _sha_bytes(raw) != manifest["gstar"]["sha256"]:
        raise RungsRefused(f"{path} is not the G* the manifest of {area} pins (./mapnav area draw {area})")
    return source, sha, [dict(p, goal_zone=POINT_ZONE) for p in gstar_probes(json.loads(raw))]


def goal_of(e: dict) -> dict:
    """A measuring episode's goal for ``mapnav_eval.sim.world.truth_zone``: its room when it has one, else its point."""
    return {"point": e["goal"], **({"room": e["room"]} if e.get("room") else {})}


def answers(product, carrier: dict, episodes: Sequence[dict]) -> Tuple[Dict[str, dict], dict]:
    """({episode id: {reachable, l_star_m, reason}}, the field's provenance) of one body on one product (one field,
    every episode, each measured to its goal's zone on this field, ``goal_of``: a room's headline zone, else the point;
    a start the body cannot stand at, or a room whose zone holds no standable node, is unreachable, with its reason)."""
    from mapnav_eval.sim.world import truth_zone, zone_answer
    from mapnav_eval.stage_truth import query
    from mapnav_eval.stage_truth.field import FieldError
    wf = query.walkable_field(product, carrier)
    out, zones = {}, {}
    for e in episodes:
        goal = goal_of(e)
        key = json.dumps(goal.get("room") or goal["point"], sort_keys=True)     # a room's zone made once per field
        if key not in zones:
            zones[key] = truth_zone(wf, goal)
        try:
            a = zone_answer(wf, e["start"], goal, zone=zones[key])
            out[e["id"]] = {"reachable": a["reachable"], "l_star_m": a["l_star_m"], "reason": a["reason"]}
        except FieldError as exc:
            out[e["id"]] = {"reachable": False, "l_star_m": None, "reason": str(exc)}
    return out, wf.provenance


def valid_on(base: Dict[str, dict]) -> Tuple[List[str], Dict[str, str]]:
    """(valid episode ids, {invalid id: reason}) of a body's answers on its ladder's baseline: an episode is valid when
    the body stands at its start and reaches its goal there."""
    valid = [k for k, v in base.items() if v["reachable"]]
    return valid, {k: (v.get("reason") or "unreachable") for k, v in base.items() if not v["reachable"]}


def same_length(a: Optional[float], b: Optional[float], cell_m: float) -> bool:
    """Two L* of one body on one grid and metric (baseline and rung share both): equal within ``TOLERANCE_CELLS``."""
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= TOLERANCE_CELLS * cell_m + 1e-9


def verdict_of(base: Dict[str, dict], rung: Dict[str, dict], cell_m: float,
               valid: Optional[Sequence[str]] = None) -> Tuple[str, List[str]]:
    """(effect | no effect | not measurable, the episodes that differ) of a rung's answers against its baseline's for
    one body, over the episodes valid on the baseline (``valid``, default ``valid_on(base)``): not measurable when none
    is valid; effect when any differs (a rung that reaches none of them is effect)."""
    valid = valid_on(base)[0] if valid is None else list(valid)
    if not valid:
        return NOT_MEASURABLE, []
    differ = [k for k in valid if k not in rung or base[k]["reachable"] != rung[k]["reachable"]
              or not same_length(base[k]["l_star_m"], rung[k]["l_star_m"], cell_m)]
    return (EFFECT, differ) if differ else (NO_EFFECT, [])


def composition_of(w0: Dict[str, dict], base: Dict[str, dict]) -> Dict[str, dict]:
    """{body: {verdict, differ}} of a ladder's own baseline against W0, per body (``_per_body`` outputs), by the
    verdicts' own rule (W0 valid episodes, one cell of W0's grid): a composition diagnostic, never a verdict."""
    out = {}
    for b in w0:
        v, differ = verdict_of(w0[b]["answers"], base[b]["answers"], w0[b]["cell_m"])
        out[b] = {"verdict": v, "differ": len(differ)}
    return out



# ----- what a verdict depends on --------------------------------------------------------------------------------------
def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _sha_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def carrier_sha256(body: str) -> str:
    return _sha_bytes(json.dumps(carrier_config(body), sort_keys=True).encode())


VERDICT_CODE = ("gstar_probes", "measuring_episode", "measuring_episodes", "goal_of", "answers", "valid_on",
                "same_length", "verdict_of", "composition_of", "_per_body")
# the functions of other modules a verdict depends on: the goal a pinned episode is measured to and its zone on a field
VERDICT_CODE_ELSEWHERE = (("mapnav_runner.world_truth", "goal_point"), ("mapnav_runner.world_truth", "truth_goal"),
                          ("mapnav_eval.sim.world", "goal_zone_rule"), ("mapnav_eval.sim.world", "room_zone_nodes"),
                          ("mapnav_eval.sim.world", "truth_zone"), ("mapnav_eval.sim.world", "zone_answer"))


def verdict_code_sha256() -> str:
    """The sha256 of the code a verdict is computed by (``VERDICT_CODE``'s functions and ``VERDICT_CODE_ELSEWHERE``'s
    as they are now, the room zone module's own sha256 (``score.room_zone``: the floor and the walk
    ``room_zone_nodes`` composes), with ``PROBES``, ``PROBE_RULE`` and ``TOLERANCE_CELLS``): a change to any of them
    makes every verdict stale (the stage truth's own code is its key ``truth_code_sha256``)."""
    import importlib
    import inspect
    import sys
    from mapnav_eval.score import room_zone_code_sha256
    mod = sys.modules[__name__]
    parts = [inspect.getsource(getattr(mod, name)) for name in VERDICT_CODE]
    parts += [inspect.getsource(getattr(importlib.import_module(m), name)) for m, name in VERDICT_CODE_ELSEWHERE]
    parts.append(room_zone_code_sha256())
    parts.append(json.dumps({"PROBES": PROBES, "PROBE_RULE": PROBE_RULE, "TOLERANCE_CELLS": TOLERANCE_CELLS}))
    return _sha_bytes("\n".join(parts).encode())


def goal_zone_key(area: str, source: str) -> dict:
    """The goal-zone key of an area's verdicts: the rule its measuring episodes may use and, for pinned episodes, the
    headline radius a room goal is walked to (its area's success zones, the scorer's: a change makes the verdicts
    stale); G* probes keep the point."""
    from mapnav_eval.score import success_zones
    from mapnav_eval.sim.world import POINT_ZONE, ROOM_ZONE
    if source != "episodes":
        return {"rule": POINT_ZONE}
    return {"rule": ROOM_ZONE, "headline_m": float(success_zones(f"area_{area}")["headline_m"])}


def current_keys(area: str, bodies: Optional[Sequence[str]] = None, machine=None, box=None) -> dict:
    """Every key a pinned verdict of the area depends on, as they are now: the measuring episodes (source and sha256),
    the rungs record, the floor box's files (plan and area frame) and the box itself (``bim_episodes.floor_box``'s
    region and band), the goal zone's rule and headline radius (``goal_zone_key``), the "no effect" tolerance, the
    verdict and probe code (``verdict_code_sha256``, the goal zone's code with it), the stage
    truth's code, the extractor, pxr, the census, each ladder's baseline stage and each body's carrier config. The
    box is read from the area's store (its plan and frame checked against the manifest): where the area is not
    prepared the keys cannot be read, and its verdicts count as stale. ``box`` ((region, band)) is given only by a
    check of committed records on a machine without the area's store (that key then compared elsewhere)."""
    from mapnav_eval.scenes import bim_rungs
    from mapnav_eval.stage_truth import query
    from . import bim_areas, bim_episodes
    manifest = bim_areas.read_manifest(area)
    rec = bim_rungs.read_rungs(REPO, area)
    k = bim_episodes.current_key(manifest["stage"]["stage_sha256"], (0, 0, 0, 0), (0, 0))
    pins = {**manifest.get("derived", {}), **manifest["files"]}
    source, msha = measuring_key(manifest)
    region, band = box if box is not None else _floor(area, machine if machine is not None else _machine())[3:]
    bases = {}
    for ladder in rec["ladders"]:
        e = baseline(rec, ladder)
        bases[ladder] = manifest["stage"]["stage_sha256"] if e is None else e.get("stage_sha256")
    return {"measuring": {"source": source, "sha256": msha},
            "rungs_sha256": _sha(bim_rungs.rungs_path(REPO, area)),
            "floor": {rel: (pins.get(rel) or {}).get("sha256") for rel in (bim_areas.PLAN, bim_areas.AREA_FRAME)},
            "floor_box": {"region_xy": [float(v) for v in region], "band_z": [float(v) for v in band]},
            "goal_zone": goal_zone_key(area, source),
            "tolerance_cells": TOLERANCE_CELLS, "verdict_code_sha256": verdict_code_sha256(),
            "truth_code_sha256": query.truth_code_sha256(), "extractor_sha256": k[3], "pxr_version": k[4],
            "census_sha256": _sha_bytes((k[5] + "\n" + k[6]).encode()),
            "baselines": bases, "carriers": {b: carrier_sha256(b) for b in (bodies or truth_bodies())}}


STALE_KEYS = ("measuring", "rungs_sha256", "floor", "floor_box", "goal_zone", "tolerance_cells", "verdict_code_sha256",
              "truth_code_sha256", "extractor_sha256", "pxr_version", "census_sha256")


def stale_keys(was: dict, now: dict, ladder: str, body: str) -> List[str]:
    """The names of the keys a verdict of ``body`` on ``ladder`` was measured under that differ now."""
    out = [k for k in STALE_KEYS if was.get(k) != now.get(k)]
    if (was.get("baselines") or {}).get(ladder) != now["baselines"].get(ladder):
        out.append(f"baseline of {ladder}")
    if (was.get("carriers") or {}).get(body) != now["carriers"].get(body):
        out.append(f"carrier of {body}")
    return out


# ----- the ladder truth -----------------------------------------------------------------------------------------------
def ladder_path(area: str) -> Path:
    return DATA / "bim" / f"ladder_{area}.json"


def _per_body(prod, carriers: Dict[str, dict], episodes) -> Dict[str, dict]:
    out = {}
    for b, c in carriers.items():
        got, prov = answers(prod, c, episodes)
        out[b] = {"answers": got, "cell_m": prov["cell_m"], "body_sha256": prov["body_sha256"]}
    return out


def ladder_truth(area: str, machine=None, *, only: Optional[Iterable[str]] = None, bodies: Optional[Sequence[str]] = None,
                 log: Callable[[str], None] = print) -> dict:
    """Every rung's truth per body against its ladder's baseline, the episodes' validity on each baseline, the
    verdicts, the earthquake baseline's composition diagnostic against W0, every key the verdicts depend on, and the
    time each step took; written to ``ladder_path(area)`` (only with every rung measured: a partial run, ``only``, is
    returned, not pinned)."""
    from mapnav_eval.scenes import bim_rungs
    from .scenes_cli import scene_env
    machine = machine if machine is not None else _machine()
    env = scene_env(machine)
    t_all = time.time()
    rec = bim_rungs.read_rungs(REPO, area)
    _, _, _, region, band = _floor(area, machine)
    bodies = tuple(bodies or truth_bodies())
    carriers = {b: carrier_config(b) for b in bodies}
    keys = current_keys(area, bodies, machine)
    source, msha, episodes = measuring_episodes(area, machine)
    t0 = time.time()
    w0p = w0_product(area, machine, log=log)
    w0 = _per_body(w0p, carriers, episodes)
    timing = {"w0_s": round(time.time() - t0, 1)}
    want = None if only is None else set(only)
    ladders, bases, composition = {}, {}, {}
    for ladder, block in rec["ladders"].items():
        t1 = time.time()
        bid, bsha, bp = _baseline_product(env, area, rec, ladder, machine, region, band, log=log)
        base = w0 if bid == "W0" else _per_body(bp, carriers, episodes)
        bases[ladder] = {"rung": bid, "stage_sha256": bsha, "geometry_sha256": bp.digest, "bodies": {}}
        valid = {}
        for b in bodies:
            valid[b], invalid = valid_on(base[b]["answers"])
            bases[ladder]["bodies"][b] = {"cell_m": base[b]["cell_m"], "body_sha256": base[b]["body_sha256"],
                                          "valid": len(valid[b]), "invalid": invalid, "answers": base[b]["answers"]}
        if bid != "W0":                 # the earthquake baseline against W0: a composition diagnostic, never a verdict
            composition[ladder] = {"rung": bid, "bodies": composition_of(w0, base)}
        log(f"{area} {ladder}: baseline {bid}, valid episodes " + ", ".join(f"{b} {len(valid[b])}/{len(episodes)}"
                                                                           for b in bodies)
            + f" ({time.time() - t1:.1f} s)")
        rows = []
        for n, e in enumerate(block["rungs"], 1):
            if want is not None and e["id"] not in want:
                continue
            row = {"rung": e["id"], "world": f"W{n}", "corpus_rung": e["corpus_rung"]}
            if e["id"] == bid:
                rows.append({**row, "stage_sha256": bsha, "geometry_sha256": bp.digest,
                             "bodies": {b: {"verdict": BASELINE} for b in bodies}})
                continue
            t1 = time.time()
            r_scene, r_root, r_sha = _stage_of(env, area, e["id"], e.get("stage_sha256"))
            rp = product(env, r_scene, r_root, r_sha, region, band, log=log)
            per_body = {}
            for b in bodies:
                got, prov = answers(rp, carriers[b], episodes)
                v, differ = verdict_of(base[b]["answers"], got, prov["cell_m"], valid[b])
                per_body[b] = {"verdict": v, "differ": differ,
                               "reachable": sum(got[k]["reachable"] for k in valid[b]),
                               "baseline_reachable": len(valid[b]), "answers": got}
            rows.append({**row, "stage_sha256": r_sha, "geometry_sha256": rp.digest,
                         "census_added": rp.provenance["census"]["elements_added"], "bodies": per_body,
                         "seconds": round(time.time() - t1, 1)})
            log(f"{area}@{e['id']} ({ladder} vs {bid}): " + ", ".join(f"{b} {per_body[b]['verdict']}" for b in bodies)
                + f" ({time.time() - t1:.1f} s)")
        ladders[ladder] = rows
    timing["total_s"] = round(time.time() - t_all, 1)
    doc = {"schema": LADDER_SCHEMA, "area": area, "keys": keys, "region_xy": list(region), "band_z": list(band),
           "measured_on": {"source": source, "sha256": msha, "count": len(episodes),
                           "goal_zones": {r: sum(e.get("goal_zone") == r for e in episodes)
                                          for r in sorted({e.get("goal_zone") for e in episodes})},
                           "episodes": episodes},
           "w0": {"stage_sha256": keys["baselines"].get("construction") or w0p.provenance["stage"]["stage_sha256"],
                  "geometry_sha256": w0p.digest},
           "baselines": bases, "composition": composition,
           "rule": {"baseline": "each ladder against its own baseline: construction against W0, earthquake against "
                                "its PGA 0 stage (never against W0)",
                    "valid": "an episode measures a ladder for a body when the body stands at its start and reaches "
                             "its goal on the ladder's baseline; the others are listed with their reason",
                    "no_effect": f"the same reachable flag and both L* within {TOLERANCE_CELLS} cell of the truth "
                                 "grid on every valid episode, for that body; 'not measurable' when no episode is "
                                 "valid (kept in the ladder); a rung that reaches none of the valid episodes is "
                                 "'effect'",
                    "goal_zone": "a room goal is measured to the zone the scorer scores, its headline zone: the "
                                 "room's floor plus its area's headline radius walked, by the body on the stage "
                                 "judged (each stage its own, the baseline's on the baseline); every other goal and "
                                 "every G* probe to its point",
                    "probes": PROBE_RULE, "bodies": list(bodies),
                    "composition": "the earthquake baseline against W0: a diagnostic only, never a verdict",
                    "stale": "a verdict whose keys differ from current_keys is stale: reported, never acted on"},
           "ladders": ladders, "timing": timing}
    if want is None:
        ladder_path(area).write_text(json.dumps(doc, indent=1) + "\n")
    return doc


def read_ladder(area: str) -> Optional[dict]:
    p = ladder_path(area)
    if not p.is_file():
        return None
    doc = json.loads(p.read_text())
    return doc if doc.get("schema") == LADDER_SCHEMA else None


def _row(doc: dict, rid: str) -> Tuple[Optional[str], Optional[dict]]:
    for ladder, rows in doc["ladders"].items():
        for r in rows:
            if r["rung"] == rid:
                return ladder, r
    return None, None


def verdict_and_why(area: str, rid: str, body: str, cache: Optional[dict] = None) -> Tuple[str, List[str]]:
    """(verdict, the stale keys) of rung ``rid`` of ``area`` for ``body``: its pinned verdict (effect, no effect, not
    measurable, baseline), ``not measured`` when none is pinned for it (no ladder file, no row, or no verdict of that
    body: its rows are kept), ``stale`` (with the keys that differ) when it was measured under other keys than
    ``current_keys``. ``cache`` ({area: current keys or the error}) lets one plan read each area's keys once."""
    doc = read_ladder(area)
    if doc is None:
        return UNMEASURED, []
    ladder, row = _row(doc, rid)
    if row is None or body not in row["bodies"] or body not in (doc.get("keys") or {}).get("carriers", {}):
        return UNMEASURED, []
    cache = {} if cache is None else cache
    if area not in cache:
        try:
            cache[area] = current_keys(area, list(doc["keys"]["carriers"]))
        except Exception as exc:                        # noqa: BLE001 - keys that cannot be read now: never trusted
            cache[area] = exc
    now = cache[area]
    if isinstance(now, Exception):
        return STALE, [f"the keys cannot be read now ({now})"]
    stale = stale_keys(doc["keys"], now, ladder, body)
    return (STALE, stale) if stale else (row["bodies"][body]["verdict"], [])


def verdict(area: str, rid: str, body: str) -> str:
    return verdict_and_why(area, rid, body)[0]


def no_effect_rows(rung, body: str, cache: Optional[dict] = None) -> Optional[str]:
    """Why a row of ``body`` in the stage rung ``rung`` is left out of the ladder (its pinned verdict: no effect), or
    None (kept: effect, not measurable, baseline, or not measured, which a run's own truth then decides);
    RungsRefused for a stale verdict (rows are never dropped on one). A world with a doors block is never judged by its
    stage's verdict, which measures the stage without the world's door states: its rows are kept."""
    if rung is None or rung.stage is None or rung.doors is not None:
        return None
    v, stale = verdict_and_why(rung.stage.area, rung.stage.rung, body, cache)
    if v == STALE:
        raise RungsRefused(f"{rung.stage.ladder} rung {rung.stage.rung} of {rung.stage.area}: its verdict for {body} "
                           f"is stale ({'; '.join(stale)} changed since it was measured): ./mapnav area rungs "
                           f"{rung.stage.area} --truth")
    if v == NO_EFFECT:
        return (f"{rung.stage.ladder} rung {rung.stage.rung} of {rung.stage.area} has no effect for {body}: its truth "
                f"equals its ladder's baseline's on every valid measuring episode "
                f"({ladder_path(rung.stage.area).relative_to(REPO)})")
    return None


# ----- report ---------------------------------------------------------------------------------------------------------
def report(area: str) -> List[str]:
    """The ladder report: each ladder apart against its own baseline (the episodes valid on it per body), each rung's
    verdict per body, the earthquake baseline's composition diagnostic, then the no-effect rungs listed."""
    from mapnav_eval.scenes import SceneError, bim_rungs
    try:
        rec = bim_rungs.read_rungs(REPO, area)
    except SceneError:
        return [f"{area}: no world rungs pinned (./mapnav area rungs {area} --pin --dataset COPY)"]
    doc = read_ladder(area)
    lines = []
    if doc is not None:
        lines.append(f"{area}: truth measured on {doc['measured_on']['count']} {doc['measured_on']['source']} "
                     f"({doc['measured_on']['sha256'][:12]})")
    bodies = truth_bodies() if doc is None else doc["rule"]["bodies"]
    none_, stale_ = [], set()
    for ladder, block in rec["ladders"].items():
        b = (doc or {}).get("baselines", {}).get(ladder)
        what = "W0, the finished, intact floor" if ladder != "earthquake" else "its own PGA 0 stage"
        lines.append(f"{ladder} ladder ({len(block['rungs'])} rungs; baseline {what}"
                     + ("" if b is None else f" ({b['rung']}); valid episodes per body: "
                        + ", ".join(f"{k} {v['valid']}" for k, v in b["bodies"].items())) + "):")
        comp = (doc or {}).get("composition", {}).get(ladder)
        if comp:
            lines.append(f"  {comp['rung']} against W0 (a composition diagnostic, never a verdict): "
                         + ", ".join(f"{k} {v['verdict']}" for k, v in comp["bodies"].items()))
        for n, e in enumerate(block["rungs"], 1):
            vs = {}
            for body in bodies:
                vs[body], why = verdict_and_why(area, e["id"], body)
                stale_.update(why)
            lines.append(f"  W{n} {e['id']:>8} ({e['corpus_rung']}): " + ", ".join(f"{k} {v}" for k, v in vs.items()))
            none_ += [f"{ladder} {e['id']} for {k}" for k, v in vs.items() if v == NO_EFFECT]
    if stale_:
        lines.append(f"stale verdicts (never acted on): {'; '.join(sorted(stale_))} changed since the truth was "
                     f"measured (./mapnav area rungs {area} --truth)")
    lines.append("no effect (reported, left out of the ladder's rows): " + ("; ".join(none_) if none_ else "none"))
    return lines


def check_lines(area: str) -> List[Tuple[str, str, str]]:
    """``./mapnav area check``'s lines for the world ladders: what is pinned, measured and left out."""
    from mapnav_eval.scenes import SceneError, bim_rungs
    try:
        rec = bim_rungs.read_rungs(REPO, area)
    except SceneError:
        return [("PENDING", "world rungs", f"none pinned (./mapnav area rungs {area} --pin --dataset COPY)")]
    n = {ladder: len(b["rungs"]) for ladder, b in rec["ladders"].items()}
    unpinned = [e["id"] for b in rec["ladders"].values() for e in b["rungs"] if not e.get("stage_sha256")]
    out = [("PENDING" if unpinned else "PASS", "world rungs",
            ", ".join(f"{k} {v}" for k, v in n.items()) + " rungs pinned"
            + (f"; stage identity not measured: {unpinned[:5]}" if unpinned else ""))]
    doc = read_ladder(area)
    if doc is None:
        out.append(("PENDING", "rung truth", f"not measured (./mapnav area rungs {area} --truth)"))
        return out
    try:
        now = current_keys(area, doc["rule"]["bodies"])
        stale = sorted({k for lad in doc["ladders"] for b in doc["rule"]["bodies"]
                        for k in stale_keys(doc["keys"], now, lad, b)})
    except Exception as exc:                            # noqa: BLE001
        stale = [f"the keys cannot be read now ({exc})"]
    if stale:
        out.append(("PENDING", "rung truth", f"stale: {'; '.join(stale)} changed since it was measured (./mapnav area "
                                              f"rungs {area} --truth)"))
        return out
    none_ = [f"{lad} {r['rung']} ({', '.join(b for b, v in r['bodies'].items() if v['verdict'] == NO_EFFECT)})"
             for lad, rows in doc["ladders"].items() for r in rows
             if any(v["verdict"] == NO_EFFECT for v in r["bodies"].values())]
    out.append(("PASS", "rung truth", f"measured on {doc['measured_on']['count']} {doc['measured_on']['source']} for "
                f"{len(doc['rule']['bodies'])} bodies, each ladder against its own baseline (valid per body: "
                + "; ".join(f"{lad} " + ", ".join(f"{b} {v['valid']}" for b, v in blk["bodies"].items())
                            for lad, blk in doc["baselines"].items()) + ")"))
    out.append(("PASS", "no-effect rungs", ("; ".join(none_) if none_ else "none")
                + " (reported, left out of the ladder's rows for those bodies)"))
    return out

# ----- pin and install ------------------------------------------------------------------------------------------------
def pin(area: str, dataset: Path, *, ladders: Sequence[str] = (), only: Optional[Iterable[str]] = None, machine=None,
        log=print) -> dict:
    """The area's rungs pinned from a local copy of the corpus (``bim_rungs.pin``; files it lacks from the Hub with the
    token) into data/bim/rungs_<A>.{json,tsv}. ``only`` (``--only ID[,ID]``): those rungs only, an id no ladder has
    refused; merged into the committed record when there is one (``bim_rungs.merge_pins``: every other rung's entry
    and rows kept, refused when the record was pinned from other inputs), else written alone (no pin dropped)."""
    from mapnav_eval.scenes import bim_rungs
    from mapnav_eval.scenes.base import SceneError
    from . import bim_areas
    from .scenes_cli import scene_env
    machine = machine if machine is not None else _machine()
    manifest = bim_areas.read_manifest(area)
    env = scene_env(machine)
    work = bim_rungs.release_dir(env) / "_pin_rungs" / area
    from mapnav_eval.scenes import bim as scene
    try:
        old = bim_rungs.read_rungs(REPO, area) if bim_rungs.rungs_path(REPO, area).is_file() else None
        record, per_rung = bim_rungs.pin(area, manifest["corpus"]["building"], manifest["stage"]["w0"]["rung"],
                                         Path(dataset), work, ladders=tuple(ladders) or tuple(bim_rungs.LADDERS),
                                         only=only, token=machine.hf_token(), log=log)
        if old is not None:                    # the base stages' element counts, from the pins replaced (round 3)
            was = {e["root_sha256"]: (rid, e) for rid, (_, e) in bim_rungs.rungs_of(old).items()}
            for block in record["ladders"].values():
                for e in block["rungs"]:
                    hit = was.get(e.get("base_root_sha256")) if e.get("base") else None
                    held = scene.census_elements(hit[1].get("obstacle_colliders")) if hit else None
                    if e.get("base") and held is not None:
                        e["base"]["elements"] = held
                        e["base"]["elements_from"] = (f"the pin it replaces (rung {hit[0]}, revision "
                                                      f"{old.get('revision')}, its stage root this base root, stage "
                                                      f"{str(hit[1].get('stage_sha256'))[:12]})")
        if only is not None and old is not None:
            record, per_rung = bim_rungs.merge_pins(old, bim_rungs.read_rung_rows(REPO, old), record, per_rung)
    except SceneError as exc:
        raise RungsRefused(str(exc).removeprefix("refused: ")) from None
    return bim_rungs.write_pins(REPO, record, per_rung)


def install(area: str, *, dataset: Optional[Path] = None, only: Optional[Iterable[str]] = None, force: bool = False,
            machine=None, log=print) -> dict:
    """Every rung's stage (or ``only``) installed and prepared (``bim_rungs.prepare``); a first prepare pins the
    measured identity and census into the rungs record, and the world files are written for the pinned rungs."""
    from mapnav_eval.scenes import bim_rungs
    from mapnav_eval.scenes.base import SceneError, read_json
    from .scenes_cli import scene_env
    machine = machine if machine is not None else _machine()
    env = scene_env(machine)
    path = bim_rungs.rungs_path(REPO, area)
    rec = bim_rungs.read_rungs(REPO, area)
    t0 = time.time()
    seeded = bim_rungs.seed_from_w0(env, log=log)
    done, changed = {}, False
    want = None if only is None else set(only)
    for ladder, block in rec["ladders"].items():
        for e in block["rungs"]:
            if want is not None and e["id"] not in want:
                continue
            sid = f"{area}{bim_rungs.SEP}{e['id']}"
            try:
                man = bim_rungs.prepare(sid, env, force=force, log=log, dataset=dataset)
            except SceneError as exc:
                raise RungsRefused(str(exc).removeprefix("refused: ")) from None
            prep = read_json(man.parent / "prepared.json")
            inst = read_json(man.parent / "installed.json")
            if not e.get("stage_sha256") and e.get("base"):          # D3 at the level of elements (round 3)
                from mapnav_eval.scenes import bim as scene
                base = e["base"]
                if base.get("elements") is None:
                    base["elements"] = scene.base_elements(man.parent / "root", base["root"])
                    base["elements_from"] = f"measured on the base root {base['root']} by bim_usd.check at install"
                bad = scene.element_problems(prep["checks"]["obstacle_colliders"], base["elements"])
                if bad:
                    raise RungsRefused(f"{sid}: the stage on {base['root']}'s roots folder is refused "
                                       f"({scene.ELEMENTS_RULE}): " + "; ".join(bad)
                                       + f" (the base stage's counts: {base['elements_from']}); nothing is written")
            if not e.get("stage_sha256"):
                e["stage_sha256"] = prep["stage_sha256"]
                e["obstacle_colliders"] = prep["checks"]["obstacle_colliders"]
                changed = True
            done[e["id"]] = {"stage_sha256": prep["stage_sha256"], "installed": inst,
                             "physics_scene": prep["checks"]["physics_scene"]}
    if changed:
        path.write_text(json.dumps(rec, indent=1) + "\n")
    worlds = write_world_files(area)
    return {"area": area, "seeded_from_w0": seeded, "rungs": done, "world_files": len(worlds),
            "disk": bim_rungs.disk_use(env), "seconds": round(time.time() - t0, 1)}


def _machine():
    from .areas import current_machine
    return current_machine()


# ----- the command ----------------------------------------------------------------------------------------------------
def run(args, machine) -> int:
    from .exits import EXIT_OK, say_refused
    import sys
    log = (lambda line: print(line, file=sys.stderr))
    only = [x for x in (getattr(args, "only", None) or "").split(",") if x] or None
    try:
        if getattr(args, "pin", False):
            if not args.dataset:
                raise RungsRefused("--pin takes its pins from a local copy of the corpus: give --dataset COPY")
            ladders = [args.ladder] if getattr(args, "ladder", None) else []
            rec = pin(args.area, Path(args.dataset), ladders=ladders, only=only, machine=machine, log=log)
            print(json.dumps({"area": args.area, "closure": rec["closure"],
                              "rungs": {k: len(v["rungs"]) for k, v in rec["ladders"].items()}}, indent=2))
            return EXIT_OK
        if getattr(args, "install", False):
            out = install(args.area, dataset=Path(args.dataset) if args.dataset else None, only=only,
                          force=args.force, machine=machine, log=log)
            print(json.dumps(out, indent=2))
            return EXIT_OK
        if getattr(args, "gc", False):
            from mapnav_eval.scenes import SceneError, bim_rungs as eval_rungs
            from .scenes_cli import scene_env
            try:
                out = eval_rungs.gc(scene_env(machine), dry_run=not args.force)
            except SceneError as exc:
                raise RungsRefused(str(exc).removeprefix("refused: ")) from None
            print(json.dumps(out, indent=2))
            return EXIT_OK
        if getattr(args, "truth", False):
            doc = ladder_truth(args.area, machine, only=only, log=log)
            print(json.dumps({"area": args.area, "timing": doc["timing"], "measured_on": doc["measured_on"]["source"],
                              "count": doc["measured_on"]["count"]}, indent=2))
            return EXIT_OK
    except RungsRefused as exc:
        return say_refused(exc)
    for line in report(args.area):
        print(line)
    return EXIT_OK


__all__ = ["BASELINE", "EFFECT", "LADDER_SCHEMA", "NOT_MEASURABLE", "NO_EFFECT", "PROBES", "PROBE_RULE", "RungsRefused",
           "STALE", "STALE_KEYS", "TOLERANCE_CELLS", "UNMEASURED", "VERDICT_CODE", "answers", "baseline", "carrier_config",
           "check_lines", "composition_of",
           "current_keys", "goal_of", "goal_zone_key", "gstar_probes", "install", "ladder_truth", "measuring_episode", "measuring_episodes", "measuring_key",
           "no_effect_rows", "pin", "product", "read_ladder", "report", "same_length", "stage_manifest", "stage_rung",
           "stale_keys", "truth_bodies", "truth_inputs", "valid_on", "verdict", "verdict_and_why", "verdict_of",
           "verdict_code_sha256", "w0_product", "world_doc", "world_files"]
