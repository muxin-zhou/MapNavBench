"""What a method is told about the robot body that executes it: its perception geometry and declared capability.

One folder per body the harness can run, ``data/robots/bodies/<body>/``, holds ``body.json`` (schema ``mapnav.body/1``) and
the records it cites; a body whose spec names its folder (``BodySpec.records``: a plug-in body, and the framework's
carrier bodies of fw-26, whose records are in ``mapnav_eval/sim/carrier/bodies/``) is read from that folder, its paths
relative to it, even where ``data/robots/bodies/<body>/`` holds an older record (``shadowed``: the point's of O73 there,
kept as the record of the point runs before fw-26, which ran today's capsule). ``method_files(body)`` derives the declarations every episode gives the method in its adapter
configuration (``geometry`` for ``mapnav_toolkit.perception.RobotGeometry``, ``capability`` for
``mapnav_toolkit.robot.RobotCapability``, None for a body that declares no step limits, each with its sources, and
``look_ahead`` for the point controller: whether it reads depth before each step, true unless the body stops itself).
Nothing is read from outside this repository.

Kinds of body:
- ``carrier``: a harness carrier body (the point carrier). Geometry from its carrier configuration: footprint radius
  = the capsule's radius, body height = its height, ground clearance = ``max_step_up_m`` (a lower solid is stepped
  over, so it does not stand in the way), attitude pivot = ``base_height_m`` (it rotates about its base origin). Foot
  length is declared in ``body.json``, with its source, and so are its camera rig (``rig``: what a run gets unless it
  names one, ``body_rig``) and ``look_ahead``. It may declare both step limits, each with its source; then it has a
  capability (body length and width = the capsule's diameter), and without them none: rises and drops count only for a
  body that declares limits.
- ``measured``: a body measured in Isaac Sim on the probe course (data/robots/README.md). From the standing pose of the
  geometry record, every link's visual meshes and collision shapes together: footprint radius = the largest
  horizontal distance of any link's bounds from the base origin; body height = the highest link point; ground
  clearance = the base link's lowest point; attitude pivot = the base origin's mean height; foot length = the largest
  x extent of the ``*_foot`` links; body length and width = the x and y extent of the union of every link's bounds.
  Step limits from the limits record (measured with the fall height rule off: the legs' own limits).
- ``same_as``: a body the method is told is another one (the point and the isolation point robot are told they are the
  capsule).

Water blocks nothing on every body with a capability (no configured semantics label means water).

``run_body(body, backend)`` says how a run starts the body in the simulator server (the harness's body registry,
``mapnav_eval.sim.bodies``, which has a body of the same name) and what the run's start check requires its backend
to report.

    python -m mapnav_runner robots          every body's method files and every robot card
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import itertools
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from mapnav_eval.provenance import file_sha256

from .paths import REPO

BODIES = REPO / "data" / "robots" / "bodies"
# The body a run gets unless --body names another: the capsule (fw-26), O73's body, which every run before fw-26 ran
# under the name point.
DEFAULT_RUN_BODY = "capsule"
SCHEMA = "mapnav.body/1"
KINDS = ("carrier", "measured", "same_as")
KEYS = {"carrier": {"carrier_config", "declared", "rig", "look_ahead"}, "measured": {"records", "records_note"},
        "same_as": {"same_as", "why"}}
DECLARED = ("foot_length_m",)
STEP_LIMITS = ("max_step_up_m", "max_step_down_m")     # a carrier body declares both (a capability) or neither (none)
RECORDS = ("geometry", "limits", "as_run")
RECORD_KINDS = {"geometry": "geometry", "limits": "step", "as_run": "step"}    # keys of the probe's RECORD_SCHEMAS
# The schema ids of hm_rd's earlier body probe, which the Go2's records of 2026-10-19 keep; new records carry the
# harness probe's ids (mapnav_eval.sim.isaac.probe_body.RECORD_SCHEMAS).
LEGACY_RECORD_SCHEMAS = {"geometry": "hmrd.body_geometry_record/1", "step": "hmrd.body_step_record/1"}
DIGITS = 4                        # measured values, in m (the records keep the raw bounds)


def _plugin_folders() -> Dict[str, Path]:
    """{body: folder} of the plug-in bodies that ship their record (``BodySpec.records``), after the plug-ins load."""
    from mapnav_eval.sim import bodies as harness_bodies
    return {name: Path(spec.records) for name, spec in harness_bodies.registry().items() if spec.records is not None}


def body_folder(body: str) -> Path:
    """The folder of a body's record: the one its spec names (``BodySpec.records``), else
    ``data/robots/bodies/<body>/``."""
    named = _plugin_folders().get(body)
    if named is not None and (named / "body.json").is_file():
        return named
    return BODIES / body


def shadowed() -> Dict[str, Path]:
    """{body: its ``data/robots/bodies/<body>/`` folder} where the body's spec names another folder holding its record:
    the folder here is an older record, not read (fw-26: ``point``'s describes the point of O73, today's capsule)."""
    return {b: BODIES / b for b, folder in _plugin_folders().items()
            if (BODIES / b / "body.json").is_file() and (folder / "body.json").is_file() and folder != BODIES / b}


def _relative_to(doc: dict) -> Path:
    """What a body record's ``carrier_config`` is relative to: the repository for a body of ``data/robots/bodies/``,
    a plug-in body's own folder for its."""
    folder = body_folder(doc["body"])
    return REPO if folder.parent == BODIES else folder


def bodies() -> List[str]:
    """Every body with a record: ``data/robots/bodies/`` and the plug-in bodies that ship one."""
    return sorted({p.parent.name for p in BODIES.glob("*/body.json")}
                  | {b for b, folder in _plugin_folders().items() if (folder / "body.json").is_file()})


def body_doc(body: str) -> dict:
    """The body's ``body.json`` (``body_folder``), checked: the schema, its kind's keys and nothing else."""
    path = body_folder(body) / "body.json"
    if not path.is_file():
        raise ValueError(f"no robot body {body!r} (bodies: {bodies()})")
    doc = json.loads(path.read_text())
    if doc.get("schema") != SCHEMA or doc.get("body") != body or doc.get("kind") not in KINDS:
        raise ValueError(f"{path}: needs schema {SCHEMA}, body {body!r} and a kind in {list(KINDS)}")
    extra = set(doc) - {"schema", "body", "summary", "kind"} - KEYS[doc["kind"]]
    missing = KEYS[doc["kind"]] - set(doc)
    if extra or missing or not str(doc.get("summary") or "").strip():
        raise ValueError(f"{path}: a {doc['kind']} body has a summary and exactly {sorted(KEYS[doc['kind']])} "
                         f"(missing {sorted(missing)}, unknown {sorted(extra)})")
    return doc


def _carrier(doc: dict) -> dict:
    path = _relative_to(doc) / doc["carrier_config"]
    carrier = json.loads(path.read_text())
    p, declared = carrier["params"], doc["declared"]
    if (set(declared) not in (set(DECLARED), {*DECLARED, *STEP_LIMITS})
            or any(set(v) != {"value", "source"} for v in declared.values())):
        raise ValueError(f"body {doc['body']}: declared holds exactly {list(DECLARED)}, and {list(STEP_LIMITS)} for a "
                         "body with a capability, each a value and its source")
    if not isinstance(doc["look_ahead"], bool):
        raise ValueError(f"body {doc['body']}: look_ahead must be true or false")
    config = f"{doc['carrier_config']} (params_sha256 {carrier['params_sha256']})"
    geometry = {"footprint_radius_m": p["radius_m"], "body_height_m": p["height_m"],
                "ground_clearance_m": p["max_step_up_m"], "attitude_pivot_height_m": p["base_height_m"],
                "foot_length_m": declared["foot_length_m"]["value"]}
    capability = None
    if "max_step_up_m" in declared:
        capability = {"max_step_up_m": declared["max_step_up_m"]["value"],
                      "max_step_down_m": declared["max_step_down_m"]["value"],
                      "body_length_m": round(2 * p["radius_m"], 6),
                      "body_width_m": round(2 * p["radius_m"], 6), "semantic_blocking": {"water": []},
                      "source": (f"Step limits: {declared['max_step_up_m']['source']}; down: "
                                 f"{declared['max_step_down_m']['source']}. Body length and width: the capsule of "
                                 f"{config}.")}
    return {"geometry": geometry, "capability": capability, "look_ahead": doc["look_ahead"],
            "derived_from": {"carrier_config": config, "foot_length_m": declared["foot_length_m"]["source"],
                             "rule": "carrier"}}


def _boxes(links: dict, names=None):
    for name, kinds in links.items():
        if names is None or name in names:
            for b in kinds.values():
                yield b


def measures(pose: dict) -> dict:
    """The geometry quantities of one pose summary of a geometry record (``standing`` or ``walking``)."""
    links = pose["links"]
    boxes = list(_boxes(links))
    if not boxes or "base" not in links:
        raise ValueError("the record has no link bounds or no base link")
    lo = [min(b["min"][i] for b in boxes) for i in range(3)]
    hi = [max(b["max"][i] for b in boxes) for i in range(3)]
    radius = max(math.hypot(x, y) for b in boxes
                 for x, y in itertools.product((b["min"][0], b["max"][0]), (b["min"][1], b["max"][1])))
    feet = [n for n in links if n.endswith("_foot")]
    if not feet:
        raise ValueError("the record has no *_foot links")
    foot = max(max(b["max"][0] for b in _boxes(links, [n])) - min(b["min"][0] for b in _boxes(links, [n]))
               for n in feet)
    return {"footprint_radius_m": radius, "body_height_m": max(b["z_max"] for b in boxes),
            "ground_clearance_m": min(b["z_min"] for b in _boxes(links, ["base"])),
            "attitude_pivot_height_m": pose["base_origin_z_m"]["mean"], "foot_length_m": foot,
            "body_length_m": hi[0] - lo[0], "body_width_m": hi[1] - lo[1]}


def reach(step: dict, direction: str) -> str:
    """A step record's limit in words: censored at the highest tested height when no trial failed."""
    limit, failed = step[f"max_step_{direction}_m"], step[f"first_failed_{direction}_m"]
    return f"{limit} m" if failed is not None else f"at least {limit} m (the highest tested height; no trial failed)"


def _records(doc: dict) -> Dict[str, dict]:
    from mapnav_eval.sim.isaac.probe_body import RECORD_SCHEMAS
    if set(doc["records"]) != set(RECORDS):
        raise ValueError(f"body {doc['body']}: records names exactly {list(RECORDS)}")
    out = {}
    for role, entry in doc["records"].items():
        kind = RECORD_KINDS[role]
        if entry["schema"] not in (RECORD_SCHEMAS[kind], LEGACY_RECORD_SCHEMAS[kind]):
            raise ValueError(f"body {doc['body']}: records.{role} must be a {RECORD_SCHEMAS[kind]} record (the body "
                             f"probe's; or the earlier {LEGACY_RECORD_SCHEMAS[kind]}), not {entry['schema']}")
        path = body_folder(doc["body"]) / entry["file"]
        data = json.loads(path.read_text())
        if data.get("schema") != entry["schema"]:
            raise ValueError(f"{path}: not a {entry['schema']} record")
        out[role] = {"file": entry["file"], "sha256": file_sha256(path), "data": data}
    keys = ("robot_usd_sha256", "policy_sha256", "harness_version")
    first = out["geometry"]["data"]["identity"]
    if any(r["data"]["identity"].get(k) != first.get(k) for r in out.values() for k in keys):
        raise ValueError(f"body {doc['body']}: the records measured different bodies ({keys} differ)")
    if out["limits"]["data"]["executor"].get("fell_height_frac") != 0:
        raise ValueError(f"body {doc['body']}: the limits record must be measured with the fall height rule off")
    if not out["as_run"]["data"]["executor"].get("fell_height_frac"):
        raise ValueError(f"body {doc['body']}: the as-run record must keep the harness's fall detector as it is")
    return out


def _measured(doc: dict) -> dict:
    records = _records(doc)
    geo, step, as_run = (records[r]["data"] for r in RECORDS)
    m = {k: round(v, DIGITS) for k, v in measures(geo["standing"]).items()}
    walking = {k: round(v, DIGITS) for k, v in measures(geo["walking"]).items()}
    if step["max_step_up_m"] is None or step["max_step_down_m"] is None:
        raise ValueError(f"body {doc['body']}: the limits record has no step limit (the lowest height failed)")
    identity = geo["identity"]
    who = (f"the simulated {doc['body']} (robot USD sha256 {identity['robot_usd_sha256']}, policy sha256 "
           f"{identity['policy_sha256']}, mapnav_eval {identity['harness_version']})")
    cited = ", ".join(f"{r['file']} sha256 {r['sha256']}" for r in records.values())
    capability = {
        "max_step_up_m": step["max_step_up_m"], "max_step_down_m": step["max_step_down_m"],
        "body_length_m": m["body_length_m"], "body_width_m": m["body_width_m"], "semantic_blocking": {"water": []},
        "source": (f"Measured on {who} on the probe course. Step limits: {step['rule']} (heights "
                   f"{step['course']['heights_m']} m, {len(step['course']['trial_starts'])} trials each, the harness "
                   "executor's walk with its safety stop, odometry noise and fall height rule off, its "
                   f"{step['executor']['fell_tilt_deg']:g} degree tilt rule kept): up {reach(step, 'up')}, down "
                   f"{reach(step, 'down')}. With the fall detector as it is, the same walks reach only up "
                   f"{reach(as_run, 'up')} and down {reach(as_run, 'down')}. Body length and width: the x and y "
                   f"extent of every link's standing bounds. Records: {cited}.")}
    return {"geometry": {k: m[k] for k in ("footprint_radius_m", "body_height_m", "ground_clearance_m",
                                           "attitude_pivot_height_m", "foot_length_m")},
            "capability": capability, "look_ahead": True,
            "derived_from": {"records": cited, "note": doc["records_note"], "rule": "measured",
                             "identity": {k: identity.get(k) for k in ("body", "backend", "robot_usd_sha256",
                                                                       "policy_sha256", "harness_version")},
                             "walking_check": {k: walking[k] for k in ("footprint_radius_m", "body_height_m",
                                                                       "ground_clearance_m",
                                                                       "attitude_pivot_height_m")}}}


def method_files(body: str, _seen=()) -> dict:
    """The body's ``geometry`` and ``capability`` (validated by the toolkit; None: it declares no step limits) and what
    they were derived from."""
    from mapnav_toolkit.perception import robot_geometry
    from mapnav_toolkit.robot import robot_capability
    if body in _seen:
        raise ValueError(f"robot bodies refer to each other in a loop: {[*_seen, body]}")
    doc = body_doc(body)
    if doc["kind"] == "same_as":
        out = method_files(doc["same_as"], (*_seen, body))
        return out | {"derived_from": {"same_as": doc["same_as"], "why": doc["why"], "rule": "same_as"}}
    out = _carrier(doc) if doc["kind"] == "carrier" else _measured(doc)
    robot_geometry(out["geometry"])
    robot_capability(out["capability"])
    return out


def body_rig(body: str) -> Optional[str]:
    """The camera rig a run of ``body`` gets unless it names one (a shipped rig's name): a carrier body's own, that of
    the body a ``same_as`` body is told it is, and None for a measured body (the default rig)."""
    doc = body_doc(body)
    return body_rig(doc["same_as"]) if doc["kind"] == "same_as" else doc.get("rig")


@dataclass(frozen=True)
class RunBody:
    """How a run starts a body in the simulator server, and what its start check requires the backend to report."""
    name: str
    backend: str                            # "isaac" | "kinematic"
    server_args: Tuple[str, ...]            # --body NAME [--body-config FILE]
    sim_config_requires: Dict[str, Any]     # simulator settings the body needs (dotted paths; the harness declares them)
    expected: Dict[str, Any]                # the backend's description (dotted keys) -> the value it must report
    config: Dict[str, Any]                  # the body config's identity (path, sha256, params_sha256); {}: no config
    label: Optional[str]                    # what its results are when they are not a robot's

    def reported(self, description: dict) -> Dict[str, Any]:
        """What the backend's description reports for each expected key (None where it has no such key)."""
        out = {}
        for dotted in self.expected:
            node: Any = description
            for part in dotted.split("."):
                node = node.get(part) if isinstance(node, dict) else None
            out[dotted] = node
        return out

    def as_dict(self) -> dict:
        return asdict(self) | {"server_args": list(self.server_args)}


def run_body(body: str, backend: str) -> RunBody:
    """How a run on ``backend`` ("isaac" | "kinematic") starts ``body``, and what its start check requires the backend
    to report:
    - the backend name the harness's registry gives the body on that backend;
    - for a body with a config, its parameters (``locomotion.params_sha256``): a carrier body runs the carrier
      configuration of its folder here (its method files come from it), any other body the harness's default config;
    - for a measured body, the walking policy its records were measured with (``policy_sha256``), on the backend they
      were measured on (the CPU stand-in runs no policy).
    ValueError when the body has no folder here, the harness has no such body, or it does not run on ``backend``."""
    from mapnav_eval.sim import bodies as harness_bodies
    doc = body_doc(body)
    try:
        spec = harness_bodies.get(body)
        expected: Dict[str, Any] = {"backend": harness_bodies.backend_name(body, backend)}
    except KeyError as exc:
        raise ValueError(f"robot body {body!r}: {exc.args[0]}") from None
    path = str(_relative_to(doc) / doc["carrier_config"]) if doc["kind"] == "carrier" else None
    config = spec.identity(harness_bodies.load_body_config(spec, path))
    if "params_sha256" in config:
        expected["locomotion.params_sha256"] = config["params_sha256"]
    if doc["kind"] == "measured":
        measured = _records(doc)["geometry"]["data"]["identity"]
        if measured["backend"] == expected["backend"]:
            expected["policy_sha256"] = measured["policy_sha256"]
    args = ("--body", body) + (("--body-config", config["path"]) if config else ())
    return RunBody(body, backend, args, dict(spec.sim_config_requires), expected, config, spec.label)


# ------------------------------------------------------------------------------------------------- robot records
ROBOT_SCHEMA = "mapnav.robot/1"
ROBOT_SCHEMA_FILE = "schemas/robot.schema.json"     # inside this package (robot_schema)
# The card each body's robot is told by: the Go2 its own, the point the ideal point's ("it has no size": owner decision
# D, fw-26: the point ignores geometry). The capsules have none: they are told no card (mip_nav: "a small robot", the
# first version's words) until the owner gives a capsule's words (DECISIONS fw-1, fw-26).
BODY_CARDS = {"go2": "go2_harness", "point": "ideal_point"}
# Cards that stay robots of their own, told by name, although a body is told them too: the ideal point was told by
# name (--told-robot ideal_point) before it became the point's card, and records name it.
TOLD_BY_NAME = ("ideal_point",)


def robot_schema() -> dict:
    """The ``mapnav.robot/1`` JSON schema, read from the package (``importlib.resources``)."""
    from importlib.resources import files
    return json.loads(files("mapnav_runner").joinpath(ROBOT_SCHEMA_FILE).read_text())


class RobotRefused(ValueError):
    """A robot that cannot be told or executed: a short ``code``, the ``problem`` and the ``fix``."""

    def __init__(self, code: str, problem: str, fix: str):
        self.code, self.problem, self.fix = code, problem, fix
        super().__init__(f"{code}: {problem}. Fix: {fix}")


def robots() -> List[str]:
    """Every robot: each body here (it can execute), and each card no body uses (it can only be told)."""
    from mapnav_toolkit.robot_card import card_ids
    return sorted(set(bodies()) | (set(card_ids()) - set(BODY_CARDS.values())) | (set(card_ids()) & set(TOLD_BY_NAME)))


def robot_record(robot: str) -> dict:
    """One robot as ``mapnav.robot/1``, in three parts: ``sim``, what runs (the body, its backend names and its
    execution rung; null for a robot that is only a card), ``limits``, what the body probe measured or the body
    declares (``method_files``; null for a card-only robot), and ``card``, what the model may be told (id and
    sha256)."""
    from mapnav_eval.sim import bodies as harness_bodies
    from mapnav_eval.sim import execution
    from mapnav_toolkit.robot_card import card_path, load_card
    if robot not in robots():
        raise RobotRefused("ROBOT-UNKNOWN", f"no robot {robot!r}", f"name one of {robots()}")
    card_id = BODY_CARDS.get(robot, robot if robot not in bodies() else None)
    card = None if card_id is None else load_card(card_path(card_id))
    sim = limits = None
    if robot in bodies():
        spec = harness_bodies.get(robot)
        rung = execution.for_body(robot)
        files = method_files(robot)
        sim = {"body": robot, "backend_names": dict(spec.backend_names), "label": spec.label,
               "execution_rung": None if rung is None else rung.id}
        limits = {"geometry": files["geometry"], "capability": files["capability"],
                  "derived_from": files["derived_from"]}
    return {"schema": ROBOT_SCHEMA, "robot": robot, "sim": sim, "limits": limits,
            "card": None if card is None else {"id": card.id, "sha256": card.sha256}}


def run_robots(told: Optional[str], executed: str) -> dict:
    """The robots of one run: ``executed`` runs it, ``told`` is the one its method may be told about (default: the
    executed one). Both enter the row identity (``mapnav_eval.score.run_identity``, report.json ``robots``); a run
    that tells one robot and executes another is a named ablation, never an accident."""
    told = told or executed
    for name in (told, executed):
        robot_record(name)                       # ROBOT-UNKNOWN
    if robot_record(executed)["sim"] is None:
        raise RobotRefused("ROBOT-NOT-EXECUTABLE", f"robot {executed!r} is a card only: nothing runs it",
                           f"execute one of {bodies()} and tell {executed!r}")
    return {"told": told, "executed": executed}


def describe() -> dict:
    from mapnav_toolkit.robot_card import card_ids
    return {"bodies": {b: {"summary": body_doc(b)["summary"], **method_files(b)} for b in bodies()},
            "cards": list(card_ids()), "robots": {r: robot_record(r) for r in robots()},
            "shadowed_records": {b: str(p) for b, p in shadowed().items()}}


def told_card(executed: str, told: Optional[str] = None) -> Optional[dict]:
    """The card a method is told about: the card of the ``told`` robot (``robot_record``; default: the ``executed``
    body's, ``BODY_CARDS``). Returns {id, sha256, path, told, executed, body_card}, or None when the told robot is the
    executed body and it has no card (told none); a told robot other than the executed one is a named ablation
    (``run_robots``). ``RobotRefused`` for a told robot that is unknown (ROBOT-UNKNOWN) or, named other than the
    executed body, has no card (ROBOT-NO-CARD)."""
    from mapnav_toolkit.robot_card import CardError, card_path, load_card
    told = told or executed
    card = robot_record(told)["card"]                     # ROBOT-UNKNOWN
    if card is None and told == executed:
        return None
    if card is None:
        with_card = [r for r in robots() if robot_record(r)["card"] is not None]
        raise RobotRefused("ROBOT-NO-CARD", f"robot {told!r} has no card to tell", f"tell one of {with_card}")
    try:
        path = card_path(card["id"])
        loaded = load_card(path)
    except (OSError, CardError) as exc:
        raise ValueError(f"robot card {card['id']!r}: {exc}") from None
    return {"id": loaded.id, "sha256": loaded.sha256, "path": str(path), "told": told, "executed": executed,
            "body_card": BODY_CARDS.get(executed)}
