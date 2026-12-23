"""Capsule bodies: the point carrier's motion core (O73) in a robot's shape (owner decisions D and C phase 1, fw-26).

- ``capsule`` is O73's body under its own name: ``point-carrier.json`` unchanged, the same parameters, code and
  behaviour as every ``point`` run before fw-26, with backend names of its own (``isaac_capsule``, ``cpu_capsule``), so
  its records never pair or pool with the earlier point's (O61). It is the default run body and the traversability
  rung (E1, ``sim.execution``).
- ``capsule_<shape>`` (go2, spot, anymal_c, humanoid_g1) runs the same motion core with the parameters
  ``capsule_params`` maps from one robot shape of the BIM corpus (``bodies/shapes.json``: the corpus's
  ``tools/robots.json`` at revision a1fb815b, its sha256 recorded; untrusted numbers, P26 principle T). The small
  wheeled robots (jackal, jetbot, nova_carter) are left out: the corpus's heights are quantised at 5 cm vertically, so
  their step judgments are dropped for now (owner, 2026-11-09).

The rule (``RULE``), one for every shape; every parameter it does not name is the template's (``point-carrier.json``):

- ``radius_m`` = max(width / 2, height / 4). Half the width: the capsule passes a door or gap the robot passes going
  straight. The motion core's three spheres cover a body no taller than 4 x radius (``CarrierParams``), so a robot
  taller than twice its width gets a wider capsule (humanoid_g1: 0.33 m, not 0.225 m), which refuses gaps it would
  pass; the length is not modelled (a round body turns in place where a long robot could not; the corpus's own
  traversability does the same).
- ``height_m`` = max(height, 2 x radius): the robot's full height (sensors included); a robot lower than its width
  (none of phase 1's four) gets a capsule as tall as it is wide, which refuses ceilings it would pass under.
  So the capsule is never narrower or lower than the robot: where it errs, it refuses, it never passes where the robot
  could not by its width or height.
- ``max_step_down_m`` = step; ``max_step_up_m`` = step + the template's lift margin (``point-carrier.json``'s 0.35 m
  up over 0.345 m down): O73's pair, so one number, the robot's step, decides a step both ways.
- ``max_slope_deg`` = the shape's slope.
- ``base_height_m`` (where the cameras hang): the template's, the shared rig's camera height (O4: every method in one
  table shares one rig), not the robot's eye height; a shape lower than it is refused.
- the clearance, slide, sample spacing, response and speeds: the template's (the shared executor commands the speeds).
- not mapped, recorded in each config: ``length_m`` (above), ``stairs`` and ``max_stair_slope_deg`` (a flight is
  risers and treads to the motion core: it climbs any flight whose risers are within its step, however steep),
  ``max_rough_m`` (no roughness model) and ``class``.

Refused (``ShapeRefused``): a shape that is not a ground robot, lacks a field the rule reads, holds a field that is
not a positive finite number, a slope outside 0-90 degrees, or a height under the cameras'.

Each shaped capsule's carrier configuration and method-side record are framework records, written by this module
into ``bodies/<body>/`` (``carrier.json``, ``body.json``; not ``data/robots``, which is the colleague's):

    python -m mapnav_eval.sim.carrier.capsules            write them
    python -m mapnav_eval.sim.carrier.capsules --check    list what differs (exit 1), write nothing
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Tuple

from .carrier import LABEL, CarrierParams
from .config import CONFIG_SCHEMA, DEFAULT_CONFIG
from ...paths import resource

RULE = "capsule_from_shape/1"
BODIES_DIR = resource(__package__, "bodies")
SHAPES_FILE = BODIES_DIR / "shapes.json"
SHAPES_SCHEMA = "mapnav.robot_shapes/1"
DEFAULT_BODY = "capsule"                    # O73's body, point-carrier.json unchanged
PREFIX = "capsule_"                         # a shaped capsule's body name: capsule_<shape>
RULE_FIELDS = ("width_m", "height_m", "step_m", "max_slope_deg")
UNMAPPED_FIELDS = ("length_m", "stairs", "max_stair_slope_deg", "max_rough_m", "class")
TEMPLATE_FIELDS = ("base_height_m", "clearance_m", "slide_limit_deg", "sample_spacing_m", "velocity_tau_s",
                   "max_speed_m_s", "max_yaw_rate_rad_s")
DIGITS = 6                                  # parameters are rounded to the micrometre (no float noise in a record)
CONFIG_NAME, RECORD_NAME = "carrier.json", "body.json"


class ShapeRefused(ValueError):
    """A robot shape the rule cannot map."""


def body_name(shape: str) -> str:
    return PREFIX + shape


def backend_names(body: str) -> Dict[str, str]:
    """A carrier body's backend names, from its name: ``isaac_<body>`` and ``cpu_<body>``."""
    return {"isaac": f"isaac_{body}", "kinematic": f"cpu_{body}"}


def read_shapes(path: Path = SHAPES_FILE) -> dict:
    doc = json.loads(Path(path).read_text())
    if doc.get("schema") != SHAPES_SCHEMA or not isinstance(doc.get("shapes"), dict):
        raise ValueError(f"{path}: not a {SHAPES_SCHEMA} file")
    return doc


def shaped_bodies() -> Tuple[str, ...]:
    """The shaped capsules' body names, in the order of ``bodies/shapes.json``."""
    return tuple(body_name(s) for s in read_shapes()["shapes"])


def template() -> CarrierParams:
    """The template: ``point-carrier.json``'s parameters (the capsule's)."""
    return CarrierParams.from_dict(json.loads(Path(DEFAULT_CONFIG).read_text())["params"])


def _number(shape: Mapping, key: str, name: str) -> float:
    value = shape.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ShapeRefused(f"shape {name!r}: {key} must be a positive finite number, not {value!r}")
    return float(value)


def capsule_params(name: str, shape: Mapping, base: Optional[CarrierParams] = None) -> CarrierParams:
    """The carrier parameters the rule maps from one shape (``base``: the template, default ``template()``)."""
    base = template() if base is None else base
    if shape.get("type") != "ground":
        raise ShapeRefused(f"shape {name!r}: type {shape.get('type')!r} is not a ground robot (floor navigation only)")
    missing = [k for k in RULE_FIELDS if k not in shape]
    if missing:
        raise ShapeRefused(f"shape {name!r}: lacks {missing}, which the rule reads")
    width, height, step, slope = (_number(shape, k, name) for k in RULE_FIELDS)
    if not slope < 90.0:
        raise ShapeRefused(f"shape {name!r}: max_slope_deg {slope} is not under 90 degrees")
    radius = round(max(width / 2.0, height / 4.0), DIGITS)
    tall = round(max(height, 2.0 * radius), DIGITS)
    if not base.base_height_m < height:                       # the robot's own height, not the capsule's
        raise ShapeRefused(f"shape {name!r}: height {height} m is not over the cameras' {base.base_height_m} m (the "
                           "shared rig's camera height)")
    margin = base.max_step_up_m - base.max_step_down_m
    source = (f"{RULE} from the BIM corpus shape {name!r} (width {width:g} m, height {height:g} m, step {step:g} m, "
              f"slope {slope:g} degrees; tools/robots.json at a1fb815b, untrusted numbers): radius max(width/2, "
              f"height/4), height max(height, 2 x radius), step down the step and step up the step plus "
              f"point-carrier.json's lift margin, slope the shape's; camera height, clearance, slide, spacing, "
              f"response and speeds point-carrier.json's (mapnav_eval.sim.carrier.capsules)")
    values = {k: getattr(base, k) for k in TEMPLATE_FIELDS}
    return CarrierParams(radius_m=radius, height_m=tall, max_step_up_m=round(step + margin, DIGITS),
                         max_step_down_m=round(step, DIGITS), max_slope_deg=float(slope), source=source, **values)


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def carrier_config(name: str, shapes: dict) -> dict:
    """The ``mapnav_harness.carrier/1`` configuration of ``capsule_<name>``."""
    shape = shapes["shapes"][name]
    params = capsule_params(name, shape)
    return {"schema": CONFIG_SCHEMA, "label": LABEL, "params": params.as_dict(), "params_sha256": params.sha256(),
            "provenance": {"rule": RULE, "shape": name, "shape_fields": dict(shape),
                           "not_mapped": [k for k in UNMAPPED_FIELDS if k in shape],
                           "shapes_file": "../shapes.json", "corpus": dict(shapes["source"]),
                           "template": "../../point-carrier.json", "template_params_sha256": template().sha256(),
                           "robot_model": "capsule"}}


def body_record(name: str, foot: Mapping) -> dict:
    """The ``mapnav.body/1`` record of ``capsule_<name>`` (``foot``: the capsule's declared foot length)."""
    return {"schema": "mapnav.body/1", "body": body_name(name),
            "summary": (f"the capsule in the BIM corpus's {name} shape ({RULE}, mapnav_eval.sim.carrier.capsules): "
                        "O73's motion core, no robot in the simulator, an upright capsule with its cameras on its axis "
                        "at the shared rig's height; it walks ramps, kerbs and stairs within its step and slope and "
                        "stops only at solids, gaps and drops, and a refused move ends its walk; it declares no step "
                        "limits to the method (O67)"),
            "kind": "carrier", "carrier_config": CONFIG_NAME, "rig": "centre", "look_ahead": False,
            "declared": {"foot_length_m": {"value": foot["value"], "source": (
                "the capsule's (bodies/capsule/body.json): the corpus shape names no foot, and the method's geometry "
                "needs one; " + foot["source"])}}}


def _text(doc: dict) -> str:
    return json.dumps(doc, indent=2) + "\n"


def expected_files() -> Dict[Path, str]:
    """{path: text} of every shaped capsule's files under ``bodies/``."""
    shapes = read_shapes()
    foot = json.loads((BODIES_DIR / DEFAULT_BODY / RECORD_NAME).read_text())["declared"]["foot_length_m"]
    out = {}
    for name in shapes["shapes"]:
        folder = BODIES_DIR / body_name(name)
        out[folder / CONFIG_NAME] = _text(carrier_config(name, shapes))
        out[folder / RECORD_NAME] = _text(body_record(name, foot))
    return out


def differing() -> List[Path]:
    """The shaped capsules' files that are missing or differ from what the rule writes."""
    return [p for p, text in expected_files().items() if not p.is_file() or p.read_text() != text]


def write() -> List[Path]:
    written = []
    for path, text in expected_files().items():
        if not path.is_file() or path.read_text() != text:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
            written.append(path)
    return written


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m mapnav_eval.sim.carrier.capsules",
                                 description="write (or --check) the shaped capsules' carrier configs and records")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    paths = differing() if a.check else write()
    for p in paths:
        print(("differs: " if a.check else "wrote: ") + str(p))
    return 1 if a.check and paths else 0


if __name__ == "__main__":
    raise SystemExit(main())

__all__ = ["BODIES_DIR", "DEFAULT_BODY", "RULE", "SHAPES_FILE", "ShapeRefused", "backend_names", "body_name",
           "body_record", "capsule_params", "carrier_config", "differing", "expected_files", "read_shapes",
           "shaped_bodies", "template", "write"]
