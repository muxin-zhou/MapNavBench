"""What a simulator backend guarantees, as flags, and the refusal of a run that needs a flag its backend lacks.

Code asks a backend's ``Capabilities`` instead of inferring an ability from a code path, so a run that needs, say,
deterministic replay or world events is refused before anything starts, never quietly run with a weaker check.
A flag is set only where a test measures it (``tests/test_replay_contract.py``); a new backend starts with every
flag off (``Capabilities()``), the strict default. One named exemption (``CLAIMED_UNMEASURED``): ``world_stages`` on
isaac51 (P26 part B), whose path is proven offline on a fixture stage and whose GPU measurement waits for the owner's
go; ``test_replay_contract`` lists it as claimed and unmeasured, so a second such claim fails the suite. A flag that
only a GPU can measure is claimed by its measurement's record (``MEASURED_ON_GPU``), entered once the measurement is
made and passed, never before: today isaac51's ``world_doors`` (ctr's doors worlds on desktop1, 2026-11-23);
``world_barriers`` waits for its own (a world's slabs, ``sim.barriers``), and until then a world with barriers is
refused on every backend.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Dict, FrozenSet, Iterable, Mapping, Tuple


class SimRefusal(ValueError):
    """A refused simulator request: a short ``code``, the ``problem`` and the ``fix``, found before any backend
    starts."""

    def __init__(self, code: str, problem: str, fix: str):
        self.code, self.problem, self.fix = code, problem, fix
        super().__init__(f"{code}: {problem}. Fix: {fix}")


MISSING_CAPABILITY = "SIM-CAPABILITY"


# (backend, flag) claimed without a GPU measurement, each with its reason (the module docstring's one exemption)
CLAIMED_UNMEASURED = {("isaac51", "world_stages"): "a stage rung is the backend's own --area-manifest, opened and "
                                                    "hashed at load; proven offline (eval/tests/test_world_stages.py), "
                                                    "the GPU smoke run pending the owner's go (docs/KNOWN_GAPS.md)"}
# (backend, flag) claimed by a measurement made on a GPU, outside the offline suite, each with its record (when, where,
# what it showed, its run folder): an entry is added once that measurement passed, and the backend's flag follows it
# (``sim.backends``).
MEASURED_ON_GPU: Dict[Tuple[str, str], str] = {
    ("isaac51", "world_doors"):
        "2026-11-23 03:30-03:57Z, desktop1 (RTX 4090), Isaac Sim 5.1, map2world rq3-pilot at 2adb7706, capsule "
        "body, true-pose scripted walks, no model call: ctr's W0 doors world (its doors open) and its "
        "closure world 0103 (one door shut), each served with the server "
        "arguments of a placement run in it. W0: 2.5 m before the door the front "
        "camera shows the open doorway and the room beyond, and a walk along P*(W0) passed it, ending 0.18 m "
        "from its end 2.5 m past the door. W_c: the front camera shows the shut leaf; walks from either side "
        "stopped at it, blocked, 2.55 m and 2.73 m short of their ends; the door policy asked at the leaf "
        "opened nothing (why: no_geometry, the root layer in memory holding a /physicsScene spec its file "
        "does not) and the next walk stayed blocked. Placement runs, in "
        "<local_verification_workspace>/rq3_build/experiments/runs/mip_nav: "
        "area_bimctrF1-L1-dev-0001-r0-20261123T033059Z (W0) and area_bimctrF1-L1-dev-0001-r0-20261123T033641Z "
        "(W_c); the check's record: <local_verification_workspace>/rq3_build/look/doors_gpu "
        "(doors_check.json, doors_at_door.json).",
    ("isaac51", "world_barriers"):
        "2026-11-23 10:27-10:46Z, desktop1 (RTX 4090), Isaac Sim 5.1, map2world rq3-slab at 0e136a6c (the "
        "self-check's fix 18ea2ea9), capsule body, true-pose scripted walks, no model call: N02's W0 and its six "
        "closure worlds (data/mapladder/worlds/mlN02/closure_trips/, rq3-slab 3d425fec: slabs 2.9 to 7.9 m long, "
        "0.2 m thick, 2.5 m tall), each served with the server arguments of a placement run in W0 and the world "
        "file (the stage loaded in 19 to 34 s). Every slab was authored at load and passed the carrier's "
        "self-check (an overlap on each face; a sphere swept at each face met it at 0.25 m, both sides). W0: 2.5 "
        "m before each chord the front camera's depth at the image's middle read 5.6 to 12.8 m, and a walk along "
        "P*(W0) passed each of the six places, ending within 0.07 m of its end. W_c: from the same views the "
        "depth read 2.1 to 2.9 m (the slab across the walkway); walks from either side stopped at it, blocked, "
        "0.159 to 0.162 m from its face (12 of 12). Ten trips: P*(W0) in W0 arrived for 9 (one refused an "
        "excessive drop of 0.35 m away from any slab), P*(W0) in W_c stopped at the slab for those 9, P*(W_c) "
        "arrived for 7 (three refused under a low ceiling by a cup's collider away from any slab: "
        "docs/KNOWN_GAPS.md). Placement run (W0): "
        "<local_verification_workspace>/rq3_slab/experiments/runs/mip_nav/area_mlN02-L1-dev-0006-r0-20261123T100355Z; "
        "the check's record: <local_verification_workspace>/rq3_slab/gpu/check6 (check.json per world, "
        "summary.json, frames).",
}


@dataclass(frozen=True)
class Capabilities:
    """The flags of one backend. Booleans default to False and ``sensor_kinds`` to none: the strict default.

    - ``deterministic_replay``: the same actions on the same backend give the same trajectory (replay contract L0);
    - ``warm_reset``: ``reset`` returns the backend to a state that gives the same record as a fresh process;
    - ``followers``: the follower calls (``follow_path``, ``follower_info``) are served;
    - ``sensor_kinds``: the kinds of data its sensors render (``rgb``, ``depth``, ...);
    - ``restores_velocities``: ``exact_state``/``load_exact_state`` put back the full dynamic state, so a restored
      state plus one step matches the record (replay contract L1);
    - ``world_events``: it applies a world rung's layers and events (``sim.world``);
    - ``world_stages``: it loads a world rung's whole stage (P26 part B: ``sim.world.StagePin``) as its own, from the
      run's ``--area-manifest``, and reports that stage's identity in ``loaded_identity``;
    - ``world_doors``: it applies a world rung's door states (``sim.world.WorldDoors``): its open doors opened at
      every reset through the backend's door opener, its shut doors never opened, no door policy changing either
      (``sim.doors.DoorSlot``);
    - ``world_barriers``: it stands a world rung's barriers (``sim.world.WorldBarriers``): each slab authored at load
      as a solid its body cannot pass, from either side, and its cameras see (``sim.barriers``)."""
    deterministic_replay: bool = False
    warm_reset: bool = False
    followers: bool = False
    sensor_kinds: FrozenSet[str] = frozenset()
    restores_velocities: bool = False
    world_events: bool = False
    world_stages: bool = False
    world_doors: bool = False
    world_barriers: bool = False

    def as_dict(self) -> dict:
        out = {f.name: getattr(self, f.name) for f in fields(self)}
        out["sensor_kinds"] = sorted(self.sensor_kinds)
        return out

    def meet(self, other: "Capabilities") -> "Capabilities":
        """The flags both hold: what a body keeps of its backend's flags (``BackendSpec.body_limits``)."""
        out = {f.name: getattr(self, f.name) and getattr(other, f.name) for f in fields(self)}
        out["sensor_kinds"] = self.sensor_kinds & other.sensor_kinds
        return Capabilities(**out)

    def lacking(self, needs: Mapping[str, object]) -> list:
        """The needed flags this backend lacks: ``needs`` maps a flag to True, or ``sensor_kinds`` to the kinds."""
        out = []
        for name, want in needs.items():
            if name not in FLAG_NAMES:
                raise KeyError(f"{name!r} is not a backend capability (capabilities: {sorted(FLAG_NAMES)})")
            if name == "sensor_kinds":
                missing = sorted(set(_kinds(want)) - self.sensor_kinds)
                if missing:
                    out.append(f"sensor_kinds {missing}")
            elif want and not getattr(self, name):
                out.append(name)
        return out


FLAG_NAMES = frozenset(f.name for f in fields(Capabilities))


def _kinds(value) -> Iterable[str]:
    return (value,) if isinstance(value, str) else tuple(value)


def require(backend: str, caps: Capabilities, needs: Mapping[str, object], *, why: str) -> None:
    """Refuse (``SimRefusal`` ``SIM-CAPABILITY``) when ``caps`` lacks a flag of ``needs``; ``why`` says what needs it."""
    lacking = caps.lacking(needs)
    if lacking:
        raise SimRefusal(MISSING_CAPABILITY, f"{why} needs {', '.join(lacking)}, which backend {backend!r} lacks",
                         "run it on a backend that declares the flag (sim.backends), or drop what needs it")


__all__ = ["CLAIMED_UNMEASURED", "Capabilities", "FLAG_NAMES", "MEASURED_ON_GPU", "MISSING_CAPABILITY", "SimRefusal",
           "require"]
