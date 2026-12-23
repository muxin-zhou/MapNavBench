"""The run config: what a run may receive and how it is run, and the benchmark cap table. The simulator server
validates it (``--run-config``) and records it whole in the full run record (``run_full.json``, eval side) and in
every run.json with its walk cap and its evaluation fields withheld (``RunConfig.method_visible``);
the oracle channel it names lives in ``mapnav_eval.sim.oracle``.

Settings: "U" (the start is unknown: no oracle channel), "K" (the start pose on the map is given at t = 0: the
``start_pose`` channel), and labelled oracle rows "oracle-<what>", the only ones that may name the other channels:
``heading`` (the true map heading now), ``route`` (a route as text from the eval side), ``pose`` (the true pose now,
with the nearest topology node), ``goal`` and ``map`` (eval-side data handed to the source).
"""
from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Optional, Tuple

SETTING_RE = re.compile(r"^(U|K|oracle-[a-z0-9_-]+)$")
ORACLE_CHANNELS = ("start_pose", "heading", "pose", "map", "route", "goal")
PURPOSES = ("comparison", "diagnostic", "real_robot")
SPLITS = ("dev", "test")
# THE benchmark cap table: the four caps every harness runs under in a comparison run (the runner fills a run's caps
# from it, ``table_caps``, unless the run gives others, ``./mapnav run --caps JSON``, whose rows then never pair with
# the table's: ``run_rules.episode_caps`` and ``run_rules.walk_cap_rule`` are part of the pairing key, as is what the
# walk cap counts, ``run_rules.walk_cap_counts``: ``WALK_CAP_COUNTS``). Three caps are
# fixed; the walk cap is the episode's own (the owner decision O31, 2026-10-27, in place of R5's 700 m), L* the length
# frozen in its episode row (``ref_length_m``, the length SPL divides by, R8; ``walk_cap_m``). Every number is the
# owner decision O42, 2026-10-28: "600calls, 1h, $5. max(2 L*, L* + 100 m)." (in place of R5's 3 h, 832 model calls
# and $10 per run, and O31's max(3 L*, L* + 100 m); the reasons: docs/DECISIONS.md). The sources:
# - max_wall_s 5400 (1.5 h): O42's 1 h, raised by fw-70 (19 Dec 2026, decided by the lead of the repair) with the
#   capture of fw-69: a capture that returns a picture now makes 32 renderer updates, 1.1 to 3.9 s more by site, and
#   that time is the simulator's, not the method's. With it, 15 of the discarded round's 1,601 runs would have passed
#   3600 s (4 did) and 1 passes 5400 s. The toolkit's ledger default (``mapnav_toolkit.runtime.BudgetLimits``, a hand
#   run's) restates it;
# - max_model_calls 600: O42, which BudgetLimits' default restates too; it counts every model call charged on a
#   harness's run ledger: the frontier calls and the decision-model calls (mapnav_agent.loop);
# - max_cost_usd 5.0: O42, the list-equivalent cost of the priced model calls of one run;
# - the walk cap: O42's max(2 L*, L* + 100 m), rounded to the millimetre so an episode has one value in every record
#   (a default pending the owner's review, docs/DECISIONS.md).
# No model is told the caps (O42). The simulator enforces max_walk_m, on the true path (``WALK_CAP_COUNTS``), and
# max_sim_time_s when a run sets it, and the method is never told the walk cap: under the table its value tells the
# episode's frozen length, which is truth
# (``RunConfig.method_visible``; the runner gives the method's --caps the walk cap null). The harness's ledger enforces
# the other three (mapnav_agent.config.Caps); the runner the wall limit (max_wall_s plus its margin) and, after the
# trip, the reported model calls and cost (report.json ``caps_check``). A run's records keep the caps and the rule it
# ran under (a run of mapnav_eval 0.10.0 or 0.11.0: R5's three caps and "max(3 L*, L* + 100 m)"); every reader takes
# them as they were written (none makes a RunConfig of a record), pairing compares them, and every run of one result
# row ran under one cap table (``cap_table``: the three fixed caps, the walk cap's rule and what it counts).
CAP_NAMES = ("max_wall_s", "max_walk_m", "max_model_calls", "max_cost_usd")
COMPARISON_CAPS = {"max_wall_s": 5400.0, "max_model_calls": 600, "max_cost_usd": 5.0}    # the three fixed caps
WALK_CAP_FACTOR, WALK_CAP_MARGIN_M = 2.0, 100.0       # an episode's walk cap: max(2 L*, L* + 100 m), owner decision O42
WALK_CAP_RULE = f"max({WALK_CAP_FACTOR:g} L*, L* + {WALK_CAP_MARGIN_M:g} m)"      # the rule as the run rules name it
# The trip's drawn route in the walk cap (clean round W2 Q4, decided by the lead of the repair: it changes O31 and O42): a row that
# records it (``walk_budget.route_m``) gets at least this factor times it; a row without keeps WALK_CAP_RULE
WALK_CAP_ROUTE = True
WALK_CAP_ROUTE_FACTOR = 1.5
WALK_CAP_ROUTE_RULE = f"max({WALK_CAP_FACTOR:g} L*, L* + {WALK_CAP_MARGIN_M:g} m, {WALK_CAP_ROUTE_FACTOR:g} R)"
# A closure trip's run in its closure world (RQ3, DECISIONS fw-57 and fw-62): the same rule of that world's own L* as
# the trip's closure record pins it (the runner's ``bim_closures.walk_cap``, ``mapladder_closures.walk_cap``), never
# the row's frozen length (W0's); its runs never pair with the table's.
WALK_CAP_WORLD_RULE = f"{WALK_CAP_RULE}, L* the closure world's own"
WALK_CAP_ROUTE_WORLD_RULE = f"{WALK_CAP_ROUTE_RULE}, L* the closure world's own"     # its row's R, as in W0
# the rules a new run's walk cap is set by (``row_walk_cap``: a row's, or a closure world's, with or without its R)
WALK_CAP_RULES = (WALK_CAP_RULE, WALK_CAP_WORLD_RULE, WALK_CAP_ROUTE_RULE, WALK_CAP_ROUTE_WORLD_RULE)
# What the walk cap counts, as the run rules name it: owner decision O68, 2026-10-31: the true path, the distance the
# true state moves on the ground plane since the reset, a rescue's jump left out (``score.episode.path_length``'s
# measure), not the odometer, which carries the seed's scale error. A record without it (mapnav_eval 0.14.0 or
# earlier) counted the odometer.
WALK_CAP_COUNTS = "true_path"
WITHHELD = "withheld"           # the walk cap's value in the method-visible run.json (RunConfig.method_visible)
# The run config's fields that are the evaluation's, withheld from the method-visible run.json whatever their value
# (``RunConfig.method_visible``, round 3 T20): ``row_label`` (the evaluation's name for the row's condition: an
# ablation, a weather condition and its catalogue), ``purpose`` and ``split`` (how the run is counted: a comparison
# or a diagnostic, a dev or a test episode), ``area_rule_sha256`` (the identity of the evaluation side's area frame),
# ``max_sim_time_s`` (the simulator's cap, which the method's --caps does not carry) and ``walk_cap_rule`` (the rule
# that sets the walk cap from the episode's frozen length). The rest is the method's own: its name, setting, oracle
# channels and memory mode, the episode isolation it meets, its rig, the three caps its --caps carries and the
# success radius it is told (O33).
EVALUATION_FIELDS = ("row_label", "purpose", "split", "area_rule_sha256", "max_sim_time_s", "walk_cap_rule")
# What a run's run rules record as its episode caps (``RunConfig.episode_caps``): the simulator's two and the rest of
# the benchmark caps; None: off.
EPISODE_CAP_NAMES = ("max_walk_m", "max_sim_time_s", "max_wall_s", "max_model_calls", "max_cost_usd")


def method_visible(run_config: Mapping) -> dict:
    """A run config's dict (``RunConfig.to_dict``) as the method may read it (``RunConfig.method_visible``)."""
    d = dict(run_config)
    if d.get("max_walk_m") is not None:
        d["max_walk_m"] = WITHHELD
    for name in EVALUATION_FIELDS:
        d[name] = WITHHELD
    return d


def walk_cap_m(ref_length_m, route_m=None) -> float:
    """An episode's walk cap (owner decisions O31 and O42): max(2 L*, L* + 100 m), L* the length frozen in its episode
    row (``ref_length_m``), rounded to the millimetre; with the trip's drawn route R (``route_m``, the row's
    ``walk_budget.route_m``: the longest walk along its maps' drawn ways, ``episode_draw.walk_budgets``) and the switch
    ``WALK_CAP_ROUTE`` on, also at least ``WALK_CAP_ROUTE_FACTOR`` R (clean round W2 Q4, decided by the lead of the repair: a map that
    leaves out the direct way must not make its own route longer than the budget). ValueError for a length that is not
    a positive number: such a row has no walk cap of the table."""
    length = ref_length_m
    if (isinstance(length, bool) or not isinstance(length, (int, float)) or not math.isfinite(length)
            or length <= 0):
        raise ValueError(f"the episode row's frozen length ref_length_m must be a positive number, not {length!r}")
    cap = max(WALK_CAP_FACTOR * length, length + WALK_CAP_MARGIN_M)
    if WALK_CAP_ROUTE and isinstance(route_m, (int, float)) and not isinstance(route_m, bool) \
            and math.isfinite(route_m) and route_m > 0:
        cap = max(cap, WALK_CAP_ROUTE_FACTOR * route_m)
    return round(cap, 3)


def row_route_m(row: Mapping) -> Optional[float]:
    """The trip's drawn route R its episode row records (``walk_budget.route_m``, ``episode_draw.walk_budgets``) when
    the switch ``WALK_CAP_ROUTE`` is on; None without one."""
    r = (row.get("walk_budget") or {}).get("route_m") if WALK_CAP_ROUTE else None
    ok = isinstance(r, (int, float)) and not isinstance(r, bool) and math.isfinite(r) and r > 0
    return float(r) if ok else None


def row_walk_cap(row: Mapping, world_length_m=None) -> Tuple[float, str]:
    """(the walk cap, its rule) of a run of an episode row: ``walk_cap_m`` of its frozen length L* and its drawn route
    R (``row_route_m``; the rule ``WALK_CAP_ROUTE_RULE`` with R, ``WALK_CAP_RULE`` without); of a closure world's own
    L* (``world_length_m``) with the row's R, the world's rules. The one place every caller takes a row's walk cap from
    (the runner's run, its route profile, the draw's summary, the area check, the closure worlds). ValueError for a
    length that is not a positive number."""
    route = row_route_m(row)
    if world_length_m is None:
        return walk_cap_m(row.get("ref_length_m"), route), (WALK_CAP_ROUTE_RULE if route else WALK_CAP_RULE)
    return walk_cap_m(world_length_m, route), (WALK_CAP_ROUTE_WORLD_RULE if route else WALK_CAP_WORLD_RULE)


def table_caps(ref_length_m, route_m=None) -> dict:
    """The cap table of an episode whose row froze ``ref_length_m``: its four caps (``CAP_NAMES``), the fixed
    ``COMPARISON_CAPS`` and its walk cap (``walk_cap_m``)."""
    walk = walk_cap_m(ref_length_m, route_m)
    return {name: walk if name == "max_walk_m" else COMPARISON_CAPS[name] for name in CAP_NAMES}


def cap_table(caps: Optional[Mapping], walk_cap_rule: Optional[str],
              walk_cap_counts: Optional[str] = WALK_CAP_COUNTS) -> dict:
    """The cap table a run ran under, as its records keep it: the values of the three fixed caps (``COMPARISON_CAPS``'
    names; a cap ``caps`` lacks is off, None), the rule its walk cap was set by (``walk_cap_rule``: this table's
    ``WALK_CAP_RULE``, an earlier table's, or None: a walk cap the run gave, or a run that recorded no rule) and what
    its walk cap counts (``walk_cap_counts``: a new run's ``WALK_CAP_COUNTS``, the default; a record passes what its
    run rules hold, None for one that names nothing: it counted the odometer). ``caps``:
    the run rules' ``episode_caps`` or a RunSpec's ``caps`` (config.json, report.json's ``config``). The walk cap's
    value is not in it: under one table it is each episode's own. Every run of a result row ran under one cap table
    (``mapnav_eval.score.check_record_row``); two tables are told apart by value (3600 and 3600.0 are one cap)."""
    caps = caps or {}
    return {**{name: caps.get(name) for name in COMPARISON_CAPS}, "walk_cap_rule": walk_cap_rule,
            "walk_cap_counts": walk_cap_counts}


def cap_table_words(table: Mapping) -> str:
    """A cap table (``cap_table``) in one line, for a refusal: each fixed cap by its name and value ("off": none) and
    the walk cap's rule ("none": a walk cap set by no rule) and what it counts."""
    def value(v):
        if v is None:
            return "off"
        return f"{v:g}" if isinstance(v, (int, float)) and not isinstance(v, bool) else repr(v)
    rule, counts = table.get("walk_cap_rule"), table.get("walk_cap_counts")
    return ", ".join([*(f"{name} {value(table.get(name))}" for name in COMPARISON_CAPS),
                      f"walk_cap_rule {'none' if rule is None else rule}",
                      f"walk_cap_counts {'not recorded (the odometer)' if counts is None else counts}"])


@dataclass(frozen=True)
class RunConfig:
    """What a run is allowed to receive and how it is run.

    - ``rig``: the method's cameras (``sim.rig``: the recorded rig document, ``Rig.as_dict``; None: the default rig,
      today's four cameras). Any declared rig in any run, a comparison run included (owner request 2026-10-22,
      superseding the one 4-camera rig of 2026-10-13): every method in one result table shares one rig, so the
      rig's identity (``rig_sha256``) joins the row identity and the run rules pairing compares. The simulator builds
      exactly this rig (the server refuses a ``--config`` file whose rig is another).
    - ``purpose``: "comparison" (every run a comparison table reports), "diagnostic" or "real_robot".
    - ``episode_isolation`` "process" has one value: a fresh simulator PROCESS per episode (owner decision Q13; the
      re-spawn in the loaded stage that it allowed for dev runs is gone).
    - ``oracle_channels``: empty by default. U names none; K names start_pose; the other channels belong to labelled
      oracle rows (setting "oracle-<what>").
    - ``area_rule_sha256``: a comparison run REQUIRES the out-of-area rule; this is its identity (the eval-side frame
      file + margin, ``provenance.area_rule_identity``). The server refuses a comparison run without the matching
      frame. The hash reveals nothing of the boundary.
    - ``max_walk_m`` / ``max_sim_time_s``: per-episode caps the SIMULATOR enforces on the eval side, the same code for
      every harness: the true path (owner decision O68, ``WALK_CAP_COUNTS``) and simulated time since the reset.
      Reaching one ends the episode with end reason "budget:walk_m" / "budget:sim_time", a scored outcome. None: off. The method is never
      told the walk cap (``method_visible``).
    - ``max_wall_s``, ``max_model_calls``, ``max_cost_usd``: with ``max_walk_m``, the benchmark caps (``CAP_NAMES``,
      ``table_caps``) the harness runs under (the runner hands them to it, the walk cap null: ``--caps``) and the
      runner checks; a comparison run REQUIRES all four (the runner fills them from its episode's ``table_caps``).
      None: off (diagnostic only).
    - ``walk_cap_rule``: the rule ``max_walk_m`` was set by, ``WALK_CAP_RULE`` (the cap table's, from the episode's
      frozen length), ``WALK_CAP_WORLD_RULE`` (a closure trip's run in its closure world: the cap table's rule of that
      world's own L*), or None (a walk cap the run gives, or none); the run rules record it beside the caps, so a walk
      cap a run gives never pairs with the table's, even at the same value. A run config is a new run's, so it takes
      no earlier table's rule; a record keeps its own (the cap table's text above).
    - ``success_radius_m``: the episode's headline success radius, which the method is told (owner decision O33): its
      area's headline zone in the scorer config (``mapnav_eval.score.success_zones``, O25; the runner resolves it and
      hands it to the method's ``--success-radius-m``). Unlike the walk cap it is kept in the method-visible form
      (``method_visible``). None: a run config that tells none (one made without the runner).
    """
    method: str
    setting: str = "U"
    oracle_channels: Tuple[str, ...] = ()
    row_label: Optional[str] = None
    memory_mode: str = "none"
    purpose: str = "comparison"
    split: str = "dev"
    episode_isolation: str = "process"
    rig: Optional[Mapping[str, Any]] = None
    area_rule_sha256: Optional[str] = None
    max_walk_m: Optional[float] = None
    max_sim_time_s: Optional[float] = None
    max_wall_s: Optional[float] = None
    max_model_calls: Optional[int] = None
    max_cost_usd: Optional[float] = None
    walk_cap_rule: Optional[str] = None
    success_radius_m: Optional[float] = None

    def __post_init__(self):
        if not SETTING_RE.match(self.setting):
            raise ValueError(f"bad setting {self.setting!r}")
        for name, val, ok in (("purpose", self.purpose, PURPOSES), ("split", self.split, SPLITS),
                              ("episode_isolation", self.episode_isolation, ("process",))):
            if val not in ok:
                raise ValueError(f"{name} must be one of {ok}, not {val!r}")
        from .sim.rig import default_rig, from_document          # the rig, checked and resolved (RigError: ValueError)
        rig = default_rig() if self.rig is None else from_document(self.rig, "run config")
        object.__setattr__(self, "rig", rig.as_dict())
        bad = set(self.oracle_channels) - set(ORACLE_CHANNELS)
        if bad:
            raise ValueError(f"unknown oracle channels {sorted(bad)}")
        if len(set(self.oracle_channels)) != len(self.oracle_channels):
            raise ValueError("duplicate oracle channel")
        if self.setting == "U" and self.oracle_channels:
            raise ValueError("a setting-U run may not name any oracle channel")
        if self.setting == "K" and "start_pose" not in self.oracle_channels:
            raise ValueError("setting K needs the 'start_pose' channel")
        if not self.setting.startswith("oracle-") and set(self.oracle_channels) - {"start_pose"}:
            raise ValueError("channels other than start_pose belong to labelled oracle rows (setting 'oracle-<what>')")
        if self.purpose == "comparison" and not re.fullmatch(r"[0-9a-f]{64}", str(self.area_rule_sha256 or "")):
            raise ValueError("a comparison run enforces the out-of-area rule (owner decision 2026-10-14): give its "
                             "area_rule_sha256 (mapnav_eval.provenance.area_rule_identity of the eval-side frame)")
        for name in ("max_walk_m", "max_sim_time_s", "max_wall_s", "max_cost_usd"):
            v = getattr(self, name)
            if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                                  or v <= 0):
                raise ValueError(f"{name} must be a positive number or None (off), not {v!r}")
        v = self.max_model_calls
        if v is not None and (isinstance(v, bool) or not isinstance(v, int) or v < 1):
            raise ValueError(f"max_model_calls must be a positive integer or None (off), not {v!r}")
        v = self.success_radius_m
        if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0):
            raise ValueError(f"success_radius_m must be a positive number or None (a run config that tells none), "
                             f"not {v!r}")
        if self.walk_cap_rule is not None and self.walk_cap_rule not in WALK_CAP_RULES:
            raise ValueError(f"walk_cap_rule must be {WALK_CAP_RULE!r} (the cap table's), {WALK_CAP_WORLD_RULE!r} (a "
                             f"closure world's own L*'s), {WALK_CAP_ROUTE_RULE!r} or {WALK_CAP_ROUTE_WORLD_RULE!r} "
                             f"(the same with the row's drawn route R) or None (a walk cap the run gives), not "
                             f"{self.walk_cap_rule!r}")
        if self.walk_cap_rule is not None and self.max_walk_m is None:
            raise ValueError("walk_cap_rule names the rule of a walk cap: give max_walk_m")
        if self.purpose == "comparison":
            unset = [name for name in CAP_NAMES if getattr(self, name) is None]
            if unset:
                raise ValueError(f"a comparison run runs under the benchmark caps: give {unset} "
                                 "(mapnav_eval.run_config.table_caps of its episode), or mark the run purpose "
                                 "'diagnostic'")

    def episode_caps(self) -> dict:
        """The run's episode caps, as its run rules record them (part of the pairing key): the simulator's two and the
        benchmark caps."""
        return {name: getattr(self, name) for name in EPISODE_CAP_NAMES}

    def method_visible(self) -> dict:
        """The run config as the method-visible run folder records it (run.json): ``to_dict`` with the walk cap's value
        ``WITHHELD`` when there is one, and every field of ``EVALUATION_FIELDS`` ``WITHHELD`` always (set or not, so
        its absence tells nothing either). Under the cap table the walk cap is a function of the episode's frozen
        length, truth the method never sees (owner decision O31; a default pending the owner's review). The success
        radius stays: the method is told it (O33). The full config is the evaluation side's (run_full.json, the
        truth dump's run rules, report.json)."""
        return method_visible(self.to_dict())

    @property
    def rig_sha256(self) -> str:
        """The run's rig identity (``sim.rig.rig_sha256``)."""
        return self.rig["rig_sha256"]

    def camera_rig(self):
        """The run's rig (``sim.rig.Rig``)."""
        from .sim.rig import from_document
        return from_document(self.rig, "run config")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["oracle_channels"] = list(self.oracle_channels)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "RunConfig":
        """The run config of the run it is given to (the server's ``--run-config``, written by the runner), checked as
        a new one: an unknown key is refused (TypeError), such as the camera_preset, views_mode and rig_bearings_deg
        of run configs before rigs were data, and so is an earlier cap table's walk cap rule (ValueError). A run's
        records are read as they were written, never through this class."""
        d = dict(d)
        d["oracle_channels"] = tuple(d.get("oracle_channels") or ())
        return cls(**d)
