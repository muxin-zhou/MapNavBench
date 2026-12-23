"""A run's walk cap from its episode row (clean round W2 Q4, ``run_config.row_walk_cap``): a row that records its trip's
drawn route R (``walk_budget.route_m``) gets max(2 L*, L* + 100 m, 1.5 R) under ``WALK_CAP_ROUTE_RULE``, a row without
it the old rule; every rule a row gives is one a run config accepts, in W0 and in a closure world; and a run config is
made from a drawn row of each area: the fixture's, and with a profile of the six test areas' stores at hand
(``MAPNAV_STAGE1_PROFILE``, read only) one real row of each, for setting U, oracle-pose and no map. Every caller of a
row's walk cap takes it from ``row_walk_cap``."""
import os
import re
from pathlib import Path

import pytest

from mapnav_eval.run_config import (COMPARISON_CAPS, WALK_CAP_ROUTE_RULE, WALK_CAP_ROUTE_WORLD_RULE, WALK_CAP_RULE,
                                    WALK_CAP_RULES, WALK_CAP_WORLD_RULE, RunConfig, row_walk_cap, walk_cap_m)
from mapnav_runner import areas, episode, machine as machine_mod, truth

TEST_AREAS = ("mlBUDAPEST1", "mlI13", "mlT1", "mlD", "mlI24", "mlI36")
SETTINGS = ("U", "oracle-pose")


def run_config_of(row, setting, purpose="comparison"):
    """The run config the runner makes of ``row``'s caps (``episode.run_caps``'s table and rule) for ``setting``."""
    cap, rule = row_walk_cap(row)
    return RunConfig(**{**COMPARISON_CAPS, "max_walk_m": cap}, walk_cap_rule=rule, method="mip_nav", setting=setting,
                     purpose=purpose, area_rule_sha256="a" * 64, success_radius_m=1.0)


def test_a_rows_drawn_route_sets_its_walk_cap_and_rule():
    row = {"ref_length_m": 40.0}
    assert row_walk_cap(row) == (140.0, WALK_CAP_RULE)
    assert row_walk_cap({**row, "walk_budget": {"route_m": 150.0}}) == (225.0, WALK_CAP_ROUTE_RULE)
    assert row_walk_cap({**row, "walk_budget": {"route_m": 60.0}}) == (140.0, WALK_CAP_ROUTE_RULE)   # R not binding
    assert row_walk_cap({**row, "walk_budget": {"route_m": None}}) == (140.0, WALK_CAP_RULE)
    assert row_walk_cap({**row, "walk_budget": {"route_m": 150.0}}, 90.0) == (225.0, WALK_CAP_ROUTE_WORLD_RULE)
    assert row_walk_cap(row, 90.0) == (190.0, WALK_CAP_WORLD_RULE)
    for r in ({**row, "walk_budget": {"route_m": 150.0}}, row):
        for world in (None, 90.0):
            cap, rule = row_walk_cap(r, world)
            assert rule in WALK_CAP_RULES
            RunConfig(**{**COMPARISON_CAPS, "max_walk_m": cap}, walk_cap_rule=rule, method="mip_nav",
                      area_rule_sha256="a" * 64)


@pytest.mark.parametrize("setting", SETTINGS)
def test_a_run_of_a_row_with_its_drawn_route_is_resolved_and_its_config_accepted(monkeypatch, setting):
    """The runner's own path (``episode.make_spec``, ``episode.run_config``) on a drawn row that records R: the walk
    cap is max(2 L*, L* + 100 m, 1.5 R) and the run config the simulator gets accepts its rule (a run config refused
    every run of the six test areas at its start before this, Gemini's finding)."""
    m = machine_mod.Machine()
    real = truth.episode
    base = real("area_C-L2-dev-0029")
    row = {**base, "walk_budget": {"route_m": 3.0 * base["ref_length_m"], "route_by_level_m": {}, "rule": "test"}}
    monkeypatch.setattr(truth, "episode", lambda eid: row if eid == "area_C-L2-dev-0029" else real(eid))
    spec = episode.make_spec("mip_nav", "area_C-L2-dev-0029", m, setting=setting, purpose="diagnostic")
    want = walk_cap_m(base["ref_length_m"], row["walk_budget"]["route_m"])
    assert (spec.caps["max_walk_m"], spec.walk_cap_rule) == (want, WALK_CAP_ROUTE_RULE)
    rc = episode.run_config(spec, truth.files("C")["area_frame"])
    assert (rc.max_walk_m, rc.walk_cap_rule) == (want, WALK_CAP_ROUTE_RULE)


def test_every_caller_of_a_rows_walk_cap_takes_it_from_row_walk_cap():
    """No module of the runner computes a row's walk cap from its frozen length alone any more."""
    src = Path(episode.__file__).parent
    calls = {p.name: re.findall(r"walk_cap_m\(([^)]*)\)", p.read_text()) for p in sorted(src.glob("*.py"))}
    row_length = {name: [c for c in found if "ref_length_m" in c and "row" in c] for name, found in calls.items()}
    assert {name: c for name, c in row_length.items() if c} == {}


@pytest.mark.skipif(not os.environ.get("MAPNAV_STAGE1_PROFILE"),
                    reason="needs a machine profile whose two area stores hold the six areas (MAPNAV_STAGE1_PROFILE)")
@pytest.mark.parametrize("area", TEST_AREAS)
def test_one_real_drawn_row_per_area_makes_a_run_config(area):
    """One real row of each test area (its first slot's L1 row; read only, nothing of it printed: a test area's are
    sealed, O24): its run config for setting U and for oracle-pose is accepted, its walk cap the row's own (with R where
    it records one). A no-map run is a run of the same L1 row (its map blank): the same caps and rule."""
    m = machine_mod.load(os.environ["MAPNAV_STAGE1_PROFILE"])
    rows = areas.read_rows(area, m)
    row = min((r for r in rows if r["map_level"] == "L1"), key=lambda r: r["slot"])
    cap, rule = row_walk_cap(row)
    assert rule == (WALK_CAP_ROUTE_RULE if (row.get("walk_budget") or {}).get("route_m") else WALK_CAP_RULE)
    for setting in SETTINGS:
        rc = run_config_of(row, setting)
        assert (rc.max_walk_m, rc.walk_cap_rule) == (cap, rule), area
