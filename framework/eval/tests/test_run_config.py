"""The run config (``mapnav_eval.run_config.RunConfig``): the setting and its oracle channels, episode isolation (a
fresh simulator process per test episode), the out-of-area rule every comparison run names, and the per-episode caps
(validated here; the simulator enforces them: ``test_episode_caps.py``). CPU only (kinematic servers)."""
import json
import math
import re
import sys
from pathlib import Path

import pytest

from eval_support import AREA_RULE, CAPS, area_frame_file, small_rig
from mapnav_eval.run_config import (CAP_NAMES, COMPARISON_CAPS, EPISODE_CAP_NAMES, WALK_CAP_FACTOR, WALK_CAP_MARGIN_M,
                                    WALK_CAP_RULE, WITHHELD, RunConfig, table_caps, walk_cap_m)
from mapnav_eval.sim import EpisodeServers, SimError


def test_run_config_rules():
    RunConfig(**CAPS, area_rule_sha256=AREA_RULE, method="hm4")                     # U, no channel: the default
    with pytest.raises(ValueError):
        RunConfig(**CAPS, area_rule_sha256=AREA_RULE, method="hm4", setting="U", oracle_channels=("start_pose",))
    with pytest.raises(ValueError):
        RunConfig(**CAPS, area_rule_sha256=AREA_RULE, method="hm4", setting="K")
    RunConfig(**CAPS, area_rule_sha256=AREA_RULE, method="hm_lg", setting="K", oracle_channels=("start_pose",))
    RunConfig(**CAPS, area_rule_sha256=AREA_RULE, method="hm_rd", setting="oracle-heading",
              oracle_channels=("heading",), row_label="heading given")
    with pytest.raises(ValueError):
        RunConfig(**CAPS, area_rule_sha256=AREA_RULE, method="hm_rd", setting="oracle-x",
                  oracle_channels=("telepathy",))
    with pytest.raises(ValueError):
        RunConfig(**CAPS, area_rule_sha256=AREA_RULE, method="hm_rd", setting="Z")
    with pytest.raises(ValueError):
        RunConfig(**CAPS, area_rule_sha256=AREA_RULE, method="hm_rd", setting="oracle-pose",
                  oracle_channels=("pose", "pose"))


def test_a_comparison_run_config_needs_the_area_rule():
    with pytest.raises(ValueError, match="out-of-area"):
        RunConfig(**CAPS, method="hm4")                                        # comparison by default
    with pytest.raises(ValueError, match="out-of-area"):
        RunConfig(**CAPS, method="hm4", area_rule_sha256="v0.27")
    RunConfig(method="hm4", purpose="diagnostic")                      # a diagnostic run may go without
    assert RunConfig(**CAPS, method="hm4", area_rule_sha256=AREA_RULE).area_rule_sha256 == AREA_RULE


def test_the_episode_caps_are_validated():
    rc = RunConfig(method="hm4", purpose="diagnostic", max_walk_m=120, max_sim_time_s=600.5, max_wall_s=3600,
                   max_model_calls=50, max_cost_usd=2.5)
    assert rc.episode_caps() == {"max_walk_m": 120, "max_sim_time_s": 600.5, "max_wall_s": 3600,
                                 "max_model_calls": 50, "max_cost_usd": 2.5}
    assert RunConfig(method="hm4", purpose="diagnostic").episode_caps() == dict.fromkeys(EPISODE_CAP_NAMES)
    for name in ("max_walk_m", "max_sim_time_s", "max_wall_s", "max_cost_usd"):
        for bad in (0, -1.0, math.inf, -math.inf, math.nan, True, "100", [5]):
            with pytest.raises(ValueError, match=name):
                RunConfig(method="hm4", purpose="diagnostic", **{name: bad})
    for bad in (0, -1, 2.5, 3.0, True, "100", [5]):
        with pytest.raises(ValueError, match="max_model_calls must be a positive integer"):
            RunConfig(method="hm4", purpose="diagnostic", max_model_calls=bad)
    back = RunConfig.from_dict(json.loads(json.dumps(rc.to_dict())))
    assert back == rc and back.episode_caps() == rc.episode_caps()
    assert rc.to_dict()["max_walk_m"] == 120 and rc.to_dict()["max_sim_time_s"] == 600.5
    assert {name: rc.to_dict()[name] for name in CAP_NAMES} == {"max_wall_s": 3600, "max_walk_m": 120,
                                                                 "max_model_calls": 50, "max_cost_usd": 2.5}


def test_a_comparison_run_runs_under_all_four_benchmark_caps():
    """An episode's cap table holds the four caps, each with a value, the walk cap the episode's own; a comparison run
    without one of them is refused (a diagnostic run may switch one off), and its run rules record the caps it ran
    under."""
    assert tuple(CAPS) == CAP_NAMES and set(CAP_NAMES) < set(EPISODE_CAP_NAMES)
    assert CAPS == {**COMPARISON_CAPS, "max_walk_m": walk_cap_m(52.33)} and None not in CAPS.values()
    assert set(COMPARISON_CAPS) == set(CAP_NAMES) - {"max_walk_m"}             # the walk cap is the episode's
    rc = RunConfig(**CAPS, method="hm4", area_rule_sha256=AREA_RULE)
    assert rc.episode_caps() == {**CAPS, "max_sim_time_s": None}
    for name in CAP_NAMES:
        with pytest.raises(ValueError, match=f"a comparison run runs under the benchmark caps: give \\['{name}'\\]"):
            RunConfig(**{**CAPS, name: None}, method="hm4", area_rule_sha256=AREA_RULE)
        RunConfig(**{**CAPS, name: None}, method="hm4", purpose="diagnostic")
    with pytest.raises(ValueError, match="give \\['max_wall_s', 'max_walk_m', 'max_model_calls', 'max_cost_usd'\\]"):
        RunConfig(method="hm4", area_rule_sha256=AREA_RULE)


def test_the_walk_cap_is_the_episodes_own():
    """Owner decisions O31 and O42: a run's walk cap is ``WALK_CAP_RULE``, the factor times L* or L* plus the margin,
    whichever is longer, L* the length frozen in its episode row (R8), rounded to the millimetre so an episode has one
    value in every record; a length that is not a positive number gives none. An episode's cap table is the three
    fixed caps and that walk cap."""
    assert WALK_CAP_RULE == f"max({WALK_CAP_FACTOR:g} L*, L* + {WALK_CAP_MARGIN_M:g} m)"
    meet = WALK_CAP_MARGIN_M / (WALK_CAP_FACTOR - 1)                      # where the two give the same walk cap
    assert walk_cap_m(meet) == WALK_CAP_FACTOR * meet == meet + WALK_CAP_MARGIN_M
    for length in (4.01, 21.5, 52.33, meet - 0.0004):                    # below it: L* plus the margin
        assert walk_cap_m(length) == round(length + WALK_CAP_MARGIN_M, 3) > WALK_CAP_FACTOR * length
    for length in (meet + 0.0004, 162.415, 314.79):                      # above it: the factor times L*
        assert walk_cap_m(length) == round(WALK_CAP_FACTOR * length, 3) > length + WALK_CAP_MARGIN_M
    assert walk_cap_m(meet + 0.0004) != WALK_CAP_FACTOR * (meet + 0.0004)          # rounded to the millimetre
    for bad in (None, 0, -1.0, math.nan, math.inf, True, "52.33", [52.33]):
        with pytest.raises(ValueError, match="ref_length_m must be a positive number"):
            walk_cap_m(bad)
        with pytest.raises(ValueError, match="ref_length_m must be a positive number"):
            table_caps(bad)
    assert table_caps(52.33) == {**COMPARISON_CAPS, "max_walk_m": walk_cap_m(52.33)}
    assert tuple(table_caps(52.33)) == CAP_NAMES


def test_the_run_config_names_its_walk_caps_rule_and_withholds_its_value_from_the_method():
    """The run config records the rule its walk cap was set by (``WALK_CAP_RULE``; None: a walk cap the run gives);
    another rule, an earlier cap table's too (a run config is a new run's), or a rule without a walk cap, is refused.
    Its method-visible form (run.json, ``method_visible``) withholds the walk cap's value, the table's or a given one,
    and every evaluation field (``EVALUATION_FIELDS``, the rule among them, set or not), and keeps everything else."""
    from mapnav_eval.run_config import EVALUATION_FIELDS
    hidden = dict.fromkeys(EVALUATION_FIELDS, WITHHELD)
    rc = RunConfig(**CAPS, walk_cap_rule=WALK_CAP_RULE, method="hm4", area_rule_sha256=AREA_RULE)
    assert rc.walk_cap_rule == WALK_CAP_RULE and RunConfig.from_dict(json.loads(json.dumps(rc.to_dict()))) == rc
    assert rc.method_visible() == {**rc.to_dict(), "max_walk_m": WITHHELD, **hidden}
    assert rc.to_dict()["max_walk_m"] == CAPS["max_walk_m"]
    given = RunConfig(**{**CAPS, "max_walk_m": 300.0}, method="hm4", area_rule_sha256=AREA_RULE)
    assert given.walk_cap_rule is None and given.method_visible() == {**given.to_dict(), "max_walk_m": WITHHELD,
                                                                             **hidden}
    off = RunConfig(method="hm4", purpose="diagnostic")
    assert off.method_visible() == {**off.to_dict(), **hidden}                # no walk cap: its value stays None
    for other in ("max(3 L*, L* + 100 m)", "max(2 L*, L* + 50 m)"):         # O31's rule before O42, another
        with pytest.raises(ValueError, match=f"walk_cap_rule must be {re.escape(repr(WALK_CAP_RULE))}"):
            RunConfig(**CAPS, walk_cap_rule=other, method="hm4", area_rule_sha256=AREA_RULE)
        with pytest.raises(ValueError, match="walk_cap_rule must be"):
            RunConfig.from_dict({**rc.to_dict(), "walk_cap_rule": other})
    with pytest.raises(ValueError, match="walk_cap_rule names the rule of a walk cap: give max_walk_m"):
        RunConfig(method="hm4", purpose="diagnostic", walk_cap_rule=WALK_CAP_RULE)


def test_a_closure_world_s_run_names_its_world_s_walk_cap_rule():
    """A closure trip's run in its closure world (RQ3) records ``WALK_CAP_WORLD_RULE``: the table's rule of that
    world's own L*, a rule of its own (its runs never pair with the table's), accepted as the table's is; both closure
    modules of the runner name it."""
    from mapnav_eval.run_config import (WALK_CAP_ROUTE_RULE, WALK_CAP_ROUTE_WORLD_RULE, WALK_CAP_RULES,
                                        WALK_CAP_WORLD_RULE)
    assert WALK_CAP_RULES == (WALK_CAP_RULE, WALK_CAP_WORLD_RULE, WALK_CAP_ROUTE_RULE, WALK_CAP_ROUTE_WORLD_RULE)
    assert WALK_CAP_WORLD_RULE.startswith(WALK_CAP_RULE) and WALK_CAP_ROUTE_WORLD_RULE.startswith(WALK_CAP_ROUTE_RULE)
    rc = RunConfig(**CAPS, walk_cap_rule=WALK_CAP_WORLD_RULE, method="mip_nav", area_rule_sha256=AREA_RULE)
    assert RunConfig.from_dict(json.loads(json.dumps(rc.to_dict()))) == rc
    assert rc.method_visible()["walk_cap_rule"] == WITHHELD


def test_the_run_config_holds_the_success_radius_the_method_is_told():
    """Owner decision O33: the method is told its episode's headline success radius (its area's headline zone in the
    scorer config, O25), which the run config holds beside the caps: kept in its method-visible form (run.json,
    ``method_visible``, where the walk cap is withheld) and read back as it was; None when a run config tells none. A
    radius that is not a positive number is refused."""
    rc = RunConfig(**CAPS, walk_cap_rule=WALK_CAP_RULE, method="hm4", area_rule_sha256=AREA_RULE, success_radius_m=1.0)
    assert rc.to_dict()["success_radius_m"] == rc.method_visible()["success_radius_m"] == 1.0
    assert rc.method_visible()["max_walk_m"] == WITHHELD
    assert RunConfig.from_dict(json.loads(json.dumps(rc.to_dict()))) == rc
    assert RunConfig(method="hm4", purpose="diagnostic").success_radius_m is None
    for bad in (0, -1.0, float("nan"), float("inf"), True, "3"):
        with pytest.raises(ValueError, match="success_radius_m must be a positive number or None"):
            RunConfig(method="hm4", purpose="diagnostic", success_radius_m=bad)


SMALL = small_rig().as_dict()          # the default rig's cameras at 64 x 36: the --config rig of _kin_args


def _kin_args(tmp_path, config=True):
    st = tmp_path / "starts.json"
    st.write_text(json.dumps({"s0": {"x": 0.0, "y": 0.0, "yaw_deg": 0.0}, "s1": {"x": 3.0, "y": 0.0, "yaw_deg": 90.0}}))
    args = ["--backend", "kinematic", "--start-table", str(st), "--runs-root", str(tmp_path / "runs")]
    if config:
        cfg = tmp_path / "cfg.json"
        cfg.write_text(json.dumps({"rig": SMALL}))
        args += ["--config", str(cfg)]
    return args


def test_a_partial_config_keeps_the_run_configs_rig(tmp_path):
    """--config names a rig only when it gives one, and then the run config's own: a partial config (here the
    isolation body's safety stop) keeps the run config's rig; a config naming another rig is refused."""
    rc = RunConfig(area_rule_sha256=AREA_RULE, method="hm4", purpose="diagnostic", split="dev", rig=SMALL)
    partial = tmp_path / "partial.json"
    partial.write_text(json.dumps({"executor": {"safety_enabled": False}}))
    seen = {}
    for name, args in (("partial", _kin_args(tmp_path, config=False) + ["--config", str(partial)]),
                       ("rig", _kin_args(tmp_path))):
        servers = EpisodeServers(rc, args, str(tmp_path / f"logs_{name}"), python=sys.executable, gpu_lock=None,
                                 ready_timeout_s=60)
        with servers.episode() as h:
            c = h.client()
            c.reset("s0", seed=1, run_id=f"run_{name}")
            seen[name] = json.loads(Path(c.run_dir, "run.json").read_text())
            c.close()
    for name in ("partial", "rig"):
        assert seen[name]["sim_config"]["rig"] == SMALL and seen[name]["hardware"]["rig_sha256"] == SMALL["rig_sha256"]
        assert seen[name]["run_config"]["rig"] == SMALL
    assert seen["partial"]["sim_config"]["executor"]["safety_enabled"] is False
    other = EpisodeServers(RunConfig(area_rule_sha256=AREA_RULE, method="hm4", purpose="diagnostic"),   # default rig
                           _kin_args(tmp_path), str(tmp_path / "logs_other"), python=sys.executable, gpu_lock=None,
                           ready_timeout_s=60)
    with pytest.raises(SimError, match="refused its configuration"):
        with other.episode():
            pass
    assert "is not the run config's" in "".join(p.read_text() for p in (tmp_path / "logs_other").glob("*.log"))


def test_episode_isolation(tmp_path):
    """One episode per simulator process (Q13), for every split: EpisodeServers launches a fresh server per episode,
    and a server refuses a second reset."""
    for split in ("dev", "test"):
        with pytest.raises(ValueError, match="episode_isolation must be one of"):
            RunConfig(**CAPS, area_rule_sha256=AREA_RULE, method="hm4", split=split, episode_isolation="respawn")
    rc = RunConfig(area_rule_sha256=AREA_RULE, method="hm4", purpose="diagnostic", split="test", rig=SMALL)
    servers = EpisodeServers(rc, _kin_args(tmp_path), str(tmp_path / "logs"), python=sys.executable, gpu_lock=None,
                             ready_timeout_s=60)
    pids = []
    for sid in ("s0", "s1"):
        with servers.episode() as h:
            c = h.client()
            c.reset(sid, seed=1)
            with pytest.raises(SimError):
                c.reset(sid, seed=2)                                 # the same process may not serve a 2nd episode
            pids.append(json.loads(Path(c.run_dir, "run.json").read_text())["session"]["server_pid"])
            c.close()
    assert servers.launches == 2 and pids[0] != pids[1]
    # a comparison run whose --config rig is not its run config's is refused by the server itself
    af, ar = area_frame_file(tmp_path)
    bad = EpisodeServers(RunConfig(**CAPS, area_rule_sha256=ar, method="hm4"),
                         _kin_args(tmp_path) + ["--area-frame", af], str(tmp_path / "logs3"), python=sys.executable,
                         gpu_lock=None, ready_timeout_s=60)
    with pytest.raises(SimError):
        with bad.episode():
            pass


def test_the_cap_values_are_the_owner_decision_o42():
    """The one test of the table's numbers (the wall cap is 1.5 h since fw-70, 19 Dec 2026, decided by the lead of
    the repair; the rest is O42's). The owner chose O42 on 2026-10-28: 1 h wall time, 600 model calls, $5 per
    run and each episode's walk cap max(2 L*, L* + 100 m), in place of R5's 3 h, 832 calls and $10 and O31's
    max(3 L*, L* + 100 m) (O31's walk cap of the episode stays). On area C's older dev table the walk caps run from
    121.5 m to 629.58 m, each rounded to the millimetre (52.33 + 100 is 152.32999999999998 in floating point; how long a
    route of the study may be is O77). The table holds exactly those, its
    source names O42, and no reader is told they are still proposed (the development document that showed the same
    numbers is not part of this release)."""
    import mapnav_eval.run_config as run_config
    assert COMPARISON_CAPS == {"max_wall_s": 5400.0, "max_model_calls": 600, "max_cost_usd": 5.0}
    assert (WALK_CAP_FACTOR, WALK_CAP_MARGIN_M, WALK_CAP_RULE) == (2.0, 100.0, "max(2 L*, L* + 100 m)")
    # that table's shortest L*, area_C-L2-dev-0029's and its longest
    assert (walk_cap_m(21.5), walk_cap_m(52.33), walk_cap_m(314.79)) == (121.5, 152.33, 629.58)
    assert walk_cap_m(52.33) != 52.33 + 100
    source = Path(run_config.__file__).read_text()
    assert 'owner decision O42, 2026-10-28: "600calls, 1h, $5. max(2 L*, L* + 100 m)."' in source
    # fw-70 (19 Dec 2026, decided by the lead of the repair): the wall cap is 1.5 h, with the capture of fw-69, and
    # the source says so (the toolkit's ledger default restates it: runner/tests/test_designs.py holds the two equal)
    assert "raised by fw-70" in source and "PROPOSED" not in source
