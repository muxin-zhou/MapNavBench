"""What each robot body tells the method (data/robots/bodies/<body>/), derived from this repository only."""
from contextlib import contextmanager
import json
import math
from pathlib import Path
import shutil
import sys

import pytest

from mapnav_eval.provenance import file_sha256
from mapnav_runner import robots

# data/robots/bodies/go2's records, measured in Isaac on 2026-10-19 (hm_rd's EMBODIMENT.md tables)
GO2_GEOMETRY = {"footprint_radius_m": 0.4603, "body_height_m": 0.3974, "ground_clearance_m": 0.1957,
                "attitude_pivot_height_m": 0.2983, "foot_length_m": 0.0643}
GO2_LIMITS = {"max_step_up_m": 0.26, "max_step_down_m": 0.38, "body_length_m": 0.7712, "body_width_m": 0.3581}
# the capsule's (O73's point carrier, fw-26) config, and the foot length every hm4 and hm_rd point-carrier run used
POINT_GEOMETRY = {"footprint_radius_m": 0.15, "body_height_m": 0.45, "ground_clearance_m": 0.35,
                  "attitude_pivot_height_m": 0.325, "foot_length_m": 0.05964325069935519}
# what the point declared until O67, the Go2's declared floors, and the length and width of its capsule
EARLIER_POINT_LIMITS = {"max_step_up_m": 0.15, "max_step_down_m": 0.16, "body_length_m": 0.3, "body_width_m": 0.3}


def test_every_body_and_what_its_method_is_told():
    assert robots.bodies() == ["capsule", "capsule_anymal_c", "capsule_go2", "capsule_humanoid_g1", "capsule_spot",
                                "go2", "isolation_point", "point"]
    go2, point, iso, free = (robots.method_files(b) for b in ("go2", "capsule", "isolation_point", "point"))
    assert go2["geometry"] == GO2_GEOMETRY and {k: go2["capability"][k] for k in GO2_LIMITS} == GO2_LIMITS
    assert point["geometry"] == POINT_GEOMETRY and point["capability"] is None      # it declares no limits (O67)
    assert (iso["geometry"], iso["capability"]) == (point["geometry"], point["capability"]) \
        == (free["geometry"], free["capability"])
    assert iso["derived_from"]["same_as"] == "point" and free["derived_from"]["same_as"] == "capsule"
    assert (go2["look_ahead"], point["look_ahead"], iso["look_ahead"]) == (True, False, False)
    assert go2["capability"]["semantic_blocking"] == {"water": []}
    assert "fall height rule off" in go2["capability"]["source"] and "reach only up 0.1 m" in go2["capability"]["source"]


def test_the_camera_rig_a_body_gets_unless_a_run_names_one():
    assert [robots.body_rig(b) for b in ("go2", "capsule", "point", "isolation_point")] == [None, "centre", "centre",
                                                                                           "centre"]


def test_the_describe_listing():
    listing = robots.describe()
    assert set(listing["bodies"]) == set(robots.bodies()) and all(b["summary"] for b in listing["bodies"].values())


@pytest.fixture
def scratch(tmp_path, monkeypatch):
    """A copy of data/robots/bodies to break, and of the records the bodies' specs name (fw-26: the capsules' and the
    point's, ``mapnav_eval/sim/carrier/bodies/``, beside a copy of the carrier configs their paths name)."""
    from mapnav_eval.sim.carrier import capsules
    root = tmp_path / "bodies"
    shutil.copytree(robots.BODIES, root)
    monkeypatch.setattr(robots, "BODIES", root)
    carrier = tmp_path / "carrier"
    shutil.copytree(capsules.BODIES_DIR.parent, carrier, ignore=shutil.ignore_patterns("*.py", "__pycache__"))
    named = robots._plugin_folders()
    monkeypatch.setattr(robots, "_plugin_folders", lambda: {b: carrier / "bodies" / Path(f).name
                                                            for b, f in named.items()})
    return root


def _record(body):
    """The record file of ``body`` that the runner reads."""
    return robots.body_folder(body) / "body.json"


def _edit(path, change):
    doc = json.loads(path.read_text())
    change(doc)
    path.write_text(json.dumps(doc))


A_LIMIT = {"value": 0.15, "source": "a test's"}


@pytest.mark.parametrize("body,change,message", [
    ("capsule", lambda d: d.update(schema="mapnav.body/0"), "needs schema"),
    ("capsule", lambda d: d.update(kind="wheeled"), "needs schema"),
    ("capsule", lambda d: d.update(extra=1), "unknown \\['extra'\\]"),
    ("capsule", lambda d: d.pop("summary"), "has a summary"),
    ("capsule", lambda d: d.pop("rig"), "missing \\['rig'\\]"),
    ("capsule", lambda d: d.pop("look_ahead"), "missing \\['look_ahead'\\]"),
    ("capsule", lambda d: d.update(look_ahead="no"), "look_ahead must be true or false"),
    ("capsule", lambda d: d["declared"].pop("foot_length_m"), "declared holds exactly"),
    ("capsule", lambda d: d["declared"]["foot_length_m"].pop("source"), "declared holds exactly"),
    ("capsule", lambda d: d["declared"].update(max_step_up_m=A_LIMIT), "declared holds exactly"),    # both or neither
    ("capsule", lambda d: d["declared"].update(max_step_up_m={"value": 0.15}, max_step_down_m=A_LIMIT),
     "declared holds exactly"),
    ("go2", lambda d: d["records"].pop("as_run"), "records names exactly"),
    ("go2", lambda d: d["records"]["limits"].update(schema="mapnav.body_step_record/1"),   # the file says hmrd.
     "not a mapnav.body_step_record/1 record"),
    ("isolation_point", lambda d: d.update(same_as="isolation_point"), "in a loop")])
def test_a_body_file_that_breaks_a_rule_is_refused(scratch, body, change, message):
    _edit(_record(body), change)
    with pytest.raises(ValueError, match=message):
        robots.method_files(body)


@pytest.mark.parametrize("record,change,message", [
    ("step-record-locomotion.json", lambda d: d["executor"].update(fell_height_frac=0.6), "fall height rule off"),
    ("step-record.json", lambda d: d["executor"].update(fell_height_frac=0.0), "fall detector as it is"),
    ("step-record.json", lambda d: d["identity"].update(policy_sha256="0" * 64), "measured different bodies"),
    ("step-record-locomotion.json", lambda d: d.update(max_step_up_m=None), "no step limit")])
def test_measurement_records_that_do_not_fit_their_role_are_refused(scratch, record, change, message):
    _edit(scratch / "go2" / record, change)
    with pytest.raises(ValueError, match=message):
        robots.method_files("go2")


def test_measurement_records_carry_the_body_probes_schema(scratch):
    _edit(scratch / "go2" / "body.json", lambda d: d["records"]["limits"].update(schema="other.body_step_record/1"))
    _edit(scratch / "go2" / "step-record-locomotion.json", lambda d: d.update(schema="other.body_step_record/1"))
    with pytest.raises(ValueError, match="records.limits must be a mapnav.body_step_record/1 record"):
        robots.method_files("go2")


def test_a_value_out_of_the_toolkits_contract_is_refused(scratch):
    from mapnav_toolkit.runtime import ContractError
    _edit(_record("capsule"), lambda d: d["declared"].update(max_step_up_m=A_LIMIT,
                                                             max_step_down_m={**A_LIMIT, "value": 0}))
    with pytest.raises(ContractError, match="max_step_down_m must be positive"):
        robots.method_files("capsule")


def test_a_carrier_body_that_declares_both_step_limits_has_a_capability(scratch):
    """Rises and drops count only for a body that declares limits (owner decision O67); a carrier body still
    may, and then its body length and width are its capsule's."""
    _edit(_record("capsule"), lambda d: d["declared"].update(max_step_up_m=A_LIMIT,
                                                             max_step_down_m={**A_LIMIT, "value": 0.16}))
    capability = robots.method_files("capsule")["capability"]
    assert {k: capability[k] for k in EARLIER_POINT_LIMITS} == EARLIER_POINT_LIMITS
    assert capability["semantic_blocking"] == {"water": []} and "a test's" in capability["source"]
    assert robots.method_files("isolation_point")["capability"] == capability        # through same_as
    assert robots.method_files("point")["capability"] == capability


# ----- how a run starts each body ------------------------------------------------------------------------------------
POINT_PARAMS = "4eddad196adf7de6bc1d45852c053ceb1255e7cdb4ee8979c7035b899b4edeee"
ISOLATION_PARAMS = "ba97cab3fbd2c08f240446173b6d5d024da1d8dfbfb0594faaf251bc87cdfd10"
FREE_POINT_PARAMS = "368d0d2aae29829d5fafb3f4007811b60e332ef576cbbe084273a7a5c4cc9ce7"   # point.json (fw-26)


def test_how_a_run_starts_each_body():
    from mapnav_eval.paths import REPO_POLICY
    from mapnav_eval.sim.carrier.config import DEFAULT_CONFIG
    from mapnav_runner.paths import EVAL_SRC, REPO
    point = robots.run_body("capsule", "isaac")                 # O73's point carrier, named capsule since fw-26
    assert point.server_args == ("--body", "capsule", "--body-config", str(DEFAULT_CONFIG))
    assert point.expected == {"backend": "isaac_capsule", "locomotion.params_sha256": POINT_PARAMS}
    assert point.sim_config_requires == {"executor.safety_enabled": False,     # its refused move is the walk's stop
                                         "odom_noise.enabled": False}          # and its odometer has no noise (O76)
    iso = robots.run_body("isolation_point", "kinematic")         # the harness's default config
    isolation_config = EVAL_SRC / "mapnav_eval" / "sim" / "carrier" / "isolation-point.json"
    assert iso.server_args == ("--body", "isolation_point", "--body-config", str(isolation_config))
    assert iso.expected == {"backend": "cpu_isolation_point", "locomotion.params_sha256": ISOLATION_PARAMS}
    assert iso.sim_config_requires == {"executor.safety_enabled": False} and "not a robot result" in iso.label
    free = robots.run_body("point", "kinematic")                 # fw-26: the point ignores geometry, in its own window
    point_config = EVAL_SRC / "mapnav_eval" / "sim" / "carrier" / "point.json"
    assert free.server_args == ("--body", "point", "--body-config", str(point_config))
    assert free.expected == {"backend": "cpu_free_point", "locomotion.params_sha256": FREE_POINT_PARAMS}
    assert free.sim_config_requires == point.sim_config_requires and "not a robot result" in free.label != iso.label
    go2 = robots.run_body("go2", "isaac")     # the policy its records were measured with is the runner's policy file
    assert go2.server_args == ("--body", "go2") and go2.config == {}
    assert robots.run_body("go2", "kinematic").expected == {"backend": "kinematic"}     # the stand-in runs no policy
    for body in robots.bodies():                                  # every folder here is a body the harness runs
        assert robots.run_body(body, "isaac").name == body


def test_what_the_start_check_reads_from_a_backend():
    body = robots.run_body("capsule", "isaac")
    described = {"backend": "isaac_capsule", "locomotion": {"params_sha256": POINT_PARAMS, "stats": {}}}
    assert body.reported(described) == body.expected
    assert body.reported({"backend": "isaac_capsule", "locomotion": None}) == {
        "backend": "isaac_capsule", "locomotion.params_sha256": None}


def test_a_body_the_harness_cannot_run_is_refused(scratch):
    shutil.copytree(scratch / "isolation_point", scratch / "spot")
    _edit(scratch / "spot" / "body.json", lambda d: d.update(body="spot"))
    assert robots.method_files("spot")["derived_from"]["same_as"] == "point"     # its method files are fine
    with pytest.raises(ValueError, match="robot body 'spot': unknown body 'spot'"):
        robots.run_body("spot", "isaac")
    with pytest.raises(ValueError, match="does not run on the 'gazebo' backend"):
        robots.run_body("point", "gazebo")


WALL = {"name": "wall", "center": [3.5, 0.0, 1.0], "half": [0.5, 30.0, 1.0]}       # its near face 3 m ahead of the start


@contextmanager
def _point_server(tmp_path, *solids, rig=(64, 36), yaw_deg=0.0):
    """A real server of the point body on the CPU, started as a run starts the body, on the run's rig at a small size
    (``test_a_point_servers_rig_here_is_the_runs_at_a_small_size``), at the origin of a box world."""
    from mapnav_eval.sim import launch_server
    from mapnav_eval.testing import point_sim_config
    files = {"world": {"solids": list(solids), "ground_z0": 0.0},
             "starts": {"s0": {"x": 0.0, "y": 0.0, "yaw_deg": yaw_deg}}, "config": point_sim_config(*rig)}
    for name, document in files.items():
        (tmp_path / f"{name}.json").write_text(json.dumps(document))
    server = launch_server(["--backend", "kinematic", *robots.run_body("capsule", "kinematic").server_args,
                            "--kinematic-world", str(tmp_path / "world.json"),
                            "--start-table", str(tmp_path / "starts.json"), "--config", str(tmp_path / "config.json"),
                            "--runs-root", str(tmp_path / "runs"), "--eval-dir", str(tmp_path / "eval")],
                           python=sys.executable, gpu_lock=None, log_path=str(tmp_path / "server.log"),
                           ready_timeout_s=60)
    try:
        client = server.client()
        client.reset("s0", seed=1, run_id="depth")
        client.close()
        yield server
    finally:
        assert server.stop(30) == 0


def _leg_ahead(server, tmp_path, told=None, cap_m=8.0, look_ahead=None, rule="go_around"):
    """A leg straight ahead over the adapter and the rule check our_mip connects, told what the body tells its method
    (``told``: this capability instead; ``look_ahead``: this instead; ``rule``: this rule instead): (its outcome, the
    rule check)."""
    from mapnav_toolkit.blocked_check import RuleBlockedCheck
    from mapnav_toolkit.controller import LegSpec, WalkLimits, connect
    from mapnav_toolkit.runtime import Ledger
    method, check = robots.method_files("capsule"), RuleBlockedCheck(rule)
    controller = connect({"socket_path": server.socket_path, "geometry": method["geometry"],
                          "capability": told or method["capability"],
                          "look_ahead": method["look_ahead"] if look_ahead is None else look_ahead},
                         ledger=Ledger(record_dir=tmp_path / "ledger"), checker=check, limits=WalkLimits(),
                         records_dir=str(tmp_path / "records"))
    leg = LegSpec(toward_node="", target_kind="bearing", view_id=None, pixel=None, bearing_deg=0.0, cap_m=cap_m,
                  expected_end_view="", runner_up_cue=None, route_text="")
    outcome = controller.run_leg(leg, controller.capture())
    controller.close()
    return outcome, check


def _poses(tmp_path):
    """Every pose of the point's evaluation-side log."""
    rows = [json.loads(line) for log in (tmp_path / "eval").rglob("idealized_carrier.jsonl")
            for line in log.read_text().splitlines()]
    return [row["pose"] for row in rows if row.get("pose")]


def test_a_point_servers_rig_here_is_the_runs_at_a_small_size():
    from mapnav_eval.sim.rig import load
    from mapnav_eval.testing import point_sim_config
    def aimed(cameras):
        return [{key: value for key, value in camera.items() if key not in ("width", "height")} for camera in cameras]
    small = point_sim_config(320, 180)["rig"]["cameras"]
    assert aimed(small) == aimed(load(robots.body_rig("point")).as_dict()["cameras"])
    assert {(camera["width"], camera["height"]) for camera in small} == {(320, 180)}


def test_a_wall_ends_a_leg_by_the_refused_move_with_no_way_past_it(tmp_path):
    """The point reads depth for its go-around alone (owner decision O73): it walks up to the wall,
    reading no obstacle before it, and depth then finds no way past: the leg ends blocked, where the wall stopped it."""
    with _point_server(tmp_path, WALL, rig=(320, 180)) as server:
        outcome, check = _leg_ahead(server, tmp_path)
        assert outcome.ending == "blocked" and check.calls == 1 and outcome.details["go_arounds"] == 0
        first = outcome.details["steps"][0]
        assert first["obstruction"] is None and first["ending"] == "done"
        assert first["walked_m"] == pytest.approx(2.0, abs=0.1)
        assert outcome.blocked_note.startswith("executor safety stop: walk ended blocked after")
        client = server.client()
        assert client.walk(3.0).ending == "blocked"
        assert server.eval_info()["backend"]["locomotion"]["stats"]["refused"]["obstacle"] == 2
        client.close()
    assert 3.0 - 0.17 <= max(pose["x"] for pose in _poses(tmp_path)) <= 3.0 - 0.15


def test_a_post_is_gone_around_and_the_leg_goes_on(tmp_path):
    """The same over the point's real server, with what it reads there: a post 0.2 m wide straight ahead."""
    post = {"name": "post", "center": [3.1, 0.0, 1.0], "half": [0.1, 0.1, 1.0]}
    with _point_server(tmp_path, post, rig=(320, 180)) as server:
        outcome, check = _leg_ahead(server, tmp_path)
        assert outcome.ending == "cap_reached" and check.calls == outcome.details["go_arounds"] == 1
        client = server.client()
        assert server.eval_info()["backend"]["locomotion"]["stats"]["refused"]["obstacle"] == 1
        client.close()
    assert max(pose["x"] for pose in _poses(tmp_path)) > 3.2


WIDE = {"name": "bin", "center": [3.1, 0.0, 1.0], "half": [0.1, 1.5, 1.0]}          # 3 m wide, its near face 3 m ahead


@pytest.mark.parametrize("heading_deg, ending, go_arounds, checks, along_m, off_straight_m, off_wall_m", [
    (0.0, "blocked", 0, 1, 0.0, 9.16, 0.16),
    (10.0, "blocked", 0, 1, 0.5, 9.13, 0.16),
    (12.0, "blocked", 1, 2, 2.76, 8.89, 0.16),
    (15.0, "blocked", 3, 3, 7.19, 9.65, 0.16),
    (30.0, "blocked", 3, 3, 7.83, 7.75, 0.16),
    (40.0, "blocked", 3, 3, 9.36, 6.56, 0.16),
    (43.0, "blocked", 3, 3, 9.95, 6.2, 0.16),
    (44.0, "cap_reached", 3, 3, 10.06, 6.16, 0.28),
    (46.0, "cap_reached", 0, 0, 11.44, 6.17, 0.16),
    (60.0, "cap_reached", 0, 0, 11.51, 3.35, 0.16),
    (70.0, "cap_reached", 0, 0, 11.66, 1.31, 0.16),
], ids=["straight_on", "10_deg", "12_deg", "15_deg", "30_deg", "40_deg", "43_deg", "44_deg", "46_deg", "60_deg", "70_deg"])
def test_a_wall_met_at_a_slant_under_our_mips_rule(tmp_path, heading_deg, ending, go_arounds, checks, along_m,
                                                   off_straight_m, off_wall_m):
    """What happens today, the owner's to decide after route C-3 (O73): a 12 m leg, this many degrees off the normal of
    a long wall 3 m ahead, ends ``off_wall_m`` from it, ``along_m`` along it and ``off_straight_m`` from where a straight
    walk would end. Only near straight on is that where it first met the wall; from 44 degrees on the leg is not blocked
    at all; from 46 degrees the slide alone does it, and no check is asked."""
    with _point_server(tmp_path, WALL, rig=(320, 180), yaw_deg=heading_deg) as server:
        outcome, check = _leg_ahead(server, tmp_path, cap_m=12.0)
        client = server.client()
        slid = server.eval_info()["backend"]["locomotion"]["stats"]["slid"]
        client.close()
    assert (outcome.ending, outcome.details["go_arounds"], check.calls) == (ending, go_arounds, checks)
    assert bool(outcome.blocked_note) == (ending == "blocked") and (checks > 0 or slid > 0)
    end, heading = _poses(tmp_path)[-1], math.radians(heading_deg)
    assert end["x"] == pytest.approx(3.0 - off_wall_m, abs=0.03) and end["y"] == pytest.approx(along_m, abs=0.1)
    assert math.hypot(end["x"] - 12.0 * math.cos(heading), end["y"] - 12.0 * math.sin(heading)) == pytest.approx(
        off_straight_m, abs=0.1)


@pytest.mark.parametrize("half_width_m, heading_deg, passed", [
    (0.4, 0.0, True), (0.5, 0.0, False), (3.0, 0.0, False), (3.0, 20.0, True), (3.0, 30.0, True),
], ids=["0.8_m_straight_on", "1_m_straight_on", "6_m_straight_on", "6_m_at_20_deg", "6_m_at_30_deg"])
def test_how_wide_a_solid_the_go_around_passes(tmp_path, half_width_m, heading_deg, passed):
    """Straight on, up to about 0.8 m wide; at a slant, wider: the slide carries it along the face first."""
    face = {"name": "face", "center": [3.1, 0.0, 1.0], "half": [0.1, half_width_m, 1.0]}
    with _point_server(tmp_path, face, rig=(320, 180), yaw_deg=heading_deg) as server:
        outcome, check = _leg_ahead(server, tmp_path, cap_m=12.0)
    assert outcome.ending == ("cap_reached" if passed else "blocked") and check.calls == 1
    assert outcome.details["go_arounds"] == int(passed)
    assert (_poses(tmp_path)[-1]["x"] > 3.2) == passed


def test_a_wide_solid_ends_a_navigators_leg_where_it_stands(tmp_path):
    with _point_server(tmp_path, WIDE, rig=(320, 180)) as server:
        outcome, check = _leg_ahead(server, tmp_path)
    assert outcome.ending == "blocked" and check.calls == 1 and outcome.details["go_arounds"] == 0
    assert max(pose["x"] for pose in _poses(tmp_path)) < 3.0


def test_the_oracles_rule_slides_along_a_wide_solid_and_goes_on_past_it(tmp_path):
    with _point_server(tmp_path, WIDE, rig=(320, 180)) as server:
        outcome, _ = _leg_ahead(server, tmp_path, rule="feel_around")
    assert outcome.ending == "cap_reached" and outcome.details["go_arounds"] == 1
    assert max(pose["x"] for pose in _poses(tmp_path)) > 3.2


def test_the_oracles_rule_is_bounded_at_a_long_wall(tmp_path):
    from mapnav_toolkit.controller import WalkLimits
    with _point_server(tmp_path, WALL, rig=(320, 180)) as server:
        outcome, _ = _leg_ahead(server, tmp_path, cap_m=30.0, rule="feel_around")
    assert outcome.ending == "blocked" and outcome.details["go_arounds"] == WalkLimits().max_go_arounds_per_leg
    assert max(pose["x"] for pose in _poses(tmp_path)) < 3.0


@pytest.mark.parametrize("told, obstructions", [
    (None, []),
    ({**EARLIER_POINT_LIMITS, "semantic_blocking": {"water": []}, "source": "a test's"},
     ["terrain beyond capability 1.5 m ahead"]),
], ids=["told_no_limits_as_the_point_is", "told_the_limits_it_had"])
def test_only_a_body_that_declares_limits_reads_a_rise_as_an_obstruction(tmp_path, told, obstructions):
    """Under a look-ahead (the point has none; a body with one, on the point's server): a kerb 0.18 m high, under the
    clearance and over the limit the point declared until O67, 1.5 m ahead. Told no limits the look-ahead counts only
    obstacle points in the path: the step is clear and no check is asked. Told the limits it obstructs the step (at this
    resolution: the small rig's rows are too far apart to measure a slice)."""
    kerb = {"name": "kerb", "center": [1.75, 0.0, 0.09], "half": [0.25, 30.0, 0.09]}
    with _point_server(tmp_path, kerb, rig=(320, 180)) as server:
        outcome, check = _leg_ahead(server, tmp_path, told, cap_m=2.0, look_ahead=True)
        assert [step["obstruction"] for step in outcome.details["steps"] if step.get("obstruction")][:1] == obstructions
        assert check.calls == len(obstructions) and outcome.details["go_arounds"] == len(obstructions)


def _flight(first_riser_m):
    """A flight of 8 steps across the world, 0.17 m rise and 0.30 m run, its first riser this far ahead of the start."""
    return [{"name": f"step{i}", "center": [first_riser_m + (i + 0.5) * 0.30, 0.0, 0.085 * (i + 1)],
             "half": [0.15, 30.0, 0.085 * (i + 1)]} for i in range(8)]


def test_a_leg_walks_up_a_flight_and_down_again_with_nothing_asked(tmp_path):
    """What stopped the point before O73 (look-ahead, depth stop): a flight, 0.17 m rise and 0.30 m run, its first
    riser 1.5 m ahead, a deck at its top and the ground beyond. No check is asked and the walk is not refused."""
    top = 8 * 0.17
    deck = {"name": "deck", "center": [1.5 + 8 * 0.30 + 1.0, 0.0, top / 2], "half": [1.0, 30.0, top / 2]}
    down = [{"name": f"down{i}", "center": [1.5 + 8 * 0.30 + 2.0 + (i + 0.5) * 0.30, 0.0, 0.085 * (7 - i)],
             "half": [0.15, 30.0, 0.085 * (7 - i)]} for i in range(7)]
    with _point_server(tmp_path, *_flight(1.5), deck, *down, rig=(320, 180)) as server:
        outcome, check = _leg_ahead(server, tmp_path, cap_m=10.0)
        assert outcome.ending == "cap_reached" and check.calls == 0 and outcome.walked_m == pytest.approx(10.0, abs=0.3)
    heights = [pose["h"] for pose in _poses(tmp_path)]
    assert max(heights) == pytest.approx(top, abs=0.01) and heights[-1] == pytest.approx(0.0, abs=0.01)


def test_one_kerb_does_not_stop_a_walk_by_itself(tmp_path):
    kerb = {"name": "kerb", "center": [3.25, 0.0, 0.08], "half": [0.25, 30.0, 0.08]}
    with _point_server(tmp_path, kerb, rig=(320, 180)) as server:
        client = server.client()
        assert client.walk(5.0).ending == "done"
        assert not any(server.eval_info()["backend"]["locomotion"]["stats"]["refused"].values())
        client.close()


def test_the_body_it_tells_its_method_is_its_capsule():
    from mapnav_eval.sim.carrier.config import DEFAULT_CONFIG as CARRIER_CONFIG, load_config
    from mapnav_toolkit.perception import robot_geometry
    carrier = load_config(CARRIER_CONFIG)["params"]
    geometry = robot_geometry(robots.method_files("capsule")["geometry"])
    assert (geometry.footprint_radius_m, geometry.body_height_m) == (carrier.radius_m, carrier.height_m)
    assert geometry.ground_clearance_m == carrier.max_step_up_m                 # a lower solid is stepped over
    assert geometry.attitude_pivot_height_m == carrier.base_height_m


def test_a_carrier_body_runs_its_folders_configuration(scratch, tmp_path):
    from mapnav_eval.sim.carrier.config import DEFAULT_CONFIG as CARRIER_CONFIG
    other = tmp_path / "carrier.json"
    shutil.copyfile(CARRIER_CONFIG, other)
    _edit(_record("capsule"), lambda d: d.update(carrier_config=str(other)))
    body = robots.run_body("capsule", "isaac")
    assert body.server_args[-1] == body.config["path"] == str(other.resolve())



def test_a_plugin_body_ships_its_record_in_its_own_folder(tmp_path, monkeypatch):
    """A plug-in body (``map2world.bodies``) names its record's folder (``BodySpec.records``): the runner lists the body,
    tells the method what its record says and starts it, with nothing in data/robots/bodies/; a name with neither a
    folder there nor a plug-in is refused, naming the bodies there are."""
    import dataclasses
    from mapnav_eval.sim import bodies as harness_bodies
    folder = tmp_path / "toy_body"
    shutil.copytree(robots.BODIES / "isolation_point", folder)
    _edit(folder / "body.json", lambda d: d.update(body="toy_plugin_point"))
    spec = dataclasses.replace(harness_bodies.get("point"), name="toy_plugin_point", records=str(folder),
                               backend_names={"kinematic": "toy_plugin_point"})
    monkeypatch.setattr(harness_bodies, "_REGISTRY", {**harness_bodies.registry(), spec.name: spec})
    assert "toy_plugin_point" in robots.bodies() and robots.body_folder("toy_plugin_point") == folder
    assert robots.method_files("toy_plugin_point")["derived_from"]["same_as"] == "point"
    assert robots.run_body("toy_plugin_point", "kinematic").expected["backend"] == "toy_plugin_point"
    with pytest.raises(ValueError, match=r"no robot body 'spot' \(bodies: .*'toy_plugin_point'"):
        robots.body_doc("spot")


def test_a_plugin_carrier_bodys_configuration_is_read_from_its_own_folder(tmp_path, monkeypatch):
    """A plug-in carrier body's ``carrier_config`` is relative to its own record folder (a body of data/robots/bodies/
    names it from the repository): the method's declarations and the server's --body-config both read the copy the
    plug-in ships, never a same-named file of this checkout."""
    import dataclasses
    from mapnav_eval.sim import bodies as harness_bodies
    folder = tmp_path / "toy_carrier"
    shutil.copytree(robots.body_folder("capsule"), folder)
    carrier = json.loads((robots.body_folder("capsule") / robots.body_doc("capsule")["carrier_config"]).read_text())
    (folder / "carrier.json").write_text(json.dumps(carrier))
    _edit(folder / "body.json", lambda d: d.update(body="toy_carrier", carrier_config="carrier.json"))
    spec = dataclasses.replace(harness_bodies.get("capsule"), name="toy_carrier", records=str(folder),
                               backend_names={"kinematic": "toy_carrier"})
    monkeypatch.setattr(harness_bodies, "_REGISTRY", {**harness_bodies.registry(), spec.name: spec})
    assert robots.method_files("toy_carrier")["geometry"] == robots.method_files("capsule")["geometry"]
    body = robots.run_body("toy_carrier", "kinematic")
    assert body.config["path"] == str(folder / "carrier.json")

from mapnav_eval.paths import REPO_POLICY as _POLICY_FILE, POLICY_NOT_IN_RELEASE  # noqa: E402
from mapnav_runner.paths import REPO as _REPO  # noqa: E402


@pytest.mark.skipif(not (_REPO / _POLICY_FILE).is_file(), reason=POLICY_NOT_IN_RELEASE)
def test_a_go2_run_expects_the_policy_file_its_records_were_measured_with():
    go2 = robots.run_body("go2", "isaac")     # the policy its records were measured with is the runner's policy file
    assert go2.expected == {"backend": "isaac_go2", "policy_sha256": file_sha256(_REPO / _POLICY_FILE)}
