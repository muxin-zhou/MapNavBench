"""The replay contract a backend passes before its capability flags are set (``mapnav_eval.sim.backends``).

- L0: the same actions on the same backend give the same trajectory, bit for bit (``deterministic_replay``), cold and
  after a warm reset (``warm_reset``).
- L1: a restored exact state plus one step matches the record (``restores_velocities``).
- L2: Isaac against the CPU world on a conformance world, within a recorded band. It needs Isaac Sim, so it is skipped
  here; the band is measured and recorded when it first runs, never assumed.
Widen a tolerance only where a measurement shows it; a new backend gets the strict default (exact)."""
import importlib.util

import pytest

from eval_support import small_config
from mapnav_eval.sim import BackendSim, Pose2D, backends
from mapnav_eval.sim.kinematic import Box, KinematicBackend, KinematicWorld

WORLD = [Box(2.0, 2.5, -1.0, 1.0, 0.0, 1.0), Box(-1.0, 4.0, 1.5, 1.8, 0.0, 0.5)]
COMMANDS = [(0.5, 0.0, 0.0)] * 60 + [(0.3, 0.1, 0.4)] * 40 + [(0.6, 0.0, -0.2)] * 80   # into the wall and along it


def _backend():
    return KinematicBackend(KinematicWorld(list(WORLD)), yaw_gain_err=0.03, lateral_drift=0.02, yaw_drift_rad_s=0.01)


def _drive(be, commands=COMMANDS):
    out = []
    for cmd in commands:
        be.set_command(*cmd)
        be.step()
        st = be.true_state()
        out.append((st.t, st.x, st.y, st.yaw))
    return out


def test_l0_the_same_actions_give_the_same_trajectory_on_the_kinematic_backend():
    a, b = _backend(), _backend()
    a.reset(0.0, 0.0, 0.1)
    b.reset(0.0, 0.0, 0.1)
    assert _drive(a) == _drive(b)
    assert backends.get("kinematic").capabilities.deterministic_replay


def test_l0_a_warm_reset_gives_the_record_of_a_fresh_backend():
    cold = _backend()
    cold.reset(0.0, 0.0, 0.1)
    want = _drive(cold)
    warm = _backend()
    warm.reset(1.0, -0.5, 2.0)
    _drive(warm, COMMANDS[:50])
    warm.reset(0.0, 0.0, 0.1)
    assert _drive(warm) == want
    assert backends.get("kinematic").capabilities.warm_reset


def _carrier(kind):
    """The CPU backend of carrier body ``kind`` on its own config (``sim.backends.CARRIER_BODIES``), at a wall."""
    from mapnav_eval.sim import bodies
    from mapnav_eval.sim.carrier.boxworld import BoxWorld
    from mapnav_eval.sim.carrier.cpu_backend import CpuCarrierBackend
    from mapnav_eval.sim.carrier.isolation import CpuIsolationBackend
    world = BoxWorld.from_spec({"ground_z0": 0.0, "solids": [
        {"name": "wall", "center": [2.25, 0.0, 0.5], "half": [0.25, 1.0, 0.5]}]})
    spec = bodies.get(kind)
    cls = CpuIsolationBackend if kind in ("point", "isolation_point") else CpuCarrierBackend
    return cls(world, bodies.load_body_config(spec, None)["params"], backend_name=spec.backend_names["kinematic"])


@pytest.mark.parametrize("body", backends.CARRIER_BODIES)
def test_l0_the_cpu_point_carrier_gives_the_same_trajectory_cold(body):
    a, b = _carrier(body), _carrier(body)
    a.reset(0.0, 0.0, 0.1)
    b.reset(0.0, 0.0, 0.1)
    assert _drive(a) == _drive(b)
    assert backends.get("kinematic").capabilities_for(body).deterministic_replay


@pytest.mark.parametrize("body", backends.CARRIER_BODIES)
def test_the_cpu_point_carrier_claims_no_warm_reset_and_no_exact_state(body):
    """Why its flags stay off: no exact_state pair, and a warm reset's describe() keeps the last episode's counts."""
    cold = _carrier(body)
    cold.reset(0.0, 0.0, 0.1)
    warm = _carrier(body)
    warm.reset(0.0, 0.0, 0.1)
    _drive(warm, COMMANDS[:80])
    warm.reset(0.0, 0.0, 0.1)
    assert warm.describe() != cold.describe() and not hasattr(cold, "exact_state")
    caps = backends.get("kinematic").capabilities_for(body)
    assert not (caps.warm_reset or caps.restores_velocities)


def test_l0_holds_through_the_harness_executor_with_odometry_noise(tmp_path):
    """The episode a method sees: the executor's turns and walks, the noise draw seeded by the episode."""
    def episode(root):
        sim = BackendSim(_backend(), small_config(noise=True), runs_root=root)
        sim.reset(Pose2D(0.0, 0.0, 0.0), seed=7)
        sim.walk(1.2)
        sim.turn(35.0)
        sim.walk(1.5)
        truth = sim._eval_truth()
        return [tuple(sorted(r.items())) for r in truth["trajectory"]], sim.odometry().as_dict()
    assert episode(tmp_path / "a") == episode(tmp_path / "b")


def test_l1_a_restored_exact_state_plus_one_step_matches_the_record():
    be = _backend()
    be.reset(0.0, 0.0, 0.1)
    states, record = [], []
    for cmd in COMMANDS:
        states.append(be.exact_state())
        be.set_command(*cmd)
        be.step()
        st = be.true_state()
        record.append((st.t, st.x, st.y, st.yaw))
    other = _backend()
    other.reset(5.0, 5.0, 0.0)
    for k in (0, 30, 61, 99, 150, len(COMMANDS) - 1):    # resting, accelerating, at the wall, turning, cruising
        other.load_exact_state(states[k])
        other.set_command(*COMMANDS[k])
        other.step()
        st = other.true_state()
        assert (st.t, st.x, st.y, st.yaw) == record[k], k
    assert backends.get("kinematic").capabilities.restores_velocities


def test_the_rescue_restore_still_drops_the_velocity():
    """``restore`` (the rescue's) is not the exact state's pair: it puts the pose back at rest."""
    be = _backend()
    be.reset(0.0, 0.0, 0.0)
    _drive(be, COMMANDS[:20])
    be.restore(be.snapshot())
    assert list(be.v) == [0.0, 0.0, 0.0]


@pytest.mark.skipif(importlib.util.find_spec("isaacsim") is None, reason="L2 needs Isaac Sim (isaacsim not installed)")
def test_l2_isaac_against_the_cpu_world_within_the_recorded_band():   # pragma: no cover - needs Isaac Sim
    pytest.skip("L2 is run on an Isaac machine through the conformance worlds; no band is recorded yet")


def test_isaac51_claims_no_flag_the_contract_has_not_measured():
    from mapnav_eval.sim.capabilities import CLAIMED_UNMEASURED, MEASURED_ON_GPU
    caps = backends.get("isaac51").capabilities
    assert not (caps.deterministic_replay or caps.warm_reset or caps.restores_velocities or caps.world_events)
    # the one named exemption: world_stages, claimed and unmeasured (P26 part B); a flag only a GPU can measure is
    # claimed by its measurement's record (MEASURED_ON_GPU: world_doors and world_barriers, once their GPU checks
    # passed) and only then; any other unmeasured claim fails
    claimed = {f for f, v in caps.as_dict().items() if v is True}
    on_gpu = {f for (b, f) in MEASURED_ON_GPU if b == "isaac51"}
    assert claimed - {"followers"} - on_gpu == {f for (b, f) in CLAIMED_UNMEASURED if b == "isaac51"} == {"world_stages"}
    assert caps.world_doors is ("world_doors" in on_gpu)
    assert caps.world_barriers is ("world_barriers" in on_gpu)


def test_a_flag_measured_on_a_gpu_names_its_backend_its_flag_and_its_record():
    from mapnav_eval.sim.capabilities import FLAG_NAMES, MEASURED_ON_GPU
    for (backend, flag), record in MEASURED_ON_GPU.items():
        assert backend in backends.names() and backends.get(backend).gpu and flag in FLAG_NAMES
        assert isinstance(record, str) and record.strip(), (backend, flag)
        assert not record.lstrip().upper().startswith("PENDING"), (backend, flag)     # a check's local placeholder


def _door_carrier(kind, tmp_path):
    """The CPU backend of carrier body ``kind`` built as the server builds it (``sim.bodies.build``, the body's own
    config), on the door box world (``eval_support.doors_box_world``: doors a and b in a wall, c standing free)."""
    import json
    from eval_support import doors_box_world
    from mapnav_eval.sim import bodies
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / f"doors_{kind}.json"
    path.write_text(json.dumps(doors_box_world().spec()))
    spec = bodies.get(kind)
    return bodies.build(spec, bodies.BodyRequest(backend="kinematic", sim_config=small_config(noise=False),
                                                 config=bodies.load_body_config(spec, None),
                                                 kinematic_world=str(path)))


@pytest.mark.parametrize("body", backends.CARRIER_BODIES)
def test_world_doors_every_reset_opens_the_world_s_open_door_and_keeps_its_shut_one_shut(body, tmp_path):
    """``world_doors`` as measured on each CPU carrier body: at every reset the world's open door (a) has no solid and
    its shut door (b) has, and the body's door policy facing b, which opens it in the same place without the world's
    doors block (the control), does not; the Go2's CPU stand-in has no door opener, so the flag is off there."""
    from eval_support import DOOR_B, doors_world
    from mapnav_eval.sim import doors as D
    from mapnav_eval.sim.world import WorldDriver, from_document
    cfg = small_config(noise=False, safety_enabled=False)
    be = _door_carrier(body, tmp_path)
    sim = BackendSim(WorldDriver(be, from_document(doors_world())), cfg, runs_root=tmp_path / "runs")
    for start in (Pose2D(0.0, 0.0, 0.0), Pose2D(2.6, 3.0, 0.0), Pose2D(2.6, 3.0, 0.0)):   # the last two face door b
        sim.reset(start, seed=1)
        names = {s.name for s in be.world.solids}
        assert "leaf_a" not in names and "leaf_b" in names
    assert not sim.open_door().opened and "leaf_b" in {s.name for s in be.world.solids}
    assert sim._eval_truth()["doors"]["world"] == {"open": 1, "shut": [DOOR_B]}
    control = BackendSim(_door_carrier(body, tmp_path / "control"), cfg, runs_root=tmp_path / "control_runs")
    control.reset(Pose2D(2.6, 3.0, 0.0), seed=1)
    assert control.open_door().opened
    assert backends.get("kinematic").capabilities_for(body).world_doors
    assert not backends.get("kinematic").capabilities_for("go2").world_doors
    assert D.opener_for(_backend()) is None                    # the Go2's CPU stand-in
