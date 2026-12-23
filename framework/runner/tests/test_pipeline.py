"""The episode pipeline's seams: the stage order, the post-run check registry, the server pools and the warm pool's
admission rules. The whole pipeline runs in test_episode's CPU runs; these tests hold each seam alone."""
import json
import sys
import types

import pytest

from mapnav_runner import episode_record, lease, pipeline, post_checks, spawn, start_check, supervise


def test_the_stages_run_in_the_documented_order():
    assert pipeline.WITH_SERVER == (start_check.start_check, spawn.spawn, supervise.supervise_stage,
                                    post_checks.run_checks, post_checks.verdict, episode_record.score)


def test_the_registered_checks_write_report_json_in_its_old_order():
    """The registry is the order report.json had before the split, so its bytes do not change."""
    assert [c.name for c in post_checks.CHECKS] == ["models", "arrival_check", "caps_check", "config_check",
                                                   "method_map_parse", "leak_scan", "pictures_check", "events_check",
                                                   "channel_reads",                 # fw-16's, appended last
                                                   "eval_client_check",             # then fw-5's
                                                   "map_reading"]                   # then P24's (fw-24)
    guarded = {c.name: c.fallback for c in post_checks.CHECKS if c.fallback is not None}
    assert guarded == {"leak_scan": {"clean": None}, "pictures_check": {"counts": None}, "events_check": {"valid": None},
                       "channel_reads": {"clean": None},
                       "eval_client_check": {"ok": None, "modules": None, "problem": None},
                       "map_reading": {"reader": None}}


def test_a_check_name_is_registered_once(monkeypatch):
    monkeypatch.setattr(post_checks, "CHECKS", list(post_checks.CHECKS))
    with pytest.raises(post_checks.CheckRefused, match=r"^CHECK_NAME_TAKEN: a post-run check named 'leak_scan' is "
                                                        r"registered already; give the new check a name of its own"):
        post_checks.register(post_checks.Check("leak_scan", lambda ep: None))
    post_checks.register(post_checks.Check("new_check", lambda ep: {"ok": True}))
    assert post_checks.CHECKS[-1].name == "new_check"


def test_a_guarded_check_records_its_error_and_an_unguarded_one_fails_the_run(tmp_path):
    def boom(ep):
        raise RuntimeError("the check broke")
    seen = []
    ep = types.SimpleNamespace(method=tmp_path, report={})
    post_checks.run_checks(ep, [post_checks.Check("first", boom, fallback={"clean": None}),
                                post_checks.Check("second", lambda ep: 2, after=seen.append)])
    assert ep.report == {"method_result": None,
                         "first": {"error": {"type": "RuntimeError", "message": "the check broke"}, "clean": None},
                         "second": 2}
    assert seen == [2] and ep.result is None
    with pytest.raises(RuntimeError, match="the check broke"):
        post_checks.run_checks(ep, [post_checks.Check("third", boom)])


# ----- pools --------------------------------------------------------------------------------------------------------
class FakeHandle:
    def __init__(self, n):
        self.n, self.stopped = n, False

    def poll(self):
        return 0 if self.stopped else None


class FakeRunConfig:
    def __init__(self, **fields):
        self.fields = {"method": "random_walk", "max_walk_m": 50.0, **fields}

    def to_dict(self):
        return dict(self.fields)


class FakeServers:
    """``EpisodeServers``' surface a pool uses: its arguments, run config, log folder and launch keywords, and
    ``episode()``, which launches a server and stops it when the context ends."""

    def __init__(self, backend="kinematic", args=(), episode_dir="e1", run_config=None, launched=None, **kw):
        self.args = ["--backend", backend, *args, "--start-table", f"{episode_dir}/start.json",
                     "--runs-root", f"{episode_dir}/harness", "--eval-dir", f"{episode_dir}/evaluation/harness"]
        self.run_config = run_config or FakeRunConfig()
        self.log_dir = f"{episode_dir}/evaluation/harness"
        self.kw = {"python": "py", "env": {}, **kw}
        self.launched = [] if launched is None else launched

    def episode(self):
        servers = self

        class Context:
            def __enter__(self):
                self.handle = FakeHandle(len(servers.launched))
                servers.launched.append(self.handle)
                return self.handle

            def __exit__(self, *exc):
                self.handle.stopped = True
        return Context()


def key(area="C", body="point", rig="r" * 64, servers=None):
    return lease.PoolKey.of(area, body, rig, servers or FakeServers())


def test_the_cold_pool_starts_a_fresh_server_for_every_episode_and_admits_it():
    servers, pool = FakeServers(), lease.ColdPool()
    assert pool.admitted is True
    for _ in range(2):
        with pool.lease(key(), servers) as handle:
            assert not handle.stopped
            assert pool.admit(key(), {"stage_sha256": "any"}) is None
        assert handle.stopped
    assert len(servers.launched) == 2


def test_the_pool_key_holds_area_body_rig_and_every_launch_flag_but_the_episodes_own_paths(tmp_path):
    """The key is what the server is launched with, read before start-up: two episodes that differ only in their own
    folders share it; a plug-in, a body argument, the sim config's content, the run config or the interpreter does
    not."""
    assert key() == key(servers=FakeServers(episode_dir="e2"))         # the episode's own start table, runs root
    assert len({key(), key(area="A"), key(body="go2"), key(rig="s" * 64)}) == 4
    assert key(servers=FakeServers(args=("--plugin", "x"))) != key(servers=FakeServers(args=("--plugin", "y")))
    assert key(servers=FakeServers(args=("--plugin", "x"))) != key()
    assert key(servers=FakeServers(args=("--body", "isolation_point"))) != key()
    assert key(servers=FakeServers(run_config=FakeRunConfig(max_walk_m=60.0))) != key()
    assert key(servers=FakeServers(python="other-py")) != key()
    assert key(servers=FakeServers(enable_oracle=True)) != key()
    one, two = tmp_path / "a" / "sim_config.json", tmp_path / "b" / "sim_config.json"
    for path, stop in ((one, True), (two, True)):
        path.parent.mkdir()
        path.write_text(json.dumps({"safety_stop": stop}))
    with_config = key(servers=FakeServers(args=("--config", str(one))))
    assert with_config == key(servers=FakeServers(args=("--config", str(two))))     # the same content, elsewhere
    two.write_text(json.dumps({"safety_stop": False}))
    assert with_config != key(servers=FakeServers(args=("--config", str(two))))


def test_the_pipeline_refuses_a_pool_that_is_not_admitted_before_anything_starts():
    planned = []
    ep = types.SimpleNamespace(pool=lease.WarmPool(supported=lambda backend, body: True))
    assert lease.WarmPool.admitted is False
    with pytest.raises(lease.WarmRefused, match=r"^WARM_NOT_ADMITTED: the WarmPool is not admitted to episode runs: "
                                                r"no test shows yet that an episode gives the same record cold and "
                                                r"warm; run it with the ColdPool"):
        pipeline.run(ep, planned.append)
    assert planned == []


def test_a_backend_without_a_warm_reset_is_refused_by_the_warm_pool():
    pool = lease.WarmPool(supported=lambda backend, body: False)
    with pytest.raises(lease.WarmRefused, match=r"^WARM_RESET_UNSUPPORTED: the kinematic backend declares no warm "
                                                r"reset for the go2 body; run it cold"):
        with pool.lease(key(), FakeServers()):
            pass


def test_the_warm_pool_keeps_one_server_per_key_and_drops_one_whose_identity_changed():
    servers, pool = FakeServers(), lease.WarmPool(supported=lambda backend, body: backend == "kinematic")
    with pool.lease(key(), servers) as first:
        pool.admit(key(), {"stage_sha256": "a"})
    with pool.lease(key(), servers) as again:
        pool.admit(key(), {"stage_sha256": "a"})            # the same identity it first loaded: admitted
    assert again is first and not first.stopped and len(servers.launched) == 1
    with pool.lease(key(), servers):
        with pytest.raises(lease.WarmRefused, match=r"^WARM_IDENTITY_CHANGED: the warm server of C reports another "
                                                    r"loaded identity than it first loaded"):
            pool.admit(key(), {"stage_sha256": "b"})
    assert first.stopped                                    # dropped: the next lease starts a fresh one
    with pool.lease(key(), servers) as fresh:
        assert fresh is not first
    with pool.lease(key(area="A"), servers) as elsewhere:
        assert elsewhere is not fresh
    pool.close()
    assert all(h.stopped for h in servers.launched) and len(servers.launched) == 3


def test_a_warm_server_is_not_lent_to_an_episode_it_was_not_launched_for():
    """The server binds the start table, runs root, log folder and run config at launch: a later episode with its own
    is refused (not served from the first episode's folders), and the warm server stays for its own."""
    pool, launched = lease.WarmPool(supported=lambda backend, body: True), []
    first = FakeServers(episode_dir="e1", launched=launched)
    with pool.lease(key(servers=first), first) as handle:
        pass
    second = FakeServers(episode_dir="e2", launched=launched)
    assert key(servers=second) == key(servers=first)
    with pytest.raises(lease.WarmRefused, match=r"^WARM_REBIND_UNSUPPORTED: the warm server of C was launched with "
                                                r"another episode's start table, runs root, log folder or run config"):
        with pool.lease(key(servers=second), second):
            pass
    assert not handle.stopped and len(launched) == 1
    pool.close()


def test_an_episode_that_fails_on_a_warm_server_drops_it():
    servers, pool = FakeServers(), lease.WarmPool(supported=lambda backend, body: True)
    with pytest.raises(ValueError):
        with pool.lease(key(), servers):
            raise ValueError("the episode failed")
    assert servers.launched[0].stopped
    with pool.lease(key(), servers) as handle:
        assert handle is servers.launched[1]


def test_the_warm_reset_flag_is_the_backend_registrys_for_the_body(monkeypatch):
    """``mapnav_eval.sim.backends.get(name).capabilities_for(body).warm_reset``, True only when it is True; an unknown
    backend (``get`` raises a ValueError, the sim package's SimRefusal), a registry without per-body flags and a
    harness without the registry declare none. A stub of the registry's shape stands in."""
    import mapnav_eval.sim as sim_pkg

    class Unknown(ValueError):
        pass

    def get(name):
        flags = {"kinematic": {"go2": True, "point": False}, "isaac51": {"go2": False}, "odd": {"go2": "yes"}}
        if name not in flags:
            raise Unknown(f"SIM-BACKEND: no simulator backend {name!r}")
        return types.SimpleNamespace(capabilities_for=lambda body: types.SimpleNamespace(warm_reset=flags[name][body]))
    stub = types.ModuleType("mapnav_eval.sim.backends")
    stub.get = get
    monkeypatch.setitem(sys.modules, "mapnav_eval.sim.backends", stub)
    monkeypatch.setattr(sim_pkg, "backends", stub, raising=False)
    assert [lease.warm_reset_supported(b, "go2") for b in ("kinematic", "isaac51", "odd", "gazebo")] == [
        True, False, False, False]
    assert lease.warm_reset_supported("kinematic", "point") is False
    stub.get = lambda name: types.SimpleNamespace(capabilities=types.SimpleNamespace(warm_reset=True))
    assert lease.warm_reset_supported("kinematic", "go2") is False          # backend-level flags only: not trusted
    monkeypatch.setitem(sys.modules, "mapnav_eval.sim.backends", None)          # import fails: no registry
    assert lease.warm_reset_supported("kinematic", "go2") is False


def test_the_warm_pool_reads_the_servers_body_against_the_real_registry():
    """The real kinematic backend: its point carrier has no exact state, so no warm reset (a warm reset of it does
    not match a cold one, test_replay_contract); its go2 body has one. The server's ``--body`` decides, and a server
    without one runs the server's default body."""
    from mapnav_eval.sim import backends, bodies
    assert backends.get("kinematic").capabilities_for("point").warm_reset is False
    assert backends.get("kinematic").capabilities_for("go2").warm_reset is True
    pool = lease.WarmPool()
    with pytest.raises(lease.WarmRefused, match=r"^WARM_RESET_UNSUPPORTED: the kinematic backend declares no warm "
                                                r"reset for the point body; run it cold"):
        with pool.lease(key(body="point"), FakeServers(args=("--body", "point"))):
            pass
    go2 = FakeServers(args=("--body", "go2"))
    with pool.lease(key(body="go2"), go2) as handle:
        assert handle is go2.launched[0]
    assert lease.server_body(FakeServers().args) == bodies.DEFAULT_SERVER_BODY
    with pool.lease(key(), FakeServers()):                                   # no --body: the server's default (go2)
        pass
    pool.close()
