"""The launch plan (``mapnav_eval.remote.plan``): every server option has a kind in the server's own declaration and
every MAPNAV_* variable the harness reads has a rule (drift checks); paths move to the site's copies with their
sha256, or are copied into the launch, or are refused; output folders get a folder of the launch; the environment
crosses by its rules, the tokens only inside the spec and never in its logged form; reset's run_dir comes back."""
import ast
import json
import os
from pathlib import Path

import pytest

from mapnav_eval.provenance import file_sha256, tree_sha256
from mapnav_eval.remote import link
from mapnav_eval.remote.plan import ENV_KINDS, ENV_RULES, OPTION_ACTIONS, SECRET, Plan, Refused, split_python_args
from mapnav_eval.remote.site import NODE_ENV, load
from mapnav_eval.sim import server as server_mod
from mapnav_eval.sim.launch import EVAL_SRC

from remote_support import REPO, site_dict

SRC = Path(EVAL_SRC) / "mapnav_eval"
TOKEN, ORACLE = "eval-token-" + "e" * 16, "oracle-token-" + "o" * 16


def py_args(*server_args, sock="/tmp/x.sock"):
    return ["-u", "-m", "mapnav_eval.sim.server", "--socket", sock, "--ready-file", sock + ".ready",
            *server_args]


def environ(**extra):
    return {"PYTHONPATH": EVAL_SRC, "MAPNAV_EVAL_TOKEN": TOKEN, "OMNI_KIT_ACCEPT_EULA": "YES",
            "PYTHONDONTWRITEBYTECODE": "1", **extra}


# ----- drift: the server's options and the harness's variables ------------------------------------------------------
def test_every_server_option_has_a_kind_and_nothing_else_has():
    ap = server_mod.build_parser()
    options = {}
    for action in ap._actions:
        for s in action.option_strings:
            if s not in ("-h", "--help"):
                options[s] = action
    assert set(options) == set(server_mod.OPTION_KINDS), set(options) ^ set(server_mod.OPTION_KINDS)
    for name, action in options.items():
        is_flag = action.nargs == 0
        assert is_flag == (server_mod.OPTION_KINDS[name] == "flag"), name
    assert set(server_mod.OPTION_KINDS.values()) <= set(OPTION_ACTIONS)


def test_a_new_server_option_without_a_kind_is_caught(monkeypatch):
    """The drift check above fails for a path option added to the parser alone, and the plan refuses it."""
    build = server_mod.build_parser

    def with_new_option():
        ap = build()
        ap.add_argument("--new-input-file", default=None)
        return ap
    monkeypatch.setattr(server_mod, "build_parser", with_new_option)
    with pytest.raises(AssertionError):
        test_every_server_option_has_a_kind_and_nothing_else_has()
    with pytest.raises(Refused, match="'--new-input-file' is no option of mapnav_eval.sim.server.OPTION_KINDS"):
        Plan(load(site_dict(Path("/tmp"))), py_args("--new-input-file", "/etc/hosts"), environ())


def _mapnav_names(path: Path) -> set:
    return {n.value for n in ast.walk(ast.parse(path.read_text()))
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value.startswith("MAPNAV_")
            and n.value.replace("_", "").isalnum() and n.value.upper() == n.value}


def test_every_mapnav_variable_of_the_harness_has_a_rule():
    """Each MAPNAV_* name written as a string in the harness (outside the remote package) is a variable a launch may
    carry, so it has a rule; and each rule names a variable the harness or the shim reads."""
    read = set()
    for p in SRC.rglob("*.py"):
        if "remote" not in p.relative_to(SRC).parts:
            read |= _mapnav_names(p)
    assert read, "the scan found no MAPNAV_* variable"
    assert read - set(ENV_RULES) == set(), read - set(ENV_RULES)
    assert {k for k in ENV_RULES if k.startswith("MAPNAV_")} - read == set(NODE_ENV)
    assert set(ENV_RULES.values()) <= set(ENV_KINDS)


# ----- the command line ---------------------------------------------------------------------------------------------
def test_the_python_arguments_launch_server_passes():
    assert split_python_args(["-u", "-m", "mapnav_eval.sim.server", "--socket", "s"]) == ["--socket", "s"]
    for bad, words in ((["-c", "print()"], "unsupported python argument '-c'"),
                       (["-u", "-m", "os"], "module os is not the simulator server"), (["-u"], "expected")):
        with pytest.raises(Refused, match=words):
            split_python_args(bad)


def test_inputs_are_checked_copied_or_refused(tmp_path):
    mirrored, own, elsewhere = tmp_path / "mirrored", tmp_path / "own", tmp_path / "elsewhere"
    for d in (mirrored, own, elsewhere, mirrored / "gt"):
        d.mkdir()
    (mirrored / "frame.json").write_text("{}")
    (mirrored / "gt" / "a.json").write_text("[1]")
    (own / "manifest.json").write_text("{}")
    (elsewhere / "start.json").write_text("{}")
    site = load(site_dict(tmp_path, mirror=[
        {"local": str(REPO), "remote": str(REPO), "mode": "verify"},
        {"local": str(mirrored), "remote": "/site/m", "mode": "verify"},
        {"local": str(own), "remote": "/site/own", "mode": "site"}]))
    plan = Plan(site, py_args("--backend", "kinematic", "--area-frame", str(mirrored / "frame.json"),
                              "--spawn-gt-dir", str(mirrored / "gt"), "--area-manifest=" + str(own / "manifest.json"),
                              "--start-table", str(elsewhere / "start.json"), "--runs-root", str(tmp_path / "runs"),
                              "--eval-dir", str(tmp_path / "ev"), "--no-save-frames", "--follower-params", '{"a": 1}'),
                environ())
    a = plan.args
    assert a[a.index("--area-frame") + 1] == "/site/m/frame.json"
    assert a[a.index("--spawn-gt-dir") + 1] == "/site/m/gt"
    assert a[a.index("--area-manifest") + 1] == "/site/own/manifest.json"
    assert a[a.index("--start-table") + 1] == f"{plan.launch_dir}/inputs{elsewhere / 'start.json'}"
    assert a[a.index("--runs-root") + 1] == f"{plan.launch_dir}/runs_root"
    assert a[a.index("--eval-dir") + 1] == f"{plan.launch_dir}/eval_dir"
    assert a[a.index("--socket") + 1] == plan.remote_socket and a[a.index("--ready-file") + 1] == \
        plan.remote_socket + ".ready"
    assert "--no-save-frames" in a and a[a.index("--follower-params") + 1] == '{"a": 1}'
    assert plan.local_socket == "/tmp/x.sock" and plan.local_ready == "/tmp/x.sock.ready"
    by_origin = {v["origin"]: v for v in plan.verify}
    assert by_origin["--area-frame"] == {"path": "/site/m/frame.json", "kind": "file", "origin": "--area-frame",
                                         "sha256": file_sha256(mirrored / "frame.json")}
    assert by_origin["--spawn-gt-dir"]["sha256"] == tree_sha256(mirrored / "gt")
    assert by_origin["PYTHONPATH"] == {"path": EVAL_SRC, "kind": "code", "origin": "PYTHONPATH",
                                       "sha256": link.digest(EVAL_SRC, "code")}
    assert plan.record == [{"path": "/site/own/manifest.json", "kind": "file", "origin": "--area-manifest"}]
    assert plan.stage == [str(elsewhere / "start.json")]
    assert plan.outputs == {"runs_root": (str(tmp_path / "runs"), f"{plan.launch_dir}/runs_root"),
                            "eval_dir": (str(tmp_path / "ev"), f"{plan.launch_dir}/eval_dir")}
    assert plan.argv[:4] == [site.python, "-u", "-m", "mapnav_eval.sim.server"] and plan.argv[4:] == a
    assert plan.backend == "kinematic" and plan.gpu_lock is None          # a CPU server holds no lock
    assert plan.host_argv[:5] == [site.python, "-I", "-B", "-u", "-c"] and repr(EVAL_SRC) in plan.host_argv[5]
    with pytest.raises(Refused, match="--start-table .*absent.json: no such file on this machine"):
        Plan(site, py_args("--start-table", str(tmp_path / "absent.json")), environ())
    with pytest.raises(Refused, match="--spawn-gt-dir .*: no such folder on this machine"):
        Plan(site, py_args("--spawn-gt-dir", str(mirrored / "frame.json")), environ())


def test_the_gpu_lock_follows_the_backend(tmp_path):
    site = load(site_dict(tmp_path, gpu_lock="/tmp/mapnav_gpu_{job}.lock"))
    assert Plan(site, py_args(), environ()).gpu_lock == "/tmp/mapnav_gpu_{job}.lock"          # isaac by default
    assert Plan(site, py_args("--backend", "isaac"), environ()).spec()["gpu_lock"] == "/tmp/mapnav_gpu_{job}.lock"
    assert Plan(site, py_args("--backend=kinematic"), environ()).spec()["gpu_lock"] is None


def test_the_command_lines_the_plan_refuses(tmp_path):
    site = load(site_dict(tmp_path))
    for args, words in ((["--backend"], "--backend needs a value"), (["positional"], "'positional' is no option"),
                        (["--no-save-frames=1"], "--no-save-frames takes no value")):
        with pytest.raises(Refused, match=words):
            Plan(site, py_args(*args), environ())
    with pytest.raises(Refused, match="has no --socket and --ready-file"):
        Plan(site, ["-u", "-m", "mapnav_eval.sim.server", "--backend", "kinematic"], environ())


# ----- the environment ----------------------------------------------------------------------------------------------
def test_the_environment_crosses_by_its_rules(tmp_path):
    asset = tmp_path / "go2"
    asset.mkdir()
    (asset / "go2.usd").write_text("usd")
    policy = tmp_path / "policy.pt"
    policy.write_text("pt")
    site = load(site_dict(tmp_path, mirror=[{"local": str(REPO), "remote": str(REPO), "mode": "verify"},
                                            {"local": str(asset), "remote": "/site/go2", "mode": "verify"}],
                          server_env={"XDG_CACHE_HOME": "/site/cache/{job}"}))
    env = environ(MAPNAV_ORACLE_TOKEN=ORACLE, MAPNAV_REPO=str(REPO), MAPNAV_GO2_USD=str(asset / "go2.usd"),
                  MAPNAV_GO2_POLICY=str(policy), MAPNAV_ISAAC_PYTHON="/here/isaac", MAPNAV_GPU_LOCK="/tmp/here.lock",
                  MAPNAV_GPU_LOCK_FD="7", MAPNAV_SIM_NODELIST="", MAPNAV_MACHINE="/here/machine.json",
                  HOME="/home/user", CUDA_VISIBLE_DEVICES="0", XDG_CACHE_HOME="/here/cache")
    plan = Plan(site, py_args(), env)
    assert plan.env == {"MAPNAV_EVAL_TOKEN": TOKEN, "MAPNAV_ORACLE_TOKEN": ORACLE, "OMNI_KIT_ACCEPT_EULA": "YES",
                        "PYTHONDONTWRITEBYTECODE": "1", "MAPNAV_REPO": str(REPO), "MAPNAV_GO2_USD": "/site/go2/go2.usd",
                        "MAPNAV_GO2_POLICY": f"{plan.launch_dir}/inputs{policy}", "PYTHONPATH": EVAL_SRC,
                        "MAPNAV_ISAAC_PYTHON": site.python, "XDG_CACHE_HOME": "/site/cache/{job}"}
    assert {"path": str(REPO), "kind": "exists", "sha256": "", "origin": "MAPNAV_REPO"} in plan.verify
    assert {"path": "/site/go2/go2.usd", "kind": "file", "sha256": file_sha256(asset / "go2.usd"),
            "origin": "MAPNAV_GO2_USD"} in plan.verify
    assert plan.stage == [str(policy)]
    shown = json.dumps(plan.redacted())
    assert TOKEN not in shown and ORACLE not in shown and shown.count(SECRET) == 2
    assert plan.spec()["env"]["MAPNAV_EVAL_TOKEN"] == TOKEN                  # the spec itself carries them
    assert "/site/cache/{job}" in plan.spec()["dirs"]
    with pytest.raises(Refused, match="MAPNAV_GO2_USD .* is not copied alone"):     # an asset folder: mirrored only
        Plan(load(site_dict(tmp_path)), py_args(), environ(MAPNAV_GO2_USD=str(asset / "go2.usd")))
    with pytest.raises(Refused, match="MAPNAV_REPO .* is under no folder the site"):
        Plan(load(site_dict(tmp_path)), py_args(), environ(MAPNAV_REPO=str(asset)))


def test_code_on_the_site_is_checked_and_plugins_come_from_it(tmp_path):
    plugins = tmp_path / "plugins"
    plugins.mkdir()
    (plugins / "my_plugin.py").write_text("")
    site = load(site_dict(tmp_path))
    both = os.pathsep.join([EVAL_SRC, str(plugins)])
    with pytest.raises(Refused, match=f"PYTHONPATH entry {plugins} is under no verify mirror"):
        Plan(site, py_args(), environ(PYTHONPATH=both))
    own = load(site_dict(tmp_path, mirror=[{"local": str(REPO), "remote": str(REPO), "mode": "verify"},
                                           {"local": str(plugins), "remote": "/site/plugins", "mode": "site"}]))
    with pytest.raises(Refused, match="is under no verify mirror"):              # code is never the site's own
        Plan(own, py_args(), environ(PYTHONPATH=both))
    gone = Plan(site, py_args(), environ(PYTHONPATH=os.pathsep.join([EVAL_SRC, str(tmp_path / "gone")])))
    assert gone.env["PYTHONPATH"] == EVAL_SRC and gone.notes == [f"PYTHONPATH entry {tmp_path / 'gone'} is no "
                                                                    "folder here: not sent"]
    with pytest.raises(Refused, match="is a file: the site checks code in folders only"):
        Plan(site, py_args(), environ(PYTHONPATH=os.pathsep.join([EVAL_SRC, str(plugins / "my_plugin.py")])))
    with pytest.raises(Refused, match="does not hold this harness"):
        Plan(site, py_args(), environ(PYTHONPATH=""))
    ok = load(site_dict(tmp_path, mirror=[{"local": str(REPO), "remote": str(REPO), "mode": "verify"},
                                          {"local": str(plugins), "remote": "/site/plugins", "mode": "verify"}]))
    plan = Plan(ok, py_args("--plugin", "my_plugin"), environ(PYTHONPATH=both))
    assert plan.env["PYTHONPATH"] == os.pathsep.join([EVAL_SRC, "/site/plugins"])
    assert plan.host_argv[5].count(repr(EVAL_SRC)) == 1
    with pytest.raises(Refused, match="--plugin os_path_plugin_nowhere is on no PYTHONPATH folder"):
        Plan(ok, py_args("--plugin", "os_path_plugin_nowhere"), environ(PYTHONPATH=both))
    with pytest.raises(Refused, match="--plugin json is on no PYTHONPATH folder"):     # not the environment's
        Plan(ok, py_args("--plugin", "json"), environ(PYTHONPATH=both))


# ----- the reply it rewrites ----------------------------------------------------------------------------------------
def test_resets_run_dir_comes_back_to_this_machines_run_folder(tmp_path):
    from mapnav_eval.sim import rpc
    plan = Plan(load(site_dict(tmp_path)), py_args("--runs-root", str(tmp_path / "runs")), environ())
    remote = plan.outputs["runs_root"][1]
    head = json.loads(rpc.encode({"ok": True, "result": {"run_id": "r1", "run_dir": remote + "/r1"}})[8:])
    new = plan.run_dir_reply(head)
    assert new["body"] == {"ok": True, "result": {"run_id": "r1", "run_dir": str(tmp_path / "runs" / "r1")}}
    assert head["body"]["result"]["run_dir"] == remote + "/r1"                 # the original header is untouched
    for elsewhere in ("/elsewhere/r", remote + "/../../../victim", remote + "/r/../../x", remote + "x", 7):
        moved = plan.run_dir_reply({"body": {"ok": True, "result": {"run_id": "r", "run_dir": elsewhere}},
                                    "blobs": []})
        assert moved["body"]["result"]["run_dir"] is None, elsewhere      # never a place outside the run folder here
    inside = plan.run_dir_reply({"body": {"ok": True, "result": {"run_id": "r", "run_dir": remote + "/a/../r"}},
                                 "blobs": []})
    assert inside["body"]["result"]["run_dir"] == str(tmp_path / "runs" / "r")      # normalised, then moved
    no_runs = Plan(load(site_dict(tmp_path)), py_args(), environ())
    assert no_runs.run_dir_reply(head)["body"]["result"]["run_dir"] is None
    assert plan.run_dir_reply({"body": {"ok": False, "error": "x"}, "blobs": []}) is None
    assert plan.run_dir_reply({"body": {"ok": True, "result": None}, "blobs": []}) is None


# ----- the run's own files, nested output folders, what ./mapnav machine can see ------------------------------------
def test_the_runs_own_files_are_copied_whatever_mirror_covers_them(tmp_path):
    """The runner's default experiments folder sits in the checkout, which a site mirrors in mode verify; the files it
    writes for a run are copied into the launch all the same (no site has them), while the repository's inputs
    beside them are still checked."""
    checkout = tmp_path / "checkout"
    run = checkout / "experiments" / "runs" / "d" / "r1" / "evaluation"
    run.mkdir(parents=True)
    for name in ("start.json", "sim_config.json", "world.json", "run_config.json"):
        (run / name).write_text("{}")
    (checkout / "data" / "truth").mkdir(parents=True)
    (checkout / "data" / "truth" / "frame.json").write_text("{}")
    site = load(site_dict(tmp_path, mirror=[{"local": str(REPO), "remote": str(REPO), "mode": "verify"},
                                            {"local": str(checkout), "remote": "/site/checkout", "mode": "verify"}]))
    plan = Plan(site, py_args("--start-table", str(run / "start.json"), "--config", str(run / "sim_config.json"),
                              "--kinematic-world", str(run / "world.json"), "--run-config", str(run / "run_config.json"),
                              "--area-frame", str(checkout / "data" / "truth" / "frame.json")), environ())
    a = plan.args
    for option, name in (("--start-table", "start.json"), ("--config", "sim_config.json"),
                         ("--kinematic-world", "world.json"), ("--run-config", "run_config.json")):
        assert a[a.index(option) + 1] == f"{plan.launch_dir}/inputs{run / name}", option
    assert sorted(plan.stage) == sorted(str(run / n) for n in ("start.json", "sim_config.json", "world.json",
                                                               "run_config.json"))
    assert a[a.index("--area-frame") + 1] == "/site/checkout/data/truth/frame.json"
    assert [v["origin"] for v in plan.verify] == ["PYTHONPATH", "--area-frame"]


def test_an_output_folder_inside_another_stays_inside_it_on_the_site(tmp_path):
    """--eval-dir inside --runs-root here is inside it on the site too, so the server's own refusal of that layout for
    a comparison run applies there as it does here."""
    plan = Plan(load(site_dict(tmp_path)), py_args("--runs-root", str(tmp_path / "runs"), "--eval-dir",
                                                   str(tmp_path / "runs" / "eval")), environ())
    runs = plan.outputs["runs_root"][1]
    assert plan.outputs["eval_dir"] == (str(tmp_path / "runs" / "eval"), runs + "/eval")
    assert plan.args[plan.args.index("--eval-dir") + 1] == runs + "/eval"
    apart = Plan(load(site_dict(tmp_path)), py_args("--eval-dir", str(tmp_path / "e"), "--runs-root",
                                                    str(tmp_path / "runs")), environ())
    assert apart.outputs["eval_dir"][1] == f"{apart.launch_dir}/eval_dir"
    assert apart.outputs["runs_root"][1] == f"{apart.launch_dir}/runs_root"


def test_what_a_site_layout_refuses_is_known_without_a_launch(tmp_path):
    from mapnav_eval.remote.plan import layout_problems
    asset = tmp_path / "go2" / "go2.usd"
    site = load(site_dict(tmp_path))
    launch = {"PYTHONPATH": EVAL_SRC, "MAPNAV_REPO": str(REPO), "MAPNAV_GO2_USD": str(asset), "HOME": "/x"}
    assert layout_problems(site, launch) == [f"MAPNAV_GO2_USD {asset} is under no folder the site loopback-test "
                                             "mirrors, and it is not copied alone: mirror its folder (the site's mirror)"]
    narrow = load(site_dict(tmp_path, mirror=[{"local": str(REPO / "data" / "truth"), "remote": "/t", "mode": "verify"}]))
    got = layout_problems(narrow, {"PYTHONPATH": EVAL_SRC, "MAPNAV_REPO": str(REPO)})
    assert got == [f"PYTHONPATH entry {EVAL_SRC} is under no verify mirror of the site loopback-test: code on the "
                   "site is checked by sha256 against this machine's",
                   f"MAPNAV_REPO {REPO} is under no folder the site loopback-test mirrors"]
    with pytest.raises(Refused, match=got[0]):                        # the same words as the launch's refusals
        Plan(narrow, py_args(), environ(MAPNAV_REPO=str(REPO), PYTHONPATH=EVAL_SRC))
    with pytest.raises(Refused, match=layout_problems(site, {"MAPNAV_REPO": str(tmp_path)})[0]):
        Plan(site, py_args(), environ(MAPNAV_REPO=str(tmp_path)))


def test_no_process_the_shim_starts_gets_the_tokens():
    from mapnav_eval.remote.plan import child_environment
    env = child_environment(environ(MAPNAV_ORACLE_TOKEN=ORACLE, HOME="/h"))
    assert "MAPNAV_EVAL_TOKEN" not in env and "MAPNAV_ORACLE_TOKEN" not in env and env["HOME"] == "/h"


def test_the_host_keeps_its_link_away_from_what_imports_print(tmp_path):
    """The host's command points stdout at stderr before it imports anything, so a module that prints at import time
    never writes into the link; only the host's own frames reach it."""
    import subprocess
    import sys
    from mapnav_eval.remote.plan import host_command
    src = tmp_path / "src"
    (src / "mapnav_eval" / "remote").mkdir(parents=True)
    (src / "mapnav_eval" / "__init__.py").write_text("print('noise at import')\n")
    (src / "mapnav_eval" / "remote" / "__init__.py").write_text("")
    (src / "mapnav_eval" / "remote" / "host.py").write_text(
        "import os\ndef main(link_out=None):\n    os.write(link_out, b'LINK')\n    print('noise in main')\n"
        "    return 0\n")
    r = subprocess.run(host_command(sys.executable, str(src)), capture_output=True, timeout=60)
    assert r.returncode == 0 and r.stdout == b"LINK", r
    assert b"noise at import" in r.stderr and b"noise in main" in r.stderr


def test_the_server_gets_none_of_the_sites_python_variables():
    from mapnav_eval.remote.host import server_environment
    site_env = {"PATH": "/bin", "PYTHONOPTIMIZE": "2", "PYTHONWARNINGS": "error", "PYTHONHOME": "/x",
                "PYTHONPATH": "/site/other", "MAPNAV_REPO": "/site/old", "VIRTUAL_ENV": "/v", "HOME": "/h"}
    env = server_environment(site_env, {"PYTHONPATH": "/site/harness", "PYTHONDONTWRITEBYTECODE": "1"}, {})
    assert env == {"PATH": "/bin", "HOME": "/h", "PYTHONPATH": "/site/harness", "PYTHONDONTWRITEBYTECODE": "1"}


def test_the_server_on_a_site_writes_no_bytecode_whoever_launches_it(tmp_path):
    plan = Plan(load(site_dict(tmp_path)), py_args(), {"PYTHONPATH": EVAL_SRC, "MAPNAV_EVAL_TOKEN": TOKEN})
    assert plan.spec()["env"]["PYTHONDONTWRITEBYTECODE"] == "1"


def test_the_package_is_named_in_one_place_in_remote():
    """The server's module, the shim's and the host's (their log lines), the host's file and its check that it came
    from the site's copy all derive from the package's name (link.PACKAGE, from its own module name): a rename of the
    package renames them. No other string of remote/'s code names the package (docstrings aside)."""
    import mapnav_eval
    from mapnav_eval.remote import host, plan, shim
    assert link.PACKAGE == plan.PACKAGE == mapnav_eval.__name__ and plan.SERVER_MODULE == server_mod.__name__
    assert os.path.samefile(Path(EVAL_SRC) / plan.HOST_FILE, host.__file__)
    assert plan.HOST_MODULE == host.MODULE == host.__name__ and shim.MODULE == shim.__name__
    assert f"import {plan.HOST_MODULE} as host" in plan.host_command("python", "/site/src")[-1]
    spelled = []
    for path in sorted(Path(link.__file__).parent.glob("*.py")):
        tree = ast.parse(path.read_text())
        docs = {id(n.body[0].value) for n in ast.walk(tree) if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef,
                ast.AsyncFunctionDef)) and n.body and isinstance(n.body[0], ast.Expr)}
        spelled += [f"{path.name}:{n.lineno}" for n in ast.walk(tree) if isinstance(n, ast.Constant)
                    and isinstance(n.value, str) and mapnav_eval.__name__ in n.value and id(n) not in docs]
    assert spelled == []
