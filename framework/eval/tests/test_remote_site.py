"""The remote site schema (``mapnav_eval.remote.site``): a site is validated and a bad one refused in one line; a
path of this machine maps to the site's copy by the longest mirrored folder; the commands of each transport (local,
ssh, ssh and srun) and srun's node choice; the shipped template and examples are valid sites. No ssh runs here."""
import json
import re
import shlex

import pytest

from mapnav_eval.remote import site as site_mod
from mapnav_eval.remote.site import SiteError, load

from remote_support import REPO, site_dict

TIMED = ("--time=00:30:00", "--immediate=60")

TEMPLATE = REPO / "framework" / "eval" / "src" / "mapnav_eval" / "remote" / "loopback_site.json"
EXAMPLES = REPO / "framework" / "eval" / "records" / "remote_sim_2026-10-21" / "sites"


def test_a_loopback_site_loads_with_its_defaults(tmp_path):
    s = load(site_dict(tmp_path))
    assert (s.name, s.transport, s.ssh, s.srun, s.gpu_cap, s.gpus_per_job) == ("loopback-test", "local", "ssh", (),
                                                                                None, 1)
    assert (s.heartbeat_timeout_s, s.shutdown_grace_s, s.job_scratch, s.server_env) == (90.0, 60.0, None, {})
    assert s.as_dict() == site_dict(tmp_path)          # what a run records: the site as given


def test_a_site_names_the_isaac_image_its_server_runs_in(tmp_path):
    assert load(site_dict(tmp_path)).isaac_image_sha256 is None
    assert load({**site_dict(tmp_path), "isaac_image_sha256": "sha256:" + "c" * 64}).isaac_image_sha256 == "c" * 64


def test_a_site_file_and_its_refusals(tmp_path):
    good = tmp_path / "site.json"
    good.write_text(json.dumps(site_dict(tmp_path)))
    assert load(good).name == "loopback-test"
    with pytest.raises(SiteError, match=r"site file .*absent.json: No such file"):
        load(tmp_path / "absent.json")
    (tmp_path / "bad.json").write_text("{")
    with pytest.raises(SiteError, match="not JSON"):
        load(tmp_path / "bad.json")


@pytest.mark.parametrize("change, words", [
    ({"schema": "mapnav.sim_site/0"}, "schema 'mapnav.sim_site/0' is not 'mapnav.sim_site/1'"),
    ({"name": "a b"}, "name 'a b' must be letters"),
    ({"transport": "telnet"}, "transport 'telnet' is not one of"),
    ({"colour": "blue"}, "unknown keys ['colour']"),
    ({"python": "python3"}, "python must be an absolute path"),
    ({"mirror": []}, "mirror must be a non-empty list"),
    ({"mirror": [{"local": "/a", "remote": "/b"}]}, r"mirror\[0\] must be"),
    ({"mirror": [{"local": "/a", "remote": "/b", "mode": "trust"}]}, r"mirror\[0\].mode 'trust' is not one of"),
    ({"mirror": [{"local": "/a", "remote": "b", "mode": "verify"}]}, r"mirror\[0\].remote must be an absolute"),
    ({"mirror": [{"local": "/a", "remote": "/b", "mode": "verify"}, {"local": "/a/", "remote": "/c",
                                                                     "mode": "site"}]}, "names a local folder twice"),
    ({"launch_root": "launch"}, "launch_root must be an absolute path"),
    ({"gpu_lock": "/tmp/x_{node}.lock"}, "the only placeholder is '{job}'"),
    ({"ssh_host": "login1"}, "a local site takes no ['ssh_host']"),
    ({"srun": ["--partition=gpu"]}, "a local site takes no ['srun']"),
    ({"server_env": {"PYTHONPATH": "/x"}}, "server_env may not set ['PYTHONPATH']"),
    ({"server_env": {"MAPNAV_GO2_USD": "/x"}}, "server_env may not set ['MAPNAV_GO2_USD']"),
    ({"server_env": {"XDG_CACHE_HOME": 3}}, "server_env must be an object of text values"),
    ({"job_scratch": "/scratch/{job}/x"}, "'{job}' must appear once, in the last part only"),
    ({"job_scratch": "/scratch/x"}, "'{job}' must appear once, in the last part only"),
    ({"heartbeat_timeout_s": 15}, "heartbeat_timeout_s must be a number of at least 30"),
    ({"shutdown_grace_s": -1}, "shutdown_grace_s must be a number of at least 0"),
    ({"isaac_image_sha256": "abc"}, "isaac_image_sha256 must be the image's sha256 digest"),
    ({"isaac_image_sha256": 7}, "isaac_image_sha256 must be the image's sha256 digest"),
])
def test_a_bad_site_is_refused_in_one_line(tmp_path, change, words):
    with pytest.raises(SiteError) as info:
        load({**site_dict(tmp_path), **change})
    assert words in str(info.value) or __import__("re").search(words, str(info.value)), str(info.value)
    assert "\n" not in str(info.value)


def test_missing_keys_and_the_ssh_transports(tmp_path):
    d = site_dict(tmp_path)
    del d["gpu_lock"]
    with pytest.raises(SiteError, match=r"missing keys \['gpu_lock'\]"):
        load(d)
    with pytest.raises(SiteError, match="transport ssh needs ssh_host"):
        load({**site_dict(tmp_path), "transport": "ssh"})
    with pytest.raises(SiteError, match="transport ssh needs ssh_host"):
        load({**site_dict(tmp_path), "transport": "ssh", "ssh_host": "-oProxyCommand=x"})
    with pytest.raises(SiteError, match="transport ssh\\+srun needs srun"):
        load({**site_dict(tmp_path), "transport": "ssh+srun", "ssh_host": "login1"})
    with pytest.raises(SiteError, match=r"\['srun'\] belong to a site of transport ssh\+srun"):
        load({**site_dict(tmp_path), "transport": "ssh", "ssh_host": "login1", "srun": ["--x=1"]})
    with pytest.raises(SiteError, match="srun: --job-name=x \\(the shim's"):
        load({**site_dict(tmp_path), "transport": "ssh+srun", "ssh_host": "login1", "srun": ["--job-name=x", *TIMED]})
    cap = {"user": "u", "max_gpus": 2, "lock": str(tmp_path / "cap.lock")}
    s = load({**site_dict(tmp_path), "transport": "ssh+srun", "ssh_host": "login1", "srun": ["--gres=gpu:1", *TIMED],
              "gpu_cap": cap, "gpus_per_job": 1})
    assert s.gpu_cap == cap and s.gpus_per_job == 1
    for bad in ({"user": "u", "max_gpus": 0, "lock": "/x"}, {"user": "u", "max_gpus": 2},
                {"user": "u", "max_gpus": True, "lock": "/x"}, {"user": "u", "max_gpus": 2, "lock": "rel"}):
        with pytest.raises(SiteError, match="gpu_cap"):
            load({**site_dict(tmp_path), "transport": "ssh+srun", "ssh_host": "login1", "srun": list(TIMED),
                  "gpu_cap": bad})


@pytest.mark.parametrize("srun, words", [
    (["-wnode1"], "-wnode1 (write a short option alone"),                   # srun reads these as the shim's
    (["-xnode1"], "-xnode1 (write a short option alone"),
    (["-Jname"], "-Jname (write a short option alone"),
    (["-n2"], "-n2 (write a short option alone"),
    (["-vw", "node1"], "-vw (write a short option alone"),                  # -v and -w together
    (["-w", "node1"], "-w (the shim's"), (["-J", "x"], "-J (the shim's"), (["-n", "2"], "-n (the shim's"),
    (["--job=x"], "--job=x (the shim's"),                                   # an abbreviation srun accepts
    (["--node=n1"], "--node=n1 (the shim's"), (["--ntasks-per-node=2"], "--ntasks-per-node=2 (the shim's"),
    (["--gpus=1"], "--gpus=1 (the shim's, or the GPU cap could not count it)"),
    (["-G", "1"], "-G (the shim's, or the GPU cap could not count it)"),
    (["--gpus-per-task=1"], "--gpus-per-task=1 (the shim's"),
    (["--tres-per-task=gres/gpu:1"], "--tres-per-task=gres/gpu:1 (the shim's, or the GPU cap could not count it)"),
    (["--exclusive"], "--exclusive (the shim's, or the GPU cap"), (["--exclusive=user"], "--exclusive=user (the shim's"),
])
def test_srun_may_not_set_what_the_shim_sets_in_any_form(tmp_path, srun, words):
    with pytest.raises(SiteError) as info:
        load({**site_dict(tmp_path), "transport": "ssh+srun", "ssh_host": "login1", "srun": [*srun, *TIMED]})
    assert words in str(info.value) and "\n" not in str(info.value)


def test_a_slurm_site_needs_a_time_limit_and_immediate(tmp_path):
    def srun(*opts):
        return load({**site_dict(tmp_path), "transport": "ssh+srun", "ssh_host": "login1", "srun": list(opts)})
    with pytest.raises(SiteError, match="srun: no time limit .*; no --immediate"):
        srun("--partition=gpu")
    with pytest.raises(SiteError, match="srun: no --immediate: a job that cannot start would wait in the queue$"):
        srun("--time=04:00:00")
    with pytest.raises(SiteError, match="srun: no time limit"):
        srun("--time-min=10", "--immediate")                          # not the time limit
    assert srun("-t", "04:00:00", "-I", "--gres=gpu:1", "--gpus-per-node=1", "--nodes=1").srun[:2] == ("-t", "04:00:00")
    assert srun("--time=1:00:00", "--immediate=120", "--constraint=ada").srun[-1] == "--constraint=ada"


@pytest.mark.parametrize("srun, words", [
    (["--time=UNLIMITED", "--immediate"], "--time=UNLIMITED (the time limit must be finite and above zero"),
    (["--time=INFINITE", "--immediate"], "--time=INFINITE (the time limit must be finite"),
    (["--time=0", "--immediate"], "--time=0 (the time limit must be finite"),
    (["--time=00:00:00", "--immediate"], "--time=00:00:00 (the time limit must be finite"),
    (["-t", "INFINITE", "--immediate"], "-t INFINITE (the time limit must be finite"),
    (["-t", "0", "--immediate"], "-t 0 (the time limit must be finite"),
    (["--time", "60", "--immediate"], "--time (the time limit must be finite and above zero, written --time=VALUE)"),
])
def test_a_time_limit_must_be_finite(tmp_path, srun, words):
    with pytest.raises(SiteError) as info:
        load({**site_dict(tmp_path), "transport": "ssh+srun", "ssh_host": "login1", "srun": srun})
    assert words in str(info.value) and "\n" not in str(info.value)


@pytest.mark.parametrize("srun, words", [
    (["-I", "120"], "120 (srun would run it as the program"),                # -I takes only an attached value
    (["--partition", "gpu"], "gpu (srun would run it as the program"),
    (["-p"], "-p (its value is missing)"),
    (["-l"], "-l (it would break the link)"), (["--label"], "--label (it would break the link)"),
    (["-o", "out.txt"], "-o (it would break the link)"), (["--output=out.txt"], "--output=out.txt (it would break"),
    (["-i", "in.txt"], "-i (it would break the link)"), (["--input=none"], "--input=none (it would break"),
    (["--pty"], "--pty (it would break the link)"),
])
def test_srun_items_srun_would_misread_or_that_break_the_link_are_refused(tmp_path, srun, words):
    with pytest.raises(SiteError) as info:
        load({**site_dict(tmp_path), "transport": "ssh+srun", "ssh_host": "login1", "srun": [*TIMED, *srun]})
    assert words in str(info.value) and "\n" not in str(info.value)


def test_time_limits_in_slurms_forms_are_taken(tmp_path):
    for opts in (["--time=30"], ["--time=1:00:00"], ["-t", "04:00:00"], ["--time=2-00"], ["--time=1-12:00:00"]):
        site = load({**site_dict(tmp_path), "transport": "ssh+srun", "ssh_host": "login1",
                     "srun": [*opts, "--immediate=120", "-p", "gpu"]})
        assert site.srun[:len(opts)] == tuple(opts)


def test_site_paths_are_normalised(tmp_path):
    s = load({**site_dict(tmp_path), "launch_root": "/site/a/../launch/", "gpu_lock": "//tmp//x.lock",
              "mirror": [{"local": str(REPO) + "/./", "remote": "/site/code/../repo", "mode": "verify"}]})
    assert s.launch_root == "/site/launch" and s.gpu_lock == "/tmp/x.lock"
    assert (s.mirror[0].local, s.mirror[0].remote) == (str(REPO), "/site/repo")


def test_a_path_maps_to_the_sites_copy_by_the_longest_mirrored_folder(tmp_path):
    s = load({**site_dict(tmp_path), "mirror": [
        {"local": "/", "remote": "/site", "mode": "verify"},
        {"local": str(tmp_path / "scenes"), "remote": "/site/own_scenes", "mode": "site"},
        {"local": str(tmp_path / "scenes2"), "remote": "/elsewhere", "mode": "verify"}]})
    assert s.remote_path(str(tmp_path / "scenes" / "m.json")) == ("/site/own_scenes/m.json", "site")
    assert s.remote_path(str(tmp_path / "scenes")) == ("/site/own_scenes", "site")
    assert s.remote_path(str(tmp_path / "scenes2" / "x")) == ("/elsewhere/x", "verify")      # not a prefix match
    assert s.remote_path("/etc/hosts") == ("/site/etc/hosts", "verify")
    narrow = load({**site_dict(tmp_path), "mirror": [{"local": str(tmp_path / "a"), "remote": "/r", "mode": "verify"}]})
    assert narrow.remote_path(str(tmp_path / "ab")) == (None, None)
    (tmp_path / "a").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "a")
    assert narrow.remote_path(str(tmp_path / "link" / "f")) == ("/r/f", "verify")             # a link into it


def test_the_commands_of_each_transport(tmp_path):
    local = load(site_dict(tmp_path))
    host = ["/py", "-I", "-u", "-c", "print('x y')"]
    assert local.link_command(host, "j", {}) == host
    assert local.shell("mkdir -p /a") == ["bash", "-c", "mkdir -p /a"]
    assert local.rsync("x", local.at("/r/")) == ["rsync", "-a", "x", "/r/"]
    ssh = load({**site_dict(tmp_path), "transport": "ssh", "ssh_host": "login1", "ssh_options": ["-o", "BatchMode=yes"]})
    cmd = ssh.link_command(host, "j", {})
    assert cmd[:6] == ["ssh", "-T", "-e", "none", "-o", "BatchMode=yes"] and cmd[6] == "login1"
    assert shlex.split(cmd[7]) == ["exec", *host]                     # one quoted command for the remote shell
    assert ssh.rsync("-r", ssh.at("/r/"), "/l/") == ["rsync", "-a", "-e", "ssh -o BatchMode=yes", "-r", "login1:/r/",
                                                    "/l/"]
    srun = load({**site_dict(tmp_path), "transport": "ssh+srun", "ssh_host": "login1", "srun": ["--gres=gpu:1", *TIMED]})
    task = shlex.split(srun.link_command(host, "mapnav-sim-abc", {"MAPNAV_SIM_EXCLUDE": "nd-x1-006"})[-1])
    assert task == ["exec", "srun", "--gres=gpu:1", *TIMED, "--exclude=nd-x1-006", "--job-name=mapnav-sim-abc",
                    "--ntasks=1", "--unbuffered", *host]


def test_the_node_choice(tmp_path):
    srun = load({**site_dict(tmp_path), "transport": "ssh+srun", "ssh_host": "login1", "srun": list(TIMED)})
    assert srun.node_options({"MAPNAV_SIM_NODELIST": "nd-x1-005"}) == ["--nodelist=nd-x1-005"]
    assert srun.node_options({"MAPNAV_SIM_EXCLUDE": "nd-x1-[005-006],nd-x2-001"}) == [
        "--exclude=nd-x1-[005-006],nd-x2-001"]                             # exclusions only shrink the choice
    for several in ("nd-x1-[005-006]", "nd-x1-005,nd-x1-006"):             # a list would grow the request
        with pytest.raises(SiteError, match="is not one node name"):
            srun.node_options({"MAPNAV_SIM_NODELIST": several})
    with pytest.raises(SiteError, match="is not one node name"):
        srun.node_options({"MAPNAV_SIM_NODELIST": "ws; rm -rf /"})
    with pytest.raises(SiteError, match="is not a node list"):
        srun.node_options({"MAPNAV_SIM_EXCLUDE": "ws; rm -rf /"})
    with pytest.raises(SiteError, match="chooses a Slurm node; site loopback-test has transport local"):
        load(site_dict(tmp_path)).node_options({"MAPNAV_SIM_EXCLUDE": "n1"})


def test_what_this_machine_lacks_for_a_site(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    assert load(site_dict(tmp_path)).problems() == [
        "site loopback-test: rsync is not on PATH (copies and the link need it)"]
    ssh = load({**site_dict(tmp_path), "transport": "ssh", "ssh_host": "login1", "ssh": "/no/such/ssh"})
    assert ssh.problems()[1] == "site loopback-test: /no/such/ssh is not on PATH (copies and the link need it)"


def test_the_shipped_template_and_examples_are_valid_sites():
    """The loopback template (its python named by the user) and the original sites, converted to this schema: kept as
    examples of the schema, never read as configuration (they hold values of another site's set-up)."""
    template = json.loads(TEMPLATE.read_text())
    assert template["python"] == "<the Isaac Sim python of this machine>"
    with pytest.raises(SiteError, match="python must be an absolute path"):
        load(TEMPLATE)
    s = load({**template, "python": "/opt/isaac/python.sh"})
    assert s.transport == "local" and s.gpu_lock == "/tmp/mapnav_gpu.lock" and s.mirror[0].local == "/"
    from mapnav_eval.sim.gpu import GPU_LOCK
    assert s.gpu_lock == GPU_LOCK                    # the loopback site holds this machine's shared lock
    names = sorted(p.stem for p in EXAMPLES.glob("*.json"))
    assert names == ["lab", "lab-cpu", "login1", "login1-cpu"]
    for p in EXAMPLES.glob("*.json"):
        site = load(p)
        assert site.raw["note"].startswith("EXAMPLE"), p
        assert site.transport == "ssh+srun" and site_mod.JOB in site.gpu_lock, p
    srcs = [q for part in ("eval", "runner") for q in (REPO / "framework" / part / "src").rglob("*.py")]
    assert not [q for q in srcs if "remote_sim_2026-10-21/sites" in q.read_text()]      # nothing reads them


@pytest.mark.parametrize("srun, per_job, gpus", [
    (["--gres=gpu:rtx_6000_ada:1"], None, 1), (["-c", "2"], None, 0), (["-c", "2"], 0, 0),
    (["--gpus-per-node=a100:2", "--nodes=2"], None, 4), (["--gres=gpu:2,shard:1", "-N", "1-3"], 6, 6),
    (["-c", "2"], 1, "is not the 0 GPU(s) srun asks for"), (["--gres=gpu:2"], 1, "is not the 2 GPU(s)")])
def test_gpus_per_job_is_what_srun_asks_for(tmp_path, srun, per_job, gpus):
    """The GPUs a job holds against the cap are the ones its srun request asks for (``site.srun_gpus``): one fact,
    one home. gpus_per_job may repeat it and is refused when it says otherwise (review finding 19: it defaulted to 1,
    so a CPU site that left it out was counted as a GPU job, and one that asked for 2 GPUs as 1)."""
    extra = {} if per_job is None else {"gpus_per_job": per_job}
    data = {**site_dict(tmp_path, transport="ssh+srun", fakes=tmp_path), **extra}
    data["srun"] = srun + ["--time=00:10:00", "--immediate=60"]
    if isinstance(gpus, str):
        with pytest.raises(SiteError, match=re.escape(gpus)):
            load(data)
    else:
        assert load(data).gpus_per_job == gpus
