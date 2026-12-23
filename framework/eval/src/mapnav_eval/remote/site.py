"""A remote site: where a simulator server runs when this machine runs only the method. A site is a machine fact,
never a repository fact: the machine profile names it (the runner's ``sim_site``: an object, or the path of a site
file), and ``load`` validates it, refusing a bad one in one line (``SiteError``). This docstring is the schema's one
description.

    {"schema": "mapnav.sim_site/1",
     "name": "login1",                                   letters, digits, "_", "." and "-"
     "note": "...",                                  optional free text
     "transport": "ssh+srun",                        "local" | "ssh" | "ssh+srun"
     "ssh_host": "login1",                               ssh and ssh+srun only: the login host (an ssh config alias)
     "ssh": "ssh",                                   ssh and ssh+srun only, optional: the ssh client (default "ssh")
     "ssh_options": ["-o", "BatchMode=yes"],         ssh and ssh+srun only, optional
     "srun": ["--partition=gpu", "--gres=gpu:1",     ssh+srun only: the job's request, with its time limit and
              "--time=04:00:00", "--immediate=120"],   --immediate (both required); the shim adds --job-name,
                                                     --ntasks=1 and --unbuffered, and the node choice below
     "python": "/site/envs/isaacsim51/bin/python",   the site's Isaac Sim python: runs the host and the server
     "mirror": [{"local": "/here/map2world", "remote": "/site/code/map2world", "mode": "verify"},
                {"local": "/here/scenes/manifests", "remote": "/site/manifests", "mode": "site"}],
     "launch_root": "/site/remote_launch",           each launch gets <launch_root>/<launch id>/ on the site
     "gpu_lock": "/tmp/mapnav_gpu_{job}.lock",       the lock file on the site the host holds for a GPU server's life
     "gpu_cap": {"user": "...", "max_gpus": 2, "lock": "/here/.../login1.submit.lock"},     ssh+srun only, optional
     "gpus_per_job": 1,                              ssh+srun only, optional: counted against gpu_cap; always the
                                                     GPUs srun asks for (srun_gpus), so it may only repeat them
     "server_env": {"XDG_CACHE_HOME": "/site/cache/xdg"},     optional: the site's own settings for the server
     "job_scratch": "/scratch/<user>/remote_sim-{job}",       optional: a folder of the job's own, removed after it
     "heartbeat_timeout_s": 90,                      optional (default link.DEFAULT_HEARTBEAT_TIMEOUT_S, at least
                                                     3 x link.HEARTBEAT_S): the silence that ends a job, both ways
     "shutdown_grace_s": 60,                         optional (default DEFAULT_SHUTDOWN_GRACE_S): from the shutdown
                                                     call to SIGTERM
     "isaac_image_sha256": "<64 hex digits>"}        optional: the digest of the Isaac image the site's server runs in
                                                     (configs/images/); a run on the site records it, never this
                                                     machine's

- ``mirror``: the folders of this machine the site holds a copy of. A path under ``local`` is that path under
  ``remote`` on the site (the longest matching ``local`` wins). Mode ``verify``: the site's copy must hold the same
  bytes (sha256, checked on the site before the server starts); mode ``site``: the site's own version (a manifest
  whose paths name the site's stage), whose sha256 is recorded at each launch. An input under no mirror is copied
  into the launch's folder; code (``PYTHONPATH``) must be under a ``verify`` mirror.
- ``gpu_lock``: the host takes it (``sim.gpu.Hold``) before a GPU server starts and hands it to the server, which
  holds it for its life; refused at once when it is held (exit status 75). A local site is this machine: it names this
  machine's lock (``sim.gpu.GPU_LOCK``, or the machine profile's ``gpu_lock``; the runner refuses another); a Slurm
  site, whose scheduler gives each job its GPU, names a lock of the job's own (``{job}``), which the host removes
  afterwards.
- ``{job}`` in ``gpu_lock``, ``server_env`` and ``job_scratch`` is the Slurm job id on the site (``pid<pid>`` off
  Slurm); in ``job_scratch`` it appears once, in the last part.
- ``gpu_cap``: before each job the shim counts the GPUs ``user`` holds or asks for on the site (squeue), under
  ``lock`` on this machine, and refuses (exit status 75) when one more job would pass ``max_gpus`` or when the count
  cannot be read. Another launch holds ``lock`` until its job runs; the wait for it stays within the caller's ready
  timeout, less what the start needs (``shim.cap_wait``), and ends as 75 too. The count sees GPUs asked for per node
  only (squeue's ``%b``): the README's known limit.
- ``srun``: long options (``--name`` or ``--name=value``), or a short one alone (``-p``) with its value as the next
  item (``SRUN_SHORT_WITH_VALUE``); a short option with its value attached, several short options together, and an
  item srun would run as its program (``-I 120``: ``-I`` takes only an attached value) are refused, so that every
  option is read as srun reads it. It must set a finite time limit above zero (``--time=VALUE`` / ``-t VALUE``: no
  job outlives it; ``UNLIMITED``, ``INFINITE`` and ``0`` are refused) and ``--immediate`` (``-I``: a job that cannot
  start at once is not left waiting in the queue). It may not set what the shim sets (the job's name, its tasks, its
  nodes: ``SHIM_SRUN``, abbreviations included), nor ask for GPUs per job or per task (``--gpus``, ``-G``,
  ``--gpus-per-task``, ``--gpus-per-socket``, ``--tres-per-task``) or a whole node (``--exclusive``), which the GPU
  cap's count cannot see, nor break the link
  (``SRUN_LINK``: ``--label``, ``--input``, ``--output``, ``--pty`` and their short forms).
- ``server_env`` may not set what the launch sets (``plan.ENV_RULES``, any ``MAPNAV_*`` or ``PYTHON*`` variable).
- The node choice of a Slurm site comes from this machine's environment: ``MAPNAV_SIM_NODELIST``, one node name
  (srun's ``--nodelist``: pin a node whose caches are warm), and ``MAPNAV_SIM_EXCLUDE``, node names or ranges
  (``--exclude``), so a job's request, and with it the cap's count, never grows.
- Paths are absolute and normalised (``..`` resolved by name).
"""
from __future__ import annotations

import json
import os
import posixpath
import re
import shlex
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from .link import DEFAULT_HEARTBEAT_TIMEOUT_S, HEARTBEAT_S

SCHEMA = "mapnav.sim_site/1"
TRANSPORTS = ("local", "ssh", "ssh+srun")
MIRROR_MODES = ("verify", "site")
JOB = "{job}"
DEFAULT_SHUTDOWN_GRACE_S = 60.0       # the original design's (f45af49): the shutdown call, then SIGTERM after 60 s
NODE_ENV = {"MAPNAV_SIM_NODELIST": "--nodelist", "MAPNAV_SIM_EXCLUDE": "--exclude"}
# srun options a site may not set: the shim sets the job's name, its one task and its node choice, and the GPU cap
# counts only GPUs asked for per node (squeue's %b): never per task (--tres-per-task=gres/gpu:N) nor a whole node's
# (--exclusive, which can take every GPU of the node)
SHIM_SRUN = ("--job-name", "--ntasks", "--ntasks-per-node", "--unbuffered", "--nodelist", "--nodefile", "--exclude",
             "--gpus", "--gpus-per-task", "--gpus-per-socket", "--tres-per-task", "--exclusive")
SHIM_SRUN_SHORT = ("-J", "-n", "-w", "-F", "-x", "-G", "-u")
# a GPU in a gres item ("gpu", "gpu:2", "gpu:a100:2", "gres/gpu=2"), its count after it (none: one)
GPU_COUNT = re.compile(r"gpu(?::[A-Za-z0-9_.-]+)*[:=](\d+)")
SRUN_TIME = ("--time", "-t")              # required: the job's time limit, finite and above zero
SRUN_IMMEDIATE = ("--immediate", "-I")    # required: never left waiting in the queue
# srun's short options that take their value as the next item (srun --help, Slurm 23.02); any other item that is no
# option would be srun's program
SRUN_SHORT_WITH_VALUE = ("-A", "-B", "-c", "-C", "-d", "-D", "-e", "-G", "-i", "-J", "-L", "-m", "-M", "-n", "-N",
                         "-o", "-p", "-q", "-r", "-S", "-t", "-T", "-w", "-W", "-x")
# srun options that would break the link: a task label on every line (frames), the task's stdin or stdout moved to
# a file, a terminal between the host and the link
SRUN_LINK = ("--label", "--input", "--output", "--pty")
SRUN_LINK_SHORT = ("-l", "-i", "-o")
_SLURM_TIME = re.compile(r"^(?:(\d+)-)?(\d+)(?::(\d+))?(?::(\d+))?$")
KEYS = ("schema", "name", "note", "transport", "ssh_host", "ssh", "ssh_options", "srun", "python", "mirror",
        "launch_root", "gpu_lock", "gpu_cap", "gpus_per_job", "server_env", "job_scratch", "heartbeat_timeout_s",
        "shutdown_grace_s", "isaac_image_sha256")
REQUIRED = ("schema", "name", "transport", "python", "mirror", "launch_root", "gpu_lock")
SSH_ONLY = ("ssh_host", "ssh", "ssh_options")
SRUN_ONLY = ("srun", "gpu_cap", "gpus_per_job")
_NAME = re.compile(r"^[A-Za-z0-9_.-]+$")
_NODE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")              # one node name
_NODES = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.,\[\]-]*$")       # names and ranges
_HOST = re.compile(r"^[A-Za-z0-9_.@:\[\]-]+$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class SiteError(ValueError):
    """A site that cannot be used, in one line: what is wrong and where."""


@dataclass(frozen=True)
class Mirror:
    local: str
    remote: str
    mode: str


@dataclass(frozen=True)
class Site:
    """A validated site (``load``). ``raw``: the site as given, which a run records."""
    name: str
    transport: str
    python: str
    mirror: Tuple[Mirror, ...]
    launch_root: str
    gpu_lock: str
    ssh_host: Optional[str] = None
    ssh: str = "ssh"
    ssh_options: Tuple[str, ...] = ()
    srun: Tuple[str, ...] = ()
    gpu_cap: Optional[Dict] = None
    gpus_per_job: int = 1
    server_env: Dict[str, str] = field(default_factory=dict)
    job_scratch: Optional[str] = None
    heartbeat_timeout_s: float = DEFAULT_HEARTBEAT_TIMEOUT_S
    shutdown_grace_s: float = DEFAULT_SHUTDOWN_GRACE_S
    isaac_image_sha256: Optional[str] = None
    raw: Dict = field(default_factory=dict)

    # ----- paths ------------------------------------------------------------------------------------------------
    def remote_path(self, local: str) -> Tuple[Optional[str], Optional[str]]:
        """(the site's copy of a path of this machine, the mirror's mode), or (None, None): the longest mirrored
        folder holding the path as given, else as resolved (a link into a mirrored folder)."""
        for candidate in dict.fromkeys((os.path.abspath(local), os.path.realpath(local))):
            best = None
            for m in self.mirror:
                if _under(candidate, m.local) and (best is None or len(m.local) > len(best.local)):
                    best = m
            if best is not None:
                rest = candidate[len(best.local):].lstrip("/") if best.local != "/" else candidate.lstrip("/")
                return (os.path.join(best.remote, rest) if rest else best.remote), best.mode
        return None, None

    # ----- commands on this machine -----------------------------------------------------------------------------
    def shell(self, script: str) -> List[str]:
        """A short command on the site's login node (never compute)."""
        if self.transport == "local":
            return ["bash", "-c", script]
        return [self.ssh, "-T", *self.ssh_options, self.ssh_host, script]

    def rsync(self, *args: str) -> List[str]:
        """rsync between this machine and the site (``at`` names a path on the site)."""
        cmd = ["rsync", "-a"]
        if self.transport != "local":
            cmd += ["-e", shlex.join([self.ssh, *self.ssh_options])]
        return cmd + list(args)

    def at(self, path: str) -> str:
        return path if self.transport == "local" else f"{self.ssh_host}:{path}"

    def link_command(self, host_argv: List[str], job_name: str, environ: Mapping[str, str],
                     checks: str = "") -> List[str]:
        """The command whose stdin and stdout are the link: the host itself (local), through ssh, or through ssh and
        srun (a job of its own, ``node_options`` from ``environ``). ``checks`` (ssh+srun): the site's file tests, run
        by ``/bin/sh`` inside the job's step on its compute node before the host takes its place (``exec``), so that
        the login node runs nothing but srun (``shim.job_checks``)."""
        if self.transport == "local":
            return list(host_argv)
        task = list(host_argv)
        if self.transport == "ssh+srun":
            if checks:
                task = ["/bin/sh", "-c", checks + ' && exec "$@"', "sh", *task]
            task = ["srun", *self.srun, *self.node_options(environ), f"--job-name={job_name}", "--ntasks=1",
                    "--unbuffered", *task]
        return [self.ssh, "-T", "-e", "none", *self.ssh_options, self.ssh_host, "exec " + shlex.join(task)]

    def node_options(self, environ: Mapping[str, str]) -> List[str]:
        """srun's node choice from ``environ`` (``NODE_ENV``): pin a node whose caches are warm, or avoid a bad one.
        Only node names: the job's resources, and with them the cap's count, never change here."""
        opts = []
        for var, opt in NODE_ENV.items():
            value = environ.get(var, "")
            if not value:
                continue
            if self.transport != "ssh+srun":
                raise SiteError(f"{var} chooses a Slurm node; site {self.name} has transport {self.transport}")
            if var == "MAPNAV_SIM_NODELIST" and not _NODE.match(value):
                raise SiteError(f"{var}={value!r} is not one node name (a list or a range would grow the request)")
            if not _NODES.match(value):
                raise SiteError(f"{var}={value!r} is not a node list")
            opts.append(f"{opt}={value}")
        return opts

    def problems(self) -> List[str]:
        """What this machine lacks to use the site (its executables); the site itself is never contacted here."""
        out = []
        need = ["rsync"] + ([self.ssh] if self.transport != "local" else [])
        for exe in need:
            if shutil.which(exe) is None:
                out.append(f"site {self.name}: {exe} is not on PATH (copies and the link need it)")
        return out

    def as_dict(self) -> Dict:
        return dict(self.raw)


def _under(path: str, folder: str) -> bool:
    return folder == "/" or path == folder or path.startswith(folder + "/")


def _abs(where: str, value) -> str:
    if not isinstance(value, str) or not value.startswith("/"):
        raise SiteError(f"{where} must be an absolute path, not {value!r}")
    return posixpath.normpath(value).replace("//", "/", 1) if value.strip("/") else "/"


def srun_problems(srun: Tuple[str, ...]) -> List[str]:
    """What is wrong with a site's srun request (see the schema): options it may not set, options it writes in a form
    that is not read as srun reads it, and the required ones it lacks."""
    out, names = [], []
    previous = None
    for item in srun:
        value_of, previous = (previous if previous in SRUN_SHORT_WITH_VALUE else None), None
        if value_of is not None:                         # the value of the short option before it
            if value_of == "-t" and not _finite_time(item):
                out.append(f"-t {item} (the time limit must be finite and above zero)")
            continue
        if item.startswith("--"):
            name, _, value = item.partition("=")
            names.append(name)
            if any(full.startswith(name) for full in SHIM_SRUN) and name not in (SRUN_TIME + SRUN_IMMEDIATE):
                out.append(f"{item} (the shim's, or the GPU cap could not count it)")
            elif any(full.startswith(name) for full in SRUN_LINK) and name not in SRUN_TIME + SRUN_IMMEDIATE:
                out.append(f"{item} (it would break the link)")
            elif name in SRUN_TIME and not _finite_time(value):
                out.append(f"{item} (the time limit must be finite and above zero, written --time=VALUE)")
        elif item.startswith("-") and len(item) > 1:
            if len(item) != 2:
                out.append(f"{item} (write a short option alone, its value as the next item, or the long form)")
            elif item in SHIM_SRUN_SHORT:
                out.append(f"{item} (the shim's, or the GPU cap could not count it)")
            elif item in SRUN_LINK_SHORT:
                out.append(f"{item} (it would break the link)")
            names.append(item)
            previous = item
        else:
            out.append(f"{item} (srun would run it as the program: attach a long option's value, --opt=VALUE, or "
                       "give it after a short option that takes one)")
    if srun and srun[-1] in SRUN_SHORT_WITH_VALUE:
        out.append(f"{srun[-1]} (its value is missing)")
    if not any(n in SRUN_TIME for n in names):
        out.append("no time limit (--time=...): the job could outlive any run")
    if not any(n in SRUN_IMMEDIATE for n in names):
        out.append("no --immediate: a job that cannot start would wait in the queue")
    return out


def gpu_count(gres: str) -> int:
    """The GPUs of one gres list (``--gres``'s value, squeue's ``%b``): each item naming a GPU counts its number, one
    without a number."""
    total = 0
    for item in gres.split(","):
        if "gpu" in item:
            m = GPU_COUNT.search(item)
            total += int(m.group(1)) if m else 1
    return total


def srun_gpus(srun: Sequence[str]) -> int:
    """The GPUs a site's srun request asks for: per node (``--gres``, ``--gpus-per-node``, the only ways it may ask)
    times its nodes (``--nodes`` / ``-N``; a range counts its largest), so the GPU cap counts what Slurm allocates."""
    per_node, nodes, previous = 0, 1, None
    for item in srun:
        if previous == "-N":
            nodes = _node_count(item)
        name, _, value = item.partition("=")
        if name == "--gres":
            per_node += gpu_count(value)
        elif name == "--gpus-per-node":
            per_node += int(value.rsplit(":", 1)[-1]) if value.rsplit(":", 1)[-1].isdigit() else 1
        elif name == "--nodes":
            nodes = _node_count(value)
        previous = item
    return per_node * nodes


def _node_count(value: str) -> int:
    top = value.split("-")[-1].split(":")[0]
    return int(top) if top.isdigit() else 1


def _finite_time(value: str) -> bool:
    """A Slurm time limit (minutes, MM:SS, HH:MM:SS, D-HH[:MM[:SS]]) that is finite and above zero."""
    m = _SLURM_TIME.match(value)
    return m is not None and any(int(g) for g in m.groups() if g is not None)


def _str_list(where: str, value) -> Tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
        raise SiteError(f"{where} must be a list of non-empty strings")
    return tuple(value)


def _number(where: str, value, low: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < low:
        raise SiteError(f"{where} must be a number of at least {low:g}, not {value!r}")
    return float(value)


def _job_template(where: str, value: str, last_part_only: bool) -> str:
    parent, base = os.path.split(value)
    if last_part_only and (JOB in parent or base.count(JOB) != 1):
        raise SiteError(f"{where} {value!r}: '{JOB}' must appear once, in the last part only")
    if "{" in value.replace(JOB, "") or "}" in value.replace(JOB, ""):
        raise SiteError(f"{where} {value!r}: the only placeholder is '{JOB}'")
    return value


def load(source, where: Optional[str] = None) -> Site:
    """A site from a site file (a path) or an object (the machine profile's inline ``sim_site``); ``where`` names it in
    a refusal. SiteError, in one line, for anything the schema above does not allow."""
    if isinstance(source, (str, os.PathLike)):
        path = Path(os.path.expanduser(str(source)))
        where = where or f"site file {path}"
        try:
            data = json.loads(path.read_text())
        except OSError as exc:
            raise SiteError(f"{where}: {exc.strerror or exc}") from None
        except ValueError as exc:
            raise SiteError(f"{where}: not JSON ({exc})") from None
    else:
        data, where = source, where or "site"
    if not isinstance(data, dict):
        raise SiteError(f"{where}: a site is a JSON object")
    from .plan import ENV_RULES           # what the launch sets: a site's server_env may not set it
    unknown = sorted(set(data) - set(KEYS))
    if unknown:
        raise SiteError(f"{where}: unknown keys {unknown} (known: {list(KEYS)})")
    missing = [k for k in REQUIRED if k not in data]
    if missing:
        raise SiteError(f"{where}: missing keys {missing}")
    if data["schema"] != SCHEMA:
        raise SiteError(f"{where}: schema {data['schema']!r} is not {SCHEMA!r}")
    name = data["name"]
    if not isinstance(name, str) or not _NAME.match(name):
        raise SiteError(f"{where}: name {name!r} must be letters, digits, '_', '.' or '-'")
    where = f"{where} ({name})" if "(" not in where else where
    transport = data["transport"]
    if transport not in TRANSPORTS:
        raise SiteError(f"{where}: transport {transport!r} is not one of {list(TRANSPORTS)}")
    if "note" in data and not isinstance(data["note"], str):
        raise SiteError(f"{where}: note must be text")
    kw: Dict = {}
    if transport == "local":
        wrong = [k for k in SSH_ONLY + SRUN_ONLY if k in data]
        if wrong:
            raise SiteError(f"{where}: a local site takes no {wrong}")
    else:
        host = data.get("ssh_host")
        if not isinstance(host, str) or not _HOST.match(host) or host.startswith("-"):
            raise SiteError(f"{where}: transport {transport} needs ssh_host, a host name or ssh config alias")
        kw["ssh_host"] = host
        if "ssh" in data:
            if not isinstance(data["ssh"], str) or not data["ssh"]:
                raise SiteError(f"{where}: ssh must name the ssh client")
            kw["ssh"] = os.path.expanduser(data["ssh"])
        kw["ssh_options"] = tuple(os.path.expanduser(o) for o in _str_list(f"{where}: ssh_options",
                                                                           data.get("ssh_options", [])))
    if transport == "ssh+srun":
        if "srun" not in data:
            raise SiteError(f"{where}: transport ssh+srun needs srun, the job's request")
        srun = _str_list(f"{where}: srun", data["srun"])
        wrong = srun_problems(srun)
        if wrong:
            raise SiteError(f"{where}: srun: " + "; ".join(wrong))
        kw["srun"] = srun
        cap = data.get("gpu_cap")
        if cap is not None:
            if not isinstance(cap, dict) or set(cap) != {"user", "max_gpus", "lock"}:
                raise SiteError(f"{where}: gpu_cap must be null or {{\"user\", \"max_gpus\", \"lock\"}}")
            if not isinstance(cap["user"], str) or not _NAME.match(cap["user"]):
                raise SiteError(f"{where}: gpu_cap.user {cap['user']!r} is not a user name")
            if isinstance(cap["max_gpus"], bool) or not isinstance(cap["max_gpus"], int) or cap["max_gpus"] < 1:
                raise SiteError(f"{where}: gpu_cap.max_gpus must be a whole number of at least 1")
            kw["gpu_cap"] = {"user": cap["user"], "max_gpus": cap["max_gpus"],
                             "lock": _abs(f"{where}: gpu_cap.lock", os.path.expanduser(str(cap["lock"])))}
        asked = srun_gpus(srun)
        per_job = data.get("gpus_per_job", asked)
        if isinstance(per_job, bool) or not isinstance(per_job, int) or per_job < 0:
            raise SiteError(f"{where}: gpus_per_job must be a whole number of at least 0")
        if per_job != asked:
            raise SiteError(f"{where}: gpus_per_job {per_job} is not the {asked} GPU(s) srun asks for "
                            "(--gres, --gpus-per-node, times --nodes): leave it out, or make it the same")
        kw["gpus_per_job"] = asked
    elif transport == "ssh" and any(k in data for k in SRUN_ONLY):
        raise SiteError(f"{where}: {[k for k in SRUN_ONLY if k in data]} belong to a site of transport ssh+srun")
    python = _abs(f"{where}: python", data["python"])
    mirror = data["mirror"]
    if not isinstance(mirror, list) or not mirror:
        raise SiteError(f"{where}: mirror must be a non-empty list of {{\"local\", \"remote\", \"mode\"}}")
    rows = []
    for i, row in enumerate(mirror):
        if not isinstance(row, dict) or set(row) != {"local", "remote", "mode"}:
            raise SiteError(f"{where}: mirror[{i}] must be {{\"local\", \"remote\", \"mode\"}}")
        if row["mode"] not in MIRROR_MODES:
            raise SiteError(f"{where}: mirror[{i}].mode {row['mode']!r} is not one of {list(MIRROR_MODES)}")
        local = os.path.expanduser(row["local"]) if isinstance(row["local"], str) else row["local"]
        rows.append(Mirror(_abs(f"{where}: mirror[{i}].local", local),
                           _abs(f"{where}: mirror[{i}].remote", row["remote"]), row["mode"]))
    locals_ = [r.local for r in rows]
    if len(set(locals_)) != len(locals_):
        raise SiteError(f"{where}: mirror names a local folder twice")
    launch_root = _abs(f"{where}: launch_root", data["launch_root"])
    gpu_lock = _job_template(f"{where}: gpu_lock", _abs(f"{where}: gpu_lock", data["gpu_lock"]), False)
    server_env = data.get("server_env", {})
    if not isinstance(server_env, dict) or not all(isinstance(k, str) and isinstance(v, str)
                                                   for k, v in server_env.items()):
        raise SiteError(f"{where}: server_env must be an object of text values")
    taken = sorted(k for k in server_env if k in ENV_RULES or k.startswith(("MAPNAV_", "PYTHON")))
    if taken:
        raise SiteError(f"{where}: server_env may not set {taken}: the launch sets them")
    for k, v in server_env.items():
        _job_template(f"{where}: server_env.{k}", v, False)
    scratch = data.get("job_scratch")
    if scratch is not None:
        scratch = _job_template(f"{where}: job_scratch", _abs(f"{where}: job_scratch", scratch), True)
    beat = _number(f"{where}: heartbeat_timeout_s", data.get("heartbeat_timeout_s", DEFAULT_HEARTBEAT_TIMEOUT_S),
                   3 * HEARTBEAT_S)
    grace = _number(f"{where}: shutdown_grace_s", data.get("shutdown_grace_s", DEFAULT_SHUTDOWN_GRACE_S), 0.0)
    image = data.get("isaac_image_sha256")
    if image is not None:
        image = image.removeprefix("sha256:") if isinstance(image, str) else image
        if not isinstance(image, str) or not _SHA256.match(image):
            raise SiteError(f"{where}: isaac_image_sha256 must be the image's sha256 digest (64 lowercase hex "
                            "digits, optionally after sha256:)")
    return Site(name=name, transport=transport, python=python, mirror=tuple(rows), launch_root=launch_root,
                gpu_lock=gpu_lock, server_env=dict(server_env), job_scratch=scratch, heartbeat_timeout_s=beat,
                shutdown_grace_s=grace, isaac_image_sha256=image, raw=json.loads(json.dumps(data)), **kw)


__all__ = ["JOB", "KEYS", "MIRROR_MODES", "Mirror", "NODE_ENV", "SCHEMA", "Site", "SiteError", "TRANSPORTS", "load",
           "srun_problems"]
