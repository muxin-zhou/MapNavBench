"""A server launch of this machine as a launch on a site (``Plan``): the server's command line and environment moved to
the site, the inputs that go with them, and the spec the host receives.

Every server option is handled by its kind in the server's own declaration (``sim.server.OPTION_KINDS``):
- ``socket``, ``ready_file``: the shim serves the socket and writes the ready file here; the server on the site gets
  a socket of its own in the node's /tmp;
- ``run_file``: a file written for this run (the start table, the run config, ...): always copied into the launch's
  folder, whatever mirror covers it (the run's folder may sit inside a mirrored checkout, as the runner's default
  experiments folder does, but no site holds a copy of a file written for this run);
- ``input_file``, ``input_tree``: a path under a site's ``verify`` mirror becomes the site's copy, checked there by
  sha256 (``link.digest``: the file, or every file of the folder) before the server starts; under a ``site`` mirror,
  the site's own version, whose sha256 is recorded (not checked: it differs by design); under no mirror, it is copied
  into the launch's folder;
- ``output_dir``: a folder of the launch on the site, copied back here (``shim.SYNC_S``) and at the end (nothing
  deleted); an output folder inside another here is inside it on the site too, so the server sees the layout it would
  see here and applies its own rules to it (``--eval-dir`` inside ``--runs-root``);
- ``plugin``: the module must be found on a ``PYTHONPATH`` folder this plan checks;
- ``value``, ``flag``: passed on unchanged.
An option of no kind is refused: the drift tests make every server option declared.

Every variable of the environment is handled by its rule in ``ENV_RULES``; a variable of no rule stays on this machine
(the server gets the site's own environment instead). The tokens travel only inside the spec: never on a command line,
never in a log (``redacted``), never in the environment of a process the shim starts (``child_environment``).
"""
from __future__ import annotations

import importlib.machinery
import json
import os
import posixpath
import secrets
import time
from typing import Dict, List, Mapping, Optional

from ..paths import POLICY_NOT_IN_RELEASE
from ..sim.launch import EVAL_SRC, READY_SUFFIX
from ..sim.gpu import LOCK_ENV, LOCK_FD_ENV, uses_gpu
from ..sim.server import DEFAULT_BACKEND, OPTION_KINDS
from .link import EXIT_REFUSED, PACKAGE, VERSION, digest
from .site import NODE_ENV, Site

SERVER_MODULE = f"{PACKAGE}.sim.server"
HOST_MODULE = f"{PACKAGE}.remote.host"           # host.MODULE: the host does not import this module
HOST_FILE = HOST_MODULE.replace(".", "/") + ".py"  # under the site's copy of the harness (``Plan.host_src``)
SECRET = "<secret>"

# How each variable of the server's environment crosses to the site (every MAPNAV_* variable the harness reads is
# here: the drift tests check it). A variable of no rule is not sent.
ENV_RULES: Dict[str, str] = {
    "MAPNAV_EVAL_TOKEN": "secret",            # inside the spec only; never on a command line or in a log
    "MAPNAV_ORACLE_TOKEN": "secret",
    "MAPNAV_TOKEN_FD": "shim",                # the tokens' pipe on this machine: the shim reads it (sim.tokens)
    "MAPNAV_REPO": "folder",                  # the site's copy of the folder; its existence is checked there
    "MAPNAV_GO2_USD": "asset",                # the site's copy, checked by sha256; never copied (MANIFEST.tsv folder)
    "MAPNAV_GO2_POLICY": "file",              # the site's copy checked by sha256, or copied into the launch
    "MAPNAV_ISAAC_PYTHON": "site_python",     # always the site's python
    LOCK_ENV: "site_lock",                    # this machine's GPU lock: never sent (the host sets the site's own)
    LOCK_FD_ENV: "site_lock",
    "PYTHONPATH": "code",                     # each folder: the site's copy of its .py and .json files, by sha256
    "PYTHONDONTWRITEBYTECODE": "forward",
    "OMNI_KIT_ACCEPT_EULA": "forward",        # set by launch_server (params.USER_DECISIONS["omniverse_eula"])
    **{name: "shim" for name in NODE_ENV},    # the shim's own (a Slurm site's node choice): not sent
}
ENV_KINDS = ("secret", "folder", "asset", "file", "site_python", "site_lock", "code", "forward", "shim")
OPTION_ACTIONS = ("socket", "ready_file", "run_file", "input_file", "input_tree", "output_dir", "plugin", "value",
                  "flag")


class Refused(Exception):
    """A launch the shim will not start: exit status 78, a configuration error (``SimRefused``)."""


def new_launch_id() -> str:
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + secrets.token_hex(3)


def split_python_args(args: List[str]) -> List[str]:
    """The server's arguments from the Python arguments ``launch_server`` passes (``-u -m mapnav_eval.sim.server
    ARGS...``)."""
    i = 0
    while i < len(args) and args[i] != "-m":
        if args[i] not in ("-u", "-B", "-E", "-s", "-I"):
            raise Refused(f"unsupported python argument {args[i]!r}: expected '-u -m {SERVER_MODULE} ...'")
        i += 1
    if i + 1 >= len(args):
        raise Refused(f"expected '-u -m {SERVER_MODULE} ...' (the way launch_server starts the server)")
    if args[i + 1] != SERVER_MODULE:
        raise Refused(f"module {args[i + 1]} is not the simulator server ({SERVER_MODULE})")
    return list(args[i + 2:])


def host_command(python: str, host_src: str) -> List[str]:
    """The host on the site: its Isaac python, isolated (no PYTHONPATH, no user site) and writing no bytecode into
    the site's checkout (``-I`` ignores PYTHONDONTWRITEBYTECODE, so ``-B``), importing the site's copy of this
    harness. Before the host's own imports its stdout (the link) is kept as a descriptor of its own and stdout itself
    points at stderr, so nothing those imports print can reach the link. Python's start-up (the ``site`` module and
    the ``.pth`` files of the site's environment) runs before that and could still print to the link: the shim then
    ends the link at once (a corrupt link, exit 255). A copy of the harness the host cannot be imported from, or a
    host imported from elsewhere (a harness installed in the site's environment), is the site's configuration: exit
    ``EXIT_REFUSED``."""
    code = ("import os, sys; link_out = os.dup(1); os.dup2(2, 1); sys.stdout = sys.stderr; "
            f"sys.path.insert(0, {host_src!r})\n"
            f"try:\n    import {HOST_MODULE} as host\n"
            "    if not os.path.realpath(host.__file__).startswith(os.path.realpath(sys.path[0]) + os.sep):\n"
            "        raise ImportError('it is not in the copy: %s' % host.__file__)\n"
            "except Exception as exc:\n"
            "    print('refused: the site copy of the harness (%s) cannot be imported: %r' % (sys.path[0], exc), "
            f"file=sys.stderr); sys.exit({EXIT_REFUSED})\n"
            "sys.exit(host.main(link_out))")
    return [python, "-I", "-B", "-u", "-c", code]


def child_environment(environ: Mapping[str, str]) -> Dict[str, str]:
    """The environment of a process the shim starts (ssh, srun, rsync, bash, a local host): this machine's, without
    the secrets (``ENV_RULES``), which travel only inside the launch spec."""
    return {k: v for k, v in environ.items() if ENV_RULES.get(k) != "secret"}


def code_problem(site: Site, path: str) -> Optional[str]:
    """Why the site cannot run the code of folder ``path`` (None: it can): code runs on a site only from a ``verify``
    mirror, checked by sha256 against this machine's."""
    twin, mode = site.remote_path(path)
    if twin is None or mode != "verify":
        return (f"PYTHONPATH entry {path} is under no verify mirror of the site {site.name}: code on the site is "
                "checked by sha256 against this machine's")
    return None


def mirrored_problem(site: Site, name: str, path: str, *, alone: str = "") -> Optional[str]:
    """Why ``path`` (``name``) has no copy on the site (None: a mirror holds it); ``alone``: why it is not copied."""
    if site.remote_path(os.path.abspath(path))[0] is None:
        return f"{name} {path} is under no folder the site {site.name} mirrors" + (f", and {alone}" if alone else "")
    return None


ASSET_ALONE = "it is not copied alone: mirror its folder (the site's mirror)"


def layout_problems(site: Site, environ: Mapping[str, str]) -> List[str]:
    """What a launch with these variables (``PYTHONPATH``, ``MAPNAV_REPO``, ``MAPNAV_GO2_USD``, ...) would be refused
    for by the site's mirrors, by the rules ``Plan`` applies (``ENV_RULES``), without touching the site: for
    ``./mapnav machine``. Run files and inputs under no mirror are copied, so only these can stop a launch here."""
    out = []
    for name, value in environ.items():
        rule = ENV_RULES.get(name)
        if not value:
            continue
        if rule == "code":
            out += [p for p in (code_problem(site, os.path.abspath(e)) for e in value.split(os.pathsep) if e) if p]
        elif rule == "folder":
            out += [p for p in [mirrored_problem(site, name, value)] if p]
        elif rule == "asset":
            out += [p for p in [mirrored_problem(site, name, value, alone=ASSET_ALONE)] if p]
    return out


class Plan:
    """The server's command line and environment moved to the site, and the files that go with them."""

    def __init__(self, site: Site, py_args: List[str], environ: Mapping[str, str], launch_id: Optional[str] = None):
        self.site = site
        self.launch_id = launch_id or new_launch_id()
        self.launch_dir = f"{site.launch_root}/{self.launch_id}"
        self.remote_socket = f"/tmp/mapnav_sim_remote_{secrets.token_hex(5)}.sock"
        self.local_socket: Optional[str] = None
        self.local_ready: Optional[str] = None
        self.verify: List[dict] = []          # {path, kind, sha256, origin}: the site's copy must hold these bytes
        self.record: List[dict] = []          # {path, kind, origin}: the site's own version, its sha256 recorded
        self.stage: List[str] = []            # paths of this machine copied into <launch>/inputs/
        self.outputs: Dict[str, tuple] = {}   # key -> (this machine's folder, the launch's folder on the site)
        self.values: Dict[str, str] = {}
        self.plugins: List[str] = []
        self.notes: List[str] = []            # what the shim logs about the plan (nothing secret)
        server_args = split_python_args(list(py_args))
        self.code_local, code_remote = self._code_path(environ)
        self.host_src = self._host_src(code_remote)
        self.args = self._translate_args(self._parse_args(server_args))
        if not self.local_socket or not self.local_ready:
            raise Refused("the server command has no --socket and --ready-file (launch_server always passes both)")
        self._check_plugins()
        self.env = self._translate_env(environ, code_remote)
        self.backend = self.values.get("--backend", DEFAULT_BACKEND)
        self.gpu_lock = site.gpu_lock if uses_gpu(self.backend) else None
        self.argv = [site.python, "-u", "-m", SERVER_MODULE] + self.args
        self.host_argv = host_command(site.python, self.host_src)

    # ----- inputs -----------------------------------------------------------------------------------------------
    def input(self, value: str, kind: str, origin: str, stage: bool = True) -> str:
        """The site's path for an input of this machine ("file" or "tree"), with its check or its copy."""
        local = os.path.abspath(value)
        if not (os.path.isfile(local) if kind == "file" else os.path.isdir(local)):
            raise Refused(f"{origin} {value}: no such {'file' if kind == 'file' else 'folder'} on this machine"
                          + (f" ({POLICY_NOT_IN_RELEASE})" if origin == "MAPNAV_GO2_POLICY" else ""))
        remote, mode = self.site.remote_path(local)
        if remote is None:
            if not stage:
                raise Refused(mirrored_problem(self.site, origin, value, alone=ASSET_ALONE))
            return self.copy(value, origin)
        if mode == "verify":
            self.verify.append({"path": remote, "kind": kind, "sha256": digest(local, kind), "origin": origin})
        else:
            self.record.append({"path": remote, "kind": kind, "origin": origin})
        return remote

    def copy(self, value: str, origin: str) -> str:
        """The launch's copy of a file of this machine (``<launch>/inputs/<path>``), copied there by the shim."""
        local = os.path.abspath(value)
        if not os.path.isfile(local):
            raise Refused(f"{origin} {value}: no such file on this machine")
        try:
            open(local, "rb").close()
        except OSError as exc:
            raise Refused(f"{origin} {value}: cannot be read on this machine ({exc.strerror})") from None
        if local not in self.stage:
            self.stage.append(local)
        return f"{self.launch_dir}/inputs{local}"

    def _code_path(self, environ: Mapping[str, str]):
        local, remote = [], []
        for entry in dict.fromkeys(p for p in environ.get("PYTHONPATH", "").split(os.pathsep) if p):
            path = os.path.abspath(entry)          # relative to the shim's folder: the server's, launch_server's cwd
            if os.path.isfile(path):
                raise Refused(f"PYTHONPATH entry {entry} is a file: the site checks code in folders only")
            if not os.path.isdir(path):            # it imports nothing here, so the site gets nothing for it either
                self.notes.append(f"PYTHONPATH entry {entry} is no folder here: not sent")
                continue
            problem = code_problem(self.site, path)
            if problem:
                raise Refused(problem.replace(f"entry {path} ", f"entry {entry} ", 1))
            twin = self.site.remote_path(path)[0]
            self.verify.append({"path": twin, "kind": "code", "sha256": digest(path, "code"), "origin": "PYTHONPATH"})
            local.append(path)
            remote.append(twin)
        return local, remote

    def _host_src(self, code_remote: List[str]) -> str:
        """The site's copy of this harness (a checked PYTHONPATH folder): the host and the server run from it."""
        ours = os.path.realpath(EVAL_SRC)
        for local, remote in zip(self.code_local, code_remote):
            if os.path.realpath(local) == ours:
                return remote
        raise Refused(f"the server's PYTHONPATH does not hold this harness ({EVAL_SRC}), which launch_server puts "
                      "first: the site runs a copy of the code that launches it")

    def _check_plugins(self) -> None:
        for module in self.plugins:
            top = module.split(".")[0]
            if importlib.machinery.PathFinder.find_spec(top, self.code_local) is None:
                raise Refused(f"--plugin {module} is on no PYTHONPATH folder: the site imports a plug-in only from "
                              "the folders it checks")

    # ----- the command line -------------------------------------------------------------------------------------
    @staticmethod
    def _parse_args(args: List[str]) -> List[tuple]:
        """The server's arguments as (option, kind, value or None for a flag)."""
        out, i = [], 0
        while i < len(args):
            a = args[i]
            name, eq, value = a.partition("=")
            kind = OPTION_KINDS.get(name)
            if kind is None:
                raise Refused(f"server argument {a!r} is no option of {SERVER_MODULE}.OPTION_KINDS")
            if kind == "flag":
                if eq:
                    raise Refused(f"{name} takes no value")
                out.append((name, kind, None))
                i += 1
                continue
            if not eq:
                if i + 1 >= len(args):
                    raise Refused(f"{name} needs a value")
                value = args[i + 1]
                i += 1
            out.append((name, kind, value))
            i += 1
        return out

    def _place_outputs(self, parsed: List[tuple]) -> None:
        """Each output folder's folder on the site: ``<launch>/<key>``, or, for one inside another output folder here
        (as the server resolves paths), the same place inside that folder's."""
        given = [(name.lstrip("-").replace("-", "_"), os.path.abspath(value))
                 for name, kind, value in parsed if kind == "output_dir"]
        real = {key: os.path.realpath(local) for key, local in given}
        for key, local in sorted(given, key=lambda kv: len(real[kv[0]])):
            outer = [k for k, _ in given if k != key and k in self.outputs and _inside(real[key], real[k])]
            if outer:
                parent = max(outer, key=lambda k: len(real[k]))
                rest = os.path.relpath(real[key], real[parent])
                remote = self.outputs[parent][1] if rest == "." else f"{self.outputs[parent][1]}/{rest}"
            else:
                remote = f"{self.launch_dir}/{key}"
            self.outputs[key] = (local, remote)

    def _translate_args(self, parsed: List[tuple]) -> List[str]:
        self._place_outputs(parsed)
        out = []
        for name, kind, value in parsed:
            out += [name] if kind == "flag" else [name, self._translate_value(name, kind, value)]
        return out

    def _translate_value(self, name: str, kind: str, value: str) -> str:
        if kind == "socket":
            self.local_socket = os.path.abspath(value)
            return self.remote_socket
        if kind == "ready_file":
            self.local_ready = os.path.abspath(value)
            return self.remote_socket + READY_SUFFIX
        if kind == "output_dir":
            return self.outputs[name.lstrip("-").replace("-", "_")][1]
        if kind == "run_file":
            return self.copy(value, name)
        if kind in ("input_file", "input_tree"):
            return self.input(value, "file" if kind == "input_file" else "tree", name)
        if kind == "plugin":
            self.plugins.append(value)
            return value
        if kind == "value":
            self.values[name] = value
            return value
        raise Refused(f"{name}: option kind {kind!r} is not one of {OPTION_ACTIONS}")

    # ----- the environment --------------------------------------------------------------------------------------
    def _translate_env(self, environ: Mapping[str, str], code_remote: List[str]) -> Dict[str, str]:
        env: Dict[str, str] = {}
        for name, value in environ.items():
            rule = ENV_RULES.get(name)
            if rule in (None, "site_lock", "shim", "code", "site_python") or value == "":
                continue
            if rule in ("secret", "forward"):
                env[name] = value
            elif rule == "folder":
                if not os.path.isdir(value):
                    raise Refused(f"{name} {value}: no such folder on this machine")
                problem = mirrored_problem(self.site, name, value)
                if problem:
                    raise Refused(problem)
                twin = self.site.remote_path(os.path.abspath(value))[0]
                self.verify.append({"path": twin, "kind": "exists", "sha256": "", "origin": name})
                env[name] = twin
            elif rule in ("file", "asset"):
                env[name] = self.input(value, "file", name, stage=rule == "file")
            else:
                raise Refused(f"{name}: environment rule {rule!r} is not one of {ENV_KINDS}")
        env["PYTHONPATH"] = os.pathsep.join(code_remote)
        env["PYTHONDONTWRITEBYTECODE"] = "1"     # no bytecode in the site's checkout, whoever launches (as launch_server)
        env["MAPNAV_ISAAC_PYTHON"] = self.site.python
        env.update(self.site.server_env)     # the site's own settings (load refuses one that sets the launch's)
        return env

    # ----- what the host gets -----------------------------------------------------------------------------------
    def spec(self) -> dict:
        s = self.site
        return {"version": VERSION, "launch_id": self.launch_id, "site": s.name, "argv": self.argv, "env": self.env,
                "cwd": self.host_src, "socket": self.remote_socket, "ready_file": self.remote_socket + READY_SUFFIX,
                "dirs": [self.launch_dir] + [r for _, r in self.outputs.values()]
                + [v for v in s.server_env.values() if v.startswith("/")],
                "job_scratch": s.job_scratch, "verify": self.verify, "record": self.record,
                "gpu_lock": self.gpu_lock, "backend": self.backend,
                "heartbeat_timeout_s": s.heartbeat_timeout_s, "shutdown_grace_s": s.shutdown_grace_s}

    def redacted(self) -> dict:
        """The spec as logs show it: every secret replaced."""
        out = self.spec()
        out["env"] = {k: (SECRET if ENV_RULES.get(k) == "secret" else v) for k, v in out["env"].items()}
        return out

    def run_dir_reply(self, head: dict) -> Optional[dict]:
        """A ``reset`` reply header with its ``run_dir`` moved back to this machine's run folder (None: no run_dir to
        move), so the client writes its crash lines where this machine's copy of the run is. A run_dir that is not in
        the launch's run folder once normalised (``..``), or a launch without one, becomes None: the site never names a
        place on this machine for the client to write to."""
        body = head.get("body") or {}
        result = body.get("result") if body.get("ok") else None
        run_dir = result.get("run_dir") if isinstance(result, dict) else None
        if run_dir is None:
            return None
        new = json.loads(json.dumps(head))
        moved = None
        if isinstance(run_dir, str) and "runs_root" in self.outputs:
            local, remote = self.outputs["runs_root"]
            norm = posixpath.normpath(run_dir)
            if norm == remote or norm.startswith(remote + "/"):
                moved = local + norm[len(remote):]
        new["body"]["result"]["run_dir"] = moved
        return new


def _inside(path: str, folder: str) -> bool:
    return path == folder or path.startswith(folder.rstrip("/") + "/")


__all__ = ["ENV_KINDS", "ENV_RULES", "OPTION_ACTIONS", "Plan", "Refused", "SERVER_MODULE", "child_environment",
           "code_problem", "host_command", "layout_problems", "split_python_args"]
