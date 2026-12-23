"""``./mapnav parse-map``: parse a new map into the method's parse cache (owner decision R10: every method gets the raw
map and parses it itself; ``mapnav_toolkit.map_parse``).

    ./mapnav parse-map --map IMAGE [--model M] [--effort E] [--backend B] [--executable PATH] [--timeout-s S]
                       [--records DIR] [--cache DIR] [--show-prompt] [--allow-model-calls] [--machine PROFILE]
    ./mapnav parse-map --map IMAGE --from-record DIR [--cache DIR] [--machine PROFILE]

Without ``--allow-model-calls`` it is a dry run, free: it prints the parse's key (map image sha256, prompt sha256,
schema sha256, model, effort), its key id, whether the cache holds it already, whether our harnesses read that key,
the cost estimate and the money policy. With it, one paid model call (the owner's yes after the estimate, MAINTAINING
11.1), recorded under the profile's ``<experiments>/parses/<key id>-<UTC>/`` (or ``--records``). A map the cache holds
is never parsed again. ``--show-prompt`` prints the prompt as sent. ``--from-record DIR`` re-reads the parse from
the stored records of the call that made it, with no model call (``mapnav_agent.map_parsing.reread_parse``: a reply
the gateway misread before its fix 9cdd409c).

The call is method code: the runner starts ``python -m mapnav_agent.map_parsing`` as a process of its own (it imports
no method code, MAINTAINING 2.5), with the profile's method Python, this checkout's toolkit and agent core (and the
staged eval client, never the evaluator: fw-5) on its PYTHONPATH, the backend's CLI from the profile's ``cli`` unless
``--executable`` names one, and the runner's environment without any ``MAPNAV_*`` variable or PYTHONPATH (the
gateway strips provider keys from the CLI's own environment). Its output and exit status are the command's.
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import tempfile
from typing import Optional

from mapnav_agent.gateways import model_family
from mapnav_toolkit.map_parse import PARSE_STEP

from .exits import say_refused
from .paths import AGENT_SRC, REPO, TOOLKIT_SRC

COMMAND = "parse-map"
MODULE = "mapnav_agent.map_parsing"
RECORDS_FOLDER = "parses"           # under the profile's experiments folder


def add_parser(sub) -> None:
    p = sub.add_parser(COMMAND)
    p.add_argument("--map", required=True)
    p.add_argument("--model")
    p.add_argument("--effort")
    p.add_argument("--backend")
    p.add_argument("--executable")
    p.add_argument("--timeout-s", type=float)
    p.add_argument("--records")
    p.add_argument("--cache")
    p.add_argument("--show-prompt", action="store_true")
    p.add_argument("--allow-model-calls", action="store_true")
    p.add_argument("--from-record")
    p.add_argument("--machine")


def command(args, machine) -> list:
    """The argv of the parse call's process (absolute paths)."""
    cmd = [str(machine.method_python), "-B", "-m", MODULE, "--map", str(Path(args.map).absolute())]
    for flag, value in (("--model", args.model), ("--effort", args.effort), ("--backend", args.backend)):
        if value:
            cmd += [flag, value]
    if args.timeout_s is not None:
        cmd += ["--timeout-s", repr(args.timeout_s)]
    if args.cache:
        cmd += ["--cache", str(Path(args.cache).absolute())]
    family = model_family(args.model or PARSE_STEP.model)
    backend = args.backend or (family.backend if family else None)
    executable = args.executable or (str(machine.cli[backend]) if backend in machine.cli else None)
    if executable:
        cmd += ["--executable", executable]
    if args.records:
        cmd += ["--records", str(Path(args.records).absolute())]
    else:
        cmd += ["--records-root", str(Path(machine.experiments) / RECORDS_FOLDER)]
    if getattr(args, "from_record", None):
        cmd += ["--from-record", str(Path(args.from_record).absolute())]
    if args.show_prompt:
        cmd.append("--show-prompt")
    if args.allow_model_calls:
        cmd.append("--allow-model-calls")
    return cmd


def environment(client: Path, base: Optional[dict] = None) -> dict:
    """The parse call's environment: the runner's, without ``MAPNAV_*`` and PYTHONPATH, then this checkout's toolkit
    and agent core, and the staged eval client (``client``: ``mapnav_eval.layers.stage_client``) in place of the whole
    evaluation package, as its PYTHONPATH: this checkout's code, whatever the venv has installed, and none of the
    evaluator (the call is method code, fw-5)."""
    env = {k: v for k, v in (os.environ if base is None else base).items()
           if not k.startswith("MAPNAV_") and k != "PYTHONPATH"}
    env["PYTHONPATH"] = os.pathsep.join([str(TOOLKIT_SRC), str(AGENT_SRC), str(client)])
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def run(args, machine) -> int:
    if not Path(args.map).is_file():
        return say_refused(f"--map {args.map} is not a file")
    from mapnav_eval.layers import stage_client
    with tempfile.TemporaryDirectory(prefix="mapnav-parse-client-") as tmp:     # never in the experiments folder
        return subprocess.run(command(args, machine), env=environment(stage_client(Path(tmp) / "client")),
                              cwd=str(REPO)).returncode
