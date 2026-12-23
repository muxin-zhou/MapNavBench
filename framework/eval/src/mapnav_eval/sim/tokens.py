"""The eval and oracle tokens from the runner to the simulator server, through an inherited pipe (fw-5, sandbox L0).

The same user can read every one of its processes' ``/proc/<pid>/environ`` and ``/proc/<pid>/cmdline``, so a token in
the server's environment or on its command line is readable by the method. ``launch_server`` writes the tokens into a
pipe, closes its write end, and the server inherits the read end; the environment names only the descriptor's number
(``TOKEN_FD_ENV``), which is no secret. The server reads the pipe once at start (``read_tokens``) and closes it.

``read_tokens`` still takes the two variables of before (``EVAL_ENV``, ``ORACLE_ENV``) when no descriptor is named:
the remote host on a site starts its server with them, from the launch spec the shim sends it (``remote.plan``); that
server runs on the site, where no method runs. The shim itself reads the pipe (``environ_with_tokens``), so the
tokens reach its plan and nothing on this machine holds them in an environment.
"""
from __future__ import annotations

import json
import os
from typing import Dict, MutableMapping, Tuple

TOKEN_FD_ENV = "MAPNAV_TOKEN_FD"        # the inherited descriptor's number: no secret
EVAL_ENV = "MAPNAV_EVAL_TOKEN"          # a site's server (remote.host), from the launch spec only
ORACLE_ENV = "MAPNAV_ORACLE_TOKEN"


class TokenPipeError(RuntimeError):
    """TOKEN_PIPE: the descriptor ``TOKEN_FD_ENV`` names is not a readable token pipe."""


def token_pipe(eval_token: str, oracle_token: str = "") -> int:
    """A pipe holding the tokens as JSON, its write end closed: returns the read end, to pass to the server
    (``pass_fds``) and to close in this process once it has started. The tokens are 32 hex characters each, far under
    a pipe's buffer, so the write never blocks."""
    read_fd, write_fd = os.pipe()
    try:
        os.write(write_fd, json.dumps({"eval": eval_token, "oracle": oracle_token}).encode())
    finally:
        os.close(write_fd)
    return read_fd


def read_tokens(environ: MutableMapping[str, str]) -> Tuple[str, str]:
    """(eval token, oracle token) from the pipe ``TOKEN_FD_ENV`` names, read once and closed; or, with no descriptor
    named, from ``EVAL_ENV`` and ``ORACLE_ENV`` (a site's server). Every one of the three variables is removed from
    ``environ``, so nothing this process starts inherits them. A named descriptor that is not a token pipe raises
    TokenPipeError."""
    fd_text = environ.pop(TOKEN_FD_ENV, "")
    env_tokens = environ.pop(EVAL_ENV, ""), environ.pop(ORACLE_ENV, "")
    if not fd_text:
        return env_tokens
    try:
        fd = int(fd_text)
        chunks = []
        while True:
            chunk = os.read(fd, 4096)
            if not chunk:
                break
            chunks.append(chunk)
        os.close(fd)
        doc = json.loads(b"".join(chunks))
        return str(doc.get("eval") or ""), str(doc.get("oracle") or "")
    except (ValueError, OSError) as exc:
        raise TokenPipeError(f"TOKEN_PIPE: {TOKEN_FD_ENV}={fd_text} is not a readable token pipe ({exc}); start the "
                             "server through mapnav_eval.sim.launch_server, which passes it") from None


def environ_with_tokens(environ: MutableMapping[str, str]) -> Dict[str, str]:
    """The tokens read out of ``environ`` (``read_tokens``: its pipe, the three variables removed from it), and a copy
    of what is left with them as ``EVAL_ENV`` and ``ORACLE_ENV`` (the oracle one only when set): the remote shim's
    launch plan, which carries them inside the launch spec only."""
    eval_token, oracle_token = read_tokens(environ)
    env = dict(environ)
    if eval_token:
        env[EVAL_ENV] = eval_token
    if oracle_token:
        env[ORACLE_ENV] = oracle_token
    return env


__all__ = ["EVAL_ENV", "ORACLE_ENV", "TOKEN_FD_ENV", "TokenPipeError", "environ_with_tokens", "read_tokens",
           "token_pipe"]
