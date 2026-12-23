"""The perception model files of a semantics configuration on this machine, and the one command that downloads any.

    ./mapnav models [--semantics FILE] [--fetch] [--machine PROFILE]

Without ``--fetch`` it lists every file the configuration's manifests declare (``inputs.model_files``) with its
source (shipped next to the configuration, the machine's file store, the model cache's hub snapshot), where it is and
whether it is there, and what is still missing with its fix; it downloads nothing. With ``--fetch`` it downloads each
file-store file that is not there yet from its ``sources`` URL into the file store, ``<file_store>/sha256/<hex>/
<file>``: a URL whose path names a sha256 (as OpenAI's CLIP files' do) must name the manifest's before anything is
downloaded; every request is https: a redirect to anything else is refused at its hop, before it is followed; the
bytes go to a temporary file in that folder (created as any new file, under the umask), are checked against the
manifest's sha256 while they arrive, and the file is renamed into place only when they match (else it is deleted).
A file that fails (its bytes, the network, the disk) is reported and the others are still fetched; the command then
exits EXIT_FAILED. Hub files are never fetched here: their ``hf download`` commands are printed. Nothing else
downloads model files; building the inputs never does.
"""
from __future__ import annotations

import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import secrets
from typing import Callable, Optional
import urllib.parse
import urllib.request

from . import inputs as inputs_mod
from .exits import EXIT_FAILED, EXIT_OK, say_refused
from .machine import Machine

COMMAND = "models"
TIMEOUT_S = 60.0                                   # per network read
CHUNK = 1 << 20
DIGEST_SEGMENT_RE = re.compile(r"^[0-9a-f]{64}$")


def add_parser(sub) -> None:
    p = sub.add_parser(COMMAND)
    p.add_argument("--semantics")
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--machine")


def config_path(value: Optional[str]) -> Path:
    """The configuration a command names (``--semantics``), else the committed one; a named one must exist."""
    if value is None:
        return inputs_mod.SEMANTICS_CONFIG
    path = Path(value)
    if not path.is_file():
        raise ValueError(f"--semantics {value} is not a file")
    return path.absolute()


def url_digest(url: str) -> Optional[str]:
    """The sha256 a URL's path names as one of its segments (64 hex digits), if one."""
    segments = [s for s in urllib.parse.urlsplit(url).path.split("/") if DIGEST_SEGMENT_RE.match(s)]
    return segments[-1] if segments else None


def listing(machine: Machine, config: Path) -> dict:
    """Every declared file with its source, place and presence, and the missing ones' fixes."""
    doc = inputs_mod.read_config(config)
    files = inputs_mod.model_files(doc, machine.model_cache_dir(), machine.file_store_dir(), config)
    rows = [{"role": f.role, "file": f.name, "source": f.source, "path": str(f.path), "sha256": f.sha256,
             "present": f.path.is_file(), **({"url": f.url} if f.url else {})}
            for files_of_role in files.values() for f in files_of_role]
    return {"semantics": str(config), "file_store": str(machine.file_store_dir()),
            "model_cache": str(machine.model_cache_dir()), "files": rows,
            "missing": inputs_mod.missing_semantics(machine, config)}


class HttpsRedirects(urllib.request.HTTPRedirectHandler):
    """Follows a redirect only to an https URL: any other is refused at its hop (ValueError), before it is
    requested."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urllib.parse.urlsplit(newurl).scheme != "https":
            fp.close()
            raise ValueError(f"{req.full_url} redirects to {newurl}, which is not https")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def open_https(url: str, timeout: float):
    """``urlopen`` whose redirects stay https (``HttpsRedirects``): the opener ``fetch`` uses."""
    return urllib.request.build_opener(HttpsRedirects).open(url, timeout=timeout)


def fetch(url: str, target: Path, sha256: str, *, open_url: Optional[Callable] = None) -> None:
    """Download the https ``url`` to ``target`` (its file-store place) only if its bytes have the manifest's
    ``sha256``: a digest the URL names is checked first; a redirect to anything but https is refused at its hop
    (``open_https``); the bytes go to a temporary file in the target's folder, created with the mode of any new file
    under the umask, and are renamed into place when they match. Raises ValueError (not https, a mismatch),
    http.client.HTTPException (a broken response, such as a cut chunked body) or OSError (the network, the disk);
    nothing is left behind either way."""
    if urllib.parse.urlsplit(url).scheme != "https":
        raise ValueError(f"{url} is not https")
    named = url_digest(url)
    if named is not None and named != sha256:
        raise ValueError(f"{url} names sha256 {named}, not the manifest's {sha256}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.parent / f".{target.name}.{secrets.token_hex(8)}.part"
    handle = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)     # the umask applies, as to any file
    digest = hashlib.sha256()
    try:
        with os.fdopen(handle, "wb") as out, (open_url or open_https)(url, timeout=TIMEOUT_S) as response:
            for chunk in iter(lambda: response.read(CHUNK), b""):
                out.write(chunk)
                digest.update(chunk)
        if digest.hexdigest() != sha256:
            raise ValueError(f"{url} gave sha256 {digest.hexdigest()}, not the manifest's {sha256}")
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def run(args, machine: Machine, *, open_url: Optional[Callable] = None, log=print) -> int:
    try:
        config = config_path(args.semantics)
        before = listing(machine, config)
    except (OSError, ValueError) as exc:          # no such file, a configuration the inputs would refuse
        return say_refused(exc)
    status = EXIT_OK
    if args.fetch:
        for row in before["files"]:
            if row["source"] != inputs_mod.FILE_STORE or row["present"]:
                continue
            try:
                fetch(row["url"], Path(row["path"]), row["sha256"], open_url=open_url)
                log(f"fetched {row['role']} {row['file']} from {row['url']}")
            except (OSError, ValueError, http.client.HTTPException) as exc:
                log(f"failed: {row['role']} {row['file']}: {exc}")
                status = EXIT_FAILED
    log(json.dumps(listing(machine, config) if args.fetch else before, indent=2))
    return status
