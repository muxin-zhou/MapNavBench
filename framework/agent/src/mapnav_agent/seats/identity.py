"""The seats a run will use, known before it starts, and their part of the row identity (fw-4).

A result row pools runs of one seat and one client binary: a run on the Claude Code CLI and one on the Agent SDK, or on
two builds of one CLI, are two rows. The runner (the evaluation side) states each model role's seat from the harness's
contract (``Contract.seats``: {backend: seat}, ``"*"`` for the rest; a backend left out runs on its own framework seat,
an API role on ``system_one``) and hashes the client the run hands it, before the method starts, so a run whose method
crashes still has its identity.

- ``client_path(name, executable, seat_clients)``: the CLI seat ``name`` runs: the one the run hands it, else the one
  its harness's contract names for it (``seat_clients``: mip_nav names the CLI bundled in MIP's Agent SDK), else the
  seat's ``SeatSpec.default_cli`` (a framework gateway's default path; MIP Codex's ``codex`` on PATH). The CLI pin
  check (``mapnav_runner.episode.cli_clients``) probes the same binary.
- ``planned(roles, declared, executables, seat_clients)``: {role: {seat, backend, client: {path, sha256}}}, report.json
  ``seats_planned``. ``sha256`` is the native binary's sha256 (``pins.native_binary``), or for a seat over no binary
  its framework gateway module's file sha256; ``SEAT_DEFAULT`` for a CLI seat whose client nobody names (the runner
  refuses it in a comparison run: SEAT_CLIENT_UNNAMED), ``"not-found:<path>"`` (``NOT_FOUND``) for a named CLI that is not there,
  ``NO_CLIENT`` for none.
- ``identity(planned)``: the row identity's ``seat`` ("role=seat", sorted, comma-joined) and ``seat_client_sha256``
  (sha256 of the canonical {role: client sha256}); {} for a run with no model role, so its bytes stay as before.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
from pathlib import Path
from typing import Iterable, Mapping, Tuple

from .registry import SEATS, seat

ANY_BACKEND = "*"
DECISION_SEAT = "system_one"
SEAT_DEFAULT = "seat-default"
NO_CLIENT = "none"
NOT_FOUND = "not-found"


def seats_problems(declared) -> list:
    """What is wrong with a contract's ``seats`` ([] when nothing): {backend: seat name}, each name a registered seat."""
    if not isinstance(declared, Mapping):
        return [f"an object {{backend: seat}}, not {declared!r}"]
    return [f"{backend}: {name!r} is not a registered seat ({sorted(SEATS)})" for backend, name in declared.items()
            if not isinstance(backend, str) or not isinstance(name, str) or name not in SEATS]


def seat_of(backend: str, *, cli: bool, declared: Mapping[str, str]) -> str:
    """The seat a role on ``backend`` runs on: the contract's ``declared`` seat for it (or for ``"*"``), else the
    backend's own seat (a CLI role) or ``system_one`` (an API role, a decision model)."""
    if backend in declared:
        return declared[backend]
    if ANY_BACKEND in declared:
        return declared[ANY_BACKEND]
    return backend if cli else DECISION_SEAT


def _file_sha256(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def runs_cli(name: str) -> bool:
    """Whether seat ``name`` runs a client binary (MIP's mini seat and Jev run none)."""
    return seat(name).cli


def client_path(name: str, executable: str | None, seat_clients: Mapping[str, str] | None = None) -> str | None:
    """The CLI that CLI seat ``name`` runs, handed ``executable`` ("" or None: none): that, else the contract's
    ``seat_clients`` entry for the seat, else its ``default_cli``; a bare name is found on PATH as a subprocess finds
    it (kept as given when not found). None for a seat whose client nobody names."""
    chosen = executable or (seat_clients or {}).get(name) or seat(name).default_cli
    return None if not chosen else (shutil.which(str(chosen)) or str(chosen))


def client_of(name: str, executable: str | None, seat_clients: Mapping[str, str] | None = None) -> dict:
    """{path, sha256} of the client seat ``name`` runs (``client_path`` for a CLI seat)."""
    from .pins import native_binary, sha256_of
    spec = seat(name)
    if not spec.cli:
        if spec.gateway is None:
            return {"path": None, "sha256": NO_CLIENT}
        origin = importlib.util.find_spec(spec.gateway.partition(":")[0]).origin
        return {"path": origin, "sha256": _file_sha256(origin)}
    path = client_path(name, executable, seat_clients)
    if path is None:
        return {"path": None, "sha256": SEAT_DEFAULT}
    native = native_binary(Path(path).expanduser()) if Path(path).expanduser().is_file() else None
    found = native is not None and native.is_file()
    return {"path": path, "sha256": sha256_of(native) if found else f"{NOT_FOUND}:{path}"}


def planned(roles: Iterable[Tuple[str, bool, str]], declared: Mapping[str, str],
            executables: Mapping[str, str], seat_clients: Mapping[str, str] | None = None) -> dict:
    """{role: {seat, backend, client}} for ``roles`` (name, is a CLI role, its backend), from the contract's
    ``declared`` seats and ``seat_clients``, and the run's ``executables`` {role: CLI}. A seat nobody registered
    raises SeatRefused SEAT_UNKNOWN (``registry.seat``)."""
    out = {}
    for role, cli, backend in roles:
        name = seat_of(backend, cli=cli, declared=declared)
        out[role] = {"seat": name, "backend": backend,
                     "client": client_of(name, executables.get(role) if cli else None, seat_clients)}
    return out


def identity(seats: Mapping[str, Mapping]) -> dict:
    """The row identity's seat keys of ``seats`` (``planned``); {} for none (a run with no model role)."""
    if not seats:
        return {}
    names = ",".join(f"{role}={seats[role]['seat']}" for role in sorted(seats))
    clients = {role: (seats[role].get("client") or {}).get("sha256") for role in sorted(seats)}
    digest = hashlib.sha256(json.dumps(clients, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {"seat": names, "seat_client_sha256": digest}
