"""CLI pins: the client binary a seat runs, by its native binary's sha256 and its ``--version``, and the drift check.

``cli_pin(path)`` is the record MIP's seats make (``mip.harnesses.base.cli_pin``: path, the native binary behind an
npm shim, its sha256, the version), so a framework seat and a MIP seat pin a CLI the same way. The machine profile
names the expected pin of each CLI backend (``cli_pins``: {backend: {sha256, version}}); a comparison run whose CLI
differs from its pin is refused before anything runs (``check_pins``: SEAT_PIN_DRIFT), and a backend with no pin is
recorded, never refused.
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
from pathlib import Path
from typing import Mapping

from .registry import SEATS, SeatRefused

PIN_KEYS = ("sha256", "version")


def native_binary(cli: str | Path) -> Path | None:
    """The native binary behind an npm shim (``vendor/<triple>/bin/<name>`` of the package or of its platform
    sub-package), or the CLI itself when it is already native (MIP's rule, ``mip.harnesses.base.native_binary``)."""
    entry = Path(cli).resolve()
    if entry.suffix != ".js":
        return entry
    name, package = entry.stem, entry.parent.parent
    hits = sorted(package.glob(f"node_modules/@*/{name}-*/vendor/*/bin/{name}")) + sorted(
        package.glob(f"vendor/*/bin/{name}"))
    return hits[0] if hits else None


def sha256_of(path: Path) -> str:
    """The file's sha256, computed once per process for each (path, size, mtime): a CLI binary is large and every trip
    pins it."""
    info = Path(path).stat()
    return _sha256(str(Path(path).resolve()), info.st_size, info.st_mtime_ns)


@lru_cache(maxsize=64)
def _sha256(path: str, size: int, mtime_ns: int) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cli_pin(cli: str | Path, *, transport=None) -> dict:
    """{path, native, sha256, version} of a CLI: ``version`` is the first dotted number of ``<cli> --version``
    (``gateways.client_version``, once per process); a CLI that is not there gives null native, sha256 and version."""
    from ..gateways.base import client_version
    path = Path(str(cli)).expanduser()
    native = native_binary(path) if path.is_file() else None
    probed = client_version(str(path), transport=transport) if path.is_file() else {"version": None}
    return {"path": str(path), "native": None if native is None else str(native),
            "sha256": None if native is None or not native.is_file() else sha256_of(native),
            "version": probed.get("version")}


def pin_drift(expected: Mapping[str, object], observed: Mapping[str, object]) -> list[str]:
    """The pinned fields (``PIN_KEYS``) the observed pin differs in, each as "field: pinned X, found Y"."""
    return [f"{key}: pinned {expected[key]}, found {observed.get(key)}" for key in PIN_KEYS
            if expected.get(key) is not None and expected[key] != observed.get(key)]


def check_pins(pins: Mapping[str, Mapping], observed, *, purpose: str) -> None:
    """Refuse (SEAT_PIN_DRIFT) a comparison run whose CLI of a pinned backend differs from the machine profile's pin.
    ``observed``: {backend: cli_pin(...)}, or (backend, cli_pin(...)) pairs, one per role, so two roles on one backend
    with different CLIs are each checked. A diagnostic run, and a backend the profile pins nothing for, pass."""
    if purpose != "comparison":
        return
    pairs = sorted(observed.items() if isinstance(observed, Mapping) else observed, key=lambda pair: pair[0])
    problems = [f"{backend} ({pin.get('path')}): " + "; ".join(drift)
                for backend, pin in pairs if backend in pins
                for drift in [pin_drift(pins[backend], pin)] if drift]
    if problems:
        raise SeatRefused("SEAT_PIN_DRIFT", "a comparison run's CLI is not the one the machine profile pins: "
                          + " | ".join(problems) + ". Fix: install the pinned CLI, or update cli_pins in the machine "
                          "profile, or run --purpose diagnostic")


def check_pin_table(value) -> dict:
    """The profile's ``cli_pins`` checked: {backend: {sha256?, version?}} with at least one of them, strings, each
    backend a registered seat that runs a client binary (``SeatSpec.cli``): a misspelt backend would pin nothing and
    let a drifted CLI pass, so it is refused."""
    if not isinstance(value, Mapping):
        raise SeatRefused("SEAT_PIN_TABLE", f"cli_pins must be an object {{backend: {{sha256, version}}}}, not {value!r}")
    out = {}
    cli_seats = sorted(name for name, spec in SEATS.items() if spec.cli and spec.origin == "framework")
    for backend, pin in value.items():
        if backend not in cli_seats:
            raise SeatRefused("SEAT_PIN_TABLE", f"cli_pins names {backend!r}, which is not a CLI seat, so its pin would "
                                                f"check nothing; name one of {cli_seats}")
        if not isinstance(pin, Mapping) or not pin or set(pin) - set(PIN_KEYS) or \
                not all(isinstance(v, str) and v for v in pin.values()):
            raise SeatRefused("SEAT_PIN_TABLE", f"cli_pins.{backend} must hold sha256 and/or version as strings "
                                                f"(found {pin!r})")
        out[str(backend)] = dict(pin)
    return out
