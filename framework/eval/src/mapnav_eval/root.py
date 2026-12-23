"""The repository root and package data, one implementation for the evaluation side and the method side (method code
may import this module: it is in the client API, tests/test_method_boundary.py). Standard library only.

One policy: the data root (``data/``, ``configs/``) is ``MAPNAV_REPO`` when it is set, else the nearest folder above
the asking package whose ``pyproject.toml`` holds the line ``[tool.mapnav]`` (``ROOT_MARKER``). The runner alone finds
its checkout by the marker and never by ``MAPNAV_REPO`` (``mapnav_runner.paths.checkout_root``, before anything is
imported): it is the code it runs, and it sets ``MAPNAV_REPO`` for its children from it."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Tuple

ROOT_MARKER = "[tool.mapnav]"        # a line of the root's pyproject.toml: this folder is the repository


def is_repo_root(folder) -> bool:
    """Whether ``folder`` holds a ``pyproject.toml`` with the line ``[tool.mapnav]``."""
    marker = Path(folder) / "pyproject.toml"
    try:
        return marker.is_file() and ROOT_MARKER in (line.strip() for line in marker.read_text().splitlines())
    except (OSError, UnicodeDecodeError):
        return False


def find_root(start) -> Optional[Path]:
    """The nearest marked folder above ``start`` (links resolved); None outside a checkout."""
    return next((p for p in Path(start).resolve().parents if is_repo_root(p)), None)


def data_root(start) -> Tuple[Optional[Path], str]:
    """(the data root, where it came from): ``MAPNAV_REPO`` ("environment"), else ``find_root(start)`` ("the root
    this package sits in"), else (None, "not set")."""
    given = os.environ.get("MAPNAV_REPO")
    if given:
        return Path(given), "environment"
    found = find_root(start)
    return found, "the root this package sits in" if found is not None else "not set"


def resource(package: str, name: str) -> Path:
    """A file shipped inside ``package`` (package data), found through ``importlib.resources``, as a file-system
    path (packages install as folders, editable or from a wheel; a zipped install is refused)."""
    from importlib.resources import files
    found = files(package).joinpath(name)
    if not isinstance(found, Path):
        raise RuntimeError(f"resource.not_a_file: {package}/{name} is inside an archive ({found!r}); fix: install "
                           "the package unzipped (pip and uv install folders)")
    return found
