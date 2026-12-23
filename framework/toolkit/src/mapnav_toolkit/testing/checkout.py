"""The first step of every offline suite (each ``tests/conftest.py`` calls ``checkout_first``): this checkout's source
folders go first on the import path, and a package of theirs that resolves to another copy is refused (the
interpreter may have an older copy installed from another checkout). A conftest puts ``framework/toolkit/src`` first itself
before it imports this module, so the module is this checkout's too. It also installs the refusal of the retired
package names (``mapnav_toolkit.retired_names``).
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys
from typing import Iterable

from ..retired_names import install as refuse_retired_names


def checkout_first(root: str | Path, folders: Iterable[str], *, subprocesses: bool = False) -> dict[str, Path]:
    """Put ``root``'s source ``folders`` (relative paths) first on ``sys.path`` in their order, and first on
    PYTHONPATH as well when the suite starts subprocesses. Every package in them must then resolve to them (located,
    not imported); else ImportError. A retired package name is refused at import from then on
    (``retired_names.install``). Returns {package: its folder}."""
    refuse_retired_names()
    paths = [str(Path(root) / folder) for folder in folders]
    for path in reversed(paths):
        while path in sys.path:
            sys.path.remove(path)
        sys.path.insert(0, path)
    if subprocesses:
        rest = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p and p not in paths]
        os.environ["PYTHONPATH"] = os.pathsep.join(paths + rest)
    packages = {}
    for folder in map(Path, paths):
        for package in sorted(p.name for p in folder.iterdir() if (p / "__init__.py").is_file()):
            spec = importlib.util.find_spec(package)
            origin = Path(spec.origin).resolve() if spec is not None and spec.origin else None
            if origin is None or folder.resolve() not in origin.parents:
                raise ImportError(f"{package} comes from {origin}, not from this checkout's {folder}")
            packages[package] = folder
    return packages
