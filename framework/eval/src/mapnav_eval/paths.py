"""The paths the harness needs. Nothing machine-specific is written here: the runner sets the environment from its
machine profile (``framework/runner/README.md``), and a missing machine path is refused where it is needed.

The root is ``MAPNAV_REPO``, else the nearest folder above this package whose ``pyproject.toml`` holds the line
``[tool.mapnav]`` (``mapnav_eval.root``: the one finder, shared with the method side).

    variable              what                                                  default
    MAPNAV_REPO           the repository root: data/                            the root this package sits in
    MAPNAV_ISAAC_PYTHON   the python of the Isaac Sim 5.1 env (the sim server)  none: Isaac runs are refused
    MAPNAV_GO2_USD        the Go2 USD asset, a local copy                       none: the Go2 asset is refused
    MAPNAV_GO2_POLICY     the locomotion policy model_2298.pt                   the repository's copy

The values are read ONCE, at import. ``as_dict()`` says which value was used and where it came from.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Optional

from .root import ROOT_MARKER, find_root, is_repo_root, resource  # noqa: F401  (the one root finder; re-exported)

_PKG = Path(__file__).resolve().parent
SRC = _PKG.parent             # the folder that holds this package: what a child process's PYTHONPATH names
REPO_POLICY = Path("data") / "assets" / "policies" / "go2_upright_curb_isaaclab" / "model_2298.pt"
# The Go2 walking policy is not part of this release: what needs it says so, in this sentence.
POLICY_NOT_IN_RELEASE = ("the Go2 walking policy the Isaac Sim walks were measured with (checkpoint model_2298.pt, "
                         "sha256 1c9007dc71e8d5e2f4050204eea2f8d62e996fc89195619d9697aa74dbf8bc2f) is not part of "
                         "this release; data/assets/README.md says how to walk with a policy of your own")


def repo_root() -> Optional[Path]:
    """``<repo>``: the nearest folder above this package marked as the root (``root.find_root``); None outside one."""
    return find_root(_PKG)


_SOURCES: Dict[str, str] = {}


def _pick(name: str, default: Optional[str], default_source: str) -> Optional[str]:
    v = os.environ.get(name)
    if v:
        _SOURCES[name] = "environment"
        return v
    _SOURCES[name] = default_source if default else "not set"
    return default


_ROOT = repo_root()
_REPO = _pick("MAPNAV_REPO", None if _ROOT is None else str(_ROOT), "the root this package sits in")
REPO: Optional[Path] = None if _REPO is None else Path(_REPO)
ISAAC_PYTHON: Optional[str] = _pick("MAPNAV_ISAAC_PYTHON", None, "")
GO2_USD: Optional[str] = _pick("MAPNAV_GO2_USD", None, "")
_repo_policy = None if REPO is None else REPO / REPO_POLICY
GO2_POLICY: Optional[str] = _pick("MAPNAV_GO2_POLICY",
                                  str(_repo_policy) if _repo_policy is not None and _repo_policy.is_file() else None,
                                  "the repository's copy")


def require_repo() -> Path:
    if REPO is None:
        raise RuntimeError("the repository root is unknown: run the harness from its repository, or set MAPNAV_REPO")
    return REPO


def as_dict() -> dict:
    """Every path, its value and its source ("environment", the default used, or "not set")."""
    vals = {"MAPNAV_REPO": None if REPO is None else str(REPO), "MAPNAV_ISAAC_PYTHON": ISAAC_PYTHON,
            "MAPNAV_GO2_USD": GO2_USD, "MAPNAV_GO2_POLICY": GO2_POLICY}
    return {"paths": {k: {"value": v, "source": _SOURCES.get(k)} for k, v in vals.items()}}


if __name__ == "__main__":                     # python -m mapnav_eval.paths: what this machine resolves
    import json
    print(json.dumps(as_dict(), indent=1))
