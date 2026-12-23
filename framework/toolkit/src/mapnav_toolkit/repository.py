"""The repository root as the method side finds it: ``MAPNAV_REPO``, else the nearest folder above this package whose
pyproject.toml has the line ``[tool.mapnav]``. Method code reaches the evaluation package only through its client API
(tests/test_method_boundary.py); ``mapnav_eval.root`` is in it, so this is the evaluation side's own finder and
policy, not a copy."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from mapnav_eval.root import ROOT_MARKER, data_root, find_root  # noqa: F401  (re-exported)

REPO: Optional[Path] = data_root(Path(__file__))[0]
