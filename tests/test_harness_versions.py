"""Every harness's ``__version__`` (what its trip_start row records, ``mapnav_agent.events.harness_version``) is its
pyproject.toml's version: a harness without one would record nothing true."""
import ast
from pathlib import Path
import re

import pytest

ROOT = Path(__file__).resolve().parents[1]
HARNESSES = sorted(p for group in ("ours", "baselines", "reference") for p in (ROOT / "harnesses" / group).glob("*")
                   if (p / "pyproject.toml").is_file())


def _version(init: Path):
    for node in ast.parse(init.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "__version__" for t in node.targets):
            return node.value.value
    return None


def test_every_harness_is_found():
    assert {p.name for p in HARNESSES} >= {"mip_nav", "mapgpt", "oracle_route", "random_walk"}


@pytest.mark.parametrize("folder", HARNESSES, ids=lambda p: p.name)
def test_the_package_version_is_the_pyproject_version(folder):
    declared = re.search(r'^version\s*=\s*"([^"]+)"', (folder / "pyproject.toml").read_text(encoding="utf-8"), re.M)
    assert declared, f"{folder}/pyproject.toml declares no version"
    assert _version(folder / "src" / folder.name / "__init__.py") == declared.group(1)
