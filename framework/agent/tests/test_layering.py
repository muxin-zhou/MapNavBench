"""The agent core's place (MAINTAINING.md §2): mapnav_agent sits above the toolkit and below the harnesses. No module
of it imports a harness (a package of harnesses/ours/ or harnesses/baselines/) or the runner (mapnav_runner); the toolkit
never imports it (framework/toolkit/tests/test_import_boundaries.py), and it reaches the evaluation side only through the
simulator's client API (tests/test_method_boundary.py)."""
import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
CORE = ROOT / "framework" / "agent" / "src"
HARNESSES = {p.parent.name for group in ("ours", "baselines")
             for p in (ROOT / "harnesses" / group).glob("*/src/*/__init__.py")}
FORBIDDEN = HARNESSES | {"mapnav_runner"}


def problems(path: Path, text: str) -> list:
    """Every import of ``text`` (the module at ``path``) of a harness or the runner, as "file:line: module"."""
    out = []
    for node in ast.walk(ast.parse(text)):
        names = ([a.name for a in node.names] if isinstance(node, ast.Import) else
                 [node.module] if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module else [])
        out += [f"{path.relative_to(ROOT)}:{node.lineno}: {n}" for n in names if n.split(".")[0] in FORBIDDEN]
    return out


def test_the_core_imports_no_harness_and_not_the_runner():
    assert HARNESSES >= {"mip_nav", "mapgpt"} and "mapnav_agent" not in HARNESSES
    modules = sorted(CORE.rglob("*.py"))
    assert {CORE / "mapnav_agent" / name for name in ("command.py", "canonical.py", "rules.py", "skills.py")} <= set(modules)
    found = [p for path in modules for p in problems(path, path.read_text(encoding="utf-8"))]
    assert not found, found


@pytest.mark.parametrize("source", ["import mip_nav.env\n", "from mapgpt import trip\n",
                                    "from mapnav_runner import gate\n", "import mapnav_runner.designs as d\n"])
def test_the_scan_catches_a_crossing(source):
    assert len(problems(CORE / "mapnav_agent" / "_probe.py", source)) == 1
