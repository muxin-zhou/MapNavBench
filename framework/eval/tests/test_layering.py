"""The referee never depends on the players: mapnav_eval imports nothing above it, neither the toolkit, the agent core
nor the runner, and no harness (MAINTAINING.md). An import of any of them, static or through importlib with a literal
name, anywhere in framework/eval/src fails here."""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "framework" / "eval" / "src"
ABOVE = {"mapnav_toolkit", "mapnav_agent", "mapnav_runner"}


def harness_packages() -> set:
    """Every harness's package name: the folders under harnesses/ours/ and harnesses/baselines/ that hold src/<name>/."""
    return {p.name for group in ("ours", "baselines") for p in (ROOT / "harnesses" / group).glob("*/src/*")
            if p.is_dir() and p.name == p.parent.parent.name}


def imported_roots(text: str) -> set:
    """The top-level package of every absolute import in a source, and of every importlib.import_module("literal")."""
    roots = set()
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Import):
            roots |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            roots.add(node.module.split(".")[0])
        elif (isinstance(node, ast.Call) and getattr(node.func, "attr", getattr(node.func, "id", None)) == "import_module"
              and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)):
            roots.add(node.args[0].value.split(".")[0])
    return roots


def test_the_harness_packages_are_found():
    assert {"mip_nav", "mapgpt"} <= harness_packages()


def test_the_scan_sees_each_form():
    assert imported_roots("import mapnav_agent.loop\nfrom mapnav_runner.paths import x\n"
                          "import importlib\nimportlib.import_module('mip_nav.cli')\n") >= {"mapnav_agent", "mapnav_runner",
                                                                                          "mip_nav"}
    assert "mapnav_toolkit" not in imported_roots('"""mapnav_toolkit is named in prose only"""\n')


def test_mapnav_eval_imports_nothing_above_it():
    forbidden = ABOVE | harness_packages()
    found = {}
    for path in sorted(SRC.rglob("*.py")):
        hits = imported_roots(path.read_text(encoding="utf-8")) & forbidden
        if hits:
            found[str(path.relative_to(ROOT))] = sorted(hits)
    assert found == {}
