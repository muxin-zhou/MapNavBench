"""The runner reaches the scorer through its package (``mapnav_eval.score``: its
``__all__``), never through its modules, so the scorer can rearrange its modules without breaking a caller."""
import ast
from pathlib import Path

import mapnav_eval.score as score

ROOT = Path(__file__).resolve().parents[3]
CALLERS = [ROOT / "framework" / "runner" / "src", ROOT / "framework" / "runner" / "tests"]


def scorer_module_imports(path: Path) -> list:
    """Every import of a module inside mapnav_eval.score in one file, as "line: module"."""
    out = []
    for node in ast.walk(ast.parse(path.read_text(), str(path))):
        names = ([a.name for a in node.names] if isinstance(node, ast.Import) else
                 [node.module or ""] if isinstance(node, ast.ImportFrom) and node.level == 0 else [])
        out += [f"{node.lineno}: {n}" for n in names if n.startswith("mapnav_eval.score.")]
    return out


def test_callers_import_the_scorer_from_its_package():
    found = {str(p.relative_to(ROOT)): hits for folder in CALLERS for p in sorted(folder.rglob("*.py"))
             if (hits := scorer_module_imports(p))}
    assert found == {}


def test_the_names_callers_use_are_exported():
    used = set()
    for folder in CALLERS:
        for path in folder.rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text(), str(path))):
                if isinstance(node, ast.ImportFrom) and node.module == "mapnav_eval.score":
                    used |= {a.name for a in node.names}
    assert used and used <= set(score.__all__), sorted(used - set(score.__all__))


def test_a_module_import_is_found(tmp_path):
    probe = tmp_path / "probe.py"
    probe.write_text("from mapnav_eval.score.cli import score_inputs\nimport mapnav_eval.score.warp as w\n"
                     "from mapnav_eval.score import pose_at\n")
    assert scorer_module_imports(probe) == ["1: mapnav_eval.score.cli", "2: mapnav_eval.score.warp"]
