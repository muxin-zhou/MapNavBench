"""No module under any src/ folder imports a test-support module, mapnav_toolkit.testing, mapnav_agent.testing or
mapnav_eval.testing (their stand-ins are for tests only), and no toolkit module imports the agent core (mapnav_agent),
a design, the runner or the scorer (the toolkit sits below them all). The other src/ folders are scanned when they
are beside this toolkit (a copy of framework/toolkit/, framework/agent/ and framework/eval/ alone tests its own)."""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC_ROOTS = [p for p in (ROOT / "framework/toolkit/src", ROOT / "framework/agent/src", ROOT / "framework/eval/src",
                         ROOT / "framework/runner/src", *sorted((ROOT / "harnesses").glob("*/*/src"))) if p.is_dir()]
TESTING = {"mapnav_toolkit.testing": ROOT / "framework/toolkit/src/mapnav_toolkit/testing",     # module -> its file or folder
           "mapnav_agent.testing": ROOT / "framework/agent/src/mapnav_agent/testing",
           "mapnav_eval.testing": ROOT / "framework/eval/src/mapnav_eval/testing.py"}


def imports(path: Path, src: Path) -> set[str]:
    """Every module a file imports, relative imports resolved against its package."""
    package = list(path.relative_to(src).with_suffix("").parts)[:-1]
    out = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            out |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            base = package[:len(package) - node.level + 1] if node.level else []
            module = ".".join(base + ([node.module] if node.module else []))
            out.add(module)
            out |= {f"{module}.{alias.name}" for alias in node.names}
    return out


def test_no_src_module_imports_a_testing_module():
    offenders = []
    for src in SRC_ROOTS:
        for path in src.rglob("*.py"):
            if any(path == where or where in path.parents for where in TESTING.values()):
                continue
            found = imports(path, src)
            if any(m == name or m.startswith(name + ".") for m in found for name in TESTING):
                offenders.append(str(path.relative_to(ROOT)))
    assert SRC_ROOTS and all(where.exists() for where in TESTING.values()) and not offenders, offenders


def test_the_toolkit_imports_no_design_runner_or_scorer():
    designs = {p.parent.name for p in SRC_ROOTS if p.parent.parent.name in ("ours", "baselines")}
    forbidden = designs | {"mapnav_runner", "mapnav_eval.score"}
    offenders = []
    for path in (ROOT / "framework/toolkit/src").rglob("*.py"):
        for module in imports(path, ROOT / "framework/toolkit/src"):
            if any(module == f or module.startswith(f + ".") for f in forbidden):
                offenders.append(f"{path.relative_to(ROOT)}: {module}")
    assert not offenders, offenders


def test_the_toolkit_imports_nothing_of_the_agent_core():
    """The toolkit sits below the agent core (mapnav_agent, framework/agent/): no toolkit module imports it, so no harness
    is needed to use the toolkit."""
    offenders = [f"{path.relative_to(ROOT)}: {module}" for path in sorted((ROOT / "framework/toolkit/src").rglob("*.py"))
                 for module in imports(path, ROOT / "framework/toolkit/src")
                 if module == "mapnav_agent" or module.startswith("mapnav_agent.")]
    assert not offenders, offenders


def test_relative_imports_are_resolved(tmp_path):
    pkg = tmp_path / "src/mapnav_toolkit/sub"
    pkg.mkdir(parents=True)
    (pkg / "mod.py").write_text("from ..testing import gateways\nfrom . import other\nimport json\n")
    found = imports(pkg / "mod.py", tmp_path / "src")
    assert {"mapnav_toolkit.testing", "mapnav_toolkit.testing.gateways", "mapnav_toolkit.sub.other",
            "json"} <= found
