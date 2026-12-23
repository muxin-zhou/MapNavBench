"""docs/tutorial.md runs as written (fw-11): every ``sh`` block, in order, on a copy of this checkout (its code copied,
its data linked: test_conformance's COPIED and LINKED), with each code edit the tutorial asks for applied where its
``<!-- tutorial: replace FILE from "START" to "END" -->`` marker says. The whole tutorial is free: no model, no GPU,
no Isaac (the conformance check's runner trip runs on the CPU kinematic world with stand-in perception)."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest

from mapnav_runner.paths import REPO
from mapnav_toolkit.testing.siblings import sibling

conformance_tests = sibling(__file__, "test_conformance")
TUTORIAL = REPO / "docs" / "tutorial.md"
BLOCK = re.compile(r"(?:<!-- tutorial: replace (\S+) from (\".*?\") to (\".*?\") -->\n)?```(sh|python)\n(.*?)```", re.S)


def steps(text: str) -> list:
    """The tutorial's steps in order: ("sh", script) or ("edit", file, start, end, code). A python block without a
    marker is shown, not run (none today); a marker on an sh block is refused."""
    out = []
    for match in BLOCK.finditer(text):
        file, start, end, kind, body = match.groups()
        if kind == "sh":
            assert file is None, "an sh block carries no replace marker"
            out.append(("sh", body))
        elif file is not None:
            out.append(("edit", file, json.loads(start), json.loads(end), body.rstrip("\n")))
    return out


def edit(root: Path, file: str, start: str, end: str, code: str) -> None:
    """Replace ``file``'s text from ``start`` (included) to ``end`` (excluded) by ``code``; each anchor must occur
    exactly once after the one before, so a drifted scaffold fails here, naming the anchor."""
    path = root / file
    text = path.read_text()
    assert text.count(start) == 1, f"{file}: {start!r} occurs {text.count(start)} times"
    begin = text.index(start)
    stop = text.find(end, begin)
    assert stop > begin, f"{file}: no {end!r} after {start!r}"
    path.write_text(text[:begin] + code + text[stop:])


def tree(root: Path) -> list:
    """Every file and folder under ``root``, by its path, without following a link (the linked data is not the
    copy's own)."""
    out = []
    for folder, dirs, files in os.walk(root):
        here = Path(folder).relative_to(root)
        out += [str(here / name) for name in dirs + files]
    return sorted(out)


def test_the_tutorial_names_its_steps():
    found = steps(TUTORIAL.read_text())
    assert [s[0] for s in found].count("edit") == 2 and [s[0] for s in found].count("sh") >= 5
    assert found[0] == ("sh", "source .venv/bin/activate\n./mapnav new-harness forward_walk --group reference\n")


def test_the_tutorial_runs_as_written(tmp_path):
    root = tmp_path / "repo"
    for rel in conformance_tests.COPIED:
        source, target = REPO / rel, root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, target, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            shutil.copy2(source, target)
    (root / "harnesses" / "ours").mkdir()
    for rel in conformance_tests.LINKED:
        (root / rel).symlink_to(REPO / rel)
    (root / ".venv").symlink_to(Path(sys.prefix))         # the tutorial activates the repository's venv
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "MAPNAV_MACHINE", "MAPNAV_PYTHON",
                                                            "VIRTUAL_ENV")}
    # The venv stays active across blocks, as in the reader's one shell (each block here is a shell of its own).
    env.update(PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="",
               PATH=os.pathsep.join([str(root / ".venv" / "bin"), env.get("PATH", "")]))
    before = tree(root)
    outputs = []
    for step in steps(TUTORIAL.read_text()):
        if step[0] == "edit":
            edit(root, *step[1:])
            continue
        done = subprocess.run(["bash", "-euo", "pipefail", "-c", step[1]], cwd=root, env=env, capture_output=True,
                              text=True, timeout=900)
        assert done.returncode == 0, f"{step[1]}\n{done.stdout[-3000:]}\n{done.stderr[-3000:]}"
        outputs.append(done.stdout)
    joined = "\n".join(outputs)
    assert "forward_walk: conformant" in joined and "PASS runner trip: setting K, status COMPLETED, exit 0" in joined
    assert re.search(r"\d+ passed", joined) and " failed" not in joined
    assert "trip_start" in joined and "arrival_declared" in joined and "COMPLETED stopped" in joined
    # The clean-up leaves the copy as it found it: no harness folder, and no config schema or example of a harness
    # that is gone (the config tests check those for every harness).
    for rel in ("harnesses/reference/forward_walk", "configs/schemas/config/v1/harnesses/forward_walk.schema.json",
                "configs/schemas/config/v1/examples/forward_walk.resolved.json"):
        assert not (root / rel).exists(), f"the clean-up left {rel}"
    assert tree(root) == before
    assert not (tmp_path / "forward_walk_work").exists()


@pytest.mark.parametrize("anchor", ["def actions(seed: int):",
                                    "def test_the_actions_are_uniform_and_reproducible_from_the_seed():"])
def test_each_anchor_the_tutorial_replaces_is_in_the_template_once(anchor):
    """The scaffold is the template renamed, so the template must hold each anchor exactly once (the control for the
    edit step's own check)."""
    template = REPO / "harnesses" / "reference" / "random_walk"
    held = sum(p.read_text().count(anchor) for p in template.rglob("*.py"))
    assert held == 1
