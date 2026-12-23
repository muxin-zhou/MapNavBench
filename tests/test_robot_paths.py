"""The repository paths the robot cards and the body files cite as sources (data/robots/cards/*.json,
data/robots/bodies/*/body.json) exist, and none is a path of the layout before 2026-10-22 (harness/, eval/, robots/,
assets/, ...). The cards' sources stay out of the prompt (mapnav_toolkit.robot_card), so a stale one misleads only a
reader of the card; this keeps them true after a move.

A file removed with the harnesses (fw-14) is cited only if it is listed in ``ARCHIVED``: it resolves at the archive
tag, and a card's bytes are its identity (``RobotCard.sha256``), so the card keeps the citation it was recorded with.
"""
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FILES = sorted([*ROOT.glob("data/robots/cards/*.json"), *ROOT.glob("data/robots/bodies/*/body.json")])
TOP = ("framework", "harnesses", "analysis", "configs", "data", "docs", "scripts", "tests")
OLD = ("harness", "eval", "robots", "assets", "toolkit", "plugins", "schemas", "maps", "areas", "truth", "prompts", "logs")
ARCHIVE_TAG = "archive/pre-framework-v1"
# Paths removed on 2026-11-03 (fw-14) that a card still cites; their text is at ARCHIVE_TAG (and, for the robot-card
# section, framework/toolkit/ROBOT_CARDS.md).
# A path a card cites whose file is not part of this release (the walking policy's folder, data/assets/README.md).
NOT_IN_RELEASE = frozenset({"data/assets/policies/go2_upright_curb_isaaclab/params/env.yaml"})
ARCHIVED = frozenset({"harnesses/ours/hm_rd/EMBODIMENT.md"})


def cited(text: str, folders) -> list:
    """Every path in ``text`` that starts with one of ``folders`` (not inside a longer path or a URL)."""
    rule = re.compile(r"(?<![\w./:-])(?:%s)/[\w./-]*\w" % "|".join(folders))
    return [m.group(0) for m in rule.finditer(text)]


def test_the_files_are_found():
    assert len(FILES) >= 5 and any(p.name == "go2_harness.json" for p in FILES)


@pytest.mark.parametrize("path", FILES, ids=lambda p: str(p.relative_to(ROOT)))
def test_every_cited_repository_path_exists(path):
    text = path.read_text(encoding="utf-8")
    missing = [p for p in cited(text, TOP) if not (ROOT / p).exists() and p not in ARCHIVED | NOT_IN_RELEASE]
    assert not missing, f"{path.relative_to(ROOT)} cites paths that do not exist: {missing}"


@pytest.mark.parametrize("path", FILES, ids=lambda p: str(p.relative_to(ROOT)))
def test_no_path_of_the_old_layout_is_cited(path):
    old = cited(path.read_text(encoding="utf-8"), OLD)
    assert not old, f"{path.relative_to(ROOT)} cites paths of the layout before 2026-10-22: {old}"


def test_the_path_rule_sees_old_and_new_paths_and_skips_urls():
    text = ("see harness/ours/hm_rd/EMBODIMENT.md §1 and data/robots/README.md. "
            "(eval/core/src/mapnav_eval/sim/isaac/backend.py, docstring) https://example.com/robots/x.json")
    assert cited(text, OLD) == ["harness/ours/hm_rd/EMBODIMENT.md", "eval/core/src/mapnav_eval/sim/isaac/backend.py"]
    assert cited(text, TOP) == ["data/robots/README.md"]


def test_an_archived_path_is_gone_from_the_tree_and_held_by_the_archive_tag():
    """ARCHIVED excuses only a file that was removed; where the local tag exists (it is not pushed), the file is in it."""
    assert all(not (ROOT / p).exists() for p in ARCHIVED)
    tag = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--verify", "-q", ARCHIVE_TAG + "^{commit}"],
                         capture_output=True, text=True)
    if tag.returncode != 0:
        pytest.skip(f"the local tag {ARCHIVE_TAG} is not in this clone")
    for p in ARCHIVED:
        held = subprocess.run(["git", "-C", str(ROOT), "cat-file", "-e", f"{ARCHIVE_TAG}:{p}"], capture_output=True)
        assert held.returncode == 0, f"{p} is not at {ARCHIVE_TAG}"
