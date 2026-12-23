"""What a run runs on (``mapnav_eval.provenance``): the harness identity as a FOLDER of a repository (the release
tag ``eval-v<version>``, before 0.5.0 ``harness-v<version>``, names the folder's commit while that commit's tree is
the folder's tree at HEAD), the
composed-stage identity and the kinematic world as its stage identity. CPU only; temporary git repositories."""
import json
from pathlib import Path
import shutil
import subprocess

import pytest

from mapnav_eval import __version__, provenance
from mapnav_eval.sim.kinematic import Box, KinematicBackend, KinematicWorld

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="needs the git command (temporary repositories)")


def _g(cwd, *args):
    return subprocess.run(["git", "-C", str(cwd), "-c", "user.name=t", "-c", "user.email=t@t", *args],
                          capture_output=True, text=True, check=True).stdout.strip()


def _repo(tmp_path, tag=True, mark="harness-v"):
    """A harness repository with one commit, and a repository that carries it under harness/ with its history (what
    ``git subtree add --prefix=harness`` does: the harness commit is a parent, its tree is HEAD:harness)."""
    h = tmp_path / "harness_repo"
    (h / "src" / "mapnav_eval").mkdir(parents=True)
    (h / "src" / "mapnav_eval" / "x.py").write_text("x = 1\n")
    _g(tmp_path, "init", "-q", str(h))
    _g(h, "add", "-A")
    _g(h, "commit", "-qm", "harness")
    hc = _g(h, "rev-parse", "HEAD")
    m = tmp_path / "repo"
    (m / "designs" / "hm4").mkdir(parents=True)
    (m / "designs" / "hm4" / "__init__.py").write_text("")
    _g(tmp_path, "init", "-q", str(m))
    _g(m, "add", "-A")
    _g(m, "commit", "-qm", "designs")
    _g(m, "fetch", "-q", str(h), "HEAD")
    _g(m, "read-tree", "--prefix=harness/", "-u", "FETCH_HEAD")
    tree = _g(m, "write-tree")
    parent = _g(m, "rev-parse", "HEAD")
    merge = subprocess.run(["git", "-C", str(m), "-c", "user.name=t", "-c", "user.email=t@t", "commit-tree", tree,
                            "-p", parent, "-p", hc, "-m", "Add 'harness/' from commit"], capture_output=True,
                           text=True, check=True).stdout.strip()
    _g(m, "reset", "-q", "--hard", merge)
    if tag:
        _g(m, "tag", "-a", f"{mark}{__version__}", hc, "-m", "the harness commit")
    return m, hc


@needs_git
def test_a_harness_folder_reports_the_release_tag_and_commit(tmp_path, monkeypatch):
    m, hc = _repo(tmp_path)
    monkeypatch.setattr(provenance, "HARNESS_ROOT", m / "harness")
    ident = provenance.harness_identity()
    assert ident["tag"] == f"v{__version__}" and ident["commit"] == hc and ident["dirty"] is False
    assert ident["subtree"]["prefix"] == "harness" and ident["subtree"]["tag"] == f"harness-v{__version__}"
    assert ident["subtree"]["repo_commit"] == _g(m, "rev-parse", "HEAD")
    (m / "designs" / "hm4" / "y.py").write_text("y = 2\n")                  # a change OUTSIDE harness/ is not dirt
    _g(m, "add", "-A")
    _g(m, "commit", "-qm", "design change")
    ident = provenance.harness_identity()
    assert ident["tag"] == f"v{__version__}" and ident["commit"] == hc and ident["dirty"] is False


@needs_git
def test_an_evaluation_release_tag_names_the_folder_commit(tmp_path, monkeypatch):
    """From 0.5.0 a release is tagged eval-v<version>; the old mark harness-v<version> is still read (test above)."""
    m, hc = _repo(tmp_path, mark="eval-v")
    monkeypatch.setattr(provenance, "HARNESS_ROOT", m / "harness")
    ident = provenance.harness_identity()
    assert ident["tag"] == f"v{__version__}" and ident["commit"] == hc
    assert ident["subtree"]["tag"] == f"eval-v{__version__}"


@needs_git
def test_a_tag_on_another_tree_does_not_name_the_folder(tmp_path, monkeypatch):
    """An eval-v tag on a commit whose tree is not the folder's leaves the identity untagged, even when a harness-v
    tag of another tree exists too: a tag counts only on the folder's own tree."""
    m, hc = _repo(tmp_path, tag=False)
    other = _g(m, "rev-parse", "HEAD~1")                                    # the repository's first commit: another tree
    _g(m, "tag", "-a", f"eval-v{__version__}", other, "-m", "not the folder's tree")
    _g(m, "tag", "-a", f"harness-v{__version__}", other, "-m", "not the folder's tree either")
    monkeypatch.setattr(provenance, "HARNESS_ROOT", m / "harness")
    ident = provenance.harness_identity()
    assert ident["tag"] is None and ident["subtree"]["tag"] is None


@needs_git
def test_a_changed_or_untagged_harness_folder_has_no_tag(tmp_path, monkeypatch):
    m, hc = _repo(tmp_path)
    monkeypatch.setattr(provenance, "HARNESS_ROOT", m / "harness")
    f = m / "harness" / "src" / "mapnav_eval" / "x.py"
    f.write_text("x = 3\n")                                                  # uncommitted: dirty, still that tree
    ident = provenance.harness_identity()
    assert ident["dirty"] is True and ident["commit"].startswith(hc + "+dirty:")
    _g(m, "commit", "-qam", "edit the harness")                              # committed: another tree, no tag
    ident = provenance.harness_identity()
    assert ident["tag"] is None and ident["commit"] == _g(m, "rev-parse", "HEAD") + ":harness"
    m2, _ = _repo(tmp_path / "b", tag=False)
    monkeypatch.setattr(provenance, "HARNESS_ROOT", m2 / "harness")
    assert provenance.harness_identity()["tag"] is None


def test_the_harness_identity_of_this_checkout():
    ident = provenance.harness_identity()
    assert ident["version"] == __version__ == "0.32.0"
    assert "subtree" not in ident or Path(ident["root"]).as_posix().endswith("/" + ident["subtree"]["prefix"])


@needs_git
def test_this_checkout_names_the_evaluation_folder_framework_eval():
    """Since the layout move of 2026-10-22 the evaluation package is the folder framework/eval (eval/core before):
    new runs record that prefix; an untagged run's commit is ``<repository commit>:framework/eval``."""
    ident = provenance.harness_identity()
    if "subtree" not in ident:                     # not inside a git checkout of this repository (an exported copy)
        pytest.skip("not a git checkout")
    assert ident["subtree"]["prefix"] == "framework/eval"
    if ident["tag"] is None and ident["commit"]:
        assert ident["commit"].split("+dirty:")[0].endswith(":framework/eval")


@needs_git
def test_a_release_tag_still_names_its_folder_after_the_folder_moved(tmp_path, monkeypatch):
    """A release tag names a TREE, not a path: a folder moved unchanged (eval/core -> framework/eval, git mv) keeps its
    tag, and the record names the new prefix; one change under it and the run is untagged, ``<commit>:<new prefix>``."""
    m, hc = _repo(tmp_path, mark="eval-v")
    (m / "framework").mkdir()
    _g(m, "mv", "harness", "framework/eval")
    _g(m, "commit", "-qm", "move the evaluation folder")
    monkeypatch.setattr(provenance, "HARNESS_ROOT", m / "framework" / "eval")
    ident = provenance.harness_identity()
    assert ident["tag"] == f"v{__version__}" and ident["commit"] == hc
    assert ident["subtree"] == {"repo_commit": _g(m, "rev-parse", "HEAD"), "prefix": "framework/eval",
                                "tree": _g(m, "rev-parse", "HEAD:framework/eval"), "tag": f"eval-v{__version__}"}
    (m / "framework" / "eval" / "warp.py").write_text("w = 1\n")
    _g(m, "add", "-A")
    _g(m, "commit", "-qm", "the warp joins the folder")
    ident = provenance.harness_identity()
    assert ident["tag"] is None and ident["commit"] == _g(m, "rev-parse", "HEAD") + ":framework/eval"


def test_stage_identity_follows_the_composition(tmp_path):
    root = tmp_path / "stage"
    (root / "isaac").mkdir(parents=True)
    exp = root / "export"
    (exp / "Materials").mkdir(parents=True)
    (exp / "Town.usd").write_bytes(b"PXR-USDC binary crate")
    (exp / "Materials" / "road.mdl").write_text("mdl 1.0;")
    (root / "isaac" / "lighting.usda").write_text("#usda 1.0\n")
    (root / "isaac" / "edits.usda").write_text('#usda 1.0\ndef "Map" (prepend references = @../export/Town.usd@)\n{}\n')
    (root / "isaac" / "area.usda").write_text('#usda 1.0\n(\n subLayers = [@lighting.usda@, @edits.usda@]\n)\n')
    (root / "unrelated.txt").write_text("x")
    man = tmp_path / "manifest.json"
    man.write_text(json.dumps({"isaac_stage": str(root / "isaac" / "area.usda")}))
    cache = tmp_path / "cache"
    a = provenance.stage_identity(man, cache_dir=cache)
    assert a["files"] == 5 and a["stage_sha256"] == provenance.stage_identity(man, cache_dir=cache)["stage_sha256"]
    (root / "unrelated.txt").write_text("y")                       # outside the composition: same stage
    assert provenance.stage_identity(man, cache_dir=cache)["stage_sha256"] == a["stage_sha256"]
    (exp / "Materials" / "road.mdl").write_text("mdl 1.1;")        # inside the crate's folder: another stage
    assert provenance.stage_identity(man, cache_dir=cache)["stage_sha256"] != a["stage_sha256"]


def _two_stages(tmp_path):
    mans = []
    for name in ("one", "two"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "area.usda").write_text(f"#usda 1.0\n# {name}\n")
        man = tmp_path / f"{name}.json"
        man.write_text(json.dumps({"isaac_stage": str(tmp_path / name / "area.usda")}))
        mans.append(man)
    return mans


def test_two_writers_of_the_hash_cache_at_once_each_leave_a_whole_file(tmp_path, monkeypatch):
    """The worst interleaving, made on purpose: writer two writes its whole cache while writer one is between writing
    its temporary file and moving it into place. Each finishes (with one temporary name shared by both, writer two would
    move writer one's file away and writer one's move would fail: FileNotFoundError), the cache is whole JSON, writer
    one's (the last to move), and no temporary file is left. Control first: alone, one writer leaves its entry."""
    one, two = _two_stages(tmp_path)
    cache = tmp_path / "cache"
    provenance.stage_identity(one, cache_dir=cache)                                       # control: one writer alone
    assert list(json.loads((cache / "file_sha256_cache.json").read_text())) == [str((tmp_path / "one" / "area.usda"))]
    (cache / "file_sha256_cache.json").unlink()
    real_replace, moves = provenance.os.replace, []

    def replace(src, dst):
        moves.append(Path(src).name)
        if len(moves) == 1:                       # writer one, mid-write: writer two runs whole
            assert Path(src).is_file()
            provenance.stage_identity(two, cache_dir=cache)
            assert Path(src).is_file(), "writer two moved writer one's temporary file"
        real_replace(src, dst)

    monkeypatch.setattr(provenance.os, "replace", replace)
    provenance.stage_identity(one, cache_dir=cache)
    assert len(moves) == 2 and moves[0] != moves[1]
    assert list(json.loads((cache / "file_sha256_cache.json").read_text())) == [str(tmp_path / "one" / "area.usda")]
    assert sorted(p.name for p in cache.iterdir()) == ["file_sha256_cache.json"]


def test_two_processes_hashing_stages_into_one_cache_at_once_both_succeed(tmp_path):
    """Two real processes, each computing a stage identity 150 times into one shared cache folder: both exit 0 and the
    cache is whole JSON naming files of the two (every write a whole file of one of them), no temporary file left."""
    import sys
    stages = _two_stages(tmp_path)
    cache = tmp_path / "cache"
    code = ("import sys\nfrom pathlib import Path\nfrom mapnav_eval import provenance\n"
            "for _ in range(150): provenance.stage_identity(Path(sys.argv[1]), cache_dir=Path(sys.argv[2]))\n")
    import os
    src = str(Path(provenance.__file__).resolve().parents[1])     # this checkout's mapnav_eval, not the venv's install
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([src, *filter(None, [os.environ.get("PYTHONPATH")])])}
    procs = [subprocess.Popen([sys.executable, "-c", code + "assert provenance.__file__.startswith(sys.argv[3])\n",
                               str(man), str(cache), src], stderr=subprocess.PIPE, text=True, env=env)
             for man in stages]
    errors = [p.communicate(timeout=120)[1] for p in procs]
    assert [p.returncode for p in procs] == [0, 0], errors
    held = json.loads((cache / "file_sha256_cache.json").read_text())
    assert set(held) <= {str(tmp_path / n / "area.usda") for n in ("one", "two")} and held
    assert sorted(p.name for p in cache.iterdir()) == ["file_sha256_cache.json"]


def test_a_failed_write_of_the_hash_cache_leaves_no_temporary_file(tmp_path, monkeypatch):
    """A write that fails at the move raises its error and takes its temporary file with it, so the shared cache
    folder keeps nothing but the cache. Control first: a write that succeeds leaves the cache alone."""
    cpath = tmp_path / "file_sha256_cache.json"
    provenance._write_cache(cpath, {"a": 1})
    assert sorted(p.name for p in tmp_path.iterdir()) == ["file_sha256_cache.json"]

    def refuse(src, dst):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(provenance.os, "replace", refuse)
    with pytest.raises(OSError, match="No space left on device"):
        provenance._write_cache(cpath, {"a": 2})
    assert sorted(p.name for p in tmp_path.iterdir()) == ["file_sha256_cache.json"]
    assert json.loads(cpath.read_text()) == {"a": 1}


def test_the_kinematic_world_is_its_stage_identity():
    a = KinematicBackend(KinematicWorld([Box(5, 6, -3, 3)])).loaded_identity()
    b = KinematicBackend(KinematicWorld([Box(5, 6, -3, 3.5)])).loaded_identity()
    assert a["stage_sha256"] != b["stage_sha256"] and a["policy_sha256"] is None
