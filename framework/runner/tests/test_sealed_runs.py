"""Sealed comparison runs (review 1.3.3): the checkout's state as git reports it (``episode.worktree_state``, run here
for real on scratch repositories), the refusal of a full comparison run on a checkout that is not clean (one line,
exit 2, before any run folder or input) and the run folder's manifest (``run_manifest``)."""
import json
import subprocess

import pytest

from mapnav_runner import episode, run_manifest
from mapnav_runner.__main__ import main

EPISODE = "area_C-L2-dev-0029"


def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True,
                   env={"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
                        "GIT_COMMITTER_EMAIL": "t@t", "HOME": str(repo), "PATH": "/usr/bin:/bin"})


@pytest.mark.real_worktree
def test_the_checkout_state_names_changed_staged_and_untracked_files_never_ignored_ones(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "a.txt").write_text("a")
    (repo / ".gitignore").write_text("experiments/\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "one")
    (repo / "experiments").mkdir()
    (repo / "experiments" / "run.json").write_text("{}")           # ignored: a run's own output
    assert episode.worktree_state(repo) == {"clean": True, "changed": [], "n_changed": 0, "error": None}
    (repo / "a.txt").write_text("changed")
    (repo / "b.py").write_text("print()")                          # untracked: it could be imported
    state = episode.worktree_state(repo)
    assert state["clean"] is False and state["n_changed"] == 2 and state["changed"] == [" M a.txt", "?? b.py"]
    assert episode.worktree_problem(state) == "the checkout has 2 changed or untracked file(s) (a.txt, b.py)"
    _git(repo, "add", "a.txt")                                      # staged is not committed
    assert episode.worktree_state(repo)["changed"][0] == "M  a.txt"
    nowhere = episode.worktree_state(tmp_path / "not_a_checkout")
    assert nowhere["clean"] is None and nowhere["error"]
    assert episode.worktree_problem(nowhere).startswith("git cannot tell whether the checkout is clean")


@pytest.mark.real_worktree
def test_a_tracked_file_that_git_s_status_does_not_watch_makes_the_checkout_not_clean(tmp_path):
    """git's status does not watch a file marked skip-worktree or assume-unchanged: it may differ on disk from its
    commit while the status is empty (an independent review of 19 Dec 2026 changed a scorer file so). The seal lists
    such a file (``HH <path>``), changed on disk or not; with the marks taken off, the change shows as any other."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    for name in ("a.py", "b.py", "c.py"):
        (repo / name).write_text("x = 1\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "one")
    _git(repo, "update-index", "--skip-worktree", "a.py")
    _git(repo, "update-index", "--assume-unchanged", "b.py")
    (repo / "a.py").write_text("x = 2\n")                         # changed on disk; the status alone stays empty
    done = subprocess.run(["git", "-C", str(repo), "status", "--porcelain"], capture_output=True, text=True)
    assert done.stdout == ""
    state = episode.worktree_state(repo)
    assert state == {"clean": False, "changed": ["HH a.py", "HH b.py"], "n_changed": 2, "error": None}
    assert episode.worktree_problem(state) == ("the checkout has 2 changed or untracked file(s) (a.py, b.py); 2 of "
                                                "those listed are tracked files git's status does not watch (HH)")
    _git(repo, "update-index", "--no-skip-worktree", "a.py")
    _git(repo, "update-index", "--no-assume-unchanged", "b.py")
    assert episode.worktree_state(repo)["changed"] == [" M a.py"]


DIRTY = {"clean": False, "changed": [" M framework/eval/src/mapnav_eval/score/episode.py"], "n_changed": 1, "error": None}


def test_a_full_comparison_run_on_a_changed_checkout_is_refused_before_anything(tmp_path, capsys, monkeypatch):
    """A reference bound needs no approval, so the next check is the seal: refused in one line, exit 2, before its
    inputs are looked at (a typo'd inputs folder would be refused otherwise) or a run folder is made."""
    monkeypatch.setattr(episode, "worktree_state", lambda repo=None: dict(DIRTY))
    profile = tmp_path / "machine.json"
    profile.write_text(json.dumps({"experiments": str(tmp_path / "experiments")}))
    run = ["run", "--harness", "random_walk", "--episode", EPISODE, "--machine", str(profile), "--inputs",
           str(tmp_path / "typo")]
    assert main([*run, "--mode", "full"]) == 2
    err = capsys.readouterr().err
    assert err == ("refused: a comparison run runs on a clean checkout: the checkout has 1 changed or untracked "
                   "file(s) (framework/eval/src/mapnav_eval/score/episode.py); commit or remove them, or run --purpose "
                   "diagnostic\n"), err
    assert not (tmp_path / "experiments").exists()
    monkeypatch.setattr(episode, "worktree_state", lambda repo=None: {"clean": None, "changed": [], "n_changed": None,
                                                                      "error": "not a git repository"})
    assert main([*run, "--mode", "full"]) == 2
    assert "git cannot tell whether the checkout is clean (not a git repository)" in capsys.readouterr().err
    assert main([*run, "--mode", "full", "--purpose", "diagnostic"]) == 2          # a diagnostic run goes on: to
    out = capsys.readouterr().err                                                   # the inputs' refusal here
    assert "warning: not a sealed run: git cannot tell" in out and "holds no inputs" in out


def test_a_manifest_lists_every_file_and_verify_names_what_changed(tmp_path):
    run = tmp_path / "run"
    (run / "evaluation").mkdir(parents=True)
    run_manifest.open_manifest(run, "r1")
    assert "'open', not finalized" in run_manifest.verify(run)
    (run / "report.json").write_text("{}")
    (run / "evaluation" / "episode_record.json").write_text('{"a": 1}')
    (run / "link").symlink_to("report.json")
    (run / ".hidden").write_text("a dot-file is a file like any other")
    doc = run_manifest.finalize(run, "r1")
    assert doc["status"] == "finalized" and doc["n_files"] == 4 and ".hidden" in doc["files"]
    assert doc["files"]["report.json"] == {"sha256": "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a",
                                           "size": 2}
    assert doc["files"]["link"] == {"link": "report.json"} and run_manifest.verify(run) is None
    (run / ".hidden").write_text("a dot-file is a file like any other!")         # changed after finalize
    assert "changed ['.hidden']" in run_manifest.verify(run)
    (run / ".hidden").write_text("a dot-file is a file like any other")
    (run / "evaluation" / ".late").write_text("x")                                # added after finalize
    assert "not listed ['evaluation/.late']" in run_manifest.verify(run)
    (run / "evaluation" / ".late").unlink()
    assert run_manifest.verify(run) is None
    (run / "evaluation" / "episode_record.json").write_text('{"a": 2}')       # same size, other bytes
    assert "changed ['evaluation/episode_record.json']" in run_manifest.verify(run)
    (run / "evaluation" / "episode_record.json").write_text('{"a": 1}')
    (run / "report.json").unlink()
    assert "missing ['report.json']" in run_manifest.verify(run)
    (run / run_manifest.MANIFEST).write_text("{not json")
    assert "unreadable" in run_manifest.verify(run)
    (run / run_manifest.MANIFEST).write_text(json.dumps({"schema": "other/1"}))
    assert "is not mapnav.run_manifest/1" in run_manifest.verify(run)
