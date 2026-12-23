"""The upload of a MapLadder version's truth to its private Hub dataset (owner decision O51, ``truth_upload``), on the
fixture's synthetic archive (``mapladder_fixture``) and a stand-in of the Hub repository's calls (``StandIn``): what an
upload holds, that the repository is private (made so when it is missing, refused when it is not), that the commit is
the version's truth and nothing else, that a tag is never moved, and that every file at the tag is checked against the
archive. Nothing here reaches the Hub, and the Hub's client is never imported."""
import json
import sys

import pytest

import mapladder_fixture as F
from mapnav_runner import areas, truth_upload as U
from mapnav_runner.__main__ import main

TRUTH = len(areas.HUB_TRUTH)            # truth files per area


class StandIn:
    """The truth dataset's calls (``truth_upload.HubRepo``'s), kept in memory: trees by commit, tags, each call."""

    def __init__(self, private=None, main=None, tags=None, lfs_from=1 << 40):
        self.is_private, self.lfs_from = private, lfs_from     # a file of lfs_from bytes or more is held in LFS
        self.trees = {"c0": dict(main or {})}
        self.heads, self.refs, self.calls = ["c0"], dict(tags or {}), []

    def held(self, f):
        return (f.size, "pointer" if f.size >= self.lfs_from else f.blob_id(),
                f.sha256 if f.size >= self.lfs_from else None)

    def private(self):
        return self.is_private

    def create_private(self):
        self.calls.append(("create_private",))
        self.is_private = True

    def tags(self):
        return dict(self.refs)

    def head(self):
        return self.heads[-1]

    def files(self, revision):
        return dict(self.trees[self.refs.get(revision) or (self.heads[-1] if revision == "main" else revision)])

    def commit(self, sent, deleted, message):
        tree = dict(self.trees[self.heads[-1]])
        tree.update({f.path: self.held(f) for f in sent})
        for p in deleted:
            del tree[p]
        oid = f"c{len(self.heads)}"
        self.trees[oid] = tree
        self.heads.append(oid)
        self.calls.append(("commit", len(sent), len(deleted), message))
        return oid

    def tag(self, name, revision, message):
        self.calls.append(("tag", name, revision))
        self.refs[name] = revision


def test_an_upload_holds_every_areas_truth_files_each_as_the_archive_indexes_it(tmp_path):
    """Each area's truth, at its archive path: the store's truth files (``areas.HUB_TRUTH``, every file but the
    maps), each checked against the archive's index.json before anything is sent."""
    archive = F.write_archive(tmp_path / "archive")
    version, files = U.truth_files(archive)
    assert version == F.VERSION and len(files) == TRUTH * len(F.AREAS)
    assert {f.path for f in files} == {areas.archive_path(a["config"], a["dataset_area"], rel)
                                       for a in F.AREAS.values() for rel in areas.HUB_TRUTH}
    assert not [f for f in files if "/maps/" in f.path or f.path.endswith(".png")]
    assert U.plan(archive) == {"repo": areas.HUB_TRUTH_REPO, "version": F.VERSION, "tag": F.HUB_TAG,
                               "areas": len(F.AREAS), "files": len(files), "bytes": sum(f.size for f in files)}
    F.area_path(archive, "mlT", "truth/L2/warp.json").write_text("{}\n")
    with pytest.raises(areas.AreaRefused, match="truth/L2/warp.json has sha256 .*, the archive's index.json lists"):
        U.truth_files(archive)


def test_a_missing_repository_is_made_private_then_the_version_committed_and_tagged(tmp_path):
    """The repository made private first; one commit holding exactly the version's truth (a file of another version
    under data/ deleted, the card kept); the version's tag on it; every file at the tag checked against the archive."""
    archive = F.write_archive(tmp_path / "archive")
    _, files = U.truth_files(archive)
    hub = StandIn(private=None, main={"README.md": (10, "card", None), "data/old/area_Z/area.json": (2, "x", None)})
    record = U.upload(archive, hub)
    assert hub.calls == [("create_private",), ("commit", len(files), 1, f"MapLadder {F.VERSION}: the truth of 2 areas"),
                         ("tag", F.HUB_TAG, "c1")]
    assert set(hub.files(F.HUB_TAG)) == {f.path for f in files} | {"README.md"}
    assert record == {"repo": areas.HUB_TRUTH_REPO, "version": F.VERSION, "tag": F.HUB_TAG, "areas": 2,
                      "files": len(files), "bytes": sum(f.size for f in files), "commit": "c1", "commits": 1,
                      "sent": len(files), "deleted": 1, "already": False, "private": True,
                      "seconds": record["seconds"]}


def test_a_version_goes_in_commits_of_a_bounded_size_and_its_tag_on_the_last(tmp_path, monkeypatch):
    """The files go in commits of at most BATCH_FILES files and BATCH_BYTES bytes, in order, the deletions in the
    first; the tag is on the last commit, whose tree is the version's truth."""
    archive = F.write_archive(tmp_path / "archive")
    _, files = U.truth_files(archive)
    monkeypatch.setattr(U, "BATCH_FILES", 10)
    monkeypatch.setattr(U, "BATCH_BYTES", max(f.size for f in files) * 3)
    runs = U.batches(files)
    assert [f for run in runs for f in run] == files and all(len(run) <= 10 for run in runs)
    assert all(sum(f.size for f in run) <= U.BATCH_BYTES for run in runs if len(run) > 1) and len(runs) > 3
    hub = StandIn(private=True, main={"data/old/area_Z/area.json": (2, "x", None)})
    record = U.upload(archive, hub)
    commits = [c for c in hub.calls if c[0] == "commit"]
    assert [c[1] for c in commits] == [len(run) for run in runs]
    assert [c[2] for c in commits] == [1] + [0] * (len(runs) - 1)
    assert commits[0][3].endswith(f"(1/{len(runs)})") and hub.calls[-1] == ("tag", F.HUB_TAG, f"c{len(runs)}")
    assert record["commits"] == len(runs) and set(hub.files(F.HUB_TAG)) == {f.path for f in files}


def test_a_repository_that_is_not_private_is_refused_before_anything_is_sent(tmp_path):
    archive = F.write_archive(tmp_path / "archive")
    hub = StandIn(private=False)
    with pytest.raises(areas.AreaRefused, match="is not private: the truth is never made public"):
        U.upload(archive, hub)
    assert hub.calls == []


def test_a_file_the_repository_holds_as_it_is_is_not_sent_again(tmp_path):
    """The next version's upload sends only what changed (here one warp) and deletes what it no longer holds; a file
    the Hub keeps in LFS is compared by its sha256."""
    archive = F.write_archive(tmp_path / "archive")
    hub = StandIn(private=True, lfs_from=2000)
    U.upload(archive, hub)
    nxt = F.write_archive(tmp_path / "next", version="0.0.2-test")
    F.edit_json(nxt, "mlT", "truth/L1/warp.json", lambda d: d.update(note="moved"))
    record = U.upload(nxt, hub)
    assert hub.calls[-2:] == [("commit", 1, 0, "MapLadder 0.0.2-test: the truth of 2 areas"),
                              ("tag", "v0.0.2-test", "c2")]
    assert (record["sent"], record["deleted"]) == (1, 0) and set(hub.refs) == {F.HUB_TAG, "v0.0.2-test"}
    assert hub.files(F.HUB_TAG) != hub.files("v0.0.2-test")           # each tag keeps its version's truth


def test_a_tag_is_never_moved(tmp_path):
    """A version whose tag holds its truth already sends nothing; one whose tag holds other files is refused."""
    archive = F.write_archive(tmp_path / "archive")
    hub = StandIn(private=True)
    U.upload(archive, hub)
    calls = list(hub.calls)
    assert U.upload(archive, hub)["already"] is True and hub.calls == calls
    F.edit_json(archive, "mlU", "truth/L0/labels_PRIVATE.json", lambda d: d.update(note="changed"))
    with pytest.raises(areas.AreaRefused, match=f"has the tag {F.HUB_TAG} already, and it holds other files "
                                                 r"\(data/indoor_test_grid/area_U/truth/L0/labels_PRIVATE.json is not "
                                                 "the archive's; 1 in all\\): a tag is never moved"):
        U.upload(archive, hub)
    assert hub.calls == calls


def test_a_tag_that_does_not_hold_the_archives_truth_is_refused(tmp_path):
    """After the tag, every file it holds is checked against the archive: a file the Hub lost is named."""
    archive = F.write_archive(tmp_path / "archive")

    class Lossy(StandIn):
        def files(self, revision):
            held = super().files(revision)
            if revision == F.HUB_TAG:
                held.pop(next(p for p in sorted(held) if p.endswith("r_star.json")))
            return held
    with pytest.raises(areas.AreaRefused, match=f"the tag {F.HUB_TAG} of {areas.HUB_TRUTH_REPO} does not hold the "
                                                 "archive's truth: data/.*/truth/r_star/r_star.json is missing"):
        U.upload(archive, Lossy(private=True))


def test_the_command_shows_the_plan_and_commits_only_with_the_token_and_the_hubs_client(tmp_path, monkeypatch,
                                                                                     capsys):
    """``./mapnav area upload-truth --dataset ARCHIVE`` prints what it would send and sends nothing; ``--commit`` is
    refused in one line without the token in HF_TOKEN, and without the Hub's client in the Python that runs it."""
    archive = F.write_archive(tmp_path / "archive")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    assert main(["area", "upload-truth", "--dataset", str(archive)]) == 0
    assert json.loads(capsys.readouterr().out) == U.plan(archive)
    assert main(["area", "upload-truth", "--dataset", str(archive), "--commit"]) == 2
    err = capsys.readouterr().err
    assert "HF_TOKEN" in err and err.count("\n") == 1
    monkeypatch.setenv("HF_TOKEN", F.TOKEN)
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)            # the client is not importable
    assert main(["area", "upload-truth", "--dataset", str(archive), "--commit"]) == 2
    err = capsys.readouterr().err
    assert "needs the Hub's client, huggingface_hub" in err and F.TOKEN not in err and err.count("\n") == 1
