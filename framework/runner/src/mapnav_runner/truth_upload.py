"""The truth of a MapLadder version on the Hub (owner decision O51): every area's truth files of a full MapLadder
archive (``areas.HUB_TRUTH``: the area spec, the ground-truth graph and R*, and per level the warp, the labels and the
drawn graph), each at its archive path (``areas.archive_path``), committed to the private truth dataset
(``areas.HUB_TRUTH_REPO``) as that version's tree and tagged with the maps' version tag (``v<version>``), so that
``./mapnav area prepare`` fetches an area's truth with the token alone. The dataset owner's tool, run once per version:

    ./mapnav area upload-truth --dataset ARCHIVE            # what the upload holds; nothing is sent
    ./mapnav area upload-truth --dataset ARCHIVE --commit   # the commit and its tag

Every file is checked against the archive's ``index.json`` before anything is sent. The repository must be private: one
that does not exist is made private, one that is not is refused, and nothing here makes one public. The upload's commits
leave exactly the version's truth under ``data/`` (a file of another version there is deleted, a file the repository
holds as it is is not sent again), at most ``BATCH_FILES`` files and ``BATCH_BYTES`` bytes each (the Hub takes a
commit's small files inside its request), and the tag goes on the last; a version whose tag exists already is refused
unless the tag holds that version's truth (then nothing is sent), as a tag is never moved. After the tag every file it
holds under ``data/`` is checked against the archive, by its git blob id or, for a file the Hub keeps in LFS, its
sha256. The access token, one with write access, comes from ``HF_TOKEN`` only; the Hub's client, ``huggingface_hub``, is
imported here only and must be in the Python that runs the command (``HubRepo``; a test gives a stand-in of its calls
instead).
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .areas import HUB_TRUTH, HUB_TRUTH_REPO, AreaRefused, archive_path, dataset_index, file_sha256

PREFIX = "data/"          # the truth's folder in the dataset; the repository's other files (its card) are not touched
BATCH_FILES, BATCH_BYTES = 500, 64 << 20          # the most one commit sends
Remote = Tuple[int, str, Optional[str]]          # a file the Hub lists: (size, git blob id, LFS sha256 or None)


@dataclass(frozen=True)
class TruthFile:
    path: str           # its path in the archive and in the truth dataset
    local: Path         # the archive's file
    sha256: str
    size: int

    def blob_id(self) -> str:
        """Its git blob id, what the Hub lists for a file it keeps in git."""
        h = hashlib.sha1(f"blob {self.size}\0".encode())
        with open(self.local, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    def held_as(self, remote: Optional[Remote]) -> bool:
        """Whether the Hub's file ``remote`` is this file."""
        if remote is None or remote[0] != self.size:
            return False
        return remote[2] == self.sha256 if remote[2] else remote[1] == self.blob_id()


def tag_of(version: str) -> str:
    """A version's tag in the truth dataset: the maps' (the manifests' ``hub_tag``)."""
    return f"v{version}"


def truth_files(archive: Path) -> Tuple[str, List[TruthFile]]:
    """(version, files): every area's truth files in the archive, each checked against the archive's index.json."""
    version, index = dataset_index(archive)
    listed = index.get("files") or {}
    out = []
    for area, entry in sorted((index.get("areas") or {}).items()):
        for rel in HUB_TRUTH:
            path = archive_path(entry["config"], area, rel)
            row, local = listed.get(path), Path(archive) / path
            if row is None or not local.is_file():
                raise AreaRefused(f"MapLadder {version} has no file {path}")
            digest = file_sha256(local)
            if digest != row["sha256"]:
                raise AreaRefused(f"{local} has sha256 {digest}, the archive's index.json lists {row['sha256']}")
            out.append(TruthFile(path, local, digest, local.stat().st_size))
    return version, out


def summary(version: str, files: Sequence[TruthFile]) -> dict:
    """What an upload of ``files`` holds: the repository, the version and its tag, the areas, the files, the bytes."""
    return {"repo": HUB_TRUTH_REPO, "version": version, "tag": tag_of(version),
            "areas": len({f.path.split("/")[2] for f in files}), "files": len(files),
            "bytes": sum(f.size for f in files)}


def plan(archive: Path) -> dict:
    """What an upload of the archive's truth holds; nothing is sent."""
    return summary(*truth_files(archive))


def batches(files: Sequence[TruthFile]) -> List[List[TruthFile]]:
    """``files`` in order, cut into runs of at most ``BATCH_FILES`` files and ``BATCH_BYTES`` bytes (one larger file is
    a run of its own)."""
    out, run, size = [], [], 0
    for f in files:
        if run and (len(run) == BATCH_FILES or size + f.size > BATCH_BYTES):
            out.append(run)
            run, size = [], 0
        run.append(f)
        size += f.size
    return out + ([run] if run else [])


def differences(files: Sequence[TruthFile], held: Dict[str, Remote]) -> List[str]:
    """How the Hub's files under ``data/`` (``held``) differ from ``files``, one line each ([]: they are the same)."""
    want = {f.path: f for f in files}
    out = [f"{p} is missing" for p in sorted(set(want) - set(held))]
    out += [f"{p} is not the archive's" for p in sorted(set(want) & set(held)) if not want[p].held_as(held[p])]
    out += [f"{p} is not in the archive" for p in sorted(p for p in held if p.startswith(PREFIX) and p not in want)]
    return out


def upload(archive: Path, hub) -> dict:
    """The archive's version of the truth committed to the truth dataset and tagged (the module's rules); returns the
    upload's record. ``hub``: the repository's calls (``HubRepo``, or a test's stand-in)."""
    started = time.monotonic()
    version, files = truth_files(archive)
    tag = tag_of(version)
    if hub.private() is None:
        hub.create_private()
    if hub.private() is not True:
        raise AreaRefused(f"{HUB_TRUTH_REPO} is not private: the truth is never made public (owner decision O51)")
    record = summary(version, files)
    tags = hub.tags()
    if tag in tags:
        problems = differences(files, hub.files(tag))
        if problems:
            raise AreaRefused(f"{HUB_TRUTH_REPO} has the tag {tag} already, and it holds other files ({problems[0]}; "
                              f"{len(problems)} in all): a tag is never moved")
        return {**record, "commit": tags[tag], "commits": 0, "sent": 0, "deleted": 0, "already": True,
                "private": True, "seconds": round(time.monotonic() - started)}
    held = hub.files("main")
    sent = [f for f in files if not f.held_as(held.get(f.path))]
    stale = sorted(p for p in held if p.startswith(PREFIX) and p not in {f.path for f in files})
    runs = batches(sent) or ([[]] if stale else [])
    commit = None if runs else hub.head()          # nothing to change: the tag on the head, the truth already
    for i, run in enumerate(runs, 1):              # the deletions go in the first commit
        part = f" ({i}/{len(runs)})" if len(runs) > 1 else ""
        commit = hub.commit(run, stale if i == 1 else [], f"MapLadder {version}: the truth of {record['areas']} "
                                                           f"areas{part}")
    hub.tag(tag, commit, f"MapLadder {version}: the truth files of every area (owner decision O51)")
    problems = differences(files, hub.files(tag))
    if problems:
        raise AreaRefused(f"the tag {tag} of {HUB_TRUTH_REPO} does not hold the archive's truth: {problems[0]} "
                          f"({len(problems)} in all)")
    if hub.private() is not True:
        raise AreaRefused(f"{HUB_TRUTH_REPO} is no longer private: make it private at once (owner decision O51)")
    return {**record, "commit": commit, "commits": len(runs), "sent": len(sent), "deleted": len(stale),
            "already": False, "private": True, "seconds": round(time.monotonic() - started)}


class HubRepo:
    """The truth dataset's calls through the Hub's client (``huggingface_hub``), with the token given."""

    def __init__(self, token: str, repo: str = HUB_TRUTH_REPO):
        try:
            from huggingface_hub import HfApi
        except ImportError:
            raise AreaRefused("the upload needs the Hub's client, huggingface_hub, in the Python that runs "
                              "it") from None
        self.api, self.repo = HfApi(token=token), repo

    def private(self) -> Optional[bool]:
        """Whether the repository is private; None when it does not exist."""
        from huggingface_hub.utils import RepositoryNotFoundError
        try:
            return bool(self.api.dataset_info(self.repo).private)
        except RepositoryNotFoundError:
            return None

    def create_private(self) -> None:
        self.api.create_repo(self.repo, repo_type="dataset", private=True)

    def tags(self) -> Dict[str, str]:
        return {t.name: t.target_commit for t in self.api.list_repo_refs(self.repo, repo_type="dataset").tags}

    def head(self) -> str:
        return self.api.dataset_info(self.repo).sha

    def files(self, revision: str) -> Dict[str, Remote]:
        from huggingface_hub.hf_api import RepoFile
        out = {}
        for item in self.api.list_repo_tree(self.repo, revision=revision, recursive=True, repo_type="dataset"):
            if isinstance(item, RepoFile):
                out[item.path] = (item.size, item.blob_id, item.lfs.sha256 if item.lfs else None)
        return out

    def commit(self, sent: Sequence[TruthFile], deleted: Sequence[str], message: str) -> str:
        from huggingface_hub import CommitOperationAdd, CommitOperationDelete
        operations = [CommitOperationAdd(path_in_repo=f.path, path_or_fileobj=str(f.local)) for f in sent]
        operations += [CommitOperationDelete(path_in_repo=p) for p in deleted]
        return self.api.create_commit(self.repo, repo_type="dataset", operations=operations, commit_message=message,
                                      revision="main").oid

    def tag(self, name: str, revision: str, message: str) -> None:
        self.api.create_tag(self.repo, tag=name, revision=revision, tag_message=message, repo_type="dataset")
