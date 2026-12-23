"""The MapLadder area tools (owner decision O30, ``areas``): ``./mapnav area prepare | draw | check`` on a synthetic
archive (``mapladder_fixture``: an outdoor development area mlT and an indoor test area mlU) whose maps and truth a
stand-in Hub serves (owner decisions O48, O51: both with the HF_TOKEN token; a new area's pins from the archive the
profile names by version), the manifest and its pins, the two stores (a test area's sealed), the truth reader and the
inputs builder on a MapLadder area, and the runs an episode of one refuses (no request sentence yet, O27; a test
area's diagnostic run, O24; a comparison run its score would refuse, D8). The comparison rasters:
``test_area_rasters.py``; the committed Stage-1 areas: ``test_stage1_areas.py``."""
import functools
import http.server
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import threading

import pytest

import mapladder_fixture as F
from mapnav_runner import areas, episode_draw, inputs, mapladder_closures, truth
from mapnav_runner.__main__ import main
from mapnav_eval.provenance import file_sha256


@pytest.fixture
def ladder(tmp_path, monkeypatch):
    # the fixture's areas carry area C's parse under their own names, so their goal places lie far off their goals:
    # the build check of finding F1 (inputs.GOAL_ZONE_CHECK; test_inputs) would refuse their rows
    monkeypatch.setattr(inputs, "GOAL_ZONE_CHECK", False)
    m, archive = F.install(tmp_path, monkeypatch)
    yield m, archive
    for store in (m.area_store, m.sealed_area_store):      # a sealed folder is left as pytest can remove it
        if store.exists():
            areas.unseal(store)


def statuses(lines):
    return {name: status for status, name, _ in lines}


def detail(lines, name):
    return next(d for _, n, d in lines if n == name)


# ----- prepare, draw, check ------------------------------------------------------------------------------------------
def test_an_area_enters_through_prepare_draw_and_check(ladder):
    """``prepare --pin`` copies the 23 files the area uses (``FILE_RULES``) from the archive into the area store and
    pins each in the manifest with the dataset's details from the archive's index; ``draw --pin`` draws the episodes
    into the store and pins them (a development area's manifest also shows their summary); ``check`` passes and
    waits for the request sentences (O27), the scorer config's comparison pins (D8), an Isaac stage on this machine
    and the maps' parses only."""
    m, archive = ladder
    rows, record = F.drop_in("mlT", m, archive)
    doc = areas.read_manifest("mlT")
    assert doc["dataset"] == {"name": "MapLadder", "version": F.VERSION, "hub_tag": F.HUB_TAG, "area": "area_T",
                              "config": "outdoor_test_grid", "engine": "0.0-test", "valid": {L: True for L in F.LEVELS},
                              "source_scene": "invented for the tests", "license": "mit"}
    assert sorted(doc["files"]) == sorted(areas.FILE_RULES) and len(doc["files"]) == 23
    assert doc["files"]["maps/L2/map.png"]["from"] == "data/outdoor_test_grid/area_T/L2/map_2000.png"
    assert doc["files"]["truth/L2/labels.json"]["from"].endswith("truth/L2/labels_PRIVATE.json")
    assert list(doc["derived"]) == [areas.AREA_FRAME]
    folder = m.area_store / "area_mlT"
    for rel in [*areas.FILE_RULES, areas.AREA_FRAME, areas.RECORD, "truth/episodes/dev/episodes.jsonl",
                "truth/episodes/dev/draw.json"]:
        assert (folder / rel).is_file(), rel
    assert not list(folder.rglob("*_PRIVATE*")) and not (folder / "truth/L1/georef.json").exists()
    ep = doc["episodes"]
    assert ep["rows"] == len(rows) == 30 and ep["generator"] == episode_draw.GENERATOR and ep["seed"] == 20261026
    assert [s["ladder_episode"] for s in ep["summary"]] == [f"area_mlT-dev-000{i}" for i in range(1, 7)]
    assert record["area"] == "mlT" and record["dataset_area"] == "area_T"
    lines = areas.check("mlT", m)
    waits = ["request sentences", "comparison scoring", "Isaac stage", "map parses"]
    assert [n for s, n, _ in lines if s != areas.PASS] == waits
    assert {s for s, n, _ in lines if n in waits} == {areas.PENDING}
    frame = json.loads((folder / areas.AREA_FRAME).read_text())
    assert frame["frame_carla"] == {"x0": 0.0, "x1": 400.0, "y0": 0.0, "y1": 400.0} and frame["margin_m"] == 20.0


def test_the_area_command_prints_what_the_area_waits_for(ladder, tmp_path, capsys):
    """``./mapnav area check`` exits 0 for an area dropped in, naming what it waits for, and 1 on a failed check;
    a refusal is one line, exit 2."""
    m, archive = ladder
    profile = tmp_path / "machine.json"
    profile.write_text(json.dumps({"area_store": str(m.area_store), "sealed_area_store": str(m.sealed_area_store)}))
    assert main(["area", "prepare", "mlT", "--dataset", str(archive), "--pin", "--machine", str(profile)]) == 0
    assert json.loads(capsys.readouterr().out)["files"] == 24
    assert main(["area", "draw", "mlT", "--pin", "--machine", str(profile)]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("area mlT: 30 rows (6 episodes x 5 levels), sha256 ") and len(out) == 7
    assert main(["area", "check", "mlT", "--machine", str(profile)]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[-1] == ("area mlT: dropped in; waits for: request sentences, comparison scoring, Isaac stage, "
                       "map parses")
    assert main(["area", "check", "mlT", "--json", "--machine", str(profile)]) == 0
    assert {r["status"] for r in json.loads(capsys.readouterr().out)} == {"PASS", "PENDING"}
    (m.area_store / "area_mlT" / "truth/L1/warp.json").write_text("{}\n")
    assert main(["area", "check", "mlT", "--machine", str(profile)]) == 1
    assert capsys.readouterr().out.splitlines()[-1] == "area mlT: FAILED (files as pinned)"
    import shutil
    shutil.rmtree(m.area_store / "area_mlT")                  # not prepared here: what it waits for is still named
    assert main(["area", "check", "mlT", "--machine", str(profile)]) == 1
    out = capsys.readouterr().out.splitlines()
    assert [line.split(":")[0] for line in out if line.startswith("PENDING")] == [
        "PENDING request sentences", "PENDING comparison scoring", "PENDING Isaac stage", "PENDING map parses"]
    assert out[-1] == ("area mlT: FAILED (store); waits for: request sentences, comparison scoring, Isaac stage, map "
                       "parses")
    assert main(["area", "draw", "mlU", "--machine", str(profile)]) == 2
    err = capsys.readouterr().err
    assert err.startswith("refused: the manifest of mlU pins no files yet: ./mapnav area prepare mlU") and \
        err.count("\n") == 1


def test_a_test_area_lives_sealed_in_its_own_store(ladder):
    """Owner decisions O24 and O30: a test area lives wholly in the sealed area store, read only once prepared (drawing
    again unseals it for the write and seals it again); its manifest holds the pins only, no summary of its episodes;
    the check fails when someone may write it."""
    m, archive = ladder
    F.drop_in("mlU", m, archive)
    folder = m.sealed_area_store / "area_mlU"
    assert folder.is_dir() and not (m.area_store / "area_mlU").exists()
    assert areas.writable(folder) == []
    doc = areas.read_manifest("mlU")
    assert doc["split"] == "test" and "summary" not in doc["episodes"]
    areas.draw("mlU", machine=m)
    assert areas.writable(folder) == []
    lines = areas.check("mlU", m)
    assert statuses(lines)["store"] == areas.PASS and "sealed: every file and folder read only" in detail(lines, "store")
    target = folder / "truth" / "area.json"
    target.chmod(target.stat().st_mode | stat.S_IWUSR)
    lines = areas.check("mlU", m)
    assert statuses(lines)["store"] == areas.FAIL and "truth/area.json" in detail(lines, "store")


def _refused(fn, words):
    with pytest.raises(areas.AreaRefused) as got:
        fn()
    assert words in str(got.value), str(got.value)


def test_prepare_takes_the_pinned_files_of_the_pinned_version_only(ladder, tmp_path):
    """Owner decisions O29 and O30: an area is prepared from the MapLadder version its manifest pins, each file as the
    archive's own index lists it and as the manifest pins it; an existing folder only with --force; --pin only for an
    area that pins no files yet."""
    m, archive = ladder
    other = F.write_archive(tmp_path / "other", version="0.0.2-test")
    _refused(lambda: areas.prepare("mlT", other, machine=m, pin=True), "the manifest of mlT pins 0.0.1-test")
    _refused(lambda: areas.prepare("mlT", tmp_path / "nothing", machine=m, pin=True),
             f"the MapLadder 0.0.1-test archive {tmp_path / 'nothing'} does not exist")
    (tmp_path / "nothing").mkdir()
    _refused(lambda: areas.prepare("mlT", tmp_path / "nothing", machine=m, pin=True), "is not a MapLadder archive")
    path = F.area_path(archive, "mlT", "truth/L2/warp.json")
    path.write_text(path.read_text().replace('"s": 0.2', '"s": 0.25'))
    _refused(lambda: areas.prepare("mlT", archive, machine=m, pin=True), "the archive's index.json lists")
    F.reindex(archive, "mlT", "truth/L2/warp.json")
    areas.prepare("mlT", archive, machine=m, pin=True)
    _refused(lambda: areas.prepare("mlT", archive, machine=m, pin=True), "pins its files already")
    _refused(lambda: areas.prepare("mlT", archive, machine=m), "exists (use --force")
    areas.prepare("mlT", archive, machine=m, force=True)
    F.edit_json(archive, "mlT", "truth/L1/labels_PRIVATE.json", lambda d: d["labels"].pop())
    _refused(lambda: areas.prepare("mlT", archive, machine=m, force=True), "the manifest of mlT pins")
    F.area_path(archive, "mlU", "truth/L0/warp.json").unlink()
    _refused(lambda: areas.prepare("mlU", archive, machine=m, pin=True), "has no file data/indoor_test_grid/area_U")


@pytest.mark.parametrize("stores, words", [
    ({"area_store": None}, "names no area_store"),
    ({"area_store": Path("relative/areas")}, "is not an absolute path"),
    ({"area_store": "checkout"}, "lies in the git checkout"),
    ({"area_store": "symlink"}, "lies in the git checkout"),
])
def test_an_area_store_is_named_absolute_and_outside_every_checkout(ladder, tmp_path, stores, words):
    """Owner decision O30: the stores are the machine profile's (no default), absolute and outside every git checkout
    (the truth they hold is never committed), a store whose path leads into one by a symbolic link too."""
    import dataclasses
    m, archive = ladder
    if stores["area_store"] in ("checkout", "symlink"):
        _git_init(tmp_path / "repo")
        (tmp_path / "repo" / "stores").mkdir()
        if stores["area_store"] == "symlink":
            (tmp_path / "link").symlink_to(tmp_path / "repo" / "stores")
        stores = {"area_store": tmp_path / ("repo/stores" if stores["area_store"] == "checkout" else "link")}
    _refused(lambda: areas.prepare("mlT", archive, machine=dataclasses.replace(m, **stores), pin=True), words)


# ----- what a git checkout is: git's own test of a repository (areas.checkout_of) ------------------------------------
def _git_env():
    """The environment git runs in for these fixtures: no GIT_* variable of the caller's, no system or user config."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)
    return env


def _git(*args, cwd):
    return subprocess.run(["git", "-c", "init.defaultBranch=main", "-c", "user.name=t", "-c", "user.email=t@t",
                           *args], cwd=cwd, env=_git_env(), capture_output=True, text=True,
                          errors="surrogateescape")       # git prints a path's bytes as they are


def _git_init(folder):
    """A real repository made by ``git init`` (with one commit, so a worktree can be added to it)."""
    folder.mkdir(parents=True, exist_ok=True)
    for args in (("init", "-q"), ("commit", "-q", "--allow-empty", "-m", "c")):
        done = _git(*args, cwd=folder)
        assert done.returncode == 0, done.stderr
    return folder


def _git_toplevel(folder):
    """git's own answer for a folder: the top of its checkout, or None with git's words for why it is none."""
    done = _git("rev-parse", "--show-toplevel", cwd=folder)
    if done.returncode == 0:
        return Path(done.stdout.strip()), ""
    return None, done.stderr


def _repository(t):
    _git_init(t / "r")
    return t / "r" / "a" / "b", t / "r"


def _linked_worktree(t):
    _git_init(t / "r")
    done = _git("worktree", "add", "-q", str(t / "w"), cwd=t / "r")
    assert done.returncode == 0, done.stderr
    assert (t / "w" / ".git").is_file()                 # the instrument: a worktree's .git is a gitdir: file
    return t / "w" / "x", t / "w"


def _non_utf8_name(t, name):
    """A file name holding a byte that is no UTF-8 (Latin-1 e acute), made only where the file system takes it."""
    named = t / os.fsdecode(name.encode() + b"\xe9")
    try:
        (t / os.fsdecode(b"probe\xe9")).mkdir()
    except (OSError, UnicodeError) as e:
        pytest.skip(f"this file system refuses a file name that is no UTF-8 ({e})")
    return named


def _linked_worktree_at_a_non_utf8_path(t):
    """A worktree whose ``gitdir:`` path holds a byte that is no UTF-8: read as the file system's names are."""
    _git_init(t / "r")
    w = _non_utf8_name(t, "w")
    done = _git("worktree", "add", "-q", str(w), cwd=t / "r")
    assert done.returncode == 0, done.stderr
    assert b"\xe9" in (w / ".git").read_bytes()         # the instrument: the byte is in the pointer
    return w / "x", w


def _submodule_at_a_non_utf8_path(t):
    """A submodule (a ``gitdir:`` relative to it into the superproject's git directory) of such a name: the
    submodule is named, not the superproject."""
    _git_init(t / "src")
    _git_init(t / "super")
    sub = _non_utf8_name(t / "super", "sub")
    done = _git("-c", "protocol.file.allow=always", "submodule", "add", "-q", str(t / "src"), sub.name,
                cwd=t / "super")
    assert done.returncode == 0, done.stderr
    assert (sub / ".git").is_file() and b"\xe9" in (sub / ".git").read_bytes()
    return sub / "x", sub


def _nested_repository(t):
    """A repository inside a repository: the nearest is named."""
    _git_init(t / "r")
    _git_init(t / "r" / "inner")
    return t / "r" / "inner" / "s", t / "r" / "inner"


def _git_directory_whose_head_is_a_link(t):
    """git takes a HEAD that is a symbolic link into refs/ (its old form), so this is a repository; the link names a
    branch not made yet, so it leads to no file and only the link itself tells it is a HEAD."""
    _git_init(t / "r")
    (t / "r" / ".git" / "HEAD").unlink()
    (t / "r" / ".git" / "HEAD").symlink_to("refs/heads/unborn")
    assert not (t / "r" / ".git" / "HEAD").exists()      # the instrument: a link that leads to no file
    return t / "r" / "s", t / "r"


def _git_folder_without_refs(t):
    """HEAD and objects but no refs: no git directory (both are needed)."""
    (t / "p" / ".git" / "objects").mkdir(parents=True)
    (t / "p" / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
    return t / "p" / "s", None


def _git_file_naming_a_real_git_directory_without_gitdir(t):
    """A file naming a real git directory under another word (``worktree:``): no pointer git follows."""
    _git_init(t / "g")
    (t / "p").mkdir()
    (t / "p" / ".git").write_text(f"worktree: {t / 'g' / '.git'}\n")
    return t / "p" / "s", None


def _git_file_naming_a_real_git_directory_under_another_seven_letters(t):
    """``Gitdir:`` (git's word is lower case): the text after the first seven characters names a real git directory,
    so only the word itself tells it from a pointer."""
    _git_init(t / "g")
    (t / "p").mkdir()
    (t / "p" / ".git").write_text(f"Gitdir: {t / 'g' / '.git'}\n")
    return t / "p" / "s", None


def _separate_git_dir_relative(t):
    """A .git file naming its git directory by a path relative to the folder that holds it."""
    _git_init(t / "store" / "r")
    shutil.move(str(t / "store" / "r" / ".git"), str(t / "store" / "g"))
    (t / "store" / "r" / ".git").write_text("gitdir: ../g\n")
    return t / "store" / "r" / "s", t / "store" / "r"


def _empty_git_folder(t):
    (t / "p" / ".git").mkdir(parents=True)
    return t / "p" / "s", None


def _git_folder_of_other_things(t):
    (t / "p" / ".git").mkdir(parents=True)
    (t / "p" / ".git" / "notes.txt").write_text("x")
    (t / "p" / ".git" / "objects").mkdir()
    (t / "p" / ".git" / "refs").mkdir()
    return t / "p" / "s", None


def _git_folder_holding_only_head(t):
    (t / "p" / ".git").mkdir(parents=True)
    (t / "p" / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
    return t / "p" / "s", None


def _git_file_of_other_text(t):
    (t / "p").mkdir()
    (t / "p" / ".git").write_text("not a pointer to anything\n")
    return t / "p" / "s", None


def _gitdir_nowhere(t):
    (t / "p").mkdir()
    (t / "p" / ".git").write_text("gitdir: /nowhere\n")
    return t / "p" / "s", None


def _gitdir_relative_nowhere(t):
    (t / "p").mkdir()
    (t / "p" / ".git").write_text("gitdir: ../nowhere/.git\n")
    return t / "p" / "s", None


def _dangling_link(t):
    (t / "p").mkdir()
    (t / "p" / ".git").symlink_to(t / "missing")
    return t / "p" / "s", None


def _real_repository_two_up_past_an_empty_git_folder(t):
    _git_init(t / "r")
    (t / "r" / "m" / ".git").mkdir(parents=True)
    return t / "r" / "m" / "s", t / "r"


def _a_link_into_a_repository(t):
    _git_init(t / "r")
    (t / "r" / "stores").mkdir()
    (t / "link").symlink_to(t / "r" / "stores")
    return t / "link", t / "r"


CHECKOUT_FIXTURES = {f.__name__.lstrip("_"): f for f in (
    _repository, _linked_worktree, _separate_git_dir_relative, _empty_git_folder, _git_folder_of_other_things,
    _git_folder_holding_only_head, _git_file_of_other_text, _gitdir_nowhere, _gitdir_relative_nowhere,
    _dangling_link, _real_repository_two_up_past_an_empty_git_folder, _a_link_into_a_repository,
    _linked_worktree_at_a_non_utf8_path, _submodule_at_a_non_utf8_path, _nested_repository,
    _git_directory_whose_head_is_a_link, _git_folder_without_refs, _git_file_naming_a_real_git_directory_without_gitdir,
    _git_file_naming_a_real_git_directory_under_another_seven_letters)}


@pytest.mark.parametrize("fixture", sorted(CHECKOUT_FIXTURES))
def test_a_folder_is_in_a_checkout_exactly_when_git_says_so(tmp_path, fixture):
    """A folder lies in a git checkout when git would call it one (``areas.checkout_of``): a ``.git`` that is a git
    directory (its HEAD a file or a link) or a ``gitdir:`` file naming one (a linked worktree, a submodule; a path
    relative to its folder; a path whose bytes are no UTF-8), the nearest found (a repository in a repository), the
    path as written then with its links resolved; an empty ``.git`` folder, a folder of other things, one holding only
    ``HEAD`` or no ``refs``, a file of other text (a real git directory under another word), a ``gitdir:`` that leads
    nowhere and a dangling link are none, and the walk goes on past them. Every fixture is made by real git or beside
    it, and held to git's own answer
    (``git rev-parse --show-toplevel``)."""
    base = tmp_path / "t"
    base.mkdir()
    assert areas.checkout_of(base) is None and _git_toplevel(base)[0] is None    # the temp folder lies in no checkout
    folder, top = CHECKOUT_FIXTURES[fixture](base)
    folder.mkdir(parents=True, exist_ok=True)
    git_top, git_words = _git_toplevel(folder)
    if top is None:                                     # git agrees: no repository here
        assert git_top is None and ("not a git repository" in git_words or "invalid gitfile format" in git_words), \
            git_words
        assert areas.checkout_of(folder) is None
    else:                                               # git agrees: this checkout, its top
        assert git_top == top.resolve(), git_words
        found = areas.checkout_of(folder)
        assert found is not None and found.resolve() == top.resolve(), found


def test_a_git_folder_that_cannot_be_read_counts_as_a_checkout(tmp_path):
    """What cannot be told apart is refused, never let through: a ``.git`` folder whose contents cannot be read."""
    if os.geteuid() == 0:
        pytest.skip("root reads a folder whatever its mode")
    (tmp_path / "p" / ".git").mkdir(parents=True)
    assert areas.checkout_of(tmp_path / "p") is None                 # control: the same folder, readable, is none
    (tmp_path / "p" / ".git").chmod(0)
    try:
        assert areas.checkout_of(tmp_path / "p" / "s") == tmp_path / "p"
    finally:
        (tmp_path / "p" / ".git").chmod(0o700)


def test_a_git_file_that_cannot_be_read_counts_as_a_checkout(tmp_path):
    """The same for a ``.git`` file: one that cannot be read may be a pointer to a repository, so it is refused."""
    if os.geteuid() == 0:
        pytest.skip("root reads a file whatever its mode")
    (tmp_path / "p").mkdir()
    (tmp_path / "p" / ".git").write_text("gitdir: /nowhere\n")
    assert areas.checkout_of(tmp_path / "p") is None                 # control: the same file, readable, is none
    (tmp_path / "p" / ".git").chmod(0)
    try:
        assert areas.checkout_of(tmp_path / "p" / "s") == tmp_path / "p"
    finally:
        (tmp_path / "p" / ".git").chmod(0o600)


def test_a_gitdir_into_a_folder_that_cannot_be_searched_counts_as_a_checkout(tmp_path):
    """A ``gitdir:`` naming a path inside a folder that cannot be searched may name a git directory: refused too."""
    if os.geteuid() == 0:
        pytest.skip("root searches a folder whatever its mode")
    _git_init(tmp_path / "locked" / "r")
    (tmp_path / "p").mkdir()
    (tmp_path / "p" / ".git").write_text(f"gitdir: {tmp_path / 'locked' / 'r' / '.git'}\n")
    (tmp_path / "locked" / "r" / ".git").rename(tmp_path / "locked" / "r" / "moved")
    assert areas.checkout_of(tmp_path / "p") is None                 # control: the path, searchable, names nothing
    (tmp_path / "locked" / "r" / "moved").rename(tmp_path / "locked" / "r" / ".git")
    (tmp_path / "locked").chmod(0)
    try:
        assert areas.checkout_of(tmp_path / "p" / "s") == tmp_path / "p"
    finally:
        (tmp_path / "locked").chmod(0o700)


def test_a_path_written_through_a_checkout_is_in_it_even_when_it_resolves_outside(tmp_path):
    """The path as written is searched first, then with its links resolved: a link inside a repository that leads
    out of it is in that checkout. This is stricter than git on purpose (git, asked in the folder the link resolves
    to, sees no repository): a path written through a checkout is refused, as a path resolved into one is, so no
    store, inputs root or experiments folder is ever named by a path that runs through a checkout."""
    _git_init(tmp_path / "r")
    (tmp_path / "out").mkdir()
    (tmp_path / "r" / "ln").symlink_to(tmp_path / "out")
    assert areas.checkout_of(tmp_path / "out") is None               # control: the folder itself lies in none
    assert _git_toplevel(tmp_path / "out")[0] is None
    assert areas.checkout_of(tmp_path / "r" / "ln") == tmp_path / "r"


def test_a_store_beside_an_empty_git_folder_is_taken_and_one_in_a_real_checkout_refused(ladder, tmp_path):
    """Through the store check (``areas.store_dir``, which every area tool reads its store by): a leftover empty
    ``.git`` folder above a store (one nothing can be committed into) does not refuse it; a real repository
    still does, naming it and why."""
    import dataclasses
    m, _ = ladder
    (tmp_path / "home" / ".git").mkdir(parents=True)
    beside = tmp_path / "home" / "store" / "areas"
    assert _git_toplevel(tmp_path / "home")[0] is None
    assert areas.store_dir("dev", dataclasses.replace(m, area_store=beside)) == beside
    _git_init(tmp_path / "home" / "repo")
    inside = tmp_path / "home" / "repo" / "areas"
    _refused(lambda: areas.store_dir("dev", dataclasses.replace(m, area_store=inside)),
             f"area_store {inside} lies in the git checkout {tmp_path / 'home' / 'repo'}: an area store lies outside "
             "every checkout")


@pytest.mark.parametrize("change, words", [
    (lambda d: d.update(extra=1), "unknown keys ['extra']"),
    (lambda d: d.pop("parses"), "missing keys ['parses']"),
    (lambda d: d.update(schema_version="mapnav.mapladder_area/0"), "schema_version"),
    (lambda d: d.update(area="mlX"), "its area is 'mlX'"),
    (lambda d: d.update(split="val"), "split 'val' is not one of ['dev', 'test']"),
    (lambda d: d["dataset"].update(name="OtherSet"), "dataset names MapLadder"),
    (lambda d: d["dataset"].pop("license"), "dataset must hold exactly"),
    (lambda d: d["dataset"].update(valid={"L1": True}), "its validity at every level"),
    (lambda d: d["files"].pop("maps/L1/map.png"), "files must pin exactly 23 store paths"),
    (lambda d: d["files"]["maps/L1/map.png"].update({"from": "data/x/area_T/L1/map.png"}), "is not taken from"),
    (lambda d: d["files"]["maps/L1/map.png"].update(sha256="0" * 63), "needs from, sha256 and bytes"),
    (lambda d: d["episodes"].pop("summary"), "a development area's episodes show their summary"),
    (lambda d: d["episodes"].update(file="truth/episodes/test/episodes.jsonl"), "episodes.file must be"),
    (lambda d: d.update(requests={"sha256": "x"}), "requests must be null or {sha256}"),
    (lambda d: d.update(slot_fixes={"sha256": "0" * 64, "goal": "x"}), "slot_fixes must be null or {sha256}"),
    (lambda d: d["parses"].pop("L4"), "parses must name every level"),
    (lambda d: d["parses"].update(L1={"key": "k"}), "a level's parse is null or {key"),
])
def test_a_manifest_is_refused_for_what_is_wrong_with_it(ladder, change, words):
    """The manifest (``mapnav.mapladder_area/1``): its keys, its split, its dataset, a pin for exactly the files the
    area uses, the episodes' pin (a development area's with its summary), the request file's pin and every level's
    parse slot; every area tool refuses a manifest that is wrong, naming what is."""
    m, archive = ladder
    F.drop_in("mlT", m, archive)
    doc = json.loads(areas.manifest_path("mlT").read_text())
    change(doc)
    areas.write_manifest("mlT", doc)
    _refused(lambda: areas.read_manifest("mlT"), words)
    assert statuses(areas.check("mlT", m)) == {"manifest": areas.FAIL}


def test_a_test_areas_manifest_holds_no_summary_of_its_episodes():
    doc = areas.new_manifest("mlU", "test", "area_U", F.VERSION, F.HUB_TAG)
    doc["episodes"] = {"file": areas.episodes_rel("test"), "sha256": "0" * 64, "rows": 30, "generator": "g",
                       "seed": 1, "summary": []}
    assert any("holds the pins only" in p for p in areas.manifest_problems(doc, "mlU", pinned=False))


def test_the_draw_is_pinned_and_drawn_again_to_the_same_bytes(ladder, monkeypatch):
    """The episodes are pinned by sha256 (``draw --pin`` writes the pin once); every later draw must give the same
    bytes, so a changed generator or a changed area file is refused, never written over the pinned episodes."""
    m, archive = ladder
    _refused(lambda: areas.draw("mlT", machine=m), "pins no files")
    areas.prepare("mlT", archive, machine=m, pin=True)
    _refused(lambda: areas.draw("mlT", machine=m), "pins no episodes yet: draw with --pin")
    _refused(lambda: areas.draw("mlT", machine=m, requests=Path("/nonexistent/requests.json")), "cannot be read")
    rows, _ = areas.draw("mlT", machine=m, pin=True)
    pinned = areas.read_manifest("mlT")["episodes"]["sha256"]
    again, _ = areas.draw("mlT", machine=m)
    assert episode_draw.rows_bytes(again) == episode_draw.rows_bytes(rows)
    assert areas.read_manifest("mlT")["episodes"]["sha256"] == pinned
    monkeypatch.setattr(episode_draw, "SEED", episode_draw.SEED + 1)
    _refused(lambda: areas.draw("mlT", machine=m), f"the manifest of mlT pins {pinned}")


@pytest.mark.parametrize("area", ["mlT", "mlU"])
def test_prepare_again_keeps_what_the_draws_put_there_as_pinned(ladder, tmp_path, area):
    """``prepare --force`` builds the area again from the archive and keeps the store's request file and episodes
    (with their draw's record) where each still matches its pin: an approved request file may be this machine's only
    copy. One that no longer matches is not kept; a prepare stopped between its two renames is put back first."""
    m, archive = ladder
    rows, _ = F.drop_in(area, m, archive)
    path = tmp_path / "requests.json"
    path.write_text(json.dumps(_approved_requests(rows, area)))
    areas.draw(area, machine=m, pin=True, requests=path)
    folder, split = areas.root(area, m), areas.read_manifest(area)["split"]
    drawn = {rel: (folder / rel).read_bytes() for rel in (areas.REQUESTS, areas.episodes_rel(split),
                                                         areas.draw_rel(split))}
    record = areas.prepare(area, archive, machine=m, force=True)
    assert {rel: (folder / rel).read_bytes() for rel in drawn} == drawn
    assert record["kept_from_before"] == [areas.REQUESTS, areas.episodes_rel(split)]
    assert not [n for s, n, _ in areas.check(area, m) if s == areas.FAIL]
    assert (areas.writable(folder) == []) is (area == "mlU")
    areas.unseal(folder)
    (folder / areas.REQUESTS).write_text("{}\n")             # no longer the pinned file: not kept
    areas.prepare(area, archive, machine=m, force=True)
    assert not (folder / areas.REQUESTS).exists() and (folder / areas.episodes_rel(split)).read_bytes() == \
        drawn[areas.episodes_rel(split)]
    areas.unseal(folder)                                      # as a prepare stopped between its two renames leaves it
    folder.rename(folder.with_name(f".{folder.name}.replaced"))
    _refused(lambda: areas.prepare(area, archive, machine=m), "exists (use --force")
    assert (folder / areas.episodes_rel(split)).is_file() and (areas.writable(folder) == []) is (area == "mlU")


def test_prepare_pin_keeps_no_episodes_drawn_from_the_files_it_pins_again(ladder, tmp_path):
    """``prepare --pin`` pins an area's files again (on purpose: its manifest's files and derived set to {}): the
    store's episodes, drawn from the files before, are not kept, so a draw is refused until they are pinned again
    too; the pinned request file is kept."""
    m, archive = ladder
    rows, _ = F.drop_in("mlT", m, archive)
    path = tmp_path / "requests.json"
    path.write_text(json.dumps(_approved_requests(rows, "mlT")))
    areas.draw("mlT", machine=m, pin=True, requests=path)
    doc = areas.read_manifest("mlT")
    doc["files"], doc["derived"] = {}, {}
    areas.write_manifest("mlT", doc)
    record = areas.prepare("mlT", archive, machine=m, force=True, pin=True)
    folder = areas.root("mlT", m)
    assert record["kept_from_before"] == [areas.REQUESTS] and not (folder / areas.episodes_rel("dev")).exists()
    assert (folder / areas.REQUESTS).read_bytes() == path.read_bytes()


def test_an_area_not_prepared_here_is_named_with_the_command_to_prepare_it(ladder):
    """A new area's check names the command that pins its files; an area pinned but not prepared on this machine
    names the command that prepares it here."""
    import shutil
    m, archive = ladder
    lines = areas.check("mlT", m)
    assert statuses(lines) == {"manifest": areas.FAIL}
    assert "pins no files yet: ./mapnav area prepare mlT --pin" in detail(lines, "manifest")
    F.drop_in("mlT", m, archive)
    shutil.rmtree(m.area_store / "area_mlT")                  # pinned here, as on a machine it was not prepared on
    lines = areas.check("mlT", m)
    assert statuses(lines)["store"] == areas.FAIL and detail(lines, "store").endswith(": ./mapnav area prepare mlT")
    waits = ["request sentences", "comparison scoring", "Isaac stage", "map parses"]   # told without its store
    assert [n for s, n, _ in lines if s == areas.PENDING] == waits
    assert detail(lines, "request sentences").startswith("no request file yet")
    assert "./mapnav parse-map --map <the area's store>/maps/<L>/map.png" in detail(lines, "map parses")
    manifest = areas.read_manifest("mlT")
    areas.write_manifest("mlT", {**manifest, "requests": {"sha256": "1" * 64, "approved": None}})
    assert "a request file the owner has not approved yet" in detail(areas.check("mlT", m), "request sentences")
    areas.write_manifest("mlT", manifest)
    _refused(lambda: areas.read_rows("mlT", m), "is not prepared on this machine")
    areas.prepare("mlT", archive, machine=m)                  # prepared, not drawn yet: the check names the draw
    lines = areas.check("mlT", m)
    assert statuses(lines)["episodes as pinned"] == areas.FAIL and \
        "draw the area's episodes (./mapnav area draw mlT)" in detail(lines, "episodes as pinned")


@pytest.mark.parametrize("area", ["mlT", "mlU"])
def test_a_refused_prepare_leaves_the_prepared_area_as_it_was(ladder, monkeypatch, area):
    """A prepare is built beside the area's folder and put in its place only once every check has passed: a
    ``prepare --force`` refused late (here the derived out-of-area frame no longer matches its pin) leaves the
    prepared area byte for byte as it was, and a test area sealed."""
    import mapnav_eval.provenance as provenance
    m, archive = ladder
    F.drop_in(area, m, archive)
    folder = areas.root(area, m)

    def snapshot():
        return {str(q.relative_to(folder)): q.read_bytes() for q in sorted(folder.rglob("*")) if q.is_file()}
    before, sealed = snapshot(), areas.writable(folder)
    assert (sealed == []) is (area == "mlU")                  # a test area sealed, a development area not
    monkeypatch.setattr(provenance, "DEFAULT_AREA_MARGIN_M", provenance.DEFAULT_AREA_MARGIN_M + 5)
    _refused(lambda: areas.prepare(area, archive, machine=m, force=True), "derives to sha256")
    assert snapshot() == before and areas.writable(folder) == sealed
    assert [q.name for q in folder.parent.iterdir()] == [folder.name]       # nothing left beside it
    monkeypatch.setattr(provenance, "DEFAULT_AREA_MARGIN_M", provenance.DEFAULT_AREA_MARGIN_M - 5)
    areas.prepare(area, archive, machine=m, force=True)       # prepared again: put in its place, nothing beside it
    assert [q.name for q in folder.parent.iterdir()] == [folder.name] and (areas.writable(folder) == []) is \
        (area == "mlU")


def test_the_check_fails_where_the_area_is_broken(ladder, monkeypatch):
    """A changed store file or episodes file, a generator that no longer draws the pinned episodes, an area the scorer
    config gives no zones or the other setting's, a level the dataset does not hold valid: each is its own failed
    line."""
    from runner_support import zones_named
    m, archive = ladder
    F.drop_in("mlT", m, archive)
    folder = m.area_store / "area_mlT"
    episodes = folder / "truth/episodes/dev/episodes.jsonl"
    raw = episodes.read_bytes()
    episodes.write_bytes(raw.replace(b'"slot": 1,', b'"slot": 7,', 1))
    assert statuses(areas.check("mlT", m))["episodes as pinned"] == areas.FAIL
    episodes.write_bytes(raw)
    seed = episode_draw.SEED
    monkeypatch.setattr(episode_draw, "SEED", seed + 1)
    lines = areas.check("mlT", m)
    assert statuses(lines)["the draw again"] == areas.FAIL and statuses(lines)["episodes as pinned"] == areas.PASS
    monkeypatch.setattr(episode_draw, "SEED", seed)
    zones_named(monkeypatch, {"area_mlT": "indoor"})
    lines = areas.check("mlT", m)
    assert statuses(lines)["success zones"] == areas.FAIL and "is outdoor" in detail(lines, "success zones")
    zones_named(monkeypatch, {})
    assert statuses(areas.check("mlT", m))["success zones"] == areas.FAIL
    zones_named(monkeypatch, F.ZONES)
    doc = areas.read_manifest("mlT")
    doc["dataset"]["valid"]["L3"] = False
    areas.write_manifest("mlT", doc)
    assert statuses(areas.check("mlT", m))["valid at every level"] == areas.FAIL
    _refused(lambda: areas.draw("mlT", machine=m), "is not valid at every level in MapLadder 0.0.1-test: ['L3']")


def test_a_level_the_dataset_holds_invalid_is_pinned_as_invalid(tmp_path, monkeypatch):
    m, archive = F.install(tmp_path, monkeypatch, invalid=[("area_T", "L2")])
    areas.prepare("mlT", archive, machine=m, pin=True)
    assert areas.read_manifest("mlT")["dataset"]["valid"]["L2"] is False
    _refused(lambda: areas.draw("mlT", machine=m, pin=True), "['L2']")


# ----- the maps from the Hub (owner decision O48) ---------------------------------------------------------------------
def snapshot(folder: Path) -> dict:
    return {str(q.relative_to(folder)): q.read_bytes() for q in sorted(folder.rglob("*")) if q.is_file()}


def stores_profile(m, tmp_path, **keys) -> Path:
    profile = tmp_path / "machine.json"
    profile.write_text(json.dumps({"area_store": str(m.area_store), "sealed_area_store": str(m.sealed_area_store),
                                   **keys}))
    return profile


def test_an_areas_maps_and_truth_come_from_the_hub_and_from_an_archive_only_when_named(ladder, tmp_path):
    """``prepare`` downloads the five maps from the MapLadder dataset (``areas.HUB_REPO``) at the manifest's Hub tag,
    each at ``data/<config>/<area>/<L>.png``, and the truth from the truth dataset (``areas.HUB_TRUTH_REPO``, owner
    decision O51) at its archive path, so a pinned area needs no archive; a new area's pins (--pin) and --dataset copy
    the truth from the archive (one without its maps prepares the area). The record says where each file came from (a
    Hub repository, its tag and path; the archive's path), and the manifest names no Hub repository."""
    m, archive = ladder
    for L in F.LEVELS:
        F.area_path(archive, "mlT", f"{L}/map_2000.png").unlink()
    F.drop_in("mlT", m, archive)
    folder = m.area_store / "area_mlT"
    assert all((folder / "maps" / L / "map.png").read_bytes() == F.hub_file(tmp_path / "hub", "mlT", L).read_bytes()
               for L in F.LEVELS)
    assert len({file_sha256(folder / "maps" / L / "map.png") for L in F.LEVELS}) == 5
    doc = areas.read_manifest("mlT")

    def came_from(record, truth):
        assert list(record["files"]) == list(areas.FILE_RULES) == list(doc["files"])
        for rel, row in record["files"].items():
            where = ({"source": "hub", "repo": areas.HUB_REPO,
                      "path": f"data/outdoor_test_grid/area_T/{rel.split('/')[1]}.png"} if rel.startswith("maps/") else
                     {"source": "hub", "repo": areas.HUB_TRUTH_REPO, "path": doc["files"][rel]["from"]}
                     if truth == "hub" else {"source": "archive", "path": doc["files"][rel]["from"]})
            assert row == {"sha256": doc["files"][rel]["sha256"], **where}, rel
    record = json.loads((folder / areas.RECORD).read_text())
    assert record["builder"] == "mapnav_runner.areas/3"
    assert record["dataset"] == {"version": F.VERSION, "area": "area_T", "archive": str(archive),
                                 "hub": {"repo": "UNSET_MAPNAV_HUB_REPO", "tag": F.HUB_TAG, "truth_repo": None}}
    came_from(record, "archive")
    shutil.rmtree(archive)                                   # pinned: the token alone prepares the area again
    record = areas.prepare("mlT", machine=m, force=True)
    assert record["dataset"] == {"version": F.VERSION, "area": "area_T", "archive": None,
                                 "hub": {"repo": "UNSET_MAPNAV_HUB_REPO", "tag": F.HUB_TAG,
                                         "truth_repo": "UNSET_MAPNAV_HUB_TRUTH_REPO"}}
    came_from(record, "hub")
    assert all(file_sha256(folder / rel) == doc["files"][rel]["sha256"] for rel in areas.FILE_RULES)
    text = areas.manifest_path("mlT").read_text()
    assert areas.HUB_REPO not in text and set(doc["dataset"]) == set(areas.DATASET_KEYS)


def test_prepare_refuses_without_the_token_before_anything_is_made(ladder, tmp_path, monkeypatch, capsys):
    """The token comes from HF_TOKEN only (never a file): without it ``prepare`` is refused in one line before anything
    is made (no store folder, no pin), and an area prepared before stays as it was."""
    m, archive = ladder
    monkeypatch.delenv("HF_TOKEN")
    _refused(lambda: areas.prepare("mlT", archive, machine=m, pin=True), "the maps and truth of mlT come from the "
             "private Hub datasets UNSET_MAPNAV_HUB_REPO and UNSET_MAPNAV_HUB_TRUTH_REPO, and their access token is not in "
             "the HF_TOKEN environment variable")
    assert not m.area_store.exists() and areas.read_manifest("mlT", pinned=False)["files"] == {}
    profile = stores_profile(m, tmp_path)
    assert main(["area", "prepare", "mlT", "--dataset", str(archive), "--pin", "--machine", str(profile)]) == 2
    err = capsys.readouterr().err
    assert err.startswith("refused: the maps and truth of mlT come from the private Hub datasets") and \
        err.count("\n") == 1
    assert not m.area_store.exists()
    monkeypatch.setenv("HF_TOKEN", F.TOKEN)
    F.drop_in("mlT", m, archive)
    folder = m.area_store / "area_mlT"
    before = snapshot(folder)
    monkeypatch.setenv("HF_TOKEN", "")                       # set, but empty: no token
    _refused(lambda: areas.prepare("mlT", archive, machine=m, force=True), "not in the HF_TOKEN environment variable")
    assert snapshot(folder) == before and [q.name for q in folder.parent.iterdir()] == [folder.name]


@pytest.mark.parametrize("level", F.LEVELS)
def test_each_map_from_the_hub_is_checked_against_its_pin(ladder, tmp_path, level):
    """Each map the Hub serves is checked against its pin in the manifest, a new area's (--pin) against the archive's
    index.json: another level's map or other bytes at a level's path are refused, a new area's manifest still pinning
    nothing and a prepared area left as it was, nothing beside it."""
    m, archive = ladder
    path = F.hub_file(tmp_path / "hub", "mlT", level)
    good = path.read_bytes()
    other = F.LEVELS[(F.LEVELS.index(level) + 1) % len(F.LEVELS)]
    path.write_bytes(F.hub_file(tmp_path / "hub", "mlT", other).read_bytes())
    _refused(lambda: areas.prepare("mlT", archive, machine=m, pin=True), f"the map maps/{level}/map.png of mlT from "
             f"the Hub (UNSET_MAPNAV_HUB_REPO at {F.HUB_TAG}, checked against the archive's index.json): "
             f"data/outdoor_test_grid/area_T/{level}.png has sha256 ")
    assert areas.read_manifest("mlT", pinned=False)["files"] == {} and list(m.area_store.iterdir()) == []
    path.write_bytes(good)
    F.drop_in("mlT", m, archive)
    folder = m.area_store / "area_mlT"
    before = snapshot(folder)
    for wrong in (F.hub_file(tmp_path / "hub", "mlT", other).read_bytes(), good + b"\0"):
        path.write_bytes(wrong)
        _refused(lambda: areas.prepare("mlT", archive, machine=m, force=True),
                 f"the map maps/{level}/map.png of mlT from the Hub (UNSET_MAPNAV_HUB_REPO at {F.HUB_TAG}, checked "
                 "against the manifest of mlT)")
        assert snapshot(folder) == before and [q.name for q in folder.parent.iterdir()] == [folder.name]


@pytest.mark.parametrize("rel", ["truth/area.json", "truth/L3/labels.json"])
def test_each_truth_file_from_the_hub_is_checked_against_its_pin(ladder, tmp_path, rel):
    """Each truth file the truth dataset serves (owner decision O51) is checked against its pin in the manifest: other
    bytes at its path are refused, the prepared area left as it was, nothing beside it."""
    m, archive = ladder
    F.drop_in("mlT", m, archive)
    folder = m.area_store / "area_mlT"
    before = snapshot(folder)
    path = F.truth_file(tmp_path / "hub", "mlT", rel)
    path.write_bytes(path.read_bytes() + b"\n")
    _refused(lambda: areas.prepare("mlT", machine=m, force=True), f"the truth file {rel} of mlT from the Hub "
             f"(UNSET_MAPNAV_HUB_TRUTH_REPO at {F.HUB_TAG}, checked against the manifest of mlT): ")
    assert snapshot(folder) == before and [q.name for q in folder.parent.iterdir()] == [folder.name]


def test_no_test_reaches_the_hub(tmp_path):
    """The suite never downloads from the Hub: outside a stand-in of it (``mapladder_fixture.use_hub``) the area
    tools' downloader refuses (conftest ``no_machine_profile``), and the environment holds no HF token."""
    from mapnav_eval.scenes.base import TOKEN_VARIABLES, SceneError
    with pytest.raises(SceneError, match="never reach the Hub"):
        areas.hf_download(areas.HUB_REPO, "data/c/area_X/L0.png", tmp_path / "L0.png", revision="v0", token="t")
    assert not (tmp_path / "L0.png").exists() and not [name for name in TOKEN_VARIABLES if name in os.environ]


class _Hub(http.server.SimpleHTTPRequestHandler):
    """The stand-in Hub served on this machine: its folder's files, each request's path and Authorization kept."""
    seen: list = []

    def do_GET(self):
        _Hub.seen.append((self.path, self.headers.get("Authorization")))
        super().do_GET()

    def log_message(self, *args):
        pass


@pytest.fixture
def served_hub(ladder, tmp_path, monkeypatch):
    """The fixture's stand-in Hub (``tmp_path / "hub"``) served on 127.0.0.1, the area tools downloading from it."""
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(_Hub, directory=str(tmp_path / "hub")))
    server.socket.settimeout(1.0)       # an accept that finds its connection gone returns, so serve_forever always sees a shutdown
    threading.Thread(target=server.serve_forever, daemon=True).start()
    _Hub.seen = []
    F.use_hub(monkeypatch, tmp_path / "hub", endpoint=f"http://127.0.0.1:{server.server_address[1]}")
    yield _Hub
    server.shutdown()
    server.server_close()


def test_the_token_goes_to_the_hubs_host_only_and_is_never_written_or_printed(ladder, served_hub, tmp_path, capsys):
    """The token (HF_TOKEN) goes to the Hub's host with each map's request and, once the area is pinned, each truth
    file's (O51), and nowhere else: no store file, the record, the manifest or the command's output holds it."""
    m, archive = ladder
    profile = stores_profile(m, tmp_path)
    assert main(["area", "prepare", "mlT", "--dataset", str(archive), "--pin", "--machine", str(profile)]) == 0
    out = capsys.readouterr()
    assert served_hub.seen == [(f"/datasets/UNSET_MAPNAV_HUB_REPO/resolve/{F.HUB_TAG}/data/outdoor_test_grid/area_T/"
                                f"{L}.png", f"Bearer {F.TOKEN}") for L in F.LEVELS]
    assert F.TOKEN not in out.out + out.err and json.loads(out.out)["dataset"]["hub"] == {
        "repo": "UNSET_MAPNAV_HUB_REPO", "tag": F.HUB_TAG, "truth_repo": None}
    served_hub.seen.clear()
    assert main(["area", "prepare", "mlT", "--force", "--machine", str(profile)]) == 0
    out = capsys.readouterr()
    truth = sorted(path for path, _ in served_hub.seen if path.startswith("/datasets/UNSET_MAPNAV_HUB_TRUTH_REPO/"))
    assert truth == sorted(f"/datasets/UNSET_MAPNAV_HUB_TRUTH_REPO/resolve/{F.HUB_TAG}/"
                           f"{areas.archive_path('outdoor_test_grid', 'area_T', rel)}" for rel in areas.HUB_TRUTH)
    assert {auth for _, auth in served_hub.seen} == {f"Bearer {F.TOKEN}"} and F.TOKEN not in out.out + out.err
    written = [p for p in tmp_path.rglob("*") if p.is_file() and p.relative_to(tmp_path).parts[0] != "hub"]
    assert any(p.name == areas.RECORD for p in written) and any(p.name == "area_mlT.json" for p in written)
    assert not [p for p in written if F.TOKEN.encode() in p.read_bytes()]


def test_a_new_areas_pins_come_from_the_archive_the_profile_names_for_its_version(ladder, tmp_path, capsys):
    """The machine profile's ``mapladder_archives`` names the full archive of each MapLadder version, where a new
    area's pins come from: with it ``./mapnav area prepare <A> --pin`` needs no --dataset (--dataset names another);
    without either, or with a folder that is not there, it is refused in one line, before anything is made. A pinned
    area needs no archive (its truth comes from the Hub, O51); --dataset copies its truth from the archive it names."""
    m, archive = ladder
    profile = stores_profile(m, tmp_path)
    assert main(["area", "prepare", "mlT", "--pin", "--machine", str(profile)]) == 2
    err = capsys.readouterr().err
    assert (f"mlT pins no files yet, and a new area's pins come from the full MapLadder {F.VERSION} archive: none is "
            "named (give --dataset ARCHIVE, or name it in the machine profile's mapladder_archives") in err and \
        err.count("\n") == 1
    stores_profile(m, tmp_path, mapladder_archives={F.VERSION: str(tmp_path / "gone")})
    assert main(["area", "prepare", "mlT", "--pin", "--machine", str(profile)]) == 2
    assert f"the MapLadder {F.VERSION} archive {tmp_path / 'gone'} does not exist" in capsys.readouterr().err
    assert not m.area_store.exists()
    stores_profile(m, tmp_path, mapladder_archives={F.VERSION: str(archive)})
    assert main(["area", "prepare", "mlT", "--pin", "--machine", str(profile)]) == 0
    assert json.loads(capsys.readouterr().out)["dataset"]["archive"] == str(archive)
    stores_profile(m, tmp_path, mapladder_archives={F.VERSION: str(tmp_path / "gone")})      # pinned: none needed
    assert main(["area", "prepare", "mlT", "--force", "--machine", str(profile)]) == 0
    assert json.loads(capsys.readouterr().out)["dataset"]["archive"] is None
    again = F.write_archive(tmp_path / "again")
    assert main(["area", "prepare", "mlT", "--force", "--dataset", str(again), "--machine", str(profile)]) == 0
    assert json.loads(capsys.readouterr().out)["dataset"]["archive"] == str(again)
    record = json.loads((m.area_store / "area_mlT" / areas.RECORD).read_text())
    assert record["dataset"]["archive"] == str(again) and record["files"]["truth/area.json"]["source"] == "archive"


def test_a_pin_names_the_engine_its_area_was_drawn_by(tmp_path, monkeypatch):
    """A pin records the engine of the area's own index entry (``engine_version``: in MapLadder 2.6.1 three areas were
    drawn by engine 1.7.3, the others by 2.6.0's 1.7.2), else the archive's ``engine``."""
    m, archive = F.install(tmp_path, monkeypatch, engines={"area_T": "0.0.2-test"})
    try:
        for rid in ("mlT", "mlU"):
            areas.prepare(rid, archive, machine=m, pin=True)
        assert areas.read_manifest("mlT")["dataset"]["engine"] == "0.0.2-test"
        assert areas.read_manifest("mlU")["dataset"]["engine"] == "0.0-test"
    finally:
        for store in (m.area_store, m.sealed_area_store):
            if store.exists():
                areas.unseal(store)


# ----- the truth reader and the inputs on a MapLadder area ----------------------------------------------------------
def test_the_truth_reader_reads_a_mapladder_area_from_its_store(ladder):
    """``truth`` reads a MapLadder area's files from this machine's store (its manifest names the split), as it reads
    area C's from data/; a level's parse is None until its map is parsed."""
    m, archive = ladder
    rows, _ = F.drop_in("mlT", m, archive)
    folder = m.area_store / "area_mlT"
    assert truth.area_split("mlT") == "dev" and truth.area_split("C") == "dev"
    assert truth.files("mlT") == {"episodes": folder / "truth/episodes/dev/episodes.jsonl",
                                  "gt_directory": folder / "truth/gt_graph", "area_frame": folder / areas.AREA_FRAME}
    with pytest.raises(ValueError, match="is a dev area: it has no test episodes"):
        truth.files("mlT", "test")
    level = truth.level_files("mlT", "L2")
    assert level["map"] == folder / "maps/L2/map.png" and level["parse"] is None and level["parse_record"] is None
    assert level["warp"] == folder / "truth/L2/warp.json" and level["labels"] == folder / "truth/L2/labels.json"
    assert set(truth.episodes("mlT")) == {r["episode_id"] for r in rows}
    assert truth.episode("area_mlT-L4-dev-0002")["goal"]["name"] == rows[9]["goal"]["name"]
    assert len(truth.gstar("mlT")["nodes"]) == 13 * 13 + 1


def test_the_truth_reader_refuses_a_store_file_that_is_not_as_pinned(ladder):
    """A run and every evaluation-side tool read a MapLadder area through ``truth``, which checks each store file
    against its manifest pin (``areas.read_checked``): a changed episode row, a moved G* node, a changed warp is
    refused, never read."""
    import os
    m, archive = ladder
    F.drop_in("mlT", m, archive)
    folder = m.area_store / "area_mlT"
    assert truth.episode("area_mlT-L2-dev-0003")["ref_length_m"] > 1.0

    def change(rel, old, new):
        path = folder / rel
        raw = path.read_bytes()
        assert old in raw
        path.write_bytes(raw.replace(old, new, 1))
        st = path.stat()
        os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 10 ** 9))   # a later time, as a later write gives
        return path, raw
    path, raw = change("truth/episodes/dev/episodes.jsonl", b'"ref_length_m": ', b'"ref_length_m": 1.0, "x": ')
    with pytest.raises(areas.AreaRefused, match="the manifest pins"):
        truth.episode("area_mlT-L2-dev-0003")
    path.write_bytes(raw)
    gstar = json.loads((folder / "truth/gt_graph/gt_graph.json").read_text())
    n = gstar["nodes"][5]
    change("truth/gt_graph/gt_graph.json", json.dumps(n["x"]).encode(), json.dumps(n["x"] + 1.5).encode())
    with pytest.raises(areas.AreaRefused, match="gt_graph.json has sha256"):
        truth.gstar("mlT")
    change("truth/L2/warp.json", b'"s": 0.2', b'"s": 0.3')
    with pytest.raises(areas.AreaRefused, match="warp.json has sha256"):
        truth.level_files("mlT", "L2")


def test_a_labels_footprint_is_read_in_each_form_the_datasets_write():
    """``truth.label_geometry``: GeoJSON (area C's labels), every ring of a place of several (MapLadder's
    ``footprint_rings``), one ring (``footprint``); none for a label at a point."""
    two = truth.label_geometry({"footprint_rings": [F.square(0, 0, 2, 1), F.square(5, 5, 6, 6)]})
    assert two.area == pytest.approx(3.0) and two.geom_type == "MultiPolygon"
    assert truth.label_geometry({"footprint": F.square(0, 0, 2, 2)}).area == pytest.approx(4.0)
    geo = {"type": "Polygon", "coordinates": [F.square(0, 0, 1, 3) + [[0, 0]]]}
    assert truth.label_geometry({"world_footprint": geo}).area == pytest.approx(3.0)
    assert truth.label_geometry({"world_position": [1.0, 2.0]}) is None


def test_the_inputs_of_an_area_whose_maps_are_not_parsed_are_refused(ladder, tmp_path):
    """A MapLadder area's evaluation-side parse is the parse cache entry its manifest names per level: before its maps
    are parsed its inputs are refused, naming the parse to make, and the folder is not touched."""
    m, archive = ladder
    F.drop_in("mlT", m, archive)
    with pytest.raises(ValueError, match=r"the maps of \['L0', 'L1', 'L2', 'L3', 'L4'\] are not parsed yet") as got:
        inputs.build("mlT", m, root=tmp_path / "inputs")
    assert "./mapnav parse-map --map" in str(got.value) and "area_mlT.json" in str(got.value)
    assert not (tmp_path / "inputs").exists()


def _pin_a_parse(level, rows, tmp_path, monkeypatch, twice=None):
    """A parse of mlT's ``level`` in a parse cache of the test's own (area C's L2 parse, its first places named as the
    level's goals: each goal is one place of it; ``twice``: a goal named by one more place too, made at another effort,
    so under another cache key), pinned under ``parses`` in the manifest as the area tools read it."""
    import dataclasses
    from mapnav_toolkit import map_parse
    from mapnav_runner.paths import REPO
    cache = tmp_path / "cache"
    monkeypatch.setattr(map_parse, "CACHE", cache)
    body = json.loads((REPO / "data" / "areas" / "area_C" / "L2" / "prior" / "topology.json").read_text())
    goals = sorted({r["goal"]["name"] for r in rows if r["map_level"] == level})
    assert 0 < len(goals) < len(body["places"])
    for place, name in zip(body["places"], goals):
        place["name"] = name
    if twice is not None:
        body["places"][len(goals)]["name"] = twice
    step = map_parse.PARSE_STEP if twice is None else dataclasses.replace(map_parse.PARSE_STEP, effort="high")
    made = map_parse.write_parse(truth.level_files("mlT", level)["map"], body, cache=cache, step=step,
                                 provenance={"model_reported": ["claude-opus-5-5"],
                                             "made_by": {"call": "mapnav_agent.map_parsing"}})
    doc = areas.read_manifest("mlT")
    doc["parses"][level] = {"key": made.key.id, "topology_sha256": made.topology_sha256}
    areas.write_manifest("mlT", doc)


def test_a_group_goal_named_by_several_places_is_built_with_all_their_nodes(ladder, tmp_path, monkeypatch):
    """A goal of several members (a group: area mlC's four sculptures, which its L0 parse names as four places
    "Sculptures") is the place of every place of its name together: its level is built, and the episodes index gives
    the goal the nodes of all of them, in order."""
    m, archive = ladder
    rows, _ = F.drop_in("mlT", m, archive)
    groups = sorted({r["goal"]["name"] for r in rows if r["map_level"] == "L1" and truth.goal_members(r["goal"]) > 1})
    assert groups                                   # the fixture's library: two footprints, two members
    _pin_a_parse("L1", rows, tmp_path, monkeypatch, twice=groups[0])
    root = tmp_path / "inputs"
    record = inputs.build("mlT", m, root=root, level="L1")
    assert record["levels"] == ["L1"] and record["refused_levels"] == {}
    body = json.loads(truth.level_files("mlT", "L1")["parse"].read_text())
    named = [p for p in body["places"] if truth.norm_name(p["name"]) == truth.norm_name(groups[0])]
    assert len(named) == 2
    index = json.loads((root / "eval_only" / "episodes_index.json").read_text())["levels"]["L1"]
    assert {tuple(e["goal_nodes"]) for e in index if e["goal"] == groups[0]} == {
        tuple(dict.fromkeys(n for p in named for n in p["nodes"]))}


def test_a_run_needs_the_parse_of_its_own_level_only(ladder, tmp_path, monkeypatch):
    """A MapLadder area's inputs are built in full for the levels whose parse is pinned: a level without one is
    refused to a run that needs its parse, naming the parse to make, before the folder is touched; a level with one
    is built (its map, its node table, its goals as places of its parse, its episodes indexed) and the others get
    their map alone (unparsed_levels, map_only_levels): Inputs.level refuses them, naming their parse, to a run that
    needs it and gives their map alone to a run that needs none (episode.PARSE_NEEDED: every run of the runner)."""
    m, archive = ladder
    rows, _ = F.drop_in("mlT", m, archive)
    _pin_a_parse("L1", rows, tmp_path, monkeypatch)
    root = tmp_path / "inputs"
    with pytest.raises(ValueError, match=r"area mlT: the map of L2 is not parsed yet \(.*a run needs the parse of its "
                                         r"own level\): ./mapnav parse-map --map \S*L2/map.png"):
        inputs.build("mlT", m, root=root, level="L2")
    assert not root.exists()
    record = inputs.build("mlT", m, root=root, level="L1")
    assert record["levels"] == ["L1"] and record["unparsed_levels"] == ["L0", "L2", "L3", "L4"]
    assert record["map_only_levels"] == ["L0", "L2", "L3", "L4"]
    assert record["checks"]["goals_are_places"] == len([r for r in rows if r["map_level"] == "L1"]) > 0
    built = inputs.load("mlT", m, root)
    assert built.level("L1")["nodes_world"].is_file() and (root / "L1" / "map.png").is_file()
    assert sorted(json.loads((root / "eval_only" / "episodes_index.json").read_text())["levels"]) == ["L1"]
    assert [p.name for p in (root / "L2").iterdir()] == ["map.png"] and not (root / "eval_only" / "L2").exists()
    assert file_sha256(root / "L2" / "map.png") == file_sha256(truth.level_files("mlT", "L2")["map"])
    with pytest.raises(ValueError, match="area mlT: the map of L2 is not parsed yet"):
        built.level("L2")
    assert built.level("L2", parse_needed=False) == {"map": root / "L2" / "map.png", "parse": None,
                                                     "nodes_world": None}
    assert built.level("L1", parse_needed=False) == built.level("L1")         # a parsed level is given whole
    again = inputs.build("mlT", m, root=tmp_path / "again", level="L2", parse_needed=False)
    assert again["levels"] == ["L1"] and "L2" in again["map_only_levels"]


def _pin_a_drawn_text(level, rows, tmp_path, monkeypatch):
    """A drawn text of mlT's ``level`` in the test's own parse cache (area C's L2 parse under the drawn reader's key,
    its first places named as the level's goals, its record the level's files by sha256), pinned under
    ``drawn_parses`` beside the texts already pinned there."""
    from mapnav_toolkit import map_parse
    from mapnav_runner.paths import REPO
    cache = tmp_path / "cache"
    monkeypatch.setattr(map_parse, "CACHE", cache)
    body = json.loads((REPO / "data" / "areas" / "area_C" / "L2" / "prior" / "topology.json").read_text())
    goals = sorted({r["goal"]["name"] for r in rows if r["map_level"] == level})
    assert 0 < len(goals) < len(body["places"])
    for place, name in zip(body["places"], goals):
        place["name"] = name
    files = truth.level_files("mlT", level)
    made = map_parse.write_parse(files["map"], body, cache=cache, step=map_parse.DRAWN_STEP, provenance={
        "drawn_from": {"rule": map_parse.DRAWN_RULE, "writer": map_parse.DRAWN_WRITER, "version": 2, "area": "mlT",
                       "level": level, "decision": "a test's",
                       "inputs": {"map": file_sha256(files["map"]), "drawn_graph": file_sha256(files["drawn_graph"]),
                                  "labels": file_sha256(files["labels"]), "georef": "0" * 64, "marks": "0" * 64}}})
    doc = areas.read_manifest("mlT")
    doc[areas.DRAWN_KEY] = {**(doc.get(areas.DRAWN_KEY) or {}),
                            level: {"key": made.key.id, "topology_sha256": made.topology_sha256}}
    areas.write_manifest("mlT", doc)
    return made


def test_a_level_s_drawn_text_is_built_with_its_own_node_table_in_the_level_s_frame(ladder, tmp_path, monkeypatch):
    """The join of the drawn reader's text (W7) and the told pose (W1b), and the first test of the build's drawn-text
    path: a level whose drawn text is pinned is built for a run with the drawn reader, with a model's reading (L1) or
    without one (L2): its text, and its own node table under eval_only/drawn/, placed through the level's frame
    (``truth.frame``) as a model's reading is, so one text has one table whoever read it; the files the frame reads
    are among the sources also for the level without a model's reading. A level with no drawn text is refused to that
    reader, naming the command that pins one. F1 stays the check of a model's reading: no row of a drawn text is
    refused by the build, also where the model's reading of the same level has the row refused."""
    m, archive = ladder
    rows, _ = F.drop_in("mlT", m, archive)
    _pin_a_parse("L1", rows, tmp_path, monkeypatch)
    drawn = {L: _pin_a_drawn_text(L, rows, tmp_path, monkeypatch) for L in ("L1", "L2")}
    root = tmp_path / "inputs"
    record = inputs.build("mlT", m, root=root)
    assert record["levels"] == ["L1"] and record["map_only_levels"] == ["L0", "L2", "L3", "L4"]
    assert record["drawn_levels"] == ["L1", "L2"] and record["drawn_refused_levels"] == {}
    assert "drawn_refused_rows" not in record and "drawn_goal_places_in_zone" not in record["checks"]
    built = inputs.load("mlT", m, root)
    for L in ("L1", "L2"):                                              # with a model's reading and without one
        level = built.level(L, parse_needed=False, reader="drawn")
        assert level == built.level(L, reader="drawn") == {
            "map": root / L / "map.png", "parse": Path(record["sources"][f"drawn.{L}.parse"]["path"]),
            "nodes_world": root / "eval_only" / "drawn" / L / "topology_nodes_world.json"}
        assert file_sha256(level["parse"]) == drawn[L].topology_sha256
        table = json.loads(level["nodes_world"].read_text())
        frame = truth.frame("mlT", L)
        assert table == inputs.node_table(level["parse"], truth.level_files("mlT", L)["warp"], frame=frame)
        assert table["frame"] == ("drawing" if truth.drawing("mlT", L) is not None else "warp")
        assert (f"{L}.frame.drawn_graph" in record["sources"]) == (truth.drawing("mlT", L) is not None)
    assert truth.drawing("mlT", "L2") is not None                      # the fixture's levels have their drawing
    # L1's two texts are one parse here, so their two tables hold the same places: one frame for both readers
    model = json.loads(built.level("L1")["nodes_world"].read_text())
    mine = json.loads(built.level("L1", reader="drawn")["nodes_world"].read_text())
    assert (model["nodes"], model["frame"]) == (mine["nodes"], mine["frame"])
    assert built.level("L2", parse_needed=False) == {"map": root / "L2" / "map.png", "parse": None,
                                                     "nodes_world": None}       # the model's reader: its map alone
    with pytest.raises(ValueError, match=r"area mlT: its inputs hold no drawn text of level L3: pin it \(./mapnav "
                                         r"area drawn-text mlT --write --pin\)"):
        built.level("L3", parse_needed=False, reader="drawn")
    with pytest.raises(ValueError):
        built.level("L1", reader="nobody")
    # F1 is the model's reading's check alone: the fixture's texts are area C's parse, whose goal places lie far off
    # mlT's goals, so with the check on the model's reading of L1 has rows refused; the same rows read by the drawn
    # reader are not refused by the build (the trip set's judgment keeps or leaves out a drawn text's rows)
    monkeypatch.setattr(inputs, "GOAL_ZONE_CHECK", True)
    again = inputs.build("mlT", m, root=tmp_path / "again")
    on = {L: sorted(r["episode_id"] for r in rows if r["map_level"] == L) for L in ("L1", "L2")}
    refused = again["refused_rows"]
    assert refused and set(refused) <= set(on["L1"])
    assert "drawn_refused_rows" not in again and "drawn_goal_places_in_zone" not in again["checks"]
    loaded = inputs.load("mlT", m, tmp_path / "again")
    one = sorted(refused)[0]
    assert loaded.row_problem(one) == refused[one] and "(finding F1)" in refused[one]
    assert loaded.row_problem(one, reader="drawn") is None
    assert all(loaded.row_problem(e, reader="drawn") is None for e in on["L1"] + on["L2"])


def test_an_area_with_no_level_parsed_builds_its_maps_alone_only_for_a_family_whose_maps_are_not_parsed(
        ladder, tmp_path, monkeypatch):
    """No level of the area parsed: a MapLadder area (its maps are parsed: ``PARSED_MAPS``) is refused, naming the
    parse to make, before the folder is touched, whatever the run reads; an area of a family whose maps are not parsed
    (a BIM area's design plan; P26) builds every level's map alone for a run that reads no parse (``parse_needed``
    False, mip_nav's ``map_text=none``), and is refused to a run that needs one."""
    from mapnav_runner import area_families
    assert area_families.family_of("mlT").PARSED_MAPS is True             # MapLadder parses every level's map (O96)
    assert area_families.family_of("bimctrF1").PARSED_MAPS is False       # a design plan's parse is a paid step (O5)
    m, archive = ladder
    F.drop_in("mlT", m, archive)
    root = tmp_path / "inputs"
    for asked in ({"level": "L2"}, {}, {"level": "L2", "parse_needed": False}):
        with pytest.raises(ValueError, match="area mlT: the maps? of .* not parsed yet"):
            inputs.build("mlT", m, root=root, **asked)
        assert not root.exists()
    monkeypatch.setattr(area_families._MapLadder, "PARSED_MAPS", False)
    for asked in ({"level": "L2"}, {}):
        with pytest.raises(ValueError, match="area mlT: the maps? of .* not parsed yet"):
            inputs.build("mlT", m, root=root, **asked)
    record = inputs.build("mlT", m, root=root, level="L2", parse_needed=False)
    assert record["levels"] == [] and record["map_only_levels"] == ["L0", "L1", "L2", "L3", "L4"]
    assert inputs.load("mlT", m, root).level("L2", parse_needed=False) == {"map": root / "L2" / "map.png",
                                                                           "parse": None, "nodes_world": None}
    with pytest.raises(ValueError, match="area mlT: the map of L2 is not parsed yet"):
        inputs.load("mlT", m, root).level("L2")


def test_an_area_s_inputs_take_the_levels_of_its_rows_whatever_its_family_names(ladder, tmp_path, monkeypatch):
    """The unparsed levels are read off the area's rows, not off its family's list: a BIM floor's rows at M0 (L0)
    beside its plan's (L1) build both maps alone though the family names L1 alone. Here a MapLadder area whose family
    is made to name L1 alone, its maps not parsed: every level of its rows is built, its map alone."""
    from mapnav_runner import area_families
    m, archive = ladder
    F.drop_in("mlT", m, archive)
    monkeypatch.setattr(area_families._MapLadder, "PARSED_MAPS", False)
    monkeypatch.setattr(area_families._MapLadder, "LEVELS", ("L1",))
    record = inputs.build("mlT", m, root=tmp_path / "inputs", level="L0", parse_needed=False)
    assert record["levels"] == [] and record["map_only_levels"] == ["L0", "L1", "L2", "L3", "L4"]
    assert record["unparsed_levels"] == ["L0", "L1", "L2", "L3", "L4"]


def test_a_level_whose_parse_names_a_goal_twice_is_not_built_and_the_others_are(ladder, tmp_path, monkeypatch):
    """A model's parse may name several places alike: a level whose parse does not hold every goal of one member of
    its episodes as exactly one place is not built, recorded with its reasons, and a run of it is refused with them,
    before the folder is touched; the area's other parsed levels are built."""
    m, archive = ladder
    rows, _ = F.drop_in("mlT", m, archive)
    _pin_a_parse("L1", rows, tmp_path, monkeypatch)
    goal = sorted({r["goal"]["name"] for r in rows if r["map_level"] == "L2" and truth.goal_members(r["goal"]) == 1})[0]
    _pin_a_parse("L2", rows, tmp_path, monkeypatch, twice=goal)
    why = f"goal {goal!r} is more than one place of the topology"
    root = tmp_path / "inputs"
    with pytest.raises(ValueError, match=re.escape(f"area mlT: level L2's parse does not hold every goal of its "
                                                   f"episodes as one place ({why}): its inputs are not built")):
        inputs.build("mlT", m, root=root, level="L2")
    assert not root.exists()
    record = inputs.build("mlT", m, root=root, level="L1")
    assert record["levels"] == ["L1"] and record["refused_levels"] == {"L2": [why]}
    assert record["unparsed_levels"] == ["L0", "L3", "L4"] and record["map_only_levels"] == ["L0", "L2", "L3", "L4"]
    assert [p.name for p in (root / "L2").iterdir()] == ["map.png"] and not (root / "eval_only" / "L2").exists()
    with pytest.raises(ValueError, match=re.escape(why)):
        inputs.load("mlT", m, root).level("L2")
    assert inputs.load("mlT", m, root).level("L2", parse_needed=False)["parse"] is None


def test_an_oracle_row_runs_on_a_level_given_its_map_alone_and_is_refused_on_a_level_without_a_parse(
        ladder, tmp_path, monkeypatch):
    """O102: a labelled oracle row reads its level's parse itself (its relay: its pose's nearest node), never the
    inputs' goal places, so on a level whose parse names a goal twice it is given the level's map alone, as a run in
    U is (BUDAPEST_1's L2); on a level with no parse it is refused before the run, naming the parse to make; a level
    built in full is given whole to every run."""
    import pin_design_contract as pin
    from mapnav_runner import episode, oracle_rows
    m, archive = ladder
    rows, _ = F.drop_in("mlT", m, archive)
    path = tmp_path / "requests.json"
    path.write_text(json.dumps(_approved_requests(rows, "mlT")))
    areas.draw("mlT", machine=m, pin=True, requests=path)
    rows = truth.read_episodes("mlT")
    _pin_a_parse("L1", rows, tmp_path, monkeypatch)
    goal = sorted({r["goal"]["name"] for r in rows if r["map_level"] == "L2" and truth.goal_members(r["goal"]) == 1})[0]
    _pin_a_parse("L2", rows, tmp_path, monkeypatch, twice=goal)
    root = tmp_path / "inputs"
    inputs.build("mlT", m, root=root, level="L1")

    def ready(level, setting):
        eid = next(r["episode_id"] for r in rows if r["map_level"] == level)
        spec = episode.make_spec("mip_nav", eid, m, models=pin.named("mip_nav"), mode="dry-run", purpose="diagnostic",
                                 setting=setting)
        return episode.prepare(spec, m, inputs_root=root, log=lambda line: None)
    for setting in ("oracle-pose", "U"):
        assert ready("L2", setting)["level"] == {"map": root / "L2" / "map.png", "parse": None, "nodes_world": None}
        assert ready("L1", setting)["level"]["parse"] is not None
    with pytest.raises(episode.Refused, match=f"^{oracle_rows.ORACLE_LEVEL_UNPARSED}: area mlT's level L3 has no "
                                              r"parse; .*: ./mapnav parse-map --map \S*L3/map.png"):
        ready("L3", "oracle-pose")
    assert ready("L3", "U")["level"]["parse"] is None                   # a run in U is given its map alone, as before


def test_a_parse_the_manifest_names_must_be_the_pinned_one(ladder):
    """``areas.check_parses`` (run by the inputs builder): every level's parse the manifest names is in the parse cache
    as pinned; a level not parsed yet is not checked."""
    m, archive = ladder
    F.drop_in("mlT", m, archive)
    areas.check_parses("mlT")                                 # nothing parsed yet: nothing to check
    doc = areas.read_manifest("mlT")
    doc["parses"]["L1"] = {"key": "no-such-entry", "topology_sha256": "0" * 64}
    areas.write_manifest("mlT", doc)
    _refused(lambda: areas.check_parses("mlT"), "the parses of area mlT: L1: no parse cache entry no-such-entry")


def test_every_level_a_manifest_pins_has_its_pinned_parse_in_the_cache():
    """Every committed area manifest (``data/mapladder``): each level whose parse it pins has that entry in the
    committed parse cache (``map_parse.CACHE``), well formed (``entry_errors``) and holding the pinned topology (its
    sha256). The offline check of what ``areas.check_parses`` checks before a run on a machine with the area's store,
    so a cache entry replaced under a pinned key (another line's reading of the same map) fails here, not on that
    machine."""
    from mapnav_toolkit import map_parse
    from mapnav_runner.paths import REPO
    manifests = sorted((REPO / "data" / "mapladder").glob("area_*.json"))
    assert manifests
    checked, problems = [], []
    for path in manifests:
        for level, pin in sorted(json.loads(path.read_text())["parses"].items()):
            if pin is None:                                  # a level not parsed yet pins nothing
                continue
            folder = map_parse.CACHE / pin["key"]
            checked.append(f"{path.stem} {level}")
            if not (folder / map_parse.TOPOLOGY).is_file():
                problems.append(f"{path.stem} {level}: no cache entry {pin['key']}")
                continue
            problems += [f"{path.stem} {level}: {e}" for e in map_parse.entry_errors(folder)]
            if file_sha256(folder / map_parse.TOPOLOGY) != pin["topology_sha256"]:
                problems.append(f"{path.stem} {level}: the cache's topology is not the pinned one")
    assert "area_mlA L0" in checked and "area_mlH2 L0" in checked       # the instrument reached the pinned levels
    assert problems == []


def test_a_parse_whose_topology_is_not_the_pinned_one_is_refused_with_its_reason(ladder, tmp_path, monkeypatch):
    """``areas._parse_problems``' pin check: a level's cache entry, well formed and made from the level's map, whose
    topology is not the one the manifest pins is refused, "its parse is not the pinned one" (the run-time guard that
    a level reads the parse its manifest pins; a merge that put another line's reading under the key is what it
    catches). Control: the same entry under its own pin has no problem. The entry is written by the cache's own
    writer (``map_parse.write_parse``) into a cache of the test's, from a committed entry's topology and provenance."""
    from mapnav_toolkit import map_parse
    m, archive = ladder
    F.drop_in("mlT", m, archive)
    cache = tmp_path / "cache"
    monkeypatch.setattr(map_parse, "CACHE", cache)
    # a model's reading: a drawn text's provenance (drawn_from) is refused under a model's key, as it must be, and since
    # the six study areas' drawn texts were entered the first committed entry by name is one of them
    source = next(p for p in sorted(Path(map_parse.__file__).parent.joinpath("map_parses").iterdir())
                  if (p / map_parse.ENTRY).is_file()
                  and "drawn_from" not in json.loads((p / map_parse.ENTRY).read_text())["provenance"])
    entry = json.loads((source / map_parse.ENTRY).read_text())
    made = map_parse.write_parse(areas.level_files("mlT", "L1")["map"],
                                 json.loads((source / map_parse.TOPOLOGY).read_text()),
                                 provenance=entry["provenance"], cache=cache)
    folder = cache / made.key.id
    assert map_parse.entry_errors(folder) == []
    doc = areas.read_manifest("mlT")
    doc["parses"]["L1"] = {"key": made.key.id, "topology_sha256": file_sha256(folder / map_parse.TOPOLOGY)}
    areas.write_manifest("mlT", doc)
    folder_of = areas.root("mlT", None, doc)
    assert areas._parse_problems("mlT", doc, folder_of, levels=["L1"]) == []            # the control: its own pin
    areas.check_parses("mlT")
    doc["parses"]["L1"]["topology_sha256"] = "0" * 64                          # another reading's pin
    areas.write_manifest("mlT", doc)
    assert areas._parse_problems("mlT", doc, folder_of, levels=["L1"]) == ["L1: its parse is not the pinned one"]
    _refused(lambda: areas.check_parses("mlT"), "the parses of area mlT: L1: its parse is not the pinned one")


def test_a_pin_of_another_steps_parse_is_reported_and_refuses_only_the_runs_that_read_a_parse(
        ladder, tmp_path, monkeypatch):
    """Round 3, R: a level's pin that is not the parse step's key for its map (here a well-formed entry of the level's
    map by another effort) never refuses the area: its parses check passes, its inputs are built and a free bound
    (random_walk, which reads no parse) runs there; ``./mapnav area check`` reports it (PENDING "parse step",
    ``areas.other_step_pins``). A run whose method reads a parse reads the parse step's entry, so it is refused
    before it starts: as a map the cache lacks while there is none, and READING_MISMATCH once the parse step's entry
    is another topology than the pin. Control: a pin of the parse step's entry is not reported. The entries are
    written by the cache's own writer into a cache of the test's."""
    import dataclasses
    import pin_design_contract as pin
    from mapnav_toolkit import map_parse
    from mapnav_runner import episode
    m, archive = ladder
    rows, _ = F.drop_in("mlT", m, archive)
    path = tmp_path / "requests.json"
    path.write_text(json.dumps(_approved_requests(rows, "mlT")))
    areas.draw("mlT", machine=m, pin=True, requests=path)
    rows = [r for r in truth.read_episodes("mlT") if r["map_level"] == "L1"]
    cache = tmp_path / "cache"
    monkeypatch.setattr(map_parse, "CACHE", cache)
    from mapnav_runner.paths import REPO
    body = json.loads((REPO / "data" / "areas" / "area_C" / "L2" / "prior" / "topology.json").read_text())
    goals = sorted({r["goal"]["name"] for r in rows})
    for place, name in zip(body["places"], goals):       # each L1 goal one place of the parse (as _pin_a_parse does)
        place["name"] = name
    provenance = {"model_reported": ["claude-opus-5-5"], "made_by": {"call": "mapnav_agent.map_parsing"}}
    level_map = areas.level_files("mlT", "L1")["map"]
    other = map_parse.write_parse(level_map, body, provenance=provenance, cache=cache,
                                  step=dataclasses.replace(map_parse.PARSE_STEP, effort="high"))
    doc = areas.read_manifest("mlT")
    doc["parses"]["L1"] = {"key": other.key.id, "topology_sha256": other.topology_sha256}
    areas.write_manifest("mlT", doc)
    areas.check_parses("mlT")                                                   # the area is not refused
    assert areas._parse_problems("mlT", doc, areas.root("mlT", None, doc), levels=["L1"]) == []
    step_key = map_parse.ParseKey.of(file_sha256(level_map), map_parse.PARSE_STEP).id
    assert areas.other_step_pins("mlT", doc) == [
        f"L1: its pinned parse {other.key.id[:12]} is not the parse step's {step_key[:12]} "
        f"({map_parse.PARSE_STEP.reader})"]
    lines = areas.check("mlT", m)
    assert statuses(lines)["parse step"] == areas.PENDING and "READING_MISMATCH" in detail(lines, "parse step")
    root = tmp_path / "inputs"
    assert inputs.build("mlT", m, root=root, level="L1")["levels"] == ["L1"]   # the inputs are built
    eid = rows[0]["episode_id"]
    free = episode.make_spec("random_walk", eid, m, mode="full", purpose="diagnostic")
    assert episode.prepare(free, m, inputs_root=root)["planned_parse"] is None  # a free bound runs there
    nav = episode.make_spec("mip_nav", eid, m, models=pin.named("mip_nav"), mode="full", purpose="diagnostic")
    with pytest.raises(episode.Refused, match="holds none of that map"):
        episode.prepare(nav, m, inputs_root=root)
    renamed = json.loads(json.dumps(body))
    renamed["places"][-1]["name"] += " (the parse step's reading)"
    ours = map_parse.write_parse(level_map, renamed, provenance=provenance, cache=cache)
    assert ours.key.id == step_key and ours.topology_sha256 != other.topology_sha256
    with pytest.raises(episode.Refused, match=r"^READING_MISMATCH: .*the manifest \S*area_mlT\.json "
                                              r"pins it as parses\.L1"):
        episode.prepare(nav, m, inputs_root=root)
    doc["parses"]["L1"] = {"key": ours.key.id, "topology_sha256": ours.topology_sha256}     # the control
    areas.write_manifest("mlT", doc)
    assert areas.other_step_pins("mlT", doc) == [] and "parse step" not in statuses(areas.check("mlT", m))


def test_a_test_areas_inputs_and_runs_stay_outside_every_checkout(ladder, tmp_path):
    """Owner decision O30: a test area's truth stays outside every git checkout, so its inputs (whose eval_only/ holds
    its episodes) are refused inside one, and so is its run (whose folder holds its truth) when the profile's
    experiments lie inside one; a dry run writes nothing and is not refused for it."""
    import dataclasses
    import pin_design_contract as pin
    from mapnav_runner import episode
    m, archive = ladder
    rows, _ = F.drop_in("mlU", m, archive)
    _git_init(tmp_path / "repo")
    with pytest.raises(ValueError, match="is a test area: its inputs hold its truth") as got:
        inputs.build("mlU", m, root=tmp_path / "repo" / "inputs")
    assert str(tmp_path / "repo") in str(got.value) and not (tmp_path / "repo" / "inputs").exists()
    path = tmp_path / "requests.json"
    path.write_text(json.dumps(_approved_requests(rows, "mlU")))
    areas.draw("mlU", machine=m, pin=True, requests=path)
    inside = dataclasses.replace(m, experiments=tmp_path / "repo" / "experiments")
    for mode in ("placement", "full"):
        spec = episode.make_spec("mapgpt", "area_mlU-L1-test-0002", inside, models=pin.named("mapgpt"), mode=mode)
        with pytest.raises(episode.Refused, match="its run folder holds the area's truth"):
            episode.prepare(spec, inside, inputs_root=tmp_path / "no_inputs")
    spec = episode.make_spec("mapgpt", "area_mlU-L1-test-0002", inside, models=pin.named("mapgpt"), mode="dry-run")
    with pytest.raises(episode.Refused) as got:
        episode.prepare(spec, inside, inputs_root=tmp_path / "no_inputs")
    assert "run folder" not in str(got.value)


# ----- runs of a MapLadder area's episodes ----------------------------------------------------------------------------
def _approved_requests(rows, area, decision="O99"):
    """A request file for the rows' goals whose sentences pass the code check (``area_requests``)."""
    words = {"hub": "open paved meeting ground", "lm_tower": "tall old timepiece building",
             "lm_fountain": "splashing water basin", "lm_library": "building full of books to borrow",
             "lm_piano": "big black keyboard instrument", "lm_desk": "wide writing table",
             "lm_fridge": "cold food cabinet", "lm_shelf": "tall stand of books"}
    goals = sorted({r["goal"]["destination_id"] for r in rows})
    return {"schema_version": "mapnav.area_requests/1", "area": area,
            "sentences": {g: f"Please take me to the {words[g]}." for g in goals}, "second_reader": {"by": "test"},
            "approved": None if decision is None else {"decision": decision, "date": "2026-10-28"}}


def test_a_run_of_an_episode_without_its_request_sentence_is_refused(ladder):
    """Owner decision O27: an episode runs only with its approved request sentence; a MapLadder area's rows get
    theirs when the owner approves the area's sentences, so until then every run of one is refused before it starts."""
    import pin_design_contract as pin
    from mapnav_runner import episode
    m, archive = ladder
    F.drop_in("mlT", m, archive)
    spec = episode.make_spec("mapgpt", "area_mlT-L2-dev-0003", m, models=pin.named("mapgpt"), mode="dry-run")
    with pytest.raises(episode.Refused, match=r"episode area_mlT-L2-dev-0003 has no request sentence yet \(pending"):
        episode.dry_run(spec, m)


def test_a_test_areas_episode_runs_only_as_a_comparison_run(ladder, tmp_path):
    """Owner decision O24: the test areas stay untouched until the runs, which are comparison runs: a full diagnostic
    run of a test area's episode is refused before it starts; a comparison run gets past that rule."""
    import pin_design_contract as pin
    from mapnav_runner import episode
    m, archive = ladder
    rows, _ = F.drop_in("mlU", m, archive)
    path = tmp_path / "requests.json"
    path.write_text(json.dumps(_approved_requests(rows, "mlU")))
    areas.draw("mlU", machine=m, pin=True, requests=path)       # the episodes drawn and pinned again, with them
    eid = "area_mlU-L1-test-0002"
    diagnostic = episode.make_spec("mapgpt", eid, m, models=pin.named("mapgpt"), mode="full", purpose="diagnostic")
    with pytest.raises(episode.Refused, match="runs only as a comparison run, never a diagnostic one"):
        episode.prepare(diagnostic, m, inputs_root=tmp_path / "no_inputs")
    comparison = episode.make_spec("mapgpt", eid, m, models=pin.named("mapgpt"), mode="full", purpose="comparison")
    with pytest.raises(episode.Refused) as got:
        episode.prepare(comparison, m, inputs_root=tmp_path / "no_inputs")
    assert "never a" not in str(got.value)


def test_a_comparison_run_the_scorer_could_not_score_is_refused_before_it_starts(ladder, tmp_path, monkeypatch):
    """A full comparison run whose score would be refused is not made (the comparison rasters, D8): while the scorer
    config lacks the area's comparison pins, its band raster (pixels, grid, sources) and its out-of-area rule
    (``mapnav_eval.score.comparison_unpinned``), and once it pins them while this machine's store holds another raster
    or none, or this machine's Isaac stage is not the one the band was captured from or one it cannot tell (none here:
    ``area_rasters.problems_here``, naming ``./mapnav area rasters``); the area check waits or fails alike. With the
    pinned raster made (``area_rasters``) a comparison run on a machine with the stage the band is of gets past the
    rule; a diagnostic run is never refused for it."""
    import dataclasses
    import pin_design_contract as pin
    from mapnav_runner import area_rasters, episode
    m, archive = ladder
    F.own_scorer_config(tmp_path, monkeypatch)
    F.engine_libraries(monkeypatch)                                  # the engine's libraries (not the reference venv's)
    F.with_capture(archive, "mlT")
    rows, _ = F.drop_in("mlT", m, archive)
    path = tmp_path / "requests.json"
    path.write_text(json.dumps(_approved_requests(rows, "mlT")))
    areas.draw("mlT", machine=m, pin=True, requests=path)
    eid = "area_mlT-L2-dev-0003"
    comparison = episode.make_spec("mapgpt", eid, m, models=pin.named("mapgpt"), mode="full", purpose="comparison")
    diagnostic = episode.make_spec("mapgpt", eid, m, models=pin.named("mapgpt"), mode="full", purpose="diagnostic")
    refused = r"its comparison score would be refused, so the run is not made: "

    def prepared(spec, machine=m):
        with pytest.raises(episode.Refused) as got:
            episode.prepare(spec, machine, inputs_root=tmp_path / "no_inputs")
        return str(got.value)
    with pytest.raises(episode.Refused, match=refused + r"the scorer config pins no band raster and no band raster "
                                                        r"grid and no band raster sources and no out-of-area rule for "
                                                        r"area_mlT"):
        episode.prepare(comparison, m, inputs_root=tmp_path / "no_inputs")
    assert "no band raster and no band raster grid" in detail(areas.check("mlT", m), "comparison scoring")
    stage = F.isaac_stage(tmp_path, monkeypatch)
    staged = dataclasses.replace(m, area_manifests={"mlT": stage})
    area_rasters.make("mlT", staged, archive=archive, pin=True, capture=F.band_capture(), log=lambda line: None)
    for spec in (diagnostic, comparison):                           # this machine's stage, the one the band is of
        got = prepared(spec, staged)
        assert "would be refused" not in got and "no_inputs" in got
    assert statuses(areas.check("mlT", staged))["comparison scoring"] == areas.PASS
    with pytest.raises(episode.Refused, match=refused + r"the band raster of area_mlT was made from the Isaac stage "
                                                        r"of sha256 [0-9a-f]{12}\.\.\., which this machine cannot "
                                                        r"tell; this machine has no Isaac stage of mlT \("):
        episode.prepare(comparison, m, inputs_root=tmp_path / "no_inputs")      # a machine with none: never paid for
    assert statuses(areas.check("mlT", m))["comparison scoring"] == areas.PENDING
    assert "would be refused" not in prepared(diagnostic)
    (stage.parent / "area.usda").write_text("#usda 1.0\n# another stage\n")
    with pytest.raises(episode.Refused, match=refused + r"the band raster of area_mlT was made from the Isaac stage "
                                                        r"of sha256 [0-9a-f]{12}\.\.\., this machine's is "):
        episode.prepare(comparison, staged, inputs_root=tmp_path / "no_inputs")
    raster = m.area_store / "area_mlT" / area_rasters.store_files("mlT")["raster"]
    raster.write_bytes(F.png(0))                                      # another raster than the pinned one
    with pytest.raises(episode.Refused, match=refused + r"band raster of 'area_mlT' has pixels sha256 .* \(./mapnav "
                                                        r"area rasters mlT\)$"):
        episode.prepare(comparison, m, inputs_root=tmp_path / "no_inputs")
    assert statuses(areas.check("mlT", m))["comparison scoring"] == areas.FAIL
    raster.unlink()                                                   # none
    with pytest.raises(episode.Refused, match=refused + r"comparison scoring requires the frame \+ 20 m band raster"):
        episode.prepare(comparison, m, inputs_root=tmp_path / "no_inputs")
    assert statuses(areas.check("mlT", m))["comparison scoring"] == areas.PENDING
    assert "would be refused" not in prepared(diagnostic)


def test_the_check_names_the_isaac_stage_a_placement_run_needs(ladder, tmp_path, monkeypatch):
    """An area's Isaac stage is the prepared stage of the scene its manifest names (``scene``, O90), else one named in
    the machine profile (``area_manifests``, which wins over the scene); the check waits while there is neither, says
    why, and fails on a named stage that does not exist."""
    import dataclasses
    import mapnav_eval.scenes as sc
    m, archive = ladder
    F.drop_in("mlT", m, archive)
    lines = areas.check("mlT", m)
    assert statuses(lines)["Isaac stage"] == areas.PENDING and "area_manifests.mlT" in detail(lines, "Isaac stage")
    assert "its manifest names no scene" in detail(lines, "Isaac stage") and areas.scene_of("mlT") is None
    stage = tmp_path / "stage" / "transplant_manifest.json"
    named = dataclasses.replace(m, area_manifests={"mlT": stage})
    assert statuses(areas.check("mlT", named))["Isaac stage"] == areas.FAIL
    stage.parent.mkdir()
    stage.write_text("{}\n")
    assert statuses(areas.check("mlT", named))["Isaac stage"] == areas.PASS

    doc = areas.read_manifest("mlT", pinned=False)
    areas.write_manifest("mlT", {**doc, "scene": "grscenes:home_TEST1"})       # the manifest names its scene
    assert areas.scene_of("mlT") == "grscenes:home_TEST1"

    def not_ready(name, env):
        raise sc.SceneError(f"{name} is not prepared")
    monkeypatch.setattr(sc, "manifest", not_ready)
    lines = areas.check("mlT", m)
    assert statuses(lines)["Isaac stage"] == areas.PENDING
    assert ("its scene grscenes:home_TEST1 is not ready here (grscenes:home_TEST1 is not prepared)"
            in detail(lines, "Isaac stage"))
    assert m.area_stage("mlT") == (None, "its scene grscenes:home_TEST1 is not ready here (grscenes:home_TEST1 is "
                                         "not prepared)")
    scene_manifest = tmp_path / "scene" / "manifest.json"
    scene_manifest.parent.mkdir()
    scene_manifest.write_text("{}\n")
    asked = []
    monkeypatch.setattr(sc, "manifest", lambda name, env: asked.append((name, env.store)) or str(scene_manifest))
    lines = areas.check("mlT", m)
    assert statuses(lines)["Isaac stage"] == areas.PASS
    assert detail(lines, "Isaac stage") == f"the scene grscenes:home_TEST1: {scene_manifest}"
    assert m.area_manifest("mlT") == scene_manifest and asked[-1] == ("grscenes:home_TEST1", m.scene_store_dir())
    assert named.area_manifest("mlT") == stage                                    # the profile's entry wins
    for bad in ("home_TEST1", "grscenes:", "grscenes:a/b", 7):
        problems = areas.manifest_problems({**doc, "scene": bad}, "mlT", pinned=False)
        assert any("scene must be null or a scene name <source>:<id>" in p for p in problems), bad
    assert "scene" in areas.MANIFEST_KEYS and areas.new_manifest("mlX", "dev", "area_X", "2.6.0", "v2.6.0")["scene"] is None


def test_request_sentences_enter_the_rows_once_approved(ladder, tmp_path):
    """Owner decisions O27, O50: ``draw --pin --requests FILE`` places the request file in the store and pins it; the
    rows carry each goal's sentence once the file is approved (until then the check waits for the approval); a file
    whose sentence fails the code check against the area's labels and name (``areas.request_names``) is refused, and
    a sentence that names its goal by its label on the map passes."""
    m, archive = ladder
    rows, _ = F.drop_in("mlT", m, archive)
    path = tmp_path / "requests.json"
    path.write_text(json.dumps(_approved_requests(rows, "mlT", decision=None)))
    unapproved, _ = areas.draw("mlT", machine=m, pin=True, requests=path)
    assert {r["public"]["request"] for r in unapproved} == {None}
    doc = areas.read_manifest("mlT")
    assert doc["requests"]["approved"] is None and len(doc["requests"]["sha256"]) == 64
    lines = areas.check("mlT", m)
    assert statuses(lines)["request sentences"] == areas.PENDING and "wait for the owner's approval" in \
        detail(lines, "request sentences")
    path.write_text(json.dumps(_approved_requests(rows, "mlT")))
    rows2, _ = areas.draw("mlT", machine=m, pin=True, requests=path)
    assert {r["public"]["request"] for r in rows2 if r["goal"]["destination_id"] == "lm_fountain"} == \
        {"Please take me to the splashing water basin."}
    assert all(r["request"] == r["public"]["request"] and r["request_source"].startswith("requests.json of mlT, "
                                                                                       "approved (O99")
               for r in rows2)
    lines = areas.check("mlT", m)
    assert statuses(lines)["request sentences"] == areas.PASS
    bad = _approved_requests(rows, "mlT")
    bad["sentences"]["lm_fountain"] = "Please take me to the grid basin next to the Fountain."
    path.write_text(json.dumps(bad))
    _refused(lambda: areas.draw("mlT", machine=m, pin=True, requests=path), "'next' places the goal")
    _refused(lambda: areas.draw("mlT", machine=m, pin=True, requests=path), "it shares ['grid'] with the area's name")
    named = _approved_requests(rows, "mlT")
    named["sentences"]["lm_fountain"] = "Please take me to the Fountain."
    path.write_text(json.dumps(named))
    rows3, _ = areas.draw("mlT", machine=m, pin=True, requests=path)
    assert {r["public"]["request"] for r in rows3 if r["goal"]["destination_id"] == "lm_fountain"} == \
        {"Please take me to the Fountain."}


def test_the_request_check_reads_every_levels_labels_and_the_areas_name():
    """O50: a request sentence is checked against every label on every level's map, its text and its target (a label
    on one level only, as area C's "Shelter" on L3 and L4, counts), and the area's name (``areas.request_names``)."""
    from types import SimpleNamespace
    from mapnav_runner import area_requests
    gate, yard = {"text": "North Gate", "target": "lm_gate"}, {"text": "Yard", "target": "lm_yard"}
    data = SimpleNamespace(labels={"L0": {"labels": [gate]}, "L1": {"labels": []}, "L2": {},
                                   "L3": {"labels": [yard, gate]}},
                           spec={"area_name": {"text": "Grid quarter"}})
    names = areas.request_names(data)
    assert names == area_requests.Names(labels=(("North Gate", "lm_gate"), ("Yard", "lm_yard"),
                                                ("North Gate", "lm_gate")), area_name="Grid quarter")
    assert area_requests.problems("Please take me to the Yard.", names, "lm_yard") == []
    assert area_requests.problems("Please take me to the Yard.", names, "lm_gate") == [
        "it names 'Yard', another place on the map"]
    assert area_requests.problems("Please take me to the grid gate.", names, "lm_gate") == [
        "it shares ['grid'] with the area's name"]
    assert areas.request_names(SimpleNamespace(labels={}, spec={})) == area_requests.Names()


def test_a_request_file_may_cover_only_some_of_the_area_s_goals(ladder, tmp_path):
    """The owner, 28 Oct: an approved request file may hold the sentences of only some of the area's goals: the rows of
    a covered goal get its sentence, the others stay pending, and an episode whose goal has no approved sentence is
    still refused at run time, before it starts; the area check names the goals that wait."""
    import pin_design_contract as pin
    from mapnav_runner import episode
    m, archive = ladder
    rows, _ = F.drop_in("mlT", m, archive)
    full = _approved_requests(rows, "mlT")
    covered = "lm_fountain"
    assert covered in full["sentences"] and len(full["sentences"]) > 1
    path = tmp_path / "requests.json"
    path.write_text(json.dumps({**full, "sentences": {covered: full["sentences"][covered]}}))
    drawn, _ = areas.draw("mlT", machine=m, pin=True, requests=path)
    held = [r for r in drawn if r["goal"]["destination_id"] == covered]
    waiting = [r for r in drawn if r["goal"]["destination_id"] != covered]
    assert held and waiting
    assert {r["public"]["request"] for r in held} == {"Please take me to the splashing water basin."}
    assert {r["public"]["request"] for r in waiting} == {None}
    assert all(r["request_source"].startswith("pending: the approved requests.json of mlT holds no sentence for goal")
               for r in waiting)
    lines = areas.check("mlT", m)
    assert statuses(lines)["request sentences"] == areas.PENDING and "have none yet" in detail(lines,
                                                                                               "request sentences")
    eid = waiting[0]["episode_id"]
    spec = episode.make_spec("mapgpt", eid, m, models=pin.named("mapgpt"), mode="dry-run")
    with pytest.raises(episode.Refused, match=rf"episode {eid} has no request sentence yet \(pending: the approved"):
        episode.dry_run(spec, m)
    spec = episode.make_spec("mapgpt", held[0]["episode_id"], m, models=pin.named("mapgpt"), mode="full",
                             purpose="diagnostic")
    with pytest.raises(episode.Refused) as got:            # past the request: refused later, for its inputs
        episode.prepare(spec, m, inputs_root=tmp_path / "no_inputs")
    assert "request sentence" not in str(got.value) and "no_inputs" in str(got.value)


def test_a_request_file_is_pinned_only_over_the_pinned_episodes(ladder, tmp_path, monkeypatch):
    """``draw --pin --requests FILE`` pins the episodes again with the file's sentences, so each new row must be its
    pinned row but for its request sentence: under a changed generator it is refused whether the store holds the
    pinned episodes or the draw without a request file must give them, and the manifest is left as it was; a request
    file is pinned only for episodes already pinned."""
    import shutil
    m, archive = ladder
    areas.prepare("mlT", archive, machine=m, pin=True)
    path = tmp_path / "requests.json"
    path.write_text(json.dumps({"schema_version": "mapnav.area_requests/1", "area": "mlT", "sentences": {}}))
    _refused(lambda: areas.draw("mlT", machine=m, pin=True, requests=path), "draw with --pin first")
    rows, _ = areas.draw("mlT", machine=m, pin=True)
    path.write_text(json.dumps(_approved_requests(rows, "mlT", decision=None)))
    manifest = areas.manifest_path("mlT").read_bytes()
    rule = episode_draw.YAW_RULE
    monkeypatch.setattr(episode_draw, "YAW_RULE", rule + " (changed)")      # a changed generator, the same goals
    _refused(lambda: areas.draw("mlT", machine=m), "the manifest of mlT pins")
    _refused(lambda: areas.draw("mlT", machine=m, pin=True, requests=path), "beyond their request sentences")
    episodes = m.area_store / "area_mlT" / areas.episodes_rel("dev")
    shutil.move(episodes, tmp_path / "episodes.jsonl")
    _refused(lambda: areas.draw("mlT", machine=m, pin=True, requests=path),
             "does not hold the pinned episodes of mlT, and the draw without a request file does not give them")
    assert areas.manifest_path("mlT").read_bytes() == manifest
    monkeypatch.setattr(episode_draw, "YAW_RULE", rule)
    again, _ = areas.draw("mlT", machine=m, pin=True, requests=path)       # the draw without the file gives them
    assert areas.but_requests(again) == areas.but_requests(rows)
    assert areas.read_manifest("mlT")["requests"]["sha256"] == areas.file_sha256(path)


def test_the_pinned_request_file_is_placed_in_a_store_that_lacks_it(ladder, tmp_path):
    """Another machine's store holds no request file: drawing is refused, naming ``draw --requests FILE``, which
    places the file the manifest pins (its sha256) and draws the pinned episodes with it; another file without --pin
    is refused."""
    import shutil
    m, archive = ladder
    rows, _ = F.drop_in("mlT", m, archive)
    path = tmp_path / "requests.json"
    path.write_text(json.dumps(_approved_requests(rows, "mlT")))
    pinned, _ = areas.draw("mlT", machine=m, pin=True, requests=path)
    shutil.rmtree(m.area_store / "area_mlT")                  # another machine's store: the area prepared there anew
    areas.prepare("mlT", archive, machine=m)
    _refused(lambda: areas.draw("mlT", machine=m),
             "requests.json is missing: place the area's pinned request file (./mapnav area draw mlT --requests FILE)")
    lines = areas.check("mlT", m)
    assert "./mapnav area draw mlT --requests <its pinned request file>" in detail(lines, "episodes as pinned")
    other = tmp_path / "other.json"
    other.write_text(json.dumps(_approved_requests(rows, "mlT", decision="O98")))
    _refused(lambda: areas.draw("mlT", machine=m, requests=other), "without --pin, --requests places the pinned")
    placed, _ = areas.draw("mlT", machine=m, requests=path)
    assert episode_draw.rows_bytes(placed) == episode_draw.rows_bytes(pinned)
    assert (m.area_store / "area_mlT" / areas.REQUESTS).read_bytes() == path.read_bytes()
    assert statuses(areas.check("mlT", m))["request sentences"] == areas.PASS


# ----- the owner's slot fixes (O97) -------------------------------------------------------------------------------------
def test_slot_fixes_are_pinned_with_their_episodes_kept_and_placed_like_the_request_file(ladder, tmp_path):
    """Owner decision O97 on a sealed test area: ``draw --pin --slot-fixes FILE`` pins the owner's slot fixes with the
    episodes drawn anew (the episodes' pin set to null on purpose first, else refused), its file in the store and its
    sha256 in the manifest (the pins only, O24), and only the fixed slot's rows change; a draw again reads the store's
    file and gives the pinned bytes, and the check passes; a prepare again keeps the file; another machine's store
    lacks it, so the draw is refused naming ``--slot-fixes FILE``, which places the pinned file only; a request file
    and slot fixes are pinned one at a time."""
    import shutil
    m, archive = ladder
    rows, _ = F.drop_in("mlU", m, archive)
    slot, goal, start, _ = F.another_pair(areas.area_data("mlU", m), rows)
    path = tmp_path / "slot_fixes.json"
    path.write_text(json.dumps(F.slot_fixes("mlU", (slot, goal, start))))
    _refused(lambda: areas.draw("mlU", machine=m, pin=True, slot_fixes=path), "pins its episodes, and slot fixes "
             "change them: they are pinned again on purpose (episodes set to null")
    doc = areas.read_manifest("mlU")
    doc["episodes"] = None
    areas.write_manifest("mlU", doc)
    fixed, record = areas.draw("mlU", machine=m, pin=True, slot_fixes=path)
    doc, folder = areas.read_manifest("mlU"), areas.root("mlU", m)
    assert doc[areas.SLOT_FIXES_KEY] == {"sha256": file_sha256(path)} and "summary" not in doc["episodes"]
    assert (folder / areas.SLOT_FIXES).read_bytes() == path.read_bytes() and areas.writable(folder) == []
    before, after = F.by_slot(rows), F.by_slot(fixed)
    assert [s for s in before if episode_draw.rows_bytes(before[s]) != episode_draw.rows_bytes(after[s])] == [slot]
    assert {(r["goal"]["destination_id"], r["start"]["node"]) for r in after[slot]} == {(goal, start)}
    assert [f["slot"] for f in record["slot_fixes"]] == [slot]
    again, _ = areas.draw("mlU", machine=m)
    assert episode_draw.rows_bytes(again) == episode_draw.rows_bytes(fixed)
    lines = areas.check("mlU", m)
    assert [n for s, n, _ in lines if s == areas.FAIL] == []
    assert detail(lines, "the draw again").endswith("with the owner's slot fixes (1 of 6 slots, O97)")
    record = areas.prepare("mlU", archive, machine=m, force=True)
    assert areas.SLOT_FIXES in record["kept_from_before"] and (folder / areas.SLOT_FIXES).read_bytes() == \
        path.read_bytes()
    areas.unseal(m.sealed_area_store)
    shutil.rmtree(folder)                                     # another machine's store: the area prepared there anew
    areas.prepare("mlU", archive, machine=m)
    _refused(lambda: areas.draw("mlU", machine=m), "slot_fixes.json is missing: place the area's pinned slot fixes "
             "file (./mapnav area draw mlU --slot-fixes FILE)")
    assert "./mapnav area draw mlU --slot-fixes <its pinned slot fixes file>" in detail(areas.check("mlU", m),
                                                                                          "episodes as pinned")
    other = tmp_path / "other.json"
    other.write_text(json.dumps(F.slot_fixes("mlU", (slot, goal, start))) + "\n")
    _refused(lambda: areas.draw("mlU", machine=m, slot_fixes=other), "without --pin, --slot-fixes places the pinned")
    requests = tmp_path / "requests.json"
    requests.write_text("{}")
    _refused(lambda: areas.draw("mlU", machine=m, pin=True, requests=requests, slot_fixes=path), "one at a time")
    placed, _ = areas.draw("mlU", machine=m, slot_fixes=path)
    assert episode_draw.rows_bytes(placed) == episode_draw.rows_bytes(fixed)
    assert (folder / areas.SLOT_FIXES).read_bytes() == path.read_bytes() and areas.writable(folder) == []


def _given(area: str, *trips) -> dict:
    """A given trips document of ``area`` (``episode_draw.GIVEN_SCHEMA``): each trip (slot, start node, goal id)."""
    return {"schema_version": episode_draw.GIVEN_SCHEMA, "area": area, "source": "the tests' design",
            "trips": [{"slot": t[0], "start": t[1], "goal": t[2], "levels": [], "row": {}} for t in trips]}


def test_given_trips_are_pinned_in_the_store_drawn_after_the_policy_s_slots_and_placed_like_the_slot_fixes(ladder,
                                                                                                          tmp_path,
                                                                                                          monkeypatch):
    """A study design's trips on a sealed test area: ``draw --pin --given-trips FILE`` (the episodes' pin set to null on
    purpose first, else refused) pins the file in the store and its sha256 and number of trips in the manifest (the
    pins only, O24); the policy's six slots stay as they were and each given trip adds its slot's rows, its pair as
    given; a draw again reads the store's file and gives the pinned bytes, and the check passes, naming the trips; a
    prepare again keeps the file; another machine's store lacks it, so the draw is refused naming ``--given-trips
    FILE``, which places the pinned file only; a given trip that is no candidate of the policy, a pin of given trips
    with another file, given trips on an area whose closure record gives its trips, and a store file holding another
    number of trips than the pin, are refused."""
    m, archive = ladder
    rows, _ = F.drop_in("mlU", m, archive)
    _, goal, start, _ = F.another_pair(areas.area_data("mlU", m), rows)
    path = tmp_path / "given_trips.json"
    path.write_text(json.dumps(_given("mlU", (7, start, goal))))
    _refused(lambda: areas.draw("mlU", machine=m, pin=True, given_trips=path), "pins its episodes, and given trips "
             "add to them: they are pinned again on purpose (episodes set to null")
    doc = areas.read_manifest("mlU")
    doc["episodes"] = None
    areas.write_manifest("mlU", doc)
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(_given("mlU", (7, start, "no-such-goal"))))
    _refused(lambda: areas.draw("mlU", machine=m, pin=True, given_trips=bad), "given slot 7's goal is not a goal")
    bad.write_text(json.dumps(_given("mlU", (3, start, goal))))
    _refused(lambda: areas.draw("mlU", machine=m, pin=True, given_trips=bad), "trip 1 is not {slot: 7-9999")
    with monkeypatch.context() as mp:                             # an area whose closure record gives its trips
        mp.setattr(mapladder_closures, "pinned_given", lambda area, manifest: None)
        mp.setattr(areas, "read_manifest", lambda area, _doc=dict(doc), **_: {
            **_doc, areas.CLOSURES_KEY: {"file": "data/mapladder/closure_trips_mlU.json", "sha256": "b" * 64,
                                         "trips": 1}})
        _refused(lambda: areas.draw("mlU", machine=m, pin=True, given_trips=path), "pins a closure record, which "
                 "gives its trips: an area takes its given trips from one record")
    assert areas.read_manifest("mlU")["episodes"] is None          # nothing pinned by a refused draw
    drawn, record = areas.draw("mlU", machine=m, pin=True, given_trips=path)
    doc, folder = areas.read_manifest("mlU"), areas.root("mlU", m)
    assert doc[areas.GIVEN_KEY] == {"sha256": file_sha256(path), "trips": 1} and "summary" not in doc["episodes"]
    assert (folder / areas.GIVEN).read_bytes() == path.read_bytes() and areas.writable(folder) == []
    before, after = F.by_slot(rows), F.by_slot(drawn)
    assert sorted(after) == sorted(before) + [7]
    assert all(episode_draw.rows_bytes(before[s]) == episode_draw.rows_bytes(after[s]) for s in before)
    assert {(r["goal"]["destination_id"], r["start"]["node"]) for r in after[7]} == {(goal, start)}
    assert len(after[7]) == len(areas.LEVELS) and [t["slot"] for t in record["given"]["trips"]] == [7]
    again, _ = areas.draw("mlU", machine=m)
    assert episode_draw.rows_bytes(again) == episode_draw.rows_bytes(drawn)
    lines = areas.check("mlU", m)
    assert [n for s, n, _ in lines if s == areas.FAIL] == []
    assert detail(lines, "the draw again").endswith(f"with its 1 given trips ({areas.GIVEN})")
    with monkeypatch.context() as mp:                             # a pin that counts other trips than the file holds
        mp.setattr(areas, "read_manifest", lambda area, _doc=dict(doc), **_: {
            **_doc, areas.GIVEN_KEY: {**_doc[areas.GIVEN_KEY], "trips": 2}})
        _refused(lambda: areas.draw("mlU", machine=m), "holds another number of trips than its pin, 2")
    record = areas.prepare("mlU", archive, machine=m, force=True)
    assert areas.GIVEN in record["kept_from_before"] and (folder / areas.GIVEN).read_bytes() == path.read_bytes()
    areas.unseal(m.sealed_area_store)
    shutil.rmtree(folder)                                     # another machine's store: the area prepared there anew
    areas.prepare("mlU", archive, machine=m)
    _refused(lambda: areas.draw("mlU", machine=m), "given_trips.json is missing: place the area's pinned given trips "
             "file (./mapnav area draw mlU --given-trips FILE)")
    assert "./mapnav area draw mlU --given-trips <its pinned given trips file>" in detail(areas.check("mlU", m),
                                                                                         "episodes as pinned")
    other = tmp_path / "other.json"
    other.write_text(json.dumps(_given("mlU", (7, start, goal))) + "\n")
    _refused(lambda: areas.draw("mlU", machine=m, given_trips=other), "without --pin, --given-trips places the pinned")
    _refused(lambda: areas.draw("mlU", machine=m, pin=True, slot_fixes=other, given_trips=path), "one at a time")
    placed, _ = areas.draw("mlU", machine=m, given_trips=path)
    assert episode_draw.rows_bytes(placed) == episode_draw.rows_bytes(drawn)
    assert (folder / areas.GIVEN).read_bytes() == path.read_bytes() and areas.writable(folder) == []


def test_a_manifest_pins_given_trips_as_sha256_and_count_and_never_beside_a_closure_record():
    """The manifest's given trips pin is {sha256, trips} (a positive whole number), and an area takes its given trips
    from one record: a given trips pin beside a closure record's is refused."""
    doc = areas.new_manifest("mlX", "test", "area_X", "2.6.2", "v2.6.2")
    pin = {"sha256": "a" * 64, "trips": 6}
    assert areas.manifest_problems({**doc, areas.GIVEN_KEY: pin}, "mlX", pinned=False) == []
    for bad in ({"sha256": "a" * 64}, {"sha256": "x", "trips": 6}, {"sha256": "a" * 64, "trips": 0},
                {"sha256": "a" * 64, "trips": True}, {**pin, "file": "x"}):
        assert any("given_trips must be null or {sha256, trips}" in p
                   for p in areas.manifest_problems({**doc, areas.GIVEN_KEY: bad}, "mlX", pinned=False)), bad
    closures = {"file": "data/mapladder/closure_trips_mlX.json", "sha256": "b" * 64, "trips": 2}
    assert "an area takes its given trips from one record: its closure record or its given trips file" in \
        areas.manifest_problems({**doc, areas.GIVEN_KEY: pin, areas.CLOSURES_KEY: closures}, "mlX", pinned=False)


def test_a_start_shift_is_pinned_with_its_slot_fix_and_the_check_measures_it(ladder, tmp_path):
    """Owner decision O101 on a sealed test area: a slot fixes file whose fix carries the owner's start shift is
    pinned as any other (``draw --pin --slot-fixes FILE``, the episodes' pin set to null on purpose first; its file in
    the store, its sha256 in the manifest); only that slot's rows change, its start moved by the shift; a draw again
    gives the pinned bytes; and the area check passes, its "start shifts" line naming the slot and how far its start
    moved (metres only, a test area's, O24) and "the draw again" the shift."""
    m, archive = ladder
    rows, _ = F.drop_in("mlU", m, archive)
    data = areas.area_data("mlU", m)
    slot, shift = F.inward_shift(data, rows)
    path = tmp_path / "slot_fixes.json"
    path.write_text(json.dumps(F.slot_fixes("mlU", (*F.own_pick(rows, slot), shift), decision="O101")))
    doc = areas.read_manifest("mlU")
    doc["episodes"] = None
    areas.write_manifest("mlU", doc)
    fixed, record = areas.draw("mlU", machine=m, pin=True, slot_fixes=path)
    doc, folder = areas.read_manifest("mlU"), areas.root("mlU", m)
    assert doc[areas.SLOT_FIXES_KEY] == {"sha256": file_sha256(path)} and areas.writable(folder) == []
    before, after = F.by_slot(rows), F.by_slot(fixed)
    assert [s for s in before if episode_draw.rows_bytes(before[s]) != episode_draw.rows_bytes(after[s])] == [slot]
    for old, new in zip(before[slot], after[slot]):
        assert new["start"]["node"] == old["start"]["node"] and new["start_shift"]["start_moved_m"] == 0.15
        assert (new["start"]["x"], new["start"]["y"]) == episode_draw.shifted_start(
            (old["start"]["x"], old["start"]["y"]), shift)
    assert record["slot_fixes"][0][episode_draw.SLOT_FIX_SHIFT] == shift
    again, _ = areas.draw("mlU", machine=m)
    assert episode_draw.rows_bytes(again) == episode_draw.rows_bytes(fixed)
    lines = areas.check("mlU", m)
    assert [n for s, n, _ in lines if s == areas.FAIL] == [] and statuses(lines)["start shifts"] == areas.PASS
    assert f"slot {slot} 0.150 m; no other start shifted" in detail(lines, "start shifts")
    assert detail(lines, "the draw again").endswith("with the owner's slot fixes (1 of 6 slots, O97; 1 with a start "
                                                    "shift, O101)")
