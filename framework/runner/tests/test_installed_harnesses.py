"""Harnesses found by entry point (``map2world.harnesses``, ``mapnav_eval.extensions``) beside the checkout scan
(``paths.installed_harness_folders``): an outside harness joins; this checkout's own copy, installed from here or from
another checkout of this repository, stays this checkout's; any other copy of a name, a wheel install, a wrong value
and a missing command are refused with their codes."""
import pytest

from mapnav_runner import paths
from mapnav_runner.paths import REPO, checkout_root, harness_folders, installed_harness_folders
from mapnav_eval import extensions
from mapnav_eval.testing import fake_distribution

GROUP = "map2world.harnesses"


def harness(folder, name):
    (folder / "src" / name).mkdir(parents=True)
    (folder / "src" / name / "__main__.py").write_text("")
    return folder


def installed(tmp_path, name, project=None, value=None, editable=True):
    site = tmp_path / f"site_{name}_{len(list(tmp_path.glob('site_*')))}"
    fake_distribution(site, f"dist-{name}", "0.7", entry_points={GROUP: {name: value or name}}, project=project,
                      editable=editable)
    return extensions.load(GROUP, path=[str(site)])


def test_an_outside_harness_installed_from_its_folder_joins_the_checkouts(tmp_path):
    outside = harness(tmp_path / "lab" / "their_nav", "their_nav")
    found = harness_folders(installed=installed(tmp_path, "their_nav", outside))
    assert found["their_nav"] == outside.resolve()
    assert {k: v for k, v in found.items() if k != "their_nav"} == harness_folders()


def test_this_checkouts_harness_installed_from_here_is_the_same_harness():
    mine = harness_folders()["random_walk"]
    fake = {"random_walk": extensions.Plugin(GROUP, "random_walk", "random_walk", "random_walk", "0.2.0", str(mine), True)}
    assert installed_harness_folders(fake, harness_folders()) == harness_folders()


def test_another_checkouts_copy_of_this_checkouts_harness_stays_this_checkouts(tmp_path):
    """A worktree run with the main clone's venv: the venv's entry point names the clone's folder; the worktree's
    own code runs (``use_repository``)."""
    other = tmp_path / "clone"
    (other / "pyproject.toml").parent.mkdir(parents=True)
    (other / "pyproject.toml").write_text("[tool.mapnav]\nrepository-root = true\n")
    rel = harness_folders()["random_walk"].relative_to(REPO)
    harness(other / rel, "random_walk")
    found = harness_folders(installed=installed(tmp_path, "random_walk", other / rel))
    assert found["random_walk"] == harness_folders()["random_walk"]


def _other_checkout(tmp_path):
    other = tmp_path / "clone"
    other.mkdir()
    (other / "pyproject.toml").write_text("[tool.mapnav]\nrepository-root = true\n")
    return other


def test_another_checkouts_harness_at_another_place_is_not_this_checkouts(tmp_path):
    """Only the same folder of another checkout counts as this checkout's harness: a same-name harness elsewhere in
    another checkout (here harnesses/baselines/, this one's is under harnesses/reference/) is refused."""
    other = _other_checkout(tmp_path)
    rel = harness_folders()["random_walk"].relative_to(REPO)
    moved = other / "harnesses" / ("baselines" if rel.parts[1] != "baselines" else "reference") / "random_walk"
    harness(moved, "random_walk")
    with pytest.raises(ValueError) as exc:
        harness_folders(installed=installed(tmp_path, "random_walk", moved))
    assert str(exc.value).startswith("plugin.duplicate: two harnesses are named 'random_walk'")
    assert str(moved.resolve()) in str(exc.value)


def test_a_scanned_harness_linked_from_outside_the_checkout_is_refused_as_a_duplicate(tmp_path):
    """A scanned folder that resolves outside this checkout has no place in it: another checkout's copy is refused
    with its code, not a bare error."""
    outside = harness(tmp_path / "elsewhere" / "random_walk", "random_walk")
    link = tmp_path / "scan" / "random_walk"
    link.parent.mkdir()
    link.symlink_to(outside)
    other = _other_checkout(tmp_path)
    rel = harness_folders()["random_walk"].relative_to(REPO)
    harness(other / rel, "random_walk")
    with pytest.raises(ValueError, match="^plugin.duplicate: "):
        installed_harness_folders(installed(tmp_path, "random_walk", other / rel), {"random_walk": link})


def test_a_different_harness_of_a_checkout_name_is_refused_naming_both(tmp_path):
    impostor = harness(tmp_path / "lab" / "random_walk", "random_walk")
    with pytest.raises(ValueError) as exc:
        harness_folders(installed=installed(tmp_path, "random_walk", impostor))
    assert str(exc.value).startswith("plugin.duplicate: two harnesses are named 'random_walk'")
    assert str(harness_folders()["random_walk"]) in str(exc.value) and str(impostor.resolve()) in str(exc.value)


@pytest.mark.parametrize("case, code", [("wheel", "plugin.harness_not_local"), ("value", "plugin.harness_value"),
                                        ("layout", "plugin.harness_layout")])
def test_a_harness_plugin_the_runner_cannot_run_is_refused(case, code, tmp_path):
    folder = tmp_path / "lab" / "their_nav"
    if case != "layout":
        harness(folder, "their_nav")
    else:
        folder.mkdir(parents=True)
    found = installed(tmp_path, "their_nav", None if case == "wheel" else folder,
                      value="their_nav.cli:main" if case == "value" else None)
    with pytest.raises(ValueError) as exc:
        harness_folders(installed=found)
    assert str(exc.value).startswith(f"{code}: ") and "fix: " in str(exc.value)


def test_the_runner_finds_this_checkout_by_the_same_marker_as_mapnav_eval(tmp_path):
    from mapnav_eval.paths import ROOT_MARKER, repo_root
    assert paths.ROOT_MARKER == ROOT_MARKER
    assert checkout_root(paths.__file__) == REPO == repo_root()
    with pytest.raises(RuntimeError, match="^runner.no_checkout: .*fix: "):
        checkout_root(tmp_path / "x.py")


def test_mapnav_plugins_says_which_listed_plugins_no_registry_uses(tmp_path, monkeypatch, capsys):
    """``./mapnav plugins`` lists every group; a plug-in of a kind no registry reads yet (``LISTED_ONLY``: tools,
    seats, rigs, areas, recorders) is marked as not used, never shown as if it were."""
    from mapnav_runner.__main__ import main
    fake_distribution(tmp_path, "toy-ext", "0.3", entry_points={"map2world.seats": {"toy_seat": "toy:SEAT"}})
    monkeypatch.syspath_prepend(str(tmp_path))
    assert main(["plugins"]) == 0
    lines = {line.split(":")[0]: line for line in capsys.readouterr().out.splitlines()}
    assert lines["map2world.seats"].startswith("map2world.seats: toy_seat (toy-ext 0.3, ")
    assert lines["map2world.seats"].endswith("[listed only: no registry reads this group yet, so these are not used]")
    assert lines["map2world.tools"] == "map2world.tools: none"                  # an empty group: nothing to mark
    assert "listed only" not in lines["map2world.harnesses"]
