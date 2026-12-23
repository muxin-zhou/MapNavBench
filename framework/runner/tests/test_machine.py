"""machine.load_or_refuse: what a harness's evaluation tool calls for the machine profile. A named profile that is
missing, unreadable or malformed stops the tool with one line ("refused: ..."), never a traceback; no profile at all
is the empty profile. The default profile is found in one place (``default_profile``), which the suite points at an
empty folder, so no test reads this machine's. The decision-model key files are named per provider (decision_keys);
the older single jev_key_file is refused; a full run's problems name the key file of each provider it uses; the full
MapLadder archives are named by version (mapladder_archives)."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from mapnav_runner import machine
from mapnav_runner.exits import EXIT_REFUSED
from mapnav_runner.paths import DEFAULT_EXPERIMENTS, REPO


def test_a_profile_is_loaded_and_none_is_the_empty_profile(tmp_path, monkeypatch):
    good = tmp_path / "machine.json"
    good.write_text(json.dumps({"experiments": str(tmp_path / "exp")}))
    assert machine.load_or_refuse(good).experiments == tmp_path / "exp"
    monkeypatch.setenv("MAPNAV_MACHINE", str(good))
    assert machine.load_or_refuse().experiments == tmp_path / "exp"
    monkeypatch.delenv("MAPNAV_MACHINE")
    monkeypatch.setenv(machine.CONFIG_HOME_ENV, str(tmp_path / "config"))
    assert machine.load_or_refuse().experiments == DEFAULT_EXPERIMENTS and machine.load().profile is None
    assert machine.load().gpu_slots == 1                         # one simulator server on the GPU (gpu.Semaphore)
    shared = tmp_path / "shared.json"
    shared.write_text(json.dumps({"gpu_slots": 2}))
    assert machine.load_or_refuse(shared).gpu_slots == 2


def test_the_default_profile_is_in_the_users_configuration_folder(tmp_path, monkeypatch):
    """``default_profile``, the one place the default profile is found: mapnav/machine.json in ``$XDG_CONFIG_HOME``
    when it is an absolute path, else ``~/.config/mapnav/machine.json``; ``load`` and ``./mapnav`` read it when neither
    a path nor MAPNAV_MACHINE names one (only the paths are computed here outside the test's folder)."""
    home = tmp_path / "config"
    monkeypatch.setenv(machine.CONFIG_HOME_ENV, str(home))
    assert machine.default_profile() == home / "mapnav" / "machine.json"
    (home / "mapnav").mkdir(parents=True)
    machine.default_profile().write_text(json.dumps({"experiments": str(tmp_path / "exp")}))
    assert machine.load().profile == home / "mapnav" / "machine.json" and machine.load().experiments == tmp_path / "exp"
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | {"MAPNAV_PYTHON": sys.executable,
                                                                        "PYTHONDONTWRITEBYTECODE": "1"}
    shown = subprocess.run([str(REPO / "mapnav"), "machine"], env=env, cwd=tmp_path, capture_output=True, text=True,
                           timeout=300)
    assert shown.returncode == 0, shown.stderr[-2000:]
    assert json.loads(shown.stdout)["profile"] == str(home / "mapnav" / "machine.json")
    for unset in ("", "relative/config"):
        monkeypatch.setenv(machine.CONFIG_HOME_ENV, unset)
        assert machine.default_profile() == Path(os.path.expanduser("~/.config/mapnav/machine.json"))
    monkeypatch.delenv(machine.CONFIG_HOME_ENV)
    assert machine.default_profile() == Path(os.path.expanduser("~/.config/mapnav/machine.json"))


def test_no_test_reads_this_machines_profile(no_machine_profile):
    """The suite's seam (conftest ``no_machine_profile``): MAPNAV_MACHINE and the HF token are unset and the default
    profile lies in a folder of the session's that began empty and holds no profile, here and in every command a test
    starts (it inherits this environment), so a profile at ~/.config/mapnav/machine.json is never read. The folder is
    not asked to stay empty: a library that keeps its settings under ``XDG_CONFIG_HOME`` (matplotlib, when an earlier
    test draws) writes its own folder there, and that is no profile."""
    assert "MAPNAV_MACHINE" not in os.environ and "HF_TOKEN" not in os.environ
    assert os.environ[machine.CONFIG_HOME_ENV] == str(no_machine_profile)
    assert not (no_machine_profile / "mapnav").exists()
    assert machine.default_profile() == no_machine_profile / "mapnav" / "machine.json"
    assert machine.default_profile() != Path(os.path.expanduser(str(machine.DEFAULT_PROFILE)))
    assert machine.load().profile is None


@pytest.mark.parametrize("content, words", [
    (None, "does not exist"),                                   # named, missing
    ("{", "Expecting property name"),                           # malformed
    (json.dumps({"experimentz": "x"}), "unknown keys ['experimentz']"),
    (json.dumps({"jev_key_file": "~/k"}), "jev_key_file is no longer read; name the key file of each decision-model "
                                          "provider under decision_keys"),
    (json.dumps({"decision_keys": {"openai": "~/k"}}), "decision_keys must be an object of key files by provider "
                                                       "(providers: ['typesafe', 'liquid'])"),
    (json.dumps({"decision_keys": ["~/k"]}), "decision_keys must be an object of key files by provider"),
    (json.dumps({"model_cache": "$MAPNAV_UNSET_IN_TESTS/hub"}), "model_cache: $MAPNAV_UNSET_IN_TESTS is not set"),
    (json.dumps({"gpu_slots": 0}), "gpu_slots must be a whole number from 1, not 0"),
])
def test_a_bad_named_profile_is_refused_in_one_line(tmp_path, monkeypatch, capsys, content, words):
    monkeypatch.delenv("MAPNAV_UNSET_IN_TESTS", raising=False)
    profile = tmp_path / "machine.json"
    if content is not None:
        profile.write_text(content)
    monkeypatch.setenv("MAPNAV_MACHINE", str(profile))
    with pytest.raises(SystemExit) as info:
        machine.load_or_refuse()
    err = capsys.readouterr().err
    assert info.value.code == EXIT_REFUSED and err.startswith("refused: ") and words in err, err
    assert len(err.strip().splitlines()) == 1, err


def test_a_profile_path_is_written_from_a_home_a_variable_or_the_profiles_own_folder(tmp_path, monkeypatch):
    """Owner decision O57: a profile needs no absolute path. ``~`` reads from the home, ``$VAR`` and ``${VAR}`` from the
    environment, a relative path from the profile's own folder and never from the current one; a profile reached
    through a symbolic link reads from the folder of the file it links to; an absolute path is read as written."""
    home, real, elsewhere, config = (tmp_path / name for name in ("home", "real", "elsewhere", "config"))
    for folder in (home, real, elsewhere, config):
        folder.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("MAPNAV_DATA_IN_TESTS", str(tmp_path / "data"))
    monkeypatch.chdir(elsewhere)
    profile = real / "machine.json"
    profile.write_text(json.dumps({
        "experiments": "experiments", "area_store": "stores/areas", "go2_usd": "~/go2/go2.usd",
        "model_cache": "$MAPNAV_DATA_IN_TESTS/hub", "file_store": "${MAPNAV_DATA_IN_TESTS}/files",
        "cli": {"claude": "~/.local/bin/claude"}, "mapladder_archives": {"2.5.0": "archives/full_2.5.0"},
        "sealed_area_store": str(tmp_path / "sealed")}))
    (config / "machine.json").symlink_to(profile)
    for named in (profile, config / "machine.json"):
        m = machine.load(named)
        assert (m.experiments, m.area_store, m.sealed_area_store) == (real / "experiments", real / "stores" / "areas",
                                                                      tmp_path / "sealed")
        assert (m.go2_usd, m.cli["claude"]) == (home / "go2" / "go2.usd", home / ".local" / "bin" / "claude")
        assert (m.model_cache, m.file_store) == (tmp_path / "data" / "hub", tmp_path / "data" / "files")
        assert m.mapladder_archives == {"2.5.0": real / "archives" / "full_2.5.0"} and m.profile == named
    assert machine._path("experiments") == Path("experiments")       # a command line's path: the current folder


def test_the_decision_keys_are_named_per_provider(tmp_path):
    """Each provider's key file, ~ expanded; the files are only named here (nothing reads a key while loading)."""
    profile = tmp_path / "machine.json"
    profile.write_text(json.dumps({"decision_keys": {"typesafe": str(tmp_path / "t.key"), "liquid": "~/l.key"}}))
    m = machine.load(profile)
    assert m.decision_keys == {"typesafe": tmp_path / "t.key", "liquid": machine._path("~/l.key")}
    assert machine.Machine().decision_keys == {}


def test_a_full_run_needs_the_key_file_of_each_provider_it_uses(tmp_path):
    (tmp_path / "t.key").write_text("")
    m = machine.Machine(profile=tmp_path / "machine.json", decision_keys={"typesafe": tmp_path / "t.key",
                                                                         "liquid": tmp_path / "absent.key"})
    assert m.problems("full", isaac=False, providers=["typesafe"]) == []
    assert m.problems("full", isaac=False, providers=["liquid"]) == [f"decision_keys.liquid: {tmp_path / 'absent.key'}"
                                                                     f" does not exist"]
    bare = machine.Machine(profile=tmp_path / "machine.json")
    assert bare.problems("full", isaac=False, providers=["typesafe", "liquid"]) == [
        f"decision_keys.{name} is not set in the machine profile ({tmp_path / 'machine.json'})"
        for name in ("typesafe", "liquid")]
    assert bare.problems("placement", isaac=False, providers=["liquid"]) == []     # a free run reads no key
    described = m.describe(providers=["liquid"])
    assert described["decision_keys"] == {
        "typesafe": {"path": str(tmp_path / "t.key"), "exists": True, "variable": "TYPESAFE_API_KEY"},
        "liquid": {"path": str(tmp_path / "absent.key"), "exists": False, "variable": "LIQUID_API_KEY"}}
    assert all(any("decision_keys.liquid" in line for line in area["still_needs"]["full"])
               for area in described["areas"].values())


def test_an_unreadable_named_profile_is_refused(tmp_path, capsys):
    folder = tmp_path / "machine.json"
    folder.mkdir()
    with pytest.raises(SystemExit) as info:
        machine.load_or_refuse(folder)
    err = capsys.readouterr().err
    assert info.value.code == EXIT_REFUSED and err.startswith("refused: ") and "Is a directory" in err, err


def test_the_profile_names_the_two_area_stores_and_the_areas_include_the_mapladder_ones(tmp_path):
    """Owner decision O30: ``area_store`` and ``sealed_area_store`` (no default) hold the MapLadder areas prepared on
    this machine; ``machine`` shows them, and this repository's areas are area C and every MapLadder area with a
    manifest under data/mapladder/."""
    from mapnav_runner import areas
    profile = tmp_path / "machine.json"
    profile.write_text(json.dumps({"area_store": str(tmp_path / "areas"), "sealed_area_store": str(tmp_path / "s")}))
    m = machine.load_or_refuse(profile)
    assert (m.area_store, m.sealed_area_store) == (tmp_path / "areas", tmp_path / "s")
    shown = m.describe()
    assert shown["area_store"] == {"path": str(tmp_path / "areas"), "exists": False}
    assert shown["sealed_area_store"] == {"path": str(tmp_path / "s"), "exists": False}
    assert machine.Machine().area_store is None and machine.Machine().sealed_area_store is None
    from mapnav_runner import bim_areas
    assert machine.areas() == ["C", *areas.ids(), *bim_areas.ids()]          # the BIM areas after (P26, fw-26)


def test_the_profile_names_the_mapladder_archives_by_version(tmp_path, monkeypatch, capsys):
    """``mapladder_archives`` names the full MapLadder archive of each version (no default; owner decisions O48, O51:
    a new area's pins from its version's archive, a pinned area's maps and truth from the Hub): ``machine`` shows each,
    and per MapLadder area what preparing it still needs (``areas.prepare_problems``: the HF token and its store, an
    archive only for a new area), never the token; anything but an object of folders by version is refused."""
    from mapnav_runner import areas
    archive = tmp_path / "full_2.5.0"
    archive.mkdir()
    profile = tmp_path / "machine.json"
    profile.write_text(json.dumps({"mapladder_archives": {"2.5.0": str(archive), "2.6.0": str(tmp_path / "absent")},
                                   "area_store": str(tmp_path / "areas"), "sealed_area_store": str(tmp_path / "s")}))
    m = machine.load_or_refuse(profile)
    assert m.mapladder_archives == {"2.5.0": archive, "2.6.0": tmp_path / "absent"}
    assert machine.Machine().mapladder_archives == {}
    shown = m.describe()
    assert shown["mapladder_archives"] == {"2.5.0": {"path": str(archive), "exists": True},
                                           "2.6.0": {"path": str(tmp_path / "absent"), "exists": False}}
    needs = {a: v["still_needs"].get("prepare") for a, v in shown["areas"].items()}
    from mapnav_runner import bim_areas
    assert needs.pop("C") is None and sorted(needs) == sorted(areas.ids() + bim_areas.ids())
    bim_needs = {a: needs.pop(a) for a in bim_areas.ids()}                     # P26: their own family's needs
    assert (not bim_needs) or all(any("UNSET_PRIVATE_BIM_CORPUS" in line and "HF_TOKEN" in line for line in v)
                             for v in bim_needs.values())
    token_line = ("the maps and truth of {} come from the private Hub datasets UNSET_MAPNAV_HUB_REPO and "
                  "UNSET_MAPNAV_HUB_TRUTH_REPO, and their access token is not in the HF_TOKEN environment variable "
                  "(owner decisions O48, O51: never in a file)")
    assert needs == {a: [token_line.format(a)] for a in areas.ids()}      # every area pinned: no archive needed
    monkeypatch.setenv("HF_TOKEN", "hf_never_shown_by_the_machine_command")
    shown = m.describe()
    assert shown["areas"]["mlC"]["still_needs"]["prepare"] == [] and shown["hf_token"]["set"] is True
    assert "hf_never_shown" not in json.dumps(shown)
    bare = machine.Machine(profile=profile)
    lines = bare.describe()["areas"]["mlA"]["still_needs"]["prepare"]
    assert not [line for line in lines if "archive" in line] and any("names no area_store" in line for line in lines)
    for bad in ([str(archive)], {"2.5.0": 3}, {"2.5.0": ""}):
        profile.write_text(json.dumps({"mapladder_archives": bad}))
        with pytest.raises(SystemExit):
            machine.load_or_refuse(profile)
        assert "mapladder_archives must be an object of full MapLadder archive folders by version" in \
            capsys.readouterr().err


def test_the_example_profile_loads(monkeypatch):
    """configs/machine.example.json is a profile the loader takes (every key known, every path from a home)."""
    m = machine.load(str(REPO / "configs" / "machine.example.json"))
    assert m.isaac_python == Path("~/isaacsim/python.sh").expanduser() and set(m.cli) == {"claude", "codex"}


@pytest.mark.parametrize("value, expect", [("ab" * 32, "ab" * 32), ("sha256:" + "0f" * 32, "0f" * 32)])
def test_the_isaac_image_digest_is_read_from_the_profile(tmp_path, value, expect):
    path = tmp_path / "machine.json"
    path.write_text(json.dumps({"isaac_image_sha256": value}))
    assert machine.load(str(path)).isaac_image_sha256 == expect
    assert machine.Machine().isaac_image_sha256 is None


@pytest.mark.parametrize("value", ["latest", "ab" * 31, "AB" * 32])
def test_an_isaac_image_digest_that_is_not_a_sha256_is_refused(tmp_path, value):
    path = tmp_path / "machine.json"
    path.write_text(json.dumps({"isaac_image_sha256": value}))
    with pytest.raises(ValueError, match="isaac_image_sha256 must be the image's sha256 digest"):
        machine.load(str(path))


def test_the_profile_pins_cli_backends_and_refuses_a_bad_pin(tmp_path):
    profile = tmp_path / "machine.json"
    profile.write_text(json.dumps({"cli_pins": {"claude": {"sha256": "ab", "version": "2.1.306"}}}))
    assert machine.load(profile).cli_pins == {"claude": {"sha256": "ab", "version": "2.1.306"}}
    profile.write_text(json.dumps({"cli_pins": {"claude": {"hash": "ab"}}}))
    with pytest.raises(ValueError, match=r"SEAT_PIN_TABLE: cli_pins\.claude must hold sha256 and/or version"):
        machine.load(profile)


def test_machine_names_a_profiles_method_python_as_the_profiles_even_when_it_is_the_runners(tmp_path):
    """``./mapnav machine`` asks the profile first (round 1 fixes, T8). Control: with no profile key the source is the
    method environment. A profile whose method_python is the runner's own Python is named as the profile's, with the
    fix of removing it (running scripts/setup.sh changes nothing there)."""
    _needs_method_venv()
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "MAPNAV_MACHINE")} | {
        "MAPNAV_PYTHON": sys.executable, "PYTHONDONTWRITEBYTECODE": "1", "XDG_CONFIG_HOME": str(tmp_path / "config")}
    profile = tmp_path / "machine.json"

    def shown(doc):
        profile.write_text(json.dumps(doc))
        done = subprocess.run([str(REPO / "mapnav"), "machine", "--machine", str(profile)], env=env, cwd=tmp_path,
                              capture_output=True, text=True, timeout=300)
        assert done.returncode == 0, done.stderr[-2000:]
        return json.loads(done.stdout)["method_python"]

    assert shown({})["source"] == "the method environment (.venv-method, scripts/setup.sh)"
    named = shown({"method_python": sys.executable})
    assert named == {"path": sys.executable, "exists": True, "source": "the machine profile's method_python (the "
                     "runner's own Python: remove it to use .venv-method)"}


def _needs_method_venv() -> None:
    """These tests' controls read the checkout's method environment: without it they FAIL naming the fix."""
    from mapnav_runner import machine as machine_mod
    python = machine_mod.METHOD_VENV / "bin" / "python"
    if not os.access(python, os.X_OK):
        pytest.fail(f"{python} is missing: run scripts/setup.sh (it builds .venv-method)", pytrace=False)
