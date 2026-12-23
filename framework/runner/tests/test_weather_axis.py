"""The weather axis of an experiment file and of a run (round 3 T19): ``axes.weather`` (``default``: today's light,
nothing anywhere; every other rung a condition of the machine profile's conditions catalogue, unavailable without
one), the values drawn per run from the file's ``weather_seed``, the episode and the repeat alone, the rows
``.../wx:<name>`` and the row label part "weather <name>@<catalogue sha8>" that the scorer's own row key keeps apart,
``./mapnav run --weather`` and ``./mapnav scenes probe --weather``. The catalogue is made
(``mapnav_eval.testing.write_conditions_catalogue``); nothing starts a simulator here."""
import json

import pytest
import yaml

from mapnav_eval import testing
from mapnav_eval.sim import weather
from mapnav_runner import episode, experiment, experiment_axes, sweep
from mapnav_runner import machine as machine_mod
from mapnav_runner.__main__ import build_parser, spec_from_args

EPISODES = ["area_C-L2-dev-0029", "area_C-L2-dev-0030"]
EPISODE = EPISODES[0]
MIP = {"mip_nav": {"models": {"navigator": {"model": "m1", "backend": "claude"}}}}
DOC = {"schema": experiment.SCHEMA, "purpose": "diagnostic", "mode": "placement", "repeats": 1,
       "episodes": {"ids": EPISODES}, "harnesses": MIP}


@pytest.fixture
def catalogue(tmp_path):
    return testing.write_conditions_catalogue(tmp_path / "looks")


@pytest.fixture
def machine(tmp_path, catalogue):
    return machine_mod.Machine(experiments=tmp_path / "experiments", conditions=catalogue)


def write(tmp_path, name="exp.yaml", **change):
    path = tmp_path / name
    path.write_text(yaml.safe_dump({**DOC, **change}, sort_keys=False))
    return path


def plan_of(tmp_path, machine=None, **change):
    return experiment.make_plan(experiment.load(write(tmp_path, **change)), machine=machine)


def refused(words, fn, *args, **kwargs):
    with pytest.raises(experiment.ExperimentRefused) as info:
        fn(*args, **kwargs)
    assert info.value.code == words[0] and words[1] in str(info.value) and "fix: " in str(info.value), str(info.value)
    return info.value


def _cat_sha(catalogue):
    return weather.read_catalogue(catalogue).sha256


# ----- default: nothing moves ---------------------------------------------------------------------------------------
def test_default_plans_the_runs_flags_rows_config_hashes_and_row_labels_of_a_file_without_the_axis(tmp_path, machine):
    without = plan_of(tmp_path, machine)
    with_default = plan_of(tmp_path, machine, axes={"weather": ["default"]})
    with_seed = plan_of(tmp_path, machine, axes={"weather": ["default"]}, weather_seed=3)
    assert with_default["runs"] == without["runs"] == with_seed["runs"]       # keys, rows, axes, tags, run options
    assert all("--weather" not in r["run_options"] and "weather" not in r["axes"] and "weather" not in r
               for r in without["runs"])
    a, b = experiment.check_rows(without, machine), experiment.check_rows(with_default, machine)
    assert a == b and a[1] == [] and list(a[0]) == ["mip_nav/U/L2/E1/W0"]
    assert a[0]["mip_nav/U/L2/E1/W0"]["row_label"] is None                         # no row label part
    bare = experiment.check_rows(plan_of(tmp_path, machine_mod.Machine(experiments=tmp_path / "experiments")),
                                 machine_mod.Machine(experiments=tmp_path / "experiments"))
    assert bare == a                                                               # with or without a catalogue


def test_a_run_without_weather_records_nothing_of_it_and_its_spec_is_the_base_s(machine):
    plain = episode.make_spec("mapgpt", EPISODE, machine, mode="placement", purpose="diagnostic", run_name="p")
    assert plain.weather is None and "weather" not in episode.spec_record(plain)
    assert episode.row_label(plain) is None and episode.axis_server_args(plain) == ()
    assert experiment_axes.weather_rung("default", machine_mod.Machine()).run_flags == ()
    assert experiment_axes.AXES["weather"].default == "default"


# ----- the plan -----------------------------------------------------------------------------------------------------
def _two_arms(tmp_path, machine, weather_seed=7, **change):
    return plan_of(tmp_path, machine, axes={"weather": ["default", "low_sun"], "options": ["none", "odometry=line"]},
                   weather_seed=weather_seed, **change)


def test_a_condition_is_a_row_of_its_own_and_the_arms_of_one_episode_share_its_drawn_values(tmp_path, machine,
                                                                                            catalogue, capsys):
    plan = _two_arms(tmp_path, machine)
    assert sweep.rows_of(plan) == ["mip_nav/U/L2/E1/W0", "mip_nav/U/L2/E1/W0/options:odometry=line",
                                   "mip_nav/U/L2/E1/W0/wx:low_sun", "mip_nav/U/L2/E1/W0/wx:low_sun/options:odometry=line"]
    low = weather.read_catalogue(catalogue).conditions["low_sun"]
    wx = [r for r in plan["runs"] if r["axes"].get("weather") == "low_sun"]
    assert len(wx) == 4 and all(r["weather"]["condition"] == "low_sun" for r in wx)
    for e in EPISODES:
        mine = [r for r in wx if r["episode"] == e]
        assert len(mine) == 2 and mine[0]["weather"] == mine[1]["weather"]         # both arms: one sky
        assert mine[0]["weather"]["values"] == weather.draw(low, 7, e, 0)
        flag = mine[0]["run_options"][mine[0]["run_options"].index("--weather") + 1]
        assert weather.parse_choice(flag) == ("low_sun", mine[0]["weather"]["values"])
    assert wx[0]["weather"]["values"] != [r for r in wx if r["episode"] == EPISODES[1]][0]["weather"]["values"]
    mains = [r for r in plan["runs"] if "weather" not in r["axes"]]
    assert mains == _base_runs(tmp_path, machine)                                  # the default rows as before
    planned, refusals = experiment.check_rows(plan, machine)
    sha8 = _cat_sha(catalogue)[:8]
    assert refusals == [] and {row: got["row_label"] for row, got in planned.items()} == {
        "mip_nav/U/L2/E1/W0": None, "mip_nav/U/L2/E1/W0/options:odometry=line": "ablation odometry=line",
        "mip_nav/U/L2/E1/W0/wx:low_sun": f"weather low_sun@{sha8}",
        "mip_nav/U/L2/E1/W0/wx:low_sun/options:odometry=line": f"ablation odometry=line, weather low_sun@{sha8}"}
    experiment.print_plan(plan, {}, planned, refusals)
    out = capsys.readouterr().out
    v = wx[0]["weather"]["values"]
    assert f"  {wx[0]['key']}  weather sky={v['sky']}, elevation_deg={v['elevation_deg']}" in out
    assert f"row label 'weather low_sun@{sha8}'" in out


def _base_runs(tmp_path, machine):
    """The runs of the same file without the weather axis."""
    return experiment.make_plan(experiment.load(write(tmp_path, name="base.yaml",
                                                      axes={"options": ["none", "odometry=line"]})),
                                machine=machine)["runs"]


def test_the_draw_is_one_rule_another_repeat_or_seed_draws_others_and_a_fixed_value_is_taken(tmp_path, machine):
    one = _two_arms(tmp_path, machine, repeats=2)
    values = {(r["episode"], r["repeat"]): r["weather"]["values"] for r in one["runs"] if "weather" in r}
    assert values[(EPISODE, 0)] != values[(EPISODE, 1)]
    other = _two_arms(tmp_path, machine, repeats=2, weather_seed=8)
    assert all(r["weather"]["values"] != values[(r["episode"], r["repeat"])] for r in other["runs"] if "weather" in r)
    mapgpt = plan_of(tmp_path, machine, axes={"weather": ["low_sun"]}, weather_seed=7, repeats=2,
                     harnesses={"mapgpt": {}})
    assert {(r["episode"], r["repeat"]): r["weather"]["values"] for r in mapgpt["runs"]} == values   # any harness
    fixed = _two_arms(tmp_path, machine, weather={"low_sun": {"azimuth_deg": 135, "sky": "made_dusk"}})
    for r in (r for r in fixed["runs"] if "weather" in r):
        assert r["weather"]["values"]["azimuth_deg"] == 135.0 and r["weather"]["values"]["sky"] == "made_dusk"
    refused(("experiment.weather", "its elevation_deg 40.0 is outside its range [6, 18]"), _two_arms, tmp_path,
            machine, weather={"low_sun": {"elevation_deg": 40.0}})
    refused(("experiment.weather", "weather fixes values of night, which axes.weather does not name"), _two_arms,
            tmp_path, machine, weather={"night": {"sky": "x"}})


def test_without_a_catalogue_a_condition_is_unavailable_in_words_that_say_so(tmp_path):
    bare = machine_mod.Machine(experiments=tmp_path / "experiments")
    error = refused(("experiment.weather", "axes.weather low_sun (weather low_sun: a clear sky and a sun 6 to 18 "
                     "degrees up) cannot run here: the BIM-USD corpus's light and weather conditions are not "
                     "installed here"), _two_arms, tmp_path, bare)
    assert "conditions" in str(error)
    rung = experiment_axes.weather_rung("low_sun", bare)
    assert rung.unavailable == experiment_axes.UNRELEASED and rung.run_flags == ("--weather", "low_sun")
    assert experiment_axes.weather_rung("default", bare).unavailable is None
    with pytest.raises(episode.Refused, match="WEATHER_UNAVAILABLE: --weather low_sun .* not installed here"):
        episode.make_spec("mapgpt", EPISODE, bare, mode="placement", purpose="diagnostic", weather="low_sun")


def test_a_file_without_a_seed_an_unknown_rung_or_a_catalogue_without_the_condition_is_refused(tmp_path, machine,
                                                                                              catalogue):
    refused(("experiment.weather", "and the file has no weather_seed"), plan_of, tmp_path, machine,
            axes={"weather": ["low_sun"]})
    refused(("experiment.schema", "weather_seed"), plan_of, tmp_path, machine, axes={"weather": ["low_sun"]},
            weather_seed=-1)
    refused(("experiment.weather", "weather 'rain' is not a rung of the weather axis"), plan_of, tmp_path, machine,
            axes={"weather": ["rain"]}, weather_seed=1)
    refused(("experiment.owned_flag", "the file sets --weather itself"), experiment.make_plan,
            experiment.load(write(tmp_path)), ["--weather", "low_sun"], machine=machine)
    _edit_catalogue(catalogue, lambda d: d["conditions"].pop("misty", None) or d["conditions"].pop("night"))
    refused(("experiment.weather", "has no condition night"), plan_of, tmp_path, machine,
            axes={"weather": ["night"]}, weather_seed=1)


def _edit_catalogue(folder, change):
    path = folder / "CONDITIONS.json"
    doc = json.loads(path.read_text())
    change(doc)
    path.write_text(json.dumps(doc))


def test_a_registered_rung_is_a_rung_and_a_name_twice_is_refused(tmp_path, machine, monkeypatch):
    axis = experiment_axes.AXES["weather"]
    monkeypatch.setitem(experiment_axes.AXES, "weather", experiment_axes.Axis(axis.name, axis.label, axis.default,
                                                                              dict(axis.rungs)))
    with pytest.raises(ValueError, match="has a rung low_sun already"):
        experiment_axes.register("weather", experiment_axes.Rung("low_sun", "again", ("--weather", "low_sun")))
    experiment_axes.register("weather", experiment_axes.Rung("dusk", "a made rung", ("--weather", "dusk")))
    assert experiment_axes.weather_rung("dusk", machine).unavailable.endswith("has no condition dusk")
    refused(("experiment.weather", "has no condition dusk"), plan_of, tmp_path, machine, axes={"weather": ["dusk"]},
            weather_seed=1)


def _pin(monkeypatch, *shas):
    """The repository's pinned catalogues stood in by ``shas`` (the real pin file holds the release's only)."""
    monkeypatch.setattr(experiment_axes, "pinned_catalogues", lambda pin_file=None: {s: "made" for s in shas})


def test_the_repository_pins_the_released_catalogue():
    pinned = experiment_axes.pinned_catalogues()
    assert pinned == {"02259f8b4646e054e58988ca2b42aef34175ee76ae4d0377f9538c06784850ff": "v0.2.2"}


def test_a_comparison_file_pins_the_catalogue(tmp_path, machine, catalogue, monkeypatch):
    monkeypatch.setattr(experiment, "approved", lambda sha, approved_file=None: True)
    _pin(monkeypatch, _cat_sha(catalogue))
    refused(("experiment.unpinned_file", f"add weather_catalogue_sha256: {_cat_sha(catalogue)}"), plan_of, tmp_path,
            machine, purpose="comparison", axes={"weather": ["low_sun"]}, weather_seed=1)
    ok = plan_of(tmp_path, machine, purpose="comparison", axes={"weather": ["low_sun"]}, weather_seed=1,
                 weather_catalogue_sha256=_cat_sha(catalogue))
    assert ok["runs"]
    refused(("experiment.file_changed", "the file pins " + "a" * 64), plan_of, tmp_path, machine,
            axes={"weather": ["low_sun"]}, weather_seed=1, weather_catalogue_sha256="a" * 64)


def test_a_comparison_takes_weather_only_from_a_catalogue_the_repository_pins_and_a_diagnostic_any(
        tmp_path, machine, catalogue, monkeypatch):
    """The made catalogue is not the release: a comparison file and a comparison run are refused with it; pinned
    (stood in) they pass; a diagnostic file, a diagnostic run and the probe take it unpinned."""
    monkeypatch.setattr(experiment, "approved", lambda sha, approved_file=None: True)
    sha = _cat_sha(catalogue)
    comparison = dict(purpose="comparison", axes={"weather": ["low_sun"]}, weather_seed=1, weather_catalogue_sha256=sha)
    refused(("experiment.weather_unpinned", f"has sha256 {sha}, which data/bim/conditions.json does not pin"),
            plan_of, tmp_path, machine, **comparison)
    assert plan_of(tmp_path, machine, axes={"weather": ["low_sun"]}, weather_seed=1)["runs"]      # diagnostic
    with pytest.raises(episode.Refused, match=f"WEATHER_UNPINNED: --weather low_sun: .*{sha}, which "
                                              "data/bim/conditions.json does not pin"):
        episode.make_spec("mapgpt", EPISODE, machine, mode="placement", purpose="comparison", weather="low_sun",
                          models={"navigator": {"model": "m1", "backend": "claude"}})
    assert episode.make_spec("mapgpt", EPISODE, machine, mode="placement", purpose="diagnostic",
                             weather="low_sun").weather["catalogue_sha256"] == sha
    from mapnav_runner.scenes_cli import probe_weather
    assert weather.load_rung(probe_weather("low_sun", machine, tmp_path / "probe")).catalogue_sha256 == sha
    _pin(monkeypatch, sha)                                            # control: pinned, the same comparison passes
    assert plan_of(tmp_path, machine, **comparison)["runs"]
    assert episode.make_spec("mapgpt", EPISODE, machine, mode="placement", purpose="comparison", weather="low_sun",
                             models={"navigator": {"model": "m1", "backend": "claude"}}).weather["condition"] == "low_sun"


def test_the_whole_sha256_is_compared_a_pin_sharing_its_first_and_last_8_characters_is_refused_in_both_places(
        tmp_path, machine, catalogue, monkeypatch):
    monkeypatch.setattr(experiment, "approved", lambda sha, approved_file=None: True)
    sha = _cat_sha(catalogue)
    near = sha[:8] + "".join("0" if c != "0" else "1" for c in sha[8:-8]) + sha[-8:]
    assert near != sha and near[:8] == sha[:8] and near[-8:] == sha[-8:]
    _pin(monkeypatch, near)
    comparison = dict(purpose="comparison", axes={"weather": ["low_sun"]}, weather_seed=1, weather_catalogue_sha256=sha)
    refused(("experiment.weather_unpinned", f"has sha256 {sha}, which data/bim/conditions.json does not pin"),
            plan_of, tmp_path, machine, **comparison)
    models = {"navigator": {"model": "m1", "backend": "claude"}}
    with pytest.raises(episode.Refused, match="WEATHER_UNPINNED"):
        episode.make_spec("mapgpt", EPISODE, machine, mode="placement", purpose="comparison", weather="low_sun",
                          models=models)
    _pin(monkeypatch, near, sha)                                      # control: the whole sha256 pinned
    assert plan_of(tmp_path, machine, **comparison)["runs"]
    assert episode.make_spec("mapgpt", EPISODE, machine, mode="placement", purpose="comparison", weather="low_sun",
                             models=models).weather["catalogue_sha256"] == sha


@pytest.mark.parametrize("bad", ["dim", 1, "true"])
def test_an_experiment_file_takes_lamp_on_bare_or_quoted_to_the_same_rows_and_rung(tmp_path, machine, bad):
    """YAML reads a bare ``lamp: on`` as true: the file takes both forms to one choice; any other value is refused."""
    def plan(text):
        path = tmp_path / f"f{len(list(tmp_path.glob('f*.yaml')))}.yaml"
        path.write_text(yaml.safe_dump({**DOC, "axes": {"weather": ["low_sun", "night"]}, "weather_seed": 7},
                                       sort_keys=False) + text)
        return experiment.make_plan(experiment.load(path), machine=machine)
    bare = plan("weather:\n  low_sun: {lamp: on}\n  night: {lamp: on}\n")
    quoted = plan("weather:\n  low_sun: {lamp: 'on'}\n  night: {lamp: \"on\"}\n")
    assert yaml.safe_load("{lamp: on}") == {"lamp": True}                # the YAML fact this answers
    assert bare["runs"] == quoted["runs"]
    a, b = experiment.check_rows(bare, machine), experiment.check_rows(quoted, machine)
    assert a == b and a[1] == [] and a[0]["mip_nav/U/L2/E1/W0/wx:low_sun"]["row_label"].endswith(" lamp on")
    rung = {r["key"]: episode.make_spec("mapgpt", r["episode"], machine, mode="placement", purpose="diagnostic",
                                        weather=r["run_options"][r["run_options"].index("--weather") + 1]).weather["sha256"]
            for r in bare["runs"]}
    assert rung == {r["key"]: episode.make_spec("mapgpt", r["episode"], machine, mode="placement", purpose="diagnostic",
                                                weather=r["run_options"][r["run_options"].index("--weather") + 1]
                                                ).weather["sha256"] for r in quoted["runs"]}
    off_bare, off_quoted = plan("weather:\n  low_sun: {lamp: off}\n"), plan("weather:\n  low_sun: {lamp: 'off'}\n")
    assert off_bare["runs"] == off_quoted["runs"]
    with pytest.raises(experiment.ExperimentRefused) as info:
        plan(f"weather:\n  low_sun: {{lamp: {json.dumps(bad)}}}\n")
    assert info.value.code == "experiment.schema" and "lamp" in str(info.value), str(info.value)


def test_the_lamp_and_exposure_choices_reach_the_run_its_rung_and_its_row(tmp_path, machine, catalogue):
    cat = weather.read_catalogue(catalogue)
    sha8 = cat.sha256[:8]
    s = episode.make_spec("mapgpt", EPISODE, machine, mode="placement", purpose="diagnostic",
                          weather="low_sun,lamp=on,exposure=comparable")
    assert s.weather["robot_lamp"]["state"] == "on" and s.weather["exposure"]["source"] == "comparable"
    assert episode.row_label(s) == f"weather low_sun@{sha8} lamp on exposure comparable"
    plain = episode.make_spec("mapgpt", EPISODE, machine, mode="placement", purpose="diagnostic", weather="low_sun")
    assert plain.weather["robot_lamp"] == {"policy": "optional", "state": "off", "from": "default", "lamp": None}
    assert episode.row_label(plain) == f"weather low_sun@{sha8}"
    with pytest.raises(episode.Refused, match="condition night requires the robot lamp"):
        episode.make_spec("mapgpt", EPISODE, machine, mode="placement", purpose="diagnostic", weather="night,lamp=off")
    plan = plan_of(tmp_path, machine, axes={"weather": ["low_sun"]}, weather_seed=7,
                   weather={"low_sun": {"lamp": "on", "azimuth_deg": 135}})
    for r in plan["runs"]:
        flag = r["run_options"][r["run_options"].index("--weather") + 1]
        assert flag.endswith(",lamp=on") and weather.parse_choice(flag)[1]["lamp"] == "on"
    planned, refusals = experiment.check_rows(plan, machine)
    assert refusals == [] and planned["mip_nav/U/L2/E1/W0/wx:low_sun"]["row_label"] == f"weather low_sun@{sha8} lamp on"
    refused(("experiment.weather", "condition night requires the robot lamp"), plan_of, tmp_path, machine,
            axes={"weather": ["night"]}, weather_seed=7, weather={"night": {"lamp": "off"}})


def test_report_reads_a_weather_file_without_its_catalogue(tmp_path, machine, capsys):
    path = write(tmp_path, axes={"weather": ["default", "low_sun"]}, weather_seed=7)
    exp = experiment.load(path)
    assert experiment.report(exp) == 0
    assert "mip_nav/U/L2/E1/W0/wx:low_sun: 0/2 done" in capsys.readouterr().out


# ----- the single run -----------------------------------------------------------------------------------------------
def test_a_run_takes_weather_and_records_the_rung_in_its_spec_and_row_label(machine, catalogue):
    args = build_parser().parse_args(["run", "--harness", "mapgpt", "--episode", EPISODE, "--mode", "placement",
                                      "--purpose", "diagnostic", "--weather", "low_sun,azimuth=135,sky=made_dusk"])
    s = spec_from_args(args, machine)
    cat = weather.read_catalogue(catalogue)
    want = weather.make_rung(cat, "low_sun", {"azimuth_deg": 135.0, "sky": "made_dusk"})
    assert s.weather == {**want.record(), "rung": want.document}
    assert s.weather["values"] == {"sky": "made_dusk", "elevation_deg": 10.0, "azimuth_deg": 135.0, "strength": 1.0}
    record = episode.spec_record(s)
    assert record["weather"]["sha256"] == want.sha256 and record["weather"]["catalogue_sha256"] == cat.sha256
    assert episode.row_label(s) == f"weather low_sun@{cat.sha256[:8]}"
    for text, words in [("low_sun,elevation=40", "outside its range"), ("rain", "is not a rung of the weather axis"),
                        ("default", "today's light, which a run gets without --weather"),
                        ("low_sun,fog=1", "'fog=1' is not one of")]:
        with pytest.raises(episode.Refused, match=words):
            episode.make_spec("mapgpt", EPISODE, machine, mode="placement", purpose="diagnostic", weather=text)
    with pytest.raises(episode.Refused, match="WEATHER_NO_STAGE: --weather low_sun: .* a --sim kinematic run has none"):
        episode.make_spec("mapgpt", EPISODE, machine, mode="placement", purpose="diagnostic", sim="kinematic",
                          weather="low_sun")


# ----- the scorer's own row check -----------------------------------------------------------------------------------
def _record(run_id, label, episode_id=EPISODE):
    return {"ids": {"run_id": run_id, "method": "mip_nav", "code_sha256": "c" * 64, "row_label": label,
                    "setting": "U", "map_level": "L2", "episode_id": episode_id, "models": {}}, "outcome": {}}


def test_the_scorer_s_row_key_keeps_conditions_and_catalogues_apart_and_pools_one_condition_s_draws(machine, catalogue,
                                                                                                tmp_path):
    from mapnav_eval.score import condition_of, row_key
    cat = weather.read_catalogue(catalogue)
    other = weather.read_catalogue(testing.write_conditions_catalogue(
        tmp_path / "other", lamp={**testing.MADE_LAMP, "inputs:intensity": 1000.0}))
    assert other.sha256 != cat.sha256

    def label(c, name, values=None):
        rung = weather.make_rung(c, name, values)
        return episode.weather_row_part({**rung.record()})
    draws = [label(cat, "low_sun", weather.draw(cat.conditions["low_sun"], 7, e, 0)) for e in EPISODES]
    assert draws[0] == draws[1]                                       # other drawn values: one row (the randomization)
    rows = {row_key(_record(f"r{n}", lab)) for n, lab in enumerate(
        [None, draws[0], label(cat, "night"), label(other, "low_sun")])}
    assert len(rows) == 4                                             # default, low_sun, night, low_sun of another
    assert row_key(_record("a", draws[0])) == row_key(_record("b", draws[1], EPISODES[1]))
    assert condition_of(_record("a", draws[0]))[3] == f"weather low_sun@{cat.sha256[:8]}"


# ----- the probe ----------------------------------------------------------------------------------------------------
def test_the_probe_writes_the_rung_it_composes_and_refuses_one_it_cannot(machine, tmp_path):
    import mapnav_eval.scenes as sc
    from mapnav_runner.scenes_cli import probe_weather
    path = probe_weather("night", machine, tmp_path / "out")
    assert path == tmp_path / "out" / "weather.json" and weather.load_rung(path).condition == "night"
    low = weather.load_rung(probe_weather("low_sun,elevation=12,azimuth=90,strength=0.9", machine, tmp_path / "o2"))
    assert low.values == {"sky": "made_dawn", "elevation_deg": 12.0, "azimuth_deg": 90.0, "strength": 0.9}
    with pytest.raises(sc.SceneError, match="WEATHER_UNAVAILABLE"):
        probe_weather("night", machine_mod.Machine(), tmp_path / "o3")
    with pytest.raises(sc.SceneError, match="outside its range"):
        probe_weather("low_sun,elevation=80", machine, tmp_path / "o4")
    q = build_parser().parse_args(["scenes", "probe", "bim:x", "--weather", "low_sun,azimuth=90"])
    assert q.weather == "low_sun,azimuth=90"


def test_the_machine_profile_names_the_conditions_folder(tmp_path, catalogue):
    path = tmp_path / "machine.json"
    path.write_text(json.dumps({"conditions": str(catalogue)}))
    assert machine_mod.load(path).conditions == catalogue
    assert machine_mod.Machine().conditions is None


# ----- where the rung is written ------------------------------------------------------------------------------------
def test_the_rung_is_written_on_the_evaluation_side_only_and_the_method_visible_folder_holds_none_of_it(
        built_inputs, tmp_path, monkeypatch, catalogue):
    """A planned Isaac run up to its server's start (the server stood in: it looks at both folders when it would start,
    then stops the run): the method-visible run folder (``runs/<harness>/<run>`` while the method runs) holds no file
    with the condition's name or a drawn value; ``weather.json`` is in the evaluation side's ``evaluation/`` alone,
    and that is the file the server is given."""
    import os
    import sys
    from pathlib import Path
    import mapnav_eval.sim as harness_sim
    from mapnav_runner import sandbox
    m = machine_mod.Machine(experiments=tmp_path / "experiments", gpu_lock=tmp_path / "gpu.lock", conditions=catalogue)
    words = [b"low_sun", b"12.345678", b"271.987654", b"1.0123"]
    seen = {}

    def files(root):
        return {p: p.read_bytes() for p in Path(root).rglob("*") if p.is_file()} if Path(root).exists() else {}

    class Servers:
        def __init__(self, run_config, args, log_dir, **launch_kw):
            seen["args"] = list(args)
            seen["trial"] = files(m.experiments / "runs" / "mapgpt" / "wx")
            seen["side"] = files(m.experiments / sandbox.EVALUATION_SIDE / "mapgpt" / "wx")
            raise RuntimeError("stopped before any server starts")
    monkeypatch.setattr(harness_sim, "EpisodeServers", Servers)
    spec = episode.make_spec("mapgpt", EPISODE, m, purpose="diagnostic", mode="placement", run_name="wx",
                             weather="low_sun,elevation=12.345678,azimuth=271.987654,strength=1.0123")
    sim = episode.Sim("isaac", ("--area-manifest", str(tmp_path / "manifest.json")), sys.executable,
                      (("MAPNAV_GO2_USD", str(tmp_path / "go2.usd")),))
    monkeypatch.delenv("MAPNAV_GO2_USD", raising=False)
    assert episode.execute(spec, m, inputs_root=built_inputs, sim=sim, log=lambda s: None) == episode.EXIT_FAILED
    assert seen["trial"], "the instrument sees the run folder"                 # control: it holds files then
    leaks = {str(p): [w.decode() for w in words if w in body] for p, body in seen["trial"].items()}
    assert {p: w for p, w in leaks.items() if w} == {}
    rung = [p for p in seen["side"] if p.name == episode.WEATHER_FILE]
    assert len(rung) == 1 and rung[0].parent.name == "evaluation" and all(w in seen["side"][rung[0]] for w in words)
    assert seen["args"][seen["args"].index("--weather") + 1] == str(rung[0])
    assert not any(p.name == episode.WEATHER_FILE for p in seen["trial"])
    assert os.path.realpath(rung[0]).startswith(os.path.realpath(m.experiments / sandbox.EVALUATION_SIDE))
