"""Weather (``mapnav_eval.sim.weather``, round 3 T19; the released format, T21): a made conditions catalogue in the
BIM-USD corpus's released format (``mapnav_eval.testing.write_conditions_catalogue``: layers written with pxr in the
release's shape, 2x1 sky pictures, every path relative to ROOT) read and refused key by key; the sun's formula; the
robot lamp's policy and the exposure's two modes; the draw; the rung and its identity; the composition on a real USD stage (usd-core's
pxr, in memory) in its session layer; the Isaac backend's sequence over stand-ins for Isaac Sim's modules
(``isaac_support``; no Isaac, no GPU); the run rules and the pairing key; the server's refusals. What Isaac renders
under a condition is not checked here (a real session must show it)."""
import hashlib
import json
import math
import os
import re
import sys

import pytest

from mapnav_eval import testing
from mapnav_eval.sim import BackendSim, SimConfig, run_lights, weather
from mapnav_eval.sim.carrier.config import DEFAULT_CONFIG, load_config
from mapnav_eval.sim.carrier.isaac_backend import IsaacCarrierBackend
from mapnav_eval.sim.isaac.backend import IsaacGo2Backend
from mapnav_eval.sim.params import CameraConfig
from mapnav_eval.testing import small_rig_document

LOW_SUN = {"sky": "made_dusk", "elevation_deg": 12.5, "azimuth_deg": 135.0, "strength": 1.1}
HDRI = testing.LOOKS + "/hdri"
LAYERS = testing.LOOKS + "/conditions"


def _meinel(e):
    """The release's formula, written again here (not the module's): the DNI at elevation e (degrees)."""
    am = 1.0 / (math.sin(math.radians(e)) + 0.50572 * (e + 6.07995) ** -1.6364)
    return 1.353 * 0.7 ** (am ** 0.678)


@pytest.fixture
def catalogue(tmp_path):
    """A made catalogue (its layers written with the real pxr: a test that also stands Isaac in names this fixture
    before ``isaac_modules``, whose pxr is a stand-in)."""
    return testing.write_conditions_catalogue(tmp_path / "looks")


@pytest.fixture
def catalogue_copy(tmp_path):
    """The same made catalogue in another folder."""
    return testing.write_conditions_catalogue(tmp_path / "copy")


def _edit(folder, change):
    path = folder / weather.CATALOGUE_FILE
    doc = json.loads(path.read_text())
    change(doc)
    path.write_text(json.dumps(doc))


def _refused(folder, why):
    with pytest.raises(weather.WeatherRefused) as err:
        weather.read_catalogue(folder)
    assert str(err.value).startswith("refused: ") and why in str(err.value), str(err.value)
    assert "\n" not in str(err.value)


# ------------------------------------------------------------------------------------------------- the catalogue
def test_the_made_catalogue_reads_with_every_condition_and_its_pins(catalogue):
    cat = weather.read_catalogue(catalogue)
    assert sorted(cat.conditions) == ["clear_noon", "low_sun", "night", "overcast"]
    assert cat.sha256 == hashlib.sha256((catalogue / "CONDITIONS.json").read_bytes()).hexdigest()
    low = cat.conditions["low_sun"]
    assert sorted(low.skies) == ["made_dawn", "made_dusk"] and low.sky_default == "made_dawn"
    assert (low.sun.elevation.lo, low.sun.elevation.default, low.sun.elevation.hi) == (6.0, 10.0, 18.0)
    assert cat.conditions["overcast"].sun is None and cat.conditions["overcast"].skies
    assert cat.conditions["night"].sun is None and cat.conditions["night"].skies == {}
    assert cat.robot_lamp == {"intensity": 250000.0, "radius_m": 0.1, "normalize": False, "above_base_m": 0.3}
    assert low.lamp_policy == "optional" and cat.conditions["night"].lamp_policy == "required"
    assert low.exposure["mode"] == "on" and low.comparable["mode"] == "off" and len(low.comparable["settings"]) == 6
    assert low.skies["made_dusk"].sun_at_default == 900.0 and cat.conditions["overcast"].skies[
        "made_overcast"].sun_at_default is None


def test_the_sun_intensity_is_the_release_s_formula_times_the_strength_and_refused_outside_its_domain():
    """I(e) = I(e0) x DNI(e) / DNI(e0) x strength, the DNI written again in this test; at e0 it is I(e0)."""
    assert weather.sun_intensity(800.0, 10.0, 10.0, 1.0) == pytest.approx(800.0, rel=1e-12)
    for e, strength in ((6.0, 1.0), (12.5, 1.1), (18.0, 0.8), (45.0, 1.0), (90.0, 1.2)):
        want = 800.0 * _meinel(e) / _meinel(10.0) * strength
        assert weather.sun_intensity(800.0, 10.0, e, strength) == pytest.approx(want, rel=1e-12), e
    assert weather.dni(50.0) == pytest.approx(_meinel(50.0), rel=1e-12)
    for outside in (0.0, -1.0, 90.5):
        with pytest.raises(weather.WeatherRefused, match=re.escape("is outside the formula's domain (0, 90]")):
            weather.sun_intensity(800.0, 10.0, outside, 1.0)


def test_the_table_is_informative_a_made_catalogue_whose_table_disagrees_is_read_and_its_sun_is_the_formula_s(
        catalogue):
    """The release's table (``sun_intensity_by_elevation``) is informative: a catalogue whose table is far from the
    formula is still read, and the rung's intensity is the formula's, never the table's (pinned choice)."""
    good = weather.make_rung(weather.read_catalogue(catalogue), "low_sun", LOW_SUN).document["sun"]["intensity"]

    def far(d):
        d["conditions"]["low_sun"]["sky"]["allowed"]["made_dusk"]["sun_intensity_by_elevation"] = [[6.0, 1.0],
                                                                                                    [18.0, 99999.0]]
    _edit(catalogue, far)
    cat = weather.read_catalogue(catalogue)
    assert cat.conditions["low_sun"].skies["made_dusk"].table == ((6.0, 1.0), (18.0, 99999.0))
    got = weather.make_rung(cat, "low_sun", LOW_SUN).document["sun"]["intensity"]
    assert got == good == pytest.approx(900.0 * _meinel(12.5) / _meinel(10.0) * 1.1, rel=1e-12)


def test_the_made_table_is_the_formula_on_the_two_degree_grid(catalogue):
    cat = weather.read_catalogue(catalogue)
    sky = cat.conditions["low_sun"].skies["made_dawn"]
    assert [e for e, _ in sky.table] == [6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0]
    assert all(abs(i - weather.sun_intensity(800.0, 10.0, e, 1.0)) <= 0.05 + 1e-9 for e, i in sky.table)


LOW = ("conditions", "low_sun")


def _at(d, *path):
    for k in path:
        d = d[k]
    return d


# An unknown key at every depth the reader reads, each named in the refusal.
UNKNOWN_KEYS = [
    ((), "CONDITIONS.json has the key(s) ['release']"),
    (("sun_intensity_rule",), "sun_intensity_rule has the key(s) ['release']"),
    (("robot_lamp",), "robot_lamp has the key(s) ['release']"),
    (LOW, "conditions.low_sun has the key(s) ['release']"),
    ((*LOW, "sky"), "conditions.low_sun.sky has the key(s) ['release']"),
    ((*LOW, "sky", "allowed", "made_dawn"), "sky.allowed.made_dawn has the key(s) ['release']"),
    ((*LOW, "sun"), "conditions.low_sun.sun has the key(s) ['release']"),
    ((*LOW, "sun", "elevation_deg"), "sun.elevation_deg has the key(s) ['release']"),
    ((*LOW, "sun", "strength"), "sun.strength has the key(s) ['release']"),
    ((*LOW, "exposure"), "conditions.low_sun.exposure has the key(s) ['release']"),
    ((*LOW, "exposure", "comparable_across_conditions"), "comparable_across_conditions has the key(s) ['release']"),
    (("hdri_files",), "hdri_files has the key(s) ['release']"),
    (("hdri_files", "files", "made_dawn.png"), "hdri_files.files.made_dawn.png has the key(s) ['release']"),
]


@pytest.mark.parametrize("path, why", UNKNOWN_KEYS, ids=[".".join(p) or "top" for p, _ in UNKNOWN_KEYS])
def test_a_key_the_reader_does_not_know_is_refused_at_every_depth_it_reads_naming_it(catalogue, path, why):
    weather.read_catalogue(catalogue)                                  # control: the made catalogue reads
    _edit(catalogue, lambda d: _at(d, *path).update(release="0.2.2"))
    _refused(catalogue, why)


def test_every_documentation_key_of_the_release_is_accepted_and_changes_nothing_it_reads(catalogue):
    """The documentation keys (``KEYS``' third lists) are accepted with any value and change no rung."""
    before = weather.make_rung(weather.read_catalogue(catalogue), "low_sun", LOW_SUN).document

    def fill(d):
        for level, where in (("catalogue", ()), ("sun_intensity_rule", ("sun_intensity_rule",)),
                             ("robot_lamp", ("robot_lamp",)), ("condition", LOW),
                             ("sky.allowed", (*LOW, "sky", "allowed", "made_dusk")), ("sun", (*LOW, "sun")),
                             ("exposure", (*LOW, "exposure")),
                             ("comparable_across_conditions", (*LOW, "exposure", "comparable_across_conditions")),
                             ("hdri_files", ("hdri_files",)), ("hdri_files.files", ("hdri_files", "files", "made_dawn.png"))):
            _at(d, *where).update({k: {"any": ["thing"]} for k in weather.KEYS[level][2]})
    _edit(catalogue, fill)
    after = weather.make_rung(weather.read_catalogue(catalogue), "low_sun", LOW_SUN).document
    assert {k: v for k, v in after.items() if k != "catalogue"} == {k: v for k, v in before.items() if k != "catalogue"}


@pytest.mark.parametrize("change, why", [
    (lambda d: d.update(schema="made"), "CONDITIONS.json schema 'made' is not 'bim-usd.light-conditions/1'"),
    (lambda d: d["sun_intensity_rule"].update(normative="table"),
     "sun_intensity_rule.normative 'table' is not 'formula'"),
    (lambda d: d["conditions"]["low_sun"].pop("layer_sha256"), "lacks the key(s) ['layer_sha256']"),
    (lambda d: d["conditions"]["low_sun"].update(layer_sha256="0" * 64),
     "conditions.low_sun.layer's file r3/assets/looks/conditions/low_sun."),
    (lambda d: d["conditions"]["low_sun"]["sky"]["allowed"]["made_dawn"].update(sha256="1" * 64),
     "sky.allowed.made_dawn's file r3/assets/looks/hdri/made_dawn.png has sha256"),
    (lambda d: d["conditions"]["low_sun"]["sky"]["allowed"]["made_dawn"].update(file=HDRI + "/none.png"),
     "is not under the catalogue's ROOT"),
    (lambda d: d["conditions"]["low_sun"]["sun"]["elevation_deg"].update(default=40.0), "its default 40 is outside"),
    (lambda d: d["conditions"]["low_sun"]["sun"]["elevation_deg"].update(range=[6.0, 95.0], default=10.0),
     "its range [6, 95] is not inside the sun formula's domain (0, 90]"),
    (lambda d: d["conditions"]["low_sun"]["sun"]["elevation_deg"].update(range=[0.0, 18.0], default=10.0),
     "its range [0, 18] is not inside the sun formula's domain (0, 90]"),
    (lambda d: d["conditions"]["low_sun"]["sky"].update(default="made_noon"), "sky.default 'made_noon' is not one of"),
    (lambda d: d["conditions"]["low_sun"]["exposure"].update(mode="auto"), "exposure.mode 'auto' is not one of"),
    (lambda d: d["conditions"]["low_sun"]["exposure"].update(mode="unclamped"),
     "exposure.mode 'unclamped' is not one of ['on', 'off']"),
    (lambda d: d["robot_lamp"].update(prim_type="RectLight"), "robot_lamp.prim_type 'RectLight' is not SphereLight"),
    (lambda d: d["robot_lamp"].update({"inputs:normalize": "false"}), "inputs:normalize is not true or false"),
    (lambda d: d["robot_lamp"].update({"inputs:enableColorTemperature": True}),
     "inputs:enableColorTemperature is True: a lamp colour temperature is not built"),
    (lambda d: d["robot_lamp"].update(shaping={"cone_deg": 30}), "robot_lamp.shaping is {'cone_deg': 30}"),
    (lambda d: d["robot_lamp"].update({"inputs:color": [1.0, 0.9, 0.8]}), "is not white [1, 1, 1]"),
    (lambda d: d["robot_lamp"].update(mount_offset_m=[0.1, 0.0, 0.3]), "is not straight above the base"),
    (lambda d: d["conditions"]["overcast"]["sky"]["allowed"]["made_overcast"].update(
        sun_intensity_at_default_elevation=100.0), "names a sun intensity, and the condition has no sun"),
    (lambda d: d["conditions"]["low_sun"]["sky"]["allowed"]["made_dawn"].update(
        sun_intensity_at_default_elevation=None), "has no sun_intensity_at_default_elevation"),
    (lambda d: d["conditions"]["low_sun"]["sun"]["intensity_per_sky_at_default_elevation"].update(made_dawn=1.0),
     "is not its skies' sun_intensity_at_default_elevation"),
    (lambda d: d["conditions"]["low_sun"]["sun"].update(intensity_default=1.0),
     "intensity_default 1.0 is not its default sky's sun_intensity_at_default_elevation 800.0"),
    (lambda d: d["hdri_files"]["files"]["made_dawn.png"].update(sha256="3" * 64),
     "sky.allowed.made_dawn's sha256"),
    (lambda d: d["hdri_files"]["files"].pop("made_dawn.png"), "made_dawn.png is not listed in hdri_files"),
    (lambda d: d["hdri_files"]["files"][testing.MADE_SOURCE_PICTURE].update(referenced=True),
     "lists ['made_source.png'] as referenced, and no condition names them"),
    (lambda d: d["hdri_files"]["files"]["made_dawn.png"].update(referenced=False),
     "hdri_files.files.made_dawn.png has referenced False"),
    (lambda d: d["hdri_files"]["files"]["made_dawn.png"].pop("referenced"),
     "hdri_files.files.made_dawn.png has referenced None (missing: None), and conditions.low_sun.sky.allowed.made_dawn "
     "names it: a named picture's entry must say referenced: true"),
])
def test_each_catalogue_it_does_not_take_or_whose_bytes_moved_is_refused_in_one_sentence(catalogue, change, why):
    weather.read_catalogue(catalogue)                                  # control: the made catalogue reads
    _edit(catalogue, change)
    _refused(catalogue, why)


def test_a_layer_or_a_sky_picture_whose_bytes_changed_is_refused(catalogue):
    cat = weather.read_catalogue(catalogue)
    layer = catalogue / json.loads((catalogue / "CONDITIONS.json").read_text())["conditions"]["night"]["layer"]
    layer.write_text(layer.read_text() + "\n")
    _refused(catalogue, f"conditions.night.layer's file {LAYERS}/night.")
    _refused(catalogue, "its bytes are not the pinned ones")
    testing.write_conditions_catalogue(catalogue)                      # made again: reads again
    assert weather.read_catalogue(catalogue).sha256 == cat.sha256
    (catalogue / HDRI / "made_dusk.png").write_bytes(testing.made_png(rgb=(1, 2, 3)))
    _refused(catalogue, f"sky.allowed.made_dusk's file {HDRI}/made_dusk.png has sha256")


def test_only_the_pictures_a_condition_names_are_read_an_unreferenced_source_s_bytes_are_not(catalogue):
    """``hdri_files`` lists every picture of the payload; only those a condition names are hashed (a run shows no
    other), so a source picture whose bytes changed, or that is missing, does not stop the catalogue (pinned choice;
    the repository's pin, data/bim/conditions.json, holds every payload file's sha256 for the release check)."""
    cat = weather.read_catalogue(catalogue)
    source = catalogue / HDRI / testing.MADE_SOURCE_PICTURE
    source.write_bytes(b"other bytes")
    assert weather.read_catalogue(catalogue).sha256 == cat.sha256
    source.unlink()
    assert weather.read_catalogue(catalogue).sha256 == cat.sha256


@pytest.mark.parametrize("bad", ["/abs/r3/assets/looks/hdri/made_dawn.png", "r3/assets/../assets/looks/hdri/made_dawn.png",
                                 "../looks/r3/assets/looks/hdri/made_dawn.png", "./r3/assets/looks/hdri/made_dawn.png",
                                 "r3//assets/looks/hdri/made_dawn.png", "r3\\assets\\looks\\hdri\\made_dawn.png"])
def test_a_path_not_relative_to_root_is_refused_before_any_file_is_opened(catalogue, bad):
    weather.read_catalogue(catalogue)                                  # control
    _edit(catalogue, lambda d: d["conditions"]["low_sun"]["sky"]["allowed"]["made_dawn"].update(file=bad))
    _refused(catalogue, "is not a POSIX path relative to the catalogue's ROOT (never absolute, never with '..'")


def test_an_absolute_layer_path_is_refused_even_when_it_names_the_right_bytes(catalogue):
    """Control: the same file named relative to ROOT reads; named by its absolute path it is refused."""
    doc = json.loads((catalogue / "CONDITIONS.json").read_text())
    rel = doc["conditions"]["night"]["layer"]
    _edit(catalogue, lambda d: d["conditions"]["night"].update(layer=str(catalogue / rel)))
    _refused(catalogue, "conditions.night.layer's file")
    _refused(catalogue, "is not a POSIX path relative to the catalogue's ROOT")


@pytest.mark.parametrize("what", ["layer", "picture", "folder"])
def test_a_named_file_that_resolves_out_of_root_is_refused_naming_its_key(catalogue, tmp_path, what):
    """A layer, a sky picture or a folder under ROOT that is a symbolic link out of ROOT (the same bytes, so the
    sha256 still matches) is refused, naming the key; control: the same catalogue before the link reads."""
    weather.read_catalogue(catalogue)
    outside = tmp_path / "outside"
    outside.mkdir()
    doc = json.loads((catalogue / "CONDITIONS.json").read_text())
    if what == "layer":
        target, key = catalogue / doc["conditions"]["night"]["layer"], "conditions.night.layer's file"
    elif what == "picture":
        target, key = catalogue / HDRI / "made_dusk.png", "conditions.low_sun.sky.allowed.made_dusk's file"
    else:
        target, key = catalogue / HDRI, "sky.allowed."
    moved = outside / target.name
    target.rename(moved)
    target.symlink_to(moved, target_is_directory=moved.is_dir())
    _refused(catalogue, key)
    _refused(catalogue, "outside the catalogue's ROOT")
    _refused(catalogue, "(a symbolic link out of ROOT)")


def test_root_itself_may_be_reached_through_a_symbolic_link(catalogue, tmp_path):
    link = tmp_path / "root_link"
    link.symlink_to(catalogue, target_is_directory=True)
    assert weather.read_catalogue(link).sha256 == weather.read_catalogue(catalogue).sha256


def test_paths_resolve_against_root_never_the_working_directory(catalogue, tmp_path, monkeypatch):
    """Read from another working directory that holds a decoy tree of the same relative paths (other bytes): the
    catalogue reads and every file it names is under ROOT."""
    decoy = tmp_path / "decoy"
    for p in (catalogue / testing.LOOKS).rglob("*"):
        if p.is_file():
            q = decoy / p.relative_to(catalogue)
            q.parent.mkdir(parents=True, exist_ok=True)
            q.write_bytes(b"decoy")
    monkeypatch.chdir(decoy)
    cat = weather.read_catalogue(catalogue)
    files = [c.layer for c in cat.conditions.values()] + [s.file for c in cat.conditions.values()
                                                          for s in c.skies.values()]
    assert files and all(f.startswith(str(catalogue.resolve()) + os.sep) for f in files)
    monkeypatch.chdir(catalogue)                                      # a relative ROOT is the working directory's
    assert weather.read_catalogue(".").sha256 == cat.sha256


def test_an_unknown_condition_is_refused(catalogue):
    cat = weather.read_catalogue(catalogue)
    with pytest.raises(weather.WeatherRefused, match="has no condition 'rain'"):
        weather.make_rung(cat, "rain")


# ------------------------------------------------------------------------------------------------- the values
def test_given_values_are_taken_and_each_outside_its_range_or_of_a_missing_part_is_refused(catalogue):
    cat = weather.read_catalogue(catalogue)
    low = cat.conditions["low_sun"]
    assert weather.values_for(low) == {"sky": "made_dawn", "elevation_deg": 10.0, "azimuth_deg": 0.0, "strength": 1.0}
    assert weather.values_for(low, LOW_SUN) == LOW_SUN
    assert weather.values_for(cat.conditions["overcast"]) == {"sky": "made_overcast"}
    assert weather.values_for(cat.conditions["night"]) == {}
    for given, why in [({"elevation_deg": 18.01}, "its elevation_deg 18.01 is outside its range [6, 18]"),
                       ({"elevation_deg": 5.0}, "outside its range [6, 18]"),
                       ({"strength": 1.3}, "its strength 1.3 is outside its range [0.8, 1.2]"),
                       ({"azimuth_deg": -1.0}, "its azimuth_deg -1.0 is outside"),
                       ({"sky": "made_noon"}, "the sky 'made_noon' is not one of its allowed skies"),
                       ({"fog": 0.2}, "['fog'] are not values a run has")]:
        with pytest.raises(weather.WeatherRefused) as err:
            weather.values_for(low, given)
        assert why in str(err.value)
    with pytest.raises(weather.WeatherRefused, match="has no sun, and the run gives its elevation_deg"):
        weather.values_for(cat.conditions["overcast"], {"elevation_deg": 10.0})
    with pytest.raises(weather.WeatherRefused, match="has no sky, and the run gives one"):
        weather.values_for(cat.conditions["night"], {"sky": "made_dawn"})


def test_the_draw_depends_on_the_seed_the_episode_and_the_repeat_only(catalogue):
    low = weather.read_catalogue(catalogue).conditions["low_sun"]
    a = weather.draw(low, 7, "area_X-L2-dev-0001", 0)
    assert a == weather.draw(low, 7, "area_X-L2-dev-0001", 0)            # the same file, episode and repeat
    others = [weather.draw(low, 8, "area_X-L2-dev-0001", 0), weather.draw(low, 7, "area_X-L2-dev-0002", 0),
              weather.draw(low, 7, "area_X-L2-dev-0001", 1)]
    for other in others:
        assert all(other[k] != a[k] for k in ("elevation_deg", "azimuth_deg", "strength")), other
    rng = low.sun
    for seed in range(40):
        got = weather.draw(low, seed, "area_X-L2-dev-0003", seed % 3)
        assert rng.elevation.lo <= got["elevation_deg"] <= rng.elevation.hi
        assert rng.azimuth.lo <= got["azimuth_deg"] <= rng.azimuth.hi
        assert rng.strength.lo <= got["strength"] <= rng.strength.hi and got["sky"] in low.skies
    assert {weather.draw(low, s, "e", 0)["sky"] for s in range(40)} == {"made_dawn", "made_dusk"}   # both skies drawn
    fixed = weather.draw(low, 7, "area_X-L2-dev-0001", 0, {"azimuth_deg": 135.0})
    assert fixed["azimuth_deg"] == 135.0 and fixed["elevation_deg"] == a["elevation_deg"]
    with pytest.raises(weather.WeatherRefused, match="outside its range"):
        weather.draw(low, 7, "area_X-L2-dev-0001", 0, {"azimuth_deg": 400.0})


def test_the_choice_text_reads_back_to_the_same_values():
    text = weather.choice_text("low_sun", {**LOW_SUN, "elevation_deg": 1 / 3 + 6})
    assert weather.parse_choice(text) == ("low_sun", {**LOW_SUN, "elevation_deg": 1 / 3 + 6})
    assert weather.parse_choice("night") == ("night", {})
    both = {**LOW_SUN, "lamp": "on", "exposure": "comparable"}
    assert weather.parse_choice(weather.choice_text("low_sun", both)) == ("low_sun", both)
    assert weather.parse_choice("night,lamp=off") == ("night", {"lamp": "off"})      # read; the rung refuses it
    for bad, why in [("low_sun,fog=1", "'fog=1' is not one of"), ("low_sun,elevation=x", "is not a number"),
                     ("low_sun,elevation=1,elevation=2", "gives elevation twice"), (",elevation=1", "names no"),
                     ("low_sun,lamp=dim", "lamp=dim is not one of on, off"),
                     ("low_sun,exposure=unclamped", "exposure=unclamped is not one of condition, comparable"),
                     ("low_sun,lamp=on,lamp=off", "gives lamp twice")]:
        with pytest.raises(weather.WeatherRefused, match=why):
            weather.parse_choice(bad)


# ------------------------------------------------------------------------------------------------- the lamp
def test_an_optional_lamp_is_off_unless_the_run_turns_it_on_and_is_never_drawn(catalogue):
    cat = weather.read_catalogue(catalogue)
    low = cat.conditions["low_sun"]
    assert weather.lamp_for(low) == {"policy": "optional", "state": "off", "from": "default", "lamp": None}
    on = weather.lamp_for(low, "on")
    assert on == {"policy": "optional", "state": "on", "from": "run", "lamp": cat.robot_lamp}
    assert weather.lamp_for(low, "off") == {"policy": "optional", "state": "off", "from": "run", "lamp": None}
    assert weather.make_rung(cat, "low_sun").lamp_entry() is None
    assert weather.make_rung(cat, "low_sun", {"lamp": "on"}).lamp_entry() == {
        "kind": "robot_lamp", "intensity": 250000.0, "radius_m": 0.1, "above_base_m": 0.3, "normalize": False}
    for seed in range(30):                                            # never drawn
        assert "lamp" not in weather.draw(low, seed, "e", 0) and "exposure" not in weather.draw(low, seed, "e", 0)
    assert weather.draw(low, 3, "e", 0, {"lamp": "on"})["lamp"] == "on"
    assert {k: v for k, v in weather.draw(low, 3, "e", 0, {"lamp": "on"}).items() if k != "lamp"} == \
        weather.draw(low, 3, "e", 0)                                  # a choice changes no drawn value


def test_a_required_lamp_is_on_and_lamp_off_is_refused_naming_the_condition(catalogue):
    cat = weather.read_catalogue(catalogue)
    night = cat.conditions["night"]
    want = {"policy": "required", "state": "on", "from": "policy", "lamp": cat.robot_lamp}
    assert weather.lamp_for(night) == want == weather.lamp_for(night, "on")
    assert weather.make_rung(cat, "night").sha256 == weather.make_rung(cat, "night", {"lamp": "on"}).sha256
    with pytest.raises(weather.WeatherRefused, match="^refused: condition night requires the robot lamp .* and the run "
                                                     "asks lamp=off$"):
        weather.make_rung(cat, "night", {"lamp": "off"})
    weather.make_rung(cat, "low_sun", {"lamp": "off"})                # control: off where it is optional


@pytest.mark.parametrize("policy, ok", [("required", "required"), ("optional", "optional"),
                                        ("optional (on in rooms with no daylight)", "optional"),
                                        ("Optional", None), ("on", None), ("", None), (None, None), (True, None),
                                        ("optionally", None), ("optional-ish nonsense", None), ("optional(", None)])
def test_the_lamp_policy_is_required_or_begins_with_optional_and_any_other_is_refused(catalogue, policy, ok):
    _edit(catalogue, lambda d: d["conditions"]["low_sun"].update(robot_lamp=policy))
    if ok:
        assert weather.read_catalogue(catalogue).conditions["low_sun"].lamp_policy == ok
    else:
        _refused(catalogue, f"conditions.low_sun.robot_lamp {policy!r} is not a lamp policy")


def test_an_explicit_lamp_off_under_an_optional_lamp_is_the_rung_of_no_choice(catalogue, tmp_path):
    """One light, one identity: the rung's identity holds the lamp's state, never where it came from (the record
    keeps it); lamp=on is another rung."""
    cat = weather.read_catalogue(catalogue)
    none, off, on = (weather.make_rung(cat, "low_sun", g) for g in ({}, {"lamp": "off"}, {"lamp": "on"}))
    assert none.sha256 == off.sha256 != on.sha256
    assert (none.record()["robot_lamp"]["from"], off.record()["robot_lamp"]["from"]) == ("default", "run")
    assert weather.load_rung(weather.write_rung(off, tmp_path / "off.json")).document == off.document


@pytest.mark.parametrize("given, want", [(360.0, 0.0), (0.0, 0.0), (359.5, 359.5), (180.0, 180.0)])
def test_an_azimuth_of_360_is_recorded_and_authored_as_0(catalogue, given, want):
    cat = weather.read_catalogue(catalogue)
    rung = weather.make_rung(cat, "low_sun", {**LOW_SUN, "azimuth_deg": given})
    assert rung.values["azimuth_deg"] == want == rung.document["sun"]["azimuth_deg"]
    assert rung.sha256 == weather.make_rung(cat, "low_sun", {**LOW_SUN, "azimuth_deg": want}).sha256
    stage = _stage()
    weather.compose(stage, rung, OWN)
    assert stage.GetPrimAtPath("/World/Condition/low_sun").GetAttribute(weather.AZIMUTH_ATTR).Get() == want


# ------------------------------------------------------------------------------------------------- the exposure
def test_the_exposure_is_the_condition_s_own_by_default_and_the_comparable_mode_when_asked(catalogue):
    cat = weather.read_catalogue(catalogue)
    own = weather.make_rung(cat, "low_sun")
    comp = weather.make_rung(cat, "low_sun", {"exposure": "comparable"})
    assert own.document["exposure"] == {"source": "condition", "mode": "on",
                                        "settings": testing.MADE_EXPOSURE["settings"]}
    assert comp.document["exposure"] == {"source": "comparable", "mode": "off", "settings": testing.MADE_EXPOSURE[
        "comparable_across_conditions"]["settings"]}
    assert weather.exposure_settings(comp) == testing.MADE_EXPOSURE["comparable_across_conditions"]["settings"]
    assert len(weather.exposure_settings(comp)) == 6
    assert sorted(weather.exposure_read_keys(own)) == sorted(weather.EXPOSURE_READ_BACK)
    assert weather.exposure_read_keys(comp)[:6] == sorted(weather.exposure_settings(comp)) and set(
        weather.exposure_read_keys(comp)) == set(weather.exposure_settings(comp)) | set(weather.EXPOSURE_READ_BACK)
    read = {**weather.exposure_settings(comp), "/rtx/post/tonemap/whitepoint": (1.0, 1.0, 1.0)}    # carb: a tuple
    rec = weather.exposure_record(comp, read.get)
    assert rec["mode"] == "off" and rec["source"] == "comparable" and rec["not_as_set"] == []
    assert rec["read"]["/rtx/post/histogram/minEV"] == {"asked": None, "read": None}           # read back, never set
    dropped = weather.exposure_record(comp, {**read, "/rtx/post/tonemap/fNumber": 2.0}.get)
    assert dropped["not_as_set"] == ["/rtx/post/tonemap/fNumber"]
    assert own.sha256 != comp.sha256


@pytest.mark.parametrize("choice, mode, switch", [(None, "on", True), ("condition", "on", True),
                                                 ("comparable", "off", False)])
def test_each_exposure_mode_means_its_settings(catalogue, choice, mode, switch):
    """A mode is its catalogue settings: "on" the condition's own (the histogram on), "off" its
    comparable_across_conditions (the histogram off and the five tone-mapper values); every one is set and read back
    with the histogram's three."""
    cat = weather.read_catalogue(catalogue)
    rung = weather.make_rung(cat, "night", {} if choice is None else {"exposure": choice})
    want = cat.conditions["night"].exposure if mode == "on" else cat.conditions["night"].comparable
    assert rung.document["exposure"]["mode"] == mode and weather.exposure_settings(rung) == want["settings"]
    assert weather.exposure_settings(rung)["/rtx/post/histogram/enabled"] is switch
    rec = weather.exposure_record(rung, dict(want["settings"]).get)
    assert rec["mode"] == mode and rec["not_as_set"] == []
    assert set(rec["read"]) == set(want["settings"]) | set(weather.EXPOSURE_READ_BACK)
    assert all(rec["read"][k] == {"asked": v, "read": v} for k, v in want["settings"].items())


@pytest.mark.parametrize("change, why", [
    (lambda e: e["settings"].update({"/rtx/post/tonemap/exposureBias": 1.0}),
     "exposure.settings names ['/rtx/post/tonemap/exposureBias'], which are not render settings this reader sets"),
    (lambda e: e["comparable_across_conditions"]["settings"].update({"/rtx/post/aa/op": 1}),
     "comparable_across_conditions.settings names ['/rtx/post/aa/op']"),
    (lambda e: e["settings"].update({"/rtx/post/histogram/enabled": False}),
     "exposure: mode on has /rtx/post/histogram/enabled False, and the mode means True"),
    (lambda e: e["comparable_across_conditions"]["settings"].pop("/rtx/post/histogram/enabled"),
     "comparable_across_conditions: mode off has /rtx/post/histogram/enabled None"),
    (lambda e: e["comparable_across_conditions"].update(mode="on"),
     "comparable_across_conditions: mode on has /rtx/post/histogram/enabled False"),
    (lambda e: e["settings"].update({"/rtx/post/histogram/minEV": "50"}), "minEV is not true or false, a finite"),
    (lambda e: e.update(settings={}), "exposure.settings is not a non-empty object"),
    (lambda e: e["settings"].update({"/rtx/post/histogram/useExposureClamping": False}),
     "mode on with /rtx/post/histogram/useExposureClamping false is the unclamped auto exposure"),
])
def test_an_exposure_setting_off_the_allow_list_or_against_its_mode_is_refused(tmp_path, change, why):
    ex = json.loads(json.dumps(testing.MADE_EXPOSURE))
    weather.read_catalogue(testing.write_conditions_catalogue(tmp_path / "ok", exposure=ex))     # control
    change(ex)
    _refused(testing.write_conditions_catalogue(tmp_path / "bad", exposure=ex), why)


def test_exposure_settings_that_contradict_their_mode_are_refused(tmp_path):
    """Mode on with the clamp switched off is the unclamped auto exposure the release names as never to use: refused.
    Control: the clamp on, or not named (Kit's default, clamped), reads, and minEV is the catalogue's to set."""
    for name, change in (("clamped", {}), ("minev", {"/rtx/post/histogram/minEV": 0.001}),
                         ("unnamed", None)):
        ex = json.loads(json.dumps(testing.MADE_EXPOSURE))
        if change is None:
            ex["settings"].pop("/rtx/post/histogram/useExposureClamping")
        else:
            ex["settings"].update(change)
        weather.read_catalogue(testing.write_conditions_catalogue(tmp_path / name, exposure=ex))
    ex = json.loads(json.dumps(testing.MADE_EXPOSURE))
    ex["settings"]["/rtx/post/histogram/useExposureClamping"] = False
    _refused(testing.write_conditions_catalogue(tmp_path / "unclamped", exposure=ex),
             "conditions.clear_noon.exposure: mode on with /rtx/post/histogram/useExposureClamping false is the "
             "unclamped auto exposure, which the release names as a mode never to use")


def test_the_comparable_mode_must_be_off(tmp_path):
    ex = json.loads(json.dumps(testing.MADE_EXPOSURE))
    ex["comparable_across_conditions"]["mode"] = "on"
    ex["comparable_across_conditions"]["settings"]["/rtx/post/histogram/enabled"] = True
    _refused(testing.write_conditions_catalogue(tmp_path / "c", exposure=ex),
             "comparable_across_conditions.mode 'on' is not 'off'")


# ------------------------------------------------------------------------------------------------- the rung
def test_the_rung_holds_the_drawn_values_and_its_identity_is_its_content_not_its_location(catalogue, tmp_path):
    cat = weather.read_catalogue(catalogue)
    rung = weather.make_rung(cat, "low_sun", LOW_SUN)
    doc = rung.document
    assert doc["schema"] == "mapnav.weather/2"
    assert doc["values"] == LOW_SUN and doc["sky"]["id"] == "made_dusk" and doc["catalogue"]["sha256"] == cat.sha256
    assert doc["sun"]["intensity"] == pytest.approx(900.0 * _meinel(12.5) / _meinel(10.0) * 1.1, rel=1e-12)
    assert rung.record()["sun_intensity"] == doc["sun"]["intensity"] and rung.record()["sha256"] == rung.sha256
    assert rung.row_part == f"weather low_sun@{cat.sha256[:8]}"
    assert doc["robot_lamp"] == {"policy": "optional", "state": "off", "from": "default", "lamp": None}
    assert rung.lamp_entry() is None and rung.record()["robot_lamp"] == doc["robot_lamp"]
    on = weather.make_rung(cat, "low_sun", {**LOW_SUN, "lamp": "on"})
    comp = weather.make_rung(cat, "low_sun", {**LOW_SUN, "exposure": "comparable"})
    assert on.row_part == f"weather low_sun@{cat.sha256[:8]} lamp on"
    assert comp.row_part == f"weather low_sun@{cat.sha256[:8]} exposure comparable"
    assert weather.make_rung(cat, "night").row_part == f"weather night@{cat.sha256[:8]}"     # required: no part
    off = weather.make_rung(cat, "low_sun", {**LOW_SUN, "lamp": "off"})
    assert off.row_part == rung.row_part and off.sha256 == rung.sha256          # one light, one identity
    assert off.document["robot_lamp"]["from"] == "run" and off.record()["robot_lamp"]["from"] == "run"
    moved = testing.write_conditions_catalogue(tmp_path / "elsewhere")
    assert weather.make_rung(weather.read_catalogue(moved), "low_sun", LOW_SUN).sha256 == rung.sha256
    shas = {rung.sha256, weather.make_rung(cat, "low_sun", {**LOW_SUN, "azimuth_deg": 136.0}).sha256,
            weather.make_rung(cat, "low_sun", {**LOW_SUN, "sky": "made_dawn"}).sha256,
            weather.make_rung(cat, "clear_noon").sha256, weather.make_rung(cat, "night").sha256, on.sha256,
            comp.sha256, off.sha256}
    assert len(shas) == 7                       # the lamp's state is in the identity; where it came from is not
    for r in (rung, on, comp, off):
        path = weather.write_rung(r, tmp_path / "weather.json")
        assert weather.load_rung(path).sha256 == r.sha256 and weather.load_rung(path).document == r.document


def test_a_rung_file_the_catalogue_would_not_give_is_refused(catalogue, tmp_path):
    rung = weather.make_rung(weather.read_catalogue(catalogue), "low_sun", LOW_SUN)
    path = weather.write_rung(rung, tmp_path / "weather.json")
    weather.load_rung(path)                                             # control
    for change, why in [(lambda d: d["sun"].update(intensity=5000.0), "is not what its catalogue gives"),
                        (lambda d: d["values"].update(elevation_deg=40.0), "outside its range"),
                        (lambda d: d.update(extra=1), "has the field(s) ['extra']"),
                        (lambda d: d["catalogue"].update(sha256="2" * 64), "names the catalogue 222222222222"),
                        (lambda d: d["robot_lamp"].update(state="on", lamp=d["robot_lamp"]["lamp"]),
                         "is not what its catalogue gives"),
                        (lambda d: d["exposure"].update(mode="off"), "is not what its catalogue gives"),
                        (lambda d: d["exposure"]["settings"].update({"/rtx/post/histogram/minEV": 1.0}),
                         "is not what its catalogue gives"),
                        (lambda d: d.update(schema="mapnav.weather/1"), "is not mapnav.weather/2"),
                        (lambda d: d["robot_lamp"].pop("from"), "robot_lamp lacks the field(s) ['from']")]:
        doc = json.loads(path.read_text())
        change(doc)
        bad = tmp_path / "bad.json"
        bad.write_text(json.dumps(doc))
        with pytest.raises(weather.WeatherRefused, match=re.escape(why)):
            weather.load_rung(bad)
    (catalogue / HDRI / "made_dusk.png").write_bytes(b"other")           # the sky's file moved after the rung was made
    with pytest.raises(weather.WeatherRefused, match="hdri/made_dusk.png has sha256"):
        weather.load_rung(path)


# ------------------------------------------------------------------------------------------------- a real stage
def _stage(own=True, up="Z", mpu=1.0, world_moved=False):
    from pxr import Gf, Usd, UsdGeom, UsdLux
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, up)
    UsdGeom.SetStageMetersPerUnit(stage, mpu)
    world = UsdGeom.Xform.Define(stage, "/World")
    if world_moved:
        world.AddTranslateOp().Set(Gf.Vec3d(1.0, 0.0, 0.0))
    if own:
        UsdLux.DistantLight.Define(stage, "/World/Lighting/Sun").CreateIntensityAttr(6000.0)
        UsdLux.DomeLight.Define(stage, "/World/Lighting/Sky").CreateIntensityAttr(4800.0)
    UsdLux.SphereLight.Define(stage, "/World/stair_lamp").CreateIntensityAttr(100.0)    # a building's lamp
    return stage


OWN = ("/World/Lighting/Sun", "/World/Lighting/Sky")
AREA_C = {"mapnav_scene": {"scene": "carla:area_C"}}         # a prepared area C manifest's scene: its source declares OWN


def _sun_to(stage, path):
    """(elevation above the XY plane, azimuth counter-clockwise from +X) of the direction TO the composed sun: its
    world transform's local +Z (a distant light shines along its local -Z)."""
    from pxr import Gf, Usd, UsdGeom
    import math
    d = UsdGeom.Xformable(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(
        Usd.TimeCode.Default()).TransformDir(Gf.Vec3d(0, 0, 1)).GetNormalized()
    return math.degrees(math.asin(d[2])), math.degrees(math.atan2(d[1], d[0])) % 360.0


def test_low_sun_composes_in_the_session_layer_with_the_drawn_values_and_the_scene_s_sky_and_sun_off(catalogue):
    from pxr import Gf, Usd, UsdGeom, UsdLux
    rung = weather.make_rung(weather.read_catalogue(catalogue), "low_sun", {**LOW_SUN, "lamp": "on"})
    stage = _stage()
    root_before = stage.GetRootLayer().ExportToString()
    got = weather.compose(stage, rung, OWN)
    session = stage.GetSessionLayer()
    assert list(session.subLayerPaths) == [rung.document["layer"]["file"]]           # a session sublayer
    assert list(stage.GetRootLayer().subLayerPaths) == []
    assert stage.GetRootLayer().ExportToString() == root_before                     # the stage's own layer unchanged
    base = "/World/Condition/low_sun"
    cond, sun, sky = (stage.GetPrimAtPath(p) for p in (base, base + "/sun", base + "/sky"))
    assert cond.GetAttribute(weather.AZIMUTH_ATTR).Get() == 135.0
    assert sun.GetAttribute(weather.ELEVATION_ATTR).Get() == 12.5
    assert UsdLux.DistantLight(sun).GetIntensityAttr().Get() == pytest.approx(rung.document["sun"]["intensity"])
    assert cond.GetVariantSets().GetVariantSet("sky").GetVariantSelection() == "made_dusk"
    assert UsdLux.DomeLight(sky).GetIntensityAttr().Get() == 420.0                   # the dusk variant's
    for path, attr in ((base, weather.AZIMUTH_ATTR), (base + "/sun", weather.ELEVATION_ATTR),
                       (base + "/sun", "inputs:intensity")):
        assert session.GetAttributeAtPath(f"{path}.{attr}") is not None, (path, attr)   # session opinions
    assert session.GetPrimAtPath(base).variantSelections["sky"] == "made_dusk"
    assert _sun_to(stage, base + "/sun") == pytest.approx((12.5, 135.0), abs=1e-9)    # where the record says
    assert [stage.GetPrimAtPath(p).IsActive() for p in OWN] == [False, False]
    assert stage.GetPrimAtPath("/World/stair_lamp").IsActive()                       # the building's lamp stays
    assert stage.GetRootLayer().GetPrimAtPath(OWN[0]).active is True                 # switched in the session only
    assert got["own_sky_lights_inactive"] == list(OWN) and got["prims"]["sun"] == base + "/sun"
    lamp = UsdLux.SphereLight(stage.GetPrimAtPath(got["lamp_prim"]))
    assert lamp.GetIntensityAttr().Get() == 250000.0 and lamp.GetNormalizeAttr().Get() is False
    [(op, above)] = got["follow"]
    assert above == 0.3 and run_lights.place_lamp(stage, op, (1.0, 2.0, 0.4), above) == [1.0, 2.0, pytest.approx(0.7)]
    assert stage.GetRootLayer().ExportToString() == root_before


def test_a_lamp_off_authors_no_lamp_and_a_required_one_is_authored(catalogue):
    from pxr import UsdLux
    cat = weather.read_catalogue(catalogue)
    got = weather.compose(_stage(), weather.make_rung(cat, "low_sun", LOW_SUN), OWN)
    assert got["lamp_prim"] is None and got["follow"] == []
    stage = _stage()
    got = weather.compose(stage, weather.make_rung(cat, "night"), OWN)
    assert UsdLux.SphereLight(stage.GetPrimAtPath(got["lamp_prim"])).GetIntensityAttr().Get() == 250000.0


@pytest.mark.parametrize("name, has_sky, has_sun", [("overcast", True, False), ("night", False, False),
                                                    ("clear_noon", True, True)])
def test_every_condition_composes_with_the_prims_it_has(catalogue, name, has_sky, has_sun):
    from pxr import UsdLux
    rung = weather.make_rung(weather.read_catalogue(catalogue), name)
    stage = _stage()
    got = weather.compose(stage, rung, OWN)
    base = f"/World/Condition/{name}"
    assert stage.GetPrimAtPath(base).IsValid()
    assert stage.GetPrimAtPath(base + "/sky").IsValid() is has_sky and stage.GetPrimAtPath(base + "/sun").IsValid() \
        is has_sun
    assert ("sky" in got["prims"]) is has_sky and ("sun" in got["prims"]) is has_sun
    assert [stage.GetPrimAtPath(p).IsActive() for p in OWN] == [False, False]
    if name == "night":                       # no sky, no sun: the stage's own lamps and the robot lamp light it
        lights = {str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdLux.LightAPI)}
        assert lights == {"/World/stair_lamp", run_lights.prim_path("robot_lamp")}


def test_a_stage_that_has_a_prim_at_the_condition_root_is_refused_and_nothing_is_composed(catalogue):
    from pxr import UsdGeom
    rung = weather.make_rung(weather.read_catalogue(catalogue), "night")
    stage = _stage()
    UsdGeom.Scope.Define(stage, "/World/Condition")
    with pytest.raises(weather.WeatherRefused, match="already has a prim at /World/Condition"):
        weather.compose(stage, rung, OWN)
    assert list(stage.GetSessionLayer().subLayerPaths) == [] and stage.GetPrimAtPath(OWN[0]).IsActive()
    weather.compose(_stage(), rung, OWN)                                # control: the same rung on a clean stage


@pytest.mark.parametrize("kwargs, why", [({"up": "Y"}, "the stage's up axis is Y"),
                                         ({"mpu": 0.01}, "the stage has 0.01 metres per unit"),
                                         ({"world_moved": True}, "/World transform is not the identity")])
def test_a_stage_in_another_frame_is_refused(catalogue, kwargs, why):
    rung = weather.make_rung(weather.read_catalogue(catalogue), "low_sun")
    with pytest.raises(weather.WeatherRefused, match=why):
        weather.compose(_stage(**kwargs), rung, OWN)


def test_a_scene_s_own_sky_or_sun_undeclared_or_not_a_light_is_refused(catalogue):
    from pxr import UsdGeom
    rung = weather.make_rung(weather.read_catalogue(catalogue), "low_sun")
    with pytest.raises(weather.WeatherRefused, match=r"own sky or sun light\(s\) \['/World/Lighting/Sun', "
                                                     r"'/World/Lighting/Sky'\] that its scene source does not declare"):
        weather.compose(_stage(), rung, ())
    with pytest.raises(weather.WeatherRefused, match="/World/Lighting/Sky'] that its scene source"):
        weather.compose(_stage(), rung, OWN[:1])
    stage = _stage(own=False)
    UsdGeom.Xform.Define(stage, "/World/Lighting/Sun")
    with pytest.raises(weather.WeatherRefused, match="own sky or sun /World/Lighting/Sun .* is not a light"):
        weather.compose(stage, rung, OWN[:1])
    with pytest.raises(weather.WeatherRefused, match="/World/Lighting/Sky .* is not a light"):
        weather.compose(_stage(own=False), rung, OWN[1:])
    assert weather.compose(_stage(own=False), rung, ())["own_sky_lights_inactive"] == []    # a BIM floor: none


def test_a_layer_that_does_not_hold_what_the_catalogue_says_is_refused(catalogue, tmp_path):
    from pxr import Sdf
    cat = weather.read_catalogue(catalogue)
    rung = weather.make_rung(cat, "low_sun", LOW_SUN)
    doc = json.loads(json.dumps(rung.document))
    doc["sky"]["dome_intensity"] = 999.0                    # a rung that claims another dome intensity
    with pytest.raises(weather.WeatherRefused, match="gives the sky made_dusk the dome intensity 420"):
        weather.compose(_stage(), weather.WeatherRung(doc), OWN)
    doc = json.loads(json.dumps(rung.document))
    doc["sky"]["file"] = str(catalogue / HDRI / "made_dawn.png")         # the variant's picture is another file
    with pytest.raises(weather.WeatherRefused, match="textures the sky made_dusk with .*made_dusk.png, not"):
        weather.compose(_stage(), weather.WeatherRung(doc), OWN)
    night = weather.make_rung(cat, "night").document
    doc = {**json.loads(json.dumps(rung.document)), "layer": night["layer"]}     # the night layer for low_sun
    with pytest.raises(weather.WeatherRefused, match=re.escape("defines under /World/Condition ['night'] (or "
                                                               "properties on it), not the condition's Xform low_sun")):
        weather.compose(_stage(), weather.WeatherRung(doc), OWN)
    extra = Sdf.Layer.FindOrOpen(rung.document["layer"]["file"])
    copy = tmp_path / "extra.usda"
    extra.Export(str(copy))
    layer = Sdf.Layer.FindOrOpen(str(copy))
    Sdf.CreatePrimInLayer(layer, "/World/Fog")
    layer.Save()
    doc = {**json.loads(json.dumps(rung.document)), "layer": {"file": str(copy), "sha256": "x"}}
    with pytest.raises(weather.WeatherRefused, match="defines more than /World/Condition"):
        weather.compose(_stage(), weather.WeatherRung(doc), OWN)


# ------------------------------------------------------------------------------------------------- the backend
@pytest.fixture
def composed(isaac_modules, monkeypatch):
    """``weather.compose`` stood in (pxr is a stand-in under ``isaac_modules``): each call an event of the stand-in
    ("compose_weather") and a row of what it was asked; its lamp's moves rows ("lamp", where)."""
    calls = []

    class Op:
        def Set(self, value):
            calls.append(("lamp", value))

    def fake(stage, rung, own):
        isaac_modules.events.append("compose_weather")
        calls.append((rung.condition, tuple(own)))
        return {"layer": rung.document["layer"]["file"], "layer_in": "session", "prims": {"condition": "/c"},
                "own_sky_lights_inactive": list(own), "lamp_prim": "/World/MapnavRunLights/robot_lamp",
                "follow": [(Op(), 0.3)]}
    monkeypatch.setattr(weather, "compose", fake)
    return calls


# The Go2's construction on a manifest without run lights or weather (test_run_lights.py's BASE_EVENTS).
BASE_EVENTS = [
    "hash_policy", "start_app", "physics_setting /physics/collisionApproximateCylinders", "open_stage",
    "material /World/PhysicsMaterials/default", "render_setting",
    "render_setting", "root /World/Go2Root", "resolve_asset", "define_prim /World/Go2Root/go2", "reference",
    "material /World/PhysicsMaterials/go2", "camera", "simulation", "initialize_physics", "play", "articulation",
    "articulation.initialize", "load_policy"]


def _manifest(stand, tmp_path, **extra):
    path = tmp_path / "wx_manifest.json"
    path.write_text(json.dumps({**json.loads(stand.manifest.read_text()), **extra}))
    return str(path)


def test_the_go2_composes_the_weather_after_the_stage_opens_and_before_the_first_render(catalogue, isaac_modules,
                                                                                        composed, tmp_path):
    import numpy as np
    stand = isaac_modules
    rung = weather.make_rung(weather.read_catalogue(catalogue), "low_sun", LOW_SUN)
    be = IsaacGo2Backend(area_manifest=_manifest(stand, tmp_path, **AREA_C), cameras=[CameraConfig()], weather=rung)
    at = BASE_EVENTS.index("root /World/Go2Root")              # after the harness's and the scene's render settings
    exposure = ["render_setting"] * len(testing.MADE_EXPOSURE["settings"])
    assert stand.events == [*BASE_EVENTS[:at], "compose_weather", *exposure, *BASE_EVENTS[at:]]
    assert composed[0] == ("low_sun", OWN) and stand.renders == 0
    d = be.describe()["weather"]
    assert d["condition"] == "low_sun" and d["values"] == LOW_SUN and d["sha256"] == rung.sha256
    assert d["composed"]["own_sky_lights_inactive"] == list(OWN) and "follow" not in d["composed"]
    ex = d["exposure_read_back"]
    assert ex["mode"] == "on" and ex["source"] == "condition" and ex["not_as_set"] == []
    assert ex["read"]["/rtx/post/histogram/minEV"] == {"asked": 50.0, "read": 50.0}
    assert sorted(ex["read"]) == sorted(weather.EXPOSURE_READ_BACK)
    assert be.loaded_identity()["weather_sha256"] == rung.sha256
    read = be.read_render_settings()
    assert read["/rtx/post/histogram/useExposureClamping"] == {"asked": True, "read": True}
    camera = next(iter(be._cams))
    stand.articulations[0].position = np.array((1.0, 2.0, 0.4))
    be.render_many([camera])
    assert composed[-1] == ("lamp", (1.0, 2.0, pytest.approx(0.7)))                    # the lamp follows the base


def test_a_setting_that_does_not_read_back_as_set_is_reported_not_ignored(catalogue, isaac_modules, composed):
    stand = isaac_modules
    rung = weather.make_rung(weather.read_catalogue(catalogue), "night")
    put = sys.modules["carb"].settings.get_settings.return_value.set
    real = put.side_effect
    put.side_effect = lambda key, value: real(key, 1.0 if key.endswith("minEV") else value)    # the session drops it
    be = IsaacGo2Backend(area_manifest=str(stand.manifest), weather=rung)
    ex = be.describe()["weather"]["exposure_read_back"]
    assert ex["not_as_set"] == ["/rtx/post/histogram/minEV"]
    assert ex["read"]["/rtx/post/histogram/minEV"] == {"asked": 50.0, "read": 1.0}


def test_the_backend_refuses_before_the_app_starts(catalogue, isaac_modules, composed, tmp_path, monkeypatch):
    stand = isaac_modules
    rung = weather.make_rung(weather.read_catalogue(catalogue), "night")
    with pytest.raises(weather.WeatherRefused, match="names run_lights and the run a weather condition"):
        IsaacGo2Backend(area_manifest=_manifest(stand, tmp_path, run_lights=[{"kind": "dome", "intensity": 1.0}]),
                        weather=rung)
    from mapnav_eval.scenes import carla
    monkeypatch.setitem(carla.OWN_SKY_LIGHTS, "area_C", ("World/Lighting/Sun",))
    with pytest.raises(weather.WeatherRefused, match="not distinct absolute prim paths"):
        IsaacGo2Backend(area_manifest=_manifest(stand, tmp_path, **AREA_C), weather=rung)
    assert stand.events == ["hash_policy", "hash_policy"] and composed == []         # nothing started


def test_without_a_weather_rung_nothing_is_composed_and_the_record_is_the_base_s(isaac_modules, composed, tmp_path):
    stand = isaac_modules
    be = IsaacGo2Backend(area_manifest=_manifest(stand, tmp_path, **AREA_C), cameras=[CameraConfig()])
    assert stand.events == BASE_EVENTS and composed == []
    assert "weather" not in be.describe() and "weather_sha256" not in be.loaded_identity()
    plain = IsaacGo2Backend(area_manifest=str(stand.manifest), cameras=[CameraConfig()])
    assert set(be.describe()) == set(plain.describe())


def test_the_body_without_a_robot_takes_the_weather_through_its_builder(catalogue, isaac_modules, composed):
    from mapnav_eval.sim import bodies
    stand = isaac_modules
    rung = weather.make_rung(weather.read_catalogue(catalogue), "overcast")
    request = bodies.BodyRequest(backend="isaac", sim_config=SimConfig(), area_manifest=str(stand.manifest),
                                 config=bodies.load_body_config(bodies.get("capsule"), None), weather=rung)
    be = bodies.build(bodies.get("capsule"), request)
    assert be.describe()["weather"]["sha256"] == rung.sha256 and composed[0][0] == "overcast"
    from mapnav_eval.sim.server import weather_not_composed
    assert weather_not_composed(be, rung, "capsule") is None
    plain = IsaacCarrierBackend(carrier=load_config(DEFAULT_CONFIG)["params"], area_manifest=str(stand.manifest))
    assert "the weather None, not the rung's" in weather_not_composed(plain, rung, "my_body")
    assert bodies.weather_kwargs(bodies.BodyRequest(backend="isaac", sim_config=SimConfig())) == {}


# ------------------------------------------------------------------------------------------------- the identity
def _config():
    return SimConfig.from_dict({"rig": small_rig_document(), "executor": {"safety_enabled": False},
                                "odom_noise": {"enabled": False}})


def test_the_weather_is_in_the_run_rules_only_under_a_rung_and_pairing_keeps_conditions_apart(
        catalogue, catalogue_copy, isaac_modules, composed):
    from mapnav_eval.score.pairing import like_key
    stand = isaac_modules
    cat = weather.read_catalogue(catalogue)
    moved = weather.read_catalogue(catalogue_copy)

    def rules(rung=None):
        be = IsaacGo2Backend(area_manifest=str(stand.manifest), **({} if rung is None else {"weather": rung}))
        return BackendSim(be, _config(), runs_root=None)._run_rules()
    plain = rules()
    rung = weather.make_rung(cat, "low_sun", LOW_SUN)          # what the eval truth of a run under it carries
    truth = BackendSim(IsaacGo2Backend(area_manifest=str(stand.manifest), weather=rung), _config(),
                       runs_root=None)._eval_truth()
    assert truth["run_rules"]["weather_sha256"] == rung.sha256 == truth["loaded_identity"]["weather_sha256"]
    assert truth["backend"]["weather"]["values"] == LOW_SUN and truth["backend"]["weather"]["sha256"] == rung.sha256
    low = rules(weather.make_rung(cat, "low_sun", LOW_SUN))
    assert "weather_sha256" not in plain and low == {**plain,
                                                     "weather_sha256": weather.make_rung(cat, "low_sun", LOW_SUN).sha256}
    other = {"night": rules(weather.make_rung(cat, "night")),
             "low_sun drawn otherwise": rules(weather.make_rung(cat, "low_sun", {**LOW_SUN, "elevation_deg": 7.0}))}

    def key(r):
        return like_key({"params": {"run_rules": r, "scene": {"stage_sha256": "s" * 64, "backend": "isaac_go2"}}})
    keys = [key(r) for r in (plain, low, *other.values())]
    assert all(keys[i] != keys[j] for i in range(len(keys)) for j in range(i + 1, len(keys)))
    assert key(low) == key(rules(weather.make_rung(moved, "low_sun", LOW_SUN)))   # two arms of one draw: one key


# ------------------------------------------------------------------------------------------------- the server
def test_the_server_refuses_a_weather_rung_on_the_cpu_world_and_a_rung_file_it_cannot_read(catalogue, tmp_path,
                                                                                           capsys):
    from mapnav_eval.sim import server
    rung = weather.write_rung(weather.make_rung(weather.read_catalogue(catalogue), "night"), tmp_path / "w.json")
    with pytest.raises(SystemExit):
        server.main(["--socket", str(tmp_path / "s"), "--backend", "kinematic", "--weather", str(rung)])
    assert "a weather condition is composed on an Isaac stage, and the kinematic backend has none" in \
        capsys.readouterr().err
    assert server.OPTION_KINDS["--weather"] == "run_file"
    bad = tmp_path / "bad.json"
    bad.write_text("{}")
    with pytest.raises(SystemExit):
        server.main(["--socket", str(tmp_path / "s"), "--backend", "isaac51", "--weather", str(bad)])
    assert "refused: --weather" in capsys.readouterr().err


def _server_args(tmp_path, rung_path, purpose):
    """A server's arguments up to the weather check, with a run config of ``purpose`` (its out-of-area frame and eval
    folder for a comparison), and a --body-config that does not exist: a rung that passes is refused next by it,
    before any backend or GPU lock."""
    from eval_support import CAPS, area_frame_file
    from mapnav_eval.run_config import RunConfig
    frame, rule = area_frame_file(tmp_path)
    rc = tmp_path / f"rc_{purpose}.json"
    rc.write_text(json.dumps(RunConfig(**CAPS, method="x", area_rule_sha256=rule, purpose=purpose).to_dict()))
    (tmp_path / "eval").mkdir(exist_ok=True)
    return ["--socket", str(tmp_path / "s"), "--backend", "isaac51", "--weather", str(rung_path), "--run-config",
            str(rc), "--area-frame", frame, "--eval-dir", str(tmp_path / "eval"),
            "--body-config", str(tmp_path / "no_body_config.json")]


def test_the_server_refuses_a_comparison_run_s_rung_from_an_unpinned_catalogue(catalogue, tmp_path, capsys,
                                                                               monkeypatch):
    """The server reads the repository's pin (data/bim/conditions.json, as it reads data/bim's stage pins): a
    comparison run's rung from a catalogue it does not pin is refused, its whole sha256 compared (a pin that shares the
    first and last 8 characters is no pin); pinned, and on a diagnostic run, the rung passes to the next check."""
    from mapnav_eval.sim import server
    cat = weather.read_catalogue(catalogue)
    path = weather.write_rung(weather.make_rung(cat, "night"), tmp_path / "w.json")

    def run(purpose):
        with pytest.raises(SystemExit):
            server.main(_server_args(tmp_path, path, purpose))
        return capsys.readouterr().err
    assert cat.sha256 not in weather.pinned_catalogues(__import__("mapnav_eval.paths").paths.REPO)   # the real pin
    err = run("comparison")
    assert f"refused: --weather {path}: the conditions catalogue at {cat.folder} has sha256 {cat.sha256}, which " \
        "data/bim/conditions.json does not pin" in err
    near = cat.sha256[:8] + "".join("0" if c != "0" else "1" for c in cat.sha256[8:-8]) + cat.sha256[-8:]
    monkeypatch.setattr(weather, "pinned_catalogues", lambda repo: {near: "near"})
    assert "does not pin" in run("comparison")
    for err in (run("diagnostic"),):                                  # diagnostic: any catalogue
        assert "does not pin" not in err and "--body-config" in err, err
    monkeypatch.setattr(weather, "pinned_catalogues", lambda repo: {cat.sha256: "made"})
    err = run("comparison")                                          # control: pinned, the next check refuses
    assert "does not pin" not in err and "--body-config" in err, err


# ------------------------------------------------------------------------------------------------- the probe's path
def test_the_probe_composes_the_rung_it_is_given_and_reports_it(catalogue, tmp_path, monkeypatch):
    """``probe.py --weather FILE``: the rung read back from its file and given to the backend, its record in the
    report; a rung file the catalogue would not give stops the probe before the backend starts."""
    from mapnav_eval.scenes import probe
    from mapnav_eval.sim.isaac import backend as isaac_backend
    from test_run_lights import _ProbeBackend
    built = []

    class Probe(_ProbeBackend):
        def __init__(self, *a, **k):
            built.append(k.get("weather"))
            super().__init__(*a, **k)
    monkeypatch.setattr(isaac_backend, "IsaacGo2Backend", Probe)
    rung = weather.make_rung(weather.read_catalogue(catalogue), "low_sun", LOW_SUN)
    path = weather.write_rung(rung, tmp_path / "weather.json")
    man = tmp_path / "manifest.json"
    man.write_text(json.dumps({"isaac_stage": "stage.usda"}))
    probe.main([str(man), str(tmp_path / "out"), "--start=0,0,0,0", "--walk", "0.5", f"--weather={path}"])
    rep = json.loads((tmp_path / "out" / "probe.json").read_text())
    assert built[0].sha256 == rung.sha256 and rep["weather"] == rung.record()
    doc = json.loads(path.read_text())
    doc["values"]["azimuth_deg"] = 10.0
    path.write_text(json.dumps(doc))
    with pytest.raises(weather.WeatherRefused, match="is not what its catalogue gives"):
        probe.main([str(man), str(tmp_path / "out2"), "--start=0,0,0,0", f"--weather={path}"])
    assert len(built) == 1


# ------------------------------------------------------------------------------------------------- review fixes
@pytest.mark.parametrize("pose", [{"elevation_deg": 6.0, "azimuth_deg": 0.0}, {"elevation_deg": 12.5, "azimuth_deg": 90.0},
                                  {"elevation_deg": 18.0, "azimuth_deg": 200.0},
                                  {"elevation_deg": 9.75, "azimuth_deg": 359.5}])
def test_the_maintainer_s_op_stacks_point_the_sun_where_the_record_says(catalogue, pose):
    """The made layers carry the maintainer's stacks (``testing.write_condition_layer``): the sun ``[rotateZ:to_x = -90,
    rotateX:elevation, rotateX:horizon = -90]`` under the pivot ``[rotateZ:sun_azimuth]``. Composed at four poses (one
    with an azimuth above 180), the direction to the sun is the drawn one to well under 0.1 degree."""
    rung = weather.make_rung(weather.read_catalogue(catalogue), "low_sun", {**LOW_SUN, **pose})
    stage = _stage()
    weather.compose(stage, rung, OWN)
    e, a = _sun_to(stage, "/World/Condition/low_sun/sun")
    assert e == pytest.approx(pose["elevation_deg"], abs=1e-6)
    assert min(abs(a - pose["azimuth_deg"]), 360 - abs(a - pose["azimuth_deg"])) < 1e-6
    assert weather.sun_direction_problem(stage, "/World/Condition/low_sun/sun", **pose) is None


def test_a_layer_without_the_two_fixed_ops_points_elsewhere_and_is_refused(tmp_path):
    """Without ``to_x`` and ``horizon`` the two value ops give elevation 90 - e and azimuth a - 90: refused, in one
    sentence that gives both directions. Nothing corrects it."""
    folder = testing.write_conditions_catalogue(tmp_path / "bare", fixed_sun_ops=False)
    rung = weather.make_rung(weather.read_catalogue(folder), "low_sun", LOW_SUN)
    with pytest.raises(weather.WeatherRefused) as err:
        weather.compose(_stage(), rung, OWN)
    words = str(err.value)
    assert "points the sun to elevation 77.500 and azimuth 45.000 degrees, and the rung records elevation 12.500 and " \
        "azimuth 135.000" in words and "\n" not in words


def test_composing_authors_only_the_value_attributes_never_an_op_order_or_a_fixed_op(catalogue):
    rung = weather.make_rung(weather.read_catalogue(catalogue), "low_sun", LOW_SUN)
    stage = _stage()
    weather.compose(stage, rung, OWN)
    session = stage.GetSessionLayer()
    authored = []
    session.Traverse("/World/Condition", lambda path: authored.append(str(path)) if path.IsPropertyPath() else None)
    assert sorted(a.rsplit(".", 1)[1] for a in authored) == ["inputs:intensity", "xformOp:rotateX:elevation",
                                                             "xformOp:rotateZ:sun_azimuth"]
    assert not any("xformOpOrder" in a or "to_x" in a or "horizon" in a for a in authored)


def test_a_reversed_range_says_so(catalogue):
    _edit(catalogue, lambda d: d["conditions"]["low_sun"]["sun"]["strength"].update(range=[1.2, 0.8]))
    _refused(catalogue, "sun.strength: the range is reversed ([1.2, 0.8]")


def test_a_layer_that_authors_more_than_the_condition_is_refused(catalogue, tmp_path):
    from pxr import Sdf
    rung = weather.make_rung(weather.read_catalogue(catalogue), "low_sun", LOW_SUN)
    weather.compose(_stage(), rung, OWN)                                # control: the made layer composes

    def variant(change, why):
        copy = tmp_path / f"v{len(list(tmp_path.glob('v*.usda')))}.usda"
        Sdf.Layer.FindOrOpen(rung.document["layer"]["file"]).Export(str(copy))
        layer = Sdf.Layer.FindOrOpen(str(copy))
        change(layer)
        layer.Save()
        doc = {**json.loads(json.dumps(rung.document)), "layer": {"file": str(copy), "sha256": "x"}}
        with pytest.raises(weather.WeatherRefused, match=re.escape(why)):
            weather.compose(_stage(), weather.WeatherRung(doc), OWN)
    variant(lambda l: Sdf.AttributeSpec(l.GetPrimAtPath("/World"), "fog", Sdf.ValueTypeNames.Float),
            "authors properties on over World: ['fog']")
    variant(lambda l: Sdf.CreatePrimInLayer(l, "/World/Condition/other"), "defines under /World/Condition ['low_sun', "
                                                                         "'other']")
    variant(lambda l: Sdf.CreatePrimInLayer(l, "/World/Condition/low_sun/mist"),
            "defines under /World/Condition/low_sun ['mist'], beyond its sky dome and sun")

    def in_variant(l):
        v = l.GetPrimAtPath("/World/Condition/low_sun").variantSets["sky"].variants["made_dawn"]
        Sdf.PrimSpec(v.primSpec, "fog_card", Sdf.SpecifierDef)
    variant(in_variant, "defines under /World/Condition/low_sun ['fog_card']")


def test_a_stage_with_the_run_lights_root_is_refused_in_one_sentence_before_anything_is_composed(catalogue):
    from pxr import UsdGeom
    stage = _stage()
    UsdGeom.Xform.Define(stage, run_lights.ROOT)
    rung = weather.make_rung(weather.read_catalogue(catalogue), "night")
    with pytest.raises(weather.WeatherRefused, match="^refused: weather night: the stage already has a prim at "
                                                     "/World/MapnavRunLights"):
        weather.compose(stage, rung, OWN)
    assert list(stage.GetSessionLayer().subLayerPaths) == []


def test_the_scene_source_declares_area_c_s_own_sky_and_sun_in_code_and_nothing_for_another(tmp_path):
    from mapnav_eval import scenes
    assert scenes.own_sky_lights(AREA_C) == OWN == weather.scene_own_sky_lights(AREA_C)
    assert scenes.own_sky_lights({"mapnav_scene": {"scene": "carla:area_A"}}) == ()
    assert scenes.own_sky_lights({"isaac_stage": "x.usda"}) == ()                     # a hand-made manifest: none
    assert scenes.own_sky_lights({"mapnav_scene": {"scene": "bim:lake@t02"}}) == ()
    rung = weather.make_rung(weather.read_catalogue(testing.write_conditions_catalogue(tmp_path / "c")), "night")
    with pytest.raises(weather.WeatherRefused, match="does not declare as its own sky and sun"):
        weather.compose(_stage(), rung, weather.scene_own_sky_lights({"mapnav_scene": {"scene": "carla:area_A"}}))
