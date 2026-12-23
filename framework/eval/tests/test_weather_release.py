"""The weather reader on the REAL BIM-USD v0.2.2 conditions (round 3 T21), without Isaac or a GPU: opt-in, skipped unless
``MAPNAV_CONDITIONS_ROOT`` names the release's ROOT (the folder holding ``CONDITIONS.json`` and ``r3/``: the downloaded
``ladder_release/v02p2`` folder, or an install root with it overlaid). usd-core's pxr only, in memory; no render.

It checks: the folder's 21 payload files are the ones the repository pins (``data/bim/conditions.json``); the
catalogue reads; the informative table agrees with the formula within the release's bound; each condition's layer has
the release's shape and its variants set the catalogue's dome and sun; each condition composes on a made stage
(``/World``, Z up, metres) with every allowed sky and the sun at its ranges' ends and middle, the sun pointing where
the rung says; the lamp and the comparable exposure; and nothing is written into the folder (every file hashed before
and after)."""
import hashlib
import itertools
import json
import os
from pathlib import Path

import pytest

from mapnav_eval.sim import weather

ROOT_ENV = "MAPNAV_CONDITIONS_ROOT"
ROOT = os.environ.get(ROOT_ENV)
PIN = Path(__file__).resolve().parents[3] / "data" / "bim" / "conditions.json"
TABLE_BOUND = 0.11                     # the release's README: the 75 table rows are within 0.1077 of the formula

pytestmark = pytest.mark.skipif(not ROOT or not (Path(ROOT) / weather.CATALOGUE_FILE).is_file(),
                                reason=f"opt-in: set {ROOT_ENV} to the BIM-USD v0.2.2 conditions ROOT")


def _sha(path: Path) -> str:
    return weather.sha256_file(path)


def _tree(root: Path) -> dict:
    """{relative path: (size, sha256)} of every file under ``root``."""
    return {p.relative_to(root).as_posix(): (p.stat().st_size, _sha(p)) for p in sorted(root.rglob("*")) if p.is_file()}


@pytest.fixture(scope="module")
def root():
    return Path(ROOT).resolve()


@pytest.fixture(scope="module")
def before(root):
    return _tree(root)


@pytest.fixture(scope="module")
def release():
    [rel] = json.loads(PIN.read_text())["releases"]
    return rel


@pytest.fixture(scope="module")
def catalogue(root, before):
    return weather.read_catalogue(root)


def test_the_folder_holds_the_21_payload_files_the_repository_pins(root, before, release):
    assert release["payload_count"] == len(release["payload"]) == 21
    assert {p: before[p][1] for p in release["payload"]} == release["payload"]
    assert release["payload"]["CONDITIONS.json"] == release["catalogue_sha256"]
    print(f"\n[release] 21 payload files, {sum(before[p][0] for p in release['payload'])} bytes, as pinned")


def test_the_release_s_catalogue_reads_and_is_the_pinned_one(catalogue, release):
    assert catalogue.sha256 == release["catalogue_sha256"]
    assert sorted(catalogue.conditions) == ["clear_noon", "low_sun", "misty", "night", "overcast"]
    assert catalogue.robot_lamp == {"intensity": 250000.0, "radius_m": 0.1, "normalize": False, "above_base_m": 0.3}
    assert {n: c.lamp_policy for n, c in catalogue.conditions.items()} == {
        "clear_noon": "optional", "low_sun": "optional", "misty": "optional", "overcast": "optional",
        "night": "required"}
    assert all(c.comparable["mode"] == "off" and len(c.comparable["settings"]) == 6 for c in catalogue.conditions.values())


def test_the_formula_agrees_with_every_table_point_within_the_release_s_bound(catalogue):
    rows, worst = 0, 0.0
    for cond in catalogue.conditions.values():
        for sky in cond.skies.values():
            if cond.sun is None:
                assert sky.table is None and sky.sun_at_default is None
                continue
            for e, intensity in sky.table:
                got = weather.sun_intensity(sky.sun_at_default, cond.sun.elevation.default, e, 1.0)
                worst = max(worst, abs(got - intensity))
                rows += 1
    print(f"\n[release] {rows} table rows, the formula within {worst:.4f} of each (bound {TABLE_BOUND})")
    assert rows == 75 and worst <= TABLE_BOUND


def _stage():
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.Xform.Define(stage, "/World")
    return stage


@pytest.mark.parametrize("name", ["clear_noon", "low_sun", "misty", "overcast", "night"])
def test_each_condition_has_the_release_s_shape_and_composes_with_every_sky_at_its_ranges_ends_and_middle(catalogue,
                                                                                                         name):
    from pxr import Sdf, Usd, UsdLux
    cond = catalogue.conditions[name]
    layer = Sdf.Layer.FindOrOpen(cond.layer)
    assert weather.layer_shape_problem(layer, name) is None and not layer.dirty
    alone = Usd.Stage.Open(layer)                      # the layer alone: what each variant sets
    pivot = alone.GetPrimAtPath(weather.condition_path(name))
    for sid, sky in cond.skies.items():
        with Usd.EditContext(alone, alone.GetSessionLayer()):             # the release's layer stays as read
            pivot.GetVariantSets().GetVariantSet(weather.SKY_VARIANT_SET).SetVariantSelection(sid)
        dome = UsdLux.DomeLight(alone.GetPrimAtPath(weather.condition_path(name) + "/sky"))
        assert float(dome.GetIntensityAttr().Get()) == pytest.approx(sky.dome_intensity, rel=1e-6)
        assert os.path.realpath(dome.GetTextureFileAttr().Get().resolvedPath) == os.path.realpath(sky.file)
        if cond.sun is not None:
            sun = UsdLux.DistantLight(alone.GetPrimAtPath(weather.condition_path(name) + "/sun"))
            assert float(sun.GetIntensityAttr().Get()) == pytest.approx(sky.sun_at_default, rel=1e-6)
    composed = 0
    if cond.sun is None:
        cases = [{"sky": sid} for sid in cond.skies] or [{}]
    else:
        def ends(r):
            return (r.lo, (r.lo + r.hi) / 2.0, r.hi)
        cases = [{"sky": sid, "elevation_deg": e, "azimuth_deg": a, "strength": st}
                 for sid in cond.skies for e, a, st in itertools.product(ends(cond.sun.elevation),
                                                                         ends(cond.sun.azimuth),
                                                                         ends(cond.sun.strength)[::2])]
    for given in cases:
        rung = weather.make_rung(catalogue, name, given)
        stage = _stage()
        got = weather.compose(stage, rung, ())        # refuses a sky, a dome or a sun other than the rung's
        if cond.sun is not None:
            assert weather.sun_direction_problem(stage, got["prims"]["sun"], given["elevation_deg"],
                                                 given["azimuth_deg"]) is None
            assert float(UsdLux.DistantLight(stage.GetPrimAtPath(got["prims"]["sun"])).GetIntensityAttr().Get()) == \
                pytest.approx(rung.document["sun"]["intensity"], rel=1e-6)
        if cond.skies:
            sel = stage.GetPrimAtPath(weather.condition_path(name)).GetVariantSets().GetVariantSet(
                weather.SKY_VARIANT_SET).GetVariantSelection()
            assert sel == given["sky"]
        assert (got["lamp_prim"] is not None) is (name == "night")         # optional: off unless asked
        composed += 1
    lamp_on = weather.compose(_stage(), weather.make_rung(catalogue, name, {"lamp": "on"}), ())
    assert lamp_on["lamp_prim"] is not None
    if name == "night":
        with pytest.raises(weather.WeatherRefused, match="condition night requires the robot lamp"):
            weather.make_rung(catalogue, name, {"lamp": "off"})
    comp = weather.make_rung(catalogue, name, {"exposure": "comparable"})
    assert comp.document["exposure"]["mode"] == "off" and len(weather.exposure_settings(comp)) == 6
    assert not layer.dirty
    print(f"\n[release] {name}: {len(cond.skies)} sky(s), {composed} compositions, sun "
          f"{'none' if cond.sun is None else 'checked at each'}")


def test_nothing_was_written_into_the_release_s_folder(root, before, catalogue):
    after = _tree(root)
    assert after == before
    print(f"\n[release] {len(after)} files under ROOT, each the same size and sha256 before and after")
