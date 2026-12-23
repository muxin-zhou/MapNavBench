"""The map picture of a run told its start (``mapnav_runner.start_picture``, batch A's C4): made by the framework's rule
before any run folder and refused unless setting K's start arrow is there (``mapnav_agent.pictures.start_arrow_problem``)
and the picture is the one the owner approved (``data/oracle_texts/start_pictures.json``, O27); the runner's
preparation refuses a full run before its folder exists and a dry run lists why (``episode.start_picture_ready``)."""
import json
import re
import types

from PIL import Image
import pytest

from mapnav_agent.pictures import ARROW_CHECK_MIN_PX
from mapnav_runner import episode, start_picture

POSE = {"fx": 0.25, "fy": 0.5, "heading_map_deg": 90.0}


def a_map(tmp_path):
    path = tmp_path / "map.png"
    Image.new("RGB", (400, 300), (255, 255, 255)).save(path)
    return path


def test_the_arrowed_picture_is_made_counted_and_checked_against_its_pin(tmp_path):
    """``made`` draws the picture a harness sends (``map_picture`` with the start pose) and U's beside it: the arrow's
    colour near the start, no red added; ``approved_problem`` wants a test-split episode's picture pinned and any
    pinned one equal to its pin, a dev-split episode's unpinned picture passing."""
    rec = start_picture.made(a_map(tmp_path), POSE)
    assert rec["arrow_problem"] is None and rec["arrow_px"] >= ARROW_CHECK_MIN_PX
    assert rec["red_px"] == rec["red_px_without_arrow"] == 0 and rec["size"] == [400, 300]
    pins = tmp_path / "pins.json"
    pins.write_text(json.dumps({"pictures": {"area_X-L0-test-0001": rec["sha256"]}}))
    assert start_picture.approved_problem("area_X-L0-test-0001", "test", rec["sha256"], pins) is None
    assert start_picture.approved_problem("area_X-L0-test-0002", "test", rec["sha256"], pins).startswith(
        start_picture.UNAPPROVED)
    assert start_picture.approved_problem("area_X-L0-dev-0002", "dev", rec["sha256"], pins) is None
    assert start_picture.approved_problem("area_X-L0-test-0001", "test", "0" * 64, pins).startswith(
        start_picture.CHANGED)
    assert start_picture.checked("area_X-L0-test-0001", "test", a_map(tmp_path), POSE, path=pins)["pin"] == \
        rec["sha256"]


def test_a_picture_without_its_arrow_is_refused(tmp_path, monkeypatch):
    """A picture the start arrow is missing from (here ``map_picture`` drawing none) is refused, START-ARROW-MISSING,
    whatever its pins say."""
    real = start_picture.map_picture
    monkeypatch.setattr(start_picture, "map_picture",
                        lambda path, pose, folder, blank=False: real(path, None, folder, blank=blank))
    with pytest.raises(start_picture.StartPictureError, match=start_picture.ARROW_MISSING):
        start_picture.checked("area_X-L0-dev-0001", "dev", a_map(tmp_path), POSE)


def test_the_jpeg_s_noise_near_a_red_map_is_not_a_red_arrow():
    """Area C's L2 map has red near the start of dev episode 0029 (the runner's tests' episode): the JPEG of its picture
    with the blue arrow holds a few more saturated red pixels there than the map without the arrow (17 against 15), the
    JPEG's noise; the picture passes, a red arrow adding far more."""
    from mapnav_runner import truth
    pose = truth.episodes("C", "dev")["area_C-L2-dev-0029"]["settings"]["K"]["start_pose_map"]
    rec = start_picture.made(truth.level_files("C", "L2")["map"], pose)
    assert rec["red_px"] > rec["red_px_without_arrow"] and rec["arrow_problem"] is None


def test_batch_a_s_start_pictures_are_pinned_under_the_owner_s_yes():
    """The 24 pictures of batch A's S and S+R arms (BUDAPEST_1 and I13, test-0001..0006, L0 and L3), each a sha256,
    under the owner's yes of 26 Nov 2026 11:33:06Z on packs (a) and (b) with the arrow blue."""
    doc = json.loads(start_picture.APPROVED.read_text())
    want = {f"area_{a}-{lv}-test-{n:04d}" for a in ("mlBUDAPEST1", "mlI13") for lv in ("L0", "L3") for n in range(1, 7)}
    assert set(doc["pictures"]) == want
    assert all(re.fullmatch("[0-9a-f]{64}", sha) for sha in doc["pictures"].values())
    assert len(set(doc["pictures"].values())) == 24
    assert doc["approval"]["uuid"].startswith("ba663d66") and "the blue arrow" in doc["approval"]["words"]


def test_the_runner_refuses_a_run_told_its_start_before_its_folder_and_a_dry_run_lists_why(tmp_path):
    """``episode.start_picture_ready``: setting K's start pose or the one a labelled row tells, checked where a run is
    made ready, before any folder: a full run on a test-split episode without a pin is refused, a dry run gets the
    reason as a need, a dev-split run passes with its record; a run told no start, a placement run and a map-free run
    make none."""
    design = types.SimpleNamespace(map_free_in=lambda options: False, blank_map_in=lambda options: False)
    level = {"map": a_map(tmp_path)}

    def spec(mode, split="test", eid="area_X-L0-test-0009"):
        return types.SimpleNamespace(mode=mode, options={}, episode_id=eid, split=split)

    with pytest.raises(episode.Refused, match=start_picture.UNAPPROVED):
        episode.start_picture_ready(spec("full"), design, level, POSE, None)
    record, need = episode.start_picture_ready(spec("dry-run"), design, level, POSE, None)
    assert record is None and start_picture.UNAPPROVED in need
    record, need = episode.start_picture_ready(spec("full", "dev", "area_X-L0-dev-0009"), design, level, None,
                                               {"start_pose_map": POSE})
    assert need is None and record["arrow_problem"] is None and record["pin"] is None    # the told start's arrow
    assert episode.start_picture_ready(spec("full"), design, level, None, None) == (None, None)
    assert episode.start_picture_ready(spec("placement"), design, level, POSE, None) == (None, None)
    free = types.SimpleNamespace(map_free_in=lambda options: True, blank_map_in=lambda options: False)
    assert episode.start_picture_ready(spec("full"), free, level, POSE, None) == (None, None)
