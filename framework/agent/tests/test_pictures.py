"""Pictures for frontier models (mapnav_agent.pictures): the one JPEG encoder of camera pictures, its quality and its
written-once contract, setting K's start arrow on a map copy, and a camera picture's mark (owner decision O55): what it may say (its look and a direction), how it is drawn (one picture's
pixels pinned), and its words kept beside the JPEG."""
import hashlib
import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageFont
import pytest

from mapnav_agent.pictures import (map_sent_size, ARROW_LEN_PX, ARROW_RGB, MAP_JPEG_QUALITY, VIEW_JPEG_QUALITY, VIEW_MARK_BOX_RGB,
                                   VIEW_SIZES, fitted, map_picture,
                                   VIEW_MARK_CHARS, VIEW_MARK_HEIGHT, VIEW_MARK_PAD, check_mark, jpeg_bytes, map_jpeg,
                                   mark_file, mark_start, mark_view, marked_jpeg, scaled_jpeg,
                                   to_jpeg)
from mapnav_agent.memory import direction_of


def picture(path, size=(160, 90), fmt="PNG"):
    """A deterministic textured picture (a camera view stand-in)."""
    image = Image.new("RGB", size)
    image.putdata([((x * 7 + y * 3) % 256, (x * y) % 256, (x * x + 5 * y) % 256) for y in range(size[1])
                   for x in range(size[0])])
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, fmt)
    return path


def pillow_jpeg(source, quality):
    """What Pillow writes for the picture at `source` at `quality` (the encoding the designs used before this home)."""
    out = io.BytesIO()
    with Image.open(source) as image:
        image.convert("RGB").save(out, "JPEG", quality=quality)
    return out.getvalue()


def test_a_camera_picture_is_sent_as_jpeg_at_the_view_quality(tmp_path):
    assert VIEW_JPEG_QUALITY == 85
    png = picture(tmp_path / "views" / "front_b000.png")
    jpeg = to_jpeg(png, tmp_path / "sent" / "3" / "front_b000.jpg")          # its folder is made
    assert jpeg == tmp_path / "sent" / "3" / "front_b000.jpg" and jpeg.read_bytes()[:3] == b"\xff\xd8\xff"
    assert jpeg.read_bytes() == pillow_jpeg(png, VIEW_JPEG_QUALITY)
    with Image.open(jpeg) as sent, Image.open(png) as stored:
        assert sent.format == "JPEG" and sent.size == stored.size and sent.mode == "RGB"
    assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"                     # the record keeps its PNG


def test_a_map_sent_again_and_again_goes_as_jpeg_at_the_map_quality(tmp_path):
    """A map a harness sends more than once a session (our_mip's observe("map")) goes as JPEG at MAP_JPEG_QUALITY,
    one quality for every level (its note: area mlC's L0 as our_mip sends it is 922,724 bytes), written once, so
    every send is the same file."""
    assert MAP_JPEG_QUALITY == 85
    png = picture(tmp_path / "inputs" / "map_marked.png", size=(400, 300))
    out = tmp_path / "inputs" / "map_marked.jpg"
    sent = map_jpeg(png, out)
    first = sent.read_bytes()
    assert sent == out and first == jpeg_bytes(png, MAP_JPEG_QUALITY) == pillow_jpeg(png, MAP_JPEG_QUALITY)
    other = picture(tmp_path / "other.png", size=(200, 100))
    assert map_jpeg(other, out) == out and out.read_bytes() == first


def test_a_picture_scaled_for_an_api_goes_at_the_map_quality_written_once(tmp_path, monkeypatch):
    """A picture past an API's side limit (Jev's 1568 px, area C's 2000 px maps) goes as a JPEG of the size asked, at
    MAP_JPEG_QUALITY whatever the views' quality is, written once, so every send is the same file; its source stays."""
    def encoded(source, size, quality):
        with Image.open(source) as image:
            return jpeg_bytes(image.convert("RGB").resize(size, Image.Resampling.LANCZOS), quality)

    png = picture(tmp_path / "map.png", size=(400, 300))
    stored = png.read_bytes()
    out = tmp_path / "sent" / "copy.jpg"                                     # its folder is made
    assert scaled_jpeg(png, (200, 150), out) == out
    first = out.read_bytes()
    assert first == encoded(png, (200, 150), MAP_JPEG_QUALITY) and png.read_bytes() == stored
    with Image.open(out) as copy:
        assert copy.format == "JPEG" and copy.size == (200, 150)
    other = picture(tmp_path / "other.png", size=(90, 160))
    assert scaled_jpeg(other, (45, 80), out) == out and out.read_bytes() == first
    monkeypatch.setattr("mapnav_agent.pictures.MAP_JPEG_QUALITY", 40)
    low = scaled_jpeg(png, (200, 150), tmp_path / "low.jpg").read_bytes()
    assert low == encoded(png, (200, 150), 40) != first


def test_any_source_and_quality_encode_as_pillow_does(tmp_path):
    """The bytes are Pillow's for that source and quality (hm_rd's walker re-encodes an oversized JPEG with it)."""
    big = picture(tmp_path / "big.jpg", fmt="JPEG")
    for quality in (VIEW_JPEG_QUALITY, 90):
        assert to_jpeg(big, tmp_path / f"q{quality}.jpg", quality).read_bytes() == pillow_jpeg(big, quality)
    assert to_jpeg(big, tmp_path / "q85.jpg", 90).read_bytes() == pillow_jpeg(big, 85)   # written once (below)


def test_a_path_the_encoded_bytes_and_a_pillow_image_give_the_same_jpeg(tmp_path):
    """Rule 7.22: ``jpeg_bytes`` takes a picture as a path (hm4's and hm_lg's stored PNG views), as encoded bytes (hm_rd
    writes a capture from the frame's ``rgb_png``) or as a Pillow image (hm_rd's snapshot crop): the same pixels give
    the same bytes, so the picture check's encoding of the PNG on disk reproduces what hm_rd sent."""
    png = picture(tmp_path / "front.png")
    expected = pillow_jpeg(png, VIEW_JPEG_QUALITY)
    with Image.open(png) as image:
        assert jpeg_bytes(image) == expected
    assert jpeg_bytes(png) == jpeg_bytes(str(png)) == jpeg_bytes(png.read_bytes()) == expected
    assert jpeg_bytes(bytearray(png.read_bytes())) == expected
    assert jpeg_bytes(png.read_bytes(), 90) == pillow_jpeg(png, 90) != expected


def test_a_picture_is_written_once(tmp_path):
    """Every call that sends a picture sends the same file: a second encoding to the same path returns the first."""
    first, other = picture(tmp_path / "a.png"), picture(tmp_path / "b.png", size=(90, 160))
    out = to_jpeg(first, tmp_path / "sent.jpg")
    written = out.read_bytes()
    assert to_jpeg(other, tmp_path / "sent.jpg") == out and out.read_bytes() == written


@pytest.mark.parametrize("heading, ahead", [(0.0, (0, -1)), (90.0, (1, 0)), (180.0, (0, 1)), (270.0, (-1, 0))])
def test_the_start_arrow_marks_the_pose_on_a_copy_of_the_map(tmp_path, heading, ahead):
    """``mark_start`` (the one home of setting K's start arrow, hm_lg's and our_mip's): a PNG copy of the map at the
    map's own size, its dot at (fx, fy) and its shaft along the heading, clockwise from map-up; the map is unchanged."""
    white = (255, 255, 255)
    src = tmp_path / "map.png"
    Image.new("RGB", (400, 300), white).save(src)
    before = src.read_bytes()
    out = mark_start(src, 0.25, 0.5, heading, tmp_path / "inputs" / "map_marked.png")
    assert src.read_bytes() == before
    x0, y0, along = 100, 150, int(ARROW_LEN_PX * 0.6)
    with Image.open(out) as image:
        assert image.format == "PNG" and image.size == (400, 300)
        assert image.getpixel((x0, y0)) == ARROW_RGB                                         # the dot at the start
        assert image.getpixel((x0 + along * ahead[0], y0 + along * ahead[1])) == ARROW_RGB   # the shaft, ahead
        assert image.getpixel((x0 - along * ahead[0], y0 - along * ahead[1])) == white       # nothing behind


def test_a_map_picture_s_jpeg_is_made_from_what_it_drew_never_kept_from_an_earlier_file(tmp_path, monkeypatch):
    """Batch A's pack check (26 Nov 2026): a pack folder kept an earlier arrow's JPEG beside a redrawn PNG, because the
    JPEG was written once. ``map_picture`` encodes its JPEG from the picture it has just drawn on every call: the
    red arrow's JPEG already at the path is replaced by the blue one, which the arrow check finds."""
    import mapnav_agent.pictures as pictures
    path = tmp_path / "map.png"
    Image.new("RGB", (400, 300), (255, 255, 255)).save(path)
    pose = {"fx": 0.25, "fy": 0.5, "heading_map_deg": 90.0}
    plain = map_picture(path, None, tmp_path / "plain")
    monkeypatch.setattr(pictures, "ARROW_RGB", (230, 20, 20))            # the red arrow of the pack first shown
    red = map_picture(path, pose, tmp_path / "inputs")
    red_bytes = Path(red["sent"]).read_bytes()
    monkeypatch.undo()
    assert "not there" in pictures.start_arrow_problem(red["sent"], plain["sent"], pose)    # read with the blue rule
    blue = map_picture(path, pose, tmp_path / "inputs")
    assert blue["sent"] == red["sent"] and Path(blue["sent"]).read_bytes() != red_bytes
    assert Path(blue["sent"]).read_bytes() == jpeg_bytes(blue["png"], MAP_JPEG_QUALITY)
    assert pictures.start_arrow_problem(blue["sent"], plain["sent"], pose) is None


def test_the_start_arrow_check_wants_the_blue_arrow_at_the_start_and_no_red_one(tmp_path):
    """``start_arrow_problem`` passes setting K's picture (``start_arrow_counts``: the arrow's colour within the radius
    of the start, at least ARROW_CHECK_MIN_PX); it refuses U's picture (no arrow), K's picture read at another start, and
    a picture with saturated red near the start that the map without the arrow does not have."""
    from mapnav_agent.pictures import ARROW_CHECK_MIN_PX, start_arrow_counts, start_arrow_problem
    path = tmp_path / "map.png"
    Image.new("RGB", (400, 300), (255, 255, 255)).save(path)
    pose = {"fx": 0.25, "fy": 0.5, "heading_map_deg": 90.0}
    k, u = map_picture(path, pose, tmp_path / "k"), map_picture(path, None, tmp_path / "u")
    assert start_arrow_problem(k["sent"], u["sent"], pose) is None
    assert start_arrow_counts(k["sent"], pose["fx"], pose["fy"])["arrow"] >= ARROW_CHECK_MIN_PX
    assert start_arrow_counts(u["sent"], pose["fx"], pose["fy"]) == {"arrow": 0, "red": 0, "size": [400, 300]}
    assert "not there" in start_arrow_problem(u["sent"], u["sent"], pose)
    assert "not there" in start_arrow_problem(k["sent"], u["sent"], dict(pose, fx=0.75))
    with Image.open(k["png"]) as image:
        reddened = image.convert("RGB")
    reddened.paste((230, 20, 20), (70, 140, 82, 152))                    # behind the arrow, inside the radius
    (tmp_path / "red.jpg").write_bytes(jpeg_bytes(reddened, MAP_JPEG_QUALITY))
    assert "red arrow" in start_arrow_problem(tmp_path / "red.jpg", u["sent"], pose)


def test_the_start_arrow_is_the_owner_s_blue():
    """Setting K's start arrow is part of the picture a model reads, so its colour is the owner's (O27, O105): blue,
    (0, 90, 255), a colour no pixel of the 24 Stage-1 test maps has (the red it replaced was the outdoor maps' walkways')."""
    assert ARROW_RGB == (0, 90, 255)



def _view(size=(640, 360)):
    """A textured stand-in of a camera view."""
    image = Image.new("RGB", size)
    image.putdata([((x * 7 + y * 3) % 256, (x * y) % 256, (x * x + 5 * y) % 256) for y in range(size[1])
                   for x in range(size[0])])
    return image


@pytest.mark.parametrize("height, letters", [(360, 16), (720, 32), (90, 12)])
def test_a_mark_is_white_letters_on_a_black_box_in_the_top_left_corner(height, letters):
    """Owner decision O55: the mark's letters are VIEW_MARK_HEIGHT of the picture's height (at least the smallest
    size), on a black box as high as the font's ascent and descent plus its margin; the rest of the picture and the
    picture given are as they were."""
    view = _view((height * 16 // 9, height))
    before = np.asarray(view).copy()
    marked = np.asarray(mark_view(view, "look 3: ahead"))
    assert round(VIEW_MARK_HEIGHT * 360) == 16 and np.array_equal(np.asarray(view), before)    # the source untouched
    font = ImageFont.load_default(size=letters)
    pad = round(VIEW_MARK_PAD * letters)
    width = int(np.ceil(font.getlength("look 3: ahead"))) + 2 * pad
    box_h = sum(font.getmetrics()) + 2 * pad
    box = marked[:box_h, :width]
    assert tuple(box[0, 0]) == VIEW_MARK_BOX_RGB and tuple(box[box_h - 1, width - 1]) == VIEW_MARK_BOX_RGB
    assert (box.min(axis=2) > 200).sum() > letters                        # white letters on the box
    assert ((box.max(axis=2) < 30) | (box.min(axis=2) > 200)).mean() > 0.8    # black and white, but the letters' edges
    assert np.array_equal(marked[box_h:], before[box_h:]) and np.array_equal(marked[:, width:], before[:, width:])


@pytest.mark.parametrize("text, ok", [
    ("look 3: ahead", True), ("look 12: 40° right of ahead, 20° down", True), ("look 600: behind", True),
    ("look 1: left, 5° up", True), ("look 9999: 179° left of ahead", True),
    ("", False), ("Look 3: ahead", False), ("look 3: 1.5 m ahead", False), ("look 3: ref_front_node", False),
    ("look 3:\nahead", False), ("look 3: -40°", False), ("x" * (VIEW_MARK_CHARS + 1), False),
    ("look 3: goal 25 m left", False), ("look 3: 412 87", False), ("look 3: 1234567890123456789", False),
    ("look 0: ahead", False), ("look 10000: ahead", False), ("look 3: 180° right of ahead", False),
    ("look 3: ahead, 91° down", False), ("look 3: ahead ", False), ("look 3: ahead, behind", False),
])
def test_a_mark_says_only_its_look_and_a_direction(text, ok):
    """What a mark may say (``check_mark``, owner decisions O55 and O60): "look N: <direction>", the direction in the
    words of ``memory.direction_of``, in at most VIEW_MARK_CHARS characters, so it holds no other word or number (no
    coordinate, hint or id) and no truth field's name; mark_view refuses the rest."""
    if ok:
        assert check_mark(text) == text and mark_view(_view((64, 36)), text).size == (64, 36)
    else:
        with pytest.raises(ValueError, match="a picture's mark says 'look N: <direction>'"):
            check_mark(text)
        with pytest.raises(ValueError):
            mark_view(_view((64, 36)), text)


def test_every_direction_a_view_can_have_is_a_mark_s_direction():
    """The mark's grammar is direction_of's words (``memory.DIRECTION_RE``): every whole bearing and pitch a camera can
    have gives a direction a mark may say."""
    for bearing in range(360):
        for pitch in (-90, -20, -1, 0, 1, 45, 90):
            text = f"look 7: {direction_of(bearing, pitch)}"
            assert check_mark(text) == text


def test_a_mark_s_pixels_are_pinned():
    """One marked picture's pixels pin the mark's look (its font, size, box and colours) as the pinned Pillow draws
    it: other letters, another font or another box change them (rule 7.22)."""
    marked = mark_view(Image.new("RGB", (640, 360), (90, 120, 150)), "look 3: 40° right of ahead")
    digest = hashlib.sha256(marked.tobytes()).hexdigest()
    assert digest == "7f0f73a6d7d23360ef31373dbb829045402856b65c0a7c356e2d8bd72d317f33"


def test_a_marked_picture_is_written_once_with_its_words_beside_it(tmp_path):
    """marked_jpeg sends the marked picture in the one encoding, its words beside it (``mark_file``), written once:
    the same picture and mark give the same bytes, a second call returns the file as it is, and another mark for the
    same path is refused."""
    png = picture(tmp_path / "looks" / "L3" / "front_b000.png", size=(160, 90))
    out = marked_jpeg(png, "look 3: ahead", tmp_path / "looks" / "L3" / "front_b000.jpg")
    assert out.read_bytes() == jpeg_bytes(mark_view(png, "look 3: ahead"), VIEW_JPEG_QUALITY)
    assert out.read_bytes() != jpeg_bytes(png) and out.read_bytes()[:3] == b"\xff\xd8\xff"
    assert mark_file(out) == out.with_name("front_b000.mark.txt") and mark_file(out).read_text() == "look 3: ahead\n"
    first = out.read_bytes()
    assert marked_jpeg(png, "look 3: ahead", out) == out and out.read_bytes() == first
    with pytest.raises(ValueError, match="another mark"):
        marked_jpeg(png, "look 4: ahead", out)


def test_a_map_is_sent_inside_claude_s_no_resize_bound_never_enlarged_and_a_blank_one_keeps_its_size(tmp_path):
    """The one map picture every seat is sent (O86; P24, fw-24): the largest of its aspect inside Claude's bound (long
    edge 1568, 1.15 MP), never enlarged, each side to the nearest pixel, as the map JPEG, its record naming the rule and
    bounds that sized it; the no-map rung's white picture the map's sent size (O40)."""
    from mapnav_agent.pictures import cap_record
    path = tmp_path / "big.png"
    Image.new("RGB", (3000, 1500), (9, 9, 9)).save(path)
    sent = map_picture(path, None, tmp_path / "inputs")
    assert (sent["width"], sent["height"], sent["encoding"], sent["quality"]) == (1517, 758, "jpeg", MAP_JPEG_QUALITY)
    assert sent["sent"].endswith(".jpg") and sent["bytes"] > 0
    assert sent["cap"] == cap_record() and sent["cap"]["rule"] == "claude_vision"
    assert (sent["cap"]["long_edge_max_px"], sent["cap"]["max_pixels"]) == (1568, 1_150_000)
    assert sent["cap"]["checked"]["codex_original"] == {"side_px": 6000, "patches": 10_000, "codex_cli": "0.157.0"}
    small = tmp_path / "small.png"
    Image.new("RGB", (64, 36), (9, 9, 9)).save(small)
    assert fitted(small, (640, 360), tmp_path / "out.png") == small
    assert map_picture(small, None, tmp_path / "small_inputs")["width"] == 64         # never enlarged
    blank = map_picture(path, None, tmp_path / "blank", blank=True)
    with Image.open(blank["png"]) as image:
        assert image.size == (1517, 758) and image.getextrema() == ((255, 255), (255, 255), (255, 255))
    # each bound binds somewhere: the pixel count (area C, a square, aspect 2 either way up), the long side (aspect 3);
    # a picture inside the bound goes as it is (no 768 bound: 1568 x 700 and 1000 x 1100 are unresized)
    assert map_sent_size(2000, 1760) == (1143, 1006) and map_sent_size(2000, 2000) == (1072, 1072)
    assert map_sent_size(3000, 1000) == (1568, 523) and map_sent_size(1000, 2000) == (758, 1517)
    assert map_sent_size(1568, 700) == (1568, 700) and map_sent_size(1000, 1100) == (1000, 1100)
    for w in range(1, 6001, 97):
        for h in range(1, 6001, 89):
            sw, sh = map_sent_size(w, h)
            assert sw <= w and sh <= h and max(sw, sh) <= 1568 and sw * sh <= 1_150_000
            assert (sw, sh) == (w, h) or sw * sh >= 0.98 * w * h * min(1568 / max(w, h),
                                                                        (1_150_000 / (w * h)) ** 0.5) ** 2 - w - h
    assert VIEW_SIZES == {"640x360": (640, 360), "full": None}


def test_every_size_inside_the_box_fits_openai_high_detail_and_the_codex_cli_s_original_detail(monkeypatch):
    """Claude's box holds every other client's no-resize limits (P24, fw-24): OpenAI patch-based high detail (each side
    <= 2048, ceil(W/32) * ceil(H/32) <= 2500) and codex-cli 0.157.0's original detail, which mip_code asks for (6000,
    10,000). Every size inside the box has at most 1189 patches; map_sent_size refuses a result past them: loosen
    Claude's bound and it raises."""
    from mapnav_agent import pictures
    most = max(pictures.patches(w, min(1568, 1_150_000 // w)) for w in range(1, 1569))
    assert most == 1189 and pictures.cap_problem(897, 1282) is None and pictures.cap_problem(1568, 733) is None
    assert pictures.cap_problem(1600, 1600) is None                                                  # 2500 patches
    assert "2550 patches" in pictures.cap_problem(1601, 1600) and "OpenAI high detail" in pictures.cap_problem(1601, 1600)
    assert "each side <= 2048" in pictures.cap_problem(2049, 10)
    monkeypatch.setattr(pictures, "MAP_LONG_MAX_PX", 4000)
    monkeypatch.setattr(pictures, "MAP_MAX_PIXELS", 10 ** 8)
    assert pictures.map_sent_size(1600, 1600) == (1600, 1600)         # 50 x 50 = 2500 patches: still unresized
    with pytest.raises(RuntimeError, match="OpenAI high detail"):
        pictures.map_sent_size(2000, 1500)                            # 63 x 47 = 2961 patches: it would resize


def test_an_openai_tile_rule_model_is_refused_and_the_registered_patch_models_run():
    """OpenAI's tile-based models fit a picture by another rule (2048, then the short side to 768), so their box would
    differ from every other seat's: a run naming one is refused; the registered patch-based models are not."""
    from mapnav_agent.pictures import TILE_RULE_MODELS, tile_rule_problem
    for model in (*TILE_RULE_MODELS, "gpt-4o-2024-08-06", "gpt-4.1-mini", "o3-mini"):
        assert "tile-based" in tile_rule_problem(model), model
    for model in ("gpt-6-astra", "gpt-5.6", "gpt-5.5", "claude-opus-5-5", "jev-1.14.0", None, "o4"):
        assert tile_rule_problem(model) is None, model
