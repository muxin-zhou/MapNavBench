"""Pictures for frontier models (MAINTAINING.md rule 9.5): a camera picture goes to a frontier model as JPEG at
VIEW_JPEG_QUALITY, encoded here; a drawn map sent once per session stays PNG (its small text stays sharp), and a map a
harness sends again and again (an ``observe("map")``, every time it is asked) goes as JPEG at MAP_JPEG_QUALITY
(``map_jpeg``), one quality for every level: each send then costs a fraction of its PNG's bytes, and the levels' maps
differ less in bytes; past an API's side limit it goes scaled at that quality (``scaled_jpeg``). Every picture counts
toward the session's image bound (``mapnav_agent.gateways``: a Claude CLI session resends its earlier images with every
call, and the API caps one request at 32 MB).

The records keep the PNGs; the JPEGs are what is sent. Every harness encodes its camera pictures with ``jpeg_bytes``
(MAINTAINING.md rule 7.22; MapGPT through ``to_jpeg`` from a stored PNG view, mip_nav through ``marked_jpeg``), so the
runner's picture check can trace each camera picture to a rendered frame.

Setting K's start arrow is drawn here too (``mark_start``): the one home of how a harness marks the start pose on its
map copy (``map_picture``). So is a camera picture's mark (``mark_view``, owner decision O55: each view's look and
direction drawn inside its picture, so no text sits between a turn's pictures and every backend sends the same turn):
``marked_jpeg`` sends the marked picture in the one encoding and keeps the mark's words beside it (``mark_file``),
where the leak scan reads them and the runner's picture check redraws the mark on the rendered frame to recognise the
picture.
"""
from __future__ import annotations

import io
import math
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from PIL import Image, ImageDraw, ImageFont

# Camera pictures are sent as JPEG at this quality: area C's 1280x720 views are 225 KB (median) and at most 312 KB as
# JPEG, 1.17 MB and at most 1.49 MB as PNG (the views of the hm_rd run of 2026-10-20).
VIEW_JPEG_QUALITY = 85
# A map sent again and again goes as JPEG at this quality, one for every level, chosen so that the largest map sent so
# far is at most about 1 MB: area mlC's L0 (2000 x 2000) as our_mip sends it for route C-3, 922,724 bytes, against
# 6,260,697 as PNG; at quality 90 it would be 1.15 MB (2026-10-28; every level's bytes: our_mip's README.md).
MAP_JPEG_QUALITY = 85
# Setting K's start arrow on a map copy (``mark_start``): shaft length and head size in map pixels, line width, colour.
ARROW_LEN_PX, ARROW_HEAD_PX, ARROW_WIDTH_PX = 70.0, 22.0, 7
ARROW_RGB = (0, 90, 255)     # blue: no pixel of the 24 Stage-1 test maps has it (the owner's O27 yes, O105)
# The start arrow's positive check (``start_arrow_problem``), on the picture as sent: within ARROW_CHECK_RADIUS_PX of the
# start, at least ARROW_CHECK_MIN_PX pixels within L1 distance ARROW_CHECK_L1 of ARROW_RGB (batch A's 24 pictures have
# 156 to 178 such pixels there, the maps without the arrow none), and no red arrow: at most RED_EXCESS_MAX_PX more
# saturated red pixels (R above, G and B below RED_SATURATED) than the same map sent without the arrow (batch A's pack
# check, 26 Nov 2026). The JPEG of a picture with the arrow moves a few of the map's own red pixels over the line: up to
# 7 more over the 280 setting-K pictures of the seven areas (area C, mlA, mlC, mlH2, mlN02, BUDAPEST_1, I13), while the
# red arrow it replaced adds 167 to 212 (the C3 pack's 24 stale pictures, blue 0).
ARROW_CHECK_RADIUS_PX, ARROW_CHECK_L1, ARROW_CHECK_MIN_PX = 40.0, 120, 100
RED_SATURATED = (150, 90, 90)
RED_EXCESS_MAX_PX = ARROW_CHECK_MIN_PX // 2
# A camera picture's mark (``mark_view``, owner decision O55): white letters on a black box in its top-left corner, in
# Pillow's own font (Aileron Regular, shipped with the pinned Pillow, so every machine draws the same pixels), the
# letters VIEW_MARK_HEIGHT of the picture's height (16 px on a 640 x 360 view, 32 px on 1280 x 720; the longest mark a
# rig of pitched views can have, "look 12: 40° right of ahead, 20° down", then takes 41% of the width), the box
# VIEW_MARK_PAD of the letters' size around them.
VIEW_MARK_HEIGHT, VIEW_MARK_MIN_PX, VIEW_MARK_PAD = 0.045, 12, 0.3
VIEW_MARK_TEXT_RGB, VIEW_MARK_BOX_RGB = (255, 255, 255), (0, 0, 0)
# What a mark may say (owner decisions O55, O60): "look N: <direction>", its look's number (N from 1) and its view's
# direction in the words of ``mapnav_agent.memory.direction_of`` (``memory.DIRECTION_RE``), in at most VIEW_MARK_CHARS
# characters: no other word, number or line, so it holds neither a coordinate, a hint nor a truth field's name; the
# leak scan reads its words as it reads any model-facing text (``MARK_SUFFIX``).
VIEW_MARK_CHARS = 48
VIEW_MARK_LOOK = r"look [1-9][0-9]{0,3}: "          # a mark's look, before its direction
MARK_SUFFIX = ".mark.txt"     # the file of the mark's words beside the JPEG that carries it (``mark_file``)


def jpeg_bytes(source: str | Path | bytes | Image.Image, quality: int = VIEW_JPEG_QUALITY) -> bytes:
    """The bytes of the JPEG ``to_jpeg`` writes for a picture: the one home of how a camera picture is encoded for a
    model. ``source`` is a file path, the picture's encoded bytes (a frame's ``rgb_png``) or a Pillow image; the same
    pixels give the same bytes whichever form they come in. The runner's picture check
    (``mapnav_runner.picture_check``) encodes a frame with it to recognise the JPEG a model was sent (the same Pillow,
    pinned, gives the same bytes). Baseline JPEG (Pillow's default), never progressive."""
    buffer = io.BytesIO()
    if isinstance(source, Image.Image):
        source.convert("RGB").save(buffer, "JPEG", quality=quality)
        return buffer.getvalue()
    with Image.open(io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else source) as image:
        image.convert("RGB").save(buffer, "JPEG", quality=quality)
    return buffer.getvalue()


def to_jpeg(source: str | Path, out_path: str | Path, quality: int = VIEW_JPEG_QUALITY) -> Path:
    """The picture at `source` (a stored PNG view or crop; any image Pillow reads) as a JPEG at `out_path`
    (``jpeg_bytes``), written once: a file already there is that picture's earlier encoding and is returned as it is,
    so every call that sends the picture sends the same file. A caller names one path per picture."""
    out_path = Path(out_path)
    if not out_path.exists():
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(jpeg_bytes(source, quality))
    return out_path


def map_jpeg(source: str | Path, out_path: str | Path) -> Path:
    """A drawn map as the JPEG a harness sends when it sends its map more than once a session: ``to_jpeg`` at
    ``MAP_JPEG_QUALITY``, the same quality at every level (the runner's picture check verifies the map a harness sends
    through ``map_picture`` by making it again from the run's input map; any other drawn picture it lists
    unverified)."""
    return to_jpeg(source, out_path, MAP_JPEG_QUALITY)


def scaled_jpeg(source: str | Path, size: tuple[int, int], out_path: str | Path) -> Path:
    """A picture past an API's side limit, as the JPEG at `out_path` of ``size`` (width, height): what goes over a limit
    is a drawn map (Jev's 1568 px, owner decision O79), so it goes at ``MAP_JPEG_QUALITY``, the same quality at every
    level; written once, as ``to_jpeg`` writes (the runner's picture check lists it unverified, as any drawn picture)."""
    out_path = Path(out_path)
    if not out_path.exists():
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(source) as image:
            out_path.write_bytes(jpeg_bytes(image.convert("RGB").resize(size, Image.Resampling.LANCZOS),
                                            MAP_JPEG_QUALITY))
    return out_path


def check_mark(text: str) -> str:
    """``text``, when a mark may say it: "look N: <direction>", the direction in the words of ``memory.direction_of``
    (``VIEW_MARK_LOOK``, then ``memory.DIRECTION_RE``), at most ``VIEW_MARK_CHARS`` characters; ValueError otherwise."""
    from .memory import DIRECTION_RE           # memory imports this module: read when a mark is checked
    if (not isinstance(text, str) or len(text) > VIEW_MARK_CHARS
            or not re.fullmatch(VIEW_MARK_LOOK + DIRECTION_RE, text)):
        raise ValueError("a picture's mark says 'look N: <direction>' (the direction in the words of "
                         f"mapnav_agent.memory.direction_of), in at most {VIEW_MARK_CHARS} characters, not {text!r}")
    return text


def mark_view(source: str | Path | bytes | Image.Image, text: str) -> Image.Image:
    """A copy of a camera picture with its mark (owner decision O55): ``text`` in white letters on a black box in its
    top-left corner, the letters ``VIEW_MARK_HEIGHT`` of the picture's height (at least ``VIEW_MARK_MIN_PX``), the box
    ``VIEW_MARK_PAD`` of their size around them and as high as the font's ascent and descent whatever the letters, so
    every mark of a picture size has one height; the rest of the picture as it was. ``source`` as ``jpeg_bytes`` takes
    it; ValueError for words no mark may say (``check_mark``)."""
    check_mark(text)
    if isinstance(source, Image.Image):
        image = source.convert("RGB")
    else:
        with Image.open(io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else source) as opened:
            image = opened.convert("RGB")
    size = max(VIEW_MARK_MIN_PX, round(VIEW_MARK_HEIGHT * image.height))
    font = ImageFont.load_default(size=size)
    pad = round(VIEW_MARK_PAD * size)
    ascent, descent = font.getmetrics()
    width, height = math.ceil(font.getlength(text)) + 2 * pad, ascent + descent + 2 * pad
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, min(width, image.width) - 1, min(height, image.height) - 1), fill=VIEW_MARK_BOX_RGB)
    draw.text((pad, pad), text, font=font, fill=VIEW_MARK_TEXT_RGB)
    return image


def mark_file(jpeg_path: str | Path) -> Path:
    """Where the words of the mark a sent JPEG carries are kept: beside it, its suffix ``MARK_SUFFIX``."""
    return Path(jpeg_path).with_suffix(MARK_SUFFIX)


def marked_jpeg(source: str | Path, text: str, out_path: str | Path) -> Path:
    """The camera picture at ``source`` with its mark (``mark_view``) as a JPEG at ``out_path`` (``jpeg_bytes`` of the
    marked picture at ``VIEW_JPEG_QUALITY``), with the mark's words beside it (``mark_file``: the text and a newline),
    the words written first so a marked JPEG never stands without them. Written once, as ``to_jpeg`` writes: a JPEG
    already there is returned as it is when the words beside it are these; otherwise ValueError (one path per picture
    and mark)."""
    out_path, words = Path(out_path), mark_file(out_path)
    if out_path.exists():
        if not words.is_file() or words.read_text(encoding="utf-8") != f"{text}\n":
            raise ValueError(f"{out_path} was written with another mark or none: one path per picture and mark")
        return out_path
    data = jpeg_bytes(mark_view(source, text))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    words.write_text(f"{text}\n", encoding="utf-8")
    out_path.write_bytes(data)
    return out_path


def mark_start(map_path: str | Path, fx: float, fy: float, heading_cw_from_up_deg: float,
               out_path: str | Path) -> Path:
    """Copy of the map with a blue arrow at (fx, fy), pointing at the given heading (setting K's start pose on the map:
    ``start_pose_map``'s fx, fy and heading_map_deg).

    The heading is in degrees clockwise from map-up, the same convention as a map parse's drawn angles. The copy is a PNG
    at ``out_path``, the map's own size.
    """
    out_path = Path(out_path)
    with Image.open(map_path) as src:
        image = src.convert("RGB")
    draw = ImageDraw.Draw(image)
    w, h = image.size
    x0, y0 = fx * w, fy * h
    a = math.radians(heading_cw_from_up_deg)
    ux, uy = math.sin(a), -math.cos(a)          # image y grows downward
    x1, y1 = x0 + ARROW_LEN_PX * ux, y0 + ARROW_LEN_PX * uy
    draw.line([(x0, y0), (x1, y1)], fill=ARROW_RGB, width=ARROW_WIDTH_PX)
    left = (x1 - ARROW_HEAD_PX * (ux - 0.6 * uy), y1 - ARROW_HEAD_PX * (uy + 0.6 * ux))
    right = (x1 - ARROW_HEAD_PX * (ux + 0.6 * uy), y1 - ARROW_HEAD_PX * (uy - 0.6 * ux))
    draw.polygon([(x1, y1), left, right], fill=ARROW_RGB)
    r = ARROW_WIDTH_PX
    draw.ellipse([x0 - r, y0 - r, x0 + r, y0 + r], fill=ARROW_RGB)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(out_path)
    return out_path


# The told route drawn on the map (Stage 2 Phase 0.5, arm A: mip_nav's oracle-start-route row under route_form drawn, DRAFT,
# not approved, O27): the route's points joined by straight lines in magenta, from the start pose's point (where setting K's arrow
# stands) through every point the told route names, in order, drawn UNDER the start arrow (``map_picture``). The points are the
# told text's own (``told_route_line``): a node it names by id is drawn where the reading the method reads places that node, a
# point it gives by its place on the map where the text says, so the line carries exactly what the told text carries, in
# another form. Magenta (255, 0, 255): no pixel of the four development areas' twenty maps lies within L1 distance 60 of it
# (counted 8 Dec 2026), it is not setting K's blue, not the tracked position's (225, 0, 150), and not saturated red
# (``start_arrow_counts``).
ROUTE_RGB = (255, 0, 255)
ROUTE_WIDTH_PX = 8
ROUTE_SEPARATOR = "; "         # the told route's points are joined so (``mapnav_runner.told_route.SEPARATOR``)
ROUTE_PLACE = re.compile(r"a point (-?[0-9]+(?:\.[0-9]+)?)% across and (-?[0-9]+(?:\.[0-9]+)?)% down the map")


def _told_label(node: Mapping[str, Any]) -> str | None:
    label = node.get("label")
    return label.strip() if isinstance(label, str) and label.strip() else None


def told_route_line(text: str, nodes: Sequence[Mapping[str, Any]], start: Mapping[str, Any] | None = None) -> list:
    """The told route's points as fractions of the map, [(fx, fy), ...], read back from its text (``mapnav_runner.told_route``'s
    words: ``<id> (<label>)`` or ``<id>`` for a node of the reading, ``a point <x>% across and <y>% down the map`` for any other
    point, joined by ``ROUTE_SEPARATOR``) with ``nodes``, the reading's nodes ({id, fx, fy, label}); ``start`` (a start pose's
    fx, fy) is put first. Each node's words are matched whole (its id with its label as the text tells it), the longest first, so
    a label holding the separator is read right. ValueError for words that are neither."""
    words = {}
    for node in nodes:
        label = _told_label(node)
        key = f"{node['id']} ({label})" if label else str(node["id"])
        words[key] = (float(node["fx"]), float(node["fy"]))
    ordered = sorted(words, key=len, reverse=True)
    points = [] if start is None else [(float(start["fx"]), float(start["fy"]))]
    at = 0
    while True:
        place = ROUTE_PLACE.match(text, at)
        if place:
            points.append((float(place.group(1)) / 100.0, float(place.group(2)) / 100.0))
            at = place.end()
        else:
            key = next((k for k in ordered if text.startswith(k, at) and
                        (text.startswith(ROUTE_SEPARATOR, at + len(k)) or at + len(k) == len(text))), None)
            if key is None:
                raise ValueError(f"the told route's words at {at} name no node of the reading and no place on the map: "
                                 f"{text[at:at + 60]!r}")
            points.append(words[key])
            at += len(key)
        if at == len(text):
            return points
        if not text.startswith(ROUTE_SEPARATOR, at):
            raise ValueError(f"the told route's words at {at} are not followed by {ROUTE_SEPARATOR!r}")
        at += len(ROUTE_SEPARATOR)


def mark_route(map_path: str | Path, points: Sequence[Sequence[float]], out_path: str | Path) -> Path:
    """Copy of the map with the told route (``points``: fractions of its width and height, in order, at least two) drawn as one
    line of ``ROUTE_RGB``, ``ROUTE_WIDTH_PX`` wide, with round joints; a PNG at ``out_path``, the map's own size."""
    if len(points) < 2:
        raise ValueError("a drawn route joins at least two points")
    out_path = Path(out_path)
    with Image.open(map_path) as src:
        image = src.convert("RGB")
    w, h = image.size
    xy = [(float(fx) * w, float(fy) * h) for fx, fy in points]
    draw = ImageDraw.Draw(image)
    draw.line(xy, fill=ROUTE_RGB, width=ROUTE_WIDTH_PX, joint="curve")
    r = ROUTE_WIDTH_PX / 2
    for x, y in xy:                     # round ends and joints
        draw.ellipse([x - r, y - r, x + r, y + r], fill=ROUTE_RGB)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(out_path)
    return out_path


# The tracked position on the map (P35, mip_nav's position=tracked): a dot where the robot is tracked and a short arrow the
# way it faces, in magenta with a white rim, at the map picture's own pixels as sent. Magenta, not blue: the sketches are
# drawn in blue or black ink, and a blue mark on a real L4 napkin map was the ink's own hue (the coordinator's look, T1 fix
# pass); magenta is no ink colour of the ladder's maps, and setting K's red arrow is never on the same map (a tracked run is
# refused in setting K). No words are drawn. Its numbers are kept beside the JPEG that carries it (``position_file``),
# where the runner's picture check reads them to draw the mark again on the map as sent.
POSITION_RGB, POSITION_RIM_RGB = (225, 0, 150), (255, 255, 255)
POSITION_DOT_PX, POSITION_ARROW_PX, POSITION_HEAD_PX, POSITION_WIDTH_PX, POSITION_RIM_PX = 10, 46.0, 18.0, 6, 3
POSITION_SUFFIX = ".position.json"
# The fields of the event row a harness writes for each marked map it sends: the JPEG's sha256 and the mark's numbers
# [x, y, facing]. The runner's picture check verifies a marked map only when such a row names its sha256 with the numbers
# kept beside it (mip_nav's ``mip_nav.tracked_position`` rows).
POSITION_ROW_FIELDS = ("picture_sha256", "mark")


def position_box(x: float, y: float) -> tuple[int, int, int, int]:
    """The box (left, top, right, bottom; pixels, inclusive) every mark at (x, y) lies inside, whatever its facing."""
    reach = POSITION_ARROW_PX + POSITION_HEAD_PX + POSITION_WIDTH_PX + POSITION_RIM_PX + 2
    return (math.floor(x - reach), math.floor(y - reach), math.ceil(x + reach), math.ceil(y + reach))


def mark_position(source: str | Path | Image.Image, x: float, y: float, facing_deg: float) -> Image.Image:
    """A copy of a map picture with the tracked position drawn on it: a dot at (x, y) (pixels of the picture) and an arrow
    from it toward ``facing_deg`` (degrees clockwise from the picture's up), each with a white rim; nothing outside
    ``position_box``. ValueError for numbers that are not finite."""
    if not all(math.isfinite(float(v)) for v in (x, y, facing_deg)):
        raise ValueError(f"a position mark takes finite numbers, not {(x, y, facing_deg)!r}")
    if isinstance(source, Image.Image):
        image = source.convert("RGB")
    else:
        with Image.open(source) as opened:
            image = opened.convert("RGB")
    draw = ImageDraw.Draw(image)
    a = math.radians(facing_deg)
    ux, uy = math.sin(a), -math.cos(a)          # image y grows downward
    x1, y1 = x + POSITION_ARROW_PX * ux, y + POSITION_ARROW_PX * uy
    tip = (x1 + POSITION_HEAD_PX * ux, y1 + POSITION_HEAD_PX * uy)
    head = [tip, (x1 - 0.6 * POSITION_HEAD_PX * uy, y1 + 0.6 * POSITION_HEAD_PX * ux),
            (x1 + 0.6 * POSITION_HEAD_PX * uy, y1 - 0.6 * POSITION_HEAD_PX * ux)]
    for colour, grow in ((POSITION_RIM_RGB, POSITION_RIM_PX), (POSITION_RGB, 0)):
        draw.line([(x, y), (x1, y1)], fill=colour, width=POSITION_WIDTH_PX + 2 * grow)
        draw.polygon(head, fill=colour, outline=colour, width=1 + 2 * grow)
        r = POSITION_DOT_PX + grow
        draw.ellipse([x - r, y - r, x + r, y + r], fill=colour)
    return image


def position_file(jpeg_path: str | Path) -> Path:
    """Where the numbers of the position mark a sent map JPEG carries are kept: beside it, its suffix ``POSITION_SUFFIX``."""
    return Path(jpeg_path).with_suffix(POSITION_SUFFIX)


def position_text(x: float, y: float, facing_deg: float) -> str:
    """The numbers of a position mark as its file holds them: {"facing", "point"} as JSON, keys sorted, no spaces."""
    import json
    return json.dumps({"facing": float(facing_deg), "point": [float(x), float(y)]}, sort_keys=True, separators=(",", ":"))


def check_position(text: str) -> tuple[float, float, float]:
    """(x, y, facing) of a position mark's file, read strictly (``position_text``'s form and nothing else); ValueError
    otherwise."""
    import json
    try:
        data = json.loads(text)
        numbers = (float(data["point"][0]), float(data["point"][1]), float(data["facing"]))
    except (ValueError, KeyError, TypeError, IndexError):
        raise ValueError(f"a position mark's file holds {{\"facing\", \"point\"}}, not {text[:80]!r}") from None
    if position_text(*numbers) != text or not all(math.isfinite(v) for v in numbers):
        raise ValueError(f"a position mark's file holds {{\"facing\", \"point\"}} as position_text writes it, not {text[:80]!r}")
    return numbers


def positioned_jpeg(source: str | Path, x: float, y: float, facing_deg: float, out_path: str | Path) -> Path:
    """The map picture at ``source`` (the map as sent, its PNG) with the position mark (``mark_position``) as the map JPEG
    at ``out_path`` (``jpeg_bytes`` at ``MAP_JPEG_QUALITY``, as ``map_jpeg``), with the mark's numbers beside it
    (``position_file``), written first. Written once: a JPEG already there is returned when the numbers beside it are
    these; otherwise ValueError (one path per mark)."""
    out_path, numbers = Path(out_path), position_file(out_path)
    text = position_text(x, y, facing_deg)
    if out_path.exists():
        if not numbers.is_file() or numbers.read_text(encoding="utf-8") != text:
            raise ValueError(f"{out_path} was written with another position mark or none: one path per mark")
        return out_path
    data = jpeg_bytes(mark_position(source, x, y, facing_deg), MAP_JPEG_QUALITY)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    numbers.write_text(text, encoding="utf-8")
    out_path.write_bytes(data)
    return out_path


def start_arrow_counts(picture: str | Path | Image.Image, fx: float, fy: float) -> dict:
    """In ``picture`` (a path or a Pillow image), the pixels whose centres lie within ARROW_CHECK_RADIUS_PX of the point
    (fx, fy), fractions of its width and height (setting K's start, where ``mark_start`` draws the arrow's dot):
    {"arrow": those within L1 distance ARROW_CHECK_L1 of ARROW_RGB, "red": the saturated red ones (R above, G and B
    below RED_SATURATED), "size": [width, height]}."""
    if isinstance(picture, Image.Image):
        image = picture.convert("RGB")
    else:
        with Image.open(picture) as opened:
            image = opened.convert("RGB")
    w, h = image.size
    cx, cy, r = float(fx) * w, float(fy) * h, ARROW_CHECK_RADIUS_PX
    pixels = image.load()
    arrow = red = 0
    for y in range(max(0, int(cy - r) - 1), min(h, int(cy + r) + 2)):
        for x in range(max(0, int(cx - r) - 1), min(w, int(cx + r) + 2)):
            if (x + 0.5 - cx) ** 2 + (y + 0.5 - cy) ** 2 > r * r:
                continue
            pr, pg, pb = pixels[x, y][:3]
            if abs(pr - ARROW_RGB[0]) + abs(pg - ARROW_RGB[1]) + abs(pb - ARROW_RGB[2]) <= ARROW_CHECK_L1:
                arrow += 1
            if pr > RED_SATURATED[0] and pg < RED_SATURATED[1] and pb < RED_SATURATED[2]:
                red += 1
    return {"arrow": arrow, "red": red, "size": [w, h]}


def start_arrow_problem(sent: str | Path, plain: str | Path, start_pose: Mapping[str, Any]) -> str | None:
    """Why the map picture at ``sent`` does not show setting K's start arrow at ``start_pose`` (its fx, fy), or None.
    ``plain`` is the same map sent without the arrow (setting U's picture of it, ``map_picture`` with no start pose):
    near the start (``start_arrow_counts``) the sent picture has at least ARROW_CHECK_MIN_PX of the arrow's colour and at
    most RED_EXCESS_MAX_PX more saturated red pixels than ``plain`` (the JPEG's noise, not an arrow). A missing arrow, an
    arrow of another colour, or the red arrow it replaced fails."""
    fx, fy = float(start_pose["fx"]), float(start_pose["fy"])
    got, base = start_arrow_counts(sent, fx, fy), start_arrow_counts(plain, fx, fy)
    if got["size"] != base["size"]:
        return f"the sent picture is {got['size']} and the map without the arrow {base['size']}: not one map"
    if got["arrow"] < ARROW_CHECK_MIN_PX:
        return (f"{got['arrow']} pixels within {ARROW_CHECK_RADIUS_PX:g} px of the start are the arrow's colour "
                f"{ARROW_RGB}, fewer than {ARROW_CHECK_MIN_PX}: the arrow is not there")
    if got["red"] > base["red"] + RED_EXCESS_MAX_PX:
        return (f"{got['red']} saturated red pixels within {ARROW_CHECK_RADIUS_PX:g} px of the start, the map without the "
                f"arrow {base['red']}, more than {RED_EXCESS_MAX_PX} added: a red arrow is there")
    return None


VIEW_SIZES = {"640x360": (640, 360), "full": None}      # a harness's view_size option: each view fitted within 640 x 360, or the frames
# The map as sent: the largest picture no supported client resizes, one rule for every seat (P24, fw-24), so a pixel a
# model names on it (step's localize) is a pixel of the picture it saw, and every seat sees the same picture. The box
# is Claude's bound alone (``CAP_RULE``):
#   Claude (the Claude CLI and the Anthropic API, every Claude seat): the long edge at most 1568 px and the picture at
#     most about 1.15 megapixels (docs.claude.com/en/docs/build-with-claude/vision, "Evaluate image size"); taken here
#     as 1,150,000 pixels, below the docs' largest unresized square (1092 x 1092 = 1,192,464), so it never binds late.
# Every other supported client takes that box unresized, checked on every result (``cap_problem``):
#   OpenAI (developers.openai.com/docs/guides/images-vision, read 2026-11-08): the models registered here
#     (gpt-6-astra: high 2,500 patches, auto = original; gpt-5.6: auto = original; gpt-5.5: high 2,500 patches and
#     2048 px, original 10,000 patches and 6000 px, auto = original) are patch-based, 32 x 32 px patches counted
#     ceil(W / 32) * ceil(H / 32): high detail keeps a picture with each side <= 2048 and at most 2,500 patches. The
#     "fit 2048 x 2048, then the short side to 768" rule is the tile-based models' only (``TILE_RULE_MODELS``): their
#     box would differ, so a run whose seat model is one is refused (``tile_rule_problem``).
#   The Codex CLI (mip:codex), codex-cli 0.157.0, the version installed here (`codex --version`; source at tag
#     rust-v0.157.0, codex-rs/utils/image/src/lib.rs): mip_code's inside.py sends every picture with _meta
#     {"codex/imageDetail": "original"}, which it limits to 6000 px a side and 10,000 patches (its high detail: 2048
#     and 2,500). These are 0.157.0's: a CLI upgrade needs a recheck (the seat record names the client's version,
#     ``mapnav_agent.seats``; ``CODEX_CLI_CHECKED``).
#   The mini seat sends image_url with no detail ("auto": original or high for the registered OpenAI models, both
#     holding the box); the limits of any other model behind it (Qwen, Gemini, ollama) are not modelled
#     (docs/KNOWN_GAPS.md).
# For a W x H map scaled by s <= 1 (never enlarged): s = min(1, 1568 / max(W, H), sqrt(1,150,000 / (W H))), each side
#   rounded to the nearest pixel, or down when that is past the box. Area C's maps (2000 x 1760) go as 1143 x 1006
#   (s = 0.57158: 1143.16 x 1005.98; 1,149,858 pixels), a 1000 x 2000 portrait as 758 x 1517, a square as 1072 x 1072.
#   Inside the box a picture has at most 1189 patches (897 x 1282), each side at most 1568: far inside OpenAI high
#   detail (2048, 2500) and the Codex CLI's original detail (6000, 10000).
MAP_LONG_MAX_PX = 1568              # Claude
MAP_MAX_PIXELS = 1_150_000          # Claude
CAP_RULE = "claude_vision"          # the rule that sizes the map (map_sent records it)
CODEX_CLI_CHECKED = "0.157.0"       # the Codex CLI version whose limits these are
PATCH_PX = 32                       # OpenAI's patch, and the Codex CLI's
OPENAI_HIGH = (2048, 2500)          # OpenAI patch-based high detail: (each side, patches)
CODEX_ORIGINAL = (6000, 10_000)     # codex-cli 0.157.0, original detail (what mip_code asks for): (each side, patches)
# OpenAI's tile-based models (the images-vision guide, 2026-11-08), deprecated ones included: refused (one box)
TILE_RULE_MODELS = ("gpt-5.1", "gpt-4.1", "gpt-4o", "gpt-4o-mini", "gpt-5", "o1", "o1-pro", "o3")


def patches(width: int, height: int) -> int:
    """The 32 px patches of a ``width`` x ``height`` picture: ceil(W / 32) * ceil(H / 32)."""
    return math.ceil(width / PATCH_PX) * math.ceil(height / PATCH_PX)


def cap_problem(width: int, height: int) -> str | None:
    """Why a client would resize a ``width`` x ``height`` picture, or None: past OpenAI's patch-based high detail
    (``OPENAI_HIGH``) or the Codex CLI's original detail (``CODEX_ORIGINAL``, ``CODEX_CLI_CHECKED``)."""
    n = patches(width, height)
    for name, (side, most) in (("OpenAI high detail", OPENAI_HIGH),
                               (f"codex-cli {CODEX_CLI_CHECKED} original detail", CODEX_ORIGINAL)):
        if max(width, height) > side or n > most:
            return (f"{width} x {height} is past {name}'s no-resize limits (each side <= {side}, {n} patches of "
                    f"{PATCH_PX} px, at most {most})")
    return None


def tile_rule_problem(model: str | None) -> str | None:
    """Why a seat model cannot be sent the map's one box, or None: an OpenAI tile-based model (``TILE_RULE_MODELS``,
    or a dated id of one) fits a picture by another rule (2048, then the short side to 768)."""
    name = str(model or "")
    for tiled in TILE_RULE_MODELS:
        if name == tiled or name.startswith(tiled + "-"):
            return (f"the model {name!r} is an OpenAI tile-based model, which resizes a picture by another rule (fit "
                    f"2048 x 2048, then the short side to 768): every seat is sent the map at one size, Claude's box "
                    f"(P24, fw-24), so it is not run")
    return None


def map_sent_size(width: int, height: int) -> tuple[int, int]:
    """The size a ``width`` x ``height`` map is sent at: the largest of its aspect inside Claude's bound
    (``MAP_LONG_MAX_PX``, ``MAP_MAX_PIXELS``), never enlarged, each side rounded to the nearest pixel (down when that
    is past the bound; at least 1 px); RuntimeError if the result is past another client's limits (``cap_problem``:
    never, under this bound)."""
    if width < 1 or height < 1:
        raise ValueError(f"a picture has a size, not {width} x {height}")
    scale = min(1.0, MAP_LONG_MAX_PX / max(width, height), math.sqrt(MAP_MAX_PIXELS / (width * height)))
    w, h = width, height
    if scale < 1.0:
        w, h = max(1, min(width, round(width * scale))), max(1, min(height, round(height * scale)))
        if not _inside(w, h):
            w, h = max(1, math.floor(width * scale + 1e-9)), max(1, math.floor(height * scale + 1e-9))
        while w > 1 and h > 1 and not _inside(w, h):     # floating point at the edge: never past a bound
            w, h = w - 1, h - 1
    problem = cap_problem(w, h)
    if problem:
        raise RuntimeError(f"the map's sent size: {problem}; the bound above changed and passes it")
    return w, h


def cap_record() -> dict:
    """What map_sent records of the rule that sized the picture (the seat record says which rule it was)."""
    return {"rule": CAP_RULE, "long_edge_max_px": MAP_LONG_MAX_PX, "max_pixels": MAP_MAX_PIXELS,
            "checked": {"openai_high": {"side_px": OPENAI_HIGH[0], "patches": OPENAI_HIGH[1]},
                        "codex_original": {"side_px": CODEX_ORIGINAL[0], "patches": CODEX_ORIGINAL[1],
                                           "codex_cli": CODEX_CLI_CHECKED},
                        "patch_px": PATCH_PX}}


def _inside(w: int, h: int) -> bool:
    return max(w, h) <= MAP_LONG_MAX_PX and w * h <= MAP_MAX_PIXELS


def fit_size(width: int, height: int, size: tuple[int, int]) -> tuple[int, int]:
    """The size a ``width`` x ``height`` picture is fitted to within ``size`` (width, height): its aspect kept, never
    enlarged (the picture's own size when it fits already). The one home of the rule ``fitted`` resizes by, which the
    runner's picture check repeats to recognise a fitted frame (``fit_image``)."""
    scale = min(size[0] / width, size[1] / height)
    if scale >= 1.0:
        return width, height
    return max(1, round(width * scale)), max(1, round(height * scale))


def sent_to_frame(point: Sequence[float], sent: Sequence[int], frame: Sequence[int]) -> tuple[float, float]:
    """A point of a picture as sent, (x, y) from its top-left corner (x right, y down; the edges included: 0 <= x <= W, the
    convention of localize's point on the map picture), as the pixel (u, v) of the frame it was made from, in the frame's own
    pixels by the two sizes: ``sent`` (W, H) and ``frame`` (w, h). Pixel centres: the frame's pixel i covers [i, i + 1) of the
    frame from its corner and its centre is the integer i (the calibration's convention, ``pixel_targets``), so

        u = x * w / W - 0.5,    v = y * h / H - 0.5,

    each held to the frame's first and last pixel centres, [0, w - 1] and [0, h - 1] (a point in the outer half pixel of an
    edge is that edge pixel's). ValueError for a point off the picture or sizes that are not positive."""
    (x, y), (width, height), (frame_w, frame_h) = point, sent, frame
    if not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in (width, height, frame_w, frame_h)):
        raise ValueError(f"picture sizes are positive whole pixels, not {tuple(sent)} and {tuple(frame)}")
    if not (0 <= x <= width and 0 <= y <= height):
        raise ValueError(f"({x}, {y}) is outside the {width} x {height} picture")
    u = min(max(float(x) * frame_w / width - 0.5, 0.0), frame_w - 1.0)
    v = min(max(float(y) * frame_h / height - 0.5, 0.0), frame_h - 1.0)
    return u, v


def fit_image(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    """``image`` fitted within ``size`` (``fit_size``), resized as ``fitted`` resizes it (Pillow's LANCZOS on its RGB),
    or its RGB copy when it fits already."""
    image = image.convert("RGB")
    target = fit_size(*image.size, size)
    return image if target == image.size else image.resize(target, Image.Resampling.LANCZOS)


def fitted(source: str | Path, size: tuple[int, int], out_path: str | Path) -> Path:
    """The picture at ``source`` fitted within ``size`` (width, height), its aspect kept and never enlarged (Pillow's
    LANCZOS, ``fit_image``), as a PNG at ``out_path``; ``source`` itself when it fits already."""
    with Image.open(source) as image:
        if fit_size(*image.size, size) == image.size:
            return Path(source)
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fit_image(image, size).save(out_path, "PNG")
    return out_path


def map_picture(map_path: str | Path, start_pose: Mapping[str, Any] | None, folder: str | Path, *,
                blank: bool = False, route: Sequence[Sequence[float]] | None = None) -> dict:
    """The map the navigator observes, and its record: setting K's start arrow (``mark_start``) on the level's map, or
    in setting U (``start_pose`` None) the level's map as it is, scaled to ``map_sent_size`` (the largest no supported
    client resizes; the PNGs stay in the records), sent as the map JPEG (``jpeg_bytes`` at ``MAP_JPEG_QUALITY``, as
    ``map_jpeg`` encodes), all written under ``folder``. Every file is written from what this call drew: the JPEG too,
    so an earlier file at its path (another picture's encoding) is replaced, never sent (batch A, 26 Nov 2026: a
    write-once JPEG beside a redrawn PNG kept an old arrow):
    {"sent" (the JPEG), "png" (what it encodes), "encoding", "quality", "width", "height", "bytes" (the JPEG's), "cap"
    (``cap_record``: the rule and bounds that sized it)}.
    ``blank``: an all-white picture of the map's size takes the map's place (``map_blank.png``), then marked, fitted and
    sent the same way (the ladder's no-map rung, O40). ``route``: the told route's line (``told_route_line``), drawn on the map
    (``mark_route``, ``map_route.png``) before the start arrow, which it needs, so the arrow lies on top (Stage 2 Phase 0.5,
    arm A); None (the default): no line, every byte as before."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if blank:                               # the map's size, nothing of its picture
        with Image.open(map_path) as image:
            size = image.size
        map_path = folder / "map_blank.png"
        Image.new("RGB", size, (255, 255, 255)).save(map_path, "PNG")
    if route is not None:                   # arm A: the told route's line, under the arrow
        if start_pose is None:
            raise ValueError("a drawn route starts at the start arrow: give the start pose")
        map_path = mark_route(map_path, route, folder / "map_route.png")
    if start_pose is None:                  # setting U: no start pose, no arrow
        base = folder / "map.png"
        with Image.open(map_path) as image:
            image.convert("RGB").save(base, "PNG")
    else:
        base = mark_start(map_path, float(start_pose["fx"]), float(start_pose["fy"]),
                          float(start_pose["heading_map_deg"]), folder / "map_marked.png")
    with Image.open(base) as image:
        size = map_sent_size(*image.size)
        resized = size != image.size
        if resized:
            png = folder / f"{Path(base).stem}_{size[0]}x{size[1]}.png"
            image.convert("RGB").resize(size, Image.Resampling.LANCZOS).save(png, "PNG")
        else:
            png = Path(base)
    sent = png.with_suffix(".jpg")              # from the picture just drawn, every call (never an earlier encoding)
    sent.write_bytes(jpeg_bytes(png, MAP_JPEG_QUALITY))
    with Image.open(sent) as image:
        width, height = image.size
    return {"sent": str(sent), "png": str(png), "encoding": "jpeg", "quality": MAP_JPEG_QUALITY, "width": width,
            "height": height, "bytes": sent.stat().st_size, "cap": cap_record()}
