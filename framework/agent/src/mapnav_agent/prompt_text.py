"""Prompt-text helpers the harnesses share: a folder of Markdown templates with ``## @name`` turn sections, numbers and
bearings in words, the odometry facts in words, the list of the current views, a role's view directions as one phrase
(``directions_words``: a static text names the role's cameras, not a fixed four; ``count_noun``: a count with its
noun, singular for one), and the tidying of the blank lines
that empty optional notes leave. The templates themselves and every sentence in them belong to each harness.

A filled section, the movement values and the view list are tagged pieces (``mapnav_agent.channels.Prompt``): a
section's ``$slots`` take tagged pieces, ``fixed`` words or ints, never a plain str (``channels.fill``).
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from string import Template
from typing import Any, Mapping, Sequence

from .channels import Prompt, fill, join, tag

SECTION = re.compile(r"^## @(\w+)\s*$", re.MULTILINE)   # a turn section's header line in a turns file


class TemplateFolder:
    """A harness's prompt templates: whole files (``text``) and the ``## @name`` sections of a turns file
    (``section``), each read once."""

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self._texts: dict[str, str] = {}
        self._sections: dict[str, dict[str, str]] = {}

    def text(self, name: str) -> str:
        if name not in self._texts:
            self._texts[name] = (self.folder / name).read_text(encoding="utf-8")
        return self._texts[name]

    def sections(self, name: str) -> dict[str, str]:
        if name not in self._sections:
            parts = SECTION.split(self.text(name))
            self._sections[name] = {key: body.strip("\n") for key, body in zip(parts[1::2], parts[2::2])}
        return self._sections[name]

    def section(self, name: str, section: str, **values: object) -> Prompt:
        """Fill one section of the turns file ``name``; every ``$name`` of the section must be given, each a tagged
        piece, fixed words or an int (``channels.fill``)."""
        return fill(Template(self.sections(name)[section]), **values)


def number(value: float) -> str:
    """Render a budget number without a spurious '.0'."""
    return f"{value:g}"


COUNT_WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve")


def whole_number(value: float) -> int | float:
    """A number as a tool's result shows it: a whole number without its ".0"."""
    return int(value) if float(value).is_integer() else value


def turned_words(asked: float, turned: float | None) -> int | None:
    """The degrees a turn turned as step's result says them: whole degrees, and a half turn (a reported 180 or -180 in
    whole degrees: the controller reports a turn of 180 as -180, the same half turn) with the sign of the turn asked,
    whatever was asked (an asked 179.4 reported as -179.9 reads 180); None when the controller said none."""
    if turned is None:
        return None
    whole = round(float(turned))
    if abs(whole) == 180:
        return int(math.copysign(180, float(asked)))
    return whole


def start_pose_words(pose: Mapping[str, Any]) -> dict[str, str]:
    """A pose on the map as a text words it (setting K's start pose, ``start_pose_map``, the oracle row's true pose):
    fx and fy in percent of the map's width and height (one decimal, no trailing zero; a position past the map's edge as
    it is, below 0 or above 100, and never "-0"), the heading in whole degrees clockwise from map-up, in [0, 360)."""
    return {"fx": number(round(100 * float(pose["fx"]), 1) + 0.0), "fy": number(round(100 * float(pose["fy"]), 1) + 0.0),
            "h": str(round(float(pose["heading_map_deg"])) % 360)}


def count_word(n: int) -> str:
    """A small count in words ("four"); digits past ``COUNT_WORDS``."""
    return COUNT_WORDS[n] if 0 <= n < len(COUNT_WORDS) else str(n)


def count_noun(n: int, noun: str, plural: str | None = None, *, in_words: bool = False) -> str:
    """A count with its noun, the noun part of the slot so one camera reads right: "4 camera views", "1 camera view"
    (``plural`` defaults to ``noun + "s"``); ``in_words``: the count as ``count_word`` says it, "four camera views",
    "one camera view"."""
    return f"{count_word(n) if in_words else n} {noun if n == 1 else (plural or noun + 's')}"


def directions_words(directions: Sequence[str], *, last: str = " and ") -> str:
    """The direction labels of a role's views as one phrase for a static text: "ahead, right, behind and left" (or,
    with ``last=", "``, "ahead, right, behind, left"). A label that holds a comma (a pitched camera: "ahead, 30° down")
    makes "; " the separator throughout, so the labels stay apart. ValueError for no label."""
    labels = [str(d) for d in directions]
    if not labels:
        raise ValueError("a role is shown at least one camera")
    if len(labels) == 1:
        return labels[0]
    sep = "; " if any("," in label for label in labels) else ", "
    return sep.join(labels[:-1]) + (sep if last == ", " else last) + labels[-1]


def signed(deg: float) -> str:
    """A bearing in words-ready form: "0°", "180°", otherwise with an explicit sign (CW+)."""
    whole = round(deg)
    return f"{abs(whole)}°" if whole in (0, 180, -180) else f"{whole:+d}°"


def view_list(views: Sequence[Any]) -> Prompt:
    """The current views in attached order: number, view id, bearing and size; each line ``rgb:<its view id>`` (the
    view id is the camera's id: frames carry ``camera_id``)."""
    lines = []
    for i, view in enumerate(views, 1):
        w, h = view.calibration.get("width"), view.calibration.get("height")
        size = f", {w} x {h} px" if w and h else ""
        lines.append(tag(f"rgb:{view.view_id}", f"{i}. {view.view_id}: bearing {signed(view.bearing_deg)}{size}"))
    return join("\n", lines)


def tidy(text):
    """Drop the blank lines left by empty optional notes (a str, or a Prompt's text with its pieces)."""
    if isinstance(text, Prompt):
        return text.map_text(tidy)
    lines, blank = [], False
    for line in text.strip().splitlines():
        if line.strip() or not blank:
            lines.append(line.rstrip())
        blank = not line.strip()
    return "\n".join(lines) + "\n"
