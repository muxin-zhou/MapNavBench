"""What a vision tool is told about a route target: the map's own words for it, with no metric distance (hm_rd Stage
0's ``template_chain`` and ``clean``, without its walker wording).

A target is named by the level parse's label of its node and the node's other names (``Target.label``,
``Target.names``: ``labels.named_target`` reads them from the parse). ``describe`` gives the tool-facing description:
the target's kind, its label, its other names and, for a target that is not the destination, the next target's
label (what lies beyond it: the "too far" cue). Every text is cleaned of metric distances (``find_distances``: "about
30 m", "a few metres", a bare "metres"), so a map label that holds one cannot hand the tool a distance; each phrase
dropped is listed apart, on the evaluation side.
"""
from __future__ import annotations

import re
from typing import List, Optional, Sequence

_UNITS = r"(?:m|metres?|meters?|km|kilometres?|kilometers?|yards?|yd|feet|foot|ft)"
_NUMBER = r"\d+(?:[.,]\d+)?(?:\s*(?:-|–|to)\s*\d+(?:[.,]\d+)?)?"
_NUMBER_WORDS = (r"(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|thirty|forty|"
                 r"fifty|sixty|seventy|eighty|ninety|hundred|a hundred|a few|several|a couple of)")
_PATTERNS = (
    re.compile(rf"\b{_NUMBER}\s*{_UNITS}\b", re.IGNORECASE),
    re.compile(rf"\b{_NUMBER_WORDS}\s+{_UNITS}\b", re.IGNORECASE),
    # bare unit words; not "yard", which is also an ordinary word in place names ("Walled yard")
    re.compile(r"\b(?:metres?|meters?|kilometres?|kilometers?)\b", re.IGNORECASE),
)


def find_distances(text: Optional[str]) -> List[str]:
    """The metric-distance phrases in ``text``, in order, without overlaps."""
    if not text:
        return []
    spans: list = []
    for pattern in _PATTERNS:
        for match in pattern.finditer(text):
            if not any(match.start() < end and start < match.end() for start, end in spans):
                spans.append((match.start(), match.end()))
    return [text[start:end] for start, end in sorted(spans)]


def clean(text: Optional[str], dropped: list) -> Optional[str]:
    """``text`` without its metric distances (each one appended to ``dropped``); None when nothing is left."""
    if text is None:
        return None
    for phrase in find_distances(text):
        text = text.replace(phrase, " ")
        dropped.append(phrase)
    return " ".join(text.split()) or None


def _norm(name: str) -> str:
    return " ".join(str(name).split()).casefold()


def describe(kind: str, label: str, names: Sequence[str] = (), next_label: Optional[str] = None) -> dict:
    """{"description": what the tool is told (kind, label, names, too_far), "dropped_distance_phrases": [...]}."""
    dropped: list = []
    shown = clean(label, dropped)
    others = []
    for name in names:
        text = clean(name, dropped)
        if text and _norm(text) != _norm(shown or "") and _norm(text) not in map(_norm, others):
            others.append(text)
    too_far = None if kind == "destination" else clean(next_label, dropped)
    return {"description": {"kind": kind, "label": shown, "names": others, "too_far": too_far},
            "dropped_distance_phrases": dropped}
