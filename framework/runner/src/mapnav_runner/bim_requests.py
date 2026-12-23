"""A BIM floor's request sentences (DECISIONS fw-53 (4), fw-33; owner decisions O27, O45, O50): each goal the numbered
plan (M0, level ``L0``, ``bim_numbered``) numbers is asked for by its number, by one rule from M0's labels:

    Please take me to <noun> <number>.

``<number>`` is the text of the goal's label on M0 (``truth/L0/labels.json``: the place's own name, a number);
``<noun>`` is what the floor's places are (``noun_of``): ``room`` for the rooms of the plan, ``apartment`` for the
units of a places file (the owner's word, fw-56: the floors with a places file are apartment buildings). The number is the goal's own name on the map, which the request check takes out before it refuses
digits and other places' names (O45, ``area_requests.problems``), so no rule of the check changes. No model drafts
the sentences and no blind reader reads them: their words are this rule's, the same on every floor. The owner
approves them as every request sentence (O27, MAINTAINING 9.3); until then the rows carry none
(``area_requests.request_of``), and a run of their episodes is refused.

    ./mapnav area number <A> --draft-requests FILE   the floor's request file: the rule's sentence for each goal of
                                                     its pinned episodes M0 numbers, approved null (for the owner)
    ./mapnav area draw <A> --pin --requests FILE     FILE pinned over the pinned episodes (``bim_episodes.draw``):
                                                     its sentences must be the rule's and pass the request check;
                                                     the rows carry them once FILE names the owner's approval
    ./mapnav area draw <A> --requests FILE           another machine: the pinned file placed in its store

The file is ``area_requests``' (``requests.json`` in the area's store folder, a method input), pinned by its sha256 in
the manifest's ``requests`` with the DECISIONS id of the owner's approval, or null while it awaits it. A goal M0 does
not number gets no sentence, so its episodes stay pending. Nothing here is in the draw's hashed code
(``bim_episodes.DRAW_CODE``): the sentences reach the rows only through the pinned file (``area_requests.request_of``).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from . import area_requests

FILE = area_requests.FILE
NOUNS = ("room", "apartment")
RULE = ("\"Please take me to <noun> <number>.\": <number> the text of the goal's label on the numbered plan (M0), "
        "<noun> \"room\" for a room of the plan and \"apartment\" for a unit of a places file; a goal M0 does not "
        "number gets no sentence (mapnav_runner.bim_requests)")
MADE_BY = ("made by rule from M0's labels (mapnav_runner.bim_requests): no model drafted these sentences and no "
           "second reader read them")


def noun_of(manifest: dict) -> str:
    """What the floor's places are called in its sentences: ``apartment`` where it pins a places file of units
    (``bim_areas.unit_pins``), else ``room`` (the plan's rooms)."""
    from .bim_areas import unit_pins
    return "apartment" if unit_pins(manifest) else "room"


def sentences(labels_doc: dict, goal_ids: Sequence[str], noun: str) -> Dict[str, str]:
    """{goal id: its sentence} for each goal of ``goal_ids`` that M0 numbers (a label of ``labels_doc`` whose target it
    is), by the rule (module docstring); a goal M0 does not number gets none."""
    if noun not in NOUNS:
        raise ValueError(f"{noun!r} is not a noun of the rule ({', '.join(NOUNS)})")
    numbers = {lab["target"]: lab["text"] for lab in labels_doc.get("labels") or []}
    return {g: f"{area_requests.FRAME}{noun} {numbers[g]}." for g in sorted(set(goal_ids)) if g in numbers}


def names(labels_doc: dict) -> area_requests.Names:
    """What a floor's sentences are checked against (``area_requests.Names``, O50): every label on its maps, its text
    and its target (M0's: the design plan names no place); no area name (a floor's id is no name on its map)."""
    return area_requests.Names(labels=tuple((lab["text"], lab["target"]) for lab in labels_doc.get("labels") or []))


def document(area: str, labels_doc: dict, goal_ids: Sequence[str], noun: str, labels_sha256: str) -> dict:
    """The floor's request file as the rule makes it (``area_requests``' form), approved null."""
    return {"schema_version": area_requests.SCHEMA, "area": area,
            "sentences": sentences(labels_doc, goal_ids, noun),
            "second_reader": {"made_by": MADE_BY, "rule": RULE, "noun": noun, "m0_labels_sha256": labels_sha256},
            "approved": None}


def file_bytes(doc: dict) -> bytes:
    return (json.dumps(doc, indent=1, sort_keys=True, ensure_ascii=False) + "\n").encode()


def problems(doc, area: str, labels_doc: dict, goal_ids: Sequence[str], noun: str,
             required: Optional[Sequence[str]] = None) -> List[str]:
    """What is wrong with a request file for the floor (empty: nothing): ``area_requests.check_file``'s problems (its
    form, its goals, each sentence's request check against M0's labels), then each sentence that is not the rule's and
    each goal of ``required`` (default: every goal) that M0 numbers and the file holds no sentence for. A closure
    trip's goal (``bim_closures``) is a goal of the floor that may lack one: its rows stay pending
    (``area_requests.request_of``) while the floor's own trips' goals are required."""
    out = area_requests.check_file(doc, list(goal_ids), names(labels_doc), area)
    if out:
        return out
    want, got = sentences(labels_doc, goal_ids, noun), doc["sentences"]
    need = set(goal_ids if required is None else required)
    out += [f"goal {g}: {got[g]!r} is not the rule's {want.get(g)!r}" for g in sorted(got) if got[g] != want.get(g)]
    out += [f"goal {g}: M0 numbers it and the file holds no sentence for it" for g in sorted(want)
            if g not in got and g in need]
    return out


def read_file(path: Path, manifest: dict, *, pin: bool) -> Tuple[bytes, dict]:
    """(bytes, document) of a request file given to the draw: with ``pin`` any file (checked by the draw), without it
    the file the manifest pins (its sha256); AreaRefused otherwise."""
    from .bim_areas import AreaRefused
    try:
        raw = Path(path).read_bytes()
    except OSError as exc:
        raise AreaRefused(f"the request file {path} cannot be read: {exc.strerror or exc}") from None
    want = (manifest.get("requests") or {}).get("sha256")
    if not pin and hashlib.sha256(raw).hexdigest() != want:
        raise AreaRefused(f"{path} has sha256 {hashlib.sha256(raw).hexdigest()}, the manifest of {manifest['area']} "
                          f"pins {want or 'no request file'}: without --pin, --requests places the pinned request "
                          "file (a new one is pinned with --pin)")
    try:
        return raw, json.loads(raw)
    except ValueError as exc:
        raise AreaRefused(f"{path} is not JSON: {exc}") from None


def stored(area: str, manifest: dict, folder: Path) -> Optional[dict]:
    """The floor's pinned request file from its store, checked against its pin; None where the manifest pins none;
    AreaRefused where the store lacks it or holds other bytes."""
    from .bim_areas import AreaRefused
    pin = manifest.get("requests")
    if not pin:
        return None
    path = folder / FILE
    if not path.is_file():
        raise AreaRefused(f"{path} is missing: place the floor's pinned request file (./mapnav area draw {area} "
                          "--requests FILE, the file of sha256 " + str(pin.get("sha256")) + ")")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin.get("sha256"):
        raise AreaRefused(f"{path} has sha256 {hashlib.sha256(raw).hexdigest()}, the manifest of {area} pins "
                          f"{pin.get('sha256')}")
    return json.loads(raw)


def _pinned_goal_ids(area: str, manifest: dict, folder: Path, own: bool = False) -> List[str]:
    """The goals of the floor's pinned episodes, from its store's file checked against the pin (its sha256 only: a
    request file is drafted for the pinned goals, also while the draw's keys have moved); with ``own`` only its own
    trips' (no closure trip's, ``bim_closures``)."""
    from mapnav_eval.jsonl import jsonl_lines
    from .bim_areas import AreaRefused
    from .bim_episodes import episodes_rel
    ep = manifest.get("episodes") or {}
    if not ep.get("rows"):
        raise AreaRefused(f"area {area} pins no episodes: there is no goal to ask for")
    path = folder / episodes_rel(manifest["split"])
    raw = path.read_bytes() if path.is_file() else b""
    if hashlib.sha256(raw).hexdigest() != ep.get("sha256"):
        raise AreaRefused(f"{path} is not the episodes file the manifest of {area} pins: ./mapnav area draw {area}")
    rows = [json.loads(line) for line in jsonl_lines(raw.decode()) if line.strip()]
    return sorted({r["goal"]["destination_id"] for r in rows if not (own and r.get("closure"))})


def _m0_labels(area: str, manifest: dict, folder: Path) -> Tuple[dict, str]:
    """(M0's labels, their pinned sha256), the level's files checked and never stale (``bim_numbered.level_files``)."""
    from .bim_numbered import LABELS, level_files, pins_of
    files = level_files(area, manifest, folder)
    return json.loads(Path(files["labels"]).read_text()), pins_of(manifest)[LABELS]["sha256"]


def draft(area: str, machine=None) -> Tuple[bytes, dict]:
    """``./mapnav area number <A> --draft-requests FILE``: (bytes, document) of the floor's request file as the rule
    makes it for the goals of its pinned episodes and its pinned M0, approved null."""
    from . import bim_areas
    machine = machine if machine is not None else bim_areas._machine()
    manifest = bim_areas.read_manifest(area)
    folder = bim_areas.root(area, machine, manifest)
    labels, labels_sha = _m0_labels(area, manifest, folder)
    doc = document(area, labels, _pinned_goal_ids(area, manifest, folder), noun_of(manifest), labels_sha)
    if not doc["sentences"]:
        raise bim_areas.AreaRefused(f"area {area}: M0 numbers none of its episodes' goals, so no request is drafted")
    return file_bytes(doc), doc


def check_line(area: str, manifest: dict, folder: Optional[Path]) -> Tuple[str, str]:
    """The area check's line of the request sentences: PENDING while no numbered plan or no request file is pinned,
    while this store lacks the pinned file, or while the owner has not approved it; FAIL when the store's file is not
    the pinned one or fails the checks (``problems``); PASS when it is approved and passes them."""
    from . import bim_areas
    from .bim_numbered import NUMBERED
    pin = manifest.get("requests")
    if (manifest.get("levels") or {}).get(NUMBERED) is None:
        return bim_areas.PENDING, (f"no numbered plan (M0) pinned: a request names its goal by its number on M0 "
                                   f"(O27, fw-33; ./mapnav area number {area} --pin first)")
    if not pin:
        return bim_areas.PENDING, (f"no request file pinned: ./mapnav area number {area} --draft-requests FILE "
                                   "makes M0's sentences for the owner, and ./mapnav area draw "
                                   f"{area} --pin --requests FILE pins them (O27, fw-53 (4))")
    if folder is None or not (folder / FILE).is_file():
        return bim_areas.PENDING, f"this store holds no request file: ./mapnav area draw {area} --requests FILE"
    try:
        doc = stored(area, manifest, folder)
        labels, _ = _m0_labels(area, manifest, folder)
        goals = _pinned_goal_ids(area, manifest, folder)
        found = problems(doc, area, labels, goals, noun_of(manifest),
                         required=_pinned_goal_ids(area, manifest, folder, own=True))
    except bim_areas.AreaRefused as exc:
        return bim_areas.FAIL, str(exc)
    if found:
        return bim_areas.FAIL, "; ".join(found)
    n = len(doc["sentences"])
    if not area_requests.approved(doc):
        return bim_areas.PENDING, (f"{n} sentences pinned, awaiting the owner's yes (O27): " +
                                   "; ".join(doc["sentences"][g] for g in sorted(doc["sentences"])))
    numbers = {lab["target"]: lab["text"] for lab in labels.get("labels") or []}
    waiting = sorted(numbers[g] for g in set(sentences(labels, goals, noun_of(manifest))) - set(doc["sentences"]))
    said = f"{n} sentences, approved ({doc['approved']['decision']}, {doc['approved']['date']})"
    if waiting:                              # closure trips' goals without a sentence: their rows stay pending
        return bim_areas.PENDING, (f"{said}; the closure trips' goals numbered {', '.join(waiting)} on M0 have no "
                                   f"sentence yet, so their rows wait for the owner's (O27: ./mapnav area number "
                                   f"{area} --draft-requests FILE, then ./mapnav area draw {area} --pin --requests "
                                   "FILE)")
    return bim_areas.PASS, said
