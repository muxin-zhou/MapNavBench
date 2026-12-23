"""The option route_form (Stage 2 Phase 0.5, experiments/stage2_phase05_diag_spec.md): how the start and its route row
(``oracle-start-route``, O105) tells its route. Its value ``list`` (the default) is R1, the row as batch A ran it, every byte as
before; the other three are the diagnostic arms, each changing one thing from R1:

- ``drawn`` (arm A, hypothesis H-a, prompt clutter): the route drawn over the map picture as a magenta line from the blue arrow
  through the told route's points (``mapnav_agent.pictures.told_route_line``, ``map_picture(route=...)``), and the briefing's route
  paragraph replaced by one sentence that says so (``DRAWN_PARAGRAPH``): the route's form, drawn, not written;
- ``suggested`` (arm B, H-b, rigid adherence): R1's paragraph, its points unchanged, told as a suggestion to check against what
  the camera views show (``SUGGESTED_PARAGRAPH``): the route's standing, advice, not an order;
- ``checkpoints`` (arm C, H-c, visual verification): R1's paragraph, each point a checkpoint to confirm by sight before going on,
  and to name when confirmed (``CHECKPOINTS_PARAGRAPH``): a check at every point.

The told route itself, its text and its points, is the relay's in every arm (the owner's approved text, O27; ``told_route``): the
arms change only the words around it and, in ``drawn``, its form. The briefing is ``map2world_k_route``'s own (MIP's file stays
byte for byte): its ``system`` text with R1's paragraph (``ROUTE_PARAGRAPH``, there once) replaced by the arm's, passed as the
override ``prompts.system`` (``route_form_system``), as the map gap and the trip rules pass theirs.

Approved by the owner on 8 Dec 2026 for diagnostic rows (O107; MAINTAINING 9.3, O27). They live in the agent core beside the other gated words
(``mapnav_agent.tools``: ``DRAWN_PARAGRAPH``, ``SUGGESTED_PARAGRAPH``, ``CHECKPOINTS_PARAGRAPH``), behind a switch of their own,
``mapnav_agent.tools.ROUTE_FORM_WORDS_APPROVED``, True since O107: while it is False, the plan's option check, navigate and the trip refuse every value but ``list`` (``route_form_refusal``),
before any record, so no model reads them. ``route_form_model_words`` lists every text an arm can send, held by its sha256
(``route_form_model_words_sha256``, the sha256 O107 names); the owner's yes opened the switch in a commit of its own.
A value other than ``list`` needs the start and its route row, a shown map, no map gap and the trip rules untold (each of those
changes the same briefing text), and ``drawn`` the method's reading (map_text parse: the route's named points are drawn where it
places them)."""
from __future__ import annotations

from typing import Any, Mapping

from mapnav_agent import tools as agent_tools
from mapnav_agent.tools import (ROUTE_FORM_ARMS, ROUTE_FORM_PARAGRAPHS, ROUTE_FORM_VALUES, ROUTE_PARAGRAPH,
                                route_form_model_words_sha256, route_form_offer_problems)

ROUTE_FORM_ROW = "route_form {value} tells the start and its route row's route another way: it needs the setting oracle-start-route"
ROUTE_FORM_ALONE = ("route_form {value} rewrites the start and its route row's briefing: it is refused with map_gap {map_gap} or "
                    "trip_rules {trip_rules}, which rewrite the same text")
ROUTE_FORM_NO_MAP = "route_form {value} tells the route on the map: it needs a shown map (map_condition shown)"
ROUTE_FORM_NO_READING = ("route_form drawn draws the told route's named points where the method's reading places them: it needs "
                         "map_text parse")


def route_form_refusal(value: str, *, setting: str | None = None, map_condition: str = "shown", map_text: str = "parse",
                       map_gap: str = "off", trip_rules: str = "untold") -> None:
    """Refused (``mapnav_toolkit.refusal.Refused``), naming why, when a run of route_form ``value`` cannot be made, in this order: its words
    switched off; a setting other than the start and its route row (``setting`` None: not known here, the plan's options do not name
    it; navigate and the trip know it); no shown map; a map gap or the trip rules (they rewrite the same briefing); drawn without the
    method's reading. Nothing for ``list``. ValueError for a value that is none of ``ROUTE_FORM_VALUES``."""
    from mapnav_toolkit.refusal import Refused
    if value not in ROUTE_FORM_VALUES:
        raise ValueError(f"route_form is one of {list(ROUTE_FORM_VALUES)}, not {value!r}")
    if value == ROUTE_FORM_VALUES[0]:
        return
    gate = route_form_offer_problems()
    if gate:
        raise Refused(f"route_form {value}: " + "; ".join(gate))
    if setting is not None and setting != "oracle-start-route":
        raise Refused(ROUTE_FORM_ROW.format(value=value))
    if map_condition != "shown":
        raise Refused(ROUTE_FORM_NO_MAP.format(value=value))
    if map_gap != "off" or trip_rules != "untold":
        raise Refused(ROUTE_FORM_ALONE.format(value=value, map_gap=map_gap, trip_rules=trip_rules))
    if value == "drawn" and map_text != "parse":
        raise Refused(ROUTE_FORM_NO_READING)


def route_form_system(system: str, value: str) -> str:
    """The start and its route row's ``system`` text (``trip.briefing_system("map2world_k_route")``) with R1's route paragraph
    (``ROUTE_PARAGRAPH``, there once) replaced by the arm's. ValueError for ``list`` (its text is the file's own), while the words
    are switched off, and when the paragraph is not there once (ours: MIP's layout moved)."""
    if value not in ROUTE_FORM_PARAGRAPHS:
        raise ValueError(f"route_form {value!r} has no paragraph of its own: one of {sorted(ROUTE_FORM_PARAGRAPHS)}")
    gate = route_form_offer_problems()
    if gate:
        raise ValueError("; ".join(gate))
    lines = system.split("\n")
    if lines.count(ROUTE_PARAGRAPH) != 1:
        raise ValueError(f"the briefing's system text holds R1's route paragraph {lines.count(ROUTE_PARAGRAPH)} times, not once")
    at = lines.index(ROUTE_PARAGRAPH)
    return "\n".join([*lines[:at], getattr(agent_tools, ROUTE_FORM_PARAGRAPHS[value]), *lines[at + 1:]])


def route_form_record(value: str, line: Any = None) -> dict:
    """result.json's ``route_form`` of an arm's run: its value, its arm, the sha256 of the arms' words, and under drawn the line's
    points as drawn (fractions of the map)."""
    out: dict = {"value": value, "arm": ROUTE_FORM_ARMS[value], "words_sha256": route_form_model_words_sha256()}
    if line is not None:
        out["line"] = [[round(float(x), 6), round(float(y), 6)] for x, y in line]
    return out


def route_line(told_route: str, topology_text: str, start_pose: Mapping[str, Any]) -> list:
    """The drawn route's points (``mapnav_agent.pictures.told_route_line``): the start pose's point, then the told route's points,
    its named nodes where the method's reading (``topology_text``, the parse it reads, byte for byte: a raw parse's ``nodes``, or a
    wrapped hm3-map-1 artifact's ``topology.nodes``) places them, read as the runner's picture check reads the level's parse."""
    import json
    from mapnav_agent.pictures import told_route_line
    data = json.loads(topology_text)
    topology = data.get("topology") if data.get("schema_version") == "hm3-map-1" else data
    return told_route_line(told_route, (topology or {}).get("nodes") or [], start_pose)
