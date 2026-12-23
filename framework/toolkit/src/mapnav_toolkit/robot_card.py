"""Robot cards: what a navigator is told about the robot it plans routes for (framework/toolkit/ROBOT_CARDS.md).

A card holds facts, not verdicts: the body, from the maker's specification and the simulation asset, and the walking
policy the robot is equipped with, from what that policy was trained and tested on. The navigator must work out from
them which ways the robot can use. Every fact cites its source. The card's `limits` (stairs, step heights, slopes, ...
each a declared or measured value with its source) reach the navigator only in the ablation that shows them
(`show_limits`); the evaluation side scores route choices against them. A card is hardware configuration: it holds no
scene data, no route and no truth. Its `environments` say where it may be used (simulation, real world), with their
source; it never reaches the navigator, and a simulated run refuses a card that is not for simulation.

Card numbers are about the body (its size, the step heights it handles), never about the way. A card reaches only
the navigator: no executor-facing or Jev-facing text receives it.

The repository's cards are `data/robots/cards/<id>.json`. `card_path` resolves a card given as an id or as a path; the
runner and the evaluation tools use it, and every caller loads the card with `load_card`, which refuses anything that
does not follow `mapnav.robot_card/1`.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

from .contracts import ContractError, strict_json_loads
from .repository import REPO

CARD_SCHEMA = "mapnav.robot_card/1"
# the repository's cards (mapnav_toolkit.repository: its root marker, or MAPNAV_REPO); None outside a repository
CARDS_DIR = None if REPO is None else REPO / "data" / "robots" / "cards"
KINDS = ("point", "wheeled", "legged", "humanoid")
KIND_WORDS = {"point": "an ideal point robot", "wheeled": "a wheeled robot", "legged": "a four-legged robot",
              "humanoid": "a two-legged humanoid robot"}
DOOR_MODES = ("push_open", "open_doorways_only")
# fw-27 (1), fw-32 (e): a run offering the door action (open_door) is not told a card's "Doors: it passes only doorways
# that are already open.": it is told this line in its place (the owner's yes of 2026-11-10, MAINTAINING 9.3), for
# every card whose limits.doors is open_doorways_only (fw-32 names the Go2's card; the other three are the
# coordinator's reading, docs/DECISIONS.md "Pending review"). A push_open card keeps its line; a run without the door
# action reads every card's limits as before.
OPEN_DOOR_CARD_LINE = "Doors: it can open a closed door in front of it with the open_door action."
ENVIRONMENTS = ("simulation", "real_world")
# The declared limits a card may give (all optional). Each is {"value": ..., "source": "..."}.
LIMIT_KINDS: dict[str, Any] = {
    "stairs": bool,                 # climbs and descends flights of stairs
    "max_step_up_m": float,         # a single level change it steps or drives up
    "max_step_down_m": float,       # ... and down
    "max_slope_deg": float,         # the steepest slope or ramp it walks or drives
    "rough_ground": bool,           # grass, gravel, uneven open ground
    "doors": DOOR_MODES,            # opens a closed door, or passes only doorways that are already open
    "lift": bool,                   # calls and rides a lift by itself
    "escalator": bool,              # rides an escalator
}
CARD_FIELDS = frozenset({"schema", "id", "name", "kind", "summary", "environments", "body", "policy", "limits"})


class CardError(ValueError):
    """A robot card that does not follow `mapnav.robot_card/1`, or a card that cannot be found."""


@dataclass(frozen=True)
class Fact:
    text: str
    source: str


@dataclass(frozen=True)
class Limit:
    value: Any
    source: str


@dataclass(frozen=True)
class RobotCard:
    id: str
    name: str
    kind: str
    summary: str
    body: tuple[Fact, ...]
    policy_name: str
    policy: tuple[Fact, ...]
    limits: Mapping[str, Limit]
    environments: tuple[str, ...]    # where the card may be used (ENVIRONMENTS)
    sha256: str                      # of the card file's canonical JSON

    def text(self, *, show_limits: bool = False, door_action: bool = False) -> str:
        """The card as the navigator reads it: name, kind, body facts, policy facts; limits only when shown.
        ``door_action``: the run offers the door action (open_door), which changes the doors' line of a shown limit
        (``limit_words``). Sources are provenance and stay out of the prompt."""
        lines = [f"{self.name}: {KIND_WORDS[self.kind]}. {self.summary}".strip(), "", "Its body:"]
        lines += [f"- {fact.text}" for fact in self.body]
        lines += ["", f"Its walking policy ({self.policy_name}):"]
        lines += [f"- {fact.text}" for fact in self.policy]
        if show_limits and self.limits:
            lines += ["", "Its declared limits:"]
            lines += [f"- {limit_words(name, entry.value, door_action=door_action)}" for name, entry in self.limits.items()]
        return "\n".join(lines)

    def summary_dict(self) -> dict:
        """What the records keep about the card (its identity, not its text)."""
        return {"id": self.id, "name": self.name, "kind": self.kind, "sha256": self.sha256,
                "limits": {name: entry.value for name, entry in self.limits.items()}}


def limit_words(name: str, value: Any, *, door_action: bool = False) -> str:
    """One declared limit in plain words. ``door_action``: the run offers open_door, so a card that passes only open
    doorways is told ``OPEN_DOOR_CARD_LINE`` in place of that line (fw-32 (e)); no other line moves."""
    if name == "stairs":
        return "Stairs: it can climb and descend them." if value else "Stairs: it cannot use them."
    if name == "max_step_up_m":
        return f"A single step or kerb up: at most {value:g} m."
    if name == "max_step_down_m":
        return f"A single step or kerb down: at most {value:g} m."
    if name == "max_slope_deg":
        return f"Slopes and ramps: at most {value:g} degrees."
    if name == "rough_ground":
        return ("Rough open ground (grass, gravel): it can cross it." if value
                else "Rough open ground (grass, gravel): it cannot cross it.")
    if name == "doors":
        if value == "push_open":
            return "Doors: it can push a closed door open."
        return OPEN_DOOR_CARD_LINE if door_action else "Doors: it passes only doorways that are already open."
    if name == "lift":
        return "Lifts: it can call and ride one by itself." if value else "Lifts: it cannot use one by itself."
    if name == "escalator":
        return "Escalators: it can ride them." if value else "Escalators: it cannot ride them."
    raise CardError(f"unknown limit {name!r}")


def _text(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise CardError(f"{where} must be a non-empty string")
    return value.strip()


def _facts(rows: Any, where: str) -> tuple[Fact, ...]:
    if not isinstance(rows, list) or not rows:
        raise CardError(f"{where} must be a non-empty list of facts")
    out = []
    for i, row in enumerate(rows):
        if not isinstance(row, Mapping) or set(row) != {"text", "source"}:
            raise CardError(f"{where}[{i}] must have exactly the fields text and source")
        out.append(Fact(_text(row["text"], f"{where}[{i}].text"), _text(row["source"], f"{where}[{i}].source")))
    return tuple(out)


def _limit(name: str, row: Any) -> Limit:
    if name not in LIMIT_KINDS:
        raise CardError(f"unknown limit {name!r} (known: {sorted(LIMIT_KINDS)})")
    if not isinstance(row, Mapping) or set(row) != {"value", "source"}:
        raise CardError(f"limits.{name} must have exactly the fields value and source")
    kind, value = LIMIT_KINDS[name], row["value"]
    if kind is bool:
        if not isinstance(value, bool):
            raise CardError(f"limits.{name} must be true or false")
    elif kind is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise CardError(f"limits.{name} must be a non-negative number")
        value = float(value)
    elif value not in kind:
        raise CardError(f"limits.{name} must be one of {list(kind)}")
    return Limit(value, _text(row["source"], f"limits.{name}.source"))


def _environments(row: Any) -> tuple[str, ...]:
    if not isinstance(row, Mapping) or set(row) != {"value", "source"}:
        raise CardError("environments must have exactly the fields value and source")
    value = row["value"]
    if not (isinstance(value, list) and value and len(set(value)) == len(value) and set(value) <= set(ENVIRONMENTS)):
        raise CardError(f"environments.value must be a non-empty list of distinct values from {list(ENVIRONMENTS)}")
    _text(row["source"], "environments.source")
    return tuple(value)


def card_from_dict(data: Mapping[str, Any], *, sha256: str | None = None) -> RobotCard:
    if not isinstance(data, Mapping) or data.get("schema") != CARD_SCHEMA:
        raise CardError(f"not a {CARD_SCHEMA} card")
    unknown = set(data) - CARD_FIELDS
    if unknown:
        raise CardError(f"unknown card fields {sorted(unknown)}")
    kind = data.get("kind")
    if kind not in KINDS:
        raise CardError(f"kind must be one of {list(KINDS)}")
    policy = data.get("policy")
    if not isinstance(policy, Mapping) or set(policy) != {"name", "facts"}:
        raise CardError("policy must have exactly the fields name and facts")
    limits = data.get("limits", {})
    if not isinstance(limits, Mapping):
        raise CardError("limits must be an object")
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return RobotCard(id=_text(data.get("id"), "id"), name=_text(data.get("name"), "name"), kind=kind,
                     summary=_text(data.get("summary"), "summary"), body=_facts(data.get("body"), "body"),
                     policy_name=_text(policy["name"], "policy.name"), policy=_facts(policy["facts"], "policy.facts"),
                     limits={name: _limit(name, row) for name, row in limits.items()},
                     environments=_environments(data.get("environments")),
                     sha256=sha256 or hashlib.sha256(canonical.encode("utf-8")).hexdigest())


def load_card(path: str | Path) -> RobotCard:
    """The card in a file. Duplicate keys and non-finite numbers are refused like any other malformed card."""
    raw = Path(path).read_text(encoding="utf-8")
    try:
        data = strict_json_loads(raw)
    except ContractError as exc:
        raise CardError(f"{path}: not strict JSON ({exc})") from exc
    return card_from_dict(data)


def card_ids(environment: str | None = None, cards_dir: str | Path | None = None) -> tuple[str, ...]:
    """The ids of the cards in ``cards_dir`` (default: the repository's, CARDS_DIR), in order; with ``environment``,
    only the cards that may be used there. Every card is loaded: one the loader refuses raises CardError naming its
    id."""
    out = []
    for path in sorted(_cards_folder(cards_dir).glob("*.json")):
        try:
            card = load_card(path)
        except (OSError, CardError) as exc:
            raise CardError(f"robot card {path.stem!r}: {exc}") from None
        if environment is None or environment in card.environments:
            out.append(path.stem)
    return tuple(out)


def _cards_folder(cards_dir: str | Path | None) -> Path:
    """``cards_dir``, else the repository's (CARDS_DIR); none known is refused (CardError naming the fix)."""
    folder = CARDS_DIR if cards_dir is None else cards_dir
    if folder is None:
        raise CardError("robot cards: the repository root is unknown, so its data/robots/cards is too; fix: run "
                        "from a checkout or set MAPNAV_REPO")
    return Path(folder)


def card_path(card: str | Path, cards_dir: str | Path | None = None) -> Path:
    """The file of a card given as an id (a bare name without `.json`: `<cards_dir>/<id>.json`) or as a path, made
    absolute. Raises CardError when that file does not exist; it does not load the card."""
    path = Path(card)
    if path.suffix != ".json" and path.parent == Path("."):
        path = _cards_folder(cards_dir) / f"{card}.json"
    if not path.is_file():
        raise CardError(f"robot card {str(card)!r}: {path} is not a file")
    return path.resolve()
