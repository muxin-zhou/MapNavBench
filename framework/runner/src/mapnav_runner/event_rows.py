"""The method's events.jsonl as the evaluation side reads it: the format of a stream and the generic readers of the
one event format, ``mapnav.events/1`` (its schemas: ``configs/schemas/events/v1/`` at the repository root, read as files;
the evaluation side imports nothing of the agent core).

- ``is_pending(row)``: a model call is pending exactly when the last row is a ``model_call`` start (the watchdog).
- ``counted_localizations(rows)``: every ``localization`` row with ``counted`` true and a ``map_point`` or a node (P24:
  a localization is a point on the map, [fx, fy]; the node is optional, a harness's own diagnostic; a row with neither
  is no localization): the init gate reads the first, the localization column (``localization_column``: [{t_s, node}],
  with ``map_point`` when the row carries one) all of them.
- ``usage_by_role(result)``: result.json's usage by role (D3), from ``usage_by_role``.

Shared readers never read a row's ``x`` (a harness's own extras)."""
from __future__ import annotations

from typing import Iterable, List, Mapping, Optional

from mapnav_eval.score import EVENTS_SCHEMA_VERSION as SCHEMA_VERSION, event_row_format as row_format  # noqa: F401

SCHEMA_FAMILY = "mapnav.events/"
COMMON_KINDS = ("trip_start", "trip_end", "model_call", "reply_rejected", "tool_call", "tool_result", "decision",
                "localization", "views", "action", "check", "arrival_declared", "rollover", "limit", "fallback",
                "note")


def is_pending(row: Optional[Mapping]) -> bool:
    """A model call is pending: the row (the stream's last) is a model_call start."""
    return bool(row) and row.get("kind") == "model_call" and row.get("phase") == "start"


def counted_localizations(rows: Iterable[Mapping]) -> List[Mapping]:
    """The localization rows that count (``counted`` true) and hold a map point or a node, in order."""
    return [row for row in rows if row.get("kind") == "localization"
            and (row.get("data") or {}).get("counted") is True
            and ((row.get("data") or {}).get("node") or (row.get("data") or {}).get("map_point") is not None)]


def localization_column(rows: Iterable[Mapping]) -> List[dict]:
    """[{t_s, node}] for every counted localization, ``map_point`` added for a row that carries one (P24; an old row
    gives exactly {t_s, node}): what the episode record scores (the first is the initial localization, the rest the
    moving steps)."""
    out = []
    for row in counted_localizations(rows):
        data = row["data"]
        item = {"t_s": data.get("t_s"), "node": data.get("node")}
        if data.get("map_point") is not None:
            item["map_point"] = data["map_point"]
        out.append(item)
    return out


def usage_by_role(result: Mapping) -> Optional[dict]:
    """result.json's usage by role ({role: totals}), or None when the result has none (an old result)."""
    usage = result.get("usage_by_role")
    return dict(usage) if isinstance(usage, Mapping) else None
