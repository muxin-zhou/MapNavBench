"""Per-call usage ledger: one JSON line per frontier call in ``<trip_dir>/usage.jsonl``.

Every gateway backend writes the same row schema (``LEDGER_FIELDS``). Token counts follow one
convention across backends: ``input_tokens`` is the whole prompt of the call INCLUDING its cached
part, ``cache_read_tokens`` the part served from the provider cache, ``cache_write_tokens`` the part
written to it. Unknown values stay ``None`` (never silently zero). A call made through a command-line client also
carries ``client_version`` (``CLIENT_FIELD``; None when the client's ``--version`` failed) and ``model_snapshot``
(``SNAPSHOT_FIELD``: ``model_snapshot`` of the call's requested and reported ids), and only such a call:
``client_totals`` aggregates the client's provenance over those rows (the client versions, the models requested, the
models the client reported and their snapshots), which every usage total of the agent core carries
(``ledger_totals``, ``mapnav_agent.events.usage_totals``).

Which clients report a model: the Claude CLI names every model a call used (its result event's ``modelUsage`` keys, or
its ``model``, else the init event's ``model``: ``claude_cli.parse_stream_json``), so its calls carry a snapshot; the
Codex CLI's ``exec --json`` events (codex-cli 0.155.1 to 0.157.0) name no model, so its calls' ``model_reported`` and
``model_snapshot`` are null (``calls_without_model_snapshot`` counts them).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Mapping

from mapnav_toolkit.model_ids import model_snapshot, reported_model_ids  # noqa: F401  (the one rule; re-exported)

from ..jsonl import jsonl_lines

LEDGER_FILE = "usage.jsonl"
LEDGER_FIELDS = ("call_index", "backend", "model", "model_reported", "effort", "session_id", "session_index",
                 "first_in_session", "elapsed_s", "input_tokens", "cache_read_tokens", "cache_write_tokens",
                 "output_tokens", "reasoning_tokens", "context_tokens", "cost_usd", "cost_source", "error")
CLIENT_FIELD = "client_version"      # in the rows of calls through a command-line client only
SNAPSHOT_FIELD = "model_snapshot"    # likewise: the model id the client reported for the requested model
NOT_SENT_FIELD = "sent"        # False on the usage row of a call refused before anything was sent (no model call)
TOKEN_FIELDS = ("input_tokens", "cache_read_tokens", "cache_write_tokens", "output_tokens", "reasoning_tokens")


class UsageLedger:
    """Append-only JSONL ledger of gateway calls."""

    def __init__(self, trip_dir: str | Path):
        self.path = Path(trip_dir) / LEDGER_FILE
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, usage: Mapping) -> dict:
        row = {key: usage.get(key) for key in LEDGER_FIELDS}
        for key in (CLIENT_FIELD, SNAPSHOT_FIELD):
            if key in usage:
                row[key] = usage[key]
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
        return row

    def rows(self) -> list[dict]:
        return read_ledger(self.path)

    def totals(self) -> dict:
        return ledger_totals(self.rows())


def read_ledger(path: str | Path) -> list[dict]:
    path = Path(path)
    if path.is_dir():
        path = path / LEDGER_FILE
    if not path.exists():
        return []
    return [json.loads(line) for line in jsonl_lines(path.read_text(encoding="utf-8")) if line.strip()]


def _known_sum(rows: list[dict], key: str):
    values = [row.get(key) for row in rows if row.get(key) is not None]
    return sum(values) if values else None


def client_totals(rows: Iterable[Mapping]) -> dict:
    """The client provenance of the calls made through a command-line client (the rows carrying ``CLIENT_FIELD``):
    ``client_versions`` (the distinct versions, sorted), ``calls_without_client_version`` (a failed ``--version``),
    ``models_requested`` (the distinct ``model`` ids), ``models_reported`` (the distinct ids the client reported,
    ``reported_model_ids``), ``models_reported_not_requested`` (the reported ids that are not the id their own call
    requested, e.g. an alias the client resolved or a model it used besides: non-empty means a reported id differs
    from the requested one, which is recorded, never a failure), ``calls_without_model_reported``, ``model_snapshots``
    (the distinct ``SNAPSHOT_FIELD`` values, sorted) and ``calls_without_model_snapshot`` (a row with none: a client
    that reports no model, the Codex CLI's). {} when no row is such a call (a stand-in gateway, a decision model), so
    those totals carry none of these keys."""
    rows = [row for row in rows if CLIENT_FIELD in row]
    if not rows:
        return {}
    versions = {row[CLIENT_FIELD] for row in rows if row[CLIENT_FIELD] is not None}
    reported, differs = set(), set()
    for row in rows:
        ids = reported_model_ids(row.get("model_reported"))
        reported.update(ids)
        differs.update(i for i in ids if i != row.get("model"))
    return {"client_versions": sorted(versions),
            "calls_without_client_version": sum(1 for row in rows if row[CLIENT_FIELD] is None),
            "models_requested": sorted({str(row["model"]) for row in rows if row.get("model")}),
            "models_reported": sorted(reported), "models_reported_not_requested": sorted(differs),
            "calls_without_model_reported": sum(1 for row in rows if not reported_model_ids(row.get("model_reported"))),
            "model_snapshots": sorted({row[SNAPSHOT_FIELD] for row in rows if row.get(SNAPSHOT_FIELD)}),
            "calls_without_model_snapshot": sum(1 for row in rows if not row.get(SNAPSHOT_FIELD))}


USAGE_FIELDS = TOKEN_FIELDS + ("cost_usd", "elapsed_s")


def usage_totals(rows: Iterable[Mapping]) -> dict:
    """The one usage-totals shape of the framework (owner decision D3: every harness reports it per role,
    ``mapnav_agent.events.usage_by_role``): ``calls``, ``errors`` (rows with an error), ``sessions`` (distinct
    session index and id), for each of USAGE_FIELDS the sum of the known values (None when no row knows it) and
    ``calls_without_<field>``, ``cache_read_share`` = cache_read / input over the calls reporting both (the gateways'
    convention: input_tokens is the whole prompt including its cached part), and the client provenance of the calls
    through a command-line client (``client_totals``; none for rows of no such call). A row whose ``sent`` is False
    (``NOT_SENT_FIELD``: a call refused before anything was sent, which the run ledger does not charge and which left
    no call record) is no call: every total is over the sent calls, and ``calls_not_sent`` counts the others (present
    only when there is one, so the totals of runs without one keep their shape)."""
    rows = [dict(row) for row in rows]
    unsent = sum(1 for row in rows if row.get(NOT_SENT_FIELD) is False)
    rows = [row for row in rows if row.get(NOT_SENT_FIELD) is not False]
    totals: dict = {"calls": len(rows), "errors": sum(1 for row in rows if row.get("error")),
                    "sessions": len({(row.get("session_index"), row.get("session_id")) for row in rows})}
    for key in USAGE_FIELDS:
        totals[key] = _known_sum(rows, key)
        totals[f"calls_without_{key}"] = sum(1 for row in rows if row.get(key) is None)
    both = [row for row in rows if row.get("input_tokens") and row.get("cache_read_tokens") is not None]
    total_input = sum(row["input_tokens"] for row in both)
    totals["cache_read_share"] = (sum(row["cache_read_tokens"] for row in both) / total_input) if total_input else None
    totals.update(client_totals(rows))
    if unsent:
        totals["calls_not_sent"] = unsent
    return totals


ledger_totals = usage_totals     # the gateways' name for the same totals (one shape)
