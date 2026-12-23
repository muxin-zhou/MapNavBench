"""The span tree of a trip's events (mapnav.events/1, minor 1.1): every row the event log writes carries ``otel``,
its place in one OpenTelemetry trace, so a standard trace viewer reads a trip as trip > step > model call, tool call.

    otel = {trace_id, span_id, parent_span_id, name?, attributes?}

- ``trace_id`` (32 hex) is one per trip; ``span_id`` (16 hex) is derived from it and the span's key, so a reader can
  recompute every id from the rows.
- The trip span is the trip_start row's and the trip_end row's; a step span (``stop_id`` N) has no row of its own: a
  reader makes it from its rows (``otlp_spans``). A ``model_call`` start, a ``tool_call`` and an ``action`` start each
  open a span (parent: its step, else the trip; a tool call's or an action's: the tool call open in its step, if any:
  a harness's walk inside the model's step call); the row that
  answers it (its ``cause``) is in the same span; any other row with a cause is an event of its cause's span, any row
  without one an event of its step's span (else the trip's).
- ``name`` and ``attributes`` are on the rows that open or close a span; attribute names are the OpenTelemetry GenAI
  semantic conventions' (``gen_ai.*``, ``error.type``) or ours (``mapnav.*``). A row records no model's own tool-call
  id, so a tool span has no ``gen_ai.tool.call.id``: its row's seq is ``mapnav.seq``.

Old rows (no ``otel``) still read: every reader here takes ``otel`` as optional (``otlp_spans`` of an old stream
derives the same tree from the same rules)."""
from __future__ import annotations

import calendar
import hashlib
import json
import time
from typing import Any, Iterable, Mapping
import uuid

# The events' minor (the envelope schema's "version"); every older minor's rows stay valid under it.
# 1.1: the optional ``otel`` of every row; 1.2: trip_start's optional ``step_actions`` (fw-19, fw-20); 1.3: a
# localization's optional ``map_point`` [fx, fy], fractions of the map picture (P24, fw-24).
SCHEMA_MINOR = "1.3"
OTEL_KEY = "otel"
# the GenAI convention's ``gen_ai.provider.name`` of a role's backend; a backend not named here gives none (its own
# name is always ``mapnav.backend``)
PROVIDER_OF_BACKEND = {"claude": "anthropic", "codex": "openai"}
CLIENT, INTERNAL = 3, 1     # OTLP span kinds: a model call is a client call, everything else is internal
OPENERS = {("model_call", "start"), ("tool_call", None), ("action", "start")}


def span_id(trace_id: str, key: str) -> str:
    """The 16-hex span id of ``key`` (``trip``, ``step/N``, ``row/SEQ``) in a trace."""
    return hashlib.sha256(f"{trace_id}/{key}".encode("utf-8")).hexdigest()[:16]


def new_trace_id() -> str:
    return uuid.uuid4().hex


class SpanTree:
    """The span bookkeeping of one event log: ``place(row)`` returns the row's ``otel`` value (the row has its seq,
    kind, stop_id, role, phase, cause and data). ``trip_start`` is the trip_start row's data once seen (the model of a
    role, for a model call's attributes)."""

    def __init__(self, harness: str, trace_id: str | None = None):
        self.harness, self.trace_id = harness, trace_id or new_trace_id()
        self.trip = span_id(self.trace_id, "trip")
        self._span: dict[int, tuple[str, str | None]] = {}     # seq -> (span, parent) of every row
        self._open_tools: dict[Any, list[str]] = {}             # stop_id -> the tool spans open in that step
        self._tool_of: dict[int, Any] = {}                     # a tool_call row's seq -> its stop_id
        self.trip_start: Mapping | None = None

    def _container(self, stop_id) -> tuple[str, str | None]:
        if stop_id is None:
            return self.trip, None
        return span_id(self.trace_id, f"step/{stop_id}"), self.trip

    def place(self, row: Mapping) -> dict:
        seq, kind, stop_id, cause = row["seq"], row["kind"], row.get("stop_id"), row.get("cause")
        phase, data = row.get("phase"), row.get("data") or {}
        named: dict = {}
        if kind in ("trip_start", "trip_end"):
            span, parent = self.trip, None
            if kind == "trip_start":
                self.trip_start = data
                named = {"name": f"invoke_agent {self.harness}",
                         "attributes": _clean({"gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": self.harness,
                                               "mapnav.harness_version": data.get("harness_version"),
                                               "mapnav.setting": data.get("setting")})}
            else:
                named = {"attributes": _clean({"mapnav.termination": data.get("termination"),
                                               "error.type": (data.get("error") or {}).get("type")})}
        elif (kind, phase) in OPENERS:
            span = span_id(self.trace_id, f"row/{seq}")
            container, _ = self._container(stop_id)
            open_tools = self._open_tools.get(stop_id) or []
            parent = open_tools[-1] if kind != "model_call" and open_tools else container
            if kind == "tool_call":
                self._open_tools.setdefault(stop_id, []).append(span)
                self._tool_of[seq] = stop_id
            named = self._opening(kind, seq, row, data)
        elif cause is not None and cause in self._span:
            span, parent = self._span[cause]
            if kind == "tool_result" and cause in self._tool_of:
                tools = self._open_tools.get(self._tool_of.pop(cause)) or []
                if span in tools:
                    tools.remove(span)
            if (kind, phase) in (("model_call", "end"), ("tool_result", None), ("action", "end")):
                named = {"attributes": _closing(kind, data)}
        else:
            span, parent = self._container(stop_id)
        self._span[seq] = (span, parent)
        out = {"trace_id": self.trace_id, "span_id": span, "parent_span_id": parent}
        out.update({k: v for k, v in named.items() if v})
        return out

    def _opening(self, kind: str, seq: int, row: Mapping, data: Mapping) -> dict:
        if kind == "model_call":
            role = row.get("role")
            spec = ((self.trip_start or {}).get("roles") or {}).get(role) or {}
            model = spec.get("model")
            return {"name": f"chat {model}" if model else "chat",
                    "attributes": _clean({"gen_ai.operation.name": "chat",
                                          "gen_ai.provider.name": PROVIDER_OF_BACKEND.get(spec.get("backend")),
                                          "mapnav.backend": spec.get("backend"),
                                          "gen_ai.request.model": model, "mapnav.role": role,
                                          "mapnav.reason": data.get("reason")})}
        if kind == "tool_call":
            tool = data.get("tool")
            return {"name": f"execute_tool {tool}",
                    "attributes": _clean({"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": tool,
                                          "mapnav.seq": seq})}
        return {"name": f"action {data.get('action')}", "attributes": _clean({"mapnav.action": data.get("action")})}


def _closing(kind: str, data: Mapping) -> dict:
    if kind == "model_call":
        usage = data.get("usage") or {}
        return _clean({"gen_ai.usage.input_tokens": usage.get("input_tokens"),
                       "gen_ai.usage.output_tokens": usage.get("output_tokens"),
                       "gen_ai.response.model": usage.get("model_reported"),
                       "gen_ai.conversation.id": usage.get("session_id"),
                       "mapnav.cost_usd": usage.get("cost_usd"),
                       "error.type": None if data.get("ok", True) else (data.get("error") or {}).get("type")})
    if kind == "tool_result":
        return _clean({"error.type": None if data.get("status") == "ok" else data.get("code") or data.get("status")})
    return {}


def _clean(attributes: Mapping) -> dict:
    return {k: v for k, v in attributes.items() if v is not None}


# ----- export -------------------------------------------------------------------------------------------------------
def _start_epoch(rows: list[Mapping]) -> float:
    """The trip's start in Unix seconds: its first row's utc less its elapsed_s (utc has whole seconds)."""
    first = rows[0]
    try:
        utc = calendar.timegm(time.strptime(str(first.get("utc"))[:19], "%Y-%m-%dT%H:%M:%S"))
    except ValueError:
        utc = 0
    return float(utc) - float(first.get("elapsed_s") or 0.0)


def otel_of(rows: Iterable[Mapping], harness: str) -> list[dict]:
    """Each row's ``otel``: the row's own, else (an old stream) the one ``SpanTree`` gives it."""
    rows = list(rows)
    if all(isinstance(r.get(OTEL_KEY), Mapping) for r in rows):
        return [dict(r[OTEL_KEY]) for r in rows]
    # an old (or mixed) stream: one derived trace, its id the hash of the harness and every row (two trips that
    # started in the same second, whose utc has whole seconds, still differ in their later rows). So a cut or partial
    # old stream gets a different trace id than the same trip read whole; replay's source.trace_id reads rows[0]'s
    # own otel and is unaffected, only an OTLP export of a cut old stream differs.
    digest = hashlib.sha256(harness.encode("utf-8"))
    for r in rows:
        digest.update(b"\n" + json.dumps(r, sort_keys=True, default=str).encode("utf-8"))
    tree = SpanTree(harness, trace_id=digest.hexdigest()[:32])
    return [tree.place(r) for r in rows]


def otlp_spans(rows: Iterable[Mapping], harness: str) -> list[dict]:
    """The trip's spans, one per span id in order of first row: {trace_id, span_id, parent_span_id, name, start_s,
    end_s, attributes, events: [{name: kind, t_s, seq}]}; times in seconds since the trip's start. A step span is
    named ``step N``; a span still open at the stream's end ends at its last row."""
    rows = list(rows)
    spans: dict[str, dict] = {}

    def span_of(key: str, otel: Mapping, name: str, parent: str | None, t: float) -> dict:
        if key not in spans:
            spans[key] = {"trace_id": otel["trace_id"], "span_id": key, "parent_span_id": parent, "name": name,
                          "start_s": t, "end_s": t, "attributes": {}, "events": []}
        span = spans[key]
        span["end_s"] = max(span["end_s"], t)
        return span

    for row, otel in zip(rows, otel_of(rows, harness)):
        t, stop = float(row.get("elapsed_s") or 0.0), row.get("stop_id")
        trip = span_id(otel["trace_id"], "trip")
        if stop is not None:            # a step span has no row of its own: it spans its rows
            span_of(span_id(otel["trace_id"], f"step/{stop}"), otel, f"step {stop}", trip, t)
        span = span_of(otel["span_id"], otel, otel.get("name") or row["kind"], otel.get("parent_span_id"), t)
        if otel.get("name"):
            span["name"] = otel["name"]
        span["attributes"].update(otel.get("attributes") or {})
        span["events"].append({"name": row["kind"] if row.get("phase") is None else f"{row['kind']}.{row['phase']}",
                               "t_s": t, "seq": row.get("seq")})
    return list(spans.values())


def otlp_json(rows: Iterable[Mapping], harness: str) -> dict:
    """The trip as OTLP/JSON (``ExportTraceServiceRequest``), for any OpenTelemetry trace viewer."""
    rows = list(rows)
    if not rows:
        return {"resourceSpans": []}
    epoch_ns = int(_start_epoch(rows) * 1e9)

    def attrs(values: Mapping) -> list:
        out = []
        for key, value in values.items():
            if isinstance(value, bool):
                out.append({"key": key, "value": {"boolValue": value}})
            elif isinstance(value, int):
                out.append({"key": key, "value": {"intValue": str(value)}})
            elif isinstance(value, float):
                out.append({"key": key, "value": {"doubleValue": value}})
            else:
                out.append({"key": key, "value": {"stringValue": str(value)}})
        return out

    spans = [{"traceId": s["trace_id"], "spanId": s["span_id"],
              **({"parentSpanId": s["parent_span_id"]} if s["parent_span_id"] else {}), "name": s["name"],
              "kind": CLIENT if s["attributes"].get("gen_ai.operation.name") == "chat" else INTERNAL,
              "startTimeUnixNano": str(epoch_ns + int(s["start_s"] * 1e9)),
              "endTimeUnixNano": str(epoch_ns + int(s["end_s"] * 1e9)), "attributes": attrs(s["attributes"]),
              "events": [{"name": e["name"], "timeUnixNano": str(epoch_ns + int(e["t_s"] * 1e9)),
                          "attributes": attrs({"mapnav.seq": e["seq"]})} for e in s["events"]],
              **({"status": {"code": 2}} if "error.type" in s["attributes"] else {})}
             for s in otlp_spans(rows, harness)]
    return {"resourceSpans": [{"resource": {"attributes": attrs({"service.name": harness})},
                               "scopeSpans": [{"scope": {"name": "mapnav.events", "version": SCHEMA_MINOR}, "spans": spans}]}]}


__all__ = ["OTEL_KEY", "PROVIDER_OF_BACKEND", "SCHEMA_MINOR", "SpanTree", "new_trace_id", "otel_of", "otlp_json", "otlp_spans", "span_id"]
