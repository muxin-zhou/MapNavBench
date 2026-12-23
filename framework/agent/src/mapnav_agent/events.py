"""A trip's live event log (``events.jsonl``: one JSON row per event, flushed per line; the evaluation side reads it
live) in the one event format, ``mapnav.events/1``, and the usage totals of a list of model calls (every harness's
``result.json`` reports them by role, ``usage_by_role``: owner decision D3). The record files and the JSON form of the
values they hold are the toolkit's (``mapnav_toolkit.records``).

The format (its schemas: ``configs/schemas/events/v1/`` at the repository root, data both sides read as files):
- every row is ``{schema_version, seq, kind, elapsed_s, utc, stop_id, data}`` plus the optional ``role``, ``phase``,
  ``cause`` (the seq of the row it answers), ``span`` and ``x`` (a harness's own extras; shared readers never read it);
  since minor 1.1 the writer adds ``otel``, the row's place in the trip's OpenTelemetry trace (trip > step > model
  call, tool call: ``mapnav_agent.event_spans``); it is optional, so older rows still read;
- ``kind`` is one of the common kinds (``COMMON_KINDS``, one schema each, strict data) or ``<harness>.<name>`` (free
  data, the harness's own);
- the first row is ``trip_start`` (``trip_start_data``), the last ``trip_end``; every model call is a ``model_call``
  start row and its end row (``RecordedGateway`` writes both around each ask), so a call is pending exactly when the
  last row is a ``model_call`` start (the watchdog's one rule); a declared arrival is the one ``arrival_declared`` row
  (``protocol.ARRIVAL_DECLARED``, written by ``loop.write_result``); each blocked-check verdict is a ``check`` row
  (``record_blocked_checks``: the executor's ``set_record`` gets a ``BlockedCheckRows``);
- every rollover of a recorded gateway is its ``rollover`` row, written by ``RecordedGateway.rollover`` before the
  fresh session's first call; every rejected reply is a ``reply_rejected`` row (``record_rejected``); every budget
  reached is a ``limit`` row (``ended_by_limit`` before the TripEnd it returns, ``limit_reached`` for a refused
  request);
- a placement is a ``localization`` row, one form for every harness (``localization_data``; a counted row with a node
  carries the odometry time of its capture, ``odometry_t_s``: the init gate and the localization column judge it);
- ``usage_by_role`` (result.json and trip_end) means one thing in every harness: every model call each role made,
  failed ones included (``trip_usage``: the frontier roles' model_call end rows, the decision roles' rows); the
  trip_end row's ``error`` is ``trip_end_error`` (one form of one failure).
The writer checks the envelope and the kind; the schemas check the data (every harness's tests validate every row they
write: ``mapnav_agent.testing.event_schema``)."""
from __future__ import annotations

from contextvars import ContextVar
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time
from typing import Any, Callable, Mapping, Sequence

from mapnav_toolkit.records import to_jsonable
from mapnav_toolkit.repository import REPO
from .event_spans import OTEL_KEY, SCHEMA_MINOR, SpanTree  # noqa: F401  (SCHEMA_MINOR: the events' minor)
from .gateways.ledger import NOT_SENT_FIELD, usage_totals
from .protocol import ARRIVAL_DECLARED  # noqa: F401  (the shared kind of a declared arrival's event)

SCHEMA_VERSION = "mapnav.events/1"
# the repository's configs/schemas/events/v1 (mapnav_toolkit.repository: its root marker, or MAPNAV_REPO)
SCHEMA_DIR: Path | None = None if REPO is None else REPO / "configs" / "schemas" / "events" / "v1"


def schema_dir() -> Path:
    """SCHEMA_DIR, refused (RuntimeError ``events.no_schemas``) when the repository root is unknown."""
    if SCHEMA_DIR is None:
        raise RuntimeError("events.no_schemas: the repository root is unknown, so its configs/schemas/events/v1 is "
                           "too; fix: run from a checkout or set MAPNAV_REPO")
    return SCHEMA_DIR


# The common kinds: one row schema each in SCHEMA_DIR/kinds (the folder is the source; this tuple must name exactly its
# files: tests/test_events.py checks it).
COMMON_KINDS = ("trip_start", "trip_end", "model_call", "reply_rejected", "tool_call", "tool_result", "decision",
                "localization", "views", "action", "check", "arrival_declared", "rollover", "limit", "fallback",
                "note")
PHASED_KINDS = ("model_call", "action")            # phase start/end required; every other common kind has none
ROLE_KINDS = ("model_call", "check", "rollover")   # role required
# The question of a blocked-check verdict's check row, and its role.
BLOCKED_CHECK_QUESTION, BLOCKED_CHECK_ROLE = "blocked", "blocked_check"
# call_model's attempt at the model call being made (attempt, retries), for the end row of a failed ask
MODEL_CALL_ATTEMPT: ContextVar[tuple[int, int] | None] = ContextVar("mapnav_model_call_attempt", default=None)


class EventLog:
    """Append-only events.jsonl in mapnav.events/1, flushed per line (the evaluation side reads it live).

    ``emit(kind, stop_id, *, role, phase, cause, span, x, **data)`` writes one row and returns its seq. A kind is a
    common kind or ``<harness>.<name>`` with this log's ``harness``; anything else is refused (ValueError) before
    anything is written, and so is a row holding a non-finite number (NaN, inf). Every row it writes carries its
    ``otel`` (``event_spans.SpanTree``; ``trace_id``: the trip's trace, a fresh one by default)."""

    def __init__(self, path: Path, clock: Callable[[], float], *, harness: str, trace_id: str | None = None):
        if not harness or "." in harness:
            raise ValueError(f"an event log needs its harness's name, not {harness!r}")
        self.path, self.clock, self.start, self.seq, self.harness = path, clock, clock(), 0, harness
        self.spans = SpanTree(harness, trace_id)
        self._handle = path.open("a", encoding="utf-8")
        self.last: dict | None = None
        self.trip_start: dict | None = None     # the trip_start row's data once written (its roles' offered tools)

    def emit(self, kind: str, stop_id: int | None = None, /, *, role: str | None = None, phase: str | None = None,
             cause: int | None = None, span: str | None = None, x: Mapping | None = None, **data) -> int:
        check_kind(kind, self.harness)
        if kind in PHASED_KINDS and phase not in ("start", "end"):
            raise ValueError(f"a {kind} row needs phase start or end, not {phase!r}")
        if kind in COMMON_KINDS and kind not in PHASED_KINDS and phase is not None:
            raise ValueError(f"a {kind} row has no phase")
        if kind in ROLE_KINDS and not role:
            raise ValueError(f"a {kind} row needs its role")
        row = {"schema_version": SCHEMA_VERSION, "seq": self.seq, "kind": kind,
               "elapsed_s": round(self.clock() - self.start, 3),
               "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "stop_id": stop_id,
               "data": to_jsonable(data)}
        for key, value in (("role", role), ("phase", phase), ("cause", cause), ("span", span)):
            if value is not None:
                row[key] = value
        if x:
            row["x"] = to_jsonable(dict(x))
        try:            # a non-finite number (NaN, inf) is no JSON: refused before anything is written
            line = json.dumps(row, ensure_ascii=False, allow_nan=False)
        except ValueError as exc:
            raise ValueError(f"a {kind} row holds a non-finite number ({exc}): refused, nothing written") from None
        otel = self.spans.place(row)           # placed once the row is known to be written
        line = line[:-1] + f', "{OTEL_KEY}": ' + json.dumps(otel, ensure_ascii=False) + "}"
        row[OTEL_KEY] = otel
        self._handle.write(line + "\n")
        self._handle.flush()
        self.last = row
        if kind == "trip_start":
            self.trip_start = row["data"]
        self.seq += 1
        return row["seq"]

    def close(self) -> None:
        self._handle.close()


def check_kind(kind: str, harness: str) -> None:
    """Refuse a kind that is neither common nor ``<harness>.<name>`` of this harness."""
    if kind in COMMON_KINDS:
        return
    prefix, _, name = kind.partition(".")
    if prefix != harness or not name or not name.replace("_", "a").isalnum() or not name[0].isalpha() \
            or name != name.lower():
        raise ValueError(f"unknown event kind {kind!r}: a common kind ({', '.join(COMMON_KINDS)}) or "
                         f"'{harness}.<name>'")


def sha256_text(text: str | None) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


# ----- trip_start ---------------------------------------------------------------------------------------------------
def tree_sha256(folder: str | Path) -> str:
    """sha256 over a folder's files: the repository's one folder hash (``mapnav_eval.hashing.tree_sha256``, which the
    evaluation side uses too). A missing folder is refused (NotADirectoryError), never hashed as empty. Imported here:
    a harness's describe and budgets commands run without the simulator's client on their path; navigate has it."""
    from mapnav_eval.hashing import tree_sha256 as one_tree_sha256
    return one_tree_sha256(Path(folder))


_GIT: dict[str, dict | None] = {}


def git_state(path: str | Path) -> dict | None:
    """{commit, dirty} of the checkout holding ``path`` (asked once per process), None when git cannot tell."""
    key = str(Path(path).resolve())
    if key not in _GIT:
        try:
            run = dict(cwd=key if Path(key).is_dir() else str(Path(key).parent), capture_output=True, text=True,
                       timeout=20, env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"})
            commit = subprocess.run(["git", "rev-parse", "HEAD"], **run)
            status = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], **run)
            head = commit.stdout.strip()
            _GIT[key] = ({"commit": head, "dirty": bool(status.stdout.strip()) if status.returncode == 0 else None}
                         if commit.returncode == 0 and len(head) == 40 else None)
        except (OSError, subprocess.SubprocessError):
            _GIT[key] = None
    return _GIT[key]


def harness_version(package: str) -> str:
    """A harness's version: its package's ``__version__`` (this checkout's code, which the runner puts first), else
    its distribution's (importlib.metadata); a harness with neither is refused (ValueError), never "unknown"."""
    import importlib
    version = getattr(importlib.import_module(package), "__version__", None)
    if isinstance(version, str) and version:
        return version
    from importlib import metadata
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        raise ValueError(f"{package} has no __version__ and no installed distribution: its trip_start row cannot "
                         f"name its version") from None


def trip_start_data(*, harness: str, setting: str, roles: Mapping[str, Mapping[str, Any]],
                    tools: Mapping[str, Sequence[str]], prompt_dir: str | Path, config_sha256: str | None = None,
                    version: str | None = None, step_actions: Sequence[str] = ()) -> dict:
    """The trip_start row's data: the harness and its version, the configuration's hash when known (C9), the setting,
    each role's {model, backend, effort} (an API role's effort is null), the tools each role is offered (each with its
    ``spec_sha256``: the sha256 of its JSON Schema, ``mapnav_agent.tools.ToolSpec.schema_sha256``, null for a name
    the registry does not hold; ``text_sha256`` stays null), the optional step actions offered (``step_actions``,
    ``mapnav_agent.tools.OPTIONAL_STEP_ACTIONS``: values inside step, not tools; only when there are any, so a trip
    offered none writes the bytes it did before), the prompt set (its folder's name and ``tree_sha256``)
    and the checkout's git state. ValueError while a tool or a step action offered is behind a closed switch
    (``mapnav_agent.tools.model_offer_problems``: the tracked position's at, P35, among them), and for a tool no model is ever
    offered (``mapnav_agent.tools.model_tool_problems``: go_to's registry tool, round 3 T6). The inputs' hashes are the runner's (report.json ``inputs_sha256``: the files it
    passed), not the method's."""
    from .tools import REGISTRY, model_offer_problems, model_tool_problems
    gate = model_tool_problems([name for names in tools.values() for name in names]) + model_offer_problems(step_actions)
    if gate:                                    # a role is a model: words behind a closed switch await the owner's yes
        raise ValueError("trip_start: " + "; ".join(gate))
    prompt_dir = Path(prompt_dir)
    return {"harness": harness, "harness_version": version or harness_version(harness),
            "config_sha256": config_sha256, "setting": setting,
            "roles": {role: {"model": str(spec.get("model")), "backend": str(spec.get("backend")),
                             "effort": spec.get("effort")} for role, spec in roles.items()},
            "tools": [{"role": role, "name": name,
                       "spec_sha256": REGISTRY[name].schema_sha256 if name in REGISTRY else None, "text_sha256": None}
                      for role, names in tools.items() for name in names],
            **({"step_actions": list(step_actions)} if step_actions else {}),
            "prompt_set": {"name": f"{harness}/{prompt_dir.name}", "sha256": tree_sha256(prompt_dir)},
            "git": git_state(prompt_dir)}


# ----- usage --------------------------------------------------------------------------------------------------------
def usage_by_role(rows: Sequence[Mapping], role_key: str = "role", *, roles: Sequence[str] = ()) -> dict:
    """The one usage shape of every result.json and trip_end row (D3): {role: usage_totals(that role's rows)}, the
    ``roles`` named first (each, with no call, the zero totals), then the others in the order they first appear."""
    groups: dict[str, list] = {str(role): [] for role in roles}
    for row in rows:
        groups.setdefault(str(row[role_key]), []).append(row)
    return {role: usage_totals(group) for role, group in groups.items()}


def trip_usage_rows(frontier: Mapping[str, "RecordedGateway"],
                    decisions: Mapping[str, Sequence[Mapping]] | None = None) -> list[dict]:
    """The usage rows of every model call of a trip, each with its ``role``: each frontier role's one row per
    model_call end row its recorded gateway wrote (``RecordedGateway.usage_rows``: failed calls included), then each
    decision role's rows (one per call, failed ones included: the blocked check's ``BlockedCheckRows.usage_rows``, a
    step check's), in the order given. A frontier role whose gateway is not recorded is refused (TypeError)."""
    rows = []
    for role, gateway in frontier.items():
        if not isinstance(gateway, RecordedGateway):
            raise TypeError(f"the {role} gateway is not a RecordedGateway: its calls are not on the event log")
        rows += [{**row, "role": role} for row in gateway.usage_rows]
    rows += [{**dict(row), "role": role} for role, group in (decisions or {}).items() for row in group]
    return rows


def trip_usage(frontier: Mapping[str, "RecordedGateway"],
               decisions: Mapping[str, Sequence[Mapping]] | None = None) -> dict:
    """Every harness's ``usage_by_role`` (result.json and the trip_end row; D3), one meaning for all: every model call
    each role made, failed calls included (a frontier role's are its model_call end rows), the decision-model calls
    as their own roles; every role given appears (the zero totals when it made no call). ``frontier``: {role:
    RecordedGateway}; ``decisions``: {role: usage rows}."""
    return usage_by_role(trip_usage_rows(frontier, decisions), roles=[*frontier, *(decisions or {})])


# ----- model calls --------------------------------------------------------------------------------------------------
def _file_bytes(path) -> int:
    try:
        return Path(path).stat().st_size
    except OSError:
        return 0


def gateway_error_data(exc: BaseException) -> dict:
    """A failed ask's error as its model_call end row records it (``loop.gateway_error_of``'s keys: the provider's own
    error only when its client reported one)."""
    provider = getattr(exc, "provider", None)
    return {"type": type(exc).__name__, "message": str(exc), "kind": getattr(exc, "kind", None),
            "record_path": getattr(exc, "record_path", None),
            **({"provider": dict(provider)} if isinstance(provider, Mapping) and provider else {})}


class RecordedGateway:
    """A frontier gateway whose every ask writes a ``model_call`` start row before it and the matching end row after
    it (ok with the usage row and the reply's hash, or the error with call_model's attempt and whether it was the
    last), whatever ends the ask: an exception, an interrupt or a TripEnd is answered, then re-raised. Everything else
    passes to the wrapped gateway. ``reason`` (settable, or per ask) is the harness's word for
    why it asks; ``stop_id`` and ``span`` are callables or values read at each ask. ``ledger`` is the trip's run
    ledger, always named by the caller (the harness's command builds it and hands it to its trip): every ask is
    charged on it (``loop.charge_model_call``, stage ``protocol.FRONTIER_STAGE_PREFIX`` + the role; a benchmark cap
    reached writes its ``limit`` row, ``ended_by_limit``); None only for a trip that runs under no ledger (an offline
    test's).

    ``sees`` is the role's declaration (``config.Role.sees``, ``Contract.role(name).sees``): the wrapped gateway is
    given it (``SessionGateway.declare``), so every call is checked before it is sent, and each start row records the
    call's sorted channels (``channels``, mapnav_agent.channels). A call with an untagged part or an undeclared channel
    raises ``channels.ChannelError`` before its start row is written."""

    def __init__(self, gateway, events: EventLog, role: str, *, sees: Sequence[str], ledger: Any,
                 stop_id: Callable[[], int | None] | None = None):
        from .channels import check_declaration
        self._gateway, self._events, self._role, self._stop_id = gateway, events, role, stop_id
        self._ledger = ledger
        self._sees = check_declaration(sees, f"role {role!r}")
        if callable(getattr(gateway, "declare", None)):
            gateway.declare(role, self._sees)
        self.reason: str | None = None
        self.last_end: int | None = None        # the seq of the last model_call end row (a reply_rejected's cause)
        self._asked: tuple[int, str | None] | None = None   # the last rollover question: (next_image_bytes, reason)
        self.usage_rows: list[dict] = []        # one per end row: the reply's usage, a failed call's ledger row

    @property
    def role(self) -> str:
        return self._role

    @property
    def events(self) -> EventLog:
        return self._events

    def _stop(self):
        return self._stop_id() if callable(self._stop_id) else self._stop_id

    def rollover_reason(self, next_image_bytes: int = 0) -> str | None:
        """The wrapped gateway's rollover rule; the question and its answer are kept for the rollover row."""
        reason = self._gateway.rollover_reason(next_image_bytes=next_image_bytes)
        self._asked = (int(next_image_bytes), reason)
        return reason

    def should_rollover(self, next_image_bytes: int = 0) -> bool:
        return self.rollover_reason(next_image_bytes) is not None

    def rollover(self, handoff_text: str, *, reason: str | None = None, next_image_bytes: int | None = None,
                 stop_id: int | None = None, x: Mapping | None = None, channels: Sequence[str] | None = None) -> None:
        """A fresh session for this role: the ``rollover`` row first (the reason and the next call's image bytes:
        as given, else the answer to the last ``rollover_reason``/``should_rollover`` question asked through this
        wrapper; the session it leaves and the one it opens; the context tokens and image bytes it held; the
        handoff's sha256, null without one), then the wrapped gateway's rollover. Every rollover of a recorded
        gateway is recorded here, before the call that uses the new session. ``channels``: the handoff's channels
        (mapnav_agent.channels), passed on to the wrapped gateway's rollover."""
        gw = self._gateway
        if reason is None and next_image_bytes is None and self._asked is not None:
            next_image_bytes, reason = self._asked
        elif reason is None and callable(getattr(gw, "rollover_reason", None)):
            reason = gw.rollover_reason(next_image_bytes=next_image_bytes or 0)
        self._asked = None
        session = getattr(gw, "session_index", None)
        tokens = gw.context_tokens_estimate() if callable(getattr(gw, "context_tokens_estimate", None)) else None
        held = getattr(gw, "session_image_bytes", None)
        self._events.emit(
            "rollover", self._stop() if stop_id is None else stop_id, role=self._role, reason=reason,
            from_session=session, to_session=None if session is None else session + 1,
            context_tokens=None if tokens is None else int(tokens), image_bytes=None if held is None else int(held),
            next_image_bytes=None if next_image_bytes is None else int(next_image_bytes),
            handoff_sha256=sha256_text(handoff_text) if handoff_text else None, x=x)
        if channels is None:
            gw.rollover(handoff_text)
        else:
            gw.rollover(handoff_text, channels=channels)

    def _channels(self, turn) -> list[str]:
        """The call's channels, checked against the declaration (the wrapped gateway's check, which also sees the
        static prefix and the handoff; a gateway without one: the turn's own)."""
        from .channels import ChannelError, undeclared
        check = getattr(self._gateway, "check_channels", None)
        if callable(check):
            channels = check(turn)
        else:
            channels = None if turn.channels is None else sorted(turn.channels)
        if channels is None:
            raise ChannelError(f"role {self._role!r}: a call with an untagged part (mapnav_agent.channels)")
        missing = undeclared(self._sees, channels)
        if missing:
            raise ChannelError(f"role {self._role!r} is sent {missing}, which its declaration {list(self._sees)} does "
                               f"not name; nothing was sent")
        return channels

    def __getattr__(self, name):
        return getattr(self._gateway, name)

    @property
    def wrapped(self):
        return self._gateway

    def ask(self, turn, *, reason: str | None = None):
        from .gateways import NOT_RETRIED_KINDS, GatewayError
        from .loop import cancel_model_call, charge_model_call, record_model_call
        from .protocol import FRONTIER_STAGE_PREFIX
        gw = self._gateway
        stage = FRONTIER_STAGE_PREFIX + self._role
        channels = self._channels(turn)        # refused before its start row and its charge: nothing is sent
        stop_id = self._stop()
        self._asked = None
        # a cap reached: the trip ends here, before the start row; a benchmark cap writes its limit row first
        charge_model_call(self._ledger, stage, events=self._events, stop_id=stop_id)
        try:
            first = getattr(gw, "session_id", None) is None
            images = list(turn.image_paths)
            start = self._events.emit(
                "model_call", stop_id, role=self._role, phase="start", reason=reason or self.reason,
                session_index=getattr(gw, "session_index", None), first_in_session=first, images=len(images),
                image_bytes=sum(_file_bytes(p) for p in images),
                session_image_bytes=getattr(gw, "session_image_bytes", None), text_sha256=sha256_text(turn.text),
                channels=channels)
        except BaseException:            # nothing was sent: the charge is taken back (the next call is charged anew)
            cancel_model_call(self._ledger, stage)
            raise
        asking = False
        try:
            offer = getattr(gw, "offer_tools", None)
            schemas = offered_tool_schemas(self._events, self._role) if callable(offer) else None
            if schemas is not None:       # the contract of the tools this role is offered, in the call's tools.json
                offer(schemas)
            asking = True
            reply = gw.ask(turn)
        except BaseException as exc:      # a GatewayError, anything else, an interrupt (the runner's SIGINT) or a
            # TripEnd: the start is answered by its end row (ok false, the error's type) before the exception goes on.
            # A call refused before anything was sent (raised before the ask, or a gateway's pre-send refusal:
            # GatewayError.sent False) is no model call: its charge is taken back and its usage row says sent false,
            # which usage_totals counts apart (calls_not_sent), so the usage, the run ledger and the leak scan's call
            # records agree on what a call is.
            sent = asking and getattr(exc, "sent", True) is not False
            if sent:
                record_model_call(self._ledger, stage, getattr(exc, "usage", None), error=type(exc).__name__)
            else:
                cancel_model_call(self._ledger, stage)
            attempt = MODEL_CALL_ATTEMPT.get() if isinstance(exc, GatewayError) else None
            record = getattr(exc, "record_path", None)
            self.usage_rows.append({**_failed_call_row(gw, _call_index(record)), "error": str(exc) or type(exc).__name__,
                                    **({} if sent else {NOT_SENT_FIELD: False})})
            # A sent call's end row carries the usage its gateway reported, the one the run ledger was charged above (a
            # failed call may still have cost money: a refusal pays for its whole prompt), so the event log alone shows
            # what every call cost; a call never sent has none.
            reported = getattr(exc, "usage", None) if sent else None
            self.last_end = self._events.emit(
                "model_call", stop_id, role=self._role, phase="end", cause=start, ok=False,
                call_index=_call_index(record), record=_relative(record, gw),
                usage=dict(reported) if isinstance(reported, Mapping) and reported else None, reply_sha256=None,
                error=gateway_error_data(exc), attempt=None if attempt is None else attempt[0],
                final=None if attempt is None else (attempt[0] >= attempt[1] or exc.kind in NOT_RETRIED_KINDS))
            raise
        usage = dict(reply.usage or {})
        record_model_call(self._ledger, stage, usage, elapsed_s=usage.get("elapsed_s"))
        self.usage_rows.append(dict(usage))
        self.last_end = self._events.emit(
            "model_call", stop_id, role=self._role, phase="end", cause=start, ok=True,
            call_index=usage.get("call_index"), record=_relative(reply.record_path, gw), usage=usage or None,
            reply_sha256=sha256_text(reply.raw_text), error=None,
            attempt=None if MODEL_CALL_ATTEMPT.get() is None else MODEL_CALL_ATTEMPT.get()[0], final=None)
        return reply


def offered_tool_schemas(events: EventLog, role: str) -> list[dict] | None:
    """The JSON Schemas of the tools ``role`` is offered, as its trip_start row names them (``EventLog.trip_start``:
    ``ToolSpec.json_schema`` of each registered name; an unregistered name is {"title": name, "x-unregistered":
    true}), in the row's order; None before a trip_start row is written (nothing is known to be offered)."""
    from .tools import REGISTRY, model_tool_problems
    start = getattr(events, "trip_start", None)
    if not isinstance(start, Mapping):
        return None
    names = [t.get("name") for t in start.get("tools") or [] if isinstance(t, Mapping) and t.get("role") == role]
    if model_tool_problems(names):              # the words' gate (a row written past trip_start_data's check)
        raise ValueError("offered tools: " + "; ".join(model_tool_problems(names)))
    return [REGISTRY[n].json_schema() if n in REGISTRY else {"title": n, "x-unregistered": True} for n in names]


def _failed_call_row(gateway, call_index: int | None) -> dict:
    """A failed call's usage as its gateway's ledger recorded it (the ledger's row of that call index: the tokens and
    cost a failed call may still have spent); {} when no call was made or the gateway keeps no ledger."""
    ledger = getattr(gateway, "ledger", None)
    if call_index is None or not callable(getattr(ledger, "rows", None)):
        return {}
    rows = [row for row in ledger.rows() if row.get("call_index") == call_index]
    return dict(rows[-1]) if rows else {}


def _call_index(record: str | None) -> int | None:
    if not record:
        return None
    name = Path(record).name
    return int(name) if name.isdigit() and int(name) > 0 else None


def _relative(record: str | None, gateway) -> str | None:
    if not record:
        return None
    trip_dir = getattr(gateway, "trip_dir", None)
    try:
        return Path(record).resolve().relative_to(Path(trip_dir).resolve()).as_posix() if trip_dir else str(record)
    except ValueError:
        return str(record)


# ----- blocked-check verdicts ---------------------------------------------------------------------------------------
class BlockedCheckRows:
    """A point controller's ``record`` callback (``mapnav_toolkit.controller``; a trip hands it to its executor with
    ``record_blocked_checks``) that writes each blocked-check verdict (its "jev" record) as a ``check`` row (question
    "blocked", role blocked_check): the verdict, its confidence and probabilities and the call's record folder, or the
    error of an unusable reply; and keeps one usage row per call (``usage_rows``: the reply's usage and model, the
    error of a failed call), the blocked check's usage by role. The controller's other records are not events."""

    def __init__(self, events: EventLog, stop_id: Callable[[], int | None] | int | None = None, *,
                 role: str = BLOCKED_CHECK_ROLE):
        self.events, self.stop_id, self.role = events, stop_id, role
        self.usage_rows: list[dict] = []

    def __call__(self, kind: str, **data) -> None:
        if kind != "jev":
            return
        error = data.get("error")
        usage = data.get("usage") if isinstance(data.get("usage"), Mapping) else {}
        self.usage_rows.append({**{k: usage.get(k) for k in ("input_tokens", "output_tokens", "cost_usd")},
                                "model": data.get("model"), "error": str(error) if error else None})
        self.events.emit("check", self.stop_id() if callable(self.stop_id) else self.stop_id, role=self.role,
                         question=BLOCKED_CHECK_QUESTION, verdict=None if error else data.get("choice"),
                         confidence=None if error else data.get("confidence"),
                         probabilities=None if error else data.get("probabilities"), record=data.get("record_path"),
                         error={"type": "BlockedCheckError", "message": str(error), "kind": None,
                                "record_path": data.get("record_path")} if error else None,
                         x={"state": data.get("state")} if data.get("state") is not None else None)


def blocked_check_recorder(events: EventLog, stop_id: Callable[[], int | None] | int | None = None,
                           *, role: str = BLOCKED_CHECK_ROLE) -> BlockedCheckRows:
    """``BlockedCheckRows(events, stop_id, role=role)``."""
    return BlockedCheckRows(events, stop_id, role=role)


def record_blocked_checks(executor, events: EventLog, stop_id: Callable[[], int | None] | int | None = None
                          ) -> BlockedCheckRows:
    """The one way a trip, opened after its executor, makes the blocked check's verdicts its ``check`` rows: the
    executor's ``set_record`` (``mapnav_toolkit.controller.PointController.set_record``, or a wrapper's that forwards
    to it) is handed a ``BlockedCheckRows``, which is returned (its ``usage_rows`` are the blocked check's usage). An
    executor without ``set_record`` is refused (TypeError)."""
    set_record = getattr(executor, "set_record", None)
    if not callable(set_record):
        raise TypeError(f"{type(executor).__name__} has no set_record: its blocked-check verdicts cannot be recorded")
    rows = BlockedCheckRows(events, stop_id)
    set_record(rows)
    return rows


# ----- rejected replies and limits ----------------------------------------------------------------------------------
REJECTED_NEXT = ("reask", "fallback", "end_trip", "kept")


def record_rejected(recorded: "RecordedGateway", *, problems: Sequence[str], reasks_used: int, reasks_left: int,
                    next: str) -> int:
    """One ``reply_rejected`` row for the last reply ``recorded`` received (its role, the stop it reads, its
    model_call end row as cause). Returns the row's seq."""
    if next not in REJECTED_NEXT:
        raise ValueError(f"next must be one of {REJECTED_NEXT}, not {next!r}")
    return recorded.events.emit("reply_rejected", recorded._stop(), role=recorded.role, cause=recorded.last_end,
                                 problems=[str(p) for p in problems], reasks_used=reasks_used,
                                 reasks_left=reasks_left, next=next)


def limit_reached(events: EventLog, stop_id: int | None, /, *, name: str, value: float, limit: float,
                  effect: str = "ended_trip") -> int:
    """The ``limit`` row of a budget reached: its name (the harness's word), the value that reached it, the limit and
    its effect ("ended_trip", or "refused_request" for a request refused while the trip goes on, e.g. a tool round
    past its budget). Returns the row's seq."""
    return events.emit("limit", stop_id, name=name, value=value, limit=limit, effect=effect)


def ended_by_limit(events: EventLog, stop_id: int | None, /, *, name: str, value: float, limit: float,
                   termination: str | None = None, **details):
    """The TripEnd of a budget that ends the trip (termination ``termination``, default ``name``; its details), after
    its ``limit`` row: ``raise ended_by_limit(...)``."""
    from .loop import TripEnd
    limit_reached(events, stop_id, name=name, value=value, limit=limit, effect="ended_trip")
    return TripEnd(termination or name, **details)


# ----- the localization row ----------------------------------------------------------------------------------------

def odometry_t_s(odom: Mapping | None) -> float | None:
    """The odometry clock of a capture (``OdomPose.to_dict()``'s ``t_s``): the time a placement about that capture is
    judged at (the localization column, the init gate's later judging); None when it holds no number."""
    value = odom.get("t_s") if isinstance(odom, Mapping) else None
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _finite(v: int | float) -> bool:
    """math.isfinite, False for an int too large for a float (OverflowError)."""
    try:
        return math.isfinite(v)
    except OverflowError:
        return False


def map_point_problem(value: Any) -> str | None:
    """What is wrong with a localization's ``map_point`` (events minor 1.3, P24), or None: it is [fx, fy], two finite
    numbers (not booleans) in [0, 1], fractions of the map picture, fx to the right and fy down from its top-left
    corner (the parse's node convention, which the evaluation side places through the level's warp)."""
    ok = (isinstance(value, (list, tuple)) and len(value) == 2
          and all(isinstance(v, (int, float)) and not isinstance(v, bool) and _finite(v) and 0.0 <= v <= 1.0
                  for v in value))
    return None if ok else f"a map_point is [fx, fy], two finite fractions of the map picture in [0, 1], not {value!r}"


def localization_data(*, source: str, counted: bool, node: str | None, facing: str | None = None,
                      hypotheses: Sequence[Mapping] | None = None, trigger: str | None = None,
                      loc_index: int | None = None, t_s: float | None = None, fallback: str | None = None,
                      map_point: Sequence[float] | None = None) -> dict:
    """The data of one ``localization`` row (mapnav.events/1, every field its schema requires), one form for every
    harness: ``emit("localization", stop_id, cause=..., span=..., x=..., **localization_data(...))``. ``counted``
    is the harness's declaration (true exactly for its counted sources, event rule S7); the evaluation side's init
    gate in setting U judges the first counted row with a map point or a node, so such a row needs the odometry time of
    the capture it is about (``odometry_t_s``): ValueError otherwise, before anything is written. ``map_point``
    (events minor 1.3, P24): where the method placed the robot as fractions of the map picture
    (``map_point_problem``), written only when given, so a row of the node form keeps its bytes; with it, ``node`` is
    optional, the harness's own diagnostic."""
    if not isinstance(counted, bool):
        raise ValueError(f"a localization row's counted is true or false, not {counted!r}")
    if map_point is not None:
        problem = map_point_problem(map_point)
        if problem:
            raise ValueError(f"{problem} (source {source!r})")
    if counted and (node is not None or map_point is not None) and t_s is None:
        what = f"a node ({node!r}" if node is not None else f"a map point ({list(map_point)!r}"
        raise ValueError(f"a counted localization with {what}, source {source!r}) needs the odometry time of the "
                         "capture it is about (t_s)")
    return {"source": source, "counted": counted, "node": node, "facing": facing,
            "hypotheses": None if hypotheses is None else list(hypotheses), "trigger": trigger,
            "loc_index": loc_index, "t_s": t_s, "fallback": fallback,
            **({} if map_point is None else {"map_point": [float(map_point[0]), float(map_point[1])]})}


# ----- the trip_end row's error -------------------------------------------------------------------------------------
ERROR_KEYS = ("type", "message", "kind", "record_path", "traceback")


def error_row(value: Any, default_type: str = "TripError") -> dict | None:
    """An error as an event row holds it (the envelope's ``error``), one form for every harness: a recorded error
    ({type, message, ...}) keeps its keys; an executor's failure details ({"kind", "error"}: the point controller's
    outcome) become {type ExecutionError, message: the error, kind}; a step's details holding the controller's
    (``controller``) are read through it; anything else is ``{type: default_type, message: str(value)}``."""
    if value is None:
        return None
    if isinstance(value, Mapping):
        if isinstance(value.get("type"), str) and value["type"] and "message" in value:
            out = {"type": value["type"], "message": str(value["message"])}
            out.update({k: value[k] for k in ("kind", "record_path") if k in value})
            if isinstance(value.get("traceback"), str):
                out["traceback"] = value["traceback"]
            return out
        if isinstance(value.get("controller"), Mapping):
            return error_row(value["controller"], default_type)
        if "error" in value:
            inner = value["error"]
            if isinstance(inner, Mapping):
                return error_row(inner, default_type)
            kind = value.get("kind")
            return {"type": "ExecutionError", "message": str(inner), "kind": kind if isinstance(kind, str) else None}
    return {"type": default_type, "message": str(value)}


def trip_end_error(termination: str, details: Mapping | None) -> dict | None:
    """The trip_end row's ``error`` of a trip that ended ``termination`` with ``details``: ``error_row`` of the
    details' error (an execution error's default type ExecutionError, any other TripError); None without one."""
    from .protocol import EXECUTION_ERROR
    error = (details or {}).get("error")
    return error_row(error, "ExecutionError" if termination == EXECUTION_ERROR else "TripError")


__all__ = ["ARRIVAL_DECLARED", "BLOCKED_CHECK_QUESTION", "BLOCKED_CHECK_ROLE", "BlockedCheckRows", "COMMON_KINDS",
           "ERROR_KEYS", "EventLog", "MODEL_CALL_ATTEMPT", "PHASED_KINDS", "REJECTED_NEXT",
           "ROLE_KINDS", "RecordedGateway", "record_rejected", "SCHEMA_DIR", "SCHEMA_MINOR", "SCHEMA_VERSION",
           "schema_dir",
           "blocked_check_recorder", "check_kind", "ended_by_limit", "error_row", "gateway_error_data", "git_state",
           "harness_version", "limit_reached", "localization_data", "map_point_problem", "odometry_t_s", "record_blocked_checks",
           "offered_tool_schemas", "sha256_text", "tree_sha256", "trip_end_error", "trip_start_data", "trip_usage", "trip_usage_rows",
           "usage_by_role", "usage_totals"]
