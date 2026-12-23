"""The seat layer (fw-4): one interface, one record, one price table for every way a harness reaches a model.

- ``SEATS`` (``registry``): every seat, framework and MIP alike: the CLI seats (claude, codex), Jev, the API seats
  (anthropic_api, openai_api: opt-in), the offline seats (scripted, replay), the decision models (system_one) and
  MIP's seats (mip:cc, mip:codex, mip:mini). ``gateways.BACKENDS`` is the registered seats marked ``backend``.
- ``SeatRecord`` (``record``, ``mapnav.seat/1``): product, wire, tool surface, session policy, client pin, price row;
  every harness writes one per model role into its result (``seats``), mip_nav by bridging MIP's own Harness record
  (``record.from_mip``).
- ``prices``: the framework's one price table (``models.json``); a gateway given no prices takes its row's.
- ``pins``: the CLI pin (native binary sha256 and version) and the comparison run's drift refusal.

    gw = make("replay", trip_dir=trip, recorded=old_trip / "navigator")     # any registered framework seat
    rec = record_for("claude", model="claude-opus-5-5", tool_surface="none", session_policy="fresh_per_call")
"""
from __future__ import annotations

from pathlib import Path

from .record import SEAT_SCHEMA, SESSION_POLICIES, SeatRecord, SeatRecordError, from_mip, read
from .registry import SEATS, SeatRefused, SeatSpec, backends, register, seat

__all__ = ["SEATS", "SEAT_SCHEMA", "SESSION_POLICIES", "SeatRecord", "SeatRecordError", "SeatRefused", "SeatSpec",
           "backends", "from_mip", "gateway_seat", "make", "read", "record_for", "register", "seat"]


def make(name: str, *, model: str = "", effort: str | None = None, trip_dir, **options):
    """A gateway of the registered framework seat ``name`` (SEAT_UNKNOWN, SEAT_NO_GATEWAY otherwise), priced from
    the table when no ``prices_usd_per_mtok`` is given. ``model``/``effort`` default to the seat class's own where it
    has one (the offline seats)."""
    from ..gateways.base import NO_EFFORT
    from .prices import prices_for
    cls = seat(name).load()
    kwargs = dict(options)
    if model:
        kwargs["model"] = model
    if effort is not None:
        kwargs["effort"] = effort
    elif not getattr(cls, "takes_effort", True):
        kwargs["effort"] = NO_EFFORT
    if "prices_usd_per_mtok" not in kwargs and model and prices_for(model, name) is not None:
        kwargs["prices_usd_per_mtok"] = prices_for(model, name)
    return cls(trip_dir=trip_dir, **kwargs)


def record_for(name: str, *, model: str | None, tool_surface: str, session_policy: str,
               client: dict | None = None) -> SeatRecord:
    """The seat record of a role that ran ``model`` on the registered seat ``name``: the seat's facts, the harness's
    tool surface and session policy, the client pin, and the price row the table has for the model on that seat."""
    from .prices import price_row
    row = price_row(model, name)
    return seat(name).record(tool_surface=tool_surface, session_policy=session_policy, client=client,
                             price_row=None if row is None else row.id)


def gateway_seat(gateway, *, tool_surface: str, session_policy: str) -> SeatRecord:
    """The seat record of a role that ran on a framework ``gateway``: its backend's seat, and, for a gateway over a
    command-line client (it has an ``executable``), that client's pin (``pins``: the native binary's sha256, and the
    version the gateway's own probe read, through the gateway's transport). A gateway of no registered seat (a test
    double) is recorded under its backend name as an unregistered seat."""
    from .pins import native_binary, sha256_of
    from .prices import price_row
    name, model = str(getattr(gateway, "backend", "unknown")), getattr(gateway, "model", None)
    client = None
    executable = getattr(gateway, "executable", None)
    if executable:
        path = Path(str(executable)).expanduser()
        native = native_binary(path) if path.is_file() else None
        client = {"path": str(path), "native": None if native is None else str(native),
                  "sha256": sha256_of(native) if native is not None and native.is_file() else None,
                  "version": (gateway.client() or {}).get("version")}
    if name not in SEATS:
        row = price_row(model, name)
        return SeatRecord(seat=name, product=f"unregistered seat ({type(gateway).__name__})", wire="unknown",
                          tool_surface=tool_surface, session_policy=session_policy, client=client,
                          price_row=None if row is None else row.id)
    return record_for(name, model=model, tool_surface=tool_surface, session_policy=session_policy, client=client)
