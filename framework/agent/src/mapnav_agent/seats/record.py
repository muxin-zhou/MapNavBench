"""The seat record (``mapnav.seat/1``): how one role of a run reached its model, in one schema for every harness.

A seat is the client stack between a harness and a model: the product (the Claude Code CLI, the Codex CLI, the
Claude Agent SDK, an HTTP API), its wire, the tool surface the model was given, the session policy the harness ran it
with, and the client binary it ran (path, native binary sha256, ``--version``). A mip_nav row (MIP's seats, bridged
by ``from_mip``) and a MapGPT row (the framework's gateways) name their seats in this one shape, so a harness and its
baseline either share a seat or the table names the difference.

Old records have no seat record: ``read`` returns None for them, and refuses a record of an unknown schema.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

SEAT_SCHEMA = "mapnav.seat/1"
ORIGINS = ("framework", "mip")
# How a harness runs a seat's sessions:
# - per_trip: one session a trip, the model running the loop (MIP's seats);
# - resumed: one conversation a trip, every call resuming it (the framework's CLI gateways, an API seat's history);
# - fresh_per_call: every call opens a fresh session (MapGPT: its upstream keeps no conversation);
# - stateless: every request stands alone (a decision model's typed question).
SESSION_POLICIES = ("per_trip", "resumed", "fresh_per_call", "stateless")
CLIENT_KEYS = ("path", "native", "sha256", "version")


class SeatRecordError(ValueError):
    """A seat record that does not hold to ``mapnav.seat/1``: the message starts with SEAT_RECORD and says the fix."""


@dataclass(frozen=True)
class SeatRecord:
    """One role's seat. ``seat``: the registry name (``mapnav_agent.seats.SEATS``); ``client``: the client binary the
    seat ran ({path, native, sha256, version}, ``pins.cli_pin``), None for a seat without one (an API, the scripted or
    replay seat); ``price_row``: the models table row its calls are priced by (``prices``), None for none."""
    seat: str
    product: str
    wire: str
    tool_surface: str
    session_policy: str
    origin: str = "framework"
    client: Mapping[str, Any] | None = None
    price_row: str | None = None

    def __post_init__(self):
        for name in ("seat", "product", "wire", "tool_surface"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise SeatRecordError(f"SEAT_RECORD: {name} is empty; every seat names its {name}")
        if self.session_policy not in SESSION_POLICIES:
            raise SeatRecordError(f"SEAT_RECORD: session_policy {self.session_policy!r} is not one of "
                                  f"{list(SESSION_POLICIES)}; name how the harness runs the seat's sessions")
        if self.origin not in ORIGINS:
            raise SeatRecordError(f"SEAT_RECORD: origin {self.origin!r} is not one of {list(ORIGINS)}")
        if self.client is not None:
            extra = sorted(set(self.client) - set(CLIENT_KEYS))
            if extra:
                raise SeatRecordError(f"SEAT_RECORD: client holds {extra}; a client is {list(CLIENT_KEYS)}")
            object.__setattr__(self, "client", {key: self.client.get(key) for key in CLIENT_KEYS})

    def as_dict(self) -> dict:
        return {"schema": SEAT_SCHEMA, **asdict(self), "client": None if self.client is None else dict(self.client)}


def read(value: Mapping[str, Any] | None) -> SeatRecord | None:
    """A recorded seat back as a SeatRecord; None for a record written before seat records existed (no value).
    SeatRecordError for another schema or a record that does not hold to this one."""
    if value is None:
        return None
    if not isinstance(value, Mapping) or value.get("schema") != SEAT_SCHEMA:
        raise SeatRecordError(f"SEAT_RECORD: not a {SEAT_SCHEMA} record: {value!r:.120}")
    fields = {key: val for key, val in value.items() if key != "schema"}
    try:
        return SeatRecord(**fields)
    except TypeError as exc:
        raise SeatRecordError(f"SEAT_RECORD: {exc}; a {SEAT_SCHEMA} record holds {list(SeatRecord.__annotations__)}") \
            from None


# MIP's seats by their name on MIP's command line (``harness=<name>``, mip_nav's ``trip.SEATS``) and the session policy
# mip_nav runs each with: one session a trip, the model running the loop.
MIP_SEATS = {"cc": "mip:cc", "codex": "mip:codex", "mini": "mip:mini"}


def from_mip(name: str, inherent: Mapping[str, Any] | None, *, client: Mapping[str, Any] | None = None,
             price_row: str | None = None) -> SeatRecord:
    """The seat record of a mip_nav role: MIP's own Harness record for the run (summary.json ``harness_inherent``:
    product, wire, tool_surface) bridged into ``mapnav.seat/1``. ``client``: the CLI the seat ran as MIP's seat pinned
    it ({path, sha256, version}; MIP's ``cli_pin`` also gives ``native``). What MIP's record lacks (MIP wrote no
    summary) is taken from the seat registry, which states MIP's product and wire for each seat; the tool surface,
    which only MIP's record of the run knows, is "unknown (MIP wrote no harness record)". A wire MIP's record gives as
    null (a seat MIP routes through no gateway) is "none"."""
    from .registry import SEATS
    if name not in MIP_SEATS:
        raise SeatRecordError(f"SEAT_RECORD: {name!r} is not one of MIP's seats {sorted(MIP_SEATS)}")
    spec = SEATS[MIP_SEATS[name]]
    inherent = inherent or {}
    pin = inherent.get("cli") if isinstance(inherent.get("cli"), Mapping) else None
    chosen = client if client is not None else pin
    wire = (inherent.get("wire") or "none") if "wire" in inherent else spec.wire
    return SeatRecord(seat=spec.name, product=str(inherent.get("product") or spec.product), wire=str(wire),
                      tool_surface=str(inherent.get("tool_surface") or "unknown (MIP wrote no harness record)"),
                      session_policy="per_trip", origin="mip",
                      client=None if chosen is None else {k: chosen.get(k) for k in CLIENT_KEYS},
                      price_row=price_row)
