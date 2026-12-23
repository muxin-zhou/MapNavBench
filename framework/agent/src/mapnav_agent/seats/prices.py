"""The framework's one price table (``models.json``, schema ``mapnav.models/1``): model -> seats -> price row.

Every seat prices its calls from here when its client reports no cost of its own: the framework's gateways (a call's
``cost_source`` "price_table") and the bridge of mip_nav's MIP seats (its seat record names the row). A row's prices are
USD per million tokens {input, cache_read?, cache_write?, output} with their source; a row whose price no source states
is null, never a guess. ``price_row(model, seat)`` finds the row; ``prices_for`` gives its prices or None.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
import json
from typing import Mapping

from .registry import SeatRefused

MODELS_SCHEMA = "mapnav.models/1"
PRICE_KEYS = ("input", "cache_read", "cache_write", "output")
REQUIRED_PRICES = ("input", "output")


@dataclass(frozen=True)
class PriceRow:
    id: str
    model: str
    seats: tuple[str, ...]
    usd_per_mtok: Mapping[str, float] | None
    source: str


def parse_table(doc) -> dict[str, PriceRow]:
    """The rows of a models table, checked (SEAT_PRICE_TABLE names what is wrong): the schema, unique row ids, one row
    per (model, seat), known seats, prices numbers >= 0 with input and output, every row's source."""
    from .registry import SEATS
    if not isinstance(doc, Mapping) or doc.get("schema") != MODELS_SCHEMA or not isinstance(doc.get("rows"), list):
        raise SeatRefused("SEAT_PRICE_TABLE", f"the models table must be {{schema: {MODELS_SCHEMA}, rows: [...]}}")
    rows, pairs = {}, set()
    for raw in doc["rows"]:
        where = f"row {raw.get('id') if isinstance(raw, Mapping) else raw!r}"
        if not isinstance(raw, Mapping) or set(raw) != {"id", "model", "seats", "usd_per_mtok", "source"}:
            raise SeatRefused("SEAT_PRICE_TABLE", f"{where}: a row holds exactly id, model, seats, usd_per_mtok, source")
        if raw["id"] in rows:
            raise SeatRefused("SEAT_PRICE_TABLE", f"{where}: a second row with this id")
        if not isinstance(raw["source"], str) or not raw["source"].strip():
            raise SeatRefused("SEAT_PRICE_TABLE", f"{where}: every price states its source")
        unknown = sorted(set(raw["seats"]) - set(SEATS))
        if not raw["seats"] or unknown:
            raise SeatRefused("SEAT_PRICE_TABLE", f"{where}: seats {unknown or '[]'} are not registered seats")
        prices = raw["usd_per_mtok"]
        if prices is not None:
            bad = (not isinstance(prices, Mapping) or set(prices) - set(PRICE_KEYS)
                   or any(k not in prices for k in REQUIRED_PRICES)
                   or any(isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0 for v in prices.values()))
            if bad:
                raise SeatRefused("SEAT_PRICE_TABLE", f"{where}: usd_per_mtok is null or {{input, output, "
                                                      f"cache_read?, cache_write?}} of numbers >= 0")
        for seat in raw["seats"]:
            if (raw["model"], seat) in pairs:
                raise SeatRefused("SEAT_PRICE_TABLE", f"{where}: a second price for {raw['model']} on {seat}")
            pairs.add((raw["model"], seat))
        rows[raw["id"]] = PriceRow(raw["id"], raw["model"], tuple(raw["seats"]),
                                   None if prices is None else dict(prices), raw["source"])
    return rows


@lru_cache(maxsize=1)
def table() -> dict[str, PriceRow]:
    """The shipped table (package data), parsed once."""
    text = resources.files(__package__).joinpath("models.json").read_text(encoding="utf-8")
    return parse_table(json.loads(text))


def price_row(model: str | None, seat: str) -> PriceRow | None:
    """The row pricing ``model`` on ``seat``; None when the table has none."""
    return next((row for row in table().values() if row.model == model and seat in row.seats), None)


def prices_for(model: str | None, seat: str) -> dict | None:
    """The prices of ``model`` on ``seat`` (USD per million tokens), None when unpriced."""
    row = price_row(model, seat)
    return None if row is None or row.usd_per_mtok is None else dict(row.usd_per_mtok)
