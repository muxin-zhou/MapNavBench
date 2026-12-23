"""The run's pinned prices: the one table our recorder (``recorder.py``) prices every model call and every session's settle
by (mip_nav 0.9.3; chosen by the coordinator of the clean round, not yet confirmed by the owner).

The trip names the table's path in ``MIP_PRICE_TABLE`` (mip_nav.trip.price_environment: the framework's
mapnav_agent/seats/models.json, schema mapnav.models/1, which the run ledger's catch-ups and the study's money limit price
by too). Only that table prices here. A table not named, one that cannot be read, or a model it does not price leaves the
cost None: unpriced, never litellm's rate and never zero (the run ledger then records the gap, and the clean round's
driver prices the run from its tokens or charges its reservation). Nothing here takes a rate from anywhere else: of MIP's
own pricing (mip.core.pricing, kept byte for byte as pinned, which still prices MIP's own cost records by litellm's local
map) it uses the token bookkeeping alone, ``price`` (a ledger row times the rates it is handed) and ``is_local`` (local
inference: no bill). tests/test_prices_pinned.py holds all of it.
"""

from __future__ import annotations

from functools import lru_cache
import json
import os
from typing import Any

from mip.core.pricing import is_local, price

PRICE_TABLE_ENV = "MIP_PRICE_TABLE"  # the table's path, as the trip names it
PER_MTOK = 1e-6  # the table's rates are USD per million tokens; a ledger row of MIP's is priced per token


@lru_cache(maxsize=None)
def _note(text: str) -> None:
    """One line in the runner's log, once per text."""
    print(f"[map2world] prices: {text}", flush=True)


@lru_cache(maxsize=4)
def _rows(path: str) -> dict[str, list[dict[str, Any]]] | None:
    """The table's rows by model id; None when it cannot be read."""
    try:
        with open(path, encoding="utf-8") as fh:
            doc = json.load(fh)
        rows: dict[str, list[dict[str, Any]]] = {}
        for row in doc["rows"]:
            rows.setdefault(str(row["model"]), []).append(row)
        return rows
    except (OSError, ValueError, KeyError, TypeError) as exc:
        _note(f"the pinned price table {path} cannot be read ({exc}): every cost is left null (unpriced)")
        return None


def pinned_rates(model: str, price_key: str | None = None) -> dict[str, Any] | None:
    """The five per-token rates of a model from the pinned table, in the shape MIP's ``price`` takes: its row on a MIP seat if it
    has one, else its only priced row (keys tried: the model id, the id past a routing prefix, the models table's ``price:`` key
    and that key past its prefix). The table's one cache-write rate prices both tiers (the Claude CLI writes the one-hour tier
    only; the Codex CLI reports no cache writes). None when no table is named, it cannot be read, or it prices no such model."""
    path = os.environ.get(PRICE_TABLE_ENV)
    if not path:
        _note(f"no pinned price table is named ({PRICE_TABLE_ENV}): every cost is left null (unpriced)")
        return None
    rows = _rows(path)
    if rows is None:
        return None
    keys = [model, model.split("/", 1)[-1], price_key or "", (price_key or "").split("/", 1)[-1]]
    found = next((rows[k] for k in keys if k and rows.get(k)), [])
    priced = [r for r in found if isinstance(r.get("usd_per_mtok"), dict)]
    row = next((r for r in priced if any(str(s).startswith("mip:") for s in r.get("seats") or ())),
               priced[0] if priced else None)
    if row is None:
        return None
    usd = row["usd_per_mtok"]
    try:
        write = float(usd.get("cache_write") or 0.0) * PER_MTOK
        return {
            "key": f"pinned:{row.get('id', row['model'])}",
            "input": float(usd["input"]) * PER_MTOK,
            "cache_read": float(usd.get("cache_read") or 0.0) * PER_MTOK,
            "cache_write_5m": write,
            "cache_write_1h": write,
            "cache_write_1h_rule": "table",
            "output": float(usd["output"]) * PER_MTOK,
        }
    except (KeyError, TypeError, ValueError):
        return None  # a row without its input and output rates is no price


def pinned_price(
    ledger: dict[str, dict[str, int]], price_keys: dict[str, str] | None = None
) -> tuple[float | None, str, dict[str, Any]]:
    """USD for a whole ledger of MIP's at the pinned rates, counted as MIP counts a ledger: (usd, source, the rates per model);
    source ``priced`` when every model is priced, ``local`` when every model is local inference, ``unpriced`` when any other
    model has no pinned rate (usd None: a partial bill is not a bill)."""
    price_keys = price_keys or {}
    usd, rates_used, missing, api_models = 0.0, {}, [], 0
    for model, row in ledger.items():
        if is_local(model):
            rates_used[model] = None
            continue
        api_models += 1
        rates = pinned_rates(model, price_keys.get(model) or price_keys.get(model.split("/", 1)[-1]))
        rates_used[model] = rates
        if rates is None:
            missing.append(model)
            continue
        usd += price(row, rates)
    if missing:
        return None, "unpriced", rates_used
    if api_models == 0:
        return None, "local", rates_used
    return round(usd, 6), "priced", rates_used
