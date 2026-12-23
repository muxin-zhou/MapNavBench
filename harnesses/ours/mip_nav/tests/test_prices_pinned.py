"""One pinned price table (0.9.3; decided by the lead of the repair): our recorder
prices the study's models from the framework's table (``mapnav_agent.seats.prices``, models.json), the table the run ledger's
money cap and the study's money limit price by, through our reader (``mip.tools.map2world.prices``), never through MIP's own
pricing (``mip.core.pricing``, kept as pinned, which prices MIP's own records by litellm's map), and no price comes from the
network: every MIP process is told the table's path and keeps litellm's own price map local (``trip.price_environment``). The
probes run in MIP's interpreter with every socket blocked, litellm's price map unreadable and MIP's rate functions refusing,
both replaced before our modules are imported; litellm's map address is a dead port on this machine, so that nothing could
leave it even if the block failed."""
import json
from pathlib import Path
import re
import subprocess

import pytest

from mapnav_agent.seats import prices
from mip_nav import trip
from mip_nav.trip import MIP_CODE, mip_python
from standin import needs_mip

DEAD_MAP_URL = "http://127.0.0.1:9/model_prices.json"
PROBE = r"""
import json, socket, sys
from types import SimpleNamespace
tried, read, asked = [], [], []
def blocked(*args, **kwargs):
    tried.append(repr(args[:2])[:120])
    raise OSError("the test blocks the network")
socket.getaddrinfo = blocked
socket.create_connection = blocked
socket.socket.connect = lambda self, *args: blocked(*args)
socket.socket.connect_ex = lambda self, *args: blocked(*args)
import litellm                              # MIP's modules import it: its price map must load from its own file
class Untouchable(dict):
    def get(self, *args, **kwargs):
        read.append(repr(args[:1]))
        raise AssertionError("litellm's price map was read")
    __getitem__ = __contains__ = get
litellm.model_cost = Untouchable()
from mip.core import pricing
mips = {"rates_for": pricing.rates_for, "price_ledger": pricing.price_ledger}
def refusing(name):
    def ask(*args, **kwargs):
        asked.append(name)
        raise AssertionError(f"mip.core.pricing.{name} was asked for a price")
    return ask
for name in mips:                           # before our modules import anything of MIP's pricing
    setattr(pricing, name, refusing(name))
from mip.tools.map2world import prices, recorder
models, usage = sys.argv[1:], json.loads(sys.stdin.read() or "{}")
out = {"variable": prices.PRICE_TABLE_ENV, "rates": {}, "usd": {}}
for model in models:
    seat = recorder.TripRecorder()
    seat.on_run_start(SimpleNamespace(adapter=SimpleNamespace(inherent={}), app={"agent": {"model": {"id": model}}}))
    out["rates"][model] = prices.pinned_rates(model)
    out["usd"][model] = seat._priced(usage.get(model) or {"input_tokens": 1000, "output_tokens": 100})[1]
out.update(tried=tried, read=list(read), asked=list(asked))
try:                                        # the control: MIP's own price asks its rate function, which reads litellm's map
    mips["price_ledger"]({"gpt-6-astra": dict.fromkeys(pricing.LEDGER_KEYS, 1)})
except AssertionError:
    pass
try:
    mips["rates_for"]("gpt-6-astra")
except AssertionError:
    pass
out.update(control_asked=asked, control_read=len(read) > len(out["read"]))
print(json.dumps(out))
"""
SEATS = {"claude-opus-5-5": "mip:cc", "gpt-6-astra": "mip:codex"}
# A call's usage as each seat's record gives it (the Claude CLI's message, the Codex CLI's totals), with every token kind it has.
USAGE = {"claude-opus-5-5": {"input_tokens": 1000, "cache_read_input_tokens": 20000, "output_tokens": 500,
                             "cache_creation": {"ephemeral_1h_input_tokens": 3000}},
         "gpt-6-astra": {"input_tokens": 30000, "cached_input_tokens": 20000, "output_tokens": 700}}
TOKENS = {"claude-opus-5-5": {"input": 1000, "cache_read": 20000, "cache_write": 3000, "output": 500},
          "gpt-6-astra": {"input": 10000, "cache_read": 20000, "cache_write": 0, "output": 700}}


def probe(env: dict, *models: str) -> dict:
    done = subprocess.run([mip_python(), "-B", "-c", PROBE, *models], cwd=MIP_CODE, input=json.dumps(USAGE),
                          env={**env, "LITELLM_MODEL_COST_MAP_URL": DEAD_MAP_URL}, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout.strip().rsplit("\n", 1)[-1])


@pytest.fixture
def plain(monkeypatch):
    """The harness's own environment holds neither variable: what a MIP process gets of them is the trip's doing."""
    for name in (trip.PRICE_TABLE_ENV, "LITELLM_LOCAL_MODEL_COST_MAP", "LITELLM_MODEL_COST_MAP_URL"):
        monkeypatch.delenv(name, raising=False)


def test_every_mip_process_is_told_the_pinned_table_and_keeps_litellm_s_map_local(plain):
    env = trip.mip_environment()
    assert env[trip.PRICE_TABLE_ENV].endswith("mapnav_agent/seats/models.json")
    assert json.loads(open(env[trip.PRICE_TABLE_ENV], encoding="utf-8").read())["schema"] == "mapnav.models/1"
    assert env["LITELLM_LOCAL_MODEL_COST_MAP"] == "True"


def test_the_recorder_prices_the_study_s_models_from_the_pinned_table_and_never_from_the_network(plain):
    """Fails when a price comes from the network (a connection litellm tries for its map is seen) or from anything but the
    table: each round model's rates, and what the recorder prices a call of its seat at, are the table's."""
    needs_mip()
    out = probe(trip.mip_environment(), "claude-opus-5-5", "gpt-6-astra", "gpt-unpriced")
    assert out["tried"] == [] and out["variable"] == trip.PRICE_TABLE_ENV
    for model, seat in SEATS.items():
        table, got = prices.prices_for(model, seat), out["rates"][model]
        assert got["key"] == f"pinned:{model}"
        assert got["input"] == pytest.approx(table["input"] / 1e6) and got["output"] == pytest.approx(table["output"] / 1e6)
        assert got["cache_read"] == pytest.approx(table["cache_read"] / 1e6)
        assert got["cache_write_1h"] == got["cache_write_5m"] == pytest.approx(table.get("cache_write", 0.0) / 1e6)
        assert out["usd"][model] == pytest.approx(sum(n * table.get(kind, 0.0) for kind, n in TOKENS[model].items()) / 1e6)
    assert out["rates"]["gpt-unpriced"] is None and out["usd"]["gpt-unpriced"] is None     # unpriced, never litellm's price


def test_the_recorder_takes_no_price_from_mip_s_pricing_or_litellm_and_without_its_table_prices_nothing(plain, tmp_path):
    """Fails if our recorder ever takes a rate from ``mip.core.pricing`` (its ``rates_for``, or its ``price_ledger``, which
    asks it) or reads litellm's price map, with the table named, not named, unreadable or missing; without a readable table
    every rate and every call's price is None (unpriced), never zero. The control: the probe sees MIP's own price ask its rate
    function and read litellm's map. And neither our reader nor the recorder names either outside its docstrings."""
    needs_mip()
    unreadable = tmp_path / "models.json"
    unreadable.write_text("{ not a table")
    named = trip.mip_environment()
    unnamed = {k: v for k, v in named.items() if k != trip.PRICE_TABLE_ENV}
    for case, env in (("named", named), ("not named", unnamed), ("unreadable", {**named, trip.PRICE_TABLE_ENV: str(unreadable)}),
                      ("missing", {**named, trip.PRICE_TABLE_ENV: str(tmp_path / "none.json")})):
        out = probe(env, *SEATS)
        assert (out["asked"], out["read"], out["tried"]) == ([], [], []), case
        assert out["control_asked"] == ["rates_for"] and out["control_read"], case
        if case == "named":
            assert all(out["usd"][model] > 0 for model in SEATS)
        else:
            assert out["rates"] == out["usd"] == dict.fromkeys(SEATS), case
    tools = Path(MIP_CODE) / "mip" / "tools" / "map2world"
    for name in ("prices.py", "recorder.py"):
        code = re.sub(r'""".*?"""', "", (tools / name).read_text(encoding="utf-8"), flags=re.S)
        assert not re.search(r"\b(litellm|rates_for|price_ledger)\b", code), name


def test_the_probe_sees_a_price_map_fetched_from_the_network(plain):
    """The control: without the switch litellm fetches its map as it is imported, and the probe sees the attempt; so the tests
    above fail if a MIP process ever fetches a price."""
    needs_mip()
    env = trip.mip_environment()
    del env["LITELLM_LOCAL_MODEL_COST_MAP"]
    assert probe(env)["tried"]
