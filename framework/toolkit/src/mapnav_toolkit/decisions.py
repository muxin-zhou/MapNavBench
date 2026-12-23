"""Decision models: typed questions about a state (Choice, Score, yes/no) answered with calibrated probabilities, over
one HTTP API, TypeSafe's System One, which more than one provider serves. What the harnesses share of it, defined once:
the providers (``PROVIDERS``: each one's base URL and the environment variable that holds its key in a harness's
process), the model families (``DECISION_FAMILIES``: the provider a model id's family names), the library of the
decision models the framework knows (``DECISION_MODELS``, listed by ``./mapnav decision-models``), ONE HTTP client
(``DecisionClient``: the request to a provider's endpoint, its time limit, the retries and the redaction of the key
from what is stored), the check of a reply's choice distribution and the token usage a reply reports. Each harness
builds its own request and reads its own answers (the blocked check, ``blocked_check``; hm_rd's step check), with its
own model and limits. Jev is one family of decision models (TypeSafe's).

Adding a provider or a model family is done here and nowhere else: a provider is an entry in ``PROVIDERS`` (its name,
base URL and key variable, with their source), a family an entry in ``DECISION_FAMILIES``, its name naming its
provider, and each model the framework offers an entry in ``DECISION_MODELS``. Every harness's decision roles can then
run it (``./mapnav run --backend ROLE=<provider> --model
ROLE=<model id>``); the machine profile's ``decision_keys`` names the provider's key file (``./mapnav machine``).
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import time
from typing import Any, Callable, Iterator, Mapping
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from .runtime import ContractError, finite

# System One's path under a provider's base URL, joined after the base URL's trailing slashes are stripped (source:
# the official TypeSafe JS SDK 0.7.0, whose systemOne POSTs to base URL + "/v1/systemone"; supervisor's reading of its
# dist/index.mjs, 2026-10-20). Every request carries the provider's key as a bearer token (``bearer_headers``).
SYSTEM_ONE_PATH = "/v1/systemone"


@dataclass(frozen=True)
class DecisionProvider:
    """A provider of decision models: its name (a decision role's backend), its base URL and the environment variable
    that holds its key in a harness's process (the navigate scaffold requires it when a role runs one of its models,
    and the runner sets it; the key is never read into a record)."""
    name: str
    base_url: str
    key_env: str

    @property
    def endpoint(self) -> str:
        """System One at this provider: the base URL without its trailing slashes, then ``SYSTEM_ONE_PATH``."""
        return self.base_url.rstrip("/") + SYSTEM_ONE_PATH


# The providers. Sources: TypeSafe's base URL is the default of its official clients (TypeSafe JS SDK 0.7.0); Liquid
# AI's is its console documentation, "Getting started" (pasted by the owner, 2026-10-21): "Decision models such as d1
# and d1-ultra ... The endpoint implements TypeSafe's System One API, so the official TypeSafe clients work with the
# base URL below. Base URL https://api.liquid.ai/decisions", its example POSTing to .../decisions/v1/systemone with
# "Authorization: Bearer $LIQUID_API_KEY" (owner, 2026-10-20: "the d1 ultra can be a good candidate for replace jev
# 1.14 ... which using same decision model api"; 2026-10-21: "should able to share same interface with jev").
PROVIDERS = {"typesafe": DecisionProvider("typesafe", "https://api.typesafe.ai", "TYPESAFE_API_KEY"),
             "liquid": DecisionProvider("liquid", "https://api.liquid.ai/decisions", "LIQUID_API_KEY")}
# The decision-model families and the provider each runs at: Jev models on TypeSafe, d1 models on Liquid AI. A model
# id is in a family when it is the family's name or starts with the name and a hyphen (d1, d1-ultra; not d10). A model
# of no family names no provider by its id: a role running it needs its provider given.
DECISION_FAMILIES = {"jev": "typesafe", "d1": "liquid"}


@dataclass(frozen=True)
class DecisionModel:
    """A decision model the framework offers: its id (what ``--model ROLE=<id>`` names), the provider it runs at (its
    family's), and what is known of it, with the source."""
    id: str
    provider: str
    note: str


# The decision-model library: every model any decision role may run, each at its family's provider (a test holds
# that). Owner, 2026-10-21: "for decision model lib add jev 1.14 and d1 ultra from liquid ai as well".
DECISION_MODELS = {m.id: m for m in (
    DecisionModel("jev-1.13.0", "typesafe", "TypeSafe Jev 1.13: the blocked check's default model where a harness runs "
                                            "a model for it (a typed table of measured corridors); our_mip runs a "
                                            "rule instead (blocked_check.RuleBlockedCheck)"),
    DecisionModel("jev-1.14.0", "typesafe", "TypeSafe Jev 1.14: hm_rd's step check (the step's pictures and text); "
                                            "in hm_rd's paid runs"),
    DecisionModel("d1", "liquid", "Liquid AI d1: the same interface as Jev (System One; owner, 2026-10-21: \"should "
                                  "able to share same interface with jev\"); not yet called from this framework"),
    DecisionModel("d1-ultra", "liquid", "Liquid AI d1-ultra: the same interface as Jev (System One; owner, "
                                        "2026-10-20: a candidate to replace Jev 1.14); not yet called from this "
                                        "framework, so whether it takes the step check's pictures is unverified"),
)}
MAX_REPLY_BYTES = 4 * 1024 * 1024             # a longer reply is refused unread
HTTP_ERROR_DETAIL_BYTES = 2048                # of an HTTP error body, kept (redacted) in the attempt record
# The Choice endpoint reports each probability rounded to two decimals. Rounding a
# normalized distribution over n actions moves its total by at most n half-steps.
REPORTED_PROBABILITY_RESOLUTION = 0.01


def provider_of(model: str | None) -> str | None:
    """The provider a model id names: its family's (``DECISION_FAMILIES``); None for an id of no family."""
    return next((name for family, name in DECISION_FAMILIES.items()
                 if model and (model == family or model.startswith(f"{family}-"))), None)


def family_words() -> str:
    """The families and the provider each names, as words for a refusal: "jev, jev-*: typesafe; d1, d1-*: liquid"."""
    return "; ".join(f"{family}, {family}-*: {name}" for family, name in DECISION_FAMILIES.items())


def provider_for(model: str, provider: str | None = None) -> DecisionProvider:
    """The provider a decision model runs at: the one given (a name in ``PROVIDERS``), else the one its id names.
    ContractError for an unknown provider and for a model of no family given without its provider."""
    name = provider if provider is not None else provider_of(model)
    if name is None:
        raise ContractError(f"model {model!r} names no provider by its id ({family_words()}): give its provider "
                            f"(one of {list(PROVIDERS)})")
    if name not in PROVIDERS:
        raise ContractError(f"unknown decision-model provider {name!r} (providers: {list(PROVIDERS)})")
    return PROVIDERS[name]


def checked_distribution(probabilities: Any, offered: Any) -> tuple[dict[str, float], float]:
    """The reported choice distribution, normalized, and its reported total.

    It must cover exactly the offered actions with values in [0, 1]. Its total may
    differ from one only by what rounding to the reported resolution explains.
    """
    if not isinstance(probabilities, dict) or set(probabilities) != set(offered):
        raise ContractError("Jev distribution must cover exactly the offered candidates")
    for value in probabilities.values():
        if not 0 <= finite(value, "Jev probability") <= 1:
            raise ContractError("Jev probability outside [0,1]")
    total = math.fsum(probabilities.values())
    if total <= 0 or abs(total - 1) > len(probabilities) * REPORTED_PROBABILITY_RESOLUTION / 2 + 1e-9:
        raise ContractError("Jev probability distribution is not normalized")
    return {key: float(value) / total for key, value in probabilities.items()}, total


def reply_usage(reply: dict) -> dict:
    """The token usage a decision model's reply reports (None where it reports none); the API reports tokens, not billed
    cost. (Its refusals, and the distribution check's, keep the words they are recorded with.)"""
    raw = reply.get("usage") or {}
    if not isinstance(raw, dict):
        raise ContractError("invalid Jev usage object")
    usage = {}
    for name in ("input_tokens", "output_tokens"):
        value = raw.get(name)
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 0):
            raise ContractError("invalid reported Jev token usage")
        usage[name] = value
    usage["total_tokens"] = (None if any(v is None for v in usage.values())
                             else usage["input_tokens"] + usage["output_tokens"])
    usage["cost_usd"] = None  # Current API documents tokens, not billed cost.
    return usage


# ------------------------------------------------------------------------------------------------ the HTTP client

class DecisionHTTPError(Exception):
    """The endpoint answered with an HTTP error status; ``detail`` is the start of its body (it may echo the key)."""

    def __init__(self, status: int, detail: str):
        super().__init__(f"HTTP {status}")
        self.status, self.detail = status, detail


class DecisionFormatError(Exception):
    """An unusable reply. The message is the client's own words, safe to record."""


def redacted(value: Any, credential: str | None) -> Any:
    """``value`` as stored: JSON with any echo of the credential replaced; a non-JSON value is described only."""
    if value is None:
        return None
    try:
        encoded = json.dumps(value, allow_nan=False, ensure_ascii=False)
    except (TypeError, ValueError):
        return {"invalid_reply_type": type(value).__name__}
    if credential:
        encoded = encoded.replace(credential, "[redacted]")
    return json.loads(encoded)


def bearer_headers(credential: str | None, headers: Mapping[str, str] | None = None) -> dict:
    """The request headers: JSON content, the harness's own headers, the key as a bearer token (when there is one)."""
    out = {"Content-Type": "application/json", **dict(headers or {})}
    if credential:
        out["Authorization"] = f"Bearer {credential}"
    return out


@dataclass(frozen=True)
class DecisionAttempt:
    """One attempt of a check: the raw reply (None when the request failed), what the harness's reader made of it
    (None when it raised), the exception (None when the reply was usable) and the attempt's time."""
    index: int
    reply: Any
    parsed: Any
    error: Exception | None
    elapsed_s: float


class DecisionClient:
    """The HTTP side of every decision-model check: POST a JSON body to ``endpoint`` (a provider's,
    ``DecisionProvider.endpoint``) within ``timeout_s``, read at most ``MAX_REPLY_BYTES``, and make ``retries`` further
    attempts ``retry_delay_s`` apart after a failed request or an unusable reply. ``transport(body, headers) -> reply``
    replaces the HTTP request in tests (it receives the full headers, credential included, as the HTTP layer would);
    only then may ``endpoint`` be None."""

    def __init__(self, *, endpoint: str | None, timeout_s: float, retries: int = 0, retry_delay_s: float = 0.0,
                 transport: Callable[[dict, dict], Any] | None = None):
        if not timeout_s > 0 or retries < 0 or retry_delay_s < 0:
            raise ValueError("timeout_s must be positive, retries and retry_delay_s non-negative")
        if transport is None and not endpoint:
            raise ValueError("a decision-model client needs its provider's endpoint")
        self.endpoint = endpoint
        self.timeout_s, self.retries, self.retry_delay_s = float(timeout_s), int(retries), float(retry_delay_s)
        self.transport = transport

    def post(self, body: dict, headers: Mapping[str, str]) -> Any:
        """One request: the decoded JSON reply, or DecisionHTTPError / DecisionFormatError / the transport's own
        error."""
        if self.transport is not None:
            return self.transport(body, dict(headers))
        data = json.dumps(body, allow_nan=False, ensure_ascii=False).encode("utf-8")
        request = Request(self.endpoint, data=data, headers=dict(headers), method="POST")
        try:
            with urlopen(request, timeout=self.timeout_s) as response:
                content = response.read(MAX_REPLY_BYTES + 1)
        except HTTPError as exc:
            try:
                detail = exc.read(HTTP_ERROR_DETAIL_BYTES).decode("utf-8", "replace")
            except Exception:
                detail = ""
            raise DecisionHTTPError(exc.code, detail) from None
        if len(content) > MAX_REPLY_BYTES:
            raise DecisionFormatError("reply exceeds the parser limit")
        try:
            return json.loads(content)
        except ValueError:
            raise DecisionFormatError("reply is not JSON") from None

    def attempts(self, body: dict, read: Callable[[Any], Any], *,
                 headers: Mapping[str, str]) -> Iterator[DecisionAttempt]:
        """The attempts of one check, until one reply is usable (``read(reply)`` returns) or the retries are used.

        The caller records each attempt as it comes; it stops early by leaving the loop."""
        for index in range(1 + self.retries):
            if index and self.retry_delay_s:
                time.sleep(self.retry_delay_s)
            started = time.monotonic()
            reply = parsed = caught = None
            try:
                reply = self.post(body, headers)
                parsed = read(reply)
            except Exception as exc:     # network, HTTP, parse and contract failures alike
                caught = exc
            yield DecisionAttempt(index, reply, parsed, caught, time.monotonic() - started)
            if caught is None:
                return
