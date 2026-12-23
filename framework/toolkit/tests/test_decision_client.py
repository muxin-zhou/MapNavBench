"""The decision-model providers and the one HTTP client (mapnav_toolkit.decisions): each provider's endpoint and key
variable, the family a model id names, the request, its time limit, the retries, the HTTP errors and the redaction of
the key (offline: urlopen is replaced)."""
import io
import json
from urllib.error import HTTPError

import pytest

import mapnav_toolkit.decisions as decisions
from mapnav_toolkit.contracts import ContractError
from mapnav_toolkit.decisions import (DECISION_FAMILIES, PROVIDERS, DecisionClient, DecisionFormatError,
                                      DecisionHTTPError, DecisionProvider, bearer_headers, family_words, provider_for,
                                      provider_of, redacted)

KEY = "sk-test-not-a-real-key"
TYPESAFE = "https://api.typesafe.ai"


class Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_the_providers_their_endpoints_and_key_variables():
    """TypeSafe's base URL (its official SDK's default) and Liquid AI's decisions base URL, each with System One's
    path joined on, and each provider's own key variable."""
    assert {name: (p.name, p.base_url, p.endpoint, p.key_env) for name, p in PROVIDERS.items()} == {
        "typesafe": ("typesafe", TYPESAFE, f"{TYPESAFE}/v1/systemone", "TYPESAFE_API_KEY"),
        "liquid": ("liquid", "https://api.liquid.ai/decisions", "https://api.liquid.ai/decisions/v1/systemone",
                   "LIQUID_API_KEY")}


@pytest.mark.parametrize("base", ["https://decisions.test/base", "https://decisions.test/base/",
                                  "https://decisions.test/base///"])
def test_the_endpoint_joins_system_one_after_the_base_url_s_trailing_slashes(base):
    assert DecisionProvider("test", base, "TEST_KEY").endpoint == "https://decisions.test/base/v1/systemone"


@pytest.mark.parametrize("model,provider", [("jev-1.13.0", "typesafe"), ("jev-1.14.0", "typesafe"), ("jev", "typesafe"),
                                            ("d1", "liquid"), ("d1-ultra", "liquid"), ("d10", None), ("d1ultra", None),
                                            ("jev1.14", None), ("claude-opus-5-5", None), ("", None), (None, None)])
def test_a_model_id_names_its_provider_by_its_family(model, provider):
    """A family holds the model named as it is and the models named after it and a hyphen, no other."""
    assert provider_of(model) == provider
    assert set(DECISION_FAMILIES.values()) <= set(PROVIDERS)


def test_the_provider_a_model_runs_at_is_the_one_given_or_the_one_its_id_names():
    """One lookup for every decision client: the provider given wins; a model of no family needs one; an unknown
    provider is refused; the refusal names the families."""
    assert provider_for("jev-1.14.0") is PROVIDERS["typesafe"] and provider_for("d1-ultra") is PROVIDERS["liquid"]
    assert provider_for("own-model", "liquid") is PROVIDERS["liquid"]
    assert provider_for("jev-1.14.0", "liquid") is PROVIDERS["liquid"]     # given: the command refuses the mismatch
    assert family_words() == "jev, jev-*: typesafe; d1, d1-*: liquid"
    with pytest.raises(ContractError) as refused:
        provider_for("own-model")
    assert str(refused.value) == ("model 'own-model' names no provider by its id (jev, jev-*: typesafe; d1, d1-*: "
                                  "liquid): give its provider (one of ['typesafe', 'liquid'])")
    with pytest.raises(ContractError, match=r"unknown decision-model provider 'nowhere' \(providers: \['typesafe', "):
        provider_for("jev-1.14.0", "nowhere")


def test_the_headers_carry_the_key_as_a_bearer_token():
    assert bearer_headers(KEY, {"X-Images": "true"}) == {"Content-Type": "application/json", "X-Images": "true",
                                                        "Authorization": f"Bearer {KEY}"}
    assert "Authorization" not in bearer_headers(None)


@pytest.mark.parametrize("provider", sorted(PROVIDERS))
def test_a_post_sends_the_body_to_its_provider_s_endpoint_with_the_time_limit(monkeypatch, provider):
    seen = {}

    def fake_urlopen(request, timeout):
        seen.update(url=request.full_url, headers=dict(request.header_items()), timeout=timeout,
                    body=json.loads(request.data), method=request.get_method())
        return Response(json.dumps({"model": "m"}).encode())
    monkeypatch.setattr(decisions, "urlopen", fake_urlopen)
    client = DecisionClient(endpoint=PROVIDERS[provider].endpoint, timeout_s=7.0)
    assert client.post({"model": "m"}, bearer_headers(KEY)) == {"model": "m"}
    assert seen["url"] == PROVIDERS[provider].endpoint and seen["timeout"] == 7.0 and seen["method"] == "POST"
    assert seen["body"] == {"model": "m"} and seen["headers"]["Authorization"] == f"Bearer {KEY}"


def test_a_client_without_a_transport_needs_an_endpoint():
    with pytest.raises(ValueError, match="endpoint"):
        DecisionClient(endpoint=None, timeout_s=1.0)
    assert DecisionClient(endpoint=None, timeout_s=1.0, transport=lambda body, headers: {}).post({}, {}) == {}


@pytest.mark.parametrize("content,message", [(b"x" * (decisions.MAX_REPLY_BYTES + 1), "parser limit"),
                                             (b"<html>", "not JSON")])
def test_an_oversized_or_non_json_reply_is_a_format_error(monkeypatch, content, message):
    monkeypatch.setattr(decisions, "urlopen", lambda request, timeout: Response(content))
    with pytest.raises(DecisionFormatError, match=message):
        DecisionClient(endpoint=TYPESAFE, timeout_s=1.0).post({}, {})


def test_an_http_error_keeps_its_status_and_the_start_of_its_body(monkeypatch):
    def fake_urlopen(request, timeout):
        raise HTTPError(request.full_url, 401, "Unauthorized", {}, io.BytesIO(f"bad key {KEY}".encode() * 1000))
    monkeypatch.setattr(decisions, "urlopen", fake_urlopen)
    with pytest.raises(DecisionHTTPError) as err:
        DecisionClient(endpoint=TYPESAFE, timeout_s=1.0).post({}, {})
    assert err.value.status == 401 and str(err.value) == "HTTP 401"
    assert (len(err.value.detail) == decisions.HTTP_ERROR_DETAIL_BYTES
            and redacted(err.value.detail, KEY).count(KEY) == 0)


def test_attempts_retry_after_a_failure_and_stop_at_a_usable_reply(monkeypatch):
    sleeps, replies = [], [OSError("down"), {"bad": 1}, {"ok": 1}, {"ok": 2}]

    def transport(body, headers):
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def read(reply):
        if "ok" not in reply:
            raise DecisionFormatError("no ok")
        return reply["ok"]
    monkeypatch.setattr(decisions.time, "sleep", sleeps.append)
    client = DecisionClient(endpoint=None, timeout_s=1.0, retries=3, retry_delay_s=0.5, transport=transport)
    attempts = list(client.attempts({}, read, headers={}))
    assert [(a.index, type(a.error).__name__ if a.error else None, a.parsed) for a in attempts] == [
        (0, "OSError", None), (1, "DecisionFormatError", None), (2, None, 1)]
    assert attempts[1].reply == {"bad": 1} and sleeps == [0.5, 0.5] and replies == [{"ok": 2}]
    one = DecisionClient(endpoint=None, timeout_s=1.0, transport=lambda body, headers: {"bad": 1})
    assert [a.index for a in one.attempts({}, read, headers={})] == [0]       # no retries: one attempt


def test_redaction():
    assert redacted({"echo": f"Bearer {KEY}"}, KEY) == {"echo": "Bearer [redacted]"}
    assert redacted({"echo": KEY}, None) == {"echo": KEY} and redacted(None, KEY) is None
    assert redacted(object(), KEY) == {"invalid_reply_type": "object"}
    with pytest.raises(ValueError):
        DecisionClient(endpoint=TYPESAFE, timeout_s=0)
