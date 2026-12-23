"""API seats (opt-in): a frontier model over its HTTP API, with the same session, record and ledger code as the CLI seats.

- ``AnthropicMessagesGateway``: Anthropic's Messages API (``POST /v1/messages``), key in ``ANTHROPIC_API_KEY``.
- ``OpenAIChatGateway``: any OpenAI-compatible Chat Completions server (``POST <base_url>/chat/completions``): OpenAI
  (key in ``OPENAI_API_KEY``), or a local vLLM or Ollama server (``base_url`` http://127.0.0.1:8000/v1 or :11434/v1,
  ``key_env`` None: no key).

An API keeps no session, so the gateway holds it: every call sends the session's earlier user turns and the model's
replies, oldest first, then the new turn; a failed call adds nothing. A turn's blocks go in their order
(``keeps_block_order``), pictures as base64. Each call's ``api_request.json`` records what it sent, with pictures as
their paths and never the key. The key is read from the environment when the gateway is made (SEAT_NO_KEY when it is
needed and absent) and never reaches a record or an error. These seats are never a default: a caller makes one by name
(``mapnav_agent.seats.make``); they are tested only against a local fake server.
"""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import re
from typing import Callable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import uuid

from mapnav_toolkit.records import write_json
from ..gateways.base import (CALL_DIR_DIGITS, NO_EFFORT, REFUSAL_KIND, GatewayError, Invocation, Part,
                             SessionGateway, image_media_type, provider_error, provider_failure_kind)

REQUEST_FILE = "api_request.json"
MAX_REPLY_BYTES = 16 * 1024 * 1024
ERROR_DETAIL_BYTES = 2048
HttpTransport = Callable[[str, dict, dict, float], tuple[int, bytes]]   # (url, body, headers, timeout) -> status, bytes
# A reply's stop (Anthropic ``stop_reason``) or finish (OpenAI ``finish_reason``) reason that makes the call a failure,
# in the CLI gateways' kinds: a reply cut at the token limit is "truncated" (as codex_cli classes it), a
# reply the provider refused or filtered is REFUSAL_KIND (not asked again).
STOP_KINDS = {"max_tokens": "truncated", "length": "truncated", "refusal": REFUSAL_KIND,
              "content_filter": REFUSAL_KIND}
# An error body's type name as kept (``api_error``): a short identifier, never the error's message, which can quote the
# request
ERROR_TYPE = re.compile(r"[a-z][a-z0-9_]{0,63}")


def error_type(text: str) -> str | None:
    """The provider's error type of an error reply (``{"error": {"type": ...}}``: Anthropic's Messages API, e.g.
    billing_error or invalid_request_error, and OpenAI's Chat Completions), None when the body holds none or a name
    that is not a short identifier. The type only: the message is not kept here."""
    try:
        body = json.loads(text)
    except ValueError:
        return None
    error = body.get("error") if isinstance(body, dict) else None
    name = error.get("type") if isinstance(error, dict) else None
    return name if isinstance(name, str) and ERROR_TYPE.fullmatch(name) else None


def http_post(url: str, body: dict, headers: dict, timeout_s: float) -> tuple[int, bytes]:
    """One JSON POST: (status, body bytes); an HTTP error status is returned, not raised."""
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    try:
        with urlopen(Request(url, data=data, headers=headers, method="POST"), timeout=timeout_s) as response:
            return response.status, response.read(MAX_REPLY_BYTES + 1)
    except HTTPError as exc:
        return exc.code, exc.read(ERROR_DETAIL_BYTES)


class ApiSessionGateway(SessionGateway):
    """The shared part of the API seats: the held session, the request record, the HTTP call and its failures.
    Subclasses give ``url``, ``headers()``, ``body(messages)``, ``user_message(parts)``, ``assistant_message(text)``
    and ``read(reply) -> (text, tokens, model, stop reason)``."""

    keeps_block_order = True
    takes_effort = False
    default_key_env: str | None = None
    default_base_url = ""

    def __init__(self, *, model: str, effort: str = NO_EFFORT, trip_dir, base_url: str | None = None,
                 key_env: str | None = "", system_prompt: str | None = None, http: HttpTransport | None = None,
                 **kwargs):
        super().__init__(model=model, effort=effort, trip_dir=trip_dir, **kwargs)
        self.base_url = (base_url or self.default_base_url).rstrip("/")
        self.key_env = self.default_key_env if key_env == "" else key_env
        self._key = os.environ.get(self.key_env) if self.key_env else None
        if self.key_env and not self._key:
            raise GatewayError(f"SEAT_NO_KEY: the {self.backend} seat reads its key from {self.key_env}, which is not "
                               f"set; set it, or give key_env=None for a local server that takes none", kind="config")
        self.system_prompt, self.http = system_prompt, http or http_post
        self._sessions: dict[str, list[dict]] = {}

    def _invoke(self, parts: list[Part], resume_id: str | None) -> Invocation:
        session = resume_id or f"{self.backend}-{uuid.uuid4()}"
        history = list(self._sessions.get(resume_id, [])) if resume_id else []
        turn = self.user_message(parts)
        body = self.body([*history, turn])
        call_dir = self.calls_dir / f"{self._calls:0{CALL_DIR_DIGITS}d}"
        write_json(call_dir / REQUEST_FILE, {"url": self.url, "body": _without_pictures(body),
                                             "headers": sorted(self.headers(redact=True))}, sort_keys=True)
        argv = ["POST", self.url]
        try:
            status, raw = self.http(self.url, body, self.headers(), self.timeout_s)
        except (TimeoutError, URLError) as exc:
            if isinstance(exc, TimeoutError) or isinstance(getattr(exc, "reason", None), TimeoutError):
                return Invocation(None, None, error=f"the {self.backend} API did not answer within "
                                                    f"{self.timeout_s:.0f}s", error_kind="timeout", argv=argv)
            return Invocation(None, None, error=f"the {self.backend} API could not be reached: {exc}",
                              error_kind="launch", argv=argv)
        except OSError as exc:
            return Invocation(None, None, error=f"the {self.backend} API could not be reached: {exc}",
                              error_kind="launch", argv=argv)
        text = raw.decode("utf-8", "replace")
        if self._key:
            text = text.replace(self._key, "[redacted]")
        if status != 200:
            provider = provider_error(status, error_type(text))
            return Invocation(None, None, error=f"the {self.backend} API answered HTTP {status}",
                              error_kind=provider_failure_kind(provider) or "failed", provider=provider, argv=argv,
                              stdout=text[:ERROR_DETAIL_BYTES], returncode=status)
        if len(raw) > MAX_REPLY_BYTES:
            return Invocation(None, None, error="the reply exceeds the reader's limit", error_kind="parse", argv=argv)
        try:
            reply_text, tokens, model, stop = self.read(json.loads(text))
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            return Invocation(None, None, error=f"an unusable {self.backend} reply: {exc}", error_kind="parse",
                              argv=argv, stdout=text, returncode=status)
        if stop in STOP_KINDS:
            return Invocation(None, None, tokens=tokens, model_reported=model, argv=argv, stdout=text,
                              returncode=status, error=f"the {self.backend} API stopped the reply ({stop!r})",
                              error_kind=STOP_KINDS[stop])
        self._sessions[session] = [*history, turn, self.assistant_message(reply_text)]
        return Invocation(raw_text=reply_text, session_id=session, tokens=tokens, model_reported=model, argv=argv,
                          stdout=text, returncode=status)

    # -- the wire ----------------------------------------------------------------------------------
    url = ""

    def headers(self, redact: bool = False) -> dict:      # pragma: no cover - each wire's
        raise NotImplementedError

    def body(self, messages: list[dict]) -> dict:         # pragma: no cover
        raise NotImplementedError

    def user_message(self, parts: list[Part]) -> dict:    # pragma: no cover
        raise NotImplementedError

    def assistant_message(self, text: str) -> dict:       # pragma: no cover
        raise NotImplementedError

    def read(self, reply: dict) -> tuple[str, dict, str | None, str | None]:   # pragma: no cover
        raise NotImplementedError


def _picture(path) -> tuple[str, str]:
    path = Path(path)
    return image_media_type(path), base64.b64encode(path.read_bytes()).decode("ascii")


def _without_pictures(value):
    """A request body as recorded: every base64 picture replaced by its size (the call's request.json names paths)."""
    if isinstance(value, dict):
        def picture_bytes(key, item):
            return isinstance(item, str) and ((key == "data" and value.get("type") == "base64")
                                              or (key == "url" and item.startswith("data:")))
        return {k: (f"<{len(v)} base64 chars>" if picture_bytes(k, v) else _without_pictures(v))
                for k, v in value.items()}
    if isinstance(value, list):
        return [_without_pictures(v) for v in value]
    return value


def _count(value) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


class AnthropicMessagesGateway(ApiSessionGateway):
    backend = "anthropic_api"
    default_key_env = "ANTHROPIC_API_KEY"
    default_base_url = "https://api.anthropic.com"
    API_VERSION = "2023-06-01"
    DEFAULT_MAX_TOKENS = 8192

    def __init__(self, *, max_tokens: int = DEFAULT_MAX_TOKENS, **kwargs):
        super().__init__(**kwargs)
        self.max_tokens = int(max_tokens)

    @property
    def url(self) -> str:
        return f"{self.base_url}/v1/messages"

    def headers(self, redact: bool = False) -> dict:
        out = {"content-type": "application/json", "anthropic-version": self.API_VERSION}
        if self._key:
            out["x-api-key"] = "[redacted]" if redact else self._key
        return out

    def body(self, messages):
        out = {"model": self.model, "max_tokens": self.max_tokens, "messages": messages}
        if self.system_prompt:
            out["system"] = self.system_prompt
        return out

    def user_message(self, parts):
        content = []
        for kind, value in parts:
            if kind == "text":
                content.append({"type": "text", "text": value})
            else:
                media, data = _picture(value)
                content.append({"type": "image", "source": {"type": "base64", "media_type": media, "data": data}})
        return {"role": "user", "content": content}

    def assistant_message(self, text):
        return {"role": "assistant", "content": [{"type": "text", "text": text}]}

    def read(self, reply):
        text = "".join(block["text"] for block in reply["content"] if block.get("type") == "text")
        usage = reply.get("usage") or {}
        fresh, read, write = (_count(usage.get(k)) for k in ("input_tokens", "cache_read_input_tokens",
                                                             "cache_creation_input_tokens"))
        tokens = {"input_tokens": None if fresh is None else fresh + (read or 0) + (write or 0),
                  "cache_read_tokens": read, "cache_write_tokens": write,
                  "output_tokens": _count(usage.get("output_tokens"))}
        return text, tokens, reply.get("model"), reply.get("stop_reason")


class OpenAIChatGateway(ApiSessionGateway):
    backend = "openai_api"
    default_key_env = "OPENAI_API_KEY"
    default_base_url = "https://api.openai.com/v1"

    @property
    def url(self) -> str:
        return f"{self.base_url}/chat/completions"

    def headers(self, redact: bool = False) -> dict:
        out = {"Content-Type": "application/json"}
        if self._key:
            out["Authorization"] = "[redacted]" if redact else f"Bearer {self._key}"
        return out

    def body(self, messages):
        system = [{"role": "system", "content": self.system_prompt}] if self.system_prompt else []
        return {"model": self.model, "messages": [*system, *messages]}

    def user_message(self, parts):
        content = []
        for kind, value in parts:
            if kind == "text":
                content.append({"type": "text", "text": value})
            else:
                media, data = _picture(value)
                content.append({"type": "image_url", "image_url": {"url": f"data:{media};base64,{data}"}})
        return {"role": "user", "content": content}

    def assistant_message(self, text):
        return {"role": "assistant", "content": text}

    def read(self, reply):
        choice = reply["choices"][0]
        text = choice["message"]["content"]
        if choice.get("finish_reason") == "content_filter" and text is None:
            text = ""
        if not isinstance(text, str):
            raise ValueError("the reply's message holds no text")
        usage = reply.get("usage") or {}
        cached = _count((usage.get("prompt_tokens_details") or {}).get("cached_tokens"))
        tokens = {"input_tokens": _count(usage.get("prompt_tokens")), "cache_read_tokens": cached,
                  "output_tokens": _count(usage.get("completion_tokens"))}
        return text, tokens, reply.get("model"), choice.get("finish_reason")
