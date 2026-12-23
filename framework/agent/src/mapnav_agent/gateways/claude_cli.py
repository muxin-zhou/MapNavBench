"""Claude Code CLI backend (``claude -p``), one persistent session per trip.

Stream-json input with base64 images, no tools, restricted/safe mode, no MCP, no settings, an explicit system
prompt, model and effort, and session persistence ON: the first call of a session passes ``--session-id <uuid>``,
every later call ``--resume <uuid>``. All calls run from the trip's ONE fixed working directory (the CLI keys stored
sessions by cwd). ``--exclude-dynamic-system-prompt-sections`` is passed as hm4's DESIGN §8 asks; the CLI ignores it
together with ``--system-prompt``. What the gateway hands the CLI as the system prompt is fixed for the trip and holds
no per-machine section; what the CLI then sends the model has not been captured for this gateway (docs/KNOWN_GAPS.md).
On mip_nav's Claude seat, where the CLI runs under the Agent SDK, it adds a billing header and the SDK's preamble to the
system prompt and a message of its own naming the working folder, the shell, the OS version, the model and the date
(captured on 2.1.321: ``mip_nav.client_text``, MAINTAINING.md 9.8); this gateway runs ``claude -p`` itself, whose
additions may differ, so its requests are not known to be byte-identical across machines or days.

Message layout: one user message per call with content blocks in logical order: static text, static
images, [handoff text], turn text, turn images; a turn with ``parts`` (``GatewayTurn.from_parts``) sends its blocks in
their own order instead of its text and then its images, and a trip started with no static prefix
(``NO_STATIC_PREFIX``) sends none.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path
import uuid

from ..seats.registry import SEATS
from .base import (CLI_EFFORTS, CLIENT_REPORTED_KINDS, DEFAULT_MODEL_TIMEOUT_S, REFUSAL_KIND, GatewayError, Invocation,
                   Part, SessionGateway, child_environment, client_version, image_media_type, json_lines, nonneg_int,
                   provider_error, provider_failure_kind)

CLAUDE_EFFORTS = CLI_EFFORTS
DEFAULT_EXECUTABLE = SEATS["claude"].default_cli      # the seat's, so its row identity hashes this binary
DEFAULT_SYSTEM_PROMPT = ("You interpret supplied images and text. Follow the instructions given in this "
                         "conversation and answer exactly in the requested format. You have no tools.")
# Raw image bytes one Claude session may hold: every call resends the session's earlier images, base64 adds a third,
# and the API caps a request at 32 MB, so 18 MB raw is about 24 MB in the request, with room for the text.
CLAUDE_MAX_SESSION_IMAGE_BYTES = 18_000_000
EMPTY_MCP_CONFIG = '{"mcpServers":{}}'
# The model the CLI names on an assistant message it writes itself (an API error's text, "No response requested."):
# never the model's reply (``reply_text``).
SYNTHETIC_MODEL = "<synthetic>"


class ClaudeCLIGateway(SessionGateway):
    backend = "claude"
    max_session_image_bytes = CLAUDE_MAX_SESSION_IMAGE_BYTES
    keeps_block_order = True            # one user message, its content blocks in the parts' order (``message``)

    @classmethod
    def check_config(cls, *, model, effort, trip_dir, timeout_s=DEFAULT_MODEL_TIMEOUT_S) -> None:
        if effort not in CLAUDE_EFFORTS:
            raise GatewayError(f"Claude CLI effort must be one of {CLAUDE_EFFORTS}, got {effort!r}", kind="config")
        super().check_config(model=model, effort=effort, trip_dir=trip_dir, timeout_s=timeout_s)

    def __init__(self, *, model: str, effort: str, trip_dir, executable: str = DEFAULT_EXECUTABLE,
                 system_prompt: str = DEFAULT_SYSTEM_PROMPT, **kwargs):
        super().__init__(model=model, effort=effort, trip_dir=trip_dir, **kwargs)
        self.executable, self.system_prompt = executable, system_prompt
        self._cumulative_cost: dict[str, float] = {}   # session id -> last session-cumulative CLI cost

    def argv(self, session_id: str, *, resume: bool) -> list[str]:
        return [self.executable, "-p", "--model", self.model, "--effort", self.effort,
                "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
                "--tools", "", "--restricted", "--safe-mode", "--permission-prompts", "none",
                "--strict-mcp-config", "--mcp-config", EMPTY_MCP_CONFIG,
                "--disable-slash-commands", "--setting-sources", "",
                "--exclude-dynamic-system-prompt-sections", "--system-prompt", self.system_prompt,
                *(["--resume", session_id] if resume else ["--session-id", session_id])]

    @staticmethod
    def message(parts: list[Part]) -> str:
        """The stream-json stdin line: ONE user message with the parts as content blocks."""
        content = []
        for kind, value in parts:
            if kind == "text":
                content.append({"type": "text", "text": value})
            else:
                path = Path(value)
                content.append({"type": "image", "source": {
                    "type": "base64", "media_type": image_media_type(path),
                    "data": base64.b64encode(path.read_bytes()).decode("ascii")}})
        return json.dumps({"type": "user", "session_id": "", "message": {"role": "user", "content": content},
                           "parent_tool_use_id": None}) + "\n"

    def client(self) -> dict:
        """The Claude CLI's version (``client_version``), asked as a call runs: through the call's transport, from the
        trip's working directory, with the call's environment."""
        return client_version(self.executable, transport=self.transport, cwd=str(self.work_dir),
                              env=child_environment())

    def new_session_id(self) -> str:
        return str(uuid.uuid4())

    def _invoke(self, parts, resume_id):
        session_id = resume_id or self.new_session_id()
        argv = self.argv(session_id, resume=resume_id is not None)
        stdin = self.message(parts)
        result = self.transport(argv, input_text=stdin, cwd=str(self.work_dir), timeout_s=self.timeout_s,
                                env=child_environment())
        inv = parse_stream_json(result.stdout)
        inv.argv, inv.stdout, inv.stderr, inv.returncode = argv, result.stdout or "", result.stderr or "", result.returncode
        if inv.cost_usd is not None:
            # total_cost_usd is cumulative over a resumed session (verified on CLI 2.1.302), unlike usage.
            previous = self._cumulative_cost.get(session_id, 0.0)
            self._cumulative_cost[session_id] = inv.cost_usd
            inv.cost_usd = round(inv.cost_usd - previous, 8)
        if inv.session_id and inv.session_id != session_id and inv.error is None:
            inv.error, inv.error_kind = f"CLI answered in session {inv.session_id}, expected {session_id}", "parse"
        if result.returncode != 0:
            inv.error = f"CLI exited {result.returncode}" + (f": {inv.error}" if inv.error else "")
            # the CLI exits 1 on every failure its result event reports: the kind that report decided stays
            inv.error_kind = inv.error_kind if inv.error_kind in CLIENT_REPORTED_KINDS else "exit"
        return inv


def reply_text(events: list[dict]) -> str | None:
    """The reply in a call's stream-json events up to its result event: every text block of the final assistant turn,
    joined in order with no separator; None when that turn has no text block (``parse_stream_json`` then reads the
    result event's ``result``).

    The result event's ``result`` holds the turn's last text block alone, so a reply the model writes in several blocks
    lost all but its last: area mlC's L1 parse of 2026-10-27 (client 2.1.312) wrote its JSON in two (thinking, text,
    the CLI's own "Output token limit hit. Resume directly ..." user event, thinking, text), and only the second was
    read. The final turn is the assistant events after the last top-level user event and after any earlier result
    event: a user event the CLI makes itself (``isSynthetic``, as that one) continues the turn, and so does a
    subagent's (``parent_tool_use_id``). Neither a subagent's message nor one the CLI writes itself (its model
    ``SYNTHETIC_MODEL``: an API error's text) is the reply.
    """
    start = 0
    for i, event in enumerate(events):
        if event.get("type") == "result" or (event.get("type") == "user" and event.get("isSynthetic") is not True
                                             and event.get("parent_tool_use_id") is None):
            start = i + 1
    texts = []
    for event in events[start:]:
        message = event.get("message")
        if event.get("type") != "assistant" or event.get("parent_tool_use_id") is not None \
                or not isinstance(message, dict) or not isinstance(message.get("content"), list) \
                or message.get("model") == SYNTHETIC_MODEL:
            continue
        texts += [block["text"] for block in message["content"]
                  if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str)]
    return "".join(texts) if texts else None


def parse_stream_json(stdout: str) -> Invocation:
    """Reply text (``reply_text``; the ``result`` event's ``result`` when the reply has no text block), session id,
    model and usage from the final ``result`` event of stream-json output.

    ``usage`` is per call: ``input_tokens`` (uncached) + ``cache_read_input_tokens`` +
    ``cache_creation_input_tokens`` form the whole prompt. ``total_cost_usd`` (API-equivalent list price)
    is SESSION-CUMULATIVE; :class:`ClaudeCLIGateway` converts it to a per-call cost.

    A failed call's kind: REFUSAL_KIND for ``stop_reason`` "refusal" (the provider's usage policy, whatever else the
    event says); else, when the event reports the API's error status (``api_error_status``: 429 with
    ``api_error`` "usage_limit_reached" on 2026-10-22), the provider failure kind of that status
    (``base.PROVIDER_FAILURE_STATUSES``), or "failed" for a status off the list; "failed" otherwise. Any reported
    status is kept on the Invocation (``provider``, ``base.provider_error``), read from the event's fields, never from
    its text.
    """
    events = json_lines(stdout)
    results = [i for i, event in enumerate(events) if event.get("type") == "result"]
    if not results:
        return Invocation(None, None, error="CLI emitted no result event", error_kind="parse")
    result = events[results[-1]]
    usage = result.get("usage") or {}
    uncached = nonneg_int(usage.get("input_tokens"))
    read = nonneg_int(usage.get("cache_read_input_tokens"))
    write = nonneg_int(usage.get("cache_creation_input_tokens"))
    out = nonneg_int(usage.get("output_tokens"))
    total_in = None if None in (uncached, read, write) else uncached + read + write
    tokens = {"input_tokens": total_in, "cache_read_tokens": read, "cache_write_tokens": write,
              "output_tokens": out,
              "reasoning_tokens": nonneg_int((usage.get("output_tokens_details") or {}).get("thinking_tokens")),
              "context_tokens": None if total_in is None else total_in + (out or 0)}
    models = result.get("modelUsage")
    model = result.get("model") if isinstance(result.get("model"), str) else (
        ",".join(models) if isinstance(models, dict) and models else None)
    if model is None:
        init = next((e for e in events if e.get("type") == "system" and e.get("subtype") == "init"), {})
        model = init.get("model") if isinstance(init.get("model"), str) else None
    cost = result.get("total_cost_usd")
    text = reply_text(events[:results[-1]])
    if text is None and isinstance(result.get("result"), str):
        text = result["result"]
    inv = Invocation(raw_text=text,
                     session_id=result.get("session_id"), tokens=tokens,
                     cost_usd=float(cost) if isinstance(cost, (int, float)) and not isinstance(cost, bool) else None,
                     model_reported=model)
    refused = result.get("stop_reason") == "refusal"    # the provider's usage policy refused the message
    if refused or result.get("is_error") or result.get("subtype") not in (None, "success"):
        inv.error = f"CLI reported failure: subtype={result.get('subtype')}, result={str(result.get('result'))[:300]}"
        inv.error_kind = "failed"
        if refused:     # REFUSAL_KIND whatever is_error says: a refused reply, cut where it was stopped, is no answer
            refusal = next((e for e in events if e.get("type") == "system"
                            and e.get("subtype") == "model_refusal_no_fallback"), {})
            category = refusal.get("api_refusal_category")      # the result text is cut above, before its category
            inv.error += f" (refusal category: {category})" if isinstance(category, str) else " (refusal)"
            inv.error_kind = REFUSAL_KIND
        else:
            inv.provider = provider_error(result.get("api_error_status"), result.get("api_error"),
                                          result.get("api_error_origin"))
            if inv.provider is not None:
                p = inv.provider
                inv.error += f" (api_error_status {p['api_error_status']}, api_error {p['api_error']})"
                inv.error_kind = provider_failure_kind(inv.provider) or "failed"
    return inv
