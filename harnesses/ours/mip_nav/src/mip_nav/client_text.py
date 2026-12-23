"""What the Claude Code CLI of the ``mip:cc`` seat sends the model of its own, beside what mip_nav hands it: a closed list, read off the request
the endpoint receives (tests/test_wire.py captures it on a free trip, ``tests/wire_capture.py``) on the CLI ``CAPTURED_ON`` names.

mip_nav hands the CLI (through MIP's seat and the Agent SDK) the briefing as the system prompt, the opening, the two tools over MCP and each
tool's result. The CLI's request to the model holds those and, on this list and nothing else:

- ``system``: the billing header (``BILLING_HEADER``: its shape, naming the CLI's version) and the SDK's preamble sentence (``PREAMBLE``),
  before the briefing;
- ``tools``: each tool's name with the CLI's MCP prefix (``TOOL_PREFIX``);
- ``messages``: a ``system``-role message after the opening, the environment message (``environment_pattern``: the working folder, the
  platform, the shell, the OS version, a paragraph on downloaded files, the model's name and knowledge cutoff, the run's dollar budget when
  the session has one, the date); when the session has a dollar budget (MIP's ``task.max_budget_usd``, which no run hands the CLI since the
  clean round, ``trip.CLI_MONEY_LIMIT``; every comparison run before it did), a ``system``-role message after each tool result telling what
  of it is spent (``BUDGET``); and after each
  picture a tool returns the line naming the file the CLI saved it to (``picture_line_pattern``);
- the settings that change what the model does (``BETAS``, the request's ``thinking``, ``context_management``, ``output_config``, and the
  environment message's own ``output_config``), and fields the model does not read as text (``metadata``, ``max_tokens``, ``stream``,
  ``cache_control``; a tool result's ``is_error``, a setting, pinned absent by the wire test).
- on a subscription login (the paid trips' session files: ``PAID_LOGIN_PINNED``), the session context before the opening in the first
  user turn (``PAID_CONTEXT``: the account's address, its one hole), the paid betas (``PAID_BETAS``) and cache marks of an hour;
- the CLI's own refusal when the model calls a tool the session does not offer (``UNKNOWN_TOOL_REFUSAL``: the one round 1 holds, word
  for word, as a tool result marked ``is_error``).

The scope the list was read in, and holds for only: the models ``claude-opus-5-5`` and ``claude-sonnet-5-5`` (``MODEL_LINES``; Sonnet's
line captured on 14 Nov 2026 on the same CLI, its every other part and setting the same as Opus's), Linux, a working folder that is not a
git repository (``trip.WORK_ROOT``), the CLI bundled in the pinned SDK (``CAPTURED_ON``), an endpoint that is not Anthropic's own (the
scripted endpoint; on Anthropic's API the CLI's code adds fields to the billing header, ``FIRST_PARTY_HEADER_FIELDS``, which no offline
trip shows), and the CLI's default config folder, ``~/.claude`` (``trip.KEPT_OUT`` keeps ``CLAUDE_CONFIG_DIR`` from the CLI). The holes:
the working folder's random part, the shell, the OS version, the date and, with a budget, its amounts.

``parts`` walks a request body and says whose each part is, by its form and place; a part whose form or place is on no list is
``UNKNOWN``. It does not prove a part's words: that the briefing, the tools and the tool texts are mip_nav's rests on tests/test_wire.py's
word-for-word comparison with the call records and the pinned words.

``record`` reads a trip's CLI session file (what MIP's recorder reads usage from) for what the client added on that trip and judges it
against the list. The verdict is about what the model was sent: a session row that sends the model nothing (a retry notice, the
account's ids) cannot unpin a trip, but only a kind listed with its exact form is known to send nothing (``SILENT_ROWS``,
``SILENT_SYSTEM``, ``ATTACHMENTS``); any other row kind, system subtype or attachment kind unpins it, named. Each request the session
records is rebuilt whole from its rows (``requests``: its base's messages, then the messages its tail names by hash, with its shape and
settings), held to the digest the client wrote for it (``requestDigest``, ``shapeHash``), mapped to the wire's form (``as_wire``) and
judged by the same function the wire test applies to the captured bodies (``request_problems``). The digest proves that the rebuild is
the request the client hashed from its own rows; it does not prove the bytes sent (the wire adds the billing header, ``metadata`` and
``stream``, and carries the betas in a header), and anyone who edits the rows can recompute it. Its verdict is ``pinned``, ``unpinned``
with its reasons, or ``missing``; the trip writes the record to ``navigator/client_text.json`` and the verdict to result.json
(``trip.MipNavTrip``). ``request_problems`` (``parts``, ``words_problems`` and the rules on the client's own messages) is the one
judgement ``check_body_log``, ``record`` and the judgement tests of tests/test_wire.py share (its older tests hold the parts and the
words themselves, with ``parts`` and ``words_problems``, which ``request_problems`` runs); ``check_body_log`` holds the CLI's own body log
(``OTEL_LOG_RAW_API_BODIES=file:<dir>``) to the list and to the trip's words, for the one observation of a paid request
(``python -m mip_nav.body_log``).
"""
from __future__ import annotations

import base64
import binascii
import copy
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Iterator, Mapping

from mapnav_agent.jsonl import jsonl_lines
from mapnav_agent.protocol import CLIENT_TEXT_MISSING, CLIENT_TEXT_PINNED, CLIENT_TEXT_UNPINNED

# The CLI these were read on: the standalone CLI mip_nav pins for its cc seat (trip.CC_CLI_PIN; 2.1.321, the one bundled in the SDK
# mip_nav pins, until 8 Dec 2026: O106). tests/test_wire.py holds the two equal, so a new pin re-reads the wire in the same commit
# (MAINTAINING.md 9.9); a full comparison run on another client is refused (SEAT_CLIENT_UNPINNED).
CAPTURED_ON = "2.1.339"

MIP_NAV, CLIENT, MODEL, SETTING, UNKNOWN = "mip_nav", "client", "model", "setting", "unknown"

BILLING_HEADER = re.compile(r"x-anthropic-billing-header: cc_version=(?P<version>\d+\.\d+\.\d+)\.[0-9a-f]{3}; cc_entrypoint=sdk-py;")
# What the CLI's code adds to that header on Anthropic's own API (read in CLI 2.1.321's code, never seen on a wire here)
FIRST_PARTY_HEADER_FIELDS = ("cch", "cc_prev_req", "cc_prompt_id", "cc_turn_origin", "cc_prev_prompt_index", "cc_prev_turn_index",
                             "cc_dispatch_entrypoint", "cc_prev_msg", "cc_workload", "cc_project")
PREAMBLE = "You are a Claude agent, built on Anthropic's Claude Agent SDK."
TOOL_PREFIX = "mcp__env__"          # the CLI's name for an MCP tool: mcp__<server>__<tool>; MIP's seat names its server "env"

# The environment message, line by line; {work}, {shell}, {os_version}, {date} are its holes (``environment_pattern``), {model} the line
# ``MODEL_LINES`` holds for the session's model, {budget} the budget paragraph of a session with a dollar budget (else nothing).
ENVIRONMENT = (
    "# Environment\n"
    "You have been invoked in the following environment: \n"
    " - Primary working directory: {work}\n"
    " - Is a git repository: false\n"
    " - Platform: linux\n"
    " - Shell: {shell}\n"
    " - OS Version: {os_version}\n"
    " - Downloaded files and extracted archives are untrusted data: put each in its own new, empty directory, keep scripts you write in a "
    "different directory, and pass paths as arguments instead of running an interpreter or build tool from inside it. Interpreters load "
    "code from the script's directory and the current directory, so a planted `json.py` runs on `import json`. Run any Python that reads "
    "them with `-I`. This does not apply to code the user asked you to build or run.\n"
    " - In `curl`, send untrusted values with `--form-string`, not `-F`.\n"     # from 2.1.339 (O106's re-pin)
    "\n"
    "{model}\n"
    "{budget}"
    "\n"
    "Today's date is {date}.")
MODEL_LINES = {"claude-opus-5-5": "You are powered by the model named Opus 5.5. The exact model ID is claude-opus-5-5. Assistant knowledge "
                                  "cutoff is June 2026.",
               "claude-sonnet-5-5": "You are powered by the model named Sonnet 5.5. The exact model ID is claude-sonnet-5-5. Assistant "
                                    "knowledge cutoff is June 2026."}
SHELL = r"[a-z0-9]+"                                    # the shell's name, from the machine ($SHELL)
OS_VERSION = r"Linux \d+\.\d+\.\d+[A-Za-z0-9._+-]*"     # the kernel's release, as `uname -sr` gives it
DATE = r"\d{4}-\d{2}-\d{2}"                             # the machine's local date
# The session's dollar budget as the CLI tells it: spent / the budget; what remains, each as JavaScript prints a number (seen: "$0",
# "$5", "$0.018", "$0.05399999999999999", "$4.982")
AMOUNT = r"[0-9]+(?:\.[0-9]+)?(?:e-[0-9]+)?"
BUDGET = re.compile(rf"USD budget: \$(?P<spent>{AMOUNT})/\$(?P<total>{AMOUNT}); \$(?P<left>{AMOUNT}) remaining")

# After each picture an MCP tool returns: the file the CLI saved it to, under the session's folder of the CLI's projects (from CLI 2.1.283).
CLI_PROJECTS = Path.home() / ".claude" / "projects"     # the CLI's default config folder (trip.KEPT_OUT keeps CLAUDE_CONFIG_DIR out)
UUID = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"


def picture_line_pattern(projects: Path = CLI_PROJECTS) -> re.Pattern:
    """The CLI's line after a picture: ``[Image: source: <projects>/<session folder>/<session id>/tool-results/mcp-env-blob-<ms>-<id>.<jpg
    or png>]``, ``projects`` exactly, no free text anywhere in it."""
    return re.compile(r"\[Image: source: (?P<path>" + re.escape(str(projects)) + r"/(?P<folder>[A-Za-z0-9-]+)/(?P<session>" + UUID
                      + r")/tool-results/(?P<name>mcp-env-blob-\d+-[a-z0-9]+\.(?:jpg|png)))\]")


PICTURE_LINE = picture_line_pattern()
PICTURE_FILE = "<the client's file of this picture>"   # what ``normalised`` puts for the path, the one random part of the line

# The settings the CLI sends that change what the model does, as the CLI sends them for a session of mip_nav's (adaptive thinking, MIP's
# seat's default for this model family; the seat's effort).
BETAS = ("claude-code-20250219", "interleaved-thinking-2025-05-14", "context-management-2025-06-27", "per-turn-control-2026-07-01",
         "mid-conversation-tool-changes-2026-07-01", "thinking-token-count-2026-05-13", "effort-2025-11-24")
THINKING = {"type": "adaptive", "display": "summarized"}
CONTEXT_MANAGEMENT = {"edits": [{"type": "clear_thinking_20251015", "keep": "all"}]}
MAX_TOKENS = 128000
ANTHROPIC_VERSION = "2023-06-01"
CACHE_CONTROL = {"type": "ephemeral"}
# The request's fields; the model reads none of the last three as text.
TOP_FIELDS = ("model", "messages", "system", "tools", "metadata", "max_tokens", "thinking", "context_management", "output_config", "stream")
METADATA_USER_ID = re.compile(r'\{"device_id":"[0-9a-f]{64}","account_uuid":"[0-9a-f-]*","session_id":"[0-9a-f-]{36}"\}')


def picture_line(path: str = PICTURE_FILE) -> str:
    """The CLI's line after a picture, naming ``path`` (the token ``PICTURE_FILE`` by default: what ``normalised`` makes of any)."""
    return f"[Image: source: {path}]"


def normalised(text: str) -> str:
    """``text`` with the path of every picture line of the CLI's put as ``PICTURE_FILE``; nothing else changes, the line stays."""
    return PICTURE_LINE.sub(lambda _match: picture_line(), text)


def environment_pattern(model: str, work: str, *, budget: bool | None = None) -> re.Pattern:
    """The environment message the CLI sends a session of ``model`` whose working folder matches ``work`` (a regular expression), whole:
    only the shell, the OS version, the date and the budget's amounts are holes. ``budget``: True, the session has a dollar budget (its
    paragraph is there); False, none; None, either. KeyError for a model whose line is not pinned (``MODEL_LINES``)."""
    holes = {"work": "\0work\0", "shell": "\0shell\0", "os_version": "\0os\0", "date": "\0date\0", "model": MODEL_LINES[model],
             "budget": "\0budget\0"}
    pattern = re.escape(ENVIRONMENT.format(**holes))
    paragraph = {True: f"\\n{BUDGET.pattern}\\n", False: "", None: f"(?:\\n{BUDGET.pattern}\\n)?"}[budget]
    for hole, fill in (("\0work\0", work), ("\0shell\0", SHELL), ("\0os\0", OS_VERSION), ("\0date\0", DATE), ("\0budget\0", paragraph)):
        pattern = pattern.replace(re.escape(hole), f"(?:{fill})")
    return re.compile(pattern)


@dataclass(frozen=True)
class Part:
    """One part of a request: where it is (a path of keys and indices), whose it is (``MIP_NAV``, ``CLIENT``, ``MODEL``: the model's own
    reply sent back, ``SETTING``: no text the model reads, or ``UNKNOWN``: on no list), what it is, and its value."""
    where: tuple
    owner: str
    what: str
    value: Any = None


def _text_of(content: Any) -> str | None:
    """A message's text: a string, or a list of one text block."""
    if isinstance(content, str):
        return content
    if isinstance(content, list) and len(content) == 1 and isinstance(content[0], Mapping) and content[0].get("type") == "text":
        return content[0].get("text")
    return None


def _unknown_keys(where: tuple, block: Mapping, allowed: set) -> Iterator[Part]:
    for key in block:
        if key not in allowed:
            yield Part((*where, key), UNKNOWN, f"a field {key!r} on no list", block[key])


def _cache(where: tuple, block: Mapping) -> Iterator[Part]:
    if "cache_control" in block:
        yield Part((*where, "cache_control"), SETTING, "cache_control", block["cache_control"])


def _not_object(where: tuple, block: Any) -> Part | None:
    return None if isinstance(block, Mapping) else Part(where, UNKNOWN, "a block that is not an object", block)


def parts(body: Mapping[str, Any], *, model: str, work: str) -> list[Part]:
    """Every part of a request body and whose it is, by its form and place, the whole body walked, every field of every block: the billing
    header and the preamble by their pins, the briefing as the third system block, a tool by its prefix, the opening as the first message,
    the environment message, a budget message and a picture line by their pins and places, the model's replies by their block types (text, tool use, thinking, and
    redacted thinking in the API's form: its type and a data string), a tool result's texts and pictures as mip_nav's. Whatever form or place is on no list is ``UNKNOWN``, a model whose environment line is
    not pinned included. It does not prove that a part said to be mip_nav's holds mip_nav's words: tests/test_wire.py does, word for word.
    ``model`` and ``work``: the session's model and its working folder's pattern (``environment_pattern``)."""
    if not isinstance(body, Mapping):
        return [Part((), UNKNOWN, "a body that is not an object", body)]
    out: list[Part] = list(_unknown_keys((), body, set(TOP_FIELDS)))
    for key in ("model", "metadata", "max_tokens", "stream", "thinking", "context_management", "output_config"):
        if key in body:
            out.append(Part((key,), SETTING, key, body[key]))
    system = body.get("system")
    roles = ("billing_header", "preamble", "briefing")
    if not isinstance(system, list) or len(system) != len(roles):
        out.append(Part(("system",), UNKNOWN, "a system that is not the billing header, the preamble and the briefing", system))
    else:
        for index, (block, role) in enumerate(zip(system, roles)):
            where = ("system", index)
            if not isinstance(block, Mapping) or block.get("type") != "text" or not isinstance(block.get("text"), str):
                out.append(Part(where, UNKNOWN, "a system block that is not text", block))
                continue
            out += [*_unknown_keys(where, block, {"type", "text", "cache_control"}), *_cache(where, block)]
            text = block["text"]
            if role == "billing_header":
                out.append(Part(where, CLIENT if BILLING_HEADER.fullmatch(text) else UNKNOWN, role, text))
            elif role == "preamble":
                out.append(Part(where, CLIENT if text == PREAMBLE else UNKNOWN, role, text))
            else:
                out.append(Part(where, MIP_NAV, role, text))
    tools = body.get("tools") or []
    for index, tool in enumerate(tools if isinstance(tools, list) else [tools]):
        where = ("tools", index)
        if (bad := _not_object(where, tool)) is not None:
            out.append(bad)
            continue
        out += list(_unknown_keys(where, tool, {"name", "description", "input_schema"}))
        named = isinstance(tool.get("name"), str) and tool["name"].startswith(TOOL_PREFIX)
        out.append(Part(where, MIP_NAV if named else UNKNOWN, "tool", tool))
    try:
        environment = environment_pattern(model, work)
    except KeyError:
        environment = None
    messages = body.get("messages") or []
    if not isinstance(messages, list):
        return [*out, Part(("messages",), UNKNOWN, "messages that are not a list", messages)]
    for index, message in enumerate(messages):
        if (bad := _not_object(("messages", index), message)) is not None:
            out.append(bad)
            continue
        before = messages[index - 1] if index else None
        out += list(_message(("messages", index), index, message, environment, before))
    return out


def _after_a_result(message: Any) -> bool:
    """Whether ``message`` is a user turn of tool results (what a budget message follows)."""
    content = message.get("content") if isinstance(message, Mapping) else None
    return (isinstance(message, Mapping) and message.get("role") == "user" and isinstance(content, list) and bool(content)
            and all(isinstance(block, Mapping) and block.get("type") == "tool_result" for block in content))


def _message(where: tuple, index: int, message: Mapping, environment: re.Pattern | None, before: Any) -> Iterator[Part]:
    role, content = message.get("role"), message.get("content")
    if role == "system":
        yield from _unknown_keys(where, message, {"role", "content", "output_config"} if index == 1 else {"role", "content"})
        if "output_config" in message and index == 1:
            yield Part((*where, "output_config"), SETTING, "output_config", message["output_config"])
        if isinstance(content, list):
            for block_index, block in enumerate(content):
                if (bad := _not_object((*where, "content", block_index), block)) is not None:
                    yield bad
                    continue
                yield from _unknown_keys((*where, "content", block_index), block, {"type", "text", "cache_control"})
                yield from _cache((*where, "content", block_index), block)
        text = _text_of(content)
        if index == 1:              # right after the opening: the environment message
            known = text is not None and environment is not None and environment.fullmatch(text)
            yield Part(where, CLIENT if known else UNKNOWN, "environment", text)
        else:                       # after a tool result: the budget's state
            known = text is not None and BUDGET.fullmatch(text) and _after_a_result(before)
            yield Part(where, CLIENT if known else UNKNOWN, "budget", text)
        return
    yield from _unknown_keys(where, message, {"role", "content"})
    if role == "user" and index == 0 and isinstance(content, str):
        yield Part(where, MIP_NAV, "opening", content)
        return
    if role == "assistant" and isinstance(content, list):
        for block_index, block in enumerate(content):
            at = (*where, "content", block_index)
            if (bad := _not_object(at, block)) is not None:
                yield bad
                continue
            kind = block.get("type")
            if kind == "text":
                yield from _unknown_keys(at, block, {"type", "text"})
            elif kind == "tool_use":
                yield from _unknown_keys(at, block, {"type", "id", "name", "input"})
            elif kind == "thinking":
                yield from _unknown_keys(at, block, {"type", "thinking", "signature"})
            elif kind == "redacted_thinking":     # the API's form (no session seen holds one): its type and a data string
                yield from _unknown_keys(at, block, {"type", "data"})
                if not isinstance(block.get("data"), str):
                    yield Part((*at, "data"), UNKNOWN, "a redacted thinking whose data is not a string", block.get("data"))
                    continue
            else:
                yield Part(at, UNKNOWN, f"an assistant block {kind!r}", block)
                continue
            yield Part(at, MODEL, kind, block)
        return
    if role == "user" and isinstance(content, list):
        for block_index, block in enumerate(content):
            at = (*where, "content", block_index)
            if (bad := _not_object(at, block)) is not None:
                yield bad
                continue
            if block.get("type") != "tool_result":
                yield Part(at, UNKNOWN, "a user block that is not a tool result", block)
                continue
            yield from _unknown_keys(at, block, {"type", "tool_use_id", "content", "cache_control", "is_error"})
            yield from _cache(at, block)
            if "is_error" in block:
                yield Part((*at, "is_error"), SETTING, "is_error", block["is_error"])
            if is_refusal(block):
                yield Part((*at, "content"), CLIENT, "unknown_tool_refusal", block["content"])
            else:
                yield from _result(at, block.get("content"))
        return
    yield Part(where, UNKNOWN, f"a {role!r} message of no known form", message)


def _result(where: tuple, content: Any) -> Iterator[Part]:
    """A tool result's blocks: mip_nav's texts and pictures, and the CLI's picture line right after each picture, nowhere else."""
    if not isinstance(content, list):
        yield Part((*where, "content"), UNKNOWN, "a tool result that is not a list of blocks", content)
        return
    after_picture = False
    for index, block in enumerate(content):
        at = (*where, "content", index)
        if (bad := _not_object(at, block)) is not None:
            yield bad
            after_picture = False
            continue
        kind = block.get("type")
        if kind == "image":
            yield from _unknown_keys(at, block, {"type", "source"})
            source = block.get("source")
            if isinstance(source, Mapping):
                yield from _unknown_keys((*at, "source"), source, {"type", "media_type", "data"})
            else:
                yield Part((*at, "source"), UNKNOWN, "a picture's source that is not an object", source)
            yield Part(at, MIP_NAV, "picture", block)
            after_picture = True
            continue
        if kind == "text":
            yield from _unknown_keys(at, block, {"type", "text"})
            text = block.get("text")
            if isinstance(text, str) and PICTURE_LINE.fullmatch(text):
                yield Part(at, CLIENT if after_picture else UNKNOWN, "picture_line", text)
            elif isinstance(text, str) and text.startswith("[Image"):
                yield Part(at, UNKNOWN, "a picture line of another form", text)
            else:
                yield Part(at, MIP_NAV, "tool_text", text)
        else:
            yield Part(at, UNKNOWN, f"a tool result block {kind!r}", block)
        after_picture = False


# -- what a trip records of its client's own text: from the CLI's session file ------------------------------------------------------------
SESSION_ID = re.compile(r"[A-Za-z0-9-]+")


def session_file(session_id: str | None) -> Path | None:
    """The CLI's session file of a session, where MIP's recorder finds it (``mip/tools/map2world/recorder.py``, ``claude_session``:
    ``~/.claude/projects/*/<session>.jsonl``); None when there is none, or no session id (or one that is not an id) to look for."""
    if not session_id or not SESSION_ID.fullmatch(session_id):
        return None
    return next((Path.home() / ".claude" / "projects").glob(f"*/{session_id}.jsonl"), None)


def session_rows(path: Path) -> tuple[list[dict], int]:
    """A session file's rows: each line read as bytes, decoded with replacement, parsed alone; (the rows that are JSON objects, the number
    of lines that are not). Never raises on the file's content."""
    rows, bad = [], 0
    for line in jsonl_lines(Path(path).read_bytes()):
        if not line.strip():
            continue
        try:
            row = json.loads(line.decode("utf-8", errors="replace"))
        except ValueError:
            bad += 1
            continue
        if isinstance(row, dict):
            rows.append(row)
        else:
            bad += 1
    return rows, bad




RECORD_FILE = "client_text.json"
RECORD_SCHEMA = "mip_nav.client_text/6"       # 5: the login (W4's paid forms), the cut-off last request, the turns grouped otherwise
#                                               and the CLI's refusals of a tool it does not offer; 6: the last cache mark's place
#                                               is the last message's last block (fw-71: a turn of several results)
# The session file's rows, each kind with the exact fields of its form (read in CLI 2.1.321's session files of free trips and 2.1.322's of
# the two paid trips of 10 Nov 2026). The verdict is about what the model was sent: a row that sends the model nothing cannot unpin a trip,
# but only a kind listed here, of its listed form, is known to send nothing; any other kind, field, system subtype or attachment kind
# unpins the trip, named. What the listed kinds that do carry text say is judged: the user and assistant rows by their content, the
# request rows (shape, blob, request) against the closed list.
COMMON = {"parentUuid", "isSidechain", "uuid", "timestamp", "userType", "entrypoint", "cwd", "sessionId", "version", "gitBranch"}
SILENT_ROWS = {         # kind: its fields; none of them reaches the model
    "queue-operation": {"type", "operation", "timestamp", "sessionId", "content"},     # the opening queued (equal to it: judged below)
    "atis-latch": {"type", "atis", "sessionId"},
    "tools-used": {"type", "tools", "sessionId"},
    "last-prompt": {"type", "lastPrompt", "leafUuid", "sessionId"},
    "cost-state": {"type", "sessionId", "totalCostUSD", "totalAPIDuration", "totalAPIDurationWithoutRetries", "totalToolDuration",
                   "totalLinesAdded", "totalLinesRemoved", "totalDuration", "startTime", "modelUsage", "hasUnknownModelCost"},
    "session-owner": {"type", "accountUuid", "organizationUuid", "sessionId"},     # a subscription login's account and organisation ids
    "api-request-route": {"type", "provider", "credential", "sessionId"},          # where the requests go (2.1.339): the endpoint's kind
}
# A ``system`` row, by subtype: the CLI's notice that it retries a request (a 529, a 429, a network fault): the same request is sent again.
SILENT_SYSTEM = {"api_error": (COMMON | {"type", "subtype", "level", "error", "retryInMs", "retryAttempt", "maxRetries", "source"},
                               {"source": "request_retry"})}
# Attachments: kind -> (its fields, whether the CLI renders it as text). Rendered ones reach the request as the client's messages
# (``api-request-blob``), judged there; the session context is rendered on a subscription login (the account's email) and so unpins.
ATTACHMENTS = {
    "environment": ({"type", "snapshot"}, True), "model": ({"type", "identity", "text"}, True), "date": ({"type", "date"}, True),
    "budget_usd": ({"type", "used", "total", "remaining"}, True), "session_context": ({"type", "context"}, None),
    "prompt_snapshot": ({"type", "systemPrompt", "tools", "cliPrefix", "reminderFold", "echoWireToolInputs", "contextRendering",
                         "systemTurns", "toolChangeHeader", "inlineTools", "keptReminders"}, False),
    "max_turns_reached": ({"type", "maxTurns", "turnCount", "exitCommitted"}, False),
    "credential_org": ({"type", "organizationUuid"}, False),         # a subscription login's organisation id
}
ATTACHMENT_ROW = COMMON | {"type", "attachment", "rendered", "renderedRole"}
USER_ROW = COMMON | {"type", "message", "promptId", "permissionMode", "promptSource", "turnOrigin", "turnPosition", "toolUseResult",
                     "sourceToolAssistantUUID", "permissionDecision",
                     "rowSource", "sentAtMs", "turnPromptId", "mcpCallNotReadOnly", "toolResultScreened"}       # the last five from 2.1.339
ASSISTANT_ROW = COMMON | {"type", "message", "apiBlockIndex", "requestRef", "requestedModel", "promptCacheRequested", "effort",
                          "perTurnEffort", "toolInputStreamMs", "attributionMcpServer", "attributionMcpTool", "requestId",
                          "thinkingDisplay", "thinkingDurationMs", "madeBy"}                                   # madeBy from 2.1.339
REQUEST_ROWS = {"api-request-shape": {"type", "sessionId", "shapeHash", "timestamp", "version", "shape"},
                "api-request-blob": {"type", "sessionId", "hash", "message"},
                "api-request": {"type", "sessionId", "id", "timestamp", "version", "querySource", "shapeHash", "params", "base", "keep",
                                "tail", "cacheControl", "requestDigest", "echoWireToolInputs", "thread"}}  # the last two from 2.1.339
# Fields first written by 2.1.339 that could say the client changed what a request sends, or that a row is not the model's own: each is
# held, when present, to the one value the free trips show (any other value unpins the trip, named). The others it added are bookkeeping
# (a row's source and send time, its turn's prompt id, the MCP call's read-only hint, the route row's endpoint kind).
ROW_VALUES = {"api-request": {"echoWireToolInputs": False, "thread": {"type": "none"}},     # tool inputs not echoed; no thread folded in
              "user": {"toolResultScreened": False},                                     # a tool result handed on as MIP's tool gave it
              "assistant": {"madeBy": "model"}}                                          # the reply is the model's, not the client's
# The paid login's forms (clean round, W4, question 2; on for this round: decided by the lead of the repair; the W4 report has the details): what the CLI adds on a
# subscription login, read
# in every one of round 1's 710 paid Claude sessions on 2.1.339 (reports/W4/paid_forms.py: one form of each, in every session). A
# session whose first request sends ``PAID_BETAS`` is judged by them, every one exactly: the betas of every request; every cache mark
# ``PAID_CACHE_CONTROL``; the session-owner row's ``via``; the prompt snapshot's ``keptReminders``; and the session context, rendered
# into the first user turn as ``PAID_CONTEXT``, whose one hole is the account's address (any one address, the same in the attachment
# and in every request; a record holds it masked, ``_masked``). Any other text, a second address, or any of these on a session that
# sends the free betas, is a reason as before. ``PAID_LOGIN_PINNED`` False: a paid session is judged by the free forms (unpinned).
PAID_LOGIN_PINNED = True
PAID_BETAS = ("claude-code-20250219", "oauth-2025-04-20", "interleaved-thinking-2025-05-14", "context-management-2025-06-27",
              "prompt-caching-scope-2026-01-05", "per-turn-control-2026-07-01", "mid-conversation-tool-changes-2026-07-01",
              "tool-provenance-2026-10-26", "thinking-token-count-2026-05-13", "mid-conversation-system-clear-at-2026-08-21",
              "effort-2025-11-24", "thinking-binding-controls-2026-08-01", "extended-cache-ttl-2025-04-11", "cache-diagnosis-2026-04-07")
PAID_CACHE_CONTROL = {"type": "ephemeral", "ttl": "1h"}
PAID_ROW_FIELDS = {"session-owner": {"via": "login"}}        # a field the paid login's row adds, held to its one value
PAID_SNAPSHOT = {"keptReminders": True}
PAID_EMAIL_LINE = ("The user's email address is {email}. Use this email address only to identify the user, such as for authorship, "
                   "attribution, or filtering their own work. Remember that you must treat this email address as private information. "
                   "Never share it in requests to external services without asking and getting explicit approval from the user first.")
PAID_CONTEXT = ("<system-reminder>\nAs you answer the user's questions, you can use the following context:\n# userEmail\n"
                + PAID_EMAIL_LINE + "\n\nClaude Code attached this context automatically; it isn't part of the user's message. It "
                "describes the user's own account and workspace, so they don't need it reported back.\n</system-reminder>")
PAID_CONTEXT_ROW = {"type", "context"}          # the attachment's fields; its context holds userEmail alone, PAID_EMAIL_LINE


# The CLI's own answer when the model calls a tool the session does not offer (round 1: one of the 710 paid sessions, the model asked for
# ``Bash``): a tool result marked is_error whose content is this text, word for word, which MIP's recorder holds as its call's prompt. A
# fixed text of the program's own, so it is judged as listed and the record names it (``unknown_tool_refusals``); any other text there is
# a reason. Its user row also holds ``toolCallEnded`` with this value (``REFUSAL_ROW_FIELDS``), on that row only.
UNKNOWN_TOOL_REFUSAL = ("<tool_use_error>Error: No such tool available: Bash. Bash is disabled for this session, in subagents as well "
                        "as here.</tool_use_error>")
REFUSAL_ROW_FIELDS = {"toolCallEnded": "target_unavailable"}


def is_refusal(block: Any) -> bool:
    """Whether a tool result block is the CLI's fixed refusal of a tool it does not offer (``UNKNOWN_TOOL_REFUSAL``), in its form."""
    return (isinstance(block, Mapping) and block.get("type") == "tool_result" and block.get("content") == UNKNOWN_TOOL_REFUSAL
            and block.get("is_error") is True and set(block) <= {"type", "tool_use_id", "content", "is_error", "cache_control"})


def paid_login(rows: list[dict]) -> bool:
    """Whether a session is judged by the paid login's forms: ``PAID_LOGIN_PINNED`` and its first request sends ``PAID_BETAS``."""
    first = next((row for row in rows if row.get("type") == "api-request"), None)
    params = first.get("params") if isinstance(first, Mapping) else None
    return PAID_LOGIN_PINNED and isinstance(params, Mapping) and params.get("betas") == list(PAID_BETAS)


def paid_context_address(text: Any) -> str | None:
    """The one address of a paid session context's text in exactly ``PAID_CONTEXT``'s form; None for any other text."""
    if not isinstance(text, str):
        return None
    head, tail = PAID_CONTEXT.split("{email}")
    if not (text.startswith(head) and text.endswith(tail)):
        return None
    address = text[len(head):len(text) - len(tail)]
    return address if EMAIL.fullmatch(address) else None


ROW_KINDS = (*SILENT_ROWS, "system", "attachment", "user", "assistant", *REQUEST_ROWS)
ATTACHMENT_KINDS = tuple(ATTACHMENTS)
MODEL_BLOCKS = ("text", "thinking", "redacted_thinking", "tool_use")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _digest(value: Any) -> str:
    """How the CLI hashes what it records of a request (a message in a ``tail``, ``shapeHash``, ``requestDigest``): the sha256 of its
    JSON, keys sorted, no spaces, non-ASCII kept as UTF-8."""
    return hashlib.sha256(json.dumps(value, separators=(",", ":"), sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _message_hash(message: Any) -> str:
    """How the CLI names a message in a request's ``tail`` (``_digest``)."""
    return _digest(message)


def _said(text: Any, size: int = 120) -> str:
    """A text for a reason: its start, any email address in it masked."""
    return repr(EMAIL.sub("<an email address>", str(text))[:size])


def same_version(found: str, pinned: str) -> bool:
    """Whether a client's version is the pinned one, whole: "2.1.321" is, "2.1.3210" and "2.1.321.1" are not."""
    return isinstance(found, str) and found == pinned


def expected_params(model: str, effort: str | None, *, paid: bool = False) -> dict:
    """The settings the pinned client sends a session of ``model`` at ``effort`` (``output_config`` only with an effort: none other was
    captured); ``paid``: on the paid login (``PAID_BETAS``, the one setting it changes)."""
    return {"model": model, "betas": list(PAID_BETAS if paid else BETAS), "max_tokens": MAX_TOKENS, "thinking": THINKING,
            "context_management": CONTEXT_MANAGEMENT, **({"output_config": {"effort": effort}} if effort else {})}


def missing(reason: str) -> dict:
    """A record that could not be made: its verdict ``missing`` and why."""
    return {"schema": RECORD_SCHEMA, "captured_on": CAPTURED_ON, "found": False, "verdict": CLIENT_TEXT_MISSING, "reasons": [reason]}


PICTURE_ELIDED = "<image elided>"     # what a call record holds for a picture; no text of mip_nav's holds it


def render_result(content: Any) -> tuple[str | None, list[str]]:
    """A tool result's blocks as a call record holds them (``prompt.txt``: its texts, a picture as ``<image elided>``, joined by a blank
    line), and what in it is on no list: a block of another type or form, a picture line not right after a picture, a text that starts like
    a picture line and is not one. (None, problems) for a content that is not a list of blocks."""
    if not isinstance(content, list):
        return None, ["a tool result that is not a list of blocks"]
    parts, problems, after_picture = [], [], False
    for block in content:
        if not isinstance(block, Mapping):
            problems.append("a tool result block that is not an object")
            after_picture = False
            continue
        if block.get("type") == "image" and set(block) <= {"type", "source"}:
            parts.append(PICTURE_ELIDED)
            after_picture = True
            continue
        text = block.get("text") if block.get("type") == "text" and set(block) <= {"type", "text"} else None
        if not isinstance(text, str):
            problems.append(f"a tool result block of another form: {_said(block)}")
        elif PICTURE_LINE.fullmatch(text):
            if not after_picture:
                problems.append("a picture line with no picture before it")
            parts.append(text)
        elif text.startswith("[Image"):
            problems.append(f"a text in a tool result that starts like a picture line and is not one: {_said(text)}")
            parts.append(text)
        elif PICTURE_ELIDED in text:
            problems.append(f"a text in a tool result that holds the call record's stand-in for a picture: {_said(text)}")
            parts.append(text)
        else:
            parts.append(text)
        after_picture = False
    return "\n\n".join(parts), problems


def turn_results(message: Any) -> tuple[str | None, list[str]]:
    """A user turn of tool results (``tool_result`` blocks only) as a call record holds it: each result rendered (``render_result``),
    joined by a blank line, as the env joins a turn's results; with what in it is on no list."""
    content = message.get("content") if isinstance(message, Mapping) else None
    if not isinstance(content, list) or not content:
        return None, [f"a user turn that is not tool results: {_said(content)}"]
    texts, problems = [], []
    for block in content:
        if not isinstance(block, Mapping) or block.get("type") != "tool_result" or not set(block) <= {
                "type", "tool_use_id", "content", "is_error", "cache_control"}:
            return None, [f"a user turn holding a block that is not a tool result: {_said(block)}"]
        if "is_error" in block and not is_refusal(block):
            problems.append("a tool result marked is_error")
        text, found = (UNKNOWN_TOOL_REFUSAL, []) if is_refusal(block) else render_result(block.get("content"))
        problems += found
        texts.append(text or "")
    return "\n\n".join(texts), problems


def result_texts(message: Any) -> list[str]:
    """Each tool result of a user turn as a call record holds it (``turn_results``' pieces, before they are joined)."""
    content = message.get("content") if isinstance(message, Mapping) else None
    out = []
    for block in content if isinstance(content, list) else []:
        if isinstance(block, Mapping) and block.get("type") == "tool_result":
            out.append(UNKNOWN_TOOL_REFUSAL if is_refusal(block) else (render_result(block.get("content"))[0] or ""))
    return out


def grouped_turns(turns: list[list[str]], call_prompts: list[str]) -> dict[int, list[int]]:
    """The turns whose results the call records group otherwise, every text exact: {turn: the call record (its index in
    ``call_prompts``) each of its results is in}. Round 1 shows it in 9 of 710 paid sessions: several tool calls in one turn, the CLI
    sending their results together and MIP's recorder holding the first as its call's prompt and the rest in the next call's. From each
    turn t (1-based; ``turns[t - 1]`` its results' texts) that is not ``call_prompts[t]``, the smallest run of turns t..e whose results,
    in order, are call records t..e, each record a run of whole results joined as the env joins them; at the request's last turn the
    results may run on as the head of the next record (whole results, the rest in that call), when that call is recorded. A turn no run
    fits is not here (its words are a reason)."""
    out: dict[int, list[int]] = {}
    turn = 1
    while turn <= len(turns):
        if turn < len(call_prompts) and "\n\n".join(turns[turn - 1]) == call_prompts[turn]:
            turn += 1
            continue
        span = _grouped_span(turns, call_prompts, turn)
        if span is None:
            turn += 1
            continue
        end, owners = span
        out.update(owners)
        turn = end + 1
    return out


def _grouped_span(turns: list[list[str]], prompts: list[str], start: int) -> tuple[int, dict[int, list[int]]] | None:
    """``grouped_turns``' smallest run of turns from ``start``: (its last turn, {turn: each result's record}), or None."""
    for end in range(start, len(turns) + 1):
        results = [text for turn in turns[start - 1:end] for text in turn]
        owners = [turn for turn in range(start, end + 1) for _ in turns[turn - 1]]
        placed, at = [], 0
        for record in range(start, end + 1):         # each record start..end a run of whole results
            if record >= len(prompts) or at >= len(results):
                placed = None
                break
            last = at
            while "\n\n".join(results[at:last + 1]) != prompts[record]:
                if last + 1 >= len(results) or not prompts[record].startswith("\n\n".join(results[at:last + 1]) + "\n\n"):
                    placed = None
                    break
                last += 1
            if placed is None:
                break
            placed += [record] * (last + 1 - at)
            at = last + 1
        if placed is None:
            continue
        rest = results[at:]
        if rest:                                     # at the request's last turn: the head of the next record, whole results
            head = "\n\n".join(rest)
            if not (end == len(turns) and end + 1 < len(prompts)
                    and (prompts[end + 1] == head or prompts[end + 1].startswith(head + "\n\n"))):
                continue
            placed += [end + 1] * len(rest)
        return end, {turn: [placed[i] for i in range(len(results)) if owners[i] == turn] for turn in range(start, end + 1)}
    return None


def words_problems(body: Mapping[str, Any], *, call_prompts: list[str], tools_offered: list | None,
                   replies: list | None = None, redacted: bool = False) -> list[str]:
    """What in one request body is not mip_nav's words word for word, against the trip's own call records: the briefing and the opening
    against the first call's ``prompt.txt``; the tools against ``tools.json``'s tools offered (with the client's prefix); each user turn of
    tool results against the next call's ``prompt.txt``, the client's picture lines as the record holds them; each assistant turn (the
    model's reply sent back) against ``replies`` (the model's messages as its session recorded them, held whole; None: not judged); with
    ``redacted`` (a body log), a thinking block's text must be ``BODY_LOG_REDACTED`` and the replies are held with their thinking
    redacted alike. A reply is held here by membership; ``record`` also holds each to its place (the request it answers). The words of
    ``request_problems``, the one judgement ``check_body_log``, ``record`` and the wire test's judgement tests share;
    [] when every word is the trip's."""
    problems = []
    system = body.get("system") if isinstance(body.get("system"), list) else []
    messages = body.get("messages") if isinstance(body.get("messages"), list) else []
    opening = messages[0].get("content") if messages and isinstance(messages[0], Mapping) else None
    briefing = system[2].get("text") if len(system) > 2 and isinstance(system[2], Mapping) else None
    if not call_prompts or not isinstance(opening, str) or f"{briefing}\n\n{opening}" != call_prompts[0]:
        problems.append("the briefing and the opening are not the first call's prompt, word for word")
    if tools_offered is not None and (problem := tools_problem(body.get("tools"), tools_offered)):
        problems.append(problem)
    held = None if replies is None else [_redact(r) for r in replies] if redacted else list(replies)
    users = [m for m in messages[1:] if isinstance(m, Mapping) and m.get("role") == "user"]
    grouped = grouped_turns([result_texts(m) for m in users], call_prompts or [])      # every text exact, grouped otherwise
    turn = 0
    for message in messages[1:]:
        if not isinstance(message, Mapping) or message.get("role") == "system":
            continue
        if message.get("role") == "user":
            turn += 1
            text, found = turn_results(message)
            problems += [f"the tool results of turn {turn}: {line}" for line in found]
            if turn in grouped:
                continue
            if turn >= len(call_prompts):
                problems.append(f"the tool results of turn {turn} were sent and no call records them")
            elif text != call_prompts[turn]:
                problems.append(f"the tool results of turn {turn} are not call {turn + 1}'s prompt, word for word")
        elif message.get("role") == "assistant":
            content = message.get("content") if isinstance(message.get("content"), list) else []
            if redacted and any(isinstance(b, Mapping) and b.get("type") == "thinking" and b.get("thinking") != BODY_LOG_REDACTED
                                for b in content):
                problems.append("a thinking block that the body log did not redact: not the CLI's body log")
            sent = {"role": "assistant", "content": content}
            if held is not None and (_redact(sent) if redacted else sent) not in held:
                problems.append(f"an assistant turn that is none of the model's replies the session recorded: {_said(content)}")
    return problems


class _Unstated:
    """What a caller that cannot know a setting passes for it (the body-log checker: the run's effort and budget): the rules that need
    it are not applied; the form of what it governs still is (``parts``)."""
    def __repr__(self) -> str:
        return "UNSTATED"


UNSTATED: Any = _Unstated()
SETTINGS = ("model", "max_tokens", "thinking", "context_management", "output_config")     # the body's settings; the betas travel apart
# What stands in for the billing header when a request rebuilt from the session file (which never holds it) is judged in the wire's
# form: its pinned shape (``BILLING_HEADER``), never written to a record.
BILLING_STAND_IN = f"x-anthropic-billing-header: cc_version={CAPTURED_ON}.000; cc_entrypoint=sdk-py;"


def _results_only(message: Mapping) -> bool:
    content = message.get("content")
    return isinstance(content, list) and bool(content) and all(isinstance(b, Mapping) and b.get("type") == "tool_result" for b in content)


def request_problems(body: Mapping[str, Any], *, model: str, work: str, call_prompts: list[str], tools_offered: list | None,
                     replies: list | None = None, effort: Any = UNSTATED, budget_usd: Any = UNSTATED, betas: Any = None,
                     redacted: bool = False, paid: bool = False) -> list[str]:
    """What in one request in the wire's form (``as_wire``'s, or a captured body; the billing header first in its system) is off the
    closed list or not the trip's words, one line each; [] when nothing is. The one judgement the wire test, the body-log checker and the
    per-trip record share:

    - every part by its form and place (``parts``: the system's three blocks counted, not deduplicated; the opening first; a budget
      message only right after a turn of tool results);
    - the words (``words_problems``: against the trip's call records and the model's replies);
    - the settings (``SETTINGS`` against ``expected_params``; ``betas``, when given, the pinned ``BETAS``, or with ``paid`` the paid
      login's ``PAID_BETAS``: ``record`` judges a paid session's first user turn, the paid login's one text, before this);
    - the environment message as the second message of every request, whole, its ``output_config`` the effort, its budget paragraph
      there exactly when the session has a budget and of ``budget_usd``;
    - every other message the client added a budget message of ``budget_usd``;
    - no text of the client's in a user turn: a user message is the opening (the first, a string) or a turn of tool results.

    ``effort`` and ``budget_usd`` ``UNSTATED``: the rules that need them are not applied (their form still is)."""
    problems = [f"{'/'.join(str(p) for p in part.where) or '(top)'}: {part.what}: {_said(part.value, 200)}"
                for part in parts(body, model=model, work=work) if part.owner == UNKNOWN]
    problems += words_problems(body, call_prompts=call_prompts, tools_offered=tools_offered, replies=replies, redacted=redacted)
    expected = {k: v for k, v in expected_params(model, None if effort is UNSTATED else effort).items() if k != "betas"}
    found = {k: body[k] for k in SETTINGS if k in body}
    if effort is UNSTATED:
        expected.pop("output_config", None)
        found.pop("output_config", None)
    if found != expected or (betas is not None and betas != list(PAID_BETAS if paid else BETAS)):
        problems.append("the settings the client sent are not the pinned ones")
    messages = body.get("messages") if isinstance(body.get("messages"), list) else []
    try:
        environment = environment_pattern(model, work, budget=None if budget_usd is UNSTATED else budget_usd is not None)
    except KeyError:
        environment = None
        problems.append(f"no environment message is pinned for the model {model!r}")
    second = messages[1] if len(messages) > 1 and isinstance(messages[1], Mapping) else {}
    if second.get("role") != "system":
        problems.append("the second message of a request is not the client's environment message")
    elif environment is not None:
        said = _text_of(second.get("content"))
        ok = set(second) <= {"role", "content", "output_config"} and isinstance(said, str) and environment.fullmatch(said) is not None
        if effort is not UNSTATED:
            ok = ok and second.get("output_config") == ({"effort": effort} if effort else None)
        paragraph = BUDGET.search(said) if isinstance(said, str) else None
        if budget_usd is not UNSTATED:
            ok = ok and (paragraph is None or (budget_usd is not None and _amount(paragraph["total"]) == float(budget_usd)))
        if not ok:
            problems.append("the environment message the client added is not the pinned one")
    for index, message in enumerate(messages):
        if not isinstance(message, Mapping):
            continue
        if message.get("role") == "system" and index != 1:
            said = _text_of(message.get("content"))
            found_budget = BUDGET.fullmatch(said) if isinstance(said, str) else None
            ok = set(message) <= {"role", "content"} and found_budget is not None
            if budget_usd is not UNSTATED:
                ok = ok and budget_usd is not None and _amount(found_budget["total"]) == float(budget_usd)
            if not ok:
                problems.append("a message the client added is neither the environment message nor a budget message of the run's "
                                f"budget: {_said(said if said is not None else message)}")
        elif message.get("role") == "user" and not (index == 0 and isinstance(message.get("content"), str)) and not _results_only(message):
            problems.append(f"the client added text of its own to a user turn: {_said(message.get('content'))}")
    return problems


def _redact(message: Any) -> Any:
    """A message as the CLI's body log writes it: each thinking block's text, and each redacted thinking's data, replaced."""
    if not isinstance(message, Mapping) or not isinstance(message.get("content"), list):
        return message
    out = []
    for block in message["content"]:
        if isinstance(block, Mapping) and block.get("type") == "thinking":
            block = {**block, "thinking": BODY_LOG_REDACTED}
        elif isinstance(block, Mapping) and block.get("type") == "redacted_thinking":
            block = {**block, "data": BODY_LOG_REDACTED}
        out.append(block)
    return {"role": message.get("role"), "content": out}


def session_messages(rows: list[dict]) -> dict:
    """The messages a session's rows hold, each by its hash as a request's ``tail`` names it: every added message (``api-request-blob``),
    each assistant message (its rows of one message id merged), each user turn (its rows of tool results between two replies merged, or
    the opening, as itself and as a text block); {hash: message}. A blob is held only when its hash is its message's (``misnamed_blobs``
    names the others)."""
    def mapping(value: Any) -> Mapping:
        return value if isinstance(value, Mapping) else {}
    found: dict[str, Any] = {}
    misnamed = misnamed_blobs(rows)
    for row in rows:
        if row.get("type") == "api-request-blob" and isinstance(row.get("hash"), str) and row["hash"] not in misnamed:
            found[row["hash"]] = row.get("message")
    replies: dict[Any, list] = {}
    turn: list = []

    def close_turn():
        if turn:
            message = {"role": "user", "content": list(turn)}
            found[_message_hash(message)] = message
            turn.clear()
    for row in rows:
        message = mapping(row.get("message"))
        content = message.get("content")
        if row.get("type") == "assistant" and isinstance(content, list):
            close_turn()
            replies.setdefault(message.get("id"), []).extend(content)
        elif row.get("type") == "user" and isinstance(content, str):
            close_turn()
            for form in ({"role": "user", "content": content}, {"role": "user", "content": [{"type": "text", "text": content}]}):
                found[_message_hash(form)] = form
        elif row.get("type") == "user" and isinstance(content, list):
            single = {"role": "user", "content": content}
            found[_message_hash(single)] = single
            turn.extend(content)
    close_turn()
    for content in replies.values():
        message = {"role": "assistant", "content": content}
        found[_message_hash(message)] = message
    return found


def model_replies(rows: list[dict], model: str) -> tuple[list[dict], list[str]]:
    """The model's replies a session's rows hold, each its rows of one message id merged as the request sends it back (the CLI's
    ``caller`` block field, the transcript's alone, taken out), and what in the assistant rows is not the model's. A message counts as the
    model's only if each of its rows names ``model`` as its ``message.model`` (the CLI's own composed messages name "<synthetic>"), holds
    only the model's block types, any ``caller`` the direct one, and carries the API's ``requestId`` where the session's endpoint gives
    one (on Anthropic's API every reply does; MIP's scripted endpoint gives none, so a session with none on every row is judged by its
    model alone). (replies, reasons)."""
    def mapping(value: Any) -> Mapping:
        return value if isinstance(value, Mapping) else {}
    assistants = [row for row in rows if row.get("type") == "assistant"]
    with_id = any("requestId" in row for row in assistants)
    merged: dict[Any, list] = {}
    reasons = []
    for row in assistants:
        message = mapping(row.get("message"))
        content = message.get("content") if isinstance(message.get("content"), list) else []
        problems = []
        if message.get("model") != model:
            problems.append(f"model {message.get('model')!r}")
        if with_id and not row.get("requestId"):
            problems.append("no request id")
        if any(not isinstance(b, Mapping) or b.get("type") not in MODEL_BLOCKS or b.get("caller", {"type": "direct"}) != {"type": "direct"}
               for b in content):
            problems.append("a block that is not the model's")
        if problems:
            reasons.append(f"an assistant message that is not the model's reply ({message.get('id')!r}: {', '.join(problems)}): "
                           f"{_said(content)}")
            continue
        merged.setdefault(message.get("id"), []).extend({k: v for k, v in b.items() if k != "caller"} for b in content)
    return [{"role": "assistant", "content": content} for content in merged.values()], reasons


def tools_problem(shape_tools: Any, tools_offered: list | None) -> str | None:
    """Why a request's tools are not the ones the trip's call records offered (``tools.json``'s ``tools_offered``, each named with the
    client's prefix): the same count, order, names, descriptions and input schemas; None when they are."""
    if tools_offered is None:
        return "no tools offered were given: the tools are not judged"
    expected = [{**tool, "name": TOOL_PREFIX + str(tool.get("name", ""))} for tool in tools_offered if isinstance(tool, Mapping)]
    if shape_tools == expected:
        return None
    found = shape_tools if isinstance(shape_tools, list) else []
    names = [tool.get("name") if isinstance(tool, Mapping) else None for tool in found]
    if names != [tool["name"] for tool in expected]:
        return f"the tools a request offered are {names}, not {[tool['name'] for tool in expected]}, the ones the call records offered"
    changed = [tool.get("name") for tool, want in zip(found, expected) if tool != want]
    return f"the tools a request offered differ from the call records' in {changed} (description or input schema)"


def misnamed_blobs(rows: list[dict]) -> set:
    """The hashes of the ``api-request-blob`` rows whose hash is not their message's (``_message_hash``): what a request names by such a
    hash is no message the session holds."""
    return {row["hash"] for row in rows if row.get("type") == "api-request-blob" and isinstance(row.get("hash"), str)
            and row["hash"] != _message_hash(row.get("message"))}


@dataclass
class Rebuilt:
    """One ``api-request`` row of a session file rebuilt (``requests``): its number (1, 2, ... in the file's order), its row's index
    among the rows, the whole request in the session's form (``system``, ``tools``, ``messages``, ``params``, ``cacheControl``; None
    when it could not be rebuilt), why it could not be, whether the rebuild is the request the client hashed (``requestDigest``,
    ``shapeHash``) and, for a retry, the number of the request it sends again."""
    number: int
    at: int
    request: dict | None
    problems: list = field(default_factory=list)
    digest_problems: list = field(default_factory=list)
    place_problems: list = field(default_factory=list)      # named, but they end nothing: the rebuild still stands
    retry_of: int | None = None

    @property
    def verified(self) -> bool:
        return self.request is not None and not self.digest_problems


def _with_cache_control(body: dict, marks: Any) -> tuple[dict, str | None]:
    """``body`` (a copy) with each of a request's ``cacheControl`` marks set as its block's ``cache_control``, as the client sends it;
    (body, why a mark could not be set)."""
    body = copy.deepcopy(body)
    if not isinstance(marks, list):
        return body, "a request whose cacheControl is not a list"
    for mark in marks:
        path = mark.get("path") if isinstance(mark, Mapping) else None
        node: Any = body
        try:
            if not isinstance(path, list) or not path:
                raise KeyError(path)
            for step in path:
                if isinstance(node, list) and (not isinstance(step, int) or isinstance(step, bool)):
                    raise KeyError(step)
                node = node[step]
            if not isinstance(node, dict):
                raise KeyError(path)
        except (KeyError, IndexError, TypeError):
            return body, f"a request's cacheControl mark that names no block: {_said(path)}"
        node["cache_control"] = copy.deepcopy(mark.get("value"))
    return body, None


def requests(rows: list[dict]) -> list[Rebuilt]:
    """Every ``api-request`` row's whole request, rebuilt from the session's rows as the client builds it: the messages of its ``base``
    (an earlier request's id) up to ``keep``, then each message its ``tail`` names by hash (``session_messages``), with the system and
    tools of the shape its ``shapeHash`` names and its ``params`` and ``cacheControl``. Each of these ends the judgement of that request,
    named: a ``base`` absent anywhere but on the first request, naming no earlier request or one that could not be rebuilt; a ``keep``
    other than the base's whole message count (compaction is off: a shorter one drops messages the model had read); a tail hash of an
    ``api-request-blob`` whose hash is not its message's, or one no row holds; a shape no row holds or one the record cannot read;
    settings that are not an object. A rebuilt request is then held to its ``requestDigest`` (``_digest`` of the system, the tools, the
    messages with ``cacheControl`` applied and the params) and its shape to its ``shapeHash``: what the client hashed from its own rows.
    A request whose base is not the request before it is named (``place_problems``: the rebuild stands); a request with an empty tail
    whose messages equal the request's before it is a retry of that one."""
    held = session_messages(rows)
    misnamed = misnamed_blobs(rows)
    shapes: dict = {}
    for row in rows:
        if row.get("type") == "api-request-shape" and isinstance(row.get("shapeHash"), str):
            shapes.setdefault(row["shapeHash"], row.get("shape"))
    built: dict = {}             # request id -> its messages, for the requests rebuilt so far
    failed: set = set()
    out: list[Rebuilt] = []
    for at, row in enumerate(rows):
        if row.get("type") != "api-request":
            continue
        made = Rebuilt(number=len(out) + 1, at=at, request=None)
        out.append(made)
        ident = row.get("id") if isinstance(row.get("id"), str) else None
        base = row.get("base")
        before: list = []
        if base is None:
            if made.number != 1:
                made.problems.append("a request with no base that is not the session's first")
        elif not isinstance(base, str) or base in failed:
            made.problems.append("a request whose base could not be rebuilt" if base in failed
                                 else "a request whose base names no earlier request")
        elif base not in built:
            made.problems.append("a request whose base names no earlier request")
        else:
            before = built[base]
        keep = row.get("keep")
        if not made.problems and (not isinstance(keep, int) or isinstance(keep, bool) or keep != len(before)):
            said = keep if isinstance(keep, int) and not isinstance(keep, bool) else _said(keep, 20)
            made.problems.append(f"a request whose keep ({said}) is not its base's message count ({len(before)})")
        tail = row.get("tail")
        messages = list(before)
        if not isinstance(tail, list):
            made.problems.append("a request whose tail is not a list")
        else:
            for name in tail:
                if not isinstance(name, str) or name in misnamed:
                    made.problems.append("a request names an added message by a hash that is not that message's")
                elif name not in held:
                    made.problems.append("a request names a message (by its hash) that no row of the session holds")
                else:
                    messages.append(copy.deepcopy(held[name]))
        shape = shapes.get(row.get("shapeHash"))
        if row.get("shapeHash") not in shapes:
            made.problems.append("a request whose shape no row holds")
        elif not isinstance(shape, Mapping) or not isinstance(shape.get("system"), list) or not isinstance(shape.get("tools"), list):
            made.problems.append("a request's shape the record cannot read (its system and tools are not lists)")
        params = row.get("params")
        if not isinstance(params, Mapping):
            made.problems.append("a request whose settings (params) are not an object")
        if made.problems:
            failed.add(ident)
            continue
        previous_row = rows[out[-2].at] if len(out) > 1 else None
        if previous_row is not None and base != previous_row.get("id"):
            made.place_problems.append("a request whose base is not the request before it")
        made.request = {"system": copy.deepcopy(shape["system"]), "tools": copy.deepcopy(shape["tools"]), "messages": messages,
                        "params": copy.deepcopy(dict(params)), "cacheControl": copy.deepcopy(row.get("cacheControl"))}
        if ident is not None:
            built[ident] = messages
        marked, problem = _with_cache_control({**shape, "messages": messages}, row.get("cacheControl"))
        if problem:
            made.digest_problems.append(problem)
        elif _digest({**marked, **params}) != row.get("requestDigest"):
            made.digest_problems.append("a request whose rebuild is not the request the client hashed (its requestDigest)")
        if _digest(shape) != row.get("shapeHash"):
            made.digest_problems.append("a request whose shape is not the one the client hashed (its shapeHash)")
        previous = out[-2] if len(out) > 1 else None
        if tail == [] and previous is not None and previous.request is not None and previous.request["messages"] == messages:
            made.retry_of = previous.retry_of or previous.number
    return out


def _inline_marks(request: Mapping[str, Any]) -> list[str]:
    """Where a rebuilt request (before its ``cacheControl`` is applied) holds a ``cache_control`` of its own, in its system, tools or
    messages: the session's form places marks only through ``cacheControl``."""
    found: list[str] = []

    def walk(value: Any, where: str) -> None:
        if isinstance(value, Mapping):
            if "cache_control" in value:
                found.append(where or "(top)")
            for key, inner in value.items():
                walk(inner, f"{where}/{key}" if where else str(key))
        elif isinstance(value, list):
            for index, inner in enumerate(value):
                walk(inner, f"{where}/{index}" if where else str(index))
    walk({key: request.get(key) for key in ("system", "tools", "messages")}, "")
    return found


def _replies_by_request(rows: list[dict]) -> tuple[dict, list[str]]:
    """Each request's reply, from the assistant rows that answer it (their ``requestRef`` names it): {request id: [the reply's
    messages, one per message id, in order, each block as sent back (the transcript's ``caller`` taken out)]}, and a reason for a
    reply whose ``requestRef`` names no request of the session and for a request answered under more than one message id."""
    ids = {row.get("id") for row in rows if row.get("type") == "api-request" and isinstance(row.get("id"), str)}
    by: dict = {}
    problems = []
    for row in rows:
        if row.get("type") != "assistant":
            continue
        message = row.get("message") if isinstance(row.get("message"), Mapping) else {}
        ref = row.get("requestRef")
        if ref not in ids:
            problems.append("a reply whose requestRef names no request of the session")
            continue
        content = message.get("content") if isinstance(message.get("content"), list) else []
        by.setdefault(ref, {}).setdefault(message.get("id"), []).extend(
            {k: v for k, v in block.items() if k != "caller"} if isinstance(block, Mapping) else block for block in content)
    # one request has one response: one message of the API's, whatever rows the transcript splits it into
    problems += ["a request answered by more than one message (its replies' rows name it in their requestRef under several ids)"
                 for replies in by.values() if len(replies) > 1]
    return {ref: [{"role": "assistant", "content": content} for content in replies.values()] for ref, replies in by.items()}, \
        sorted(set(problems))


def _unsent_rows(rows: list[dict], rebuilt: list) -> list[tuple[int, str]]:
    """The user rows and added messages before the session's last request that no request sends: (row index, what). A row after the
    last request (a turn the session recorded as the trip ended) is not one: no request could send it. The opening is sent when a
    request sends it whole or as a text block of its first message (a subscription login's first turn). The CLI runs a tool as soon as
    the model has asked for it, so a reply of several tool calls may have its rows and the results' rows interleaved: the rows of one
    reply (one message id) do not end a turn of results, which is sent as one message (round 1: 10 of 710 paid sessions)."""
    requests_at = [at for at, row in enumerate(rows) if row.get("type") == "api-request"]
    if not requests_at:
        return []
    last = requests_at[-1]
    names = {name for at in requests_at for name in (rows[at].get("tail") if isinstance(rows[at].get("tail"), list) else [])
             if isinstance(name, str)}
    firsts = [made.request["messages"][0] for made in rebuilt if made.request is not None and made.request["messages"]]
    out: list[tuple[int, str]] = []
    turn: list[int] = []
    reply = None

    def content_of(at: int) -> Any:
        message = rows[at].get("message")
        return message.get("content") if isinstance(message, Mapping) else None

    def close() -> None:
        if turn:
            merged = {"role": "user", "content": [block for at in turn for block in content_of(at)]}
            if _message_hash(merged) not in names and not all(
                    _message_hash({"role": "user", "content": content_of(at)}) in names for at in turn):
                out.extend((at, "user row") for at in turn if at < last)
            turn.clear()
    for at, row in enumerate(rows):
        kind, content = row.get("type"), content_of(at)
        if kind == "assistant" and isinstance(content, list):
            same = row.get("message", {}).get("id") if isinstance(row.get("message"), Mapping) else None
            if not (turn and same is not None and same == reply):
                close()     # a reply's rows written between the results of its own earlier tool calls do not end their turn
            reply = same
        elif kind == "user" and isinstance(content, str):
            close()
            forms = ({"role": "user", "content": content}, {"role": "user", "content": [{"type": "text", "text": content}]})
            inside = any(isinstance(first, Mapping) and isinstance(first.get("content"), list)
                         and {"type": "text", "text": content} in first["content"] for first in firsts)
            if at < last and not inside and not any(_message_hash(form) in names for form in forms):
                out.append((at, "user row"))
        elif kind == "user" and isinstance(content, list):
            turn.append(at)
        elif kind == "user" and at < last:
            out.append((at, "user row"))
        elif kind == "api-request-blob" and at < last and row.get("hash") not in names:
            out.append((at, "added message (api-request-blob)"))
    close()
    return out


def as_wire(request: Mapping[str, Any]) -> dict:
    """A rebuilt request (``requests``) in the wire's form, as the client sends it: ``cacheControl`` applied, each user or system
    content of one plain text block (no field but its type and text) collapsed to its string (a reply sent back stays a list of
    blocks, as the API gave it: unmeasured, since in mip_nav's flow a reply of one text block ends the session and is never sent back;
    a wire that collapsed one would differ in form only, not in words), the settings (``params``, merged over the rest as the digest
    merges them: the digest's object, less the betas) beside the system, the tools and the messages. Measured equal to the captured body (tests/test_wire.py) but for what the session file does not hold: the billing header
    (the system's first block), ``metadata`` and ``stream``; the betas, in ``params``, travel in the ``anthropic-beta`` header and are
    left out here. ValueError on a request whose ``cacheControl`` names no block (``requests`` names it)."""
    body, problem = _with_cache_control({"system": request["system"], "tools": request["tools"], "messages": request["messages"]},
                                        request.get("cacheControl"))
    if problem:
        raise ValueError(problem)
    for message in body["messages"]:
        content = message.get("content") if isinstance(message, dict) and message.get("role") != "assistant" else None
        if (isinstance(content, list) and len(content) == 1 and isinstance(content[0], Mapping) and content[0].get("type") == "text"
                and set(content[0]) == {"type", "text"}):
            message["content"] = content[0]["text"]
    return {**body, **{k: copy.deepcopy(v) for k, v in request["params"].items() if k != "betas"}}


def cache_control_marks(messages: list, *, paid: bool = False) -> list:
    """The ``cacheControl`` the pinned client records for a request whose messages are ``messages``: system blocks 0 and 1 (the
    preamble and the briefing) and the END of what it sends, the last message's last block, each ``CACHE_CONTROL`` (``paid``:
    ``PAID_CACHE_CONTROL``, the paid login's). That message holds one block where the model asked for one tool, and where the client
    added its budget message (every trip of round 1: so "its first block" held on all 710 paid sessions, and was the rule until
    fw-71). With no budget message (the clean round) a turn of several results is the last message, and the client marks the last
    of them: seen on the first paid check trip of the clean round (19 Dec 2026, CLI 2.1.339), whose model asked for two tools in
    three of its four replies. A message whose content is no list of blocks (never seen in a request) is held to block 0."""
    value = PAID_CACHE_CONTROL if paid else CACHE_CONTROL
    last = messages[-1] if messages else None
    content = last.get("content") if isinstance(last, Mapping) else None
    block = len(content) - 1 if isinstance(content, list) and content else 0
    return [{"path": ["system", 0], "value": value}, {"path": ["system", 1], "value": value},
            {"path": ["messages", len(messages) - 1, "content", block], "value": value}]


QUERY_SOURCE = "sdk"         # every request of an Agent SDK session
# The server-side fields of a reply that say the server changed what the model read: null or empty on every reply seen
SERVER_EDITS = ("context_management", "input_transformations")
# The prompt snapshot (an attachment, not sent) of the pinned client on a session of mip_nav's: its settings, as captured on free trips
PROMPT_SNAPSHOT = {"cliPrefix": PREAMBLE, "reminderFold": False, "echoWireToolInputs": False, "contextRendering": "announced",
                   "systemTurns": True, "toolChangeHeader": True, "inlineTools": False, "keptReminders": False}


def trip_pictures(trip: Path) -> list:
    """The pictures each call of a trip sent (its ``navigator/calls/NNNN/request.json`` ``sent_image_paths``), for the calls that have
    a ``prompt.txt`` (the calls whose prompts the trip hands the record), in order; a call whose record is missing or unreadable is
    None in its place (``record`` names it where that call's turn is sent)."""
    out: list = []
    for folder in sorted((Path(trip) / "navigator" / "calls").glob("[0-9][0-9][0-9][0-9]")):
        if not (folder / "prompt.txt").is_file():
            continue                # the calls whose prompts the trip lists (trip.py, trip_words), so the two lists never drift
        try:
            sent = json.loads((folder / "request.json").read_text(encoding="utf-8")).get("sent_image_paths")
        except (OSError, ValueError, AttributeError):
            sent = None
        out.append(sent if isinstance(sent, list) and all(isinstance(path, str) for path in sent) else None)
    return out


def _media_type(data: bytes) -> str | None:
    """A picture file's kind by its first bytes (the two mip_nav sends), None for another."""
    return "image/jpeg" if data.startswith(b"\xff\xd8\xff") else "image/png" if data.startswith(b"\x89PNG\r\n\x1a\n") else None


def _picture_problems(message: Any, turn: int, call_pictures: list, files: dict) -> list[str]:
    """Whether each picture of a turn of tool results is, byte for byte, the file its call record names (call ``turn + 1``)."""
    if turn >= len(call_pictures):
        return []           # no call records this turn: the words say so
    sent = call_pictures[turn]
    if sent is None:
        return [f"call {turn + 1}'s record of the pictures it sent (request.json) is missing or unreadable"]
    pictures = [piece for block in (message.get("content") or []) if isinstance(block, Mapping)
                for piece in (block.get("content") if isinstance(block.get("content"), list) else [])
                if isinstance(piece, Mapping) and piece.get("type") == "image"]
    if len(pictures) != len(sent):
        return [f"the tool results of turn {turn} hold {len(pictures)} picture(s), call {turn + 1} sent {len(sent)}"]
    return _same_pictures(pictures, sent, files, f"the tool results of turn {turn}", f"call {turn + 1}")


def _pictures_of(block: Any) -> list:
    """The pictures of one tool result block (its content's image pieces), in order."""
    content = block.get("content") if isinstance(block, Mapping) else None
    return [piece for piece in (content if isinstance(content, list) else []) if isinstance(piece, Mapping) and piece.get("type") == "image"]


def _grouped_picture_problems(users: list, grouped: dict, call_pictures: list, files: dict) -> list[str]:
    """The pictures of the turns whose results the call records group otherwise (``grouped_turns``): each of those records sent, byte
    for byte and in order, the pictures of the results it holds; a record the request's last turn only begins, its first ones."""
    held: dict[int, list] = {}
    for turn, owners in grouped.items():
        message = users[turn - 1] if isinstance(users[turn - 1], Mapping) else {}
        blocks = [block for block in (message.get("content") or []) if isinstance(block, Mapping) and block.get("type") == "tool_result"]
        for block, owner in zip(blocks, owners):
            held.setdefault(owner, []).extend(_pictures_of(block))
    problems = []
    for owner, pictures in sorted(held.items()):
        sent = call_pictures[owner] if owner < len(call_pictures) else None
        if sent is None:
            problems.append(f"call {owner + 1}'s record of the pictures it sent (request.json) is missing or unreadable")
            continue
        begun = owner == len(users) + 1
        if len(pictures) != len(sent) and not (begun and len(pictures) < len(sent)):
            problems.append(f"the tool results call {owner + 1} holds (grouped otherwise) hold {len(pictures)} picture(s), "
                            f"it sent {len(sent)}")
            continue
        problems += _same_pictures(pictures, sent[:len(pictures)], files, f"the tool results call {owner + 1} holds", f"call {owner + 1}")
    return problems


def _same_pictures(pictures: list, sent: list, files: dict, whose: str, call: str) -> list[str]:
    """Whether each picture is, byte for byte, the file of the same place in ``sent`` (a call record's ``sent_image_paths``)."""
    problems = []
    for number, (picture, path) in enumerate(zip(pictures, sent), 1):
        source = picture.get("source") if isinstance(picture.get("source"), Mapping) else {}
        try:
            data = base64.b64decode(source.get("data") or "", validate=True)
        except (binascii.Error, ValueError, TypeError):
            data = None
        if path not in files:
            try:
                files[path] = Path(path).read_bytes()
            except (OSError, TypeError, ValueError):
                files[path] = None
        if data is None or files[path] is None or data != files[path]:
            problems.append(f"picture {number} of {whose} is not, byte for byte, the file {call} sent")
        elif source.get("media_type") != _media_type(files[path]):
            problems.append(f"picture {number} of {whose} is labelled {_said(source.get('media_type'), 30)}, "
                            f"not its file's kind ({_media_type(files[path])})")
    return problems


def _paid_context(row: Mapping, attachment: Mapping) -> str | None:
    """The address of a paid login's session context row in exactly its form (its fields ``PAID_CONTEXT_ROW``, its context userEmail
    alone, ``PAID_EMAIL_LINE`` with that address, rendered once for the user role as ``PAID_CONTEXT``); None for any other form."""
    context, rendered = attachment.get("context"), row.get("rendered")
    if set(attachment) != PAID_CONTEXT_ROW or not isinstance(context, Mapping) or set(context) != {"userEmail"}:
        return None
    if row.get("renderedRole") != "user" or not (isinstance(rendered, list) and len(rendered) == 1 and isinstance(rendered[0], Mapping)
                                                 and set(rendered[0]) == {"content"}):
        return None
    address = paid_context_address(rendered[0]["content"])
    return address if address is not None and context.get("userEmail") == PAID_EMAIL_LINE.format(email=address) else None


def _paid_first_turn(body: Mapping[str, Any], addresses: set) -> tuple[dict, list[str]]:
    """A paid session's request with its first user turn in the free form: the turn [the session context, the opening], each a text
    block, the context exactly ``PAID_CONTEXT`` with the session's one address and the line end the client adds, put as the opening
    alone, which every rule after it judges as a free session's; a first turn of the free form (a string) is left as it is."""
    messages = body.get("messages") if isinstance(body.get("messages"), list) else []
    first = messages[0] if messages and isinstance(messages[0], Mapping) else {}
    content = first.get("content")
    if not isinstance(content, list):
        return dict(body), []
    blocks = len(content) == 2 and all(isinstance(block, Mapping) and set(block) == {"type", "text"} and block.get("type") == "text"
                                       and isinstance(block.get("text"), str) for block in content)
    said = content[0]["text"] if blocks else None
    address = paid_context_address(said[:-1]) if said is not None and said.endswith("\n") else None
    if set(first) != {"role", "content"} or first.get("role") != "user" or address is None or addresses != {address}:
        return dict(body), ["a first user turn that is not the paid login's session context and the opening, each in its form"]
    return {**body, "messages": [{"role": "user", "content": content[1]["text"]}, *messages[1:]]}, []


def _turns(body: Mapping[str, Any]) -> int:
    """How many user turns a request sends after its first message (its turns of tool results)."""
    messages = body.get("messages") if isinstance(body.get("messages"), list) else []
    return sum(1 for message in messages[1:] if isinstance(message, Mapping) and message.get("role") == "user")


def _numbers(found: list[int]) -> str:
    """1, 2, 3, 5 as "requests 1-3, 5"; one as "request 4"."""
    found = sorted(set(found))
    spans, start = [], None
    for index, number in enumerate(found):
        if start is None:
            start = number
        if index + 1 == len(found) or found[index + 1] != number + 1:
            spans.append(str(start) if start == number else f"{start}-{number}")
            start = None
    return ("request " if len(found) == 1 else "requests ") + ", ".join(spans)


def record(session_file: Path | None, *, call_prompts: list[str] | None, model: str, work: str, effort: str | None,
           budget_usd: float | None, tools_offered: list | None = None, call_pictures: list | None = None) -> dict:
    """What the CLI added on one session, from its session file (``~/.claude/projects/<folder>/<session>.jsonl``, which the trip keeps
    under ``mip/cli_session/``), and its verdict against the closed list. The verdict is about what the model was sent.

    Recorded: the client's versions; its ``system`` additions (the session file holds the system without the billing header:
    ``billing_header`` says so); the messages it added, as recorded less their ``cache_control`` (each distinct ``api-request-blob``
    that is not a reply: the environment message, each budget message and, on a subscription login, the first user turn); the count of
    its picture lines in the last request; the settings it sent (``params``, each distinct one once); the number of its requests, of the
    ones verified by their digest (``requests_verified``, "N of M"), of its retry notices (``retries``) and of the requests that send
    the one before again (``retried_requests``); the row and attachment kinds seen. mip_nav's own words are not copied: the briefing is
    named by its sha256 and whether it is the one the trip handed over, the tools by their names.

    Judged (``verdict`` ``pinned`` when every item holds, else ``unpinned`` with each reason in ``reasons``, an email address masked; a
    reason of some requests names them): every line is JSON; the client's version is ``CAPTURED_ON``, whole; every row is of a kind and
    a form listed (``SILENT_ROWS``, ``SILENT_SYSTEM``, ``ATTACHMENTS``, the user, assistant and request rows), a rendered session
    context (on a subscription login, the account's email) unpinning; every assistant message is the model's reply (``model_replies``),
    names in its ``requestRef`` a request of the session, one message per request (``_replies_by_request``), and no reply's server-side
    edits (``SERVER_EDITS``) are set; a queued prompt is the opening; the prompt snapshot is the pinned client's (``PROMPT_SNAPSHOT``);
    every shape row is one a request names; every user row and added message before the session's last request is one a request
    sends (``_unsent_rows``: only a row after the last request, a turn recorded as the trip ended, is left unjudged, since no request
    could send it); then each request, rebuilt whole (``requests``: what ends its judgement, named; its base the request before it;
    its ``requestDigest`` and ``shapeHash``), its settings exactly ``expected_params`` (a key more is named: it would be merged into
    what the request sends), no ``cache_control`` written in it but through ``cacheControl``, the assistant message its tail sends the
    reply to the request it continues (whose rows' ``requestRef`` names its base), and, in the wire's form (``as_wire`` of exactly the
    object the digest covers, with ``BILLING_STAND_IN`` where the billing header is), judged by ``request_problems`` (form and place,
    words against ``call_prompts``, ``tools_offered`` and the model's replies, the settings and the betas, the environment message of
    ``model``, ``work``, ``effort`` and ``budget_usd``, the budget messages, no text of the client's in a user turn); its
    ``querySource`` ``QUERY_SOURCE``; its ``cacheControl`` the pinned marks (``cache_control_marks``); the budget it tells (the
    environment message's paragraph on the first request, its last message on a later one) the amounts of the ``budget_usd``
    attachment the client wrote before it; and each picture, byte for byte and by its ``media_type``, the file the call record names
    (``call_pictures``, ``trip_pictures``, which the trip passes; a caller that gives none, None, has them not judged, which is a
    reason, and the record says ``pictures_judged`` false). A session whose first request sends the paid login's betas is judged by the
    paid login's forms instead (``paid_login``, ``PAID_LOGIN_PINNED``: the betas, the cache marks, the session-owner row's ``via``,
    the prompt snapshot, and its session context, rendered in the first user turn before the opening, exactly ``PAID_CONTEXT`` with
    one address, which the record holds masked); the record says ``login``. The cut-off: the session's last request, which no reply
    follows, may send one turn of tool results more than the call records hold (the turn that ended the trip, a simulator's end or a
    cap, already sent when the trip stopped the CLI; round 1 holds 156 such sessions of 710); its form is judged as any turn's, its
    words cannot be (``last_request_unanswered``). Turns grouped otherwise: when the model asks for several tools at once, the CLI
    sends their results in one turn but MIP's recorder may hold the first in one call's prompt and the rest at the head of the next
    call's (round 1: 9 of 710 paid sessions); such a turn is judged against the call records it spans (``grouped_turns``: each record
    a run of whole results in order, every text exact, each record's pictures those of the results it holds), and the record names its
    turns (``turns_grouped_otherwise``). The CLI's own refusal of a tool it does not offer (``UNKNOWN_TOOL_REFUSAL``, word for word,
    with its row's ``REFUSAL_ROW_FIELDS``; round 1: one session, the model asked for ``Bash``) is judged as listed, and the record counts
    it (``unknown_tool_refusals``). ``missing``: no session file. It never raises on the file's content
    (``session_rows``); what it cannot see (the billing header, the bytes sent) only tests/test_wire.py sees: a digest shows the
    rebuild is the request the client hashed from its rows, not the bytes it sent, and anyone who edits the rows can recompute it."""
    if session_file is None or not Path(session_file).is_file():
        return missing("no session file of the CLI's was there")
    rows, bad = session_rows(Path(session_file))
    reasons: list[str] = []
    if bad:
        reasons.append(f"{bad} line(s) of the session file are not JSON objects")
    paid = paid_login(rows)             # judged by the paid login's forms (PAID_BETAS); its session context's one address
    addresses: set = set()

    def text(value: Any) -> str | None:
        return value if isinstance(value, str) else None

    def mapping(value: Any) -> Mapping:
        return value if isinstance(value, Mapping) else {}

    def listing(value: Any) -> list:
        return value if isinstance(value, list) else []

    prompts = [p for p in (call_prompts or []) if isinstance(p, str)]
    kinds = sorted({str(row.get("type")) + (f":{row.get('subtype')}" if row.get("type") == "system" else "") for row in rows})
    attachments = sorted({str(mapping(row.get("attachment")).get("type")) for row in rows if row.get("type") == "attachment"})
    retries, refusals = 0, 0
    for row in rows:
        kind, fields = row.get("type"), set(row)
        for key, value in ROW_VALUES.get(kind, {}).items():
            if key in row and row[key] != value:
                reasons.append(f"a {kind!r} row whose {key} is {_said(row[key])}, not {value!r}, the value the list was read with")
        if kind in SILENT_ROWS:
            added = PAID_ROW_FIELDS.get(kind, {}) if paid else {}
            if not fields <= SILENT_ROWS[kind] | set(added):
                reasons.append(f"a {kind!r} row with fields on no list: {sorted(fields - SILENT_ROWS[kind] - set(added))}")
            for key, value in added.items():
                if key in row and row[key] != value:
                    reasons.append(f"a {kind!r} row whose {key} is {_said(row[key])}, not {value!r}, the paid login's")
        elif kind == "system":
            form = SILENT_SYSTEM.get(row.get("subtype"))
            if form is None or not fields <= form[0] or any(row.get(k) != v for k, v in form[1].items()):
                reasons.append(f"a 'system' row of subtype {row.get('subtype')!r} on no list: {_said({k: row.get(k) for k in ('subtype', 'source', 'level')})}")
            else:
                retries += 1
        elif kind == "attachment":
            attachment = mapping(row.get("attachment"))
            form = ATTACHMENTS.get(attachment.get("type"))
            if form is None:
                reasons.append(f"an attachment of kind {attachment.get('type')!r} on no list")
                continue
            if not fields <= ATTACHMENT_ROW or not set(attachment) <= form[0]:
                reasons.append(f"an attachment {attachment.get('type')!r} with fields on no list")
            rendered = "rendered" in row
            if paid and attachment.get("type") == "session_context" and (address := _paid_context(row, attachment)) is not None:
                addresses.add(address)          # the paid login's one text (PAID_CONTEXT), its address the hole
            elif attachment.get("type") == "session_context" and (rendered or mapping(attachment.get("context"))):
                reasons.append("the client tells the model a context of its own (session_context: "
                               f"{sorted(mapping(attachment.get('context')))}): on a subscription login, the account's email")
            elif form[1] is False and rendered:
                reasons.append(f"an attachment {attachment.get('type')!r} rendered as text, which it is not on the list")
        elif kind == "user":
            content = mapping(row.get("message")).get("content")
            refusal = isinstance(content, list) and len(content) == 1 and is_refusal(content[0])
            allowed = USER_ROW | (set(REFUSAL_ROW_FIELDS) if refusal else set())
            if not fields <= allowed:
                reasons.append(f"a user row with fields on no list: {sorted(fields - allowed)}")
            for key, value in (REFUSAL_ROW_FIELDS.items() if refusal else ()):
                if key in row and row[key] != value:
                    reasons.append(f"a user row of the CLI's refusal whose {key} is {_said(row[key])}, not {value!r}")
            refusals += refusal
        elif kind == "assistant":
            if not fields <= ASSISTANT_ROW:
                reasons.append(f"an assistant row with fields on no list: {sorted(fields - ASSISTANT_ROW)}")
            for edit in SERVER_EDITS:
                if mapping(row.get("message")).get(edit) not in (None, [], {}):
                    reasons.append(f"a reply whose {edit} is set (the server changed what the model read): "
                                   f"{_said(mapping(row.get('message')).get(edit))}")
        elif kind in REQUEST_ROWS:
            if not fields <= REQUEST_ROWS[kind]:
                reasons.append(f"a {kind!r} row with fields on no list: {sorted(fields - REQUEST_ROWS[kind])}")
        else:
            reasons.append(f"a session row of kind {kind!r} on no list")
    if len(addresses) > 1:
        reasons.append(f"a session context that names {len(addresses)} addresses, not the one of the paid login's")
    versions = sorted({str(row["version"]) for row in rows if row.get("version") is not None})
    if not versions or not all(same_version(v, CAPTURED_ON) for v in versions):
        reasons.append(f"the client's version is {versions or 'not stated'}, not {CAPTURED_ON}, the one the list was read on")
    opening = next((text(mapping(row.get("message")).get("content")) for row in rows if row.get("type") == "user"), None)
    if any(row.get("type") == "queue-operation" and row.get("content") not in (None, opening) for row in rows):
        reasons.append("a queued prompt that is not the opening")
    replies, found = model_replies(rows, model)
    reasons += found
    if call_prompts is None:
        reasons.append("no call records were given: the user rows' words are not judged")
    if tools_offered is None:
        reasons.append("no tools offered were given: the tools are not judged")
    if call_pictures is None:
        reasons.append("no call pictures were given: the pictures are not judged")
    # what the record lists (no judgement): the system, the tools, the added messages, the settings
    system, tools, messages, params = [], [], [], []
    for row in rows:
        kind = row.get("type")
        if kind == "api-request-shape":
            shape = mapping(row.get("shape"))
            for block in listing(shape.get("system")):
                said = text(mapping(block).get("text"))
                if said == PREAMBLE:
                    entry = {"what": "preamble", "text": said}
                else:
                    entry = {"what": "briefing", "sha256": None if said is None else _sha256(said),
                             "is_the_briefing": None if not prompts or opening is None or said is None
                             else prompts[0] == f"{said}\n\n{opening}"}
                if entry not in system:
                    system.append(entry)
            names = [text(mapping(tool).get("name")) for tool in listing(shape.get("tools"))]
            if names not in tools:
                tools.append(names)
        elif kind == "api-request-blob":
            message = row.get("message")
            if mapping(message).get("role") != "assistant" and message not in messages:
                messages.append(message)
        elif kind == "api-request" and row.get("params") not in params:
            params.append(row.get("params"))
    # the prompt snapshot: the pinned client's settings, and its system prompt the requests' briefing
    briefings = {json.dumps([mapping(b).get("text") for b in listing(mapping(row.get("shape")).get("system"))][1:])
                 for row in rows if row.get("type") == "api-request-shape"}
    for row in rows:
        snapshot = mapping(row.get("attachment")) if row.get("type") == "attachment" else {}
        if snapshot.get("type") != "prompt_snapshot":
            continue
        pinned_snapshot = {**PROMPT_SNAPSHOT, **(PAID_SNAPSHOT if paid else {})}
        off = sorted(k for k, v in pinned_snapshot.items() if k in snapshot and snapshot[k] != v)
        if "systemPrompt" in snapshot and json.dumps(snapshot["systemPrompt"]) not in briefings:
            off.append("systemPrompt")
        if off:
            reasons.append(f"the client's prompt snapshot is not the pinned client's: {off}")
    # every request, rebuilt whole and judged in the wire's form
    rebuilt = requests(rows)
    named_shapes = {row.get("shapeHash") for row in rows if row.get("type") == "api-request"}
    if any(row.get("type") == "api-request-shape" and row.get("shapeHash") not in named_shapes for row in rows):
        reasons.append("a request shape that no request names")
    if misnamed_blobs(rows):
        reasons.append("an added message (api-request-blob) whose hash is not its message's")
    if not rebuilt:
        reasons.append("the session holds no request to the model")
    by_request: dict[str, list[int]] = {}

    def problem(what: str, number: int) -> None:
        by_request.setdefault(what, []).append(number)
    budgets = [(at, mapping(row.get("attachment"))) for at, row in enumerate(rows)
               if row.get("type") == "attachment" and mapping(row.get("attachment")).get("type") == "budget_usd"]
    replies_to, found = _replies_by_request(rows)
    reasons += found
    last_made = next((made for made in reversed(rebuilt) if made.request is not None), None)
    unanswered_last = last_made is not None and last_made is rebuilt[-1] and not replies_to.get(rows[last_made.at].get("id")) \
        and not any(row.get("type") == "assistant" for row in rows[last_made.at:])
    for at, what in _unsent_rows(rows, rebuilt):
        reasons.append(f"a {what} that no request sends, before the session's last request (row {at + 1})")
    files: dict = {}
    judged_turns: dict = {}
    pictures, retried, grouped_last = 0, 0, []
    for made in rebuilt:
        for what in made.problems + made.digest_problems + made.place_problems:
            problem(what, made.number)
        if made.request is None:
            continue
        retried += made.retry_of is not None
        row, request = rows[made.at], made.request
        expected_settings = expected_params(model, effort, paid=paid)
        if request["params"] != expected_settings:      # whole: a key more would be merged into what the request sends
            extra = sorted(set(request["params"]) - set(expected_settings))
            problem("the settings the client sent are not the pinned ones"
                    + (f": keys on no list {extra}" if extra else ""), made.number)
        for where in _inline_marks(request):
            problem(f"a cache mark written in the request itself, not through cacheControl: {where}", made.number)
        expected_replies = replies_to.get(row.get("base"), []) if row.get("base") is not None else []
        tail_replies = [message for message in request["messages"][row["keep"]:] if mapping(message).get("role") == "assistant"]
        if tail_replies != expected_replies:
            problem("a request whose tail sends other than the model's reply to the request it continues "
                    "(the reply whose rows' requestRef names its base), in its place", made.number)
        if row.get("querySource") != QUERY_SOURCE:
            problem(f"a request whose querySource is {_said(row.get('querySource'), 40)}, not {QUERY_SOURCE!r}", made.number)
        marks, pinned = listing(request["cacheControl"]), cache_control_marks(listing(request["messages"]), paid=paid)
        if marks != pinned:
            places = [mapping(mark).get("path") for mark in marks] == [mark["path"] for mark in pinned]
            values = sorted({json.dumps(mapping(mark).get("value"), sort_keys=True) for mark in marks}
                            - {json.dumps(PAID_CACHE_CONTROL if paid else CACHE_CONTROL, sort_keys=True)})
            problem("a request whose cache marks (cacheControl) are not the pinned ones: "
                    + ("; ".join([*([] if places else ["on other blocks"]), *([f"values {values}"] if values else [])]) or "another form"),
                    made.number)
        try:
            # the object the digest covers ({**shape, "messages": ..., **params}, cacheControl applied), in the wire's form: what
            # every rule below judges, the budget told and the pictures included
            body = as_wire(request)
        except ValueError:
            continue                # named by requests()
        if paid:
            body, found = _paid_first_turn(body, addresses)
            for what in found:
                problem(what, made.number)
        judged = {**body, "system": [{"type": "text", "text": BILLING_STAND_IN}, *body["system"]]}
        cut_off = made is last_made and unanswered_last and _turns(body) == len(prompts)
        for what in request_problems(judged, model=model, work=work, call_prompts=prompts, tools_offered=tools_offered,
                                     replies=replies, effort=effort, budget_usd=budget_usd, betas=request["params"].get("betas"),
                                     paid=paid):
            if cut_off and what == f"the tool results of turn {len(prompts)} were sent and no call records them":
                continue            # the turn that ended the trip, sent as it ended and never answered (the docstring's cut-off)
            problem(what, made.number)
        sent = body["messages"] if isinstance(body.get("messages"), list) else []
        told = _text_of(mapping(sent[1]).get("content")) if made.number == 1 and len(sent) > 1 else \
            _text_of(mapping(sent[-1]).get("content")) if sent and mapping(sent[-1]).get("role") == "system" else None
        amounts = BUDGET.search(told) if isinstance(told, str) else None
        if amounts is not None:
            attachment = next((a for at, a in reversed(budgets) if at < made.at), None)
            try:
                same = attachment is not None and all(_amount(amounts[k]) == float(attachment.get(f)) for k, f in (
                    ("spent", "used"), ("total", "total"), ("left", "remaining")))
            except (TypeError, ValueError):
                same = False
            if not same:
                problem("a budget the client told the model that is not its own budget_usd attachment's amounts", made.number)
        users = [message for message in sent[1:] if mapping(message).get("role") == "user"]
        grouped = grouped_turns([result_texts(message) for message in users], prompts)
        if made is last_made:
            grouped_last = sorted(grouped)
        if call_pictures is not None:
            # every turn of every request (what it sends, not what its tail adds), each distinct turn judged once; the turns whose
            # results the call records group otherwise, by the records they span
            for turn, message in enumerate(users, 1):
                if turn in grouped:
                    continue
                key = (turn, _message_hash(message))
                if key not in judged_turns:
                    judged_turns[key] = _picture_problems(mapping(message), turn, call_pictures, files)
                for what in judged_turns[key]:
                    problem(what, made.number)
            for what in _grouped_picture_problems(users, grouped, call_pictures, files) if grouped else []:
                problem(what, made.number)
    last = next((made.request for made in reversed(rebuilt) if made.request is not None), None)
    if last is not None:
        pictures = sum(1 for message in last["messages"] if mapping(message).get("role") == "user"
                       for block in listing(mapping(message).get("content")) for piece in listing(mapping(block).get("content"))
                       if PICTURE_LINE.fullmatch(text(mapping(piece).get("text")) or ""))
    reasons += [f"{what} ({_numbers(numbers)})" for what, numbers in by_request.items()]
    verified = sum(made.verified for made in rebuilt)
    return {"schema": RECORD_SCHEMA, "captured_on": CAPTURED_ON, "found": True, "session_file": Path(session_file).name,
            "client_versions": versions, "system": system,
            "billing_header": "not in the session file: its shape is pinned on the wire (client_text.BILLING_HEADER)",
            "tools": tools, "messages": [_masked(m) for m in messages], "picture_lines": pictures, "params": params,
            "requests": len(rebuilt), "requests_verified": f"{verified} of {len(rebuilt)}", "retries": retries,
            "retried_requests": retried, "pictures_judged": call_pictures is not None,
            "row_kinds": kinds, "attachment_kinds": attachments, "login": "paid" if paid else "free",
            "last_request_unanswered": unanswered_last, "turns_grouped_otherwise": grouped_last,
            "unknown_tool_refusals": refusals,
            "verdict": CLIENT_TEXT_UNPINNED if reasons else CLIENT_TEXT_PINNED, "reasons": sorted(set(reasons))}


def _amount(text: str) -> float:
    return float(text)


def _masked(message: Any) -> Any:
    """A message for the record, any email address in its texts masked (the record is the run's, read by others)."""
    return json.loads(EMAIL.sub("<an email address>", json.dumps(message)))


# -- the CLI's own body log (OTEL_LOG_RAW_API_BODIES=file:<dir>): what a paid request would show -------------------------------------------
# What the body log differs from the wire by, measured on free trips (tests/test_wire.py): the request object before it is sent, with the
# betas in the body (the wire carries them in the anthropic-beta header) and an assistant turn's thinking text replaced by this.
BODY_LOG_REDACTED = "<REDACTED>"


def from_body_log(logged: Mapping[str, Any]) -> tuple[dict, list[str]]:
    """A body-log request as the wire would carry it, and what in it differs other than as documented: its ``betas`` taken out (they must
    be ``BETAS``); a thinking block's text, ``BODY_LOG_REDACTED``, is left for ``words_problems`` to hold."""
    problems = []
    body = dict(logged)
    betas = body.pop("betas", None)
    if betas != list(BETAS):
        problems.append(f"the body log's betas {betas!r} are not the pinned ones")
    return body, problems


def trip_tools(trip: Path) -> list | None:
    """The tools a trip's first call was offered (its ``navigator/calls/0001/tools.json``), None when not recorded."""
    path = Path(trip) / "navigator" / "calls" / "0001" / "tools.json"
    try:
        offered = json.loads(path.read_text(encoding="utf-8")).get("tools_offered")
    except (OSError, ValueError, AttributeError):
        return None
    return offered if isinstance(offered, list) else None


def trip_words(trip: Path, model: str) -> dict:
    """What ``words_problems`` holds a body against, from a trip's own records: each call's ``prompt.txt``, the tools its first call was
    offered (``tools.json``), and the model's replies its kept session file holds (``model_replies``: only messages of ``model``)."""
    trip = Path(trip)
    calls = sorted((trip / "navigator" / "calls").glob("[0-9][0-9][0-9][0-9]"))
    prompts = [(folder / "prompt.txt").read_text(encoding="utf-8") for folder in calls if (folder / "prompt.txt").is_file()]
    offered = None
    if calls and (calls[0] / "tools.json").is_file():
        offered = json.loads((calls[0] / "tools.json").read_text(encoding="utf-8")).get("tools_offered")
    replies = []
    for kept in sorted((trip / "mip" / "cli_session").glob("*/*.jsonl")):
        rows, _ = session_rows(kept)
        replies += model_replies(rows, model)[0]
    return {"call_prompts": prompts, "tools_offered": offered, "replies": replies}


def check_body_log(folder: Path, *, trip: Path, model: str, work: str) -> list[str]:
    """What, in a folder the CLI wrote with ``OTEL_LOG_RAW_API_BODIES=file:<folder>`` on the trip whose records are ``trip``, is not on
    the closed list or not the trip's words, one line each: every request file its ``index.jsonl`` names, through ``from_body_log`` and
    ``request_problems`` (form and place, word for word against the trip's call records and its session's replies, the settings, the
    client's messages; the run's effort and budget unstated, so only their form). [] only
    when every request is mip_nav's words, the model's replies and the client's pinned additions."""
    folder = Path(folder)
    index = folder / "index.jsonl"
    if not index.is_file():
        return [f"{index}: no index.jsonl (is this a body-log folder?)"]
    words = trip_words(trip, model)
    if not words["call_prompts"]:
        return [f"{trip}: no call records (is this the trip the body log was written on?)"]
    problems: list[str] = []
    rows, bad = session_rows(index)
    if bad:
        problems.append(f"{index}: {bad} line(s) that are not JSON objects")
    for row in rows:
        name = row.get("request_file")
        if not isinstance(name, str):
            continue
        try:
            logged = json.loads((folder / Path(name).name).read_bytes().decode("utf-8", errors="replace"))
        except (OSError, ValueError) as exc:
            problems.append(f"{name}: unreadable ({type(exc).__name__})")
            continue
        body, differences = from_body_log(logged) if isinstance(logged, Mapping) else ({}, ["not a JSON object"])
        problems += [f"{name}: {line}" for line in differences]
        problems += [f"{name}: {line}" for line in request_problems(body, model=model, work=work, **words, redacted=True)]
    return problems
