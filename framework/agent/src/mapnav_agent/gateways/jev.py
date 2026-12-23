"""Jev on TypeSafe's System One API as a frontier-model backend: Table 1's labelled sixth row (owner decision O79).

Jev answers typed questions about a state. It writes no text and its API keeps no session, so a Jev row differs from the
others in what this gateway has to do, and in nothing a harness does:

- it holds the session: every call sends all of it as the request's ``state``, oldest first, a text as a string and a
  picture as its reference (the request's ``assets``); an answered call adds ``REPLY_WORDS`` and its tool call, and a
  failed call adds nothing;
- it asks three questions at once (``QUESTIONS``) and writes their answers as the tool call another model writes itself
  (``tool_call``), so a harness reads the reply as it reads any reply. The moves come from fixed lists and no reasoning
  text exists. A role offered other tools than ``JEV_TOOLS`` is refused before anything is sent;
- it sends a picture the API takes: JPEG or PNG, each side from 280 to 1568 px. A larger one goes as a scaled copy, kept
  under the trip's ``SENT_DIR``, and a side under 280 px is refused (the API refuses such pictures, it does not resize
  them).

Its key is read from the environment (``decisions.PROVIDERS``, the runner's ``decision_keys``, as an API role's) and
never reaches a record or an error. It takes no effort, and runs only ``JEV_MODELS``, never an alias that moves.

Each call's ``jev_request.json`` records what the call sent beyond ``prompt.txt``: the headers but the key, the
questions, the size of the request, the items and pictures the call added, and the hash of the whole state.
``stdout.txt`` holds the reply with its probabilities. The record's ``client`` carries the question words' hash, the
identity of the words every other backend's client version stands for (``QUESTIONS_VERSION``).

Source of every limit and word about the API: TypeSafe's documentation (docs.typesafe.ai, /system-one, /choice, /images,
read 1 Nov 2026), whose /images page calls pictures "Dreamer-ready" and says the format and the limits can change
between releases.
"""
from __future__ import annotations

import base64
import hashlib
import http.client
import json
import os
from pathlib import Path
import socket
from urllib.error import URLError
import uuid

from mapnav_toolkit.decisions import (PROVIDERS, DecisionClient, DecisionFormatError, DecisionHTTPError, bearer_headers,
                                      checked_distribution, redacted, reply_usage)
from mapnav_toolkit.records import write_json
from mapnav_toolkit.runtime import ContractError, finite
from ..seats.prices import prices_for
from .base import (CALL_DIR_DIGITS, IMAGE_BOUND_KIND, GatewayError, Invocation, Part, SessionGateway, provider_error,
                   provider_failure_kind)

JEV_MODELS = ("jev-1.14.0",)              # the row's model, pinned: a run on an alias could change model between calls
JEV_TOOLS = ("observe", "step")           # the tools ``tool_call`` writes: a role offered others cannot run on Jev
# TypeSafe's list price ($42 per billion input tokens, output free; a picture's tokens are not published): its row in the
# framework's price table (``mapnav_agent.seats.prices``).
JEV_PRICES_USD_PER_MTOK = prices_for(JEV_MODELS[0], "jev")
IMAGES_HEADER = "TypeSafe-Danger-Zone-Images"          # required with an image asset
LONG_CONTEXT_HEADER = "TypeSafe-Danger-Zone-Long-Context"   # on every call: a session passes the default 64K soon, and
                                                            # one mode keeps all of a trip's calls alike
MAX_REQUEST_BYTES = 32 * 1024 * 1024      # a request's JSON with its base64
MAX_IMAGE_FILE_BYTES = 16 * 1024 * 1024
MIN_SIDE_PX, MAX_SIDE_PX = 280, 1568      # each side (their products are the API's total-pixel limits)
# Raw picture bytes one session may hold: every call resends the session's pictures, base64 adds a third and a request
# is capped at 32 MiB, so 18 MB raw is about 24 MB in the request, with room for the text.
JEV_MAX_SESSION_IMAGE_BYTES = 18_000_000
SENT_DIR = "jev_sent"                     # under the trip's folder: the scaled copies a call sent
REQUEST_FILE = "jev_request.json"
PICTURE_FORMATS = {"JPEG": "jpg", "PNG": "png"}

# The model-facing words of this backend (MAINTAINING.md 9.1, 9.3: owner decision O79; a test pins them byte for byte).
REPLY_WORDS = "Your reply: "              # before a tool call, in the session the next call sends
ARRIVAL_WORDS = "chosen from the options"  # a declared arrival's evidence: Jev has no words of its own to give
TURN_OPTIONS = (-180, -150, -120, -90, -60, -45, -30, -20, -15, -10, -5, 0,
                5, 10, 15, 20, 30, 45, 60, 90, 120, 150, 180)
WALK_OPTIONS = (0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20)
QUESTIONS = {
    "action": {"type": "choice",
               "instructions": "The state is your whole session so far, oldest first. You reply by answering these "
                               "questions, not by writing JSON: your answers become your one tool call. Which tool "
                               "call do you make now?",
               "criteria": {"observe_world": 'observe("world")',
                            "observe_map": 'observe("map")',
                            "step": 'step(actions): turn by your answer to "turn", then walk by your answer to "walk"',
                            "declare_arrival": "step(actions) with declare_arrival: permanently end the episode, "
                                               "declaring you have reached the destination"}},
    "turn": {"type": "choice",
             "instructions": "If you step now: how many degrees do you turn first? Positive turns right, negative "
                             "turns left, 0 does not turn.",
             "criteria": {str(degrees): None for degrees in TURN_OPTIONS}},
    "walk": {"type": "choice",
             "instructions": "If you step now: how many meters do you then walk straight ahead? 0 does not walk.",
             "criteria": {str(metres): None for metres in WALK_OPTIONS}}}
QUESTIONS_SHA256 = hashlib.sha256(json.dumps(QUESTIONS, sort_keys=True, ensure_ascii=True).encode("utf-8")).hexdigest()
QUESTIONS_VERSION = f"questions-{QUESTIONS_SHA256[:12]}"


def read_answers(reply) -> dict:
    """{question: the choice its answer states} of a reply; ContractError unless every question's answer is a choice of
    its options with a distribution over all of them and a confidence in [0, 1]."""
    answers = reply.get("answers") if isinstance(reply, dict) else None
    if not isinstance(answers, dict):
        raise ContractError("a Jev reply holds its answers in an object")
    chosen = {}
    for name, question in QUESTIONS.items():
        answer = answers.get(name)
        if not isinstance(answer, dict) or answer.get("type") != "choice":
            raise ContractError(f"Jev's answer to {name!r} is not a choice")
        if not isinstance(answer.get("choice"), str) or answer["choice"] not in question["criteria"]:
            raise ContractError(f"Jev's answer to {name!r} is not one of its options")
        checked_distribution(answer.get("probabilities"), question["criteria"])
        if not 0 <= finite(answer.get("confidence"), "Jev confidence") <= 1:
            raise ContractError("Jev confidence outside [0,1]")
        chosen[name] = answer["choice"]
    return chosen


def tool_call(chosen: dict) -> str:
    """The tool call ``read_answers``' choices make, as the JSON another model writes. A step's turn goes first, as the
    question says, and an action of 0 is left out: a step of 0 and 0 holds no action, which the harness refuses and asks
    again."""
    action = chosen["action"]
    if action == "observe_world":
        return json.dumps({"tool": "observe", "target": "world"})
    if action == "observe_map":
        return json.dumps({"tool": "observe", "target": "map"})
    if action == "declare_arrival":
        return json.dumps({"tool": "step", "actions": [{"declare_arrival": ARRIVAL_WORDS}]})
    turn, walk = int(chosen["turn"]), int(chosen["walk"])
    return json.dumps({"tool": "step", "actions": [*([{"turn": turn}] if turn else []),
                                                   *([{"walk": walk}] if walk else [])]})


def sendable_picture(source: Path, sent_dir: Path) -> tuple[Path, dict]:
    """(the picture to send for ``source``, its shape {format, width, height, from}): itself when the API takes it as
    it is, else a scaled JPEG copy under ``sent_dir`` (written once, named by the picture's hash); ValueError, before
    anything is sent, for one the API cannot take either way. Every sender of pictures to Jev sends them so: this
    gateway and the tool another model asks (``mapnav_agent.jev_tool``)."""
    from PIL import Image, UnidentifiedImageError
    from ..pictures import scaled_jpeg
    try:
        with Image.open(source) as opened:
            kind, (width, height) = opened.format, opened.size
    except (OSError, UnidentifiedImageError) as exc:
        raise ValueError(f"Jev cannot be sent {source}: {exc}") from None
    if kind not in PICTURE_FORMATS:
        raise ValueError(f"Jev takes JPEG and PNG pictures, not {kind}: {source}")
    scale = min(1.0, MAX_SIDE_PX / max(width, height))
    sent_size = (round(width * scale), round(height * scale))
    if min(sent_size) < MIN_SIDE_PX:
        raise ValueError(f"Jev takes pictures of {MIN_SIDE_PX} px a side or more, and {source} goes as "
                         f"{sent_size[0]} x {sent_size[1]}: refused before anything was sent")
    if scale == 1.0:
        if source.stat().st_size > MAX_IMAGE_FILE_BYTES:
            raise ValueError(f"Jev takes pictures of at most {MAX_IMAGE_FILE_BYTES} bytes: {source}")
        return source, {"format": PICTURE_FORMATS[kind], "width": width, "height": height, "from": None}
    sent = scaled_jpeg(source, sent_size, sent_dir / f"{hashlib.sha256(source.read_bytes()).hexdigest()[:16]}.jpg")
    return sent, {"format": "jpg", "width": sent_size[0], "height": sent_size[1],
                  "from": {"path": str(source), "width": width, "height": height}}


def typesafe_post(client: DecisionClient, body: dict, headers: dict, key: str | None, timeout_s: float) -> tuple:
    """One request to TypeSafe: (the reply, None), or (None, the failure {error, kind[, provider, stderr]}). No failure
    of the request is raised, and none keeps the key in its words. Every caller of Jev posts through it."""
    def failed(error: str, kind: str, **fields) -> tuple:
        return None, {"error": redacted(error, key), "kind": kind, **fields}

    late = f"TypeSafe did not answer within {timeout_s:.0f} s"
    try:
        return client.post(body, bearer_headers(key, headers)), None
    except DecisionHTTPError as exc:
        provider = provider_error(exc.status, origin="typesafe")
        return failed(f"TypeSafe answered HTTP {exc.status}", provider_failure_kind(provider) or "failed",
                      provider=provider, stderr=redacted(exc.detail, key))
    except DecisionFormatError as exc:
        return failed(str(exc), "parse")
    except (TimeoutError, socket.timeout):
        return failed(late, "timeout")
    except URLError as exc:
        if isinstance(exc.reason, (TimeoutError, socket.timeout)):
            return failed(late, "timeout")
        return failed(f"TypeSafe could not be reached: {exc.reason}", "failed")
    except (OSError, http.client.HTTPException) as exc:
        return failed(f"TypeSafe could not be reached: {type(exc).__name__}: {exc}", "failed")


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class JevGateway(SessionGateway):
    backend = "jev"
    provider = "typesafe"
    takes_effort = False
    models = JEV_MODELS
    tools = JEV_TOOLS
    keeps_block_order = True            # the state's items go in the parts' order
    max_session_image_bytes = JEV_MAX_SESSION_IMAGE_BYTES

    def __init__(self, *, model: str, effort: str, trip_dir, transport=None, prices_usd_per_mtok: dict | None = None,
                 **kwargs):
        """``transport(body, headers) -> reply``: the API's stand-in in tests (``DecisionClient``)."""
        api = PROVIDERS[self.provider]
        self._key = os.environ.get(api.key_env)
        if not self._key:
            raise GatewayError(f"the {api.name} key's environment variable {api.key_env} is unset or empty",
                               kind="config")
        super().__init__(model=model, effort=effort, trip_dir=trip_dir,
                         prices_usd_per_mtok=prices_usd_per_mtok or JEV_PRICES_USD_PER_MTOK, **kwargs)
        self.endpoint = api.endpoint
        self._client = DecisionClient(endpoint=api.endpoint, timeout_s=self.timeout_s, transport=transport)
        self._held: list[Part] = []                 # the session so far, oldest first
        self._shapes: dict[Path, dict] = {}         # a picture as sent: its format, size and the file it was made from
        self._pictures: dict[Path, dict] = {}       # a picture as sent: its reference and bytes; its file never changes
        self._recorded: set[str] = set()            # the references a call's record has described

    def client(self) -> dict:
        """No command-line client: its place in the records holds the identity of the question words."""
        return {"argv": None, "output": None, "version": QUESTIONS_VERSION, "error": None}

    def _image(self, path) -> Path:
        """The picture to send for ``path`` (``sendable_picture``); kind ``image``, before anything is sent, for one the
        API cannot take either way."""
        source = super()._image(path)
        try:
            sent, shape = sendable_picture(source, self.trip_dir / SENT_DIR)
        except ValueError as exc:
            raise GatewayError(str(exc), kind="image") from None
        self._shapes[sent] = shape
        return sent

    def _picture(self, path: Path) -> dict:
        """A sent picture's reference (one for a file, however often the session holds it), bytes and record."""
        if path not in self._pictures:
            data = path.read_bytes()
            self._pictures[path] = {"reference": str(uuid.uuid4()),
                                    "data_base64": base64.b64encode(data).decode("ascii"),
                                    "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        return self._pictures[path]

    def _write_request(self, parts: list[Part], state: list[str], headers: dict, body_bytes: int) -> None:
        """This call's ``jev_request.json``: a state's earlier items are in the earlier calls' records, the earlier
        replies in their ``reply.txt``."""
        pictures = {}
        for kind, value in parts:
            reference = self._picture(value)["reference"] if kind == "image" else None
            if reference is not None and reference not in self._recorded:
                pictures[reference] = {"sent": str(value), **self._shapes[value],
                                       **{key: self._picture(value)[key] for key in ("bytes", "sha256")}}
        self._recorded.update(pictures)
        write_json(self.calls_dir / f"{self._calls:0{CALL_DIR_DIGITS}d}" / REQUEST_FILE, {
            "endpoint": self.endpoint, "model": self.model, "headers": headers, "questions": QUESTIONS,
            "questions_sha256": QUESTIONS_SHA256, "body_bytes": body_bytes, "state_items": len(state),
            "state_sha256": _sha256(json.dumps(state, ensure_ascii=True)),
            "new_items": [{"picture": self._picture(value)["reference"]} if kind == "image"
                          else {"text_chars": len(value), "text_sha256": _sha256(value)} for kind, value in parts],
            "new_pictures": pictures}, sort_keys=True, ensure_ascii=True)

    def _post(self, body: dict, headers: dict, argv: list):
        """(the reply, None), or (None, the failed call's Invocation): no failure of the request is raised, and none
        keeps the key in its words (``typesafe_post``)."""
        reply, failure = typesafe_post(self._client, body, headers, self._key, self.timeout_s)
        if failure is None:
            return reply, None
        error, kind = failure.pop("error"), failure.pop("kind")
        return None, Invocation(None, None, argv=argv, error=error, error_kind=kind, **failure)

    def _invoke(self, parts: list[Part], resume_id: str | None) -> Invocation:
        """One request holding the whole session and this call's ``parts``. A new session has no earlier items (a first
        call, or one after ``rollover``). The session grows only by an answered call."""
        session_id = resume_id or str(uuid.uuid4())
        sent = (list(self._held) if resume_id else []) + list(parts)
        state = [self._picture(value)["reference"] if kind == "image" else value for kind, value in sent]
        assets = {self._picture(value)["reference"]: {"type": "image", "format": self._shapes[value]["format"],
                                                      "data_base64": self._picture(value)["data_base64"]}
                  for kind, value in sent if kind == "image"}
        body = {"model": self.model, "state": state, "questions": QUESTIONS, **({"assets": assets} if assets else {})}
        headers = {LONG_CONTEXT_HEADER: "true", **({IMAGES_HEADER: "true"} if assets else {})}
        body_bytes = len(json.dumps(body, allow_nan=False, ensure_ascii=False).encode("utf-8"))
        self._write_request(parts, state, headers, body_bytes)
        argv = ["POST", self.endpoint]
        if body_bytes > MAX_REQUEST_BYTES:
            return Invocation(None, None, argv=argv, error_kind=IMAGE_BOUND_KIND,
                              error=f"a request of {body_bytes} bytes is past TypeSafe's {MAX_REQUEST_BYTES}")
        reply, failure = self._post(body, headers, argv)
        if failure is not None:
            return failure
        stdout = json.dumps(redacted(reply, self._key), ensure_ascii=False)
        try:
            usage = reply_usage(reply) if isinstance(reply, dict) else {}
        except ContractError as exc:
            return Invocation(None, None, argv=argv, stdout=stdout, error=str(exc), error_kind="parse")
        tokens = {"input_tokens": usage.get("input_tokens"), "cache_read_tokens": None, "cache_write_tokens": None,
                  "output_tokens": usage.get("output_tokens"), "reasoning_tokens": None}
        try:
            if usage.get("input_tokens") is None or usage.get("output_tokens") is None:
                raise ContractError("a Jev reply states its tokens: the caps and the comparison read them")
            raw_text = tool_call(read_answers(reply))
        except ContractError as exc:
            return Invocation(None, None, tokens=tokens, argv=argv, stdout=stdout, error=str(exc), error_kind="parse")
        self._held = sent + [("text", REPLY_WORDS + raw_text)]
        reported = reply.get("model")
        return Invocation(raw_text, session_id, tokens=tokens, argv=argv, stdout=stdout,
                          model_reported=reported if isinstance(reported, str) else None)
