"""Jev as a tool another model asks (owner decision O85; mx, 2 Nov: "observe("jev", {question, options}) ok", and of its
words, "the prompts you showed to me, yes"): one choice question, the asker's own options, about a state of texts and
pictures, in one request that keeps no session.

A harness serves it behind one of its tools (mip_nav: inside observe's parentheses, observe("jev", {"question": ...,
"options": [...]})). The asker's question goes word for word as the request's one choice question (``QUESTION``), its
options as the question's criteria, numbered in the asker's order, each with the asker's words. The state holds what the
harness gives it: ``LOOK_WORDS`` before the last look's pictures and ``MAP_WORDS`` before the map's, each picture sent as
the O79 gateway sends its own (``gateways.jev.sendable_picture``). The request goes as every request to Jev goes
(``gateways.jev.typesafe_post``): the key read from the environment (``decisions.PROVIDERS``; the runner puts it there for
a run whose options call the provider, ``config.Contract.option_providers``), never written to a record or an error.

The answer is each option's probability as Jev reports it (two decimals), in the asker's order (``Answer.words``): Jev
writes no text. A value that is not one question and two or more different options is refused (``asked``, ``REFUSAL``),
with nothing sent. The asking harness charges each request on the run ledger as a decision-model call (``STAGE``) before
it is sent, so the run's caps count it; the tool records it in its folder, one ``NNNN/`` a request (``Answer.record``,
``JevAskError.record``): ``request.json`` once it goes (the question, the options, the state's texts and pictures, the
headers but the key, the request's size) and ``reply.json`` (the reply, the key redacted) or ``failure.json`` (a request
refused before it goes, for a picture or its size, has this alone). Nothing is retried.

``stand_in``: a transport that sends nothing and answers the first option with probability 1 and no token: the scripted
cells' Jev, so a free check runs the whole path with no request leaving the machine; its records say so (``stand_in``).
"""
from __future__ import annotations

import base64
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any, Mapping, Sequence
import uuid

from mapnav_toolkit.decisions import PROVIDERS, DecisionClient, checked_distribution, redacted, reply_usage
from mapnav_toolkit.records import write_json
from mapnav_toolkit.runtime import ContractError

from .gateways.jev import (IMAGES_HEADER, JEV_MODELS, JEV_PRICES_USD_PER_MTOK, LONG_CONTEXT_HEADER, MAX_REQUEST_BYTES,
                           SENT_DIR, sendable_picture, typesafe_post)

STAGE = "jev-tool"           # the run ledger's stage of its requests (the blocked check's is "jev-blocked")
PROVIDER = "typesafe"        # Jev's provider (decisions.PROVIDERS): its key's variable, its endpoint
QUESTION = "answer"          # the request's one question's name
TIMEOUT_S = 120.0
# The words Jev reads besides the asker's own (owner decision O85; a test holds them byte for byte): before the last
# look's pictures, with its views' directions in their order, and before the map's picture.
LOOK_WORDS = "The robot's last look, one picture per direction: {view_list}."
MAP_WORDS = "The map the robot was given."
# The words the asking model reads (owner decision O85; a test holds them byte for byte): the answer, each option in the
# asker's order with the probability Jev reported, and the refusal of a value that is not one question and its options.
ANSWER = "Jev's answer: {items}"
ANSWER_ITEM = '"{option}" {probability:.2f}'
REFUSAL = 'jev: value must be {"question": "...", "options": ["...", "..."]}, with two or more different options'


def asked(value: Any) -> tuple[str, list[str]] | None:
    """(the question, its options) of an asker's value, or None unless it is {"question": a text, "options": two or more
    different texts} and nothing else, no text empty."""
    if not isinstance(value, Mapping) or set(value) != {"question", "options"}:
        return None
    question, options = value["question"], value["options"]
    if not isinstance(question, str) or not question.strip() or not isinstance(options, list) or len(options) < 2:
        return None
    if not all(isinstance(option, str) and option.strip() for option in options) or len(set(options)) != len(options):
        return None
    return question, list(options)


@dataclass(frozen=True)
class Answer:
    """Jev's answer to one request: each option with the probability Jev reported, in the asker's order; the request's
    usage as the run ledger takes it (``loop.LEDGER_USAGE_KEYS``, priced at ``JEV_PRICES_USD_PER_MTOK``); the model the
    reply names; the request's seconds."""
    probabilities: tuple[tuple[str, float], ...]
    usage: dict
    model: str | None
    elapsed_s: float
    record: Path | None = None      # the request's folder (``NNNN/``)

    def words(self) -> str:
        """The answer as the asking model reads it (``ANSWER``)."""
        return ANSWER.format(items=", ".join(ANSWER_ITEM.format(option=option, probability=probability)
                                             for option, probability in self.probabilities))


class JevAskError(Exception):
    """A request that brought no answer: ``kind`` names the failure as a gateway's do (``config``, ``image``,
    ``timeout``, ``parse``, a provider's, ``failed``); ``usage`` what the reply stated of its tokens (None: nothing
    known). Its words hold no key."""

    def __init__(self, message: str, kind: str, usage: Mapping[str, Any] | None = None, record: Path | None = None):
        super().__init__(message)
        self.kind = kind
        self.usage = None if usage is None else dict(usage)
        self.record = record        # the request's folder, None when no request was made (``config``)


def stand_in(body: dict, headers: Mapping[str, str]) -> dict:
    """The scripted cells' Jev (a ``DecisionClient`` transport): the first option with probability 1, the others 0, no
    token used, and no request sent."""
    criteria = body["questions"][QUESTION]["criteria"]
    first = next(iter(criteria))
    answer = {"type": "choice", "choice": first, "confidence": 1.0,
              "probabilities": {key: float(key == first) for key in criteria}}
    return {"model": body["model"], "answers": {QUESTION: answer}, "usage": {"input_tokens": 0, "output_tokens": 0}}


def priced(usage: Mapping[str, Any]) -> dict:
    """A reply's usage as the run ledger takes it, its cost at Jev's list price (None while a count is unknown)."""
    tokens_in, tokens_out = usage.get("input_tokens"), usage.get("output_tokens")
    known = tokens_in is not None and tokens_out is not None
    cost = ((tokens_in * JEV_PRICES_USD_PER_MTOK["input"] + tokens_out * JEV_PRICES_USD_PER_MTOK["output"]) / 1e6
            if known else None)
    return {"input_tokens": tokens_in, "output_tokens": tokens_out,
            "total_tokens": tokens_in + tokens_out if known else None, "cost_usd": cost}


class JevTool:
    """Jev as a tool another model asks (the module text). ``record_dir``: its folder of requests; ``transport``: the
    API's stand-in (``stand_in`` for the scripted cells, which reads no key; a test's own), None for TypeSafe itself,
    which needs the key in the environment (JevAskError ``config`` when it is unset)."""

    def __init__(self, *, record_dir: str | Path, model: str = JEV_MODELS[0], timeout_s: float = TIMEOUT_S,
                 transport: Any = None):
        if model not in JEV_MODELS:
            raise ValueError(f"the Jev tool runs {list(JEV_MODELS)}, not {model!r}")
        api = PROVIDERS[PROVIDER]
        self._key = None if transport is stand_in else os.environ.get(api.key_env)
        if transport is None and not self._key:
            raise JevAskError(f"the {api.name} key's environment variable {api.key_env} is unset or empty", "config")
        self.model, self.timeout_s, self.endpoint = model, timeout_s, api.endpoint
        self.stand_in = transport is stand_in
        self.record_dir = Path(record_dir)
        self._client = DecisionClient(endpoint=api.endpoint, timeout_s=timeout_s, transport=transport)
        self._requests = 0

    def ask(self, question: str, options: Sequence[str], state: Sequence[tuple[str, Any]]) -> Answer:
        """Jev's answer to ``question`` over ``options`` (as ``asked`` gives them) about ``state``: (``"text"``, words)
        and (``"image"``, a picture's path), in order. JevAskError when no answer came."""
        self._requests += 1
        folder = self.record_dir / f"{self._requests:04d}"
        items, assets, pictures = [], {}, []
        for kind, value in state:
            if kind == "text":
                items.append(str(value))
                continue
            try:
                sent, shape = sendable_picture(Path(value), self.record_dir / SENT_DIR)
            except ValueError as exc:
                write_json(folder / "failure.json", {"error": str(exc), "kind": "image"}, sort_keys=True, ensure_ascii=True)
                raise JevAskError(str(exc), "image", record=folder) from None
            data = sent.read_bytes()
            reference = str(uuid.uuid4())
            assets[reference] = {"type": "image", "format": shape["format"],
                                 "data_base64": base64.b64encode(data).decode("ascii")}
            items.append(reference)
            pictures.append({"reference": reference, "picture": str(value), "sent": str(sent), "bytes": len(data),
                             "sha256": hashlib.sha256(data).hexdigest(), **shape})
        criteria = {str(number): option for number, option in enumerate(options, 1)}
        body = {"model": self.model, "state": items,
                "questions": {QUESTION: {"type": "choice", "instructions": question, "criteria": criteria}},
                **({"assets": assets} if assets else {})}
        headers = {LONG_CONTEXT_HEADER: "true", **({IMAGES_HEADER: "true"} if assets else {})}
        body_bytes = len(json.dumps(body, allow_nan=False, ensure_ascii=False).encode("utf-8"))
        if body_bytes > MAX_REQUEST_BYTES:       # refused before it goes: no request.json, which records what was sent
            failure = {"error": f"a request of {body_bytes} bytes is past TypeSafe's {MAX_REQUEST_BYTES}", "kind": "image",
                       "body_bytes": body_bytes}
            write_json(folder / "failure.json", failure, sort_keys=True, ensure_ascii=True)
            raise JevAskError(failure["error"], failure["kind"], record=folder)
        write_json(folder / "request.json", {
            "endpoint": self.endpoint, "model": self.model, "stand_in": self.stand_in, "headers": headers,
            "question": question, "options": list(options),
            "state": [{"picture": item} if item in assets else {"text": item} for item in items],
            "pictures": pictures, "body_bytes": body_bytes}, sort_keys=True, ensure_ascii=True)
        started = time.monotonic()
        reply, failure = typesafe_post(self._client, body, headers, self._key, self.timeout_s)
        elapsed = time.monotonic() - started
        if failure is not None:
            write_json(folder / "failure.json", failure, sort_keys=True, ensure_ascii=True)
            raise JevAskError(failure["error"], failure["kind"], record=folder)
        write_json(folder / "reply.json", redacted(reply, self._key), sort_keys=True, ensure_ascii=True)
        usage = None
        try:
            if not isinstance(reply, dict):
                raise ContractError("a Jev reply is an object")
            usage = priced(reply_usage(reply))
            if usage["input_tokens"] is None or usage["output_tokens"] is None:
                raise ContractError("a Jev reply states its tokens: the caps read them")
            answer = (reply.get("answers") or {}).get(QUESTION) if isinstance(reply.get("answers"), dict) else None
            if not isinstance(answer, dict) or answer.get("type") != "choice":
                raise ContractError("Jev's answer is not a choice")
            checked_distribution(answer.get("probabilities"), criteria)
        except ContractError as exc:
            raise JevAskError(str(exc), "parse", usage, record=folder) from None
        reported = answer["probabilities"]
        model = reply.get("model")
        return Answer(tuple((option, float(reported[key])) for key, option in criteria.items()), usage,
                      model if isinstance(model, str) else None, elapsed, record=folder)
