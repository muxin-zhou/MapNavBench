"""The parse step's model call: a new parse of a map, through the agent core's gateways, into the method's parse cache
(``mapnav_toolkit.map_parse``). ``./mapnav parse-map`` runs it (``python -m mapnav_agent.map_parsing``).

What is sent: the P-parse prompt rendered in the tree (``map_parse.check_step``: refused unless the tree's template and
schema still make the key's prompt sha256 and schema sha256), then the map image, in ONE user message to a fresh
session of the backend's CLI (``gateways.make_gateway``: no tools, no settings, no MCP; the image as an inline base64
block, ``DELIVERY``). The role is ``parser`` and it declares one channel, ``map_image`` (``mapnav_agent.channels``): the
prompt is the step's own words. The gateway writes the call's record under the records folder (``calls/0001/``:
request, prompt text, raw output, reply, invocation with the client's version) and its usage to ``usage.jsonl``.

What is kept: the reply is read and checked by ``map_parse.check_reply`` (the prompt's schema, the references, the
toolkit's topology schema, after it drops a null extra key where the two schemas differ: owner, 2026-11-08); the
model the CLI reports must be the model asked. Only then is the parse written
(``map_parse.write_parse``: a new folder named by the key, never over an entry already there), with the key's fields
(map image sha256, prompt sha256, schema sha256, model, effort) and its provenance (``made_by``: this call, its
backend, client version, delivery and the sha256 of its parse record; tokens and reported cost; and, when the check
dropped a null extra key, ``reply_check``: the JSON pointers dropped and the rule). A refused call, a
failed call or a reply that fails a check writes NOTHING into the cache; its records folder keeps the call and
``parse_record.json`` with the reasons. ``parse_record.json`` gets its outcome last: ok only once the entry is written
(a refusal by ``write_parse``, such as an entry for the same key that appeared meanwhile, is ok false with that
reason), and any exception once the records folder exists (a channel error, a bug) still writes it and ends as a
one-line refusal, never a traceback. An effort, model or time limit the backend would refuse is refused before
anything is created, by the dry run and the paid run alike (``check_call``: ``gateways.check_config``, the check the
gateway's constructor runs). The dry run prints the map image's pixel size, byte size and base64 size
(``image_sizes``): the API may scale a large image down before the model sees it, and nothing measures that yet.

Money and ledger (``MONEY_POLICY``): a parse is a preparation call, outside every run and every comparison. It is made
only with ``--allow-model-calls`` (without it the command is a dry run: the key, the prompt sha256 and the estimate
from the cache's own entries made at the same prompt, schema, model and effort, ``estimate``; like the paid run it is
refused when the tree's template or schema no longer makes the key, ``map_parse.check_step``); exactly one call, no retry and no
repair call (a repair would send another prompt than the key's). Its cost is charged to its own ledger (the records
folder's ``usage.jsonl``), never to a run's ledger or caps (``COMPARISON_CAPS``): the run that later loads the parse
pays nothing for it, and its ``map_parse.json`` carries the parse's reported cost, so a reader can add it. A cached
map is never parsed again: the command answers from the cache with no call.

A reply the gateway misread can be re-read from the call's stored records, with no model call (``reread_parse``,
``--from-record DIR``): the records folder a parse call wrote (``parse_record.json``, ``usage.jsonl`` and its one call's
``calls/0001/``) must be this map's call by this step (the key, the template, the text sent, the map alone sent, one
call in its ledger, no failure), and its stored stream (``stdout.txt``) is read by the backend gateway's own reader
(the Claude CLI's ``parse_stream_json``, which reads every text block of the final assistant turn since the gateway fix
9cdd409c); the reply is checked as a paid call's (``map_parse.check_reply``, the model reported) and entered with the
paid call's provenance (its tokens, cost and times from the records: ``usage.jsonl`` and ``parse_record.json``) and a
``made_by.reread`` block saying how it was read (the stream's sha256, the reader, the record's first outcome). The
records folder is only read. Area mlC's L1 and L2 parses of 2026-10-27 were re-read so (their replies were whole, the
old reader kept their last text block alone).

Decisions (W2, 2026-10-22): one call per parse with no repair (the 2026-10-13 parser allowed one repair, which neither
cached parse used, ``repair_calls`` 0); the map goes inline (the 2026-10-13 parser attached it through the Claude CLI's
Read tool with an attachment note after the rendered prompt; the key holds the rendered prompt in both, so the key does
not tell the two deliveries apart and the entry's ``made_by.delivery`` does); the call's time limit is
``PARSE_TIMEOUT_S``, not a trip's; our harnesses read only ``map_parse.PARSE_STEP``'s key, so a parse at another model
or effort is a new key they do not load until a harness names it.
"""
from __future__ import annotations

import argparse
import base64
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Callable, Optional, Sequence

from mapnav_toolkit import map_parse
from mapnav_toolkit.map_parse import PARSE_STEP, MapParse, ParseKey, ParseStep
from mapnav_toolkit.model_ids import reported_model_ids, requested_model_ran
from mapnav_toolkit.records import atomic_bytes, to_jsonable, write_json
from mapnav_toolkit.refusal import Refused

from .jsonl import jsonl_lines
from .gateways import GatewayError, GatewayTurn, check_config, make_gateway, model_family

ROLE, SEES = "parser", ("map_image",)
RECORD_FORMAT = "mapnav.parse_call/1"
PARSE_RECORD = "parse_record.json"
# One parse call's time limit, in seconds: the 2026-10-13 parses took 1173 s (L1) and 1087 s (L2) at Opus 5.5 effort
# max (their parse records' latency_s), close to a trip call's DEFAULT_MODEL_TIMEOUT_S (1500 s).
PARSE_TIMEOUT_S = 3600.0
DELIVERY = ("one user message to a fresh session: the rendered P-parse text, then the map image as an inline base64 "
            "image block; the backend's CLI with no tools, settings or MCP servers (mapnav_agent.gateways)")
MONEY_POLICY = ("a preparation call outside every run: made only with --allow-model-calls, after the owner's yes to "
                "this estimate; one call, no retry, no repair; charged to its own ledger (<records>/usage.jsonl), "
                "never to a run's ledger or caps; its reported cost is kept in the parse's entry and in every trip's "
                "map_parse.json")
REFUSED_EXIT = 2
# A re-read of a stored reply (``reread_parse``): the gateway fix whose reader re-reads it, and the reader per backend.
GATEWAY_FIX = "9cdd409c"
REREAD = ("the reply re-read from the call's stored stream by the gateway's reader after its fix 9cdd409c (every text "
          "block of the final assistant turn); no model call")
STREAM_READERS = {"claude": "mapnav_agent.gateways.claude_cli.parse_stream_json"}
CALL_FOLDER, STREAM = "calls/0001", "stdout.txt"


def reply_check(dropped: Sequence[str]) -> dict:
    """The provenance block of a parse whose reply check dropped null extra keys (``map_parse.check_reply``, owner
    2026-11-08): their JSON pointers and the rule; empty (no block) when nothing was dropped, so a parse that drops
    nothing keeps the provenance it had before the rule."""
    if not dropped:
        return {}
    return {"reply_check": {"dropped_null_extra_keys": list(dropped), "rule": map_parse.NULL_EXTRA_RULE}}


def step_for(model: Optional[str] = None, effort: Optional[str] = None) -> ParseStep:
    """``PARSE_STEP`` at another model or effort (the prompt and schema are the tree's, whatever the model)."""
    return replace(PARSE_STEP, model=model or PARSE_STEP.model, effort=effort or PARSE_STEP.effort)


def estimate(step: ParseStep, cache: str | Path | None = None) -> Optional[dict]:
    """The cost to expect from the cache's own entries made by this step's prompt, schema, model and effort (their
    reported costs: the lowest and the highest), or None when no entry gives a basis."""
    root = Path(map_parse.CACHE if cache is None else cache)
    costs = []
    for entry_file in sorted(root.glob(f"*/{map_parse.ENTRY}")):
        try:
            entry = json.loads(entry_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        key, cost = entry.get("key") or {}, (entry.get("provenance") or {}).get("cost_usd_reported")
        same = all(key.get(k) == v for k, v in (("prompt_sha256", step.prompt_sha256),
                                                ("schema_sha256", step.schema_sha256), ("model", step.model),
                                                ("effort", step.effort)))
        if same and isinstance(cost, (int, float)) and not isinstance(cost, bool):
            costs.append(float(cost))
    if not costs:
        return None
    return {"usd_low": round(min(costs), 2), "usd_high": round(max(costs), 2), "basis_entries": len(costs),
            "basis": "the reported costs of the cache's parses by this prompt, schema, model and effort"}


def image_sizes(map_path: str | Path) -> dict:
    """The map image as the call would send it: its pixel size, its byte size and the size of its inline base64 block
    (``4 * ceil(bytes / 3)``). The API may scale a large image down before the model sees it; nothing here measures
    that (framework/toolkit/README.md, docs/KNOWN_GAPS.md), so these numbers say what is SENT, not what is read."""
    from PIL import Image                     # the method venv's (mapnav_agent.pictures reads images with it too)
    path = Path(map_path)
    with Image.open(path) as image:
        width, height = image.size
    size = path.stat().st_size
    return {"width_px": width, "height_px": height, "bytes": size, "base64_bytes": 4 * -(-size // 3)}


def plan(map_path: str | Path, step: ParseStep = PARSE_STEP, cache: str | Path | None = None) -> dict:
    """What a parse of ``map_path`` would be (no call, nothing written): its key, whether the cache holds it already,
    whether our harnesses read that key, the map image's sizes as sent (``image_sizes``), the estimate and the money
    policy."""
    key = ParseKey.of(map_parse.sha256_of(map_path), step)
    cached = map_parse.lookup(map_path, step=step, cache=cache) is not None
    return {"map": Path(map_path).name, "map_image": image_sizes(map_path), "key": key.as_dict(), "key_id": key.id,
            "prompt_id": step.prompt_id,
            "prompt_sha256": step.prompt_sha256, "schema_sha256": step.schema_sha256, "cached": cached,
            "read_by_our_harnesses": step == PARSE_STEP,
            "estimate": None if cached else estimate(step, cache),
            "money_policy": MONEY_POLICY}


def backend_for(step: ParseStep, backend: Optional[str] = None) -> str:
    """The backend the call runs on: ``backend`` when given, else the model family's; refused when neither names one."""
    family = model_family(step.model)
    backend = backend or (family.backend if family else None)
    if backend is None:
        raise Refused(f"the model {step.model!r} names no backend by its id: give --backend")
    return backend


def check_call(step: ParseStep, backend: Optional[str], records: str | Path,
               timeout_s: float = PARSE_TIMEOUT_S) -> str:
    """The backend, once the gateway would take this model, effort, records folder and time limit
    (``gateways.check_config``: the check ``make_gateway`` runs, with nothing created); refused otherwise. The dry run
    and the paid run ask it before anything is created, so a dry run never plans a call the paid run would refuse."""
    backend = backend_for(step, backend)
    try:
        check_config(backend, model=step.model, effort=step.effort, trip_dir=str(records), timeout_s=timeout_s)
    except GatewayError as exc:
        raise Refused(f"the {backend} backend refuses this call: {exc}") from None
    return backend


def _one_line(exc: BaseException) -> str:
    return " ".join(f"{type(exc).__name__}: {exc}".split())


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _summary(usage: dict) -> dict:
    keys = ("backend", "model", "model_reported", "effort", "input_tokens", "cache_read_tokens", "cache_write_tokens",
            "output_tokens", "reasoning_tokens", "elapsed_s", "cost_usd", "cost_source", "client_version",
            "prompt_sha256", "error")
    return {k: usage.get(k) for k in keys}


def run_parse(map_path: str | Path, *, records: str | Path, step: ParseStep = PARSE_STEP,
              backend: Optional[str] = None, cache: str | Path | None = None,
              timeout_s: float = PARSE_TIMEOUT_S, make: Callable = make_gateway, **gateway_options) -> MapParse:
    """The parse of ``map_path`` by ``step``: the cached one when the cache holds it (no call), else ONE model call
    whose checked reply is written into the cache (module docstring). ``records``: a new folder for the call's records
    (refused when it exists). ``make`` and ``gateway_options`` (``transport``, ``executable``) are the gateway factory's,
    for tests and a non-default CLI path. Refused (``Refused``) on any failure; nothing is written into the cache then."""
    map_path = Path(map_path)
    if not map_path.is_file():
        raise Refused(f"the map {map_path} is not a file")
    found = map_parse.lookup(map_path, step=step, cache=cache)
    if found is not None:
        return found
    text = map_parse.check_step(step)
    records = Path(records)
    backend = check_call(step, backend, records, timeout_s)
    if records.exists():
        raise Refused(f"the records folder {records} exists already: a parse call's records are never written over")
    records.mkdir(parents=True)
    key = ParseKey.of(map_parse.sha256_of(map_path), step)
    record = {"format": RECORD_FORMAT, "map": map_path.name, "key": key.as_dict(), "key_id": key.id,
              "prompt_id": step.prompt_id, "template_sha256": map_parse.sha256_of(map_parse.TEMPLATE),
              "size_bound": map_parse.SIZE_BOUND, "backend": backend, "delivery": DELIVERY,
              "money_policy": MONEY_POLICY, "started_utc": _utc()}

    def refuse(reason: str, **extra) -> Refused:
        write_json(records / PARSE_RECORD, {**record, **extra, "ended_utc": _utc(), "ok": False, "errors": [reason]})
        return Refused(f"the parse of {map_path.name} was not written ({reason}); its records: {records}")

    try:
        return _call_and_write(map_path, records, record, text, step, backend, cache, timeout_s, make,
                               gateway_options, refuse)
    except Refused:
        raise
    except Exception as exc:          # whatever fails after the records folder exists is a refusal with a record
        raise refuse(f"the parse call stopped: {_one_line(exc)}") from None


def _call_and_write(map_path, records, record, text, step, backend, cache, timeout_s, make, gateway_options,
                    refuse) -> MapParse:
    """``run_parse`` once its records folder exists: the call, the checks, then the cache entry. ``parse_record.json``
    gets its outcome only at the end: ok only once ``write_parse`` has written the entry (the entry's
    ``made_by.parse_record_sha256`` is the sha256 of exactly those bytes, written after it), else ok false with the
    reason (a refusal of ``write_parse`` too, such as an entry for the same key that appeared meanwhile)."""
    gateway = None
    try:
        gateway = make(backend, model=step.model, effort=step.effort, trip_dir=str(records), timeout_s=timeout_s,
                       **gateway_options)
        gateway.declare(ROLE, SEES)
        gateway.start_trip(text, [], channels=())
        reply = gateway.ask(GatewayTurn(text="", image_paths=(str(map_path),), channels=SEES))
    except GatewayError as exc:
        raise refuse(f"the call failed: {exc}") from None
    finally:
        if gateway is not None:
            gateway.close()
    usage = _summary(reply.usage)
    topology, errors, dropped = map_parse.check_reply(reply.raw_text)
    if usage.get("prompt_sha256") != step.prompt_sha256:
        errors.append(f"the text sent has sha256 {usage.get('prompt_sha256')}, not the key's prompt sha256")
    reported = reported_model_ids(reply.usage.get("model_reported"))
    if requested_model_ran(step.model, reported) is None:        # the toolkit's rule (map_parse.seed, entry_errors)
        errors.append(f"the CLI reports the model {reply.usage.get('model_reported')!r}, not {step.model!r}")
    if errors:
        raise refuse("; ".join(errors), call=usage)
    raw = map_parse.topology_bytes(topology)
    key_id = record["key_id"]
    ended = _utc()
    final = {**record, "ended_utc": ended, "ok": True, "errors": [], "call": usage, **reply_check(dropped),
             "topology_sha256": hashlib.sha256(raw).hexdigest(), "written": key_id}
    final_bytes = (json.dumps(to_jsonable(final), indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    provenance = {"prompt_id": step.prompt_id, "template_sha256": record["template_sha256"],
                  "model_reported": reported, "model_snapshot": requested_model_ran(step.model, reported),
                  "made_utc": {"started": record["started_utc"], "ended": ended},
                  "calls": 1, "repair_calls": 0,
                  "tokens_in": reply.usage.get("input_tokens") or 0,
                  "tokens_out": reply.usage.get("output_tokens") or 0,
                  "cost_usd_reported": reply.usage.get("cost_usd"),
                  "made_by": {"call": "mapnav_agent.map_parsing", "backend": backend,
                              "client_version": reply.usage.get("client_version"), "delivery": DELIVERY,
                              "records": records.name,
                              "parse_record_sha256": hashlib.sha256(final_bytes).hexdigest()},
                  **reply_check(dropped)}
    try:
        made = map_parse.write_parse(map_path, topology, provenance=provenance, step=step, cache=cache)
    except Refused as exc:
        raise refuse(f"the checked parse was not entered into the cache: {exc}", call=usage,
                     topology_sha256=final["topology_sha256"]) from None
    atomic_bytes(records / PARSE_RECORD, final_bytes)
    return made


def _stream_reader(backend: Optional[str]) -> Callable:
    """The backend gateway's reader of a call's stored stream (``STREAM_READERS``); refused for a backend with none."""
    if backend == "claude":
        from .gateways.claude_cli import parse_stream_json
        return parse_stream_json
    raise Refused(f"no stored-stream reader for the {backend!r} backend (readers: {sorted(STREAM_READERS)})")


def reread_parse(map_path: str | Path, *, record_dir: str | Path, step: ParseStep = PARSE_STEP,
                 cache: str | Path | None = None) -> MapParse:
    """The parse of ``map_path`` by ``step`` re-read from the stored records of the call that made it (``record_dir``:
    the records folder ``run_parse`` wrote), with NO model call (module docstring): the cached parse when the cache
    holds it already, else the checked reply of the stored stream, entered as the paid call would have entered it, with
    ``made_by.reread``. Refused, with nothing written, unless the records are one call of this map by this step whose
    stream reads as a reply that passes every check; the records folder is only read."""
    map_path, record_dir = Path(map_path), Path(record_dir)
    if not map_path.is_file():
        raise Refused(f"the map {map_path} is not a file")
    found = map_parse.lookup(map_path, step=step, cache=cache)
    if found is not None:
        return found
    text = map_parse.check_step(step)
    key = ParseKey.of(map_parse.sha256_of(map_path), step)
    where = f"the records folder {record_dir}"
    try:
        record_bytes = (record_dir / PARSE_RECORD).read_bytes()
        record = json.loads(record_bytes)
    except (OSError, ValueError) as exc:
        raise Refused(f"{where} holds no readable {PARSE_RECORD}: {_one_line(exc)}") from None
    if not isinstance(record, dict) or record.get("format") != RECORD_FORMAT:
        raise Refused(f"{where}: its {PARSE_RECORD} is not a {RECORD_FORMAT} record")
    if record.get("key") != key.as_dict() or record.get("key_id") != key.id:
        raise Refused(f"{where} records a call for another key than {map_path.name}'s by {step.prompt_id} at "
                      f"{step.model} effort {step.effort} (key id {str(record.get('key_id'))[:12]}..., not "
                      f"{key.id[:12]}...)")
    calls = sorted(p.name for p in (record_dir / "calls").iterdir()) if (record_dir / "calls").is_dir() else []
    call = record_dir / CALL_FOLDER
    try:
        sent = (call / "prompt.txt").read_text(encoding="utf-8")
        stream = (call / STREAM).read_text(encoding="utf-8")
        request = json.loads((call / "request.json").read_text(encoding="utf-8"))
        usages = [json.loads(line) for line in jsonl_lines((record_dir / "usage.jsonl").read_text(encoding="utf-8"))
                  if line.strip()]
    except (OSError, ValueError) as exc:
        raise Refused(f"{where}: its call's records are unreadable: {_one_line(exc)}") from None
    wrong = []
    if calls != [Path(CALL_FOLDER).name]:
        wrong.append(f"its calls are {calls}, not the one call of a parse")
    if record.get("template_sha256") != map_parse.sha256_of(map_parse.TEMPLATE):
        wrong.append("its template is not the tree's")
    if sent != text:
        wrong.append("the text it sent is not the key's prompt")
    images = request.get("sent_image_paths") if isinstance(request, dict) else None
    if not isinstance(images, list) or len(images) != 1 or (
            Path(images[0]).is_file() and map_parse.sha256_of(images[0]) != key.map_image_sha256):
        wrong.append(f"it did not send this map alone ({images!r})")
    usage = usages[0] if len(usages) == 1 and isinstance(usages[0], dict) else {}
    if len(usages) != 1:
        wrong.append(f"its ledger holds {len(usages)} calls, not one")
    elif (usage.get("backend"), usage.get("model"), usage.get("effort")) != (record.get("backend"), step.model,
                                                                             step.effort):
        wrong.append(f"its ledger's call is {usage.get('backend')} {usage.get('model')} effort {usage.get('effort')}, "
                     f"not {record.get('backend')} {step.model} effort {step.effort}")
    elif usage.get("error") is not None:
        wrong.append(f"its call failed: {usage['error']}")
    if wrong:
        raise Refused(f"{where} is not one stored call of {step.prompt_id} on {map_path.name}: {'; '.join(wrong)}")
    inv = _stream_reader(record.get("backend"))(stream)
    reported = reported_model_ids(inv.model_reported)
    if inv.error is not None:
        wrong.append(f"its stored stream reports a failure: {inv.error}")
    if requested_model_ran(step.model, reported) is None:
        wrong.append(f"its stream reports the model {inv.model_reported!r}, not {step.model!r}")
    topology, errors, dropped = map_parse.check_reply(inv.raw_text)
    if wrong or errors:
        raise Refused(f"the reply re-read from {where} is not entered ({'; '.join(wrong + errors)}); nothing written")
    provenance = {"prompt_id": step.prompt_id, "template_sha256": record["template_sha256"],
                  "model_reported": reported, "model_snapshot": requested_model_ran(step.model, reported),
                  "made_utc": {"started": record.get("started_utc"), "ended": record.get("ended_utc")},
                  "calls": 1, "repair_calls": 0,
                  "tokens_in": usage.get("input_tokens") or 0, "tokens_out": usage.get("output_tokens") or 0,
                  "cost_usd_reported": usage.get("cost_usd"),
                  "made_by": {"call": "mapnav_agent.map_parsing", "backend": record.get("backend"),
                              "client_version": usage.get("client_version"), "delivery": record.get("delivery"),
                              "records": record_dir.name,
                              "parse_record_sha256": hashlib.sha256(record_bytes).hexdigest(),
                              "reread": {"what": REREAD, "gateway_fix": GATEWAY_FIX,
                                         "stream": f"{CALL_FOLDER}/{STREAM}",
                                         "stream_sha256": map_parse.sha256_of(call / STREAM),
                                         "reader": STREAM_READERS[record["backend"]], "reply_chars": len(inv.raw_text),
                                         "parse_record_outcome": {"ok": record.get("ok"),
                                                                  "errors": record.get("errors")},
                                         "reread_utc": _utc(), "model_calls": 0}},
                  **reply_check(dropped)}
    return map_parse.write_parse(map_path, topology, provenance=provenance, step=step, cache=cache)


class _Refusing(argparse.ArgumentParser):
    def error(self, message):                           # an argument error is a refusal: one line, exit 2
        raise Refused(message)


def build_parser() -> argparse.ArgumentParser:
    parser = _Refusing(prog="python -m mapnav_agent.map_parsing", allow_abbrev=False,   # --allow is no flag
                       description="Parse a map into the method's parse cache: a dry run unless "
                                   "--allow-model-calls (then one paid model call).")
    parser.add_argument("--map", required=True, help="the map image")
    parser.add_argument("--model", help=f"default {PARSE_STEP.model} (the key our harnesses read)")
    parser.add_argument("--effort", help=f"default {PARSE_STEP.effort}")
    parser.add_argument("--backend", help="the CLI backend (default: the model family's)")
    parser.add_argument("--executable", help="the CLI's path (default: the backend's)")
    parser.add_argument("--timeout-s", type=float, default=PARSE_TIMEOUT_S)
    parser.add_argument("--records", help="the call's records folder (new); default <records-root>/<key id>-<UTC>")
    parser.add_argument("--records-root", help="where the call's records folder is made")
    parser.add_argument("--cache", help="another parse cache folder (tests and rehearsals; our harnesses read only "
                                        "the toolkit's map_parses/)")
    parser.add_argument("--show-prompt", action="store_true", help="print the prompt as sent and stop")
    parser.add_argument("--from-record", help="re-read the parse from a parse call's stored records (the records "
                                              "folder it wrote): no model call (reread_parse)")
    parser.add_argument("--allow-model-calls", action="store_true", help="make the paid call (the owner's yes)")
    return parser


def main(argv: Optional[Sequence[str]] = None, *, make: Callable = make_gateway, **gateway_options) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
        step = step_for(args.model, args.effort)
        if args.show_prompt:
            sys.stdout.write(map_parse.check_step(step))
            return 0
        if not Path(args.map).is_file():
            raise Refused(f"the map {args.map} is not a file")
        planned = plan(args.map, step, args.cache)
        if args.from_record:
            if args.allow_model_calls:
                raise Refused("--from-record makes no model call: drop --allow-model-calls")
            if planned["cached"]:
                print(json.dumps({"mode": "cached", **planned}, indent=2))
                return 0
            made = reread_parse(args.map, record_dir=args.from_record, step=step, cache=args.cache)
            print(json.dumps({"mode": "reread", "key": made.key.as_dict(), "key_id": made.key.id,
                              "topology": str(made.topology_path), "topology_sha256": made.topology_sha256,
                              "provenance": dict(made.provenance), "records": str(args.from_record)}, indent=2))
            return 0
        if not planned["cached"]:
            map_parse.check_step(step)     # the dry run too: never print a key the tree's prompt no longer makes
            # and never plan a call the gateway would refuse (the paid run's own check, before anything is made)
            check_call(step, args.backend, args.records or args.records_root or ".", args.timeout_s)
        if not args.allow_model_calls or planned["cached"]:
            print(json.dumps({"mode": "cached" if planned["cached"] else "dry-run", **planned}, indent=2))
            return 0
        if args.records:
            records = Path(args.records)
        elif args.records_root:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            records = Path(args.records_root) / f"{planned['key_id'][:12]}-{stamp}"
        else:
            raise Refused("a paid parse needs --records or --records-root (where its call is recorded)")
        options = dict(gateway_options)
        if args.executable:
            options["executable"] = args.executable
        made = run_parse(args.map, records=records, step=step, backend=args.backend, cache=args.cache,
                         timeout_s=args.timeout_s, make=make, **options)
    except Refused as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return REFUSED_EXIT
    print(json.dumps({"mode": "parsed", "key": made.key.as_dict(), "key_id": made.key.id,
                      "topology": str(made.topology_path), "topology_sha256": made.topology_sha256,
                      "provenance": dict(made.provenance), "records": str(records)}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
