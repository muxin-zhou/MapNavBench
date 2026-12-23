"""A seeded fuzz of the working graph's calls (``mapnav_toolkit.working_graph.WorkingGraph.call``) and the check that every
answer is made of the words module: each line, once every word fragment of ``working_graph_words`` and every piece of
data (the graph's ids, names and facts; numbers; the echo of anything the call sent, by the checker's own tables) is taken out, leaves only
spaces and punctuation. Used by the toolkit's test and, through the verb, by mip_nav's (``fuzz_calls``)."""
from __future__ import annotations

import json
import random
import re
from typing import Any, Iterator

from mapnav_toolkit import working_graph_words as words

IDS = ["gate", "yard", "hall", "store", "w1", "w2", "w3", "w4", "x1", "x2", "g1", "nowhere", "Gate", "Hall", ""]
OPS = ["at", "add", "move", "set", "judge", "retire", "rule", "moved", "ask", "walk", "AT", "", "at\nhere"]
ODD = ["a\nb", "‮evil", "\ud800", "\x00", "line\r\nbreak", "été", "\U0001F6AA door", "'quoted'", '"dq"',
       "{braces}", "{0}", "%s", "x" * 300, " ", "Traceback", "a\x85b", "a\u2028b", "a\u2029b", "\x1c", "a\x0bb"]
# A real place or id with the model's own padding, case and line breaks around it (the core's lookup of a place forgives
# case and spaces): an answer must name the place by the map's name, never repeat these.
PADDED = ["\n\nHALL\n" + " " * 3000, "Hall" + " " * 20000, "  hall  ", "Hall\u2028", "Hall\x85", "STORE", " Gate\t", "hall\r\n",
          "Yard" + "\u2029" * 3, "gate" + " " * 500]
# What no answer may hold: Python's own renderings and exception words (the check's second net).
FORBIDDEN = ("NoneType", "Traceback", "codec", "surrogates not allowed", "<class", "Error", "\\x", "True", "False", "None",
             "nan", "inf")
LINE_MOST = 600           # characters of one answer line on the YARD reading (an echo is cut at GIVEN_MOST; a list at
                          # answer_lines items; texts at their parameters' bounds); seen at most 206 over 900 calls
ANSWER_MOST = 6_000       # characters of one answer to a call of 16 statements and a question; seen at most 1,842


def _value(rng: random.Random, depth: int = 0) -> Any:
    pick = rng.randrange(14 if depth < 4 else 9)
    if pick == 0:
        return rng.choice(IDS + PADDED)
    if pick == 1:
        return rng.choice(ODD)
    if pick == 2:
        return rng.choice([0, 1, -1, 0.5, 1e300, -1e-300, 10 ** 30, 2 ** 63, 16, 1600, 800, 0.0, 1.0])
    if pick == 3:
        return rng.choice([True, False, None])
    if pick == 4:
        return [rng.randrange(2000), rng.randrange(1000)]
    if pick == 5:
        return rng.choice([float("nan"), float("inf"), -float("inf")])
    if pick == 6:
        return "".join(rng.choice("abc xyz\n\t'\"{}") for _ in range(rng.randrange(1, 40)))
    if pick == 7:
        return list(range(rng.choice([0, 1, 3, 2000])))
    if pick == 8:
        return rng.choice(["stairs", "ramp", "seen", "guess", "map", "tried", "felt", "yes", "no", "unknown", "here"])
    if pick in (9, 10):
        return {rng.choice(["node", "way", "point", "on", "name", "value", "known", "why", "facts", "kind", "x"]):
                _value(rng, depth + 1) for _ in range(rng.randrange(0, 4))}
    if pick == 11:
        return [_value(rng, depth + 1) for _ in range(rng.randrange(0, 4))]
    nested: Any = "deep"
    for _ in range(rng.randrange(1, 60)):
        nested = [nested] if rng.random() < 0.5 else {"k": nested}
    return nested


def _statement(rng: random.Random) -> Any:
    """One statement: mostly well-shaped with odd values, sometimes no statement at all."""
    shapes = {
        "at": [{"node": None}, {"way": None}, {"way": None, "fraction": None}, {"point": None}],
        "add": [{"node": None}, {"node": None, "name": None}, {"way": None}, {"way": None, "facts": None, "known": None},
                {"region": None, "name": None}, {"node": "here"}],
        "move": [{"node": None, "point": None}],
        "set": [{"on": None, "name": None, "value": None}, {"on": None, "name": None, "value": None, "known": None}],
        "judge": [{"on": None, "for_me": None}, {"on": None, "for_me": None, "why": None}],
        "retire": [{"on": None}, {"on": None, "back": None}],
        "rule": [{"avoid": None}, {"avoid": None, "why": None}, {"drop": None}],
    }
    roll = rng.random()
    if roll < 0.08:
        return _value(rng)
    if roll < 0.16:
        return {rng.choice(OPS): _value(rng)}
    op = rng.choice(list(shapes))
    args = {k: (v if v is not None else _value(rng)) for k, v in rng.choice(shapes[op]).items()}
    if rng.random() < 0.5:                           # a plausible value for each key, now and then
        for key in args:
            if key in ("node", "on") and rng.random() < 0.6:
                args[key] = rng.choice(IDS[:8] + PADDED[:3])
            if key == "name" and op == "add" and rng.random() < 0.5:
                args[key] = rng.choice(["side gate", "Hall", "a\u2028b", "x\x85y", " " * 70, "Hall" + " " * 50, "ok"])
            if key == "way" and op == "add" and rng.random() < 0.6:
                args[key] = [rng.choice(IDS[:4]), rng.choice(IDS[:4])]
            if key == "known" and rng.random() < 0.6:
                args[key] = rng.choice(["seen", "map", "guess"])
            if key == "name" and op == "set" and rng.random() < 0.6:
                args[key] = rng.choice(["kind", "status", "width_m", "Kind"])
            if key == "avoid" and rng.random() < 0.6:
                args[key] = {"kind": rng.choice(["stairs", "ramp"])}
    if rng.random() < 0.1:
        args[rng.choice(["extra", "why", "x\ny"])] = _value(rng)
    return {op: args}


def fuzz_calls(seed: int, count: int) -> Iterator[tuple[Any, Any]]:
    """``count`` calls (do, ask), seeded: 1 to 16 statements, and a question (or none, or no question at all)."""
    yield from _fuzz_calls(seed, count)


def _fuzz_calls(seed: int, count: int) -> Iterator[tuple[Any, Any]]:
    rng = random.Random(seed)
    for _ in range(count):
        do = [_statement(rng) for _ in range(rng.randrange(1, 17))]
        roll = rng.random()
        ask = (None if roll < 0.4 else {"here": True} if roll < 0.55 else {"way_to": rng.choice(IDS + ODD + PADDED)}
               if roll < 0.8 else _value(rng))
        yield do, ask


# ----- the check ------------------------------------------------------------------------------------------------------
_HOLE = re.compile(r"\{[^{}]*\}")


def _texts(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _texts(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _texts(item)


def fragments() -> list[str]:
    """Every literal piece of every word constant (its holes cut out, ``{{`` and ``}}`` as braces), and each constant whole
    (one sent as it is, ``ADD_SHAPE``)."""
    out = set()
    for name in words.WORDS:
        for text in _texts(getattr(words, name)):
            out.add(text.replace("{{", "{").replace("}}", "}"))
            for piece in _HOLE.split(text):
                piece = piece.replace("{{", "{").replace("}}", "}")
                if piece.strip():
                    out.add(piece)
    return sorted(out, key=len, reverse=True)


# The checker's own tables, never the code under test's renderers: what a type is called (words.TYPES, written out here
# and held equal by a test), and an echo as the answers must write it (canonical JSON, ASCII, cut after 80 characters).
TYPE_WORDS = {"str": "a text", "int": "a number", "float": "a number", "bool": "true or false", "list": "a list",
              "tuple": "a list", "dict": "a mapping", "NoneType": "null"}
ECHO_MOST, ECHO_CUT = 80, "..."


def echo(value: Any) -> str:
    """The model's input as the answers must echo it (the checker's own form)."""
    try:
        text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    except (ValueError, TypeError, RecursionError):
        return words.NOT_PLAIN
    return text if len(text) <= ECHO_MOST else text[:ECHO_MOST] + ECHO_CUT


def _echoes(value: Any, out: set, depth: int = 0) -> None:
    """The echo of the value and of every part of it, its keys, their key lists and type words (the checker's own
    tables); a scalar also as a fact's value is written (``value_text``) and a text that is a fact's name as it is."""
    from mapnav_toolkit.working_graph import FACT_NAME
    from mapnav_toolkit.working_graph_text import value_text
    out.add(echo(value))
    out.add(TYPE_WORDS.get(type(value).__name__, words.TYPE_OTHER))
    if isinstance(value, (str, int, float)) and not isinstance(value, bool):
        try:
            out.add(value_text(value))
        except (ValueError, TypeError):
            pass
    if isinstance(value, str) and FACT_NAME.fullmatch(value):
        out.add(value)
    if depth > 80:
        return
    if isinstance(value, dict):
        out.add(echo(sorted(value, key=str)))
        for key, item in value.items():
            _echoes(key, out, depth + 1)
            _echoes(item, out, depth + 1)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _echoes(item, out, depth + 1)


def data_tokens(state: Any, sent: Any) -> list[str]:
    """What an answer may hold in a hole: the graph's ids, names and facts, the vocabulary, and the echoes of ``sent``."""
    from mapnav_toolkit.working_graph import KNOWN, VERDICTS, WRITER_OF, _ADD_OPTIONAL, _SHAPES
    from mapnav_toolkit.working_graph_text import fact_text, value_text
    from mapnav_toolkit.working_map_text import name_text
    out: set = set(WRITER_OF) | set(KNOWN) | set(VERDICTS) | {"here", "way_to"}       # the vocabulary: words the model writes
    out |= {field for shapes in _SHAPES.values() for shape in shapes for field in shape} | set(_ADD_OPTIONAL)
    _echoes(sent, out)
    out |= set(state.nodes) | set(state.ways) | set(state.regions)
    for node in state.nodes.values():
        if node.name:
            out |= {node.name, name_text(node.name)}
    for region in state.regions.values():
        out |= {region.name, name_text(region.name)}
    for place in state.places:
        out |= {place, name_text(place)}
    for element, by_name in state.facts.items():
        for name, history in by_name.items():
            for fact in history:
                if fact.value is not None:
                    out |= {name, value_text(fact.value), fact_text(name, fact.value)}
                    if fact.why:
                        out.add(fact.why)
    for rule in state.rule_log:
        out |= {rule[0].name, value_text(rule[0].value)}
        if rule[0].why:
            out.add(rule[0].why)
    for judgment in (j for history in state.judgments.values() for j in history):
        if judgment.why:
            out.add(judgment.why)
    for node in state.nodes.values():
        out.add(node.id[0].upper() + node.id[1:])
    return sorted((t for t in out if t), key=len, reverse=True)


_NUMBER = re.compile(r"-?\d+(\.\d+)?(e[+-]?\d+)?")
_PUNCT = set(" ,.;:()[]{}%-=_+'\"/!?*<>&#@|\\`~^$")


def residue(line: str, pieces: list[str], tokens: list[str]) -> str:
    """Whether the line is made of word fragments, data tokens, numbers, spaces and punctuation alone: an exact cut of it
    into such parts (searched left to right over every place reachable). '' when it is; else the line from the furthest
    place no cut gets past."""
    alternatives: dict[str, list[str]] = {}
    for alt in {*pieces, *(p.strip() for p in pieces), *tokens}:
        if alt:
            alternatives.setdefault(alt[0], []).append(alt)
    reach = [False] * (len(line) + 1)
    reach[0] = True
    for i in range(len(line)):
        if not reach[i]:
            continue
        if line[i] in _PUNCT:
            reach[i + 1] = True
        for alt in alternatives.get(line[i], ()):
            if line.startswith(alt, i):
                reach[i + len(alt)] = True
        number = _NUMBER.match(line, i)
        if number and number.end() > i:
            reach[number.end()] = True
    if reach[-1]:
        return ""
    furthest = max(i for i, ok in enumerate(reach) if ok)
    return line[furthest:] or "?"


def answer_problems(text: str, state: Any, sent: Any) -> list[str]:
    """Why an answer is not made of the words module and the call's data ([] when it is)."""
    problems = []
    if len(text) > ANSWER_MOST:
        problems.append(f"answer of {len(text)} characters")
    if not text.endswith("\n"):
        problems.append("answer not ending in a newline")
    pieces, tokens = fragments(), data_tokens(state, sent)
    for line in text[:-1].split("\n"):
        if len(line) > LINE_MOST:
            problems.append(f"line of {len(line)} characters")
        for word in FORBIDDEN:
            # a forbidden word inside data the model sent (a key, a value) is the model's echo, as given_text renders it
            if word in residue_free(line, tokens) and word not in " ".join(tokens):
                problems.append(f"{word!r} in {line[:120]!r}")
        left = residue(line, pieces, tokens)
        if left:
            problems.append(f"residue {left[:40]!r} in {line[:160]!r}")
    return problems


def residue_free(line: str, tokens: list[str]) -> str:
    rest = line
    for token in tokens:
        rest = rest.replace(token, "\x00")
    return rest


def dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, allow_nan=True)[:200]
