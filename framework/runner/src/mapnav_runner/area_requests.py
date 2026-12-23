"""The request sentences of a MapLadder area's goals (owner decisions O27, O45, O50) and their code checks; evaluation
side.

Each goal has one fixed request sentence, the same at every level: "Please take me to <words>." (its "the" optional,
O50), in plain words that name or describe one specific place in the area, the place's name on the map allowed (O45).
The goal's own name on the map (the text of a label of the goal on any level's map) is taken out first, once; the name
of any other place on the map is refused, since it would place the goal by that place; what is left holds no digit, no
distance word, no direction word or relation to another place and no word of the area's name. A model drafts the
sentences, the code checks below and a blind second reader check them, and the owner approves each area's sentences
(MAINTAINING.md rule 9.3); only then do they reach the episode rows. The sentences are text a method reads.

The file, ``requests.json`` in the area's store folder (``areas``), pinned by sha256 in the area's manifest::

    {"schema_version": "mapnav.area_requests/1", "area": "mlA",
     "sentences": {"<goal id>": "Please take me to the ...", ...},
     "second_reader": {...},                      # the blind second reader's record (free form)
     "approved": {"decision": "<DECISIONS id>", "date": "YYYY-MM-DD"} | null}

A goal's id is its row's ``goal.destination_id`` (a landmark's id, or ``hub``). A file may hold the sentences of only
some of the area's goals (the owner, 28 Oct): each sentence is checked and the file is approved as a whole; a goal
without one stays pending, so its episodes are refused at run time until a file that holds it is approved.
``request_of`` gives a row its sentence only when the file is approved and holds one; ``problems`` is the code check
of one goal's sentence, against the area's ``Names``.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional, Sequence, Set, Tuple

SCHEMA = "mapnav.area_requests/1"
FILE = "requests.json"
FRAME = "Please take me to "
PENDING = "pending: the area's request sentences are not approved yet (owner decision O27)"
WORD_RE = re.compile(r"[^\W_]+")
ARTICLES = frozenset({"the", "a", "an"})
SENTENCE_BREAKS = ".!?;:…。！？"                  # outside the goal's name, any of them ends a sentence
# words that place a goal by direction or by its relation to other places (O27, O50: none of them)
DIRECTION_WORDS = frozenset("""left right north south east west northern southern eastern western northeast northwest
southeast southwest behind beside besides between opposite across toward towards past near nearby nearest next ahead
straight beyond facing adjacent upstairs downstairs front above below beneath underneath alongside among amid within
outside closest farthest furthest after before""".split())
# words of a distance (O27, O50: none): numbers in words and units; any digit is refused as well
DISTANCE_WORDS = frozenset("""zero one two three four five six seven eight nine ten eleven twelve twenty thirty forty
fifty hundred thousand dozen half quarter m km metre metres meter meters kilometre kilometres kilometer kilometers
foot feet ft yard yards mile miles step steps pace paces block blocks minute minutes""".split())


@dataclass(frozen=True)
class Names:
    """What a request sentence is checked against: every label on every level's map as (its text, its target: the id
    of the place it names, a goal's id where it names a goal), of which a goal's own may stand in its sentence once
    (O45) and every other place's may not (O50); and the area's name (``area_name``), whose words it may not hold."""
    labels: Tuple[Tuple[str, Optional[str]], ...] = ()
    area_name: Optional[str] = None


def words(text: str) -> List[str]:
    """The words of a text, case-folded (letters and digits; a hyphen or an apostrophe splits a word)."""
    return WORD_RE.findall(str(text).casefold())


def same_word(a: str, b: str) -> bool:
    """One word, a word and its plural ("s", "es") counted as one."""
    return a == b or a + "s" == b or b + "s" == a or a + "es" == b or b + "es" == a


def same_words(a: Sequence[str], b: Sequence[str]) -> bool:
    return len(a) == len(b) and all(same_word(x, y) for x, y in zip(a, b))


def label_words(text: str) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    """(a label's words, ``words``; what stands between each two of them in its text, a run of white space one
    space)."""
    found = list(WORD_RE.finditer(str(text)))
    return (tuple(m.group().casefold() for m in found),
            tuple(re.sub(r"\s+", " ", str(text)[a.end():b.start()]) for a, b in zip(found, found[1:])))


def goal_name(phrase: str, found: Sequence[re.Match], labels: Sequence[str]) -> Optional[Tuple[int, int]]:
    """Where the goal's name stands in ``phrase`` (its words ``found``), as (first, end) word indices: the longest of
    the goal's ``labels`` whose words stand there in a row with the label's own characters between them
    (``label_words``; a word and its plural are one), at its first place; None where none stands."""
    ws = [m.group().casefold() for m in found]
    for run, gaps in sorted({label_words(text) for text in labels} - {((), ())}, key=lambda r: (-len(r[0]), r)):
        for i in range(len(ws) - len(run) + 1):
            if same_words(ws[i:i + len(run)], run) and all(
                    phrase[found[k].end():found[k + 1].start()] == gaps[k - i] for k in range(i, i + len(run) - 1)):
                return i, i + len(run)
    return None


def other_places(ws: Sequence[str], taken: Set[int], labels: Sequence[str]) -> Tuple[List[str], Set[int]]:
    """(the texts of the other places' ``labels`` that stand in a phrase's words ``ws``, in the order they stand; the
    indices of their words): a label stands where its words stand in a row outside the goal's name (``taken``),
    whatever characters between them (a word and its plural are one)."""
    hits, named = [], set()
    for text in labels:
        run = label_words(text)[0]
        for i in range(len(ws) - len(run) + 1):
            span = set(range(i, i + len(run)))
            if run and not span & taken and same_words(ws[i:i + len(run)], run):
                hits.append((i, text))
                named |= span
    return list(dict.fromkeys(text for _, text in sorted(hits))), named


def problems(sentence, names: Names, goal: str) -> List[str]:
    """What the code check finds wrong with goal ``goal``'s request sentence (empty: it passes): the frame and one
    plain sentence that names something; the goal's name on the map taken out once (``goal_name``), no other place's
    name (``other_places``), and in the rest no sentence break, no digit, no distance or direction word and no word of
    the area's name (a word and its plural are one)."""
    if not isinstance(sentence, str):
        return [f"not a sentence: {sentence!r}"]
    if not sentence.startswith(FRAME) or not sentence.endswith("."):
        return [f"it is not \"{FRAME}...\" ending with one full stop"]
    phrase = sentence[len(FRAME):-1]
    found = list(WORD_RE.finditer(phrase))
    ws = [m.group().casefold() for m in found]
    out = []
    if not set(ws) - ARTICLES:
        out.append("it names nothing after the frame")
    name = goal_name(phrase, found, [text for text, target in names.labels if target == goal])
    taken, rest = set(), phrase
    if name:
        taken = set(range(*name))
        a, b = found[name[0]].start(), found[name[1] - 1].end()
        rest = phrase[:a] + " " * (b - a) + phrase[b:]
    others, named = other_places(ws, taken, [text for text, target in names.labels if target != goal])
    out += [f"it names {text!r}, another place on the map" for text in others]
    if (phrase != phrase.strip() or "  " in phrase or any(ch in phrase for ch in "\n\r\t")
            or any(ch in rest for ch in SENTENCE_BREAKS)):
        out.append("it is more than one plain sentence")
    if any(ch.isdigit() for ch in rest):
        out.append("it holds a digit (a distance or a count)")
    left = [w for k, w in enumerate(ws) if k not in taken | named]
    for w in left:
        if w in DISTANCE_WORDS:
            out.append(f"{w!r} is a distance word")
        if w in DIRECTION_WORDS:
            out.append(f"{w!r} places the goal by direction or by another place")
    area_words = words(names.area_name or "")
    shared = sorted({w for w in left for a in area_words if same_word(w, a)})
    if shared:
        out.append(f"it shares {shared} with the area's name")
    return out


def check_file(doc, goal_ids: Sequence[str], names: Names, area: str) -> List[str]:
    """What is wrong with a request file for the goals ``goal_ids`` of ``area`` (empty: it passes): its form, at
    least one sentence and none for a goal that is not one of ``goal_ids``, and each sentence's code check
    (``problems``, against the area's ``names``). A goal without a sentence is no problem: a file may cover only some
    goals (``request_of``)."""
    if not isinstance(doc, dict) or doc.get("schema_version") != SCHEMA:
        return [f"not a {SCHEMA} document"]
    if doc.get("area") != area:
        return [f"its area is {doc.get('area')!r}, not {area!r}"]
    sentences = doc.get("sentences")
    if not isinstance(sentences, dict):
        return ["it has no sentences object"]
    out = [] if sentences else ["it holds no sentence"]
    out += [f"goal {g}: not a goal of the area's episodes" for g in sentences if g not in goal_ids]
    for g in goal_ids:
        if g in sentences:
            out += [f"goal {g}: {p}" for p in problems(sentences[g], names, g)]
    approved = doc.get("approved")
    if approved is not None and not (isinstance(approved, dict) and isinstance(approved.get("decision"), str)
                                     and approved["decision"] and isinstance(approved.get("date"), str)):
        out.append("approved must be null or {decision: a DECISIONS id, date}")
    return out


def approved(doc: Optional[dict]) -> bool:
    return isinstance(doc, dict) and isinstance(doc.get("approved"), dict) and bool(doc["approved"].get("decision"))


def request_of(doc: Optional[dict], goal_id: str) -> Tuple[Optional[str], str]:
    """(a goal's request sentence, its source): the sentence of an approved request file, else (None, ``PENDING``),
    and (None, its pending words) for a goal the approved file holds no sentence for (a file may cover only some)."""
    if not approved(doc):
        return None, PENDING
    sentence = (doc.get("sentences") or {}).get(goal_id)
    if not isinstance(sentence, str):
        return None, (f"pending: the approved {FILE} of {doc.get('area')} holds no sentence for goal {goal_id} yet "
                      "(owner decision O27)")
    return sentence, f"{FILE} of {doc.get('area')}, approved ({doc['approved']['decision']}, {doc['approved']['date']})"
