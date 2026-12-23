"""Skills: written procedures a model reads, shown at moments a harness declares (harnesses/skills/README.md).

Our models have no file access, so the harness RENDERS a skill's text into the prompt at the moments it declares; the
saved prompt proves the model received it (`prompt_holds`), and the run records name the library by its bundle hash
and say which skill was rendered at which moment with which values (`SkillBundle.record`). No active harness adopts it
yet; its tests run on a fixture library.

The format: one folder per skill, `<root>/<skill_id>/SKILL.md` and nothing else in it, a header between `---` lines
(`id`, the folder's name; `version`, an integer >= 1; `rules`, the call-order rule ids (mapnav_agent.rules) the skill
explains, comma-separated, may be empty; `moments`, the moments it may be shown at), then the text, at most
`MAX_WORDS` words. Rule ids and moments are plain names (`rules.RULE_ID`). Decision: the header holds no word count
(the code derives it; a `words` line is refused as an unknown key).

Placeholders. Numbers enter a skill only through placeholders `{<source>.<field>}` whose fields are declared from the
real value sources (`PLACEHOLDER_FIELDS`): `card`, the robot card's numeric limits (mapnav_toolkit.robot_card
`LIMIT_KINDS` of type float: `max_step_up_m`, ...); `camera`, the camera calibration's scalar fields
(mapnav_toolkit.runtime.CameraCalibration: `camera_height_m`, `pitch_deg`, ...); `map`, the map's scale
(`meters_per_image_width` of the topology's `map_notes.scale_bar`). `placeholder_values(card=, camera=, topology=)`
reads them from those objects. A value is a finite number (never a bool, a string, NaN or an infinity), so the
filled text cannot carry words into the prompt.

The lint (`lint_text`, `lint_skill`) refuses what a general skill must not hold: node ids, area names and landmark
names (generic patterns, and the names of a `Vocabulary`: a map's node ids, labels, names, visible landmarks and
place names, and area names, matched case-insensitively and across plural, hyphen/space/underscore and CamelCase
variants), coordinates, free numbers (any Unicode numeric character outside a placeholder, `½`, `Ⅻ`, `①` and `²`
included, and a spelled-out number next to a unit, "twelve metres"; a spelled-out count without a unit stays
allowed), a placeholder outside `PLACEHOLDER_FIELDS` and any other brace group, and a text over `MAX_WORDS` words.
Decision: a vocabulary entry that is one generic word (`GENERIC_WORDS`: "tree", "road", ...) is skipped, since a
general procedure needs those words; every other map name is refused.

The bundle: `load_bundle(root, plan, vocabulary=, values=, rules=, frozen=)` loads the skills a harness's plan names
(moment -> skill ids) and refuses, before the trip starts and as one `SkillError`: a skill that does not list a moment
it is planned at, fails the lint against `vocabulary` (required and non-empty: a harness passes the vocabulary of its
own parse of the map, `Vocabulary.from_topology`; the library's test passes every area's), names a rule id the
harness's `Rules` does not declare, or holds a placeholder that `values` (source -> field -> number) does not fill
with a finite number; and, given a frozen snapshot (`SkillBundle.freeze`), a library, plan or skill versions that
differ from it. It hashes every file (sha256) and the bundle. During the trip `render(moment, at=)` can refuse only
an impossible state: a moment the harness did not plan (its own bug, never a skill's or a model's).

Rendered blocks. `render` wraps the skills' text between a begin and an end marker that carry the text's sha256
(`<<skills sha256=...>>`, `<<end skills sha256=...>>`); `prompt_holds(prompt, rendered)` finds the block in a saved
prompt exactly once and checks the text between the markers byte for byte against the hash and the rendering, so a
changed, cut or extended block (or one glued to following text) fails.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
from pathlib import Path
import re
import unicodedata
from typing import Any, Mapping, Sequence

from .canonical import canonical_sha256
from .rules import RULE_ID

SKILL_FILE = "SKILL.md"
MAX_WORDS = 150
HEADER_KEYS = ("id", "version", "rules", "moments")
BUNDLE_SCHEMA = "mapnav.skill_bundle/2"
BUNDLE_KEYS = ("schema", "bundle_sha256", "files", "plan", "plan_sha256", "skills")
RECORD_SCHEMA = "mapnav.skill_record/2"

# The placeholder fields, from the real sources (tests/test_skills.py holds them to the toolkit's classes).
PLACEHOLDER_FIELDS: dict[str, tuple[str, ...]] = {
    "card": ("max_slope_deg", "max_step_down_m", "max_step_up_m"),
    "camera": ("camera_height_m", "cx", "cy", "fx", "fy", "height", "pitch_deg", "width", "yaw_offset_deg"),
    "map": ("meters_per_image_width",),
}
SOURCE_WORDS = {"card": "the robot card", "camera": "the camera calibration", "map": "the map's scale"}
PLACEHOLDER = re.compile(r"\{(" + "|".join(re.escape(f"{source}.{name}")
                                            for source, names in PLACEHOLDER_FIELDS.items() for name in names) + r")\}")
BRACES = re.compile(r"\{[^{}]*\}|[{}]")
SKILL_ID = RULE_ID
BLOCK_BEGIN, BLOCK_END = "<<skills", "<<end skills"

# lint codes
TOO_LONG = "too_long"
FREE_NUMBER = "free_number"
COORDINATE = "coordinate"
NODE_ID = "node_id"
AREA_NAME = "area_name"
LANDMARK_NAME = "landmark_name"
PLACEHOLDER_CODE = "placeholder"
LINT_CODES = (TOO_LONG, FREE_NUMBER, COORDINATE, NODE_ID, AREA_NAME, LANDMARK_NAME, PLACEHOLDER_CODE)

_COORDINATE = (re.compile(r"[-+]?\d+(?:\.\d+)?\s*[,;/]\s*[-+]?\d+(?:\.\d+)?"),            # 12.5, 3 / (0.12; 0.4)
               re.compile(r"\b(?:fx|fy|x|y|z|lat|lon)\s*(?:=|:|≈|~)\s*[-+]?\d", re.IGNORECASE))
_NODE_ID = (re.compile(r"\b[A-Za-z]+(?:_[A-Za-z0-9]+)+\b"),       # snake_case identifiers: a_jog, exit_n_carpark_walk
            re.compile(r"\b[A-Za-z]+\d+[A-Za-z0-9]*\b"))           # letters then digits: bldg1, n12
_AREA = re.compile(r"\b[Aa]rea[\s_-]?[A-Z0-9]\b")
_NUMBER_WORD = (r"(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|"
                r"sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|"
                r"thousand|half|quarter|third|dozen)")
_UNIT = (r"(?:(?:kilo|centi|milli)?met(?:re|er)s?|[ckm]?m|degrees?|deg|seconds?|secs?|s|minutes?|mins?|hours?|h|"
         r"pixels?|px|percent|per\s+cent|feet|foot|ft|yards?|miles?|inch(?:es)?)")
_SPELLED_QUANTITY = re.compile(rf"\b{_NUMBER_WORD}(?:[\s-]+(?:and[\s-]+)?{_NUMBER_WORD})*"
                               rf"(?:[\s-]+(?:of|a|an|the))*[\s-]+{_UNIT}\b", re.IGNORECASE)
GENERIC_WORDS = frozenset({"tree", "road", "grass", "house", "lawn", "path", "walkway", "sidewalk", "pavement",
                           "building", "door", "gate", "fence", "wall", "crossing", "kerb", "step", "stair", "ramp",
                           "bench", "sign", "pole", "bush", "hedge"})
_TOKEN = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+")


class SkillError(ValueError):
    """A skill or a bundle that cannot be used as written; the message names the file and what is wrong."""


@dataclass(frozen=True)
class LintIssue:
    code: str
    detail: str

    def __str__(self) -> str:
        return f"{self.code}: {self.detail}"


def _singular(token: str) -> str:
    if len(token) > 3 and token.endswith("ies"):
        return token[:-3] + "y"
    if token.endswith(("sses", "xes", "ches", "shes")):
        return token[:-2]
    if len(token) > 2 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def _tokens(text: str) -> list[tuple[str, int, int]]:
    """The words of a text, lower-case and singular, CamelCase split, with their spans."""
    return [(_singular(m.group().lower()), m.start(), m.end()) for m in _TOKEN.finditer(text)]


def name_key(name: str) -> str:
    """The form a map name is matched by: its words lower-case and singular, joined with nothing between, so
    "Large car parks", "large-car-park", "LargeCarPark" and "large_car_park" share one key."""
    return "".join(t for t, _, _ in _tokens(name))


@dataclass(frozen=True)
class Vocabulary:
    """The names a general skill must not hold: node ids, landmark names (node labels, names and visible landmarks,
    place names) and area names. `from_topology` reads them from a map's topology through the toolkit's reader
    (mapnav_toolkit.maps.MapTopology); `union` joins several."""
    node_ids: tuple[str, ...] = ()
    landmarks: tuple[str, ...] = ()
    areas: tuple[str, ...] = ()

    @classmethod
    def from_topology(cls, topology: Any, areas: Sequence[str] = ()) -> "Vocabulary":
        from mapnav_toolkit.maps import MapTopology
        if not isinstance(topology, MapTopology):
            topology = MapTopology.from_dict(topology)
        nodes = list(topology.nodes.values())
        names = [n.label for n in nodes] + [x for n in nodes for x in n.names]
        names += [x for n in nodes for x in n.visible_landmarks] + [p.name for p in topology.places]
        return cls(tuple(sorted({n.id for n in nodes if n.id})), tuple(sorted({x for x in names if x})),
                   tuple(sorted(set(areas))))

    @classmethod
    def union(cls, *vocabularies: "Vocabulary") -> "Vocabulary":
        return cls(*(tuple(sorted({x for v in vocabularies for x in getattr(v, part)}))
                     for part in ("node_ids", "landmarks", "areas")))

    def __bool__(self) -> bool:
        return bool(self.node_ids or self.landmarks or self.areas)

    def keys(self) -> dict[str, tuple[str, str]]:
        """name key -> (lint code, the name), without the one-word generic names (GENERIC_WORDS)."""
        out: dict[str, tuple[str, str]] = {}
        for code, names in ((LANDMARK_NAME, self.landmarks), (AREA_NAME, self.areas), (NODE_ID, self.node_ids)):
            for name in names:
                words = [t for t, _, _ in _tokens(name)]
                if not words or (len(words) == 1 and words[0] in GENERIC_WORDS):
                    continue
                out["".join(words)] = (code, name)
        return out


def word_count(text: str) -> int:
    return len(text.split())


def _is_numeral(ch: str) -> bool:
    return unicodedata.category(ch).startswith("N")


def _numerals(text: str) -> list[str]:
    """Every run of Unicode numeric characters (decimal digits, "½", "Ⅻ", "①", "²"), a decimal point between two
    of them included."""
    out, i, n = [], 0, len(text)
    while i < n:
        if not _is_numeral(text[i]):
            i += 1
            continue
        j = i + 1
        while j < n and (_is_numeral(text[j]) or (text[j] == "." and j + 1 < n and _is_numeral(text[j + 1]))):
            j += 1
        out.append(text[i:j])
        i = j
    return out


def _vocabulary_issues(text: str, vocabulary: Vocabulary) -> list[LintIssue]:
    keys = vocabulary.keys()
    if not keys:
        return []
    longest = max(len(k) for k in keys)
    tokens = _tokens(text)
    issues = []
    for i in range(len(tokens)):
        joined = ""
        for j in range(i, len(tokens)):
            joined += tokens[j][0]
            if len(joined) > longest:
                break
            if joined in keys:
                code, name = keys[joined]
                issues.append(LintIssue(code, f"{text[tokens[i][1]:tokens[j][2]]!r} (the map's {name!r})"))
    return issues


def lint_text(text: str, vocabulary: Vocabulary = Vocabulary()) -> list[LintIssue]:
    """Every issue of a skill's text, in `LINT_CODES` order; an empty list when the text is general."""
    issues: list[LintIssue] = []
    n = word_count(text)
    if n > MAX_WORDS:
        issues.append(LintIssue(TOO_LONG, f"{n} words; at most {MAX_WORDS}"))
    bare = PLACEHOLDER.sub(" ", text)                       # the text with its accepted placeholders taken out
    hint = f"numbers enter only through placeholders {{{'|'.join(PLACEHOLDER_FIELDS)}.<field>}}"
    issues += [LintIssue(FREE_NUMBER, f"{m!r}: {hint}") for m in _numerals(bare)]
    issues += [LintIssue(FREE_NUMBER, f"{m.group()!r}: a spelled-out quantity; {hint}")
               for m in _SPELLED_QUANTITY.finditer(bare)]
    for pattern in _COORDINATE:
        issues += [LintIssue(COORDINATE, repr(m.group())) for m in pattern.finditer(bare)]
    for pattern in _NODE_ID:
        issues += [LintIssue(NODE_ID, repr(m.group())) for m in pattern.finditer(bare)]
    issues += [LintIssue(AREA_NAME, repr(m.group())) for m in _AREA.finditer(bare)]
    issues += _vocabulary_issues(bare, vocabulary)
    issues += [LintIssue(PLACEHOLDER_CODE, f"{m.group()!r}: placeholders are {{card|camera|map.<field>}} with the "
                                           f"fields of PLACEHOLDER_FIELDS") for m in BRACES.finditer(bare)]
    order = {c: i for i, c in enumerate(LINT_CODES)}
    return sorted(dict.fromkeys(issues), key=lambda i: order[i.code])


@dataclass(frozen=True)
class Skill:
    id: str
    version: int
    rules: tuple[str, ...]
    moments: tuple[str, ...]
    text: str
    sha256: str            # of SKILL.md's bytes

    @property
    def file(self) -> str:
        """Its path inside the library."""
        return f"{self.id}/{SKILL_FILE}"

    @property
    def words(self) -> int:
        return word_count(self.text)

    def placeholders(self) -> tuple[tuple[str, str], ...]:
        """(source, field) of every placeholder, in the order they first appear."""
        return tuple(dict.fromkeys(tuple(p.split(".", 1)) for p in PLACEHOLDER.findall(self.text)))


def lint_skill(skill: Skill, vocabulary: Vocabulary = Vocabulary()) -> list[LintIssue]:
    return lint_text(skill.text, vocabulary)


def _list(value: str) -> tuple[str, ...]:
    return tuple(x.strip() for x in value.split(",") if x.strip())


def parse_skill(text: str, where: str, digest: str = "") -> Skill:
    """A SKILL.md's header and text (`where` names it in a refusal)."""
    lines = text.split("\n")
    if not lines or lines[0].strip() != "---" or "---" not in [x.strip() for x in lines[1:]]:
        raise SkillError(f"{where}: a skill starts with a header between two '---' lines")
    end = 1 + [x.strip() for x in lines[1:]].index("---")
    header: dict[str, str] = {}
    for line in lines[1:end]:
        if not line.strip():
            continue
        key, sep, value = line.partition(":")
        key = key.strip()
        if not sep or key not in HEADER_KEYS or key in header:
            raise SkillError(f"{where}: header line {line!r}: the keys are {', '.join(HEADER_KEYS)}, each once")
        header[key] = value.strip()
    missing = [k for k in HEADER_KEYS if k not in header]
    if missing:
        raise SkillError(f"{where}: the header lacks {', '.join(missing)}")
    if not SKILL_ID.fullmatch(header["id"]):
        raise SkillError(f"{where}: id {header['id']!r} is not lower-case letters, digits and '_'")
    if not re.fullmatch(r"[0-9]+", header["version"]) or int(header["version"]) < 1:
        raise SkillError(f"{where}: version must be a whole number >= 1, not {header['version']!r}")
    rules, moments = _list(header["rules"]), _list(header["moments"])
    if not moments:
        raise SkillError(f"{where}: name the moments the skill may be shown at")
    bad = [x for x in rules + moments if not RULE_ID.fullmatch(x)]
    if bad:
        raise SkillError(f"{where}: {bad} are not plain names (lower-case letters, digits and '_')")
    body = "\n".join(lines[end + 1:]).strip()
    if not body:
        raise SkillError(f"{where}: the skill has no text")
    return Skill(header["id"], int(header["version"]), rules, moments, body, digest)


def load_skill(root: str | Path, skill_id: str) -> Skill:
    """The skill in `<root>/<skill_id>/`: its SKILL.md, the only file the folder may hold."""
    folder = Path(root) / skill_id
    if not SKILL_ID.fullmatch(skill_id) or not folder.is_dir():
        raise SkillError(f"no skill {skill_id!r} in {root}")
    files = sorted(p for p in folder.rglob("*") if p.is_file() or p.is_symlink())
    extra = [p.relative_to(folder).as_posix() for p in files if p != folder / SKILL_FILE]
    if extra:
        raise SkillError(f"skill {skill_id!r}: its folder holds only {SKILL_FILE}, not {extra}")
    path = folder / SKILL_FILE
    if not path.is_file() or path.is_symlink():
        raise SkillError(f"skill {skill_id!r}: no {SKILL_FILE} (a regular file)")
    data = path.read_bytes()
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise SkillError(f"skill {skill_id!r}: {SKILL_FILE} is not UTF-8") from None
    skill = parse_skill(text, f"skill {skill_id!r}", hashlib.sha256(data).hexdigest())
    if skill.id != skill_id:
        raise SkillError(f"skill {skill_id!r}: its header says id {skill.id!r}; the folder's name is the id")
    return skill


def library_ids(root: str | Path) -> tuple[str, ...]:
    """The skill folders of a library (every folder of `root`)."""
    return tuple(sorted(p.name for p in Path(root).iterdir() if p.is_dir()))


def _require_vocabulary(vocabulary: Any) -> Vocabulary:
    if not isinstance(vocabulary, Vocabulary) or not vocabulary:
        raise SkillError("the lint needs a map vocabulary with names (Vocabulary.from_topology of the harness's own "
                         "parse of the map); an empty one checks no map")
    return vocabulary


def lint_library(root: str | Path, vocabulary: Vocabulary) -> dict[str, list[str]]:
    """Every skill of a library that fails to load or to lint, with its issues; empty when all are clean."""
    vocabulary = _require_vocabulary(vocabulary)
    out = {}
    for skill_id in library_ids(root):
        try:
            issues = [str(i) for i in lint_skill(load_skill(root, skill_id), vocabulary)]
        except SkillError as exc:
            issues = [str(exc)]
        if issues:
            out[skill_id] = issues
    return out


def bundle_sha256(files: Mapping[str, str]) -> str:
    """The bundle's hash: sha256 of the sorted (path, file sha256) pairs as canonical JSON."""
    return canonical_sha256(sorted(files.items()))


def _finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def placeholder_values(*, card: Any = None, camera: Any = None, topology: Any = None) -> dict[str, dict[str, Any]]:
    """The values the placeholders may take, read from the real sources: a robot card's numeric limits
    (mapnav_toolkit.robot_card.RobotCard), a camera calibration's scalar fields (mapnav_toolkit.runtime.
    CameraCalibration) and a map's scale (mapnav_toolkit.maps.MapTopology, `map_notes.scale_bar`). A source the card
    or the map does not give (a limit a card leaves out, a map with no scale bar) is left out, never guessed."""
    out: dict[str, dict[str, Any]] = {}
    if card is not None:
        out["card"] = {name: card.limits[name].value for name in PLACEHOLDER_FIELDS["card"] if name in card.limits}
    if camera is not None:
        out["camera"] = {name: getattr(camera, name) for name in PLACEHOLDER_FIELDS["camera"]}
    if topology is not None:
        scale = topology.map_notes.get("scale_bar") or {}
        value = scale.get("meters_per_image_width")
        out["map"] = {} if value is None else {"meters_per_image_width": value}
    return out


def _check_values(values: Any) -> dict[str, dict[str, int | float]]:
    if values is None:
        return {}
    if not isinstance(values, Mapping):
        raise SkillError(f"placeholder values map a source to its fields, not {values!r}")
    out: dict[str, dict[str, int | float]] = {}
    for source, given in values.items():
        if source not in PLACEHOLDER_FIELDS or not isinstance(given, Mapping):
            raise SkillError(f"placeholder values: {source!r} is not a source ({', '.join(PLACEHOLDER_FIELDS)}) "
                             f"with a map of fields")
        for name, value in given.items():
            if name not in PLACEHOLDER_FIELDS[source]:
                raise SkillError(f"placeholder values: {source}.{name} is not a field of {SOURCE_WORDS[source]} "
                                 f"({', '.join(PLACEHOLDER_FIELDS[source])})")
            if not _finite_number(value):
                raise SkillError(f"placeholder values: {source}.{name} must be a finite number, not {value!r}")
        out[source] = dict(given)
    return out


def _format_number(value: int | float) -> str:
    return str(value) if isinstance(value, int) else repr(float(value))


def _block(body: str) -> str:
    digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
    return f"{BLOCK_BEGIN} sha256={digest}>>\n{body}\n{BLOCK_END} sha256={digest}>>"


@dataclass(frozen=True)
class Rendered:
    moment: str
    text: str          # the block to put in the prompt: the markers and the body
    body: str          # the skills' text between the markers
    entry: dict


def prompt_holds(prompt_text: str, rendered: Rendered) -> bool:
    """Whether a saved prompt holds the rendered block exactly once, its text between the markers being the
    rendered text byte for byte, with the sha256 the markers and the record entry name, and the end marker closing
    a line (or the prompt)."""
    digest = rendered.entry.get("text_sha256") if isinstance(rendered.entry, Mapping) else None
    if not isinstance(digest, str) or hashlib.sha256(rendered.body.encode("utf-8")).hexdigest() != digest:
        return False
    begin, end = f"{BLOCK_BEGIN} sha256={digest}>>\n", f"\n{BLOCK_END} sha256={digest}>>"
    if prompt_text.count(begin) != 1 or prompt_text.count(end) != 1:
        return False
    start = prompt_text.index(begin) + len(begin)
    stop = prompt_text.find(end, start)
    if stop < 0:
        return False
    after = prompt_text[stop + len(end):stop + len(end) + 1]
    inner = prompt_text[start:stop]
    return after in ("", "\n") and inner == rendered.body \
        and hashlib.sha256(inner.encode("utf-8")).hexdigest() == digest


def _plan_dict(plan: Mapping[str, Sequence[str]]) -> dict[str, list[str]]:
    return {m: list(ids) for m, ids in sorted(plan.items())}


@dataclass
class SkillBundle:
    """The skills a harness declared, by moment; their file hashes and the bundle hash; the placeholder values
    checked at load; what was rendered."""
    skills: dict[str, Skill]
    plan: dict[str, tuple[str, ...]]
    files: dict[str, str]
    values: dict[str, dict[str, int | float]] = field(default_factory=dict)
    frozen: str | None = None
    rendered: list[dict] = field(default_factory=list)

    @property
    def sha256(self) -> str:
        return bundle_sha256(self.files)

    @property
    def plan_sha256(self) -> str:
        return canonical_sha256(_plan_dict(self.plan))

    def render(self, moment: str, at: Any = None) -> Rendered:
        """The block of the skills planned at `moment`, placeholders filled from the values checked at load, each
        skill under its own heading; the record keeps the moment, the skills, the text's sha256, the values filled
        and `at` (the harness's label for the call, such as a stop id). Refuses only a moment not in the plan (the
        harness's bug)."""
        if moment not in self.plan:
            raise SkillError(f"moment {moment!r} is not in the plan; planned: {sorted(self.plan)}")
        parts, used = [], {}
        for skill_id in self.plan[moment]:
            skill = self.skills[skill_id]

            def fill(m: re.Match) -> str:
                source, name = m.group(1).split(".", 1)
                value = self.values[source][name]
                used[m.group(1)] = value
                return _format_number(value)
            parts.append(f"Skill {skill.id} (version {skill.version}):\n{PLACEHOLDER.sub(fill, skill.text)}")
        body = "\n\n".join(parts)
        entry = {"moment": moment, "skills": list(self.plan[moment]),
                 "text_sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
                 "values": dict(sorted(used.items())), "at": at}
        self.rendered.append(entry)
        return Rendered(moment, _block(body), body, dict(entry, values=dict(entry["values"])))

    def freeze(self) -> dict:
        """The frozen snapshot a comparison run names: the bundle hash and every file's hash, the plan and its
        hash, and every skill's version."""
        return {"schema": BUNDLE_SCHEMA, "bundle_sha256": self.sha256, "files": dict(sorted(self.files.items())),
                "plan": _plan_dict(self.plan), "plan_sha256": self.plan_sha256,
                "skills": {i: s.version for i, s in sorted(self.skills.items())}}

    def record(self) -> dict:
        """The run record's entry: the bundle hash, the plan, every skill's file and hash, the placeholder values,
        the frozen snapshot it was checked against, and which skills were rendered at which moment."""
        return {"schema": RECORD_SCHEMA, "bundle_sha256": self.sha256, "plan": _plan_dict(self.plan),
                "plan_sha256": self.plan_sha256, "frozen_bundle_sha256": self.frozen,
                "values": {s: dict(sorted(v.items())) for s, v in sorted(self.values.items())},
                "skills": [{"id": s.id, "version": s.version, "file": s.file, "sha256": s.sha256,
                            "rules": list(s.rules)} for _, s in sorted(self.skills.items())],
                "rendered": [dict(e) for e in self.rendered]}


def check_frozen(files: Mapping[str, str], frozen: Any, *, plan: Mapping[str, Sequence[str]],
                 skills: Mapping[str, int]) -> str:
    """The frozen snapshot's bundle hash when `files`, `plan` and the skill versions `skills` are exactly its own;
    else a SkillError naming every difference."""
    if not isinstance(frozen, Mapping) or frozen.get("schema") != BUNDLE_SCHEMA:
        raise SkillError(f"not a frozen skill bundle (schema {BUNDLE_SCHEMA})")
    unknown, missing_keys = sorted(set(frozen) - set(BUNDLE_KEYS)), [k for k in BUNDLE_KEYS if k not in frozen]
    if unknown or missing_keys:
        raise SkillError(f"a frozen skill bundle has exactly the keys {list(BUNDLE_KEYS)}: unknown {unknown}, "
                         f"missing {missing_keys}")
    want = frozen["files"]
    if not isinstance(want, Mapping) or bundle_sha256(want) != frozen["bundle_sha256"]:
        raise SkillError("the frozen snapshot's bundle_sha256 is not the hash of its files")
    if not isinstance(frozen["plan"], Mapping) or canonical_sha256(frozen["plan"]) != frozen["plan_sha256"]:
        raise SkillError("the frozen snapshot's plan_sha256 is not the hash of its plan")
    changed = sorted(p for p in set(want) & set(files) if want[p] != files[p])
    missing, extra = sorted(set(want) - set(files)), sorted(set(files) - set(want))
    plan_differs = canonical_sha256(_plan_dict(plan)) != frozen["plan_sha256"]
    versions_differ = sorted(i for i in set(skills) | set(frozen["skills"] or {})
                             if (frozen["skills"] or {}).get(i) != skills.get(i))
    if changed or missing or extra or plan_differs or versions_differ:
        raise SkillError(f"the skills differ from the frozen bundle {str(frozen['bundle_sha256'])[:12]}: changed "
                         f"{changed}, missing {missing}, not frozen {extra}, plan "
                         f"{'differs' if plan_differs else 'same'}, versions differ {versions_differ}")
    return str(frozen["bundle_sha256"])


def load_bundle(root: str | Path, plan: Mapping[str, Sequence[str]], *, vocabulary: Vocabulary,
                values: Mapping[str, Mapping[str, Any]] | None = None, rules: Any = None,
                frozen: Mapping | None = None) -> SkillBundle:
    """The skills `plan` (moment -> skill ids) names, from the library at `root`: each loaded, linted against
    `vocabulary`, shown only at moments its header lists, naming only rule ids of `rules` (a mapnav_agent.rules.Rules,
    when given), every placeholder filled by `values` with a finite number, and, given `frozen`, the library, plan
    and versions exactly as frozen. Every refusal is one SkillError, before the trip starts."""
    vocabulary = _require_vocabulary(vocabulary)
    if not isinstance(plan, Mapping) or not plan:
        raise SkillError("a skill plan maps each moment to the skills shown at it")
    norm: dict[str, tuple[str, ...]] = {}
    for moment, ids in plan.items():
        ids = (ids,) if isinstance(ids, str) else tuple(ids)
        if not isinstance(moment, str) or not RULE_ID.fullmatch(moment) or not ids or len(set(ids)) != len(ids):
            raise SkillError(f"plan moment {moment!r}: a plain name with one or more distinct skill ids, not {ids!r}")
        norm[moment] = ids
    checked = _check_values(values)
    skills = {i: load_skill(root, i) for i in sorted({i for ids in norm.values() for i in ids})}
    problems = []
    for moment, ids in norm.items():
        problems += [f"skill {i!r} is not to be shown at {moment!r} (its moments: {', '.join(skills[i].moments)})"
                     for i in ids if moment not in skills[i].moments]
    for skill in skills.values():
        problems += [f"skill {skill.id!r}: {issue}" for issue in lint_skill(skill, vocabulary)]
        if rules is not None:
            unknown = sorted(set(skill.rules) - set(rules.ids))
            if unknown:
                problems.append(f"skill {skill.id!r} names rules {unknown} that harness {rules.harness!r} does not "
                                f"declare")
        problems += [f"skill {skill.id!r}: no value for {{{source}.{name}}} ({SOURCE_WORDS[source]} does not give "
                     f"it)" for source, name in skill.placeholders() if name not in checked.get(source, {})]
    if problems:
        raise SkillError("; ".join(problems))
    files = {s.file: s.sha256 for s in skills.values()}
    frozen_sha = (check_frozen(files, frozen, plan=norm, skills={i: s.version for i, s in skills.items()})
                  if frozen is not None else None)
    return SkillBundle(skills, norm, files, checked, frozen_sha)
