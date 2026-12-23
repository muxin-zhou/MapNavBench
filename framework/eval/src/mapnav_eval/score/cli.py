"""``python -m mapnav_eval.score``: score one episode from its score inputs.

    python -m mapnav_eval.score SCORE_INPUTS.json [--results results.jsonl]

``SCORE_INPUTS.json`` (the runner writes it as ``<run>/evaluation/score_inputs.json``) holds what ``score_episode``
needs: ``record`` (the run fields), ``truth_dir``, ``gt_dir``, ``topology`` (a path), ``purpose``, ``init_gate``,
``committed_node``, ``localizations``, ``events`` (the method's events.jsonl, a path: the blind-arrival column reads
it, ``events.read_events``; missing or an old stream: that column is not recorded; malformed: a scoring refusal) and
``localization_record`` (report.json's, for a run whose localizations are optional and recorded, fw-19; the failure
reason reads its ``never_localized`` and ``first_wrong``; absent in older inputs) and ``room_zone`` (a path: the run's
room zone file, which a room goal needs, fw-27 (4); absent in older inputs) with ``room_zone_geometry`` (the content
digest of the geometry product the runner planned the run on, which the zone must be of).
Relative paths are relative to the file. The document is checked before
anything is scored (``read_score_inputs``: its keys and their types, the record against the record schema). The
scored record and its scoring meta are written next to the inputs (``episode_record.json``, ``episode_scoring.json``;
a rescore keeps the values of the record it replaces beside the new ones, ``metrics.with_previous``);
with ``--results`` one line is appended to that results file. The runner scores through ``score_inputs``, so a
re-score runs the same code. A scoring refusal (no frozen reference, no front nodes from the GT graph, an ineligible
goal, an area without success zones, no pinned band raster or area rule in a comparison, a goal tree or an area
manifest's scoring block it cannot read, an events.jsonl that is there but malformed, a room goal without its room
zone or with another run's) is not an episode outcome:
the episode is not scored until the scoring is fixed. It prints one line: the run id, success next to false arrival
(``episode.false_arrival``) and blind arrival, the declared arrival, the distance, the SPL and the first localization. The command
refuses a scoring refusal, an inputs file it cannot read and a document that is not score inputs, in one line with
exit status 2 (``mapnav_eval.exits``).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from ..exits import RefusingParser, refuse
from .episode import (SCORED_PURPOSES, AreaRuleError, BandRasterError, FrozenReferenceError, GoalIneligibleError,
                      SuccessZonesError, TruthSourceError, WorldRungError, append_result, score_episode,
                      scoring_meta)
from .events import EventsStreamError, read_events
from .metrics import with_previous
from .record import validate
from .refusal import SpecRefused
from .room_zone import RoomZoneError

# SpecRefused: a goal tree (goals.GoalSpecError) or an area manifest's scoring block (area_scoring.AreaScoringError);
# EventsStreamError: an events.jsonl the inputs name that is there but cannot be read (events.read_stream)
REFUSALS = (AreaRuleError, BandRasterError, FrozenReferenceError, GoalIneligibleError, SuccessZonesError,
            TruthSourceError, WorldRungError, SpecRefused, EventsStreamError, RoomZoneError)
RECORD_FILE, META_FILE = "episode_record.json", "episode_scoring.json"
# The keys of a score-inputs document and the types of their values (the first two are required).
INPUT_TYPES = {"record": dict, "truth_dir": str, "gt_dir": (str, type(None)), "topology": (str, type(None)),
               "purpose": str, "init_gate": (dict, type(None)), "committed_node": (str, type(None)),
               "localizations": (list, type(None)), "events": (str, type(None)),
               "localization_record": (dict, type(None)), "room_zone": (str, type(None)),
               "room_zone_geometry": (str, type(None))}
REQUIRED_INPUTS = ("record", "truth_dir")
# The status of setting U's start check for a map-free harness (mapnav_runner.gate.NOT_APPLICABLE): the one init gate
# whose ``pass`` is null. ``score_episode`` fails success only on ``pass`` false, so any other gate with a null or
# missing ``pass`` would score as passed; ``read_score_inputs`` refuses it.
GATE_NOT_APPLICABLE = "not_applicable"
GATE_UNJUDGED = "unjudged"       # P24: a gate the evaluation side could not judge (start_check.GATE_UNJUDGED)


class ScoreInputsError(ValueError):
    """A document that is not score inputs (``read_score_inputs``)."""


def read_score_inputs(path) -> dict:
    """The score inputs in a file, checked before anything is scored: a JSON object with ``record`` (a record the record
    schema accepts) and ``truth_dir``, its other keys among ``INPUT_TYPES``, every value of its key's type, the purpose
    one the scorer scores for and every localization an object. Anything else raises ScoreInputsError."""
    spec = json.loads(Path(path).read_text())
    if not isinstance(spec, dict):
        raise ScoreInputsError(f"not a JSON object of score inputs but a {type(spec).__name__}")
    missing, unknown = [k for k in REQUIRED_INPUTS if k not in spec], sorted(set(spec) - set(INPUT_TYPES))
    if missing or unknown:
        raise ScoreInputsError(f"score inputs need {list(REQUIRED_INPUTS)} and take only {list(INPUT_TYPES)} "
                               f"(missing {missing}, unknown {unknown})")
    wrong = [f"{k} ({type(v).__name__})" for k, v in spec.items() if not isinstance(v, INPUT_TYPES[k])]
    if wrong:
        raise ScoreInputsError(f"values of the wrong type: {', '.join(wrong)}")
    if "purpose" in spec and spec["purpose"] not in SCORED_PURPOSES:
        raise ScoreInputsError(f"purpose must be one of {list(SCORED_PURPOSES)}, not {spec['purpose']!r}")
    if any(not isinstance(item, dict) for item in spec.get("localizations") or []):
        raise ScoreInputsError("localizations must be objects ({\"t_s\", \"node\"})")
    located = spec.get("localization_record")
    if located is not None and not (isinstance(located.get("never_localized"), bool)
                                    and (located.get("first_wrong") is None
                                         or isinstance(located.get("first_wrong"), bool))):
        raise ScoreInputsError("localization_record must hold never_localized (true or false) and first_wrong (true, "
                               "false or null), as mapnav_runner.scoring.recorded_localizations writes it")
    gate = spec.get("init_gate")
    if gate is not None and not (isinstance(gate.get("pass"), bool)
                                 or (gate.get("pass") is None and gate.get("status") in (GATE_NOT_APPLICABLE,
                                                                                          GATE_UNJUDGED))):
        raise ScoreInputsError(f"init_gate's pass must be true or false, or null with status "
                               f"{GATE_NOT_APPLICABLE!r} (a map-free harness in setting U), not "
                               f"{gate.get('pass')!r} with status {gate.get('status')!r}")
    errors = validate(spec["record"])
    if errors:
        raise ScoreInputsError("its record does not validate: " + "; ".join(errors[:5]))
    return spec


def _read_prior(folder: Path):
    """(the scored record already in ``folder``, the sha256 of the scorer that scored it, or None) for a rescore; None
    when nothing was scored there, or what is there cannot be read (then nothing is kept: it was not a record)."""
    try:
        prior = json.loads((folder / RECORD_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    try:
        sha = json.loads((folder / META_FILE).read_text(encoding="utf-8")).get("sha256")
    except (OSError, ValueError, AttributeError):
        sha = None
    return (prior, sha) if isinstance(prior, dict) else None


def score_inputs(path, results: Optional[Path] = None) -> dict:
    """Score the episode a score-inputs file describes (``read_score_inputs``); write the record and its meta beside
    it; return the record."""
    path = Path(path)
    spec = read_score_inputs(path)

    def resolve(p):
        return None if p is None else (path.parent / p).resolve()

    topology = resolve(spec.get("topology"))
    rec, P = score_episode(spec["record"], resolve(spec["truth_dir"]), gt_dir=resolve(spec.get("gt_dir")),
                           topology=None if topology is None else json.loads(topology.read_text()),
                           purpose=spec.get("purpose", "comparison"), init_gate=spec.get("init_gate"),
                           committed_node=spec.get("committed_node"), localizations=spec.get("localizations"),
                           events=None if spec.get("events") is None else read_events(resolve(spec["events"])),
                           localization_record=spec.get("localization_record"),
                           room_zone=resolve(spec.get("room_zone")),
                           room_zone_geometry=spec.get("room_zone_geometry"))
    prior = _read_prior(path.parent)
    if prior is not None:                    # a rescore: the old values stay beside the new (metrics.with_previous)
        rec["metrics"] = with_previous(rec["metrics"], rec, *prior)
    errs = validate(rec)
    if errs:
        raise ValueError("the scored record does not validate:\n" + "\n".join(errs))
    if results is not None:                  # first: a results file that refuses the record leaves no file behind
        append_result(rec, Path(results), P)
    (path.parent / RECORD_FILE).write_text(json.dumps(rec, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    (path.parent / META_FILE).write_text(json.dumps(scoring_meta(P), indent=1) + "\n", encoding="utf-8")
    return rec


def main(argv=None):
    ap = RefusingParser(prog="python -m mapnav_eval.score", description=__doc__.split("\n\n")[0])
    ap.add_argument("inputs", help="score_inputs.json (the runner writes <run>/evaluation/score_inputs.json)")
    ap.add_argument("--results", default=None, help="append the scored record to this results file (JSON lines)")
    a = ap.parse_args(argv)
    try:
        rec = score_inputs(a.inputs, None if a.results is None else Path(a.results))
    except REFUSALS as exc:
        refuse(f"not scored (fix the scoring and re-run it): {type(exc).__name__}: {exc}")
    except (OSError, json.JSONDecodeError, ScoreInputsError) as exc:   # an inputs file (or a file it names) missing or
        refuse(f"{a.inputs}: {type(exc).__name__}: {exc}")                # unreadable, or not score inputs
    o = rec["outcome"]
    blind = ((rec.get("metrics") or {}).get("values") or {}).get("blind_arrival") or {}
    print(json.dumps({"run_id": rec["ids"]["run_id"], "success": o["success"], "false_arrival": o["false_arrival"],
                      "blind_arrival": blind.get("value"),
                      "declared_arrival": o["declared_arrival"], "d_footprint_m": o["d_footprint_m"],
                      "spl": o["spl"], "initial": rec["localization"]["initial"]}))
    return rec
