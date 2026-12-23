"""The clean round's trip set and marks, derived from one judgment table (``mapnav_runner.trip_set``; clean round W2,
18 Dec 2026). The rule is in docs/CLEAN_ROUND_TRIP_SET.md. The driver's check before a paid run refuses a plan whose
main trips are not the derived set, or that lists a marked trip. The table names the rows it judged, and a store
whose rows changed since is found. Trip ids and anonymous goal keys only."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import random
import subprocess
from pathlib import Path

import pytest

from mapnav_runner import trip_set as TS

ROOT = Path(__file__).resolve().parents[3]
STORE = os.environ.get("MAPNAV_MARKS_STORE")        # a sealed areas folder, as for test_zones_held.py
AREA_SLOTS = {"BUDAPEST1": 6, "I13": 6, "T1": 12, "D": 12, "I24": 12, "I36": 12}
DECISION = "decided by the lead of the repair"


WALKED = "c" * 40                                   # the commit the fixture's free walks ran on


def ok_levels(rule6="n/a"):
    return {L: {"rule1": "ok", "rule3": "ok", "rule6": rule6} for L in TS.LEVELS}


def judgment():
    """Every trip sound; an area of 12 slots has six goals, slots s and s + 6 sharing one, an area of 6 has three,
    slots s and s + 3 sharing one."""
    trips = {}
    for a, n in AREA_SLOTS.items():
        for s in range(1, n + 1):
            trips[f"{a}-{s:04d}"] = {"goal": f"{a}-G{(s - 1) % (n // 2) + 1}", "free_walk": "arrived",
                                     "walk_commit": WALKED, "levels": ok_levels()}
    return {"schema": TS.JUDGMENT_SCHEMA, "head": "a" * 40, "walks_heads": [WALKED], "texts": "b" * 8,
            "store": "store_of_record", "rows": {f"ml{a}": "0" * 64 for a in AREA_SLOTS},
            "tables": {f"ml{a}": "2" * 64 for a in AREA_SLOTS}, "import_log": "1" * 64, "decision": DECISION,
            "trips": trips}


def fail(doc, trip, level, rule):
    doc["trips"][trip]["levels"][level][rule] = "fail"
    return doc


def walk(doc, trip, result):
    """The trip's free walk: "arrived", "failed" or None (not judged: no walk, so no commit)."""
    doc["trips"][trip].update(free_walk=result, walk_commit=None if result is None else WALKED)
    return doc


def test_the_set_rule_on_a_judgment():
    """The exact maps decide, the sketches are described: a rule that fails on L0 or L1 puts the trip out; on L2, L3
    or L4 the trip stays, whichever rule fails. A free walk that did not arrive, or is not judged, puts it out. At
    most two trips per goal; a goal whose draft trips are all out gets its lowest sound own-draw slot; T1-0001's
    goal stays out."""
    doc = judgment()
    base = TS.derived_trip_set(doc)
    assert len(base) == 35 and "T1-0007" not in base             # T1-0007 shares T1-0001's goal (DECISIONS O110)
    assert all(TS.is_draft(t) for t in base)
    assert TS.OUT_LEVELS == {rule: ("L0", "L1") for rule in TS.RULES}
    for rule in TS.RULES:
        for level in TS.LEVELS:
            out = level in ("L0", "L1")
            got = TS.derived_trip_set(fail(judgment(), "D-0008", level, rule))
            assert ("D-0008" not in got) is out, (level, rule)
    every_sketch = judgment()                     # every rule failing on every sketch: still in, a row property
    for rule in TS.RULES:
        for level in ("L2", "L3", "L4"):
            fail(every_sketch, "D-0008", level, rule)
    assert "D-0008" in TS.derived_trip_set(every_sketch) and "D-0008" not in TS.derived_marked(every_sketch)
    for result in ("failed", None):
        doc = walk(judgment(), "I36-0009", result)
        got = TS.derived_trip_set(doc)
        assert "I36-0009" not in got and "I36-0003" in got      # its goal's own-draw slot comes in
        assert TS.trip_reasons(doc)["I36-0003"].startswith("in: own draw")
    doc = judgment()
    doc["trips"]["D-0008"]["goal"] = doc["trips"]["D-0009"]["goal"] = "D-G1"   # D-G1: slots 1, 7, 8, 9
    why = TS.trip_reasons(doc)
    assert why["D-0007"] == why["D-0008"] == "in: a sound draft trip"
    assert why["D-0009"].startswith("out: sound draft trip 3 of its goal")
    assert why["D-0002"] == "in: own draw, the lowest sound slot of a sound goal no sound draft trip reaches"


def test_the_marks_are_derived_from_the_same_judgment_and_never_mark_a_trip_of_the_set():
    """The cross test: no trip in the set is marked; a trip out because it is not sound, or because its goal is a
    known unsound one, is marked with the rules and levels that put it out; a sound trip out only by the per-goal
    limit or the own-draw rule is not marked."""
    doc = fail(fail(judgment(), "I24-0011", "L0", "rule3"), "I24-0011", "L2", "rule6")
    walk(doc, "I24-0004", "failed")
    marks = TS.derived_marks(doc)
    assert sorted(marks) == sorted(AREA_SLOTS)
    marked = {f"{a}-{m['slot']:04d}" for a, ms in marks.items() for m in ms}
    assert marked == {"I24-0011", "I24-0004", "T1-0001", "T1-0007"}
    assert not marked & set(TS.derived_trip_set(doc))
    why = {f"{a}-{m['slot']:04d}": m["why"] for a, ms in marks.items() for m in ms}
    assert why["I24-0011"].startswith("rule 3 fails on L0")      # rule 6 on L2 is a row property: not named
    assert why["I24-0004"].startswith("its free walk did not arrive")
    assert "DECISIONS O110" in why["T1-0001"] and "DECISIONS O110" in why["T1-0007"]
    assert all(m["decision"] == DECISION for ms in marks.values() for m in ms)
    sound_but_out = [t for t, w in TS.trip_reasons(doc).items() if w.startswith("out") and t not in marked]
    assert sound_but_out and all(TS.trip_sound(doc["trips"][t])[0] for t in sound_but_out)


def test_the_marks_command_takes_a_final_judgment_or_with_second_draw_one_that_judges_no_walk(tmp_path, capsys):
    """Review D, G4, as the lead ruled on 19 Dec: the marks of the final draw come from a final judgment only, and
    those of the second draw (the marks the rules alone ask for) from a judgment that judges no walk yet, named so
    with ``--second-draw``. A judgment with some walks judged and some not gives no marks either way: exit 1, and
    nothing on stdout."""
    path = tmp_path / "judgment.json"

    def marks(doc, *flag):
        path.write_text(json.dumps(doc))
        code = TS.main(["marks", str(path), *flag])
        out, err = capsys.readouterr()
        return code, out, err

    def marked(out):
        return {f"{a}-{m['slot']:04d}" for a, ms in json.loads(out).items() for m in ms}

    none = fail(judgment(), "I24-0011", "L0", "rule3")          # (a) no walk judged yet: the second draw's
    none["walks_heads"] = []
    for t in none["trips"]:
        walk(none, t, None)
    waiting = TS.unjudged_walks(none)
    code, out, err = marks(none)
    assert (code, out) == (1, "") and f"is not final: {len(waiting)} trips that pass the rules have no judged" in err
    assert "printed with --second-draw" in err
    code, out, err = marks(none, "--second-draw")
    assert (code, err) == (0, "") and json.loads(out) == json.loads(json.dumps(TS.derived_marks(none)))
    assert marked(out) == {"I24-0011", "T1-0001", "T1-0007"}         # the rules' marks and the goal kept out

    some = walk(copy.deepcopy(none), "I24-0008", "failed")      # (b) some walks judged, some not
    some["walks_heads"] = [WALKED]
    assert TS.judgment_problems(some) == [] and len(TS.unjudged_walks(some)) == len(waiting) - 1
    code, out, err = marks(some)
    assert (code, out) == (1, "") and f"is not final: {len(waiting) - 1} trips that pass the rules" in err
    code, out, err = marks(some, "--second-draw")
    assert (code, out) == (1, "") and "judges 1 free walks (I24-0008)" in err

    final = walk(fail(judgment(), "I24-0011", "L0", "rule3"), "I24-0008", "failed")      # (c) final
    assert TS.unjudged_walks(final) == []
    code, out, err = marks(final)
    assert (code, err) == (0, "") and marked(out) == TS.derived_marked(final)
    assert marked(out) == {"I24-0008", "I24-0011", "T1-0001", "T1-0007"}
    code, out, err = marks(final, "--second-draw")
    assert (code, out) == (1, "") and f"judges {len(final['trips'])} free walks" in err


def test_a_judgment_table_s_schema():
    """The header (head, the walks' commits, texts, store, rows and tables by sha256, import log, decision) and every
    trip with its goal key, all five levels' three results, its free walk and the commit that walk ran on; every slot
    of each area; goal keys numbered by lowest slot. The header's walks' commits are exactly the ones the trips
    name."""
    assert TS.judgment_problems(judgment()) == []
    for change, said in (
            (lambda d: d.pop("import_log"), "lacks import_log"),
            (lambda d: d.update(extra=1), "unknown key extra"),
            (lambda d: d.update(head="HEAD"), "head must be a commit"),
            (lambda d: d["rows"].pop("mlI36"), "rows must give each of the six areas"),
            (lambda d: d["rows"].update(mlD="xyz"), "rows must give each of the six areas"),
            (lambda d: d["tables"].pop("mlT1"), "tables must give each of the six areas"),
            (lambda d: d.pop("walks_heads"), "lacks walks_heads"),
            (lambda d: d.update(walks_heads="the head"), "walks_heads must list the commits"),
            (lambda d: d.update(walks_heads=[WALKED[:8]]), "walks_heads must list the commits"),
            (lambda d: d.update(walks_heads=[]), "walks_heads must be exactly the commits the trips' walks name"),
            (lambda d: d["trips"]["D-0005"].update(walk_commit=None), "D-0005: walk_commit must be the full commit"),
            (lambda d: d["trips"]["D-0005"].update(walk_commit=WALKED[:8]), "D-0005: walk_commit must be the full"),
            (lambda d: d["trips"]["D-0005"].update(walk_commit="d" * 40), "walks_heads must be exactly the commits"),
            (lambda d: d["trips"]["D-0005"].update(free_walk=None), "D-0005: walk_commit must be the full commit"),
            (lambda d: d["trips"].pop("D-0005"), "every slot of D from 1 without a gap"),
            (lambda d: d["trips"]["D-0005"].update(goal="I24-G1"), "anonymous key of its area"),
            (lambda d: d["trips"]["D-0002"].update(goal="D-G6"), "in the order of each goal's lowest slot"),
            (lambda d: d["trips"]["D-0005"]["levels"].pop("L4"), "levels must be L0, L1, L2, L3, L4"),
            (lambda d: d["trips"]["D-0005"]["levels"]["L2"].update(rule1="n/a"), "D-0005 L2: must give"),
            (lambda d: d["trips"]["D-0005"].update(free_walk="yes"), "free_walk must be one of"),
            (lambda d: d["trips"].update({"X-0001": {}}), "not a trip id of the six areas")):
        doc = judgment()
        change(doc)
        assert any(said in p for p in TS.judgment_problems(doc)), said
        with pytest.raises(ValueError, match="the judgment table is refused"):
            TS.derived_trip_set(doc)


def test_a_judgment_with_no_walk_yet_names_no_walks_commit():
    """A provisional table: no trip has a free walk, and it names no walks' commit. Walks of two commits: the table
    names both, sorted, each trip its own."""
    doc = judgment()
    doc["walks_heads"] = []
    for t in doc["trips"]:
        walk(doc, t, None)
    assert TS.judgment_problems(doc) == [] and TS.derived_trip_set(doc) == []
    waiting = TS.unjudged_walks(doc)               # every trip but the two of the goal kept out (T1-0001's)
    assert len(waiting) == len(doc["trips"]) - 2 and not {"T1-0001", "T1-0007"} & set(waiting)
    two = judgment()
    two["trips"]["I24-0005"]["walk_commit"] = two["trips"]["I24-0008"]["walk_commit"] = "e" * 40
    assert any("walks_heads must be exactly" in p for p in TS.judgment_problems(two))
    two["walks_heads"] = [WALKED, "e" * 40]
    assert TS.judgment_problems(two) == []
    two["walks_heads"] = ["e" * 40, WALKED]
    assert any("sorted, each once" in p for p in TS.judgment_problems(two))


def test_a_trip_that_passes_the_rules_and_is_not_walked_yet_is_not_marked():
    """A mark keeps a trip from every run, its free walk too. So a trip that passes the rules and has no judged walk
    is left unmarked (it is in no set either, and the driver's check refuses such a judgment); its walk decides: a
    walk that fails marks it. A trip the rules put out is marked with or without a walk."""
    doc = walk(walk(judgment(), "I24-0005", None), "I24-0008", None)
    fail(walk(doc, "I24-0011", None), "I24-0011", "L0", "rule3")
    assert TS.unjudged_walks(doc) == ["I24-0005", "I24-0008"]
    marked = TS.derived_marked(doc)
    assert "I24-0011" in marked and not {"I24-0005", "I24-0008"} & marked
    assert not {"I24-0005", "I24-0008"} & set(TS.derived_trip_set(doc))
    assert "I24-0008" in TS.derived_marked(walk(doc, "I24-0008", "failed"))
    assert "I24-0008" in TS.derived_trip_set(walk(doc, "I24-0008", "arrived"))
    hub = walk(judgment(), "T1-0007", None)                      # a goal kept out by a decision: marked all the same
    assert {"T1-0001", "T1-0007"} <= TS.derived_marked(hub)


def test_the_two_subsets_the_analysis_reads_off_rule_1():
    """The mark is sound on the cells where rule 1 is ok; the strict subset is the trips where it is ok on all five
    levels. A trip that fails rule 1 on a sketch is in the set and outside the strict subset."""
    doc = fail(fail(judgment(), "D-0008", "L4", "rule1"), "I13-0002", "L2", "rule1")
    fail(doc, "I13-0002", "L3", "rule3")                         # another rule: no matter to these two subsets
    cells = TS.mark_sound_cells(doc)
    assert len(cells) == 60 * 5 - 2 and ("D-0008", "L4") not in cells and ("I13-0002", "L2") not in cells
    assert ("I13-0002", "L3") in cells
    strict = TS.strict_trips(doc)
    assert len(strict) == 58 and "D-0008" not in strict and "I13-0002" not in strict
    assert {"D-0008", "I13-0002"} <= set(TS.derived_trip_set(doc))


def test_the_driver_refuses_a_stale_plan_or_a_marked_trip():
    """``plan_problems``: the plan's main trips must be the derived set, each once, in any order; a listed trip the
    manifests mark refuses the plan too."""
    doc = judgment()
    trips = TS.derived_trip_set(doc)
    shuffled = trips[:]
    random.Random(7).shuffle(shuffled)
    assert TS.plan_problems(shuffled, doc) == []
    stale = trips[1:] + ["T1-0007"]
    problems = TS.plan_problems(stale, doc)
    assert any("does not put in: T1-0007 (out: a draft trip; its goal is a hub goal" in p for p in problems)
    assert any(p.endswith(f"the plan does not list: {trips[0]}") for p in problems)
    assert any("more than once: D-0007" in p for p in TS.plan_problems(trips + ["D-0007"], doc))
    assert TS.plan_problems(trips, doc, marked={"I24-0010"}) == \
        ["the plan lists trips their area's manifest marks not sound: I24-0010"]
    bad = judgment()
    bad.pop("texts")
    assert TS.plan_problems(trips, bad)[0].startswith("the judgment table is refused")


def checkout(tmp_path, doc, marks=None):
    for a in AREA_SLOTS:
        p = tmp_path / TS.MANIFEST.format(area=a)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"area": f"ml{a}", "not_sound": (marks or {}).get(a, [])}), encoding="utf-8")
    if doc is not None:
        (tmp_path / TS.JUDGMENT).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / TS.JUDGMENT).write_text(json.dumps(doc), encoding="utf-8")
    return tmp_path


def test_the_driver_s_check_reads_the_checkout_s_pinned_table_and_manifests(tmp_path):
    """``stale_plan_problems``: from the checkout's table and its six manifests' marks; no table, no run. The
    manifests must carry exactly the derived marks. The module loads by its path alone (the driver's way), and its
    command line says the same."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("_trip_set_by_path", TS.__file__)
    by_path = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(by_path)
    doc = judgment()
    trips = TS.derived_trip_set(doc)
    marks = TS.derived_marks(doc)                 # T1-0001's goal: its two trips
    assert TS.derived_marked(doc) == {"T1-0001", "T1-0007"}
    root = checkout(tmp_path / "a", doc, marks)
    assert by_path.stale_plan_problems(root, trips) == []
    extra = dict(marks, I24=[{"slot": 7, "why": "w", "decision": DECISION}])
    root = checkout(tmp_path / "b", doc, extra)
    assert by_path.stale_plan_problems(root, trips) == \
        ["the plan lists trips their area's manifest marks not sound: I24-0007",
         "the manifests mark trips the judgment does not mark: I24-0007"]
    root = checkout(tmp_path / "b2", doc)         # no manifest marks at all: the derived marks are missing
    assert by_path.stale_plan_problems(root, trips) == \
        ["the judgment marks trips the manifests do not mark: T1-0001, T1-0007"]
    root = checkout(tmp_path / "c", None)
    assert by_path.stale_plan_problems(root, trips)[0].startswith("no judgment table in")
    open_walk = judgment()                        # a trip that passes the rules and has no free walk yet
    walk(open_walk, "D-0008", None)
    walk(fail(open_walk, "D-0009", "L0", "rule3"), "D-0009", None)                     # out by a rule: needs no walk
    assert TS.unjudged_walks(open_walk) == ["D-0008"]
    root = checkout(tmp_path / "d", open_walk, TS.derived_marks(open_walk))
    assert by_path.stale_plan_problems(root, TS.derived_trip_set(open_walk)) == \
        ["the judgment is not final: 1 of the trips that pass the rules have no free walk (D-0008)"]
    kept = judgment()                             # a goal kept out: its trips are marked and wait for no walk
    walk(walk(kept, "T1-0001", None), "T1-0007", None)
    assert TS.rules_verdict(kept["trips"]["T1-0007"]["levels"])[0] and TS.unjudged_walks(kept) == []
    assert TS.derived_marked(kept) == {"T1-0001", "T1-0007"}
    root = checkout(tmp_path / "e", kept, TS.derived_marks(kept))
    assert by_path.stale_plan_problems(root, TS.derived_trip_set(kept)) == []     # final: nothing waits for ever
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"trip_sets": {"main": {"trips": trips[:-1]}}}))
    assert TS.main(["check", str(tmp_path / "a"), str(plan)]) == 1
    plan.write_text(json.dumps({"trip_sets": {"main": {"trips": trips}}}))
    assert TS.main(["check", str(tmp_path / "a"), str(plan)]) == 0


def _git(repo, *args):
    done = subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid",
                           "-c", "commit.gpgsign=false", *args], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def test_a_checkout_s_code_is_held_to_the_judgment_s_tables_and_walks(tmp_path):
    """``code_problems``: the checkout's commit must be of one history with the commit the tables were made on and
    with every commit a free walk ran on, and no file that may decide a walk may differ between it and any of
    them. The marks and the rows' hash in a manifest, documents, tests, the analysis and the round's own files may
    differ (the second draw, the final judgment and the plan's pin come after the tables). A file of the method
    changed after the judgment, a commit of another branch, a commit the checkout does not hold and a folder that
    is no git checkout are all refused: the paid start's gate asks this of the pinned commit. Three ways round it
    that an independent review of 19 Dec 2026 showed are closed: a number of a manifest that changed its kind
    (7 to 7.0: equal for Python, another text), a tracked file changed on disk under a mark that hides it from
    git's status, and a local replace ref that shows the tables' commit with the later change inside."""
    repo = tmp_path / "repo"
    manifest = {"files": {"maps/L0/map.png": "p"}, "episodes": {"sha256": "r1", "seed": 7, "rows": 60}, "not_sound": []}
    files = {"harnesses/ours/m/src/m/prompt.txt": "words\n", "framework/eval/src/e/score.py": "S = 1\n",
             "docs/PAGE.md": "one\n", "tests/test_x.py": "T = 1\n", "uv.lock": "one\n",
             TS.MANIFEST.format(area="D"): json.dumps(manifest)}
    for rel, text in files.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text)
    _git(tmp_path, "init", "-q", "repo")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "the tables are made here")
    tables = _git(repo, "rev-parse", "HEAD")
    (repo / TS.MANIFEST.format(area="D")).write_text(json.dumps(
        {**manifest, "episodes": {**manifest["episodes"], "sha256": "r2"}, "not_sound": [{"slot": 11}]}))
    _git(repo, "commit", "-q", "-am", "the second draw; the walks run here")
    walked = _git(repo, "rev-parse", "HEAD")
    doc = judgment()
    doc["head"], doc["walks_heads"] = tables, [walked]
    for td in doc["trips"].values():
        td["walk_commit"] = walked
    assert TS.judgment_problems(doc) == [] and TS.code_problems(doc, repo) == []
    (repo / TS.JUDGMENT).parent.mkdir(parents=True)
    (repo / TS.JUDGMENT).write_text(json.dumps(doc))
    (repo / "scripts").mkdir()
    (repo / "scripts" / "clean_round_plan.json").write_text("{}\n")
    (repo / "docs/PAGE.md").write_text("two\n")
    (repo / "tests/test_x.py").write_text("T = 2\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "the judgment, the plan's pin, documents, tests")
    pinned = _git(repo, "rev-parse", "HEAD")
    assert TS.code_problems(doc, repo) == []
    assert TS.one_history(repo, tables, pinned) and TS.one_history(repo, pinned, tables)
    assert TS.changed_between(repo, tables, pinned)[1] == []
    # a word of the method's prompt changed after the judgment: both the tables and the walks are of other code
    (repo / "harnesses/ours/m/src/m/prompt.txt").write_text("other words\n")
    _git(repo, "commit", "-q", "-am", "a word")
    here = _git(repo, "rev-parse", "HEAD")
    assert TS.code_problems(doc, repo) == [
        f"files that may decide a walk differ between the commit the tables were made on ({tables[:12]}) and the "
        f"checkout's commit ({here[:12]}): harnesses/ours/m/src/m/prompt.txt: the tables and the walks are made again",
        f"files that may decide a walk differ between a commit a free walk ran on ({walked[:12]}) and the "
        f"checkout's commit ({here[:12]}): harnesses/ours/m/src/m/prompt.txt: the tables and the walks are made again"]
    _git(repo, "reset", "-q", "--hard", pinned)
    for rel, text, named in (("framework/eval/src/e/score.py", "S = 2\n", "framework/eval/src/e/score.py"),
                             ("uv.lock", "two\n", "uv.lock"),
                             (TS.MANIFEST.format(area="D"), json.dumps({**manifest, "files": {"maps/L0/map.png": "q"}}),
                              f"{TS.MANIFEST.format(area='D')} (files)")):
        (repo / rel).write_text(text)
        _git(repo, "commit", "-q", "-am", "a file that may decide a walk")
        got = TS.code_problems(doc, repo)
        assert len(got) == 2 and all(f": {named}: the tables and the walks are made again" in q for q in got), got
        _git(repo, "reset", "-q", "--hard", pinned)
    # a manifest's number that changed its kind: another JSON text, though Python calls 7 and 7.0 equal
    (repo / TS.MANIFEST.format(area="D")).write_text(json.dumps(
        {**manifest, "episodes": {**manifest["episodes"], "seed": 7.0, "rows": True}, "pinned": 1.0}))
    _git(repo, "commit", "-q", "-am", "a seed of another kind")
    got = TS.code_problems(doc, repo)
    named = f"{TS.MANIFEST.format(area='D')} (episodes.rows, episodes.seed, pinned)"
    assert len(got) == 2 and all(f": {named}: the tables and the walks are made again" in q for q in got), got
    _git(repo, "reset", "-q", "--hard", pinned)
    # a tracked file changed on disk and hidden from git's status: the commits agree, the files are not the commit's
    _git(repo, "update-index", "--skip-worktree", "framework/eval/src/e/score.py")
    (repo / "framework/eval/src/e/score.py").write_text("S = 3\n")
    assert _git(repo, "status", "--porcelain") == "" and TS.hidden_files(repo) == ["framework/eval/src/e/score.py"]
    assert TS.code_problems(doc, repo) == [
        "1 tracked file(s) are hidden from git's status (skip-worktree or assume-unchanged: "
        "framework/eval/src/e/score.py): the checkout's files cannot be held to its commit"]
    _git(repo, "update-index", "--no-skip-worktree", "framework/eval/src/e/score.py")
    _git(repo, "checkout", "-q", "--", "framework/eval/src/e/score.py")
    assert TS.hidden_files(repo) == [] and TS.code_problems(doc, repo) == []
    # a local replace ref: git would show the tables' commit as one that holds the later change of the scorer
    (repo / "framework/eval/src/e/score.py").write_text("S = 4\n")
    _git(repo, "commit", "-q", "-am", "the scorer changed after the judgment")
    after = _git(repo, "rev-parse", "HEAD")
    assert len(TS.code_problems(doc, repo)) == 2
    for c in (tables, walked):
        _git(repo, "replace", c, after)
    shown = subprocess.run(["git", "-C", str(repo), "diff", "--name-only", tables, after], capture_output=True, text=True)
    assert shown.stdout == ""                              # what plain git answers with the replace refs in force
    got = TS.code_problems(doc, repo)
    assert len(got) == 2 and all(": framework/eval/src/e/score.py: the tables and the walks" in q for q in got), got
    for c in (tables, walked):
        _git(repo, "replace", "-d", c)
    _git(repo, "reset", "-q", "--hard", pinned)
    # a walk on the tables' own commit is asked once; a commit of another branch is of no one history
    same = json.loads(json.dumps(doc))
    same["walks_heads"] = [tables]
    for td in same["trips"].values():
        td["walk_commit"] = tables
    assert TS.code_problems(same, repo) == []
    _git(repo, "checkout", "-q", "-b", "aside", tables)
    (repo / "docs/PAGE.md").write_text("another branch\n")
    _git(repo, "commit", "-q", "-am", "another branch: a document alone differs")
    aside = _git(repo, "rev-parse", "HEAD")
    assert TS.code_problems(doc, repo) == [
        f"a commit a free walk ran on ({walked[:12]}) and the checkout's commit ({aside[:12]}) are not of one "
        "history, or the checkout does not hold it"]
    _git(repo, "checkout", "-q", "-")
    unknown = json.loads(json.dumps(doc))
    unknown["head"] = "f" * 40
    assert TS.code_problems(unknown, repo) == [
        f"the commit the tables were made on ({'f' * 12}) and the checkout's commit ({pinned[:12]}) are not of one "
        "history, or the checkout does not hold it"]
    bare = tmp_path / "no_git"
    bare.mkdir()
    assert TS.code_problems(doc, bare) == [f"{bare} is no git checkout: its code cannot be held to the judgment's"]
    assert TS.code_problems({**doc, "schema": "another"}, repo)[0].startswith("the judgment table is refused: ")


def rows_of(a):
    return [{"map_level": L, "slot": s, "start": {"node": f"n{s}"}, "episode_id": f"{a}-{s:04d}-{L}"}
            for s in range(1, AREA_SLOTS[a] + 1) for L in TS.LEVELS]


def write_store(root, rows):
    for a, rs in rows.items():
        p = root / TS.ROWS_FILE.format(area=a)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes("".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rs).encode())
    return root


def test_the_table_names_the_rows_it_judged_and_a_changed_row_is_found(tmp_path):
    """The judged rows' sha256 leaves out only what the judgment itself puts in a row (the mark and the level's rule
    results); a file without them hashes to its own sha256. A row changed in anything else is found, and a row's
    copied results must be the judgment's."""
    rows = {a: rows_of(a) for a in AREA_SLOTS}
    rows["I13"][0]["note"] = "a\u2028b\u0085c"            # raw in the file: a row is split at "\\n" only
    store = write_store(tmp_path / "s1", rows)
    doc = judgment()
    for a in AREA_SLOTS:
        data = (store / TS.ROWS_FILE.format(area=a)).read_bytes()
        doc["rows"][f"ml{a}"] = TS.judged_rows_sha256(data)
        assert doc["rows"][f"ml{a}"] == hashlib.sha256(data).hexdigest()
    assert TS.rows_problems(doc, store) == []
    second = copy.deepcopy(rows)                  # the second draw: the derived marks and the copied results
    want = TS.level_results(doc)
    for r in second["I24"]:
        r[TS.RESULTS_FIELD] = want[(f"I24-{r['slot']:04d}", r["map_level"])]
        if r["slot"] == 11:
            r[TS.NOT_SOUND] = {"why": "rule 3 fails on L0", "decision": DECISION}
    assert TS.rows_problems(doc, write_store(tmp_path / "s2", second)) == []
    second["I24"][0][TS.RESULTS_FIELD] = {"rule1": "fail", "rule3": "ok", "rule6": "n/a"}
    assert TS.rows_problems(doc, write_store(tmp_path / "s3", second)) == \
        ["I24-0001 L0: its row's text_rules are not the judgment's"]
    moved = copy.deepcopy(rows)
    moved["D"][3]["start"]["node"] = "n99"
    problems = TS.rows_problems(doc, write_store(tmp_path / "s4", moved))
    assert len(problems) == 1 and problems[0].startswith("mlD: the store's rows are not the rows the judgment names")


def test_w8_s_choose_is_the_one_rule():
    """analysis/clean_round/cr_goals.py ``choose`` gives what ``trip_set.choose`` gives (it is that function)."""
    import sys
    sys.path.insert(0, str(ROOT / "analysis" / "clean_round"))
    try:
        import cr_goals
    finally:
        sys.path.pop(0)
    doc = judgment()
    labels = {t: td["goal"] for t, td in doc["trips"].items()}
    sound = {t: TS.trip_sound(td)[0] for t, td in doc["trips"].items()}
    sound["D-0008"] = False
    assert cr_goals.choose(labels, sound) == TS.choose(labels, sound)
    assert cr_goals.DRAFT_SLOTS is TS.DRAFT_SLOTS and cr_goals.KNOWN_UNSOUND is TS.KNOWN_UNSOUND


PINNED = ROOT / TS.JUDGMENT


@pytest.mark.skipif(not PINNED.is_file(), reason="the judgment table is not pinned yet (the clean round's official "
                                                  "judgment, after the track-A head and W7's final texts)")
def test_the_pinned_table_derives_the_plan_s_trips_and_the_manifests_marks():
    """On the pinned table: the plan's main trips are the derived set, and every manifest's marks are the derived
    marks ("the marks of the rows again")."""
    doc = json.loads(PINNED.read_text(encoding="utf-8"))
    plan = json.loads((ROOT / "scripts" / "clean_round_plan.json").read_text(encoding="utf-8"))
    assert TS.stale_plan_problems(ROOT, plan["trip_sets"]["main"]["trips"]) == []
    derived = TS.derived_marks(doc)
    for a in AREA_SLOTS:
        manifest = json.loads((ROOT / TS.MANIFEST.format(area=a)).read_text(encoding="utf-8"))
        assert (manifest.get("not_sound") or []) == derived[a], a


@pytest.mark.skipif(not (PINNED.is_file() and STORE), reason="needs the pinned judgment table and MAPNAV_MARKS_STORE "
                                                             "(a sealed areas folder)")
def test_the_pinned_table_names_the_rows_in_the_store():
    """The rows the pinned table judged are the store's rows, but for the mark and the copied results."""
    doc = json.loads(PINNED.read_text(encoding="utf-8"))
    assert TS.rows_problems(doc, STORE) == []
