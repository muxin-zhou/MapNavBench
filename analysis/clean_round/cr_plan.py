"""The clean round's analysis plan, fixed before any run (README.md says it in words). Changing anything here after
the first paid run is a change of the plan: say so, with the reason, beside every number it touches.

Arms are named "<setting>/<map>" and, for a row of its own, "[<row label>]" after it: setting U (the position not
told), oracle-pose (told after every step), K (told once, at the start), oracle-ask-where (W6's row: the robot may ask
a person once where it is, an MCP tool; its row label "ablation ask_where=1"); map none (the map withheld) or a level L0 to
L4. A run of any other row of its own (an ablation, a redesign) is in no comparison below. The skill arm of C is
oracle-ask-where, unless the swap rule (``SWAP_RULE``) puts K in its place for both models. The measure of every main
and secondary test of the main study and the skill arms is success; of the blocked-way arm, SPL with each world's own
L* (``cr_closures.py``)."""
from __future__ import annotations

U, TOLD, K = "U", "oracle-pose", "K"
ASK, ASK_LABEL = "oracle-ask-where", "ablation ask_where=1"      # W6 (cr/skills 32bb3220): one question allowed
SKILL = K                                      # the setting told once at the start (kept for old callers)
LEVELS = ("L0", "L1", "L2", "L3", "L4")
DETAILED, SKETCH = ("L0", "L1"), ("L3", "L4")
MODELS = ("opus", "astra")                     # claude-opus-5-5 and gpt-6-astra (``MODEL_NAMES``)
MODEL_NAMES = {"claude-opus-5-5": "opus", "gpt-6-astra": "astra"}
INDOOR_AREAS = ("I13", "I24", "I36")
OUTDOOR_AREAS = ("BUDAPEST1", "T1", "D")
AREAS = INDOOR_AREAS + OUTDOOR_AREAS           # the main study's six test areas; a run elsewhere is left out
MARGIN = {"success": 0.10, "spl": 0.10}        # "no difference": the 90 % interval inside +-10 points


def arm(setting: str, level: str, label: str | None = None) -> str:
    return f"{setting}/{level}" + (f"[{label}]" if label else "")


def ask(level: str) -> str:
    """The arm of the row whose robot may ask once where it is, on ``level``."""
    return arm(ASK, level, ASK_LABEL)


def _half(setting, levels, sign):
    return {arm(setting, lv): sign / len(levels) for lv in levels}


def _plus(*parts):
    out = {}
    for p in parts:
        for k, v in p.items():
            out[k] = out.get(k, 0.0) + v
    return {k: v for k, v in out.items() if v != 0.0}


DET_MINUS_SK_U = _plus(_half(U, DETAILED, 1), _half(U, SKETCH, -1))
DET_MINUS_SK_TOLD = _plus(_half(TOLD, DETAILED, 1), _half(TOLD, SKETCH, -1))
DID = _plus(DET_MINUS_SK_U, {k: -v for k, v in DET_MINUS_SK_TOLD.items()})
ASK_GAIN = _plus({ask(lv): 1 / len(SKETCH) for lv in SKETCH}, _half(U, SKETCH, -1))
K_GAIN = _plus(_half(K, SKETCH, 1), _half(U, SKETCH, -1))
TOLD_GAIN = _plus(_half(TOLD, SKETCH, 1), _half(U, SKETCH, -1))
ASK_MINUS_K = _plus({ask(lv): 1 / len(SKETCH) for lv in SKETCH}, _half(K, SKETCH, -1))
TOLD_MINUS_ASK = _plus(_half(TOLD, SKETCH, 1), {ask(lv): -1 / len(SKETCH) for lv in SKETCH})

# The skill arm of C (M3 before 18 Dec), and the swap rule written before the runs (the coordinator, 18 Dec 2026).
SKILL_ARMS = {"ask_where": ASK_GAIN, "K": K_GAIN}
M3_DEFAULT = "ask_where"                         # C's skill arm unless the swap rule decides otherwise
SWAP_RULE = ("If in the check trips a model never asks (0 of its check trips with an oracle-ask-where run has a "
             "question asked), K takes the place of ask_where in C for both models; else C is ask_where.")
M3_WORDS = {"ask_where": "may ask once where it is (oracle-ask-where)", "K": "told once at the start (K)"}


MAIN_PROCEDURE = "fixed sequence"
MAIN_CHANGE = ("18 Dec 2026, before any run (the coordinator): the main part is a fixed sequence, M1 > F > C > I, each "
               "step at 5 % with both tests, stopping at the first that does not read \"difference\"; it was Holm over "
               "M1, M2 (now I) and M3 (now C). The DiD has about a 1 in 5 chance and should not take a third of the "
               "alpha, and the paper's own main claim (F) was no named comparison; the order follows the paper's "
               "argument and puts the surest first.")


# What the driver's plan carries for the analysis (W5, cr/driver ca897f35: ``analysis.main_tests``), so that the
# owner's approval of the plan's sha256 covers the order; a test compares the pinned plan's field with this.
PLAN_MAIN_TESTS = {
    "procedure": ("main family, fixed order, 5 %: each step at 5 % with the t test and the sign flip (two-sided, over "
                  "goals, both models together), stopping at the first that does not read difference; every later "
                  "step is not tested (gated). Secondary family, Holm over nine, 5 %, secondary claims only: S1 to "
                  "S7, B1, B2, not gated by the main family."),
    "order": ["M1 the ladder: position not told, detailed (L0,L1) - sketch (L3,L4)",
              "F the finding: position told always (oracle-pose) - not told (U), on sketches (L3,L4)",
              "C the cause probe: the skill arm (may ask once where it is, oracle-ask-where; or told once at the start, "
              "K, by the swap rule) - not told (U), on sketches (L3,L4)",
              "I the interaction: (detailed - sketch) not told - (detailed - sketch) told"],
}


def main_tests(m3: str = M3_DEFAULT) -> dict:
    """The main part (``MAIN_CHANGE``): four comparisons tested in this fixed order, each at 5 % with both tests (the
    t test and the sign flip), each on both models together, stopping at the first that does not read "difference"
    (a fixed-sequence test: the order is written before any run, so the error over the four stays at 5 %); a step
    after it reads "not tested (gated)" with its estimate and interval. M1 the ladder, F the finding, C the cause
    probe, I the interaction. C was named "the cure" until 18 Dec 2026 (the lead of the repair): being told one's
    true place by a person is not something a robot has, so the arm probes the cause F names and is never called a
    cure; its arms, weights, place in the order and tests are unchanged."""
    return {
        "M1 the ladder: position not told, detailed (L0,L1) - sketch (L3,L4)": DET_MINUS_SK_U,
        "F the finding: position told always (oracle-pose) - not told (U), on sketches (L3,L4)": TOLD_GAIN,
        f"C the cause probe: the skill arm, {M3_WORDS[m3]} - not told (U), on sketches (L3,L4)": SKILL_ARMS[m3],
        "I the interaction: (detailed - sketch) not told - (detailed - sketch) told": DID,
    }


S7_NAME = "S7 the other skill arm - not told (U), on sketches (L3,L4)"


def secondary_tests(m3: str = M3_DEFAULT) -> dict:
    """Secondary tests: Holm over the fixed family (``FAMILIES``: a member not run keeps its place). S7 is the skill
    arm C does not use, minus U on sketches: K while C is ask_where, ask_where when the swap rule made C K."""
    other = "K" if m3 == "ask_where" else "ask_where"
    return {"S1 position told: detailed (L0,L1) - sketch (L3,L4)": DET_MINUS_SK_TOLD,
            **{f"S{2 + i} position not told: {lv} - no map": {arm(U, lv): 1.0, arm(U, "none"): -1.0}
               for i, lv in enumerate(LEVELS)},
            S7_NAME: SKILL_ARMS[other]}


def exploratory_tests(m3: str = M3_DEFAULT) -> dict:
    """Estimates with their intervals, no test."""
    return {"E1 may ask once - told once at the start, on sketches (L3,L4)": ASK_MINUS_K,
            "E2 told always - may ask once, on sketches (L3,L4)": TOLD_MINUS_ASK}


MAIN = main_tests()
SECONDARY = secondary_tests()
CLOSURE_SECONDARY = ("B1 open world: SPL with the way drawn (M0) - left out (M0-)",
                     "B2 blocked world: SPL with the way left out (M0-) - drawn (M0)")
# The blocked-way arm's units (the coordinator, 18 Dec 2026, fixed before any run): the start-closure pair, both
# models averaged per pair (each model alone as a second table). With fewer than CLOSURE_TEST_MIN closures the
# closures are fixed effects (the claim is about these blocked ways in this building): B1 and B2 are tested over the
# pairs, and the same contrasts by closure are printed beside as a description. With CLOSURE_TEST_MIN or more the
# closures are units: B1 and B2 are tested over the closures, and the pair test is printed beside.
CLOSURE_TEST_MIN = 6
# Beside B1 and B2, descriptive (intervals, no verdict words; the coordinator, 18 Dec): B0, conditional on arrival
# (only pairs where both map arms arrived in the blocked world: a walked length exists only for a run that arrives),
# the walked length with the way drawn minus the one with the way left out, against W9's predicted detour 2 d_c; the
# one-arm form (with the way drawn minus the blocked world's L*) beside it. B3, B4, B5 (the measured depth into the
# blocked branch, every run).
B0_NAME = "B0 conditional on arrival: walked length, way drawn - left out, blocked world, against 2 d_c"
B0_ONE_ARM_NAME = "B0 conditional on arrival, one arm: walked length with the way drawn - the blocked world's L*"
# B0's slope and intercept are printed only when at least B0_MIN_PAIRS pairs enter and their predictions span at
# least B0_MIN_RANGE_M metres (fixed before any run). Below that the predictions differ by less than one cell's
# walked length differs between two runs (old runs, two successful runs of one cell: median 2.4 m, three in four
# within 8.8 m), and a slope would describe that noise; the ratio of the means is printed always.
B0_MIN_PAIRS = 6
B0_MIN_RANGE_M = 10.0
# W9's three models of where the robot turns back, the touch model first (the submitted paper's L >= L* + 2 d_c, its
# figure's "+2 d_c backtracking"; the coordinator, 18 Dec): (words, predicted detour column, predicted gain column).
PREDICTION_MODELS = (("touch", "predicted_extra_m", "predicted_gain"),
                     ("first sight", "predicted_extra_m_sight", "predicted_gain_sight"),
                     ("clear view within 10 m", "predicted_extra_m_sight10", "predicted_gain_sight10"))
# W9's frozen break-even probabilities (reports/W9/step5/geometry.json, p* of the means over its 18 pairs) for its
# three models of when the robot turns back; printed beside the measured p* (B3).
W9_FROZEN_P_STAR = {"turns where it touches the slab": 0.39, "turns at its first clear view within 10 m": 0.59,
                    "turns at first sight": 0.75}
def family_names(fam: str, m3: str = M3_DEFAULT) -> list:
    """The fixed members of a family under C's skill arm ``m3`` (fixed before the first run): main, in its order, M1,
    F, C, I (a step not run stops the sequence there); secondary S1 to S7, B1 and B2 (Holm: a member that was not run
    keeps its place with p 1, Gemini's review)."""
    return list(main_tests(m3)) if fam == "main" else [*secondary_tests(m3), *CLOSURE_SECONDARY]


FAMILIES = {fam: family_names(fam) for fam in ("main", "secondary")}


# The driver's plan (W5, cr/driver scripts/clean_round_plan.json): each arm id and its arm here. Every arm id of the
# plan must be here (tests/test_clean_round_analysis.py reads the plan); an id not here is refused by cr_tables.
PLAN_ARMS = {"none": arm(U, "none"),
             **{f"U-{lv}": arm(U, lv) for lv in LEVELS},
             **{f"pose-{lv}": arm(TOLD, lv) for lv in LEVELS},
             **{f"K-{lv}": arm(K, lv) for lv in LEVELS},
             **{f"ask-{lv}": ask(lv) for lv in SKETCH},
             "drawn-L2": arm(U, "L2", "ablation map_text=drawn"), "model-L2": arm(U, "L2", "ablation map_text=model"),
             "skill-L2": arm(U, "L2", "ablation odometry=tool"),
             **{a: "closures" for a in ("N02-M0-open", "N02-M0-closed", "N02-silent-open", "N02-silent-closed")}}
CLOSURE_ARM = "closures"           # the blocked-way arm's cells: cr_closures.py reads them, no table here does
# The blocked-way arm's four arm ids (W5's plan of 18 Dec) and their (map, world): the way drawn (M0, level L0) or
# left out (M0-, the closure's silent level L0s<k>), the world open or blocked by the closure. All four run with the
# position told always (the coordinator, 18 Dec: in the old runs 6 of 10 robots with the full map never came to the
# blocked way, so they measured being lost, not the blocked way).
CLOSURE_ARMS = {"N02-M0-open": ("M0", "open"), "N02-M0-closed": ("M0", "blocked"),
                "N02-silent-open": ("M0-", "open"), "N02-silent-closed": ("M0-", "blocked")}
CLOSURE_SETTING = TOLD
# The sketches' rows (the lead of the repair, 18 Dec, before any run; docs/CLEAN_ROUND_TRIP_SET.md): on L2 to L4 a rule
# of the trip set that fails is a property of the row. Every cell of every trip of the set runs and is in every
# number; no list takes a cell out. (The rule before left a trip's told cell on L2 out of the L2 numbers by a list in
# the plan, ``analysis.rule1_l2_told_not_used``: that key is gone, and the driver refuses a plan that carries it.)
# The blocked-way arm's runs per cell (the coordinator, 18 Dec, on the chances of reports/W8/closure_chance_w10.txt:
# each cell runs twice): the plan's ``analysis.<CLOSURE_RUNS_KEY>`` (none named: 1). A cell's runs are its results
# lines r0 and r1 (the cell id's run index, the results file's ``repeat``); a cell's value is the mean of its counting
# runs (two, or one if the second was cut or lost); a run index beyond the plan's count is refused (no run repeated
# for its outcome); a void run is tried again inside its own cell and keeps its index.
CLOSURE_RUNS_KEY = "closure_runs_per_cell"
# The run spread of one pair and model's difference (one run per cell) the chances assumed (cr_power), before any run
# of the arm measured it: the middle and the bracket (the N02 pilot's 0.074 and the paper's re-run).
CLOSURE_ASSUMED_S = 0.12
CLOSURE_ASSUMED_S_RANGE = (0.08, 0.17)
# A report.json key that marks a run of the clean round's driver: such a run is read from the results file only.
CLEAN_ROUND_MARKS = ("clean_round",)
# Also exploratory: every arm's rates; per model, per area, indoors and outdoors; SPL differences of the main and
# secondary comparisons; the share of the told-position gain the skill arm gives back, (skill - U) / (told - U) on
# sketches, for C's skill arm and for K; the break-even closure probability; false arrivals, endings, cost; how often and
# when the robot asks (cr_tables: asked_*, first_ask_*).


def recovered(m3: str = M3_DEFAULT) -> dict:
    return {"numerator": SKILL_ARMS[m3], "denominator": TOLD_GAIN}


RECOVERED = recovered()
