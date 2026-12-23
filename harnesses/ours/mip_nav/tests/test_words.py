"""What the model reads is pinned byte for byte (MAINTAINING.md rule 9.1), as MIP's own code renders it from the prompts group and the tool
modules, and holds nothing of a reply format, a budget, a route or an area."""
import json
from pathlib import Path

import pytest

from mapnav_agent.tools import observe_parts, step_parts
from mip_nav.cli import DEFAULT_STEP_ACTIONS
from mip_nav.trip import NO_MAP_VARIANT, aside_told, cells, prompt_overrides

from golden_words import (CARD, CARD_GOLDEN, CARD_VARIANT, DOOR_ACTIONS, DOOR_GOLDENS, GOLDEN, LIMITS_GOLDEN, LIST_GOLDENS, OFF_GOLDENS,
                          OPTIONAL, PICTURE, RIG, VARIANTS, card, default_actions, listed, rendered)
from standin import needs_mip

HOLDS_NOT = ("JSON", "End every reply", "tool call", "budget", "Tool descriptions", "route", "area", "L0", "L1", "L2", "L3", "L4")


@pytest.mark.parametrize("variant", VARIANTS)
def test_the_words_are_pinned(variant):
    needs_mip()
    assert rendered(variant, VARIANTS[variant]) == (GOLDEN / f"{variant}.json").read_text(), "a re-pin is deliberate: golden_words.py --repin"


@pytest.mark.parametrize("variant", VARIANTS)
def test_they_hold_no_reply_format_budget_or_level(variant):
    words = json.loads((GOLDEN / f"{variant}.json").read_text())
    for text in (words["system"], words["first_message"], *words["tools"].values()):
        for word in HOLDS_NOT:
            assert word not in text, (variant, word)


def test_the_two_tools_are_the_only_ones_and_their_names_stay_out_of_their_own_descriptions():
    words = json.loads((GOLDEN / "map2world_u.json").read_text())
    assert sorted(words["tools"]) == ["observe", "step"]
    assert not words["tools"]["observe"].startswith("observe(") and not words["tools"]["step"].startswith("step(")


@pytest.mark.parametrize("cell", cells())
@pytest.mark.parametrize("variant", ("map2world_u", "map2world_no_map"))
def test_every_cell_offers_the_two_tools_in_the_registry_s_words_with_its_own_between(cell, variant):
    """A tool attached is a cell (MIP's way), and every cell keeps the contract's two tools: observe and step alone, each description the
    registry's text (mapnav_agent.tools.observe_parts, step_parts: our_mip's tool lines too, rule 4.6) with the cell's own words, if any,
    between its two parts, with the map and without it."""
    needs_mip()
    words = rendered(variant, None, cell=cell)
    tools = json.loads(words)["tools"]
    assert sorted(tools) == ["observe", "step"]
    parts = {"observe": observe_parts(RIG.labels, RIG.width_deg, map_observable=variant != NO_MAP_VARIANT),
             "step": step_parts(20.0, 3.0, default_actions(variant), None if variant == NO_MAP_VARIANT else PICTURE,
                                aside=aside_told(cell))}         # the localizer cells are not told it (O108's goldens)
    for name, (before, after) in parts.items():
        assert tools[name].startswith(before) and tools[name].endswith(after), (cell, variant, name)


ROUTE_PARAGRAPH = ("Your route on the map, from your start to the goal, passes these points in order: {route}. A point that is a node of "
                   "the topological map of your map is given by its id and label; any other point is given by its place on the map, in "
                   "percent of the map's width from its left edge and of its height from its top edge.")


def test_the_start_and_route_row_reads_setting_k_s_words_and_one_paragraph_more():
    """The labelled row oracle-start-route (O105) reads setting K's briefing byte for byte, its start sentence and tools
    included, and one paragraph more before the rules: its told route. Its paragraph has the owner's yes (O27, rule 9.3, 26 Nov
    2026): ROUTE_PARAGRAPH pins it word for word, and K's golden pins the rest. It is the one briefing that states a route, the row's told truth, so
    HOLDS_NOT's "route" is not asked of it; a route without that briefing, or that briefing without a route, is refused."""
    needs_mip()
    route = "n1 (Main gate); a point 50% across and 20% down the map; n7 (Cafe)"
    k = json.loads((GOLDEN / "map2world_k.json").read_text())
    told = json.loads(rendered("map2world_k_route", VARIANTS["map2world_k"], route=route))
    assert told["tools"] == k["tools"] and told["first_message"] == k["first_message"]
    k_lines, told_lines = k["system"].splitlines(), told["system"].splitlines()
    at = k_lines.index("Rules:")
    assert told_lines == k_lines[:at] + [ROUTE_PARAGRAPH.format(route=route), ""] + k_lines[at:]
    with pytest.raises(ValueError, match="its briefing alone states it"):
        prompt_overrides(RIG, longest_walk_m=20.0, arrival_m=3.0, start_pose=VARIANTS["map2world_k"], variant="map2world_k",
                         route=route)
    with pytest.raises(ValueError, match="its briefing alone states it"):
        prompt_overrides(RIG, longest_walk_m=20.0, arrival_m=3.0, start_pose=VARIANTS["map2world_k"], variant="map2world_k_route")


def test_only_its_sentence_about_the_start_sets_the_map_s_variants_apart():
    words = {variant: json.loads((GOLDEN / f"{variant}.json").read_text()) for variant in VARIANTS}
    rest = {variant: [line for line in text["system"].splitlines() if not line.startswith(("The map does not", "Your map marks"))]
            for variant, text in words.items() if variant != "map2world_no_map"}
    oracle = [line for line in words["map2world_oracle"]["system"].splitlines()]
    assert rest["map2world_u"] == rest["map2world_k"] == rest["map2world_oracle"]
    assert "The map does not show where you are; you are told where you are on it each time you observe the map and after each step." in oracle
    no_map = words["map2world_no_map"]
    assert "You have no map of this place." in no_map["system"] and 'observe("map")' not in no_map["system"]
    assert 'target "map"' not in no_map["tools"]["observe"] and 'target "map"' in words["map2world_u"]["tools"]["observe"]


def test_a_fact_the_trip_does_not_give_is_refused_not_guessed():
    """The fragments' ??? (mip/prompts/fragments/map2world.yaml): MIP's compose stops on a missing one."""
    needs_mip()
    import subprocess
    from mip_nav.trip import mip_python
    here = Path(__file__).resolve().parent
    done = subprocess.run([mip_python(), str(here / "words.py"), "map2world_minimal", "a request", "harness=cc", "model=opus-5.5"],
                          capture_output=True, text=True, timeout=120)
    assert done.returncode != 0 and "camera_height" in (done.stderr + done.stdout)


def test_the_card_version_is_pinned():
    """The briefing's card version, mip_nav's default (owner, 2026-11-03): setting U told the Go2's card, byte for byte."""
    needs_mip()
    assert rendered(CARD_VARIANT, None, card_id=CARD) == (GOLDEN / f"{CARD_GOLDEN}.json").read_text(), \
        "a re-pin is deliberate: golden_words.py --repin"


def test_the_card_told_with_its_limits_and_no_door_action_is_pinned():
    """The card version with its declared limits (show_limits) and no door action, byte for byte: the golden was made at the base of the
    door words' switch, before the card's text changed, and is held, so the door line such a run reads stays the approved one."""
    needs_mip()
    assert rendered(CARD_VARIANT, None, card_id=CARD, show_limits=True) == (GOLDEN / f"{LIMITS_GOLDEN}.json").read_text(), \
        "a re-pin is deliberate: golden_words.py --repin"
    system = json.loads((GOLDEN / f"{LIMITS_GOLDEN}.json").read_text())["system"]
    assert "\n- Doors: it passes only doorways that are already open.\n" in system and "open_door" not in system


# fw-32's words, written out (not the constants): (a) step's sentence, (e) the card's door line, and the line (e) replaces
DOOR_SENTENCE = ('{"open_door": true} = open the closed door in front of the robot; the robot must face the door and be close to '
                 'it')
DOOR_CARD_LINE = "Doors: it can open a closed door in front of it with the open_door action."
OPEN_DOORWAYS_LINE = "Doors: it passes only doorways that are already open."


@pytest.mark.parametrize("name", DOOR_GOLDENS)
def test_the_words_with_the_door_action_are_pinned(name):
    """A run offering the door action (open_door=yes, fw-32), without a card and with the card told with its limits, byte for byte."""
    needs_mip()
    card_id, show_limits = DOOR_GOLDENS[name]
    assert rendered(CARD_VARIANT, None, card_id=card_id, show_limits=show_limits, step_actions=DOOR_ACTIONS) == \
        (GOLDEN / f"{name}.json").read_text(), "a re-pin is deliberate: golden_words.py --repin"


def test_the_door_action_adds_fw_32_s_sentence_after_turn_s_and_its_card_line_in_place_of_the_old_one():
    """Against the default run's words and the card's with its limits (both held from before the switch): step's description gains (a),
    right after turn's sentence and before localize's; the card told with its limits reads (e) where it read "passes only doorways that are
    already open"; no other byte moves."""
    assert DOOR_ACTIONS == ("open_door", "localize", "declare_unreachable")
    plain = json.loads((GOLDEN / "map2world_u.json").read_text())
    door = json.loads((GOLDEN / "map2world_u.open_door.json").read_text())
    turn_end = "(0 < |d| <= 180); "
    assert door["system"] == plain["system"] and door["first_message"] == plain["first_message"]
    assert door["tools"]["observe"] == plain["tools"]["observe"] and plain["tools"]["step"].count(turn_end) == 1
    assert door["tools"]["step"] == plain["tools"]["step"].replace(turn_end, turn_end + DOOR_SENTENCE + "; ")
    assert (turn_end + DOOR_SENTENCE + '; {"localize": [x, y]}') in door["tools"]["step"]
    limits = json.loads((GOLDEN / f"{LIMITS_GOLDEN}.json").read_text())
    told = json.loads((GOLDEN / f"{LIMITS_GOLDEN}.open_door.json").read_text())
    assert limits["system"].count("\n- " + OPEN_DOORWAYS_LINE + "\n") == 1 and DOOR_CARD_LINE not in limits["system"]
    assert told["system"] == limits["system"].replace(OPEN_DOORWAYS_LINE, DOOR_CARD_LINE)
    assert told["first_message"] == limits["first_message"] and told["tools"] == door["tools"]
    assert limits["tools"] == plain["tools"]


def _head(system):
    return system.split("\n- observe(")[0]


@pytest.mark.parametrize("card_id", ("go2_harness", "ideal_point"))
def test_the_card_version_changes_only_the_head_it_names_the_card_s_kind_and_tells_the_card(card_id):
    """Against the first version, only the head moves: "a small robot" becomes the card's kind, and the card's text (its body and walking
    policy) sits between the head's first two sentences and "You interact only through these tools:"; the tools and every other line
    are the same bytes. Its declared limits only with show_limits."""
    needs_mip()
    from mapnav_toolkit.robot_card import KIND_WORDS
    told = card(card_id)
    plain = json.loads((GOLDEN / "map2world_u.json").read_text())
    words = json.loads(rendered("map2world_u", None, card_id=card_id))
    limits = json.loads(rendered("map2world_u", None, card_id=card_id, show_limits=True))
    assert words["tools"] == plain["tools"] and words["first_message"] == plain["first_message"]
    assert words["system"][len(_head(words["system"])):] == plain["system"][len(_head(plain["system"])):]
    head = _head(words["system"])
    assert head == (f"You are controlling {KIND_WORDS[told.kind]} in a photorealistic 3D simulation of a real place. Its cameras are about "
                    f"0.3 m above the ground.\n\nThe robot:\n{told.text()}\n\nYou interact only through these tools:")
    assert "small robot" not in words["system"] and "Its declared limits:" not in words["system"]
    assert _head(limits["system"]) == head.replace(told.text(), told.text(show_limits=True))
    assert "Its declared limits:" in limits["system"] and limits["tools"] == plain["tools"]
    for word in HOLDS_NOT:
        assert word not in words["system"], word


def test_the_limits_are_shown_only_with_a_card():
    with pytest.raises(ValueError, match="only with a card"):
        prompt_overrides(RIG, longest_walk_m=20.0, arrival_m=3.0, start_pose=None, variant="map2world_u", show_limits=True)


def test_a_default_run_offers_localize_and_declare_unreachable_and_each_turned_off_reads_its_pinned_words():
    """P19 in P24's point form (fw-19) and P20 (fw-20) are on by default, the owner's yes of 2026-11-08: a run that names no option is
    offered localize (whenever a picture is shown) and declare_unreachable, one sentence each in step's description. Each turned off reads
    its golden (OFF_GOLDENS): localize=no 0.7.0's default words, both off the words approved before 0.7.0; nothing but step's
    description sets them apart (map_text=none's map turn: test_trip_offline.py)."""
    from mip_nav.cli import step_actions_in
    assert DEFAULT_STEP_ACTIONS == ("localize", "declare_unreachable")
    assert step_actions_in({"map_condition": "blank"}) == DEFAULT_STEP_ACTIONS
    assert step_actions_in({"map_condition": "withheld"}) == ("declare_unreachable",)     # no picture, no localize
    assert step_actions_in({"localize": "no"}) == ("declare_unreachable",) and step_actions_in({"declare_unreachable": "no"}) == ("localize",)
    on = json.loads((GOLDEN / "map2world_u.json").read_text())
    assert on["tools"]["step"] == "".join(step_parts(20.0, 3.0, DEFAULT_STEP_ACTIONS, PICTURE, aside=True))
    assert PICTURE == (1143, 1006) and "which is 1143 x 1006 pixels" in on["tools"]["step"]
    for off, (card_id, actions) in OFF_GOLDENS.items():
        base = json.loads((GOLDEN / (f"{CARD_GOLDEN}.json" if card_id else "map2world_u.json")).read_text())
        words = json.loads((GOLDEN / f"{off}.json").read_text())
        assert words["system"] == base["system"] and words["first_message"] == base["first_message"]
        assert words["tools"]["observe"] == base["tools"]["observe"]
        assert words["tools"]["step"] == "".join(step_parts(20.0, 3.0, actions, PICTURE, aside=True)), off
    assert "localize" not in json.loads((GOLDEN / "map2world_u.localize_no.declare_unreachable_no.json").read_text())["tools"]["step"]


@pytest.mark.parametrize("name", OFF_GOLDENS)
def test_the_words_with_an_option_off_are_pinned(name):
    needs_mip()
    card_id, actions = OFF_GOLDENS[name]
    assert rendered("map2world_u", None, card_id=card_id, step_actions=actions) == (GOLDEN / f"{name}.json").read_text(), \
        "a re-pin is deliberate: golden_words.py --repin"


def test_localize_s_sentence_states_the_picture_as_sent_and_is_the_approved_one():
    """P24 part C, approved verbatim (rule 9.3): the sentence and the size it states are the picture's as sent (another size, other
    digits, nothing else)."""
    needs_mip()
    other = json.loads(rendered("map2world_u", None, picture=(768, 768)))["tools"]["step"]
    assert other == json.loads((GOLDEN / "map2world_u.json").read_text())["tools"]["step"].replace("1143 x 1006", "768 x 768")
    assert ('{"localize": [x, y]} = say where you believe the robot is now, as a point on your map picture, which is 768 x 768 pixels: '
            'x pixels from its left edge, y pixels from its top edge; it does not move the robot; ') in other


@pytest.mark.parametrize("name", OPTIONAL)
def test_the_optional_versions_are_pinned(name):
    """The routes ablation cell (fw-22: approved as an ablation only; its observe phrase P24 part C's), with the default optional actions."""
    needs_mip()
    cell, actions = OPTIONAL[name]
    assert rendered("map2world_u", None, cell=cell, step_actions=actions) == (GOLDEN / f"{name}.json").read_text(), \
        "a re-pin is deliberate: golden_words.py --repin"


@pytest.mark.parametrize("name", OPTIONAL)
def test_an_optional_version_changes_only_step_s_sentence_and_the_routes_cell_s_target(name):
    """Against the default run's words: the briefing and the opening are the same bytes; step's description gains one sentence per optional
    action, before declare_arrival's (``mapnav_agent.tools.step_parts``); observe changes only in the routes cell, by its target's words
    between the registry's two parts. Nothing else of the run moves, and none holds a reply format, a budget or a level."""
    cell, actions = OPTIONAL[name]
    plain = json.loads((GOLDEN / "map2world_u.json").read_text())
    words = json.loads((GOLDEN / f"{name}.json").read_text())
    assert words["system"] == plain["system"] and words["first_message"] == plain["first_message"]
    assert words["tools"]["step"] == "".join(step_parts(20.0, 3.0, actions, PICTURE, aside=True))
    before, after = observe_parts(RIG.labels, RIG.width_deg, map_observable=True)
    if cell == "map2world_routes":
        assert words["tools"]["observe"].startswith(before + ' target "routes": ') and words["tools"]["observe"].endswith(after)
    else:
        assert words["tools"]["observe"] == plain["tools"]["observe"]
    allowed = ("route",) if cell == "map2world_routes" else ()        # the routes ablation gives routes, by design
    for text in (*words["tools"].values(),):
        for word in HOLDS_NOT:
            assert word in allowed or word not in text, (name, word)


@pytest.mark.parametrize("name", LIST_GOLDENS)
def test_the_map_as_a_list_is_pinned_without_and_with_positions(name):
    """The map as a list (P30, map_text list and list_xy, behind the working map's gate) as mip_nav makes it for area C L2's cached reading
    at the picture as sent: its words live in the toolkit, outside MIP's tree (MAINTAINING 9.3), so this golden pins them for mip_nav. Only
    list_xy's depends on the picture: its first line names x,y and the sentence after it says what they are."""
    text = listed(LIST_GOLDENS[name])
    assert text.encode("utf-8") == (GOLDEN / f"{name}.txt").read_bytes(), "a re-pin is deliberate: golden_words.py --repin"
    first = text.splitlines()[0]
    assert first.startswith("Your map as a list, one line per node") and ("| x,y |" in first) == (LIST_GOLDENS[name] == "list_xy")
    if LIST_GOLDENS[name] == "list":
        assert listed("list", picture=(400, 300)) == text            # no position: the picture's size changes nothing
    for word in ("JSON", "budget", "route", "L2"):
        assert word not in text, word                                # none of the reading's names needs quotes: no sentence on them
