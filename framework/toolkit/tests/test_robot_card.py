"""The robot card loader (mapnav_toolkit.robot_card): schema, refusals, the navigator's text, identity, ids and
paths, and the repository's cards (data/robots/cards/)."""
import copy
import json
from pathlib import Path

import pytest

from mapnav_toolkit.robot_card import CARD_SCHEMA, CARDS_DIR, CardError, card_from_dict, card_path, load_card
from mapnav_toolkit.testing.fixtures import TEST_CARD as CARD

ROBOTS = Path(__file__).resolve().parents[3] / "data" / "robots" / "cards"


def test_card_loads_and_reads_as_facts_without_sources():
    card = card_from_dict(CARD)
    text = card.text()
    assert text.startswith("Test Wheels: a wheeled robot. A small two-wheeled test robot.")
    assert "- Two drive wheels 66 mm across and a ball caster." in text
    assert "Its walking policy (differential drive controller):" in text
    assert "maker's sheet" not in text and "asset measurement" not in text      # sources are provenance only
    assert "declared limits" not in text and "Stairs" not in text                # limits only in the ablation
    shown = card.text(show_limits=True)
    assert "Its declared limits:" in shown and "Stairs: it cannot use them." in shown
    assert "A single step or kerb up: at most 0.01 m." in shown
    assert "Doors: it passes only doorways that are already open." in shown
    assert card.limits["stairs"].value is False and "lift" not in card.limits
    assert card.summary_dict()["limits"] == {"stairs": False, "max_step_up_m": 0.01, "doors": "open_doorways_only"}


# fw-32 (e), written out: the card's door line a run offering the door action (open_door) is told
DOOR_ACTION_LINE = "Doors: it can open a closed door in front of it with the open_door action."


def test_a_run_offering_the_door_action_is_told_the_door_line_in_place_of_open_doorways_only():
    """fw-32 (e): with the door action offered (``door_action``), a shown limit of doors open_doorways_only reads the
    approved door line in place of "passes only doorways that are already open"; nothing else of the text moves. A
    push_open card keeps its line; without the limits shown, or without the door action, the text is as before."""
    card = card_from_dict(CARD)
    shown, door = card.text(show_limits=True), card.text(show_limits=True, door_action=True)
    old = "Doors: it passes only doorways that are already open."
    assert shown == card.text(show_limits=True, door_action=False) and old in shown and DOOR_ACTION_LINE not in shown
    assert door == shown.replace(old, DOOR_ACTION_LINE) and door != shown and old not in door
    assert card.text(door_action=True) == card.text()                         # limits not shown: no door line at all
    push = copy.deepcopy(CARD)
    push["limits"]["doors"]["value"] = "push_open"
    pushing = card_from_dict(push)
    assert pushing.text(show_limits=True, door_action=True) == pushing.text(show_limits=True)
    assert "Doors: it can push a closed door open." in pushing.text(show_limits=True, door_action=True)


@pytest.mark.parametrize("path", sorted(ROBOTS.glob("*.json")), ids=lambda p: p.stem)
def test_each_repository_card_s_door_line_with_the_door_action(path):
    """The four open_doorways_only cards (b2, g1, go2, spot) are told the door line with the door action; the
    push_open card (ideal_point) keeps its own (the coordinator's reading of fw-32 (e), which names the go2 card)."""
    card = load_card(path)
    door = card.text(show_limits=True, door_action=True)
    if card.limits["doors"].value == "open_doorways_only":
        assert DOOR_ACTION_LINE in door and card.id in {"b2_unitree", "g1_isaaclab_rough", "go2_harness", "spot_navverse"}
    else:
        assert door == card.text(show_limits=True) and card.id == "ideal_point"


def test_card_identity_follows_content():
    a, b = card_from_dict(CARD), card_from_dict(copy.deepcopy(CARD))
    assert a.sha256 == b.sha256
    changed = copy.deepcopy(CARD)
    changed["body"][0]["text"] = "Two drive wheels."
    assert card_from_dict(changed).sha256 != a.sha256


def _mutate(change):
    data = copy.deepcopy(CARD)
    change(data)
    return data


@pytest.mark.parametrize("change, words", [
    (lambda d: d.update(schema="other/1"), "not a"),
    (lambda d: d.update(extra=1), "unknown card fields"),
    (lambda d: d.update(kind="drone"), "kind must be"),
    (lambda d: d.update(body=[]), "non-empty list"),
    (lambda d: d["body"][0].pop("source"), "exactly the fields text and source"),
    (lambda d: d["body"][0].update(source=" "), "non-empty string"),
    (lambda d: d["policy"].pop("name"), "policy must have"),
    (lambda d: d["limits"].update(flies={"value": True, "source": "x"}), "unknown limit"),
    (lambda d: d["limits"].update(stairs={"value": "yes", "source": "x"}), "true or false"),
    (lambda d: d["limits"].update(max_step_up_m={"value": -0.1, "source": "x"}), "non-negative number"),
    (lambda d: d["limits"].update(max_step_up_m={"value": True, "source": "x"}), "non-negative number"),
    (lambda d: d["limits"].update(doors={"value": "kicks_open", "source": "x"}), "must be one of"),
    (lambda d: d["limits"].update(lift={"value": False}), "exactly the fields value and source"),
    (lambda d: d.pop("environments"), "environments must have"),
    (lambda d: d["environments"].update(value=[]), "non-empty list of distinct"),
    (lambda d: d["environments"].update(value=["simulation", "simulation"]), "non-empty list of distinct"),
    (lambda d: d["environments"].update(value=["orbit"]), "non-empty list of distinct"),
    (lambda d: d["environments"].update(source=""), "non-empty string"),
])
def test_card_refusals(change, words):
    with pytest.raises(CardError, match=words):
        card_from_dict(_mutate(change))


def test_load_card_refuses_non_json_and_duplicate_keys(tmp_path):
    path = tmp_path / "card.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(CardError, match="not strict JSON"):
        load_card(path)
    text = json.dumps(CARD)
    path.write_text(text.replace('"kind": "wheeled"', '"kind": "legged", "kind": "wheeled"'), encoding="utf-8")
    with pytest.raises(CardError, match="duplicate JSON key"):
        load_card(path)
    path.write_text(text, encoding="utf-8")
    assert load_card(path).sha256 == card_from_dict(CARD).sha256


def test_card_path_takes_an_id_or_a_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert CARDS_DIR == ROBOTS
    assert card_path("ideal_point") == (ROBOTS / "ideal_point.json").resolve()
    own = tmp_path / "own.json"
    own.write_text(json.dumps(CARD), encoding="utf-8")
    assert card_path(str(own)) == own.resolve() and card_path(own) == own.resolve()
    assert card_path("own.json") == own.resolve()          # a name ending in .json is a path, not an id
    assert card_path("own", cards_dir=tmp_path) == own.resolve()
    with pytest.raises(CardError, match="is not a file"):
        card_path("no_such_robot")
    with pytest.raises(CardError, match="is not a file"):
        card_path("ideal_point.json")                      # no such file in the working directory
    with pytest.raises(CardError, match="is not a file"):
        card_path(str(tmp_path / "missing.json"))


@pytest.mark.parametrize("path", sorted(ROBOTS.glob("*.json")), ids=lambda p: p.stem)
def test_repository_cards_load_and_cite_sources(path):
    card = load_card(path)
    assert card.id == path.stem
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["schema"] == CARD_SCHEMA
    for fact in data["body"] + data["policy"]["facts"]:
        assert fact["source"].strip()
    for name, entry in data.get("limits", {}).items():
        assert entry["source"].strip(), name


def test_repository_cards_include_the_documented_robots():
    assert {p.stem for p in ROBOTS.glob("*.json")} >= {"ideal_point", "spot_navverse", "b2_unitree",
                                                         "g1_isaaclab_rough", "go2_harness"}


def test_where_each_repository_card_may_be_used():
    environments = {p.stem: load_card(p).environments for p in ROBOTS.glob("*.json")}
    assert environments["b2_unitree"] == ("real_world",)                        # owner, 2026-10-19
    assert all("simulation" in environments[card]
               for card in ("ideal_point", "go2_harness", "spot_navverse", "g1_isaaclab_rough"))



def test_card_ids_name_the_cards_that_load_for_an_environment(tmp_path):
    from mapnav_toolkit.robot_card import card_ids
    assert "b2_unitree" in card_ids() and "b2_unitree" not in card_ids("simulation")     # a real-world card
    assert set(card_ids("simulation")) < set(card_ids())
    (tmp_path / "broken.json").write_text('{"id": "broken"}')
    with pytest.raises(CardError, match="^robot card 'broken': "):
        card_ids(cards_dir=tmp_path)


def test_outside_a_repository_the_cards_are_refused_with_the_fix(monkeypatch):
    """The cards are the repository's data (mapnav_eval.paths finds the root): with no root known, a card id is
    refused naming MAPNAV_REPO; a card given as a path still loads."""
    from mapnav_toolkit import robot_card
    monkeypatch.setattr(robot_card, "CARDS_DIR", None)
    with pytest.raises(CardError, match="repository root is unknown.*fix: .*MAPNAV_REPO"):
        robot_card.card_path("ideal_point")
    with pytest.raises(CardError, match="MAPNAV_REPO"):
        robot_card.card_ids()
    assert robot_card.card_path(ROBOTS / "ideal_point.json") == (ROBOTS / "ideal_point.json").resolve()
