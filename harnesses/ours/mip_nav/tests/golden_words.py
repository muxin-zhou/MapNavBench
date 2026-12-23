"""The goldens of what mip_nav's model reads (MAINTAINING.md rule 9.1): every briefing and tool description, byte for byte, as MIP's own code
renders them, the map as a list (map_text list and list_xy) as mip_nav makes it, and the words a tool's result holds, in
test_trip_offline.py and test_env.py. `python -B tests/golden_words.py --repin` writes them;
a re-pin is deliberate (rule 9.2), and new words need the owner's yes (rule 9.3)."""
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
GOLDEN = HERE / "data" / "golden" / "words"
ROOT = HERE.parents[3]
for sub in ("framework/toolkit/src", "framework/agent/src", "harnesses/ours/mip_nav/src", "framework/eval/src"):
    if str(ROOT / sub) not in sys.path:
        sys.path.insert(0, str(ROOT / sub))

from mip_nav.cli import DEFAULT_STEP_ACTIONS, step_actions_in  # noqa: E402
from mip_nav.trip import DEFAULT_CELL, GRAPH_VARIANTS, NO_MAP_VARIANT, Rig, mip_python, prompt_overrides  # noqa: E402

REQUEST = "Take me to the bus shelter by the park."
RIG = Rig(labels=("ahead", "right", "behind", "left"), width_deg=90.0, height_m=0.3, camera="front_0")
# Each golden is what a run of its settings reads with every other option at its default, so step offers mip_nav's default optional actions
# (cli.step_actions_in: localize in P24's point form, on by default since 0.8.0, fw-19, whenever a picture is shown, and declare_unreachable,
# on by default since 0.7.0, fw-20; the owner's yes of 2026-11-08 to both). localize's sentence states the map picture's size as sent:
# PICTURE, area C's 2000 x 1760 maps as mip_nav sends them (mapnav_agent.pictures.map_sent_size: 1143 x 1006).
from mapnav_agent.pictures import map_sent_size  # noqa: E402
PICTURE = map_sent_size(2000, 1760)
VARIANTS = {"map2world_u": None, "map2world_k": {"fx": 0.25, "fy": 0.5, "heading_map_deg": 90.0}, "map2world_no_map": None, "map2world_oracle": None}
# The briefing's card version (mip/prompts/fragments/map2world_card.yaml), mip_nav's default since 2026-11-04: setting U told the Go2's card.
# The first version's goldens above stay, for the runs made with it (robot_words small_robot).
CARD_GOLDEN = "map2world_u.card_go2_harness"
CARD_VARIANT, CARD = "map2world_u", "go2_harness"
# A run that turns an option off reads one golden each (an ablation, or a comparison with the rows made before it): {golden: (card id or
# None, step_actions)}. localize=no reads 0.7.0's default words; declare_unreachable=no localize's alone; both off read the words approved
# before 0.7.0 (also in the card version). map_text=none (the picture-only ablation, P24 B2) has no golden: it leaves out the parse block of
# the map turn, a tool result, which a trip test checks (test_trip_offline.py).
OFF_GOLDENS = {"map2world_u.localize_no": (None, ("declare_unreachable",)),
               "map2world_u.declare_unreachable_no": (None, ("localize",)),
               "map2world_u.localize_no.declare_unreachable_no": (None, ()),
               f"{CARD_GOLDEN}.localize_no.declare_unreachable_no": (CARD, ())}
# The versions a cell turns on, beside the default optional actions: the routes ablation cell (fw-22, approved as an ablation only; its
# observe phrase P24's): {golden: (cell, step_actions)}.
OPTIONAL = {"map2world_u.routes": ("map2world_routes", DEFAULT_STEP_ACTIONS)}
# The map as a list (P30, map_text list and list_xy, behind the working map's gate): what the map turn sends in place of the JSON, as
# mip_nav makes it (trip.build_map_list), for area C L2's cached reading at PICTURE, without and with positions. Its words live in the
# toolkit (mapnav_toolkit.working_map_words), outside MIP's tree, so they are pinned here too (MAINTAINING 9.1, 9.3).
LIST_READING = ("39b92b935319c19df776059f615a319f6aaabf3cb20a3210c409e65395bbad39",
                "83f47e711dfdee3dab79ec3ffe7ed7ed1a52fd002601fb7d973b11929769e461")      # its key, its topology's sha256
LIST_GOLDENS = {f"map_list.{LIST_READING[0][:12]}": "list", f"map_list_xy.{LIST_READING[0][:12]}": "list_xy"}
# The card version told with its declared limits (show_limits, an ablation) and no door action: made at the base of the door words' switch
# (O-a, 2026-11-11) before any change to the card's text and held since, so the card's door line a run without open_door reads ("Doors: it
# passes only doorways that are already open.") is pinned byte for byte.
LIMITS_GOLDEN = f"{CARD_GOLDEN}.show_limits"
# The door action (open_door=yes, off by default; its words approved, fw-32): what a run offering it reads beside the default optional
# actions, without a card, and with the card told with its declared limits (whose doors' line it changes, fw-32 (e)): {golden: (card id or
# None, show_limits)}.
DOOR_ACTIONS = step_actions_in({"open_door": "yes"})
DOOR_GOLDENS = {"map2world_u.open_door": (None, False), f"{LIMITS_GOLDEN}.open_door": (CARD, True)}
# The briefings of a run with the owned map (P31, working_map graph, behind its own flag, which the re-pin opens in its own process):
# {golden: (setting's variant, card id or None)}, each rendered as the trip renders it (trip.GRAPH_VARIANTS, prompt_overrides with
# graph): the map tool's line in the briefing, step's clause, and the map tool's description.
GRAPH_GOLDENS = {"map2world_u_graph": ("map2world_u", None), "map2world_k_graph": ("map2world_k", None),
                 f"map2world_u_graph.card_{CARD}": ("map2world_u", CARD)}


def listed(map_text, reading=LIST_READING, picture=PICTURE):
    """The list a run of ``map_text`` sends for a cached reading (its key, its topology's sha256) at the map picture's size as sent."""
    from mapnav_toolkit.map_parse import CACHE
    from mip_nav.trip import build_map_list
    return build_map_list(map_text, (Path(CACHE) / reading[0] / "topology.json").read_bytes(), reading[1], picture)


def card(card_id):
    from mapnav_toolkit.robot_card import card_path, load_card
    return load_card(card_path(card_id))


def default_actions(variant):
    """The optional step actions a default run of the variant offers: a withheld map (the no-map briefing) has no picture to localize on."""
    return step_actions_in({"map_condition": "withheld" if variant == NO_MAP_VARIANT else "shown"})


def rendered(variant, start_pose, cell=DEFAULT_CELL, card_id=None, show_limits=False, step_actions=None, picture=PICTURE, graph=False,
             route=None):
    actions = default_actions(variant) if step_actions is None else step_actions
    from mip_nav.trip import aside_told           # step's sideways clause, as the trip of the cell has it (W4)
    overrides = prompt_overrides(RIG, longest_walk_m=20.0, arrival_m=3.0, start_pose=start_pose,
                                 variant=GRAPH_VARIANTS[variant] if graph else variant,
                                 card=None if card_id is None else card(card_id), show_limits=show_limits, step_actions=actions,
                                 picture=None if variant == NO_MAP_VARIANT else picture, graph=graph, route=route,
                                 aside=aside_told(cell))
    done = subprocess.run([mip_python(), str(HERE / "words.py"), cell, REQUEST, "harness=cc", "model=opus-5.5", *overrides],
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-1500:]
    return done.stdout


def main():
    GOLDEN.mkdir(parents=True, exist_ok=True)
    for variant, start_pose in VARIANTS.items():
        (GOLDEN / f"{variant}.json").write_text(rendered(variant, start_pose))
    (GOLDEN / f"{CARD_GOLDEN}.json").write_text(rendered(CARD_VARIANT, None, card_id=CARD))
    (GOLDEN / f"{LIMITS_GOLDEN}.json").write_text(rendered(CARD_VARIANT, None, card_id=CARD, show_limits=True))
    for name, (card_id, show_limits) in DOOR_GOLDENS.items():
        (GOLDEN / f"{name}.json").write_text(rendered(CARD_VARIANT, None, card_id=card_id, show_limits=show_limits, step_actions=DOOR_ACTIONS))
    for name, (card_id, actions) in OFF_GOLDENS.items():
        (GOLDEN / f"{name}.json").write_text(rendered("map2world_u", None, card_id=card_id, step_actions=actions))
    for name, (cell, actions) in OPTIONAL.items():
        (GOLDEN / f"{name}.json").write_text(rendered("map2world_u", None, cell=cell, step_actions=actions))
    from mip_nav.trip import LOCALIZER_CELLS      # the localizer cells' words, approved for test rows (O108): one golden each
    for cell in LOCALIZER_CELLS:
        (GOLDEN / f"{cell}.json").write_text(rendered("map2world_u", None, cell=cell))
    for name, map_text in LIST_GOLDENS.items():
        (GOLDEN / f"{name}.txt").write_bytes(listed(map_text).encode("utf-8"))
    import mapnav_agent.tools as T
    T.WORKING_GRAPH_WORDS_APPROVED = True          # on since fw-36; set in this process too, so the goldens never rest on that default
    for name, (variant, card_id) in GRAPH_GOLDENS.items():
        (GOLDEN / f"{name}.json").write_text(rendered(variant, VARIANTS[variant], card_id=card_id, graph=True))
    print(json.dumps(sorted(p.name for p in GOLDEN.iterdir())))


if __name__ == "__main__":
    if "--repin" in sys.argv:
        main()
    else:
        sys.exit("golden_words.py --repin writes the goldens; test_words.py checks them")
