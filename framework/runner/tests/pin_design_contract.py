"""The cases of tests/data/design_contract.json and the one way their commands are built; run it to re-pin the file
after a deliberate change, then review the diff:

    python -B framework/runner/tests/pin_design_contract.py

Each case is a runner-level request (its --purpose when it is not a comparison run; the run's --model/--backend/--effort
per role, which in a comparison run name every CLI role's model, --executable per role, --budgets,
--caps when a case changes a benchmark cap, --option, --model-timeout-s, the K start pose the episode row gives, and
--method-plugin, --setting, the run's seed and the oracle relay's socket when a case has one) for episode
area_C-L2-dev-0029; its pin is the resolved run (setting, models, options, the benchmark caps and the rule of the walk
cap, the success radius the method is told, wall limit, the method plug-ins' modules when there are any) and the method
command the runner builds (its --caps with the walk cap null: the method is never told it; its --success-radius-m),
with placeholder paths
(``PLACEHOLDERS``; the
repository root as ``<repo>``, executables under /opt/cli). Together the cases set every CLI role's executable, every
option value, budgets and a method plug-in, for every harness, and run every decision role of every harness at each
provider (tests/test_designs.py checks these); some name the provider by the model's id, others give it by
--backend. The file's other blocks are pinned by hand: the shared episode constants, the evaluation summary of one
scored episode and the episode statuses.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
GOLDEN = HERE / "data" / "design_contract.json"
EPISODE = "area_C-L2-dev-0029"
REQUEST_TEXT = "Please take me to the big grassy field"
PLACEHOLDERS = {"python": "<python>", "map": "/E/map.png",
                "adapter": "/T/inputs/adapter.json", "records": "/T/method", "repo": "<repo>",
                "robot_card": "/T/robot_card.json"}
START_POSE = {"fx": 0.25, "fy": 0.75, "heading_map_deg": 30.0}
CLAUDE, CODEX = "/opt/cli/claude", "/opt/cli/codex"
# The method plug-in of the plug-in cases: the toolkit's test-only toy family module (framework/toolkit/tests)
PLUGIN, PLUGIN_FOLDER = "toy_semantic_family", HERE.parents[2] / "framework" / "toolkit" / "tests"
SOURCE = ("What the runner builds, pinned: for each case, a runner-level request, the run it resolves and the method "
          "command (mapnav_runner.designs: one builder for every design, from the design's own describe), with "
          "placeholder paths; written by runner/tests/pin_design_contract.py. Also each design's pending event kinds "
          "(written by the same script), and, pinned by hand, the shared episode constants, the evaluation summary of "
          "one scored episode (runner/tests/test_gate_scoring.py) and the episode statuses.")


def request(models=None, budgets=None, executables=None, options=None, model_timeout_s=1500, start_pose_map=None,
            method_plugins=None, caps=None, purpose="comparison", setting=None, seed=None, oracle_socket=None):
    return {**({"purpose": purpose} if purpose != "comparison" else {}),
            "models": models or {}, "budgets": budgets or {}, "executables": executables or {},
            "options": options or {}, "model_timeout_s": model_timeout_s, "start_pose_map": start_pose_map,
            **({"method_plugins": method_plugins} if method_plugins else {}), **({"caps": caps} if caps else {}),
            **({"setting": setting} if setting else {}), **({"seed": seed} if seed is not None else {}),
            **({"oracle_socket": oracle_socket} if oracle_socket else {})}


# Model ids a run may choose (made up: each names its backend by its family's prefix, or by --backend for one of no
# family); the defaults are the framework's default frontier model (mapnav_agent.gateways) and each decision role's
# own (Jev 1.13, Jev 1.14). d1 and d1-ultra are Liquid AI's decision models (mapnav_toolkit.decisions).
GPT_MODEL, NO_FAMILY_MODEL = "gpt-pinned-test", "own-pinned-test"
# A comparison run names every CLI role's model (--model ROLE=MODEL; the runner refuses it otherwise): the cases name
# the default frontier model (mapnav_agent.gateways.DEFAULT_FRONTIER_MODEL, test_designs.py checks it) where they choose
# no other; the "-defaults" cases are diagnostic runs, which run that default unnamed.
DEFAULT_FRONTIER = "claude-opus-5-5"
CLI_ROLES = {"mip_nav": ("navigator",), "oracle_route": (), "random_walk": ()}    # the reference harnesses have no role
# The harnesses the runner's tests pin (these cases, their pending kinds, their dry runs): ours and the reference
# bounds. Any other harness found is held to ./mapnav conformance instead (mapnav_runner.conformance), never added
# here to be accepted (test_designs.py::test_every_harness_outside_the_pins_is_conformant).
PINNED = tuple(sorted(CLI_ROLES))


def cli_roles(design: str) -> tuple:
    """The harness's CLI roles: a pinned harness's as pinned here; any other harness's (held to ./mapnav conformance,
    never pinned) as its contract declares them, so the runner's generic tests run on it too."""
    if design in CLI_ROLES:
        return CLI_ROLES[design]
    from mapnav_runner import designs
    return tuple(role.name for role in designs.get(design).roles if role.cli)


def named(design: str, models=None) -> dict:
    """``models`` with the default frontier model named for each of the harness's CLI roles that names none."""
    models = {role: dict(chosen) for role, chosen in (models or {}).items()}
    for role in cli_roles(design):
        models.setdefault(role, {}).setdefault("model", DEFAULT_FRONTIER)
    return models

SEED, ORACLE_SOCKET = 1863939646, "/tmp/mapnav_oracle_pin.sock"     # the episode's public seed; a relay socket

CASES = [
    ("mip_nav-defaults", "mip_nav", request(purpose="diagnostic")),
    ("mip_nav-effort-every-executable", "mip_nav", request(models=named("mip_nav", {"navigator": {"effort": "medium"}}),
                                                           budgets={"max_step_actions": 6},
                                                           executables={"navigator": CLAUDE})),
    ("mip_nav-models", "mip_nav", request(models={"navigator": {"model": GPT_MODEL}}, executables={"navigator": CODEX},
                                          model_timeout_s=900.5)),
    ("mip_nav-codex-no-family", "mip_nav", request(
        models=named("mip_nav", {"navigator": {"backend": "codex", "model": NO_FAMILY_MODEL}}),
        budgets={"longest_walk_m": 12.5}, caps={"max_wall_s": 1800}, executables={"navigator": CODEX})),
    ("mip_nav-map-blank", "mip_nav", request(models=named("mip_nav"), options={"map_condition": "blank"})),
    ("mip_nav-map-withheld", "mip_nav", request(models=named("mip_nav"), options={"map_condition": "withheld"})),
    ("mip_nav-full-views", "mip_nav", request(models=named("mip_nav"), options={"view_size": "full"})),
    # The camera option (rigs are data, owner request 2026-10-22) naming cameras of the default rig.
    ("mip_nav-cameras", "mip_nav", request(models=named("mip_nav"),
                                           options={"navigator_cameras": "front_b000,front_b090,front_b270"})),
    # each cell, the one whose tool reads depth with the type of input that holds it
    ("mip_nav-cell-map2world_free_depth", "mip_nav", request(models=named("mip_nav"), options={
        "cell": "map2world_free_depth", "tool_input": "rgbd"})),
    *[(f"mip_nav-cell-{cell}", "mip_nav", request(models=named("mip_nav"), options={"cell": cell}))
      for cell in ("map2world_free_jev", "map2world_free_no_arrival", "map2world_free_tool",
                   "map2world_free_walk", "map2world_jev")],
    # the localizer cells (Stage 2 Phase 3; their words approved for test rows, O108), each with the type of input its tools read
    ("mip_nav-cell-map2world_loc_vo", "mip_nav", request(models=named("mip_nav"), options={"cell": "map2world_loc_vo"})),
    ("mip_nav-cell-map2world_loc_vo_mvl", "mip_nav", request(models=named("mip_nav"), options={
        "cell": "map2world_loc_vo_mvl", "tool_input": "rgbd"})),
    ("mip_nav-method-plugin", "mip_nav", request(models=named("mip_nav"), method_plugins=[PLUGIN])),
    # the briefing's first version ("a small robot") and the card's declared limits (the show_limits ablation)
    ("mip_nav-robot-words-small-robot", "mip_nav", request(models=named("mip_nav"), options={"robot_words": "small_robot"})),
    ("mip_nav-show-limits", "mip_nav", request(models=named("mip_nav"), options={"show_limits": "yes"})),
    # the optional step actions: localize (fw-19, the point form, on by default since mip_nav 0.8.0) and declare_unreachable (fw-20, on
    # by default since 0.7.0), each turned off; the picture-only ablation (map_text none, P24 B2); the routes ablation cells (fw-22)
    ("mip_nav-localize-off", "mip_nav", request(models=named("mip_nav"), options={"localize": "no"})),
    ("mip_nav-declare-unreachable-off", "mip_nav", request(models=named("mip_nav"), options={"declare_unreachable": "no"})),
    ("mip_nav-map-text-none", "mip_nav", request(models=named("mip_nav"), options={"map_text": "none"})),
    # the drawn reader (W7): the map's exact text, written from the record of its drawing, in the place of the model's reading
    ("mip_nav-map-reader-drawn", "mip_nav", request(models=named("mip_nav"), options={"map_reader": "drawn"})),
    # the map as a list and the working map in the loop (P30; ablations approved for test rows, fw-35)
    ("mip_nav-map-text-list", "mip_nav", request(models=named("mip_nav"), options={"map_text": "list"})),
    ("mip_nav-map-text-list-xy", "mip_nav", request(models=named("mip_nav"), options={"map_text": "list_xy"})),
    ("mip_nav-working-map-on", "mip_nav", request(models=named("mip_nav"), options={"map_text": "list", "working_map": "on"})),
    # the owned map (P31; an ablation approved for test rows, fw-36): on the main row's reading and on a list
    ("mip_nav-working-map-graph", "mip_nav", request(models=named("mip_nav"), options={"working_map": "graph"})),
    ("mip_nav-working-map-graph-list", "mip_nav", request(models=named("mip_nav"), options={"map_text": "list", "working_map": "graph"})),
    # the tracked position (P35; an ablation approved for test rows, fw-38), in setting U, the default (K is refused by navigate)
    ("mip_nav-position-tracked", "mip_nav", request(models=named("mip_nav"), options={"position": "tracked"})),
    # the odometry line (round 3 T3; an ablation approved for test rows, fw-40): alone, and with the tracked position (setting U)
    ("mip_nav-odometry-line", "mip_nav", request(models=named("mip_nav"), options={"odometry": "line"})),
    ("mip_nav-odometry-line-position-tracked", "mip_nav", request(models=named("mip_nav"),
                                                               options={"odometry": "line", "position": "tracked"})),
    # point and go (round 3 T5; an ablation approved for test rows, fw-42): alone, with the tracked position and with the odometry
    # line (setting U)
    ("mip_nav-go-to-point", "mip_nav", request(models=named("mip_nav"), options={"go_to": "point"})),
    ("mip_nav-go-to-point-position-tracked", "mip_nav", request(models=named("mip_nav"),
                                                             options={"go_to": "point", "position": "tracked"})),
    ("mip_nav-go-to-point-odometry-line", "mip_nav", request(models=named("mip_nav"),
                                                          options={"go_to": "point", "odometry": "line"})),
    # the measured arrival (round 3 T8; an ablation approved for test rows, fw-45): alone and with point and go (setting U)
    ("mip_nav-arrival-mark-depth", "mip_nav", request(models=named("mip_nav"), options={"arrival_mark": "depth"})),
    ("mip_nav-arrival-mark-depth-go-to-point", "mip_nav", request(models=named("mip_nav"),
                                                                 options={"arrival_mark": "depth", "go_to": "point"})),
    # the map gap (round 3 T12; an ablation approved for test rows, fw-47): each value alone and with the measured arrival (setting U)
    ("mip_nav-map-gap-stated", "mip_nav", request(models=named("mip_nav"), options={"map_gap": "stated"})),
    ("mip_nav-map-gap-stated-reading", "mip_nav", request(models=named("mip_nav"), options={"map_gap": "stated_reading"})),
    ("mip_nav-map-gap-stated-arrival-mark-depth", "mip_nav", request(models=named("mip_nav"),
                                                                    options={"map_gap": "stated", "arrival_mark": "depth"})),
    ("mip_nav-map-gap-stated-reading-arrival-mark-depth", "mip_nav", request(
        models=named("mip_nav"), options={"map_gap": "stated_reading", "arrival_mark": "depth"})),
    # the door action (fw-27 (1), its words approved: fw-32), off by default, with the card's limits told (its door line, fw-32 (e))
    ("mip_nav-open-door", "mip_nav", request(models=named("mip_nav"), options={"open_door": "yes", "show_limits": "yes"})),
    *[(f"mip_nav-cell-{cell}", "mip_nav", request(models=named("mip_nav"), options={"cell": cell}))
      for cell in ("map2world_free_routes", "map2world_routes")],
    # mip_nav in setting K (the start pose on the map as --start-pose-map) and its labelled oracle rows (the socket and,
    # of several rows, the row it serves: --oracle-row, O105)
    ("mip_nav-K", "mip_nav", request(models=named("mip_nav"), start_pose_map=START_POSE, setting="K")),
    ("mip_nav-oracle-pose", "mip_nav", request(models=named("mip_nav"), setting="oracle-pose",
                                               oracle_socket=ORACLE_SOCKET)),
    ("mip_nav-oracle-start-route", "mip_nav", request(models=named("mip_nav"), setting="oracle-start-route",
                                                      oracle_socket=ORACLE_SOCKET)),
    # the told route's forms in that row (Stage 2 Phase 0.5's arms A, B and C; their words approved for diagnostic rows, O107)
    *[(f"mip_nav-oracle-start-route-route-form-{arm}", "mip_nav", request(models=named("mip_nav"), setting="oracle-start-route",
                                                                         oracle_socket=ORACLE_SOCKET, options={"route_form": arm}))
      for arm in ("drawn", "suggested", "checkpoints")],
    # the row in which the robot may ask a person where it is (W6's ask_where tool; its words in use since fw-65)
    *[(f"mip_nav-oracle-ask-where-{questions}", "mip_nav", request(models=named("mip_nav"), setting="oracle-ask-where",
                                                                  oracle_socket=ORACLE_SOCKET, options={"ask_where": questions}))
      for questions in ("1", "2", "3")],
    # The reference bounds (harnesses/reference/): no role; the oracle row's socket, the random walk's seed in U and K,
    # and a walk cap the run gives (no rule of the table; the method is not told it either).
    ("oracle_route-defaults", "oracle_route", request(oracle_socket=ORACLE_SOCKET)),
    ("oracle_route-budgets", "oracle_route", request(budgets={"max_steps": 300}, caps={"max_wall_s": 1800},
                                                     oracle_socket=ORACLE_SOCKET)),
    ("random_walk-defaults", "random_walk", request(seed=SEED)),
    ("random_walk-K-budgets", "random_walk", request(budgets={"max_actions": 100}, start_pose_map=START_POSE,
                                                     setting="K", seed=SEED)),
    ("random_walk-walk-cap", "random_walk", request(caps={"max_walk_m": 300.0}, seed=SEED)),
]


def build(design_name: str, req: dict):
    """(the resolved run, the method command with placeholders) for one case, the way an episode builds them."""
    from mapnav_runner import designs, episode, machine
    from mapnav_runner.paths import REPO
    if req.get("method_plugins") and str(PLUGIN_FOLDER) not in sys.path:
        sys.path.append(str(PLUGIN_FOLDER))
    spec = episode.make_spec(design_name, EPISODE, machine.Machine(), mode="dry-run", models=req["models"],
                             purpose=req.get("purpose", "comparison"),
                             budgets=req["budgets"], executables=req["executables"], options=req["options"],
                             model_timeout_s=req["model_timeout_s"], method_plugins=req.get("method_plugins", ()),
                             caps=req.get("caps"), setting=req.get("setting"))
    # as an episode builds it (episode.py: the start pose on the map in setting K only): a case giving a start pose in
    # another setting is a mistake in the case, never a pin
    if req["start_pose_map"] is not None and spec.setting != "K":
        raise SystemExit(f"case of {design_name}: a start pose in setting {spec.setting} (only K takes one)")
    design = designs.get(design_name)
    call = designs.MethodCall(python=PLACEHOLDERS["python"], map_path=Path(PLACEHOLDERS["map"]),
                              request=REQUEST_TEXT, level=spec.level,
                              adapter_path=Path(PLACEHOLDERS["adapter"]), records=Path(PLACEHOLDERS["records"]),
                              models=spec.models, budgets=spec.budgets, executables=spec.executables,
                              options=spec.options, model_timeout_s=spec.model_timeout_s,
                              start_pose_map=req["start_pose_map"] if spec.setting == "K" else None,
                              plugins=tuple(p["module"] for p in spec.method_plugins),
                              caps=episode.method_caps(spec.caps), success_radius_m=spec.success_radius_m,
                              seed=req.get("seed"), oracle_socket=req.get("oracle_socket"),
                              oracle_row=spec.setting if req.get("oracle_socket") else None,   # the row it serves (O105)
                              robot_card=PLACEHOLDERS["robot_card"] if design.reads_card(spec.options) else None,
                              episode=({"episode_id": EPISODE, "repeat": 0} if "episode" in design.inputs else None))
    command = [arg.replace(str(REPO), PLACEHOLDERS["repo"]) for arg in designs.get(design_name).command(call)]
    resolved = {"setting": spec.setting, "purpose": spec.purpose, "models": spec.models, "options": spec.options,
                "executables": spec.executables, "caps": spec.caps, "walk_cap_rule": spec.walk_cap_rule,
                "success_radius_m": spec.success_radius_m,
                "method_wall_s": spec.method_wall_s,
                **({"method_plugins": [p["module"] for p in spec.method_plugins]} if spec.method_plugins else {})}
    return resolved, command


def pinned() -> dict:
    """The file with its cases and pending kinds as today's code builds them; the hand-pinned blocks as they are."""
    from mapnav_runner import designs
    current = json.loads(GOLDEN.read_text()) if GOLDEN.exists() else {}
    cases = []
    for case_id, design_name, req in CASES:
        resolved, command = build(design_name, req)
        cases.append({"id": case_id, "design": design_name, "request": req, "resolved": resolved, "command": command})
    return {**current, "source": SOURCE, "placeholders": PLACEHOLDERS, "episode": EPISODE, "request_text": REQUEST_TEXT,
            "cases": cases, "pending_kinds": {name: list(designs.get(name).pending_kinds) for name in PINNED}}


def main() -> int:
    sys.path.insert(0, str(HERE.parents[2] / "framework" / "runner" / "src"))
    from mapnav_runner.paths import use_repository
    use_repository()
    GOLDEN.write_text(json.dumps(pinned(), indent=1, sort_keys=True) + "\n")
    print(f"wrote {GOLDEN}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
