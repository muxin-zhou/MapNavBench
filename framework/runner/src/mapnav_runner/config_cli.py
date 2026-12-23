"""Configuration v1 on the runner's side (C9): each harness's generated config schema (``./mapnav config-schemas``)
and what each role sees (``./mapnav roles``), both from the harnesses' own contracts (``describe``, asked in a process
of their own) and their resolved default configs (``mapnav_agent.harness_config``).

    ./mapnav config-schemas [--write]                       # check (or write) configs/schemas/config/v1/harnesses/<h>.schema.json
    ./mapnav roles [--harness H] [--markdown | --latex]     # per harness and role: inputs, channels, tools, models
    ./mapnav roles --config FILE | --variant FILE [--markdown | --latex]   # one harness's roles under that config

The roles table (owner decision R9 a) is generated, never typed: each role's cell is its declaration
(``Role.sees``, in ``mapnav_agent.channels``' vocabulary), which every call is checked against before it is sent and
which each harness's golden trips send exactly (its ``test_golden.py``); ``controller_note:*`` reads as the resolved
``blocked_note`` option words it, ``robot_card`` as the resolved ``robot_card`` option gives it. The inputs column is
read off the command the runner really builds for the harness (``designs.Design.command``): a flag of that command the
table cannot classify is refused, so a new input cannot go missing from the table. The legend is the vocabulary's
meanings. A harness without a model role (a reference bound) gets one row, its inputs and no channel.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, List, Optional

from mapnav_agent import channels as ch
from mapnav_agent import harness_config as hc
from mapnav_agent.config import ORACLE_SETTING, map_free_sees, setting_sees

from . import designs
from .paths import REPO

COMMANDS = ("config-schemas", "roles")
SCHEMA_DIR = REPO / "configs" / "schemas" / "config" / "v1"          # the configuration v1 schema files (the runner's to check)
HARNESS_SCHEMAS = SCHEMA_DIR / "harnesses"
# The flags of a harness's command (designs.Design.command) that carry an episode input, and the table's word for
# each; and the flags that carry none (where its records go, its models, budgets, caps, options and authorizations).
INPUT_FLAGS = {"--map": "raw map image", "--request": "request", "--success-radius-m": "success radius",
               "--level": "level",
               "--start-pose-map": "start pose on the map (K)", "--seed": "the run's seed",
               "--episode-id": "the episode's public id", "--repeat": "the run's repeat index",
               "--oracle-socket": "the oracle channel (labelled)", "--oracle-row": "the labelled oracle row it serves",
               "--robot-card": "the told robot's card"}
# The inputs a map-free harness (its contract declares ``map_free``) is handed and leaves unread: the raw map (every
# method gets it, owner decision R10) and, in setting K, the start pose on it (every K harness takes it); the table
# says so after their words.
MAP_FREE_UNREAD = ("--map", "--start-pose-map")
UNREAD = " (handed, unread: map-free)"
RUN_FLAGS = ("--plugin", "--adapter-config", "--records", "--model-timeout-s", "--budgets", "--caps", "--execute",
             "--allow-model-calls")
# The sentinel values the table's command is built with (none is ever run).
_SENTINEL_POSE = {"fx": 0.5, "fy": 0.5, "heading_map_deg": 0.0}
_SENTINEL_RADIUS_M = 3.0          # every run tells its method the success radius (episode.success_radius)
NO_ROLE = "(no model role)"


def add_parsers(sub) -> None:
    p = sub.add_parser("config-schemas")
    p.add_argument("--write", action="store_true")
    p = sub.add_parser("roles")
    p.add_argument("--harness", action="append", choices=sorted(designs.DESIGNS_BY_NAME))
    p.add_argument("--config", metavar="FILE")
    p.add_argument("--variant", metavar="FILE")
    shape = p.add_mutually_exclusive_group()
    shape.add_argument("--markdown", action="store_true", help="the table and its legend in Markdown")
    shape.add_argument("--latex", action="store_true", help="the table and its legend in LaTeX, for the paper")


def schema_text(design: designs.Design) -> str:
    """The harness's generated config schema as its file holds it."""
    return json.dumps(hc.harness_schema(design.contract, design.budget_defaults()), indent=2) + "\n"


def schema_drift(names: Optional[Iterable[str]] = None) -> List[str]:
    """The harnesses whose configs/schemas/config/v1/harnesses/<h>.schema.json is missing or not the one their contract
    generates (``./mapnav config-schemas --write`` regenerates them)."""
    out = []
    for name in sorted(names or designs.DESIGNS_BY_NAME):
        path = HARNESS_SCHEMAS / f"{name}.schema.json"
        if not path.is_file() or path.read_text(encoding="utf-8") != schema_text(designs.get(name)):
            out.append(name)
    return out


def write_schemas() -> List[Path]:
    HARNESS_SCHEMAS.mkdir(parents=True, exist_ok=True)
    out = []
    for name in sorted(designs.DESIGNS_BY_NAME):
        path = HARNESS_SCHEMAS / f"{name}.schema.json"
        path.write_text(schema_text(designs.get(name)), encoding="utf-8")
        out.append(path)
    return out


def _model_words(chosen: dict) -> str:
    effort = f", effort {chosen['effort']}" if chosen.get("effort") else ""
    return f"{chosen['model']} ({chosen['backend']}{effort})"


def inputs_of(design: designs.Design, setting: str, options: dict) -> List[str]:
    """The episode inputs the runner passes the harness in ``setting``: read off the command the runner builds
    (``Design.command``, with sentinel values, never run). ValueError for a flag that is neither an input, a run flag,
    a role's flag nor an option's. A map-free harness's raw map and K start pose read "handed, unread (map-free)"
    (``MAP_FREE_UNREAD``)."""
    roles = design.roles
    oracle_row = "oracle" in design.inputs and bool(ORACLE_SETTING.fullmatch(setting))
    call = designs.MethodCall(
        python="python", map_path=Path("/map.png"), request="request", level="L0", adapter_path=Path("/adapter.json"),
        records=Path("/records"), models=design.models(), budgets={}, executables={}, options=options,
        model_timeout_s=1500.0, start_pose_map=dict(_SENTINEL_POSE) if setting == "K" else None,
        success_radius_m=_SENTINEL_RADIUS_M,
        seed=0 if "seed" in design.inputs else None,
        episode={"episode_id": "episode", "repeat": 0} if "episode" in design.inputs else None,
        robot_card="/card.json" if "robot_card" in design.inputs else None,
        oracle_socket="/oracle.sock" if oracle_row else None, oracle_row=setting if oracle_row else None)
    known = set(RUN_FLAGS) | {o.flag for o in design.options} | {
        role.flag(what) for role in roles for what in ("backend", "model", "effort", "option")}
    out, map_free = [], design.map_free_in(options)
    for token in design.command(call)[4:]:              # after: python -m <package> navigate
        if not token.startswith("--"):
            continue                                    # a flag's value
        if token in INPUT_FLAGS:
            out.append(INPUT_FLAGS[token] + (UNREAD if map_free and token in MAP_FREE_UNREAD else ""))
        elif token not in known:
            raise ValueError(f"{design.name}'s command passes {token}, which the roles table cannot classify: name it "
                             f"in config_cli.INPUT_FLAGS (an episode input) or RUN_FLAGS")
    return out


def channel_words(entry: str, options: dict) -> str:
    """A declaration entry as the table prints it: the channel, a wildcard camera as every camera of its rig, the
    blocked note as the resolved option words it, the robot card as the resolved option gives it."""
    base, parameter = ch.split(entry)
    if base == "controller_note" and parameter == ch.WILDCARD:
        note = options.get("blocked_note")
        return f"controller_note:{note} (blocked_note option)" if note else "controller_note:* (as the harness words it)"
    if base == "robot_card":
        card = options.get("robot_card", "none")
        if card == "none":
            return "robot_card (none by default; robot_card option)"
        return f"robot_card {card} ({'with' if options.get('show_limits') == 'yes' else 'without'} its limits)"
    if parameter == ch.WILDCARD and ch.CHANNELS[base].parameter == ch.CAMERA:
        return f"{base}:* (cameras of its rig)"
    return entry


def role_rows(design: designs.Design, config: Optional[dict] = None) -> List[dict]:
    """One row per role: the harness's inputs (``inputs_of``), what the role is shown (its declaration, as
    ``channel_words`` prints it, and the raw entries as ``channels``), its tools, and the model it runs (a decision
    model for an API role). A harness without a role: one row with its inputs."""
    contract = design.contract
    config = config or hc.defaults(contract, design.budget_defaults())
    options = config["options"]
    inputs = inputs_of(design, config["setting"], options)
    rows = []
    narrowed = design.map_free_option is not None and design.map_free_in(options)    # a run without the map
    # what only an oracle row shows, there; of several rows (their channels a mapping, O105), only its own row's
    row_channels = (design.oracle_channels_of(config["setting"]) if isinstance(design.oracle_channels, dict)
                    else None)
    for role in contract["roles"]:
        sees = setting_sees(role.get("sees") or (), config["setting"], row_channels)
        declared = list(map_free_sees(sees) if narrowed else sees)
        chosen = config["roles"][role["name"]]
        cli = role.get("effort") is not None
        rows.append({"harness": design.name, "role": role["name"], "setting": config["setting"], "inputs": inputs,
                     "channels": declared, "shown": [channel_words(entry, options) for entry in declared],
                     "tools": list(config["tools"].get(role["name"], [])),
                     "kind": "frontier model" if cli else "decision model", "model": _model_words(chosen)})
    if not rows:
        rows.append({"harness": design.name, "role": NO_ROLE, "setting": config["setting"], "inputs": inputs,
                     "channels": [], "shown": [], "tools": [], "kind": "no model", "model": "none"})
    return rows


def legend(rows: Iterable[dict]) -> List[dict]:
    """The legend of the table: the meaning of every channel its rows name (mapnav_agent.channels)."""
    return ch.legend([entry for row in rows for entry in row["channels"]])


def roles_markdown(rows: List[dict], *, with_legend: bool = False) -> str:
    lines = ["| harness | role | inputs (harness) | shown per call | tools | model |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['harness']} ({r['setting']}) | {r['role']} | {', '.join(r['inputs'])} | "
                     f"{'; '.join(r['shown']) or 'nothing'} | {', '.join(r['tools']) or 'none'} | "
                     f"{r['kind']}: {r['model']} |")
    if with_legend:
        lines += ["", "| channel | meaning |", "|---|---|"]
        lines += [f"| `{row['channel']}` | {row['meaning']} |" for row in legend(rows)]
    return "\n".join(lines)


_LATEX = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{",
          "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


def latex_escape(text: str) -> str:
    return "".join(_LATEX.get(c, c) for c in text)


def roles_latex(rows: List[dict]) -> str:
    """The table and its legend for the paper (LaTeX, booktabs; generated, never edited by hand)."""
    e = latex_escape
    out = [r"% generated by ./mapnav roles --latex (framework/runner config_cli.py); do not edit",
           r"\begin{tabular}{llp{3.0cm}p{6.0cm}p{2.0cm}p{2.6cm}}", r"\toprule",
           r"harness & role & inputs (harness) & shown per call & tools & model \\", r"\midrule"]
    for r in rows:
        shown = ", ".join(r"\texttt{" + e(word) + "}" for word in r["shown"]) or "nothing"
        out.append(f"{e(r['harness'])} ({e(r['setting'])}) & {e(r['role'])} & {e(', '.join(r['inputs']))} & "
                   f"{shown} & {e(', '.join(r['tools'])) or 'none'} & {e(r['kind'] + ': ' + r['model'])} \\\\")
    out += [r"\bottomrule", r"\end{tabular}", "", r"\begin{tabular}{lp{11cm}}", r"\toprule",
            r"channel & meaning \\", r"\midrule"]
    out += [r"\texttt{" + e(row["channel"]) + "} & " + e(row["meaning"]) + r" \\" for row in legend(rows)]
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def main(args) -> int:
    if args.command == "config-schemas":
        if args.write:
            for path in write_schemas():
                print(f"wrote {path}")
            return 0
        drift = schema_drift()
        if drift:
            print(json.dumps({"status": "drift", "harnesses": drift,
                              "fix": "./mapnav config-schemas --write, then review the diff"}))
            return 1
        print(json.dumps({"status": "ok", "harnesses": sorted(designs.DESIGNS_BY_NAME)}))
        return 0
    if args.config or args.variant:
        rows = role_rows(*configured(args))
    else:
        rows = [row for name in (args.harness or sorted(designs.DESIGNS_BY_NAME))
                for row in role_rows(designs.get(name))]
    if args.latex:
        print(roles_latex(rows))
    elif args.markdown:
        print(roles_markdown(rows, with_legend=True))
    else:
        print(json.dumps({"rows": rows, "legend": legend(rows)}, indent=2))
    return 0


def configured(args) -> tuple:
    """(the harness, its resolved config) of ``roles --config FILE`` / ``--variant FILE``: the files name their
    harness (one harness; a --harness flag must be that one); resolved as a run resolves them, with no flags.
    ValueError for a file the checks refuse."""
    config = hc.config_from_file(hc.read_json_file(args.config, "--config"), f"--config {args.config}") \
        if args.config else None
    variant = hc.read_json_file(args.variant, "--variant") if args.variant else None
    names = {doc.get("harness") for doc in (config, variant) if doc is not None}
    if len(names) != 1 or not all(isinstance(n, str) for n in names):
        raise ValueError(f"--config and --variant name one harness each, the same one, not {sorted(map(str, names))}")
    name = names.pop()
    if args.harness and args.harness != [name]:
        raise ValueError(f"the config is {name}'s; --harness {args.harness} names another")
    design = designs.get(name)
    resolved, _ = hc.resolve(design.contract, design.budget_defaults(), config=config, variant=variant)
    return design, resolved
