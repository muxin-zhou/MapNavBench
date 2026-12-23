"""Configuration v1 (C9) on the runner's side: every pinned case of data/design_contract.json compiles from its config
alone to its pinned command (through the one builder, ``Design.command``); the schema files under
configs/schemas/config/v1/ are the ones the contracts generate and agree with the agent core's checks; variants compose over
the strict schema; ``./mapnav roles`` comes from the contracts and the resolved configs."""
import json
from pathlib import Path
import sys

import pytest

from mapnav_agent import harness_config as hc
from mapnav_agent.config import CLI_EFFORTS, setting_sees
from mapnav_agent.gateways import BACKENDS, NO_EFFORT
from mapnav_toolkit.decisions import PROVIDERS
from mapnav_runner import config_cli, designs, episode, machine
from mapnav_runner.paths import REPO

import pin_design_contract as pin

from mapnav_eval.run_config import CAP_NAMES    # the caps' order on the command line

GOLDEN = json.loads(pin.GOLDEN.read_text())
CASES = {c["id"]: c for c in GOLDEN["cases"]}
SCHEMA_DIR = REPO / "configs" / "schemas" / "config" / "v1"
EXAMPLES = SCHEMA_DIR / "examples"


def _json(value):
    return json.loads(json.dumps(value))


def compile_case(case: dict, *, variant=None, flags=None):
    """(resolved config, passed, command) of a pinned case from its config alone: the runner-level request as flags
    (or the flags given), resolved over the harness's contract, compiled through ``call_values`` into the builder, with
    the caps the method is told (``episode.method_caps`` of the run's: the walk cap null)."""
    design = designs.get(case["design"])
    req = case["request"]
    flags = flags if flags is not None else hc.flags_overlay(
        design.contract, setting=req.get("setting"), models=req["models"], budgets=req["budgets"], options=req["options"],
        model_timeout_s=req["model_timeout_s"])
    resolved, passed = hc.resolve(design.contract, design.budget_defaults(), variant=variant, flags=flags)
    values = hc.call_values(design.contract, resolved, passed, budgets=design.budget_defaults(),
                            model_timeout_s=req["model_timeout_s"])
    call = designs.MethodCall(
        python=pin.PLACEHOLDERS["python"], map_path=Path(pin.PLACEHOLDERS["map"]),
        request=pin.REQUEST_TEXT, level="L2",
        adapter_path=Path(pin.PLACEHOLDERS["adapter"]), records=Path(pin.PLACEHOLDERS["records"]),
        models=values["models"], budgets=values["budgets"], executables=req["executables"],
        options=values["options"], model_timeout_s=values["model_timeout_s"], start_pose_map=req["start_pose_map"],
        plugins=tuple(req.get("method_plugins") or ()), seed=req.get("seed"), oracle_socket=req.get("oracle_socket"),
        episode={"episode_id": pin.EPISODE, "repeat": 0} if "episode" in design.inputs else None,
        oracle_row=resolved["setting"] if req.get("oracle_socket") else None,      # the row the socket serves (O105)
        caps=episode.method_caps({k: case["resolved"]["caps"][k] for k in CAP_NAMES}),
        success_radius_m=case["resolved"]["success_radius_m"],
        robot_card=pin.PLACEHOLDERS["robot_card"] if design.reads_card(values["options"]) else None)
    command = [a.replace(str(REPO), pin.PLACEHOLDERS["repo"]) for a in design.command(call)]
    return resolved, passed, command


@pytest.mark.parametrize("case", GOLDEN["cases"], ids=lambda c: c["id"])
def test_each_pinned_case_compiles_from_its_config_to_its_pinned_command(case):
    resolved, passed, command = compile_case(case)
    assert command == case["command"]
    pinned = case["resolved"]
    assert resolved["setting"] == pinned["setting"] and resolved["options"] == pinned["options"]
    assert {r: {k: v for k, v in m.items() if k != "timeout_s"} for r, m in resolved["roles"].items()} == \
        pinned["models"]


@pytest.mark.parametrize("case", GOLDEN["cases"], ids=lambda c: c["id"])
def test_each_pinned_run_records_the_config_it_was_compiled_from(case):
    """make_spec (the production path, through which pin.build goes) holds the config whose compile is the command."""
    req = case["request"]
    if req.get("method_plugins") and str(pin.PLUGIN_FOLDER) not in sys.path:
        sys.path.append(str(pin.PLUGIN_FOLDER))
    spec = episode.make_spec(case["design"], pin.EPISODE, machine.Machine(), mode="dry-run", models=req["models"],
                             budgets=req["budgets"], executables=req["executables"], options=req["options"],
                             model_timeout_s=req["model_timeout_s"], method_plugins=req.get("method_plugins", ()),
                             purpose=req.get("purpose", "comparison"), caps=req.get("caps"),
                             setting=req.get("setting"))
    resolved, passed, _ = compile_case(case)
    assert spec.harness_config == _json(hc.resolved_file(resolved, passed))
    assert spec.harness_config["config_sha256"] == hc.config_sha256(spec.harness_config["resolved"])


# ----- the schema files -------------------------------------------------------------------------------------------
def _validator(schema_path: Path, pointer: str = ""):
    from jsonschema import Draft7Validator
    from referencing import Registry, Resource
    resources = []
    for path in [SCHEMA_DIR / "harness_config.schema.json", *sorted((SCHEMA_DIR / "harnesses").glob("*.json"))]:
        doc = json.loads(path.read_text())
        resources.append((doc["$id"], Resource.from_contents(doc)))
    registry = Registry().with_resources(resources)
    doc = json.loads(schema_path.read_text())
    Draft7Validator.check_schema(doc)
    schema = {"$ref": doc["$id"] + pointer} if pointer else doc
    return Draft7Validator(schema, registry=registry)


def _harness_schema(name: str) -> Path:
    return SCHEMA_DIR / "harnesses" / f"{name}.schema.json"


def test_every_harness_has_the_config_schema_its_contract_generates():
    """A new or changed harness cannot drift silently: regenerate with ./mapnav config-schemas --write."""
    assert config_cli.schema_drift() == []
    assert sorted(p.stem.split(".")[0] for p in (SCHEMA_DIR / "harnesses").glob("*.json")) == \
        sorted(designs.DESIGNS_BY_NAME)


def test_the_common_part_is_the_closed_list_and_its_enums_are_the_registries():
    common = json.loads((SCHEMA_DIR / "harness_config.schema.json").read_text())
    assert common["additionalProperties"] is False and tuple(common["required"]) == hc.COMMON_KEYS
    assert tuple(common["properties"]) == hc.COMMON_KEYS
    assert set(common["definitions"]["variant"]["properties"]) == set(hc.COMMON_KEYS) - {"variant"} | {"variant"}
    d = common["definitions"]
    assert tuple(d["cli_role"]["required"]) == hc.CLI_ROLE_KEYS and tuple(d["api_role"]["required"]) == hc.API_ROLE_KEYS
    assert d["cli_role"]["properties"]["backend"]["enum"] == list(BACKENDS)
    assert d["api_role"]["properties"]["backend"]["enum"] == list(PROVIDERS)
    assert d["cli_role"]["properties"]["effort"]["enum"] == [*CLI_EFFORTS, NO_EFFORT]
    assert tuple(d["resolved_file"]["required"]) == hc.RESOLVED_FILE_KEYS


@pytest.mark.parametrize("case", GOLDEN["cases"], ids=lambda c: c["id"])
def test_each_cases_resolved_config_is_valid_against_the_schema_files(case):
    resolved, passed, _ = compile_case(case)
    harness = _validator(_harness_schema(case["design"]))
    assert list(harness.iter_errors(_json(resolved))) == []
    common = _validator(SCHEMA_DIR / "harness_config.schema.json", "#/definitions/resolved_file")
    assert list(common.iter_errors(_json(hc.resolved_file(resolved, passed)))) == []
    flags = _validator(_harness_schema(case["design"]), "#/definitions/variant")
    assert list(flags.iter_errors(_json(passed["flags"]))) == []


@pytest.mark.parametrize("name", sorted(designs.DESIGNS_BY_NAME))
def test_the_example_defaults_are_the_contracts(name):
    design = designs.get(name)
    example = json.loads((EXAMPLES / f"{name}.resolved.json").read_text())
    assert example == _json(hc.defaults(design.contract, design.budget_defaults()))
    assert list(_validator(_harness_schema(name)).iter_errors(example)) == []


def _defaults(name):
    design = designs.get(name)
    return design, _json(hc.defaults(design.contract, design.budget_defaults()))


UNKNOWN_KEYS = [("top", lambda c: c.update(caps={"max_wall_s": 1.0})),
                ("role", lambda c: c["roles"]["navigator"].update(temperature=0.2)),
                ("api role effort", lambda c: c["roles"]["blocked_check"].update(effort="low")),
                ("budget", lambda c: c["budgets"].update(max_everything=3)),
                ("option", lambda c: c["options"].update(colour="red"))]


@pytest.mark.parametrize("what,plant", UNKNOWN_KEYS, ids=[u[0] for u in UNKNOWN_KEYS])
def test_an_unknown_config_key_is_refused_by_the_checks_and_the_schema(what, plant):
    """Owner decision H4: refused, never warned about (caps are a run rule of the runner, never a config key)."""
    design, config = _defaults("mapgpt")
    plant(config)
    with pytest.raises(hc.ConfigError, match="unknown keys"):
        hc.validate(config, design.contract, design.budget_defaults())
    assert list(_validator(_harness_schema("mapgpt")).iter_errors(config))


FORBIDDEN = [("tools", {"tools": {"navigator": ["look"]}}, "fixed"),
             ("prompts", {"prompts": "mapgpt/other"}, "fixed"),
             ("setting", {"setting": "oracle-route"}, "runs in setting"),   # mapgpt runs U and K
             ("role", {"roles": {"planner": {"model": "x"}}}, "has no role"),
             ("api effort", {"roles": {"blocked_check": {"effort": "low"}}}, "unknown keys"),
             ("option value", {"options": {"task": "maybe"}}, "not one of"),
             ("budget type", {"budgets": {"max_steps": 1.5}}, "non-negative int"),
             ("chain", {"extends": "mip_nav.variant.blank-map.json"}, "unknown keys"),
             ("caps", {"caps": {"max_wall_s": 10.0}}, "unknown keys")]


@pytest.mark.parametrize("what,overlay,words", FORBIDDEN, ids=[f[0] for f in FORBIDDEN])
def test_a_variant_overriding_what_the_schema_forbids_is_refused(what, overlay, words):
    design = designs.get("mapgpt")
    variant = {"schema": hc.SCHEMA, "harness": "mapgpt", "variant": "bad", **overlay}
    with pytest.raises(hc.ConfigError, match=words):
        hc.resolve(design.contract, design.budget_defaults(), variant=variant)
    assert list(_validator(_harness_schema("mapgpt"), "#/definitions/variant").iter_errors(variant))


def test_a_variant_of_another_harness_or_schema_is_refused():
    design = designs.get("mapgpt")
    for variant in ({"schema": hc.SCHEMA, "harness": "mip_nav"}, {"schema": "mapnav.harness_config/0", "harness": "mapgpt"},
                    {"harness": "mapgpt"}):
        with pytest.raises(hc.ConfigError):
            hc.resolve(design.contract, design.budget_defaults(), variant=variant)


@pytest.mark.parametrize("variant_file,case_id,flag_models", [
    ("mip_nav.variant.blank-map.json", "mip_nav-map-blank", {"navigator": {"model": pin.DEFAULT_FRONTIER}}),
    ("mip_nav.variant.short-steps.json", "mip_nav-effort-every-executable",
     {"navigator": {"model": pin.DEFAULT_FRONTIER}})])
def test_a_variant_plus_flags_gives_the_pinned_command_of_the_same_run(variant_file, case_id, flag_models):
    """A variant file and the flags it leaves out compile to the same command as the pinned all-flags case; only the
    label (variant) differs, which config_sha256 leaves out."""
    case = CASES[case_id]
    design = designs.get(case["design"])
    variant = json.loads((EXAMPLES / variant_file).read_text())
    assert list(_validator(_harness_schema(case["design"]), "#/definitions/variant").iter_errors(variant)) == []
    # the setting is the flags' (a pinned case names it: mip_nav's K case names K since it runs U first)
    flags = hc.flags_overlay(design.contract, setting=case["request"].get("setting"), models=flag_models,
                             model_timeout_s=1500)
    resolved, passed, command = compile_case(case, variant=variant, flags=flags)
    assert command == case["command"] and resolved["variant"] == variant["variant"]
    all_flags, _, _ = compile_case(case)
    assert hc.config_sha256(resolved) == hc.config_sha256(all_flags) and resolved != all_flags


def test_the_runner_takes_a_config_and_a_variant(tmp_path):
    """make_spec (./mapnav run --config FILE --variant FILE): the defaults' config gives today's command; a variant
    goes over it, the flags over both."""
    case = CASES["mip_nav-defaults"]
    m = machine.Machine()
    plain = episode.make_spec("mip_nav", pin.EPISODE, m, mode="dry-run", executables={}, purpose="diagnostic")
    config = json.loads((EXAMPLES / "mip_nav.resolved.json").read_text())
    with_config = episode.make_spec("mip_nav", pin.EPISODE, m, mode="dry-run", executables={}, config=config)
    assert (with_config.models, with_config.budgets, with_config.options, with_config.model_timeout_s) == \
        (plain.models, plain.budgets, plain.options, plain.model_timeout_s)
    assert with_config.harness_config["config_sha256"] == plain.harness_config["config_sha256"]
    assert plain.models == case["resolved"]["models"]
    variant = json.loads((EXAMPLES / "mip_nav.variant.blank-map.json").read_text())
    spec = episode.make_spec("mip_nav", pin.EPISODE, m, mode="dry-run", executables={}, config=config,
                             variant=variant, budgets={"max_step_actions": 4})
    assert spec.budgets["max_step_actions"] == 4 and spec.options["map_condition"] == "blank"
    assert spec.harness_config["resolved"]["variant"] == "blank-map"
    assert spec.method_wall_s == spec.caps["max_wall_s"] + designs.METHOD_WALL_MARGIN_S    # the wall time: a cap
    with pytest.raises(episode.Refused, match="unknown keys"):
        episode.make_spec("mip_nav", pin.EPISODE, m, mode="dry-run", variant={**variant, "caps": {}})
    path = tmp_path / "v.json"
    path.write_text('{"schema": "mapnav.harness_config/1", "harness": "mip_nav", "harness": "mapgpt"}')
    with pytest.raises(episode.Refused, match="repeats"):
        episode.read_config_file(str(path), "--variant")


def test_the_harness_check_of_option_combinations_still_runs_under_a_variant():
    variant = {"schema": hc.SCHEMA, "harness": "mip_nav", "options": {"tool_input": "rgbd"}}   # more than its tools read
    with pytest.raises(episode.Refused, match="holds more than its tools read"):
        episode.make_spec("mip_nav", pin.EPISODE, machine.Machine(), mode="dry-run", variant=variant,
                          purpose="diagnostic")


def test_config_sha256_is_the_resolved_values_not_their_spelling():
    design = designs.get("mapgpt")
    a, _ = hc.resolve(design.contract, design.budget_defaults(),
                      flags=hc.flags_overlay(design.contract, budgets={"d_max_m": 5}, model_timeout_s=1500))
    b, _ = hc.resolve(design.contract, design.budget_defaults(),
                      flags=hc.flags_overlay(design.contract, budgets={"d_max_m": 5.0}, model_timeout_s=1500.0))
    c, _ = hc.resolve(design.contract, design.budget_defaults(),
                      flags=hc.flags_overlay(design.contract, budgets={"d_max_m": 6}))
    assert hc.config_sha256(a) == hc.config_sha256(b) != hc.config_sha256(c)


def test_cli_roles_with_different_timeouts_are_refused():
    """navigate has one --model-timeout-s: a config cannot give two (a contract with a second CLI role, as a harness
    with a navigator and a walker would declare)."""
    design = designs.get("mip_nav")
    navigator = design.contract["roles"][0]
    contract = {**design.contract, "roles": [navigator, {**navigator, "name": "walker", "stem": "walk"}]}
    variant = {"schema": hc.SCHEMA, "harness": "mip_nav", "roles": {"walker": {"timeout_s": 60}}}
    resolved, passed = hc.resolve(contract, design.budget_defaults(), variant=variant)
    with pytest.raises(hc.ConfigError, match="timeout_s differ"):
        hc.call_values(contract, resolved, passed, model_timeout_s=1500)


# ----- ./mapnav roles -----------------------------------------------------------------------------------------------
def test_the_roles_table_lists_an_oracle_row_s_channel_and_socket_in_that_row_alone():
    """mip_nav's table in U, its default, is what it was; in its oracle row the model is shown the true pose and the
    method handed the channel's socket (docs/DECISIONS.md O75)."""
    design = designs.get("mip_nav")
    plain = config_cli.role_rows(design)[0]
    assert plain["setting"] == "U" and "true_pose" not in plain["channels"]
    assert "the oracle channel (labelled)" not in plain["inputs"] and "start_pose" in plain["channels"]
    described = design.contract
    resolved, _ = hc.resolve(described, design.budget_defaults(), flags=hc.flags_overlay(described, setting="oracle-pose"))
    told = config_cli.role_rows(design, resolved)[0]
    assert told["setting"] == "oracle-pose" and set(told["channels"]) == {*plain["channels"], "true_pose"}
    card = ["the told robot's card"] if "the told robot's card" in plain["inputs"] else []      # mip_nav's last input
    row = ["the labelled oracle row it serves"] if len(design.oracle_rows) > 1 else []        # of several rows (O105)
    assert told["inputs"] == [*(i for i in plain["inputs"] if i not in card), "the oracle channel (labelled)", *row, *card]
    # its second row (O105): the told route and not the pose; each row lists only what its own channels carry
    resolved, _ = hc.resolve(described, design.budget_defaults(),
                             flags=hc.flags_overlay(described, setting="oracle-start-route"))
    route = config_cli.role_rows(design, resolved)[0]
    assert route["setting"] == "oracle-start-route" and set(route["channels"]) == {*plain["channels"], "told_route"}


def test_the_roles_table_comes_from_the_contracts_and_the_resolved_configs():
    rows = {(r["harness"], r["role"]): r for name in designs.DESIGNS_BY_NAME
            for r in config_cli.role_rows(designs.get(name))}
    for name, design in designs.DESIGNS_BY_NAME.items():
        assert {role for h, role in rows if h == name} == ({r.name for r in design.roles} or {config_cli.NO_ROLE})
    for (name, role), row in rows.items():             # each cell is the role's declaration, as its contract has it
        assert row["channels"] == ([] if role == config_cli.NO_ROLE else
                                   list(setting_sees(designs.get(name).role(role).sees, row["setting"])))
    # a map-free harness is handed the raw map and leaves it unread (round V: the table says so)
    assert rows[("random_walk", config_cli.NO_ROLE)]["inputs"] == ["raw map image (handed, unread: map-free)",
                                                                  "request", "success radius", "the run's seed"]
    mapgpt = designs.get("mapgpt")                     # in K, the start pose too; a harness that reads both, plainly
    assert config_cli.inputs_of(mapgpt, "K", mapgpt.resolve_options({})) == [
        "raw map image (handed, unread: map-free)", "request", "success radius",
        "start pose on the map (K) (handed, unread: map-free)"]
    nav = rows[("mip_nav", "navigator")]
    assert nav["tools"] == ["observe", "step"]
    assert rows[("mapgpt", "navigator")]["tools"] == []
    assert nav["inputs"][:3] == ["raw map image", "request", "success radius"]   # every run's (O33)
    assert rows[("mapgpt", "blocked_check")]["kind"] == "decision model"
    design = designs.get("mip_nav")
    variant = json.loads((EXAMPLES / "mip_nav.variant.blank-map.json").read_text())
    resolved, _ = hc.resolve(design.contract, design.budget_defaults(), variant=variant)
    assert resolved["options"]["map_condition"] == "blank" and config_cli.role_rows(design, resolved)[0]["setting"] == "U"
    table = config_cli.roles_markdown(config_cli.role_rows(design))
    assert table.splitlines()[0].startswith("| harness | role |") and len(table.splitlines()) == 2 + len(design.roles)


def test_roles_and_config_schemas_commands(capsys):
    from mapnav_runner.__main__ import main
    assert main(["roles", "--harness", "mip_nav", "--markdown"]) == 0
    out = capsys.readouterr().out
    assert "| mip_nav (U) | navigator |" in out and "| `camera_note:<camera>` |" in out
    assert main(["roles", "--harness", "mapgpt", "--latex"]) == 0
    out = capsys.readouterr().out
    assert r"\texttt{own\_history}" in out and out.count(r"\begin{tabular}") == 2
    assert main(["config-schemas"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "ok"


# ----- one verdict: the Python checks and the schema files agree on every file ---------------------------------------
def _plant(path, value):
    """A function that sets (or, for value DELETE, removes) the key at ``path`` of a copy."""
    def plant(doc):
        node = doc
        for key in path[:-1]:
            node = node[key]
        if value is DELETE:
            del node[path[-1]]
        else:
            node[path[-1]] = value
    return plant


DELETE = object()
# (what, path, value): each a full resolved config of mapgpt with one part planted. Every level: nulls, wrong types,
# missing keys, integral floats (accepted by both), unknown keys.
CORPUS = [
    ("as is", (), None),
    ("variant null", ("variant",), None), ("variant a name", ("variant",), "v1"), ("variant a number", ("variant",), 3),
    ("setting null", ("setting",), None), ("setting a number", ("setting",), 1), ("setting K", ("setting",), "K"),
    ("unknown top key", ("caps",), {}), ("schema missing", ("schema",), DELETE), ("roles missing", ("roles",), DELETE),
    ("budgets missing", ("budgets",), DELETE), ("options missing", ("options",), DELETE),
    ("roles a list", ("roles",), []), ("a role missing", ("roles", "blocked_check"), DELETE),
    ("a role null", ("roles", "blocked_check"), None), ("unknown role", ("roles", "planner"), {"model": "m", "backend": "x"}),
    ("model null", ("roles", "navigator", "model"), None), ("model a number", ("roles", "navigator", "model"), 5),
    ("model empty", ("roles", "navigator", "model"), ""), ("model spaces", ("roles", "navigator", "model"), "  "),
    ("model missing", ("roles", "navigator", "model"), DELETE),
    ("backend null", ("roles", "navigator", "backend"), None),
    ("backend a provider", ("roles", "navigator", "backend"), "typesafe"),
    ("effort null", ("roles", "navigator", "effort"), None), ("effort unknown", ("roles", "navigator", "effort"), "huge"),
    ("timeout null", ("roles", "navigator", "timeout_s"), None), ("timeout zero", ("roles", "navigator", "timeout_s"), 0),
    ("timeout a string", ("roles", "navigator", "timeout_s"), "60"), ("timeout missing", ("roles", "navigator", "timeout_s"),
                                                                   DELETE),
    ("timeout an int", ("roles", "navigator", "timeout_s"), 1500),
    ("api role effort", ("roles", "blocked_check", "effort"), "low"),
    ("api role timeout", ("roles", "blocked_check", "timeout_s"), 10),
    ("api backend a cli", ("roles", "blocked_check", "backend"), "claude"),
    ("unknown role key", ("roles", "navigator", "temperature"), 0.2),
    ("tools changed", ("tools", "navigator"), ["look"]), ("tools null", ("tools",), None),
    ("prompts null", ("prompts",), None), ("prompts renamed", ("prompts", "name"), "mapgpt/other"),
    ("prompts another hash", ("prompts", "sha256"), "0" * 64), ("prompts extra key", ("prompts", "x"), 1),
    ("budget null", ("budgets", "max_steps"), None), ("budget a string", ("budgets", "max_steps"), "500"),
    ("budget a bool", ("budgets", "max_steps"), True), ("budget negative", ("budgets", "max_steps"), -1),
    ("int budget an integral float", ("budgets", "max_steps"), 500.0),
    ("int budget a fraction", ("budgets", "max_steps"), 500.5),
    ("float budget an int", ("budgets", "d_max_m"), 5), ("float budget null", ("budgets", "d_max_m"), None),
    ("float budget a bool", ("budgets", "d_max_m"), False),
    ("budget missing", ("budgets", "max_steps"), DELETE), ("unknown budget", ("budgets", "max_everything"), 1),
    ("option null", ("options", "task"), None), ("option unknown value", ("options", "task"), "loud"),
    ("option a list", ("options", "task"), ["r2r"]), ("option missing", ("options", "task"), DELETE),
    ("unknown option", ("options", "colour"), "red"), ("option another value", ("options", "task"), "r2r"),
]


@pytest.mark.parametrize("what,path,value", CORPUS, ids=[c[0] for c in CORPUS])
def test_the_checks_and_the_schema_give_one_verdict_on_a_full_config(what, path, value):
    design = designs.get("mapgpt")
    config = json.loads((EXAMPLES / "mapgpt.resolved.json").read_text())
    if path:
        _plant(path, value)(config)
    schema_ok = not list(_validator(_harness_schema("mapgpt")).iter_errors(config))
    try:
        hc.validate(config, design.contract, design.budget_defaults())
        checks_ok = True
    except hc.ConfigError:
        checks_ok = False
    assert checks_ok == schema_ok, (what, checks_ok, schema_ok)


VARIANT_CORPUS = [(w, p, v) for w, p, v in CORPUS
                  if not (v is DELETE and len(p) > 1 and p[0] == "roles") and w not in ("a role missing",)]


@pytest.mark.parametrize("what,path,value", VARIANT_CORPUS, ids=[c[0] for c in VARIANT_CORPUS])
def test_the_checks_and_the_schema_give_one_verdict_on_a_variant(what, path, value):
    """The same corpus as variant files (a part of a config; nothing is missing there but schema and harness)."""
    design = designs.get("mapgpt")
    variant = json.loads((EXAMPLES / "mapgpt.resolved.json").read_text())
    variant.pop("variant")
    if path:
        _plant(path, value)(variant)
    schema_ok = not list(_validator(_harness_schema("mapgpt"), "#/definitions/variant").iter_errors(variant))
    try:
        hc.check_overlay(variant, design.contract, design.budget_defaults())
        checks_ok = True
    except hc.ConfigError:
        checks_ok = False
    assert checks_ok == schema_ok, (what, checks_ok, schema_ok)


# ----- the runner's entry point on a malformed file, a replayed run, ./mapnav roles over a variant --------------------
@pytest.mark.parametrize("text, words", [('{"schema": "mapnav.harness_config/1", "harness": "mapgpt", "roles": ["x"]}',
                                          "roles must be a JSON object"),
                                         ('{"schema": "mapnav.harness_config/1", "harness": "mapgpt", '
                                          '"roles": {"navigator": {"model": 5}}}', "model must be a non-empty string"),
                                         ('[1]', "must hold a JSON object")])
def test_a_malformed_variant_is_a_one_line_refusal_not_a_traceback(text, words, tmp_path, capsys):
    from mapnav_runner.__main__ import main
    path = tmp_path / "bad.json"
    path.write_text(text)
    assert main(["run", "--harness", "mapgpt", "--episode", pin.EPISODE, "--variant", str(path),
                 "--purpose", "diagnostic"]) == 2
    err = capsys.readouterr().err
    assert err.startswith("refused: ") and words in err and err.count("\n") == 1, err


def test_a_runs_config_resolved_json_replays_as_its_config(tmp_path):
    m = machine.Machine()
    variant = json.loads((EXAMPLES / "mip_nav.variant.blank-map.json").read_text())
    first = episode.make_spec("mip_nav", pin.EPISODE, m, mode="dry-run", executables={}, variant=variant,
                              budgets={"max_step_actions": 4}, model_timeout_s=99, purpose="diagnostic")
    path = tmp_path / hc.RESOLVED_FILE
    path.write_text(json.dumps(first.harness_config))
    again = episode.make_spec("mip_nav", pin.EPISODE, m, mode="dry-run", executables={}, purpose="diagnostic",
                              config=episode.read_config_file(str(path), "--config"))
    assert again.harness_config["config_sha256"] == first.harness_config["config_sha256"]
    assert (again.budgets, again.options, again.model_timeout_s) == (first.budgets, first.options, 99.0)
    spoilt = json.loads(path.read_text())
    spoilt["resolved"]["budgets"]["max_step_actions"] = 5
    path.write_text(json.dumps(spoilt))
    with pytest.raises(episode.Refused, match="changed after the run"):
        episode.read_config_file(str(path), "--config")


def test_a_model_flag_over_a_config_takes_the_models_own_backend():
    """One rule: --model navigator=gpt-5.5 runs on codex with or without a --config naming claude."""
    m = machine.Machine()
    config = json.loads((EXAMPLES / "mip_nav.resolved.json").read_text())
    models = {"navigator": {"model": "gpt-5.5"}}
    plain = episode.make_spec("mip_nav", pin.EPISODE, m, mode="dry-run", executables={}, models=models,
                              purpose="diagnostic")
    over = episode.make_spec("mip_nav", pin.EPISODE, m, mode="dry-run", executables={}, models=models, config=config)
    assert plain.models["navigator"] == over.models["navigator"] and over.models["navigator"]["backend"] == "codex"


def test_the_runs_budget_flags_take_an_integral_float_as_the_config_does():
    spec = episode.make_spec("mapgpt", pin.EPISODE, machine.Machine(), mode="dry-run", executables={},
                             budgets={"max_steps": 250.0}, purpose="diagnostic")
    assert spec.budgets["max_steps"] == 250 and isinstance(spec.budgets["max_steps"], int)


def test_the_spec_record_leaves_the_resolved_config_to_its_one_home():
    spec = episode.make_spec("mapgpt", pin.EPISODE, machine.Machine(), mode="dry-run", executables={},
                             purpose="diagnostic")
    assert "harness_config" not in episode.spec_record(spec) and spec.harness_config["config_sha256"]


def test_roles_shows_a_variant_and_a_config(tmp_path, capsys):
    from mapnav_runner.__main__ import main
    variant = EXAMPLES / "mip_nav.variant.blank-map.json"
    assert main(["roles", "--variant", str(variant), "--markdown"]) == 0
    out = capsys.readouterr().out
    assert "| mip_nav (U) | navigator |" in out and "mapgpt" not in out
    assert main(["roles", "--config", str(EXAMPLES / "mapgpt.resolved.json")]) == 0
    assert {r["harness"] for r in json.loads(capsys.readouterr().out)["rows"]} == {"mapgpt"}
    assert main(["roles", "--variant", str(variant), "--harness", "mapgpt"]) == 2
    assert "names another" in capsys.readouterr().err
