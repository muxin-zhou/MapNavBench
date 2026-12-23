"""mapnav_agent.harness_config (configuration v1, C9) on contracts as ``describe`` prints them: strict checks, the
variant overlay, resolution against the contract, the hash and what the command builder takes. The real harnesses'
pinned commands are proved in framework/runner/tests/test_config.py; here a toy contract, a reference bound with no model
role and a labelled oracle setting show that whatever a contract declares flows through without code changes."""
import dataclasses
import json
from pathlib import Path

import pytest

from mapnav_agent import harness_config as hc
from mapnav_agent.config import BLOCKED_CHECK, Contract, Option, Role
from mapnav_agent.events import tree_sha256
from mapnav_agent.skills import load_bundle
from mapnav_agent.testing.skill_vocabulary import area_vocabulary


@dataclasses.dataclass
class ToyBudgets:
    max_steps: int = 10
    max_wall_s: float = 600.0


TOY = Contract(package="toy", summary="a toy", settings=("U",), budgets_class=ToyBudgets, pending_kinds=("ask",),
               roles=(Role("navigator", "nav", "the navigator", effort="xhigh", sees=("map_image", "rgb:*")),
                      BLOCKED_CHECK),
               options=(Option("mode", "--mode", "a mode", values=("a", "b")),), tools={"navigator": ("zoom",)})
BUDGETS = {"max_steps": 10, "max_wall_s": 600.0}
# A reference bound as the bounds branch declares one: no model role, a seed and an oracle input, an oracle setting.
REFERENCE = {"design": "oracle_route", "summary": "", "settings": ["oracle-route"], "inputs": ["seed", "oracle"],
             "roles": [], "options": [], "pending_kinds": [], "tools": {}, "prompts": None}


def contract():
    return TOY.describe()


def test_the_defaults_are_the_contracts_and_valid():
    config = hc.defaults(contract(), BUDGETS)
    assert tuple(config) == hc.COMMON_KEYS and config["prompts"] is None          # the toy names no prompt set
    assert config["roles"]["navigator"] == {"model": hc.Role.resolve(TOY.roles[0])["model"], "backend": "claude",
                                            "effort": "xhigh", "timeout_s": 1500.0}
    assert config["roles"]["blocked_check"] == {"model": "jev-1.13.0", "backend": "typesafe"}
    assert config["tools"] == {"navigator": ["zoom"]} and config["options"] == {"mode": "a"}
    assert hc.validate(config, contract(), BUDGETS) == config


def test_a_backend_that_holds_to_its_tools_refuses_a_role_offered_others():
    """Owner decision O79: Jev's answers can write observe and step alone, so a role offered anything else is refused
    before a run starts; a role offered exactly those resolves, with no effort."""
    jev = {"schema": hc.SCHEMA, "harness": "toy", "roles": {"navigator": {"model": "jev-1.14.0"}}}
    with pytest.raises(hc.ConfigError, match=r"backend jev answers with the tools \['observe', 'step'\], and this role "
                                             r"is offered \['zoom'\]"):
        hc.resolve(contract(), BUDGETS, flags=jev)
    both = dataclasses.replace(TOY, tools={"navigator": ("step", "observe")}).describe()
    resolved, _ = hc.resolve(both, BUDGETS, flags=jev)
    assert resolved["roles"]["navigator"] == {"model": "jev-1.14.0", "backend": "jev", "effort": "none",
                                              "timeout_s": 1500.0}


def test_a_contract_with_no_model_role_and_an_oracle_setting_resolves():
    config, passed = hc.resolve(REFERENCE, {"max_actions": 40})
    assert config["roles"] == {} and config["setting"] == "oracle-route" and config["prompts"] is None
    values = hc.call_values(REFERENCE, config, passed, model_timeout_s=1500)
    assert values["models"] == {} and values["model_timeout_s"] == 1500.0
    with pytest.raises(hc.ConfigError, match="runs in setting"):
        hc.resolve(REFERENCE, {"max_actions": 40}, flags={"schema": hc.SCHEMA, "harness": "oracle_route",
                                                          "setting": "U"})


@pytest.mark.parametrize("plant", [lambda c: c.update(timeout_s=10), lambda c: c["roles"]["navigator"].update(x=1),
                                   lambda c: c["budgets"].update(max_x=1), lambda c: c["options"].update(y="a")])
def test_unknown_keys_are_refused(plant):
    config = hc.defaults(contract(), BUDGETS)
    plant(config)
    with pytest.raises(hc.ConfigError, match="unknown keys"):
        hc.validate(config, contract(), BUDGETS)


def test_precedence_defaults_config_variant_flags():
    config = hc.defaults(contract(), BUDGETS)
    config["budgets"]["max_steps"] = 20
    variant = {"schema": hc.SCHEMA, "harness": "toy", "variant": "v1", "budgets": {"max_steps": 30, "max_wall_s": 60},
               "options": {"mode": "b"}, "roles": {"navigator": {"effort": "low"}}}
    flags = hc.flags_overlay(contract(), budgets={"max_steps": 40}, models={"navigator": {"effort": "high"}},
                             model_timeout_s=99)
    resolved, passed = hc.resolve(contract(), BUDGETS, config=config, variant=variant, flags=flags)
    assert resolved["budgets"] == {"max_steps": 40, "max_wall_s": 60.0} and resolved["options"] == {"mode": "b"}
    assert resolved["roles"]["navigator"]["effort"] == "high" and resolved["roles"]["navigator"]["timeout_s"] == 99.0
    assert resolved["variant"] == "v1" and set(passed) == {"config_file", "variant_file", "flags"}
    assert hc.passed_budgets(passed, BUDGETS) == {"max_steps": 40, "max_wall_s": 60}


def test_a_flag_cannot_name_a_variant_and_a_variant_cannot_change_what_the_contract_fixes():
    with pytest.raises(hc.ConfigError, match="never by a flag"):
        hc.resolve(contract(), BUDGETS, flags={"schema": hc.SCHEMA, "harness": "toy", "variant": "x"})
    for overlay in ({"tools": {"navigator": ["zoom", "recall"]}}, {"prompts": "toy/other"},
                    {"roles": {"blocked_check": {"timeout_s": 5}}}):
        with pytest.raises(hc.ConfigError):
            hc.resolve(contract(), BUDGETS, variant={"schema": hc.SCHEMA, "harness": "toy", **overlay})


def test_a_model_of_another_backend_is_refused_as_the_role_refuses_it():
    flags = hc.flags_overlay(contract(), models={"navigator": {"model": "gpt-x", "backend": "claude"}})
    with pytest.raises(hc.ConfigError, match="runs on codex"):
        hc.resolve(contract(), BUDGETS, flags=flags)


def test_the_hash_leaves_out_the_variant_label_only():
    a = hc.defaults(contract(), BUDGETS)
    b = {**a, "variant": "named"}
    c = {**a, "options": {"mode": "b"}}
    assert hc.config_sha256(a) == hc.config_sha256(b) != hc.config_sha256(c)
    assert hc.resolved_file(a, {"flags": {}})["config_sha256"] == hc.config_sha256(a)


def test_the_generated_schema_names_every_part_of_the_contract():
    schema = hc.harness_schema(contract(), BUDGETS)
    props = schema["properties"]
    assert props["roles"]["required"] == ["navigator", "blocked_check"]
    assert props["budgets"]["properties"] == {"max_steps": {"type": "integer", "minimum": 0},
                                              "max_wall_s": {"type": "number", "minimum": 0}}
    assert props["options"]["properties"] == {"mode": {"enum": ["a", "b"]}} and props["tools"]["const"] == \
        {"navigator": ["zoom"]}
    assert "required" not in schema["definitions"]["variant"]["properties"]["roles"]
    reference = hc.harness_schema(REFERENCE, {"max_actions": 40})["properties"]
    assert reference["roles"]["properties"] == {} and reference["setting"] == {"enum": ["oracle-route"]}


def test_the_contract_refuses_tools_for_a_decision_role_and_unknown_sights():
    with pytest.raises(ValueError, match="frontier roles"):
        dataclasses.replace(TOY, tools={"blocked_check": ("zoom",)})
    with pytest.raises(ValueError, match="what it sees"):
        Role("walker", "walker", "w", effort="low", sees=("x-ray",))
    assert Role.from_dict(TOY.roles[0].as_dict()) == TOY.roles[0]


# ----- malformed files are refused, never a crash (MAINTAINING.md rule 3.7) -------------------------------------------
def _variant(**parts):
    return {"schema": hc.SCHEMA, "harness": "toy", **parts}


MALFORMED = [("roles a list", {"roles": ["navigator"]}, "roles must be a JSON object"),
             ("a role a list", {"roles": {"navigator": ["x"]}}, "must be a JSON object"),
             ("model a number", {"roles": {"navigator": {"model": 5}}}, "model must be a non-empty string"),
             ("model empty", {"roles": {"navigator": {"model": " "}}}, "model must be a non-empty string"),
             ("model null", {"roles": {"navigator": {"model": None}}}, "null"),
             ("backend null", {"roles": {"blocked_check": {"backend": None}}}, "null"),
             ("effort null", {"roles": {"navigator": {"effort": None}}}, "null"),
             ("effort a number", {"roles": {"navigator": {"effort": 3}}}, "effort must be one of"),
             ("backend unknown", {"roles": {"navigator": {"backend": "typesafe"}}}, "backend must be one of"),
             ("timeout a string", {"roles": {"navigator": {"timeout_s": "60"}}}, "timeout_s"),
             ("budgets a list", {"budgets": [1]}, "budgets must be a JSON object"),
             ("budget null", {"budgets": {"max_steps": None}}, "non-negative int"),
             ("budget a fraction", {"budgets": {"max_steps": 1.5}}, "non-negative int"),
             ("options a string", {"options": "a"}, "options must be a JSON object"),
             ("option null", {"options": {"mode": None}}, "not one of"),
             ("option a list", {"options": {"mode": ["a"]}}, "not one of"),
             ("setting a number", {"setting": 5}, "runs in setting"),
             ("variant a number", {"variant": 5}, "variant must be a name"),
             ("tools a list", {"tools": ["zoom"]}, "tools must be a JSON object")]


@pytest.mark.parametrize("what,parts,words", MALFORMED, ids=[m[0] for m in MALFORMED])
def test_a_malformed_variant_is_refused_with_its_key_named(what, parts, words):
    with pytest.raises(hc.ConfigError, match=words):
        hc.resolve(contract(), BUDGETS, variant=_variant(**parts))


def test_a_malformed_full_config_is_refused_not_crashed():
    config = hc.defaults(contract(), BUDGETS)
    for plant in (lambda c: c.update(roles=[]), lambda c: c["roles"].update(navigator={**c["roles"]["navigator"],
                                                                                       "model": 5}),
                  lambda c: c["roles"]["navigator"].update(effort=None), lambda c: c.update(budgets=None),
                  lambda c: c.update(setting=None)):
        bad = json.loads(json.dumps(config))
        plant(bad)
        with pytest.raises(hc.ConfigError):
            hc.resolve(contract(), BUDGETS, config=bad)


def test_an_int_budget_takes_an_integral_number_as_the_schema_does_and_keeps_an_int():
    resolved, passed = hc.resolve(contract(), BUDGETS, variant=_variant(budgets={"max_steps": 500.0}))
    assert resolved["budgets"]["max_steps"] == 500 and isinstance(resolved["budgets"]["max_steps"], int)
    assert hc.passed_budgets(passed, BUDGETS) == {"max_steps": 500}
    assert isinstance(hc.passed_budgets(passed, BUDGETS)["max_steps"], int)     # navigate's budgets_from takes it
    same, _ = hc.resolve(contract(), BUDGETS, variant=_variant(budgets={"max_steps": 500}))
    assert hc.config_sha256(resolved) == hc.config_sha256(same)


# ----- the hash ---------------------------------------------------------------------------------------------------
def test_minus_zero_and_zero_are_one_value_of_the_hash():
    a = hc.defaults(contract(), BUDGETS)
    b = json.loads(json.dumps(a))
    a["budgets"]["max_wall_s"], b["budgets"]["max_wall_s"] = 0.0, -0.0
    assert hc.config_sha256(a) == hc.config_sha256(b)
    assert hc.canonical({"x": 1500.0, "n": 60}) == '{"n":60,"x":1500.0}'          # the spelling the schema documents
    resolved, _ = hc.resolve(contract(), BUDGETS, variant=_variant(budgets={"max_wall_s": -0.0}))
    assert json.dumps(resolved["budgets"]["max_wall_s"]) == "0.0"


# ----- one rule for a model named without its backend --------------------------------------------------------------
def test_a_model_named_without_its_backend_takes_its_own_backend_over_a_config_too():
    """``--model navigator=gpt-...`` resolves to codex with or without a --config that named claude."""
    flags = hc.flags_overlay(contract(), models={"navigator": {"model": "gpt-5.5"}})
    plain, _ = hc.resolve(contract(), BUDGETS, flags=flags)
    over, _ = hc.resolve(contract(), BUDGETS, config=hc.defaults(contract(), BUDGETS), flags=flags)
    assert plain["roles"]["navigator"]["backend"] == over["roles"]["navigator"]["backend"] == "codex"
    variant = _variant(roles={"navigator": {"model": "gpt-5.5"}})
    assert hc.resolve(contract(), BUDGETS, config=hc.defaults(contract(), BUDGETS), variant=variant)[0][
        "roles"]["navigator"]["backend"] == "codex"
    with pytest.raises(hc.ConfigError, match="runs on codex"):          # a backend named with it still binds
        hc.resolve(contract(), BUDGETS, flags=hc.flags_overlay(
            contract(), models={"navigator": {"model": "gpt-5.5", "backend": "claude"}}))


# ----- a run's config.resolved.json replays as --config ------------------------------------------------------------
def test_a_resolved_file_replays_as_a_config_once_its_hash_checks():
    variant = _variant(variant="v1", budgets={"max_steps": 30}, options={"mode": "b"})
    resolved, passed = hc.resolve(contract(), BUDGETS, variant=variant)
    written = json.loads(json.dumps(hc.resolved_file(resolved, passed)))
    config = hc.config_from_file(written)
    again, again_passed = hc.resolve(contract(), BUDGETS, config=config)
    assert hc.config_sha256(again) == written["config_sha256"]
    assert hc.passed_budgets(again_passed, BUDGETS) == {"max_steps": 30}
    written["resolved"]["budgets"]["max_steps"] = 31
    with pytest.raises(hc.ConfigError, match="changed after the run"):
        hc.config_from_file(written)
    assert hc.config_from_file(config) == config                      # a plain config is itself


# ----- the method's own config ---------------------------------------------------------------------------------------
def test_navigate_config_is_the_config_the_runner_resolves_from_the_same_flags():
    flags = hc.flags_overlay(contract(), budgets={"max_steps": 7}, options={"mode": "b"}, model_timeout_s=99,
                             models={"navigator": {"model": "gpt-5.5", "effort": "low"}})
    resolved, _ = hc.resolve(contract(), BUDGETS, flags=flags)
    mine = hc.navigate_config(contract(), BUDGETS, setting="U", models={n: {k: v for k, v in r.items()
                                                                            if k != "timeout_s"}
                                                                        for n, r in resolved["roles"].items()},
                              model_timeout_s=99.0, budget_values={"max_steps": 7, "max_wall_s": 600},
                              options={"mode": "b"})
    assert hc.config_sha256(mine) == hc.config_sha256(resolved)
    dropped = hc.navigate_config(contract(), BUDGETS, setting="U", models={n: {k: v for k, v in r.items()
                                                                               if k != "timeout_s"}
                                                                           for n, r in resolved["roles"].items()},
                                 model_timeout_s=99.0, budget_values=BUDGETS, options={"mode": "b"})
    assert hc.config_sha256(dropped) != hc.config_sha256(resolved)     # a budget the command lost shows


# ----- the prompt set and the skills in the contract ---------------------------------------------------------------
def _package(tmp_path, monkeypatch, name, prompts=True):
    root = tmp_path / "pkgs"
    (root / name).mkdir(parents=True)
    (root / name / "__init__.py").write_text("")
    if prompts:
        (root / name / "prompts").mkdir()
        (root / name / "prompts" / "turn.md").write_text("Look around.\n")
    monkeypatch.syspath_prepend(str(root))
    return root / name


def test_the_prompt_set_is_checked_and_its_tree_hash_is_in_the_config(tmp_path, monkeypatch):
    folder = _package(tmp_path, monkeypatch, "toy_prompted")
    toy = dataclasses.replace(TOY, package="toy_prompted", prompts="prompts")
    described = toy.describe()
    assert described["prompts"] == {"name": "toy_prompted/prompts", "sha256": tree_sha256(folder / "prompts")}
    config = hc.defaults(described, BUDGETS)
    (folder / "prompts" / "turn.md").write_text("Look around twice.\n")            # a prompt file edited
    edited = hc.defaults(toy.describe(), BUDGETS)
    assert hc.config_sha256(config) != hc.config_sha256(edited)
    with pytest.raises(hc.ConfigError, match="prompts is fixed"):                    # an old config is refused
        hc.resolve(toy.describe(), BUDGETS, config=config)
    with pytest.raises(ValueError, match="not a folder"):
        dataclasses.replace(toy, prompts="missing").describe()
    with pytest.raises(ValueError, match="not importable"):
        dataclasses.replace(TOY, package="no_such_toy_package", prompts="prompts").describe()
    with pytest.raises(ValueError, match="folder name"):
        dataclasses.replace(TOY, prompts="../elsewhere")


SKILLS = Path(__file__).resolve().parent / "fixtures" / "skills"


def test_the_skill_bundle_hash_comes_from_the_skills_the_contract_declares():
    assert TOY.describe()["skill_bundle_sha256"] is None                             # none declared: null
    plan = {"arrival_check": ("confirm_before_arrival",)}
    skilled = dataclasses.replace(TOY, skills=plan, skills_root=str(SKILLS))
    assert skilled.describe()["skill_bundle_sha256"] == load_bundle(        # the files' hash: values and lint
        SKILLS, plan, vocabulary=area_vocabulary(),                                  # do not move it
        values={"camera": {"camera_height_m": 0.4, "pitch_deg": -15.0}, "card": {"max_step_up_m": 0.26}}).sha256
    with pytest.raises(ValueError, match="go together"):
        dataclasses.replace(TOY, skills=plan)
    from mapnav_agent.skills import SkillError
    with pytest.raises(SkillError, match="not to be shown at 'walk'"):              # the plan must fit the headers
        dataclasses.replace(TOY, skills={"walk": ("confirm_before_arrival",)}, skills_root=str(SKILLS)).describe()
