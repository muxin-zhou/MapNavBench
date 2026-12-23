"""Configuration v1 (``mapnav.harness_config/1``): one harness run's configuration as data, strict, built from the
harness's command contract (``config.Contract``, as ``describe`` prints it) and its budget defaults (``budgets``).

- The common part is CLOSED: exactly ``COMMON_KEYS`` (owner decision H4: an unknown key is refused, never warned
  about). ``roles`` holds every role of the contract (a CLI role: model, backend, effort and ``timeout_s``, one model
  call's time limit, owner decision N4 a; an API role: model and backend, its provider), ``tools`` the tools each role
  is offered (the contract's, fixed per harness version), ``prompts`` the prompt set ({name: ``<harness>/<folder>``,
  sha256: its tree hash, ``mapnav_agent.events.tree_sha256``}, or null for a harness that ships none: editing a prompt
  file changes config_sha256), ``budgets`` every budget field typed as its default, ``options`` every option's
  value. The schemas are files, ``configs/schemas/config/v1/`` at the repository root: the common part and one generated file
  per harness (``harness_schema``; the runner's tests check each against its contract).
- A variant is a file of the same keys with nothing required but ``schema`` and ``harness`` (no chains: a variant
  names no other variant); it may not change what the harness fixes (tools, prompts, a setting it does not run, a
  role it does not have, a key a role kind does not take).
- ``resolve``: the contract's defaults, then one variant, then the run's flags (``flags_overlay``: the runner's
  ``--model/--backend/--effort ROLE=``, ``--budgets``, ``--option``, ``--model-timeout-s``, ``--setting``).
- ``config_sha256``: sha256 of the canonical JSON of the resolved config without ``variant`` (a label): the result
  row's identity, never the pairing like-key. Canonical JSON is Python's ``json.dumps(value, sort_keys=True,
  separators=(",", ":"), ensure_ascii=True, allow_nan=False)`` of the config with -0.0 written as 0.0: a float budget
  or timeout is written with its point (1500.0 as ``1500.0``), an int budget without one (``60``).
- Types are checked before a value is used, and both validators (these checks and the schema files) give the same
  verdict on every file (framework/runner/tests/test_config.py feeds both one corpus): a null is refused wherever a value
  is expected (leave the key out for the default); an int budget takes an integral number (``500`` or ``500.0``, the
  schema's ``integer``) and is kept as an int.
- One rule for a role's backend: a layer (config, variant, flags) that names a model without its backend takes the
  backend the model's id names (``Role.resolve``), never the backend a lower layer named for another model.
- ``navigate_config``: the method's own resolved config, from its navigate flags (``mapnav_agent.command.preflight``
  computes it); its config_sha256 goes into trip_start and the runner compares it with config.resolved.json's after
  the run (a mismatch is a failed method).
- ``config_from_file``: a ``--config`` file is a resolved config, or a config.resolved.json (replayed: its resolved
  config, once its config_sha256 checks).
- ``call_values``: what the one command builder (the runner's ``designs.Design.command``) takes from a resolved
  config: the models, the passed budgets (only the fields a variant or the flags gave, as today), the options and the
  shared model timeout. So the start command is compiled from the config by the builder every run already uses.

No jsonschema here (the agent core never imports it): the checks are written out, and the runner's tests check the
schema files and these checks agree.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping, Optional

from .config import ALL_CAMERAS, CAMERA_LIST, CAMERAS, SETTINGS, Option, Role
from .gateways import BACKENDS, CLI_EFFORTS, NO_EFFORT

SCHEMA = "mapnav.harness_config/1"
COMMON_KEYS = ("schema", "harness", "variant", "setting", "roles", "tools", "prompts", "budgets", "options")
CLI_ROLE_KEYS = ("model", "backend", "effort", "timeout_s")
API_ROLE_KEYS = ("model", "backend")
RESOLVED_FILE = "config.resolved.json"
RESOLVED_FILE_KEYS = ("schema", "passed", "resolved", "config_sha256")
_ORACLE_SETTING = re.compile(r"oracle-[a-z0-9_-]+")
_VARIANT_NAME = re.compile(r"[a-z0-9][a-z0-9_.-]*")


class ConfigError(ValueError):
    """A configuration, variant or flag set that the strict schema refuses; the message names the key."""


def _contract_roles(contract: Mapping) -> dict:
    return {r["name"]: Role.from_dict(r) for r in contract.get("roles") or ()}


def _role_keys(role: Role) -> tuple:
    return CLI_ROLE_KEYS if role.cli else API_ROLE_KEYS


def _budget_kind(default) -> type:
    return int if isinstance(default, int) and not isinstance(default, bool) else float


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _integral(value) -> bool:
    """An int, or a float with no fraction (JSON Schema's ``integer``: 500.0 is one)."""
    return _number(value) and (isinstance(value, int) or float(value).is_integer())


def _typed_budget(name: str, value, default, where: str):
    """A budget value of its field's type (the default's): an int field takes an integral number, kept as an int; a
    float field any number, kept as a float (-0.0 as 0.0). ConfigError otherwise (a null, a bool, a string...)."""
    kind = _budget_kind(default)
    ok = _integral(value) if kind is int else _number(value)
    if not (ok and value >= 0):
        raise ConfigError(f"{where}: budget {name} must be a non-negative {kind.__name__}, not {json.dumps(value)}")
    return int(value) if kind is int else float(value) + 0.0


def _passed_budget(value, default):
    """A budget value as navigate's --budgets gets it: an int field's integral float as an int (the method's
    ``budgets_from`` takes ints only there), any other value as given."""
    return int(value) if _budget_kind(default) is int and isinstance(value, float) else value


def _timeout(value, where: str) -> float:
    if not _number(value) or value <= 0:
        raise ConfigError(f"{where}: timeout_s must be a positive number, not {json.dumps(value)}")
    return float(value)


def _role_values(given: Mapping, role: Role, where: str) -> None:
    """Each value a role's part gives, of its type before anything uses it: model a non-empty string, backend one of
    the role's backends, effort one of the CLI efforts or ``NO_EFFORT`` (``Role.resolve`` holds which backend takes
    which), timeout_s a positive number; a null is refused."""
    for key, value in given.items():
        if value is None:
            raise ConfigError(f"{where}: {key} is null; leave it out for the default")
        if key == "model" and not (isinstance(value, str) and value.strip()):
            raise ConfigError(f"{where}: model must be a non-empty string, not {json.dumps(value)}")
        if key == "backend" and not (isinstance(value, str) and value in role.backends):
            raise ConfigError(f"{where}: backend must be one of {list(role.backends)}, not {json.dumps(value)}")
        if key == "effort" and not (isinstance(value, str) and value in (*CLI_EFFORTS, NO_EFFORT)):
            raise ConfigError(f"{where}: effort must be one of {list(CLI_EFFORTS)}, not {json.dumps(value)}")
        if key == "timeout_s":
            _timeout(value, where)


def tools_of(contract: Mapping, options: Optional[Mapping] = None) -> dict:
    """{role: [tool names]} a run with these options is offered (``Contract.tools``, then what its ``option_tools`` add for
    the options given; none declared: {}). With no options, the tools every run is offered."""
    from .config import tools_added_in
    out = {role: list(names) for role, names in (contract.get("tools") or {}).items()}
    if options is not None and contract.get("option_tools"):
        for role in {*out, *(r for by_value in contract["option_tools"].values() for by_role in by_value.values()
                             for r in by_role)}:
            added = [t for t in tools_added_in(contract["option_tools"], contract.get("options") or [], options, role)
                     if t not in out.get(role, [])]
            if added:
                out[role] = [*out.get(role, []), *added]
    return out


def _tools_values(contract: Mapping) -> list:
    """Every value ``tools`` can take in a resolved config of the contract (one per option value that adds a tool)."""
    values = [tools_of(contract)]
    for name, by_value in (contract.get("option_tools") or {}).items():
        for value in by_value:
            tools = tools_of(contract, {name: value})
            if tools not in values:
                values.append(tools)
    return values


def prompts_of(contract: Mapping) -> Optional[dict]:
    """The prompt set the contract names ({name: ``<harness>/<folder>``, sha256: its tree hash}, as ``describe``
    computes it in the harness's own process), or None."""
    prompts = contract.get("prompts")
    return None if prompts is None else dict(prompts)


def defaults(contract: Mapping, budgets: Mapping, *, timeout_s: Optional[float] = None) -> dict:
    """The harness's resolved default configuration (no variant, no flags)."""
    from .gateways import DEFAULT_MODEL_TIMEOUT_S
    timeout = float(DEFAULT_MODEL_TIMEOUT_S if timeout_s is None else timeout_s)
    roles = {}
    for name, role in _contract_roles(contract).items():
        roles[name] = {**role.resolve(), **({"timeout_s": timeout} if role.cli else {})}
    return {"schema": SCHEMA, "harness": contract["design"], "variant": None,
            "setting": contract["settings"][0], "roles": roles, "tools": tools_of(contract, _default_options(contract)),
            "prompts": prompts_of(contract),
            "budgets": {k: (float(v) if _budget_kind(v) is float else v) for k, v in budgets.items()},
            "options": {o["name"]: o["values"][0] for o in contract.get("options") or ()}}


def _default_options(contract: Mapping) -> dict:
    return {o["name"]: o["values"][0] for o in contract.get("options") or ()}


def _closed(obj, allowed, where: str, required=()) -> None:
    if not isinstance(obj, Mapping):
        raise ConfigError(f"{where} must be a JSON object")
    unknown = sorted(set(obj) - set(allowed))
    if unknown:
        raise ConfigError(f"{where}: unknown keys {unknown} are refused (its keys: {list(allowed)})")
    missing = [k for k in required if k not in obj]
    if missing:
        raise ConfigError(f"{where}: missing keys {missing}")


def check_overlay(overlay: Mapping, contract: Mapping, budgets: Mapping, *, where: str = "variant") -> dict:
    """A variant file (or the run's flags as config): strictly the common keys, ``schema`` and ``harness`` required,
    every part one the harness's schema allows. Returns it unchanged; ConfigError names what is refused."""
    _closed(overlay, COMMON_KEYS, where, required=("schema", "harness"))
    for key in ("roles", "tools", "budgets", "options"):
        if key in overlay and not isinstance(overlay[key], Mapping):
            raise ConfigError(f"{where}: {key} must be a JSON object, not {json.dumps(overlay[key])}")
    if overlay["schema"] != SCHEMA:
        raise ConfigError(f"{where}: schema must be {SCHEMA!r}, not {overlay['schema']!r}")
    if overlay["harness"] != contract["design"]:
        raise ConfigError(f"{where}: it is a config of {overlay['harness']!r}, not of {contract['design']!r}")
    name = overlay.get("variant")
    if "variant" in overlay and not (isinstance(name, str) and _VARIANT_NAME.fullmatch(name)):
        raise ConfigError(f"{where}: variant must be a name ([a-z0-9][a-z0-9_.-]*), not {json.dumps(name)}")
    if "setting" in overlay and (not isinstance(overlay["setting"], str)
                                 or overlay["setting"] not in contract["settings"]):
        raise ConfigError(f"{where}: {contract['design']} runs in setting {list(contract['settings'])}, not "
                          f"{overlay['setting']!r}")
    roles = _contract_roles(contract)
    for role_name, given in (overlay.get("roles") or {}).items():
        if role_name not in roles:
            raise ConfigError(f"{where}: {contract['design']} has no role {role_name!r} (its roles: {list(roles)})")
        _closed(given, _role_keys(roles[role_name]), f"{where}: roles.{role_name}")
        _role_values(given, roles[role_name], f"{where}: roles.{role_name}")
    for key, fixed in (("tools", tools_of(contract, {**_default_options(contract), **(overlay.get("options") or {})})),
                       ("prompts", prompts_of(contract))):
        if key in overlay and overlay[key] != fixed:
            raise ConfigError(f"{where}: {key} is fixed by {contract['design']}'s version ({json.dumps(fixed)}); a "
                              f"config cannot change it")
    if "budgets" in overlay:
        _closed(overlay["budgets"], list(budgets), f"{where}: budgets")
        for k, v in overlay["budgets"].items():
            _typed_budget(k, v, budgets[k], where)
    if "options" in overlay:
        options = {o["name"]: o for o in contract.get("options") or ()}
        _closed(overlay["options"], list(options), f"{where}: options")
        for k, v in overlay["options"].items():
            if not isinstance(v, str) or not Option.from_dict(options[k]).accepts(v):
                raise ConfigError(f"{where}: option {k}: {v!r} is not one of {list(options[k]['values'])}"
                                  + (" or a comma-separated list of distinct camera ids"
                                     if options[k].get("reaches") == CAMERAS else ""))
    return dict(overlay)


def compose(base: Mapping, overlay: Mapping) -> dict:
    """``overlay`` over ``base``: roles merged role by role and key by key, budgets and options key by key, every other
    key replaced. Neither is changed."""
    out = copy.deepcopy(dict(base))
    for key, value in overlay.items():
        if key == "roles":
            roles = out.setdefault("roles", {})
            for name, given in value.items():
                below = dict(roles.get(name, {}))
                if "model" in given and "backend" not in given:     # one rule: the model's own backend
                    below.pop("backend", None)
                roles[name] = {**below, **given}
        elif key in ("budgets", "options"):
            out[key] = {**out.get(key, {}), **value}
        else:
            out[key] = copy.deepcopy(value)
    return out


def validate(config: Mapping, contract: Mapping, budgets: Mapping) -> dict:
    """A resolved configuration, strictly: every common key and no other, every role of the contract with exactly its
    kind's keys, on a backend that can answer with the tools it is offered (``SessionGateway.tools``), tools and prompts
    the contract's, every budget field of its type, every option one of its values."""
    where = f"{contract['design']} config"
    _closed(config, COMMON_KEYS, where, required=COMMON_KEYS)
    check_overlay({k: v for k, v in config.items() if k != "variant" or v is not None}, contract, budgets, where=where)
    roles = _contract_roles(contract)
    if set(config["roles"]) != set(roles):
        raise ConfigError(f"{where}: roles must be exactly {list(roles)}, not {list(config['roles'])}")
    for name, role in roles.items():
        _closed(config["roles"][name], _role_keys(role), f"{where}: roles.{name}", required=_role_keys(role))
        try:
            role.resolve(config["roles"][name]["model"], config["roles"][name]["backend"],
                         config["roles"][name].get("effort"))
        except ValueError as exc:
            raise ConfigError(f"{where}: {exc}") from None
        offered = tools_of(contract, config.get("options") or {})
        holds_to = BACKENDS[config["roles"][name]["backend"]].tools if role.cli else None
        if holds_to is not None and sorted(offered.get(name, ())) != sorted(holds_to):
            raise ConfigError(f"{where}: roles.{name}: backend {config['roles'][name]['backend']} answers with the "
                              f"tools {list(holds_to)}, and this role is offered {offered.get(name, [])}")
    if config["tools"] != tools_of(contract, config.get("options") or {}) or config["prompts"] != prompts_of(contract):
        raise ConfigError(f"{where}: tools and prompts are the contract's")
    _closed(config["budgets"], list(budgets), f"{where}: budgets", required=list(budgets))
    for k, v in config["budgets"].items():
        _typed_budget(k, v, budgets[k], where)
    options = [o["name"] for o in contract.get("options") or ()]
    _closed(config["options"], options, f"{where}: options", required=options)
    if not isinstance(config["setting"], str) or (config["setting"] not in SETTINGS
                                                    and not _ORACLE_SETTING.fullmatch(config["setting"])):
        raise ConfigError(f"{where}: setting {config['setting']!r}")
    return dict(config)


def flags_overlay(contract: Mapping, *, setting: Optional[str] = None, models: Optional[Mapping] = None,
                  budgets: Optional[Mapping] = None, options: Optional[Mapping] = None,
                  model_timeout_s: Optional[float] = None) -> dict:
    """The run's flags as a config overlay: only what a flag gave (``model_timeout_s`` reaches every CLI role's
    ``timeout_s``; a role chosen in ``models`` takes model, backend and effort)."""
    out: dict = {"schema": SCHEMA, "harness": contract["design"]}
    if setting is not None:
        out["setting"] = setting
    roles: dict = {}
    for name, chosen in (models or {}).items():
        roles[name] = {k: v for k, v in dict(chosen or {}).items() if v is not None}
    if model_timeout_s is not None:
        for name, role in _contract_roles(contract).items():
            if role.cli:
                roles.setdefault(name, {})["timeout_s"] = model_timeout_s
    if roles:
        out["roles"] = roles
    if budgets:
        out["budgets"] = dict(budgets)
    if options:
        out["options"] = dict(options)
    return out


def resolve(contract: Mapping, budgets: Mapping, *, config: Optional[Mapping] = None,
            variant: Optional[Mapping] = None, flags: Optional[Mapping] = None) -> tuple[dict, dict]:
    """(resolved config, passed): the contract's defaults, then a full ``config`` (a ``--config FILE``, checked as a
    resolved config), then ``variant``, then ``flags`` (each checked strictly, ``check_overlay``); every role's model
    resolved by its ``Role.resolve`` (a model of another backend than the one given is refused). ``passed`` =
    {config_file, variant_file, flags}, as config.resolved.json records it."""
    flags = dict(flags or {"schema": SCHEMA, "harness": contract["design"]})
    if config is not None:
        validate(config, contract, budgets)
    if variant is not None:
        check_overlay(variant, contract, budgets, where="variant file")
        if config is not None and config.get("variant") is not None:
            raise ConfigError("a variant goes over a config that names no variant (no chains)")
    check_overlay(flags, contract, budgets, where="the run's flags")
    if "variant" in flags:
        raise ConfigError("the run's flags: a variant is named by its file, never by a flag")
    base = defaults(contract, budgets)
    from_config = {} if config is None else {**{k: v for k, v in config.items() if k != "variant"},
                                             "budgets": {k: v for k, v in config["budgets"].items()
                                                         if v != base["budgets"][k]}}
    overlay = compose(compose(from_config, variant or {}), flags)
    resolved = compose(base, {k: v for k, v in overlay.items() if k != "roles"})
    resolved["variant"] = (variant or {}).get("variant", (config or {}).get("variant"))
    roles = _contract_roles(contract)
    for name, role in roles.items():
        given = (overlay.get("roles") or {}).get(name, {})
        try:
            chosen = role.resolve(given.get("model"), given.get("backend"), given.get("effort"))
        except ValueError as exc:
            raise ConfigError(str(exc)) from None
        if role.cli:
            chosen["timeout_s"] = _timeout(given.get("timeout_s", base["roles"][name]["timeout_s"]),
                                           f"roles.{name}")
        resolved["roles"][name] = chosen
    resolved["budgets"] = {k: _typed_budget(k, v, budgets[k], "config") for k, v in resolved["budgets"].items()}
    resolved["tools"] = tools_of(contract, resolved["options"])     # what the run is offered (its options add some, P31)
    return validate(resolved, contract, budgets), {"config_file": None if config is None else dict(config),
                                                   "variant_file": None if variant is None else dict(variant),
                                                   "flags": flags}


def passed_budgets(passed: Mapping, budgets: Optional[Mapping] = None) -> dict:
    """The budget fields a config file (those not at their default, ``budgets``), a variant or the flags gave, as
    given (what navigate's --budgets gets, as before configs: no variant, no file, the flags' only)."""
    from_config = {k: v for k, v in ((passed.get("config_file") or {}).get("budgets") or {}).items()
                   if budgets is None or float(v) != float(budgets[k])}
    given = {**from_config, **((passed.get("variant_file") or {}).get("budgets") or {}),
             **(passed["flags"].get("budgets") or {})}
    return given if budgets is None else {k: _passed_budget(v, budgets[k]) for k, v in given.items()}


def call_values(contract: Mapping, resolved: Mapping, passed: Mapping, *, model_timeout_s: float,
                budgets: Optional[Mapping] = None) -> dict:
    """What the one command builder takes from a resolved config: {setting, models ({role: {model, backend, effort
    (a CLI role)}}), budgets (passed only), options, model_timeout_s (the CLI roles' one timeout; ``model_timeout_s``
    for a harness with no CLI role)}. CLI roles with different timeouts are refused: navigate has one
    --model-timeout-s."""
    roles = _contract_roles(contract)
    timeouts = {resolved["roles"][n]["timeout_s"] for n, r in roles.items() if r.cli}
    if len(timeouts) > 1:
        raise ConfigError(f"the CLI roles' timeout_s differ ({sorted(timeouts)}); navigate takes one "
                          "--model-timeout-s for every CLI role")
    return {"setting": resolved["setting"],
            "models": {n: {k: v for k, v in resolved["roles"][n].items() if k != "timeout_s"} for n in roles},
            "budgets": passed_budgets(passed, budgets), "options": dict(resolved["options"]),
            "model_timeout_s": timeouts.pop() if timeouts else float(model_timeout_s)}


def _plain(value: Any) -> Any:
    """``value`` with -0.0 as 0.0 (the two are one number; their JSON differs)."""
    if isinstance(value, float):
        return value + 0.0
    if isinstance(value, Mapping):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def canonical(value: Any) -> str:
    """The canonical JSON the config hash is taken of (module docstring): Python's json.dumps with sorted keys, no
    spaces, ASCII only, no NaN, -0.0 written as 0.0."""
    return json.dumps(_plain(value), sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def config_sha256(resolved: Mapping) -> str:
    """The resolved config's identity: sha256 of its canonical JSON without ``variant`` (a label: two variant files
    that resolve alike are one row)."""
    return hashlib.sha256(canonical({k: v for k, v in resolved.items() if k != "variant"}).encode()).hexdigest()


def resolved_file(resolved: Mapping, passed: Mapping) -> dict:
    """config.resolved.json: what was passed, what it resolved to, and the resolved config's sha256."""
    return {"schema": SCHEMA, "passed": dict(passed), "resolved": dict(resolved),
            "config_sha256": config_sha256(resolved)}


def config_from_file(doc: Mapping, where: str = "--config") -> dict:
    """The resolved config a ``--config`` file gives: the file itself, or, for a config.resolved.json (exactly
    ``RESOLVED_FILE_KEYS``), its ``resolved`` once its ``config_sha256`` is that config's (a run is replayed with the
    config it recorded)."""
    if isinstance(doc, Mapping) and set(doc) == set(RESOLVED_FILE_KEYS):
        if doc.get("schema") != SCHEMA or not isinstance(doc.get("resolved"), Mapping):
            raise ConfigError(f"{where}: a {RESOLVED_FILE} of {SCHEMA} holds its resolved config under 'resolved'")
        try:
            sha = config_sha256(doc["resolved"])
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"{where}: its resolved config is not canonical JSON: {exc}") from None
        if doc["config_sha256"] != sha:
            raise ConfigError(f"{where}: its config_sha256 {doc['config_sha256']!r} is not its resolved config's "
                              f"({sha}); the file was changed after the run wrote it")
        return dict(doc["resolved"])
    return dict(doc)


def navigate_config(contract: Mapping, budgets: Mapping, *, setting: str, models: Mapping, model_timeout_s: float,
                    budget_values: Mapping, options: Mapping) -> dict:
    """The resolved config of a navigate command, from what the method itself parsed: its setting, every role's
    resolved model ({model, backend, effort}), its one ``--model-timeout-s`` (every CLI role's ``timeout_s``), its
    resolved budgets (every field) and every option's value; tools and prompts the contract's. ``budgets``: the
    budget defaults. Checked as a resolved config (ConfigError)."""
    roles = _contract_roles(contract)
    config = {"schema": SCHEMA, "harness": contract["design"], "variant": None, "setting": setting,
              "roles": {name: {**{k: v for k, v in dict(models[name]).items() if v is not None},
                               **({"timeout_s": _timeout(model_timeout_s, "--model-timeout-s")} if role.cli else {})}
                        for name, role in roles.items()},
              "tools": tools_of(contract, options), "prompts": prompts_of(contract),
              "budgets": {k: _typed_budget(k, v, budgets[k], "budgets") for k, v in budget_values.items()},
              "options": dict(options)}
    return validate(config, contract, budgets)


def read_json_file(path, what: str) -> dict:
    """A config or variant file: a JSON object (duplicate keys, NaN and a non-object are refused)."""
    def no_duplicates(pairs):
        keys = [k for k, _ in pairs]
        if len(set(keys)) != len(keys):
            raise ConfigError(f"{what} {path}: a key repeats: {sorted({k for k in keys if keys.count(k) > 1})}")
        return dict(pairs)

    def no_constant(word):
        raise ConfigError(f"{what} {path}: {word} is not JSON")
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=no_duplicates,
                           parse_constant=no_constant)
    except OSError as exc:
        raise ConfigError(f"{what} {path}: {exc}") from None
    except json.JSONDecodeError as exc:
        raise ConfigError(f"{what} {path} is not JSON: {exc}") from None
    if not isinstance(value, dict):
        raise ConfigError(f"{what} {path} must hold a JSON object")
    return value


# ----- the per-harness schema ------------------------------------------------------------------------------------
COMMON_REF = "../harness_config.schema.json"


def harness_schema(contract: Mapping, budgets: Mapping) -> dict:
    """The harness's part of ``mapnav.harness_config/1`` (draft 7), generated from its contract and budget defaults:
    root = a resolved config, ``#/definitions/variant`` = a variant file. Written to
    ``configs/schemas/config/v1/harnesses/<harness>.schema.json``; the combination of option values stays the harness's own
    check (``describe --check-options``)."""
    name = contract["design"]
    roles = _contract_roles(contract)
    budget_props = {k: {"type": "integer" if _budget_kind(v) is int else "number", "minimum": 0}
                    for k, v in budgets.items()}
    option_props = {o["name"]: ({"type": "string", "pattern": f"^({ALL_CAMERAS}|{CAMERA_LIST.pattern})$"}
                                if o.get("reaches") == CAMERAS else {"enum": list(o["values"])})
                    for o in contract.get("options") or ()}

    def role_ref(role: Role, overlay: bool) -> dict:
        kind = "cli" if role.cli else "api"
        return {"$ref": f"{COMMON_REF}#/definitions/{kind}_role{'_overlay' if overlay else ''}"}

    def part(required: bool) -> dict:
        return {
            "harness": {"const": name},
            "setting": {"enum": list(contract["settings"])},
            "roles": {"type": "object", "additionalProperties": False,
                      **({"required": list(roles)} if required else {}),
                      "properties": {n: role_ref(r, not required) for n, r in roles.items()}},
            "tools": ({"const": tools_of(contract)} if len(_tools_values(contract)) == 1
                      else {"enum": _tools_values(contract)}),
            "prompts": {"const": prompts_of(contract)},
            "budgets": {"type": "object", "additionalProperties": False,
                        **({"required": list(budgets)} if required else {}), "properties": budget_props},
            "options": {"type": "object", "additionalProperties": False,
                        **({"required": list(option_props)} if required else {}), "properties": option_props},
        }
    return {"$schema": "http://json-schema.org/draft-07/schema#",
            "$id": f"https://schemas.mapnav.invalid/harness_config/1/harnesses/{name}.schema.json",
            "title": f"{name}'s part of {SCHEMA}",
            "description": f"Generated from {name}'s contract (describe) and budgets by "
                           "mapnav_agent.harness_config.harness_schema; regenerate with ./mapnav config-schemas "
                           "--write. Root: a resolved config; #/definitions/variant: a variant file.",
            "allOf": [{"$ref": COMMON_REF}], "properties": part(True),
            "definitions": {"variant": {"allOf": [{"$ref": f"{COMMON_REF}#/definitions/variant"}],
                                        "properties": part(False)}}}
