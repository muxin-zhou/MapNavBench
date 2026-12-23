"""The episode driver: requests it refuses, the dry run, the method's environment, and whole episodes on the harness's
CPU bodies (a real server and supervisor, a stand-in method started with the runner's own command builder; no Isaac,
no GPU, no model)."""
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
import types

import pytest

from mapnav_toolkit.decisions import PROVIDERS
from mapnav_agent.config import Option, Role

from mapnav_runner import (conformance, designs, episode, inputs, lease, machine as machine_mod, post_checks, robots,
                          run_manifest, sandbox as sandbox_mod, scoring, spawn as spawn_mod, truth)
import pin_design_contract as pin
from runner_support import loopback_site, zones_named
from mapnav_runner.paths import AGENT_SRC, EVAL_SRC, HARNESSES
from mapnav_eval.provenance import file_sha256
from mapnav_toolkit.robot_card import load_card
from mapnav_eval.run_config import (CAP_NAMES, COMPARISON_CAPS, WALK_CAP_FACTOR, WALK_CAP_MARGIN_M, WALK_CAP_RULE,
                                    WITHHELD, table_caps, walk_cap_m)
from mapnav_eval.sim.rig import load as load_rig
from mapnav_eval.testing import small_rig_document, write_small_rig

EPISODE = "area_C-L2-dev-0029"           # its settled start is nearest to rb_e_jn (test_inputs.SETTLED_START_NODES)
TABLE_CAPS = table_caps(truth.episode(EPISODE)["ref_length_m"])      # its cap table, its walk cap the episode's own
TRUE_START_NODE = "rb_e_jn"
TYPESAFE_KEY_ENV, LIQUID_KEY_ENV = PROVIDERS["typesafe"].key_env, PROVIDERS["liquid"].key_env


def test_requests_that_are_refused():
    m = machine_mod.Machine()
    for kwargs, message in [
            (dict(design_name="hm5"), "unknown design"),
            (dict(episode_id="C-L2-0029"), "expected area_"),
            (dict(design_name="oracle_route", setting="K"), "runs in setting"),     # its own labelled row only
            (dict(design_name="mapgpt", setting="K", start_override="x.json"), "start override"),
            (dict(budgets={"max_walker_stops": 1}), "has no budget"),
            (dict(budgets={"max_wall_s": 60.0}), "a benchmark cap; give it with --caps"),
            (dict(caps={"max_wall_s": -1}), "cap max_wall_s must be a positive number"),
            (dict(caps={"max_walk_m": 0}), "cap max_walk_m must be a positive number, not 0"),
            (dict(caps={"max_walk_m": None}), "cap max_walk_m must be a positive number, not null"),
            (dict(caps={"max_distance_m": 5}), r"--caps: no cap \['max_distance_m'\]"),
            (dict(executables={"blocked_check": "/bin/true"}), "only CLI models"),
            (dict(models={"blocked_check": {"backend": "codex"}}), "provider 'codex' is not one of"),
            (dict(models={"blocked_check": {"backend": "typesafe", "model": "d1"}}), "runs on liquid, not on typesafe"),
            (dict(models={"blocked_check": {"model": "own-model"}}), "names no provider by its id"),
            (dict(models={"blocked_check": {"effort": "low"}}), "takes no effort"),
            (dict(models={"jev_vision": {"model": "jev-1.14.0"}}), "has no jev_vision model"),
            (dict(models={"navigator": {"backend": "gemini"}}), "not one of"),
            (dict(models={"navigator": {"backend": "codex", "model": "claude-x"}}), "runs on claude, not on codex"),
            (dict(models={"navigator": {"model": "own-model"}}), "names no backend by its id"),
            (dict(models={"navigator": {"backend": "codex"}}), "needs a model of its own"),
            (dict(models={"navigator": {"effort": "huge"}}), "effort 'huge' is not one of"),
            (dict(options={"colour": "red"}), r"unknown keys \['colour'\] are refused"),
            (dict(purpose="paper"), "purpose must be"),
            (dict(mode="fast"), "mode must be"),
            (dict(repeat=-1), "--repeat must be a whole number from 0, not -1"),
            (dict(repeat=True), "--repeat must be a whole number from 0, not True"),
            (dict(repeat=1.0), "--repeat must be a whole number from 0, not 1.0"),
            (dict(body="spot"), "no robot body 'spot'"),
            (dict(plugins=("no_such_plugin_module_anywhere",)),
             "--plugin plugin.import_failed: no_such_plugin_module_anywhere"),
            (dict(method_plugins=("no_such_method_plugin_anywhere",)),
             "--method-plugin plugin.import_failed: no_such_method_plugin_anywhere: ModuleNotFoundError")]:
        args = {"design_name": "mapgpt", "episode_id": EPISODE, "purpose": "diagnostic"} | kwargs
        with pytest.raises(episode.Refused, match=message):
            episode.make_spec(args.pop("design_name"), args.pop("episode_id"), m, **args)


def test_a_reference_bound_names_no_frontier_model():
    """A harness with no CLI role (the reference bounds) has nothing to name: its comparison run resolves as is."""
    for name in ("oracle_route", "random_walk"):
        assert episode.make_spec(name, EPISODE, machine_mod.Machine()).models == {}


@pytest.mark.parametrize("name", sorted(n for n, d in designs.DESIGNS_BY_NAME.items() if any(r.cli for r in d.roles)))
def test_a_comparison_run_names_every_frontier_model(name):
    """A comparison run without --model ROLE=MODEL for a CLI role is refused, the line naming the flags to add (the
    default frontier model's); naming them, it runs that model; a diagnostic run still runs the default unnamed; a
    decision role keeps its harness's default either way."""
    from mapnav_agent.gateways import DEFAULT_FRONTIER_MODEL
    m, design = machine_mod.Machine(), designs.get(name)
    cli_roles = [r.name for r in design.roles if r.cli]
    assert cli_roles == list(pin.cli_roles(name)) and pin.DEFAULT_FRONTIER == DEFAULT_FRONTIER_MODEL
    flags = " ".join(f"--model {role}={DEFAULT_FRONTIER_MODEL}" for role in cli_roles)
    with pytest.raises(episode.Refused) as refused:
        episode.make_spec(name, EPISODE, m)
    assert str(refused.value) == (f"a comparison run names every frontier model: add {flags} (or run --purpose "
                                  "diagnostic)")
    efforts = {role: {"effort": "high"} for role in cli_roles}            # an effort alone names no model
    with pytest.raises(episode.Refused, match=f"add {flags} "):
        episode.make_spec(name, EPISODE, m, models=efforts)
    first = {cli_roles[0]: {"model": "claude-other-test"}}               # one named: the others are still asked for
    rest = " ".join(f"--model {role}={DEFAULT_FRONTIER_MODEL}" for role in cli_roles[1:])
    if rest:
        with pytest.raises(episode.Refused, match=f"every frontier model: add {rest} \\("):
            episode.make_spec(name, EPISODE, m, models=first)
    else:
        assert episode.make_spec(name, EPISODE, m, models=first).models[cli_roles[0]]["model"] == "claude-other-test"
    named = episode.make_spec(name, EPISODE, m, models=pin.named(name))
    diagnostic = episode.make_spec(name, EPISODE, m, purpose="diagnostic")
    assert named.models == diagnostic.models                             # the same models, named or by default
    assert all(named.models[r.name]["model"] == r.resolve()["model"] for r in design.roles if not r.cli)


def test_spec_defaults_are_explicit():
    m = machine_mod.Machine(cli={"claude": Path("/x/claude")})
    spec = episode.make_spec("mapgpt", EPISODE, m, models=pin.named("mapgpt"))
    assert (spec.setting, spec.purpose, spec.area, spec.level, spec.split) == ("U", "comparison", "C", "L2", "dev")
    assert spec.executables == {"navigator": "/x/claude"}
    assert spec.method_wall_s == TABLE_CAPS["max_wall_s"] + designs.METHOD_WALL_MARGIN_S    # the cap's + margin
    assert spec.models["blocked_check"] == {"model": "jev-1.13.0", "backend": "typesafe"}
    assert episode.make_spec("mip_nav", EPISODE, m, models=pin.named("mip_nav")).setting == "U"     # its primary
    assert spec.caps == TABLE_CAPS and spec.walk_cap_rule == WALK_CAP_RULE    # the cap table's, unless --caps
    changed = episode.make_spec("mip_nav", EPISODE, m, models=pin.named("mip_nav"),
                                caps={"max_wall_s": 1800, "max_cost_usd": 2.5})
    assert changed.caps == {**TABLE_CAPS, "max_wall_s": 1800, "max_cost_usd": 2.5}
    assert changed.walk_cap_rule == WALK_CAP_RULE                             # its walk cap is still the table's
    assert changed.method_wall_s == 1800 + designs.METHOD_WALL_MARGIN_S       # the runner's wall: the cap's + margin


def test_each_run_gets_its_episodes_walk_cap_and_two_runs_of_one_episode_share_it():
    """Owner decisions O31 and O42: a run's walk cap is its episode's (``WALK_CAP_RULE`` of L*, the length frozen in
    its episode row, R8), set when the run is resolved (``episode.run_caps``); the rest of the cap table is the three
    fixed caps. Every run of one episode, whatever its harness, setting or purpose, has the episode's walk cap and its
    rule, and the run config the simulator gets holds both. Area C: its shortest row and area_C-L2-dev-0029 under the
    margin, its longest under the factor."""
    m = machine_mod.Machine()
    frame = truth.files("C")["area_frame"]
    for episode_id, regime in (("area_C-L2-dev-0029", "margin"), ("area_C-L1-dev-0032", "margin"),
                               ("area_C-L2-dev-0030", "factor")):
        length = truth.episode(episode_id)["ref_length_m"]
        walk = walk_cap_m(length)
        assert walk == round(length + WALK_CAP_MARGIN_M if regime == "margin" else WALK_CAP_FACTOR * length, 3)
        specs = [episode.make_spec("mapgpt", episode_id, m, models=pin.named("mapgpt")),
                 episode.make_spec("mip_nav", episode_id, m, purpose="diagnostic", setting="K"),
                 episode.make_spec("random_walk", episode_id, m)]
        for spec in specs:
            assert spec.caps == {**COMPARISON_CAPS, "max_walk_m": walk} == table_caps(length)
            assert list(spec.caps) == list(CAP_NAMES) and spec.walk_cap_rule == WALK_CAP_RULE
            rc = episode.run_config(spec, frame)
            assert (rc.max_walk_m, rc.walk_cap_rule) == (walk, WALK_CAP_RULE)
            assert rc.episode_caps() == {**spec.caps, "max_sim_time_s": None}


def test_a_row_without_a_frozen_length_gets_no_walk_cap_of_the_table(monkeypatch):
    """Refuse, do not guess (rule 3.7; the length is never recomputed, R8): a row without a frozen length, or with one
    that is not a positive number, has no walk cap of the table, so its run is refused before anything starts; a walk
    cap --caps gives runs it, with no rule (its rows never pair with the table's)."""
    m = machine_mod.Machine()
    row = truth.episode(EPISODE)
    for broken in ({k: v for k, v in row.items() if k != "ref_length_m"}, {**row, "ref_length_m": None},
                   {**row, "ref_length_m": 0}, {**row, "ref_length_m": "52.33"}):
        monkeypatch.setattr(truth, "episode", lambda episode_id, broken=broken: broken)
        with pytest.raises(episode.Refused) as refused:
            episode.make_spec("mapgpt", EPISODE, m, purpose="diagnostic")
        assert str(refused.value).startswith(f"{EPISODE} has no walk cap of the cap table (")
        assert "ref_length_m must be a positive number" in str(refused.value)
        assert str(refused.value).endswith("give the run's walk cap with --caps '{\"max_walk_m\": METRES}'")
        given = episode.make_spec("mapgpt", EPISODE, m, purpose="diagnostic", caps={"max_walk_m": 250.0})
        assert given.caps == {**COMPARISON_CAPS, "max_walk_m": 250.0} and given.walk_cap_rule is None


def test_an_episode_without_a_row_is_refused_in_its_own_words():
    """An id its area's list does not hold, or of an area whose list cannot be read, is refused as such when the run
    is resolved, never as a row without a frozen length: no --caps would help it (rule 3.7)."""
    m = machine_mod.Machine()
    for episode_id, words in (("area_C-L2-dev-9999", "episode area_C-L2-dev-9999 is not in the dev list of area C"),
                              ("area_Q-L2-dev-0001", "area_Q-L2-dev-0001: its area's episode list cannot be read (")):
        with pytest.raises(episode.Refused) as refused:
            episode.make_spec("mapgpt", episode_id, m, purpose="diagnostic")
        assert str(refused.value).startswith(words) and "--caps" not in str(refused.value)


def test_a_trip_its_area_marks_not_sound_is_never_run(monkeypatch):
    """A row its area's manifest marks not sound for use (``not_sound``, clean round W2: a goal that breaks a rule,
    kept as drawn until it is repaired) is refused when the run is resolved and again when it starts, in words that
    say why and whose decision it is; the same row unmarked is taken."""
    m = machine_mod.Machine()
    spec = episode.make_spec("mapgpt", EPISODE, m, purpose="diagnostic")
    assert episode.episode_row(spec)["episode_id"] == EPISODE
    mark = {"why": "rule 6: a wall between the goal and its walkway end", "decision": "the tests' decision"}
    real_one, real_all = truth.episode, truth.episode_rows

    def marked(row):
        return {**row, "not_sound": mark} if row["episode_id"] == EPISODE else row
    monkeypatch.setattr(truth, "episode", lambda episode_id: marked(real_one(episode_id)))
    monkeypatch.setattr(truth, "episode_rows", lambda area, split=None: [marked(r) for r in real_all(area, split)])
    words = f"episode {EPISODE} is not sound for use: {mark['why']} ({mark['decision']})"
    with pytest.raises(episode.Refused, match=re.escape(words)):
        episode.make_spec("mapgpt", EPISODE, m, purpose="diagnostic")
    with pytest.raises(episode.Refused, match=re.escape(words)):
        episode.episode_row(spec)


def test_the_method_is_never_told_its_walk_cap():
    """Under the cap table the walk cap is a function of the episode's frozen length, truth (owner decision O31): the
    method's --caps holds it null (``episode.method_caps``: its run ledger then has no distance limit), whether the
    table or --caps set it, and every other cap as the run's; the RunSpec and the run config keep the value."""
    m = machine_mod.Machine()
    for caps, walk in ((None, TABLE_CAPS["max_walk_m"]), ({"max_walk_m": 300.0, "max_cost_usd": 2.0}, 300.0)):
        spec = episode.make_spec("mapgpt", EPISODE, m, purpose="diagnostic", caps=caps)
        assert spec.caps["max_walk_m"] == walk
        call = episode.method_call(spec, m, request="Go to the cafe", map_path="/E/map.png",
                                   adapter_path="/T/inputs/adapter.json", records="/T/method", start_pose_map=None)
        assert call.caps == {**spec.caps, "max_walk_m": None} == episode.method_caps(spec.caps)
        command = designs.get("mapgpt").command(call)
        assert json.loads(command[command.index("--caps") + 1]) == {**spec.caps, "max_walk_m": None}
        assert str(walk) not in " ".join(command)


def test_the_relay_s_socket_goes_to_a_labelled_oracle_row_and_to_no_other_run():
    """A method reads its setting off its inputs (mapnav_agent.command.navigate_setting), so a run in U or K given the
    socket, or an oracle row without it, would run as another row: refused when its command is made."""
    m = machine_mod.Machine()
    args = dict(request="Go to the cafe", map_path="/E/map.png", adapter_path="/T/inputs/adapter.json",
                records="/T/method", start_pose_map=None)
    plain = episode.make_spec("mapgpt", EPISODE, m, purpose="diagnostic", setting="U")
    with pytest.raises(ValueError, match="a run in setting U was given an oracle socket"):
        episode.method_call(plain, m, oracle_socket="/tmp/oracle.sock", **args)
    row = episode.make_spec("oracle_route", EPISODE, m, purpose="diagnostic")
    with pytest.raises(ValueError, match="a run in setting oracle-route was given no oracle socket"):
        episode.method_call(row, m, **args)
    assert episode.method_call(plain, m, **args).oracle_socket is None
    assert episode.method_call(row, m, oracle_socket="/tmp/oracle.sock", **args).oracle_socket == "/tmp/oracle.sock"


def test_mip_nav_s_oracle_rows_are_u_s_command_their_socket_and_their_row(built_inputs):
    """Its dry run in each setting (it is outside the pins): each labelled oracle row's command is setting U's, the
    relay's socket and the row it serves (two rows, O105), the socket reaches no other run, and each row's start
    is given (docs/DECISIONS.md O75)."""
    m = machine_mod.Machine()
    rows = ("oracle-pose", "oracle-start-route")
    runs = {s: episode.dry_run(episode.make_spec("mip_nav", EPISODE, m, purpose="diagnostic", mode="dry-run", setting=s),
                               m, built_inputs) for s in ("U", "K", *rows)}
    plain = runs["U"]["method_command"]
    for row in rows:
        told = list(runs[row]["method_command"])
        at = told.index("--oracle-socket")
        assert told[at + 1] == "<the oracle relay's socket>" and told[at + 2:at + 4] == ["--oracle-row", row]
        assert told[:at] + told[at + 4:] == plain
        assert "--start-pose-map" not in told
        assert runs[row]["start_check"] == "given: through the oracle row's channels"
    assert "--oracle-socket" not in runs["K"]["method_command"] and "--start-pose-map" in runs["K"]["method_command"]
    assert {s: run["inputs_used"]["start_pose"] for s, run in runs.items()} == {
        "U": False, "K": True, "oracle-pose": True, "oracle-start-route": True}
    configs = {s: run["harness_config"]["config_sha256"] for s, run in runs.items()}
    assert len(set(configs.values())) == 4                  # each row its own, whose runs pair with no run of another


def test_an_oracle_row_is_refused_in_a_run_that_reads_no_map_before_any_folder(tmp_path):
    """MAP_INPUTS: the channel hands truth about the map, and a run that withholds the map is the map-free option: said
    plainly when the run is resolved. The ladder's no-map rung, a white picture, is a map run and is taken."""
    m = machine_mod.Machine(experiments=tmp_path / "experiments")
    with pytest.raises(episode.Refused, match="a run without the map takes no oracle input"):
        episode.make_spec("mip_nav", EPISODE, m, purpose="diagnostic", setting="oracle-pose",
                          options={"map_condition": "withheld"})
    assert not (tmp_path / "experiments").exists()
    spec = episode.make_spec("mip_nav", EPISODE, m, purpose="diagnostic", setting="oracle-pose",
                             options={"map_condition": "blank"})
    assert (spec.setting, spec.options["map_condition"]) == ("oracle-pose", "blank")
    withheld = episode.make_spec("mip_nav", EPISODE, m, purpose="diagnostic", setting="U",
                                 options={"map_condition": "withheld"})
    assert withheld.options["map_condition"] == "withheld"       # the map-free option itself, as before


@pytest.mark.parametrize("name", pin.PINNED)       # a harness outside the pins: its conformance check's dry runs
def test_dry_run(name, built_inputs):
    """Each harness in each of its settings: the command the one builder makes from its contract (the K start pose in
    its K runs, the level, the run's seed, the oracle relay's socket, both authorizations), and what the bare machine
    still lacks (the key of a decision model's provider only for a harness that calls one)."""
    m = machine_mod.Machine()
    design = designs.get(name)
    for setting in design.settings:
        out = episode.dry_run(episode.make_spec(name, EPISODE, m, models=pin.named(name), mode="dry-run",
                                                    setting=setting), m, built_inputs)
        cmd = out["method_command"]
        assert cmd[1:4] == ["-m", name, "navigate"] and cmd[-2:] == ["--execute", "--allow-model-calls"]
        assert ("--start-pose-map" in cmd) == (setting == "K") and ("start_pose_map" in design.inputs) == (
            "K" in design.settings)
        assert ("--level" in cmd) == ("level" in design.inputs)
        if setting == "K":                                               # the row's start pose on the map
            assert json.loads(cmd[cmd.index("--start-pose-map") + 1]) == out["start_pose_map"]
        assert ("--seed" in cmd) == ("seed" in design.inputs)
        assert ("--oracle-socket" in cmd) == ("oracle" in design.inputs and setting not in ("U", "K"))  # its row
        if "seed" in design.inputs:                    # derived from the row's public seed, never that seed itself
            row = episode.episode_row(out_spec(out))
            assert cmd[cmd.index("--seed") + 1] == str(episode.method_seed(row)) != str(row["public"]["seed"])
        assert ("--episode-id" in cmd) == ("--repeat" in cmd) == ("episode" in design.inputs)
        if "episode" in design.inputs:                 # the row's public id and the run's repeat (O109), never its seed
            row = episode.episode_row(out_spec(out))
            at = cmd.index("--episode-id")
            assert cmd[at:at + 4] == ["--episode-id", row["public"]["episode_id"], "--repeat", "0"]
            assert str(row["public"]["seed"]) not in cmd and str(row["odom_seed"]) not in cmd
        unknown_start = ("not_applicable: map-free" if design.map_free else           # mip_nav localizes by default (fw-19, P24)
                         "not_applicable: localization optional and recorded" if design.localizing_in({}) else
                         "not_applicable: localization-free" if design.localization_free else "live init gate")
        assert out["start_check"].startswith({"U": unknown_start,
                                              "K": "given: the start pose"}.get(setting, "given: through the oracle"))
        assert out["inputs_used"] == design.inputs_used(setting)
        assert out["would_need"]["placement"] and out["would_need"]["full"]       # this bare machine has no Isaac
        profile = m.profile or machine_mod.default_profile()
        assert (f"decision_keys.typesafe is not set in the machine profile ({profile})" in out["would_need"]["full"]
                ) == any(not r.cli for r in design.roles)


def test_mapgpt_runs_in_u_with_no_start_check_and_the_same_command_but_the_start_pose(built_inputs):
    """MapGPT reads neither the map nor the start pose (row A, its contract declares map_free): its U run is its K run
    without the start pose, and the dry run says its start check is not applicable (default of 2026-10-22, owner review
    pending)."""
    m = machine_mod.Machine()
    runs = {s: episode.dry_run(episode.make_spec("mapgpt", EPISODE, m, models=pin.named("mapgpt"), mode="dry-run",
                                                 setting=s), m, built_inputs) for s in ("U", "K")}
    u, k = runs["U"]["method_command"], runs["K"]["method_command"]
    at = k.index("--start-pose-map")
    assert "--start-pose-map" not in u and u == k[:at] + k[at + 2:]
    assert runs["U"]["start_check"] == ("not_applicable: map-free: no localization on a map (the harness's contract "
                                        "declares map_free)")
    assert runs["K"]["start_check"].startswith("given") and runs["U"]["inputs_used"] == {"map": False,
                                                                                         "start_pose": False}
    assert episode.make_spec("mapgpt", EPISODE, m, models=pin.named("mapgpt")).setting == "U"    # U first: the default


def test_a_map_free_declaration_its_roles_contradict_is_refused_before_anything(monkeypatch):
    from mapnav_runner import designs as designs_mod
    real = designs_mod.Design.contract.fget

    def contract(self):
        out = dict(real(self))
        if self.name == "mapgpt":
            out["roles"] = [{**r, "sees": [*r.get("sees", []), "map_image"]} if r["name"] == "navigator" else r
                            for r in out["roles"]]
        return out
    monkeypatch.setattr(designs_mod.Design, "contract", property(contract))
    with pytest.raises(episode.Refused, match="declares map_free, but its role 'navigator' is shown 'map_image'"):
        episode.make_spec("mapgpt", EPISODE, machine_mod.Machine(), models=pin.named("mapgpt"), mode="dry-run")


def out_spec(out):
    return spec_of(out["spec"])


def spec_of(record):
    """The RunSpec of a recorded spec or config (its RunSpec fields; the method plug-ins left out, the records' other
    keys, such as the executables' versions, ignored)."""
    names = {f.name for f in dataclasses.fields(episode.RunSpec)} - {"method_plugins"}
    return episode.RunSpec(**{k: v for k, v in record.items() if k in names})


def test_a_dry_run_names_the_key_file_of_each_provider_the_run_uses(built_inputs, tmp_path):
    """The run's decision roles' providers, and only those, are checked (never as CLIs): here the blocked check runs a
    Liquid model; the profile names TypeSafe's key file only."""
    (tmp_path / "t.key").write_text("")
    m = machine_mod.Machine(profile=tmp_path / "machine.json", decision_keys={"typesafe": tmp_path / "t.key"})
    spec = episode.make_spec("mapgpt", EPISODE, m, mode="dry-run",
                             models=pin.named("mapgpt", {"blocked_check": {"model": "d1-ultra"}}))
    out = episode.dry_run(spec, m, built_inputs)
    full = out["would_need"]["full"]
    assert f"decision_keys.liquid is not set in the machine profile ({tmp_path / 'machine.json'})" in full
    assert not any("decision_keys.typesafe" in line or "typesafe CLI" in line or "liquid CLI" in line
                   for line in full)
    assert not any("decision_keys" in line for line in out["would_need"]["placement"])
    cmd = out["method_command"]
    assert cmd[cmd.index("--blocked-check-backend"):cmd.index("--blocked-check-backend") + 4] == [
        "--blocked-check-backend", "liquid", "--blocked-check-model", "d1-ultra"]


def test_only_the_keys_of_the_providers_a_run_uses_are_read(tmp_path):
    """Each used provider's key from its own file, under its own variable; an unused provider's file is never read
    (here it does not exist); a used provider without a key file, or with an empty one, is refused."""
    (tmp_path / "l.key").write_text("liquid-key\n")
    (tmp_path / "t.key").write_text("typesafe-key\n")
    m = machine_mod.Machine(profile=tmp_path / "machine.json",
                            decision_keys={"typesafe": tmp_path / "absent.key", "liquid": tmp_path / "l.key"})
    spec = episode.make_spec("mapgpt", EPISODE, m, mode="dry-run",
                             models=pin.named("mapgpt", {"blocked_check": {"model": "d1"}}))
    assert episode.run_providers(spec) == ["liquid"]
    assert episode.read_decision_keys(m, episode.run_providers(spec)) == {LIQUID_KEY_ENV: "liquid-key"}
    default = episode.make_spec("mapgpt", EPISODE, m, models=pin.named("mapgpt"), mode="dry-run")
    assert episode.run_providers(default) == ["typesafe"]
    with pytest.raises(FileNotFoundError):
        episode.read_decision_keys(m, ["typesafe"])
    both = machine_mod.Machine(decision_keys={"typesafe": tmp_path / "t.key", "liquid": tmp_path / "l.key"})
    mixed = episode.make_spec("mip_nav", EPISODE, both, mode="dry-run",
                              models=pin.named("mip_nav"), options={"cell": "map2world_jev"})
    assert episode.run_providers(mixed) == ["typesafe"]                 # its Jev cell's provider (O85)
    assert episode.read_decision_keys(both, ["liquid", "typesafe"]) == {LIQUID_KEY_ENV: "liquid-key",
                                                                        TYPESAFE_KEY_ENV: "typesafe-key"}
    with pytest.raises(episode.Refused) as refused:          # a profile built in code: the default profile's path
        episode.read_decision_keys(machine_mod.Machine(decision_keys={"typesafe": tmp_path / "t.key"}), ["liquid"])
    assert str(refused.value) == (f"the machine profile ({machine_mod.default_profile()}) names no key file for liquid "
                                  "(decision_keys.liquid)")
    (tmp_path / "empty.key").write_text("\n")
    with pytest.raises(episode.Refused, match="the liquid key file .* is empty"):
        episode.read_decision_keys(machine_mod.Machine(decision_keys={"liquid": tmp_path / "empty.key"}), ["liquid"])


def test_a_frontier_role_on_jev_takes_its_key_and_no_cli_and_no_effort_flag(tmp_path):
    """Owner decision O79: the model's id alone picks the backend. The run reads TypeSafe's key as a decision role's
    run does, its command gives no effort and no client, and the machine is asked for the key file, not for a CLI."""
    jev = {"navigator": {"model": "jev-1.14.0"}}
    (tmp_path / "t.key").write_text("typesafe-key\n")
    m = machine_mod.Machine(decision_keys={"typesafe": tmp_path / "t.key"})
    spec = episode.make_spec("mip_nav", EPISODE, m, mode="dry-run", models=jev)
    assert spec.models == {"navigator": {"model": "jev-1.14.0", "backend": "jev", "effort": "none"}}
    assert spec.executables == {} and episode.run_providers(spec) == ["typesafe"]
    assert episode.read_decision_keys(m, episode.run_providers(spec)) == {TYPESAFE_KEY_ENV: "typesafe-key"}
    _, command = pin.build("mip_nav", pin.request(models=jev))
    at = command.index("--nav-backend")
    assert command[at:at + 4] == ["--nav-backend", "jev", "--nav-model", "jev-1.14.0"]
    assert "--nav-effort" not in command and "--nav-option" not in command
    bare = machine_mod.Machine(decision_keys={"typesafe": tmp_path / "absent.key"})
    needs = types.SimpleNamespace(missing_method_inputs=[], semantics_problems=lambda: [])
    assert episode.machine_problems(dataclasses.replace(spec, mode="full"), bare, needs, isaac=False) == [
        f"decision_keys.typesafe: {tmp_path / 'absent.key'} does not exist"]


@pytest.mark.parametrize("design, model, words", [
    ("mip_nav", "jev-latest", "backend jev runs ['jev-1.14.0'], not 'jev-latest'"),
    ("mapgpt", "jev-1.14.0", "backend jev answers with the tools ['observe', 'step'], and this role is offered"),
])
def test_what_jev_cannot_run_is_refused_before_anything_starts(design, model, words):
    """The free plan and the run share this check, so neither another id nor a harness whose role is offered other
    tools gets as far as a simulator."""
    with pytest.raises(episode.Refused, match=re.escape(words)):
        episode.make_spec(design, EPISODE, machine_mod.Machine(), mode="dry-run", purpose="diagnostic",
                          models={"navigator": {"model": model}})


def test_a_full_run_needs_the_owners_approval(built_inputs):
    m = machine_mod.Machine()
    with pytest.raises(episode.Refused, match="--allow-model-calls"):
        episode.execute(episode.make_spec("mapgpt", EPISODE, m, models=pin.named("mapgpt"), mode="full"), m,
                        inputs_root=built_inputs)


class StartChannel:
    """What ``verify_start`` reads of a simulator channel: the settled true pose and the spawn's truth."""

    def __init__(self, x, y, spawn_ok=True):
        self.pose, self.spawn_ok = {"x": x, "y": y, "yaw_deg": 0.0}, spawn_ok

    def true_pose(self):
        return self.pose

    def truth(self):
        return {"spawn": {"ok": self.spawn_ok}}


def reported_point_body():
    """(the point carrier's run body, the capsule since fw-26, on the kinematic backend, a backend description reporting
    all it requires)."""
    body = robots.run_body("capsule", "kinematic")
    return body, {"backend": body.expected["backend"],
                  "locomotion": {"params_sha256": body.expected["locomotion.params_sha256"]}}


def test_the_spawn_ground_mask_is_given_only_for_a_gt_directory_with_its_classes_raster(tmp_path):
    """The server gets ``--spawn-gt-dir`` only when the area's GT directory has its classes raster; a MapLadder area's
    holds its graph only (D8), and its spawn uses no mask (the server's default without the option)."""
    body, _ = reported_point_body()
    gt = tmp_path / "gt_graph"
    gt.mkdir()
    (gt / "gt_graph.json").write_text(json.dumps({"world_frame": "isaac", "nodes": [], "edges": []}))
    truth_files = {"gt_directory": gt, "area_frame": tmp_path / "area_frame.json"}

    def args():
        return episode.server_args(episode.Sim.kinematic(tmp_path / "world.json"), body, start_table=tmp_path / "s.json",
                                   runs_root=tmp_path / "runs", truth=truth_files, config_dir=tmp_path)
    assert "--spawn-gt-dir" not in args() and args()[args().index("--area-frame") + 1] == str(truth_files["area_frame"])
    (gt / "walkable_classes.png").write_bytes(b"")
    assert "--spawn-gt-dir" not in args()                              # a raster without its frame is not one
    (gt / "gt_graph.json").write_text(json.dumps({"raster": {"x0": 0.0, "y0": 0.0, "metres_per_pixel": 0.1}}))
    assert args()[args().index("--spawn-gt-dir") + 1] == str(gt)


def test_the_start_check_rules():
    """The requested start more than the outer zone plus the settling tolerance from the goal's footprint, settled
    within the tolerance, spawn ok, the body reported."""
    from mapnav_eval.score import goal_members
    row = next(r for r in truth.read_episodes("C") if r["episode_id"] == EPISODE)
    body, backend = reported_point_body()
    start = row["start"]
    goal = goal_members({"goal": row["goal"]})[0]["geom"].representative_point()
    at_goal = {**start, "x": goal.x, "y": goal.y}

    def accepted(channel, requested=start, reported=backend):
        return episode.verify_start(reported, channel, requested, row, None, body)[0]["accepted"]

    assert accepted(StartChannel(start["x"], start["y"]))
    assert not accepted(StartChannel(goal.x, goal.y), at_goal)                  # inside every zone
    assert not accepted(StartChannel(start["x"] + 1.5, start["y"]))             # settled too far from the start
    assert not accepted(StartChannel(start["x"], start["y"], spawn_ok=False))
    assert not accepted(StartChannel(start["x"], start["y"]), reported={"backend": "kinematic"})


def test_the_start_check_refuses_a_server_whose_installed_plugins_differ_from_the_runners():
    """The server's registries read the entry points on its own path (the Isaac env for an Isaac server): the start
    check compares them with the runner's (report.json ``plugin_groups``) for the kinds the server reads, by name,
    distribution, version and hash (never where each is installed), and records both sides only when one has any."""
    row = next(r for r in truth.read_episodes("C") if r["episode_id"] == EPISODE)
    body, backend = reported_point_body()
    start = row["start"]
    entry = {"name": "toy_follower", "value": "toy:F", "distribution": "toy-followers", "version": "1.0",
             "sha256": "a" * 64, "location": "/runner/site", "editable": False}
    ours = {"map2world.followers": [entry], "map2world.seats": [], "map2world.metrics": [{**entry, "name": "m"}]}

    def check(runner, server):
        return episode.verify_start(backend, StartChannel(start["x"], start["y"]), start, row, None, body,
                                    plugin_groups=(runner, server))[0]

    plain = check({"map2world.followers": []}, {})
    assert plain["accepted"] and "plugin_groups" not in plain           # no installed plug-ins: the bytes of before
    same = check(ours, {"map2world.followers": [{**entry, "location": "/isaac/env"}]})   # metrics: not the server's
    assert same["accepted"] and same["plugin_groups"]["expected"] == same["plugin_groups"]["reported"] == {
        "map2world.followers": [["toy_follower", "toy-followers", "1.0", "a" * 64]]}
    other = check(ours, {"map2world.followers": [{**entry, "version": "1.1", "sha256": "b" * 64}]})
    assert not other["accepted"]
    assert other["plugin_groups"]["reported"] == {"map2world.followers": [["toy_follower", "toy-followers", "1.1",
                                                                            "b" * 64]]}
    missing = check(ours, {})
    assert not missing["accepted"] and missing["plugin_groups"]["reported"] == {}


SQUARE_GOAL = {"destination_id": "D1", "footprint_polygon": [[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]]}


@pytest.mark.parametrize("area,requested_m,settled_m,accepted", [
    ("area_C", 11.2, 10.4, True),      # outdoors: more than 10 + 1 m; settled 0.8 m nearer, outside the 10 m zone
    ("area_C", 11.0, 11.0, False),     # not more than 11 m
    ("area_C", 10.6, 10.6, False),     # settled outside the outer zone, but requested within 11 m of the goal
    ("area_I", 3.2, 2.3, True),        # indoors: more than 2 + 1 m; settled 0.9 m nearer, outside the 2 m zone
    ("area_I", 3.0, 3.0, False),
    ("area_I", 2.5, 2.5, False)])
def test_the_start_rule_keeps_the_settled_start_outside_every_zone(monkeypatch, area, requested_m, settled_m,
                                                                   accepted):
    """Owner decision O26: the requested start lies more than the episode's outer zone plus SETTLED_START_MAX_M (1 m)
    from the goal's footprint (more than 11 m outdoors, more than 3 m indoors: its area's zones, O25) and the settled
    start within SETTLED_START_MAX_M of it, so the settled start lies outside every zone. The verification records
    the zones, the requested start's footprint distance and the distance it must exceed. area_I: an indoor area the
    test's scorer config names."""
    from mapnav_eval.score import ZONE_SCALES
    zones_named(monkeypatch, {"area_C": "outdoor", "area_I": "indoor"})
    scale = {"area_C": "outdoor", "area_I": "indoor"}[area]
    body, backend = reported_point_body()
    requested = {"x": 2.0 + requested_m, "y": 1.0, "yaw_deg": 0.0}       # east of the 2 m square goal
    check = episode.verify_start(backend, StartChannel(2.0 + settled_m, 1.0), requested,
                                 {"area": area, "goal": SQUARE_GOAL}, None, body)[0]
    zones = {"scale": scale, **ZONE_SCALES[scale]}
    assert check["accepted"] is accepted and check["success_zones"] == zones
    assert check["requested_d_footprint_more_than_m"] == zones["outer_m"] + episode.SETTLED_START_MAX_M
    assert check["requested_d_footprint_m"] == pytest.approx(requested_m)
    assert check["d_footprint_m"] == pytest.approx(settled_m)
    assert check["distance_to_requested_start_m"] <= episode.SETTLED_START_MAX_M
    if accepted:
        assert check["d_footprint_m"] > zones["outer_m"]                 # the settled start is outside every zone


@pytest.mark.parametrize("scale, radius", [("outdoor", "3"), ("indoor", "1")])
def test_the_method_is_told_its_area_s_headline_success_radius(built_inputs, tmp_path, monkeypatch, scale, radius):
    """Owner decision O33: the method is told its episode's headline success radius, its area's headline zone in the
    scorer config (O25), the one source the scorer uses: the run resolves it (the RunSpec and the run config record
    it), the method's command gets it as --success-radius-m, every harness's alike. An outdoor episode (area_C, as the
    scorer config names it) gives 3, the same episode named indoor for this test 1; a spec that would tell another
    radius than the area's is refused before the run starts."""
    zones_named(monkeypatch, {"area_C": scale})
    m = machine_mod.Machine(experiments=tmp_path / "experiments")
    for harness in ("mapgpt", "random_walk"):
        spec = episode.make_spec(harness, EPISODE, m, models=pin.named(harness), mode="dry-run", purpose="diagnostic")
        assert spec.success_radius_m == float(radius) == episode.success_radius(EPISODE)
        out = episode.dry_run(spec, m, built_inputs)
        cmd = out["method_command"]
        assert cmd[cmd.index("--success-radius-m") + 1] == radius and out["spec"]["success_radius_m"] == float(radius)
    other = dataclasses.replace(spec, success_radius_m={"3": 1.0, "1": 3.0}[radius])
    with pytest.raises(episode.Refused, match="the run would tell the method a success radius of"):
        episode.dry_run(other, m, built_inputs)
    assert not (tmp_path / "experiments").exists()


def test_a_run_of_an_area_without_success_zones_is_refused_before_it_starts(built_inputs, tmp_path, monkeypatch):
    """Owner decision O25: an episode's zones are those of its area's setting, its entry in the scorer config. A run
    of an episode whose area has none is refused while it is prepared, in every mode, before a simulator starts or a
    run folder exists; it is never started at another area's zones, and the start check refuses to judge it."""
    from mapnav_eval.score import SuccessZonesError
    zones_named(monkeypatch, {"area_I": "indoor"})
    m = machine_mod.Machine(experiments=tmp_path / "experiments")
    words = f"episode {EPISODE}: area 'area_C' has no success zones"
    with pytest.raises(episode.Refused, match=words):
        episode.dry_run(episode.make_spec("mapgpt", EPISODE, m, models=pin.named("mapgpt"), mode="dry-run"), m,
                        built_inputs)
    with pytest.raises(episode.Refused, match=words):
        episode.execute(episode.make_spec("mapgpt", EPISODE, m, models=pin.named("mapgpt"), mode="placement"), m,
                        inputs_root=built_inputs)
    assert not (tmp_path / "experiments").exists()
    row = next(r for r in truth.read_episodes("C") if r["episode_id"] == EPISODE)
    body, backend = reported_point_body()
    with pytest.raises(SuccessZonesError):
        episode.verify_start(backend, StartChannel(row["start"]["x"], row["start"]["y"]), row["start"], row, None,
                             body)


def test_a_full_run_without_every_method_input_is_refused(built_inputs, tmp_path):
    """Inputs built without the adapter's semantics serve placement runs only: a full run stops before the simulator."""
    import shutil
    root = tmp_path / "area_C"
    shutil.copytree(built_inputs, root)
    record = json.loads((root / inputs.RECORD).read_text())
    record["missing_method_inputs"] = [{"input": "semantics", "what": "the adapter's RGB semantics configuration",
                                        "fix": "commit it"}]
    (root / inputs.RECORD).write_text(json.dumps(record))
    key = tmp_path / "jev.key"
    key.write_text("jev-test-key\n")
    m = machine_mod.Machine(experiments=tmp_path / "experiments", decision_keys={"typesafe": key})
    spec = episode.make_spec("mapgpt", EPISODE, m, models=pin.named("mapgpt"), mode="full")
    with pytest.raises(episode.Refused, match="method input semantics is missing"):
        episode.execute(spec, m, allow_model_calls=True, inputs_root=root,
                        sim=episode.Sim.kinematic(tmp_path / "world.json"))
    assert not (tmp_path / "experiments").exists()


def test_inputs_the_run_may_not_read_are_refused(built_inputs, tmp_path, monkeypatch):
    """Inputs the runner may not read (a PermissionError while they are verified, or built on a first run) refuse
    the run in one line, as changed inputs do."""
    m = machine_mod.Machine(experiments=tmp_path / "experiments")

    def unreadable(*args, **kwargs):
        raise PermissionError(13, "Permission denied", str(built_inputs / inputs.RECORD))
    monkeypatch.setattr(inputs, "load", unreadable)
    with pytest.raises(episode.Refused, match=re.escape(f"Permission denied: '{built_inputs / inputs.RECORD}'")):
        episode.dry_run(episode.make_spec("mapgpt", EPISODE, m, models=pin.named("mapgpt")), m, built_inputs)
    assert not (tmp_path / "experiments").exists()


def test_a_machine_without_isaac_is_refused(built_inputs, tmp_path):
    m = machine_mod.Machine(experiments=tmp_path)
    with pytest.raises(episode.Refused, match="isaac_python is not set"):
        episode.execute(episode.make_spec("mapgpt", EPISODE, m, models=pin.named("mapgpt"), mode="placement"), m,
                        inputs_root=built_inputs)
    assert not any(tmp_path.iterdir())                                        # nothing started, no run folder


def test_the_method_environment():
    base = {"OPENAI_API_KEY": "o", "ANTHROPIC_API_KEY": "a", "HF_TOKEN": "h", TYPESAFE_KEY_ENV: "stale",
            LIQUID_KEY_ENV: "stale", "MAPNAV_EVAL_TOKEN": "e", "MAPNAV_REPO": "/repo", "MAPNAV_GO2_USD": "/go2.usd",
            "MAPNAV_MACHINE": "/m.json", "PYTHONPATH": "/elsewhere", "HOME": "/home/x", "PATH": "/bin",
            "HTTPS_PROXY": "http://proxy:3128", "SOME_TOOL_SETTING": "x"}
    client = "/experiments/eval-client/abc"           # the staged eval client, never framework/eval/src (fw-5)
    env = episode.method_env(designs.get("mapgpt"), {TYPESAFE_KEY_ENV: "jev-key"}, client, base=base)
    assert env == {TYPESAFE_KEY_ENV: "jev-key", "HOME": "/home/x", "PATH": "/bin", "HTTPS_PROXY": "http://proxy:3128",
                   "PYTHONPATH": os.pathsep.join(designs.get("mapgpt").python_path() + [client]),
                   "PYTHONDONTWRITEBYTECODE": "1"}
    assert not {TYPESAFE_KEY_ENV, LIQUID_KEY_ENV} & set(episode.method_env(designs.get("mapgpt"), None, client,
                                                                           base=base))
    both = episode.method_env(designs.get("mapgpt"), {TYPESAFE_KEY_ENV: "t", LIQUID_KEY_ENV: "l"}, client, base=base)
    assert (both[TYPESAFE_KEY_ENV], both[LIQUID_KEY_ENV]) == ("t", "l")
    assert designs.get("mapgpt").python_path() == [str(designs.TOOLKIT_SRC), str(AGENT_SRC),
                                                  str(HARNESSES / "baselines" / "mapgpt" / "src")]


def test_a_method_plugin_is_resolved_with_its_file_and_import_root(family_plugin, tmp_path):
    """The runner imports it (once), the spec records its module, file and sha256, and the method's PYTHONPATH gets its
    import root once, after the method's own paths; a run without plug-ins records nothing new."""
    from mapnav_eval.provenance import file_sha256
    module, path = family_plugin
    m = machine_mod.Machine()
    spec = episode.make_spec("mapgpt", EPISODE, m, models=pin.named("mapgpt"), method_plugins=[module, module])
    assert spec.method_plugins == ({"module": module, "file": str(path), "sha256": file_sha256(path)},)
    assert json.loads(json.dumps(episode.spec_record(spec)))["method_plugins"] == [spec.method_plugins[0]]
    assert episode.checked_plugins(spec) == [{**spec.method_plugins[0], "root": str(path.parent)}]
    plain = episode.make_spec("mapgpt", EPISODE, m, models=pin.named("mapgpt"), run_name=spec.run_name)
    assert plain.method_plugins == () and episode.spec_record(plain) == {
        k: v for k, v in episode.spec_record(spec).items() if k != "method_plugins"}
    client = tmp_path / "eval-client"
    design, own = designs.get("mapgpt"), designs.get("mapgpt").python_path() + [str(client)]
    assert episode.method_env(design, None, client, base={})["PYTHONPATH"] == os.pathsep.join(own)
    assert episode.method_env(design, None, client, base={},
                              plugin_roots=[path.parent, str(path.parent), designs.TOOLKIT_SRC])[
        "PYTHONPATH"] == os.pathsep.join(own + [str(path.parent)])
    path.write_text(path.read_text() + "# changed after the run was resolved\n")
    with pytest.raises(ValueError, match=f"the method plug-ins \\['{module}'\\] changed since the run was resolved"):
        episode.checked_plugins(spec)


def test_a_method_plugin_comes_from_a_folder_of_its_own():
    """Not an alias of another module (its file must sit where its name says), not a module of the runner's own Python
    environment (its import root would put the runner's site-packages or standard library on the method's path)."""
    for module, words in (("os.path", "is not <a folder>/os/path.py"), ("json", "part of the runner's Python "
                                                                              "environment")):
        with pytest.raises(episode.Refused, match=words):
            episode.make_spec("mapgpt", EPISODE, machine_mod.Machine(), method_plugins=[module])


def test_a_method_plugins_import_root(tmp_path):
    assert episode.plugin_root("plug", str(tmp_path / "plug.py")) == tmp_path
    assert episode.plugin_root("pkg.sub.plug", str(tmp_path / "pkg" / "sub" / "plug.py")) == tmp_path
    assert episode.plugin_root("pkg", str(tmp_path / "pkg" / "__init__.py")) == tmp_path
    for module, file in (("pkg.plug", tmp_path / "other" / "plug.py"),
                         ("plug", tmp_path / "plug.cpython-310-x86_64-linux-gnu.so"), ("a.b.plug", Path("/plug.py"))):
        with pytest.raises(ValueError, match="no folder on the method's PYTHONPATH would import it"):
            episode.plugin_root(module, str(file))


def test_a_dry_run_with_a_method_plugin(family_plugin, built_inputs):
    """The command takes --plugin right after navigate and the spec records the plug-in; nothing else changes."""
    module, _ = family_plugin
    m = machine_mod.Machine()
    out = episode.dry_run(episode.make_spec("mapgpt", EPISODE, m, models=pin.named("mapgpt"), mode="dry-run", run_name="d",
                                            method_plugins=[module]), m, built_inputs)
    plain = episode.dry_run(episode.make_spec("mapgpt", EPISODE, m, models=pin.named("mapgpt"), mode="dry-run", run_name="d"),
                            m, built_inputs)
    assert out["method_command"] == plain["method_command"][:4] + ["--plugin", module] + plain["method_command"][4:]
    assert "method_plugins" not in plain["spec"] and out["spec"]["method_plugins"][0]["module"] == module
    assert {k: v for k, v in out.items() if k != "method_command"} == {
        **{k: v for k, v in plain.items() if k != "method_command"}, "spec": out["spec"]}


def test_the_method_environment_keeps_what_the_cli_gateways_pass_on():
    from mapnav_agent.gateways.base import CHILD_ENV_KEEP
    assert set(CHILD_ENV_KEEP) <= set(episode.METHOD_ENV_KEEP)


# ----- whole episodes on the CPU bodies --------------------------------------------------------------------------------
# The stand-in method takes the command the runner builds for any design (the shared flags and its one role's), plus
# the test's own knobs: the region it claims, how long it lingers, how it ends, the key's variable. Its "walk_out" end
# walks on until the simulator ends the episode and ends its trip as every harness does: the agent core's executor
# step, the reading of the trip's end, the result file and the exit status.
STAND_IN_METHOD = r'''
import argparse, json, os, sys, time
from pathlib import Path
from mapnav_eval.sim.client import SimClient
ap = argparse.ArgumentParser(allow_abbrev=False)
for name in ("--map", "--request", "--success-radius-m", "--adapter-config", "--records", "--blocked-check-backend",
             "--blocked-check-model", "--model-timeout-s", "--caps", "--region", "--key-env", "--contract"):
    ap.add_argument(name, required=True)
for name in ("--execute", "--allow-model-calls"):
    ap.add_argument(name, action="store_true")
ap.add_argument("--plugin", action="append", default=[])
ap.add_argument("--robot-card")                                 # a stand-in taking the robot_card input (card=True)
ap.add_argument("--localize", action="store_true")              # a localizing stand-in's switch (localizing=True)
ap.add_argument("--linger", type=float, default=0.0)
ap.add_argument("--outcome", default="arrived", choices=("arrived", "crash", "error", "walk_out", "walk_on",
                                                         "kill_server", "hang_server", "hang_server_blocked",
                                                         "arrived_silent", "event_only",
                                                         "other_config", "stopped_writes", "interrupt_writes",
                                                         "forge_evaluation",
                                                         "no_config", "v1_arrived", "v1_pending", "v1_idle",
                                                         "v1_future", "v1_pictures", "v1_provider_429",
                                                         "v1_provider_401", "v1_refusal", "v1_client_400", "v1_client_402", "v1_late_400", "v1_late",
                                                         "v1_never", "import_score", "import_launch"))
a = ap.parse_args()
from mapnav_agent import harness_config as hc                  # its own config from its flags, as preflight does
from mapnav_agent.config import Option, Role
contract = json.loads(Path(a.contract).read_text())
model = Role.from_dict(contract["roles"][0]).resolve(a.blocked_check_model, a.blocked_check_backend)
own = hc.config_sha256(hc.navigate_config(contract, {"max_stops": 60}, setting="U", models={"blocked_check": model},
                                          model_timeout_s=float(a.model_timeout_s), budget_values={"max_stops": 60},
                                          options={o["name"]: "yes" if a.localize else "no"
                                                   for o in contract["options"]}))
config_sha256 = {"other_config": "0" * 64, "no_config": None}.get(a.outcome, own)
from mapnav_toolkit.method_plugins import import_plugins      # first, as the design's command imports them
plugins = {m.__name__: m.__file__ for m in import_plugins(a.plugin)}
from mapnav_toolkit.semantics import SemanticConfig             # the adapter's semantics, as the method reads them
semantics = SemanticConfig.from_mapping(json.loads(Path(a.adapter_config).read_text())["semantics"])
records = Path(a.records)
records.mkdir(parents=True, exist_ok=True)
if a.outcome.startswith("v1_"):                # a mapnav.events/1 trip, written by the agent core's own writers
    from mapnav_agent.events import EventLog, RecordedGateway, trip_start_data
    from mapnav_agent.gateways import GatewayTurn
    from mapnav_agent.loop import write_result
    from mapnav_agent.protocol import trip_exit
    from mapnav_agent.testing.gateways import ScriptedGateway
    log = EventLog(records / "events.jsonl", time.monotonic, harness="stand_in")
    prompts = records / "prompt_set"
    prompts.mkdir()
    (prompts / "turn.md").write_text("Where are you?")
    log.emit("trip_start", None, **trip_start_data(
        harness="stand_in", setting="U", roles={"navigator": {"model": "scripted", "backend": "scripted",
                                                              "effort": "none"}},
        tools={}, prompt_dir=prompts, version="0.0.0", config_sha256=config_sha256))
    if a.outcome in ("v1_provider_429", "v1_provider_401", "v1_refusal", "v1_client_400", "v1_client_402", "v1_late_400"):
        # its first model call goes through the agent core's real Claude CLI gateway, whose client answers with a
        # recorded result event and exit status 1, as the real CLI does: the 429 usage limit of 2026-10-22, a 401 (the
        # 429's row with its status replaced: the 401 left no saved event) or a usage-policy refusal
        import subprocess
        import mapnav_agent
        from mapnav_agent.gateways import GATEWAY_RETRIES, make_gateway
        from mapnav_agent.loop import TRIP_ENDINGS, call_model, trip_ending
        fixtures = Path(mapnav_agent.__file__).resolve().parents[2] / "tests" / "fixtures" / "gateway_cli"
        name = "claude_safety_refusal.jsonl" if a.outcome == "v1_refusal" else "claude_usage_limit.jsonl"
        lines = (fixtures / name).read_text().splitlines()
        answer = json.loads(lines[-1])
        if a.outcome == "v1_provider_401":
            answer.update(api_error_status=401, api_error="authentication_error",
                          result="Invalid API key · Please run /login")
        if a.outcome in ("v1_client_400", "v1_late_400"):
            # the shape of the first paid mip_nav trip's one call (10 Nov 2026): the client refused it with status
            # 400, no api_error and no origin, zero usage, no tool call; the words are the client's own
            answer.update(api_error_status=400, api_error=None, api_error_origin=None,
                          result="API Error: 400 Claude Code 2.1.191 does not support this model; version 2.1.280 or "
                                 "newer is required.")
        if a.outcome == "v1_client_402":        # the same shape, the error typed as the account's (billing_error)
            answer.update(api_error_status=402, api_error="billing_error", api_error_origin=None,
                          result="API Error: 402 Your credit balance is too low.")
        answered = [(fixtures / "claude_turn1.jsonl").read_text()] if a.outcome == "v1_late_400" else []
        if answered:                            # one session: the answered turn's, which the 400 then ends
            answer["session_id"] = next(json.loads(x)["session_id"] for x in answered[0].splitlines()
                                        if x.strip() and "session_id" in json.loads(x))
        stdout = "\n".join(lines[:-1] + [json.dumps(answer)]) + "\n"
        def transport(argv, *, input_text, cwd, timeout_s, env):
            if list(argv[1:]) == ["--version"]:
                return subprocess.CompletedProcess(argv, 0, "2.1.303 (Claude Code)\n", "")
            if answered:                        # v1_late_400: the model answers first, with tokens
                return subprocess.CompletedProcess(argv, 0, answered.pop(), "")
            return subprocess.CompletedProcess(argv, 1, stdout, "")
        cli = make_gateway("claude", model="claude-opus-5-5", effort="low", trip_dir=str(records / "navigator"),
                           transport=transport)
        cli.new_session_id = lambda: answer["session_id"]
        gateway = RecordedGateway(cli, log, "navigator", sees=("request",), ledger=None)
        gateway.start_trip("You navigate by a map.", [], channels=("request",))
        try:
            if a.outcome == "v1_late_400":
                call_model(lambda: gateway.ask(GatewayTurn("Where are you?", (), channels=("request",)),
                                               reason="localize"),
                           retries=GATEWAY_RETRIES, on_failure=lambda exc, failure: None, details={"where": "navigator"})
            call_model(lambda: gateway.ask(GatewayTurn("Where are you?", (), channels=("request",)), reason="localize"),
                       retries=0 if a.outcome in ("v1_client_400", "v1_client_402") else GATEWAY_RETRIES,     # the trip's one call
                       on_failure=lambda exc, failure: None, details={"where": "navigator"})
            raise SystemExit("the stand-in's failing call was answered")
        except TRIP_ENDINGS as exc:
            termination, details, declared = trip_ending(exc)
        result = {"declared_arrival": declared, "termination": termination, "details": details,
                  "usage_by_role": {"navigator": gateway.totals()}}
        write_result(records, result, emit=log.emit)
        log.emit("trip_end", None, termination=termination, declared_arrival=declared, wall_s=1.0,
                 usage_by_role=result["usage_by_role"], error=details.get("error"))
        log.close()
        sys.exit(trip_exit(result))
    if a.outcome == "v1_future":                # a row of a format this runner does not read, seen mid-run
        with (records / "events.jsonl").open("a") as f:
            f.write(json.dumps({"schema_version": "mapnav.events/2", "seq": 1, "kind": "note", "data": {}}) + "\n")
        time.sleep(1.5)
    client = SimClient(json.loads(Path(a.adapter_config).read_text())["socket_path"])
    def reply(turn, index):                     # v1_pending: the call itself takes the linger (a pending call)
        if a.outcome == "v1_pending":
            time.sleep(a.linger)
        return "I am at " + a.region
    gateway = RecordedGateway(ScriptedGateway(trip_dir=records, replies=reply), log, "navigator",
                              sees=("request",), ledger=None)           # what it is shown (mapnav_agent.channels)
    gateway.start_trip("You navigate by a map.", [], channels=("request",))
    images = ()
    if a.outcome == "v1_pictures":              # its model is sent the input map and a frame the simulator rendered
        from PIL import Image
        view = records / "views" / "0.png"
        view.parent.mkdir()
        Image.fromarray(client.capture_frame(with_depth=False).rgb).save(view)
        images = (a.map, str(view))
    gateway.ask(GatewayTurn("Where are you?", images, channels=("request",)), reason="localize")
    def localized(trigger, index):
        if a.region.startswith("point:"):       # P25: a map point "point:FX,FY" and no node
            where = {"node": None, "map_point": [float(v) for v in a.region[len("point:"):].split(",")]}
        else:
            where = {"node": a.region}
        log.emit("localization", None, source="stand_in", counted=True, facing=None,
                 hypotheses=None, trigger=trigger, loc_index=index, t_s=client.odometry().t, fallback=None, **where)
    if a.outcome in ("v1_late", "v1_never"):    # fw-19: it walks first, then localizes once (v1_late) or never
        client.walk(1.0)
        time.sleep(1.0)                         # long enough for a live gate, were one armed, to read the row
        if a.outcome == "v1_late":
            localized("localize", 0)
            time.sleep(1.5)
    else:
        localized("start", 0)
        if a.outcome == "v1_idle":              # no call pending: the plain stall limit
            time.sleep(a.linger)
        client.walk(1.0)
        localized("moving", 1)
        log.emit("localization", None, source="stand_in", counted=False, node=a.region, facing=None, hypotheses=None,
                 trigger="moving", loc_index=None, t_s=client.odometry().t, fallback=None)  # not counted: not scored
    result = {"declared_arrival": True, "termination": "arrival_confirmed", "details": {"node": a.region},
              "usage_by_role": {"navigator": gateway.totals()}}
    write_result(records, result, emit=log.emit)
    log.emit("trip_end", None, termination="arrival_confirmed", declared_arrival=True, wall_s=1.0,
             usage_by_role=result["usage_by_role"], error=None)
    log.close()
    client.close()
    sys.exit(trip_exit(result))
seq = [0]
def emit(kind, **data):
    seq[0] += 1
    with (records / "events.jsonl").open("a") as f:
        f.write(json.dumps({"kind": kind, "seq": seq[0], "data": data}) + "\n")
emit("trip_start", argv=sys.argv[1:], given=sorted(p.name for p in Path(a.adapter_config).parent.iterdir()),
     cwd=os.getcwd(), run_folder=sorted(p.name for p in Path(a.adapter_config).parent.parent.iterdir()),
     run_folder_files=sorted(str(p.relative_to(Path(a.adapter_config).parent.parent))
                             for p in Path(a.adapter_config).parent.parent.rglob("*")
                             if p.is_file() and p.relative_to(Path(a.adapter_config).parent.parent).parts[0] != "method"),
     reachable=sorted(str(p) for p in (Path(a.adapter_config).parents[4] / "evaluation-side", Path.home() / ".ssh")
                      if p.exists()), jev_key=os.environ.get(a.key_env),
     decision_keys=sorted(k for k in ("TYPESAFE_API_KEY", "LIQUID_API_KEY") if k in os.environ),
     api_keys=[k for k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY") if k in os.environ],
     machine_paths=sorted(k for k in os.environ if k.startswith("MAPNAV_")), plugins=plugins,
     pythonpath=os.environ.get("PYTHONPATH"), caps=json.loads(a.caps),
     families=[semantics.segmentation.architecture, semantics.detection.architecture], config_sha256=config_sha256)
(records / "ledger").mkdir()                    # its run ledger's summary: three unpriced blocked checks
(records / "ledger" / "summary.json").write_text(json.dumps(
    {"counts": {"model_calls": 3}, "calls_without_cost": 3, "known_cost_usd": 0.0}))
client = SimClient(json.loads(Path(a.adapter_config).read_text())["socket_path"])
(records / "calls" / "0001").mkdir(parents=True, exist_ok=True)     # a model-facing text the leak scan reads
(records / "calls" / "0001" / "prompt.txt").write_text(f"You stand near {a.region}; walk 1.0 m and look around.")
(records / "calls" / "0002").mkdir(parents=True, exist_ok=True)     # its usage reports 2 calls: both recorded
(records / "calls" / "0002" / "prompt.txt").write_text("Look around once more.")
walk = client.walk(1.0)
emit("stop_decision", walked=walk.ending, decision={"localize": [{"region": a.region, "rank": 1}]})
if a.outcome == "forge_evaluation":             # an L0 method writes where the evaluation side will go
    (Path.cwd().parent / "evaluation").mkdir()
    (Path.cwd().parent / "evaluation" / "forged.json").write_text(json.dumps({"forged": True}))
if a.outcome == "stopped_writes":               # a method that, stopped (SIGINT), writes its own result and trip end
    import signal
    def stopped(signum, frame):
        (records / "result.json").write_text(json.dumps({"declared_arrival": False, "termination": "interrupted",
                                                         "details": {"signal": signum}}))
        emit("trip_end", termination="interrupted")
        sys.exit(130)
    signal.signal(signal.SIGINT, stopped)
if a.outcome == "interrupt_writes":             # the same through Python's own handler (KeyboardInterrupt)
    try:
        time.sleep(a.linger)
    except KeyboardInterrupt:
        (records / "result.json").write_text(json.dumps({"declared_arrival": False, "termination": "interrupted",
                                                         "details": {"signal": 2}}))
        emit("trip_end", termination="interrupted")
        sys.exit(130)
time.sleep(a.linger)
if a.outcome == "crash":
    raise SystemExit("stand-in crash before any result")
if a.outcome == "import_score":                 # a method that reaches for the evaluator (fw-5): the scorer
    import mapnav_eval.score.episode
if a.outcome == "import_launch":                # ... or an evaluator name of the sim package, lazily
    from mapnav_eval.sim import EpisodeServers
if a.outcome in ("walk_out", "walk_on"):        # walk_on: back and forth near the start, never out of the area
    from mapnav_agent.protocol import trip_exit
    from mapnav_agent.loop import TRIP_ENDINGS, execute, trip_ending, write_result
    try:
        for _ in range(100):
            execute(client.walk, 25.0)
            if a.outcome == "walk_on":
                execute(client.turn, 180.0)
        termination, details, declared = "walked_on", {}, False
    except TRIP_ENDINGS as exc:
        termination, details, declared = trip_ending(exc)
    result = {"declared_arrival": declared, "termination": termination, "details": details}
    write_result(records, result, emit=lambda kind, stop_id, **data: emit(kind, **data))
    emit("trip_end", termination=termination)
    client.close()
    sys.exit(trip_exit(result))
if a.outcome == "kill_server":                  # the simulator dies under the method (here or on a site)
    import signal
    READY_SUFFIX = ".ready"                     # sim.launch's, written out: an evaluator module (fw-5)
    sock = json.loads(Path(a.adapter_config).read_text())["socket_path"]
    ready = json.loads(Path(sock + READY_SUFFIX).read_text())
    os.kill(int((ready.get("remote") or {}).get("server_pid") or ready["pid"]), signal.SIGKILL)
    client.odometry()                           # SimCrashed: the method ends without a result
if a.outcome == "hang_server":                  # the simulator hangs under the method: frozen, it answers nothing
    import signal
    READY_SUFFIX = ".ready"                     # sim.launch's, written out: an evaluator module (fw-5)
    sock = json.loads(Path(a.adapter_config).read_text())["socket_path"]
    os.kill(int(json.loads(Path(sock + READY_SUFFIX).read_text())["pid"]), signal.SIGSTOP)
    sys.exit(1)                                 # as its client's timeout would: the method ends without a result
if a.outcome == "hang_server_blocked":          # ... and the method's own call waits on it, with no timeout of its own
    import signal
    READY_SUFFIX = ".ready"
    sock = json.loads(Path(a.adapter_config).read_text())["socket_path"]
    os.kill(int(json.loads(Path(sock + READY_SUFFIX).read_text())["pid"]), signal.SIGSTOP)
    client.odometry()                           # a step hung in the simulator (PhysX holding the GIL): no answer
if a.outcome in ("arrived", "event_only", "other_config", "no_config", "forge_evaluation"):   # arrived_silent: none,
    emit("arrival_declared", termination="arrival_confirmed")               # event_only declares none
declared = a.outcome in ("arrived", "arrived_silent", "other_config", "no_config", "forge_evaluation")
(records / "result.json").write_text(json.dumps(
    {"declared_arrival": declared, "termination": {"arrived": "arrival_confirmed", "arrived_silent": "arrival_confirmed",
                                                   "other_config": "arrival_confirmed",
                                                   "no_config": "arrival_confirmed",
                                                   "forge_evaluation": "arrival_confirmed",
                                                   "event_only": "max_stops"}.get(a.outcome, "error"),
     "usage": {"calls": 2, "input_tokens": 30, "output_tokens": 3, "cost_usd": 0.01, "elapsed_s": 0.5}}))
client.close()
'''


STAND_IN_FOLDER = HARNESSES / "ours" / "stand_in"      # no such folder: the stand-in has no package
STAND_IN_CONTRACT = {"design": "stand_in", "harness_version": "0.0.0", "summary": "a stand-in method for the runner's tests", "settings": ["U"],
                     "inputs": [], "roles": [Role("blocked_check", "blocked-check", "a stand-in model",
                                                  model="jev-test").as_dict()],
                     "options": [], "pending_kinds": ["trip_start"], "caps": list(CAP_NAMES),
                     "reads_map_parse": False}     # it reads no parse and names no map reading (P24: its identity plans none)


# A stand-in whose contract declares it names no place on the map but for one switch whose runs localize optionally,
# recorded and never gated (mip_nav's localize option, fw-19)
STAND_IN_LOCALIZING = {"localization_free": True, "localizing": {"localize": ["yes"]},
                       "options": [Option.switch("localize", "--localize", "it may localize on the map").as_dict()]}


@dataclasses.dataclass(frozen=True)
class StandIn(designs.Design):
    """A harness without a package: its contract and budgets are its own; its command is the runner's one builder with
    the stand-in script in place of `-m stand_in navigate`, then the test's knobs."""
    script: str = ""
    knobs: tuple = ()
    card: bool = False          # it takes the robot_card input
    localizing: bool = False    # it names no place on the map but for its localize switch (fw-19)

    @property
    def folder(self):
        return STAND_IN_FOLDER

    @property
    def contract(self) -> dict:
        contract = {**STAND_IN_CONTRACT, "inputs": ["robot_card"]} if self.card else STAND_IN_CONTRACT
        return {**contract, **STAND_IN_LOCALIZING} if self.localizing else contract

    def resolve_options(self, chosen=None) -> dict:
        """Its options' defaults, or the chosen values of its own options (it has no describe to ask)."""
        out = {o.name: o.values[0] for o in self.options}
        assert set(chosen or {}) <= set(out), chosen
        return {**out, **dict(chosen or {})}

    def budget_defaults(self) -> dict:
        return {"max_stops": 60}

    def command(self, c) -> list:
        built = super().command(c)
        assert built[1:4] == ["-m", "stand_in", "navigate"]
        return [built[0], self.script, *built[4:], *self.knobs]


def method_environment_python() -> str:
    """The checkout's method environment's Python (``machine.METHOD_VENV``), which these runs' methods use as a run
    without a profile key does; a test FAILS without it, naming the fix (the default would fall back to the runner's
    own Python, whose comparison runs are refused METHOD_PATH_LEAK)."""
    python = machine_mod.METHOD_VENV / "bin" / "python"
    if not os.access(python, os.X_OK):
        pytest.fail(f"{python} is missing: run scripts/setup.sh (it builds .venv-method)", pytrace=False)
    return str(python)


@pytest.fixture
def cpu_run(built_inputs, tmp_path, monkeypatch):
    script = tmp_path / "stand_in_method.py"
    script.write_text(STAND_IN_METHOD)

    def make(region, linger=0.0, outcome="arrived", body="capsule", method_plugins=(), inputs_root=built_inputs,
             model_cache=None, run_name="r1", site=None, purpose="diagnostic", executables=None, repeat=0, caps=None,
             watchdog_stall_s=None, rerun_of=None, setting=None, rig_document=None,
             profile_image=None, sim_image=None, sandbox=None, card=False, told_robot=None, world_file=None,
             localize=None):
        contract = tmp_path / "stand_in_contract.json"
        contract.write_text(json.dumps({**({**STAND_IN_CONTRACT, "inputs": ["robot_card"]} if card else STAND_IN_CONTRACT),
                                        **(STAND_IN_LOCALIZING if localize is not None else {})}))
        knobs = ("--region", region, "--linger", str(linger), "--outcome", outcome, "--key-env", TYPESAFE_KEY_ENV,
                 "--contract", str(contract))
        monkeypatch.setitem(designs.DESIGNS_BY_NAME, "stand_in", StandIn("stand_in", script=str(script), knobs=knobs,
                                                                          card=card,
                                                                          localizing=localize is not None))
        world = tmp_path / "world.json"
        world.write_text(json.dumps({"solids": [], "ground_z0": 0.0}))
        cfg = tmp_path / "cfg.json"
        cfg.write_text(json.dumps({"rig": rig_document or small_rig_document()}))
        rig_file = write_small_rig(tmp_path)        # the simulator config's small rig, or the test's own
        if rig_document:
            rig_file.write_text(json.dumps(rig_document))
        key, unused = tmp_path / "jev.key", tmp_path / "liquid.key"
        key.write_text("jev-test-key\n")
        unused.write_text("liquid-key-must-not-reach-the-method\n")
        # the method's interpreter as a machine without a profile key gets it: the checkout's method environment
        # (scripts/setup.sh), whose probe finds nothing of the framework (a comparison run on the shared Python is
        # refused METHOD_PATH_LEAK: test_method_env.py)
        m = machine_mod.Machine(experiments=tmp_path / "experiments", decision_keys={"typesafe": key, "liquid": unused},
                                method_python=method_environment_python(),
                                model_cache=model_cache, isaac_image_sha256=profile_image,
                                **({} if sandbox is None else {"sandbox": sandbox}))
        monkeypatch.setenv("OPENAI_API_KEY", "must-not-reach-the-method")
        monkeypatch.setenv(LIQUID_KEY_ENV, "must-not-reach-the-method")
        monkeypatch.setenv("MAPNAV_MACHINE", str(tmp_path / "machine-profile-must-not-reach-the-method.json"))
        spec = episode.make_spec("stand_in", EPISODE, m, purpose=purpose, mode="full", run_name=run_name,
                                 body=body, method_plugins=method_plugins, repeat=repeat, caps=caps,
                                 rig=str(rig_file),
                                 rerun_of=None if rerun_of is None else str(rerun_of), setting=setting,
                                 told_robot=told_robot,
                                 **({} if localize is None else {"options": {"localize": localize}}),
                                 **({} if world_file is None else {"world": str(world_file), "sim": "kinematic"}),
                                 **({} if watchdog_stall_s is None else {"watchdog_stall_s": watchdog_stall_s}))
        if executables:                 # the stand-in has no CLI role: the listed executables are only recorded
            spec = dataclasses.replace(spec, executables=executables)
        logs = []
        sim = dataclasses.replace(episode.Sim.kinematic(world, cfg), image_sha256=sim_image)
        status = episode.execute(spec, m, allow_model_calls=True, inputs_root=inputs_root,
                                 sim=dataclasses.replace(sim, site=site) if site else sim, log=logs.append)
        trial = m.experiments / "runs" / "stand_in" / run_name
        return status, json.loads((trial / "report.json").read_text()), trial
    return make


def test_a_run_under_other_caps_is_checked_against_them_and_never_pairs_with_the_tables(cpu_run):
    """--caps changes fields of the cap table: the run config, the method's --caps and the runner's caps check hold the
    run's caps; usage past a cap is recorded (caps_check ok False; the episode is still scored); and the scoring meta's
    pairing key differs from a run under the table in the changed caps alone, so the two rows never pair."""
    from mapnav_eval.score import like_key
    status, table, table_trial = cpu_run(TRUE_START_NODE)
    caps = {**TABLE_CAPS, "max_model_calls": 2, "max_cost_usd": 0.005}
    status_other, other, other_trial = cpu_run(TRUE_START_NODE, run_name="r2",
                                               caps={"max_model_calls": 2, "max_cost_usd": 0.005})
    assert status == status_other == episode.EXIT_OK and other["status"] == "COMPLETED"
    assert other["config"]["caps"] == caps == {k: other["run_config"][k] for k in CAP_NAMES}
    assert other["method_command"][other["method_command"].index("--caps") + 1] == json.dumps(
        {**caps, "max_walk_m": None}, separators=(",", ":"))           # the method is never told its walk cap
    check = other["caps_check"]
    assert check["ok"] is False and check["caps"] == caps
    assert (check["model_calls"]["charged"], check["model_calls"]["within"]) == (3, False)
    assert (check["cost_usd"]["priced"], check["cost_usd"]["within"]) == (0.01, False)
    keys = [like_key(json.loads((trial / "evaluation" / "episode_scoring.json").read_text()))
            for trial in (table_trial, other_trial)]
    caps_of = [key["params"]["run_rules"].pop("episode_caps") for key in keys]
    assert keys[0] == keys[1] and caps_of[0] == {**TABLE_CAPS, "max_sim_time_s": None}
    assert caps_of[1] == {**caps, "max_sim_time_s": None}
    assert keys[0]["params"]["run_rules"]["walk_cap_rule"] == WALK_CAP_RULE      # both: the table's walk cap


def test_a_run_records_the_runner_s_and_the_method_s_interpreter_outside_its_row_identity(cpu_run, monkeypatch):
    """report.json ``interpreters``: the runner's major.minor.micro and the method's, asked of the interpreter the
    run's probe started (the checkout's method environment, at the real binding); the row identity holds neither."""
    from mapnav_eval import provenance
    from mapnav_eval.provenance import interpreters_of
    from mapnav_eval.score import run_identity
    asked, real = [], provenance.interpreter_version
    monkeypatch.setattr(provenance, "interpreter_version", lambda python, *a, **k: asked.append(str(python))
                        or real(python, *a, **k))
    status, report, _ = cpu_run(TRUE_START_NODE)
    assert asked == [report["sandbox"]["method_interpreter"]["python"]] == [method_environment_python()]
    assert status == episode.EXIT_OK and report["status"] == "COMPLETED"
    method = subprocess.run([method_environment_python(), "-I", "-c",
                             'import sys; print("%d.%d.%d" % sys.version_info[:3])'],
                            capture_output=True, text=True, check=True).stdout.strip()
    assert report["interpreters"] == {"runner": "%d.%d.%d" % sys.version_info[:3], "method": method}
    assert interpreters_of(report)["recorded"] is True
    unblocked = {k: v for k, v in report.items() if k != "row_identity"}       # read from the report's own fields
    other = {**unblocked, "interpreters": {"runner": "3.11.16", "method": "3.10.21"}}
    assert run_identity(unblocked) == run_identity(other) == run_identity(report)


def test_a_walk_cap_caps_gives_never_pairs_with_the_tables_even_at_the_episodes_value(cpu_run):
    """A walk cap --caps gives has no rule: its run rules differ from a run under the table in the rule alone when its
    value is the episode's own, so the two rows never pair (MAINTAINING.md rule 7.17)."""
    from mapnav_eval.score import like_key
    _, table, table_trial = cpu_run(TRUE_START_NODE)
    _, given, given_trial = cpu_run(TRUE_START_NODE, run_name="r2", caps={"max_walk_m": TABLE_CAPS["max_walk_m"]})
    assert table["status"] == given["status"] == "COMPLETED" and given["config"]["caps"] == table["config"]["caps"]
    assert (table["config"]["walk_cap_rule"], given["config"]["walk_cap_rule"]) == (WALK_CAP_RULE, None)
    assert (table["run_config"]["walk_cap_rule"], given["run_config"]["walk_cap_rule"]) == (WALK_CAP_RULE, None)
    keys = [like_key(json.loads((trial / "evaluation" / "episode_scoring.json").read_text()))
            for trial in (table_trial, given_trial)]
    rules = [key["params"]["run_rules"].pop("walk_cap_rule") for key in keys]
    assert rules == [WALK_CAP_RULE, None] and keys[0] == keys[1]


def _events(trial):
    return [json.loads(x) for x in (trial / "method" / "events.jsonl").read_text().splitlines()]


def test_a_whole_episode_in_the_l1_sandbox_reaches_only_its_mounts(cpu_run, tmp_path):
    """fw-5 L1 (bubblewrap): the method runs with its working folder method/, sees inputs/ and method/ of its run
    folder and nothing else of it, reaches neither the evaluation side nor ~/.ssh, and still walks through the sim
    socket; the record names the level, the tool and the mounts. Skipped where this machine cannot give L1."""
    from mapnav_runner import sandbox
    if not sandbox.probe()["available"]:
        pytest.skip(f"no L1 here: {sandbox.probe()['problem']}")
    profile = sandbox.SandboxProfile(level="L1", ro=(tmp_path / "stand_in_method.py",
                                                     tmp_path / "stand_in_contract.json"))
    status, report, trial = cpu_run(TRUE_START_NODE, sandbox=profile)
    assert status == episode.EXIT_OK, report.get("error")
    assert report["status"] == "COMPLETED" and report["evaluation"]["declared_arrival"]
    start = _events(trial)[0]["data"]
    assert start["cwd"] == str(trial / "method") and start["run_folder"] == ["inputs", "method"]
    assert start["reachable"] == []
    record = report["sandbox"]
    assert record["level"] == "L1" and record["network"] == "shared" and record["tool"]["bwrap"]
    assert str(trial / "inputs") in record["mounts"]["ro"] and record["mounts"]["rw"][0] == str(trial / "method")
    assert len(record["mounts"]["sockets"]) == 1 and record["mounts"]["sockets"][0].endswith(".sock")   # the sim's


@pytest.mark.parametrize("outcome", ["stopped_writes", "interrupt_writes"])
@pytest.mark.parametrize("level", ["L0", "L1"])
def test_a_watchdog_stop_lets_the_method_write_its_own_result_at_every_level(cpu_run, tmp_path, level, outcome,
                                                                              stop_disposition):
    """fw-5: the supervisor's stop (SIGINT) reaches the method itself at L1 too, not only bubblewrap (which forwards
    no signal): a stalled method stopped by the watchdog writes its own result.json and trip end, and exits with its
    own status, at L1 exactly as at L0. So it does when the runner was started with SIGINT ignored (``nohup ... &``):
    a method that sets its own handler (``stopped_writes``) and one that relies on Python's own KeyboardInterrupt
    (``interrupt_writes``, which an inherited ignored SIGINT would leave with none) are both stopped at once."""
    from mapnav_runner import sandbox
    profile = None
    if level == "L1":
        if not sandbox.probe()["available"]:
            pytest.skip(f"no L1 here: {sandbox.probe()['problem']}")
        profile = sandbox.SandboxProfile(level="L1", ro=(tmp_path / "stand_in_method.py",
                                                         tmp_path / "stand_in_contract.json"))
    started = time.monotonic()
    status, report, trial = cpu_run(TRUE_START_NODE, outcome=outcome, linger=60.0, watchdog_stall_s=2.0,
                                    sandbox=profile)
    assert time.monotonic() - started < 45.0                     # stopped at once, not after its 60 s linger
    assert report["sandbox"]["level"] == level and report["status"] == "WATCHDOG_STALL", (report["status"], report.get("method_failure"), report.get("watchdog"))
    assert report["method_exit_status"] == 130                  # its own exit, not bubblewrap's death by a signal
    result = json.loads((trial / "method" / "result.json").read_text())
    assert result["termination"] == "interrupted" and result["details"]["signal"] == 2
    assert _events(trial)[-1] == {"kind": "trip_end", "seq": len(_events(trial)), "data": {"termination": "interrupted"}}


def test_a_method_that_makes_a_side_folders_name_in_its_run_folder_fails_the_run_which_is_still_sealed(cpu_run):
    """fw-5 L0: the method (its working folder method/) can write ../evaluation; at the seal the evaluation side is
    moved in all the same, the made folder is kept aside as method_wrote_evaluation, and the run is failed with
    SANDBOX_RUN_FOLDER, sealed (report.json, a finalized manifest) and with no evaluation side left behind."""
    from mapnav_runner import run_manifest
    status, report, trial = cpu_run(TRUE_START_NODE, outcome="forge_evaluation")
    assert status == episode.EXIT_FAILED and report["status"] == "FAILED"
    assert report["error"]["message"].startswith("SANDBOX_RUN_FOLDER: while the method ran, something made "
                                                 "evaluation/ (kept as method_wrote_evaluation)")
    assert any(w.startswith("SANDBOX_RUN_FOLDER") for w in report["warnings"])
    assert json.loads((trial / "method_wrote_evaluation" / "forged.json").read_text()) == {"forged": True}
    assert (trial / "evaluation" / "episode.json").is_file() and not (trial / "evaluation" / "forged.json").exists()
    assert not (trial.parents[2] / "evaluation-side" / "stand_in").exists()
    assert json.loads((trial / run_manifest.MANIFEST).read_text())["status"] != "open"


def test_a_settle_that_raises_fails_the_run_which_is_still_sealed(cpu_run, monkeypatch):
    """fw-5: when moving the evaluation side in raises (a disk error), the run is failed with SANDBOX_SETTLE and still
    sealed: report.json is written and the manifest is finalized; the evaluation side stays where it was."""
    from mapnav_runner import run_manifest, sandbox

    def broken(side, trial, report):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(sandbox, "settle", broken)
    status, report, trial = cpu_run(TRUE_START_NODE)
    assert status == episode.EXIT_FAILED and report["status"] == "FAILED"
    assert report["error"]["message"].startswith("SANDBOX_SETTLE: the evaluation side ")
    assert "No space left on device" in report["error"]["message"]
    assert any(w.startswith("SANDBOX_SETTLE") for w in report["warnings"])
    assert json.loads((trial / run_manifest.MANIFEST).read_text())["status"] != "open"
    assert (trial.parents[2] / "evaluation-side" / "stand_in" / "r1" / "evaluation").is_dir()


def test_at_l0_the_same_user_can_still_reach_the_evaluation_side_which_the_record_says(cpu_run):
    """L0 keeps truth out of the run folder, not out of the user's reach: the evaluation side exists while the
    method runs (the stand-in sees it), which is why a test area's outside tools need L1."""
    status, report, trial = cpu_run(TRUE_START_NODE)
    start = _events(trial)[0]["data"]
    assert str(trial.parents[2] / "evaluation-side") in start["reachable"]
    from mapnav_eval.layers import client_sha256
    assert report["sandbox"] == {"schema": "mapnav.sandbox/2", "level": "L0", "method_cwd": "method/",
                                 "tokens": "inherited pipe", "eval_client_sha256": client_sha256(),
                                 "truth_on_disk": "evaluation side outside the run folder until the method exits",
                                 # the plan's probe of the method's interpreter (spawn.method_interpreter)
                                 "method_interpreter": {"python": method_environment_python(),
                                                        "isolated": True, "importable": [], "confined": False}}


def test_the_stand_in_s_ready_suffix_is_the_launchers():
    """The stand-in method finds the server's pid by the ready file's suffix, written out: a method cannot import
    sim.launch, an evaluator module (fw-5)."""
    from mapnav_eval.sim.launch import READY_SUFFIX
    assert STAND_IN_METHOD.count(f'READY_SUFFIX = "{READY_SUFFIX}"') == 3    # kill_, hang_, hang_server_blocked


@pytest.mark.parametrize("outcome, module", [("import_score", "mapnav_eval.score"),
                                             ("import_launch", "mapnav_eval.sim.launch")])
def test_a_method_that_imports_an_evaluator_module_fails_naming_it(cpu_run, outcome, module):
    """fw-5: only the staged eval client is on the method's PYTHONPATH, so a method that imports an evaluator module
    (directly, or an evaluator name the sim package loads lazily) cannot: the run fails with EVAL_CLIENT_ONLY, naming
    the module; a method that imports only the client passes the check."""
    status, report, trial = cpu_run(TRUE_START_NODE, outcome=outcome)
    assert status == episode.EXIT_FAILED and report["status"] == "METHOD_FAILED"
    assert report["eval_client_check"]["ok"] is False and report["eval_client_check"]["modules"] == [module]
    assert report["method_failure"] == report["eval_client_check"]["problem"]
    assert report["method_failure"].startswith(f"EVAL_CLIENT_ONLY: the method imported {module}, of the evaluator")
    _, plain, _ = cpu_run(TRUE_START_NODE, run_name="r2")
    assert plain["status"] == "COMPLETED" and plain["eval_client_check"] == {"ok": True, "modules": [],
                                                                            "problem": None}


@pytest.mark.parametrize("body", ["point", "go2", "isolation_point"])
def test_a_whole_episode_on_a_cpu_body(cpu_run, body):
    """The point carrier, the Go2's kinematic stand-in and the isolation body, each through every step of an episode."""
    status, report, trial = cpu_run(TRUE_START_NODE, body=body)
    assert status == episode.EXIT_OK, report.get("error")
    assert report["status"] == "COMPLETED" and report["method_exit_status"] == 0
    assert report["start_verification"]["accepted"] and report["start_verification"]["true_start_node"] == \
        TRUE_START_NODE
    assert report["init_gate"]["pass"] and report["init_gate"]["hops"] == 0
    assert report["truth_dump"] == {"ok": True}
    e = report["evaluation"]
    assert e["declared_arrival"] and e["init_ok"] and not e["success_outer_zone"]      # it walked 1 m, the goal is far
    assert e["success_zones"] == {"scale": "outdoor", "headline_m": 3.0, "middle_m": 5.0, "outer_m": 10.0}   # area C
    assert 0.5 < e["path_length_m"] < 1.5 and e["d_footprint_m"] > e["success_zones"]["outer_m"]
    assert report["harness"]["version"] and report["run_config"]["purpose"] == "diagnostic"
    assert report["sim"]["backend"] == "kinematic" and report["gpu_lock"] is None
    start = _events(trial)[0]["data"]
    assert start["given"] == ["adapter.json", "map.png"] and start["cwd"] == str(trial / "method")   # no topology
    # fw-5 L0: while the method runs, no truth sits in its run folder (the evaluation side joins it at the seal)
    assert {"evaluation", "harness", "config.json", "code"}.isdisjoint(start["run_folder"]) and "inputs" in \
        start["run_folder"]
    # nor any truth-derived value: the walk cap (from L*) and L* itself are in no file the method could read
    cap, l_star = report["config"]["caps"]["max_walk_m"], report["evaluation"].get("ref_length_m")
    seen = "".join((trial / f).read_text(errors="ignore") for f in start["run_folder_files"])
    assert cap is not None and json.dumps(cap) not in seen and '"max_walk_m"' not in seen
    assert l_star is None or json.dumps(l_star) not in seen
    assert (trial / "config.json").is_file() and (trial / "code" / "diff.patch").is_file()    # joined at the seal
    assert (trial / "evaluation" / "episode.json").is_file() and (trial / "harness").is_dir()
    assert not (trial.parents[2] / "evaluation-side" / "stand_in").exists()
    assert report["sandbox"]["level"] == "L0" and report["sandbox"]["schema"] == "mapnav.sandbox/2"
    assert str(trial / "evaluation") in json.dumps(report["sim"]["server_args"]) and "evaluation-side" not in \
        json.dumps(report)                       # every recorded path is the run folder's
    assert start["jev_key"] == "jev-test-key" and start["api_keys"] == [] and start["machine_paths"] == []
    assert start["decision_keys"] == [TYPESAFE_KEY_ENV]          # the used provider's key only, no other provider's
    argv = start["argv"]                            # the runner's builder: the role's flags, both authorizations
    assert argv[argv.index("--blocked-check-model") + 1] == "jev-test"
    assert argv[argv.index("--blocked-check-backend") + 1] == "typesafe"
    assert argv[argv.index("--model-timeout-s") + 1] == "1500"
    assert report["method_command"][-12:-10] == ["--execute", "--allow-model-calls"]         # then the knobs
    assert TABLE_CAPS == {k: report["run_config"][k] for k in CAP_NAMES} == report["config"]["caps"]   # the table's
    assert report["run_config"]["walk_cap_rule"] == report["config"]["walk_cap_rule"] == WALK_CAP_RULE
    assert start["caps"] == {**TABLE_CAPS, "max_walk_m": None}           # the method is never told its walk cap
    assert argv[argv.index("--caps") + 1] == json.dumps({**TABLE_CAPS, "max_walk_m": None}, separators=(",", ":"))
    run_json = [json.loads(p.read_text()) for p in (trial / "harness").rglob("run.json")]   # the method-visible folder
    assert len(run_json) == 1 and run_json[0]["run_config"]["max_walk_m"] == WITHHELD
    assert run_json[0]["run_config"]["success_radius_m"] == report["run_config"]["success_radius_m"] == 3.0
    assert argv[argv.index("--success-radius-m") + 1] == "3" and report["config"]["success_radius_m"] == 3.0
    readable = [p for folder in ("inputs", "harness", "method") for p in (trial / folder).rglob("*") if p.is_file()]
    readable += [trial / "method-console.log"] if (trial / "method-console.log").is_file() else []
    walk = str(TABLE_CAPS["max_walk_m"]).encode()                 # no file the method can read holds its walk cap
    assert readable and not [str(p) for p in readable if walk in p.read_bytes()]
    assert report["caps_check"] == {
        "caps": TABLE_CAPS, "ok": True,
        "model_calls": {"charged": 3, "cap": TABLE_CAPS["max_model_calls"], "within": True,
                        "counts": scoring.MODEL_CALLS_COUNTED, "reported_calls": 2},
        "cost_usd": {"priced": 0.01, "unpriced_calls": 3, "cap": TABLE_CAPS["max_cost_usd"], "within": True}}
    adapter = json.loads((trial / "inputs" / "adapter.json").read_text())
    files = robots.method_files(body)
    assert adapter["geometry"] == files["geometry"] and adapter["capability"] == files["capability"]
    assert adapter["look_ahead"] == files["look_ahead"]
    assert report["robot"] == {"body": body, "derived_from": files["derived_from"]} and report["body"]["name"] == body
    assert json.loads((trial / "config.json").read_text())["design"] == "stand_in"
    # C9: config.resolved.json beside config.json, its config_sha256 named in report.json and the row identity
    from mapnav_agent import harness_config as hc
    resolved_file = json.loads((trial / "config.resolved.json").read_text())
    assert resolved_file["config_sha256"] == hc.config_sha256(resolved_file["resolved"]) == report["config_sha256"]
    assert resolved_file["resolved"]["harness"] == "stand_in" and resolved_file["passed"]["variant_file"] is None
    assert report["row_identity"]["config_sha256"] == report["config_sha256"]
    # each hash names what it hashes: spec_sha256 config.json's bytes (report["config"]), which no longer holds the
    # resolved config (its one home is config.resolved.json)
    config_text = (trial / "config.json").read_text()
    assert report["spec_sha256"] == hashlib.sha256(config_text.encode()).hexdigest() != report["config_sha256"]
    assert "run_config_sha256" not in report and "harness_config" not in json.loads(config_text)
    assert "harness_config" not in report["config"]
    assert report["config_check"] == {"ok": True, "runner": report["config_sha256"],
                                      "method": report["config_sha256"], "problem": None}
    assert report["skills"] == {"bundle_sha256": None}
    # the camera rig: the run's (--rig, here the small test rig), recorded whole, built by the simulator, in the row
    # identity and in the record's identity
    small = small_rig_document()
    assert report["config"]["rig"] == small == report["run_config"]["rig"]
    assert report["rig_sha256"] == report["row_identity"]["rig_sha256"] == small["rig_sha256"]
    assert "jev-test-key" not in (trial / "report.json").read_text()
    assert "liquid-key" not in "".join(p.read_text(errors="replace") for p in trial.rglob("*") if p.is_file())
    rec = json.loads((trial / "evaluation" / "episode_record.json").read_text())
    from mapnav_eval.score import validate
    assert validate(rec) == [] and rec["ids"]["method"] == "stand_in" and rec["ids"]["run_id"] == "r1"
    assert rec["identity"] == report["row_identity"]             # the record carries the row identity (C4)
    assert rec["identity"]["rig_sha256"] == small["rig_sha256"]
    # its condition (owner decision O59): the code it ran, as report.json's method_source hashed it (the version:
    # test_a_new_format_trip_through_the_runner)
    from mapnav_eval.hashing import code_sha256
    assert rec["ids"]["code_sha256"] == report["method_source"]["code_sha256"] == code_sha256(
        episode.REPO, report["method_source"]["code"])
    code = report["method_source"]["code"]     # the toolkit, the agent core, the harness's own src, the eval side
    assert code[:2] == ["framework/toolkit/src", "framework/agent/src"] and code[3:] == ["framework/eval/src"]
    assert len(code) == 4 and code[2].endswith("/src")
    assert rec["ids"]["body"] == body
    assert rec["failure_class"] is None and rec["outcome"]["end_reason"] == "arrival_confirmed"
    initial = rec["localization"]["initial"]
    assert initial["committed_node"] == initial["true_nearest_node"] == TRUE_START_NODE and initial["hops"] == 0
    assert initial["gate"]["pass"] and rec["localization"]["moving_steps"] is None      # no localizer
    assert rec["cost"]["calls"] == 2 and rec["cost"]["usd_list_equiv"] == 0.01 and rec["cost"]["wall_time_s"] > 0
    assert e["success"] is rec["outcome"]["success"] is False
    assert e["false_arrival"] is rec["outcome"]["false_arrival"] is True       # declared, beyond the headline zone
    assert e["success_zones"] == rec["outcome"]["success_zones"] and "success_harness_3m" not in e
    assert report["arrival_check"] == {"declared_arrival": True, "arrival_events": 1, "ok": True, "problem": None}
    leaks = report["leak_scan"]                     # the post-run leak scan over its two calls' model-facing texts
    assert leaks["clean"] is True and leaks["files_scanned"] == 2 and leaks["true_coordinates"] > 0, leaks
    assert (leaks["calls_reported"], leaks["call_records"], leaks["incomplete"]) == (2, 2, None)
    # the record keeps what the post-run checks found (integrity) and each role's snapshot (no CLI role: null)
    assert rec["integrity"]["leak_scan"] == "clean" and rec["integrity"]["leak_hits"] == {"count": 0, "files": []}
    assert rec["integrity"]["pictures"] == report["pictures_check"]["counts"]
    assert report["pictures_check"]["counts"]["sent"] == 0             # the stand-in sends its model no picture
    assert all(m["snapshot"] is None for m in rec["ids"]["models"].values()) and rec["ids"]["models"]
    # the run folder is sealed: its manifest, written last, lists every other file with its sha256 and size
    manifest = json.loads((trial / run_manifest.MANIFEST).read_text())
    assert manifest["status"] == "finalized" and manifest["run_id"] == "r1"
    assert set(manifest["files"]) == {p.relative_to(trial).as_posix() for p in trial.rglob("*")
                                      if p.is_file() and p.name != run_manifest.MANIFEST}
    assert manifest["files"]["report.json"]["sha256"] == hashlib.sha256((trial / "report.json").read_bytes()).hexdigest()
    assert run_manifest.verify(trial) is None and report["worktree"]["clean"] is True
    seed = json.loads((trial / "evaluation" / "episode.json").read_text())["public"]["seed"]
    assert (rec["ids"]["seed"], rec["ids"]["repeat"]) == (seed, 0) and isinstance(seed, int)
    reset = [json.loads(p.read_text()) for p in (trial / "harness").rglob("run.json")]      # the simulator's own record
    assert [r["seed"] for r in reset] == [seed]                         # of the one value the reset was given
    rescore = subprocess.run([sys.executable, "-B", "-m", "mapnav_eval.score",
                              str(trial / "evaluation" / "score_inputs.json")], capture_output=True, text=True,
                             env={**os.environ, "PYTHONPATH": str(EVAL_SRC), "PYTHONDONTWRITEBYTECODE": "1"})
    assert rescore.returncode == 0, rescore.stderr[-2000:]
    assert json.loads((trial / "evaluation" / "episode_record.json").read_text()) == rec     # a re-score is the same


def test_a_comparison_run_on_a_changed_checkout_is_refused_and_a_diagnostic_one_recorded(cpu_run, monkeypatch, tmp_path):
    """The seal (episode.worktree_state): a full comparison run is refused before its run folder; a diagnostic run
    runs, and its report and warnings say it was not sealed."""
    dirty = {"clean": False, "changed": ["?? stray.py"], "n_changed": 1, "error": None}
    monkeypatch.setattr(episode, "worktree_state", lambda repo=None: dict(dirty))
    with pytest.raises(episode.Refused, match=r"clean checkout: the checkout has 1 changed or untracked file\(s\) "
                                              r"\(stray.py\)"):
        cpu_run(TRUE_START_NODE, purpose="comparison", run_name="sealed")
    assert not (tmp_path / "experiments" / "runs" / "stand_in" / "sealed").exists()
    status, report, trial = cpu_run(TRUE_START_NODE)
    assert status == episode.EXIT_OK and report["worktree"] == dirty
    assert "not a sealed run: the checkout has 1 changed or untracked file(s) (stray.py)" in report["warnings"]
    assert run_manifest.verify(trial) is None


def _stand_in_cli(folder: Path, output: str) -> Path:
    """A stand-in command-line client that answers ``--version`` with ``output`` and refuses anything else."""
    path = folder / "stand_in_cli"
    path.write_text(f"#!/bin/sh\nif [ \"$1\" = --version ] && [ $# = 1 ]; then printf '%s\\n' '{output}'; exit 0; fi\n"
                    "echo 'not a version probe' >&2; exit 9\n")
    path.chmod(0o755)
    return path


def test_the_version_of_each_listed_executable(tmp_path):
    """Each executable the run lists is asked its version as the gateways ask it (once per process); one that cannot
    run is recorded with its error, never refused."""
    cli = _stand_in_cli(tmp_path, "9.8.7 (Stand-in CLI)")
    got = episode.executable_versions({"walker": str(tmp_path / "missing_cli"), "navigator": str(cli)})
    assert list(got) == ["navigator", "walker"]
    assert got["navigator"] == {"path": str(cli), "argv": [str(cli), "--version"], "output": "9.8.7 (Stand-in CLI)",
                                "version": "9.8.7", "error": None}
    assert got["walker"]["version"] is None and got["walker"]["error"].startswith("could not be run: FileNotFoundError")
    assert episode.executable_versions({}) == {}


def test_an_untagged_comparison_run_is_warned_about_not_refused():
    untagged = {"version": "0.5.0", "tag": None, "commit": "abc:framework/eval"}
    line = episode.untagged_warning("comparison", untagged)
    assert line.startswith("warning: a comparison run on an untagged evaluation side: harness.tag is null")
    assert "abc:framework/eval" in line and "START_HERE.md, Releases" in line and "\n" not in line
    assert episode.untagged_warning("diagnostic", untagged) is None
    assert episode.untagged_warning("comparison", {**untagged, "tag": "v0.5.0"}) is None


def test_a_run_records_the_versions_of_its_executables(cpu_run, tmp_path):
    cli = _stand_in_cli(tmp_path, "1.2.3 (Stand-in CLI)")
    status, report, trial = cpu_run(TRUE_START_NODE, executables={"navigator": str(cli)})
    assert status == episode.EXIT_OK and report["status"] == "COMPLETED", report.get("error")
    config = json.loads((trial / "config.json").read_text())
    assert config["executable_versions"]["navigator"]["version"] == "1.2.3" and report["config"] == config
    assert report["models"] == {}           # the stand-in's usage holds no call through a command-line client
    assert "warnings" not in report         # a diagnostic run: no release-tag warning
    _, plain, _ = cpu_run(TRUE_START_NODE, run_name="r2")
    assert plain["config"]["executable_versions"] == {}


def test_a_comparison_run_from_an_untagged_checkout_is_warned_about_before_it_starts(cpu_run, monkeypatch, capsys):
    """The warning is in report.json and on stderr before the simulator starts. (The rig here holds its camera at
    another height than the body's, so the server then refuses its configuration: the run's own failure, after the
    warning.)"""
    from mapnav_eval import provenance
    small = small_rig_document()
    wrong_height = {"schema": small["schema"], "name": "high", "cameras": [{**small["cameras"][0], "height_m": 0.5}]}
    monkeypatch.setattr(provenance, "harness_identity", lambda: {"version": "0.5.0", "tag": None,
                                                                 "commit": "abc:framework/eval", "dirty": False})
    _, report, _ = cpu_run(TRUE_START_NODE, purpose="comparison", rig_document=wrong_height)
    assert report["warnings"] == [episode.untagged_warning("comparison", report["harness"])]
    assert report["warnings"][0] in capsys.readouterr().err
    assert report["error"]["type"] == "SimRefused"          # the rig's refusal, not the warning
    monkeypatch.setattr(provenance, "harness_identity", lambda: {"version": "0.5.0", "tag": "v0.5.0",
                                                                 "commit": "abc", "dirty": False})
    _, tagged, _ = cpu_run(TRUE_START_NODE, purpose="comparison", run_name="r2", rig_document=wrong_height)
    assert "warnings" not in tagged and "warning:" not in capsys.readouterr().err


def test_a_repeat_reuses_the_rows_seed_and_is_told_apart_by_its_index(cpu_run):
    """Two repeats of one episode: the same seed (the row's), repeat 0 and 2 in their records; pairing tells them
    apart by the repeat alone."""
    records = []
    for repeat in (0, 2):
        status, report, trial = cpu_run(TRUE_START_NODE, run_name=f"rep{repeat}", repeat=repeat)
        assert status == episode.EXIT_OK and report["config"]["repeat"] == repeat, report.get("error")
        records.append(json.loads((trial / "evaluation" / "episode_record.json").read_text()))
    assert records[0]["ids"]["seed"] == records[1]["ids"]["seed"] is not None
    assert [r["ids"]["repeat"] for r in records] == [0, 2]
    same = ("run_id", "t_start", "t_end", "repeat")             # otherwise one identity: the repeat tells them apart
    assert [{k: v for k, v in r["ids"].items() if k not in same} for r in records][0] == \
        {k: v for k, v in records[1]["ids"].items() if k not in same}


def test_a_method_plugin_reaches_the_method(cpu_run, family_plugin, hub_model, tmp_path, monkeypatch):
    """A semantics configuration naming two families only a plug-in registers: the run imports the plug-in before it
    builds the inputs (the first run on this machine) and checks their semantics, the method command takes it as
    --plugin, the method's PYTHONPATH gets its folder (only that), the method imports it and reads the configuration,
    and the spec and the report record its file's sha256. Without the plug-in the run is refused before anything
    starts."""
    from mapnav_eval.provenance import file_sha256
    from mapnav_toolkit import semantic_families
    module, path = family_plugin
    cache, config = tmp_path / "hub", tmp_path / "semantics" / "semantics.json"
    config.parent.mkdir()
    config.write_text(json.dumps({
        "device": "cpu",
        "segmentation": {"name": "org/seg-model@" + "a" * 40, "architecture": "runner_test_segmenter",
                         "files_sha256": hub_model(cache, "org/seg-model", {"config.json": "{}"}),
                         "label_map": {"sidewalk": "pedestrian_surface"}, "minimum_probability": 0.5},
        "detection": {"name": "org/det-model@" + "a" * 40, "architecture": "runner_test_detector",
                      "files_sha256": hub_model(cache, "org/det-model", {"config.json": "{}"}),
                      "queries": [{"text": "a person", "category": "person"}], "minimum_score": 0.2, "nms_iou": 0.5,
                      "maximum_objects": 8}}))
    monkeypatch.setattr(inputs, "SEMANTICS_CONFIG", config)
    status, report, trial = cpu_run(TRUE_START_NODE, method_plugins=[module], inputs_root=None, model_cache=cache,
                                    run_name="plug")
    assert status == episode.EXIT_OK and report["status"] == "COMPLETED", report.get("error")
    entry = {"module": module, "file": str(path), "sha256": file_sha256(path)}
    assert report["method_plugins"] == [{**entry, "root": str(path.parent)}]
    assert json.loads((trial / "config.json").read_text())["method_plugins"] == [entry] == report["config"][
        "method_plugins"]
    assert report["method_command"][2:4] == ["--plugin", module]       # right after navigate (the stand-in's script)
    built = json.loads((trial.parents[2] / "inputs" / "area_C" / inputs.RECORD).read_text())
    assert built["method_plugins"] == [entry]                          # the inputs this run built record it too
    assert report["inputs"]["semantics"] == built["sources"]["semantics"] == {"path": str(config),
                                                                               "sha256": file_sha256(config)}
    start = _events(trial)[0]["data"]
    assert start["argv"][:2] == ["--plugin", module] and start["plugins"] == {module: str(path)}
    assert start["pythonpath"] == os.pathsep.join([str(designs.TOOLKIT_SRC), str(AGENT_SRC),
                                                   str(STAND_IN_FOLDER / "src"),
                                                   str(trial.parents[2] / "eval-client" / report["sandbox"][
                                                       "eval_client_sha256"]), str(path.parent)])
    assert start["families"] == ["runner_test_segmenter", "runner_test_detector"]
    # a runner process that never imported the plug-in, given no --method-plugin: refused, no run folder
    monkeypatch.setattr(semantic_families, "_REGISTRY", {
        role: {name: family for name, family in families.items() if not name.startswith("runner_test_")}
        for role, families in semantic_families._REGISTRY.items()})
    sys.modules.pop(module)
    with pytest.raises(episode.Refused, match="model family 'runner_test_segmenter' is not registered .*; a model "
                                              "family a method plug-in registers needs --method-plugin MODULE"):
        cpu_run(TRUE_START_NODE, inputs_root=None, model_cache=cache, run_name="no_plug")
    assert sorted(p.name for p in trial.parent.iterdir()) == ["plug"]


def test_a_whole_episode_through_the_loopback_site(cpu_run, tmp_path):
    """The stand-in method walks through the shim's socket; the episode is scored as a direct one is."""
    status, report, trial = cpu_run(TRUE_START_NODE, site=loopback_site(tmp_path))
    assert status == episode.EXIT_OK, report.get("error")
    assert report["status"] == "COMPLETED" and report["method_exit_status"] == 0
    assert report["truth_dump"] == {"ok": True}
    e = report["evaluation"]
    assert e["declared_arrival"] and e["init_ok"] and 0.5 < e["path_length_m"] < 1.5
    assert report["sim"]["site"]["name"] == "loopback-runner" and report["gpu_lock"] is None
    adapter = json.loads((trial / "inputs" / "adapter.json").read_text())
    assert adapter["socket_path"].startswith("/tmp/mapnav_sim_")                  # the shim's socket on this machine
    assert (trial / "evaluation" / "episode_record.json").is_file()
    carrier_log = next((trial / "evaluation" / "harness").rglob("idealized_carrier.jsonl"))
    assert carrier_log.stat().st_size > 0                                         # the eval folder too


# ----- a mapnav.events/1 trip through the runner ------------------------------------------------------------------
def test_a_new_format_trip_through_the_runner(cpu_run):
    """The stand-in writes mapnav.events/1 with the agent core's writers (trip_start, a model_call start/end pair, two
    counted localizations and one not counted, arrival_declared, trip_end): the live init gate reads the first counted
    localization; a run whose localizations are not recorded (no localize switch, fw-19) scores no localization column
    (its localizing runs: the localize tests below); the arrival check counts the one arrival row."""
    status, report, trial = cpu_run(TRUE_START_NODE, outcome="v1_arrived")
    assert status == episode.EXIT_OK, report.get("error")
    assert report["status"] == "COMPLETED" and report["method_exit_status"] == 0 and report["watchdog"] is None
    rows = _events(trial)
    assert [r["kind"] for r in rows] == ["trip_start", "model_call", "model_call", "localization", "localization",
                                         "localization", "arrival_declared", "trip_end"]
    assert report["init_gate"]["pass"] and report["init_gate"]["predicted_node"] == TRUE_START_NODE
    assert report["init_gate"]["hops"] == 0 and "localizations_error" not in report
    inputs = json.loads((trial / "evaluation" / "score_inputs.json").read_text())
    assert inputs["localizations"] is None and inputs["committed_node"] == TRUE_START_NODE
    assert (trial / "evaluation" / inputs["events"]).resolve() == (trial / "method" / "events.jsonl").resolve()
    rec = json.loads((trial / "evaluation" / "episode_record.json").read_text())
    assert rec["localization"]["moving_steps"] is None                # no localization column
    assert rec["metrics"]["values"]["blind_arrival"]["value"] is True    # its rows hold no look: a blind arrival
    assert rec["ids"]["harness_version"] == rows[0]["data"]["harness_version"]        # the trip_start row's (O59)
    assert rec["ids"]["harness_version"]
    # fw-9: the version enters the row identity before the run, from the contract; it is the one trip_start named
    assert rec["identity"]["harness_version"] == report["row_identity"]["harness_version"] == \
        report["harness_version"] == rec["ids"]["harness_version"]
    assert report["arrival_check"] == {"declared_arrival": True, "arrival_events": 1, "ok": True, "problem": None}
    assert report["method_result"]["usage_by_role"]["navigator"]["calls"] == 1
    assert report["events_check"] == {"format": "mapnav.events/1", "rows": 8, "problems": [], "problems_total": 0,
                                      "valid": True}                  # the post-run check of every row


def test_the_picture_check_traces_the_input_map_and_a_rendered_frame_of_a_whole_run(cpu_run):
    """The runner gives the picture check the input map's sha256 and the run's truth dump: a stand-in that sends its
    model the map (its --map input) and a frame it captured has both traced, in report.json and the record."""
    status, report, trial = cpu_run(TRUE_START_NODE, outcome="v1_pictures")
    assert status == episode.EXIT_OK and report["status"] == "COMPLETED", report.get("error")
    counts = report["pictures_check"]["counts"]
    assert (counts["sent"], counts["map"], counts["unverified"], counts["missing"]) == (2, 1, 0, 0), counts
    assert counts["frame"] >= 1 and counts["frames_hashed"] >= 1
    rec = json.loads((trial / "evaluation" / "episode_record.json").read_text())
    assert rec["integrity"]["pictures"] == counts and rec["integrity"]["pictures"]["map"] == 1
    assert rec["integrity"]["pictures"]["frame"] >= 1


def test_a_stream_of_an_unknown_format_is_a_failed_method_not_a_failed_run(cpu_run):
    """A row of an unknown format version seen live does not stop the watchdog (no pending call); after the trip the
    events check names it and the method failed (METHOD_FAILED), the run itself did not."""
    status, report, trial = cpu_run(TRUE_START_NODE, outcome="v1_future")
    assert status == episode.EXIT_FAILED and report["status"] == "METHOD_FAILED", report.get("error")
    assert report["events_check"]["unknown_format"] == "mapnav.events/2" and report["events_check"]["valid"] is False
    assert "a format the runner does not read" in report["method_failure"] and report["watchdog"] is None


def test_the_watchdog_reads_a_new_format_streams_pending_call(cpu_run):
    """mapnav.events/1: a model_call start as the last row is a pending call (the model timeout's allowance): the
    stand-in whose call takes longer than the stall limit is not stopped; the one that idles as long with no call
    pending is stopped (WATCHDOG_STALL)."""
    status, report, trial = cpu_run(TRUE_START_NODE, outcome="v1_pending", linger=6.0, watchdog_stall_s=2.0)
    assert status == episode.EXIT_OK and report["status"] == "COMPLETED" and report["watchdog"] is None
    status, report, trial = cpu_run(TRUE_START_NODE, outcome="v1_idle", linger=30.0, watchdog_stall_s=2.0,
                                    run_name="r2")
    assert report["status"] == "WATCHDOG_STALL", report["status"]
    assert report["watchdog"]["last_event_kind"] == "localization"
    assert report["watchdog"]["model_call_pending"] is False and report["watchdog"]["limit_s"] == 2.0


def test_a_failed_init_gate_stops_the_method(cpu_run, stop_disposition):
    """A failed live gate stops the method at once, also when the runner was started with SIGINT ignored (``nohup
    ... &``: the method is started with the stop signals' default disposition, ``sandbox.default_stop_signals``)."""
    started = time.monotonic()
    status, report, trial = cpu_run("rb_far_away_node", linger=60.0)       # a gate that does not stop it: 60 s
    assert time.monotonic() - started < 45.0                   # stopped at once, not after the 60 s linger
    assert status == episode.EXIT_OK and report["status"] == "INIT_GATE_FAILED"
    assert report["init_gate"]["pass"] is False and report["init_gate"]["hops"] is None
    # stopped during its 60 s linger: a stand-in left to linger writes result.json and exits 0
    assert report["method_exit_status"] != 0 and not (trial / "method" / "result.json").exists()
    assert report["method_exit_status"] == -2               # ended by the gate's SIGINT itself, never the terminate
    rec = json.loads((trial / "evaluation" / "episode_record.json").read_text())
    assert rec["outcome"]["end_reason"] == "init_gate_failed" and rec["outcome"]["success"] is False
    assert rec["failure_class"] is None and rec["localization"]["initial"]["gate"]["pass"] is False


def test_a_localize_run_that_localizes_late_and_wrong_is_recorded_never_gated(cpu_run):
    """fw-19, the owner's "optional and recorded, no gate", through the runner: a run choosing its harness's localizing
    value walks first, then names a node far from where it is. No live gate is armed (under one this run would be
    INIT_GATE_FAILED, killed mid-linger): the start check is not applicable with its own reason, the method ends on its
    own, and its one localization is judged at its own time (t_s after the walk), wrong, on report.json's
    localization record; the failure reason reads that record (FAILURE_REASON_VERSION 5, as 2 for a node row):
    localized_wrong."""
    from mapnav_runner import gate
    status, report, trial = cpu_run("rb_far_away_node", outcome="v1_late", localize="yes")
    assert status == episode.EXIT_OK and report["status"] == "COMPLETED", (report["status"], report.get("error"))
    assert report["init_gate"]["status"] == gate.NOT_APPLICABLE and report["init_gate"]["pass"] is None
    assert report["init_gate"]["reason"] == gate.LOCALIZING_REASON == report["setting"]["reason"]
    assert report["method_exit_status"] == 0 and (trial / "method" / "result.json").exists()
    assert report["method_failure"] is None                # a localization is no breach for a localizing run
    record = report["localization_record"]
    [row] = record["localizations"]
    assert row["node"] == "rb_far_away_node" and row["t_s"] > 0 and record["never_localized"] is False
    assert row["true_node"] is not None and row["true_node"] != "rb_far_away_node" and record["first_wrong"] is True
    assert row["hops"] is None and record["hop_accuracy"]["judged"] == 1     # a node the table does not hold
    rec = json.loads((trial / "evaluation" / "episode_record.json").read_text())
    assert rec["localization"]["initial"]["gate"]["status"] == gate.NOT_APPLICABLE
    assert rec["localization"]["initial"]["committed_node"] is None      # no localization is the start's
    assert rec["outcome"]["end_reason"] != "init_gate_failed"
    assert rec["outcome"]["success"] is False
    assert rec["metrics"]["failure_reason"] == {"version": 5, "reason": "localized_wrong"}
    inputs = json.loads((trial / "evaluation" / "score_inputs.json").read_text())
    assert inputs["localization_record"] == record                       # the scorer read report.json's record


def test_a_localize_run_s_map_point_writes_its_share_into_the_scoring_gate(cpu_run):
    """P25, end to end: a localizing run whose one localization is a map point is judged by ground_share at 0.05; its
    localization record names the share, and its scoring gate (the record's and score_inputs.json's) carries
    localizations_share 0.05 beside localizations_judged_by, which the row guard reads."""
    from mapnav_eval.score import record_start_check_share
    status, report, trial = cpu_run("point:0.5,0.5", outcome="v1_late", localize="yes")
    assert status == episode.EXIT_OK and report["status"] == "COMPLETED", (report["status"], report.get("error"))
    record = report["localization_record"]
    assert (record["judged_by"], record["share"]) == ("ground_share", 0.05)
    rec = json.loads((trial / "evaluation" / "episode_record.json").read_text())
    g = rec["localization"]["initial"]["gate"]
    assert (g["localizations_judged_by"], g["localizations_share"]) == ("ground_share", 0.05)
    inputs = json.loads((trial / "evaluation" / "score_inputs.json").read_text())
    assert inputs["init_gate"]["localizations_share"] == 0.05 and record_start_check_share(rec) == 0.05


def test_a_blank_map_run_s_map_point_is_recorded_unjudged(cpu_run, monkeypatch):
    """Clean round, W8, end to end: the same localizing run as above, its design choosing a blank map. Its point names
    no place on a white picture, so the localization record keeps it unjudged with the reason, judges nothing by
    ground_share, and its failure reason cannot be localized_wrong."""
    from mapnav_runner import scoring
    monkeypatch.setattr(StandIn, "blank_map_in", lambda self, options=None: True, raising=False)
    status, report, trial = cpu_run("point:0.5,0.5", outcome="v1_late", localize="yes")
    assert status == episode.EXIT_OK and report["status"] == "COMPLETED", (report["status"], report.get("error"))
    record = report["localization_record"]
    [row] = record["localizations"]
    assert row["pass"] is None and row["why"] == scoring.BLANK_MAP_UNJUDGED and record["first_wrong"] is None
    assert "judged_by" not in record and "share" not in record
    rec = json.loads((trial / "evaluation" / "episode_record.json").read_text())
    assert rec["localization"]["initial"]["gate"]["localizations_judged_by"] is None
    assert rec["metrics"]["failure_reason"]["reason"] != "localized_wrong"


def test_a_localize_run_that_localizes_late_and_right_is_judged_at_its_own_time(cpu_run):
    """The same run naming the node nearest its true position at the localization's time: judged right there (the
    record's true node is the one nearest the true position at t_s, from the truth dump), no gate either way."""
    status, report, trial = cpu_run(TRUE_START_NODE, outcome="v1_late", localize="yes")
    assert status == episode.EXIT_OK and report["status"] == "COMPLETED", (report["status"], report.get("error"))
    [row] = report["localization_record"]["localizations"]
    from mapnav_runner import gate, run_records, truth as truth_mod
    trace = trial / "evaluation" / "trace"
    traj = truth_mod.trajectory_array(run_records.read_jsonl(trace / "trajectory.jsonl"))
    nodes_world = json.loads(Path(report["nodes_world_file"]).read_text())
    assert row["true_node"] == gate.judge_node(None, row["t_s"], traj, nodes_world)[0] == TRUE_START_NODE
    assert row["hops"] == 0 and report["localization_record"]["first_wrong"] is False
    assert report["localization_record"]["hop_accuracy"]["within_0_hops"] == 1.0


def test_a_localize_run_that_never_localizes_completes_and_says_so_as_a_diagnostic(cpu_run):
    """A localizing run whose model never localizes (nothing asks it to): not METHOD_ENDED_BEFORE_INIT, no gate; its
    record says never_localized as a diagnostic and holds no localization. Its failure reason was never_localized up to
    version 4; since version 5 (clean round, W8) never localizing is no reason for such a run (it was optional), so
    its reason is what its walk did."""
    status, report, trial = cpu_run(TRUE_START_NODE, outcome="v1_never", localize="yes")
    assert status == episode.EXIT_OK and report["status"] == "COMPLETED", (report["status"], report.get("error"))
    assert report["localization_record"]["never_localized"] is True
    assert report["localization_record"]["localizations"] == [] and report["localization_record"]["first_wrong"] is None
    rec = json.loads((trial / "evaluation" / "episode_record.json").read_text())
    assert rec["outcome"]["end_reason"] != "init_gate_failed" and rec["localization"]["initial"]["gate"]["pass"] is None
    assert rec["outcome"]["success"] is False
    assert rec["metrics"]["failure_reason"]["version"] == 5
    assert rec["metrics"]["failure_reason"]["reason"] not in (None, "never_localized", "localized_wrong")


def test_the_default_run_of_a_localizing_harness_still_names_no_place(cpu_run):
    """Its default run (localize=no) is localization-free as before: no localization record, and a localization is a
    breach after the trip (a failed method)."""
    from mapnav_runner import gate
    status, report, trial = cpu_run(TRUE_START_NODE, outcome="v1_late", localize="no")
    assert report["status"] == "METHOD_FAILED" and "localization_free" in report["method_failure"]
    assert report["init_gate"]["reason"] == gate.LOCALIZATION_FREE_REASON and "localization_record" not in report


@pytest.mark.parametrize("outcome,why", [
    ("crash", "no result.json"), ("error", "termination 'error'"),
    ("arrived_silent", "broke the arrival contract: declared_arrival true with 0 arrival_declared event(s)"),
    ("event_only", "broke the arrival contract: declared_arrival false with 1 arrival_declared event(s)"),
    ("other_config", "the command did not carry the config the run records"),
    ("no_config", "recorded no config_sha256 in trip_start")])
def test_a_failing_method_is_not_completed(cpu_run, outcome, why):
    status, report, trial = cpu_run(TRUE_START_NODE, outcome=outcome)
    assert status == episode.EXIT_FAILED and report["status"] == "METHOD_FAILED" and why in report["method_failure"]
    rec = json.loads((trial / "evaluation" / "episode_record.json").read_text())
    assert rec["failure_class"] == "C" and rec["failure"]["type"] == "MethodFailed"
    # a failed run that left a record is sealed like a completed one: its manifest finalized, the folder matching it
    assert json.loads((trial / run_manifest.MANIFEST).read_text())["status"] == "finalized"
    assert run_manifest.verify(trial) is None
    assert rec["failure"]["trace_file"] == str(trial / "method-console.log") and rec["outcome"]["success"] is False
    if outcome.startswith(("arrived", "event")):     # the arrival contract, checked after the trip (class C, not D)
        assert report["arrival_check"]["ok"] is False and report["method_exit_status"] == 0
    if outcome.endswith("_config"):                  # C9: a trip under another config than config.resolved.json's
        check = report["config_check"]
        assert check["ok"] is False and check["runner"] == report["config_sha256"] and report["arrival_check"]["ok"]


@pytest.mark.parametrize("outcome,status,failure_class,failure_type", [
    ("v1_provider_429", "PROVIDER_FAILED", "D", "ProviderUnavailable"),
    ("v1_provider_401", "PROVIDER_FAILED", "D", "ProviderUnavailable"),
    ("v1_refusal", "METHOD_FAILED", "C", "MethodFailed")])
def test_a_provider_failure_through_the_runner_is_class_d(cpu_run, outcome, status, failure_class, failure_type):
    """A whole run whose method's first model call fails through the agent core's real Claude CLI gateway (a stand-in
    transport answers with the CLI's recorded result event, exit status 1): a login past its usage limit (429) or
    invalid (401) ends the run PROVIDER_FAILED with a class-D record (ProviderUnavailable: the episode counts for no
    method and may be re-run once), whose trace is the failed call's invocation.json in the method's records; a
    usage-policy refusal stays METHOD_FAILED, class C. Either way the call was made once, the events check passes and
    the run is a failed one (EXIT_FAILED)."""
    from mapnav_eval.episode_end import check_d_evidence
    from mapnav_eval.score import validate
    code, report, trial = cpu_run(TRUE_START_NODE, outcome=outcome)
    assert code == episode.EXIT_FAILED and report["status"] == status, (report["status"], report.get("error"))
    assert report["method_result"]["termination"] == "gateway_error" and report["events_check"]["valid"] is True
    assert report["method_failure"] == "the method ended with termination 'gateway_error'"
    rec = json.loads((trial / "evaluation" / "episode_record.json").read_text())
    assert validate(rec) == [] and (rec["failure_class"], rec["failure"]["type"]) == (failure_class, failure_type)
    calls = sorted((trial / "method" / "navigator" / "calls").iterdir())
    assert len(calls) == 1
    if failure_class == "D":
        assert check_d_evidence(rec["failure"]) is None
        assert rec["failure"]["trace_file"] == str(calls[0] / "invocation.json")
        assert report["provider_failure"]["provider"]["api_error_status"] == int(outcome[-3:])
        assert rec["outcome"]["end_reason"] == "provider_failed"
    else:
        assert report["provider_failure"] is None and rec["failure"]["trace_file"] == str(trial / "method-console.log")
        assert rec["outcome"]["end_reason"] == "gateway_error"


def _paired_with_a_copy(records, meta, copy_of):
    """pair_records over ``records`` (the stand-in's row) and row b, one record: a copy of ``copy_of`` under another
    method name, with its scoring meta (pairing needs two rows; the copy pairs on the same episode)."""
    import copy as copy_mod
    from mapnav_eval.score import pair_records
    other = copy_mod.deepcopy(copy_of)
    other["ids"].update(method="stand_in_b", run_id="b1")
    other["outcome"].update(rerun=False, supersedes=None)
    return pair_records([*records, other], ("stand_in", None), ("stand_in_b", None),
                        {**meta, "b1": meta[copy_of["ids"]["run_id"]]})


def test_a_trip_its_client_refused_before_any_output_is_provider_failed_and_counted_by_no_table(cpu_run, capsys,
                                                                                               monkeypatch):
    """J2, a default pending the owner's review, an excuse needs evidence: the first paid mip_nav trip's shape (10 Nov
    2026) through the real Claude CLI gateway: one call, refused before any output (zero usage, no tool call). With
    the error typed as the account's (402 billing_error) the run is PROVIDER_FAILED, class D (refused_before_output),
    the client's own words kept, and ``./mapnav arrivals`` and ``./mapnav compare`` count it for no harness. With no
    type (status 400, api_error null: 10 Nov's record) nothing shows whose the refusal was: METHOD_FAILED, class C,
    counted, and flagged (report.json ``first_request_rejected``, origin unknown, and the record's problems). Control:
    the same 400 after the model had answered with tokens stays class C, unflagged."""
    from mapnav_eval.episode_end import check_d_evidence
    from mapnav_eval.score import validate
    from mapnav_runner.__main__ import main
    code, late, late_trial = cpu_run(TRUE_START_NODE, outcome="v1_late_400", run_name="late")          # control
    assert code == episode.EXIT_FAILED and late["status"] == "METHOD_FAILED" and late["provider_failure"] is None
    assert "first_request_rejected" not in late
    late_rec = json.loads((late_trial / "evaluation" / "episode_record.json").read_text())
    assert late_rec["failure_class"] == "C" and late_rec["outcome"]["end_reason"] == "gateway_error"
    assert late_rec["failure"]["problems"] == [late["method_failure"]]
    ended = [e["data"] for e in _events(late_trial) if e["kind"] == "model_call" and e.get("phase") == "end"]
    assert ended[0]["ok"] is True and ended[0]["usage"]["output_tokens"] > 0 and ended[-1]["ok"] is False
    code, untyped, untyped_trial = cpu_run(TRUE_START_NODE, outcome="v1_client_400", run_name="untyped")
    assert code == episode.EXIT_FAILED and untyped["status"] == "METHOD_FAILED" and untyped["provider_failure"] is None
    flag = untyped["first_request_rejected"]
    assert (flag["api_error_status"], flag["api_error"], flag["origin"]) == (400, None, "unknown")
    untyped_rec = json.loads((untyped_trial / "evaluation" / "episode_record.json").read_text())
    assert validate(untyped_rec) == [] and untyped_rec["failure_class"] == "C"
    assert untyped_rec["failure"]["problems"] == [untyped["method_failure"], flag["note"]]
    code, report, trial = cpu_run(TRUE_START_NODE, outcome="v1_client_402", run_name="refused")
    assert code == episode.EXIT_FAILED and report["status"] == "PROVIDER_FAILED", (report["status"], report.get("error"))
    assert "first_request_rejected" not in report
    calls = sorted((trial / "method" / "navigator" / "calls").iterdir())
    assert len(calls) == 1
    failure = report["provider_failure"]
    assert failure["kind"] == "refused_before_output" and failure["provider"]["api_error_status"] == 402
    assert failure["provider"]["api_error"] == "billing_error"
    assert "API Error: 402 Your credit balance is too low." in failure["message"]
    rec = json.loads((trial / "evaluation" / "episode_record.json").read_text())
    assert validate(rec) == [] and (rec["failure_class"], rec["failure"]["type"]) == ("D", "ProviderUnavailable")
    assert check_d_evidence(rec["failure"]) is None and rec["outcome"]["end_reason"] == "provider_failed"
    assert rec["failure"]["trace_file"] == str(calls[0] / "invocation.json")
    assert "kind refused_before_output" in rec["failure"]["problems"]
    runs = trial.parent
    monkeypatch.delenv("MAPNAV_MACHINE")         # the commands name their folder; no profile is read
    capsys.readouterr()
    code = main(["arrivals", "--runs", str(runs), "--json"])
    assert code == 0, capsys.readouterr()
    listed = json.loads(capsys.readouterr().out)
    assert sorted(r["run_id"] for r in listed["records"]) == ["late", "untyped"] and listed["class_d_left_out"] == 1
    assert listed["harnesses"]["stand_in (diagnostic runs)"]["records"] == 2
    main(["compare", "--runs", str(runs), "--json"])
    [row] = json.loads(capsys.readouterr().out)["rows"]
    assert (row["n_runs"], row["n_class_d"]) == (2, 1)          # the two class-C runs counted, the refused one not


def test_a_provider_failed_episode_is_re_run_once_and_pairing_takes_the_re_run(cpu_run):
    """The runner's side of the one re-run of a class-D episode (MAINTAINING.md rules 3.16, 7.11): a run whose model
    provider failed (the recorded 429 through the real Claude CLI gateway: PROVIDER_FAILED, class D) is re-run with
    ``rerun_of`` (``./mapnav run ... --rerun-of RUN_FOLDER``). The re-run's record carries outcome.rerun true and
    outcome.supersedes the superseded run_id, its config.json and report.json name the superseded run, and pairing
    accepts the pair: the D record is dropped, the re-run is paired, nothing is lost to class D, and the re-run is
    counted. A second re-run of the same run, and a re-run of the re-run, are refused before any run folder exists."""
    from mapnav_eval.score import scoring_meta_index, validate
    code, report, failed = cpu_run(TRUE_START_NODE, outcome="v1_provider_429", run_name="d1")
    assert report["status"] == "PROVIDER_FAILED"
    code, report, trial = cpu_run(TRUE_START_NODE, run_name="d1-rerun", rerun_of=failed)
    assert code == episode.EXIT_OK and report["status"] == "COMPLETED", (report["status"], report.get("error"))
    rec = json.loads((trial / "evaluation" / "episode_record.json").read_text())
    old = json.loads((failed / "evaluation" / "episode_record.json").read_text())
    assert validate(rec) == [] and (rec["outcome"]["rerun"], rec["outcome"]["supersedes"]) == (True, "d1")
    assert (old["outcome"]["rerun"], old["outcome"]["supersedes"], old["failure_class"]) == (False, None, "D")
    assert rec["identity"] == old["identity"] and rec["failure_class"] is None
    named = {"run_folder": str(failed.resolve()), "run_id": "d1"}
    assert report["rerun_of"] == named and json.loads((trial / "config.json").read_text())["rerun_of"] == named
    assert run_manifest.verify(failed) is None                        # the superseded run is never changed
    paired = _paired_with_a_copy([old, rec], scoring_meta_index(failed.parent), rec)
    assert [a["ids"]["run_id"] for a, _ in paired["pairs"]] == ["d1-rerun"]
    assert paired["lost_class_d"] == [] and paired["summary"]["d_reruns_per_method"] == {"stand_in": [EPISODE]}
    for again, why in ((failed, "already re-run by"), (trial, "not D")):
        with pytest.raises(episode.Refused, match=why):
            cpu_run(TRUE_START_NODE, run_name="d1-again", rerun_of=again)
    assert not (failed.parent / "d1-again").exists()


def test_a_re_run_of_a_method_failure_or_of_another_episode_is_refused(cpu_run, tmp_path):
    """Only a class-D episode is re-run: a usage-policy refusal (class C, the method's failure) is refused, and so is
    a re-run of a class-D run under another setting or repeat (another episode of the row: pairing would refuse it),
    a placement run, and a folder that is not a finalized run; each before any run folder exists. Without the
    re-run's fields its record would be an ordinary second record of the episode (pairing refuses two)."""
    code, report, refused = cpu_run(TRUE_START_NODE, outcome="v1_refusal", run_name="c1")
    assert report["status"] == "METHOD_FAILED"
    with pytest.raises(episode.Refused, match="class 'C', not D"):
        cpu_run(TRUE_START_NODE, run_name="c1-rerun", rerun_of=refused)
    code, report, failed = cpu_run(TRUE_START_NODE, outcome="v1_provider_401", run_name="d2")
    assert report["status"] == "PROVIDER_FAILED"
    with pytest.raises(episode.Refused, match="repeat 0 \\(this run: 1\\)"):
        cpu_run(TRUE_START_NODE, run_name="d2-r1", rerun_of=failed, repeat=1)
    with pytest.raises(episode.Refused, match="not a run folder"):
        cpu_run(TRUE_START_NODE, run_name="d2-none", rerun_of=tmp_path / "no-such-run")
    runs = failed.parent
    assert sorted(p.name for p in runs.iterdir()) == ["c1", "d2"]


def test_a_re_run_under_another_cap_table_is_refused(cpu_run):
    """A re-run replaces an episode of its own row, and a row's runs share one cap table (owner decisions R5, O42): a
    class-D run made under mapnav_eval 0.11.0's three fixed caps (given here by --caps) is not re-run under this
    table's, and the refusal, before any run folder exists, names both tables; a class-D run whose scoring meta
    records no cap table (made before run rules were recorded) is not re-run either. Under its own caps it is."""
    earlier = {"max_wall_s": 10800.0, "max_model_calls": 832, "max_cost_usd": 10.0}
    code, report, failed = cpu_run(TRUE_START_NODE, outcome="v1_provider_429", run_name="d4", caps=earlier)
    assert report["status"] == "PROVIDER_FAILED"
    with pytest.raises(episode.Refused, match=re.escape(
            "another cap table: it ran under max_wall_s 10800, max_model_calls 832, max_cost_usd 10, walk_cap_rule "
            "max(2 L*, L* + 100 m), walk_cap_counts true_path, this run would run under max_wall_s 5400, "
            "max_model_calls 600, max_cost_usd 5, walk_cap_rule max(2 L*, L* + 100 m), walk_cap_counts true_path")):
        cpu_run(TRUE_START_NODE, run_name="d4-rerun", rerun_of=failed)
    assert sorted(p.name for p in failed.parent.iterdir()) == ["d4"]
    code, report, trial = cpu_run(TRUE_START_NODE, run_name="d4-rerun", rerun_of=failed, caps=earlier)
    assert report["status"] == "COMPLETED" and report["rerun_of"]["run_id"] == "d4"
    code, report, old = cpu_run(TRUE_START_NODE, outcome="v1_provider_429", run_name="d5")
    meta = old / "evaluation" / "episode_scoring.json"
    doc = json.loads(meta.read_text())
    meta.write_text(json.dumps({**doc, "params": {k: v for k, v in doc["params"].items() if k != "run_rules"}}))
    run_manifest.finalize(old, "d5")                     # a finalized run of a scorer that recorded no run rules
    with pytest.raises(episode.Refused, match="records no cap table"):
        cpu_run(TRUE_START_NODE, run_name="d5-rerun", rerun_of=old)
    assert not (old.parent / "d5-rerun").exists()


def test_a_re_run_of_another_row_is_refused_by_its_identity(cpu_run, monkeypatch):
    """A re-run replaces an episode of its own row: one whose planned row identity (config, perception, skill library,
    camera rig) differs from the superseded record's is refused before its run folder exists (here the skill library's
    hash, as another library would give it)."""
    code, report, failed = cpu_run(TRUE_START_NODE, outcome="v1_provider_429", run_name="d3")
    real = episode.skills_record
    monkeypatch.setattr(episode, "skills_record", lambda design: {**real(design), "bundle_sha256": "0" * 64})
    with pytest.raises(episode.Refused, match="row identity differs in skill_bundle_sha256"):
        cpu_run(TRUE_START_NODE, run_name="d3-rerun", rerun_of=failed)
    assert not (failed.parent / "d3-rerun").exists()


# ----- the Isaac image in the row identity (fw-10) -----------------------------------------------------------------
IMAGE_A, IMAGE_B = "a" * 64, "b" * 64


def test_a_cpu_run_records_no_isaac_image_whatever_the_profile_names(cpu_run):
    """The digest is the simulator's, never the profile's label: a kinematic run on a machine whose profile names an
    Isaac image records null, and its row identity keeps the bytes of a run before the key existed."""
    _, plain, _ = cpu_run(TRUE_START_NODE)
    _, labelled, _ = cpu_run(TRUE_START_NODE, run_name="r2", profile_image=IMAGE_A)
    assert plain["status"] == labelled["status"] == "COMPLETED"
    assert plain["isaac_image_sha256"] is None and labelled["isaac_image_sha256"] is None
    assert "isaac_image_sha256" not in labelled["row_identity"]
    assert labelled["row_identity"] == plain["row_identity"]


def test_the_simulator_s_image_enters_the_report_and_the_row_identity(cpu_run):
    """A server started from an image (``Sim.image_sha256``) puts its digest in report.json and the row identity, and
    two runs on two images are two rows."""
    _, a, _ = cpu_run(TRUE_START_NODE, sim_image=IMAGE_A)
    _, b, _ = cpu_run(TRUE_START_NODE, run_name="r2", sim_image=IMAGE_B)
    assert a["isaac_image_sha256"] == a["row_identity"]["isaac_image_sha256"] == IMAGE_A
    assert b["row_identity"]["isaac_image_sha256"] == IMAGE_B
    assert {k: v for k, v in a["row_identity"].items() if k != "isaac_image_sha256"} == \
        {k: v for k, v in b["row_identity"].items() if k != "isaac_image_sha256"}


def test_a_re_run_on_another_isaac_image_is_refused_by_its_identity(cpu_run):
    """A re-run's planned identity names the image its simulator runs in: a class-D run made on one image is not re-run
    on another (refused before its folder exists), and is on its own."""
    _, report, failed = cpu_run(TRUE_START_NODE, outcome="v1_provider_429", run_name="d6", sim_image=IMAGE_A)
    assert report["status"] == "PROVIDER_FAILED"
    with pytest.raises(episode.Refused, match="row identity differs in isaac_image_sha256"):
        cpu_run(TRUE_START_NODE, run_name="d6-rerun", rerun_of=failed, sim_image=IMAGE_B)
    assert not (failed.parent / "d6-rerun").exists()
    _, report, _ = cpu_run(TRUE_START_NODE, run_name="d6-rerun", rerun_of=failed, sim_image=IMAGE_A)
    assert report["status"] == "COMPLETED"


def test_a_class_d_run_told_another_robot_in_another_world_is_re_run_under_its_own_identity(cpu_run, tmp_path):
    """A re-run's planned identity holds the episode axes the record holds (``planned_identity`` with ``axes_record``): a
    class-D run of a harness taking the robot card, told a card-only robot on a world file, is re-run (the identities
    match), its card copied into the run's inputs/ under the planned sha256; a re-run told the default robot is refused
    by its identity before its folder exists."""
    world = tmp_path / "w1.json"
    world.write_text(json.dumps({"schema": "mapnav.world/1", "rung": "W1", "summary": "a far crate", "layers": [
        {"id": "far", "kind": "boxes", "objects": [{"name": "crate", "initial": "absent", "xmin": 900.0, "xmax": 901.0,
                                                    "ymin": 900.0, "ymax": 901.0, "zmin": 0.0, "zmax": 1.0}]}],
        "events": [{"id": "crate_in", "action": "appear", "target": "crate", "at_s": 1.0}]}))
    told = dict(card=True, told_robot="spot_navverse", world_file=world)
    _, report, failed = cpu_run(TRUE_START_NODE, outcome="v1_provider_429", run_name="d7", **told)
    assert report["status"] == "PROVIDER_FAILED", report.get("error")
    assert report["robot_card"]["id"] == "spot_navverse" and report["world"]["rung"] == "W1"
    assert report["row_identity"]["robot_card_sha256"] == report["robot_card"]["sha256"]
    card = failed / "inputs" / "robot_card.json"
    command = report["method_command"]
    assert command[command.index("--robot-card") + 1] == str(card)        # inside inputs/: what L1 mounts
    assert load_card(card).sha256 == report["robot_card"]["sha256"]
    with pytest.raises(episode.Refused, match="row identity differs in"):
        cpu_run(TRUE_START_NODE, run_name="d7-plain", rerun_of=failed, card=True, world_file=world)
    assert not (failed.parent / "d7-plain").exists()
    _, again, _ = cpu_run(TRUE_START_NODE, run_name="d7-rerun", rerun_of=failed, **told)
    assert again["status"] == "COMPLETED" and again["row_identity"] == report["row_identity"]


def test_the_told_card_reaches_the_method_inside_its_inputs_and_under_the_planned_sha256(tmp_path):
    """The told card is copied into the run's inputs/ (the one folder of the run an L1 method sees: ``run_mounts``), and
    a card whose bytes are not the plan's sha256 is refused at the spawn; a run told none gets no file."""
    spec = episode.make_spec("mip_nav", EPISODE, machine_mod.Machine(), purpose="diagnostic", mode="placement",
                             run_name="p", body="go2", executables={})
    design, public = designs.get("mip_nav"), tmp_path / "run" / "inputs"
    (tmp_path / "run" / "method").mkdir(parents=True)
    public.mkdir()
    planned = episode.axes_record(spec, design)["robot_card"]
    path = spawn_mod.told_card_file(spec, design, public, planned)
    assert path == public / "robot_card.json" and load_card(path).sha256 == planned["sha256"]
    mounts = sandbox_mod.run_mounts(sandbox_mod.SandboxProfile(level="L1"), inputs=public, method=tmp_path / "run" / "method",
                                    env={}, python=sys.executable, sockets=[])
    assert any(Path(path).is_relative_to(Path(ro)) for ro in mounts.ro)
    with pytest.raises(ValueError, match="is not the planned"):
        spawn_mod.told_card_file(spec, design, public, {**planned, "sha256": "0" * 64})
    with pytest.raises(ValueError, match="the plan recorded robot_card None"):
        spawn_mod.told_card_file(spec, design, public, None)
    plain = dataclasses.replace(spec, body="capsule")
    assert spawn_mod.told_card_file(plain, design, public, None) is None


def test_each_simulator_names_its_own_image(tmp_path, monkeypatch):
    """Isaac on this machine: the profile's digest; on the profile's site: the site's, never this machine's; the CPU
    backend: none. Before the simulator is built (``sim_image``) the same choice, and a site that cannot be read names
    none (the run is refused for the site)."""
    m = machine_mod.Machine(isaac_python=Path(sys.executable), isaac_image_sha256=IMAGE_A,
                            area_manifests={"C": tmp_path / "C.json"})
    assert episode.Sim.isaac(m, "C").image_sha256 == episode.sim_image(m) == IMAGE_A
    assert episode.Sim.kinematic(tmp_path / "w.json").image_sha256 is None
    assert episode.sim_image(m, episode.Sim.kinematic(tmp_path / "w.json")) is None
    remote = dataclasses.replace(m, sim_site=loopback_site(tmp_path, isaac_image_sha256=IMAGE_B))
    assert episode.Sim.remote(remote, "C").image_sha256 == episode.sim_image(remote) == IMAGE_B
    unnamed = dataclasses.replace(m, sim_site=loopback_site(tmp_path))
    assert episode.Sim.remote(unnamed, "C").image_sha256 is episode.sim_image(unnamed) is None
    broken = dataclasses.replace(m, sim_site={"schema": "nope"})
    assert episode.sim_image(broken) is None


def test_report_packages_name_the_four_framework_packages_of_this_checkout(cpu_run):
    """report.json ``packages``: each framework package's version and tree hash as run, from this checkout."""
    from mapnav_eval.provenance import package_identity
    from mapnav_runner.paths import FRAMEWORK_PACKAGES, REPO
    _, report, _ = cpu_run(TRUE_START_NODE)
    assert [p["package"] for p in report["packages"]] == list(FRAMEWORK_PACKAGES)
    assert all(p["folder"].startswith(str(REPO)) for p in report["packages"])        # this checkout's code
    assert report["packages"] == [json.loads(json.dumps(package_identity(p))) for p in FRAMEWORK_PACKAGES]
    assert all(len(p["tree_sha256"]) == 64 for p in report["packages"])


def test_an_episode_the_simulator_ends_is_a_scored_outcome_not_a_failed_method(cpu_run):
    """Owner decision J3 (2026-10-21): the stand-in walks on, on the point carrier, until the simulator ends the
    episode out of the area (the eval side's frame + 20 m), under a walk cap --caps gives beyond it (the episode's
    own, about 150 m, ends a straight walk from its start about where the area does). Its trip ends `episode_ended` (the
    agent core's executor step) and exits 1; the run is COMPLETED, not METHOD_FAILED; the record keeps the simulator's
    end reason, no failure class and no failure evidence, and it is a failed trip."""
    status, report, trial = cpu_run(TRUE_START_NODE, outcome="walk_out", caps={"max_walk_m": 2000.0})
    assert status == episode.EXIT_OK, report.get("error")
    assert report["status"] == "COMPLETED" and report["method_failure"] is None
    assert report["method_exit_status"] == 1 and report["init_gate"]["pass"]
    result = report["method_result"]
    assert result["termination"] == "episode_ended" and result["declared_arrival"] is False
    assert result["details"]["end_reason"] == "out_of_area" and set(result["details"]) == {"end_reason", "rescues",
                                                                                          "info"}
    truth_doc = json.loads((trial / "evaluation" / "trace" / "episode_truth.json").read_text())
    assert truth_doc["end_reason"] == "out_of_area"
    rec = json.loads((trial / "evaluation" / "episode_record.json").read_text())
    from mapnav_eval.score import validate
    assert validate(rec) == [] and rec["outcome"]["end_reason"] == "out_of_area"
    assert rec["failure_class"] is None and rec["failure"] is None
    assert rec["outcome"]["declared_arrival"] is False and rec["outcome"]["success"] is False
    e = report["evaluation"]
    assert e["end_reason"] == "out_of_area" and e["failure_class"] is None and e["success"] is False


def test_the_simulator_ends_a_trip_at_its_episodes_walk_cap(cpu_run):
    """Owner decisions O31 and O42 end to end: the stand-in walks back and forth near its start (never out of the
    area) until the simulator ends the episode at its walk cap, the episode's own (area_C-L2-dev-0029: 52.33 m + 100 m
    = 152.33 m), which the method was never told (its --caps holds the walk cap null). The trip ends `episode_ended`
    (J3), a failed trip, no failure class; the truth dump's run rules hold the walk cap and its rule."""
    status, report, trial = cpu_run(TRUE_START_NODE, outcome="walk_on")
    assert status == episode.EXIT_OK, report.get("error")
    assert report["status"] == "COMPLETED" and report["method_failure"] is None
    result = report["method_result"]
    assert result["termination"] == "episode_ended" and result["details"]["end_reason"] == "budget:walk_m"
    argv = _events(trial)[0]["data"]["argv"]
    assert json.loads(argv[argv.index("--caps") + 1])["max_walk_m"] is None
    truth_doc = json.loads((trial / "evaluation" / "trace" / "episode_truth.json").read_text())
    assert truth_doc["end_reason"] == "budget:walk_m" and truth_doc["out_of_area"] is None
    walk = TABLE_CAPS["max_walk_m"]
    assert truth_doc["run_rules"]["episode_caps"]["max_walk_m"] == walk == walk_cap_m(52.33)
    assert truth_doc["run_rules"]["walk_cap_rule"] == WALK_CAP_RULE
    assert truth_doc["run_rules"]["walk_cap_counts"] == "true_path"             # owner decision O68
    assert 0.9 * walk < truth_doc["path_length_m"] < 1.1 * walk      # the true path to the cap, which counts it (O68)
    rec = json.loads((trial / "evaluation" / "episode_record.json").read_text())
    assert rec["outcome"]["end_reason"] == "budget:walk_m" and rec["failure_class"] is None
    assert rec["outcome"]["declared_arrival"] is False and rec["outcome"]["success"] is False


def test_a_start_whose_backend_does_not_report_the_body_is_rejected(built_inputs, tmp_path, monkeypatch):
    world = tmp_path / "world.json"
    world.write_text(json.dumps({"solids": [], "ground_z0": 0.0}))
    m = machine_mod.Machine(experiments=tmp_path / "experiments")
    real = robots.run_body
    # the CPU server checked against what the body reports in Isaac Sim: a backend that is not the body's
    monkeypatch.setattr(robots, "run_body", lambda body, backend: dataclasses.replace(
        real(body, backend), expected=real(body, "isaac").expected))
    spec = episode.make_spec("mapgpt", EPISODE, m, purpose="diagnostic", mode="placement", run_name="p1")
    status = episode.execute(spec, m, inputs_root=built_inputs, sim=episode.Sim.kinematic(world), log=lambda s: None)
    report = json.loads((m.experiments / "runs/mapgpt/p1/report.json").read_text())
    assert status == episode.EXIT_FAILED
    assert report["status"] == "PLACEMENT_REJECTED" and report["start_verification"]["accepted"] is False
    assert report["start_verification"]["body"]["reported"]["backend"] == "cpu_capsule"
    monkeypatch.undo()
    spec = episode.make_spec("mapgpt", EPISODE, m, purpose="diagnostic", mode="placement", run_name="p2")
    status = episode.execute(spec, m, inputs_root=built_inputs, sim=episode.Sim.kinematic(world), log=lambda s: None)
    report = json.loads((m.experiments / "runs/mapgpt/p2/report.json").read_text())
    assert status == episode.EXIT_OK
    assert report["status"] == "PLACEMENT_ONLY_OK" and (m.experiments / "runs/mapgpt/p2/evaluation/trace").is_dir()
    assert not (m.experiments / "runs/mapgpt/p2/inputs").exists()             # no method inputs in a placement run


def test_a_placement_comparison_run_on_a_changed_checkout_is_warned_not_refused(built_inputs, tmp_path, monkeypatch,
                                                                              capsys):
    """The seal refuses only a full comparison run: a placement run makes no record and is never compared, so on a
    changed checkout it runs, warned on stderr, and its report keeps the checkout's state."""
    dirty = {"clean": False, "changed": ["?? stray.py"], "n_changed": 1, "error": None}
    monkeypatch.setattr(episode, "worktree_state", lambda repo=None: dict(dirty))
    world = tmp_path / "world.json"
    world.write_text(json.dumps({"solids": [], "ground_z0": 0.0}))
    m = machine_mod.Machine(experiments=tmp_path / "experiments")
    spec = episode.make_spec("mapgpt", EPISODE, m, purpose="comparison", mode="placement", run_name="p",
                             models={"navigator": {"model": "claude-opus-5-5"}})
    status = episode.execute(spec, m, inputs_root=built_inputs, sim=episode.Sim.kinematic(world), log=lambda s: None)
    report = json.loads((m.experiments / "runs/mapgpt/p/report.json").read_text())
    assert status == episode.EXIT_OK and report["status"] == "PLACEMENT_ONLY_OK", report.get("error")
    assert report["run_config"]["purpose"] == "comparison" and report["worktree"] == dirty
    assert "warning: not a sealed run: the checkout has 1 changed or untracked file(s) (stray.py)" in \
        capsys.readouterr().err


@pytest.mark.parametrize("body", ["go2", "isolation_point"])
def test_a_placement_run_on_another_body(body, built_inputs, tmp_path):
    world = tmp_path / "world.json"
    world.write_text(json.dumps({"solids": [], "ground_z0": 0.0}))
    m = machine_mod.Machine(experiments=tmp_path / "experiments")
    spec = episode.make_spec("mapgpt", EPISODE, m, purpose="diagnostic", mode="placement", run_name="p", body=body)
    status = episode.execute(spec, m, inputs_root=built_inputs, sim=episode.Sim.kinematic(world), log=lambda s: None)
    trial = m.experiments / "runs/mapgpt/p"
    report = json.loads((trial / "report.json").read_text())
    check = report["start_verification"]["body"]
    assert status == episode.EXIT_OK and report["status"] == "PLACEMENT_ONLY_OK", report.get("error")
    assert check["reported"] == check["expected"] == robots.run_body(body, "kinematic").expected
    run = json.loads(next((trial / "harness").rglob("run.json")).read_text())
    assert run["session"]["body"]["name"] == body and report["body"]["name"] == body
    config = trial / "evaluation" / "sim_config.json"
    if body == "isolation_point":           # the body's requirement, given to the server in the run's own config
        assert json.loads(config.read_text()) == {"executor": {"safety_enabled": False}}
        assert run["sim_config"]["executor"]["safety_enabled"] is False
    else:
        assert not config.exists()


BODY_PLUGIN = """
from mapnav_eval.sim.bodies import BodySpec, register
from mapnav_eval.sim.kinematic import KinematicBackend


class PluginBackend(KinematicBackend):
    BACKEND_NAME = "test_runner_plugin_kinematic"


register(BodySpec(name="test_runner_plugin_body", description="a body only a plug-in registers",
                  build=lambda r: PluginBackend(),
                  backend_names={"kinematic": "test_runner_plugin_kinematic", "isaac": "test_runner_plugin_isaac"}))
"""


def test_a_body_a_plugin_registers_runs_with_plugin(built_inputs, tmp_path, monkeypatch):
    """The runner imports the plug-in before it resolves the body, the server imports it too (PYTHONPATH), and the
    start check requires both to have loaded the same file."""
    import shutil
    from mapnav_eval.sim import bodies
    monkeypatch.setattr(bodies, "_REGISTRY", dict(bodies._REGISTRY))       # the plug-in's body leaves with the test
    plugins = tmp_path / "plugins"
    plugins.mkdir()
    (plugins / "runner_test_body_plugin.py").write_text(BODY_PLUGIN)
    monkeypatch.syspath_prepend(str(plugins))
    monkeypatch.setenv("PYTHONPATH", str(plugins))
    folders = tmp_path / "bodies"
    shutil.copytree(robots.BODIES, folders)
    (folders / "test_runner_plugin_body").mkdir()
    (folders / "test_runner_plugin_body" / "body.json").write_text(json.dumps({
        "schema": "mapnav.body/1", "body": "test_runner_plugin_body", "summary": "a test body", "kind": "same_as",
        "same_as": "point", "why": "a test"}))
    monkeypatch.setattr(robots, "BODIES", folders)
    world = tmp_path / "world.json"
    world.write_text(json.dumps({"solids": [], "ground_z0": 0.0}))
    m = machine_mod.Machine(experiments=tmp_path / "experiments")
    with pytest.raises(episode.Refused, match="test_runner_plugin_body"):          # without the plug-in
        episode.make_spec("mapgpt", EPISODE, m, purpose="diagnostic", mode="placement", body="test_runner_plugin_body")
    spec = episode.make_spec("mapgpt", EPISODE, m, purpose="diagnostic", mode="placement", run_name="plug",
                             body="test_runner_plugin_body", plugins=["runner_test_body_plugin"])
    status = episode.execute(spec, m, inputs_root=built_inputs, sim=episode.Sim.kinematic(world), log=lambda s: None)
    report = json.loads((m.experiments / "runs/mapgpt/plug/report.json").read_text())
    assert status == episode.EXIT_OK and report["status"] == "PLACEMENT_ONLY_OK", report.get("error")
    check = report["start_verification"]
    assert check["body"]["reported"] == check["body"]["expected"] == {"backend": "test_runner_plugin_kinematic"}
    assert check["plugins"]["expected"] == check["plugins"]["reported"] == report["plugins"]
    assert [p["module"] for p in report["plugins"]] == ["runner_test_body_plugin"] and spec.plugins == (
        "runner_test_body_plugin",)
    assert report["sim"]["server_args"][report["sim"]["server_args"].index("--plugin") + 1] == "runner_test_body_plugin"
    other = tmp_path / "other_plugins"                     # the server finds another file under the same module name
    other.mkdir()
    (other / "runner_test_body_plugin.py").write_text(BODY_PLUGIN + "\n# not the runner's file\n")
    monkeypatch.setenv("PYTHONPATH", str(other))
    spec = dataclasses.replace(spec, run_name="plug_other")
    episode.execute(spec, m, inputs_root=built_inputs, sim=episode.Sim.kinematic(world), log=lambda s: None)
    report = json.loads((m.experiments / "runs/mapgpt/plug_other/report.json").read_text())
    check = report["start_verification"]["plugins"]
    assert report["status"] == "PLACEMENT_REJECTED" and check["expected"] != check["reported"], report.get("error")


def test_the_server_inherits_the_runs_gpu_lock(built_inputs, tmp_path, monkeypatch):
    """An Isaac run hands the lock it holds (the profile's lock file, not the harness's default) and its machine paths
    to the server, and writes neither into the runner's own environment (which the method's would start from)."""
    import mapnav_eval.sim as harness_sim
    seen = {}

    class Servers:                       # records what the runner gives the server, then stops the run
        def __init__(self, run_config, args, log_dir, **launch_kw):
            seen.update(launch_kw)
            raise RuntimeError("stopped before any server starts")

    monkeypatch.setattr(harness_sim, "EpisodeServers", Servers)
    m = machine_mod.Machine(experiments=tmp_path / "experiments", gpu_lock=tmp_path / "gpu.lock")
    spec = episode.make_spec("mapgpt", EPISODE, m, purpose="diagnostic", mode="placement", run_name="lock")
    sim = episode.Sim("isaac", ("--area-manifest", str(tmp_path / "manifest.json")), sys.executable,
                      (("MAPNAV_GO2_USD", str(tmp_path / "go2.usd")),))
    monkeypatch.delenv("MAPNAV_GO2_USD", raising=False)
    assert episode.execute(spec, m, inputs_root=built_inputs, sim=sim, log=lambda s: None) == episode.EXIT_FAILED
    assert Path(seen["gpu_lock"].path) == tmp_path / "gpu.lock" and "pass_fds" not in seen
    assert seen["env"] == {"MAPNAV_GO2_USD": str(tmp_path / "go2.usd")} and "MAPNAV_GO2_USD" not in os.environ
    assert seen["ready_timeout_s"] == 300 and "start_allowance_s" not in seen      # its manifest declares no start


def _launch_of(sim, tmp_path, monkeypatch) -> dict:
    """What the runner gives the server launch of ``sim`` (``episode_servers``), nothing started."""
    import mapnav_eval.sim as harness_sim
    seen = {}

    class Servers:
        def __init__(self, run_config, args, log_dir, **launch_kw):
            seen.update(launch_kw)

    monkeypatch.setattr(harness_sim, "EpisodeServers", Servers)
    tmp_path.mkdir(parents=True, exist_ok=True)
    episode.episode_servers(sim, robots.run_body("point", sim.backend), types.SimpleNamespace(setting="U"),
                            start_table=tmp_path / "start.json", runs_root=tmp_path / "runs",
                            truth={"gt_directory": tmp_path / "gt", "area_frame": tmp_path / "frame.json"},
                            config_dir=tmp_path, log_dir=tmp_path / "log", hold=None)
    return seen


def test_a_stage_that_allows_a_longer_start_is_waited_for_that_long(tmp_path, monkeypatch):
    """A stage's manifest may allow its server a longer start than SERVER_READY_TIMEOUT_S (``start_allowance``, a
    GRScenes home's 600 s): the runner waits that long for it and records it; a stage that declares none is waited for
    exactly SERVER_READY_TIMEOUT_S (300 s), as before; a declaration of another form is refused."""
    from mapnav_eval.scenes import grscenes
    home = grscenes.START_ALLOWANCE["home"]
    plain, h2 = tmp_path / "plain.json", tmp_path / "h2.json"
    plain.write_text(json.dumps({"isaac_stage": str(tmp_path / "c.usd")}))
    h2.write_text(json.dumps({"isaac_stage": str(tmp_path / "h2" / "stage.usd"), "start_allowance": home}))
    m = machine_mod.Machine(area_manifests={"C": plain, "mlH2": h2}, go2_usd=tmp_path / "go2.usd")
    c, slow = episode.Sim.isaac(m, "C"), episode.Sim.isaac(m, "mlH2")
    assert c.start_allowance is None and c.ready_timeout_s is episode.SERVER_READY_TIMEOUT_S == 300
    assert slow.start_allowance == home and slow.ready_timeout_s == home["server_ready_s"] == 600.0
    assert _launch_of(c, tmp_path, monkeypatch)["ready_timeout_s"] == 300
    launch = _launch_of(slow, tmp_path, monkeypatch)
    assert launch["ready_timeout_s"] == 600.0 and "start_allowance_s" not in launch   # the shim's, on a site only
    short = dataclasses.replace(slow, start_allowance={"server_ready_s": 120.0, "source": "a small stage"})
    assert short.ready_timeout_s == 300.0                                 # never shorter than the runner's own
    assert episode.stage_start_allowance(tmp_path / "missing.json") is None and episode.stage_start_allowance(None) \
        is None
    for bad in ({"server_ready_s": 600}, {"server_ready_s": 0, "source": "x"}, {"server_ready_s": "600", "source": "x"},
                {"server_ready_s": 600, "source": " "}, {"server_ready_s": True, "source": "x"},
                {"server_ready_s": 600, "source": "x", "more": 1}, 600):
        h2.write_text(json.dumps({"isaac_stage": "x", "start_allowance": bad}))
        with pytest.raises(episode.Refused, match="declares a start allowance that is not"):
            episode.Sim.isaac(m, "mlH2")


def test_a_bim_stage_is_waited_for_its_familys_start_allowance(tmp_path, monkeypatch):
    """A BIM stage's manifests are pinned and declare no start allowance: the runner waits its family's,
    ``mapnav_eval.scenes.bim.START_ALLOWANCE`` (900 s, DECISIONS fw-59), in place of its own 300 s, and gives it to
    the launch; a manifest's own declaration still comes first, and a manifest of another family or of none keeps the
    runner's 300 s."""
    from mapnav_eval.scenes import bim
    allowed = bim.START_ALLOWANCE
    assert set(allowed) == {"server_ready_s", "source"} and allowed["server_ready_s"] == 900.0
    assert "fw-59" in allowed["source"]
    scene = {"scene": "bim:bimctrF1@W0+plates", "family": bim.FAMILY}
    stage, own, other = tmp_path / "bim.json", tmp_path / "own.json", tmp_path / "other.json"
    stage.write_text(json.dumps({"isaac_stage": str(tmp_path / "root.usda"), "mapnav_scene": scene}))
    declared = {"server_ready_s": 1200.0, "source": "a stage's own measurement"}
    own.write_text(json.dumps({"isaac_stage": "x", "mapnav_scene": scene, "start_allowance": declared}))
    other.write_text(json.dumps({"isaac_stage": "x", "mapnav_scene": {"scene": "grscenes:home_1", "family": "grscenes"}}))
    assert episode.stage_start_allowance(stage) == allowed
    assert episode.stage_start_allowance(own) == declared
    assert episode.stage_start_allowance(other) is None
    m = machine_mod.Machine(area_manifests={"C": stage, "D": other}, go2_usd=tmp_path / "go2.usd")
    slow, plain = episode.Sim.isaac(m, "C"), episode.Sim.isaac(m, "D")
    assert slow.start_allowance == allowed and slow.ready_timeout_s == 900.0
    assert plain.start_allowance is None and plain.ready_timeout_s == 300
    assert _launch_of(slow, tmp_path / "slow", monkeypatch)["ready_timeout_s"] == 900.0
    assert _launch_of(plain, tmp_path / "plain", monkeypatch)["ready_timeout_s"] == 300
    assert bim.start_allowance(None) is None and bim.start_allowance({"isaac_stage": "x"}) is None


def test_the_run_simulator_configuration(tmp_path):
    own = tmp_path / "cfg.json"
    own.write_text(json.dumps({"odom_log_hz": 5.0, "executor": {"safety_enabled": True}}))
    world = tmp_path / "world.json"
    point, iso = robots.run_body("capsule", "kinematic"), robots.run_body("isolation_point", "kinematic")
    free = dataclasses.replace(point, sim_config_requires={})
    assert episode.server_config(episode.Sim.kinematic(world), free) is None
    assert episode.server_config(episode.Sim.kinematic(world, own), free) == json.loads(own.read_text())
    point_needs = {"executor": {"safety_enabled": False}, "odom_noise": {"enabled": False}}
    assert episode.server_config(episode.Sim.kinematic(world), point) == point_needs
    assert episode.server_config(episode.Sim.kinematic(world), iso) == {"executor": {"safety_enabled": False}}
    assert episode.server_config(episode.Sim.kinematic(world, own), point) == {     # the body's requirement wins
        "odom_log_hz": 5.0, **point_needs}
    assert episode.server_config(episode.Sim.kinematic(world, own), iso) == {
        "odom_log_hz": 5.0, "executor": {"safety_enabled": False}}


def test_the_run_config_of_each_setting():
    from mapnav_eval.provenance import area_rule_identity
    frame = truth.files("C")["area_frame"]
    m = machine_mod.Machine()
    u = episode.run_config(episode.make_spec("mapgpt", EPISODE, m, models=pin.named("mapgpt")), frame)
    k = episode.run_config(episode.make_spec("mapgpt", EPISODE, m, purpose="diagnostic", setting="K"), frame)
    assert (u.method, u.setting, u.oracle_channels, u.purpose, u.split) == ("mapgpt", "U", (), "comparison", "dev")
    assert (k.setting, k.oracle_channels, k.purpose) == ("K", ("start_pose",), "diagnostic")
    assert u.area_rule_sha256 == area_rule_identity(str(frame))["area_rule_sha256"] == k.area_rule_sha256
    assert u.episode_isolation == "process" and u.memory_mode == "frozen"
    assert u.rig_sha256 == k.rig_sha256 == load_rig("centre").sha256             # no --rig: the body's rig
    assert u.episode_caps() == {**TABLE_CAPS, "max_sim_time_s": None}          # the cap table's, for every purpose
    assert k.episode_caps() == {**TABLE_CAPS, "max_sim_time_s": None}
    assert u.walk_cap_rule == k.walk_cap_rule == WALK_CAP_RULE


def _slow_rsync(folder: Path, sleep_s: float) -> Path:
    """An rsync that waits ``sleep_s`` before this machine's rsync: a slow site's copy-back."""
    real = shutil.which("rsync")
    folder.mkdir(parents=True, exist_ok=True)
    exe = folder / "rsync"
    exe.write_text(f'#!/bin/sh\nsleep {sleep_s}\nexec {real} "$@"\n')
    exe.chmod(0o755)
    return folder


@pytest.mark.parametrize("on_site", [False, True])
def test_a_server_killed_under_the_method_is_the_simulators_failure(cpu_run, tmp_path, monkeypatch, on_site):
    """The simulator dies during the method: SIMULATOR_FAILED, never the method's failure, here and on a site, where
    the shim lives on for seconds after the server (its final copy-back, slow here) while the harness already knows
    the server's exit status."""
    monkeypatch.setenv("PATH", f"{_slow_rsync(tmp_path / 'bin', 3)}{os.pathsep}{os.environ['PATH']}")
    status, report, trial = cpu_run(TRUE_START_NODE, outcome="kill_server",
                                    site=loopback_site(tmp_path) if on_site else None)
    assert report["status"] == "SIMULATOR_FAILED", (report["status"], report.get("truth_dump"))
    killed = 128 + 9 if on_site else -9                # a site reports signal N as 128 + N, as a shell does
    assert report["truth_dump"] == {"error": {"type": "SimCrashed", "message": f"server exit status {killed}"}}
    assert report["method_exit_status"] != 0
    if on_site:                                          # the shim's final copy-back, in the report
        assert report["sim"]["site"]["copy_back"] == {"complete": True, "detail": "complete"}
    else:
        assert "site" not in report["sim"]


def test_a_server_whose_exit_a_site_reports_late_is_still_the_simulators_failure(tmp_path):
    """The method exits on SimCrashed before the site's EXIT reaches the shim: the truth dump fails on a server whose
    status is not known yet, and the runner waits for it (``ServerHandle.wait_status``) instead of reading the poll
    once, so the episode is the simulator's failure, never the method's."""
    class LateServer:
        def poll(self):
            return None                                   # the shim has no record yet

        def wait_status(self):
            return 137                                    # ... it comes within crash_wait_s

    class GoneChannel:
        def dump_truth(self, *a, **kw):
            raise RuntimeError("connection to the simulator server lost during 'dump_truth'")
    end, dump = episode.truth_and_server_end(GoneChannel(), LateServer(), tmp_path / "trace", {}, {"nodes": {}})
    assert end == 137 and dump == {"error": {"type": "SimCrashed", "message": "server exit status 137"}}

    class LiveServer(LateServer):
        ended = False

        def wait_status(self):
            return None                                   # alive: the dump's own error stands, and the server is ended

        def end_hung(self):
            self.ended = True
    live = LiveServer()
    end, dump = episode.truth_and_server_end(GoneChannel(), live, tmp_path / "trace", {}, {"nodes": {}})
    assert end is None and dump["error"]["type"] == "RuntimeError" and dump["server_killed"] and live.ended
    assert episode.simulator_failed(end, dump)           # a live server whose dump failed was killed: O41


def test_a_server_that_hangs_under_the_method_is_killed_and_is_the_simulators_failure(cpu_run, monkeypatch):
    """The simulator hangs during the method (frozen here) and the method ends without a result: the truth dump finds
    the server silent, the runner kills it, and the run is SIMULATOR_FAILED, never the method's failure (owner
    decision O41); with no truth trace it has no record, so its episode is run again as a new run."""
    monkeypatch.setattr(lease, "TRUTH_DUMP_TIMEOUT_S", 3.0)         # the lease stage ends the server
    status, report, trial = cpu_run(TRUE_START_NODE, outcome="hang_server")
    assert report["status"] == "SIMULATOR_FAILED", (report["status"], report.get("truth_dump"))
    assert report["truth_dump"] == {"server_killed": True,
                                    "error": {"type": "Timeout", "message": "no truth dump in 3.0 s"}}
    assert status != 0 and not (trial / "evaluation" / "episode_record.json").exists()


def test_a_server_hung_under_a_waiting_method_is_killed_within_the_watchdog_s_time(cpu_run, monkeypatch):
    """A step that never returns (the PhysX cylinder hang holds the server's GIL, round 2 I6), frozen here, while the
    method waits on its call with no timeout of its own: the watchdog stops the method after its stall limit, the truth
    dump finds the server silent and the runner kills it, all within the stall limit plus the dump's timeout (and the
    method's stop), and the run is the simulator's failure (O41), never the method's."""
    import time as _time
    monkeypatch.setattr(lease, "TRUTH_DUMP_TIMEOUT_S", 3.0)
    t0 = _time.monotonic()
    status, report, trial = cpu_run(TRUE_START_NODE, outcome="hang_server_blocked", watchdog_stall_s=2.0)
    took = _time.monotonic() - t0
    assert report["status"] == "SIMULATOR_FAILED", (report["status"], report.get("watchdog"), report.get("truth_dump"))
    assert report["truth_dump"] == {"server_killed": True,
                                    "error": {"type": "Timeout", "message": "no truth dump in 3.0 s"}}
    assert report["watchdog"]["limit_s"] == 2.0
    assert status != 0 and not (trial / "evaluation" / "episode_record.json").exists()
    assert took < 45.0, took              # the stall limit, the method's prompt stop, the dump's 3 s and the run around them


def test_a_dump_its_kill_ends_late_keeps_the_timeout_it_had(tmp_path, monkeypatch):
    """A dump still running when its time is up: the runner kills the server, and the dump's worker, which the kill
    ends late (its connection reset), cannot change the outcome recorded: the timeout (a race named two hung runs'
    dumps SimCrashed)."""
    monkeypatch.setattr(lease, "TRUTH_DUMP_TIMEOUT_S", 0.2)
    killed, workers = threading.Event(), []

    class HungChannel:
        def dump_truth(self, *a, **kw):
            workers.append(threading.current_thread())
            killed.wait(10)
            raise RuntimeError("connection to the simulator server lost during 'dump_truth'")

    class HungServer:
        def poll(self):
            return None

        def wait_status(self):
            return None

        def end_hung(self):
            killed.set()
    end, dump = episode.truth_and_server_end(HungChannel(), HungServer(), tmp_path / "trace", {}, {"nodes": {}})
    workers[0].join(10)                                   # the worker has written its error by now
    assert end is None and dump == {"server_killed": True,
                                    "error": {"type": "Timeout", "message": "no truth dump in 0.2 s"}}
    assert episode.simulator_failed(end, dump) and not episode.simulator_failed(None, {"ok": True})
    assert episode.simulator_failed(137, None) and not episode.simulator_failed(None, None)


def test_a_site_with_no_room_ends_the_run_busy_not_failed(cpu_run, tmp_path, monkeypatch):
    """A server that could not start for lack of room on its site (the client's SimCrashed, exit status 75, phase
    startup: the shim's status for a taken cap or lock, or srun's --immediate passing) ends the run with EXIT_BUSY and
    report.json's status SIM_BUSY (MAINTAINING.md rule 3.7), not FAILED and 1; the folder stays, no episode record."""
    from mapnav_eval.sim import SimCrashed, launch
    from mapnav_runner.exits import EXIT_BUSY

    def no_room(*args, log_path=None, **kw):
        raise SimCrashed(f"simulator server exited with 75 before it was ready (log: {log_path})", 75, log_path,
                         phase="startup")
    monkeypatch.setattr(launch, "launch_server", no_room)
    status, report, trial = cpu_run(TRUE_START_NODE, site=loopback_site(tmp_path))
    assert status == EXIT_BUSY == 75 and report["status"] == episode.SIM_BUSY == "SIM_BUSY", report
    assert report["error"]["type"] == "SimCrashed" and report["sim"]["site"]["name"] == "loopback-runner"
    for record in ("episode_record.json", "score_inputs.json"):                  # nothing ran: nothing to count
        assert not (trial / "evaluation" / record).exists(), record


def test_a_site_setting_its_login_node_shows_is_refused_before_the_run_exists(cpu_run, tmp_path):
    """A site whose python does not exist (a setting its login node shows: the preflight, ``site_preflight``) is
    refused in one line before the run's folder is made (the CLI's exit 2), not a FAILED run (it was, exit 1)."""
    site = loopback_site(tmp_path, python="/nonexistent/isaac/python")
    with pytest.raises(episode.Refused, match="the site loopback-runner cannot run it:\n  - the site's python "
                                              "/nonexistent/isaac/python is not executable"):
        cpu_run(TRUE_START_NODE, site=site)
    assert not (tmp_path / "experiments" / "runs").exists()                  # no run folder


def test_a_launch_that_fails_on_a_site_is_still_recorded_as_remote(cpu_run, tmp_path):
    """A launch that fails only once it runs (a python the login node sees, which cannot run the host) is the run's
    FAILED, recorded as remote, its reason in report.json."""
    site = loopback_site(tmp_path, python="/bin/false")
    status, report, trial = cpu_run(TRUE_START_NODE, site=site)
    assert status != 0 and report["sim"]["site"]["name"] == "loopback-runner", report
    assert report["status"] == "FAILED" and report["error"]["type"] == "SimCrashed", report["error"]
    assert report["sim"]["site"]["sha256"] == file_sha256(trial / "evaluation" / episode.SITE_FILE)


def test_the_report_keeps_which_parse_the_method_used(tmp_path):
    """report.json's ``method_map_parse``: the method's own record of its parse (``map_parse.json``), and whether it is
    the parse the evaluation side places (its node table's topology); none when the method wrote none."""
    from mapnav_toolkit import map_parse
    from mapnav_runner.paths import REPO as REPO_ROOT
    level_map = REPO_ROOT / "data/maps/area_C/L2/map.png"
    written = map_parse.parse_map(level_map, allow_model_calls=False).write_record(tmp_path)
    table = {"topology_sha256": file_sha256(REPO_ROOT / "data/areas/area_C/L2/prior/topology.json")}
    used = episode.method_map_parse(tmp_path, table)
    assert used["placed_by_evaluation"] is True and used["key"]["map_image_sha256"] == map_parse.sha256_of(level_map)
    assert used == {**json.loads(written.read_text()), "placed_by_evaluation": True}
    assert episode.method_map_parse(tmp_path, {"topology_sha256": "0" * 64})["placed_by_evaluation"] is False
    assert episode.method_map_parse(tmp_path / "none", table) is None


# ----- whole episodes of the reference bounds (harnesses/reference/) on the CPU point carrier ---------------------------
# The real harnesses, started by the runner's own builder, walk with the toolkit's real adapter and point controller; the
# adapter's RGB semantics are two stand-in model families a method plug-in registers (their "models" answer at once:
# confident sidewalk, no detection), so no model file is loaded and no model is called. No --allow-model-calls is given.
BOUNDS_FAMILY_PLUGIN = conformance.STAND_IN_PERCEPTION       # the conformance trip's stand-in families (one copy)


@pytest.fixture
def bounds_run(tmp_path, monkeypatch, hub_model):
    """``bounds_run(harness, setting=None, run_name="b1")``: one full episode of a reference bound on the CPU point
    carrier, with the stand-in semantics; returns (exit status, report, run folder)."""
    from mapnav_toolkit import semantic_families
    folder = tmp_path / "method_plugins"
    folder.mkdir()
    (folder / "runner_bounds_family_plugin.py").write_text(BOUNDS_FAMILY_PLUGIN)
    monkeypatch.syspath_prepend(str(folder))
    monkeypatch.setattr(semantic_families, "_REGISTRY", {role: dict(families) for role, families
                                                         in semantic_families._REGISTRY.items()})
    cache, config = tmp_path / "hub", tmp_path / "semantics" / "semantics.json"
    config.parent.mkdir()
    config.write_text(json.dumps({
        "device": "cpu",
        "segmentation": {"name": "org/seg-model@" + "a" * 40, "architecture": "bounds_test_segmenter",
                         "files_sha256": hub_model(cache, "org/seg-model", {"config.json": "{}"}),
                         "label_map": {"sidewalk": "pedestrian_surface"}, "minimum_probability": 0.5},
        "detection": {"name": "org/det-model@" + "a" * 40, "architecture": "bounds_test_detector",
                      "files_sha256": hub_model(cache, "org/det-model", {"config.json": "{}"}),
                      "queries": [{"text": "a person", "category": "person"}], "minimum_score": 0.2, "nms_iou": 0.5,
                      "maximum_objects": 8}}))
    monkeypatch.setattr(inputs, "SEMANTICS_CONFIG", config)
    world, cfg = tmp_path / "world.json", tmp_path / "cfg.json"
    world.write_text(json.dumps({"solids": [], "ground_z0": 0.0}))
    cfg.write_text(json.dumps({"rig": small_rig_document()}))
    for provider in PROVIDERS.values():
        monkeypatch.delenv(provider.key_env, raising=False)
    m = machine_mod.Machine(experiments=tmp_path / "experiments", method_python=sys.executable, model_cache=cache)

    def make(harness, setting=None, run_name="b1", *, stand_in=False, cpu_flag=False, **chosen):
        """``stand_in``: the harness's frontier model is a stand-in executable (``chosen``'s ``executables``): the
        runner's authorization, which no model call follows. ``cpu_flag``: the run asks for the CPU world itself
        (``--sim kinematic``) and gets the runner's flat world, not this fixture's."""
        spec = episode.make_spec(harness, EPISODE, m, purpose="diagnostic", mode="full", run_name=run_name,
                                 setting=setting, method_plugins=["runner_bounds_family_plugin"],
                                 rig=str(write_small_rig(tmp_path)),               # the simulator config's small rig
                                 **({"sim": "kinematic"} if cpu_flag else {}), **chosen)
        status = episode.execute(spec, m, inputs_root=None, log=lambda s: None, allow_model_calls=stand_in,
                                 sim=None if cpu_flag else episode.Sim.kinematic(world, cfg))
        trial = m.experiments / "runs" / harness / run_name
        return status, json.loads((trial / "report.json").read_text()), trial
    yield make
    sys.modules.pop("runner_bounds_family_plugin", None)


def _scored(trial):
    from mapnav_eval.score import validate
    rec = json.loads((trial / "evaluation" / "episode_record.json").read_text())
    assert validate(rec) == []
    return rec


def test_a_whole_oracle_route_episode_reaches_the_goal_through_the_relay(bounds_run):
    """The upper bound on the point carrier: its truth only through the relay (every read logged on the evaluation
    side, the channels pose and map only), the reference route walked with the shared controller, arrival declared
    within the scorer's radius; the record names the oracle row's setting and channels, and no model was called."""
    status, report, trial = bounds_run("oracle_route")
    assert status == episode.EXIT_OK and report["status"] == "COMPLETED", report.get("error") or report.get(
        "method_failure")
    assert report["method_exit_status"] == 0 and "--allow-model-calls" in report["method_command"]
    sock = report["method_command"][report["method_command"].index("--oracle-socket") + 1]
    assert sock == report["oracle"]["socket"] and not Path(sock).exists()                 # the relay is gone
    assert report["run_config"]["setting"] == "oracle-route" and report["run_config"]["oracle_channels"] == [
        "pose", "map"]
    reads = [json.loads(line) for line in (trial / "evaluation" / "oracle_reads.jsonl").read_text().splitlines()]
    assert {r["channel"] for r in reads} == {"pose", "map"} and reads[0]["channel"] == "map"
    assert report["oracle"]["reads"] == {"map": 1, "pose": len(reads) - 1}
    result = report["method_result"]
    assert result["oracle_reads"] == len(reads) and result["termination"] == "arrived"
    e = report["evaluation"]
    assert e["declared_arrival"] and e["init_ok"] and e["success"] and e["success_outer_zone"]
    assert e["d_footprint_m"] <= e["success_zones"]["headline_m"] and e["setting"] == "oracle-route"
    # the scorer's path (the true trajectory) and the controller's odometry walk agree to a few percent
    assert e["path_length_m"] == pytest.approx(result["walked_m"], rel=0.05) and e["spl"] > 0.8
    rec = _scored(trial)
    assert rec["ids"]["setting"] == "oracle-route" and rec["ids"]["oracle_channels"] == ["pose", "map"]
    assert rec["ids"]["models"] == {} and rec["cost"]["calls"] == 0 and rec["cost"]["usd_list_equiv"] == 0.0
    assert rec["failure_class"] is None and rec["outcome"]["end_reason"] == "arrived"
    console = (trial / "method-console.log").read_text()
    assert "Traceback" not in console and not (trial / "method" / "execution" / "jev_calls").exists()
    report_text = (trial / "report.json").read_text()
    assert "oracle_token" not in report_text and "MAPNAV_ORACLE_TOKEN" not in report_text


@pytest.mark.parametrize("setting", ["K", "U"])
def test_a_whole_random_walk_episode_is_its_seeds(bounds_run, setting):
    """The lower bound on the point carrier: its run's seed (``method_seed``: derived from the episode's public seed,
    never that seed itself) reaches it, its actions are that seed's, and the
    same seed gives the same trip on the stand-in simulator (the same actions, the same end); in U it reads no map and
    never localizes on one (its contract declares map_free), so the runner records the start check as not applicable,
    never as passed: the episode completes and its success is its arrival alone; in K its start is given."""
    import random
    status, report, trial = bounds_run("random_walk", setting=setting, run_name=f"{setting}1")
    again_status, again, again_trial = bounds_run("random_walk", setting=setting, run_name=f"{setting}2")
    result = report["method_result"]
    seed = report["method_command"][report["method_command"].index("--seed") + 1]
    row = episode.episode_row(spec_of(report["config"]))
    assert int(seed) == episode.method_seed(row) == result["seed"] != row["public"]["seed"]
    rng = random.Random(int(seed))       # the published rule, written out here: uniform over the four, random() alone
    assert result["actions"] == [("forward", "turn_left", "turn_right", "stop")[int(rng.random() * 4)]
                                 for _ in result["actions"]]
    assert result["termination"] in ("stopped", "action_budget", "episode_ended")
    assert again["method_result"]["actions"] == result["actions"]
    last = [json.loads((t / "evaluation" / "trace" / "trajectory.jsonl").read_text().splitlines()[-1])
            for t in (trial, again_trial)]
    assert [(r["x"], r["y"], r["yaw_deg"]) for r in last][0] == [(r["x"], r["y"], r["yaw_deg"]) for r in last][1]
    rec = _scored(trial)
    assert rec["ids"]["setting"] == setting and rec["cost"]["calls"] == 0 and rec["ids"]["models"] == {}
    if setting == "U":
        assert status == again_status == episode.EXIT_OK and report["status"] == "COMPLETED"
        assert report["init_gate"]["status"] == "not_applicable" and report["init_gate"]["pass"] is None
        assert json.loads((trial / "evaluation" / "init_gate.json").read_text()) == report["init_gate"]
        assert report["setting"]["start_check"] == "not_applicable"
        assert report["setting"]["reason"] == "map-free: no localization on a map"
        assert report["evaluation"]["init_ok"] is None and report["evaluation"]["start_check"] == "not_applicable"
        assert rec["localization"]["initial"]["gate"]["status"] == "not_applicable"
        assert rec["outcome"]["success"] is (report["evaluation"]["declared_arrival"]
                                             and report["evaluation"]["d_footprint_m"] <= 3.0)
        assert report["method_failure"] is None and report["inputs_used"] == {"map": False, "start_pose": False}
    else:
        assert status == again_status == episode.EXIT_OK and report["status"] == "COMPLETED"
        assert report["evaluation"]["init_ok"] is True
        assert report["evaluation"]["d_footprint_m"] == pytest.approx(again["evaluation"]["d_footprint_m"])
    assert "--start-pose-map" in report["method_command"] if setting == "K" else "--start-pose-map" not in \
        report["method_command"]


def test_a_whole_trip_runs_on_the_cpu_world_the_run_asks_for_and_its_record_is_a_row_of_its_own(bounds_run):
    """``--sim kinematic`` (fw-8): a whole harness trip on the CPU kinematic world, its flat ground the runner's own
    (``episode.FLAT_WORLD``), no GPU slot taken; its record is labelled ``cpu kinematic world``, so it never pairs with
    a row run in Isaac Sim, and config.json says which simulator it asked for."""
    status, report, trial = bounds_run("random_walk", setting="U", run_name="cpu1", cpu_flag=True)
    assert status == episode.EXIT_OK and report["status"] == "COMPLETED", report.get("error")
    assert report["config"]["sim"] == "kinematic" and report["gpu_lock"] is None
    args = report["sim"]["server_args"]
    assert report["sim"]["backend"] == "kinematic" and args[args.index("--kinematic-world") + 1] == str(
        episode.FLAT_WORLD)
    assert report["run_config"]["row_label"] == episode.KINEMATIC_ROW_LABEL == "cpu kinematic world"
    assert _scored(trial)["ids"]["row_label"] == "cpu kinematic world"


def test_the_start_check_hands_the_loaded_identity_to_the_servers_pool(bounds_run, monkeypatch):
    """The pool's loaded-identity check is the pipeline's seam, not each caller's: after the reset the start check
    gives the episode's pool (``lease.ServerPool.admit``) the identity report.json records."""
    from mapnav_runner import lease
    admitted = []
    monkeypatch.setattr(lease.ColdPool, "admit", lambda self, key, identity: admitted.append((key, identity)))
    status, report, _ = bounds_run("random_walk", setting="U", run_name="admit")
    assert status == episode.EXIT_OK and report["loaded_identity"]
    assert [identity for _, identity in admitted] == [report["loaded_identity"]]
    assert isinstance(admitted[0][0], lease.PoolKey) and admitted[0][0].body == report["body"]["name"]


def test_a_cpu_run_is_diagnostic_and_takes_no_isaac_simulator(tmp_path):
    m = machine_mod.Machine(experiments=tmp_path / "experiments")
    with pytest.raises(episode.Refused, match=r"^SIM_NOT_COMPARABLE: a run on the CPU kinematic world is a diagnostic "
                                              r"run, its record labelled 'cpu kinematic world' and never compared; add "
                                              r"--purpose diagnostic, or run it in Isaac Sim \(--sim isaac\)"):
        episode.make_spec("random_walk", EPISODE, m, sim="kinematic")
    with pytest.raises(episode.Refused, match=r"^SIM_UNKNOWN: --sim 'gazebo' is not a simulator of the runner"):
        episode.make_spec("random_walk", EPISODE, m, purpose="diagnostic", sim="gazebo")
    spec = episode.make_spec("random_walk", EPISODE, m, purpose="diagnostic", mode="placement", sim="kinematic")
    isaac = episode.Sim("isaac", (), sys.executable)
    with pytest.raises(episode.Refused, match=r"^SIM_MISMATCH: the run asks for the CPU kinematic world \(--sim "
                                              r"kinematic\) but was given the isaac simulator"):
        episode.execute(spec, m, sim=isaac, log=lambda s: None)
    with pytest.raises(episode.Refused, match=r"^SIM_NO_GPU: --wait-gpu waits for this machine's GPU slot, and a run "
                                              r"on the CPU kinematic world \(--sim kinematic\) takes none; leave "
                                              r"--wait-gpu out"):
        episode.execute(spec, m, wait_gpu_s=30.0, log=lambda s: None)
    assert not (m.experiments / "runs").exists()
    assert "sim" not in episode.spec_record(episode.make_spec("random_walk", EPISODE, m, purpose="diagnostic"))


def test_a_map_free_run_that_breaks_its_declaration_is_a_failed_method(bounds_run, monkeypatch):
    """The runner holds a map-free harness's finished trip to its declaration (scoring.map_free_breach, asked with the
    trip's events and its picture check): a breach makes the run METHOD_FAILED, class C, naming it. The breach is
    stood in here (the random walk shows no model anything and never localizes); the check itself is
    test_gate_scoring's."""
    from mapnav_runner import scoring
    asked = []

    def breach(events, pictures):
        asked.append((events.name, pictures))
        return "the harness declares it reads no map (map_free) but localized on one (stand-in)"
    monkeypatch.setattr(scoring, "map_free_breach", breach)
    status, report, trial = bounds_run("random_walk", setting="U", run_name="breach")
    assert asked == [("events.jsonl", report["pictures_check"])]
    assert report["status"] == "METHOD_FAILED" and status == episode.EXIT_FAILED
    assert report["method_failure"] == "the harness declares it reads no map (map_free) but localized on one (stand-in)"
    rec = _scored(trial)
    assert rec["failure_class"] == "C" and rec["localization"]["initial"]["gate"]["status"] == "not_applicable"


def test_a_localization_free_run_in_u_has_no_start_check_and_is_held_to_its_declaration(bounds_run, monkeypatch):
    """A harness that reads the map but names no place on it (its contract declares localization_free) runs setting U
    with no start check: planned and recorded as not applicable with its own reason, the episode completes and its
    success is its arrival alone; after the trip the runner asks its events whether it localized
    (scoring.localization_breach), and a breach makes the run METHOD_FAILED, class C. The random walk stands in for
    such a harness (its declarations replaced: it reads the map and names no place on it); the check itself is
    test_gate_scoring's."""
    from mapnav_runner import designs, scoring
    monkeypatch.setattr(designs.Design, "map_free_in", lambda self, options=None: False)
    monkeypatch.setattr(designs.Design, "localization_free", property(lambda self: self.name == "random_walk"))
    reason = "localization-free: names no place on the map"
    assert episode.start_check_plan(designs.get("random_walk"), "U", {}) == (
        f"not_applicable: {reason} (the harness's contract declares localization_free)")
    asked, real = [], scoring.localization_breach
    monkeypatch.setattr(scoring, "localization_breach", lambda events: asked.append(events.name) or real(events))
    status, report, trial = bounds_run("random_walk", setting="U", run_name="place_free")
    assert asked == ["events.jsonl"] and report["method_failure"] is None
    assert status == episode.EXIT_OK and report["status"] == "COMPLETED"
    assert report["init_gate"]["status"] == "not_applicable" and report["init_gate"]["pass"] is None
    assert report["init_gate"]["reason"] == report["setting"]["reason"] == reason
    assert report["setting"]["source"].endswith("(the harness's contract declares localization_free)")
    rec = _scored(trial)
    assert rec["localization"]["initial"]["gate"]["reason"] == reason
    assert rec["outcome"]["success"] is (report["evaluation"]["declared_arrival"]
                                         and report["evaluation"]["d_footprint_m"] <= 3.0)
    breach = "the harness declares it names no place on the map (localization_free) but localized on it (stand-in)"
    monkeypatch.setattr(scoring, "localization_breach", lambda events: breach)
    status, report, trial = bounds_run("random_walk", setting="U", run_name="place_free_breach")
    assert report["status"] == "METHOD_FAILED" and status == episode.EXIT_FAILED
    assert report["method_failure"] == breach and _scored(trial)["failure_class"] == "C"


def test_mip_nav_runs_u_with_the_map_and_no_start_check(built_inputs, tmp_path):
    """mip_nav declares localization_free, and its default run localizes, optional and recorded (fw-19 in P24's point
    form, on by default since 0.8.0): setting U, the study's primary one, hands it the map, no start pose and the
    success radius, and plans no start check (not applicable, its own reason); a run of localize=no names no place on
    the map, as every run did before 0.8.0."""
    m = machine_mod.Machine(experiments=tmp_path / "experiments")
    spec = episode.make_spec("mip_nav", EPISODE, m, models=pin.named("mip_nav"), mode="dry-run", setting="U",
                             purpose="diagnostic")
    planned = episode.dry_run(spec, m, built_inputs)
    assert planned["start_check"].startswith("not_applicable: localization optional and recorded, fw-19")
    off = episode.make_spec("mip_nav", EPISODE, m, models=pin.named("mip_nav"), mode="dry-run", setting="U",
                            purpose="diagnostic", options={"localize": "no"})
    assert episode.dry_run(off, m, built_inputs)["start_check"] == (
        "not_applicable: localization-free: names no place on the map (the harness's contract declares localization_free)")
    assert planned["inputs_used"] == {"map": True, "start_pose": False}
    cmd = planned["method_command"]
    assert "--start-pose-map" not in cmd and cmd[cmd.index("--success-radius-m") + 1] == "3"
    assert [n for n in designs.DESIGNS_BY_NAME if designs.get(n).localization_free] == ["mip_nav"]


def test_a_blank_map_or_map_withheld_run_is_a_row_of_its_own(tmp_path):
    """A run that chooses its harness's blank_map_option or map_free_option reports its own row (its record's
    row_label), so that a results folder holding a ladder's no-map rung beside its L1 rung still joins (one config a
    row); a map run's row label is none."""
    m = machine_mod.Machine(experiments=tmp_path / "experiments")
    labels = {condition: episode.row_label(episode.make_spec(
        "mip_nav", EPISODE, m, models=pin.named("mip_nav"), mode="dry-run", setting="U", purpose="diagnostic",
        options={"map_condition": condition})) for condition in ("shown", "blank", "withheld")}
    assert labels == {"shown": None, "blank": "blank map", "withheld": "map withheld"}
    assert episode.row_label(episode.make_spec("random_walk", EPISODE, m, mode="dry-run", setting="U",
                                               purpose="diagnostic")) is None      # map-free by its contract


def test_a_routes_ablation_run_is_a_row_of_its_own_in_the_tables(tmp_path):
    """fw-22: mip_nav's contract declares its routes cells an ablation, so such a run's record carries its own row
    label and the row summaries give the main row and the ablation row apart; without the label the two configs would
    be one row, refused as mixed."""
    import copy
    from mapnav_eval import score
    from mapnav_eval.score import RowIdentityRefused, row_summaries
    m = machine_mod.Machine(experiments=tmp_path / "experiments")
    labels = {cell: episode.row_label(episode.make_spec(
        "mip_nav", EPISODE, m, models=pin.named("mip_nav"), mode="dry-run", setting="U", purpose="diagnostic",
        options={"cell": cell, "localize": "yes"})) for cell in ("map2world_minimal", "map2world_routes",
                                                                 "map2world_free_routes")}
    assert labels == {"map2world_minimal": None, "map2world_routes": "ablation cell=map2world_routes",
                      "map2world_free_routes": "ablation cell=map2world_free_routes"}
    assert episode.row_label(episode.make_spec(
        "mip_nav", EPISODE, m, models=pin.named("mip_nav"), mode="dry-run", setting="U", purpose="diagnostic",
        sim="kinematic", options={"cell": "map2world_routes", "localize": "yes"})) == \
        f"ablation cell=map2world_routes, {episode.KINEMATIC_ROW_LABEL}"
    meta = {"scorer": "s", "sha256": "s" * 64, "harness": {"tag": None, "commit": "c" * 40},
            "params": {"purpose": "diagnostic", "run_rules": {"episode_caps": {"max_walk_m": None,
                                                                               "max_sim_time_s": None}}}}

    def records(ablation_label):
        out = []
        for label, config in ((None, "a"), (ablation_label, "b")):
            for i in range(3):
                r = score.new_record(method="mip_nav", episode_id=f"e{i}", area="C", body="point",
                                     run_id=f"{config}{i}", seed=0, repeat=0, setting="U", row_label=label,
                                     map_level="L2", episode_set_key="es-" + "7" * 16,
                                     identity={"config_sha256": config * 64})
                r["outcome"].update(success=True, spl=1.0, end_reason="arrived")
                r["integrity"]["leak_scan"] = "clean"
                out.append(r)
        return out
    rows = row_summaries(records(labels["map2world_routes"]), {f"{c}{i}": copy.deepcopy(meta)
                                                                     for c in "ab" for i in range(3)})
    assert sorted(row["row_label"] or "" for row in rows) == ["", "ablation cell=map2world_routes"]
    with pytest.raises(RowIdentityRefused, match="config_sha256"):
        row_summaries(records(None), {f"{c}{i}": copy.deepcopy(meta) for c in "ab" for i in range(3)})


def test_the_row_label_reaches_the_record(bounds_run, monkeypatch):
    monkeypatch.setattr(episode, "row_label", lambda spec: "blank map")
    status, report, trial = bounds_run("random_walk", setting="U", run_name="labelled")
    assert status == episode.EXIT_OK and _scored(trial)["ids"]["row_label"] == "blank map"


def test_an_oracle_row_is_not_run_on_a_remote_site(tmp_path):
    """Its relay serves the method on this machine: a remote site is refused before the server starts."""
    from mapnav_eval.run_config import RunConfig
    rc = RunConfig(method="oracle_route", setting="oracle-route", oracle_channels=("pose", "map"),
                   purpose="diagnostic")
    sim = dataclasses.replace(episode.Sim.kinematic(tmp_path / "world.json"), site=loopback_site(tmp_path))
    with pytest.raises(ValueError, match="runs on this machine only"):
        episode.episode_servers(sim, robots.run_body("capsule", "kinematic"), rc, start_table=tmp_path / "s.json",
                                runs_root=tmp_path / "r", truth=truth.files("C"), config_dir=tmp_path,
                                log_dir=tmp_path / "log", hold=None)


def test_the_run_config_of_an_oracle_row_and_the_seed():
    from mapnav_eval.provenance import area_rule_identity
    frame = truth.files("C")["area_frame"]
    m = machine_mod.Machine()
    o = episode.run_config(episode.make_spec("oracle_route", EPISODE, m), frame)
    assert (o.setting, o.oracle_channels) == ("oracle-route", ("pose", "map"))
    assert o.area_rule_sha256 == area_rule_identity(str(frame))["area_rule_sha256"]
    k = episode.run_config(episode.make_spec("random_walk", EPISODE, m, setting="K"), frame)
    assert (k.setting, k.oracle_channels) == ("K", ("start_pose",))
    row = next(r for r in truth.read_episodes("C") if r["episode_id"] == EPISODE)
    assert row["public"]["seed"] == 1863939646 != episode.method_seed(row)   # never the simulator's (odometry) seed
    with pytest.raises(episode.Refused, match="runs in setting"):
        episode.make_spec("oracle_route", EPISODE, m, setting="K")


def test_a_seeded_method_s_seed_joins_the_repeat(built_inputs):
    """``method_seed(row, repeat)``: repeat k (0 too) the first 8 hex digits of sha256(f"{seed}:{k}") as an int, never
    the row's seed the simulator and its odometry noise are reset with; the same repeat always the same seed, different repeats different seeds; a
    repeat that is not a whole number from 0 is refused. The dry run of a repeat hands the method that seed."""
    import hashlib
    row = next(r for r in truth.read_episodes("C") if r["episode_id"] == EPISODE)
    seed = row["public"]["seed"]
    assert episode.method_seed(row) == episode.method_seed(row, 0) == int(hashlib.sha256(f"{seed}:0".encode())
                                                                          .hexdigest()[:8], 16) != seed
    assert episode.method_seed(row, 3) == int(hashlib.sha256(f"{seed}:3".encode()).hexdigest()[:8], 16)
    seeds = [episode.method_seed(row, k) for k in range(20)]
    assert seeds == [episode.method_seed(row, k) for k in range(20)] and len(set(seeds)) == 20
    for bad in (-1, 1.5, True, "1"):
        with pytest.raises(ValueError, match="whole number from 0"):
            episode.method_seed(row, bad)
    m = machine_mod.Machine()
    spec = episode.make_spec("random_walk", EPISODE, m, repeat=2)
    assert episode.prepare(spec, m, built_inputs, log=lambda s: None)["seed"] == episode.method_seed(row, 2) != seed


def test_no_run_needs_its_levels_parse_among_its_inputs():
    """P24: the start check reads the first localization's map point through the level's warp and G*, so no run in
    setting U or K needs its level's parse on the evaluation side (a level whose parse is pinned is still built in
    full; the owner, 28 Oct: only the map changes between levels); a labelled oracle row's relay reads the level's
    parse itself (O102: ``oracle_rows.parse_problem`` refuses a level without one, test_areas). The run's ground_share
    judge is built from area C's G* and warp for a run whose localizations are judged, and none for one that names no
    place."""
    from types import SimpleNamespace as Spec
    nav, random_walk = (designs.get(name) for name in ("mip_nav", "random_walk"))
    assert episode.PARSE_NEEDED is False and not hasattr(episode, "needs_parse")
    spec = Spec(setting="U", options={}, area="C", level="L1", episode_id=EPISODE)     # the default run localizes
    judge = episode.start_judge(nav, spec)
    assert judge.share == 0.05 and judge.warp_floor_m is None and len(judge.segments) > 0
    assert episode.start_judge(nav, Spec(setting="U", options={"localize": "no"}, area="C", level="L1",
                                         episode_id=EPISODE)) is None
    assert episode.start_judge(random_walk, Spec(setting="U", options={}, area="C", level="L1",
                                                 episode_id=EPISODE)) is None


def test_a_run_without_a_node_table_dumps_no_nodes_and_places_no_parse(tmp_path):
    """A map-only level's run (inputs.Inputs.level) has no node table: the truth dump keeps no nodes, and a parse the
    method recorded is not judged against one."""
    assert episode.world_nodes(None) is None
    (tmp_path / post_checks.MAP_PARSE_RECORD).write_text(json.dumps({"topology_sha256": "x"}))
    assert episode.method_map_parse(tmp_path, None)["placed_by_evaluation"] is None
    assert episode.method_map_parse(tmp_path, {"topology_sha256": "x"})["placed_by_evaluation"] is True


# ----- the installed plug-ins on every run (fw-6) -------------------------------------------------------------------
def test_every_run_records_the_installed_plugin_groups_outside_its_row_identity(cpu_run, tmp_path, monkeypatch):
    """report.json's ``plugin_groups`` is ``./mapnav plugins``' list: every group, each entry point with its
    distribution, version and hash; it is a record of the run, not a key its rows pair by."""
    from mapnav_eval import extensions
    from mapnav_eval.testing import fake_distribution
    site = tmp_path / "site"
    fake_distribution(site, "toy-metrics", "0.4", entry_points={"map2world.metrics": {"toy_metric": "toy_m:METRIC"}},
                      files={"toy_m.py": b"METRIC = None\n"})
    _, plain, _ = cpu_run(TRUE_START_NODE)
    monkeypatch.syspath_prepend(str(site))
    _, report, _ = cpu_run(TRUE_START_NODE, run_name="r2")
    assert set(report["plugin_groups"]) == {extensions.group_of(k) for k in extensions.KINDS}
    [toy] = report["plugin_groups"]["map2world.metrics"]
    assert (toy["name"], toy["distribution"], toy["version"]) == ("toy_metric", "toy-metrics", "0.4")
    assert toy["sha256"] == extensions.load("map2world.metrics", path=[str(site)])["toy_metric"].sha256
    assert plain["plugin_groups"]["map2world.metrics"] == [] and report["row_identity"] == plain["row_identity"]


def test_a_plugin_name_installed_twice_refuses_the_run_before_its_folder_exists(tmp_path, monkeypatch):
    from mapnav_eval.testing import fake_distribution
    for dist in ("first-toy", "second-toy"):
        fake_distribution(tmp_path, dist, entry_points={"map2world.seats": {"toy_seat": "toy:SEAT"}})
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(episode.Refused, match=r"plugin.duplicate: map2world.seats 'toy_seat' is "
                       r"declared by first-toy 1\.0 and by second-toy 1\.0"):
        episode.make_spec("random_walk", EPISODE, machine_mod.Machine(), purpose="diagnostic")


def test_an_unknown_body_is_refused_after_the_plugins_load_and_before_the_run_folder(tmp_path):
    """``./mapnav run --body`` has no fixed choices (a plug-in may add a body), so ``make_spec`` checks the name once
    the --plugin modules and the entry points have loaded, naming the bodies there are."""
    m = machine_mod.Machine(experiments=tmp_path / "experiments")
    with pytest.raises(episode.Refused, match=r"no robot body 'spot' \(bodies: \[.*'go2'"):
        episode.make_spec("random_walk", EPISODE, m, purpose="diagnostic", body="spot")
    assert not (tmp_path / "experiments").exists()


def _other_python(tmp_path, site=None, fail=False):
    """A method_python other than the runner's: a script that starts this Python with ``site`` on its path (another
    environment's installed plug-ins), or that fails."""
    script = tmp_path / "method-env" / "bin" / "python"
    script.parent.mkdir(parents=True)
    body = ("echo 'no module named mapnav_eval' >&2; exit 1" if fail else
            f'PYTHONPATH="{site}:$PYTHONPATH" exec {sys.executable} "$@"')
    script.write_text(f"#!/bin/sh\n{body}\n")
    script.chmod(0o755)
    return machine_mod.Machine(experiments=tmp_path / "experiments", method_python=str(script))


def test_the_perception_families_are_read_where_the_method_runs(tmp_path):
    """The perception families load in the method's process (``machine.method_python``), so the row identity names
    the ones installed there: the runner's own Python reads them in-process, another one is asked, and a Python that
    cannot answer refuses the run with the reason."""
    from mapnav_eval import extensions
    from mapnav_eval.testing import fake_distribution
    design = designs.get("random_walk")
    assert episode.method_perception(machine_mod.Machine(), design) == extensions.describe(kinds=("perception",))
    site = tmp_path / "method-site"
    fake_distribution(site, "toy-perception", "2.0", entry_points={"map2world.perception": {"detector.toy": "t:F"}},
                      files={"t.py": b"F = None\n"})
    found = episode.method_perception(_other_python(tmp_path, site), design)
    assert not (tmp_path / "experiments").exists()        # a temporary client: a dry run writes no cached one
    [toy] = found["map2world.perception"]
    assert (toy["name"], toy["distribution"], toy["version"]) == ("detector.toy", "toy-perception", "2.0")
    assert toy["sha256"] == extensions.load("map2world.perception", path=[str(site)])["detector.toy"].sha256
    assert "detector.toy" not in extensions.load("map2world.perception")     # not on the runner's path
    ready = {"perception_plugins": found}
    groups = episode._plugin_groups(ready)
    assert groups["map2world.perception"] == [toy] and set(groups) == {extensions.group_of(k) for k in extensions.KINDS}
    from mapnav_eval.score import run_identity
    plain = run_identity({"plugin_groups": extensions.describe(kinds=("perception",))})
    assert run_identity({"plugin_groups": found})["perception_sha256"] != plain["perception_sha256"]
    with pytest.raises(episode.Refused, match=r"cannot list its installed perception families.*exit status 1: no "
                                              r"module named mapnav_eval"):
        episode.method_perception(_other_python(tmp_path / "broken", fail=True), design)


def _a_cli(folder, version):
    path = folder / f"claude-{version}"
    path.write_text(f"#!/bin/sh\necho '{version} (Claude Code)'\n")
    path.chmod(0o755)
    return path


def test_a_comparison_run_on_a_cli_its_profile_does_not_pin_is_refused_by_the_drift(tmp_path):
    """fw-4: the machine profile pins each CLI backend by its native binary's sha256 and version; a comparison run on
    another one is refused before its folder exists, a diagnostic run is not, and the pinned one passes."""
    import hashlib
    pinned_cli, other_cli = _a_cli(tmp_path, "2.1.306"), _a_cli(tmp_path, "2.1.400")
    pin = {"claude": {"sha256": hashlib.sha256(pinned_cli.read_bytes()).hexdigest(), "version": "2.1.306"}}
    models = {"navigator": {"backend": "claude", "model": "claude-opus-5-5"}}
    m = machine_mod.Machine(experiments=tmp_path / "experiments", cli={"claude": other_cli}, cli_pins=pin)
    with pytest.raises(episode.Refused, match=r"^SEAT_PIN_DRIFT: a comparison run's CLI is not the one the machine "
                                              r"profile pins: claude \(.*claude-2\.1\.400\): sha256: pinned .*"
                                              r"version: pinned 2\.1\.306, found 2\.1\.400"):
        episode.make_spec("mapgpt", EPISODE, m, models=models)
    episode.make_spec("mapgpt", EPISODE, m, models=models, purpose="diagnostic")
    m = machine_mod.Machine(experiments=tmp_path / "experiments", cli={"claude": pinned_cli}, cli_pins=pin)
    assert episode.make_spec("mapgpt", EPISODE, m, models=models).executables == {"navigator": str(pinned_cli)}


def test_the_pin_check_and_the_row_identity_read_one_client_and_an_unnamed_one_is_refused(tmp_path):
    """fw-4: a CLI role's client is the run's CLI, else the one the contract names for its seat (``seat_clients``:
    mip_nav's bundled SDK CLI), else the seat's default; the pin check probes that same binary. A comparison run whose
    CLI seat runs a client nobody names is refused SEAT_CLIENT_UNNAMED (its row would pool every build); a diagnostic
    run records ``seat-default``."""
    import hashlib
    from mapnav_agent.seats.identity import SEAT_DEFAULT
    bundled = _a_cli(tmp_path, "2.1.306")
    roles = (types.SimpleNamespace(name="navigator", cli=True),)
    resolved = {"navigator": {"backend": "claude"}}
    named = types.SimpleNamespace(roles=roles, contract={"seats": {"claude": "mip:cc"},
                                                         "seat_clients": {"mip:cc": str(bundled)}})
    clients = episode.cli_clients(named, resolved, {})
    assert clients == {"navigator": ("claude", "mip:cc", str(bundled))}
    pin = {"claude": {"sha256": hashlib.sha256(bundled.read_bytes()).hexdigest(), "version": "2.1.400"}}
    m = machine_mod.Machine(experiments=tmp_path / "experiments", cli_pins=pin)
    with pytest.raises(ValueError, match=r"^SEAT_PIN_DRIFT: .*claude \(.*claude-2\.1\.306\): version: pinned "
                                         r"2\.1\.400, found 2\.1\.306"):
        episode.check_cli_clients(m, clients, "comparison")
    unnamed = types.SimpleNamespace(roles=roles, contract={"seats": {"claude": "mip:cc"}})
    clients = episode.cli_clients(unnamed, resolved, {})
    assert clients == {"navigator": ("claude", "mip:cc", None)}
    with pytest.raises(ValueError, match=r"^SEAT_CLIENT_UNNAMED: a comparison run's CLI is unknown for navigator "
                                         r"\(seat mip:cc\), so its row would pool every build of that CLI; name the "
                                         r"CLI in the machine profile"):
        episode.check_cli_clients(machine_mod.Machine(experiments=tmp_path / "experiments"), clients, "comparison")
    episode.check_cli_clients(m, clients, "diagnostic")
    from mapnav_agent.seats.identity import planned
    assert planned([("navigator", True, "claude")], {"claude": "mip:cc"}, {})["navigator"]["client"]["sha256"] == \
        SEAT_DEFAULT


def test_the_report_s_identities_are_the_full_record_s_and_the_method_side_holds_neither(cpu_run, tmp_path,
                                                                                       monkeypatch):
    """A TRIP (round 3 T20; run it with the trips lock): a whole free run on the CPU world under a world rung.
    report.json's ``loaded_identity`` and world are the evaluation side's full record's (``run_full.json``, read
    through ``eval_info``), while the server's public ``info``, asked by a second client during the start check, and
    the method-visible run.json hold neither."""
    from mapnav_eval.sim import world as W
    from mapnav_eval.sim.public import FULL_RUN_FILE
    from mapnav_runner import start_check as start_check_mod
    doc = {"schema": "mapnav.world/1", "rung": "W2", "summary": "a far crate", "layers": [
        {"id": "far", "kind": "boxes", "objects": [{"name": "crate", "initial": "absent", "xmin": 900.0, "xmax": 901.0,
                                                    "ymin": 900.0, "ymax": 901.0, "zmin": 0.0, "zmax": 1.0}]}],
           "events": [{"id": "crate_in", "action": "appear", "target": "crate", "at_s": 1.0}]}
    world = tmp_path / "w2.json"
    world.write_text(json.dumps(doc))
    told = []
    real = start_check_mod.verify_start

    def asking(backend, channel, *args, **kwargs):            # the public answer, while the server is held
        client = channel._sim.client()
        told.append(client.info())
        client.close()
        return real(backend, channel, *args, **kwargs)
    monkeypatch.setattr(start_check_mod, "verify_start", asking)
    status, report, trial = cpu_run(TRUE_START_NODE, run_name="t20", world_file=world)
    assert status == episode.EXIT_OK and report["status"] == "COMPLETED", report.get("error")
    full = json.loads(next((trial / "evaluation" / "harness").rglob(FULL_RUN_FILE)).read_text())
    sha = W.from_document(doc).sha256
    assert report["loaded_identity"] == full["loaded_identity"] and report["loaded_identity"]["world_sha256"] == sha
    assert report["world"]["rung"] == full["session"]["world"]["rung"] == "W2"
    assert full["backend"]["world"] == {"rung": "W2", "sha256": sha}
    (public_run,) = [json.loads(p.read_text()) for p in (trial / "harness").rglob("run.json")]
    assert len(told) == 1
    for seen in (told[0], public_run):
        text = json.dumps(seen)
        assert "loaded_identity" not in seen and sha not in text and '"W2"' not in text
        assert "world" not in seen["backend"]


def test_a_harness_taking_the_episode_input_gets_the_row_s_public_id_and_the_run_s_repeat(built_inputs):
    """``public_episode(row, repeat)`` (O109): {episode_id: the row's public.episode_id, repeat}, nothing else of the row; a
    repeat that is not a whole number from 0 is refused. The dry run of mip_nav's repeat 3 hands the method exactly those."""
    row = next(r for r in truth.read_episodes("C") if r["episode_id"] == EPISODE)
    assert episode.public_episode(row) == {"episode_id": row["public"]["episode_id"], "repeat": 0}
    assert episode.public_episode(row, 3) == {"episode_id": EPISODE, "repeat": 3}
    for bad in (-1, 1.5, True, "1"):
        with pytest.raises(ValueError, match="whole number from 0"):
            episode.public_episode(row, bad)
    with pytest.raises(ValueError, match="no public episode_id"):
        episode.public_episode({**row, "public": {**row["public"], "episode_id": ""}})
    m = machine_mod.Machine()
    spec = episode.make_spec("mip_nav", EPISODE, m, repeat=3, purpose="diagnostic",
                             models={"navigator": {"model": "claude-opus-5-5"}})
    ready = episode.prepare(spec, m, built_inputs, log=lambda s: None)
    assert ready["episode"] == {"episode_id": EPISODE, "repeat": 3}
    assert episode.make_spec("random_walk", EPISODE, m) and "episode" not in designs.get("random_walk").inputs
