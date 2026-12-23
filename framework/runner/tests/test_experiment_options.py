"""The options axis of an experiment file (``axes.options``, round 3 T11): one file runs a harness's main row beside
rows that each choose option values that give its runs a row label of their own (a declared ablation, the blank map,
the map withheld: ``episode.option_row_labels``), the arms taking turns going first. A file
without the axis plans as before (test_experiment.py, unedited, is that proof; ``none`` alone is checked here too)."""
import json

import pytest
import yaml

from mapnav_runner import designs, episode, experiment, experiment_axes, sweep
from mapnav_runner import machine as machine_mod
from mapnav_runner.__main__ import main, run_spec
from mapnav_runner.paths import REPO
from test_designs import gated_values
from test_sweep import FakeRuns

EPISODES = ["area_C-L2-dev-0029", "area_C-L2-dev-0030"]
MIP = {"mip_nav": {"models": {"navigator": {"model": "m1", "backend": "claude"}}}}
DOC = {"schema": experiment.SCHEMA, "purpose": "diagnostic", "mode": "full", "repeats": 1,
       "episodes": {"ids": EPISODES}, "harnesses": MIP}


def write(tmp_path, name="exp.yaml", **change):
    path = tmp_path / name
    path.write_text(yaml.safe_dump({**DOC, **change}, sort_keys=False))
    return path


def plan_of(tmp_path, overrides=(), **change):
    return experiment.make_plan(experiment.load(write(tmp_path, **change)), list(overrides))


def refused(words, fn, *args, **kwargs):
    with pytest.raises(experiment.ExperimentRefused) as info:
        fn(*args, **kwargs)
    assert info.value.code == words[0] and words[1] in str(info.value) and "fix: " in str(info.value), str(info.value)
    return info.value


@pytest.fixture
def machine(tmp_path):
    path = tmp_path / "machine.json"
    path.write_text(json.dumps({"experiments": str(tmp_path / "experiments")}))
    return path


# ----- the file -----------------------------------------------------------------------------------------------------
def test_a_hand_written_file_gives_the_axis_and_a_bare_yaml_boolean_is_refused_saying_to_quote_it(tmp_path):
    """What a person's file gives, written by hand (not dumped from a dict): ``none`` loads as a string; a bare
    ``off`` or ``on`` is a YAML boolean, refused before the schema's type message, saying the fix."""
    text = ("schema: mapnav.experiment/1\npurpose: diagnostic\nmode: full\nepisodes:\n  ids: [area_C-L2-dev-0029]\n"
            "axes:\n  options: [none, odometry=line+go_to=point]\nharnesses:\n  mip_nav: {}\n")
    path = tmp_path / "hand.yaml"
    path.write_text(text)
    assert yaml.safe_load(text)["axes"]["options"] == ["none", "odometry=line+go_to=point"]
    plan = experiment.make_plan(experiment.load(path))
    assert sweep.rows_of(plan) == ["mip_nav/U/L2/E1/W0", "mip_nav/U/L2/E1/W0/options:go_to=point+odometry=line"]
    path.write_text(text.replace("[none, ", "[off, "))
    refused(("experiment.yaml_boolean", "axes/options/0 is the YAML boolean false"), experiment.load, path)
    assert "write none for the main arm" in str(refused(("experiment.yaml_boolean", "the word you wrote (off, no or "
                                                                                    "false)"), experiment.load, path))
    routes = text.replace("  options: [none, odometry=line+go_to=point]", "  routes: [off, on]")
    path.write_text(routes)
    error = refused(("experiment.yaml_boolean", "axes/routes/0 is the YAML boolean false"), experiment.load, path)
    assert 'quote the word you wrote, as "off" or "on"' in str(error)
    for bare in ("on", "yes", "true"):                          # YAML has lost the word: the refusal names each
        path.write_text(routes.replace("[off, on]", f'["off", {bare}]'))
        refused(("experiment.yaml_boolean", "axes/routes/1 is the YAML boolean true, not a name: the word you wrote "
                 "(on, yes or true)"), experiment.load, path)
    path.write_text(routes.replace("[off, on]", '["off", "on"]'))                 # quoted: the routes rows plan
    assert sweep.rows_of(experiment.make_plan(experiment.load(path)))[1] == "mip_nav/U/L2/E1/W0/routes:on"


@pytest.mark.parametrize("arm", ["odometry", "none+odometry=line", "Odometry=line", "odometry=line+", "=line",
                                 "odometry=li ne", "odometry=line+go_to"])
def test_the_schema_admits_none_or_name_value_parts_joined_by_plus_only(tmp_path, arm):
    assert plan_of(tmp_path, axes={"options": ["none", "odometry=line"]})["runs"]          # control
    refused(("experiment.schema", "axes/options/1"), experiment.load,
            write(tmp_path, axes={"options": ["none", arm]}))


def test_an_arm_written_twice_is_refused_by_the_schema(tmp_path):
    refused(("experiment.schema", "has non-unique elements"), experiment.load,
            write(tmp_path, axes={"options": ["odometry=line", "odometry=line"]}))


# ----- rows and runs ------------------------------------------------------------------------------------------------
def test_the_main_arm_alone_plans_as_a_file_without_the_axis(tmp_path):
    without = plan_of(tmp_path)
    for axis in ({"options": ["none"]}, {"routes": ["off"], "options": ["none"]}):
        with_none = plan_of(tmp_path, axes=axis)
        assert with_none["runs"] == without["runs"]                 # keys, rows, axes, tags and run options, in order


def test_an_arm_is_a_row_of_its_own_whose_runs_carry_its_flags_and_the_main_row_keeps_its_run_options(tmp_path):
    base = plan_of(tmp_path)
    plan = plan_of(tmp_path, axes={"options": ["none", "go_to=point+odometry=line"]})
    assert sweep.rows_of(plan) == ["mip_nav/U/L2/E1/W0", "mip_nav/U/L2/E1/W0/options:go_to=point+odometry=line"]
    mains = [r for r in plan["runs"] if "options" not in r["axes"]]
    assert mains == base["runs"]                                     # byte for byte, in the same order
    arm = [r for r in plan["runs"] if "options" in r["axes"]]
    assert len(arm) == 2 and {r["axes"]["options"] for r in arm} == {"go_to=point+odometry=line"}
    for main_run, arm_run in zip(mains, sorted(arm, key=lambda r: r["episode"])):
        assert arm_run["run_options"] == main_run["run_options"] + ["--option", "go_to=point", "--option",
                                                                    "odometry=line"]
        assert arm_run["key"] == f"{arm_run['row']}/{arm_run['episode']}/r0"
        assert arm_run["tag"] == "U-L2-E1-W0-options_go_to_point_odometry_line" != main_run["tag"]


def test_an_arms_parts_are_one_row_in_any_order_and_two_orders_of_one_set_are_one_arm(tmp_path):
    one = plan_of(tmp_path, axes={"options": ["odometry=line+go_to=point"]})
    other = plan_of(tmp_path, axes={"options": ["go_to=point+odometry=line"]})
    assert one["runs"] == other["runs"]
    assert one["runs"][0]["row"].endswith("/options:go_to=point+odometry=line")
    assert one["runs"][0]["run_options"][-4:] == ["--option", "go_to=point", "--option", "odometry=line"]
    refused(("experiment.options", "are one arm (go_to=point+odometry=line"), plan_of, tmp_path,
            axes={"options": ["go_to=point+odometry=line", "odometry=line+go_to=point"]})


def test_the_axis_crosses_the_routes_axis_and_the_others(tmp_path):
    plan = plan_of(tmp_path, axes={"routes": ["off", "on_free"], "options": ["none", "odometry=line"],
                                   "execution": ["E1", "E3"]}, episodes={"ids": EPISODES[:1]})
    assert sweep.rows_of(plan) == [
        "mip_nav/U/L2/E1/W0", "mip_nav/U/L2/E1/W0/options:odometry=line", "mip_nav/U/L2/E1/W0/routes:on_free",
        "mip_nav/U/L2/E1/W0/routes:on_free/options:odometry=line", "mip_nav/U/L2/E3/W0",
        "mip_nav/U/L2/E3/W0/options:odometry=line", "mip_nav/U/L2/E3/W0/routes:on_free",
        "mip_nav/U/L2/E3/W0/routes:on_free/options:odometry=line"]
    both = plan["runs"][3]
    assert both["axes"] == {"map_level": "L2", "execution": "E1", "world": "W0", "routes": "on_free",
                            "options": "odometry=line"}
    assert both["run_options"][-6:] == ["--option", "cell=map2world_free_routes", "--option", "localize=yes",
                                        "--option", "odometry=line"]
    assert len({(r["harness"], r["tag"]) for r in plan["runs"]}) == 8


# ----- the order ----------------------------------------------------------------------------------------------------
def test_the_arms_take_turns_going_first_from_episode_to_episode_and_repeat_to_repeat(tmp_path):
    """Episode i of the file's list at repeat k starts with arm (i + k) mod n, then the others in the file's order,
    wrapping; within one episode and repeat the arms run one after the other."""
    arms = ["none", "odometry=line", "go_to=point"]
    ids = [f"area_C-L2-dev-{n:04d}" for n in (29, 30, 31, 32)]
    plan = plan_of(tmp_path, repeats=2, episodes={"ids": ids}, axes={"options": arms})
    got = [(r["repeat"], r["episode"], r["axes"].get("options", "none")) for r in plan["runs"]]
    want = [(k, e, arms[(i + k + j) % 3]) for k in range(2) for i, e in enumerate(ids) for j in range(3)]
    assert got == want
    two = plan_of(tmp_path, episodes={"ids": ids}, axes={"options": ["none", "odometry=line"]})
    firsts = [r["axes"].get("options", "none") for r in two["runs"][::2]]
    assert firsts == ["none", "odometry=line", "none", "odometry=line"]          # each first on half the episodes


def fake_resolution(runs):
    """A stand-in ``sweep.planned_run`` for the fake executor: the options its ``--option`` flags give (the last of a
    name winning), the row label ``episode.option_row_labels`` gives them, and a config of its harness and options."""
    def planned(harness, episode_id, options, machine):
        chosen = {}
        for i, token in enumerate(options[:-1]):
            if token == "--option":
                name, value = options[i + 1].split("=", 1)
                chosen[name] = value
        label = ", ".join(episode.option_row_labels(designs.get(harness), chosen)) or None
        config = json.dumps([runs.config(harness), sorted(chosen.items())])
        return {"config_sha256": str(abs(hash(config))), "cap_table": runs.cap_table(), "code_sha256": runs.code,
                "options": chosen, "row_label": label}
    return planned


def test_the_sweep_starts_the_runs_in_the_plans_order_each_with_its_arms_flags(tmp_path, machine, monkeypatch, capsys):
    runs = FakeRuns(tmp_path / "experiments")
    monkeypatch.setattr(sweep, "subprocess_executor", runs)
    monkeypatch.setattr(sweep, "planned_run", fake_resolution(runs))
    path = write(tmp_path, mode="placement", axes={"options": ["none", "odometry=line"]})
    plan = experiment.make_plan(experiment.load(path))
    assert main(["run", str(path), "--machine", str(machine)]) == 0, capsys.readouterr()
    assert [c[c.index("--episode") + 1] for c in runs.calls] == [r["episode"] for r in plan["runs"]]
    for call, run in zip(runs.calls, plan["runs"]):
        options = call[call.index("--name") + 2:]
        assert options == [*run["run_options"], "--machine", str(machine)]
        assert ("odometry=line" in options) == ("options" in run["axes"])
    names = [c[c.index("--name") + 1] for c in runs.calls]
    assert len(set(names)) == 4 and sum("-options_odometry_line-" in n for n in names) == 2
    rows = experiment.read_results(experiment.load(path).results)
    assert [r["axes"].get("options") for r in rows] == [r["axes"].get("options") for r in plan["runs"]]


# ----- what an arm may hold -----------------------------------------------------------------------------------------
def test_an_arm_holds_only_values_that_give_every_harness_a_row_label_of_their_own(tmp_path):
    for arm in ("odometry=line", "map_condition=blank", "map_condition=withheld", "map_condition=blank+odometry=line"):
        assert plan_of(tmp_path, axes={"options": [arm]})["runs"]                                  # control
    error = refused(("experiment.options", "view_size=full gives mip_nav's runs no row label"), plan_of, tmp_path,
                    axes={"options": ["view_size=full"]})
    assert "carry no row label" in str(error) and "harnesses.mip_nav.options" in error.fix
    refused(("experiment.options", "odometry=wiggly gives mip_nav's runs no row label"), plan_of, tmp_path,
            axes={"options": ["odometry=wiggly"]})
    refused(("experiment.options", "map_condition=shown gives mip_nav's runs no row label"), plan_of, tmp_path,
            axes={"options": ["map_condition=shown"]})                   # the map shown is the main row's
    refused(("experiment.options", "nosuch=x gives mip_nav's runs no row label"), plan_of, tmp_path,
            axes={"options": ["nosuch=x"]})
    refused(("experiment.options", "odometry=line gives random_walk's runs no row label"), plan_of, tmp_path,
            axes={"options": ["odometry=line"]}, harnesses={**MIP, "random_walk": {}})


def test_an_option_named_twice_in_one_arm_is_refused(tmp_path):
    refused(("experiment.options", "sets odometry twice"), plan_of, tmp_path,
            axes={"options": ["odometry=line+odometry=off"]})


@pytest.mark.parametrize("arm", ["cell=map2world_free_routes", "localize=yes", "odometry=line+cell=map2world_routes"])
def test_the_routes_axis_options_are_never_an_arms_even_without_axes_routes(tmp_path, arm):
    refused(("experiment.two_sources", "which the routes axis sets"), plan_of, tmp_path, axes={"options": [arm]})


def test_an_option_an_arm_sets_is_set_by_no_harness_section_and_no_run_option(tmp_path):
    axes = {"options": ["none", "odometry=line"]}
    assert plan_of(tmp_path, axes=axes, harnesses={"mip_nav": {"options": {"go_to": "point"}}})["runs"]   # control
    assert plan_of(tmp_path, ["--option", "go_to=point"], axes=axes)["runs"]                               # control
    refused(("experiment.two_sources", "axes.options odometry=line sets odometry, and harnesses.mip_nav sets it too"),
            plan_of, tmp_path, axes=axes, harnesses={"mip_nav": {"options": {"odometry": "off"}}})
    for override in (["--option", "odometry=off"], ["--option=odometry=line"]):
        refused(("experiment.two_sources", "and the run options set it too"), plan_of, tmp_path, override, axes=axes)


def test_two_rows_whose_tags_would_name_one_run_folder_are_refused(tmp_path, monkeypatch):
    """A tag reads every character but letters, digits, _ . - as _, and names the run folders: two arms a_b=c and
    a=b_c would share one. mip_nav declares no two such values, so a harness that would is stood in."""
    monkeypatch.setattr(designs.Design, "ablations_in", lambda self, options=None: [
        f"{n}={v}" for n, v in (options or {}).items()])
    assert plan_of(tmp_path, axes={"options": ["a_b=c", "a=b_d"]})["runs"]                    # control
    refused(("experiment.tag", "share the tag U-L2-E1-W0-options_a_b_c"), plan_of, tmp_path,
            axes={"options": ["a_b=c", "a=b_c"]})


# ----- the harness's own check stays the judge ----------------------------------------------------------------------
def test_an_arm_the_harness_refuses_is_refused_at_plan_in_its_words_before_any_run(tmp_path, machine, monkeypatch,
                                                                                    capsys):
    """``check_rows`` resolves each row's first run as ./mapnav run would: the measured arrival with its gate
    closed, the measured arrival on a cell whose own script declares in the plain form, the working map without the
    list it needs, and the blank map with the map's reading sent as a list are each refused in mip_nav's words,
    naming the row, while the blank map alone resolves; the main row resolves; run starts nothing. The harness
    checks its options in a process of its own (``designs._ask``), so the gate is closed there: a
    ``sitecustomize`` first on that process's path sets ``ARRIVAL_MARK_WORDS_APPROVED`` False."""
    path = write(tmp_path, mode="placement", episodes={"ids": EPISODES[:1]},
                 axes={"options": ["none", "arrival_mark=depth", "working_map=on", "map_condition=blank",
                                   "map_condition=blank+map_text=list"]})
    assert main(["plan", str(path), "--machine", str(machine)]) == 2
    out = capsys.readouterr().out
    refusals = [line for line in out.splitlines() if line.startswith("REFUSED ")]
    assert len(refusals) == 2 and "REFUSED mip_nav/U/L2/E1/W0/options:working_map=on: its runs would be refused: " \
        in refusals[0] and "map_text" in refusals[0], out
    assert refusals[1].startswith("REFUSED mip_nav/U/L2/E1/W0/options:map_condition=blank+map_text=list: its runs "
                                  "would be refused: ") and "it needs map_condition shown" in refusals[1], out
    assert "mip_nav/U/L2/E1/W0/options:map_condition=blank: options " in out             # control: blank alone runs
    assert "mip_nav/U/L2/E1/W0/options:arrival_mark=depth: options " in out           # control: the gate is open
    closed = tmp_path / "closed_gate"
    closed.mkdir()
    (closed / "sitecustomize.py").write_text("import mapnav_agent.tools\n"
                                             "mapnav_agent.tools.ARRIVAL_MARK_WORDS_APPROVED = False\n")
    ask = designs._ask                  # its answers are cached by their path: the closed one is a path of its own
    monkeypatch.setattr(designs, "_ask", lambda package, src, path, args, what: ask(package, src, (str(closed), *path),
                                                                                     args, what))
    assert main(["plan", str(path), "--machine", str(machine)]) == 2
    monkeypatch.setattr(designs, "_ask", ask)
    out = capsys.readouterr().out
    assert "REFUSED mip_nav/U/L2/E1/W0/options:arrival_mark=depth: its runs would be refused: " in out
    assert "arrival_mark depth: " in out and "mip_nav/U/L2/E1/W0: options " in out
    plain = write(tmp_path, name="plain.yaml", mode="placement", episodes={"ids": EPISODES[:1]},
                  axes={"options": ["none", "arrival_mark=depth"]},
                  harnesses={"mip_nav": {"cell": "map2world_free_walk"}})
    assert main(["run", str(plain), "--machine", str(machine)]) == 2
    err = capsys.readouterr().err
    assert "1 refusal(s) before any run" in err and "map2world_free_walk's own script declares" in err, err
    assert not experiment.load(plain).manifest.exists()


# ----- the plan's name and the record's label ------------------------------------------------------------------------
def _own_row_values():
    """Every value that gives mip_nav's runs a row of their own, read from its contract: each value it declares an
    ablation (but the routes axis's options) and its blank_map_option and map_free_option values."""
    design = designs.get("mip_nav")
    values = [f"{name}={value}" for name, vs in design.contract["ablations"].items()
              if name not in experiment_axes.ROUTES_OPTIONS for value in vs]
    return values + [f"{o[0]}={o[1]}" for o in (design.blank_map_option, design.map_free_option)]


def _arms_of_every_own_row_value():
    """One arm per value of ``_own_row_values``; a value that needs another of them in its run is given with it
    (working_map on needs map_text list); and three two-part arms: two ablations, and the blank and the withheld map
    each with an ablation."""
    arms = [v if v != "working_map=on" else "map_text=list+working_map=on" for v in _own_row_values()]
    return arms + ["go_to=point+odometry=line", "map_condition=blank+odometry=line",
                   "map_condition=withheld+go_to=point"]


def _label_parts(part):
    name, value = part.split("=", 1)
    design = designs.get("mip_nav")
    if (name, value) == design.blank_map_option:
        return "blank map"
    if (name, value) == design.map_free_option:
        return "map withheld"
    return f"ablation {part}"


def _gated(arm):
    """Whether an arm holds a value whose switch is off (``test_designs.gated_values``, MAINTAINING 9.3: words the owner
    has not approved, such as map_gap's while its gate is closed): the harness's own check refuses its runs."""
    return any(value in gated_values(name) for name, value in (part.split("=", 1) for part in arm.split("+")))


def test_every_value_with_a_row_of_its_own_resolves_to_the_record_label_its_row_names(tmp_path):
    """For every ablation value mip_nav declares, its blank map and its map withheld, and two-part arms that mix
    them: the run the plan makes, resolved by the real ``run_spec``, records exactly the row label parts of its arm
    ("ablation <name>=<value>", "blank map", "map withheld"); the main row's label holds none. The routes cells are
    the routes axis's (refused as an arm, test above). A value behind a closed switch is the one exception, and the
    other way round: its row is refused at plan in the harness's own words, exactly those rows, and none is planned."""
    arms = _arms_of_every_own_row_value()
    assert {part for arm in arms for part in arm.split("+")} >= set(_own_row_values())
    assert {"map_condition=blank", "map_condition=withheld"} <= set(_own_row_values())
    gated, admitted = [arm for arm in arms if _gated(arm)], [arm for arm in arms if not _gated(arm)]
    plan = plan_of(tmp_path, episodes={"ids": EPISODES[:1]}, axes={"options": ["none", *arms]})
    m = machine_mod.Machine(experiments=tmp_path / "experiments")
    planned, refusals = experiment.check_rows(plan, m)
    assert len(planned) == len(admitted) + 1 and len(refusals) == len(gated), refusals
    for arm in gated:
        mine = [why for why in refusals if f"/options:{arm}: its runs would be refused: " in why]
        assert len(mine) == 1 and all(f"{part.split('=')[0]} " in mine[0] for part in arm.split("+")), (arm, refusals)
    seen = set()
    for run in plan["runs"]:
        arm = run["axes"].get("options")
        if arm in gated:
            assert run["row"] not in planned
            continue
        spec = run_spec(["--harness", run["harness"], "--episode", run["episode"], *run["run_options"]], m)
        label = episode.row_label(spec)
        if arm is None:
            assert label is None, label
        else:
            assert sorted(label.split(", ")) == sorted(_label_parts(p) for p in arm.split("+")), (arm, label)
            assert run["row"].endswith(f"/options:{arm}")
            seen.add(arm)
        assert planned[run["row"]]["row_label"] == label             # what plan prints, compare's METHOD/LABEL
    assert len(seen) == len(admitted)


# ----- the resolved runs judge the arms -----------------------------------------------------------------------------
HAND = ("schema: mapnav.experiment/1\npurpose: diagnostic\nmode: placement\nepisodes:\n  ids: [area_C-L2-dev-0029]\n"
        "axes:\n  {axes}\nharnesses:\n  mip_nav: {section}\n")


def hand_written(tmp_path, axes, section="{}", options=None, name="hand.yaml", file="v.json", variant=True):
    """A hand-written experiment file and, when ``options`` is given, the harness file (``file``, a variant or, with
    ``variant`` False, a whole config) beside it that sets those options."""
    if options is not None and variant:
        (tmp_path / file).write_text(json.dumps({"schema": "mapnav.harness_config/1", "harness": "mip_nav",
                                                 "variant": "x", "options": options}))
    elif options is not None:            # a whole config: mip_nav's shipped default, its options changed
        config = json.loads((REPO / "configs/schemas/config/v1/examples/mip_nav.resolved.json").read_text())
        config["options"].update(options)
        (tmp_path / file).write_text(json.dumps(config))
    path = tmp_path / name
    path.write_text(HAND.format(axes=axes, section=section))
    return path


def plan_lines(path, machine, capsys, *run_options):
    status = main(["plan", str(path), "--machine", str(machine), *run_options])
    out = capsys.readouterr().out
    return status, out, [line for line in out.splitlines() if line.startswith("REFUSED ")]


ARMS = "options: [none, odometry=line, map_condition=withheld]"


def test_a_variant_file_that_sets_an_arms_option_is_refused_on_the_resolved_runs(tmp_path, machine, capsys):
    """The review's case: the section's variant file sets odometry line and the blank map. Its main row then runs
    the odometry arm's options, and the withheld arm's flag replaces the blank map: both arm rows are refused, naming
    the file; the main row resolves. Control: a variant that sets a value no arm sets plans, each label its own."""
    path = hand_written(tmp_path, ARMS, "{variant: v.json}", {"go_to": "point"})
    status, out, refusals = plan_lines(path, machine, capsys)
    assert status == 0 and refusals == [], out                                                     # control
    assert "  mip_nav/U/L2/E1/W0: row label 'ablation go_to=point'" in out
    assert "  mip_nav/U/L2/E1/W0/options:map_condition=withheld: row label 'map withheld, ablation go_to=point'" in out
    hand_written(tmp_path, ARMS, "{variant: v.json}", {"odometry": "line", "map_condition": "blank"})
    status, out, refusals = plan_lines(path, machine, capsys)
    assert status == 2 and len(refusals) == 2, out
    assert refusals[0].startswith("REFUSED mip_nav/U/L2/E1/W0/options:odometry=line: its main row mip_nav/U/L2/E1/W0 "
                                  "already runs odometry=line, set by a file its runs read (--variant ")
    assert str(tmp_path / "v.json") in refusals[0] and "fix: drop odometry from that file" in refusals[0]
    assert refusals[1].startswith("REFUSED mip_nav/U/L2/E1/W0/options:map_condition=withheld: its runs would record "
                                  "the row label 'map withheld, ablation odometry=line', not its main row's 'blank "
                                  "map, ablation odometry=line'")
    assert "  mip_nav/U/L2/E1/W0: row label 'blank map, ablation odometry=line'" in out
    assert main(["run", str(path), "--machine", str(machine)]) == 2
    assert "2 refusal(s) before any run" in capsys.readouterr().err
    assert not experiment.load(path).manifest.exists()


def test_a_variant_given_as_a_run_option_or_a_config_file_in_the_section_is_judged_alike(tmp_path, machine, capsys):
    bad = {"odometry": "line", "map_condition": "blank"}
    path = hand_written(tmp_path, ARMS, "{}", bad)
    status, out, refusals = plan_lines(path, machine, capsys, "--variant", str(tmp_path / "v.json"))
    assert status == 2 and len(refusals) == 2 and "already runs odometry=line" in refusals[0], out
    assert "--variant " + str(tmp_path / "v.json") in refusals[0]
    config = hand_written(tmp_path, ARMS, "{config: c.json}", bad, name="config.yaml", file="c.json", variant=False)
    status, out, refusals = plan_lines(config, machine, capsys)
    assert status == 2 and len(refusals) == 2, out
    assert "set by a file its runs read (--config " + str(tmp_path / "c.json") + ")" in refusals[0]
    status, out, refusals = plan_lines(path, machine, capsys)                       # control: no file, no refusal
    assert status == 0 and refusals == [], out


def test_without_a_main_arm_the_row_without_the_arm_is_resolved_to_judge_it(tmp_path, machine, capsys):
    path = hand_written(tmp_path, "options: [odometry=line, go_to=point]", "{variant: v.json}", {"odometry": "line"})
    status, out, refusals = plan_lines(path, machine, capsys)
    assert status == 2 and len(refusals) == 1, out
    assert refusals[0].startswith("REFUSED mip_nav/U/L2/E1/W0/options:odometry=line: its main row mip_nav/U/L2/E1/W0 "
                                  "already runs odometry=line")
    assert "  mip_nav/U/L2/E1/W0/options:go_to=point: row label 'ablation odometry=line, ablation go_to=point'" in out


def test_an_arm_whose_run_does_not_hold_its_value_is_refused(tmp_path, monkeypatch):
    """The arm's flags come after every file a run reads, and ``--option`` in the run options is refused for an arm's
    option, so no input of today makes a run drop an arm's value: a resolution that drops it is stood in. Control:
    the same stand-in that keeps the flags refuses nothing."""
    runs = FakeRuns(tmp_path / "experiments")
    keeps = fake_resolution(runs)
    plan = plan_of(tmp_path, mode="placement", episodes={"ids": EPISODES[:1]},
                   axes={"options": ["none", "odometry=line"]})
    monkeypatch.setattr(sweep, "planned_run", keeps)
    assert experiment.check_rows(plan, None)[1] == []                                              # control

    def drops(harness, episode_id, options, machine):
        got = keeps(harness, episode_id, options, machine)
        if got["options"].pop("odometry", None):
            got["config_sha256"] += "x"
        return got
    monkeypatch.setattr(sweep, "planned_run", drops)
    planned, refusals = experiment.check_rows(plan, None)
    assert refusals == ["mip_nav/U/L2/E1/W0/options:odometry=line: its runs do not run the arm's odometry=line (it "
                        "resolves odometry=None); fix: drop the option from the harness's own default and from the "
                        "run options"], refusals
    assert list(planned) == ["mip_nav/U/L2/E1/W0"]


def test_a_refused_episode_is_refused_once_and_never_blamed_on_an_arms_main_row(tmp_path, machine, capsys):
    """No none arm, and the file's first episode is one its area's list does not hold: each row and its row without
    the arm are resolved on the good episode, so the only refusal is the episode's."""
    path = tmp_path / "noarm.yaml"
    path.write_text(HAND.replace("[area_C-L2-dev-0029]", "[area_C-L2-dev-9999, area_C-L2-dev-0029]")
                    .format(axes="options: [odometry=line, go_to=point]", section="{}"))
    status, out, refusals = plan_lines(path, machine, capsys)
    assert status == 2 and len(refusals) == 1, out
    assert refusals[0].startswith("REFUSED episode area_C-L2-dev-9999: its runs would be refused: ")
    assert "  mip_nav/U/L2/E1/W0/options:odometry=line: row label 'ablation odometry=line'" in out
    assert "  mip_nav/U/L2/E1/W0/options:go_to=point: row label 'ablation go_to=point'" in out


def test_two_rows_that_resolve_to_one_config_are_refused_whichever_axis_made_them(tmp_path, machine, capsys):
    """The routes axis's hole too: a variant that sets the free routes cell makes the main row the routes row."""
    path = hand_written(tmp_path, "routes: [\"off\", on_free]")
    status, out, refusals = plan_lines(path, machine, capsys)
    assert status == 0 and refusals == [], out                                                     # control
    hand_written(tmp_path, "routes: [\"off\", on_free]", "{variant: v.json}",
                 {"cell": "map2world_free_routes", "localize": "yes"})
    status, out, refusals = plan_lines(path, machine, capsys)
    assert status == 2 and len(refusals) == 1, out
    assert refusals[0].startswith("REFUSED mip_nav/U/L2/E1/W0/routes:on_free: its runs resolve to the config of "
                                  "mip_nav/U/L2/E1/W0 (")
    assert "one condition under two names" in refusals[0] and "--variant " in refusals[0]


def test_the_label_plan_shows_is_the_resolved_runs_even_with_mixed_flag_forms(tmp_path, machine, capsys):
    """The review's case: ``--option=go_to=point --option go_to=off`` runs go_to off (the last wins), so neither
    row's label holds go_to."""
    path = hand_written(tmp_path, "options: [none, map_text=none]")
    status, out, refusals = plan_lines(path, machine, capsys, "--option=go_to=point", "--option", "go_to=off")
    assert status == 0 and refusals == [], out
    assert "  mip_nav/U/L2/E1/W0: row label none" in out
    assert "  mip_nav/U/L2/E1/W0/options:map_text=none: row label 'ablation map_text=none'" in out


def test_compare_takes_the_labels_plan_shows_and_report_names_none(tmp_path, machine):
    """compare's own ``condition_arg`` takes METHOD and METHOD/LABEL with the labels plan resolves, over records that
    carry them; report resolves nothing and prints no label and no --a/--b."""
    from mapnav_eval import score
    from mapnav_eval.score import condition_names, condition_of, known_snapshots
    from mapnav_runner.compare_cli import bodies_apart, condition_arg
    path = write(tmp_path, axes={"routes": ["off", "on_free"], "options": ["none", "go_to=point+odometry=line"]})
    exp = experiment.load(path)
    plan = experiment.make_plan(exp)
    planned, refusals = experiment.check_rows(plan, machine_mod.Machine(experiments=tmp_path / "experiments"))
    assert refusals == [] and len(planned) == 4
    records = bodies_apart([score.new_record(
        method=run["harness"], episode_id=run["episode"], area="C", run_id=run["key"], seed=0, repeat=0, setting="U",
        map_level="L2", body="capsule", row_label=planned[run["row"]]["row_label"], episode_set_key="es-" + "7" * 16,
        identity={"config_sha256": planned[run["row"]]["config_sha256"]}) for run in plan["runs"]])
    known = known_snapshots(records)
    names = condition_names(records, known)
    present = {condition_of(r, known) for r in records}
    for row, got in planned.items():
        label = got["row_label"]
        assert condition_arg(names, "mip_nav" + (f"/{label}" if label else ""), present)[3] == label
    printed = []
    assert experiment.report(exp, out=printed.append) == 0
    assert printed[-1] == f"statistics: ./mapnav compare --results {exp.results}"
    assert not any("--a" in line or "ablation" in line.split(": ", 1)[-1].split(",")[0] for line in printed[1:-1])


def test_the_routes_rungs_keep_their_order_while_the_arms_take_turns(tmp_path):
    plan = plan_of(tmp_path, axes={"routes": ["off", "on_free"], "options": ["none", "odometry=line"]})
    got = [(r["episode"], r["axes"].get("routes", "off"), r["axes"].get("options", "none")) for r in plan["runs"]]
    first, second = EPISODES
    assert got == [(first, "off", "none"), (first, "off", "odometry=line"), (first, "on_free", "none"),
                   (first, "on_free", "odometry=line"), (second, "off", "odometry=line"), (second, "off", "none"),
                   (second, "on_free", "odometry=line"), (second, "on_free", "none")]


# ----- the example --------------------------------------------------------------------------------------------------
def test_the_shipped_options_example_plans_its_arms_beside_the_main_row_on_a_free_cell():
    exp = experiment.load(REPO / "experiments" / "examples" / "option_arms_free.yaml")
    plan = experiment.make_plan(exp)
    assert sweep.rows_of(plan) == ["mip_nav/U/L2/E1/W0", "mip_nav/U/L2/E1/W0/options:map_condition=blank",
                                   "mip_nav/U/L2/E1/W0/options:go_to=point+odometry=line"]
    assert designs.get("mip_nav").free_in({"cell": exp.doc["harnesses"]["mip_nav"]["cell"]})      # calls no model
    assert [r["axes"].get("options", "none") for r in plan["runs"]][::3] == ["none", "map_condition=blank"]


# ----- --stop-on-failed (round 3 T13) -------------------------------------------------------------------------------
def test_stop_on_failed_stops_inside_an_episode_and_report_shows_the_arms_run_and_not_run(tmp_path, machine,
                                                                                        monkeypatch, capsys):
    """An experiment file with two arms over two episodes (four runs: 0029 none, 0029 arm, 0030 arm, 0030 none): the
    second run (episode 0029's arm) fails, --stop-on-failed stops the file there, inside the episode; the results
    table holds the failed attempt's row and report shows each row's done, failed and not run. Resumed, the same
    command skips the failed arm run and runs the rest."""
    runs = FakeRuns(tmp_path / "experiments")

    def executor(argv):                       # a placement run that ends without its PLACEMENT_ONLY_OK report
        code = runs(argv)
        if len(runs.calls) == 2:
            get = {argv[i]: argv[i + 1] for i in range(len(argv) - 1) if argv[i].startswith("--")}
            report = runs.experiments / "runs" / get["--harness"] / get["--name"] / "report.json"
            report.write_text(json.dumps({**json.loads(report.read_text()), "status": "FAILED"}))
            return 1
        return code
    monkeypatch.setattr(sweep, "subprocess_executor", executor)
    monkeypatch.setattr(sweep, "planned_run", fake_resolution(runs))
    path = write(tmp_path, mode="placement", axes={"options": ["none", "odometry=line"]})
    exp = experiment.load(path)
    arm = "mip_nav/U/L2/E1/W0/options:odometry=line"
    assert main(["run", str(path), "--machine", str(machine), "--stop-on-failed"]) == 1
    out = capsys.readouterr().out
    assert f"{arm}/area_C-L2-dev-0029/r0 failed (exit 1, no valid record; run folder " in out
    assert "--stop-on-failed stops the sweep, 2 run(s) not started" in out
    rows = experiment.read_results(exp.results)
    assert [(r["key"], r["status"]) for r in rows] == [("mip_nav/U/L2/E1/W0/area_C-L2-dev-0029/r0", "done"),
                                                       (f"{arm}/area_C-L2-dev-0029/r0", "failed")]
    stops = json.loads(exp.manifest.read_text())["stops"]
    assert [s["after"] for s in stops] == [f"{arm}/area_C-L2-dev-0029/r0"]
    printed = []
    assert experiment.report(exp, out=printed.append) == 0
    assert printed[1].startswith("  mip_nav/U/L2/E1/W0: 1/2 done, 0 failed, 0 stopped, 1 not run")
    assert printed[2].startswith(f"  {arm}: 0/2 done, 1 failed, 0 stopped, 1 not run")
    assert main(["resume", str(path), "--machine", str(machine), "--stop-on-failed"]) == 1       # 1: one skipped
    assert len(runs.calls) == 4
    printed.clear()
    assert experiment.report(exp, out=printed.append) == 0
    assert printed[1].startswith("  mip_nav/U/L2/E1/W0: 2/2 done, 0 failed, 0 stopped, 0 not run")
    assert printed[2].startswith(f"  {arm}: 1/2 done, 1 failed, 0 stopped, 0 not run")
