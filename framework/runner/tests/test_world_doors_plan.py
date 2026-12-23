"""The runner's side of a world's door states (``mapnav.world/1``'s doors block, ``mapnav_eval.sim.world.WorldDoors``):
the door check (``episode.door_problem``, ``episode.door_check``) counts only the doors the world leaves to a door
policy and records why a run that offers no door action still runs; a plated W0 world with doors plans its own L* on
its stage with its shut doors solid (``world_truth.plan`` through ``sim.world.stage_truth``), and one without a stage
plans none; a room goal's zone is made on the door-states product; a doors world's rows are never dropped on its
stage's verdict; and the axes ask the backend for ``world_doors`` as the server does."""
import json
from types import SimpleNamespace

import pytest

from mapnav_eval.sim import world as W
from mapnav_eval.sim.capabilities import MEASURED_ON_GPU, SimRefusal
from mapnav_eval.stage_truth import geometry as G
from mapnav_runner import bim_rungs, episode, room_zones, world_truth

A, B, C = "/World/Doors/a", "/World/Doors/b", "/World/Doors/c"
PLATED = {"scene": "bim:bimtest@W0+plates", "area": "bimtest", "ladder": "construction", "rung": "W0",
          "root_sha256": "a" * 64, "stage_sha256": "ab" * 32}
T44 = {**PLATED, "scene": "bim:bimtest@t44", "rung": "t44", "stage_sha256": "cd" * 32}


def doors_doc(rung="W4", open_=(A,), shut=(B,), **more):
    """A world whose doors block opens ``open_`` and shuts ``shut`` (each door its one element, its id)."""
    doc = {"schema": "mapnav.world/1", "rung": rung, "summary": "one doorway shut for the trip", "layers": [],
           "events": [], "doors": {"rule": "one whole doorway shut on M0's route",
                                   "open": [{"id": d, "elements": [d]} for d in open_],
                                   "shut": [{"id": d, "elements": [d]} for d in shut]}}
    doc.update(more)
    return doc


def world_file(tmp_path, doc) -> str:
    path = tmp_path / f"w{len(list(tmp_path.glob('w*.json')))}.json"
    path.write_text(json.dumps(doc))
    return str(path)


class _Design:
    def __init__(self, opens=False):
        self.opens = opens

    def opens_doors_in(self, options):
        return self.opens


# ----- the door check -------------------------------------------------------------------------------------------------
ROUTE = {"doors_on_route": [{"id": A, "xy": [4.1, 1.5], "along_m": 3.1}, {"id": B, "xy": [4.1, 4.5], "along_m": 7.0}]}


def test_a_door_the_world_fixes_is_no_closed_door_and_a_route_whose_every_door_it_fixes_needs_no_door_action(tmp_path):
    def spec(doc=None):
        return SimpleNamespace(episode_id="area_bimx-L1-dev-0001", design="mip_nav", options={},
                               world=None if doc is None else {"file": world_file(tmp_path, doc)})
    fixed = spec(doors_doc(open_=(A,), shut=(B,)))
    assert episode.door_problem(fixed, ROUTE, _Design()) is None
    check = episode.door_check(fixed, ROUTE, _Design())
    assert check["status"] == "not_applicable" and check["reason"] == episode.DOORS_FIXED_REASON
    assert check["route_doors"] == {"open": [A], "shut": [B]} and "world rung W4" in check["note"]
    assert episode.door_check(fixed, {"doors_on_route": [A, B]}, _Design()) == check        # bare ids read alike
    half = spec(doors_doc(rung="W0", open_=(A,), shut=()))                  # b named in neither: the policy's door
    assert "crosses 1 closed door(s)" in episode.door_problem(half, ROUTE, _Design())
    plain = spec({k: v for k, v in doors_doc(rung="W0").items() if k != "doors"})
    for s in (spec(), plain):                                               # no world, a world without doors: as before
        assert "crosses 2 closed door(s)" in episode.door_problem(s, ROUTE, _Design())
    for s in (half, spec(), plain):
        assert episode.door_check(s, ROUTE, _Design()) is None
    for s in (fixed, half, spec()):                                         # a run that offers open_door: nothing to judge
        assert episode.door_problem(s, ROUTE, _Design(True)) is None and episode.door_check(s, ROUTE, _Design(True)) is None
    assert episode.door_check(fixed, {"doors_on_route": []}, _Design()) is None


EPISODE_C = "area_C-L2-dev-0029"


def _row_with(monkeypatch, doors=(A, B), goal=None):
    """Area C's episode as ``episode_row`` gives it, its route crossing ``doors`` (and its goal ``goal`` when given)."""
    real = episode.episode_row

    def row_of(spec):
        row = dict(real(spec))
        row["doors_on_route"] = [{"id": d, "xy": [0.0, 0.0], "along_m": 1.0} for d in doors]
        if goal is not None:
            row["goal"] = dict(row["goal"], **goal)
        return row
    monkeypatch.setattr(episode, "episode_row", row_of)


def test_planning_runs_a_route_whose_doors_the_world_fixes_and_records_why_no_door_action_is_needed(monkeypatch,
                                                                                                   tmp_path,
                                                                                                   built_inputs):
    """``prepare`` refuses a route with doors to a run that offers no door action (``doors_not_offered``) unless its
    world fixes every one of them: then it plans it, with ``door_check`` (prepare's, the dry run's and report.json's)
    saying why; the world's L* there is unknown (a doors world over a base world the plan does not see)."""
    from mapnav_runner import machine as machine_mod
    _row_with(monkeypatch)
    m = machine_mod.Machine()

    def spec(doc=None, mode="placement"):
        return episode.make_spec("random_walk", EPISODE_C, m, mode=mode, purpose="diagnostic", sim="kinematic",
                                 world=None if doc is None else world_file(tmp_path, doc))
    with pytest.raises(episode.Refused, match="crosses 2 closed door"):
        episode.prepare(spec(), m, built_inputs, log=lambda s: None)
    with pytest.raises(episode.Refused, match="crosses 1 closed door"):
        episode.prepare(spec(doors_doc(rung="W0", open_=(A,), shut=())), m, built_inputs, log=lambda s: None)
    ready = episode.prepare(spec(doors_doc()), m, built_inputs, log=lambda s: None)
    assert ready["door_check"]["status"] == "not_applicable" and ready["door_check"]["route_doors"]["shut"] == [B]
    assert ready["world_truth"]["reachable"] is None and ready["world_truth"]["ref_length_m"] is None
    assert episode.dry_run(spec(doors_doc(), mode="dry-run"), m, built_inputs)["door_check"] == ready["door_check"]
    w0 = episode.dry_run(spec(doors_doc(rung="W0", open_=(A, B, C), shut=()), mode="dry-run"), m, built_inputs)
    assert w0["door_check"]["route_doors"] == {"open": [A, B], "shut": []}         # the route's doors only


class _Stop(Exception):
    """Raised by the plan stage's read just after report.json's door_check (``planned_parse_record``)."""


def test_report_json_records_why_a_run_needs_no_door_action(monkeypatch, tmp_path):
    """The plan stage (``episode.plan``) writes prepare's ``door_check`` into report.json, and nothing without one: the
    stage run with stub inputs up to its next read."""
    from mapnav_eval.sim import plugins as harness_plugins

    def stop(ready):
        raise _Stop()
    for name in ("_plugin_groups", "skills_record", "axes_record", "seats_record", "map_reader_record",
                 "door_policy_record"):
        monkeypatch.setattr(episode, name, lambda *a, **k: {})
    monkeypatch.setattr(episode.robots, "run_body", lambda body, backend: None)
    monkeypatch.setattr(harness_plugins, "load", lambda plugins: [])
    monkeypatch.setattr(episode, "planned_parse_record", stop)
    check = {"status": "not_applicable", "reason": episode.DOORS_FIXED_REASON, "note": "n",
             "route_doors": {"open": [A], "shut": [B]}}

    def report(ready, where):
        inputs = SimpleNamespace(root=tmp_path / "inputs", record={"repo": "r", "sources": {}})
        ep = SimpleNamespace(spec=SimpleNamespace(plugins=(), body="capsule", mode="placement", level="L1", rig={}),
                             report={}, ready={"level": {"map": tmp_path / "map.png"}, "inputs": inputs, **ready},
                             design=SimpleNamespace(contract={}), truth=tmp_path / where, row={},
                             sim=SimpleNamespace(backend="kinematic", image_sha256=None),
                             machine=SimpleNamespace(sandbox=SimpleNamespace(level="L0")))
        with pytest.raises(_Stop):
            episode.plan(ep)
        return ep.report
    assert report({"door_check": check}, "t1")["door_check"] == check
    assert "door_check" not in report({"door_check": None}, "t2")


# ----- the plan's truth -----------------------------------------------------------------------------------------------
CARRIER = {"radius_m": 0.15, "height_m": 0.45, "max_step_up_m": 0.35, "max_step_down_m": 0.345,
           "max_slope_deg": 50.0}
REGION, BAND = (0.0, 8.0, 0.0, 6.0), (-0.5, 3.0)
WALLS = [(4.0, 4.3, 0.0, 1.0, 0.0, 2.5), (4.0, 4.3, 2.0, 4.0, 0.0, 2.5), (4.0, 4.3, 5.0, 6.0, 0.0, 2.5)]
LEAVES = [(4.1, 4.2, 1.0, 2.0, 0.0, 2.2), (4.1, 4.2, 4.0, 5.0, 0.0, 2.2)]         # doors a (y 1-2) and b (y 4-5)
ROW = {"episode_id": "area_bimtest-L1-dev-0001", "area": "bimtest", "start": {"x": 1.0, "y": 1.5, "z": 0.0},
       "ref_front_node": "n", "goal": {"front_nodes_world": {"n": [7.0, 1.5]}}, "ref_length_m": 6.0}


def two_doors(stage_sha):
    """A floor whose wall at x 4 has doorways a and b, each with its leaf (a door), made of the stage ``stage_sha``."""
    p = G.from_boxes(WALLS + LEAVES, REGION, band=BAND, doors={3: A, 4: B})
    owners = [dict(o) for o in p.owners]
    return G.GeometryProduct(p.triangles, p.owner, owners, dict(p.provenance, stage={"stage_sha256": stage_sha}),
                             doors=G.door_records(p.triangles, p.owner, owners, G.group_doors(owners, {A: None, B: None})))


def test_a_plated_w0_world_with_doors_plans_its_own_l_star_on_its_stage_with_its_shut_doors_solid(tmp_path):
    """The pilot's worlds: W0 under its plates with every door open, and a closure (W4) with doorway a shut for the
    trip. Each is planned on its stage's product (``STAGE_GEOMETRY``): W0's L* is its stage's; the closure's is its
    own, round by doorway b, beside the stage's as loaded (every door open); the row's frozen L* stays the scored one;
    both doorways shut cut the goal off (refused unless the world says it may be)."""
    stage = PLATED["stage_sha256"]
    product = two_doors(stage)

    def planned(doc, purpose="comparison"):
        s = SimpleNamespace(world={"file": world_file(tmp_path, doc)}, purpose=purpose)
        return world_truth.plan(s, ROW, None, 0.15, geometry=product, carrier=CARRIER, stage_sha256=stage,
                                base_geometry=product)
    w0 = planned(doors_doc(rung="W0", open_=(A, B), shut=(), stage=PLATED))
    closure = planned(doors_doc(rung="W4", open_=(B,), shut=(A,), stage=PLATED))
    assert w0["base_geometry"] == closure["base_geometry"] == world_truth.STAGE_GEOMETRY
    assert w0["reachable"] and w0["ref_length_m"] == pytest.approx(6.0, abs=0.25)
    assert w0["ref_length_m"] == pytest.approx(w0["base_ref_length_m"])
    assert closure["reachable"] and closure["ref_length_m"] > w0["ref_length_m"] + 2.0
    assert closure["base_ref_length_m"] == pytest.approx(w0["ref_length_m"])
    assert closure["scored_ref_length_m"] == 6.0 and closure["geometry_sha256"] == product.digest
    assert closure["stage"]["stage_sha256"] == stage and closure["sha256"] != w0["sha256"]
    cut = doors_doc(rung="W4", open_=(), shut=(A, B), stage=PLATED)
    with pytest.raises(SimRefusal) as e:
        planned(cut)
    assert e.value.code == W.UNREACHABLE
    assert planned(dict(cut, goal_may_be_unreachable=True))["reachable"] is False
    with pytest.raises(SimRefusal) as e:                                    # a door the stage does not hold
        planned(doors_doc(rung="W4", open_=(B, C), shut=(A,), stage=PLATED))
    assert e.value.code == W.BAD_DOORS


def test_a_doors_world_without_a_stage_plans_no_l_star_even_over_an_empty_world(tmp_path):
    """A doors block's doors are a base world's, which the plan does not see: over the CPU world's flat ground its L*
    is unknown (the same objects without the block: exact), and a comparison is refused ``WORLD_L_STAR_UNKNOWN``."""
    flat = episode.Sim.kinematic(episode.FLAT_WORLD)
    row = {**ROW, "start": {"x": 1.0, "y": 1.5}}
    far = {"id": "far", "kind": "boxes", "objects": [{"name": "crate", "initial": "present", "xmin": 90.0,
                                                      "xmax": 91.0, "ymin": 90.0, "ymax": 91.0, "zmin": 0.0,
                                                      "zmax": 1.0}]}
    with_doors, objects = doors_doc(layers=[far]), {**doors_doc(rung="W1", layers=[far])}
    objects.pop("doors")

    def planned(doc, purpose="diagnostic"):
        return world_truth.plan(SimpleNamespace(world={"file": world_file(tmp_path, doc)}, purpose=purpose), row,
                                flat, 0.15)
    unknown, exact = planned(with_doors), planned(objects)
    assert unknown["base_geometry"] == world_truth.OBJECTS_ONLY and unknown["reachable"] is None
    assert unknown["ref_length_m"] is None
    assert exact["base_geometry"] == world_truth.EXACT and exact["reachable"] is True
    assert exact["ref_length_m"] == pytest.approx(6.0, abs=0.25)
    with pytest.raises(ValueError, match=world_truth.L_STAR_UNKNOWN):
        planned(with_doors, purpose="comparison")


def test_a_doors_block_on_a_committed_plated_w0_world_is_routed_to_its_stage_s_truth(monkeypatch, tmp_path):
    """The pilot's world files are the committed plated W0's stage pin with a doors block: ``truth_inputs`` loads them
    and gives the plated stage's product beside the construction ladder's baseline, as for the file itself."""
    from mapnav_eval.paths import REPO
    seen = []
    monkeypatch.setattr(bim_rungs, "_floor", lambda a, m: (None, None, None, (0, 1, 0, 1), (0, 1)))
    monkeypatch.setattr(bim_rungs, "carrier_config", lambda body: {"body": body})
    monkeypatch.setattr(bim_rungs, "_scene_of", lambda env, scene, pinned, how: seen.append(scene) or
                        (scene, "root.usda", pinned))
    monkeypatch.setattr(bim_rungs, "_baseline_product", lambda env, a, r, ladder, m, rg, bd, log=print:
                        seen.append(ladder) or ("W0", "s", "base"))
    monkeypatch.setattr(bim_rungs, "product", lambda env, scene, root, sha, rg, bd, log=print: "own")
    monkeypatch.setattr("mapnav_runner.scenes_cli.scene_env", lambda machine: None)
    w0 = json.loads((REPO / "data/bim/worlds/bimctrF1/plates/W0.json").read_text())
    for doc in (doors_doc(rung="W0", open_=(A, B), shut=(), stage=w0["stage"]),
                doors_doc(rung="W4", open_=(B,), shut=(A,), stage=w0["stage"])):
        spec = SimpleNamespace(world={"file": world_file(tmp_path, doc)}, body="capsule", area="bimctrF1")
        got = bim_rungs.truth_inputs(spec, None)
        assert got["geometry"] == "own" and got["base_geometry"] == "base"
        assert got["stage_sha256"] == w0["stage"]["stage_sha256"]
        assert seen[-2:] == [w0["stage"]["scene"], "construction"]


# ----- the room zone, the ladder's verdict, the axes ----------------------------------------------------------------
def test_a_room_goal_s_zone_is_made_on_the_world_s_door_states(monkeypatch, tmp_path, built_inputs):
    """``prepare`` makes a room goal's zone on its stage's product with the world's shut doors solid (the product
    ``room_zone_product`` names, whose digest the score inputs carry); a block naming a door the product lacks is
    refused before anything starts."""
    from mapnav_runner import machine as machine_mod
    places = [[[4.4, 0.1], [7.9, 0.1], [7.9, 5.9], [4.4, 5.9], [4.4, 0.1]]]
    _row_with(monkeypatch, doors=(), goal={"goal_kind": "place", "floor_level_m": 0.0,
                                           "members": [{"id": "east#0", "footprint": places}]})
    pinned = two_doors("ef" * 32)
    given = []
    monkeypatch.setattr(room_zones, "run_product", lambda *a, **k: pinned)
    monkeypatch.setattr(room_zones, "for_run", lambda *a, product=None, **k: given.append(product) or
                        SimpleNamespace(distance=lambda x, y, z=None: 3.0))
    m = machine_mod.Machine()

    def spec(doc):
        return episode.make_spec("random_walk", EPISODE_C, m, mode="placement", purpose="diagnostic", sim="kinematic",
                                 world=world_file(tmp_path, doc))
    ready = episode.prepare(spec(doors_doc(open_=(B,), shut=(A,))), m, built_inputs, log=lambda s: None)
    zone_product = ready["room_zone_product"]
    assert given == [zone_product] and zone_product.provenance["doors_shut"]["doors"] == [A]
    assert zone_product.provenance["doors_shut"]["base_content_sha256"] == pinned.digest != zone_product.digest
    assert [d["id"] for d in zone_product.doors] == [B]
    with pytest.raises(episode.Refused, match="WORLD-DOORS"):
        episode.prepare(spec(doors_doc(open_=(B, C), shut=(A,))), m, built_inputs, log=lambda s: None)


def test_a_doors_world_s_rows_are_never_dropped_on_its_stage_s_verdict(monkeypatch):
    """The ladder's no-effect verdict measures a stage without any world's door states, so it never drops a doors
    world's rows (the same stage without the block: dropped)."""
    monkeypatch.setattr(bim_rungs, "verdict_and_why", lambda area, rid, body, cache=None: (bim_rungs.NO_EFFECT, []))
    plain = {k: v for k, v in doors_doc(rung="W3", stage=dict(T44)).items() if k != "doors"}
    assert "has no effect for capsule" in bim_rungs.no_effect_rows(W.from_document(plain), "capsule")
    assert bim_rungs.no_effect_rows(W.from_document(doors_doc(rung="W3", stage=dict(T44))), "capsule") is None


def test_the_axes_ask_the_backend_for_world_doors_as_the_server_does(tmp_path):
    """``episode_axes`` refuses a doors world on a backend and body without ``world_doors`` before anything starts:
    the Go2's CPU stand-in, and isaac51 until its GPU check is recorded (``MEASURED_ON_GPU``)."""
    kin = world_file(tmp_path, doors_doc())
    body, axes = episode.episode_axes("capsule", "diagnostic", "kinematic", world=kin)
    assert body == "capsule" and axes["world"]["sha256"] == W.load(kin).sha256
    with pytest.raises(SimRefusal, match="world rung W4's doors needs world_doors"):
        episode.episode_axes("go2", "diagnostic", "kinematic", world=kin)
    staged = world_file(tmp_path, doors_doc(stage=PLATED))
    if ("isaac51", "world_doors") in MEASURED_ON_GPU:
        assert episode.episode_axes("point", "diagnostic", "isaac51", world=staged)[1]["world"]["rung"] == "W4"
    else:
        with pytest.raises(SimRefusal, match="world rung W4's doors needs world_doors"):
            episode.episode_axes("point", "diagnostic", "isaac51", world=staged)
