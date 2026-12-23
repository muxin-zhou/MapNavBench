"""A room goal's zone by walking on the runner's side (the owner's ruling fw-27 (4); ``mapnav_runner.room_zones``):
the run's start rule (O26) measured as the scorer measures it, the zone's body (the run's own, else the reference
body), and the cache in the area's store, used again only for the same stage, body and room. The synthetic floor
(``bim_floor_fixture``), no pxr, no stage, no Isaac."""
import json
from types import SimpleNamespace

import pytest

import bim_floor_fixture as FF
from mapnav_runner import episode, room_zones
from runner_support import zones_named
from test_episode import StartChannel, reported_point_body


def _rs0_row(area="area_I"):
    rs0 = FF.places()[0]
    return {"area": area, "episode_id": "area_I-L1-dev-0001",
            "goal": {"destination_id": "Rs0", "goal_kind": "place", "floor_level_m": 0.0,
                     "members": [{"id": "Rs0#0", "footprint": rs0["footprint_rings"]}]}}


@pytest.fixture(scope="module")
def zone():
    rs0 = FF.places()[0]
    return room_zones.reference_zones(FF.field()).of("Rs0", rs0["footprint_rings"], 0.0)


@pytest.mark.parametrize("where, straight_m, accepted", [
    ((10.1 + 0.7, 4.0, 0.0), 0.9, True),      # behind the wall in the next room: 0.9 m straight, far walked
    ((5.0, 10.55, 0.0), 1.45, False)])         # in the corridor out of the doorway: 1.45 m walked
def test_the_start_rule_measures_a_room_goal_s_start_by_walking(monkeypatch, zone, where, straight_m, accepted):
    """O26 for a room goal (fw-27 (4)): the requested start lies more than the outer zone plus the settling tolerance
    (3 m indoors) from the room by the scorer's own distance, the walk (``score.goal_distance`` on the run's zone), so
    a start behind a wall 0.9 m from the outline is far, and one 1.45 m walked out of the doorway is refused; the
    verification records the walked distance and its measure."""
    zones_named(monkeypatch, {"area_I": "indoor"})
    body, backend = reported_point_body()
    start = {"x": where[0], "y": where[1], "yaw_deg": 0.0, "z": where[2]}
    check = episode.verify_start(backend, StartChannel(where[0], where[1]), start, _rs0_row(), None, body,
                                 zone=zone)[0]
    walked = zone.distance(*where)
    assert check["accepted"] is accepted and check["measure"] == "walk"
    assert check["requested_d_footprint_m"] == pytest.approx(walked) and check["d_footprint_m"] == pytest.approx(walked)
    assert (walked > 3.0) is accepted
    from shapely.geometry import Point, Polygon
    assert Polygon(FF.places()[0]["footprint_rings"][0]).distance(Point(where[:2])) == pytest.approx(straight_m,
                                                                                                    abs=0.01)


def test_a_room_goal_s_start_check_without_its_zone_is_refused_and_another_goal_keeps_its_footprint(monkeypatch):
    zones_named(monkeypatch, {"area_I": "indoor"})
    body, backend = reported_point_body()
    start = {"x": 10.8, "y": 4.0, "yaw_deg": 0.0}
    from mapnav_eval.score import RoomZoneError
    with pytest.raises(RoomZoneError, match="its room zone is needed"):
        episode.verify_start(backend, StartChannel(10.8, 4.0), start, _rs0_row(), None, body)
    row = _rs0_row()
    row["goal"]["goal_kind"] = "landmark"
    check = episode.verify_start(backend, StartChannel(10.8, 4.0), start, row, None, body)[0]
    assert check["accepted"] is False and "measure" not in check
    assert check["requested_d_footprint_m"] == pytest.approx(0.9)


# ----- the run's zone and its cache ----------------------------------------------------------------------------------
def test_the_run_s_zone_is_its_body_s_on_its_stage_and_the_cache_refuses_another_stage_or_body(tmp_path):
    """``for_run``: measured once per room, body and stage, then read back from the area's store; a run of another
    body (another carrier) or on another stage (the floor with its door leaves) is measured anew, never served the
    first file; ``cached`` refuses a file whose own keys name another stage, body or room; a run that is not a room
    goal's gets none."""
    product = FF.product()
    row = _rs0_row()
    said = []

    def run(body, prod=product):
        return room_zones.for_run(SimpleNamespace(area="x", body=body), row, None, store=tmp_path, product=prod,
                                  log=said.append)
    first = run("capsule")
    assert len(said) == 1 and first.doc["body"]["measured_as"] == "capsule"
    again = run("capsule")
    assert len(said) == 1 and again.distance(5.0, 9.6) == first.distance(5.0, 9.6)
    files = sorted((tmp_path / room_zones.CACHE).iterdir())
    assert len(files) == 1
    go2 = run("capsule_go2")
    assert len(said) == 2 and go2.doc["body"]["body_sha256"] != first.doc["body"]["body_sha256"]
    sealed = run("capsule", FF.product(door_leaves=True))
    assert len(said) == 3 and sealed.doc["stage"]["geometry_sha256"] != first.doc["stage"]["geometry_sha256"]
    assert sealed.distance(5.0, 9.6) > 2.0 and first.distance(5.0, 9.6) <= 1.0      # the closed door: out
    assert len(list((tmp_path / room_zones.CACHE).iterdir())) == 3
    keys = dict(geometry_sha256=first.doc["stage"]["geometry_sha256"], body_sha256=first.doc["body"]["body_sha256"],
                goal_id="Rs0", outline=first.doc["goal"]["outline_sha256"], level_m=0.0)
    assert room_zones.cached(files[0], **keys) is not None
    for k, v in (("geometry_sha256", "0" * 64), ("body_sha256", "1" * 64), ("goal_id", "Rs1"), ("level_m", 1.0),
                 ("outline", "2" * 64)):
        assert room_zones.cached(files[0], **{**keys, k: v}) is None
    files[0].write_bytes(files[0].read_bytes()[:-9] + b"012345678")                     # a corrupt file: measured again
    assert room_zones.cached(files[0], **keys) is None
    run("capsule")
    assert len(said) == 4
    plain = dict(row, goal=dict(row["goal"], goal_kind="landmark"))
    assert room_zones.for_run(SimpleNamespace(area="x", body="capsule"), plain, None, store=tmp_path,
                              product=product) is None


def test_a_body_the_truth_cannot_place_is_measured_with_the_reference_body_and_says_so(tmp_path):
    """The point (which ignores geometry), go2 and isolation_point have no carrier the stage truth reads: their room
    zones are the reference body's (capsule), the zone naming the run's body, its backend names and why, so the
    scorer's check reads the run's own body."""
    for body in ("point", "go2"):
        z = room_zones.for_run(SimpleNamespace(area="x", body=body), _rs0_row(), None, store=tmp_path,
                               product=FF.product(), log=lambda *_: None)
        b = z.doc["body"]
        assert b["name"] == body and b["measured_as"] == "capsule" and "no carrier configuration" in b["why"]
        from mapnav_eval.sim import bodies
        assert b["backends"] == sorted(bodies.get(body).backend_names.values())
    assert len(list((tmp_path / room_zones.CACHE).iterdir())) == 1                    # one file: the capsule's numbers


# ----- review fixes: the pose's level, the stage truth's code, the start with no walk, the other straight paths --------
SHELF = (12.0, 18.0, 1.0, 3.0, 0.55, 0.6)        # a shelf 0.6 m over room Rs1's floor, reached by no step


class LevelChannel(StartChannel):
    """A start channel whose true pose carries the base's z and its base_h, as the simulators report them."""

    def __init__(self, x, y, level, base_h):
        super().__init__(x, y)
        self.pose.update(z=level + base_h, base_h=base_h)


def _shelf_product():
    from mapnav_eval.stage_truth.geometry import from_boxes
    return from_boxes(FF.walls() + [SHELF], (FF.X0 - 2, FF.X1 + 2, FF.Y0 - 2, FF.Y1 + 2), ground_z=0.0,
                      band=(-1.0, 3.0))


@pytest.mark.parametrize("body", ["capsule", "capsule_go2"])
def test_the_start_check_meets_the_settled_pose_at_its_resting_level_not_its_base(monkeypatch, tmp_path, body):
    """The settled pose's z is its base, base_h over the surface (0.325 m for the capsule): the start check reads the
    resting level, z less base_h (``score.resting_level``). Settled under the shelf on Rs1's floor, the pose is at its
    floor's walk to Rs0 for each body; read at its base's z it would meet the shelf's top (no walk) or no level."""
    from mapnav_runner import bim_rungs
    zones_named(monkeypatch, {"area_I": "indoor"})
    run_body, backend = reported_point_body()
    zone = room_zones.for_run(SimpleNamespace(area="x", body=body), _rs0_row(), None, store=tmp_path,
                              product=_shelf_product(), log=lambda *_: None)
    base_h = bim_rungs.carrier_config(body)["params"]["base_height_m"]
    walked = zone.distance(15.0, 2.0, 0.0)
    assert 3.0 < walked < 30.0 and not zone.distance(15.0, 2.0, 0.0 + base_h) == walked
    start = {"x": 15.0, "y": 2.0, "yaw_deg": 0.0, "z": 0.0}
    check = episode.verify_start(backend, LevelChannel(15.0, 2.0, 0.0, base_h), start, _rs0_row(), None, run_body,
                                 zone=zone)[0]
    assert check["d_footprint_m"] == pytest.approx(walked) and check["requested_d_footprint_m"] == pytest.approx(walked)


def test_the_cache_and_the_zone_name_the_stage_truth_s_code(monkeypatch, tmp_path):
    """A zone measured under other stage-truth code (field, raster, geometry: its cell rule, moves, steps) is never
    served: its key, ``cached`` and its document name ``truth_code_sha256``; after a change the run's zone is measured
    again."""
    import mapnav_eval.stage_truth.query as Q
    said = []
    run = lambda: room_zones.for_run(SimpleNamespace(area="x", body="capsule"), _rs0_row(), None, store=tmp_path,  # noqa
                                     product=FF.product(), log=said.append)
    first = run()
    assert first.doc["truth_code_sha256"] == Q.truth_code_sha256() and len(said) == 1
    run()
    assert len(said) == 1
    (path,) = (tmp_path / room_zones.CACHE).iterdir()
    keys = dict(geometry_sha256=first.doc["stage"]["geometry_sha256"], body_sha256=first.doc["body"]["body_sha256"],
                goal_id="Rs0", outline=first.doc["goal"]["outline_sha256"], level_m=0.0)
    assert room_zones.cached(path, **keys) is not None
    monkeypatch.setattr(Q, "truth_code_sha256", lambda: "9" * 64)
    assert room_zones.cached(path, **keys) is None                   # the file itself, read under other code
    again = run()
    assert len(said) == 2 and again.doc["truth_code_sha256"] == "9" * 64


def test_a_run_whose_body_has_no_walk_to_the_room_is_refused_before_it_starts():
    """``start_refusal``: with the doors' leaves closed, a start in the corridor has no walk to room Rs0's floor: the
    run is refused (``ROOM-GOAL-NO-WALK``), where on W0 the world truth says nothing; with the doors open it starts."""
    rs0 = FF.places()[0]
    start = {"x": 14.0, "y": 10.0, "z": 0.0}
    sealed = room_zones.reference_zones(FF.field(door_leaves=True)).of("Rs0", rs0["footprint_rings"], 0.0)
    why = room_zones.start_refusal(sealed, start)
    assert why.startswith(room_zones.NO_WALK) and "'Rs0'" in why
    open_ = room_zones.reference_zones(FF.field()).of("Rs0", rs0["footprint_rings"], 0.0)
    assert room_zones.start_refusal(open_, start) is None and room_zones.start_refusal(None, start) is None


def test_the_oracle_relay_and_the_area_check_measure_a_room_goal_as_the_scorer_does(zone):
    """The two other start and goal distances read ``score.goal_distance``: the oracle relay's (``oracle_rows``) walks
    to a room on its zone and refuses a room goal without one; the area check's start rule (``episode_checks``) reads
    the family's zone, so a start behind the wall (0.9 m straight, far walked) passes and one 1.45 m walked out of the
    doorway fails."""
    from mapnav_eval.score import RoomZoneError
    from mapnav_runner import episode_checks, oracle_rows
    row = _rs0_row()
    d = oracle_rows.goal_distance(row, zone)(10.8, 4.0)
    assert d == pytest.approx(zone.distance(10.8, 4.0)) and d > 10.0
    with pytest.raises(RoomZoneError):
        oracle_rows.goal_distance(row)
    data = SimpleNamespace(area="I", distance=lambda g, x, y, z=None: zone.distance(x, y, z))
    far = dict(row, episode_id="e1", start={"x": 10.8, "y": 4.0, "z": 0.0},
               start_rule={"d_start_goal_footprint_m": round(zone.distance(10.8, 4.0, 0.0), 3)})
    near = dict(row, episode_id="e2", start={"x": 5.0, "y": 10.55, "z": 0.0},
                start_rule={"d_start_goal_footprint_m": round(zone.distance(5.0, 10.55, 0.0), 3)})
    import runner_support
    with pytest.MonkeyPatch.context() as mp:
        runner_support.zones_named(mp, {"area_I": "indoor"})
        assert episode_checks.check_start_rule([far], data)[0] is True
        ok, detail = episode_checks.check_start_rule([far, near], data)
        assert ok is False and "e2" in detail and "e1" not in detail


def test_the_draw_screens_out_a_start_with_no_walk_to_its_room():
    """A start the family's distance puts at no walk from a room (inf) is screened out ("no walk to the goal's room")
    and the draw goes on with the other goals, instead of choosing it and refusing the whole draw."""
    import dataclasses
    from mapnav_runner import episode_draw as D
    _, _, data = FF.floor()
    real = data.distance
    stub = dataclasses.replace(data, distance=lambda g, x, y, z=None: (float("inf") if g["id"] == "Rs0"
                                                                       else real(g, x, y, z)))
    walks = D.Walks(stub)
    cands = walks.candidates()
    assert walks.screen[("no walk to the goal's room", "Rs0")] > 0 and all(c["goal"] != "Rs0" for c in cands)
    rows, _ = D.draw(stub)
    assert len(rows) == 6 and all(r["goal"]["destination_id"] != "Rs0" for r in rows)


# ----- through prepare, the score inputs and a start's level --------------------------------------------------------
EPISODE_C = "area_C-L2-dev-0029"


def _room_row_of_c(monkeypatch):
    """Area C's episode with its goal made a room goal (Rs0's outline, floor 0), as ``episode_row`` gives it."""
    from mapnav_runner import truth
    real = episode.episode_row

    def room_row(spec):
        row = dict(real(spec))
        row["goal"] = dict(row["goal"], goal_kind="place", floor_level_m=0.0,
                           members=[{"id": "Rs0#0", "footprint": FF.places()[0]["footprint_rings"]}])
        return row
    monkeypatch.setattr(episode, "episode_row", room_row)
    return truth


class _Zone:
    """A stand-in zone: the walk from anywhere is ``d`` (inf: no walk)."""

    def __init__(self, d):
        self.d, self.doc = d, {"body": {"name": "capsule", "measured_as": "capsule"}, "goal": {"id": "Rs0"}}

    def distance(self, x, y, z=None):
        return self.d


def _stub_zones(monkeypatch, d):
    product = SimpleNamespace(identity=lambda: {"content_sha256": "p" * 64, "stage_sha256": "s" * 64})
    monkeypatch.setattr(room_zones, "run_product", lambda *a, **k: product)
    monkeypatch.setattr(room_zones, "for_run", lambda *a, **k: _Zone(d))
    return product


def test_prepare_refuses_a_room_run_with_no_walk_and_keeps_its_zone_and_product_otherwise(monkeypatch, built_inputs):
    """``prepare`` (a placement run) refuses a room goal's run whose body has no walk from its start to the room
    (``ROOM-GOAL-NO-WALK``); with a walk it keeps the run's zone and the product it was planned on, which the score
    inputs carry (``room_zone_geometry``)."""
    from mapnav_runner import machine as machine_mod
    _room_row_of_c(monkeypatch)
    m = machine_mod.Machine()
    spec = episode.make_spec("random_walk", EPISODE_C, m, mode="placement", purpose="diagnostic")
    _stub_zones(monkeypatch, float("inf"))
    with pytest.raises(episode.Refused, match=room_zones.NO_WALK):
        episode.prepare(spec, m, built_inputs, log=lambda s: None)
    product = _stub_zones(monkeypatch, 7.0)
    ready = episode.prepare(spec, m, built_inputs, log=lambda s: None)
    assert ready["room_zone"].d == 7.0 and ready["room_zone_product"] is product


def test_planning_refuses_a_labelled_oracle_row_of_a_room_goal(monkeypatch, built_inputs):
    """A labelled oracle row of a room goal is refused when it is planned, its dry run too
    (``ORACLE-ROOM-GOAL-UNWORDED``); its goal is not a room goal: planned as before."""
    from mapnav_runner import machine as machine_mod, oracle_rows
    m = machine_mod.Machine()
    spec = episode.make_spec("oracle_route", EPISODE_C, m, setting="oracle-route", mode="dry-run",
                             purpose="diagnostic")
    episode.prepare(spec, m, built_inputs, log=lambda s: None)
    _room_row_of_c(monkeypatch)
    with pytest.raises(episode.Refused, match=oracle_rows.ROOM_GOAL_UNWORDED):
        episode.prepare(spec, m, built_inputs, log=lambda s: None)


def test_the_score_inputs_carry_the_room_zone_and_its_planned_product(tmp_path):
    """``episode_record.room_zone_inputs``: with the run's zone file in its evaluation folder, the score inputs name it
    and the content digest of the product the run was planned on (without it every room run would be refused at
    scoring); without the file (not a room goal), nothing."""
    from mapnav_eval.score import ROOM_ZONE_FILE
    from mapnav_runner import episode_record
    product = SimpleNamespace(identity=lambda: {"content_sha256": "p" * 64})
    assert episode_record.room_zone_inputs(tmp_path, {"room_zone_product": product}) == {}
    (tmp_path / ROOM_ZONE_FILE).write_bytes(b"z")
    assert episode_record.room_zone_inputs(tmp_path, {"room_zone_product": product}) == {
        "room_zone": ROOM_ZONE_FILE, "room_zone_geometry": "p" * 64}


def test_score_writes_the_room_zone_into_the_score_inputs_it_scores(tmp_path, monkeypatch):
    """``episode_record.score`` puts the zone inputs into the ``score_inputs.json`` it hands the scorer (the rest of
    the record stubbed): the wiring, not only the helper."""
    import mapnav_eval.score as score_pkg
    from mapnav_eval.score import ROOM_ZONE_FILE
    from mapnav_runner import episode_record, scoring
    truth = tmp_path / "evaluation"
    (truth / "trace").mkdir(parents=True)
    (truth / "trace" / "episode_truth.json").write_text("{}")
    (truth / ROOM_ZONE_FILE).write_bytes(b"z")
    monkeypatch.setattr(episode_record, "new_record", lambda *a, **k: {})
    monkeypatch.setattr(episode_record, "record_checks", lambda *a, **k: None)
    monkeypatch.setattr(episode_record, "trip_version", lambda *a, **k: None)
    monkeypatch.setattr(episode_record, "localizations", lambda *a, **k: None)
    for name in ("run_fields", "failure_of", "summary"):
        monkeypatch.setattr(scoring, name, lambda *a, **k: None)
    monkeypatch.setattr(scoring, "scoring_gate", lambda *a, **k: {})
    seen = {}
    monkeypatch.setattr(score_pkg, "score_inputs", lambda path: seen.update(json.loads(path.read_text())))
    product = SimpleNamespace(identity=lambda: {"content_sha256": "p" * 64})
    ep = SimpleNamespace(
        spec=SimpleNamespace(setting="U", rerun_of=None, purpose="dev", options=None, area="x", level="L1"),
        report={"method_source": {}, "harness": {}, "row_identity": {}, "status": "ok", "truth_dump": {}},
        truth=truth, method=tmp_path / "method", rc=0, seed=0, t_start="", t_end="", result=None,
        method_wall_s=0.0, failed=False, watchdog=None, server_exit=None, launch=SimpleNamespace(console=None),
        provider=None, gate=None, design=None, trial=None, localizing=False, d_foot0=None,
        ready={"level": {"parse": None}, "truth": {"gt_directory": "gt"}, "room_zone_product": product})
    episode_record.score(ep)
    assert seen["room_zone"] == ROOM_ZONE_FILE and seen["room_zone_geometry"] == "p" * 64


def test_a_start_without_z_takes_its_g_star_node_s_level_else_the_farthest(tmp_path):
    """An override start with no z on a G* node starts at that node's level; on no node its level is unknown, the
    refusal saying so (a stacked cell's farthest level)."""
    gstar = {"nodes": [{"id": "a", "x": 15.0, "y": 2.0}], "node_levels": {"a": 0.0}}
    assert room_zones.start_level({"x": 15.0, "y": 2.0, "z": 0.6}, gstar) == 0.6
    assert room_zones.start_level({"x": 15.0, "y": 2.0}, gstar) == 0.0
    assert room_zones.start_level({"x": 15.5, "y": 2.0}, gstar) is None
    zone = room_zones.for_run(SimpleNamespace(area="x", body="capsule"), _rs0_row(), None,
                              store=tmp_path, product=_shelf_product(), log=lambda *_: None)
    assert room_zones.start_refusal(zone, {"x": 15.0, "y": 2.0}, gstar) is None        # under the shelf, on the floor
    why = room_zones.start_refusal(zone, {"x": 15.0, "y": 2.0}, {"nodes": []})
    assert why.startswith(room_zones.NO_WALK) and "level unknown" in why
