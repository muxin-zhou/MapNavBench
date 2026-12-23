"""A room goal's success zone by walking distance (the owner's ruling fw-27 (4), O25 amended for rooms;
``mapnav_eval.score.room_zone`` and the scorer): the walk to the room's floor over the body's walkable field, taken
the way the body walks; the scorer reads a room goal's distance from its run's zone file and refuses one of another
episode, stage or body, or none; an object goal keeps its footprint's straight line; records of the two measures never
pool. Box worlds, no pxr, no stage."""
import copy
import json
import math

import numpy as np
import pytest

from mapnav_eval import score
from mapnav_eval.score import episode as E
from mapnav_eval.score import room_zone as RZ
from mapnav_eval.stage_truth import walkable_field
from mapnav_eval.stage_truth.geometry import from_boxes

# Two rooms side by side, a 0.2 m wall between them (x 4.9 .. 5.1) with a 1.2 m doorway at its north end (y 4.6 .. 5.8)
T, H = 0.1, 2.6
WALLS = [(-T, 10 + T, -T, T, 0, H), (-T, 10 + T, 6 - T, 6 + T, 0, H), (-T, T, 0, 6, 0, H), (10 - T, 10 + T, 0, 6, 0, H),
         (5 - T, 5 + T, 0, 4.6, 0, H)]
ROOM_A = [[0.1, 0.1], [4.9, 0.1], [4.9, 5.9], [0.1, 5.9], [0.1, 0.1]]
STAGE = {"stage_sha256": "a" * 64, "geometry_sha256": "g" * 64}
BODY = {"name": "capsule", "measured_as": "capsule", "why": None, "backends": ["cpu_capsule", "isaac_capsule"]}
INDOOR = "area_T"


def _carrier(**over):
    from mapnav_eval.sim.carrier.config import DEFAULT_CONFIG
    doc = json.loads(open(DEFAULT_CONFIG).read())
    doc["params"].update(over)
    return doc


@pytest.fixture(scope="module")
def field():
    return walkable_field(from_boxes(WALLS, (-1, 11, -1, 7), ground_z=0.0, band=(-1.0, 3.0)), _carrier())


@pytest.fixture(scope="module")
def zone(field):
    return RZ.RoomZone.build(field, [ROOM_A], 0.0, goal_id="A", body=BODY, stage=STAGE)


# ----- the walk ------------------------------------------------------------------------------------------------------
def test_the_walk_to_the_floor_is_the_body_s_own_walk_taken_forwards():
    """``walk_to``: each node's value is the shortest walk FROM it to the floor, exactly as ``WalkableField.distances``
    walks forwards from that node (every move as the body takes it), on two rooms with a platform 0.6 m up in room B
    reached by a two-riser stair: sampled nodes on the floor, the stair and the platform; the platform's top inside room B's
    outline is not B's floor (more than a step over it) and walks to it by the stair."""
    solids = [(6.0, 9.9, 0.1, 3.0, z0, z0 + 0.3) for z0 in (0.0, 0.3)]                # the platform, 0.6 m
    solids += [(6.0, 7.0, 3.0, 3.5, 0.0, 0.3), (6.0, 7.0, 3.5, 4.0, 0.0, 0.15)]     # its stair, 0.15 m risers
    wf = walkable_field(from_boxes(WALLS + solids, (-1, 11, -1, 7), ground_z=0.0, band=(-1.0, 3.0)), _carrier())
    room_b = [[5.1, 0.1], [9.9, 0.1], [9.9, 5.9], [5.1, 5.9], [5.1, 0.1]]
    floor = RZ.floor_mask(wf, [room_b], 0.0)
    back = RZ.walk_to(wf, floor)
    top = wf.node_at(8.0, 1.0, 0.6)
    assert abs(float(wf.level[top]) - 0.6) < 0.01 and not floor[top] and 1.0 < back[top] < 6.0
    rng = np.random.default_rng(7)
    k, j, i = np.nonzero(wf.standable)
    picks = [tuple(int(v) for v in n) for n in zip(k, j, i)]
    sample = [picks[n] for n in rng.choice(len(picks), 10, replace=False)] + [top]
    for node in sample:
        want = float(np.min(np.where(floor, wf.distances(node), np.inf)))
        assert (math.isinf(want) and math.isinf(back[node])) or back[node] == pytest.approx(want, abs=1e-6)
    assert np.isnan(back[~wf.standable]).all()


def test_a_position_meets_the_field_at_the_nearest_standable_cell_within_the_body_s_radius(zone):
    """Inside the wall (no standable cell within the radius): in no zone; against the wall (the centre's own cell not
    standable, one within 0.15 m is): that cell's walk; in the room: 0."""
    assert zone.distance(5.0, 2.0) == math.inf
    assert zone.distance(2.0, 2.0) == 0.0
    near = zone.distance(5.0 + 0.1 + 0.12, 2.0)                       # 0.12 m off the wall's east face
    assert math.isfinite(near) and near > 2.0
    assert zone.distance(-5.0, 2.0) == math.inf                       # off the grid


def test_a_position_over_a_stacked_cell_takes_its_own_level_or_the_farthest():
    """A shelf 0.6 m over room B's floor (x 6 .. 9, y 1 .. 3), reached by no step: in its cells the floor walks to room
    A, the shelf's top does not. A position there with its height takes its own level; without one, the farthest of
    the two (no walk), never the floor's by chance."""
    wf = walkable_field(from_boxes(WALLS + [(6.0, 9.0, 1.0, 3.0, 0.55, 0.6)], (-1, 11, -1, 7), ground_z=0.0,
                                   band=(-1.0, 3.0)), _carrier())
    z = RZ.RoomZone.build(wf, [ROOM_A], 0.0, goal_id="A", body=BODY, stage=STAGE)
    i, j = wf.grid.index(7.5, 2.0)
    assert np.isfinite(wf.level[:, j, i]).sum() == 2
    assert 3.0 < z.distance(7.5, 2.0, 0.0) < 10.0
    assert z.distance(7.5, 2.0, 0.6) == math.inf and z.distance(7.5, 2.0) == math.inf
    assert z.distance(7.5, 2.0, 0.35) == math.inf          # within a step of both levels: the nearest (0.6), not the first


def test_the_scorer_meets_a_stacked_cell_at_the_pose_s_resting_level(tmp_path):
    """The truth dump's poses carry the base's ``z`` and its ``base_h``; the scorer reads their difference, the resting
    level (``resting_level``): an end under the shelf on room B's floor is at its walk to room A; an end with no level
    takes the farther level (the shelf's top, no walk): in no zone, ``d_footprint_m`` null."""
    wf = walkable_field(from_boxes(WALLS + [(6.0, 9.0, 1.0, 3.0, 0.55, 0.6)], (-1, 11, -1, 7), ground_z=0.0,
                                   band=(-1.0, 3.0)), _carrier())
    z = RZ.RoomZone.build(wf, [ROOM_A], 0.0, goal_id="A", body=BODY, stage=STAGE)
    f = z.bound("area_T-L1-dev-0001", "cpu_capsule").save(tmp_path / RZ.ZONE_FILE)
    walked = z.distance(7.5, 2.0, 0.0)
    known = _score(_dump(tmp_path / "known", (7.5, 2.0), level=0.0), f)[0]["outcome"]
    unknown = _score(_dump(tmp_path / "unknown", (7.5, 2.0)), f)[0]["outcome"]
    assert known["d_footprint_m"] == pytest.approx(walked, abs=1e-3) and math.isfinite(walked)
    assert unknown["d_footprint_m"] is None and unknown["false_arrival"] is True
    assert RZ.resting_level({"z": 0.325, "base_h": 0.325}) == 0.0 and RZ.resting_level({"z": 0.3}) is None


# ----- the scorer ----------------------------------------------------------------------------------------------------
def _dump(d, end, *, goal_kind="place", episode_id="area_T-L1-dev-0001", stage="a" * 64, backend="cpu_capsule",
          via=(), level=None, base_h=0.325):
    """A truth dump of a walk from (8, 1) through ``via`` to ``end``; with ``level`` every pose carries ``z`` (the base:
    the level plus ``base_h``) and ``base_h``, as the truth dump writes them (``mapnav-truth-2``)."""
    d.mkdir(parents=True)
    pts = [(8.0, 1.0), *via, tuple(end)]
    lv = {} if level is None else {"z": level + base_h, "base_h": base_h}
    traj = [{"t": float(k), "x": x, "y": y, "yaw_deg": 0.0, **lv} for k, (x, y) in enumerate(pts)]
    (d / "trajectory.jsonl").write_text("".join(json.dumps(r) + "\n" for r in traj))
    goal = {"destination_id": "A", "goal_kind": goal_kind, "floor_level_m": 0.0, "front_nodes_source": "gt_graph",
            "front_nodes_world": {"P1": [2.5, 3.0]},
            "members": [{"id": "A#0", "footprint": [ROOM_A], "front_nodes_world": {"P1": [2.5, 3.0]}}]}
    doc = {"schema_version": "mapnav-truth-2", "goal": goal,
           "episode": {"area": INDOOR, "episode_id": episode_id, "goal": goal},
           "start_pose": {"x": 8.0, "y": 1.0, "yaw_deg": 0.0, **lv},
           "final_pose": {"x": end[0], "y": end[1], "yaw_deg": 0.0, **lv},
           "ref_length_m": 7.0, "ref_footprint_id": "A#0", "ref_front_node": "P1", "trajectory_file": "trajectory.jsonl",
           "loaded_identity": {"stage_sha256": stage}, "world": {"backend": backend}}
    (d / "episode_truth.json").write_text(json.dumps(doc))
    return d


def _score(d, zone_file, declared=True, geometry="g" * 64):
    rec = score.new_record(method="m", episode_id="e", area="T", body="capsule", run_id=d.name, seed=1, map_level="L1")
    rec["outcome"]["declared_arrival"] = declared
    cfg = dict(E.load_scorer_config(), success_zones={INDOOR: "indoor"})
    out, P = E.score_episode(rec, d, purpose="diagnostic", scorer_config=cfg, room_zone=zone_file,
                             room_zone_geometry=geometry)
    assert score.validate(out) == []
    return out, P


@pytest.fixture()
def zone_file(zone, tmp_path):
    return zone.bound("area_T-L1-dev-0001", "cpu_capsule").save(tmp_path / RZ.ZONE_FILE)


def test_a_room_goal_is_scored_by_walking_and_an_object_goal_by_its_footprint(tmp_path, zone_file):
    """The wall case at the scorer: a declared arrival 0.7 m into room B behind the 0.2 m wall (from A's
    outline in a straight line: 0.9 m) is no success and a false arrival for room A (its walk round by the doorway is far),
    while the same position scores a success for a goal that is not a room (O25's straight line, unchanged); and the
    parameters say how the zone was measured."""
    end = (5.1 + 0.7, 1.0)
    rec, P = _score(_dump(tmp_path / "room", end), zone_file)
    o = rec["outcome"]
    assert o["success"] is False and o["false_arrival"] is True and o["success_outer_zone"] is False
    assert o["d_footprint_m"] > 4.0 and o["success_oracle_autostop"] is False
    assert P["success_zones"]["measure"] == RZ.MEASURE and P["room_zone"]["goal"]["id"] == "A"
    assert set(o["success_zones"]) == {"scale", "headline_m", "middle_m", "outer_m"}
    obj, Q = _score(_dump(tmp_path / "object", end, goal_kind="landmark"), None)
    assert obj["outcome"]["success"] is True and obj["outcome"]["d_footprint_m"] == pytest.approx(0.9, abs=1e-3)
    assert "measure" not in Q["success_zones"] and "room_zone" not in Q


def test_the_reached_zone_metric_reads_the_walk_along_the_trajectory(tmp_path, zone_file):
    """The ladder's reached_zone (the path ever in the headline zone) reads the trajectory's walked distance for a room
    goal: a walk that passes 0.7 m into room B behind the wall and ends far never reached room A's zone; the same
    path reaches an object goal's straight-line ring. An end inside the wall (no standable cell within the radius)
    is in no zone."""
    via = [(5.8, 1.0)]
    room = _score(_dump(tmp_path / "room", (8.0, 5.0), via=via), zone_file)[0]
    obj = _score(_dump(tmp_path / "obj", (8.0, 5.0), via=via, goal_kind="landmark"), None)[0]
    assert room["metrics"]["values"]["reached_zone"]["value"] is False
    assert obj["metrics"]["values"]["reached_zone"]["value"] is True
    wall = _score(_dump(tmp_path / "wall", (5.0, 2.0)), zone_file)[0]["outcome"]
    assert wall["d_footprint_m"] is None and wall["false_arrival"] is True and wall["success"] is False


def test_through_the_doorway_the_columns_follow_the_walk(tmp_path, zone, zone_file):
    """Just through the doorway into room B: within the headline zone walked; farther along B's wall side: the 1.5 m
    and 2.0 m columns by the same walk."""
    pts = {}
    for y in np.arange(5.4, 1.0, -0.05):
        d = zone.distance(5.6, float(y))
        for r in (1.0, 1.5, 2.0):
            if d <= r:
                pts[r] = (5.6, float(y))
    want = {1.0: (True, True, True), 1.5: (False, True, True), 2.0: (False, False, True)}
    for r, end in pts.items():
        o = _score(_dump(tmp_path / f"c{r}", end), zone_file)[0]["outcome"]
        assert (o["success"], o["success_middle_zone"], o["success_outer_zone"]) == want[r]


def test_a_dump_whose_goal_and_row_differ_on_being_a_room_goal_is_refused(tmp_path, zone_file):
    """The scorer measures one goal by one measure: the room zone is read for the episode row's goal and the arrival
    test (``E.goal_arrival``) for the dump's own, so a dump in which only one of the two is a room goal is refused
    before either measure is taken."""
    for name, where in (("dump", ("goal",)), ("row", ("episode", "goal"))):
        d = _dump(tmp_path / name, (2.0, 2.0))
        doc = json.loads((d / "episode_truth.json").read_text())
        at = doc
        for key in where[:-1]:
            at = at[key]
        at[where[-1]] = dict(at[where[-1]], goal_kind="landmark")
        (d / "episode_truth.json").write_text(json.dumps(doc))
        with pytest.raises(ValueError, match="differ on being a room goal"):
            _score(d, zone_file if name == "dump" else None)


def test_a_room_goal_without_its_zone_or_with_another_run_s_is_refused(tmp_path, zone, zone_file):
    """The cache's check at the scorer: no zone file; a zone of another episode; of another stage; of another body
    (a backend its body does not report); of another room; a file changed after it was made; of another geometry
    product than the run was planned on (or none named): each refused (``RoomZoneError``), never scored by the
    straight line."""
    end = (2.0, 2.0)
    with pytest.raises(RZ.RoomZoneError, match="name no room zone file"):
        _score(_dump(tmp_path / "none", end), None)
    for name, kw, why in (("ep", {"episode_id": "area_T-L1-dev-0002"}, "episode"),
                          ("stage", {"stage": "b" * 64}, "stage"),
                          ("body", {"backend": "cpu_capsule_go2"}, "body")):
        with pytest.raises(RZ.RoomZoneError, match=why):
            _score(_dump(tmp_path / name, end, **kw), zone_file)
    other_room = RZ.RoomZone.build(_field_again(), [ROOM_A], 0.3, goal_id="A", body=BODY, stage=STAGE)
    f2 = other_room.bound("area_T-L1-dev-0001", "cpu_capsule").save(tmp_path / "z2" / RZ.ZONE_FILE)
    with pytest.raises(RZ.RoomZoneError, match="another room"):
        _score(_dump(tmp_path / "room2", end), f2)
    raw = np.load(zone_file)
    doc = json.loads(bytes(raw["doc"]).decode())
    np.savez(tmp_path / "edited.npz", dist=np.zeros_like(raw["dist"]), level=raw["level"],
             doc=np.frombuffer(json.dumps(doc).encode(), np.uint8))
    with pytest.raises(RZ.RoomZoneError, match="changed after it was made"):
        _score(_dump(tmp_path / "edited", end), tmp_path / "edited.npz")
    with pytest.raises(RZ.RoomZoneError, match="geometry product"):
        _score(_dump(tmp_path / "geo", end), zone_file, geometry="h" * 64)
    with pytest.raises(RZ.RoomZoneError, match="geometry product"):
        _score(_dump(tmp_path / "geo_none", end), zone_file, geometry=None)
    ok, _ = _score(_dump(tmp_path / "ok", end), zone_file)
    assert ok["outcome"]["success"] is True


def _field_again():
    return walkable_field(from_boxes(WALLS, (-1, 11, -1, 7), ground_z=0.0, band=(-1.0, 3.0)), _carrier())


def test_a_room_goal_without_its_floor_height_is_refused():
    with pytest.raises(RZ.RoomZoneError, match="floor height"):
        RZ.room_of({"destination_id": "A", "members": [{"footprint": [ROOM_A]}]})
    with pytest.raises(RZ.RoomZoneError, match="its room zone is needed"):
        E.goal_distance({"goal": {"goal_kind": "place", "destination_id": "A"}})


# ----- pooling -------------------------------------------------------------------------------------------------------
def test_records_of_two_zone_measures_never_pool_or_pair():
    """A row of walked room records and footprint-measured records is refused (``check_zone_measures``); the two never
    pair either (their scoring parameters differ, ``like_key``); records whose meta names no zones join either."""
    from test_pairing import CONFIG, META
    recs = []
    for i in range(4):
        r = score.new_record(method="m", episode_id=f"e{i}", area="T", body="capsule", run_id=f"r{i}", seed=0,
                             repeat=0, setting="U", row_label="U", map_level="L1", episode_set_key="es-" + "7" * 16,
                             identity=CONFIG)
        recs.append(r)
    walked = copy.deepcopy(META)
    walked["params"]["success_zones"] = {**walked["params"]["success_zones"], "measure": RZ.MEASURE}
    meta = {"r0": META, "r1": META, "r2": walked, "r3": walked}
    with pytest.raises(score.RowIdentityRefused, match="mixes success zones measured 2 ways: footprint in 2 run"):
        score.check_zone_measures(recs, meta)
    with pytest.raises(score.RowIdentityRefused, match="mixes success zones measured 2 ways"):
        score.check_record_row(recs, meta)                          # every row's check runs it
    score.check_record_row(recs, {r: walked for r in meta})
    score.check_zone_measures(recs, {"r0": walked, "r1": walked, "r2": walked, "r3": {}})
    assert score.record_zone_measure(recs[0], meta) == "footprint" and score.record_zone_measure(recs[2], meta) == "walk"
    assert score.like_key(META) != score.like_key(walked)
    with_zone = copy.deepcopy(walked)
    with_zone["params"]["room_zone"] = {"episode_id": "e2", "stage": {"stage_sha256": "c" * 64}}
    assert score.like_key(with_zone) == score.like_key(walked)       # the zone's own keys are per episode and stage


# ----- files ---------------------------------------------------------------------------------------------------------
def test_a_zone_saves_and_loads_by_its_content_digest(tmp_path, zone):
    path = zone.bound("e", "cpu_capsule").save(tmp_path / "z.npz")
    back = RZ.RoomZone.load(path)
    assert np.array_equal(back.dist, zone.dist, equal_nan=True) and back.doc["episode_id"] == "e"
    assert back.doc["body"]["backend"] == "cpu_capsule" and back.identity()["content_sha256"] == back.doc["content_sha256"]
    assert back.doc["floor_m2"] == zone.doc["floor_m2"] > 0


def test_a_sealed_run_re_scores_from_its_own_zone_after_a_code_change_and_its_code_never_pools(tmp_path, zone_file):
    """MAINTAINING 7.3: a run is re-scored from its inputs. A zone measured by other room-zone or stage-truth code
    than the code now (here: both changed after the run) still scores the sealed run, the same outcome; the codes go
    into the scoring parameters (``room_zone_code``, in the pairing key), so two runs whose zones came from different
    code never pair and a row of both is refused."""
    from test_pairing import CONFIG, META
    end = (2.0, 2.0)
    old = RZ.RoomZone.load(zone_file)
    doc = {k: v for k, v in old.doc.items() if k != "content_sha256"}
    f2 = RZ.RoomZone(old.dist, old.level, {**doc, "code_sha256": "0" * 64, "truth_code_sha256": "1" * 64}).save(
        tmp_path / "old_code" / RZ.ZONE_FILE)
    now, P = _score(_dump(tmp_path / "now", end), zone_file)
    then, Q = _score(_dump(tmp_path / "then", end), f2)
    assert then["outcome"] == now["outcome"] and then["outcome"]["success"] is True
    assert Q["room_zone_code"] == {"code_sha256": "0" * 64, "truth_code_sha256": "1" * 64}
    assert P["room_zone_code"] == {"code_sha256": RZ.code_sha256(), "truth_code_sha256": RZ.truth_code_sha256()}
    m1, m2 = copy.deepcopy(META), copy.deepcopy(META)
    for m, p in ((m1, P), (m2, Q)):
        m["params"]["success_zones"] = p["success_zones"]
        m["params"]["room_zone_code"] = p["room_zone_code"]
    assert score.like_key(m1) != score.like_key(m2)
    recs = [score.new_record(method="m", episode_id=f"e{i}", area="T", body="capsule", run_id=f"r{i}", seed=0,
                             repeat=0, setting="U", row_label="U", map_level="L1", episode_set_key="es-" + "7" * 16,
                             identity=CONFIG) for i in range(2)]
    with pytest.raises(score.RowIdentityRefused, match="mixes success zones measured 2 ways"):
        score.check_record_row(recs, {"r0": m1, "r1": m2})
    score.check_record_row(recs, {"r0": m1, "r1": copy.deepcopy(m1)})


def test_each_trajectory_row_is_met_at_its_own_level(tmp_path):
    """The path's distances (the reached_zone metric) meet each row at its own resting level: over a shelf 0.6 m up in
    room A (x 1 .. 3, y 1 .. 3, reached by no step), a row on A's floor under it is in A's zone; the same row with no
    level takes the shelf's top (no walk): the walk never reached the zone, though it ended far either way."""
    wf = walkable_field(from_boxes(WALLS + [(1.0, 3.0, 1.0, 3.0, 0.55, 0.6)], (-1, 11, -1, 7), ground_z=0.0,
                                   band=(-1.0, 3.0)), _carrier())
    z = RZ.RoomZone.build(wf, [ROOM_A], 0.0, goal_id="A", body=BODY, stage=STAGE)
    f = z.bound("area_T-L1-dev-0001", "cpu_capsule").save(tmp_path / RZ.ZONE_FILE)
    assert z.distance(2.0, 2.0, 0.0) == 0.0 and z.distance(2.0, 2.0) == math.inf
    known = _score(_dump(tmp_path / "known", (8.0, 5.0), via=[(2.0, 2.0)], level=0.0), f)[0]
    unknown = _score(_dump(tmp_path / "unknown", (8.0, 5.0), via=[(2.0, 2.0)]), f)[0]
    assert known["metrics"]["values"]["reached_zone"]["value"] is True
    assert unknown["metrics"]["values"]["reached_zone"]["value"] is False
