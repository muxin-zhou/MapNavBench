"""THE scorer (``mapnav_eval.score.episode``) and its compliance columns (``score.compliance``).

The golden outputs (``data/score/golden.json``) are made by ``tests/score_golden.py`` (run it to re-pin; ``--check``
compares): three truth dumps (``data/score/truth/``) under their labels, scored against this repository's
``data/truth/area_C/gt_graph``, and 12 compliance trajectories. Today's scorer must reproduce every field of the record it
fills, exactly. The rest: the multi-footprint goal, the success zones of each setting, the auto-stop, the path length,
the init gate, the localization columns and every scoring refusal, on synthetic dumps with explicit values (their
episode row is area C's, outdoors, unless a test names another area). CPU only, no simulator.
"""
import copy
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

import score_golden as G
from mapnav_eval import paths, score
from mapnav_eval.provenance import area_rule_identity
from mapnav_eval.score import compliance as C
from mapnav_eval.score import episode as E
from mapnav_eval.score.record import RUN_FIELDS
from mapnav_eval.score.warp import load_eval_warp, nodes_world_from_eval_warp
from mapnav_eval.sim.oracle import nearest_node

DATA = G.DATA
GOLDEN = json.loads(G.GOLDEN_FILE.read_text())
REPO = paths.require_repo()
GT = REPO / "data" / "truth" / "area_C" / "gt_graph"
CASES = [(name, label) for name in sorted(GOLDEN["cases"]) for label in sorted(GOLDEN["cases"][name])]
SCORED = [c for c in CASES if "refused" not in GOLDEN["cases"][c[0]][c[1]]]
REFUSED = [c for c in CASES if "refused" in GOLDEN["cases"][c[0]][c[1]]]
DROP = object()
_golden_record = G.golden_record


def _copy_dump(dst: Path, name: str, **edit) -> Path:
    """A copy of a golden truth dump with top-level fields of episode_truth.json replaced (``DROP``: removed)."""
    shutil.copytree(DATA / "truth" / name, dst)
    doc = json.loads((dst / "episode_truth.json").read_text())
    for k, v in edit.items():
        if v is DROP:
            doc.pop(k, None)
        else:
            doc[k] = v
    (dst / "episode_truth.json").write_text(json.dumps(doc))
    return dst


def _dump(d: Path, traj, goal, *, ref=(12.0, "D1", "P1"), **extra) -> Path:
    """A minimal truth dump: trajectory rows {t, x, y[, rescue]}, the goal (front nodes from the GT graph), the frozen
    reference (length, footprint id, front node), the episode row's area (area C's unless ``episode`` is given) and any
    other top-level field."""
    d.mkdir(parents=True)
    (d / "trajectory.jsonl").write_text("".join(json.dumps(r) + "\n" for r in traj))
    doc = {"schema_version": "mapnav-truth-1", "episode": {"area": "area_C"},
           "goal": {"front_nodes_source": "gt_graph", **goal},
           "start_pose": {"x": traj[0]["x"], "y": traj[0]["y"], "yaw_deg": 0.0},
           "final_pose": {"x": traj[-1]["x"], "y": traj[-1]["y"], "yaw_deg": 0.0},
           "ref_length_m": ref[0], "ref_footprint_id": ref[1], "ref_front_node": ref[2],
           "trajectory_file": "trajectory.jsonl", **extra}
    (d / "episode_truth.json").write_text(json.dumps(doc))
    return d


def _score(d: Path, declared, **kw):
    """(record, parameters) of a diagnostic scoring; the scored record must validate."""
    rec = score.new_record(method="hm4", episode_id="e", area="C", body="point", run_id=d.name, seed=1, map_level="L1")
    rec["outcome"]["declared_arrival"] = declared
    out, P = E.score_episode(rec, d, **{"purpose": "diagnostic", **kw})
    assert score.validate(out) == []
    return out, P


def _square(cx, cy, h=1.0):
    return [[cx - h, cy - h], [cx + h, cy - h], [cx + h, cy + h], [cx - h, cy + h], [cx - h, cy - h]]


# ------------------------------------------------------------------------------------------------- the golden outputs
def test_the_golden_file_is_complete_and_in_the_generators_form():
    """Every case of the generator, in its text form: with the per-case tests below, the file is what
    ``score_golden.py`` writes today."""
    assert len(SCORED) == 6 and len(REFUSED) == 2 and len(GOLDEN["compliance"]["results"]) == 12
    assert sorted(p.name for p in (DATA / "truth").iterdir()) == ["isaac-placement", "isaac-smoke", "kinematic-smoke"]
    assert {n: sorted(labels) for n, labels in GOLDEN["cases"].items()} == {n: sorted(v) for n, v in G.CASES.items()}
    assert GOLDEN["made_by"] == G.MADE_BY and GOLDEN["compliance"]["seed"] == G.COMPLIANCE_SEED
    assert G.GOLDEN_FILE.read_text() == G.text(GOLDEN) and G.gt_dir() == GT


@pytest.mark.parametrize("name,label", SCORED, ids=[f"{n}|{l}" for n, l in SCORED])
def test_the_scorer_reproduces_its_golden_outputs(name, label):
    got = G.score_case(name, label, GT)
    assert "refused" not in got, got
    assert set(got["outcome"]) == set(RUN_FIELDS["outcome"])
    assert got == GOLDEN["cases"][name][label]
    assert got["errors"] == [] and got["P"]["scorer_config_sha256"] == E.load_scorer_config()["_sha256"]


@pytest.mark.parametrize("name,label", REFUSED, ids=[f"{n}|{l}" for n, l in REFUSED])
def test_the_scorer_reproduces_its_golden_refusals(name, label):
    """The smoke dumps predate the out-of-area rule: never scored as a comparison."""
    assert G.score_case(name, label, GT) == GOLDEN["cases"][name][label] == {"refused": "AreaRuleError"}


def test_the_compliance_columns_reproduce_their_golden_outputs():
    """Scored over the frame + 20 m band raster (the GT directory has it)."""
    fx = G.compliance_fixtures(GT, GOLDEN["compliance"]["seed"])
    got = [list(C.carriageway_compliance(rows, rescue, GT)) for rows, rescue in fx]
    assert got == GOLDEN["compliance"]["results"]
    assert sum(r.any() for _, r in fx) == 4 and all(m > 0 and n >= 1 for m, n in got)


# ------------------------------------------------------------------------------------------------- goals and outcomes
def test_multi_footprint_goal_legal_path_nearest_differs(tmp_path):
    """Footprint A is the straight-line nearest to the start (5 m) but a wall makes B the legal-path nearest: the
    frozen reference names B. The goal-node distance is to B's front node; the footprint distance is the minimum over
    A and B; SPL uses the frozen reference length."""
    traj = [{"t": float(t), "x": float(x), "y": 0.0} for t, x in enumerate(range(0, 31, 2))]   # 0 -> 30 m along x
    goal = {"destination_id": "LMX", "name": "Twin kiosks",
            "members": [{"id": "A", "footprint": [_square(0.0, 6.0)], "front_nodes_world": {"PA": [0.0, 4.5]}},
                        {"id": "B", "footprint": [_square(33.0, 0.0)], "front_nodes_world": {"PB": [31.0, 0.0]}}],
            "front_nodes_world": {"PA": [0.0, 4.5], "PB": [31.0, 0.0]}}
    d = _dump(tmp_path / "multi", traj, goal, ref=(31.0, "B", "PB"))
    members = E.goal_members(json.loads((d / "episode_truth.json").read_text()))
    straight = min(members, key=lambda m: E.dist_to_footprint(m["geom"], (0.0, 0.0)))
    assert straight["id"] == "A" and E.dist_to_footprint(straight["geom"], (0.0, 0.0)) == 5.0   # the two rules differ
    rec, P = _score(d, True)
    o = rec["outcome"]
    assert o["d_footprint_m"] == 2.0 and o["success"] is True         # 2 m from B (29.4 m from A)
    assert o["d_goal_node_m"] == 1.0 and o["success_goal_node"] is True   # to PB (B's front), not PA (30.3 m)
    assert o["path_length_m"] == 30.0 and o["ref_length_m"] == 31.0 and o["spl"] == 1.0     # path 30 <= ref 31
    assert o["success_oracle_autostop"] is True
    assert P["goal_members"] == 2
    assert P["nearest_member"] == {"index": 1, "id": "B", "front_node": "PB", "how": "frozen in the row"}
    bad = json.loads((d / "episode_truth.json").read_text())
    bad["ref_footprint_id"] = "C"                                       # not a footprint of the goal: refused
    (d / "episode_truth.json").write_text(json.dumps(bad))
    with pytest.raises(E.FrozenReferenceError):
        _score(d, True)


HUB_NODES = [(-20.0, 0.0), (0.0, -20.0), (20.0, 0.0), (0.0, 20.0)]   # a diamond of branch nodes around (0, 0)


def _hub_goal(nodes=HUB_NODES):
    """A hub goal as the episode draw writes one (``goal_kind`` hub): its members are branch nodes, each a position."""
    fronts = {f"n{i}": list(p) for i, p in enumerate(nodes)}
    return {"destination_id": "hub", "name": "Roundabout", "goal_kind": "hub", "kind": "ring",
            "members": [{"id": f"n{i}", "position": list(p), "front_nodes_world": {f"n{i}": list(p)}}
                        for i, p in enumerate(nodes)], "front_nodes_world": fronts}


@pytest.mark.parametrize("where,end,d_area,success,middle", [
    ("the centre, 20 m from every node", (0.0, 0.0), 0.0, True, True),
    ("2 m outside the edge between two nodes", (11.7678, 11.7678), 2.0, True, True),
    ("6 m outside that edge", (14.5962, 14.5962), 6.0, False, False)])
def test_a_hub_is_scored_as_the_area_its_branch_nodes_enclose(tmp_path, where, end, d_area, success, middle):
    """O89 (the owner, 3 Nov): a hub's
    footprint is the convex hull of its branch nodes (0.5 m discs), so a declared arrival anywhere inside is at the goal
    (d_F 0) and the headline zone reaches 3 m around the edge. Before O89 the centre was 19.5 m from the goal."""
    traj = [{"t": 0.0, "x": 60.0, "y": 0.0}, {"t": 1.0, "x": end[0], "y": end[1]}]
    d = _dump(tmp_path / "hub", traj, _hub_goal(), ref=(40.0, "n2", "n2"))
    rec, P = _score(d, True)
    o = rec["outcome"]
    assert o["d_footprint_m"] == pytest.approx(d_area, abs=0.01)
    assert o["success"] is success and o["false_arrival"] is (not success)
    assert o["success_middle_zone"] is middle and o["success_outer_zone"] is True
    assert P["goal_members"] == 4 and P["goal_area"] == "hub: the convex hull of its 4 branch nodes (O89)"
    undeclared, _ = _score(d, False)                                   # an end inside without a declaration
    assert undeclared["outcome"]["success"] is False and undeclared["outcome"]["false_arrival"] is False
    assert undeclared["outcome"]["success_oracle_autostop"] is success   # the path reached the area: a diagnostic


def test_a_goal_of_several_footprints_that_is_no_hub_keeps_the_nearest_footprint(tmp_path):
    """Only a hub is one area: the same four discs as an ordinary goal of several footprints leave the centre 19.5 m
    from the goal, the nearest disc's edge."""
    goal = {k: v for k, v in _hub_goal().items() if k not in ("goal_kind", "kind")}
    traj = [{"t": 0.0, "x": 60.0, "y": 0.0}, {"t": 1.0, "x": 0.0, "y": 0.0}]
    rec, P = _score(_dump(tmp_path / "set", traj, goal, ref=(40.0, "n2", "n2")), True)
    assert rec["outcome"]["d_footprint_m"] == pytest.approx(19.5, abs=0.01) and rec["outcome"]["success"] is False
    assert P["goal_area"] is None


def test_the_outcome_rules(tmp_path):
    traj = [{"t": 0, "x": 0.0, "y": 0.0}, {"t": 1, "x": 10.0, "y": 0.0}, {"t": 2, "x": 10.0, "y": 4.0}]
    fp = [[12, 6], [16, 6], [16, 10], [12, 10]]               # footprint corner at (12, 6): the end is 2.83 m away
    goal = {"destination_id": "D1", "footprint_polygon": fp, "front_nodes_world": {"P1": [11, 5], "P2": [30, 30]}}
    o = _score(_dump(tmp_path / "a", traj, goal), True)[0]["outcome"]
    assert o["d_footprint_m"] == pytest.approx(2.828, abs=1e-3)
    assert o["success"] and o["success_middle_zone"] and o["success_outer_zone"]
    assert o["d_goal_node_m"] == pytest.approx(1.414, abs=1e-3) and o["success_goal_node"]
    assert o["path_length_m"] == pytest.approx(14.0) and o["ref_length_m"] == 12.0
    assert o["spl"] == pytest.approx(12.0 / 14.0, abs=1e-4) and o["success_oracle_autostop"] is True
    o2 = _score(_dump(tmp_path / "b", traj, goal), False)[0]["outcome"]     # no declared arrival: never a success
    assert (o2["success"], o2["success_middle_zone"], o2["success_outer_zone"], o2["success_goal_node"]) == \
        (False, False, False, False)
    assert o2["spl"] == 0.0 and o2["success_oracle_autostop"] is True       # the auto-stop is not the declaration's
    o3 = _score(_dump(tmp_path / "c", traj, goal), None)[0]["outcome"]      # unknown declaration: flags unknown
    assert (o3["success"], o3["success_middle_zone"], o3["success_outer_zone"], o3["success_goal_node"]) == \
        (None, None, None, None)
    assert o3["spl"] is None and o3["success_oracle_autostop"] is True
    far = {"destination_id": "D1", "footprint_polygon": [[20, 20], [21, 20], [21, 21]],
           "front_nodes_world": {"P1": [19, 14]}}
    o4 = _score(_dump(tmp_path / "d", traj, far), True)[0]["outcome"]
    assert not o4["success"] and not o4["success_oracle_autostop"]
    assert o4["d_goal_node_m"] == pytest.approx(13.45, abs=0.01) and o4["success_goal_node"] is False   # 10 m radius
    assert _score(_dump(tmp_path / "e", traj, far), True, goal_node_radius=15.0)[0]["outcome"]["success_goal_node"]
    assert E.dist_to_footprint(E.footprint_geometry({"footprint_polygon": fp}), (14, 8)) == 0.0   # inside: 0
    with pytest.raises(E.FrozenReferenceError):                 # no frozen reference: refused (no recompute)
        _score(_dump(tmp_path / "f", traj, goal, ref=(None, None, None)), True)


AREAS = {"outdoor": "area_C", "indoor": "area_I"}         # area_I: an indoor area the zone tests' scorer config names


def _zones_config(**areas) -> dict:
    """The scorer config with ``success_zones`` naming area C outdoor and area_I indoor, and any other ``areas``."""
    return dict(E.load_scorer_config(), success_zones={AREAS[s]: s for s in AREAS} | areas)


@pytest.mark.parametrize("scale,gap,want", [
    ("outdoor", 2.5, (True, True, True)), ("outdoor", 3.0, (True, True, True)), ("outdoor", 4.0, (False, True, True)),
    ("outdoor", 5.0, (False, True, True)), ("outdoor", 7.0, (False, False, True)),
    ("outdoor", 10.0, (False, False, True)), ("outdoor", 12.0, (False, False, False)),
    ("indoor", 0.5, (True, True, True)), ("indoor", 1.0, (True, True, True)), ("indoor", 1.2, (False, True, True)),
    ("indoor", 1.5, (False, True, True)), ("indoor", 1.8, (False, False, True)), ("indoor", 2.0, (False, False, True)),
    ("indoor", 2.5, (False, False, False))])
def test_the_success_zones_have_a_scale_per_setting(tmp_path, scale, gap, want):
    """Owner decision O25 (outdoors R6): the episode's zones are its area's setting's (the scorer config's
    ``success_zones``), each measured from the goal's footprint and closed: success and the false arrival at the
    headline zone, the auto-stop at it by default, ``success_middle_zone`` and ``success_outer_zone`` at the middle and
    outer zones (outdoors 3, 5 and 10 m, indoors 1.0, 1.5 and 2.0 m); the record and the parameters say which."""
    goal = {"destination_id": "D1", "footprint_polygon": [[0, 0], [2, 0], [2, 2], [0, 2]],
            "front_nodes_world": {"P1": [1.0, 1.0]}}
    traj = [{"t": 0.0, "x": 2.0 + gap, "y": 30.0}, {"t": 1.0, "x": 2.0 + gap, "y": 1.0}]   # ends `gap` m east of it
    d = _dump(tmp_path / "r", traj, goal, episode={"area": AREAS[scale]})
    rec, P = _score(d, True, scorer_config=_zones_config())
    o, zones = rec["outcome"], {"scale": scale, **E.ZONE_SCALES[scale]}
    assert o["d_footprint_m"] == gap and o["success_zones"] == P["success_zones"] == zones
    assert (o["success"], o["success_middle_zone"], o["success_outer_zone"]) == want
    assert o["false_arrival"] is (not want[0]) and o["success_oracle_autostop"] is want[0]
    assert P["autostop_radius"] == zones["headline_m"] and "delta" not in P


def test_an_episode_whose_area_has_no_success_zones_is_refused(tmp_path):
    """Owner decision O25: the zones are those of the episode's area's setting, its ``success_zones`` entry in the
    scorer config (area C: outdoor). A truth dump without an episode row, a row without an area, an area the config
    names no setting for and a setting that is not a scale of ``ZONE_SCALES`` are refused (``SuccessZonesError``, a
    scoring refusal: the episode is not scored), never scored at another area's zones."""
    assert E.success_zones("area_C") == {"scale": "outdoor", **E.ZONE_SCALES["outdoor"]}
    assert E.success_zones("area_I", _zones_config()) == {"scale": "indoor", **E.ZONE_SCALES["indoor"]}
    goal = {"destination_id": "D1", "footprint_polygon": [[0, 0], [2, 0], [2, 2], [0, 2]],
            "front_nodes_world": {"P1": [1.0, 1.0]}}
    traj = [{"t": 0.0, "x": 9.0, "y": 1.0}, {"t": 1.0, "x": 3.0, "y": 1.0}]
    for i, (episode, cfg, words) in enumerate((
            (None, None, "area None has no success zones"), ({"episode_id": "e"}, None, "area None"),
            ({"area": "area_Z"}, None, "area 'area_Z' has no success zones: the scorer config"),
            ({"area": "area_I"}, None, "names no setting for it"),
            ({"area": "area_C"}, _zones_config(area_C="underwater"), "names 'underwater' for it"),
            ({"area": "area_C"}, dict(E.load_scorer_config(), success_zones={}), "names no setting for it"))):
        d = _dump(tmp_path / f"t{i}", traj, goal, episode=episode)
        with pytest.raises(E.SuccessZonesError, match=words):
            _score(d, True, **({} if cfg is None else {"scorer_config": cfg}))
    with pytest.raises(E.SuccessZonesError):
        E.success_zones(["area_C"])                            # not an area id: no setting, whatever its type
    assert E.SuccessZonesError in score.REFUSALS               # the score CLI refuses it in one line, not scored


@pytest.mark.parametrize("gap", [2.5, 3.0, 3.001, 4.0, 12.0])
@pytest.mark.parametrize("declared", [True, False, None])
def test_a_false_arrival_is_a_declared_arrival_beyond_the_headline_zone(tmp_path, gap, declared):
    """false_arrival: True iff arrival was declared and d_footprint_m is beyond the headline zone (area C, outdoors:
    3 m, exclusive: exactly 3 m is a success, not a false arrival); False without a declaration; null with an unknown
    one. The init gate plays no part: a declared arrival on the goal after a failed gate is no success and no false
    arrival."""
    goal = {"destination_id": "D1", "footprint_polygon": [[0, 0], [2, 0], [2, 2], [0, 2]],
            "front_nodes_world": {"P1": [1.0, 1.0]}}
    traj = [{"t": 0.0, "x": 2.0 + gap, "y": 30.0}, {"t": 1.0, "x": 2.0 + gap, "y": 1.0}]
    d = _dump(tmp_path / "f", traj, goal)
    want = None if declared is None else bool(declared and gap > E.ZONE_SCALES["outdoor"]["headline_m"])
    for gate in (None, {"pass": False, "hops": 3, "max_hops": 1, "given": False}):
        o = _score(d, declared, init_gate=gate)[0]["outcome"]
        assert o["false_arrival"] is want
        if declared and gate is None:                     # a declared arrival is one or the other
            assert o["success"] is (not want)


def test_the_false_arrival_rule_follows_the_headline_zone():
    """The one rule (``score.false_arrival``): beyond the headline zone its caller gives (the episode's: there is no
    default radius); an unknown distance after a declared arrival is unknown; no declaration is never a false arrival,
    whatever the distance."""
    for headline in (E.ZONE_SCALES["outdoor"]["headline_m"], E.ZONE_SCALES["indoor"]["headline_m"]):
        assert score.false_arrival(True, headline, headline) is False
        assert score.false_arrival(True, headline + 1e-9, headline) is True
        assert score.false_arrival(True, 15.971, headline) is True and score.false_arrival(True, 0.0, headline) is False
        assert score.false_arrival(True, None, headline) is None and score.false_arrival(None, 20.0, headline) is None
        assert score.false_arrival(False, None, headline) is False
        assert score.false_arrival(False, 50.0, headline) is False
    assert score.false_arrival(True, 2.0, 3.0) is False and score.false_arrival(True, 2.0, 1.0) is True
    with pytest.raises(TypeError):
        score.false_arrival(True, 2.0)                       # the radius is the episode's, never a default


def test_the_auto_stop_fires_at_any_footprint(tmp_path):
    """The path passed 3 m from footprint A, not the frozen reference B, and ended far from both. The goal node stays
    B's front node (the frozen one), although A's front node is nearer to the end."""
    goal = {"destination_id": "LMY", "front_nodes_world": {"PA": [0.0, 2.5], "PB": [50.0, -2.0]},
            "members": [{"id": "A", "footprint": [_square(0.0, 4.0)], "front_nodes_world": {"PA": [0.0, 2.5]}},
                        {"id": "B", "footprint": [_square(50.0, 0.0)], "front_nodes_world": {"PB": [50.0, -2.0]}}]}
    traj = [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": 20.0, "x": 0.0, "y": -20.0}]
    o = _score(_dump(tmp_path / "any", traj, goal, ref=(50.0, "B", "PB")), True)[0]["outcome"]
    assert o["success_oracle_autostop"] is True and o["d_footprint_m"] == 23.0 and o["success"] is False
    assert o["d_goal_node_m"] == 53.141 and o["success_goal_node"] is False   # to PB (50, -2); PA is 22.5 m away


def test_the_path_length_excludes_rescue_jumps(tmp_path):
    rows = np.array([[0.0, 0.0, 0.0, 0.0], [1.0, 10.0, 0.0, 0.0], [1.0, 50.0, 0.0, 0.0], [2.0, 51.0, 0.0, 0.0]])
    rescue = np.array([False, False, True, False])               # the row the rescue jumped to
    assert E.path_length(rows, rescue) == 11.0                    # 0 -> 10 and 50 -> 51; the 40 m jump excluded
    assert list(E.cumulative_length(rows, rescue)) == [0.0, 10.0, 10.0, 11.0]
    teleport = np.array([[0.0, 0.0, 0.0, 0.0], [1.0, 5.0, 0.0, 0.0], [1.0, 9.0, 0.0, 0.0], [2.0, 10.0, 0.0, 0.0]])
    assert E.path_length(teleport, np.zeros(4, bool)) == 6.0      # a jump at one time stamp is excluded unflagged too
    traj = [{"t": 0, "x": 0.0, "y": 0.0}, {"t": 1, "x": 10.0, "y": 0.0}, {"t": 1, "x": 50.0, "y": 0.0, "rescue": True},
            {"t": 2, "x": 51.0, "y": 0.0}]
    goal = {"destination_id": "D1", "footprint_polygon": [[60, -1], [62, -1], [62, 1], [60, 1]],
            "front_nodes_world": {"P1": [59.0, 0.0]}}
    o = _score(_dump(tmp_path / "rows", traj, goal), True)[0]["outcome"]
    assert o["path_length_m"] == 11.0                            # the scorer, from the trajectory
    # without row flags, a rescue time in the dump marks the jump into the last row at that time (the restored pose),
    # as the row flag does: the step into the fallen pose (0 -> 10) was walked and counts
    unflagged = [{k: v for k, v in r.items() if k != "rescue"} for r in traj]
    o = _score(_dump(tmp_path / "times", unflagged, goal, rescues=[{"t": 1}]), True)[0]["outcome"]
    assert o["path_length_m"] == 11.0
    o = _score(_dump(tmp_path / "both", traj, goal, rescues=[{"t": 1}]), True)[0]["outcome"]
    assert o["path_length_m"] == 11.0                            # the flag and the time name the same jump
    o = _score(_dump(tmp_path / "given", traj, goal, path_length_m=12.5), True)[0]["outcome"]
    assert o["path_length_m"] == 12.5                            # the dump's own path length (dump_truth's) wins


# ------------------------------------------------------------------------------------------------- the init gate
def test_a_failed_init_gate_fails_every_success_but_not_the_autostop(tmp_path):
    """A success counts only when the init gate did not fail; the auto-stop diagnostic and the distances stay."""
    traj = [{"t": 0, "x": 0.0, "y": 0.0}, {"t": 1, "x": 10.0, "y": 0.0}, {"t": 2, "x": 10.0, "y": 4.0}]
    goal = {"destination_id": "D1", "footprint_polygon": [[12, 6], [16, 6], [16, 10], [12, 10]],
            "front_nodes_world": {"P1": [11, 5]}}
    d = _dump(tmp_path / "gate", traj, goal)                   # declared, 2.83 m from the footprint, 1.41 m from P1
    flags = ("success", "success_middle_zone", "success_outer_zone", "success_goal_node")
    passed = {"pass": True, "hops": 0, "max_hops": 1, "given": False}
    for gate in (None, passed):
        o = _score(d, True, init_gate=gate)[0]["outcome"]
        assert tuple(o[k] for k in flags) == (True, True, True, True) and o["spl"] == pytest.approx(12.0 / 14.0, abs=1e-4)
    failed = {"pass": False, "hops": 3, "max_hops": 1, "given": False}
    rec, _ = _score(d, True, init_gate=failed)
    o = rec["outcome"]
    assert tuple(o[k] for k in flags) == (False, False, False, False) and o["spl"] == 0.0
    assert o["success_oracle_autostop"] is True and o["d_footprint_m"] == pytest.approx(2.828, abs=1e-3)
    assert o["d_goal_node_m"] == pytest.approx(1.414, abs=1e-3)
    assert rec["localization"]["initial"]["gate"] == failed and rec["localization"]["initial"]["gate"] is not failed
    o = _score(d, None, init_gate=failed)[0]["outcome"]        # an unknown declaration stays unknown
    assert tuple(o[k] for k in flags) == (None, None, None, None) and o["spl"] is None


# ------------------------------------------------------------------------------------------------- localization
NODES = {"a": [0.0, 0.0], "b": [10.0, 0.0], "c": [20.0, 0.0], "d": [30.0, 0.0], "e": [0.0, 30.0]}
TOPO = {"nodes": [{"id": k} for k in NODES],
        "edges": [{"u": "a", "v": "b"}, {"u": "b", "v": "c"}, {"u": "c", "v": "d"}]}            # e: no edge
GOAL = {"destination_id": "D1", "footprint_polygon": [[40, -1], [42, -1], [42, 1], [40, 1]],
        "front_nodes_world": {"P1": [39.0, 0.0]}}


def test_the_initial_localization(tmp_path):
    """``localization.initial``: the committed node, the topology node nearest the TRUE start, their hops on the
    topology graph and the true start's distance to the committed node."""
    traj = [{"t": 0.0, "x": 1.0, "y": 0.5}, {"t": 1.0, "x": 2.0, "y": 0.5}]          # the start is nearest a
    d = _dump(tmp_path / "loc", traj, GOAL, nodes_world=NODES)

    def initial(**kw):
        return _score(d, True, **kw)[0]["localization"]["initial"]

    assert initial(committed_node="c", topology=TOPO) == {"committed_node": "c", "true_nearest_node": "a", "hops": 2,
                                                          "graph_error_m": 19.007, "gate": None}
    assert initial(committed_node="a", topology=TOPO) == {"committed_node": "a", "true_nearest_node": "a", "hops": 0,
                                                          "graph_error_m": 1.118, "gate": None}
    gate = {"pass": True, "hops": 1, "max_hops": 1, "given": False}
    assert initial(committed_node="b", topology=TOPO, init_gate=gate) == {
        "committed_node": "b", "true_nearest_node": "a", "hops": 1, "graph_error_m": 9.014, "gate": gate}
    assert initial(committed_node="c") == {"committed_node": "c", "true_nearest_node": "a", "hops": None,
                                           "graph_error_m": 19.007, "gate": None}          # no topology: no hops
    assert initial(committed_node="e", topology=TOPO)["hops"] is None                     # no path between them
    assert initial(committed_node="e", topology=TOPO)["graph_error_m"] == 29.517
    assert initial(committed_node="zz", topology=TOPO) == {"committed_node": "zz", "true_nearest_node": "a",
                                                           "hops": None, "graph_error_m": None, "gate": None}
    assert initial(topology=TOPO) == {"committed_node": None, "true_nearest_node": "a", "hops": None,
                                      "graph_error_m": None, "gate": None}

    class Warp:                                                  # image fractions -> world: 100 m per unit
        def frac_to_world(self, fx, fy):
            return 100.0 * fx, 100.0 * fy

    d2 = _dump(tmp_path / "warp", traj, GOAL)                  # no nodes in the dump: the topology through the warp
    topo = {"nodes": [{"id": "a", "fx": 0.0, "fy": 0.0}, {"id": "b", "fx": 0.1, "fy": 0.0}],
            "edges": [{"u": "a", "v": "b"}]}
    rec, _ = _score(d2, True, committed_node="b", topology=topo, warp=Warp())
    assert rec["localization"]["initial"] == {"committed_node": "b", "true_nearest_node": "a", "hops": 1,
                                              "graph_error_m": 9.014, "gate": None}
    rec, _ = _score(d2, True, committed_node="b", topology=topo)                     # no warp: no nodes, no values
    assert rec["localization"]["initial"] == {"committed_node": "b", "true_nearest_node": None, "hops": None,
                                              "graph_error_m": None, "gate": None}
    assert rec["localization"]["moving_steps"] is None


def _bfs_hops(topo, a, b):
    adj = {}
    for e in topo["edges"]:
        adj.setdefault(str(e["u"]), set()).add(str(e["v"]))
        adj.setdefault(str(e["v"]), set()).add(str(e["u"]))
    seen, frontier, k = {a}, [a], 0
    while frontier:
        if b in frontier:
            return k
        frontier = [n for f in frontier for n in adj.get(f, ()) if n not in seen]
        seen.update(frontier)
        k += 1
    return None


def test_the_scorer_places_topology_nodes_like_the_oracle(tmp_path):
    """Without nodes in the dump, the scorer places the parse's topology nodes through the eval-side warp, as the
    oracle's ``nearest_node`` does: on area C L1 both name the same node nearest the true start."""
    d = _copy_dump(tmp_path / "kin", "kinematic-smoke", nodes_world=None)
    topo = json.loads((REPO / "data" / "areas" / "area_C" / "L1" / "prior" / "topology.json").read_text())
    w = load_eval_warp(REPO / "data" / "truth" / "area_C" / "L1" / "warp.json")
    nodes = nodes_world_from_eval_warp(topo, w)
    start = json.loads((d / "episode_truth.json").read_text())["start_pose"]
    true_n = nearest_node(start["x"], start["y"], nodes)
    committed = next(str(n["id"]) for n in topo["nodes"] if _bfs_hops(topo, str(n["id"]), true_n) == 2)
    rec, _ = E.score_episode(_golden_record("kin", True), d, gt_dir=GT, purpose="diagnostic", topology=topo, warp=w,
                             committed_node=committed)
    ini = rec["localization"]["initial"]
    assert ini["true_nearest_node"] == true_n and ini["hops"] == 2
    assert ini["graph_error_m"] == round(float(np.hypot(nodes[committed][0] - start["x"],
                                                        nodes[committed][1] - start["y"])), 3)


def test_moving_steps_skip_the_first_localization(tmp_path):
    """``localization.moving_steps``: every localization AFTER the first (the first is the initial one), each against
    the topology node nearest the true position at its ``t_s``, binned by the true distance walked."""
    traj = [{"t": float(t), "x": float(t), "y": 0.0} for t in range(31)]            # 1 m/s along x, 0 -> 30 m
    d = _dump(tmp_path / "steps", traj, GOAL, nodes_world=NODES)
    locs = [{"t_s": 0.0, "node": "d"},        # the initial localization (wrong on purpose): not a moving step
            {"t_s": 9.0, "node": "b"},        # true nearest b: right, 1 m off
            {"t_s": 14.0, "node": "b"},       # true nearest b: right, 4 m off
            {"t_s": 16.0, "node": "b"},       # true nearest c: its neighbour, 6 m off
            {"t_s": 29.0, "node": "a"},       # true nearest d: wrong, 29 m off
            {"t_s": 20.0, "node": "zz"},      # not a topology node: wrong, no distance
            {"t_s": None, "node": "c"}]       # no time: not counted
    rec, P = _score(d, True, topology=TOPO, localizations=locs, bin_m=10.0)
    assert P["bin_m"] == 10.0
    assert rec["localization"]["moving_steps"] == {
        "n": 5, "node_acc": 0.4, "nbr_acc": 0.6, "err_m_mean": 10.0,
        "per_metre": {"bin_m": 10.0, "basis": "true distance walked at the localization", "bins": [
            {"from_m": 0.0, "to_m": 10.0, "n": 1, "node_acc": 1.0, "nbr_acc": 1.0, "err_m_mean": 1.0},
            {"from_m": 10.0, "to_m": 20.0, "n": 2, "node_acc": 0.5, "nbr_acc": 1.0, "err_m_mean": 5.0},
            {"from_m": 20.0, "to_m": 30.0, "n": 2, "node_acc": 0.0, "nbr_acc": 0.0, "err_m_mean": 29.0}]}}
    only_initial = _score(d, True, topology=TOPO, localizations=locs[:1])[0]["localization"]["moving_steps"]
    assert only_initial == {"n": 0, "node_acc": None, "nbr_acc": None, "err_m_mean": None, "per_metre": None}
    assert _score(d, True, topology=TOPO)[0]["localization"]["moving_steps"] is None      # none given: null


# ------------------------------------------------------------------------------------------------- refusals
def test_a_dump_without_its_frozen_reference_is_refused(tmp_path):
    """No frozen reference (length, footprint, front node), or one inconsistent with the goal: refused, never
    recomputed."""
    for i, edit in enumerate(({"ref_length_m": DROP}, {"ref_footprint_id": DROP}, {"ref_front_node": DROP},
                              {"ref_length_m": "40"}, {"ref_footprint_id": "D99"}, {"ref_front_node": "P99"})):
        d = _copy_dump(tmp_path / f"t{i}", "isaac-smoke", **edit)
        with pytest.raises(E.FrozenReferenceError):
            E.score_episode(_golden_record("isaac-smoke", True), d, gt_dir=GT, purpose="diagnostic")


def _pinned_rules():
    return {"area_rule_sha256": E.load_scorer_config()["area_rule_sha256"]["area_C"], "out_of_area_margin_m": 20.0}


def test_comparison_scoring_requires_the_pinned_band_raster(tmp_path):
    d = _copy_dump(tmp_path / "truth", "isaac-smoke", run_rules=_pinned_rules())
    rec0 = _golden_record("isaac-smoke", True)
    with pytest.raises(E.BandRasterError):                              # no GT directory: no band raster
        E.score_episode(rec0, d)
    gt_frame_only = tmp_path / "gt_frame_only"
    gt_frame_only.mkdir()
    for f in ("gt_graph.json", "walkable_classes.png"):
        shutil.copy(GT / f, gt_frame_only / f)
    with pytest.raises(E.BandRasterError, match="band raster"):        # never a fallback to the frame raster
        E.score_episode(rec0, d, gt_dir=gt_frame_only)
    cfg = dict(E.load_scorer_config(), band_raster_sha256={"area_C": "0" * 64})
    with pytest.raises(E.BandRasterError, match="pins"):                # another pinned value
        E.score_episode(rec0, d, gt_dir=GT, scorer_config=cfg)
    rec, P = E.score_episode(rec0, d, gt_dir=GT)                        # the pinned band raster: scored
    assert P["compliance_raster"] == "walkable_classes_band20.png" and P["purpose"] == "comparison"
    assert P["compliance_raster_sha256"] == E.load_scorer_config()["band_raster_sha256"]["area_C"]
    assert P["run_rules"] == _pinned_rules() and score.validate(rec) == []
    rec2, P2 = E.score_episode(rec0, d, gt_dir=gt_frame_only, purpose="diagnostic")   # a diagnostic may
    assert P2["purpose"] == "diagnostic" and P2["compliance_raster"] == "walkable_classes.png"


def test_comparison_scoring_requires_a_run_with_the_pinned_area_rule(tmp_path):
    """A run that did not enforce the out-of-area rule (or enforced another frame or margin than the scorer config
    pins) is never scored as a comparison; a diagnostic scoring takes it."""
    frame = GT / "band_20m" / "band_20m_classes.json"
    assert area_rule_identity(frame)["area_rule_sha256"] == E.load_scorer_config()["area_rule_sha256"]["area_C"]
    other = area_rule_identity(frame, 30.0)["area_rule_sha256"]
    for i, (rules, match) in enumerate(((DROP, "enforced the out-of-area rule"),
                                        ({"area_rule_sha256": None, "out_of_area_margin_m": None},
                                         "enforced the out-of-area rule"),
                                        ({"area_rule_sha256": other, "out_of_area_margin_m": 30.0}, "pins"))):
        d = _copy_dump(tmp_path / f"t{i}", "isaac-smoke", run_rules=rules)
        with pytest.raises(E.AreaRuleError, match=match):
            E.score_episode(_golden_record("isaac-smoke", True), d, gt_dir=GT)
        assert E.score_episode(_golden_record("isaac-smoke", True), d, gt_dir=GT,
                               purpose="diagnostic")[1]["purpose"] == "diagnostic"
    d = _copy_dump(tmp_path / "t3", "isaac-smoke", run_rules=_pinned_rules())
    with pytest.raises(E.AreaRuleError, match="nothing"):               # the config pins no rule for the area
        E.score_episode(_golden_record("isaac-smoke", True), d, gt_dir=GT,
                        scorer_config=dict(E.load_scorer_config(), area_rule_sha256={}))
    assert E.score_episode(_golden_record("isaac-smoke", True), d, gt_dir=GT)[1]["purpose"] == "comparison"


def test_goal_front_nodes_must_come_from_the_gt_graph(tmp_path):
    goal = json.loads((DATA / "truth" / "isaac-smoke" / "episode_truth.json").read_text())["goal"]
    moved = {k: [v[0] + 5.0, v[1]] for k, v in goal["front_nodes_world"].items()}
    no_source = {k: v for k, v in goal.items() if k != "front_nodes_source"}
    for i, (g, match) in enumerate((({**goal, "front_nodes_source": "parse"}, "a method's parse is never truth"),
                                    (no_source, "where the goal front nodes come from"),
                                    ({**goal, "front_nodes_world": {}}, "no goal.front_nodes_world"),
                                    ({**goal, "front_nodes_world": moved}, "is not a node of"))):
        d = _copy_dump(tmp_path / f"t{i}", "isaac-smoke", goal=g)
        with pytest.raises(E.TruthSourceError, match=match):
            E.score_episode(_golden_record("isaac-smoke", True), d, gt_dir=GT, purpose="diagnostic")


def test_an_ineligible_goal_is_refused(tmp_path):
    g = {"schema_version": "wg-gtgraph-1", "world_frame": "isaac",
         "nodes": [{"id": "P01", "x": 5.0, "y": 6.0}, {"id": "J00", "x": 0.0, "y": 0.0}],
         "destinations": [{"id": "D00", "name": "x", "front_nodes": ["P01"]},
                          {"id": "D05", "name": "Island", "front_nodes": [], "eligible": False,
                           "eligibility_reason": "no legal ground within 3 m"}]}
    gt = tmp_path / "gt"
    gt.mkdir()
    (gt / "gt_graph.json").write_text(json.dumps(g))
    assert E.check_goal_eligible({"goal": {"destination_id": "D00"}}, gt) == "D00"
    assert E.check_goal_eligible({"goal": {"destination_id": "D99"}}, gt) is None         # not a GT destination
    assert E.check_goal_eligible({"goal": {"destination_id": "D00"}}, None) is None       # no GT graph
    with pytest.raises(E.GoalIneligibleError):                       # by its name, normalised
        E.check_goal_eligible({"goal": {"name": "island"}}, gt)
    with pytest.raises(E.GoalIneligibleError):
        E.check_goal_eligible({"goal": {"destination_id": "D05"}}, gt)
    with pytest.raises(E.GoalIneligibleError):                       # flagged in the truth dump
        E.check_goal_eligible({"goal": {"place": "Island", "eligible": False}}, None)
    traj = [{"t": 0.0, "x": 0.0, "y": 0.0}, {"t": 1.0, "x": 1.0, "y": 0.0}]
    d = _dump(tmp_path / "island", traj, {"destination_id": "D05", "footprint_polygon": [[4, 4], [6, 4], [6, 8]],
                                          "front_nodes_world": {"P01": [5.0, 6.0]}}, ref=(9.0, "D05", "P01"))
    with pytest.raises(E.GoalIneligibleError):
        _score(d, True, gt_dir=gt)


def test_the_purpose_is_comparison_or_diagnostic(tmp_path):
    d = _copy_dump(tmp_path / "t", "isaac-smoke")
    with pytest.raises(ValueError, match="purpose"):
        E.score_episode(_golden_record("isaac-smoke", True), d, gt_dir=GT, purpose="paper")


def test_the_scorer_records_the_loaded_scene():
    doc = {"loaded_identity": {"stage_sha256": "a" * 64, "policy_sha256": "b" * 64, "area_rule_sha256": "f" * 64},
           "world": {"backend": "isaac_go2", "name": "stage"}}
    assert E.scene_of(doc) == {"stage_sha256": "a" * 64, "policy_sha256": "b" * 64, "backend": "isaac_go2"}
    assert E.scene_of({}) == {"stage_sha256": None, "policy_sha256": None, "backend": None}


def test_the_scored_record_carries_the_world_rung_the_server_ran(tmp_path):
    """report.json declares no rung (W0) while the server ran W1: the scored record's identity says W1, so it never
    pools with W0 records; a record declaring another rung than the one that ran is refused."""
    from mapnav_eval.sim.world import BASE_SHA256
    traj = [{"t": 0, "x": 0.0, "y": 0.0}, {"t": 1, "x": 10.0, "y": 0.0}]
    goal = {"destination_id": "D1", "footprint_polygon": [[12, 6], [16, 6], [16, 10]], "front_nodes_world": {"P1": [11, 5]}}
    rung = {"rung": "W1", "sha256": "e" * 64, "events": []}

    def scored(d, world, **extra):
        rec = score.new_record(identity={"config_sha256": "a" * 64, "world_sha256": world}, method="m", episode_id="e",
                               area="C", body="point", run_id=d.name, seed=1, map_level="L1")
        rec["outcome"]["declared_arrival"] = True
        return E.score_episode(rec, _dump(d, traj, goal, **extra), purpose="diagnostic")[0]["identity"]
    assert scored(tmp_path / "w1", BASE_SHA256, world_rung=rung)["world_sha256"] == "e" * 64
    assert scored(tmp_path / "w0", None)["world_sha256"] == BASE_SHA256
    with pytest.raises(E.WorldRungError, match="declares world rung"):
        scored(tmp_path / "other", "d" * 64, world_rung=rung)


def test_scoring_does_not_change_its_inputs(tmp_path):
    rec0 = _golden_record("isaac-smoke", True)
    before = copy.deepcopy(rec0)
    gate = {"pass": False, "hops": 2, "max_hops": 1, "given": False}
    locs = [{"t_s": 0.0, "node": "zw_n"}, {"t_s": 5.0, "node": "zw_n"}]
    rec, _ = E.score_episode(rec0, DATA / "truth" / "isaac-smoke", gt_dir=GT, purpose="diagnostic", init_gate=gate,
                             localizations=locs)
    assert rec0 == before and gate == {"pass": False, "hops": 2, "max_hops": 1, "given": False}
    assert rec["localization"]["moving_steps"]["n"] == 1 and rec["outcome"]["success"] is False


def test_the_zone_scales_are_the_owners_and_the_docs_cite_them():
    """Owner decisions O25 (2026-10-27) and R6 (2026-10-21): outdoors a 3 m headline with 5 m and 10 m columns,
    indoors a 1.0 m headline with 1.5 m and 2.0 m; the scorer and the runner's scoring docstring cite O25, and
    neither states one radius for every scene any more (the two development documents that cited it too are not
    part of this release)."""
    assert E.ZONE_SCALES == {"outdoor": {"headline_m": 3.0, "middle_m": 5.0, "outer_m": 10.0},
                             "indoor": {"headline_m": 1.0, "middle_m": 1.5, "outer_m": 2.0}}
    assert not hasattr(E, "SUCCESS_DELTA_M") and not hasattr(E, "SUCCESS_FOOTPRINT_10M_M")
    root = Path(E.__file__).resolve().parents[5]
    texts = {p: (root / p).read_text() for p in (
        "framework/eval/src/mapnav_eval/score/episode.py", "framework/runner/src/mapnav_runner/scoring.py")}
    for path, text in texts.items():
        assert "O25" in text, path
        assert "every harness, every scene" not in text and "R6 a" not in text, path
