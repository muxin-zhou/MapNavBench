"""The map topology a design loads and the strict JSON it is read with; offline, no model call."""
import copy
import json
import random
import uuid

import pytest

from mapnav_toolkit import runtime
from mapnav_toolkit.contracts import ContractError, strict_json_loads
from mapnav_toolkit.maps import MapTopology


def canonical_json(value) -> str:
    """One canonical JSON text of a value (sorted keys, no spaces, no NaN), to compare topologies and to write one."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def topology(names=("opaque:a", "任意名称", "Ω/room")):
    return {"schema_version": "wg-topology-1", "map_notes": {"style": "hand drawing", "scale_bar": {"present": False},
            "north_arrow": {"present": False}, "legend_items": [], "frame_semantics": "unknown", "floors": [],
            "distortion_warnings": ["nonmetric drawing"]},
            "nodes": [{"id": ident, "label": label, "kind": "place", "fx": i / 3, "fy": i / 4,
                       "names": [label], "description": "named place", "visible_landmarks": [label]}
                      for i, (ident, label) in enumerate(zip(names, ("入口", "المكتبة", "bibliothèque")))],
            "edges": [{"id": "edge-" + str(i), "u": names[i], "v": names[i+1], "kind": "walkway",
                       "length": {"value": 8, "unit": "relative", "source": "estimated"}, "status": "supported",
                       "description": "drawn way"} for i in range(2)],
            "places": [{"name": "bibliothèque", "nodes": [names[-1]], "description": "named destination"}]}


def test_opaque_names_multilingual_and_metric_quarantine():
    random.seed(37)
    for _ in range(20):
        names = tuple("id-" + uuid.UUID(int=random.getrandbits(128)).hex for _ in range(3))
        raw = topology(names)
        graph = MapTopology.from_dict(raw, "L4")
        distorted = copy.deepcopy(raw)
        for node in distorted["nodes"]:
            node["fx"] = random.random(); node["fy"] = random.random()
        for edge in distorted["edges"]: edge["length"]["value"] *= random.randint(1, 10**7)
        distorted["map_notes"]["scale_bar"] = {"present": True, "meters_per_image_width": 90000}
        distorted["map_notes"]["metric_annotations"] = ["5 minutes on foot", "100 m"]
        changed = MapTopology.from_dict(distorted, "L4")
        assert graph.policy_dict() == changed.policy_dict()
        assert [v for v, _ in neighbors(graph, names[0])] == [names[1]]
        assert "topological_cost" not in canonical_json(graph.policy_dict())
        assert "5 minutes" not in canonical_json(changed.policy_dict())
        assert "bibliothèque" in canonical_json(graph.policy_dict())
        assert "fx" not in canonical_json(graph.policy_dict())
        assert "length" not in graph.policy_dict()["edges"][0]
        assert "multiple physical ways" in graph.policy_dict()["edge_semantics"]


def neighbors(graph, node):
    """(other node, edge) of every edge leaving `node` (both ways unless the edge is directed)."""
    if node not in graph.nodes:
        raise KeyError(node)
    return tuple((edge.v, edge) if edge.u == node else (edge.u, edge) for edge in graph.edges.values()
                 if edge.u == node or (edge.v == node and not edge.directed))


def test_topology_roundtrip_and_disconnected_valid(tmp_path):
    raw = topology(); raw["edges"] = []
    graph = MapTopology.from_dict(raw, "L3")
    (tmp_path / "topology.json").write_text(canonical_json(graph.to_dict()), encoding="utf-8")
    reloaded = MapTopology.load(tmp_path / "topology.json")
    assert canonical_json(reloaded.to_dict()) == canonical_json(graph.to_dict())
    assert neighbors(reloaded, next(iter(graph.nodes))) == ()
    with pytest.raises(TypeError): graph.nodes["extra"] = graph.nodes[next(iter(graph.nodes))]


@pytest.mark.parametrize("mutation", [
    lambda d: d["nodes"].append(copy.deepcopy(d["nodes"][0])),
    lambda d: d["edges"][0].update(u="missing"),
    lambda d: d["places"][0].update(nodes=["missing"]),
    lambda d: d["nodes"][0].update(fx=float("nan")),
    lambda d: d["edges"][0]["length"].update(value=float("inf")),
    lambda d: d.update(secret_true_route=["one", "two"]),
], ids=["duplicate_node", "unknown_edge_endpoint", "unknown_place_node", "nan_page_coordinate", "infinite_length",
        "extra_route_field"])
def test_topology_rejects_invalid_values(mutation):
    raw = topology(); mutation(raw)
    with pytest.raises(ContractError): MapTopology.from_dict(raw, "L2")


def test_directed_edge_and_page_only_coordinates():
    raw = topology(); raw["edges"][0]["directed"] = True
    graph = MapTopology.from_dict(raw, "L1")
    assert "任意名称" in [other for other, _ in neighbors(graph, "opaque:a")]
    assert "opaque:a" not in [other for other, _ in neighbors(graph, "任意名称")]
    assert graph.policy_dict()["metric_verified"] is False


def test_strict_json_rejects_duplicate_keys_and_nonfinite_numbers():
    for value in ('{"a":1,"a":2}', '{"value":NaN}', '{"value":Infinity}', '{"value":1e999}'):
        with pytest.raises(ContractError): strict_json_loads(value)


def test_a_large_opaque_graph_has_no_intrinsic_node_cap():
    raw = topology()
    ids = [uuid.uuid4().hex for _ in range(223)]
    node_template = raw["nodes"][0]
    edge_template = raw["edges"][0]
    raw["nodes"] = [{**copy.deepcopy(node_template), "id": ident, "label": "地标 " + str(i)}
                    for i, ident in enumerate(ids)]
    raw["edges"] = [{**copy.deepcopy(edge_template), "id": uuid.uuid4().hex, "u": ids[i], "v": ids[i + 1]}
                    for i in range(len(ids) - 1)]
    raw["places"] = [{"name": "مكان", "nodes": [ids[-1]]}]
    assert len(MapTopology.from_dict(raw, "L2").nodes) == 223


def test_one_contract_error_for_maps_and_runtime_inputs():
    assert runtime.ContractError is ContractError
    with pytest.raises(ContractError, match="invalid x"):
        runtime.finite(float("nan"), "x")
