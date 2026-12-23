"""Map artifacts: the topology a harness loads (``MapTopology``) and the parse contract it must meet.

The navigation (policy) view never contains page coordinates, drawn lengths or metric annotations. Drawn path lengths
reach only the route planner (``topo.TopoTools``), as relative weights; a level claim does not certify calibration.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping
import copy
from importlib.resources import files

from jsonschema import Draft202012Validator
from .contracts import ContractError, finite_json, strict_json_loads

LEVELS = frozenset({"L0", "L1", "L2", "L3", "L4"})



def validate_topology(topology: Any) -> None:
    """The parse contract every loaded topology meets: finite JSON valid against schemas/topology.schema.json."""
    finite_json(topology)
    path = files("mapnav_toolkit").joinpath("schemas", "topology.schema.json")
    schema = strict_json_loads(path.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    errors = sorted(Draft202012Validator(schema).iter_errors(topology), key=lambda e: str(e.path))
    if errors:
        raise ContractError("; ".join(f"{'.'.join(map(str, e.path)) or '$'}: {e.message}" for e in errors[:12]))

@dataclass(frozen=True)
class MapNode:
    id: str
    label: str
    kind: str
    fx: float
    fy: float
    names: tuple[str, ...]
    description: str
    visible_landmarks: tuple[str, ...]
    floor: str | None = None

    @property
    def landmarks(self):
        return self.visible_landmarks

    def policy_dict(self):
        return _thaw({key: value for key, value in asdict(self).items() if key not in {"fx", "fy"}})


@dataclass(frozen=True)
class MapEdge:
    id: str
    u: str
    v: str
    kind: str
    length: Mapping[str, Any]
    status: str
    description: str
    directed: bool = False
    cyclic_order_at_u: int | None = None
    cyclic_order_at_v: int | None = None
    landmark_sides: tuple[Mapping[str, str], ...] = ()

    @property
    def source(self): return self.u
    @property
    def target(self): return self.v
    @property
    def supported(self): return self.status == "supported"

    def policy_dict(self):
        return {"id": self.id, "u": self.u, "v": self.v, "kind": self.kind,
                "status": self.status, "description": self.description, "directed": self.directed,
                "cyclic_order_at_u": self.cyclic_order_at_u, "cyclic_order_at_v": self.cyclic_order_at_v,
                "landmark_sides": [dict(side) for side in self.landmark_sides]}


@dataclass(frozen=True)
class MapPlace:
    name: str
    nodes: tuple[str, ...]
    description: str = ""


@dataclass(frozen=True)
class MapTopology:
    nodes: Mapping[str, MapNode]
    edges: Mapping[str, MapEdge]
    places: tuple[MapPlace, ...]
    level: str | None             # the claimed level (None: a method's own parse, which claims none)
    map_notes: Mapping[str, Any]
    source_hash: str | None = None
    provenance: Mapping[str, Any] = field(default_factory=dict)
    image_path: str | None = field(default=None, compare=False, repr=False)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], level: str | None = None):
        data = copy.deepcopy(dict(data))
        finite_json(data)
        if data.get("schema_version") == "hm3-map-1":
            allowed = {"schema_version", "level", "topology", "source_hash", "provenance"}
            if set(data) - allowed:
                raise ContractError("unknown map artifact fields")
            if level is not None and level != data.get("level"):
                raise ContractError("supplied level disagrees with artifact level")
            level = data.get("level")
            source_hash, provenance = data.get("source_hash"), data.get("provenance", {})
            topology = data["topology"]
            if level not in LEVELS:
                raise ContractError("explicit claimed map level L0-L4 is required")
        else:
            # a raw parse: the method's own (``map_parse``) carries no claimed level; a level given must be one
            topology, source_hash, provenance = data, None, {}
            if level is not None and level not in LEVELS:
                raise ContractError("a claimed map level is one of L0-L4")
        validate_topology(topology)
        nodes = {}
        for row in topology["nodes"]:
            if row["id"] in nodes:
                raise ContractError("duplicate node identifier")
            row = dict(row)
            row["names"] = tuple(row["names"])
            row["visible_landmarks"] = tuple(row["visible_landmarks"])
            nodes[row["id"]] = MapNode(**row)
        edges = {}
        for row in topology["edges"]:
            if row["id"] in edges:
                raise ContractError("duplicate edge identifier")
            if row["u"] not in nodes or row["v"] not in nodes or row["u"] == row["v"]:
                raise ContractError("edge endpoints must be distinct existing nodes")
            row = dict(row)
            row["length"] = MappingProxyType(row["length"])
            row["landmark_sides"] = tuple(MappingProxyType(dict(side)) for side in row.get("landmark_sides", []))
            edges[row["id"]] = MapEdge(**row)
        places = []
        for row in topology["places"]:
            if any(node not in nodes for node in row["nodes"]):
                raise ContractError("place references an unknown node")
            if len(set(row["nodes"])) != len(row["nodes"]):
                raise ContractError("duplicate place entrance identifier")
            places.append(MapPlace(row["name"], tuple(row["nodes"]), row.get("description", "")))
        # JSON copies on access keep nested note/provenance data from escaping into
        # planner state; node/edge maps and geometric measurements are immutable.
        return cls(MappingProxyType(nodes), MappingProxyType(edges), tuple(places), level,
                   _freeze(topology["map_notes"]), source_hash, _freeze(provenance))

    @classmethod
    def load(cls, path):
        return cls.from_dict(strict_json_loads(Path(path).read_text(encoding="utf-8")))

    def topology_dict(self):
        edges = []
        for edge in self.edges.values():
            row = edge.policy_dict()
            row["length"] = dict(edge.length)
            edges.append(row)
        return {"schema_version": "wg-topology-1", "nodes": [_thaw(asdict(node)) for node in self.nodes.values()],
                "edges": edges, "places": [_thaw(asdict(place)) for place in self.places],
                "map_notes": _thaw(self.map_notes)}

    def to_dict(self):
        return {"schema_version": "hm3-map-1", "level": self.level, "topology": self.topology_dict(),
                "source_hash": self.source_hash, "provenance": _thaw(self.provenance)}

    def policy_dict(self):
        # Archival page/metric annotations never reach navigation decisions.
        notes = {key: _thaw(value) for key, value in self.map_notes.items()
                 if key not in {"scale_bar", "north_arrow", "metric_annotations"}}
        return {"level_claim": self.level, "metric_verified": False,
                "edge_semantics": "a connection may span multiple physical ways" if self.level == "L4" else "topological connection",
                "map_notes": notes, "nodes": [node.policy_dict() for node in self.nodes.values()],
                "edges": [edge.policy_dict() for edge in self.edges.values()],
                "places": [_thaw(asdict(place)) for place in self.places]}


def _freeze(value):
    if isinstance(value, dict): return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, list): return tuple(_freeze(v) for v in value)
    return value


def _thaw(value):
    if isinstance(value, Mapping): return {k: _thaw(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [_thaw(v) for v in value]
    return value
