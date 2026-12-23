"""The obstacle census: one definition for map2world's truth (``stage_truth.extract``) and the BIM stage check
(``scenes.bim``), so the elements the truth adds as obstacles are the elements a run is refused for (P26, fw-26).

The corpus builder's note (relayed by the owner, 2026-11-09): in the BIM corpus's stages windows, furniture, MEP and
workers carry no physics collider (a fix proposed, not shipped), while guardrails collide through invisible
guide-purpose proxies. The truth counts those classes as obstacles anyway, so it and PhysX disagree for them until
the corpus ships colliders; the stage check counts them so that no Isaac run starts on such a stage.

The rule, for every stage:

- **an element** is the nearest prim at or above a shape that holds a class label (``element_of``): every token of
  ``semantics:labels:class`` (USD semantics), every ``semantic:<name>:params:semanticData`` whose ``semanticType`` is
  ``class`` (the older Isaac semantics), and an IFC element's ``ifc:class``; its ``ifc:category`` (the corpus's
  category of the IFC element) is read with it;
- **its class** (``group_of``): None when any of its labels names a class that is not a physical thing
  (``NOT_PHYSICAL``, below); else the first group of ``CENSUS`` one of its labels names (case-insensitively), else the
  first group of ``CATEGORIES`` its ``ifc:category`` names (so an IfcBuildingElementProxy the model files under
  ``mep`` or ``furniture`` counts), else None;
- **covered**: an element at least one of whose shapes (``SHAPES``, the ones PhysX cooks) holds an enabled
  ``UsdPhysics.CollisionAPI``, of any purpose (a guide-purpose proxy collides); an element not covered is an obstacle
  for the truth with no collider in physics.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

SHAPES = ("Mesh", "Cube", "Sphere", "Cylinder", "Capsule", "Cone", "Plane")
CENSUS = {
    "windows": ("IfcWindow", "IfcWindowStandardCase"),
    "furniture": ("IfcFurniture", "IfcFurnishingElement", "IfcSystemFurnitureElement"),
    "mep": ("IfcFlowTerminal", "IfcFlowSegment", "IfcFlowFitting", "IfcFlowController", "IfcFlowMovingDevice",
            "IfcFlowStorageDevice", "IfcFlowTreatmentDevice", "IfcEnergyConversionDevice", "IfcDistributionElement",
            "IfcDistributionFlowElement", "IfcDistributionControlElement", "IfcAirTerminal", "IfcDuctSegment",
            "IfcDuctFitting", "IfcPipeSegment", "IfcPipeFitting", "IfcLightFixture", "IfcSanitaryTerminal",
            "IfcCableCarrierSegment", "IfcCableSegment", "IfcElectricAppliance", "IfcSpaceHeater",
            "IfcFireSuppressionTerminal", "IfcValve", "IfcPump", "IfcTank", "IfcBoiler", "IfcChiller",
            "IfcUnitaryEquipment", "IfcOutlet", "IfcSwitchingDevice", "IfcElectricDistributionPoint"),
    "workers": ("person",),
}
# The corpus's ifc:category values of each group (an IFC element of another class filed under them counts too).
CATEGORIES = {"windows": ("windows",), "furniture": ("furniture", "furnishings"), "mep": ("mep", "fixtures")}
# Classes that are no physical thing, whatever category a model files them under: never an obstacle.
NOT_PHYSICAL = {
    "IfcGrid": "a set of drawing axes (sixty5 files 89 under mep)",
    "IfcGridAxis": "one axis of a grid",
    "IfcAnnotation": "a drawing annotation",
    "IfcSpace": "a room's volume, not a solid",
    "IfcSpatialZone": "a zone, not a solid",
    "IfcZone": "a group of spaces",
    "IfcOpeningElement": "a void cut into another element",
    "IfcVirtualElement": "a boundary with no material",
    "IfcSite": "a spatial container",
    "IfcBuilding": "a spatial container",
    "IfcBuildingStorey": "a spatial container",
    "IfcExternalSpatialElement": "a spatial container",
}
_NOT_PHYSICAL = {k.lower() for k in NOT_PHYSICAL}


def labels_of(prim) -> Tuple[Tuple[str, ...], Optional[str]]:
    """(the class labels a prim holds itself, its ``ifc:category`` or None)."""
    labels = []
    attr = prim.GetAttribute("semantics:labels:class")
    if attr and attr.HasAuthoredValue() and attr.Get():
        v = attr.Get()
        labels += [v] if isinstance(v, str) else [str(x) for x in v]
    for a in prim.GetAttributes():
        n = a.GetName()
        if n.startswith("semantic:") and n.endswith(":params:semanticType") and a.Get() == "class":
            data = prim.GetAttribute(n[: -len("semanticType")] + "semanticData")
            if data and data.Get():
                labels.append(str(data.Get()))
    ifc = prim.GetAttribute("ifc:class")
    if ifc and ifc.HasAuthoredValue() and ifc.Get():
        labels.append(str(ifc.Get()))
    cat = prim.GetAttribute("ifc:category")
    category = str(cat.Get()) if cat and cat.HasAuthoredValue() and cat.Get() else None
    return tuple(labels), category


def element_of(prim, cache: dict) -> Tuple[Optional[str], Tuple[str, ...], Optional[str]]:
    """(the element's path, its labels, its ifc:category) for the nearest prim at or above ``prim`` holding a class
    label; (None, (), None) when none does."""
    key = str(prim.GetPath())
    if key in cache:
        return cache[key]
    labels, category = labels_of(prim)
    if labels:
        found = (key, labels, category)
    else:
        parent = prim.GetParent()
        found = (None, (), None) if not parent or parent.IsPseudoRoot() else element_of(parent, cache)
    cache[key] = found
    return found


def group_of(labels: Sequence[str], category: Optional[str] = None,
             census: Optional[Dict[str, Sequence[str]]] = None) -> Optional[str]:
    """The obstacle class of an element (module docstring); ``census`` {} means none (physics alone). The categories
    apply to the groups ``census`` declares."""
    census = CENSUS if census is None else census
    low = {x.lower() for x in labels}
    if low & _NOT_PHYSICAL:
        return None
    for group, names in census.items():
        if low & {x.lower() for x in names}:
            return group
    if category is not None:
        for group, cats in CATEGORIES.items():
            if group in census and category.lower() in cats:
                return group
    return None


def stage_census(stage, census: Optional[Dict[str, Sequence[str]]] = None, examples: int = 3) -> dict:
    """Per obstacle class of a composed stage: its elements, those not covered (``without_collider``) and up to
    ``examples`` of their paths (module docstring; instance proxies included, inactive prims not composed)."""
    from pxr import Usd, UsdPhysics
    census = CENSUS if census is None else census
    cache, seen = {}, {}
    pred = Usd.TraverseInstanceProxies(Usd.PrimIsActive & Usd.PrimIsDefined & Usd.PrimIsLoaded & ~Usd.PrimIsAbstract)
    for prim in Usd.PrimRange.Stage(stage, pred):
        if prim.GetTypeName() not in SHAPES:
            continue
        element, labels, category = element_of(prim, cache)
        group = group_of(labels, category, census) if element else None
        if group is None:
            continue
        on = (prim.HasAPI(UsdPhysics.CollisionAPI)
              and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is not False)
        seen[(group, element)] = seen.get((group, element), False) or bool(on)
    out = {g: {"elements": 0, "without_collider": 0, "examples": []} for g in census}
    for (group, element), covered in sorted(seen.items()):
        row = out[group]
        row["elements"] += 1
        if not covered:
            row["without_collider"] += 1
            if len(row["examples"]) < examples:
                row["examples"].append(element)
    return out
