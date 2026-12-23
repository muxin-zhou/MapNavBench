"""List the external dependencies of a USD layer (sublayers, references, payloads, asset-valued attributes) with the
plain OpenUSD build that ships inside the Isaac Sim 5.1 env (no Kit, no GPU). Data only: nothing is executed.
Run it with the Isaac env's Python (mirror_go2_asset.sh does):
    $MAPNAV_ISAAC_PYTHON -I usd_deps.py <layer.usd>  ->  JSON lines {"kind", "path"}"""
import glob
import json
import os
import sys

USD_LIBS = glob.glob(os.path.join(sys.prefix, "lib", "python3*", "site-packages", "isaacsim", "extscache",
                                  "omni.usd.libs-*"))
if not USD_LIBS:
    raise SystemExit(f"usd_deps.py: no omni.usd.libs under {sys.prefix}: run it with the Isaac Sim env's Python")
sys.path.insert(0, USD_LIBS[0])
from pxr import Sdf  # noqa: E402

layer = Sdf.Layer.FindOrOpen(sys.argv[1])
out = set()
for p in layer.subLayerPaths:
    out.add(("sublayer", p))
for p in layer.GetCompositionAssetDependencies():
    out.add(("composition", p))


def walk(spec):
    for attr in spec.attributes:
        if attr.typeName in (Sdf.ValueTypeNames.Asset, Sdf.ValueTypeNames.AssetArray):
            v = attr.default
            vals = v if isinstance(v, (list, tuple)) or (v is not None and hasattr(v, "__iter__") and not hasattr(v, "path")) else [v]
            for a in vals:
                if a is not None and getattr(a, "path", ""):
                    out.add(("asset_attr", a.path))
    for child in spec.nameChildren:
        walk(child)
    for variant_set in spec.variantSets:
        for variant in variant_set.variants:
            walk(variant.primSpec)


walk(layer.pseudoRoot)
for kind, p in sorted(out):
    print(json.dumps({"kind": kind, "path": p}))
