"""The clean round's stage check, free (no simulator, no GPU, no model call): each area's stage hash, the one a
simulator server records at load (report.json ``loaded_identity.stage_sha256``, the like key's ``stage_sha256``),
against the plan's pins (``watch.scene_pins``), on this machine or from a site's own files.

    python3 -I -B scripts/clean_round_stages.py PLAN AREA=SOURCE [AREA=SOURCE ...] [--table FILE] [--code DIR]

SOURCE is one of:
- a scene's prepared manifest (``manifest.json`` with ``mapnav_scene.stage_identity``: a store scene, as the scene
  store wrote it on that machine; the site's staging checks every file of the copy against it before a server starts);
- a stage root layer (``.usd``/``.usda``): hashed here as the server hashes it, ``mapnav_eval.provenance.stage_identity``
  over the layer's file closure, from ``--code`` (a ``framework/eval/src``; default this checkout's), with its file
  cache in a fresh folder under TMPDIR, never the account's;
- ``table``: the entry ``transplant:<AREA>`` of the site's staging table (``--table``), its ``expected_stage_sha256``
  (the lab's staging refuses a copy whose hash differs, exit 78).

One line per area: area, the hash, where it came from, and "same as the pin", "DIFFERS from the pin" or "no pin".
Exit 0 when no pinned area differs, else 1. It writes nothing but the cache under TMPDIR."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent


def stage_hash(source: str, table: dict, area: str, code: Path) -> tuple:
    """(hash or None, how it was read)."""
    if source == "table":
        entry = (table.get("scenes") or {}).get(f"transplant:{area}") or {}
        return entry.get("expected_stage_sha256"), "the staging table's expected_stage_sha256"
    path = Path(source)
    if path.suffix == ".json":
        doc = json.loads(path.read_text(encoding="utf-8"))
        return (doc.get("mapnav_scene") or {}).get("stage_identity"), f"{path}: mapnav_scene.stage_identity"
    os.environ["XDG_CACHE_HOME"] = tempfile.mkdtemp(prefix="stages_")      # never the account's cache
    if str(code) not in sys.path:
        sys.path.insert(0, str(code))
    from mapnav_eval import provenance        # the package's own module, from the code named (after the cache is set)
    got = provenance.stage_identity(path)
    return got["stage_sha256"], f"{path}: stage_identity over {got['files']} files"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="clean_round_stages.py", description=__doc__.split("\n")[0])
    ap.add_argument("plan")
    ap.add_argument("sources", nargs="+", help="AREA=SOURCE")
    ap.add_argument("--table", help="the site's staging table (JSON, {scenes: {transplant:<AREA>: {...}}})")
    ap.add_argument("--code", default=str(HERE.parent / "framework" / "eval" / "src"))
    a = ap.parse_args(argv)
    pins = (json.loads(Path(a.plan).read_text(encoding="utf-8")).get("watch") or {}).get("scene_pins") or {}
    table = json.loads(Path(a.table).read_text(encoding="utf-8")) if a.table else {}
    bad = 0
    for item in a.sources:
        area, _, source = item.partition("=")
        try:
            got, how = stage_hash(source, table, area, Path(a.code))
        except (OSError, ValueError, KeyError) as e:
            got, how = None, f"cannot be read: {type(e).__name__}: {e}"
        want = (pins.get(area) or {}).get("stage_sha256")
        verdict = "no pin" if want is None else ("same as the pin" if got == want else "DIFFERS from the pin")
        bad += verdict.startswith("DIFFERS") or (want is not None and got is None)
        print(f"{area}\t{got}\t{verdict}\t{how}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
