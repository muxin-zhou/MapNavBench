"""The Go2 asset (owner decision Q14): a LOCAL copy (``MAPNAV_GO2_USD``; next to it ``MANIFEST.tsv``: every file's
source URL and sha256), its sha256 pinned in ``RobotConfig``. The simulator loads it from there and nowhere else: a
missing or changed copy is refused (``AssetMissing``), never replaced by a download. No Kit needed here (unit-testable
on CPU)."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Tuple

from ..provenance import file_sha256


class AssetMissing(FileNotFoundError):
    pass


def resolve_go2_asset(rc) -> Tuple[str, dict]:
    """(the local copy's path, provenance). Its sha256 must match ``rc.go2_usd_sha256`` (if set) and the files of its
    MANIFEST.tsv must all be present; otherwise ``AssetMissing``."""
    local = rc.go2_usd
    info = {"requested": local}
    problem = None
    if not local:
        problem = "no local Go2 asset: set MAPNAV_GO2_USD (the runner sets it from its machine profile's go2_usd)"
    elif local.startswith(("http://", "https://")):
        problem = "go2_usd is a URL, not a local copy"
    elif not os.path.isfile(local):
        problem = f"local Go2 asset missing: {local}"
    else:
        sha = file_sha256(local)
        info["sha256"] = sha
        if rc.go2_usd_sha256 and sha != rc.go2_usd_sha256:
            problem = f"local Go2 asset sha256 {sha} != pinned {rc.go2_usd_sha256}"
        man = Path(local).with_name("MANIFEST.tsv")
        if problem is None and man.exists():
            missing = []
            for line in man.read_text().splitlines()[1:]:
                rel, sha_m = line.split("\t")[:2]
                f = Path(local).parent / rel
                if sha_m == "builtin":
                    continue
                if not f.is_file() or file_sha256(f) != sha_m:
                    missing.append(rel)
            info["manifest"] = str(man)
            if missing:
                problem = f"local Go2 asset incomplete or changed: {missing}"
    if problem is None:
        info["used"] = "local"
        return local, info
    raise AssetMissing(problem + " (copy the asset with its MANIFEST.tsv, framework/eval/scripts/mirror_go2_asset.sh, and "
                                 "set MAPNAV_GO2_USD)")
