"""The runner suite's shared helpers (its fixtures are in conftest.py): this checkout's root, a loopback remote site
and the scorer's success zones named for a test."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def loopback_site(tmp_path, **changes) -> dict:
    """A remote site that is this machine (``mapnav_eval.remote.site``): this repository mirrored onto itself, the
    runner's own Python as the site's, launches and a GPU lock of its own under ``tmp_path``."""
    from mapnav_eval.remote.site import SCHEMA
    return {"schema": SCHEMA, "name": "loopback-runner", "transport": "local", "python": sys.executable,
            "mirror": [{"local": str(ROOT), "remote": str(ROOT), "mode": "verify"}],
            "launch_root": str(tmp_path / "launch"), "gpu_lock": str(tmp_path / "site_gpu.lock"), **changes}


def zones_named(monkeypatch, zones: dict) -> dict:
    """For this test, ``mapnav_eval.score.success_zones`` as the runner calls it reads the scorer config with ``zones``
    as its ``success_zones`` table ({area: its setting}, owner decision O25); returns that config. A later call in the
    same test replaces the table (the stand-in keeps the scorer's own function as ``real``)."""
    import mapnav_eval.score as score
    real = getattr(score.success_zones, "real", score.success_zones)      # the scorer's own, however often patched
    config = {**score.load_scorer_config(), "success_zones": zones}

    def named(area, scorer_config=None):
        return real(area, config)

    named.real = real
    monkeypatch.setattr(score, "success_zones", named)
    return config
