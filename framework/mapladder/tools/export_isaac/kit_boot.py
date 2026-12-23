"""OpenUSD's python (pxr) for the runs that need no renderer (--objects-only, validate_export.py stand-alone).

With the pip-installed Isaac Sim 5.1 python, `pxr` exists only once Kit's extension manager has started (it lives in
isaacsim/extscache/omni.usd.libs-*/): importing it first fails with ModuleNotFoundError. ensure_pxr() returns None
when `pxr` imports as it is (a python with OpenUSD of its own), else starts a headless SimulationApp first (no
capture is made) and returns it, for the caller to close when done. Run it under run_locked.sh like any Kit start.
"""
import os


def ensure_pxr():
    try:
        import pxr  # noqa: F401
        return None
    except ImportError:
        pass
    os.environ.setdefault('OMNI_KIT_ACCEPT_EULA', 'YES')
    from isaacsim import SimulationApp
    app = SimulationApp({'headless': True, 'renderer': 'RaytracedLighting', 'multi_gpu': False,
                         'width': 64, 'height': 64})
    import pxr  # noqa: F401  (now on the path)
    return app
