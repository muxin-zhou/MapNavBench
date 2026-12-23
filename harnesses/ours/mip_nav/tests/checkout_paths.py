"""The folders of this checkout that mip_nav's code imports, first on the import path: the conftest puts them there for every test
(``mapnav_toolkit.testing.checkout.checkout_first``), and test_setup.py's stand-in for the runner's venv puts them on its
``PYTHONPATH``, as the real runner's venv holds an install of this one checkout (round 3 T8, the coordinator's R3)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
CHECKOUT_SRC = ["framework/toolkit/src", "framework/agent/src", "harnesses/ours/mip_nav/src", "framework/eval/src",
                "framework/runner/src"]
