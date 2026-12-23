"""Test this checkout's method plug-ins (``framework/plugins/``): this checkout's toolkit, mapnav_eval and ``plugins`` folder go
first on the import path (``mapnav_toolkit.testing.checkout.checkout_first``, which refuses another copy of the
toolkit or mapnav_eval), and each plug-in module must come from this folder. The tests need no model library: what a plug-in
imports from one is stood in for."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "framework/toolkit/src"))       # the bootstrap below comes from this checkout's toolkit
from mapnav_toolkit.testing.checkout import checkout_first  # noqa: E402

checkout_first(ROOT, ["framework/toolkit/src", "framework/eval/src", "framework/plugins"])
PLUGINS = ROOT / "framework" / "plugins"
