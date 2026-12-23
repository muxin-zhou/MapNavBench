"""What the runner takes from the agent core (MAINTAINING.md §2): the command contract's types
(``mapnav_agent.config``) and its configuration v1 (``mapnav_agent.harness_config``, C9), the exit statuses, the
result file and a trip's terminations (``mapnav_agent.protocol``) and the gateways' constants
(``mapnav_agent.gateways``: the model timeout; and two functions, ``model_family`` for ``./mapnav parse-map`` and
``client_version``), the channel vocabulary the roles table prints
(``mapnav_agent.channels``), the event format's check (``mapnav_agent.event_check``: the post-run events check), its span tree
(``mapnav_agent.event_spans``: ``./mapnav view``'s OTLP export; the standard library only),
the framework's picture encoding (``mapnav_agent.pictures``: the picture check recognises the JPEG of a frame a model
was sent) and the seat layer's CLI pins (``mapnav_agent.seats.pins``: a comparison run's drift check, fw-4) and its
planned seats (``mapnav_agent.seats.identity``: each role's seat and client in the row identity, fw-4); nothing
else. The trip loop, the command scaffold and the agent's
parts are method code, which the runner runs as a harness's process (``designs.Design.command``), never in its own."""
import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
RUNNER = ROOT / "framework" / "runner" / "src"
ALLOWED = {"mapnav_agent", "mapnav_agent.config", "mapnav_agent.harness_config", "mapnav_agent.protocol",
           "mapnav_agent.gateways", "mapnav_agent.channels", "mapnav_agent.event_check", "mapnav_agent.event_spans",
           "mapnav_agent.pictures", "mapnav_agent.seats.pins", "mapnav_agent.seats.identity"}


def agent_imports(text: str) -> list:
    """Every module of the agent core a source imports (``from mapnav_agent import x`` counts as mapnav_agent.x)."""
    out = []
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Import):
            out += [a.name for a in node.names if a.name.split(".")[0] == "mapnav_agent"]
        elif (isinstance(node, ast.ImportFrom) and node.level == 0
              and (node.module or "").split(".")[0] == "mapnav_agent"):
            out += [f"mapnav_agent.{a.name}" for a in node.names] if node.module == "mapnav_agent" else [node.module]
    return out


def test_the_runner_takes_only_the_contract_the_protocol_and_the_gateways_constants():
    found = {str(p.relative_to(ROOT)): sorted(set(agent_imports(p.read_text(encoding="utf-8"))))
             for p in sorted(RUNNER.rglob("*.py"))}
    used = {module for modules in found.values() for module in modules}
    assert {"mapnav_agent.config", "mapnav_agent.protocol"} <= used          # the scan sees the runner's imports
    assert used <= ALLOWED, {f: [m for m in ms if m not in ALLOWED] for f, ms in found.items() if set(ms) - ALLOWED}


@pytest.mark.parametrize("source, allowed", [
    ("from mapnav_agent.config import Role\n", True),
    ("from mapnav_agent import protocol\n", True),
    ("import mapnav_agent\n", True),
    ("from mapnav_agent.loop import TripEnd\n", False),
    ("from mapnav_agent import command\n", False),
    ("import mapnav_agent.gateways.base\n", False),
])
def test_the_scan_tells_each_form(source, allowed):
    assert (set(agent_imports(source)) <= ALLOWED) == allowed
