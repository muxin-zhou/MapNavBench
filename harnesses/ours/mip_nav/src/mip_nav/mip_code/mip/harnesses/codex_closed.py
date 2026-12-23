"""MIP's Codex seat (mip.harnesses.codex_cli), closed: a run's words on the command line (``harness.closing``), and the CLI's own catalog of models
with what makes a model's tools different rewritten in every row (``DIRECT``), so the model is offered MCP's tools as functions, as on the other two
seats: no JS ``exec`` around them, no sub-agents, no tool search, no patching, and a tool's text whole (a map's parse may pass the CLI's 10,000 tokens).
tests/test_codex_seat.py reads what the CLI then offers, on its wire.

A scripted run needs one thing more of MIP's endpoint: the CLI offers MCP's tools in a namespace and takes a call back by both, so the endpoint's
function call has to name it, as a model's does. ``python -m mip.harnesses.codex_closed`` is that endpoint, MIP's otherwise."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import subprocess
from typing import Any

from mip.core.episode import EpisodeContext, ModelSpec
from mip.harnesses.codex_cli import CodexCliAdapter, _codex_env, _private_codex_home, _toml_str

#: what this seat offers its model, recorded as harness_inherent.tool_surface in place of the code-mode label of MIP's seat, which this one is not
TOOL_SURFACE = ("the tool set's stdio bridge as MCP function tools (namespace env), called directly: code mode, JS exec, shell, patch, "
                "sub-agents and tool search off (harness.closing, DIRECT)")
DIRECT = {"tool_mode": None, "multi_agent_version": None, "experimental_supported_tools": [], "supports_search_tool": False,
          "apply_patch_tool_type": None, "truncation_policy": {"mode": "tokens", "limit": 10_000_000}}


class ClosedCodexAdapter(CodexCliAdapter):
    def __init__(self, *, closing: list[str], **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.settings["closing"] = list(closing)
        self.harness = replace(self.harness, tool_surface=TOOL_SURFACE)
        self.inherent["tool_surface"] = TOOL_SURFACE

    def _catalog(self, ctx: EpisodeContext) -> Path:
        """The CLI's own catalog, rewritten, beside the run's records: what this run's CLI knows of its models, fails with the CLI if it cannot say."""
        run_dir = ctx.run_dir or ctx.raw_dir.parent
        path = run_dir / "codex_catalog.json"
        if not path.exists():
            env = _codex_env(_private_codex_home(run_dir / "codex_home" / "catalog"))
            told = subprocess.run([self._cli, "debug", "models", "--bundled"], capture_output=True, text=True, env=env, timeout=60, check=True)
            catalog = json.loads(told.stdout)
            for row in catalog["models"]:
                row.update(DIRECT)
            path.write_text(json.dumps(catalog))
        return path

    def _options(self, ctx: EpisodeContext) -> list[str]:
        cli, verb, *rest = super()._options(ctx)
        return [cli, verb, *self.settings["closing"], "-c", f"model_catalog_json = {_toml_str(str(self._catalog(ctx)))}", *rest]

    def _open_gateway(self, spec: ModelSpec) -> Any:
        extra = dict(spec.extra)
        if extra.get("api_gateway") != "fake":
            return super()._open_gateway(spec)
        from mip.core.api.fake_wire import FakeWireGateway

        class Scripted(FakeWireGateway):
            def command(self) -> list[str]:
                return [*super().command()[:2], "mip.harnesses.codex_closed", "--port", str(self.port)]

        gateway = Scripted(str(extra.get("gateway_task") or ""), extra.get("gateway_script"), tag=self.name)
        gateway.start()
        return gateway


def _namespaced(reply: Any) -> Any:
    """MIP's scripted reply, its function call naming the namespace the request offered that function in."""

    def answer(body: dict[str, Any], benchmark: str, script: Any) -> dict[str, Any]:
        response = reply(body, benchmark, script)
        offered = [*(body.get("tools") or []), *(tool for item in body.get("input") or [] if isinstance(item, dict)
                                                 and item.get("type") == "additional_tools" for tool in item.get("tools") or [])]
        spaces = {tool.get("name"): space.get("name") for space in offered if space.get("type") == "namespace" for tool in space.get("tools") or []}
        for item in response["output"]:
            if item.get("type") == "function_call" and item.get("name") in spaces:
                item["namespace"] = spaces[item["name"]]
        return response

    return answer


if __name__ == "__main__":
    from mip.core.api import fake_wire

    fake_wire.responses_reply = _namespaced(fake_wire.responses_reply)
    fake_wire.main()
