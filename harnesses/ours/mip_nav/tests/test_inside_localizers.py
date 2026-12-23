"""Real stdio MCP servers and the inside bridge, offline with MIP's existing interpreter."""
import json
import os
from pathlib import Path
import subprocess

import pytest

from mip_nav.trip import MIP_CODE, LOCALIZER_CELLS
from standin import needs_mip

SCRIPT = r'''
import asyncio, json, os, sys
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mip.tools.map2world.localizers.schemas import ANCHOR_SCHEMA, MATCH_SCHEMA, TRACE_SCHEMA
from mip.tools.map2world.inside import filled

async def exercise(script, expected):
    params = StdioServerParameters(command=sys.executable, args=["-B", script],
                                   env={"PYTHONDONTWRITEBYTECODE":"1", "TMPDIR":os.environ["TMPDIR"]})
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = {t.name:t for t in (await session.list_tools()).tools}
            assert set(tools) == set(expected)
            for t in tools.values():
                assert t.inputSchema["additionalProperties"] is False
                assert t.description.startswith("DRAFT:")
            trace = {"seed":42,"captures":[{"t_s":0,"x_m":0,"y_m":0,"yaw_rad":0}]}
            if "vo" in tools:
                assert tools["vo"].inputSchema["properties"]["trace"] == TRACE_SCHEMA
                assert tools["vo_anchor"].inputSchema["properties"]["value"] == ANCHOR_SCHEMA
                args = filled({"trace":"$odom.trace"},{"$odom.trace":trace})
                answer = await session.call_tool("vo", args)
                assert not answer.isError, answer
                assert json.loads(answer.content[0].text) == {"since":"start","dx_m":0.,"dy_m":0.,"dtheta_deg":0,
                    "path_m":0.,"sd_m":0.,"sd_deg":0,"map":None}
                assert (await session.call_tool("vo", {**args,"truth":123})).isError
                assert (await session.call_tool("vo", {"trace":{**trace,"seed":True}})).isError
                assert (await session.call_tool("vo_anchor", {"trace":trace,"value":{"xy":[0,0]}})).isError
                good = await session.call_tool("vo_anchor", {"trace":trace,"value":{}})
                assert not good.isError and json.loads(good.content[0].text)["anchored"]
            else:
                assert tools["map_match"].inputSchema["properties"]["value"] == MATCH_SCHEMA
                args = {"value":{},"map_path":"not-read-offline.png","views":[]}
                reply = await session.call_tool("map_match",args)
                assert not reply.isError and json.loads(reply.content[0].text) == {"places":[],"reason":"localizer unavailable"}
                assert (await session.call_tool("map_match",{**args,"value":{"k":True}})).isError
                assert (await session.call_tool("map_match",{**args,"value":{"prior":{"xy":[0,0],"sd_px":0}}})).isError
                assert (await session.call_tool("map_match",{**args,"unknown":1})).isError

async def main():
    await exercise("mip/tools/map2world/localizers/vo_dead_reckoning.py",["vo","vo_anchor"])
    await exercise("mip/tools/map2world/localizers/map_visual_localizer.py",["map_match"])
    assert not any(m.startswith(("mapnav_eval", "mapnav_runner")) for m in sys.modules)
    print("stdio localizers OK")
asyncio.run(main())
'''


def test_real_stdio_protocol_schemas_enforcement_and_inside_token():
    python = needs_mip()
    env = {k:v for k,v in os.environ.items() if k not in ("PYTHONPATH","PYTHONHOME","MVL_BACKEND_URL")}
    done = subprocess.run([python,"-B","-c",SCRIPT],cwd=MIP_CODE,env=env,text=True,capture_output=True,timeout=30)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "stdio localizers OK" in done.stdout


@pytest.mark.parametrize("cell", LOCALIZER_CELLS)
def test_the_cells_plan_once_approved_and_are_closed_before_any_trip_or_connection_while_off(tmp_path, monkeypatch, capsys, cell):
    """Open since O108: the plan's check passes the cell with its type of input; with the switch off (patched in this process)
    it is refused before any trip or connection."""
    from mapnav_toolkit.testing.siblings import sibling
    contract = sibling(__file__, "test_command_contract")
    from mip_nav import cli, trip
    from navigate_stub import captured
    trips, connections = [], []
    captured(monkeypatch,trips,connections)
    assert trip.LOCALIZER_WORDS_APPROVED is True
    kind = "rgbd" if cell.endswith("mvl") else "rgb"
    assert cli.main(["describe","--check-options",json.dumps({"cell":cell,"tool_input":kind})]) == 0
    capsys.readouterr()
    trip.localizer_refusal(cell)                                  # open: no refusal
    monkeypatch.setattr(trip, "LOCALIZER_WORDS_APPROVED", False)
    assert cli.main(["describe","--check-options",json.dumps({"cell":cell,"tool_input":kind})]) == 2
    assert "DRAFT" in capsys.readouterr().err and not trips and not connections
    with pytest.raises(Exception, match="DRAFT"):
        trip.localizer_refusal(cell)


def test_the_cells_tokens_and_words_are_the_approved_goldens_and_readable_offline():
    import yaml
    from mip_nav.trip import EXPERIMENTS, cell_tokens, cell_reads
    from golden_words import rendered
    for cell in LOCALIZER_CELLS:
        doc = yaml.safe_load((EXPERIMENTS / f"{cell}.yaml").read_text())
        words = doc["prompts"]["fragments"]["tool_observe"]["more_targets"]
        assert 'target "vo"' in words and 'target "vo_anchor"' in words
        assert "$odom.trace" in cell_tokens(cell)
        assert cell_reads(cell) == (("depth","rgb") if cell.endswith("mvl") else ())
        # The model-facing words as approved (O108): a change needs a new yes (MAINTAINING 9.3).
        golden = Path(__file__).parent / "data/golden/words" / f"{cell}.json"
        assert rendered("map2world_u",None,cell=cell) == golden.read_text()
