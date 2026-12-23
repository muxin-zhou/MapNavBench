# MIP's code: upstream

| | |
|---|---|
| Repository | https://github.com/jianzhou0420/MIP |
| Pinned commit | `52a3c1d` (2026-10-22) |
| Licence | MIT (`LICENSE`, kept) |
| Paper | Zhou, Zhao et al., "Embodied Agents Take Control", arXiv 2607.26148 |
| Left out | `assets/`, `splits/`, `scripts/`, `thirdparty/` (Habitat's env package and its episodes: this benchmark has neither); and what the map2world path never imports (fw-12, 2026-11-04): the tool families `mip/tools/slam/`, `mip/tools/waypoint/` and `mip/tools/nav/`, the env package `mip/envs/` (`embodiedscore/`), `mip/core/config_hint.py`, and the configs of MIP's own tasks that name them: `mip/configs/experiments/std_mip_*.yaml` and the prompts groups `nav_4`, `nav_hybrid`, `nav_hybrid_slam`, `nav_slam`, `nav_wp`, `objnav_6`, `eqa_6` with `fragments/standard.yaml` (66 files, about 7,500 lines of code) |

Every upstream file here is byte for byte as pinned: `harnesses/ours/mip_nav/mip_code.sha256` holds their hashes (66 of the pin's 132 files),
and `harnesses/ours/mip_nav/tests/test_mip_code.py` checks them. Nothing of MIP's is edited. What was left out was found by an import
trace from the map2world path's entry points (the runner, the bridge, the env server, the scripted endpoints, the seats with the mini
seat's script, the callbacks, the UI and the map2world tool family) and the modules its configs name; `tests/test_mip_code.py` repeats
the trace and fails if a kept module goes unreached or a left-out one is imported.

## One recorder

The run's records are ours: `events.jsonl`, `navigator/calls/`, `looks/`, `inputs/`, `result.json` and the runner's `report.json`,
written by the framework (`mapnav_agent.events`, the env's verbs, `mip_nav.trip`) and scored as any harness's. MIP's own callbacks
(`JsonlLogger`, `RawLogger`, `CostLogger`, `StatsReport`, and our `TripRecorder`, which turns MIP's rows into ours) stay on, and their
output is kept under the trip's `mip/` as raw material: nothing scored or compared reads it, and its costs are not the run's (the
ledger's are). Not done: `CostLogger`'s own price bookkeeping duplicates the ledger's and is still on (removing it edits the cells;
a follow-up in docs/DECISIONS.md, fw-12).

The kept upstream `README.md` and `INSTALL.md` still describe the left-out parts (slam, waypoint, the standard cells); they are kept
only so the byte check covers MIP's files as pinned.

## The hook a package of our own needs

Our parts live inside MIP's tree because MIP finds a tool only under `mip.tools` (`mip/core/toolset.py`, `tool_module`). The upstream
change that would let them move into a package of ours is proposed in `docs/upstream/mip-tool-module-path.patch` (a tool reference
that is a full module path), not applied here.

## What is added, in the folders MIP's layout has for it

| File | MIP's place for | What it is |
|---|---|---|
| `mip/tools/map2world/` | a tool family | `observe(target)`, `step(actions)`, what goes inside their parentheses (`inside.py`), a recorder (`recorder.py`) and an example outside tool |
| `mip/harnesses/codex_closed.py` | a harness | MIP's Codex seat closed, so its model is offered MCP's tools as the other seats' are, and the scripted endpoint for it |
| `mip/prompts/map2world_{u,k,no_map,oracle}.yaml` | a prompts group | a briefing per setting |
| `mip/prompts/fragments/map2world.yaml` | prompt fragments | the sentences they share, and the facts a run gives |
| `mip/configs/experiments/map2world_*.yaml` | an experiment | one route under the Minimal interface, and the scripted cells |
| `outputs` | | a link out of this folder: MIP logs a scripted endpoint under its `outputs/`, and this folder is hashed into the run's identity |

The world is outside this folder: `src/mip_nav/env.py` holds `Map2WorldEnv`, served by MIP's `mip.core.envserver.make_handler`, over the
benchmark's action tools and point controller.
