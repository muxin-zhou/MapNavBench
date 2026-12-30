<h1 align="center">MapNavBench: Diagnosing Navigation with Vision-Language Models under Map-to-World Gaps</h1>

<p align="center">
  Muxin Zhou<sup>*</sup> &nbsp;•&nbsp; Lechen Zhang<sup>*</sup> &nbsp;•&nbsp; Dezhen Song<br>
  Mohamed bin Zayed University of Artificial Intelligence (MBZUAI) &nbsp;·&nbsp; <sup>*</sup>equal contribution
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.45578"><img alt="Paper on arXiv: 2612.45578" src="https://img.shields.io/badge/arXiv-2612.45578-b31b1b?style=flat&logo=arxiv&logoColor=white"></a>
  <a href="https://muxin-zhou.github.io/MapNavBench/"><img alt="Project Page: MapNavBench" src="https://img.shields.io/badge/Project%20Page-MapNavBench-blue?style=flat&logo=googlechrome&logoColor=white"></a>
  <a href="https://huggingface.co/datasets/MuxinZhou/MapNavBench"><img alt="Dataset on Hugging Face" src="https://img.shields.io/badge/Dataset-Hugging%20Face-ffd21e?style=flat&logo=huggingface&logoColor=white"></a>
  <a href="#citation"><img alt="BibTeX: cite this work" src="https://img.shields.io/badge/BibTeX-cite-blueviolet?style=flat"></a>
  <br>
  <a href="https://github.com/muxin-zhou/MapNavBench/issues"><img alt="Open issues" src="https://img.shields.io/github/issues/muxin-zhou/MapNavBench?style=flat"></a>
  <a href="https://github.com/muxin-zhou/MapNavBench/commits/main"><img alt="Last commit" src="https://img.shields.io/github/last-commit/muxin-zhou/MapNavBench?style=flat&logo=github"></a>
  <img alt="Isaac Sim 5.1" src="https://img.shields.io/badge/Isaac%20Sim-5.1-76B900?style=flat&logo=nvidia">
  <img alt="Python 3.13" src="https://img.shields.io/badge/Python-3.13-3776AB?style=flat&logo=python&logoColor=white">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-yellow.svg?style=flat"></a>
</p>

<p align="center">
  <a href="https://muxin-zhou.github.io/MapNavBench/"><img src="https://muxin-zhou.github.io/MapNavBench/assets/img/v3/fig1.webp" width="100%" alt="MapNavBench in one picture: a home cut open with four robot bodies and one trip; the map ladder M1 to M5; the world ladder W1 to W5; pooled success rates across 1,120 episodes (no map 47%, M1 90%, M5 52%, pose told on M5 98%)."></a>
</p>

<p align="center"><sub>Left: one home cut open, with four robot bodies and one trip from the start to the marked spot. Top right: the map ladder draws that home as five maps, M1 to M5. Below it: the world ladder shows one building floor at five moments of its building time, W1 to W5. Bottom right: pooled results across 1,120 episodes (Claude Opus 5.5 and GPT-6 Astra). Picture credits: home from GRScenes (CC BY-NC-SA 4.0), building floor from Sixty5 (CC BY 4.0); the robots are illustrations. Full credits on the <a href="https://muxin-zhou.github.io/MapNavBench/">project website</a>.</sub></p>

Can a robot navigate Disneyland with only a visitor map, or locate victims after an earthquake using a map from before? **MapNavBench** makes the map-to-world gap measurable for vision-language models (VLMs) that call tools: a **Map Ladder** (`M1`–`M5`) redraws one place from a to-scale top view down to a sketch of landmarks and their links, a **World Ladder** (`W1`–`W5`) keeps one fixed map while the building progresses through successive stages of construction, and an agentic harness using the **Model Context Protocol (MCP)** gives every model the same atomic tools for looking and moving. We construct **75 ladder maps**, **68 worlds**, and **nine robot embodiments** to cover diverse terrain and application tasks. Across **1,120 episodes** on the map ladder's held-out areas and the closed-way probe (reference body), the success rate (SR) falls from **90%** on `M1` to **52%** on `M5`; once told its position on the map, SR on `M5` returns to **98%**, indicating that frontier models lack grounding rather than navigation itself, and stale maps cause backtracking detours even when localized. This repository is the official code release; interactive figures and sample trips are on the [website](https://muxin-zhou.github.io/MapNavBench/), and the maps, worlds, and ground truth are in the dataset linked above.

**Keywords:** map-guided navigation · vision-language models · sketch map navigation · map-to-world gap · agentic navigation · visual localization · floor-plan navigation · embodied AI

---

## Overview

A robot given a human-readable map (a floor plan, a campus map, or a hand-drawn sketch) and its camera views must reach a named destination on its first visit without a prior mapping pass. The map is never identical to the world: it may be simplified, distorted in scale, sketched, or out of date.

This repository contains the experimental framework built around three parts. The workspace packages are named `map2world-…` (for example `map2world-eval`) and their Python modules `mapnav_…` (for example `mapnav_eval`).

1. **MapLadder 1.8.1 & WorldLadder definitions**
   - **MapLadder 1.8.1 (`M1` → `M5`):** Five progressive map-abstraction levels from detailed true-scale (`L0`/`M1`) and plain true-scale (`L1`/`M2`) through out-of-scale (`L2`/`M3`) to two sketch levels (`L3`/`M4`, `L4`/`M5`), with deterministic map rendering, georeferencing, goal-mark extraction, and drawn-map text generation (`map_reader=drawn`).
   - **WorldLadder:** Formal specification of world departures from the map, plus the closed-way probe construction (`framework/runner/src/mapnav_runner/mapladder_closures.py`).

2. **One switchable MCP harness**
   - Atomic navigation and diagnostic skills behind a uniform MCP interface (`framework/agent`, `framework/toolkit`, `harnesses/ours/mip_nav`, built on [MIP](https://github.com/jianzhou0420/MIP)).
   - Settings run on the same simulator dynamics and run limits (prompts differ only in what each setting adds):
     - `none` — no map provided
     - `U` — map picture + drawn map text, no position told
     - `K` — start pose told once on the map
     - `oracle-ask-where` (`ask_where`) — diagnostic cause probe allowing one position query at a step of the model's choice
     - `oracle-pose` — position on the map told at every step
   - Reference agents: `ideal_reader`, `oracle_route`, and `random_walk`.

3. **Evaluation, scoring, and statistical analysis**
   - Controlled point-carrier simulation backend (`framework/eval/src/mapnav_eval/sim/`), arrival and SPL scoring (`mapnav_eval.score`, including continuous sketch-map told-pose frames `drawing.py`), trip-set judgment (`scripts/clean_round_judgment.py`), free-walk driver (`scripts/clean_round_walks.py`), round orchestrator (`scripts/clean_round.py`), and paired statistical analysis (`analysis/clean_round/`).

**In this repository:**

- the harness and its tools (`framework/agent`, `framework/toolkit`, `harnesses/ours/mip_nav`);
- the map-ladder drawing engine (`framework/mapladder/`);
- evaluation and scoring (`framework/eval`, `framework/runner`);
- the reference agents (`harnesses/reference/`);
- the analysis code with its fixed plan (`analysis/clean_round/`, `scripts/`);
- the offline tests;
- one example area (`area_C`: `data/truth/area_C/`, `data/areas/area_C/`), whose maps predate engine 1.8.1.

**In the dataset** (https://huggingface.co/datasets/MuxinZhou/MapNavBench): the map ladder, 15 map-ladder areas, each drawn as five maps `M1` to `M5` (folder ids `L0` to `L4`), and 3 practice areas; the world ladder, 4 building storeys at their construction stages (phases `W1` to `W5`) and after earthquakes: 68 worlds (49 construction stages, 15 earthquake levels and 4 baselines at 0 g), with walkable/flyable grids and truth rows for **9 robot embodiments** (1 humanoid: `humanoid_g1`; 3 quadrupeds: `go2`, `spot`, `anymal_c`; 3 wheeled: `jetbot`, `jackal`, `nova_carter`; 2 aerial: `crazyflie`, `quad_medium`).

---

## Key Results

All numbers below match [the paper](https://arxiv.org/abs/2612.45578) (`Claude Opus 5.5` and `GPT-6 Astra` under the shared MCP harness):

- **Map Ladder (`W0`, six held-out areas, 1,120 episodes, goal-weighted means):**

  | Setting | `M1` | `M2` | `M3` | `M4` | `M5` | No map |
  |---|---:|---:|---:|---:|---:|---:|
  | No pose (SR %) | 90 | 83 | 81 | 60 | 52 | 47 |
  | Pose told every step (SR %) | 100 | 97 | 93 | 92 | 98 | — |

- **Pose-switch & Goal-only control (`M4, M5`, pooled SR %):** no pose **56%**, start pose **74%**, ask once **77%**, pose every step **95%**, and **goal-only + pose 98%** (mean SPL **0.63** vs. **0.60** on `M5`, reducing API cost by **34%** relative to `M5`).
- **Corridor-closure probe (pose told):** omitting an open shortcut drops SPL from **86%** (`M1`) to **68%** (`Mo`), whereas depicting a closed branch drops it from **48%** (`Mo`) to **36%** (`M1`). Drawing `M1` wins until closure probability exceeds **`p* = 0.59`**. When closed, agents enter the blocked branch in **25 of 28** runs on stale `M1` (median **9.5 m**, closure visible at **3.3 m**) vs. **10 of 28** (**7.4 m**) on `Mo`.
- **World-Ladder pilot (one building floor, 28 single-pass no-pose runs; doors open in `W2, W5`, per-run budget cap):** pooled SR rises from **`W1` (12.5%)** through **`W2` (33%)** to **`W4` (67%)** as construction approaches the finished floor plan, then drops back to **`W5` (25%)** after fit-out reopens the map-to-world gap (same trend on both models: Opus 5.5 `25% / 33% / 67% / 25%`, GPT-6 Astra `0% / 33% / 67% / 25%`).

---

## Installation

**Python 3.13** is the reference interpreter (pinned in `.python-version`; `conftest.py` and the lockfile target 3.13).

Use the single setup command (builds `.venv/` for the runner and tests, `.venv-method/` isolated for method execution, and MIP's interpreter):

```bash
bash scripts/setup.sh
./mapnav doctor
```

Notes:
- Setup uses `uv` to build the locked environments and MIP's interpreter; with `pip` alone it builds the environments only.
- To run **MapLadder 1.8.1** drawing commands (`framework/mapladder/`), create a separate environment from `framework/mapladder/requirements.txt` (`numpy==2.2.6`).
- A Go2 walk in Isaac Sim, local or on a remote Isaac site, reads a Go2 walking-policy checkpoint; `data/assets/README.md` says where it goes. Everything offline runs without one.
- Isaac Sim 5.1 runs the 3D GPU simulator (`configs/images/isaac51.def` is the container recipe). The quickstart runs on the CPU, with no simulator and no API keys; step 4 downloads the public dataset once.

---

## Quickstart (Offline CPU Verification)

### 1. Run the core offline tests

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B -m pytest -q \
  tests/test_eval_warp.py \
  tests/test_jsonl_lines.py \
  tests/test_schema_files.py \
  tests/test_clean_round_analysis.py \
  tests/test_clean_round_walks.py \
  tests/test_clean_round_judgment.py \
  framework/eval/tests/test_drawing.py \
  framework/eval/tests/test_isaac_go2_backend.py \
  framework/runner/tests/test_trip_set.py
```

The full suite runs offline on the CPU: `MAPNAV_PYTHON=.venv/bin/python bash scripts/run_suites.sh` (also run by `.github/workflows/offline.yml`).

### 2. Run one free conformance episode on the CPU world

```bash
./mapnav conformance --harness random_walk
```

### 3. Configure a local machine profile

```bash
cp configs/machine.example.json machine.local.json
```

`machine.local.json` is listed in `.gitignore`. Pass `--machine machine.local.json` to subcommands that read a profile (or set the profile environment variable described in `configs/machine.example.json`). The runner reads the dataset names from `MAPNAV_HUB_REPO` and `MAPNAV_HUB_TRUTH_REPO` (`framework/runner/src/mapnav_runner/areas.py`); to download the practice areas (`area prepare mlA`), set `MAPNAV_HUB_REPO=MuxinZhou/MapNavBench` (optional `MAPNAV_HUB_REVISION`, default `main`).

### 4. Verify open practice areas against the public dataset

Download the dataset with `hf download` into a plain folder beside this checkout; the area checker reads a dataset store only outside a git checkout:

```bash
hf download MuxinZhou/MapNavBench --repo-type dataset --local-dir ../MapNavBench
```

The dataset has two top-level folders:

- `map_ladder/` — `index.json` (15 area rows + 3 practice rows), `machine_profile.example.json`, 7 street areas (`area_A`–`area_T3`, CC BY 4.0, CARLA simulator 0.9.15), 8 homes (`area_H1`–`area_I58`, CC BY-NC-SA 4.0), and 3 runnable practice areas (`area_mlA`, `area_mlC`, `area_mlH2`; `mlA`/`mlC` CC BY 4.0, `mlH2` CC BY-NC-SA 4.0), all directly under `map_ladder/`.
- `world_ladder/` — 4 building storeys (`bimsixty5F5`, `bimfantasyofficebuilding1F1`, `bimctrF1`, `bimlakekegonsahomeF1`), 49 construction stages (45 changed worlds + 4 finished stages), 15 earthquake levels + 4 baselines at 0 g, 6 walks per storey, **9 robot embodiments** (`humanoid_g1`, `go2`, `spot`, `anymal_c`, `jetbot`, `jackal`, `nova_carter`, `crazyflie`, `quad_medium`), and **3,672** truth rows. Construction stages are ordered by construction-schedule time (`time_index` `k`, signed map age `a(k) = k - t*`, `kind`: `earlier`, `finished`, or `FF&E`) and grouped into five derived building-time phases **W1–W5** (W1 Structure, W2 Services and shell, W3 Walls, W4 Finishes, W5 Fit-out; `phase_basis: derived`); earthquake levels are ordered by rising PGA. The world-rung code is in this repository (`sim/world.py`, `bim_rungs.py`, and the BIM floor family). It also holds the 2D earthquake add-on `world_ladder/eq2_v02_cases24/` (**24** cases `0`–`0.8 g`, **480** smear-corrected 2D cell-class `.npz` maps, `11.79 MB`, separate from the 3,672-row `truth.tsv` protocol; see `world_ladder/eq2_v02_cases24/README.md`). Each storey holds its own `grids/` folder (**616 files total, 233.23 MB**: **612** grids across 68 worlds × 9 bodies — 7 ground bodies on 0.05 m cells with unquantized float32 Z heights and 16 move directions, and 2 aerial bodies on 0.05 m × 0.10 m altitude-band flight grids — plus one `rooms.npz` per storey). Recompute all **3,672** truth rows with Python and NumPy alone:
  ```bash
  python3 ../MapNavBench/world_ladder/verify_truth.py
  ```

Check each practice area from this code folder; `--machine` follows `area check <ID>`, and the IDs are `mlA`, `mlC` and `mlH2`:

```bash
./mapnav area check mlA --machine ../MapNavBench/map_ladder/machine_profile.example.json
./mapnav area check mlC --machine ../MapNavBench/map_ladder/machine_profile.example.json
./mapnav area check mlH2 --machine ../MapNavBench/map_ladder/machine_profile.example.json
```

Each check exits 0. The checks `comparison scoring`, `Isaac stage` and `map parses` report `PENDING` until the machine has the scenes, rasters and parses, and `request sentences` reports `PENDING` on the public copies. To run the simulator, the practice areas need their scenes: GRScenes-100 for `mlH2` (CC BY-NC-SA 4.0, through the GRScenes access form) and a converted CARLA Town15 scene for the street areas `mlA` and `mlC`.

### 5. Inspect the clean-round analysis CLIs

```bash
python3 analysis/clean_round/cr_tables.py --help
python3 analysis/clean_round/cr_closures.py --help
```

---

## Runs with a Real Model

Install the model CLIs separately. The evaluation pins two client versions, and a comparison run on any other client version is refused (`SEAT_CLIENT_UNPINNED`):

- **Claude CLI `2.1.339`** (install exact version to `~/.local/share/claude/versions/`):
  ```bash
  curl -fsSL https://claude.ai/install.sh | bash -s 2.1.339
  ```
- **Codex CLI `0.172.0`** (install exactly this version, the npm package `@openai/codex@0.172.0`, and point `cli.codex` in `machine.local.json` at the binary).
- To run with a newer client version or another model, use a diagnostic run or re-pin the wire capture rules in `harnesses/ours/mip_nav/src/mip_nav/client_text.py` and `harnesses/ours/mip_nav/tests/test_wire.py`.

---

## The Evaluation's Code and Plan

The evaluation uses commit `3e95bf12` of the development repository and the plan `analysis/clean_round/driver_plan.json`, fixed before the first run. This repository is taken from commit `6eb376fb`, two analysis commits later. The plan's sha256 is `36f58a7561ae13d1ca5ef05d5fe4779853b1c71002a74aab3ad71a60cdeafe60`. In the copy here, machine names, personal names and one data path are placeholders; its sha256 is `0661e157483f3f3600f6a65e64dd2855432200c4808dabf14669b6ceb5d22b31`, and the analysis code checks it.

Every run records a code hash, `method_source.code_sha256`, over `framework/toolkit/src`, `framework/agent/src`, the harness's `src` and `framework/eval/src`:

| Method | `code_sha256` in the evaluation (`3e95bf12`) | `code_sha256` of this repository |
|---|---|---|
| `mip_nav` | `0231b36d573fe33afbc5ae0f7d8730d1c3e14ff8048c600442d4b1b3ead60bff` | `3ec45df8122ca108a68fd169e51322e3a7d9606d95e9dec621ac0fecd6f1a9c0` |
| `ideal_reader` | `483afbbacd1c01c2aaa4db1e5243c1be14f858c38d46638c5c33dc2d51b20521` | `98fca7c900e5b39067650437d1a7e66567d60b8339f79aae21123581957e98a4` |
| `oracle_route` | `c51fe5fbd516450468176a25281366c10c2af8d8ae71777ab037080349f6a7b2` | `c4508136ac317b0e4a3ccfb6a3833bf98576a987e1215f074af1be1ca9e5a913` |
| `random_walk` | `a7e762ccad8016cd485e83a3f255905043624af499a0897ebd50bd62a5189167` | `fcceb8af6a9e6d6a2e042bfa150df65ae2fa0be251040deb4dcea2f060b2577b` |

Runs of the evaluation carry the first value and runs of this repository the second; the two differ through `framework/eval/src` alone.

The prompt tree of `mip_nav` (`mip_code`) has the sha256 `c76dcc2bc1a5cd4c856418c1ac20ba619e010c9dc5db8f27db5960230e0dde71` in both.

---

## Links

- Code: https://github.com/muxin-zhou/MapNavBench
- Project website: https://muxin-zhou.github.io/MapNavBench/
- Dataset: https://huggingface.co/datasets/MuxinZhou/MapNavBench (dataset id `MuxinZhou/MapNavBench`)

---

## Citation

If you like this work, please give this repository a star and cite the paper:

```bibtex
@misc{zhou2026mapnavbench,
  title  = {{MapNavBench}: Diagnosing Navigation with Vision-Language Models under Map-to-World Gaps},
  author = {Zhou, Muxin and Zhang, Lechen and Song, Dezhen},
  year   = {2026},
  eprint = {2612.45578},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url    = {https://arxiv.org/abs/2612.45578}
}
```

---

## License & Third-Party Notices

Released under the **MIT License** (`LICENSE`, Copyright (c) 2026 MapNavBench Authors). `THIRD_PARTY_NOTICES.md` documents the third-party components and the dataset attribution notes: MIP (MIT), NavVerse derivatives (Apache-2.0), Nav2 derivatives (Apache-2.0, BSD-3-Clause), MapLadder fonts (Caveat OFL-1.1, DejaVu and Arev), CARLA simulator 0.9.15 Town15 (CC BY) and GRScenes-100 (CC BY-NC-SA 4.0).
