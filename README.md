<h1 align="center">MapNavBench: Diagnosing Navigation with Vision-Language Models under Map-to-World Gaps</h1>

<p align="center">
  Muxin Zhou<sup>*</sup> &nbsp;•&nbsp; Lechen Zhang<sup>*</sup> &nbsp;•&nbsp; Dezhen Song<br>
  Mohamed bin Zayed University of Artificial Intelligence (MBZUAI) &nbsp;·&nbsp; <sup>*</sup>equal contribution
</p>

<p align="center">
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
  <a href="https://muxin-zhou.github.io/MapNavBench/"><img src="https://muxin-zhou.github.io/MapNavBench/assets/img/v3/fig1.webp" width="100%" alt="MapNavBench in one picture: a home cut open with four robot bodies and one trip; the map ladder M1 to M5; the world ladder W1 to W5; first results of GPT-6 Astra."></a>
</p>

<p align="center"><sub>Left: one home cut open, with four robot bodies and one trip from the start to the marked spot. Top right: the map ladder draws that home as five maps, M1 to M5. Below it: the world ladder shows one building floor at five moments of its building time, W1 to W5. Bottom right: first results of GPT-6 Astra. The picture is served from the project website and is not part of the MIT-licensed files of this repository; its credits are listed on the website (home from GRScenes, CC BY-NC-SA 4.0; building floor from Sixty5, CC BY 4.0; the robots are illustrations).</sub></p>

**MapNavBench** is a benchmark for map-guided navigation with vision-language models that makes the map-to-world gap measurable: a map ladder redraws one place as five simpler maps (`M1` to `M5`), a world ladder keeps one map while the building changes over time (`W1` to `W5`), and one MCP harness runs every model in the same way. This repository is the official code release. Moving figures, one trip step by step and the first results are on the [website](https://muxin-zhou.github.io/MapNavBench/); the maps and worlds with their ground truth are in the dataset linked above.

**Status:** first public release of the code. The evaluation is running; results and the paper follow.

**Keywords:** map-guided navigation · vision-language models · sketch map navigation · map-to-world gap · agentic navigation · visual localization · floor-plan navigation · embodied AI

---

## Overview

A robot given a human-readable map (a floor plan, a campus map, or a hand-drawn sketch) and its camera views must reach a named destination on its first visit without a prior mapping pass. The map is never identical to the world: it may be simplified, distorted in scale, sketched, or out of date.

This repository contains the experimental framework built around three parts. Package and module names keep their development names: the workspace packages are named `map2world-…` (for example `map2world-eval`) and their Python modules `mapnav_…` (for example `mapnav_eval`). How this export relates to the frozen code of the evaluation: see the section below and `docs/PUBLIC_EXPORT.md`.

1. **MapLadder 1.8.1 & WorldLadder definitions**
   - **MapLadder 1.8.1 (`M1` → `M5`):** Five progressive map-abstraction levels from detailed true-scale (`L0`/`M1`) and plain true-scale (`L1`/`M2`) through out-of-scale (`L2`/`M3`) to two sketch levels (`L3`/`M4`, `L4`/`M5`), with deterministic map rendering, georeferencing, goal-mark extraction, and drawn-map text generation (`map_reader=drawn`).
   - **WorldLadder:** Formal specification of world departures from the map, plus the checked closed-way probe construction (`framework/runner/src/mapnav_runner/mapladder_closures.py`).
   - **Drawing engine note:** `framework/mapladder/` runs in its own pinned environment (`framework/mapladder/requirements.txt`, **`numpy==2.2.6`**); running it under the main workspace's newer NumPy fails at `L3` (`np.cross` shape error in `schem.py`). In addition, **example area `area_C` does not pass MapLadder engine 1.8.1 at `L2` (a blocking check: a mark must keep to the region that holds what it marks)**; its stored pre-1.8.1 maps are shipped for offline tests and conformance only, not for redrawing with 1.8.1.

2. **One switchable MCP harness**
   - Atomic navigation and diagnostic skills behind a uniform MCP interface (`framework/agent`, `framework/toolkit`, `harnesses/ours/mip_nav`, built on [MIP](https://github.com/jianzhou0420/MIP)).
   - Settings run on the same simulator dynamics and run limits (prompts differ only in what each setting adds):
     - `none` — no map provided
     - `U` — map picture + drawn map text, no position told
     - `K` — start pose told once on the map
     - `oracle-ask-where` (`ask_where`) — diagnostic cause probe allowing one position query at a step of the model's choice
     - `oracle-pose` — position on the map told at every step
   - Reference agents: `ideal_reader`, `oracle_route`, and `random_walk`. The upstream `mapgpt` baseline (`harnesses/baselines/mapgpt`) is **omitted** from this public release because its upstream repository carries no license file.

3. **Evaluation, scoring, and statistical analysis**
   - Controlled point-carrier simulation backend (`framework/eval/src/mapnav_eval/sim/`), arrival and SPL scoring (`mapnav_eval.score`, including continuous sketch-map told-pose frames `drawing.py`), trip-set judgment (`scripts/clean_round_judgment.py`), free-walk driver (`scripts/clean_round_walks.py`), round orchestrator (`scripts/clean_round.py`), and paired statistical analysis (`analysis/clean_round/`).

**In this repository:**

- the harness and its tools (`framework/agent`, `framework/toolkit`, `harnesses/ours/mip_nav`);
- the map-ladder drawing engine (`framework/mapladder/`);
- evaluation and scoring (`framework/eval`, `framework/runner`);
- the reference agents (`harnesses/reference/`);
- the analysis code with its fixed plan (`analysis/clean_round/`, `scripts/`);
- the offline tests;
- one example area (`area_C`: `data/truth/area_C/`, `data/areas/area_C/`).

**In the dataset** (https://huggingface.co/datasets/MuxinZhou/MapNavBench): the map ladder, 15 map-ladder areas, each drawn as five maps `M1` to `M5` (folder ids `L0` to `L4`), and 3 practice areas; the world ladder, 4 building storeys at their construction stages (phases `W1` to `W5`) and after earthquakes: 68 worlds (49 construction stages, 15 earthquake levels and 4 baselines at 0 g), with walkable grids and truth rows for 5 robot bodies.

**Not included:** the held-out test areas; run records and results (they follow with the paper); the walking-policy checkpoint; the `mapgpt` baseline; third-party 3D scenes.

---

## Installation

**Python 3.13** is the reference interpreter (pinned in `.python-version`; the repository's `conftest.py` and lockfile target 3.13, and earlier Python 3.x releases are not tested against this lock).

Use the single setup command (builds `.venv/` for the runner and tests, `.venv-method/` isolated for method execution, and MIP's interpreter):

```bash
bash scripts/setup.sh
./mapnav doctor
```

Notes:
- `uv` is required to reproduce the locked environments and build MIP's interpreter (without `uv`, setup falls back to `pip` and skips MIP's interpreter).
- To run **MapLadder 1.8.1** drawing commands (`framework/mapladder/`), create a separate environment from `framework/mapladder/requirements.txt` (`numpy==2.2.6`).
- **Walking policy:** the Go2 walking policy used for the Isaac Sim walks (checkpoint `model_2298.pt`, sha256 `1c9007dc71e8d5e2f4050204eea2f8d62e996fc89195619d9697aa74dbf8bc2f`) is not part of this release. Without it, a Go2 walk in Isaac Sim is refused before the simulator starts, and so is any launch on a remote Isaac site (the launch checks or copies the policy file first); everything offline runs (the CPU world `--sim kinematic`, the conformance trips, scoring, the analysis and the tests, of which the two that need the policy skip). To walk with a policy of your own, see `data/assets/README.md`.
- Isaac Sim 5.1 is required only for 3D GPU simulator runs (`configs/images/isaac51.def` provides the container recipe). Steps 1, 2, 3 and 5 of the quickstart run offline on the CPU, without a simulator or API keys; step 4 downloads the public dataset once, and its area checks then run offline on the CPU.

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

The 9 quickstart test files pass offline (`391 passed, 42 skipped`). The full suite (`MAPNAV_PYTHON=.venv/bin/python bash scripts/run_suites.sh`, also run by `.github/workflows/offline.yml`) runs offline, without a GPU, model clients or network (`8391 passed, 1101 skipped, 1 deselected`; the deselected test is the one marked `gpu`); it is smaller than the development repository's suite because held-out areas and their files are not included. Tests that need omitted data, the omitted baseline, missing model CLIs, or `.git` metadata skip via registered markers (`needs_held_out_data`, `needs_omitted_baseline`, `needs_model_cli`, `needs_git_checkout`, plus `gpu`).

### 2. Run one free conformance episode on the CPU world

```bash
./mapnav conformance --harness random_walk
```

### 3. Configure a local machine profile

```bash
cp configs/machine.example.json machine.local.json
```

`machine.local.json` is listed in `.gitignore`, so the check that refuses a comparison run on a checkout with untracked files does not count it. Pass `--machine machine.local.json` to subcommands that read a profile (or set the profile environment variable described in `configs/machine.example.json`). Hub dataset names in `framework/runner/src/mapnav_runner/areas.py` are configurable via `MAPNAV_HUB_REPO` and `MAPNAV_HUB_TRUTH_REPO` (defaulting to the non-resolvable constants `UNSET_MAPNAV_HUB_REPO` and `UNSET_MAPNAV_HUB_TRUTH_REPO` — no Hugging Face organization name is embedded in the code). For single-repo unified public downloads of `dev` practice areas (`area prepare mlA`), set `MAPNAV_HUB_REPO=MuxinZhou/MapNavBench` (optional `MAPNAV_HUB_REVISION`, default `main`); no `HF_TOKEN` is required once the dataset is public.

### 4. Verify open practice areas against the public dataset

Download the public dataset (`https://huggingface.co/datasets/MuxinZhou/MapNavBench`) into a **plain sibling folder beside this code checkout** — do **not** place it inside this repository and do **not** use `git clone` (the area checker refuses any store inside a git checkout):

```bash
hf download MuxinZhou/MapNavBench --repo-type dataset --local-dir ../MapNavBench
```

The dataset has two top-level folders:

- `map_ladder/` — `index.json` (15 area rows + 3 practice rows), `machine_profile.example.json`, 7 street areas (`area_A`–`area_T3`, CC BY 4.0, CARLA simulator 0.9.15), 8 homes (`area_H1`–`area_I58`, CC BY-NC-SA 4.0), and 3 runnable practice areas (`area_mlA`, `area_mlC`, `area_mlH2`; `mlA`/`mlC` CC BY 4.0, `mlH2` CC BY-NC-SA 4.0), all directly under `map_ladder/`.
- `world_ladder/` — 4 building storeys (`bimsixty5F5`, `bimfantasyofficebuilding1F1`, `bimctrF1`, `bimlakekegonsahomeF1`), 49 construction stages (45 changed worlds + 4 finished stages), 15 earthquake levels + 4 baselines at 0 g, 6 walks per storey, 5 robot bodies, and **2,040** truth rows. Construction stages are ordered by construction-schedule time (`time_index` `k`, signed map age `a(k) = k - t*`, `kind`: `earlier`, `finished`, or `FF&E`) and grouped into five derived building-time phases **W1–W5** (W1 Structure, W2 Services and shell, W3 Walls, W4 Finishes, W5 Fit-out; `phase_basis: derived`); earthquake levels are ordered by rising PGA. This code package includes the world-rung code that the older stage ladder and the evaluation's closed-way probe ran on (`sim/world.py`, `bim_rungs.py`, and the BIM floor family). Also includes the non-3D earthquake add-on `world_ladder/eq2_v02_cases24/` (**24** cases `0`–`0.8 g`, **480** smear-corrected 2D cell-class `.npz` maps, `11.79 MB`, separate from the 2,040-row `truth.tsv` protocol; see `world_ladder/eq2_v02_cases24/README.md`). Each storey holds its own `grids/` folder (**344 files total, 117.3 MB**: **340** 2D multi-level walkable grids across 68 worlds × 5 bodies, 0.05 m cells, 16 move directions, plus one `rooms.npz` per storey). Recompute all **2,040/2,040** truth rows with Python and NumPy only (no 3D stages or repository code required):
  ```bash
  python3 ../MapNavBench/world_ladder/verify_truth.py
  ```
  (Not distributed in `world_ladder/`: 3D stages, renders, asset files, or model run records.)

Check each open practice area from this code folder with `--machine` placed **after** `area check <ID>` (there is no top-level `--machine` flag; use IDs `mlA`, `mlC`, `mlH2`, not folder names `area_mlA`, etc.):

```bash
./mapnav area check mlA --machine ../MapNavBench/map_ladder/machine_profile.example.json
./mapnav area check mlC --machine ../MapNavBench/map_ladder/machine_profile.example.json
./mapnav area check mlH2 --machine ../MapNavBench/map_ladder/machine_profile.example.json
```

All three practice areas pass (`exit 0`, including `manifest`, `success zones`, `valid at every level`, `store`, `files as pinned` [24 files], `episodes as pinned`, `the draw again`, all episode checks, and `free floor` for `mlH2`). Public practice copies carry `null` or absent request fields and no `requests.json`; `areas.py` verifies `AREA.json`'s `public_copy` record, absence of request files, all-`null` or absent request fields, and byte-equality of every non-request field against a fresh redraw from the pinned files (non-redacted and `test` areas keep strict SHA-256 checking). `request sentences` reports `PENDING` (withheld), and `comparison scoring`, `Isaac stage`, and `map parses` report `PENDING` when scenes/rasters/parses are not yet configured locally. For compatibility with the uploaded `map_ladder/area_ml*/` records, `areas.DATASET_NAME` remains `"MapLadder"` (code manifests use `"license": "cc-by-4.0"` for `mlA`/`mlC` and `"cc-by-nc-sa-4.0"` for `mlH2`).

Known dataset limits: five homes (`area_I27`, `area_I40`, `area_I49`, `area_I52`, `area_I58`) have dark `M1` (`L0`) top views; street area `area_T2` has 0 destinations and 0 landmarks; and for 9 of 68 `world_ladder/` worlds `product_sha256` differs from `geometry_sha256` due to install paths in unresolved textures (same `stage_sha256`; each world's 30 rows match). To run the simulator on `mlH2`, obtain GRScenes-100 separately under CC BY-NC-SA 4.0 (only the hash pin for `mlH2` is shipped). The two street areas' converted CARLA Town15 simulator scene is not included in this release.

### 5. Inspect clean-round analysis and schedule CLIs

```bash
python3 analysis/clean_round/cr_tables.py --help
python3 analysis/clean_round/cr_closures.py --help
# expected: exit 2 in this release (see the note below)
CLEAN_ROUND=/tmp/clean_round_dir python3 scripts/clean_round.py schedule analysis/clean_round/driver_plan.json
```

Note: `schedule` takes the plan file as a **positional argument** (no `--plan` flag) and requires the `CLEAN_ROUND` environment variable to be set. `analysis/clean_round/driver_plan.json` is the public copy of the evaluation's plan, fixed before the first run: its frozen original (`36f58a7561ae13d1ca5ef05d5fe4779853b1c71002a74aab3ad71a60cdeafe60`, kept by the authors) differs from it only by the name replacements of `docs/PUBLIC_EXPORT.md`, and this copy's own sha256 (`0661e157483f3f3600f6a65e64dd2855432200c4808dabf14669b6ceb5d22b31`) is what the analysis code verifies. Run records follow with the paper and tie to the frozen original. Its `previous_journals` field holds a placeholder path, and running `schedule` on it exits `2` (`refused: trip set N02-closures: ... holds no closure record of area N02`) because the omitted `mlN02` closure record (`closure_trips_mlN02.json`) is not shipped.

---

## Runs with a Real Model

`scripts/setup.sh` does **not** install standalone model CLIs. The evaluation pins two exact client versions, and comparison runs on any other client version are refused by design (`SEAT_CLIENT_UNPINNED`):

- **Claude CLI `2.1.339`** (install exact version to `~/.local/share/claude/versions/`):
  ```bash
  curl -fsSL https://claude.ai/install.sh | bash -s 2.1.339
  ```
- **Codex CLI `0.172.0`** (install exactly this version, the npm package `@openai/codex@0.172.0`, and point `cli.codex` in `machine.local.json` at the binary).
- To run with a newer client version or another model, use a diagnostic run or re-pin the wire capture rules in `harnesses/ours/mip_nav/src/mip_nav/client_text.py` and `harnesses/ours/mip_nav/tests/test_wire.py`.

---

## Data Policy & Export Scan Rule

- **Included in this repository:** All core code (MapLadder 1.8.1, WorldLadder definitions, MCP harness, reference agents, scorer, drivers, analysis), the pinned `driver_plan.json` (public copy `0661e157…`), open area manifests (`mlA`, `mlC`, `mlH2`), the 15 `map_parses` entries they pin, `mlH2`'s GRScenes pin/reached pair, and open example area `area_C` (including its `band_20m` rim strip and parse `39b92b93…`, with home-folder paths replaced by `/home/user` and stored practice request sentences redacted).
- **Excluded from this repository:**
  - The six held-out test areas, which are not part of this release (manifests, rows, truth, the 44 test-area `map_parses` entries, 4 held-out GRScenes pin/reached pairs + 1 held-out city-scene pin, `framework/mapladder/adapters_1.8.1/`, and `analysis/clean_round/trips_way_through_solid.csv`);
  - All other unpinned `map_parses` entries (63 omitted);
  - `data/truth/inputs/` (`env_objects.json`, which extends into neighboring town frames);
  - `data/oracle_texts/` (`told_route` and `start_picture` inputs open it, so those oracle-text modes are unavailable in this public export);
  - `data/clean_round/judgment.json` and `judgment_import_log.json`;
  - Stored practice request sentences (`data/truth/area_C/requests/` excluded; `request` fields redacted in `episodes.jsonl` and `episode_truth.json`);
  - Practice building `mlN02` (manifest, closure trips, closure worlds, maps, parses, `isaac_envs_pins/office.json`, and `isaac_envs_openings/office.json`);
  - `data/bim/` world-ladder corpus;
  - `harnesses/baselines/mapgpt`, `configs/schemas/config/v1/harnesses/mapgpt.schema.json`, and `configs/schemas/config/v1/examples/mapgpt.resolved.json` (upstream carries no license file);
  - `AGENTS.md` symlink, `.pytest_cache/`, `__pycache__/`, and `*.pyc` files.
- **Export scan rule:** this repository holds no request sentence and no file of a held-out test area.

## How This Package Relates to the Code of the Evaluation

Initial public release of the code (**1,429 files + 1 symlink**), exported from release candidate commit `6eb376fb` (on top of clean-round freeze `3e95bf12`, adding the two analysis patches and the pinned driver plan `analysis/clean_round/driver_plan.json`, public copy SHA-256 `0661e157…22b31`; frozen original `36f58a75…afe60`, see `docs/PUBLIC_EXPORT.md`). Aligned with the flat `MapNavBench` dataset layout, `M1`–`M5` map-level names (`M1` = `L0`, …, `M5` = `L4`), and the building-time world phases `W1`–`W5`. **Paper: in preparation.** The evaluation is under way; its plan was fixed before the first run and is in this repository (`analysis/clean_round/`, with the pinned `driver_plan.json`). Run records follow with the paper. The six held-out test areas are not part of this release.

The evaluation runs on frozen commit `3e95bf12` of the development repository, which is not public. This export is taken from `6eb376fb` (that freeze plus the two analysis commits `066b8800` and `6eb376fb`, which add `analysis/clean_round/driver_plan.json`) with a fresh history and without files that cannot be published.

Three core source folders are **byte-for-byte identical** to the freeze commit `3e95bf12` (verified by the authors against the freeze; the checking script is not part of this release):

- `framework/toolkit/src` (`e15c6a1324274128…`)
- `framework/agent/src` (`51ca66760ff96912…`)
- `harnesses/ours/mip_nav/src` (`089b80ab1f635e39…`, keeping the tracked symlink `mip_code/outputs -> /tmp/mapnav_cli/mip_outputs` so logs never enter the hashed tree)

The three reference agent folders (`harnesses/reference/*/src`) are also byte-for-byte identical.

The evaluation folder `framework/eval/src` differs intentionally from the freeze: **11 files of held-out or not included areas** are omitted (four held-out GRScenes pin/reached pairs = 8, 1 city-scene pin = 1, and 2 development-building pin/openings files = 2; open practice home `mlH2`'s GRScenes pin/reached pair is kept), and **12 files** replace private local paths, personal account handles, or private Hub dataset names with neutral placeholders (`remote/link.py`, `remote/shim.py`, `scenes/base.py`, `scenes/bim.py`, `scenes/carla.py`, `scenes/navverse.py`, `sim/capabilities.py`, `sim/carrier/bodies/shapes.json`, and the four `sim/carrier/bodies/capsule_*/carrier.json`). Private machine names, the authors' names where used privately, and one data path are replaced by fixed placeholders (`docs/PUBLIC_EXPORT.md` lists the kinds, the files and the two plan files' checksums); among them `scenes/carla.py:50`'s member path of a scene archive that is not public. With these, the walking-policy sentence (`paths.py`, `sim/isaac/backend.py`, `remote/plan.py`), two package READMEs that are placeholders (`probes/README.md`, `remote/README.md`), a made-up login host and lab path (`remote/site.py`, `scenes/bim.py`; `docs/PUBLIC_EXPORT.md`, "Identifiers in test data and records"), comments without counts of earlier development runs (`score/failure.py`, `sim/capabilities.py`), the modification notices of `sim/followers/nav2_rpp.py` and `sim/followers/navverse.py` (now naming the MapNavBench authors) and the N02 line of `scenes/isaac_envs.py`, 23 files of `framework/eval/src` differ from the freeze.

Package-level developer documentation is not part of this first release and follows with the paper: the package READMEs are placeholders, and the development documents of the private repository are left out (`docs/PUBLIC_EXPORT.md`, "Development documents that are not part of this release").

Every run records one hash over `[framework/toolkit/src, framework/agent/src, <harness>/src, framework/eval/src]` (`method_source.code_sha256`). Because `framework/eval/src` differs, every method's `code_sha256` in this public package differs from the evaluation's runs (expected behavior — runs of this package will not silently join the evaluation's records):

| Method | Freeze (`3e95bf12`) `code_sha256` | Public Package `code_sha256` |
|---|---|---|
| `mip_nav` | `0231b36d573fe33afbc5ae0f7d8730d1c3e14ff8048c600442d4b1b3ead60bff` | `15c6eae0985e7c7e52e3e0d4e4ec9c2fa251c4c3720ec7f430e12e25976b032f` |
| `ideal_reader` | `483afbbacd1c01c2aaa4db1e5243c1be14f858c38d46638c5c33dc2d51b20521` | `5199d0177cc856373149d5fadb071968a95a871bfee123dbdc61bc1ca45298fc` |
| `oracle_route` | `c51fe5fbd516450468176a25281366c10c2af8d8ae71777ab037080349f6a7b2` | `5e04af954114a9a81fab6a1b17e1581f24fd62e7032977ec169ba6695980143f` |
| `random_walk` | `a7e762ccad8016cd485e83a3f255905043624af499a0897ebd50bd62a5189167` | `5c420c124143814e1844a211ce3da0e570837d3abb43ac9eae5216ebca4944f1` |

The method's prompt tree hash (`mip_code`) is identical in both:

- `c76dcc2bc1a5cd4c856418c1ac20ba619e010c9dc5db8f27db5960230e0dde71`

**Lockfile note:** `uv.lock` was regenerated with `uv lock` after removing the omitted `harnesses/baselines/mapgpt` workspace member from `pyproject.toml` (3 places); it differs from the freeze commit's lockfile by that one member only.

---

## Links

- Code: https://github.com/muxin-zhou/MapNavBench
- Project website: https://muxin-zhou.github.io/MapNavBench/
- Dataset: https://huggingface.co/datasets/MuxinZhou/MapNavBench (dataset id `MuxinZhou/MapNavBench`; set `MAPNAV_HUB_REPO=MuxinZhou/MapNavBench` for `area prepare`)
- Paper: in preparation. Run records follow with the paper.

---

## Citation

```bibtex
@misc{zhou2026mapnavbench,
  title  = {{MapNavBench}: Diagnosing Navigation with Vision-Language Models under Map-to-World Gaps},
  author = {Zhou, Muxin and Zhang, Lechen and Song, Dezhen},
  year   = {2026},
  howpublished = {\url{https://muxin-zhou.github.io/MapNavBench/}},
  note   = {Paper in preparation}
}
```

---

## License & Third-Party Notices

Released under the **MIT License** (`LICENSE`, Copyright (c) 2026 MapNavBench Authors). Third-party components and dataset attribution notes — MIP (MIT), NavVerse derivatives (Apache-2.0), Nav2 derivatives (Apache-2.0 / BSD-3-Clause), MapLadder fonts (Caveat OFL-1.1 / DejaVu + Arev), CARLA simulator 0.9.15 Town15 (CC BY), GRScenes-100 (CC BY-NC-SA 4.0), and omitted components (`mlN02`, `mapgpt`, `data/bim/`) — are documented in `THIRD_PARTY_NOTICES.md`. No walking policy is included (`THIRD_PARTY_NOTICES.md`, section 5).
