# Public export

This repository is the public copy of the code the evaluation runs (frozen commit `3e95bf12` of the development
repository, plus the release candidate's two analysis commits). This file says what was changed for publication and
why. Test files of the development repository that are not part of this release, and the tests that were changed,
are listed below ("Tests changed for this release").

## Private names, replaced by fixed placeholders

Each kind of private name has one placeholder, used for it everywhere. The authors' names in the citation and the
upstream MIP authors' credit are public and are kept.

| kind of name | placeholder |
|---|---|
| the lab's first desktop machine | `desktop1` (`Desktop1`, `DESKTOP1`: the case of the original is kept) |
| the lab's second desktop machine | `desktop2` (`Desktop2`, `DESKTOP2`) |
| the lab's compute cluster (its one mention was in a document that is not part of this release) | `lab-cluster` |
| the owner's given name, where used privately | `owner-given` |
| the owner's family name, where used privately | `owner-surname` |
| the owner's data folder | `/path/to/data` |

Counts in this tree: 158 machine names in 16 files; the owner's names 5 times in 3 files (the two plan
files' `tmpdir_must_not_name` word lists and `scenes/carla.py`'s member path of a scene archive that is not
public); the data folder once (`driver_plan.json`, `previous_journals`). 16 files hold a placeholder:

| file | kinds replaced |
|---|---|
| `analysis/clean_round/driver_plan.json` | machine names, owner's names, data path |
| `conftest.py` | machine names |
| `data/truth/area_C/maps_approval.json` | machine names, a private page link and working-session words, put in plain words |
| `framework/eval/src/mapnav_eval/scenes/bim.py` | machine names |
| `framework/eval/src/mapnav_eval/scenes/carla.py` | machine names, owner's names |
| `framework/eval/src/mapnav_eval/scenes/grscenes.py` | machine names |
| `framework/eval/src/mapnav_eval/sim/capabilities.py` | machine names |
| `framework/eval/src/mapnav_eval/sim/isaac/backend.py` | machine names |
| `framework/eval/tests/test_comparison_raster.py` | machine names |
| `framework/eval/tests/test_grscenes.py` | machine names |
| `framework/eval/tests/test_paths.py` | machine names |
| `framework/eval/tests/test_scenes.py` | machine names |
| `framework/toolkit/tests/test_map_parse.py` | machine names |
| `scripts/clean_round.py` | machine names |
| `scripts/clean_round_plan.json` | machine names, owner's names |
| `tests/test_clean_round.py` | machine names |

## Identifiers in test data and records, replaced by made-up values

Test data, test fixtures and the area C map-generation records held identifiers of the lab and of recorded model
sessions. Each real value has one made-up value, used for it everywhere in this tree, so that the tests that compare
them still hold.

| kind of identifier | made-up value | files |
|---|---|---|
| the lab's compute-node names (three name prefixes, in node names and node ranges) | `nd-x1`, `nd-x2`, `nd-x3`, with the node numbers kept | `tests/test_clean_round.py`, `framework/eval/tests/test_remote_site.py` |
| a remote site's name and ssh alias, the example of a login host | `login1` | `framework/eval/src/mapnav_eval/remote/site.py`, `link.py` and `shim.py`; `framework/runner/src/mapnav_runner/machine.py`; both `test_remote_site.py` |
| the session ids, request ids, message ids and uuids of recorded Claude and Codex CLI answers, and one working folder under `/tmp` | made-up ids of the same form | the five `framework/agent/tests/fixtures/gateway_cli/claude_*.jsonl` and the two `codex_turn*.jsonl` there, `framework/agent/tests/test_gateway_cli.py`, `framework/agent/tests/test_golden_records.py`, `framework/runner/tests/test_provider_failure.py`, `harnesses/ours/mip_nav/tests/test_client_record.py`, `test_usage_source.py` and `test_wire.py`, the eight `data/truth/area_C/L*/gen/attempt_0*/call_record.json` and their `cli_stdout.json` |
| the time zone in a recorded usage-limit message | `UTC` | `claude_usage_limit.jsonl`; `data/truth/area_C/L2/gen/attempt_03/` (`call_record.json`, `cli_stdout.json`, `response.txt`) |
| the lab's folder of the BIM corpus (`scenes/bim.py`'s `LAB`) | `/path/to/bim_usd_poc` | `framework/eval/src/mapnav_eval/scenes/bim.py` |

Nothing names the bytes of the changed records. The map-generation records keep the random names of their scratch
folders under `/tmp`, since each record pins the prompt that names them by its sha256. The cost figures of the
recorded answers are kept: a test checks the price table against one of them.

## The two plan files

Both plan files are among the changed files. Each public copy differs from its frozen original only by these
replacements.

| file | sha256 of the frozen original (kept by the authors; the paper cites it) | sha256 of this public copy |
|---|---|---|
| `analysis/clean_round/driver_plan.json` | `36f58a7561ae13d1ca5ef05d5fe4779853b1c71002a74aab3ad71a60cdeafe60` | `0661e157483f3f3600f6a65e64dd2855432200c4808dabf14669b6ceb5d22b31` |
| `scripts/clean_round_plan.json` | `99f1c388a43b4c141c41cac42cbd53260310585969ba076a35e51598db26e619` | `49795b52184808d2b2863a338141feed4a0bd5d621bfe1a8ecd0784c4a27302d` |

The analysis reads a results file only when its plan sha256 is that of the `driver_plan.json` beside it, so the
public code verifies this public copy's own sha256 (`tests/test_clean_round_analysis.py` pins it and states the
frozen original's beside it). The evaluation's run records name the frozen original: they follow with the paper,
and to read them the frozen original is put in this copy's place.

## Other changes for publication

- **No results before the paper.** The development documents that held results of earlier rounds, of pilot runs or of
  an offline screening are not part of this release (below); every rule of the plan is unchanged.
- **No walking-policy checkpoint.** The Go2 walking policy the Isaac Sim walks were measured with (`model_2298.pt`)
  is not part of this release: `data/assets/policies/` is left out, the checkpoint and its two settings files. What
  needs it says so in one sentence (`mapnav_eval.paths.POLICY_NOT_IN_RELEASE`), and the two tests that need it skip
  with that sentence (`data/assets/README.md`).
- **The area C map approval.** `data/truth/area_C/maps_approval.json` keeps its decisions, levels and dates; a link to
  a private review page and the words of a working session are replaced by plain words (the approval was decided after a
  review and recorded in the file).
- **Method code hashes.** These changes touch `framework/eval/src` (23 of its files differ from the freeze), so every
  method's `code_sha256` differs from the freeze's; the README lists both.

## Tests changed for this release

59 test files of the development repository are not part of this release (its freeze holds 395 test and conftest
files; this tree holds 336, all of them from the freeze):

- 21 need the BIM world-ladder corpus (`data/bim/`): the 20 `test_bim_*.py` of `framework/eval/tests/` and
  `framework/runner/tests/`, and `tests/test_bim_pin_keys.py`;
- 12 need the omitted `mapgpt` baseline: its 9 files in `harnesses/baselines/mapgpt/tests/`,
  `tests/test_workspace.py`, `tests/test_reference_python.py` and `tests/test_harness_conformance.py`;
- 7 need the omitted area N02 or other omitted data: `framework/runner/tests/test_drawn_text.py`,
  `framework/runner/tests/test_episode_draw.py`, `tests/test_clean_round_pictures.py`, `tests/test_data_pins.py`,
  `tests/test_leak_number_rules.py`, `tests/test_n02_marks_of_record.py` and `tests/test_remote_tools.py`;
- 4 test internal scripts that are not part of this release: `tests/test_perception_parity.py`,
  `tests/test_stage2_attribution.py`, `tests/test_stage2_offline_probe.py` and
  `tests/test_stage2_offline_probe_runner.py`;
- 6 test development documents that are not part of this release (below): `tests/test_docs.py`,
  `tests/test_runs_doc.py`, `tests/test_owner_approvals.py`, `tests/test_retired_names.py`,
  `tests/test_ci_workflows.py` and `harnesses/ours/mip_nav/tests/test_map_list.py`;
- 1 reads the development repository's `experiments/` folder: `tests/test_stage_smoke.py`;
- 8 test files of code that is in this tree were also left out when the export was made: `tests/test_cr_stop_race.py`,
  `framework/toolkit/tests/test_approach_reaim.py`, `framework/toolkit/tests/test_working_map_now.py`,
  `framework/toolkit/tests/test_working_map_text.py`, `tests/test_perception_pins.py`, `tests/test_run_suites.py`,
  `tests/test_setup_script.py` and `tests/test_suites_layout.py`.

No test of the tree is skipped for these changes. Two new tests skip without the walking
policy, with its sentence: `framework/eval/tests/test_paths.py::test_the_policy_defaults_to_the_repository_s_copy`
and `framework/runner/tests/test_robots.py::test_a_go2_run_expects_the_policy_file_its_records_were_measured_with`.
Adapted:

- `framework/eval/tests/test_paths.py::test_no_machine_defaults` checks the case with no policy file.
- `framework/runner/tests/test_robots.py`: the one assertion on the repository's policy file moved into the new test
  above.
- `tests/test_clean_round_analysis.py` pins this copy's plan sha256 and checks that this file states both plan
  checksums (above).
- `framework/eval/tests/test_run_config.py::test_the_cap_values_are_the_owner_decision_o42` and
  `framework/eval/tests/test_score.py::test_the_zone_scales_are_the_owners_and_the_docs_cite_them` no longer read the
  development documents that are not part of this release; their checks of the code are unchanged.
- `tests/test_robot_paths.py::test_every_cited_repository_path_exists` excuses the one path the Go2 card (unchanged)
  cites from the walking policy's folder.
- The tests and fixtures in the table "Identifiers in test data and records" hold the made-up values; what they check
  is unchanged. `framework/eval/tests/test_metrics.py` and `framework/agent/tests/test_working_map_loop.py`: a
  docstring and a comment no longer give counts of earlier development runs.
- Four test docstrings name "the owner" instead of initials with quoted words; test files with a placeholder are in
  the table above.

## Development documents that are not part of this release

Package-level developer documentation is not part of this first release and follows with the paper. Each package
README below is a placeholder that says so:

- `analysis/clean_round/README.md`
- `data/robots/README.md`
- `data/truth/area_C/gt_graph/README.md`
- `framework/agent/README.md`
- `framework/eval/README.md`
- `framework/eval/src/mapnav_eval/probes/README.md`
- `framework/eval/src/mapnav_eval/remote/README.md`
- `framework/mapladder/README.md`
- `framework/mapladder/engine/README.md`
- `framework/mapladder/tools/export_isaac/README.md`
- `framework/runner/README.md`
- `framework/toolkit/README.md`
- `harnesses/ours/mip_nav/README.md`
- `harnesses/reference/README.md`
- `harnesses/reference/ideal_reader/README.md`
- `harnesses/reference/oracle_route/README.md`
- `harnesses/reference/random_walk/README.md`
- `harnesses/skills/README.md`

These development documents of the private repository are left out:

- `START_HERE.md`
- `CONTRIBUTING.md`
- `docs/STANDARD.md`
- `docs/KNOWN_GAPS.md`
- `docs/CLEAN_ROUND_TRIP_SET.md`
- `docs/RUNS.md`
- `data/truth/area_C/gt_graph/area_notes.md`
- `data/truth/area_C/gt_graph/q3_destination_reachability.md`
- `framework/mapladder/docs/AUDIT_2026-10-24.md`
- `framework/toolkit/ROBOT_CARDS.md`
- `harnesses/reference/random_walk/CHANGELOG.md`
- `scripts/clean_round_README.md`

Texts in this tree also name documents and folders the tree does not hold: `MAINTAINING.md`, `docs/DECISIONS.md`,
`docs/RESULTS.md`, `docs/RULES_INDEX.md`, `docs/architecture/seams.md`, `docs/architecture/sandbox.md`,
`experiments/`, `reports/`, the packages' `CHANGELOG.md` files, the MapLadder kit's `PROMPT.md`, `HANDBACK.md` and
`STATUS.md` (so `framework/mapladder/launch.sh` does not run in this release), and `code_identity.py`. Code comments, tests and the plan files still name them; those mentions are
historical. `analysis/clean_round/cr_tables.py` cites sections of the analysis README (known gaps and others); that README follows with the paper.

Comments in the code and tests are kept as they were written during development. They name roles of the development
process (the owner, the coordinator, the lead of the repair, reviewers, numbered notes and decisions) and AI assistants
that worked on the code, and they point to internal notes, branches and earlier history that are not part of this
release. Counts from earlier development runs, in comments and in the planning inputs of the analysis, are not results
of this work; those runs are not released. An edited version of the comments follows with the paper. `framework/agent/TOOLS.md`, generated from the code, and data records such as the robot cards carry the same wording, and in places the authors' initials.
