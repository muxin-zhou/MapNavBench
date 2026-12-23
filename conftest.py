"""The root of the offline tests: one pytest process collects every suite (``scripts/run_suites.sh``, or
``python -B -m pytest`` here; the suites are ``testpaths`` in pyproject.toml).

- The import path: every workspace member's ``src`` and ``framework/plugins`` go first on ``sys.path`` and on
  PYTHONPATH (the commands a test starts), and each must come from this checkout
  (``mapnav_toolkit.testing.checkout``). Each suite's ``tests`` folder goes on ``sys.path`` too, for its helper
  modules (``standin``, ``remote_support``, ...), which pytest's importlib mode does not put there; no two suites hold
  a helper of the same name (root tests/test_suites_layout.py).
- Each test runs from its suite's folder (the parent of its ``tests`` folder), as each suite did in a process of its
  own; the root suite runs from here. Each test, and each test module (its module-scoped fixtures run outside any
  one test), leaves ``sys.path`` as it found it: code under test may put its own folders there, as mip_nav's trip puts
  MIP's (a module fixture of test_codex_seat.py runs a trip, and MIP's ``runner.py`` then made ``runner`` an importable
  name for the rest of the run), and that must not reach another suite's tests.
- Each test leaves the process's machine profile as it found it (``mapnav_runner.areas.use_machine``: a command run
  in this process with ``--machine`` sets it for the process).

A suite still runs alone from its own folder (``cd framework/eval && python -B -m pytest tests``): its conftest puts
the code it tests first."""
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "framework/toolkit/src"))       # the bootstrap below comes from this checkout's toolkit
from mapnav_toolkit.testing.checkout import checkout_first  # noqa: E402

_CONFIG = tomllib.loads((ROOT / "pyproject.toml").read_text())
MEMBERS = _CONFIG["tool"]["uv"]["workspace"]["members"]
SUITES = [Path(p).parent for p in _CONFIG["tool"]["pytest"]["ini_options"]["testpaths"]]   # "." is the root suite

checkout_first(ROOT, [f"{member}/src" for member in MEMBERS] + ["framework/plugins"], subprocesses=True)
for suite in reversed(SUITES):
    if suite != Path("."):
        sys.path.insert(0, str(ROOT / suite / "tests"))


def suite_folder(path: Path) -> Path:
    """The suite folder a test file belongs to: the folder holding the ``tests`` folder above it."""
    for parent in Path(path).resolve().parents:
        if parent.name == "tests":
            return parent.parent
    return ROOT


@pytest.fixture(autouse=True, scope="module")
def module_leaves_the_import_path():
    """``sys.path`` put back as it was after each test module, its module-scoped fixtures included (set up after
    this one, as a root autouse fixture comes first, and torn down before it)."""
    path = list(sys.path)
    yield
    sys.path[:] = path


@pytest.fixture(autouse=True)
def leaves_the_process_s_machine_profile():
    """The machine profile a command sets for its process (``mapnav_runner.areas.use_machine``, by ``__main__``) is
    put back after each test. A test that runs a command in this process with ``--machine`` used to leave its
    profile, a file of its temporary folder, to every later test, and a store test then read that profile: on 18
    Dec 2026 six store tests of tests/test_clean_round_judgment.py failed in a whole run and passed alone."""
    areas = sys.modules.get("mapnav_runner.areas")
    before = getattr(areas, "_MACHINE", None)
    yield
    areas = sys.modules.get("mapnav_runner.areas")
    if areas is not None:
        areas._MACHINE = before


@pytest.fixture(autouse=True)
def in_its_suite_folder(request, monkeypatch):
    """Each test runs from its suite's folder (relative paths in a suite are its folder's), and ``sys.path`` is put
    back as it was after it."""
    monkeypatch.chdir(suite_folder(request.path))
    path = list(sys.path)
    yield
    sys.path[:] = path

# ----- Public-release offline CI skip markers (dynamically gated on omitted components / CLIs) -----
import hashlib as _hashlib
import json as _json
import os as _os
import shutil as _shutil
import subprocess as _subprocess

def _has_pinned_claude_cli() -> bool:
    cli = _shutil.which("claude")
    if not cli:
        return False
    try:
        out = _subprocess.check_output([cli, "--version"], text=True, stderr=_subprocess.DEVNULL, timeout=5)
        return "2.1.339" in out
    except Exception:
        return False

def _area_c_parse_unscrubbed() -> bool:
    rec = ROOT / "data/areas/area_C/L2/prior/parse_record.json"
    if not rec.is_file():
        return False
    sha = _hashlib.sha256(rec.read_bytes()).hexdigest()
    meta = ROOT / "framework/toolkit/src/mapnav_toolkit/map_parses/39b92b935319c19df776059f615a319f6aaabf3cb20a3210c409e65395bbad39/entry.json"
    if not meta.is_file():
        return False
    try:
        return _json.loads(meta.read_text()).get("provenance", {}).get("seeded_from", {}).get("parse_record_sha256") == sha
    except Exception:
        return False

_OMITTED_MAPGPT_TESTS = {
    'framework/agent/tests/test_layering.py': frozenset({
        'test_the_core_imports_no_harness_and_not_the_runner',
        'test_the_scan_catches_a_crossing[from mapgpt import trip\\n]',
    }),
    'framework/eval/tests/test_layering.py': frozenset({
        'test_the_harness_packages_are_found',
    }),
    'framework/runner/tests/test_areas.py': frozenset({
        'test_a_comparison_run_the_scorer_could_not_score_is_refused_before_it_starts',
        'test_a_request_file_may_cover_only_some_of_the_area_s_goals',
        'test_a_run_of_an_episode_without_its_request_sentence_is_refused',
        'test_a_test_areas_episode_runs_only_as_a_comparison_run',
        'test_a_test_areas_inputs_and_runs_stay_outside_every_checkout',
    }),
    'framework/runner/tests/test_config.py': frozenset({
        'test_a_malformed_variant_is_a_one_line_refusal_not_a_traceback',
        'test_a_variant_of_another_harness_or_schema_is_refused',
        'test_a_variant_overriding_what_the_schema_forbids_is_refused',
        'test_an_unknown_config_key_is_refused_by_the_checks_and_the_schema',
        'test_config_sha256_is_the_resolved_values_not_their_spelling',
        'test_roles_and_config_schemas_commands',
        'test_roles_shows_a_variant_and_a_config',
        'test_the_checks_and_the_schema_give_one_verdict_on_a_full_config',
        'test_the_checks_and_the_schema_give_one_verdict_on_a_variant',
        'test_the_roles_table_comes_from_the_contracts_and_the_resolved_configs',
        'test_the_runs_budget_flags_take_an_integral_float_as_the_config_does',
        'test_the_spec_record_leaves_the_resolved_config_to_its_one_home',
    }),
    'framework/runner/tests/test_conformance.py': frozenset({
        'test_a_baseline_without_upstream_a_drifted_schema_and_a_cut_event_line_fails_on_each',
        'test_a_harness_that_drops_its_arrival_event_is_not_conformant',
        'test_a_harness_whose_describe_fails_is_not_conformant_and_gets_every_check',
        'test_a_harness_whose_trip_calls_an_undeclared_role_is_not_conformant',
        'test_a_harness_without_its_hook_fails_on_it_and_still_gets_the_other_checks',
        'test_a_hook_that_imports_its_own_conftest_gets_it_not_the_checkout_s_root_one',
        'test_a_hook_without_trips_or_with_one_kind_of_trip_fails_naming_it',
        'test_a_scaffolded_harness_is_conformant_and_runs_one_free_episode_through_the_runner',
        'test_conformance_in_a_process_leaves_it_as_it_found_it',
    }),
    'framework/runner/tests/test_designs.py': frozenset({
        'test_a_harness_taking_the_robot_card_input_gets_the_told_robot_s_card_and_no_other_does',
        'test_every_decision_role_runs_its_default_or_any_decision_model_a_run_names',
        'test_every_harness_s_report_keeps_a_null_skill_bundle_hash_that_joins_an_older_record_s_row',
        'test_only_a_harness_that_reads_no_map_is_map_free',
        'test_only_the_harnesses_that_read_a_parse_of_the_map_demand_one',
        'test_roles_refuse_what_they_do_not_take',
        'test_the_map_reader_of_a_run_is_the_parse_step_s_reader_none_or_not_written',
        'test_the_reference_bounds_call_no_model',
    }),
    'framework/runner/tests/test_episode.py': frozenset({
        'test_a_body_a_plugin_registers_runs_with_plugin',
        'test_a_comparison_run_on_a_cli_its_profile_does_not_pin_is_refused_by_the_drift',
        'test_a_dry_run_names_the_key_file_of_each_provider_the_run_uses',
        'test_a_dry_run_with_a_method_plugin',
        'test_a_full_run_needs_the_owners_approval',
        'test_a_full_run_without_every_method_input_is_refused',
        'test_a_machine_without_isaac_is_refused',
        'test_a_map_free_declaration_its_roles_contradict_is_refused_before_anything',
        'test_a_method_plugin_is_resolved_with_its_file_and_import_root',
        'test_a_placement_comparison_run_on_a_changed_checkout_is_warned_not_refused',
        'test_a_placement_run_on_another_body',
        'test_a_row_without_a_frozen_length_gets_no_walk_cap_of_the_table',
        'test_a_run_of_an_area_without_success_zones_is_refused_before_it_starts',
        'test_a_start_whose_backend_does_not_report_the_body_is_rejected',
        'test_a_trip_its_area_marks_not_sound_is_never_run',
        'test_an_episode_without_a_row_is_refused_in_its_own_words',
        'test_each_run_gets_its_episodes_walk_cap_and_two_runs_of_one_episode_share_it',
        'test_inputs_the_run_may_not_read_are_refused',
        'test_mapgpt_runs_in_u_with_no_start_check_and_the_same_command_but_the_start_pose',
        'test_only_the_keys_of_the_providers_a_run_uses_are_read',
        'test_requests_that_are_refused',
        'test_spec_defaults_are_explicit',
        'test_the_method_environment',
        'test_the_method_is_never_told_its_walk_cap',
        'test_the_method_is_told_its_area_s_headline_success_radius',
        'test_the_relay_s_socket_goes_to_a_labelled_oracle_row_and_to_no_other_run',
        'test_the_run_config_of_each_setting',
        'test_the_server_inherits_the_runs_gpu_lock',
        'test_what_jev_cannot_run_is_refused_before_anything_starts',
    }),
    'framework/runner/tests/test_launcher.py': frozenset({
        'test_a_plugin_on_the_callers_pythonpath_reaches_the_run',
    }),
    'framework/runner/tests/test_main.py': frozenset({
        'test_a_first_dry_run_builds_the_default_inputs_and_prints_only_its_json',
        'test_a_held_gpu_lock_refuses_a_run_in_one_line_on_stderr',
        'test_a_malformed_run_request_is_refused_in_one_line',
        'test_a_repeat_names_its_run_and_reuses_the_rows_seed',
        'test_an_argument_error_is_refused_in_one_line',
        'test_requests_about_the_inputs_are_refused_in_one_line',
        'test_rerun_of_reaches_the_spec_and_a_folder_that_is_no_run_is_refused',
        'test_the_decision_models_command_lists_the_library_with_its_key_files_and_defaults',
        'test_the_machine_command_checks_only_what_one_harness_needs',
        'test_the_machine_command_names_the_default_decision_providers_keys',
    }),
    'framework/runner/tests/test_map_reading_plan.py': frozenset({
        'test_the_planned_reading_is_the_maps_entry_in_the_cache_and_none_for_a_run_that_reads_none',
    }),
    'framework/runner/tests/test_method_env.py': frozenset({
        'test_control_the_shared_interpreter_finds_the_runner_and_every_other_harness',
    }),
    'framework/runner/tests/test_paths.py': frozenset({
        'test_a_copy_imported_before_the_call_is_refused',
        'test_a_design_brings_its_code',
    }),
    'framework/runner/tests/test_remote_site.py': frozenset({
        'test_a_placement_run_on_the_loopback_site',
        'test_a_run_on_a_site_refuses_what_belongs_to_this_machines_lock',
    }),
    'framework/runner/tests/test_rig.py': frozenset({
        'test_the_plan_checks_the_data_types_a_harness_reads_against_the_rig',
    }),
    'framework/runner/tests/test_run_axes.py': frozenset({
        'test_a_bad_axis_is_refused_in_its_own_words_before_the_run_folder_exists',
        'test_a_run_declaring_no_axis_records_what_a_run_did_before_the_flags',
        'test_a_rung_that_cuts_the_goal_off_is_refused_before_the_run_unless_it_says_so',
        'test_a_told_robot_is_refused_before_anything_starts_where_no_card_would_tell_it',
        'test_a_world_rung_is_refused_on_a_backend_without_world_events_and_a_bad_file_in_the_ladders_words',
        'test_over_a_base_world_it_cannot_see_the_plan_knows_no_l_star_and_refuses_a_comparison',
        'test_over_a_stage_whose_geometry_is_given_the_plan_knows_the_rungs_l_star',
        'test_the_axes_resolve_to_the_body_the_follower_and_the_world_file',
    }),
    'framework/runner/tests/test_sweep.py': frozenset({
        'test_a_ctrl_c_during_the_gpu_wait_leaves_the_run_busy',
        'test_a_done_run_whose_record_is_gone_is_not_taken_as_done',
        'test_a_done_run_whose_record_names_no_run_stops_the_sweep_in_one_line',
        'test_a_full_sweep_of_designs_with_no_model_role_is_free',
        'test_a_held_gpu_lock_stops_the_sweep_with_75_and_resumes',
        'test_a_manifest_of_another_plan_is_refused',
        'test_a_paid_sweep_needs_the_approval_and_no_limit',
        'test_a_plan_whose_runs_would_be_refused_is_refused',
        'test_a_record_that_does_not_join_its_row_keeps_its_own_stop_with_or_without_the_flag',
        'test_a_refused_run_stops_the_sweep',
        'test_a_run_of_another_code_than_its_row_fails_and_stops_the_sweep',
        'test_a_run_that_completed_on_its_caps_or_its_gate_does_not_stop_the_sweep',
        'test_a_run_that_did_not_complete_in_an_earlier_invocation_stops_nothing_on_a_resume',
        'test_a_run_whose_record_does_not_join_its_row_fails_and_stops_the_sweep',
        'test_a_stop_after_a_run_of_unknown_cost_says_the_resume_needs_count_unknown_usd',
        'test_a_sweep_resumed_after_its_runs_counted_the_odometer_is_refused_before_any_run',
        'test_a_sweep_resumed_under_another_cap_table_is_refused_before_any_run',
        'test_a_sweep_resumed_under_another_code_is_refused_before_any_run',
        'test_a_sweep_resumed_under_another_config_is_refused_before_any_run',
        'test_a_sweep_runs_each_run_and_records_it_in_the_manifest',
        'test_a_sweep_stopped_at_a_failed_run_resumes_past_it_and_stops_again_at_a_new_failure',
        'test_an_unknown_cost_stops_a_paid_sweep_unless_counted',
        'test_ctrl_c_leaves_the_manifest_consistent_and_resumable',
        'test_plan_lists_the_runs_and_estimates_from_earlier_runs',
        'test_resume_skips_done_runs_and_retries_failed_only_when_asked',
        'test_the_estimate_counts_only_earlier_runs_of_the_plans_cap_table',
        'test_the_estimate_counts_only_earlier_runs_of_the_plans_config',
        'test_the_money_stop',
        'test_wait_gpu_waits_and_retries_the_run',
        'test_with_retry_failed_a_retried_run_that_fails_again_stops_the_sweep',
        'test_with_stop_on_failed_a_done_run_whose_record_is_gone_is_named_as_failed_before_the_first_run',
        'test_with_stop_on_failed_a_scored_run_that_did_not_complete_stops_the_sweep',
        'test_with_stop_on_failed_the_first_failed_run_stops_the_sweep',
        'test_without_a_limit_a_cost_nothing_tells_holds_nothing',
        'test_without_a_limit_there_is_no_money_stop',
        'test_without_stop_on_failed_a_failed_run_does_not_stop_the_sweep',
        'test_without_stop_on_failed_a_run_that_did_not_complete_does_not_stop_the_sweep',
        'test_without_the_flag_a_resume_says_nothing_new_before_its_runs',
    }),
    'framework/runner/tests/test_tutorial.py': frozenset({
        'test_the_tutorial_runs_as_written',
    }),
    'framework/runner/tests/test_weather_axis.py': frozenset({
        'test_a_run_takes_weather_and_records_the_rung_in_its_spec_and_row_label',
        'test_a_run_without_weather_records_nothing_of_it_and_its_spec_is_the_base_s',
        'test_an_experiment_file_takes_lamp_on_bare_or_quoted_to_the_same_rows_and_rung',
        'test_the_draw_is_one_rule_another_repeat_or_seed_draws_others_and_a_fixed_value_is_taken',
        'test_the_lamp_and_exposure_choices_reach_the_run_its_rung_and_its_row',
        'test_the_rung_is_written_on_the_evaluation_side_only_and_the_method_visible_folder_holds_none_of_it',
        'test_the_whole_sha256_is_compared_a_pin_sharing_its_first_and_last_8_characters_is_refused_in_both_places',
        'test_without_a_catalogue_a_condition_is_unavailable_in_words_that_say_so',
    }),
    'tests/test_harness_versions.py': frozenset({
        'test_every_harness_is_found',
    }),
    'tests/test_method_boundary.py': frozenset({
        'test_the_scan_catches_a_baseline_reading_truth_or_the_evaluation_side',
        "test_the_scan_catches_each_crossing[from mapgpt import trip\\n-another design's package]",
        'test_the_scan_covers_every_design_the_toolkit_and_the_plugins',
    }),
}

_PINNED_CLAUDE_TESTS = {
    'harnesses/ours/mip_nav/tests/test_client_record.py': frozenset({
        'test_a_free_trip_retried_after_a_429_or_a_dropped_connection_stays_pinned',
        'test_a_free_trip_stopped_at_a_cap_of_calls_stays_pinned',
        'test_a_free_trip_whose_first_request_is_refused_529_and_retried_stays_pinned',
        'test_a_last_request_the_trip_s_end_cut_off_may_send_one_turn_no_call_records',
        'test_a_late_turn_no_request_followed_is_allowed_and_no_tools_given_is_a_reason',
        'test_a_record_with_no_pictures_given_says_it_did_not_judge_them_and_is_not_pinned',
        'test_a_reply_holding_redacted_thinking_in_the_api_s_form_is_the_model_s_and_another_form_is_named',
        'test_a_row_of_another_shape_never_raises_and_any_text_off_the_list_unpins',
        'test_a_session_in_the_paid_login_s_forms_is_pinned_and_holds_no_address',
        'test_a_session_whose_rows_carry_request_ids_needs_one_on_every_reply',
        'test_a_session_with_a_stale_digest_and_nothing_else_wrong_is_unpinned_by_the_digest_alone',
        'test_a_turn_of_two_results_is_held_to_the_mark_on_its_second_and_not_on_its_first',
        'test_a_turn_the_call_records_group_otherwise_is_judged_against_the_records_it_spans',
        'test_a_user_row_holding_anything_but_the_opening_or_mip_nav_s_results_unpins',
        'test_control_the_trip_s_own_record_and_a_fresh_one_are_pinned',
        'test_each_case_of_the_fresh_review_is_named',
        'test_the_cli_s_config_folder_is_kept_out_of_its_environment',
        'test_the_cli_s_refusal_of_a_tool_it_does_not_offer_is_its_own_fixed_text_and_the_record_counts_it',
        'test_the_closing_pass_cases_each_unpin_named',
        'test_the_re_checks_nineteen_cases_and_the_control_each_meet_their_rule',
    }),
    'harnesses/ours/mip_nav/tests/test_usage_source.py': frozenset({
        'test_control_with_the_session_file_the_totals_and_the_ledger_are_what_the_endpoint_answered',
    }),
    'harnesses/ours/mip_nav/tests/test_wire.py': frozenset({
        'test_a_door_trip_s_requests_are_mip_nav_s_words_and_its_door_results_fw_32_s',
        'test_a_list_trip_sends_the_list_in_the_map_turn_word_for_word_and_every_other_part_as_the_parse_trip',
        'test_a_sonnet_trip_is_held_to_the_same_closed_list_with_its_own_model_line',
        'test_control_with_the_switch_on_the_cli_tells_the_budget_as_before_the_clean_round',
        'test_every_part_of_every_request_is_mip_nav_s_the_model_s_or_on_the_client_s_closed_list',
        'test_the_capture_is_of_the_pinned_client',
        'test_the_cli_s_own_body_log_is_its_request_object_and_its_checker_finds_no_part_off_the_list',
        'test_the_environment_message_is_the_one_pinned_whole_after_the_opening_and_tells_no_budget',
        'test_the_record_s_judgement_finds_nothing_in_the_list_trip_s_captured_bodies',
        'test_the_record_s_judgement_of_a_request_finds_nothing_in_the_captured_bodies_and_names_a_change',
        'test_the_trip_records_what_its_client_added_judges_it_pinned_and_it_is_what_the_wire_shows',
    }),
    'harnesses/ours/mip_nav/tests/test_wire_graph.py': frozenset({
        'test_a_graph_trip_s_requests_are_mip_nav_s_words_and_the_map_tool_is_offered_as_pinned',
        'test_the_log_replays_to_the_state_the_record_reads_it_and_both_ways_of_saying_where_are_counted',
    }),
    'harnesses/ours/mip_nav/tests/test_wire_working_map.py': frozenset({
        'test_a_working_map_trip_s_requests_are_mip_nav_s_words_and_each_snapshot_is_its_log_replayed',
    }),
}

def pytest_collection_modifyitems(config, items):
    has_mapgpt = (ROOT / "harnesses/baselines/mapgpt").is_dir()
    has_bim = (ROOT / "data/bim/conditions.json").is_file()
    has_mln02 = (ROOT / "data/mapladder/area_mlN02.json").is_file()
    has_closure_n02 = (ROOT / "data/mapladder/closure_trips_mlN02.json").is_file()
    has_all_areas = all(
        (ROOT / f"data/mapladder/area_{a}.json").is_file()
        for a in ("mlBUDAPEST1", "mlD", "mlI13", "mlI24", "mlI35", "mlI36", "mlT1")
    )
    has_office_pin = (ROOT / "framework/eval/src/mapnav_eval/scenes/isaac_envs_pins/office.json").is_file()
    has_solid_trips = (ROOT / "analysis/clean_round/trips_way_through_solid.csv").is_file()
    has_oracle_texts = (ROOT / "data/oracle_texts/start_pictures.json").is_file()
    grscenes_dir = ROOT / "framework/eval/src/mapnav_eval/scenes/grscenes_pins"
    has_all_grscenes = grscenes_dir.is_dir() and len(list(grscenes_dir.glob("*.json"))) >= 5
    vcplus_dir = ROOT / "framework/eval/src/mapnav_eval/scenes/vcplus_pins"
    has_vcplus = vcplus_dir.is_dir() and any(vcplus_dir.glob("*.json"))
    parses_dir = ROOT / "framework/toolkit/src/mapnav_toolkit/map_parses"
    has_full_parses = parses_dir.is_dir() and sum(1 for p in parses_dir.iterdir() if p.is_dir()) >= 130
    has_approved = (ROOT / "experiments/APPROVED").is_file()
    has_shipped_examples = (ROOT / "experiments/examples/option_arms_free.yaml").is_file()
    has_install_redrawn = (ROOT / "scripts/install_redrawn_maps.py").is_file()
    has_stage2_redesign = (ROOT / "scripts/stage2_map_redesign.py").is_file()
    has_followers_records = (ROOT / "framework/eval/records/followers/go2_navverse_tuning_2026-10-18").exists()
    has_remote_examples = (ROOT / "framework/eval/records/remote_sim_2026-10-21/sites").is_dir()
    has_git = (ROOT / ".git").exists()
    has_claude_cli = _shutil.which("claude") is not None
    has_codex_cli = _shutil.which("codex") is not None
    has_pinned_claude = _has_pinned_claude_cli()
    has_unscrubbed_area_c = _area_c_parse_unscrubbed()

    def _add_skip(item, marker_name, reason):
        item.add_marker(getattr(pytest.mark, marker_name))
        item.add_marker(pytest.mark.skip(reason=reason))

    for item in items:
        rel, _, rest = item.nodeid.partition("::")
        func = rest.split("[", 1)[0]

        # 1. Omitted baseline (mapgpt)
        if not has_mapgpt:
            mset = _OMITTED_MAPGPT_TESTS.get(rel)
            if mset and (func in mset or rest in mset):
                _add_skip(item, "needs_omitted_baseline", "needs omitted baseline harnesses/baselines/mapgpt (no upstream license file)")
                continue

        # 2. Missing pinned Claude CLI 2.1.339 / Claude CLI / Codex CLI
        if not has_pinned_claude:
            pset = _PINNED_CLAUDE_TESTS.get(rel)
            if pset and func in pset:
                _add_skip(item, "needs_model_cli", "needs pinned Claude CLI 2.1.339 (wire-capture test)")
                continue
        if not has_claude_cli:
            if (rel == "framework/runner/tests/test_conformance.py" and rest == "test_our_harnesses_are_conformant[mip_nav]") or (
                rel == "framework/runner/tests/test_eval_path.py" and func == "test_a_mip_nav_cpu_trip_on_the_scripted_endpoint_loads_only_the_eval_client"
            ) or (
                rel == "harnesses/ours/mip_nav/tests/test_pictures_check_trip.py" and func == "test_every_picture_a_free_trip_sent_is_verified"
            ):
                _add_skip(item, "needs_model_cli", "needs claude CLI configured in machine profile or PATH")
                continue
        if not has_codex_cli and rel == "harnesses/ours/mip_nav/tests/test_trip_offline.py" and rest == "test_a_trip_killed_with_no_chance_to_stop_takes_its_session_with_it[codex]":
            _add_skip(item, "needs_model_cli", "needs codex CLI on PATH")
            continue

        # 3. Git checkout metadata (.git)
        if not has_git and rel == "framework/eval/tests/test_spawn_precheck.py" and func == "test_precheck_cli_writes_the_pass_fail_list":
            _add_skip(item, "needs_git_checkout", "asserts git commit metadata absent in unpacked archive without .git")
            continue

        # 4. Omitted data, scenes, corpus, records, scripts, and scrubbed area_C hashes
        if not has_bim:
            if rel in (
                "framework/eval/tests/test_weather.py",
                "framework/eval/tests/test_world_barriers.py",
                "framework/eval/tests/test_world_doors.py",
                "framework/runner/tests/test_world_doors_plan.py",
                "framework/runner/tests/test_scenes_cli.py",
            ) or (
                rel == "framework/runner/tests/test_weather_axis.py" and func in (
                    "test_the_repository_pins_the_released_catalogue",
                    "test_a_comparison_takes_weather_only_from_a_catalogue_the_repository_pins_and_a_diagnostic_any",
                )
            ) or (
                rel == "framework/runner/tests/test_areas.py" and func == "test_an_area_with_no_level_parsed_builds_its_maps_alone_only_for_a_family_whose_maps_are_not_parsed"
            ):
                _add_skip(item, "needs_held_out_data", "needs omitted data/bim/ world-ladder corpus")
                continue

        if not has_office_pin and rel == "framework/eval/tests/test_isaac_envs.py" and func in (
            "test_the_pinned_office_names_every_file_by_sha256_with_its_role_and_the_servers_own_checksum",
            "test_the_offices_openings_are_its_47_doors_whole_and_its_floating_cup_with_the_rule_and_its_source",
            "test_without_its_data_the_scene_is_listed_missing_and_every_request_says_what_to_set",
            "test_a_scenes_render_settings_go_to_its_manifest_and_are_an_input_of_its_layer",
            "test_the_offices_stage_identity_stays_its_layer_alone",
            "test_the_pins_ship_with_a_non_editable_install",
        ):
            _add_skip(item, "needs_held_out_data", "needs omitted mlN02 NVIDIA Office pin/openings (not part of this release)")
            continue

        if not has_all_grscenes and rel == "framework/eval/tests/test_grscenes.py" and func in (
            "test_the_pinned_h2_scene_names_every_input_by_sha256_at_the_revision",
            "test_the_pinned_hospital_names_every_released_input_and_what_the_release_does_not_hold",
            "test_without_its_data_the_scene_is_listed_missing_and_every_request_says_what_to_set",
            "test_the_hospitals_stage_identity_stays_its_layer_alone",
            "test_the_phase1_homes_pin_their_published_stage_and_every_listed_file_the_release_holds",
        ):
            _add_skip(item, "needs_held_out_data", "needs held-out GRScenes-100 scene pins")
            continue

        if not has_vcplus and rel == "framework/eval/tests/test_vcplus.py" and func in (
            "test_budapest_1s_stage_identity_is_its_layer_alone",
            "test_the_pinned_budapest_scene_names_every_input_by_sha256",
            "test_without_its_inputs_the_scene_is_listed_missing_and_every_request_says_what_to_set",
        ):
            _add_skip(item, "needs_held_out_data", "needs held-out vcplus_pins/BUDAPEST_1.json")
            continue

        if not has_followers_records and rel == "framework/eval/tests/test_followers_registry.py" and func == "test_the_cited_tuning_record_is_kept":
            _add_skip(item, "needs_held_out_data", "needs omitted framework/eval/records/followers/")
            continue

        if not has_remote_examples and rel == "framework/eval/tests/test_remote_site.py" and func == "test_the_shipped_template_and_examples_are_valid_sites":
            _add_skip(item, "needs_held_out_data", "needs omitted lab site examples in framework/eval/records/")
            continue

        if not has_approved and rel == "framework/runner/tests/test_experiment.py" and func in (
            "test_the_shipped_approvals_approve_nothing_yet",
            "test_the_shipped_examples_load_and_plan",
        ):
            _add_skip(item, "needs_held_out_data", "needs omitted experiments/ directory")
            continue

        if not has_shipped_examples and rel == "framework/runner/tests/test_experiment_options.py" and func == "test_the_shipped_options_example_plans_its_arms_beside_the_main_row_on_a_free_cell":
            _add_skip(item, "needs_held_out_data", "needs omitted experiments/examples/option_arms_free.yaml")
            continue

        if not has_install_redrawn and rel == "framework/runner/tests/test_install_redrawn_maps.py":
            _add_skip(item, "needs_held_out_data", "needs omitted scripts/install_redrawn_maps.py")
            continue

        if not has_stage2_redesign and rel == "framework/toolkit/tests/test_map_redesign.py" and func == "test_cli_writes_reviewable_bundle_and_refuses_instead_of_guessing":
            _add_skip(item, "needs_held_out_data", "needs omitted scripts/stage2_map_redesign.py")
            continue

        if not has_mln02 and (
            rel == "framework/runner/tests/test_mapladder_silent.py"
            or (rel == "framework/runner/tests/test_map_reading_plan.py" and func == "test_every_committed_area_passes_the_pre_run_rules")
        ):
            _add_skip(item, "needs_held_out_data", "needs omitted mlN02 manifest (not part of this release)")
            continue

        if not has_closure_n02 and (
            rel == "framework/runner/tests/test_mapladder_closures.py"
            or (rel == "tests/test_clean_round.py" and func in (
                "test_the_real_plan_holds_every_arm_as_one_line_and_the_choice_is_one_word",
                "test_the_real_plan_runs_each_cell_once_in_complete_blocks_in_the_analysis_order",
                "test_the_real_plan_runs_its_oracle_arms_on_desktop1_alone_and_desktop2_leaves_out_i24",
            ))
        ):
            _add_skip(item, "needs_held_out_data", "needs omitted data/mapladder/closure_trips_mlN02.json (not part of this release)")
            continue

        if not has_all_areas and rel in (
            "framework/runner/tests/test_mapladder_marks.py",
            "framework/runner/tests/test_mapladder_redesign.py",
            "framework/runner/tests/test_phase1_areas.py",
            "framework/runner/tests/test_phase2_areas.py",
            "framework/runner/tests/test_stage1_areas.py",
        ):
            _add_skip(item, "needs_held_out_data", "needs held-out test-area manifests or omitted mlN02")
            continue

        if not has_solid_trips and rel == "tests/test_clean_round_analysis.py" and func in (
            "test_the_command_writes_every_table_with_the_answers_it_was_built_to_give",
            "test_the_blocked_way_arm_s_two_tests_join_the_secondary_family",
            "test_every_told_cell_on_l2_is_used_and_a_plan_with_the_old_list_is_refused",
            "test_the_clean_round_is_read_from_the_results_file_with_its_void_and_lost_cells_first",
            "test_a_model_whose_runs_are_all_missing_never_leaves_the_other_alone_in_a_family",
            "test_both_models_together_use_only_the_trips_with_both_halves_and_each_model_all_of_its_own",
            "test_a_class_d_run_takes_its_trip_out_of_the_cell_line_of_both_models_as_out_of_their_tests",
            "test_a_trip_whose_every_run_is_missing_is_left_out_and_counted_as_failures_in_the_second_table",
            "test_a_blocked_way_record_passes_every_check_a_main_record_passes",
            "test_the_swap_rule_puts_k_in_m3_when_a_model_never_asks_in_its_check_trips",
            "test_every_arm_of_the_driver_s_plan_is_found_and_every_comparison_is_planned_or_says_not",
            "test_the_command_writes_the_within_trip_table_and_its_mirror_beside_the_tests_never_in_them",
            "test_the_main_family_is_also_described_without_w3_s_trips_whose_walk_goes_through_a_solid",
            "test_m1_and_the_path_efficiency_lines_are_described_without_w7_s_trips_apart_from_w3_s",
            "test_the_blocked_way_arm_s_table_comes_from_the_results_file",
            "test_each_blocked_way_cell_runs_twice_its_value_is_the_mean_of_its_counting_runs_and_s_is_printed",
            "test_a_lost_second_run_is_a_failure_in_the_mirror_and_a_second_run_never_started_is_in_neither_table",
            "test_the_round_must_be_over_and_a_counted_run_without_a_record_is_a_missing_run",
            "test_the_clean_round_s_tables_carry_the_three_subsets",
            "test_the_reference_reader_s_walks_stand_beside_b4_in_a_table_of_their_own",
        ):
            _add_skip(item, "needs_held_out_data", "needs omitted analysis/clean_round/trips_way_through_solid.csv (12 held-out trips' metres)")
            continue

        if not has_oracle_texts and rel == "framework/runner/tests/test_start_picture.py" and func == "test_batch_a_s_start_pictures_are_pinned_under_the_owner_s_yes":
            _add_skip(item, "needs_held_out_data", "needs omitted data/oracle_texts/start_pictures.json")
            continue

        if not has_full_parses and (
            (rel == "framework/toolkit/tests/test_working_graph.py" and func in (
                "test_added_ids_skip_every_id_the_seed_holds",
                "test_an_untouched_graph_takes_nothing_out_on_every_cached_reading",
            ))
            or (rel == "framework/toolkit/tests/test_working_map.py" and func in (
                "test_every_cached_reading_builds_a_base",
                "test_the_nearest_node_is_the_harness_s_rule_on_every_cached_reading",
            ))
            or (rel == "harnesses/ours/mip_nav/tests/test_working_map_position.py" and func == "test_the_core_and_the_harness_name_one_nearest_node_on_every_cached_reading")
            or (rel == "harnesses/reference/ideal_reader/tests/test_reader.py" and func == "test_the_rules_read_every_drawn_text_of_the_parse_cache_as_they_read_a_model_s_reading")
            or (rel == "framework/toolkit/tests/test_map_parse.py" and func in (
                "test_an_entry_for_another_map_is_refused",
                "test_the_map_reading_stage_reuses_a_cached_parse_at_no_new_cost_and_refuses_a_miss_offline",
            ))
        ):
            _add_skip(item, "needs_held_out_data", "needs full 130-entry map_parses cache (16 open-area entries shipped)")
            continue

        if not has_unscrubbed_area_c and rel == "framework/toolkit/tests/test_map_parse.py" and func in (
            "test_a_hit_loads_with_no_model_call_and_records_its_provenance",
            "test_the_cache_holds_area_c_s_parses_each_seeded_from_its_record_and_only_parse_call_entries_besides",
        ):
            _add_skip(item, "needs_held_out_data", "area_C prior parse_record.json home/owner paths were scrubbed for release (changes sha256) and L1 parse omitted")
            continue
