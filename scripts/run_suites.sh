#!/usr/bin/env bash
# Run the offline suites of this checkout (START_HERE.md, "Offline tests").
#
#     scripts/run_suites.sh [SUITE ...]       default: every suite; a suite is its folder (e.g. framework/eval) or "root"
#
# A thin wrapper over one pytest process: the suites named (default: every one in pyproject.toml's testpaths) run as
# `python -B -m pytest -q -p no:cacheprovider -c pyproject.toml --rootdir . <their tests folders>` from the root, which
# the root conftest.py sets up (this checkout's code first; each test from its suite's folder). It prints one count
# line for that run, labelled with the suites it ran, and on a failure the name of each test that failed. The Python is $MAPNAV_PYTHON, else the repository's .venv, else
# python3. No model call, no GPU. Exit status 1 when the run failed or a suite named has no tests/ folder.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY=${MAPNAV_PYTHON:-}
if [ -z "$PY" ]; then
  if [ -x "$ROOT/.venv/bin/python" ]; then PY="$ROOT/.venv/bin/python"; else PY=python3; fi
fi
export PYTHONDONTWRITEBYTECODE=1
SUITES=(framework/toolkit framework/agent harnesses/ours/mip_nav harnesses/reference/oracle_route
        harnesses/reference/random_walk harnesses/reference/ideal_reader framework/eval
        framework/runner framework/plugins root)
[ $# -gt 0 ] && SUITES=("$@")

status=0
one=() paths=()
for suite in "${SUITES[@]}"; do
  if [ "$suite" = root ]; then rel=tests; else rel=$suite/tests; fi
  if [ ! -d "$ROOT/$rel" ]; then echo "$suite: no tests/ folder"; status=1; continue; fi
  one+=("$suite"); paths+=("$rel")
done

# Two checkouts may run at once: mip_nav's real-CLI trips claim MIP's endpoint ports only while an endpoint starts
# (mip_nav.trip.EndpointStart), find their leftover processes by a marker of their own and keep the scripted endpoint's
# requests in their own folder (harnesses/ours/mip_nav/tests/test_endpoint_start.py), so no run holds a machine lock.
if [ ${#one[@]} -gt 0 ]; then
  out=$(cd "$ROOT" && env -u PYTHONPATH "$PY" -B -m pytest -q -p no:cacheprovider \
        -c "$ROOT/pyproject.toml" --rootdir "$ROOT" "${paths[@]}" 2>&1); rc=$?
  # pytest's own exit status decides (0: every test passed); the last line is only shown, never parsed, so an unusual
  # last line (a missing pytest, a crash before collection) cannot pass for a green run.
  line=$(printf '%s\n' "$out" | tail -n 1)
  if [ "$rc" -ne 0 ]; then
    status=1; echo "${one[*]}: FAILED (pytest exit $rc): $line"
    # the tests that failed, by name (pytest's short summary: one "FAILED <id>" or "ERROR <id>" line each)
    printf '%s\n' "$out" | grep -E '^(FAILED|ERROR) ' | sed 's/^/  /'
  else echo "${one[*]}: $line"; fi
fi
exit $status
