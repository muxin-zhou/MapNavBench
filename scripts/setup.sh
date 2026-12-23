#!/usr/bin/env bash
# Set up a machine from a fresh clone, in one command:
#   1. ONE venv for the runner and the suites: every package of the uv workspace (the root pyproject.toml's members:
#      the toolkit, the agent core, mapnav_eval, the runner and the active harnesses), each installed editable from
#      this checkout, at the versions uv.lock pins, plus the suites' own tools (the root's dev group);
#   2. the METHOD environment <repo>/.venv-method: the lock's third-party packages and no workspace member (no
#      mapnav_*, no harness). A run's method runs there by default (mapnav_runner.machine.default_method_python), so
#      its process imports the framework only through the PYTHONPATH the runner gives it (spawn.method_path); a run
#      whose method interpreter finds the runner, an evaluator module or another harness is refused METHOD_PATH_LEAK
#      (comparison) or warned (diagnostic). The dev group stays out of it: no method imports pytest, matplotlib,
#      PyYAML or usd-core;
#   3. each workspace member's own machine setup: the member folder's setup.sh, when it ships one, run with UV (uv's
#      path, or empty), MAPNAV_PYTHON (the first venv's Python) and METHOD_VENV (the second venv); one that fails stops
#      setup, naming it, with its exit status. A member's setup changes only an environment of its own, never the two
#      above (it refuses them by their real paths, marker or not). mip_nav's builds MIP's interpreter
#      (~/.local/share/mapnav/mip; its trips and offline tests need it) when it is missing and uv is there, completes
#      one whose install stopped part way, brings one on an older pin to mip_nav's pins (overrides.txt: the Agent
#      SDK's), and leaves a complete one on the pins as it is; an existing venv it did not build is
#      reported and left as it is.
#
#     scripts/setup.sh [VENV_DIR]          default: <repo>/.venv
#
# The reference interpreter is the Python minor version <repo>/.python-version names (3.13): every pin under data/
# and every recorded suite run was made on it, and .github/workflows/offline.yml names the same one. With uv (on PATH,
# or ~/.local/bin/uv; no root needed: https://docs.astral.sh/uv/) it runs `uv sync --all-packages --locked` (and, for
# .venv-method, `--no-install-workspace --no-dev`) with no --python, so uv builds both venvs on the interpreter
# .python-version names (it downloads one when the machine has none) and both are exactly uv.lock; PYTHON=... in the
# environment overrides that (passed as --python), as does UV_PYTHON (uv reads it first), and setup then says which
# Python it built and whether that is the reference minor version. An override changes the numeric stack too: uv.lock
# resolves numpy, scipy and networkx (below 3.11 also shapely and usd-core) to other versions per Python minor, so
# files derived off the reference may not reproduce their pins. Setup's first lines (the version check, the member
# list) need a system python3 of 3.10 or newer even when uv downloads the reference. Without uv it falls back to pip on $PYTHON (default python3; 3.10 or newer) and says which version that
# is: configs/requirements/requirements.txt (minimum versions, Pillow pinned) and every member editable in the first,
# the same requirements and no member in .venv-method; those venvs are not the locked ones, a member's setup that
# needs uv says so (MIP's interpreter is not built), and ./mapnav doctor says what each holds.
#
# ./mapnav uses $MAPNAV_PYTHON, else <repo>/.venv/bin/python, else python3. Ubuntu 22.04 needs: python3 python3-venv
# git, and zstd for a building-floor area's install and its tests. No model, GPU or simulator is needed for the
# offline tests (they need MIP's interpreter and zstd). A harness that runs the local perception models in full runs
# also needs configs/requirements/requirements-perception.txt in its method Python.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${1:-$ROOT/.venv}"
METHOD_VENV="$ROOT/.venv-method"           # mapnav_runner.machine.METHOD_VENV
PY="${PYTHON:-python3}"
command -v "$PY" >/dev/null || { echo "setup: $PY not found (Ubuntu: sudo apt install python3 python3-venv)" >&2; exit 2; }
"$PY" -c 'import sys; assert sys.version_info >= (3, 10), sys.version' \
  || { echo "setup: Python 3.10 or newer is required" >&2; exit 2; }
# the workspace's member folders (the root pyproject.toml's [tool.uv.workspace] members), relative to ROOT, one per
# line: a glob member (uv's "harnesses/*") is expanded here against ROOT to the folders it matches; either TOML quote
# style is read; a member that names no folder (or a glob that matches none), a members list that names none, and a
# workspace table with an exclude key (which this does not read) stop setup with the reason, before any sync
MEMBER_LINES=$("$PY" - "$ROOT" <<'PY'
import re, sys
from pathlib import Path
root = Path(sys.argv[1])
text = (root / "pyproject.toml").read_text()
table = re.search(r"^\[tool\.uv\.workspace\][ \t]*$(.*?)(?=^\[|\Z)", text, re.S | re.M)
if table is None:
    sys.exit(f"setup: {root / 'pyproject.toml'} has no [tool.uv.workspace] table")
if re.search(r"^\s*exclude\s*=", table.group(1), re.M):
    sys.exit(f"setup: {root / 'pyproject.toml'}'s [tool.uv.workspace] has an exclude key, which setup does not read "
             "(it would run an excluded folder's setup.sh): list the members without it")
block = re.search(r"^\s*members\s*=\s*\[(.*?)\]", table.group(1), re.S | re.M)
members = [a or b for a, b in re.findall(r'"([^"]*)"|\'([^\']*)\'', block.group(1) if block else "")]
if not members or not all(members):
    sys.exit(f"setup: {root / 'pyproject.toml'}'s [tool.uv.workspace] members name no member"
             + ("" if block else " (no members list)"))
for member in members:
    if any(c in member for c in "*?["):
        found = sorted(p.relative_to(root).as_posix() for p in root.glob(member) if p.is_dir())
        if not found:
            sys.exit(f"setup: workspace member {member!r} (pyproject.toml) matches no folder under {root}")
        print("\n".join(found))
    elif (root / member).is_dir():
        print(member)
    else:
        sys.exit(f"setup: workspace member {member!r} (pyproject.toml) names no folder: {root / member} is not one")
PY
)
MEMBERS=()
while IFS= read -r member; do [ -n "$member" ] && MEMBERS+=("$member"); done <<< "$MEMBER_LINES"
UV=$(command -v uv || true)
[ -z "$UV" ] && [ -x "$HOME/.local/bin/uv" ] && UV="$HOME/.local/bin/uv"
# the reference interpreter (.python-version's first line that is not a comment, as uv reads it; mapnav_runner.doctor
# reads the same file): uv builds on it unless an explicit PYTHON names another (passed on as --python) or UV_PYTHON
# does (uv reads it before .python-version); either is said, with the version built
REF_PY=$( (grep -v '^[[:space:]]*#' "$ROOT/.python-version" 2>/dev/null || true) | grep -m1 . | tr -d '[:space:]' \
  || true)
UV_PY=()
OVERRIDE=""
if [ -n "${PYTHON:-}" ]; then
  UV_PY=(--python "$PYTHON")
  OVERRIDE="PYTHON=$PYTHON"
elif [ -n "${UV_PYTHON:-}" ]; then
  OVERRIDE="UV_PYTHON=$UV_PYTHON"
fi
py_version() { "$1" -c 'import sys; print("%d.%d.%d" % sys.version_info[:3])' 2>/dev/null || echo "unknown"; }
if [ -n "$UV" ]; then
  UV_PROJECT_ENVIRONMENT="$VENV" "$UV" sync --project "$ROOT" --all-packages --locked ${UV_PY[@]+"${UV_PY[@]}"}
  UV_PROJECT_ENVIRONMENT="$METHOD_VENV" "$UV" sync --project "$ROOT" --all-packages --locked --no-install-workspace \
    --no-dev ${UV_PY[@]+"${UV_PY[@]}"}
  if [ -n "$OVERRIDE" ]; then
    BUILT=$(py_version "$VENV/bin/python")
    case "$BUILT" in
      "${REF_PY:-?}".*) SAID="the reference minor version";;
      *) SAID="not the reference environment: the lock gives another minor version other numerics (numpy, scipy,"
         SAID="$SAID networkx), so derived files may not reproduce their pins";;
    esac
    echo "setup: $OVERRIDE overrides the reference interpreter (Python ${REF_PY:-?}, .python-version): built on" \
      "Python $BUILT, $SAID" >&2
  fi
else
  echo "setup: uv not found; installing with pip (not the locked environment)" >&2
  echo "setup: pip uses $PY, Python $(py_version "$PY"); the reference interpreter is Python ${REF_PY:-?}" \
    "(.python-version)" >&2
  "$PY" -m venv "$VENV"
  "$VENV/bin/python" -m pip install -q --upgrade pip
  "$VENV/bin/python" -m pip install -q -r "$ROOT/configs/requirements/requirements.txt"
  editables=()
  for member in "${MEMBERS[@]}"; do editables+=(-e "$ROOT/$member"); done
  "$VENV/bin/python" -m pip install -q "${editables[@]}"
  "$PY" -m venv "$METHOD_VENV"                # the method environment: the requirements, no workspace member
  "$METHOD_VENV/bin/python" -m pip install -q --upgrade pip
  "$METHOD_VENV/bin/python" -m pip install -q -r "$ROOT/configs/requirements/requirements.txt"
fi
# each member's own machine setup (step 3): <member>/setup.sh, for the members of the workspace that ship one; one
# that fails stops setup with its exit status, naming it
for member in "${MEMBERS[@]}"; do
  [ -f "$ROOT/$member/setup.sh" ] || continue
  echo "setup: $member/setup.sh"
  status=0
  UV="$UV" MAPNAV_PYTHON="$VENV/bin/python" METHOD_VENV="$METHOD_VENV" bash "$ROOT/$member/setup.sh" || status=$?
  if [ "$status" -ne 0 ]; then
    echo "setup: $member/setup.sh failed (exit $status)" >&2
    exit "$status"
  fi
done
echo "setup: $VENV and $METHOD_VENV ready. The harness identity, then what this machine still needs (./mapnav doctor, ./mapnav machine):"
"$VENV/bin/python" -c 'from mapnav_eval import provenance as p; import json; print(json.dumps(p.harness_identity(), indent=1))'
MAPNAV_PYTHON="$VENV/bin/python" "$ROOT/mapnav" doctor || true
MAPNAV_PYTHON="$VENV/bin/python" "$ROOT/mapnav" machine
