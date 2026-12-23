#!/usr/bin/env bash
# mip_nav's own machine setup: MIP's interpreter, the one mip_nav's trips start (trip.mip_python: $MAPNAV_MIP_PYTHON,
# else trip.DEFAULT_PYTHON), as README.md "Interpreter" says. scripts/setup.sh runs it, as it runs the setup.sh of every
# workspace member that ships one, with UV (uv's path, or empty), MAPNAV_PYTHON (the runner's venv Python) and
# METHOD_VENV (the checkout's method environment) set.
#
# It changes an existing environment only when it is MIP's own: its real path is the default path's real path
# (trip.DEFAULT_PYTHON's venv), or it holds the marker file $MARKER that this script wrote when it built it, which
# records the venv's real path and is taken only while that still matches (a marker copied into another venv is not).
# It never changes, nor builds at, the runner's venv (the folder of $MAPNAV_PYTHON, and that Python's sys.prefix) or
# the checkout's method environment ($METHOD_VENV, which scripts/setup.sh passes, and <repo>/.venv-method), marker or
# not: refused, nothing changed (exit 2), since MIP's exact pins would defeat their lock. Any other existing venv (a
# MIP environment of the user's own elsewhere) is reported and left as it is; build one with this script at a path of
# its own instead.
#
# The path must be absolute, end in /bin/python or /bin/python3* and hold no . or .. component, else it says so and
# changes nothing (exit 2). Missing: built with uv (`uv venv --python 3.10`, the marker, then MIP's requirements without
# their `-e` lines), but never at a folder that exists and is not empty (exit 2, naming it); a folder with pyvenv.cfg
# and no bin/python (a build that stopped early) or with a bin/python that is a link leading nowhere (its base Python
# is gone) is named with the fix, never built over (exit 2). MIP's own and there: completed, never rebuilt: `uv pip
# install` of the same requirements (with overrides.txt) adds what is missing and moves a package whose pin changed, so an interpreter whose
# install stopped part way (a network drop) is repaired by the next run, one on an older pin is brought to it, and a
# complete one is audited and left as it is. A path that is not in a
# virtual environment (no pyvenv.cfg beside its bin/) is never touched. Without uv it says so and builds nothing
# (mip_nav's trips and tests then fail naming this fix).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REQUIREMENTS="$HERE/src/mip_nav/mip_code/requirements.txt"
OVERRIDES="$HERE/overrides.txt"             # mip_nav's departures from MIP's pins (the Agent SDK's)
MARKER=".mapnav-mip-setup"                 # written in a venv this script built: it may complete it
PY="${MAPNAV_PYTHON:-python3}"
UV="${UV-$(command -v uv || true)}"
PATHS=$("$PY" -c 'import os, sys; from mip_nav import trip; e = os.path.expanduser
print(e(os.environ.get(trip.PYTHON_ENV) or trip.DEFAULT_PYTHON)); print(e(trip.DEFAULT_PYTHON))
print(os.path.realpath(sys.prefix))')
MIP_PYTHON=$(printf '%s\n' "$PATHS" | sed -n 1p)
DEFAULT_PYTHON=$(printf '%s\n' "$PATHS" | sed -n 2p)
RUNNER_PREFIX=$(printf '%s\n' "$PATHS" | sed -n 3p)
case "$MIP_PYTHON" in
  */./* | */../*) SHAPE=bad;;
  /*/bin/python | /*/bin/python3*) SHAPE=ok;;
  *) SHAPE=bad;;
esac
if [ "$SHAPE" != ok ]; then
  echo "mip_nav setup: MIP's interpreter $MIP_PYTHON (\$MAPNAV_MIP_PYTHON) is not an absolute path ending in" \
    "/bin/python or /bin/python3* without a . or .. component; nothing changed: name the venv's bin/python, or unset" \
    "it for the default $DEFAULT_PYTHON" >&2
  exit 2
fi
MIP_VENV="$(dirname "$(dirname "$MIP_PYTHON")")"
REAL_VENV="$(realpath -m "$MIP_VENV")"
# the environments a member's setup never changes: the runner's and the checkout's method environment
REPO="$(cd "$HERE/../../.." && pwd)"
case "$PY" in */*) RUNNER_VENV="$(realpath -m "$(dirname "$(dirname "$PY")")")";; *) RUNNER_VENV="$RUNNER_PREFIX";; esac
for kept in "runner's venv:$RUNNER_VENV" "runner's venv:$RUNNER_PREFIX" \
            "method environment:$(realpath -m "${METHOD_VENV:-$REPO/.venv-method}")" \
            "method environment:$(realpath -m "$REPO/.venv-method")"; do
  if [ "$REAL_VENV" = "${kept#*:}" ]; then
    echo "mip_nav setup: $MIP_VENV is the ${kept%%:*} (${kept#*:}); refused, nothing changed: MIP's pins would" \
      "defeat its lock. Unset MAPNAV_MIP_PYTHON for the default $DEFAULT_PYTHON, or name a path of its own" >&2
    exit 2
  fi
done
if [ -e "$MIP_PYTHON" ] && [ ! -f "$MIP_VENV/pyvenv.cfg" ]; then
  echo "mip_nav setup: MIP's interpreter $MIP_PYTHON is not in a virtual environment; left as it is"
  exit 0
fi
if [ -e "$MIP_PYTHON" ] && [ "$REAL_VENV" != "$(realpath -m "$(dirname "$(dirname "$DEFAULT_PYTHON")")")" ]; then
  recorded=""
  [ -f "$MIP_VENV/$MARKER" ] && recorded="$(head -n 1 "$MIP_VENV/$MARKER")"
  if [ "$recorded" != "$REAL_VENV" ]; then
    if [ -f "$MIP_VENV/$MARKER" ]; then
      why="its $MARKER records $recorded, not this venv (a marker copied from another)"
    else
      why="no $MARKER in it"
    fi
    echo "mip_nav setup: $MIP_VENV is a virtual environment this script did not build ($why); left as it is:" \
      "MIP's pins would change it. To have setup build MIP's interpreter, unset MAPNAV_MIP_PYTHON for the default" \
      "$DEFAULT_PYTHON, or name a path of its own that does not exist yet"
    exit 0
  fi
fi
if [ -L "$MIP_PYTHON" ] && [ ! -e "$MIP_PYTHON" ]; then
  echo "mip_nav setup: $MIP_VENV: its bin/$(basename "$MIP_PYTHON") is a link that leads nowhere (its base Python is" \
    "gone); nothing changed: remove that folder (rm -r $MIP_VENV) and run scripts/setup.sh again" >&2
  exit 2
fi
if [ ! -e "$MIP_PYTHON" ] && [ -f "$MIP_VENV/pyvenv.cfg" ]; then
  echo "mip_nav setup: $MIP_VENV holds pyvenv.cfg and no $(basename "$MIP_PYTHON") (a build that stopped early);" \
    "nothing changed: remove that folder (rm -r $MIP_VENV) and run scripts/setup.sh again" >&2
  exit 2
fi
if [ ! -e "$MIP_PYTHON" ] && [ -d "$MIP_VENV" ] && [ -n "$(ls -A "$MIP_VENV")" ]; then
  echo "mip_nav setup: $MIP_VENV exists, is not empty and is no virtual environment; nothing built there: name" \
    "another path in MAPNAV_MIP_PYTHON, or unset it for the default $DEFAULT_PYTHON" >&2
  exit 2
fi
if [ -z "$UV" ]; then
  [ -x "$MIP_PYTHON" ] || echo "mip_nav setup: MIP's interpreter $MIP_PYTHON is missing and building it needs uv;" \
    "mip_nav's trips and tests need it" >&2
  exit 0
fi
if [ ! -e "$MIP_PYTHON" ]; then
  echo "mip_nav setup: building MIP's interpreter $MIP_VENV"
  "$UV" venv --python 3.10 "$MIP_VENV"
  printf '%s\n%s\n' "$(realpath "$MIP_VENV")" \
    "(the venv's real path) built by harnesses/ours/mip_nav/setup.sh: MIP's interpreter, which that script completes" \
    > "$MIP_VENV/$MARKER"
fi
# adds what is missing and moves a package whose exact pin changed (the Agent SDK's, round 2, overridden by
# overrides.txt over MIP's own requirements.txt); on an interpreter that already holds every pin it checks the
# requirements and changes nothing
grep -vE '^-e |^#' "$REQUIREMENTS" | "$UV" pip install --python "$MIP_PYTHON" --overrides "$OVERRIDES" -r -
echo "mip_nav setup: MIP's interpreter $MIP_PYTHON ready"
