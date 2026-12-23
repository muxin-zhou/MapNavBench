#!/usr/bin/env bash
# Build the simulator server's Python environment: Isaac Sim 5.1 on Python 3.11, from NVIDIA's package index.
#
#     framework/eval/envs/setup_isaac.sh ENV_DIR          (PYTHON=python3.11 by default)
#
# About 17 GB. Then name ENV_DIR/bin/python as "isaac_python" in the machine profile (./mapnav machine). Running the
# Isaac backend accepts NVIDIA's Omniverse License Agreement (mapnav_eval sets OMNI_KIT_ACCEPT_EULA=YES): read it first.
# The first start compiles the area's materials (about 2.5 min); later starts take 25-45 s.
set -euo pipefail
ENV="${1:?usage: setup_isaac.sh ENV_DIR}"
PY="${PYTHON:-python3.11}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
command -v "$PY" >/dev/null || { echo "setup_isaac: $PY not found" >&2; exit 2; }
"$PY" -c 'import sys; assert sys.version_info[:2] == (3, 11), sys.version' \
  || { echo "setup_isaac: Isaac Sim 5.1 needs Python 3.11 (set PYTHON)" >&2; exit 2; }
"$PY" -m venv "$ENV"
"$ENV/bin/python" -m pip install -q --upgrade pip
"$ENV/bin/python" -m pip install -r "$HERE/isaac-requirements.txt"
"$ENV/bin/python" -m pip show isaacsim torch | grep -E "^(Name|Version):"
echo "setup_isaac: put \"isaac_python\": \"$ENV/bin/python\" in the machine profile"
