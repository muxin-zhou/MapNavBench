#!/bin/sh
# Build the Nav2 reference for the golden vectors: Nav2's ORIGINAL regulated_pure_pursuit_controller.cpp and
# path_handler.cpp (unmodified, with the package's own headers), compiled against the stand-in ROS headers in stub/.
# Two functions are taken out of Nav2 files verbatim at build time (CollisionChecker::costAtPose and
# SimpleGoalChecker::isGoalReached). Needs g++ and a Nav2 checkout (branch jazzy).
#
#   build.sh NAV2_CHECKOUT OUT_BINARY
set -eu
NAV2=$1
OUT=$2
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
python3 - "$NAV2" "$TMP" <<'PY'
import sys
def extract(path, signature):
    s = open(path).read()
    i = s.index(signature)
    k = s.index("{", i)
    depth = 0
    while True:
        depth += {"{": 1, "}": -1}.get(s[k], 0)
        if depth == 0:
            return s[i:k + 1]
        k += 1
nav2, tmp = sys.argv[1], sys.argv[2]
open(tmp + "/costatpose_extracted.inc", "w").write(extract(
    nav2 + "/nav2_regulated_pure_pursuit_controller/src/collision_checker.cpp", "double CollisionChecker::costAtPose(") + "\n")
open(tmp + "/goalchecker_extracted.inc", "w").write(extract(
    nav2 + "/nav2_controller/plugins/simple_goal_checker.cpp", "bool SimpleGoalChecker::isGoalReached(") + "\n")
PY
g++ -std=c++17 -O0 -fno-fast-math -ffp-contract=off -I "$HERE/stub" \
  -I "$NAV2/nav2_regulated_pure_pursuit_controller/include" -I "$NAV2/nav2_util/include" -I "$TMP" \
  "$HERE/reference_main.cpp" "$NAV2/nav2_regulated_pure_pursuit_controller/src/regulated_pure_pursuit_controller.cpp" \
  "$NAV2/nav2_regulated_pure_pursuit_controller/src/path_handler.cpp" -o "$OUT"
