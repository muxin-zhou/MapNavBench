#!/usr/bin/env bash
# One-time local copy of NVIDIA's Go2 asset (owner decision Q14, 2026-10-13): go2.usd and every dependency it composes,
# fetched recursively from NVIDIA's Isaac Sim 5.1 asset bucket into DEST, with a manifest of source URLs and sha256
# (MANIFEST.tsv, which mapnav_eval checks at every start). Dependencies are listed by usd_deps.py (plain OpenUSD from
# the Isaac env, no Kit). A download of about 19 MB; then name DEST/go2.usd as "go2_usd" in the machine profile.
#
#     framework/eval/scripts/mirror_go2_asset.sh DEST          (MAPNAV_ISAAC_PYTHON: the Isaac env's Python)
set -euo pipefail
BASE=https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/Isaac/IsaacLab/Robots/Unitree/Go2
D="${1:?usage: mirror_go2_asset.sh DEST}"
PY="${MAPNAV_ISAAC_PYTHON:?set MAPNAV_ISAAC_PYTHON to the Python of the Isaac Sim env}"
H=$(cd "$(dirname "$0")" && pwd)
LIBS='import glob, os, sys; print(glob.glob(os.path.join(sys.prefix, "lib", "python3*", "site-packages", "isaacsim", "extscache", "omni.usd.libs-*"))[0])'
X=$("$PY" -I -c "$LIBS")
PYL=$("$PY" -I -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))')
mkdir -p "$D"
queue=("go2.usd"); seen=" "
: > "$D/MANIFEST.tsv.tmp"
while [ ${#queue[@]} -gt 0 ]; do
  rel=${queue[0]}; queue=("${queue[@]:1}")
  rel=$(python3 -c "import os,sys; print(os.path.normpath(sys.argv[1]))" "$rel")
  case "$seen" in *" $rel "*) continue;; esac
  seen="$seen$rel "
  mkdir -p "$D/$(dirname "$rel")"
  if [ ! -f "$D/$rel" ] && ! curl -sS -f -o "$D/$rel" "$BASE/$rel" 2>/dev/null; then
    rm -f "$D/$rel"
    case "$rel" in
      *.mdl) printf '%s\t%s\t%s\t%s\n' "$rel" "builtin" "0" "not on S3: a core MDL resolved by Kit's MDL search path" >> "$D/MANIFEST.tsv.tmp"; continue ;;
      *) echo "missing dependency $BASE/$rel" >&2; exit 4 ;;
    esac
  fi
  printf '%s\t%s\t%s\t%s\n' "$rel" "$(sha256sum "$D/$rel" | cut -d' ' -f1)" "$(stat -c %s "$D/$rel")" "$BASE/$rel" >> "$D/MANIFEST.tsv.tmp"
  case "$rel" in
    *.usd|*.usda|*.usdc)
      for dep in $(cd "$D" && LD_LIBRARY_PATH="$X/bin:$PYL" "$PY" -I "$H/usd_deps.py" "$D/$rel" \
                   | python3 -c "import json,sys; [print(json.loads(l)['path']) for l in sys.stdin]"); do
        case "$dep" in
          http*|omniverse:*) echo "ABSOLUTE dependency left as is: $dep" >&2 ;;
          /*) echo "absolute local path dependency: $dep" >&2 ;;
          *) queue+=("$(dirname "$rel")/$dep") ;;
        esac
      done ;;
  esac
done
{ printf 'path\tsha256\tbytes\tsource_url\n'; sort "$D/MANIFEST.tsv.tmp"; } > "$D/MANIFEST.tsv"; rm "$D/MANIFEST.tsv.tmp"
echo "fetched $(($(wc -l < "$D/MANIFEST.tsv") - 1)) files into $D"; cat "$D/MANIFEST.tsv"
