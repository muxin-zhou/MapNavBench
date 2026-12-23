#!/usr/bin/env bash
# Run one GPU command under a machine-wide GPU lock (GPU_LOCK_FILE, default /tmp/mapnav_gpu.lock: the lock the other
# GPU jobs of the machine take; flock -n -E 75: the kernel holds the lock for the life of the command and drops it when the command exits, so a
# lock left by a dead process is free by construction), at nice 10. When a live process owns the lock: log it, wait
# 5 minutes and try again, up to an hour (12 retries). Every attempt goes to GPU_LOCK_LOG (default logs/gpu_lock.log of
# the working folder).
#   tools/export_isaac/run_locked.sh <command> [args...]
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
LOCK=${GPU_LOCK_FILE:-/tmp/mapnav_gpu.lock}
LOG=${GPU_LOCK_LOG:-$HERE/../../logs/gpu_lock.log}
mkdir -p "$(dirname "$LOG")"
export OMNI_KIT_ACCEPT_EULA=YES
note() { echo "$(date '+%Y-%m-%dT%H:%M:%S') [run_locked $$] $*" >> "$LOG"; }
for attempt in $(seq 0 12); do
    if [[ -e $LOCK ]]; then
        holders=$(lsof -t "$LOCK" 2>/dev/null | tr '\n' ' ')
        note "attempt $attempt: lock file exists (mtime $(stat -c %y "$LOCK" | cut -d. -f1)); processes holding it open: ${holders:-none}"
    else
        note "attempt $attempt: no lock file; flock creates it"
    fi
    note "taking the lock: flock -n -E 75 $LOCK nice -n 10 $*"
    flock -n -E 75 "$LOCK" nice -n 10 "$@"
    rc=$?
    if [[ $rc -ne 75 ]]; then
        note "command finished with exit code $rc; the lock was released when it exited"
        exit $rc
    fi
    holders=$(lsof -t "$LOCK" 2>/dev/null | tr '\n' ' ')
    for p in $holders; do note "lock owned by live pid $p: $(ps -o user=,etime=,args= -p "$p" 2>/dev/null | cut -c1-200)"; done
    if [[ $attempt -lt 12 ]]; then
        note "waiting 5 minutes before retry $((attempt + 1)) of 12"
        sleep 300
    fi
done
note "the lock stayed owned for an hour; giving up (exit 75)"
exit 75
