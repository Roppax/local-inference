#!/usr/bin/env bash
# One measured leg: wait for an idle GPU, sample nvidia-smi every 500 ms, run basalt-bench, keep everything.
# usage: leg.sh TAG BIN_DIR [basalt-bench args...]
#   BIN_DIR holds basalt-bench and basalt (basalt-bench drives the basalt beside it).
# Output: legs/TAG/{cmd.txt,stdout.txt,stderr.txt,nvsmi.csv,env.txt,logs/,community/}
# A leg that already has stdout.txt with a result line is skipped (resumable queues).
set -uo pipefail
RUN=$HOME/lab/runs/20261206-basalt-hillclimb
TAG=$1; BIN=$2; shift 2
D=$RUN/legs/$TAG
if [[ -s $D/stdout.txt ]] && grep -qE "community-1:|decode|\"fixtures\"" "$D/stdout.txt"; then echo "skip $TAG"; exit 0; fi
mkdir -p "$D/logs" "$D/community"
export LD_LIBRARY_PATH=$HOME/lab/.venvs/llama-b12992-sm120/tooling/lib/python3.13/site-packages/nvidia/cu13/lib
log() { echo "[$(date -Is)] $*"; }
export PATH=/usr/lib/wsl/lib:$PATH

exec 9>/tmp/basalt-hillclimb.gpu.lock
flock 9   # one GPU job at a time

# WSL's nvidia-smi lists only WSL processes: also require the card's used memory (Windows apps included) to be low.
for _ in $(seq 1 300); do
  apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
  util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits)
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  [[ -z $apps && $util -le 3 && $used -le 2048 ]] && break
  sleep 1
done
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
[[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) && $used -le 2048 ]] || { log "GPU busy (${used} MiB used), refusing $TAG"; nvidia-smi; exit 3; }

{
  date -Is; uname -r; free -g | head -2
  nvidia-smi --query-gpu=name,driver_version,power.limit,enforced.power.limit,clocks.max.sm,clocks.max.mem,pcie.link.gen.current,pcie.link.width.current,temperature.gpu --format=csv
  sha256sum "$BIN/basalt" "$BIN/basalt-bench"
  git -C "$(dirname "$BIN")" log --oneline -1 2>/dev/null
  git -C "$(dirname "$BIN")" status --short 2>/dev/null | head -20
} > "$D/env.txt" 2>&1

printf '%q ' "$BIN/basalt-bench" "$@" > "$D/cmd.txt"; echo >> "$D/cmd.txt"
nvidia-smi --query-gpu=timestamp,power.draw,clocks.sm,clocks.mem,temperature.gpu,memory.used,utilization.gpu \
  --format=csv,noheader,nounits -lms 500 > "$D/nvsmi.csv" & SAMP=$!
log "LEG $TAG start"
t0=$SECONDS
"$BIN/basalt-bench" "$@" > "$D/stdout.txt" 2> "$D/stderr.txt"; rc=$?
kill $SAMP 2>/dev/null; wait $SAMP 2>/dev/null
echo "rc=$rc wall_s=$((SECONDS - t0))" >> "$D/env.txt"
log "LEG $TAG rc=$rc in $((SECONDS - t0)) s"
[[ $rc -eq 0 ]] || tail -20 "$D/stderr.txt"
exit $rc
