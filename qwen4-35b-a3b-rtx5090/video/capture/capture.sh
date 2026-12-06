#!/usr/bin/env bash
# Serve each arm (stock d3ddafb4 with engine defaults, our fork with its defaults) on BigBox, one at a time, and
# record real token streams with capture.py. usage: capture.sh OUT_DIR
set -uo pipefail
OUT=${1:?OUT_DIR}
HERE=$(cd "$(dirname "$0")" && pwd)
V=$HOME/lab/.venvs
RUN=$HOME/lab/runs/20261206-basalt-hillclimb
P=$V/basalt-pack-85d2c86/Qwen4-35B-A3B-NVFP4.basalt
PORT=18790
export PATH=/usr/lib/wsl/lib:$PATH
export LD_LIBRARY_PATH=$V/llama-b12992-sm120/tooling/lib/python3.13/site-packages/nvidia/cu13/lib
exec 9>/tmp/basalt-hillclimb.gpu.lock
flock 9
for arm in stock fork; do
  case $arm in stock) BIN=$RUN/bins/hc-base/bin ;; fork) BIN=$RUN/bins/hc-final/bin ;; esac
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  [[ $used -le 2048 ]] || { echo "GPU busy (${used} MiB)"; exit 3; }
  cd "$V/basalt-hc/src"
  "$V/basalt-d3ddafb4/venv/bin/python" -m serve.server --engine-bin "$BIN/basalt" --model "$P" --host 127.0.0.1 --port $PORT \
    --gpu 0 --kv int8 --max-context 16384 --max-running 1 --prompt-cache 0 --answer-room 0 > "$OUT/server-$arm.log" 2>&1 &
  SRV=$!
  for _ in $(seq 1 300); do curl -sf http://127.0.0.1:$PORT/v1/models > /dev/null && break; kill -0 $SRV 2>/dev/null || break; sleep 1; done
  python3 "$HERE/capture.py" --url http://127.0.0.1:$PORT --arm $arm --out "$OUT" --reps 3 --max-tokens 2400
  kill -TERM $SRV; for _ in $(seq 1 60); do kill -0 $SRV 2>/dev/null || break; sleep 1; done; kill -9 $SRV 2>/dev/null
done
echo CAPTURE DONE
