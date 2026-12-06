#!/usr/bin/env bash
# Serve our Basalt build on BigBox, warm it once, record session.sh with asciinema at 1x, render a GIF
# with agg, stop the server. usage: record.sh OUT_DIR
set -uo pipefail
OUT=${1:?OUT_DIR}
HERE=$(cd "$(dirname "$0")" && pwd)
V=$HOME/lab/.venvs
BIN=$HOME/lab/runs/20261206-basalt-hillclimb/bins/hc-final/bin
P=$V/basalt-pack-85d2c86/Qwen4-35B-A3B-NVFP4.basalt
PORT=18790
export PATH=/usr/lib/wsl/lib:$HOME/.local/bin:$PATH
export LD_LIBRARY_PATH=$V/llama-b12992-sm120/tooling/lib/python3.13/site-packages/nvidia/cu13/lib
mkdir -p "$OUT"
exec 9>/tmp/basalt-hillclimb.gpu.lock
flock 9
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
[[ $used -le 2048 ]] || { echo "GPU busy (${used} MiB)"; exit 3; }
cd "$V/basalt-hc/src"
"$V/basalt-d3ddafb4/venv/bin/python" -m serve.server --engine-bin "$BIN/basalt" --model "$P" --host 127.0.0.1 --port $PORT \
  --gpu 0 --kv int8 --max-context 16384 --max-running 1 --prompt-cache 0 --answer-room 0 > "$OUT/server.log" 2>&1 &
SRV=$!
for _ in $(seq 1 300); do curl -sf http://127.0.0.1:$PORT/v1/models > /dev/null && break; kill -0 $SRV 2>/dev/null || break; sleep 1; done
python3 "$HERE/chat.py" 'Say hi.' > /dev/null          # warm-up, not recorded
rm -f "$OUT/session.cast"
asciinema rec --headless --window-size 140x40 --quiet -c "bash $HERE/session.sh" "$OUT/session.cast"
kill -TERM $SRV; for _ in $(seq 1 60); do kill -0 $SRV 2>/dev/null || break; sleep 1; done; kill -9 $SRV 2>/dev/null
agg --font-size 20 --fps-cap 60 --idle-time-limit 30 --last-frame-duration 2 --theme github-dark "$OUT/session.cast" "$OUT/session.gif"
echo RECORD DONE
