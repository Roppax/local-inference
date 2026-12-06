#!/usr/bin/env bash
# One server-mode leg: start `basalt serve` (python wrapper) for an arm, run aktor's speed_receipt.py at c=1 and c=4,
# stop the server. usage: srv_leg.sh TAG BIN_DIR [engine flags...]
set -uo pipefail
RUN=$HOME/lab/runs/20261206-basalt-hillclimb
TAG=$1; BIN=$2; shift 2
D=$RUN/legs/$TAG
[[ -s $D/receipt.json ]] && { echo "skip $TAG"; exit 0; }
mkdir -p "$D"
export PATH=/usr/lib/wsl/lib:$PATH
export LD_LIBRARY_PATH=$HOME/lab/.venvs/llama-b12992-sm120/tooling/lib/python3.13/site-packages/nvidia/cu13/lib
PORT=18790
P=$HOME/lab/.venvs/basalt-pack-85d2c86/Qwen4-35B-A3B-NVFP4.basalt
exec 9>/tmp/basalt-hillclimb.gpu.lock
flock 9
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
[[ $used -le 2048 ]] || { echo "GPU busy (${used} MiB), refusing $TAG"; exit 3; }
cd "$HOME/lab/.venvs/basalt-hc/src"
# the Basalt venv has the server's requirements (regex, the tokenizer's deps)
"$HOME/lab/.venvs/basalt-d3ddafb4/venv/bin/python" -m serve.server --engine-bin "$BIN/basalt" --model "$P" --host 127.0.0.1 --port $PORT --gpu 0 --kv int8 \
  --max-context 16384 --max-running 8 --prompt-cache 0 --answer-room 0 "$@" > "$D/server.log" 2>&1 &
SRV=$!
echo "$*" > "$D/flags.txt"
for _ in $(seq 1 300); do curl -sf http://127.0.0.1:$PORT/v1/models > /dev/null && break; kill -0 $SRV 2>/dev/null || break; sleep 1; done
if ! curl -sf http://127.0.0.1:$PORT/v1/models > /dev/null; then echo "server did not come up"; tail -20 "$D/server.log"; kill $SRV; exit 4; fi
nvidia-smi --query-gpu=timestamp,power.draw,clocks.sm,clocks.mem,temperature.gpu,memory.used,utilization.gpu \
  --format=csv,noheader,nounits -lms 500 > "$D/nvsmi.csv" & SAMP=$!
python3 "$RUN/harness/speed_receipt.py" --base-url http://127.0.0.1:$PORT/v1 --model Qwen4-35B-A3B --engine "basalt-$TAG" \
  --quant nvfp4 --card rtx5090 --contexts 8192 --concurrency 1,4 --workloads code,prose,conv,structured --reps 3 \
  --max-tokens 256 --calibrate-prompts --cal-cache "$RUN/harness/cal-cache.json" --nonce-seed pur30 \
  --out "$D/receipt.json" > "$D/receipt.stdout" 2> "$D/receipt.stderr"
rc=$?
kill $SAMP 2>/dev/null
kill -TERM $SRV; for _ in $(seq 1 60); do kill -0 $SRV 2>/dev/null || break; sleep 1; done; kill -9 $SRV 2>/dev/null
echo "LEG $TAG rc=$rc"
exit $rc
