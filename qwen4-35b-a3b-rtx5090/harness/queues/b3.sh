#!/usr/bin/env bash
# B3, on the fork defaults (hc-def): one lever per candidate, each bracketed by hc-def controls (decode-only, seed 42, 3 reps).
#   eager: CUDA_MODULE_LOADING=EAGER (kernels load at startup instead of inside the first prompt/windows)
#   spec4 / spec6 / spec12: DFlash2 draft width (default 8)
set -uo pipefail
RUN=$HOME/lab/runs/20261206-basalt-hillclimb
cd "$RUN"
V=$HOME/lab/.venvs
P=$V/basalt-pack-85d2c86/Qwen4-35B-A3B-NVFP4.basalt
FIX=$V/basalt-hc/src/data/bench
DEF=$RUN/bins/hc-def/bin
dec() { local tag=$1; shift; ./leg.sh "$tag" "$DEF" --model "$P" -t conv,struct,prose -r 3 --seed 42 -o json --fixtures "$FIX" --logs "$RUN/legs/$tag/logs" -- --gpu 0 --max-context 66661 --kv int8 "$@"; }

dec b3-ctl-1
CUDA_MODULE_LOADING=EAGER dec b3-eager-1
dec b3-ctl-2
dec b3-spec4-1 --spec 4
dec b3-ctl-3
dec b3-spec6-1 --spec 6
dec b3-ctl-4
dec b3-spec12-1 --spec 12
dec b3-ctl-5
echo "B3 DONE"
