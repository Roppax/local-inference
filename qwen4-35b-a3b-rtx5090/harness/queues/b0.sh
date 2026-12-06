#!/usr/bin/env bash
# B0 baseline: rebuilt d3ddafb4 (hc) vs the pinned earlier-sweep binary on the official community-1 preset (cold ABBA),
# then the decode-only harness (seeded, 3 reps) with engine defaults vs aktor's 5090 recipe flags (ABBA).
set -uo pipefail
RUN=$HOME/lab/runs/20261206-basalt-hillclimb
cd "$RUN"
V=$HOME/lab/.venvs
P=$V/basalt-pack-85d2c86/Qwen4-35B-A3B-NVFP4.basalt
FIX=$V/basalt-hc/src/data/bench
HC=$V/basalt-hc/src/bin
PIN=$RUN/bins/pinned
mkdir -p "$PIN"
ln -sf "$V/basalt-d3ddafb4/src/bin/basalt" "$PIN/basalt"
ln -sf "$HC/basalt-bench" "$PIN/basalt-bench"
echo "priming page cache"; cat "$P" > /dev/null

comm() { ./leg.sh "$1" "$2" --community --model "$P" --submitter bigbox --community-dir "$RUN/legs/$1/community" --fixtures "$FIX" --logs "$RUN/legs/$1/logs"; }
dec()  { local tag=$1 bin=$2; shift 2; ./leg.sh "$tag" "$bin" --model "$P" -t conv,struct,prose -r 3 --seed 42 -o json --fixtures "$FIX" --logs "$RUN/legs/$tag/logs" -- --gpu 0 --max-context 66661 --kv int8 "$@"; }

comm b0-comm-hc-1  "$HC"
comm b0-comm-pin-1 "$PIN"
comm b0-comm-pin-2 "$PIN"
comm b0-comm-hc-2  "$HC"

RECIPE=(--ple-io ram --exp df2_solo_policy=0,q80p_2048=1)
dec b0-dec-default-1 "$HC"
dec b0-dec-recipe-1  "$HC" "${RECIPE[@]}"
dec b0-dec-recipe-2  "$HC" "${RECIPE[@]}"
# b0-comm-hc-1 ran before leg.sh had nvidia-smi on PATH (no telemetry): repeat it last.
comm b0-comm-hc-3  "$HC"
dec b0-dec-default-2 "$HC"
echo "B0 DONE"
