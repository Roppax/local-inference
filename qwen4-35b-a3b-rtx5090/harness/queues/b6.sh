#!/usr/bin/env bash
# B6: hc-v2 (hc-def + sampled windows skip the 4-bit head screen) vs hc-def. Decode-only ABBA, then community-1 ABBA.
set -uo pipefail
RUN=$HOME/lab/runs/20261206-basalt-hillclimb
cd "$RUN"
V=$HOME/lab/.venvs
P=$V/basalt-pack-85d2c86/Qwen4-35B-A3B-NVFP4.basalt
FIX=$V/basalt-hc/src/data/bench
DEF=$RUN/bins/hc-def/bin
V2=$RUN/bins/hc-v2/bin
dec()  { local tag=$1 bin=$2; ./leg.sh "$tag" "$bin" --model "$P" -t conv,struct,prose -r 3 --seed 42 -o json --fixtures "$FIX" --logs "$RUN/legs/$tag/logs" -- --gpu 0 --max-context 66661 --kv int8; }
comm() { ./leg.sh "$1" "$2" --community --model "$P" --submitter bigbox --community-dir "$RUN/legs/$1/community" --fixtures "$FIX" --logs "$RUN/legs/$1/logs"; }
dec b6-dec-def-1 "$DEF"
dec b6-dec-v2-1  "$V2"
dec b6-dec-v2-2  "$V2"
dec b6-dec-def-2 "$DEF"
comm b6-comm-v2-1  "$V2"
comm b6-comm-def-1 "$DEF"
comm b6-comm-def-2 "$DEF"
comm b6-comm-v2-2  "$V2"
echo "B6 DONE"
