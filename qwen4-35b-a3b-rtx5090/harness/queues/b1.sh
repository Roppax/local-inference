#!/usr/bin/env bash
# B1: upstream 0.7.0 (7888a922 + pack f7e877f5a5 on E:) vs d3ddafb4 (hc + pack 85d2c860 in WSL ext4), both --ple-io ram.
# Prefill at 16K/64K/128K (ABBA, 2 reps each) and warm decode (seeded, 3 reps) for 0.7.0.
set -uo pipefail
RUN=$HOME/lab/runs/20261206-basalt-hillclimb
cd "$RUN"
V=$HOME/lab/.venvs
HC=$V/basalt-hc/src/bin;   PHC=$V/basalt-pack-85d2c86/Qwen4-35B-A3B-NVFP4.basalt
N7=$V/basalt-070/src/bin;  P7=/mnt/e/models/basalt-pack-f7e877f/Qwen4-35B-A3B-NVFP4.basalt
FIX=$V/basalt-hc/src/data/bench
ENG=(--gpu 0 --max-context 140000 --kv int8 --ple-io ram)
pp()  { local tag=$1 bin=$2 pack=$3; shift 3; ./leg.sh "$tag" "$bin" --model "$pack" -p 16384,65536,131072 -r 2 -o json --fixtures "$FIX" --logs "$RUN/legs/$tag/logs" -- "${ENG[@]}" "$@"; }
dec() { local tag=$1 bin=$2 pack=$3; shift 3; ./leg.sh "$tag" "$bin" --model "$pack" -t conv,struct,prose -r 3 --seed 42 -o json --fixtures "$FIX" --logs "$RUN/legs/$tag/logs" -- --gpu 0 --max-context 66661 --kv int8 --ple-io ram "$@"; }

pp  b1-pp-hc-1  "$HC" "$PHC" --exp df2_solo_policy=0,q80p_2048=1
pp  b1-pp-070-1 "$N7" "$P7"
pp  b1-pp-070-2 "$N7" "$P7"
pp  b1-pp-hc-2  "$HC" "$PHC" --exp df2_solo_policy=0,q80p_2048=1
dec b1-dec-070-1 "$N7" "$P7"
dec b1-dec-070-2 "$N7" "$P7"
echo "B1 DONE"
