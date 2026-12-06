#!/usr/bin/env bash
# B2: fork defaults patch (hc-def = basalt-hc-5090 working tree) vs control (bins/hc-base) on community-1, cold ABBA;
# then nsys kernel profiles of hc-def on prose and struct.
set -uo pipefail
RUN=$HOME/lab/runs/20261206-basalt-hillclimb
cd "$RUN"
V=$HOME/lab/.venvs
P=$V/basalt-pack-85d2c86/Qwen4-35B-A3B-NVFP4.basalt
FIX=$V/basalt-hc/src/data/bench
# An arm is bins/<arm>/{bin,data}: the engine finds data/profiles (the expert profile) beside its own bin/.
BASE=$RUN/bins/hc-base/bin
DEF=$RUN/bins/hc-def/bin
comm() { ./leg.sh "$1" "$2" --community --model "$P" --submitter bigbox --community-dir "$RUN/legs/$1/community" --fixtures "$FIX" --logs "$RUN/legs/$1/logs"; }
comm b2-comm-base-1 "$BASE"
comm b2-comm-def-1  "$DEF"
comm b2-comm-def-2  "$DEF"
comm b2-comm-base-2 "$BASE"
./prof.sh b2-prof-def-prose  "$DEF" "$P" prose
./prof.sh b2-prof-def-struct "$DEF" "$P" struct
echo "B2 DONE"
