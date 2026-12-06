#!/usr/bin/env bash
# B7: greedy parity (aktor's d3ddafb4 = reference; hc-v2 default; hc-v2 --spec 0; d3ddafb4 --spec 0), then 3 more
# community-1 legs of hc-v2 interleaved with 2 of the control hc-base for the variance of the sampled fixtures.
set -uo pipefail
RUN=$HOME/lab/runs/20261206-basalt-hillclimb
cd "$RUN"
V=$HOME/lab/.venvs
P=$V/basalt-pack-85d2c86/Qwen4-35B-A3B-NVFP4.basalt
FIX=$V/basalt-hc/src/data/bench
export PATH=/usr/lib/wsl/lib:$PATH
(
  flock 9
  python3 parity.py parity/b7 base=bins/hc-base/bin v2=bins/hc-v2/bin v2-spec0=bins/hc-v2/bin:--spec,0 base-spec0=bins/hc-base/bin:--spec,0
) 9>/tmp/basalt-hillclimb.gpu.lock
comm() { ./leg.sh "$1" "$2" --community --model "$P" --submitter bigbox --community-dir "$RUN/legs/$1/community" --fixtures "$FIX" --logs "$RUN/legs/$1/logs"; }
comm b7-comm-v2-3   "$RUN/bins/hc-v2/bin"
comm b7-comm-base-3 "$RUN/bins/hc-base/bin"
comm b7-comm-v2-4   "$RUN/bins/hc-v2/bin"
comm b7-comm-base-4 "$RUN/bins/hc-base/bin"
comm b7-comm-v2-5   "$RUN/bins/hc-v2/bin"
echo "B7 DONE"
