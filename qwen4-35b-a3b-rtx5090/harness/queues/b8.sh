#!/usr/bin/env bash
# B8: server mode (speed_receipt.py, 8K calibrated prompts, greedy, 256 tokens, 3 reps) at c=1 and c=4:
# stock d3ddafb4 (hc-base) vs our fork (hc-v2) vs our fork + df2_c4_cap=16 (aktor: c4 +10% stream on the 5090).
set -uo pipefail
RUN=$HOME/lab/runs/20261206-basalt-hillclimb
cd "$RUN"
B=$RUN/bins
./srv_leg.sh b8-srv-base-1  "$B/hc-base/bin"
./srv_leg.sh b8-srv-v2-2    "$B/hc-v2/bin"
./srv_leg.sh b8-srv-cap16-1 "$B/hc-v2/bin" --exp df2_c4_cap=16
./srv_leg.sh b8-srv-cap16-2 "$B/hc-v2/bin" --exp df2_c4_cap=16
./srv_leg.sh b8-srv-v2-3    "$B/hc-v2/bin"
./srv_leg.sh b8-srv-base-2  "$B/hc-base/bin"
echo "B8 DONE"
