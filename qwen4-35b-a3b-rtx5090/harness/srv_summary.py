"""Summarize server-mode legs (legs/*/receipt.stdout from speed_receipt.py): c1 and c4 per workload.

usage: python3 srv_summary.py [PREFIX ...]
c1: median stream tok/s; c4: median per-stream tok/s and E2E aggregate tok/s (wall, prefill included); TTFT medians.
"""
import json
import sys
from pathlib import Path

LEGS = Path(__file__).resolve().parent / "legs"
prefixes = sys.argv[1:]
for d in sorted(LEGS.iterdir()):
    f = d / "receipt.stdout"
    if not f.exists() or (prefixes and not any(d.name.startswith(p) for p in prefixes)):
        continue
    cells = {}
    for line in f.read_text().splitlines():
        if line.startswith('{"ctx"'):
            r = json.loads(line)
            cells[(r["workload"], r["concurrency"])] = r
    if not cells:
        continue
    wls = ["code", "prose", "conv", "structured"]
    c1 = " ".join(f"{w[:4]} {cells[(w, 1)]['median_stream_tok_s']:.0f}" for w in wls if (w, 1) in cells)
    c4s = " ".join(f"{w[:4]} {cells[(w, 4)]['median_stream_tok_s']:.0f}" for w in wls if (w, 4) in cells)
    c4a = " ".join(f"{w[:4]} {cells[(w, 4)]['median_agg_tok_s']:.0f}" for w in wls if (w, 4) in cells)
    ttft1 = cells.get(("code", 1), {}).get("median_ttft_s")
    ttft4 = cells.get(("code", 4), {}).get("median_ttft_s")
    flags = (d / "flags.txt").read_text().strip() if (d / "flags.txt").exists() else ""
    print(f"{d.name:18s} c1 stream [{c1}]  c4 stream [{c4s}]  c4 E2E agg [{c4a}]  ttft c1 {ttft1} s c4 {ttft4} s  {flags}")
