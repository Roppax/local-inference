"""Rank kernels per decode window from prof/TAG_cuda_gpu_kern_sum.csv and prof/TAG.bench.json.

usage: python3 kernrank.py TAG [TOP]
Summed kernel time overlaps across streams, so per-window sums exceed the window's wall time.
"""
import csv
import json
import sys
from pathlib import Path

P = Path(__file__).resolve().parent / "prof"
tag = sys.argv[1]
top = int(sys.argv[2]) if len(sys.argv) > 2 else 25
j, _ = json.JSONDecoder().raw_decode((P / f"{tag}.bench.json").read_text())   # nsys appends its own lines after it
wins = sum(r["windows"] for r in j["results"])
toks = sum(r["tokens"] for r in j["results"])
ms = sum(r["decode_ms"] for r in j["results"])
rows = list(csv.DictReader(open(P / f"{tag}_cuda_gpu_kern_sum.csv")))
tot = sum(float(r["Total Time (ns)"]) for r in rows)
print(f"== {tag}: {wins} windows, {toks} tokens, decode {ms:.0f} ms = {ms / wins:.3f} ms/window, {toks / wins:.2f} tok/window;"
      f" summed kernel time {tot / 1e6 / wins:.3f} ms/window")
for r in rows[:top]:
    t = float(r["Total Time (ns)"])
    name = r["Name"].replace("basalt::kernels::", "")[:100]
    print(f"  {t / 1e6 / wins:6.3f} ms/win {100 * t / tot:5.1f}%  {int(r['Instances']) / wins:5.1f}/win  avg {float(r['Avg (ns)']) / 1e3:7.1f} us  {name}")
