"""Where a decode window's wall time goes: sweep the GPU kernel intervals of a profile and attribute each instant to
idle (no kernel), exclusive (exactly one kernel running) or overlapped (several).

usage: python3 excl.py TAG [TOP]
Uses prof/TAG.sqlite and the window count from prof/TAG.bench.json; only the second half of the kernel timeline (the
warm repetition) is analysed, so engine load and the cold repetition stay out.
"""
import json
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

P = Path(__file__).resolve().parent / "prof"
tag = sys.argv[1]
top = int(sys.argv[2]) if len(sys.argv) > 2 else 20
db = sqlite3.connect(P / f"{tag}.sqlite")
names = dict(db.execute("SELECT id, value FROM StringIds"))
rows = db.execute("SELECT start, end, shortName FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start").fetchall()
j, _ = json.JSONDecoder().raw_decode((P / f"{tag}.bench.json").read_text())
rep2 = [r for r in j["results"] if r["repetition"] == 2]
wins = sum(r["windows"] for r in rep2)
dec_ms = sum(r["decode_ms"] for r in rep2)

# the decode of the warm repetition: the densest stretch at the end, as long as its reported decode time
t_end = max(e for _, e, _ in rows)
t0 = t_end - int(dec_ms * 1e6 * 1.02)
ev = []
for s, e, n in rows:
    if e <= t0:
        continue
    s = max(s, t0)
    ev.append((s, 1, n))
    ev.append((e, -1, n))
ev.sort(key=lambda x: (x[0], x[1]))
active = defaultdict(int)
excl = defaultdict(int)
idle = overl = 0
last = t0
for t, d, n in ev:
    span = t - last
    if span > 0:
        k = sum(1 for v in active.values() if v > 0)
        if k == 0:
            idle += span
        elif k == 1:
            only = next(x for x, v in active.items() if v > 0)
            excl[only] += span
        else:
            overl += span
    last = t
    active[n] += d
wall = last - t0
print(f"== {tag}: warm rep {wins} windows, {dec_ms:.0f} ms decode ({dec_ms / wins:.3f} ms/window); analysed {wall / 1e6:.0f} ms")
print(f"  idle {idle / 1e6 / wins:.3f} ms/win ({100 * idle / wall:.1f}%)  overlapped {overl / 1e6 / wins:.3f} ms/win "
      f"({100 * overl / wall:.1f}%)  exclusive {sum(excl.values()) / 1e6 / wins:.3f} ms/win ({100 * sum(excl.values()) / wall:.1f}%)")
for n, v in sorted(excl.items(), key=lambda x: -x[1])[:top]:
    print(f"  {v / 1e6 / wins:6.3f} ms/win excl {100 * v / wall:5.1f}%  {names.get(n, n)[:100]}")
