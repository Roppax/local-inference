"""Greedy token-ID parity between engine legs (adapted from aktor-lab's parity-507a4a.py, Item #244).

Each leg is a fresh `basalt --serve` on the stdin wire: 3 greedy solo rows of 512 tokens (conv, struct, prose
fixtures) and one 4-slot BGEN round of 256 tokens. Every leg is compared token by token with the first.

usage: python3 parity.py OUT LEG=BIN_DIR[:extra,engine,flags] ...
  e.g. parity.py parity/v2 base-spec0=bins/hc-base/bin:--spec,0 base=bins/hc-base/bin v2=bins/hc-v2/bin v2-spec0=bins/hc-v2/bin:--spec,0
"""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

RUN = Path(__file__).resolve().parent
PACK = Path.home() / "lab/.venvs/basalt-pack-85d2c86/Qwen4-35B-A3B-NVFP4.basalt"
FIX = Path.home() / "lab/.venvs/basalt-hc/src/data/bench"
BASE = ["--serve", "--kv", "int8", "--max-context", "8704", "--prompt-cache", "0", "--max-running", "4",
        "--eos-ids", "2147483647"]
SOLO = [("conv", 512), ("struct", 512), ("prose", 512)]
BATCH = ["conv", "struct", "prose", "struct"]


def fixture(name):
    return ",".join(x for x in (FIX / f"{name}.ids").read_text().replace("\n", ",").replace(" ", ",").split(",") if x)


def run_leg(name, bin_dir, extra, out_root):
    out = out_root / name
    out.mkdir(parents=True, exist_ok=True)
    cmd = [str(Path(bin_dir) / "basalt"), "--model", str(PACK)] + BASE + extra
    (out / "cmd.json").write_text(json.dumps(cmd))
    env = dict(os.environ, LD_LIBRARY_PATH=str(Path.home() / "lab/.venvs/llama-b12992-sm120/tooling/lib/python3.13/site-packages/nvidia/cu13/lib"))
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=(out / "engine.log").open("w"),
                            bufsize=1, text=True, env=env)
    wire = (out / "wire.log").open("w", buffering=1)

    def line():
        s = proc.stdout.readline()
        if not s:
            raise RuntimeError(f"{name}: engine exit {proc.poll()}")
        wire.write(s)
        if s.startswith(("ERR", "BWAIT")):
            raise RuntimeError(f"{name}: {s.strip()}")
        return s.strip().split()

    def send(s):
        proc.stdin.write(s + "\n")
        proc.stdin.flush()

    rows = {}
    try:
        while line()[:1] != ["READY"]:
            pass
        for fx, n in SOLO:
            send(f"GEN {n} temperature=0 seed=42 {fixture(fx)}")
            ids = []
            while True:
                t = line()
                if t[:1] == ["T"]:
                    ids += list(map(int, t[1:]))
                if t[:1] == ["DONE"]:
                    assert len(ids) == int(t[1]) and ids, t
                    rows[f"solo:{fx}"] = ids
                    break
        for i, fx in enumerate(BATCH):
            hold = " more=1" if i < len(BATCH) - 1 else ""
            send(f"BGEN {i} 256 temperature=0 seed=42{hold} {fixture(fx)}")
        brows = {i: [] for i in range(len(BATCH))}
        first, finished = [], set()
        while len(finished) < len(BATCH):
            t = line()
            if t[:1] == ["T"]:
                first.extend(map(int, t[1:]))
            if t[:1] == ["BADM"]:
                brows[int(t[1])].extend(first)
                first = []
            if t[:1] == ["BT"]:
                brows[int(t[1])] += list(map(int, t[2:]))
            if t[:1] == ["BDONE"]:
                k = int(t[1])
                finished.add(k)
                assert len(brows[k]) == int(t[2]) and int(t[2]) > 0, t
        for k, ids in brows.items():
            rows[f"batch{k}:{BATCH[k]}"] = ids
    finally:
        try:
            proc.stdin.close()
        except Exception:
            pass
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    (out / "rows.json").write_text(json.dumps(rows))
    return rows


def main():
    out_root = RUN / sys.argv[1]
    out_root.mkdir(parents=True, exist_ok=True)
    legs = []
    for spec in sys.argv[2:]:
        name, rest = spec.split("=", 1)
        bin_dir, _, extra = rest.partition(":")
        legs.append((name, bin_dir if bin_dir.startswith("/") else str(RUN / bin_dir), extra.split(",") if extra else []))
    results = {}
    for name, bin_dir, extra in legs:
        results[name] = run_leg(name, bin_dir, extra, out_root)
        print(f"[{time.strftime('%H:%M:%S')}] leg {name} done", flush=True)
    ref = legs[0][0]
    summary = {"reference": ref, "pairs": {}, "digests": {}}
    for name in results:
        if name == ref:
            continue
        cmp = {}
        for k, a in results[ref].items():
            b = results[name][k]
            n = min(len(a), len(b))
            cmp[k] = {"equal": a == b, "len": len(b), "first_diff": next((i for i in range(n) if a[i] != b[i]), None)}
        summary["pairs"][f"{name} vs {ref}"] = {"equal_rows": sum(c["equal"] for c in cmp.values()), "rows": len(cmp),
                                                "tokens": sum(c["len"] for c in cmp.values()), "detail": cmp}
    for name, rows in results.items():
        summary["digests"][name] = {k: hashlib.sha256(",".join(map(str, v)).encode()).hexdigest()[:16] for k, v in rows.items()}
    (out_root / "parity_summary.json").write_text(json.dumps(summary, indent=1))
    for p, s in summary["pairs"].items():
        print(f"{p}: {s['equal_rows']}/{s['rows']} rows equal, {s['tokens']} tokens")


if __name__ == "__main__":
    main()
