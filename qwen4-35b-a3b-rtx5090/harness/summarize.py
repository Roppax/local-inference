"""Summarize legs: community-1 rows and decode-only JSON (per-rep tok/s, ms/window), plus busy-phase power/clock.

usage: python3 summarize.py [PREFIX ...]   (default: every leg)
Decode-only legs report reps 2..N (rep 1 is cold) as median, and the cold rep separately.
Appends nothing; ledger.jsonl is written by `summarize.py --ledger`.
"""
import json
import re
import statistics
import sys
from pathlib import Path

RUN = Path(__file__).resolve().parent
LEGS = RUN / "legs"


def busy_telemetry(d: Path):
    f = d / "nvsmi.csv"
    if not f.exists():
        return None
    p, c = [], []
    for line in f.read_text().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 7:
            continue
        try:
            if float(parts[6]) >= 80:
                p.append(float(parts[1])); c.append(float(parts[2]))
        except ValueError:
            pass
    if not p:
        return None
    return {"busy_w": round(statistics.median(p)), "busy_sm_mhz": round(statistics.median(c)), "busy_n": len(p)}


def community(d: Path):
    out = (d / "stdout.txt").read_text()
    m = re.search(r"community-1: prefill 16K ([\d.]+) t/s .*prefill 64K ([\d.]+) t/s .*decode ([\d.]+) t/s", out)
    if not m:
        return None
    row = {"kind": "community", "pp16k": float(m[1]), "pp64k": float(m[2]), "decode": float(m[3])}
    for name in ("conv", "struct", "prose"):
        mm = re.search(rf"\| tg {name}\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)", out)
        if mm:
            row[name] = float(mm[1]); row[f"acc_{name}"] = float(mm[2]); row[f"dl_{name}"] = float(mm[3])
    return row


def decode_only(d: Path):
    try:
        j = json.loads((d / "stdout.txt").read_text())
    except (json.JSONDecodeError, FileNotFoundError):
        return None
    row = {"kind": "decode", "args": j.get("engine_args", "").split("--kv int8", 1)[-1].strip()[:120]}
    pps = sorted({r["test"] for r in j["results"] if r["test"].startswith("pp")}, key=lambda t: int(t[2:]))
    if pps:
        row["kind"] = "prefill"
        for t in pps:
            rs = [r for r in j["results"] if r["test"] == t]
            warm = [r for r in rs if r["repetition"] > 1] or rs
            row[t] = round(statistics.median(r["engine_tok_s"] for r in warm))
            row[f"{t}_cold"] = round(next(r["engine_tok_s"] for r in rs if r["repetition"] == 1))
            row[f"{t}_ttft"] = round(statistics.median(r["first_token_s"] for r in warm), 2)
        return row
    tot_tok, tot_ms = 0, 0.0
    for name in ("conv", "struct", "prose"):
        rs = [r for r in j["results"] if r["test"] == f"tg {name}"]
        warm = [r for r in rs if r["repetition"] > 1] or rs
        row[name] = round(statistics.median(r["tok_s"] for r in warm), 1)
        row[f"{name}_cold"] = round(next((r["tok_s"] for r in rs if r["repetition"] == 1), 0), 1)
        row[f"acc_{name}"] = round(statistics.median(r["acceptance_pct"] for r in warm), 1)
        row[f"ms_win_{name}"] = round(statistics.median(r["decode_ms"] / max(r["windows"], 1) for r in warm), 3)
        row[f"tpp_{name}"] = round(statistics.median(r["tokens_per_pass"] for r in warm), 2)
        for r in warm:
            tot_tok += r["tokens"]; tot_ms += r["decode_ms"]
    row["overall"] = round(tot_tok / (tot_ms / 1e3), 1)  # token-weighted, community-style
    row["primary"] = round((row["conv"] + row["prose"]) / 2, 1)  # chat-like mean (no code fixture here)
    return row


def main():
    prefixes = [a for a in sys.argv[1:] if not a.startswith("--")]
    rows = []
    for d in sorted(LEGS.iterdir()):
        if prefixes and not any(d.name.startswith(p) for p in prefixes):
            continue
        r = community(d) if (d / "community").exists() and "--community" in (d / "cmd.txt").read_text() else decode_only(d)
        if not r:
            continue
        r = {"leg": d.name, **r, **(busy_telemetry(d) or {})}
        rows.append(r)
    for r in rows:
        if r["kind"] == "community":
            print(f"{r['leg']:28s} COMM decode {r['decode']:7.1f}  conv {r.get('conv')} struct {r.get('struct')} prose {r.get('prose')}"
                  f"  pp16k {r['pp16k']:.0f} pp64k {r['pp64k']:.0f}  {r.get('busy_w')}W {r.get('busy_sm_mhz')}MHz")
        elif r["kind"] == "prefill":
            cells = "  ".join(f"{k}: {r[k]} (cold {r[k + '_cold']}, ttft {r[k + '_ttft']} s)" for k in r if k.startswith("pp") and k[2:].isdigit())
            print(f"{r['leg']:28s} PP   {cells}  {r.get('busy_w')}W  [{r['args']}]")
        else:
            print(f"{r['leg']:28s} DEC  overall {r['overall']:7.1f}  conv {r['conv']} struct {r['struct']} prose {r['prose']}"
                  f"  (cold {r['conv_cold']}/{r['struct_cold']}/{r['prose_cold']})  ms/win {r['ms_win_conv']}/{r['ms_win_struct']}/{r['ms_win_prose']}"
                  f"  acc {r['acc_conv']}/{r['acc_struct']}/{r['acc_prose']}  {r.get('busy_w')}W {r.get('busy_sm_mhz')}MHz  [{r['args']}]")
    if "--ledger" in sys.argv:
        with open(RUN / "ledger.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
