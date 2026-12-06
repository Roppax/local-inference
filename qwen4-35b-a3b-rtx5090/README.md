# Qwen4-35B-A3B on one RTX 5090: a Basalt fork vs stock Basalt

Tested 5 Dec 2026 on BigBox. Hardware: an RTX 5090 at its stock 575 W limit (driver 610.88) and a Ryzen 9 9950X, running Ubuntu 24.04 under WSL2 with 48 GB. Pack: `jesdga/Qwen4-35B-A3B-Basalt@85d2c8607e` (NVFP4 experts, bundled DFlash2).

- **Stock:** `Maxrio9/basalt@d3ddafb4`, aktor-lab's Unified RC2 for the 5090.
- **Our fork:** d3ddafb4 plus one commit on branch [`basalt-hc-5090`](../../tree/basalt-hc-5090) of this repo (also in [`engine/`](engine/) as a patch). The commit is `4ca17f50`; the measurements record it as `4326d34a`, the same tree before its author email was rewritten for publication.

![Figure 1](charts/png/fig1-community1.png)

## Videos and chart

| File | What |
|---|---|
| [`video/race/race-stock-vs-ours.mp4`](video/race/race-stock-vs-ours.mp4) | 12 s. Stock Basalt and our build answer the same new 8,502-token prompt on the same card, replayed side by side at 1× from their recorded timestamps. Stock takes 8.97 s at 410 tok/s, ours 6.46 s at 519 tok/s, and both write the same 3,010 tokens. |
| [`video/race/chart-community1.png`](video/race/chart-community1.png), [`.mp4`](video/race/chart-community1.mp4) | The community-1 result as a still and as a 6 s animation: 776 → 931 tok/s against the 909.8 public best. |
| [`video/shell/out/qwen4-35b-a3b-rtx5090-shell.mp4`](video/shell/out/qwen4-35b-a3b-rtx5090-shell.mp4) | 10 s real terminal recording (asciinema, 1×) of our build: `nvidia-smi`, a 561-token answer at 495 tok/s, and 40 JSON records (2,131 tokens) at 852 tok/s. |

**Which prompts show the gap.** The race uses a long prompt neither server has seen before. I tried three such documents, each sent once to each build after an unrelated warm-up:

| Document | Stock | Ours | Decode tok/s |
|---|---:|---:|---:|
| PRIOR_ART.md (in the video) | 8.97 s | 6.46 s | 410 → 519 (+26%) |
| PLAN.md + THEORY.md | 9.03 s | 6.21 s | 412 → 530 (+29%) |
| argparse.py | 6.86 s | 4.81 s | 394 → 506 (+28%) |

Sending the same prompt again narrows the decode gap to 5–8% (`video/race/streams/*-code-*`, `*-notes-*`: 1,187 → 1,243 and 499 → 537 tok/s). Stock reads the n-gram table from WSL's virtual disk, and that read is slowest the first time a prompt's tokens are seen. A native Linux install would likely show a smaller gap.

`video/race/render.py` draws the race and the chart from `video/race/streams/` and `data/community/`. It needs Satoshi (Fontshare) and IBM Plex Mono `.woff2` files in the `--fonts` directory.

## Results

| Test | Stock Basalt | Our fork |
|---|---:|---:|
| community-1, overall decode tok/s (cold, no flags) | 776 (755–807, 9 runs) | **931 (916–946, 5 runs)** |
| — conversation / prose / structured JSON | 430 / 359 / 1,137 | 556 / 491 / 1,223 |
| HTTP API, 8K prompt, one request (code / prose / chat / JSON) | 390 / 410 / 382 / 400 | 477 / 482 / 486 / 478 |
| HTTP API, 8K prompt, four at once, per request | 190 / 202 / 211 / 207 | 214 / 243 / 237 / 234 |
| After a 16K / 128K prompt (same session) | 641 / 659 | 666 / 677 |
| After a 1,046,528-token prompt (one run each) | 245 | 314 |

- For reference, the best public RTX 5090 row in upstream Basalt's community table is 909.8. aktor-lab posted 901.5 from a warm, decode-only harness.
- **Same output:** greedy token IDs are identical across stock with the drafter, our fork with the drafter, our fork with `--spec 0`, and stock with `--spec 0` (7/7 rows, 2,560 tokens; `data/parity/`).
- **Long prompts:** every buried fact was found from 16K to 1M. Time to read the prompt is the same in both builds: 0.47 s for 8K, 7.0 s for 128K and about 92 s for 1M.

## What the fork changes

1. **`--ple-io auto`, the new default:** the 20 GB n-gram table goes in RAM when it fits the RAM budget with 4 GiB to spare, and is read from disk otherwise. Read from WSL's virtual disk, the table stalls the cold first pass of every prompt and fixture. That cost about 20% on conversation and prose in community-1.
2. **aktor's tuned 5090 settings become the defaults:** `df2_solo_policy=0` (full DFlash2 windows) and `q80p_2048` (bit-plane output head). community-1 refuses flags, so a gain only counts there if it's a default.
3. **Sampled rows skip the 4-bit head screen.** For a greedy row, the screen reads a 4-bit copy of the 248,320-row output layer so the exact pass can skip most rows. For a sampled row (top-k 20), the screen's bounds leave most rows above the threshold, so the exact pass scored nearly all of them anyway. Exact-only is cheaper: conversation and prose windows are 0.22 ms shorter, about 4%. `--exp q80p_sampled=1` restores the old path.

Steps 1 and 2 take community-1 from 776 to 893; step 3 takes it to 931.

## Tried and rejected

All within noise, each bracketed by controls (details in `hillclimb/PLAN.md`):
- eager kernel loading
- draft widths 4, 6 and 12 (4 and 6 lose 12–30% on structured output)
- the Windows Ultimate Performance power plan
- the MTP drafter (conversation −8%, structured −44%)
- `df2_c4_cap=16`
- removing the top-k dry run in the hyper-connection kernel

Upstream Basalt 0.7.0 with its new pack reads prompts 57% faster (31K vs 20K tok/s) but generates 20–25% slower.

## Files

- **`charts/`:** `make_charts.py` draws the PNGs from `data/` and `labbench/`, and prints every number it plots.
- **`video/`:**
  - `race/`: the race recorder (`race.py`, `race.sh`), the recorded streams and the renderer.
  - `shell/`: the terminal recording and its scripts.
  - `capture/`: per-token recordings of a short answer and of 40 JSON records, stock vs ours.
- **`hillclimb/`:**
  - `PLAN.md`: every experiment with its verdict.
  - `THEORY.md`: measured hardware and ceilings.
  - `PRIOR_ART.md`: aktor-lab's 31 RTX 5090 receipts, digested.
  - `ledger.jsonl`: one line per benchmark run.
  - `hw_probe.jsonl`.
- **`data/`:**
  - `community/`: the community-1 rows, one per run.
  - `server/`: the HTTP API receipts.
  - `parity/`: the greedy parity summary.
- **`labbench/`:** long-prompt records from `lab-bench`, and its plan.
- **`harness/`:** the scripts that ran everything (`leg.sh`, `srv_leg.sh`, `parity.py`, `summarize.py`, `excl.py`, `kernrank.py`, queues).
- **`engine/`:** the fork commit as a patch.

## Limits

- One card, one box.
- The 1M rows are single runs.
- community-1's decode fixtures are short (8K context or less).
- The hyper-connection kernel, the largest remaining inefficiency at 11–18% of memory bandwidth, is untouched.
