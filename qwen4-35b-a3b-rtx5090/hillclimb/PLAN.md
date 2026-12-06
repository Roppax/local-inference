# Basalt hill-climb on BigBox's RTX 5090

Method: sybil-solutions/inference-optimisation-skill `fda968e`. One change per run, control–candidate–control,
≥6 decode samples, medians, accept only if a candidate beats both neighbouring controls and nothing regresses by
more than 3%. Every kept change must give output identical to `--spec 0` and pass the long-context needle gate.

Dates: entries below are labelled 2026-12-06 (and the run directory is named 20261206), but the work ran on
5 Dec 2026, 16:00–20:30 EST (BigBox's clock); times are BigBox's.

## Targets and constraints

- **Model:** Qwen4-35B-A3B, pack `jesdga/Qwen4-35B-A3B-Basalt@85d2c8607e` (NVFP4 experts, bundled DFlash2 + MTP).
  Qwen3.8-27B comes after (user's order).
- **Baseline engine:** `Maxrio9/basalt@d3ddafb4` (aktor-lab Unified RC2), built sm_120 with CUDA 13 wheel toolkit.
- **Metrics:** decode tok/s at c1 and c4, prefill tok/s, TTFT, at 1K–128K prompts; thinking off and on.
- **Bar to beat (aktor-lab, RTX 5090 at 450 W, same engine + pack):** `community-1` cold prose 454.2 / conv 531.2
  / struct 1,190.9 tok/s (overall 877.4); warm decode-only 451.5 / 565.9 / 1,197.5 (901.5). MTP prose 502.8.
- **Earlier sweep's numbers:** c1 decode 577–702 tok/s at 1K–522K (DFlash2, `df2_max_t=8`, thinking off, greedy).
- **Quality:** lossless only. Greedy output must equal `--spec 0` token for token.
- **Memory:** 32,607 MiB card; WSL raised from 24 to 48 GB (user approved, 6 Dec) for `--ple-io ram`.
- **Environment:** stock 575 W limit, no clock offsets, no other GPU process (other local model servers stopped
  for the duration).

## Log

Newest last. Each entry: time, change, config file, numbers (median, n), verdict, reason.

- 2026-12-06 — Set up. Read the skill and aktor-lab's README and the 901.5 receipt. Found that the pack sits on the
  WSL ext4 disk, which Basalt reports as rotational (`sdd`), so `--ple-io direct` warns that random n-gram reads can
  stall prompts. `--ple-io ram` is the first cheap lever once WSL has 48 GB.
- 2026-12-06 — Prior art: digested all 31 aktor-lab RTX 5090 receipts (`PRIOR_ART.md`). All were at 450 W. Biggest
  c1 kernel: `hc_fused_kernel` (1.03 ms of a 3.14 ms plain step). Not re-measured on RC2: `df2_solo_policy` (default
  1; 0 was +7% on an older build) and `q80p_2048` (default 0). Their unmerged branches (Strike #2, Callita seed, D-cut,
  persistent `hc_fused`) are private; they would have to be rewritten.
- 2026-12-06 — Hardware measured (`THEORY.md`, `hw_probe.jsonl`): 1,686 GB/s read, 1,518 GB/s copy, BF16 223 /
  FP8 619 TFLOPS, H2D 57.9 GB/s, graph launch 0.97 µs. Plain-decode ceiling ≈ 580–640 tok/s vs 347 measured (~60%).
- 2026-12-06 — Tooling: rebuilt d3ddafb4 with `basalt-bench` in `.venvs/basalt-hc/src` (branch `basalt-hc-5090`);
  binary bytes differ from the pinned build (embedded paths), so B0 brackets the pinned binary against it. Nsight
  Systems 2026.5.2 and Compute 2026.4.0 unpacked into `~/.local/nsight` (no sudo). `ncu` fails with
  `ERR_NVGPUCTRPERM`: needs the Windows driver's "allow GPU performance counters for all users" setting.
- 2026-12-06 — **Upstream moved.** `jesdga95/basalt` main is 493 commits past d3ddafb4's base and shipped Basalt
  0.7.0 today with a new pack (`jesdga/Qwen4-35B-A3B-Basalt@f7e877f5a5`, 34.4 GB): int8 dense and head rows, FP8
  hyper-connections, calibrated NVFP4 experts (KLD 0.0966 vs 0.1191 with Model Optimizer's rule), IQ4_NL n-gram
  table, FP4 prompt reads (32.7K tok/s at 16K on their 400 W 5090 vs ~17.8K on d3ddafb4).
- 2026-12-06 — **The public bar.** Upstream's community-1 table (`docs/community/runs/qwen4-35b-a3b/`): best RTX 5090
  row is 909.8 tok/s (giveen, 475 W, main `89c94034`: conv 578.2 / struct 1,163.7 / prose 496.8), then 889.9 and
  844.6. aktor's 877.4 would rank third. community-1 refuses every engine flag, so a better row needs better engine
  code or defaults, not flags: flag wins found below must be baked into our fork's defaults.
- 2026-12-06 — Harness fixes: user systemd units died when the launching WSL session closed (`Linger=no`); enabled
  linger and started a hidden `wsl.exe … sleep infinity` keepalive. `leg.sh` now puts `/usr/lib/wsl/lib` on PATH
  (the first leg ran without `nvidia-smi` telemetry and was discarded). WSL's `autoMemoryReclaim=gradual` drops the
  page cache, so legs read the pack from the vhdx; that holds for every arm alike.
- 2026-12-06 16:41–16:52 — **B0 baseline** (`queues/b0.sh`, `ledger.jsonl`). Busy power 434–470 W, SM 2,835–2,850
  MHz on every leg (the 575 W limit never bound).

  | Leg (n) | Harness | conv | struct | prose | overall | pp16K | pp64K |
  |---|---|---:|---:|---:|---:|---:|---:|
  | rebuilt d3ddafb4 (3) | community-1, cold, zero flags | 390–430 | 1,129–1,147 | 359–362 | 774.5–779.4 | 9,712–10,397 | 16,165–16,372 |
  | pinned earlier-sweep binary (2) | community-1 | 424–431 | 1,135 | 349–359 | 770.6–799.8 | 10,193–10,307 | 16,052–16,079 |
  | rebuilt, defaults (2) | decode-only, seed 42, warm reps 2–3 | 569–571 | 1,177–1,180 | 454 | 885 | | |
  | rebuilt, aktor's recipe flags (2) | same | 584–587 | 1,221–1,225 | 474 | 917–918 | | |

  - Rebuilt = pinned within noise, so the rebuilt tree is the control from here on.
  - **Our cold numbers are ~20% below aktor's on conv/prose; our warm numbers match theirs.** The decode-only legs'
    cold first rep (465 / 1,150 / 373) reproduces our community row. With `--ple-io ram` the cold rep equals the warm
    ones (556 / 1,229 / 476). So the cold penalty is the n-gram table read with `O_DIRECT` from WSL's vhdx; aktor's
    native NVMe hides it. **Verdict: `--ple-io ram` is mandatory on this box.**
  - Recipe flags (`--ple-io ram --exp df2_solo_policy=0,q80p_2048=1`) vs defaults, warm: overall +3.7%, conv +2.6%,
    struct +3.7%, prose +4.4%; both recipe legs beat both default legs. Acceptance rises (conv 41.8 → 57.3%, prose 30.5
    → 46.5%) because policy 0 drafts full windows; ms/window falls (conv 5.34 → 4.83). **KEEP** (to become fork
    defaults; community-1 refuses flags).
  - aktor's prefill (17.8K at 16K) is not reached cold here (9.7–10.4K at 16K, 16.2K at 64K): the 16K prompt pays
    the same cold n-gram reads. Re-measure with `ram`.
- 2026-12-06 17:52–18:10 — **B1: upstream 0.7.0 (7888a922 + pack f7e877f5a5, on E:) vs d3ddafb4**, both `--ple-io ram`.
  The new pack was hash-checked (sha256 `bf3508be…31fb` = HF LFS oid).

  | Engine | pp16K warm (cold) | pp64K | pp128K | TTFT 128K | decode conv / struct / prose (warm) | overall |
  |---|---:|---:|---:|---:|---|---:|
  | d3ddafb4 + recipe flags (2) | 19,735–19,924 (12,271–16,301) | 20,498–20,529 | 19,653–19,661 | 6.92 s | 584–587 / 1,221–1,225 / 474 | 917–918 |
  | 0.7.0 defaults (2) | 30,996–31,228 (26,854–30,375) | 32,401–32,433 | 31,335–31,364 | 4.28 s | 450–459 / 1,011–1,034 / 343–353 | 730–748 |

  - **0.7.0 reads prompts 57% faster** (FP4 expert products on prompts ≥1,024 tokens, a labelled lossy trade: KLD
    0.0611 vs 0.0537 on long conversations per upstream) and has no cold first-prompt penalty. It runs at the 575 W
    limit while reading prompts (busy median 573–574 W).
  - **0.7.0 decodes 20–25% slower** than RC2: ms/window conv 5.79–5.91 vs 4.80–4.86 despite higher acceptance
    (66% vs 57%). Matches upstream's own 400 W table (445 / 1,080 / 369). Its dense and head rows are int8 (more bytes
    than RC2's Q6_K) and the RC2 decode fusions are not in it.
  - **Decision:** RC2 (d3ddafb4 fork, `basalt-hc-5090`) stays the decode base; community-1 is decode-weighted and
    decode is the headline. Prefill: port targeted 0.7.0 fixes later (e.g. `36faa99e` "the first prompt loads no
    kernels" for the cold first prompt: 12.3K vs 19.9K warm at 16K on RC2), not the whole branch.
- 2026-12-06 — **Fork defaults patch** on `basalt-hc-5090` (community-1 refuses flags, so wins must be defaults):
  `--ple-io auto` (ram when the table fits the RAM budget with 4 GiB to spare, else direct; logged at load),
  `df2_solo_policy` default 1 → 0, `q80p_2048` default 0 → on (silently off beside MTP / the BF16 drafter; explicit
  `=1` still warns there). Control binaries saved in `bins/hc-base/`.
- 2026-12-06 18:09–18:15 — **B2: fork defaults on the official community-1 preset** (cold, zero flags, ABBA). The
  first two attempts failed before READY because the copied arm binaries could not find `data/profiles`
  ("no expert profile for qwen4exp-40x256" → no VRAM expert tier); arms are now `bins/<arm>/{bin,data}`.

  | Arm | decode | conv | struct | prose | pp16K | pp64K |
  |---|---:|---:|---:|---:|---:|---:|
  | control `hc-base` (2) | 755.3–775.6 | 403–447 | 1,134–1,139 | 350–357 | 9,992–10,300 | 16,138–16,248 |
  | **fork defaults `hc-def` (2)** | **888.1–894.5** | 496–514 | 1,220–1,225 | 460–467 | 14,602–16,096 | 18,692–18,898 |

  +16% decode, +45–55% pp16K cold, +16% pp64K; both candidates above both controls. `--ple-io auto` picked ram
  (table 20.3 GiB, budget 42.4 GiB). **KEEP.** Bar: aktor 877.4 (passed), best public 5090 row 909.8 (not yet).
- 2026-12-06 — **nsys of `hc-def`** (`prof/b2-prof-def-*`, `kernrank.py`; profiling inflates times, ranks only):
  - prose (2.09 tok/window, 4.57 ms/window): `native_gu_multi` 0.62 ms, `hc_fused_kernel` T=2..5 together ~1.15 ms
    (14–19 µs per launch, ~70 launches), `native_down_multi` 0.37, GDN `k_mid` ~0.85, `gdn_commit_layers_dyn` 0.29.
  - struct (7.30 tok/window, 6.09 ms/window): **`hc_fused_kernel<8>` 1.76 ms (73 launches × 24.1 µs)**, `k_mid<8>`
    1.26 ms (29 × 43 µs), `native_gu_multi` 1.16, `native_down_multi` 0.64, `gdn_commit_layers_dyn` 0.43.
  - Each hc read moves ~4.5 MB of 8-bit weights (w_down 2 MB, w_up 2 MB, router 1 MB): 24 µs is ~190 GB/s, 11% of the
    measured 1,686 GB/s. It is a persistent kernel with three grid-wide dependency stages (down → up → router →
    top-k) handed on through global counters, so it is latency-bound. At ~6 µs per read the struct window would drop
    by ~1.3 ms (−21%) and the prose window by ~0.7 ms (−15%). Top kernel target.
- 2026-12-06 18:17–18:40 — **B3/B4: config levers on `hc-def`**, decode-only, seed 42, 3 reps, each bracketed by
  controls. Controls (6 legs) were tight: overall 913.0–918.4, conv 582.9–586.8, struct 1,213.9–1,220.6, prose
  471.2–476.8.

  | Lever | conv | struct | prose | overall | Verdict |
  |---|---:|---:|---:|---:|---|
  | `CUDA_MODULE_LOADING=EAGER` | 582.7 | 1,218.2 | 475.8 | 915.7 | REJECT: inside noise; cold conv rep 568 vs controls' 482–569 |
  | `--spec 4` | 551.6 | 854.4 | 468.8 | 729.7 | REJECT: struct −30% (window caps the 7-token blocks) |
  | `--spec 6` | 579.7 | 1,068.2 | 472.7 | 846.4 | REJECT: struct −12% |
  | `--spec 12` | 587.0 | 1,215.3 | 474.5 | 915.2 | REJECT: no-op (DFlash2 drafts 7-token blocks) |
  | Windows power plan Ultimate Performance (2) vs Balanced | 583.4–583.5 | 1,219.6–1,220.7 | 472.4–474.0 | 914.9–916.2 | REJECT: no change; restored Balanced |
  | `--drafter mtp` (2) | 536.5–536.8 | 682.1–682.5 | 476.6–476.7 | 627 | REJECT: prose ties DFlash2-with-policy-0, conv −8%, struct −44%; per-request drafter switching would gain nothing here |

  - The one cold effect left: the first fixture's cold rep (conv) is 482–569 vs ~585 warm, in every arm. community-1
    measures exactly that rep. Not module loading (EAGER did not fix it); likely first-use graph captures per window
    width. Worth ~1% on the community overall.
  - **Plateau:** three consecutive config levers inside noise. Next: kernel work on `hc_fused_kernel`.
- 2026-12-06 — **Exclusive-time analysis** (`excl.py`: sweep of the warm repetition's kernel intervals; time with
  exactly one kernel running). Prose window 4.54 ms: idle 0.26, overlapped 1.54, exclusive 2.83, led by `hc_fused`
  0.63, `native_gu_multi` 0.50, `k_mid` 0.35, **`q80p_rows` 0.34 + `q80p_screen` 0.18**, `native_down_multi` 0.21.
  Struct window 6.03 ms: `native_gu_multi` 0.93, `hc_fused` 0.86, `native_down_multi` 0.56, `k_mid` 0.37.
  - MoE expert GEMVs are at the bandwidth roof for the window's expert union (prose ~1.5 TB/s); only fewer drafted rows
    would shrink them. `hc_fused` is latency-bound (11–18% of bandwidth); its phases (`hc_fused_parity --a3b`, hot,
    T=8): down 0.5→6.3 µs, up →12.4, router →16.1, top-k →19.0 (T=3: 13.7 µs, of which ~4 µs top-k wait).
  - **The head screen hurts sampled windows.** On sampled rows (conv/prose, T=0.6, top-k 20) the 4-bit screen leaves
    most rows above the top-20 threshold, so the exact pass scores nearly every row after the screen read half of
    them. Probe `--exp q80p_2048=0` (b5): conv 604.6 / prose 492.8 (+3%), struct 1,179.7 (−3%).
- 2026-12-06 — **Patch: sampled windows skip the head screen** (`sampling.cpp` `head_keep()`: a sampled row returns 0,
  the exact pass alone; greedy keeps the screen; `--exp q80p_sampled=1` restores the old path). Arm `hc-v2`.
  **B6** (ABBA):

  | Arm | Harness | conv | struct | prose | overall | ms/window conv / prose |
  |---|---|---:|---:|---:|---:|---|
  | hc-def (2) | decode-only warm | 586.5–586.6 | 1,217.2–1,221.1 | 476.6–477.2 | 917.1–918.5 | 4.825 / 4.51 |
  | **hc-v2 (2)** | decode-only warm | 606.9–610.7 | 1,216.3–1,218.3 | 495.2–498.1 | **932.2–932.9** | 4.63 / 4.29 |
  | hc-def (2) | community-1 cold | 505–534 | 1,220–1,226 | 457–473 | 890.8–908.5 | |
  | **hc-v2 (2)** | community-1 cold | 556–586 | 1,219–1,224 | 471–514 | **931.2–945.6** | |

  +1.6% warm, +3.9% community; both v2 legs above both controls in both harnesses; struct unchanged. **KEEP.**
  Both v2 community legs are above the best public RTX 5090 row (909.8). conv/prose in community-1 are sampled with
  a clock seed, so more legs follow (B7) before any claim, plus the greedy parity gate.
- 2026-12-06 18:49–19:00 — **B7: parity gate and more community-1 legs.**
  - Greedy parity (`parity.py`, `parity/b7/`): 3 solo rows of 512 tokens (conv, struct, prose) and a 4-slot BGEN
    round of 256, 2,560 tokens a leg. hc-v2 default, hc-v2 `--spec 0` and stock d3ddafb4 `--spec 0` are each
    **7/7 rows identical** to stock d3ddafb4 default. Our fork changes speed, not output.
  - community-1, all legs so far: **hc-v2 (5): 915.6, 916.7, 931.2, 935.5, 945.6 (median 931.2)**; stock d3ddafb4
    (4): 755.3, 775.6, 783.5, 807.0. Every hc-v2 leg is above the best public RTX 5090 row (909.8). hc-v2 pp16K
    14,797–15,852, pp64K 18,713–19,564 vs stock 9,992–10,300 / 16,138–16,336.
  - Engine commit: `basalt-hc-5090` `4326d34a` (the measured hc-v2 binary was built from that tree before the commit,
    so its rows name d3ddafb4 with "tracked files differ"; rebuild from the commit before publishing a row).
- 2026-12-06 19:05–19:15 — **B8: c1 and c4 in server mode** (`srv_leg.sh`: `basalt serve` with `--max-context
  16384 --max-running 8 --prompt-cache 0 --answer-room 0`, aktor's `speed_receipt.py` with calibrated 8K prompts,
  greedy, 256 tokens, 3 reps; `srv_summary.py`). Medians per workload (code / prose / conv / structured):

  | Arm | c1 stream tok/s | c4 per-stream tok/s | c4 E2E aggregate tok/s | TTFT 8K c1 / c4 |
  |---|---|---|---|---|
  | stock d3ddafb4 (2) | 385–395 / 410–411 / 382–383 / 399–402 | 188–192 / 191–212 / 209–213 / 207 | 317–318 / 325–331 / 326–330 / 324–329 | 0.47 / 1.85–1.88 s |
  | **our fork hc-v2 (3)** | 460–482 / 480–492 / 484–486 / 473–480 | 212–215 / 241–244 / 236–240 / 229–235 | 336–337 / 349–352 / 346–350 / 345–347 | 0.46–0.47 / 1.84–1.86 s |
  | hc-v2 + `df2_c4_cap=16` (2) | 474–475 / 475–480 / 472–474 / 469 | 217–218 / 247–248 / 230–240 / 231–239 | 337–340 / 353 / 346–349 / 346–348 | 0.47 / 1.85 s |

  - Our fork: **c1 +19–25%, c4 per-stream +12–14%, c4 E2E +6%** (the E2E number includes four 8K prompt reads, 1.85 s
    TTFT, inside a 256-token run). TTFT at 8K is unchanged when warm.
  - `df2_c4_cap=16`: REJECT, inside noise on this harness (aktor saw +10% c4 stream on theirs).
- 2026-12-05 19:20–20:30 — **Long-context gate and comparison with the earlier sweep** with `lab-bench` (plan and
  records in `labbench/` of this repo). Greedy synthetic ledger, thinking off, 256 tokens:
  - Same session, 131K window, fork vs stock (3 reps): 16K 666.5 vs 640.6 (+4%), 128K 676.7 vs 658.6 (+3%); TTFT
    equal (0.86 / 6.98 s).
  - Fork, 524K window: 1K 747, 8K 683, 32K 734, 128K 693, 256K 689, 522K 636 tok/s (the earlier sweep: 702 / … / 652 / 649 /
    599). TTFT unchanged (34.5 s at 522K).
  - 1M (one run each, same session): fork **314.5** vs stock 244.6 tok/s (+29%; the earlier sweep's 212 was on 24 GB WSL);
    TTFT 91.7 vs 91.5 s; peak 31,627 MiB.
  - Every needle retrieved (4/4 at every length, 16K–1M). Hard ledger with thinking on correct at 114K and 1,032K
    (8/8); thinking off at 114K wrong (7/8), as in the earlier sweep.
