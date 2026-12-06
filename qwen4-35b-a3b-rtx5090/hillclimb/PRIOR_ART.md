# Basalt d3ddafb4 on RTX 5090: digest of all aktor-lab tuning receipts

I read all 31 `rtx5090-*` receipt dirs, the RTX PRO 6000 profile receipt and their nsys/ncu summaries, and checked the `--exp` keys against the d3ddafb4 source. Nothing was run; every number below comes from a receipt file, and figures I worked out myself are marked **[INFERENCE]**.

Four findings matter most for c1/c4 work:

1. **Every 5090 receipt ran at a 450 W power cap** (driver default 600 W). Your card runs at 575 W, so absolute numbers should be higher, and some levers that looked neutral were partly held back by clock droop.
2. **`hc_fused_kernel` is the biggest single kernel at c=1:** 1.03 ms of a 3.14 ms plain step, 1.26 ms of a 5.25 ms DFlash2 window. The one c=1 attack on it (200a872b) was rejected only by a whole-binary compiler gate that later receipts dropped.
3. **`--exp df2_c4_cap=16` already works on d3ddafb4:** +10.3% per-stream / +2.9% E2E at c=4.
4. **The zero-flag d3ddafb4 default runs `df2_solo_policy=1` and `q80p_2048=0`.** Every tuned 5090 recipe sets `df2_solo_policy=0,q80p_2048=1`, and policy=1 cost −7% at c=1 on an older build. Nobody re-measured this on RC2.

**Path aliases:**
- `R/` = `~/lab\.venvs\basalt-d3ddafb4\recipes\receipts\`
- `S/` = `~/lab\.venvs\basalt-d3ddafb4\src\`

Every ledger row cites its own `R/<dir>/RESULTS.md` (two dirs only have a `README.md`) unless noted.

**Harness tags used in the tables:**
- **[bx]** `bench_exact.py`: exact 8192-token prompts, 3 workloads × 3 reps × 400 tokens.
- **[sr]** `speed_receipt.py`, calibrated 8K prompts, code/prose/structured, 400 tokens.
- **[sr-i]** `speed_receipt.py --profile iterate`: code+structured (sometimes all 4 workloads), 2 reps, 200 tokens.
- **[comm]** `basalt-bench --community` (community-1 preset).
- **[dec]** `basalt-bench -t conv,struct,prose` (decode-only).

Absolute values from different harnesses are not comparable to each other.

## d3ddafb4 lineage

`9e738488` (pinned control) → … → `86e1b56d` (clean DF2 control) → `4849207c8` (wave6full) → `40b560297b` (#1263 rebase; carries the wave6 DF2 levers **[INFERENCE: branch name `rebase/qwen4-1263-dflash2-champions` + Tier-0 diff in `R/rtx5090-rebase1263-rowcost-20261204`]**) → `6bd4e414` → `6fea4593` → `1a4c7f07` → `4e74c440` (RC1) → `6278d542` (RC2) → `ce56ca55` → `d3ddafb4`.

RC2 is RC1 plus four cherry-picks (`R/rtxpro6000-rc2-unified-stack-6278d542-20261205/RESULTS.md:11-14`):
- `4cec02b5`: wide M=16/32/64 Q8_0 LM head.
- `62efa29d` (as `11875920`): Neon Strike #1.
- `d77c9e3c` + `54714cdb`: slot-0 fixes.
- `1f760013`: `MADV_RANDOM` 16 GB fix.

A grep of `S/` finds none of these Strike #2 / Callita / D-cut / q8fc / carbon2 / CR-1 symbols: `kv_expert_floor`, `hc_fused_wide`, `rec_single_seg_wide`, `q80p_center_seed`, `df2_dcut`, `df2_nvfp4_q8_fc`, `df2_while_rounds`, `dense_tc_one_splitk`. `native_q80_mma_wide_kernel` is present (`S/src/kernels/cuda/native_mmvq.cu:1889`).

---

## 1. Experiment ledger

"In d3ddafb4": **Y** = in lineage, **N** = not merged, **flag** = runtime flag only.

| # | Receipt dir (Item) | Engine commit(s) | Lever | Workload / c / ctx | Before → After | Verdict / reason | In d3ddafb4 |
|---|---|---|---|---|---|---|---|
| 1 | `rtx5090-8k-20261204` (README) | `9e738488` (`receipt.json:14`) | Baseline: MTP-8 vs plain, `--ple-io direct` vs `ram` | 8K, c1/4/8, 96 tokens out | c1 plain 228.6–230.0; c1 MTP8 code 322.2 / prose 296.5 / struct 359.0 (`results.csv`); c8 sum 653–750; native probe prose/conv/struct 285.1/303.1/402.9 | Reference only | base |
| 2 | `rtx5090-wave2-mtp-20261204` (README) | A `83afc1ce`; Opt3a `1ab56b42`, 3b `6e029797`, 3c `4fbd4461` | MTP drafter optimizations | 8K, E2E incl. prefill, c1/c4/c8 | Control 129.6/177.0/191.4; Opt3a/b/c 129.5–129.7 / 176.1–176.4 / 190.4–191.3; draft GPU 1.154 → 1.151–1.154 ms | **HELD**: no gain; 256-slot spec-8 runs not repeatable | N |
| 3 | `rtx5090-wave4-20261204` | Opt2; "fix" = `a9e11097` patch on `300a8920`; ref `9e738488` | GDN z-gate (Q6_K) parity repair; Opt1 | 8K, cold ABBA [sr], c1/c8 | **fix:** plain c1 218.21 → 227.57 (+4.29%); MTP c1 278.19 → 289.69 (+4.14%); c8 +1.14% / +0.07%. **Opt1:** c1 −3.18% / −2.19% | fix **KEEP**; Opt1 **HELD** (lost c1) | Y (as `0e5978d0`/`944a95cb`) |
| 3b | same: context probes | ref | 64K / 512K capacity | c1 | 64K prefill 17.0–17.1K tok/s, decode 216.8–282.6; 512K prefill 13.8–14.1K, decode 168.0–249.5 (int8 direct spec8 249.53, 27,434 MiB) | info | — |
| 4 | `rtx5090-dflash2-wave4-20261204` | `86e1b56d` → `4849207c8` (wave6full) | Stack: graphed DF2 tap/commit; GDN/QSA; inter-window gap fix; block policy; SM120 TMA+MMA experts (`d44b3143`); q80p 4+4 LM-head screen; int8 KV | 8K cold A/B/A, ram+fp16 | c1 365.5 → **391.93** (+7.23%); c4 agg +11.61%; c8 +3.42%. ram+int8 c1 **428.55**, direct+int8 **426.25** (plain 245.37); 64K 425.48; 512K 335.41; solo acceptance 54–63% | **KEEP (winner)** | Y |
| 4a | sub-arms | `0151dc5a9`, `7ade19ca`, `6a470ab10`, wave5 `7466b6e8` | HC8; HC8 without `mixed_tap`; 4-warp GU; DF2 policy sweep | 8K c1/c8 | hc −1.8% (374.79 vs 381.61); stack1 acceptance collapses to 9–27% (210.97); combo −5..8 tok/s c8; `df2_solo_policy=0` 387.03 vs 365.97; `df2_fixed_win=1` 312.18; `df2_row_cost` 0.005 → 327.29, 0.0 → 312.20; `df2_max_t` 24/32 → c8 386.97/388.37; int8 KV 424.02 (+9.5%); direct+fp16 378.11 (−2.3%) | policy=0 **KEEP**; rest **REJECT** | policy flag |
| 5 | `rtx5090-wave67-screen-20261204` | `3075c5f2`, `92d60d8e`, `f13df5e2` vs `4849207c8` | wave7 hybrid VRAM-TMA dispatch; wave6 TMA standalone; carbon2 (WHILE / adaptive / DDTree) | 8K [bx] c1/4/8 | Champion 425.59/402.02/434.92. wave7 396.89 c1 (+1.37% vs own parent, −1.85% c4); TMA −0.4% c1 / +1.4% c4 / +1.6% c8 vs parent; carbon2 421.3–424.2 c1 (neutral); DDTree aborts (`commit count out of range`) | all **REJECT** | N |
| 6 | `rtx5090-rebase1263-rowcost-20261204` (#4) | sweep on `4849207c8`; rebase `40b560297b` | (a) `df2_row_cost` with `solo_policy=1`; (b) #1263 rebase | 8K [bx] | (a) control c1 425.68; 0.035 −7.0%, 0.025 −9.1%, 0.020 −10.4%, 0.015 −12.1%, 0.050 −4.9%, 0.080 −2.1%; cost = 2× offered drafts for the same accepted. (b) c1 425.21 → **609.60** (+43.4%), c4 474.61 (+18.2%), c8 525.50 (+21.1%); t=40 c8 549.73; `q80p_2048=1` +0.5%; `a3b_down_stream_min=1` −3.4%, `=1e6` −0.8%; acceptance 54% / dl 2.8 vs 63% / 2.9 | (a) **REJECT**; (b) **PROMOTE** (gain is per-round time; #1263 ≠ 9e738488 oracle, 324/1024) | Y |
| 7 | `rtx5090-rebase1263-carbon2-20261204` (#8) | `60b5cf6c73` vs `40b56029` | WHILE loop + PLE GPU gather; DDTree; adaptive concurrency | 8K [bx] | Champion t=8 607.11/478.80/525.73; t=40 607.83/485.12/546.78; WHILE mapped 603.63 (−0.6%); adaptive 602.78/483.81/547.66; DDTree with off-by-one patch: 849/1024 parity, −30.3% c1 | **REJECT** (no gain; DDTree incorrect) | N |
| 8 | `rtx5090-rebase1263-wave8-kbt16-20261204` (#26) | `6bd4e414` vs `40b56029` | kBT=16/64 small-M `fp4_dense` TMA tiles + A3B `hc_fused` router + `zero_slot` drain | 8K [sr] and [bx] | [sr] c1 decode t8 514.39 → 576.05 (+12.0%); t40 527.92 → 574.35 (+8.8%); t40+q80p 536.35 → **589.14** (+9.8%); E2E +5.0..+6.6%. [bx] c1 t8 606.18 → 646.40, t40+q80p **658.56** (+9.0%); c8 t40 −0.44% (5 pairs) | **PROMOTE** | Y |
| 9 | `rtx5090-wave8-hcfused-200a872b-20261204` (#85) | `200a872b` vs `aa57fa50` | Persistent TMA + `mma.f16` HC fused kernel for A3B | — | Not measured | **REJECT at Tier-0**: whole-engine ptxas violations in *untouched* TUs; the isolated HC TU passed (252 regs, ≤100,864 B SMEM) | N |
| 10 | `rtx5090-wave8-main-6fea4593-20261204` (#69) | `6fea4593` vs `6bd4e414` | Rebase onto upstream main `9de6226b` | 8K, DF2 t40 | [bx] c1 660.40 → 659.78 (4.445 → 4.450 ms/win; acceptance 68.9%, dl 2.935); [sr] c1 580.84 → 575.77 (acc 62.9%, dl 2.66); spec0 c1 332.46 → 332.41 (3.008 ms); c=64 SIGSEGV fixed | **KEEP** (neutral + fix) | Y |
| 11 | `rtx5090-optbot76-qsa2blk-1a4c7f07-20261204` (#77) | `1a4c7f07` vs `6fea4593` | QSA int8 two-block prompt attention (dyn SMEM 76,304 → 42,512 B) | prefill 32K / 131K; 8K decode | Prefill 32K 18,066 → **18,388** (+1.78%); 131K 17,481 → 17,787 (+1.75%); c1 decode −0.37%, E2E +0.56% | **KEEP** | Y |
| 12 | `rtx5090-rc1-unified-4e74c440-20261204` (#91) | `4e74c440` vs `1a4c7f07` | RC1 (A3B width fixes, device-planned tail, pinned misses, batched-parity grouping) | 8K [sr]; prefill | c1 580.1 → 575.9 (−0.72%, noise); acc 58.3%, dl 2.82, 4.94 ms/win; prefill 32K 18,348 → 18,358, 131K 17,771 → 17,770 | **KEEP** (inactive at full residency) | Y |
| 13 | `rtx5090-rc1-high-conc-profile-20261204` (#98) | `4e74c440` | Sweep c=1..64 + nsys | 8K / 2K, max-running 64 | DF2 c1 526.7 vs plain 333.1; DF2 c4 E2E 622.7 vs 555.7 (+12.0%); DF2 falls below plain from c=8 | profile → queue cards 002–006 | — |
| 14 | `rtx5090-rc1-resident-plan-o-n-20261204` (#129) | `849ba39e` vs `4e74c440` | O(n) resident expert planner | parity only | 16,512/16,512 matched | **HOLD**: found the shared slot-0 cross-width bug (760 vs 32 first token) | N |
| 15 | `rtx5090-rc1-resident-plan-o-n-abba-20261204` (#151) | same | same | 8K/2K [sr-i] | DF2 c1 638.63 → 635.12 (−0.55%); plain c1 −0.55%; 2K c32/c64 +0.71% / +0.75% | **REJECT** (neutral) | N |
| 16 | `rtx5090-rc1-dense-shared-wide-m64-20261204` (#135) | `5e7b1b14` vs `4e74c440` | Dense/shared wide-M GEMM | 8K/2K [sr-i] | plain c1 332.99 → 335.63 (+0.80%); DF2 c1 −0.26%; c16 −3.82%, c32 −4.79%, 2K c64 −5.63% | **REJECT** (wide-c loss; GCC15 vs GCC13 toolchain confound) | N |
| 17 | `rtx5090-rc2-optbot146-hc115-dense118-fix-20261204` (#158) | `bded1f50` vs `4e74c440` | `dense_tc` one_ok SMEM + `hc_fused` wide lbar (T≥25 gate) | 8K/2K [sr-i] | plain c1 +0.92%; DF2 c1 634.6 → 643.8 (+1.40%); c32 −3.94% / 2K c32 −3.16% | **REJECT** (c32 only; c1 gain under the +3% bar) | N |
| 18 | `rtx5090-rc1-slot0-admission-fix-20261204` (#164) | `d77c9e3c` vs `4e74c440` | Host-only slot-0 deferred-commit drain | 8K [sr-i] | Parity 3/128 → 128/128; plain flat; DF2 c1 639.6 → 570.0 (**−10.89%**); acceptance 62% → 55–58% | **HOLD** on 5090; later shown a **false alarm** (RC1 baseline leaked PLE state, `R/rtxpro6000-optbot176-slot0-fix-54714cdb-20261205/RESULTS.md:5`) | Y (with `54714cdb`) |
| 19 | `rtx5090-neon-strike1-62efa29d-20261204` (#175) | `62efa29d` vs `4e74c440` | Strike #1, 4 pillars: (1) all-resident HC-read fusion + parallel shared expert + `combine4_pdl` + 39 PDL2 overlaps (−160 launches/window); (2) async PLE staging; (3) `k_mid<8>`; (4) fused DF2 commit+draft graph | 8K cold ABBA | DF2 c1 HTTP 588.13 → **603.84** (+2.67%); engine 573.12 → 590.89 (+3.10%); 4.867 → **4.712** ms/win; pillar 3 alone −0.045 ms/win. Plain c1 334.27 → **347.34** (+3.91%; 2.992 → 2.881 ms/tok). Plain c8 +5.54%. SM clock −37.5 MHz at the 450 W cap | **KEEP** | Y (`11875920`) |
| 20 | `rtx5090-neon-strike2-9fcf99f2-20261204` (#183) | `9fcf99f2` vs `4e74c440` | High-c fusion (`hc_fused_wide` M≥32, wide head/dense, `rec_single_seg_wide`); sync/graph collapse; `df2_busy_slots=8` default; `kv_expert_floor=-1` | 8K/2K [sr-i] | c1 plain −0.36%; DF2 c1 5.126 → 5.114 ms/win; DF2 c4 +1.98% stream / +0.63% E2E; DF2 c32 +8.10%; plain c32 +5.72%; 2K c64 +7.34%; 8K c64 DF2 E2E +18.39% | **KEEP** (high-c) | **N** |
| 21 | `rtx5090-neon-a112-shread-natxq-1e0c6ed9-20261205` (#193) | `1e0c6ed9` vs `4e74c440` | Decoupled resident `sh_read` + `nat_xq` (−160 launches/window) | 8K [sr-i] | plain c1 333.65 → 345.87 (+3.66%; 3.010 → 2.902 ms/tok); DF2 c1 623.43 → 645.50 (+3.54%; 5.171 → 5.047 ms/win); DF2 c4 +1.63%; DF2 c8 +2.72%; plain c8 +4.54% | **KEEP**, not champion (same mechanism as Strike #1 pillar 1) | ≈Y (via Strike #1) |
| 22 | `rtx5090-callita-ple-io-ram-20261205` (#211) | `4e74c440` | B: `--ple-io ram`; C: + `df2_c4_cap=8,df2_busy_slots=8` | 8K [sr-i] c1..64 | B: plain c1 +0.50%; DF2 c4–32 +0.5..+1.1%; DF2 c1 inconclusive (A spread 3.11%). C: c4 **+7.58%** stream / +3.27% E2E; c8 −1.61% | B **KEEP** (zero-compile; 20.27 GiB host RAM); C **CONDITIONAL** | flag |
| 23 | `rtx5090-optbot174-df2-dcut-55cecfda-20261205` (#218) | `55cecfda` vs `4e74c440` | `df2_dcut=1` adaptive verify width (port of sglang#55442) | 8K [sr-i] A/B/A | c1 inactive (−0.38%); c4 stream×c +9.98% (+6.14% vs best A), E2E +2.50%; c8 −3.05%; c16 −2.46%; c32 +2.41%. c4 acc 54.5 → 78.0%, dl 2.97 → 2.04, 22.73 → 15.32 ms/win | **CONDITIONAL** (cost model tuned on PRO 4500) | N |
| 24 | `rtx5090-optbot188-df2-nvfp4-q8fc-003700a9-20261205` (#202) | `003700a9` | `df2_nvfp4_q8_fc=1` (Q8_0 drafter fc/conv planes, −28.12 MiB) | 8K [sr-i] c1/c8 | c1 590.00 → 586.64 (−0.57%); 5.047 → 5.027 ms/win; dl 2.925 → 2.900; c8 −0.06% | **CONDITIONAL / reject default on 5090** | N |
| 25 | `rtx5090-optbot203-enntity-gptq-nvfp4-20261205` (#221) | `4e74c440` + converter `8ebdcf00` | Enntity GPTQ NVFP4 pack | 8K [sr-i] | plain c1 +0.2..+0.5%; DF2 struct c1 685.64 → 534.17 (−22.1%); dl 2.98 → 2.35; acc 59% → 47%; Q8_0-dense variant −4% plain c1 | **REJECT** (drafter mismatch; no quality gain) | N |
| 26 | `rtx5090-community1-rc2-vs-main-85d2c860-20261205` (#234) | `6278d542` vs main `9de6226b27` | community-1 preset; drafter selection | [comm] / [dec] | RC2 default 356.5 (no drafting) vs main 789.9. [dec] RC2 `--drafter dflash2-nvfp4` 901.5 vs 789.2 (+14.2%); struct 1,197.5 vs 1,039.3; struct window 6.15 vs 7.0 ms. MTP on pinned pack: prose 502.8 / conv 539.3 / struct 691.0 | **CONDITIONAL** → led to d3ddafb4 | — |
| 27 | `rtx5090-rc2-auto-df2-default-vs-main-85d2c860-20261205` (#244) | **`d3ddafb4`** vs main | Auto `dflash2-nvfp4` default (`cli/drafter_default.hpp`) | [comm] cold ABBA | **877.4** vs 791.3 (+10.9%); prose 454.2 / conv 531.2 / struct 1,190.9; acceptance 37.6 / 91.7 / 29.6%; dl 4.8 / 6.9 / 4.3; pp16K 17,789, pp64K 18,528 | **PASS** | = d3ddafb4 |
| 28 | `rtx5090-callita-perflag-abba-f8139c09-20261205` (#252) | `f8139c09` vs `4e74c440` | Callita flags | 8K [sr-i] | `q80p_center_seed` DF2 c1 **+6.65%** (A spread 5.87%; 5.068 → 4.936 ms/win). screen+seed: c4 +1.93%, c8 +2.33%, c1 −1.59%. `fp4_head_evict` c1 −2.05%. reorder+upload +1.17% (split). All five: c1 +4.05%, c4 +2.09%, c8 +1.99% | seed **KEEP**; pair **KEEP**; evict **REJECT**; reorder/upload **INCONCLUSIVE** | N |
| 29 | `rtx5090-df2-window-cap-736b4dec-sm120-20261205` (#263) | `736b4dec` vs `6278d542` | `df2_c4_cap=16` (= `kVerifyDmMaxRows`) | 8K [sr-i] | DF2 c1 −0.79% (noise); c4 **+10.32%** stream / **+2.89%** E2E; c8 +2.62% / +1.49%; plain c8 −0.37% | **KEEP as flag** (the 736b4dec default is sm_121-only) | **flag exists** |
| 30 | `rtx5090-df2-cap16-highc-736b4dec-sm120-20261205` (#282) | same, max-running 64 | cap16 at c4..64, per workload | 8K [sr-i] | c4 stream: prose +13.65%, conv +7.75%, code +14.47%, struct +11.64%; E2E +3.2..+4.6%; struct c16 −6.97% stream | **PASS** (GO for a ≥160-SM default; not implemented) | flag |
| 31 | `rtx5090-optbot201-cr1-smalln-gemv-gates-59d80849-160sm-20261205` (#292) | `59d80849` vs `e9cbba9f` | B1 `dense_tc_one_splitk=1`; B2 `gates_wide_grid=1` | 8K [sr-i], 4 workloads | B1 c1 spec0 −1.16..−1.48%; Q6_K one-tile GPU time +18% (74.8 → 88.5 ms). B2 c1 flat; spec0 c4 +0.7..+2.0%; c8 +0.9..+1.5% | B1/B12 **REJECT**; B2 **KEEP-CONDITIONAL** | N |

---

## 2. Where the time goes at c=1 on the RTX 5090

**Source:** RC1 `4e74c440`, 8K, `--max-running 64`, 1024-token generations. Files:
- `R/rtx5090-rc1-high-conc-profile-20261204/nsys/{plain-8k,df2-8k}/c1_summary.json`
- `R/rtx5090-rc1-high-conc-profile-20261204/nsys/perwin_summary.json`
- `R/rtx5090-rc1-high-conc-profile-20261204/RESULTS.md` (§B.3/B.4)

How to read it:
- ms per window = bucket_ms ÷ windows (965.5 plain, 577 DF2) **[derived]**.
- The % column is share of *summed* kernel time. Kernels run on several streams, so the summed time is 1.50× (plain) and 1.39× (DF2) the wall time.
- d3ddafb4 is faster than this profile: Strike #1 removes about 0.11 ms/token on plain and 0.156 ms per DF2 window (row 19). The wide LM head only helps at M > 8.

| Bucket | Plain c1: ms/window | % | DF2 c1: ms/window | % | Main kernels (ms/window) |
|---|---:|---:|---:|---:|---|
| MoE NVFP4 GEMM + plan | 0.929 | 19.8 | 1.403 | 19.3 | `native_gu_multi` 0.36 / 0.70; `native_down_multi` 0.23 / 0.39; swiglu 0.20 / 0.16; `resident_plan` 0.10 / 0.11 |
| Router + `hc_fused` | 1.160 | 24.7 | 1.480 | 20.3 | **`hc_fused_kernel` 1.03 / 1.26** (81 launches, 12.7 / 15.6 µs each); router BF16 0.13 / 0.22 |
| GDN (linear attention) | 0.869 | 18.5 | 1.210 | 16.6 | `k_mid` 0.74 / 0.61; DF2 accept replay `gdn_commit_layers_dyn` 0.33 |
| QSA full attention (8K) | 0.470 | 10.0 | 0.551 | 7.6 | `attn_chunk_v2`, `attn_merge_v2`, `block_topk`, `kv_post` |
| Dense projections + LM head | 1.119 | 23.8 | 1.623 | 22.3 | Q6_K mmvq 0.40 / 0.41; LM head 0.325 / 0.389; `dense_tc_one` 0.22 / 0.37; `qproj_half` 0.18 / 0.22 |
| DFlash2 drafter (side stream) | — | — | 0.832 | 11.4 | `wgemm` 0.445; `fp4_dense` 0.184; `decode_mma` 0.10; `norm_pack` 0.03 |
| Norms / elementwise / sync | 0.152 | 3.2 | 0.185 | 2.5 | `wait_flag_ge` 0.071 (DF2) |
| **Summed kernel time** | 4.700 | | 7.285 | | 788 / 898 kernels per window |
| **Traced cycle** (engine, uninstrumented) | **3.138** (3.01) | | **5.247** (4.77; dl 2.50) | | |
| GPU busy | 94.84% | | 92.17% | | |
| Idle per window | 0.162 ms (5.2%) | | 0.411 ms (7.8%) | | Plain: gaps ≥100 µs only 2.8 ms per 3 s; p50 gap 0.51 µs, p99 13.9 µs. DF2: gaps ≥100 µs 124 ms per 3 s (4.1%) |
| Host API per window | 2 graph launches, 1 stream sync | | 4 graph launches, 2 stream syncs | | |

- **Exclusive (critical-path) time** was only published for c=32 and 2K c=64 (`RESULTS.md` §B.4):
  - The LM head, `dense_tc_pair` and `attn_chunk_v2` are 100% exclusive.
  - `hc_fused` is 30–37% exclusive.
  - The drafter's `wgemm`/`norm_pack` are ≤1% exclusive, so drafter work is mostly hidden.
- **c=4/c=8 (nearest available to c4; no c=4 nsys exists):**
  - DF2 c=8: traced cycle 24.29 ms (engine 18.41 ms). Shares: dense+head 33.5%, MoE 24.1%, router+hc 21.5%, DF2 9.8%. 63 graph instantiations per 3 s from drafter graph-cache churn.
  - Plain c=8: cycle 8.10 ms.
  - Engine numbers at c=4: DF2 11.81 ms per window for 18.1 rows (dl 2.83, acc 49.6%); plain 5.23 ms.
  - Verify cost grows by about **0.45–0.5 ms per extra verify row** on a ~3.2 ms fixed base.
- **Longer context:** no 5090 nsys above 8K. Decode rates only: DF2 64K 425.48 / 512K 335.41; plain 240.53 / 216.85 (`R/rtx5090-dflash2-wave4-20261204`).
- **PRO 6000 cross-check** (`R/rtxpro6000-rc1-high-conc-profile-4e74c440-20261204/RESULTS.md` §A.3; `nsys/decode_breakdown_clean.json`):
  - df2_c1 shares of kernel time: Dense/Shared 32.2%, MoE 21.1%, HC/norms 17.2%, Other 11.4%, GDN 9.0%, LM head 4.3%, QSA 4.3%, DF2 0.5%.
  - **Host/graph gap was 23.8% of wall time** (BGEN-driven, `cudaGraphLaunch` ~284 µs average). That card ran a different bucket map and workload, so the numbers are not directly comparable.
- **Prefill kernel ranking** (RC2-era parent `e9cbba9f`; mixed session of 13 × 8K prompts + short decode; `R/rtx5090-optbot201-…/nsys/A-spec0/kern_sum.csv`):
  - cutlass f16 GEMM 16.1%, `prompt_attn_warp` 8.5%, `gr_write_norm_rs` 7.5%, FP4 `batch_gemm` 6.5% + 4.8%, nvjet 5.3%, `gr_up_mix` 4.8%, `gdn_chunk` 4.0%.

## 3. Measured efficiency

- **No per-kernel DRAM counters exist on any card:**
  - 5090: `ncu` fails with `ERR_NVGPUCTRPERM` (`RmProfilingAdminOnly: 1`, no sudo) (`R/rtx5090-rc1-high-conc-profile-20261204/ncu/ncu_probe_summary.txt`).
  - PRO 6000: `ncu` under sudo fails with a CUPTI "Unknown error" on PDL graphs (`R/rtxpro6000-rc1-high-conc-profile-…/ncu/hc_fused.ncu.csv`).
- **Measured bandwidth:**
  - `native_grouped_parity --wide 8 --a3b`: **1,438 GB/s** (80% of 1,792) (`R/rtx5090-dflash2-wave4-20261204` parity table).
  - PRO 6000 c=64: 2,137 tok/s, which is **29.3%** of the 7,284 tok/s routed-weight roof (PRO 6000 receipt §A.1).
- **Derived from nsys durations [INFERENCE]:**
  - Q8_0 LM head (248,320 × 2048 → 540 MB): `native_small_q80` 324.9 µs → ~1.66 TB/s (**~93%**); 338 µs in the DF2 run → ~89%. It is bandwidth-bound; only reading fewer bytes (q80p bit planes) helps.
  - Multi-row `native_q80_mma`: 443–510 µs → 1.06–1.22 TB/s.
  - MoE gate-up at c=1 (8 × 1.18 MB per the receipt's expert size): 9.0 µs → ~1.05 TB/s (~59%).
  - MoE down (8 × ~0.59 MB): 5.7 µs → ~0.83 TB/s (~46%).
- **Roofline check that matched measurement:** dropping 28 MiB of drafter reads should save 0.0157 ms per window; measured −0.020 ms at c=1 (`R/rtx5090-optbot188-…`).
- **Occupancy** (`R/rtx5090-rc1-high-conc-profile-20261204/sass/`, `RESULTS.md` §B.4/B.6):
  - `hc_fused` 212 regs (143 in plain c=1) + 100,352 B dynamic SMEM → 1 CTA/SM.
  - `native_gu_stream` 244 regs, 1 CTA/SM; `native_down_stream` 115 regs, 2 CTA/SM.
  - `rec_split_seg` has a 24–208 B stack frame (no local spill).
  - LM head 80 regs / 17,920 B SMEM.
- **ptxas gate violations:**
  - The strict zero-stack/zero-spill gate fails on every build: 783 (`R/rtx5090-wave67-…`), 818 (`40b56029`) vs 817 (`af7153c7`), 762 (37,008 B spill stores / 20,456 B stack, `R/rtx5090-optbot201-…`), **769 on d3ddafb4** (92 of them in RC2's own `dec_moe` kernels, `R/rtx5090-rc2-auto-df2-…`).
  - Specific kernels: `native_down_multi_kernel<6|7>` spills 16 → 48 B (stack 8 → 16 B); `q80p_rows/screen_kernel<64,…>` 8 B stack + 8–16 spill instructions; `native_q6_k_staged_kernel<8,7>` 272 B stack / 368 B spill stores / 448 B spill loads (`R/rtx5090-wave8-hcfused-…`).
  - New RC2 kernels are clean: `native_q80_mma_wide` 210 regs, `combine4_pdl` 64–70 regs, both 0 spill.
- **Power and clocks:**
  - Every 5090 leg was capped at 450 W, with active medians of 444–450 W.
  - Strike #1 DF2 c=1 dropped the SM clock by 37.5 MHz (2,838.5 → 2,801 MHz); clock-normalized gain ~+4.6% vs +3.3% measured.
  - Strike #2 at 2K c64 ran 85–105 MHz higher.

## 4. `--exp` keys in d3ddafb4

`exp_flag(name, def)` is a map lookup over `--exp` values (`S/include/basalt/core/diag.hpp:31`).

| Key | Default | Location | What it does | Best on 5090 (receipt) |
|---|---|---|---|---|
| `df2_max_t` | 40 | `serve/verify.cpp:176` | Verifier max rows for batched DF2 windows, clamped to [ver_max_t, 64]; only when `df2_on && batch > 0` | 40 at 8K (c4 +1.3–2.9%, c8 +3.4–4.6% vs 8; c1 unchanged; #4/#8); 8 was used for 64K/512K |
| `df2_solo_policy` | **1** | `serve/qfn_serve.cpp:45` → `qfn_session.cpp:305` | Solo, all-resident: picks window T maximizing expected tokens ÷ (1 + row_cost·(T−1)); 0 = full window | **0** (policy=1 −7.0% c1, #4; 387.03 vs 365.97, wave4). Not re-measured on RC2 |
| `df2_row_cost` | 0.035 | `qfn_serve.cpp:47` | Per-row cost in the policy above (inert when policy=0) | Every value 0.015–0.080 lost to policy=0 (−2.1..−12.1%) |
| `df2_solo_drafts` | 1 | `qfn_session.cpp:211`, `qfn_solo.cpp:179` | Solo + all-resident: always request S−1 drafts | no sweep |
| `df2_fixed_win` | 0 | `qfn_session.cpp:301` | >0 forces a fixed window (1 → S, else min(S, N)) | 1 was −19% (312.18, wave4) |
| `df2_measured` | 0 | `qfn_session.cpp:45` | >0 lets DF2 rounds use measured-cost grouping (`batch_round.cpp:821,910`) | no receipt |
| `df2_c4_cap` / `df2_c8_cap` | 0 / 0 | `qfn_session.cpp:37-38` | Caps batched DF2 round rows at max(slots, cap) when ≥4 (resp. ≥8) slots are active | **c4_cap=16**: c4 +10.3% / +2.9% E2E (#263/#282); c4_cap=8 + busy8: c4 +7.6%, c8 −1.6% (#211) |
| `df2_busy_slots` / `df2_busy_window` | 0 on sm_120 (8 on sm_121) / 1 | `qfn_serve.cpp:56-57`, `qfn_session.cpp:49,136` | At ≥N running slots, DF2 window = `busy_window` rows; window ≤1 skips the DF2 commit (plain fallback) | 8/1 helps at c≥16 (Strike #2); hurts c8 on RC1 |
| `df2_full_graph` | 1 | `decode/dflash2_nvfp4.cpp:1070,1173` | 0 replays drafter layers eagerly instead of as a CUDA graph (GB10 toggle) | 1 |
| `df2_fuse_commit_draft` | 1 | `dflash2_nvfp4.cpp:1071` | Strike #1 pillar 4: solo commit + draft_begin in one graph | 1 (part of +3.3% window rate) |
| `dflash2_causal` | pack's `is_causal` | `dflash2_nvfp4.cpp:405` | Overrides drafter attention causality | default |
| `q80p_2048` | **0** | `load/qfn_run.cpp:104` | 2048-wide Q8_0 head in 4+4 bit planes (screen + draft-seeded exact threshold); ignored beside MTP or the BF16 drafter | **1** (+2.6% calibrated / +1.2% [bx] c1 on 6bd4e414; +0.5% on 40b56029) |
| `a3b_down_stream_min` | 65 | `kernels/cuda/iq_kernels.cu:3800` | Min entries (rows × experts) before the A3B 2048×512 down projection uses the TMA+MMA stream kernel | 65 (=1 costs −3.4% c1; =1e6 −0.8%) |
| `mid_max_t` | 8 here (n_embd = 2048) | `decode/verify/lifecycle.cpp:345-346` | Max T for the persistent `k_mid` GDN mid-chain kernel | 8 (vs 4: −0.045 ms/window) |
| `host_moe_plan` | 0 | `decode/verify/expert_resources.cpp:83` | Forces host-planned MoE tail; only matters at partial residency | n/a |
| `beside_loan` | 0 | `serve/qfn_read.cpp:156` | Prefill beside decoding slots lends cache slots even when there is room (A/B aid) | n/a |
| `qsa_select_3x` / `qsa_two_pass_check` | 0 / 0 | `prefill/qsa.cpp:100-101`, `prefill/run.cpp:59` | QSA prefill block selection all in 3xTF32 / cross-check the two-pass result | n/a |
| `gb10_mapped_ple` | 0 | `decode/verify/record_inputs.cpp:26` | sm_121 only | n/a |
| `host_ev`, `spec_log`, `concur9_logit_hash` | 0 | `lifecycle.cpp:298`, `mtp/head.cpp:157`, `qfn_serve.cpp:87` | Diagnostics | — |

**Receipt-only keys, absent from d3ddafb4 (need a port):**

| Key | Branch | Result on 5090 |
|---|---|---|
| `df2_dcut` | `55cecfda` | c4 +6–10% stream; c8/c16 −2.5..−3% |
| `kv_expert_floor` (−1 auto) | `9fcf99f2` | needed for 8K c64 |
| `q80p_center_seed=1` | `f8139c09` | DF2 c1 +6.65% (noisy) |
| `batch_vhead_screen=1` | `f8139c09` | c4/c8 +2%, c1 −1.6%; only together with the seed flag |
| `fp4_head_evict` | `f8139c09` | rejected |
| `df2_reorder_sel`, `df2_graph_upload` | `f8139c09` | inconclusive |
| `df2_nvfp4_q8_fc` | `003700a9` | −0.57% c1 |
| `df2_while_rounds`, `ple_gpu_gather`, `df2_adaptive`, `df2_row_budget`, `df2_tree_nodes`, `df2_tree_min_p` | carbon2 | neutral, or broken (DDTree) |
| `dense_tc_one_splitk`, `gates_wide_grid` | `59d80849` | split-K −1.5% c1; gates_wide +0.7–2% plain c4/c8 |
| `df2_nvfp4_head_screen` | `c05ea5b2` | PRO 4500: c1 neutral, c8 −3.3% |

## 5. Open levers

**Listed by the authors as next / queued / untested:**
1. **Turn on `df2_c4_cap=16` by default for ≥160-SM sm_120 cards** (#282 says GO; not implemented). On d3ddafb4 it is usable as a flag today (#263). Caveat: structured output at c16 −7%.
2. **Calibrate D-cut for the 5090** (higher knee / lower `t_comp`) or exclude batch sizes 8/16. Its c4 win (+6–10% stream) already holds (#218).
3. **DF2 draft width `--spec 3/4` vs 8 at c=1.** On PRO 4500 with d3ddafb4: +3.4–3.7% on the prose+code+conv mean; verify cost 7.3–7.9 ms vs 9.2 ms at s8; a qualify ABBA is queued (`R/rtxpro4500-draft-width-sweep-d3ddafb4-sm120-20261205/RESULTS.md`). Untested on 5090, where verify cost stays flatter past 8 rows.
4. **Adaptive MTP vs DFlash2 per workload.** MTP wins prose and conv on cold community-1: prose 502.8 vs 454.2, conv 539.3 vs 531.2 (#234, README).
5. **Port the Callita seed + screen pair to RC2.** Recommended stack: `q80p_center_seed=1,batch_vhead_screen=1` + `df2_c4_cap=8,df2_busy_slots=8` (#252).
6. **Merge Strike #2** for c4 (DF2 c4 +1.98%; PRO 6000 Tier-3 queued). A112 is also queued but overlaps Strike #1.
7. **Profile queue cards** (#98 §B.7):
   - 002: `hc_fused` M=16/32/64 tiling.
   - 004: GDN `rec_split_seg` + `dense_tc_pair` M64.
   - 005/006: done via Strike #2, which is not in d3ddafb4.
8. **Fix DDTree tree verify/compaction.** The off-by-one is known, but the patched tree path is still parity-dirty and −30% (#8).
9. **Prefill is largely unexplored on 5090:** only the QSA two-block change (+1.8%) was tried; most receipts skip prefill by owner policy.

**Rejected for reasons that may not apply to c1/c4 at 575 W:**
- **200a872b, the persistent TMA `hc_fused` kernel (#85):** rejected by violations in untouched TUs. Later receipts switched to a *differential* Tier-0 gate, and `hc_fused` is the #1 kernel at c=1 (~1.0–1.3 ms per window).
- **bded1f50 (#158):** DF2 c1 +1.40%, plain c1 +0.92%; rejected only for a c32 regression.
- **Callita `batch_vhead_screen` and RC1 `c4_cap=8 + busy8`:** rejected for c=1 or c=8 losses; both gain at c=4.
- **Wave-7 hybrid (#5):** c1 +1.37% over its own parent, but on an old base.
- **PRO 4500-only rejections:** `df2_c4_cap` (82 SMs) and the D-cut constants were tuned or rejected there; the 5090 gains from both.
- **All 5090 receipts ran at 450 W.** Fusion levers lost clock to the cap (Strike #1). At 575 W, near-neutral fusions (wave7 hybrid; `q80p_2048` +0.5% on 40b56029) may come out differently.
- **Zero-flag d3ddafb4 runs `df2_solo_policy=1`, `q80p_2048=0`, `--ple-io direct`** (community engine args are only `--gpu 0 --max-context 66661 --kv int8`). The 5090 recipe flags `df2_solo_policy=0,q80p_2048=1` plus `--ple-io ram` were never A/B'd on the community preset **[INFERENCE: cheap first experiment]**.
- **Item #164's −10.89% DF2 c1** was a baseline artifact, not a real regression (PRO 6000 #192).
- **Do not retry (with reasons):** `df2_row_cost` sweep, `df2_fixed_win`, `fp4_head_evict`, `df2_nvfp4_q8_fc`, Split-K `dense_tc_one`, dense/shared wide-M64, the O(n) planner, carbon2 WHILE/adaptive, the Enntity pack, MTP Opt3a/b/c, wave4 Opt1, HC8.

## 6. Harness facts (for exact reproduction)

**Host they used:**
- RTX 5090 box: Ryzen 9 9950X, 94 GiB RAM, driver 610.43.02, CUDA 13.3, PCIe 5.0 x16, power limit **450 W**, stock clocks, Debian 13 (glibc 2.41).
- Binaries were built in `nvidia/cuda:13.0.2-devel-ubuntu24.04` (GCC 13.3), or run inside `ubuntu:26.04` when built on the PRO 6000 box (glibc 2.43).
- Build flags: `-DBASALT_MODELS=qwen4exp`, `sm_120a`, and `-Xptxas=-v` for Tier-0 (`R/rtx5090-df2-window-cap-…`, `R/rtx5090-rc2-auto-df2-…`).

**community-1 run:**
```
basalt-bench --community --model PACK --submitter SUB --community-dir DIR \
  --fixtures <fixtures/bench> --logs DIR
```
- The preset fixes engine args to `--gpu 0 --max-context 66661 --kv int8`.
- Fixtures are `S/data/bench/{conv,struct,prose,prefill}.ids`. conv and prose are sampled at T=0.6 with a clock seed; struct is greedy. Prefill is reported as pp16K/pp64K.
- Every decode set and every prefill runs in a fresh engine process. Leg order A1 → B1 → B2 → A2.
- Prime the page cache first (`cat pack > /dev/null`) and sample `nvidia-smi` every 500 ms.
- Script: `R/rtx5090-rc2-auto-df2-default-vs-main-85d2c860-20261205/harness/run-59a793.sh`.

**Decode-only run:**
```
basalt-bench --model PACK -t conv,struct,prose -o json --fixtures … --logs … \
  -- --gpu 0 --max-context 66661 --kv int8 [--drafter dflash2-nvfp4]
```
The engine stays warm across fixtures, so absolute values are not comparable to community rows (`R/rtx5090-community1-…/harness/run-2a16d9.sh`).

**Parity:** `parity-507a4a.py` (same dir as run-59a793.sh).
- Fresh `basalt --serve` (stdin wire) with `--kv int8 --max-context 8704 --prompt-cache 0 --max-running 4 --eos-ids 2147483647`.
- 7 solo rows `GEN n temperature=0 seed=42 <ids>`: conv/struct/prose/code at 512 tokens; 8192-code/prose/structured at 256 tokens.
- Plus one 4-slot `BGEN i 256 … more=1` round: 11 rows / 3,840 tokens per leg.
- Compares default vs `--drafter dflash2-nvfp4` vs `--spec 0`, then gates with `fast_gate.py --tier 1 --parity-first --quality-mode exact`. Wire tokens: READY / T / DONE / BADM / BT / BDONE / ERR / BWAIT.
- Older Tier-1 runs: 4 solo GEN + 4 held BGEN × 128 IDs = 1024, with `--deterministic-parity` (static residency, fixed draft width).

**`speed_receipt.py` profiles** (`R/rtx5090-df2-cap16-highc-…/harness/speed_receipt.py:54-64`):
- **iterate:** 8192 context, c=1,8, code/prose/conv, 2 reps, 200 tokens, calibrated.
- **qualify:** c=1,4,8, adds structured, 3 reps, 400 tokens.
- **Primary metric (owner directive, Item #267):** unweighted mean of prose/code/conv `median_stream_tok_s` at c=1, with a 1% regression guard on prose and code. Structured is reported separately.
- Use `--cal-cache` and `--nonce-seed` so prompts match across arms.
- At c≥4 judge on E2E `median_agg_tok_s`; `median_agg_decode_tok_s` is unreliable (30–60% A-spread).
- `bench_exact.py` (exact 8192 tokens, 3 × 3 × 400): `R/rtx5090-rebase1263-rowcost-20261204/harness/`.

**Server baseline for 8K speed legs:**
```
--kv int8 --ple-io direct --prompt-cache 0 --answer-room 0 --adapt-swaps 0 --peer-adapt-swaps 0
--suffix-draft 0 --expert-cache 10240 --resident-experts --expert-profile qwen4exp-40x256.prof
--pool-workers 4 --prefill-cpu-share 0 --ram-reserve-mib 4096 --vram-reserve-mib 1024
--checkpoint-pool-mib 0 --max-context 8704 --max-running {1|8|32|64} --spec 8
--exp a3b_down_stream_min=65,df2_max_t=40,df2_solo_policy=0,q80p_2048=1
```
- `--answer-room 0` is mandatory: the default `auto` triggers a 200-token thinking cutoff and an ~8.4K-token re-prefill.
- Never time with `--decode-timing` or `--profile`; `--profile` turns PDL off.

**Bracketing rules:** fresh server per leg; verdict needs B outside the [A1, A2] range; ≥+5% counts as a breakthrough; Tier-2 regression budget 1–2%.

**nsys:**
```
nsys launch --trace=cuda,nvtx,osrt --cuda-graph-trace=node
```
Capture a 3 s `start/stop` window 4 s after all streams emit. Windows = `resident_plan` launches ÷ 40. Analysis scripts: `R/rtx5090-rc1-high-conc-profile-20261204/harness/{nsys_analyze.py,perwin.py}`.

**ncu** needs performance-counter access (RmProfilingAdminOnly=0). On a Windows/WSL2 host that is the NVIDIA "allow GPU performance counters for all users" setting **[INFERENCE]**.