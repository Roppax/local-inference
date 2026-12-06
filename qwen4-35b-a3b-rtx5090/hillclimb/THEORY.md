# Ceilings: Qwen4-35B-A3B NVFP4 on BigBox's RTX 5090

## Measured hardware (6 Dec 2026, `hw_probe.jsonl`, idle card, 575 W, no other GPU process)

| Probe | Result |
|---|---:|
| DRAM read (Triton streaming reduction, 4 GiB) | **1,686 GB/s** (94% of 1,792 spec) |
| DRAM copy (read + write, 4 GiB) | 1,518 GB/s |
| BF16 GEMM 4096³ / 8192³ | 192 / 223 TFLOPS |
| FP8 GEMM 4096³ / 8192³ (`torch._scaled_mm`) | 447 / 619 TFLOPS |
| PCIe H2D, pinned 1 GiB | 57.9 GB/s (PCIe 5.0 x16) |
| Kernel launch, eager / inside a CUDA graph | 5.25 / 0.97 µs |
| SM clock under GEMM load | 2,715–2,797 MHz (aktor's 450 W legs: 2,767–2,880 busy median) |

## Model shape (from the pack's `meta`)

40 blocks, hidden 2048. 30 Gated DeltaNet (linear-attention) layers and 10 full-attention layers (`full_attention_interval
= 4`), 16 query heads, 2 KV heads, head dim 256. Sparse attention indexer: 4 heads × 128, top-k 2,048 tokens. MoE: 256
experts, 8 routed + 1 shared, expert FFN 512. Hyper-connections: 4 streams, rank 256. Vocabulary 248,320. Per-layer
n-gram embeddings (PLE) in a 20.3 GiB Q8_0 table, read a few rows per token, kept off the GPU.

## Bytes read per emitted token, plain decode (c1, ~8K context)

From tensor sizes in the pack, not parameter counts:

| Component | GB per token | Note |
|---|---:|---|
| Routed experts: 8 of 256 per layer × 40 × 1,769,488 B | 0.566 | NVFP4 gate/up/down blobs |
| Dense Q6_K: attention + GDN projections + shared expert | 1.152 | qkv 393.8, gate 196.9, ssm_out 196.9, q 131.2, o 65.6, shexp 98.4, k/v 16.4 MiB |
| Hyper-connection weights (8-bit `hc8` section) | 0.377 | 0.671 GB if the BF16 copies are read instead [check] |
| Router, PLE key/value, indexer, norms, conv | 0.13 | |
| GDN recurrent state, read + write (30 layers) | ~0.13 | [INFERENCE] fp32 state 4096 × 128 per layer |
| LM head, Q8_0 248,320 × 2048 | 0.540 | `q80p_2048=1` screens 4-bit planes first: ~0.27 + exact rows |
| **Total** | **~2.9** | ~2.63 with the q80p head |

**Plain decode ceiling: 1,686 GB/s ÷ 2.9 GB ≈ 580 tok/s (1.72 ms/token); ~640 tok/s with the q80p head.**
aktor's best plain c1 on d3ddafb4 lineage is 347 tok/s (2.88 ms/token, 450 W), so plain decode runs at **~60%** of
the bandwidth ceiling. Where the 1.2 ms goes (aktor's RC1 nsys, `PRIOR_ART.md` §2; the kernels overlap across
streams, so the critical path is what counts):

| Bucket (plain c1) | Measured ms | Bytes it must read | Ideal ms at 1,686 GB/s | Efficiency |
|---|---:|---:|---:|---:|
| `hc_fused_kernel` (81 launches) | 1.03 | ~0.38 GB | 0.22 | **21%** |
| MoE gate-up + down + swiglu + plan | 0.93 | 0.57 GB | 0.34 | **36%** |
| GDN (`k_mid`, state) | 0.87 | ~0.5 GB [INFERENCE] | ~0.3 | ~35% |
| Dense Q6_K projections (excl. head) | 0.80 | ~0.9 GB | 0.53 | 66% |
| LM head Q8_0 | 0.325 | 0.54 GB | 0.32 | **~98%** |
| QSA attention at 8K | 0.47 | small | — | latency-bound |

The LM head is already at the roof. The hyper-connection kernel and the expert GEMVs are the two largest gaps.

## Speculative decoding (DFlash2)

A verify window of T rows reads the dense weights and the LM head once, plus the **union** of routed experts across
rows: with independent routing that is `256 × (1 − (1 − 8/256)^T)` experts per layer (T=4: 30; T=8: 57; T=16: 101;
T=40: 184), i.e. 3.8×, 7.2×, 12.6× and 23× a single token's expert bytes. Adjacent tokens route alike, so the real
union is smaller; it has to be measured. The DFlash2 drafter (0.79 GB) is read once per window.

```
window_bytes ≈ 1.66 (dense) + 0.54 (head) + 0.79 (drafter) + 0.566 × union_factor(T)
tok/s ceiling = accepted_tokens_per_window × 1,686 GB/s ÷ window_bytes
```

| Workload (aktor, decode-only, 450 W) | Tokens/window | Window ms | tok/s | Ceiling at T≈8–16 [INFERENCE] |
|---|---:|---:|---:|---:|
| struct (greedy JSON), 92% acceptance | 7.3 | 6.15 | 1,197 | ~1,500–2,000 |
| conv (T=0.6), ~40% acceptance | 2.8–3.2 | — | 566 | ~800 |
| prose (T=0.6), ~30% acceptance | 2.2 | — | 451 | ~600 |

On prose and conversation, speculation buys little because few drafts are accepted; the per-step cost (plain-decode
efficiency) dominates. On greedy structured output the expert union dominates the window.

## Prefill

FLOPs per token ≈ 2 × 3B active ≈ 6 GFLOP plus attention. At 50% of a mixed FP4/FP8/BF16 peak (~300 TFLOPS
practical), ~50K tok/s is the compute ceiling at short context; aktor measured 17.8K (16K) and 18.5K (64K), and we
measured ~19K up to 128K. Prefill is far from its compute ceiling, but most receipts skip it; it decides TTFT on long
prompts (6.98 s at 128K, 92 s at 1M).

## KV

Full attention in 10 of 40 layers: 2 KV heads × 256 × (K+V) × int8 = 1,024 B per layer per token, plus indexer keys
(4 × 128 int8 = 512 B per layer [INFERENCE]): ~15 KB per token. 1M tokens ≈ 15.4 GB, which is why 1M needed expert
streaming over PCIe on a 32 GB card.

## What this says about targets

- **Plain decode** can gain up to ~1.7× on paper (347 → ~580–640 tok/s); fixing `hc_fused` and the expert GEMVs is
  where most of it is.
- **Prose/conv with drafts** (the realistic chat numbers, 450–570 tok/s) move almost one-for-one with plain-decode
  step cost, so the same kernels pay there.
- **Greedy structured output** (the 1,197 headline) is bound by the expert union in the verify window; gains come from
  cheaper wide-row expert GEMMs and better window sizing.
- **Prefill** has the largest relative headroom (~2.5×) and nobody has worked on it.
