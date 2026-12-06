# local-inference

Running local LLMs fast on my own hardware: benchmarks, engine tuning and the evidence for every number.

## Qwen4-35B-A3B on one RTX 5090: a Basalt build that beats stock Basalt

[`qwen4-35b-a3b-rtx5090/`](qwen4-35b-a3b-rtx5090/README.md)

- **Official benchmark:** on Basalt's own community-1 benchmark (cold start, no flags allowed, same model file), stock scores 776 tok/s and this build 931. All 5 of its runs (916–946) beat the best public RTX 5090 score of 909.8.
- **Same output:** greedy output is token-for-token identical to stock.
- **On a new long prompt:** the same answer arrives 28–31% sooner (decode +26–29%).
- **What changed:** three small engine changes, no new kernels:
  - the n-gram table is kept in RAM;
  - the tuned 5090 settings become the defaults;
  - sampled rows skip a wasted output-layer pre-pass.
- **Rejected:** six ideas that measured as noise are written up too.

| Artifact | |
|---|---|
| Race video, stock vs ours (12 s) | [`video/race/race-stock-vs-ours.mp4`](qwen4-35b-a3b-rtx5090/video/race/race-stock-vs-ours.mp4) |
| community-1 chart (still and 6 s animation) | [`chart-community1.png`](qwen4-35b-a3b-rtx5090/video/race/chart-community1.png), [`chart-community1.mp4`](qwen4-35b-a3b-rtx5090/video/race/chart-community1.mp4) |
| Terminal recording (10 s) | [`video/shell/out/qwen4-35b-a3b-rtx5090-shell.mp4`](qwen4-35b-a3b-rtx5090/video/shell/out/qwen4-35b-a3b-rtx5090-shell.mp4) |
| Report charts | [`charts/png/`](qwen4-35b-a3b-rtx5090/charts/png) |
| The engine change | branch [`basalt-hc-5090`](../../tree/basalt-hc-5090): `Maxrio9/basalt@d3ddafb4` plus one commit, also as a [patch](qwen4-35b-a3b-rtx5090/engine/) |

Hardware: RTX 5090 at its stock 575 W limit, Ryzen 9 9950X, Ubuntu 24.04 under WSL2.

## License

MIT, see [LICENSE](LICENSE). The Basalt fork on `basalt-hc-5090` keeps Basalt's own MIT license.
