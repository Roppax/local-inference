"""Read-only DRAM bandwidth (what decode GEMVs see): stream 4 GiB through a Triton reduction, sweep block size."""
import json
import statistics

import torch
import triton
import triton.language as tl


@triton.jit
def read_sum(x_ptr, out_ptr, n, BLOCK: tl.constexpr, ITERS: tl.constexpr):
    pid = tl.program_id(0)
    acc = tl.zeros([BLOCK], dtype=tl.int32)
    base = pid * BLOCK * ITERS
    for i in range(ITERS):
        offs = base + i * BLOCK + tl.arange(0, BLOCK)
        acc += tl.load(x_ptr + offs, mask=offs < n, other=0)
    tl.atomic_add(out_ptr, tl.sum(acc))


n_bytes = 4 << 30
x = torch.randint(0, 7, (n_bytes // 4,), dtype=torch.int32, device="cuda")
out = torch.zeros(1, dtype=torch.int32, device="cuda")
best_overall = 0.0
for block in (1024, 2048, 4096):
    for iters in (4, 8, 16):
        grid = (triton.cdiv(x.numel(), block * iters),)
        f = lambda: read_sum[grid](x, out, x.numel(), BLOCK=block, ITERS=iters, num_warps=8)
        for _ in range(3):
            f()
        torch.cuda.synchronize()
        ts = []
        for _ in range(15):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record(); f(); e.record(); e.synchronize()
            ts.append(s.elapsed_time(e) / 1e3)
        gbps = n_bytes / statistics.median(ts) / 1e9
        best_overall = max(best_overall, gbps)
        print(json.dumps({"probe": "read_triton", "block": block, "iters": iters, "gbps_median": gbps}), flush=True)
print(json.dumps({"probe": "read_triton_best", "gbps": best_overall}))
