"""Measured ceilings for BigBox's GPU: DRAM bandwidth, tensor-core GEMM throughput, PCIe H2D.

Median of interleaved repeats after warmup; prints one JSON line per measurement.
Run: ~/lab/.venvs/vllm/bin/python hw_probe.py > hw_probe.jsonl
"""
import json
import statistics
import subprocess
import time

import torch

dev = torch.device("cuda")


def timed(fn, reps=20, warmup=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        e.synchronize()
        out.append(s.elapsed_time(e) / 1e3)
    return statistics.median(out), min(out)


def emit(**kw):
    print(json.dumps(kw), flush=True)


def smi():
    q = "clocks.sm,clocks.mem,power.draw,temperature.gpu"
    return subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                          capture_output=True, text=True).stdout.strip()


props = torch.cuda.get_device_properties(dev)
emit(probe="device", name=props.name, sms=props.multi_processor_count, mem_gib=props.total_memory / 2**30,
     torch=torch.__version__, cuda=torch.version.cuda)

# DRAM: copy (read + write) and read-only reduction, 4 GiB working set (far above the 96 MiB L2).
n = 4 << 30
a = torch.empty(n, dtype=torch.uint8, device=dev)
b = torch.empty_like(a)
a.random_(0, 255)
med, best = timed(lambda: b.copy_(a))
emit(probe="d2d_copy", bytes=n, gbps_median=2 * n / med / 1e9, gbps_best=2 * n / best / 1e9, smi=smi())
x = a.view(torch.int32)
med, best = timed(lambda: x.sum(dtype=torch.int64))
emit(probe="read_reduce", bytes=n, gbps_median=n / med / 1e9, gbps_best=n / best / 1e9, smi=smi())
del a, b, x
torch.cuda.empty_cache()

# Tensor cores: BF16 and FP8 GEMMs at two sizes (the bigger one shows clock drop under load).
for size in (4096, 8192):
    for dt in ("bf16", "fp8"):
        m = torch.randn(size, size, device=dev, dtype=torch.bfloat16)
        w = torch.randn(size, size, device=dev, dtype=torch.bfloat16)
        if dt == "bf16":
            fn = lambda: m @ w
        else:
            m8 = m.to(torch.float8_e4m3fn)
            w8 = w.to(torch.float8_e4m3fn).t().contiguous().t()
            one = torch.tensor(1.0, device=dev)
            fn = lambda: torch._scaled_mm(m8, w8, scale_a=one, scale_b=one, out_dtype=torch.bfloat16)
        med, best = timed(fn, reps=30, warmup=10)
        flops = 2 * size ** 3
        emit(probe=f"gemm_{dt}", n=size, tflops_median=flops / med / 1e12, tflops_best=flops / best / 1e12, smi=smi())
        del m, w
        torch.cuda.empty_cache()

# PCIe: pinned host to device, 1 GiB.
h = torch.empty(1 << 30, dtype=torch.uint8, pin_memory=True)
d = torch.empty(1 << 30, dtype=torch.uint8, device=dev)
med, best = timed(lambda: d.copy_(h, non_blocking=True), reps=10, warmup=3)
emit(probe="h2d_pinned", bytes=1 << 30, gbps_median=(1 << 30) / med / 1e9, gbps_best=(1 << 30) / best / 1e9)

# Launch overhead floor: empty-ish kernel back to back, and a captured CUDA graph of 1,000 of them.
t = torch.zeros(1, device=dev)
med, _ = timed(lambda: [t.add_(1) for _ in range(1000)], reps=10, warmup=2)
emit(probe="launch_eager", us_per_kernel=med / 1000 * 1e6)
g = torch.cuda.CUDAGraph()
s = torch.cuda.Stream()
with torch.cuda.stream(s):
    for _ in range(3):
        t.add_(1)
torch.cuda.synchronize()
with torch.cuda.graph(g):
    for _ in range(1000):
        t.add_(1)
med, _ = timed(g.replay, reps=10, warmup=2)
emit(probe="launch_graph", us_per_kernel=med / 1000 * 1e6)
