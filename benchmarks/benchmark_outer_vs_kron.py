"""
Benchmarks torch.outer() vs torch.kron() for the AdaFisher F_tilde computation.
Reports wall-clock speedup on CPU and GPU (if available).
"""

import torch
import time

SIZES = [(64, 128), (256, 512), (512, 1024), (1024, 2048)]
REPEATS = 1000
WARMUP = 100


def bench_outer(s, h, device, repeats):
    s, h = s.to(device), h.to(device)
    # warmup
    for _ in range(WARMUP):
        _ = torch.outer(s, h).flatten()
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(repeats):
        _ = torch.outer(s, h).flatten()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / repeats * 1e6  # µs


def bench_kron(s, h, device, repeats):
    s, h = s.to(device), h.to(device)
    for _ in range(WARMUP):
        _ = torch.kron(h.unsqueeze(1), s.unsqueeze(0)).t().flatten()
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(repeats):
        _ = torch.kron(h.unsqueeze(1), s.unsqueeze(0)).t().flatten()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / repeats * 1e6  # µs


def run_benchmark(device):
    print(f"\n{'─'*60}")
    print(f"Device: {device}")
    print(f"{'Size (s×h)':<18} {'outer (µs)':>12} {'kron (µs)':>12} {'speedup':>10}")
    print(f"{'─'*60}")
    for (ns, nh) in SIZES:
        s = torch.randn(ns)
        h = torch.randn(nh)
        t_outer = bench_outer(s, h, device, REPEATS)
        t_kron  = bench_kron(s, h, device, REPEATS)
        speedup = t_kron / t_outer
        print(f"{f'{ns}×{nh}':<18} {t_outer:>12.2f} {t_kron:>12.2f} {speedup:>9.2f}×")


if __name__ == "__main__":
    run_benchmark(torch.device("cpu"))
    if torch.cuda.is_available():
        run_benchmark(torch.device("cuda"))
    else:
        print("\nGPU not available — skipping CUDA benchmark.")
