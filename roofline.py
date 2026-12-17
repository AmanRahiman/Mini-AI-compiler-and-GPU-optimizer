"""Roofline model helpers: is a kernel limited by compute or by memory bandwidth?

arithmetic intensity (FLOP/byte) = flops / bytes_moved
machine balance               = peak_flops / peak_bandwidth
intensity < balance -> MEMORY-bound (fusion / fewer bytes helps)      intensity > balance -> COMPUTE-bound (tiling, tensor cores help)
"""
import time
import numpy as np


def matmul_flops(M, N, K):  return 2 * M * N * K
def matmul_bytes(M, N, K):  return 4 * (M * K + K * N + M * N)      # ideal: each matrix touched once


def measure_bandwidth_gbs(n_floats=32_000_000):
    """Rough copy bandwidth of this machine (read + write)."""
    a = np.random.rand(n_floats).astype(np.float32); b = np.empty_like(a)
    best = min(_t(lambda: np.copyto(b, a)) for _ in range(5))
    return 2 * 4 * n_floats / best / 1e9


def _t(fn):
    t = time.perf_counter(); fn(); return time.perf_counter() - t


def report(name, seconds, flops, nbytes, peak_gflops=None, peak_gbs=None):
    s = f"{name:<28} {seconds*1e3:9.3f} ms | {flops/seconds/1e9:8.2f} GFLOP/s | {nbytes/seconds/1e9:7.2f} GB/s | AI={flops/max(nbytes,1):6.2f} FLOP/B"
    if peak_gflops: s += f" | {100*flops/seconds/1e9/peak_gflops:5.1f}% of peak FLOPs"
    if peak_gbs:    s += f" | {100*nbytes/seconds/1e9/peak_gbs:5.1f}% of peak BW"
    print(s)