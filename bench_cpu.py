"""Two experiments you can explain in an interview.   Run:  python benchmarks/bench_cpu.py
 1) Same matmul, three loop structures  -> cache locality / tiling
 2) Elementwise chain: unfused vs fused  -> memory-bandwidth-bound => fusion = speedup"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from compiler import *
from roofline import *


def best_time(fn, repeat=7):
    fn(); ts = []
    for _ in range(repeat):
        t = time.perf_counter(); fn(); ts.append(time.perf_counter() - t)
    return min(ts)


print(f"measured copy bandwidth ~ {measure_bandwidth_gbs():.1f} GB/s\n")
print("=== Experiment 1: matmul 512x512x512 ===")
M = K = N = 512
b = Builder(); a_, w_ = b.input("a", (M, K)), b.input("b", (K, N)); b.output(a_ @ w_)
A, W = np.random.rand(M, K).astype(np.float32), np.random.rand(K, N).astype(np.float32)
fl, by = matmul_flops(M, N, K), matmul_bytes(M, N, K)
for v in ("naive", "ikj", "tiled"):
    m = CPUModel(optimize(b.graph)[0], matmul=v)
    report(f"C matmul ({v})", best_time(lambda: m(a=A, b=W)), fl, by)
report("numpy (BLAS)", best_time(lambda: A @ W), fl, by)

print("\n=== Experiment 2: y = relu(x*w + b)*0.5 + x - w   on 4096x1024 (cheap math => memory-bound) ===")
R, C = 4096, 1024
b = Builder(); x, w, bb = b.input("x", (R, C)), b.input("w", (R, C)), b.input("b", (C,))
b.output(relu(x * w + bb) * 0.5 + x - w)
X, Wt, Bb = (np.random.randn(*s).astype(np.float32) for s in ((R, C), (R, C), (C,)))
res = {}
for label, do_fuse in (("unfused", False), ("fused", True)):
    og, st = optimize(b.graph, fuse=do_fuse)
    m = CPUModel(og)
    t = best_time(lambda: m(x=X, w=Wt, b=Bb))
    res[label] = t
    report(f"C {label} ({st['kernels_after']} kernels)", t, 0, st["bytes_after"])
npt = best_time(lambda: np.maximum(X * Wt + Bb, 0) * 0.5 + X - Wt)
print(f"{'numpy (many temporaries)':<28} {npt*1e3:9.3f} ms")
print(f"\nfusion speedup: {res['unfused']/res['fused']:.2f}x   (same arithmetic; only memory traffic changed)")
print("TIP: swap in gelu/sigmoid and the gain shrinks - tanhf/expf make the kernel compute-bound, so bytes stop being the bottleneck.")