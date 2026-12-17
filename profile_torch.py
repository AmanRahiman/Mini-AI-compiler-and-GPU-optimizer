"""Profile a transformer-style MLP block on GPU: eager vs torch.compile (graph compiler) .
Needs an NVIDIA GPU + torch.   Run:  python gpu/profile_torch.py

What to look for in the table: number of kernel launches, time per kernel, CUDA time vs CPU time (launch overhead).
torch.compile = the industry version of this project: trace -> graph IR -> fusion passes -> Triton codegen.
"""
import torch
import torch.nn as nn
from torch.profiler import profile, ProfilerActivity

assert torch.cuda.is_available(), "needs an NVIDIA GPU"
dev = "cuda"


class Block(nn.Module):
    def __init__(self, d=2048, h=8192):
        super().__init__()
        self.ln, self.fc1, self.fc2 = nn.LayerNorm(d), nn.Linear(d, h), nn.Linear(h, d)

    def forward(self, x):
        return x + self.fc2(nn.functional.gelu(self.fc1(self.ln(x))))


m = Block().to(dev).half().eval()
x = torch.randn(32, 128, 2048, device=dev, dtype=torch.half)
compiled = torch.compile(m)
with torch.no_grad():
    for f in (m, compiled):
        for _ in range(3): f(x)                       # warm-up (and compilation)
    torch.cuda.synchronize()

    def bench(f, n=50):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(n): f(x)
        e.record(); torch.cuda.synchronize()
        return s.elapsed_time(e) / n

    print(f"eager:         {bench(m):7.3f} ms")
    print(f"torch.compile: {bench(compiled):7.3f} ms")

    for name, f in (("EAGER", m), ("COMPILED", compiled)):
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            f(x); torch.cuda.synchronize()
        print(f"\n===== {name}: top GPU kernels =====")
        print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=8))
    # prof.export_chrome_trace("trace.json")  -> open in chrome://tracing or https://ui.perfetto.dev