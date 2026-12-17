"""Compile a 2-layer MLP classifier and compare with plain NumPy.   Run:  python examples/02_mlp_end_to_end.py"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from compiler import *

B, D, H, K = 64, 256, 512, 10
b = Builder()
x = b.input("x", (B, D)); w1 = b.input("w1", (D, H)); b1 = b.input("b1", (H,))
w2 = b.input("w2", (H, K)); b2 = b.input("b2", (K,))
b.output(softmax(relu(x @ w1 + b1) @ w2 + b2))
g = b.graph

og, st = optimize(g)
print(og.dump()); print("kernels:", st["kernels_before"], "->", st["kernels_after"])
model = CPUModel(og, matmul="tiled")
print(f"memory planner: naive {model.plan.naive_floats} floats -> planned {model.plan.planned_floats} floats")

r = np.random.default_rng(0)
f = dict(x=r.normal(size=(B, D)), w1=r.normal(size=(D, H)) * .05, b1=r.normal(size=H),
         w2=r.normal(size=(H, K)) * .05, b2=r.normal(size=K))

def np_ref(x, w1, b1, w2, b2):
    z = np.maximum(x @ w1 + b1, 0) @ w2 + b2
    e = np.exp(z - z.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)

out = model(**f)[0]
print("max error vs numpy:", float(np.abs(out - np_ref(**f)).max()), "| rows sum to 1:", bool(np.allclose(out.sum(1), 1, atol=1e-5)))
for name, fn in [("compiled C", lambda: model(**f)), ("numpy", lambda: np_ref(**f))]:
    fn(); t = time.perf_counter()
    for _ in range(50): fn()
    print(f"{name:>11}: {(time.perf_counter() - t) / 50 * 1e3:.3f} ms/call")