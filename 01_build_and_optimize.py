"""Watch every compiler pass work on a deliberately wasteful graph.   Run:  python examples/01_build_and_optimize.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from compiler import *

b = Builder()
x, w, bias = b.input("x", (4, 8)), b.input("w", (8, 8)), b.input("bias", (8,))
h = x @ w
t = (h + bias) * (b.constant(2.0) * b.constant(3.0))   # 2*3 can be computed at compile time
t = t * 1.0                                            # multiplying by 1 does nothing
dead = exp(h)                                          # never used -> dead code
a, a2 = relu(t), relu(t)                               # same expression twice -> CSE
b.output(sigmoid(a + a2))
g = b.graph

print("=== 1. ORIGINAL GRAPH ===");  print(g.dump())
og, stats = optimize(g, verbose=True)
print("\n=== 2. OPTIMIZED GRAPH ==="); print(og.dump())
print("\nstats:", stats)
print(f"kernels: {stats['kernels_before']} -> {stats['kernels_after']}   "
      f"memory traffic: {stats['bytes_before']} B -> {stats['bytes_after']} B")

feeds = dict(x=np.random.randn(4, 8), w=np.random.randn(8, 8), bias=np.random.randn(8))
ref = run_graph(g, feeds)[0]
model = CPUModel(og)
print("\n=== 3. GENERATED C CODE (model function) ===");  print("void model" + model.source.split("void model")[1])
print("max |compiled - reference| =", float(np.abs(model(**feeds)[0] - ref).max()))
open("graph.dot", "w").write(og.to_dot()); print("wrote graph.dot  (render: dot -Tpng graph.dot -o graph.png)")
src, _ = generate_cuda(og)
open("generated_kernels.cu", "w").write(src); print("wrote generated_kernels.cu (CUDA source for the same graph)")