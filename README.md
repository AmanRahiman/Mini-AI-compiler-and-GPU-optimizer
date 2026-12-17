# Mini AI Compiler and GPU Performance Optimizer

A small, working deep-learning compiler written in Python. It turns model code into an optimized computation graph, generates C code (CPU) and CUDA code (GPU) from that graph, and measures how much faster the result runs.

The project is a learning and demonstration tool. It uses the same pipeline as production systems such as `torch.compile`, XLA and TVM, reduced to a size that can be read in one evening.

---

## Table of contents

1. [Problem statement](#problem-statement)
2. [What the project does](#what-the-project-does)
3. [How it works](#how-it-works)
4. [Project structure](#project-structure)
5. [Requirements](#requirements)
6. [Setup](#setup)
7. [Running the project](#running-the-project)
8. [GPU components](#gpu-components)
9. [Results](#results)
10. [Troubleshooting](#troubleshooting)
11. [Where this applies in the real world](#where-this-applies-in-the-real-world)
12. [Limitations](#limitations)
13. [Future work](#future-work)
14. [Demo guide](#demo-guide)

---

## Problem statement

AI models are written as high-level math, but hardware executes low-level instructions. Running a model one operation at a time is slow for two reasons.

- **Memory traffic.** Simple operations such as add and ReLU do very little arithmetic per byte. Each one reads a whole tensor from memory and writes a whole tensor back, so the processor spends its time waiting on memory.
- **Poor hardware use.** A naive matrix multiplication ignores CPU caches and GPU shared memory, and runs several times slower than it could.

Slow models cost money (more GPU hours), add latency, and may not fit on small devices.

**Question this project answers:** how can a model's computation be rewritten and translated automatically so that it runs faster and uses less memory, without changing its results?

---

## What the project does

- Records model code written in ordinary Python as a computation graph (tracing).
- Optimizes the graph with five passes: constant folding, common-subexpression elimination, dead-code elimination, operator fusion and memory planning.
- Generates C code, compiles it with gcc and runs it from Python (CPU backend).
- Generates CUDA kernels for the same graph (GPU backend).
- Checks every result against a slow reference interpreter, so optimizations cannot silently change answers.
- Benchmarks fusion and matrix-multiply loop orders, and includes a roofline helper to reason about compute-bound and memory-bound code.
- Includes hand-written CUDA and Triton kernels that show the same ideas on a GPU.

---

## How it works

```
Python model code
      |
      v
  Frontend (tracing)          frontend.py
      |
      v
  Graph IR                    ir.py
      |
      v
  Optimization passes         passes/
   - constant folding
   - common-subexpression elimination
   - dead-code elimination
   - operator fusion
   - memory planning
      |
      v
  Code generation             codegen/
   - C  -> gcc -> shared library -> ctypes   (CPU)
   - CUDA kernels                            (GPU)
      |
      v
  Verify against interpreter, then benchmark
```

### The optimization passes

| Pass | What it does | Benefit |
| --- | --- | --- |
| Constant folding | Computes `2*3` at compile time; removes `x*1` and `x+0` | Less runtime work |
| Common-subexpression elimination | Computes a repeated expression once | Less runtime work |
| Dead-code elimination | Deletes nodes whose results are never used | Smaller graph |
| Operator fusion | Merges a chain of elementwise operations into one kernel | Far fewer memory reads and writes |
| Memory planning | Reuses a buffer once its last consumer has run | Lower peak memory |

### Why fusion is faster

Unfused, `relu(x*w + b)` is three kernels. Each reads and writes the full tensor from memory. Fused, it is one kernel and the intermediate values stay in registers. The arithmetic is identical, but the memory traffic drops, and for memory-bound operations that traffic is the runtime.

---

## Project structure

```
Mini-AI-complier/
|-- compiler/
|   |-- ops.py                    operator table: NumPy meaning and C/CUDA expression of each op
|   |-- ir.py                     Graph and Node classes, shape inference, dump(), to_dot()
|   |-- frontend.py               Builder and Tensor: Python code -> graph
|   |-- executor.py               slow reference interpreter (ground truth for tests)
|   |-- pipeline.py               pass manager, kernel count, memory-traffic estimate
|   |-- passes/
|   |   |-- constant_folding.py
|   |   |-- cse.py
|   |   |-- dce.py
|   |   |-- fusion.py
|   |   `-- memory_plan.py
|   `-- codegen/
|       |-- common.py             shared broadcasting and indexing logic
|       |-- c_backend.py          graph -> C -> gcc -> run (CPU)
|       `-- cuda_backend.py       graph -> CUDA kernels (GPU)
|-- examples/
|   |-- 01_build_and_optimize.py  watch every pass work on a wasteful graph
|   `-- 02_mlp_end_to_end.py      compile a 2-layer classifier, compare with NumPy
|-- benchmarks/
|   |-- bench_cpu.py              matmul loop orders and fusion experiments
|   `-- roofline.py               arithmetic intensity and bandwidth helpers
|-- gpu/
|   |-- matmul_naive_vs_tiled.cu  CUDA: naive vs shared-memory tiled vs cuBLAS
|   |-- triton_kernels.py         Triton: vector add, softmax, fused matmul+bias+ReLU
|   `-- profile_torch.py          eager PyTorch vs torch.compile profiling
|-- tests/
|   `-- test_compiler.py          correctness tests for passes and backends
|-- Makefile
|-- requirements.txt
`-- README.md
```

---

## Requirements

| Component | Needed for | Requirement |
| --- | --- | --- |
| Python 3.9 or newer, NumPy, pytest | Everything | `pip install -r requirements.txt` |
| 64-bit C compiler (gcc or clang) | CPU backend, tests, benchmarks | See [Setup](#setup) |
| NVIDIA GPU and CUDA toolkit | `gpu/matmul_naive_vs_tiled.cu` | `nvcc` on PATH |
| PyTorch with CUDA | `gpu/triton_kernels.py`, `gpu/profile_torch.py` | Linux or WSL2 recommended |
| CuPy | `CudaModel` in `cuda_backend.py` | `pip install cupy-cuda12x` |

Everything under `compiler/`, `examples/`, `benchmarks/` and `tests/` runs on an ordinary laptop with a C compiler. A GPU is only needed for the `gpu/` folder and `CudaModel`.

---

## Setup

### Windows

1. Create and activate a virtual environment in the project folder:

   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```

   If PowerShell blocks the script, run this once for the session:

   ```powershell
   Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
   ```

2. Install the Python packages:

   ```powershell
   pip install numpy pytest
   ```

3. Install a **64-bit** C compiler. Python on Windows is normally 64-bit, and it cannot load DLLs built by a 32-bit compiler.

   - Install MSYS2 from https://www.msys2.org.
   - Open the **MSYS2 UCRT64** terminal from the Start menu (not PowerShell) and run:

     ```bash
     pacman -S mingw-w64-ucrt-x86_64-gcc
     ```

   - Put `C:\msys64\ucrt64\bin` at the top of your PATH, above any older MinGW folder such as `C:\MinGW\bin`. Close and reopen VS Code afterwards.

4. Verify the compiler:

   ```powershell
   gcc -dumpmachine
   ```

   The output must be `x86_64-w64-mingw32`. If it prints `mingw32`, an old 32-bit compiler is still first on the PATH. For the current terminal only, you can fix this with:

   ```powershell
   $env:Path = "C:\msys64\ucrt64\bin;" + $env:Path
   ```

### Linux or macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy pytest
gcc --version        # install build-essential (Linux) or Xcode command line tools (macOS) if missing
```

### WSL2 (alternative on Windows)

```powershell
wsl --install
```

Then, in Ubuntu:

```bash
sudo apt update && sudo apt install -y gcc python3-pip python3-venv
cd /mnt/c/Users/<your-user>/Mini-AI-complier
python3 -m venv ~/miniaic && source ~/miniaic/bin/activate
pip install numpy pytest
```

---

## Running the project

Run these from the project root, in this order.

```powershell
python -m pytest -q tests                      # 1. correctness tests
python examples\01_build_and_optimize.py       # 2. watch the passes shrink a graph
python examples\02_mlp_end_to_end.py           # 3. compile a small classifier
python benchmarks\bench_cpu.py                 # 4. measure the speedups
```

On Linux or macOS use forward slashes (`examples/01_build_and_optimize.py`). If `make` is installed, `make test`, `make demo` and `make bench` run the same commands.

### What to expect

- **Tests:** 8 passed.
- **Example 1:** a 16-node graph is reduced to 6 nodes and the kernel count falls from 10 to 2. The generated C code is printed, and the compiled result matches the reference to roughly 1e-7. It also writes `graph.dot` (render with Graphviz: `dot -Tpng graph.dot -o graph.png`) and `generated_kernels.cu`.
- **Example 2:** a two-layer classifier compiled from the graph, with a maximum error against NumPy of about 1e-7.
- **Benchmark:** timings for three matmul loop orders against NumPy, and for fused against unfused elementwise operations.

### Writing your own model

```python
from compiler import *

b = Builder()
x  = b.input("x", (64, 256))
w1 = b.input("w1", (256, 128))
b1 = b.input("b1", (128,))
b.output(relu(x @ w1 + b1))

graph = b.graph
opt_graph, stats = optimize(graph)       # run all passes
model = CPUModel(opt_graph)              # generate C, compile, load
result = model(x=..., w1=..., b1=...)[0] # run
print(opt_graph.dump())
print(stats)
```

---

## GPU components

These files were written to demonstrate GPU concepts. Run them on a machine with an NVIDIA GPU, and check the output on your own hardware.

### CUDA matmul (naive vs tiled vs cuBLAS)

Open "x64 Native Tools Command Prompt for VS" on Windows (nvcc needs the MSVC compiler), then:

```
nvcc -O3 -o matmul_bench.exe gpu\matmul_naive_vs_tiled.cu -lcublas
matmul_bench.exe 1024
```

On Linux: `nvcc -O3 -o matmul_bench gpu/matmul_naive_vs_tiled.cu -lcublas && ./matmul_bench 1024`.

The expected pattern is that the tiled kernel beats the naive kernel, and cuBLAS beats both.

### Triton kernels and PyTorch profiling

```bash
python gpu/triton_kernels.py
python gpu/profile_torch.py
```

Triton does not officially support Windows. Run these in WSL2, on Linux, or in Google Colab with a GPU runtime.

### Running the generated CUDA from Python

```python
from compiler import *
b = Builder(); x = b.input("x", (64, 256)); w = b.input("w", (256, 128)); b.output(relu(x @ w))
og, _ = optimize(b.graph)
print(CudaModel(og)(x=np.random.randn(64, 256), w=np.random.randn(256, 128))[0].shape)
```

Requires `pip install cupy-cuda12x` and an NVIDIA GPU.

---

## Results

These numbers were measured on a Linux test machine with gcc. Your numbers will differ with your CPU, but the direction should match.

| Experiment | Result |
| --- | --- |
| Demo graph with redundant work | 10 kernels reduced to 2 |
| Modelled memory traffic for that graph | 2,740 bytes reduced to 804 bytes |
| Fusing `relu(x*w + b)*0.5 + x - w` on a 4096x1024 tensor | 15.6 ms unfused, 5.3 ms fused (about 2.9x) |
| 512x512 matmul, naive loop order | 15.9 ms |
| 512x512 matmul, cache-friendly `ikj` order | 7.2 ms (about 2.2x faster) |
| 512x512 matmul, NumPy (BLAS) | 1.7 ms |
| MLP classifier against NumPy | Maximum difference about 2e-7 |

Notes:

- The tiled C matmul was slightly slower than `ikj` at this size. NumPy's BLAS beats all hand-written variants because it adds register blocking, threading and tuned vector code.
- Fusion helps most when the operations are cheap. If the chain contains `gelu` or `sigmoid`, the transcendental functions make the kernel compute-bound and the gain shrinks.
- The CUDA and Triton files have not been verified on a GPU by the author of this README. Treat the first run on your own GPU as the real test.

---

## Troubleshooting

| Problem | Cause | Fix |
| --- | --- | --- |
| `WinError 193: %1 is not a valid Win32 application` | A 32-bit gcc built the DLL, but Python is 64-bit | Install the 64-bit MSYS2 UCRT64 gcc and put it first on PATH. `gcc -dumpmachine` must print `x86_64-w64-mingw32` |
| `gcc -dumpmachine` prints `mingw32` | An old compiler is earlier on the PATH | Run `where.exe gcc` and move `C:\msys64\ucrt64\bin` above the other entry, or use `$env:Path = "C:\msys64\ucrt64\bin;" + $env:Path` for the current terminal |
| `pacman` is not recognized in PowerShell | `pacman` only exists inside the MSYS2 terminal | Run it in the MSYS2 UCRT64 window, not PowerShell |
| `WinError 126` when loading the DLL | A runtime DLL is missing | Add `"-static-libgcc"` before `"-lm"` in the gcc command inside `build_shared_lib` in `c_backend.py` |
| `No C compiler found` | gcc is not installed or not on PATH | Install gcc as described in Setup |
| `Import "torch" could not be resolved` (Pylance) | PyTorch is not installed in the selected interpreter | Ignore it unless you need the GPU files, or install PyTorch and select the `.venv` interpreter in VS Code |
| `import triton` fails on Windows | Triton has no official Windows support | Use WSL2, Linux or Google Colab |
| Script not recognized as a command | Typed a path as a command | Run `python script.py` instead of typing the path alone |
| PowerShell blocks `Activate.ps1` | Execution policy | `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned` |

---

## Where this applies in the real world

| Area | How these ideas appear |
| --- | --- |
| Model inference serving | Graph optimization and fusion reduce latency and cost per request |
| Training frameworks | `torch.compile` and XLA fuse operations and generate GPU kernels |
| Edge and mobile AI | Memory planning and smaller graphs help models fit on small devices |
| AI accelerator and NPU software | A compiler maps the graph onto the chip's memory and compute units |
| GPU kernel engineering | Tiling, shared memory and fused epilogues, as in the CUDA and Triton files |
| Performance profiling | Roofline reasoning shows whether to fuse (memory-bound) or tile (compute-bound) |

---

## Limitations

- Tensors up to rank 2 only, float32 only.
- Fusion is greedy and covers elementwise chains. Matmul is not fused with its bias and activation.
- The GPU softmax kernel uses one thread per row, which is simple but not optimal.
- No autotuning, no gradients, no quantization.
- The C matmul variants do not match tuned libraries such as BLAS.

---

## Future work

1. Fuse matmul, bias and ReLU into one node in both backends.
2. Add LayerNorm, transpose and reduction operators, and support tensors above rank 2.
3. Add an autotuner that searches tile sizes per shape.
4. Import real models through `torch.fx` into the graph IR.
5. Add OpenMP threading and vector intrinsics to the C backend.
6. Add FP16 or INT8 quantization and study accuracy against speed.

---

## Demo guide

A suggested 12-minute order for presenting the project:

1. **Problem (1 min).** Explain that models are slow because of memory movement, and that the compiler rewrites the work to move less data.
2. **Architecture (1 min).** Walk the folder structure and the pipeline diagram above.
3. **Compiler at work (3 min).** Run `python examples\01_build_and_optimize.py`. Point out the original graph, the optimized graph, the generated C loop, and the match with the reference.
4. **Correctness (2 min).** Run `python -m pytest -q tests`. Optionally break one pass on purpose to show a test failing, then restore it.
5. **Measured benefit (3 min).** Run `python benchmarks\bench_cpu.py`. Quote your own numbers, and state plainly that NumPy still wins on matmul and why.
6. **GPU (1 min).** Show `gpu\matmul_naive_vs_tiled.cu` and explain shared-memory tiling. Show GPU numbers only if you have run them yourself.
7. **Close.** State what was built, what was measured, the limitations, and the next steps.

Before presenting, run every command once and save the benchmark output (`python benchmarks\bench_cpu.py > benchmark_output.txt`) as a backup.

---

## Concepts to be able to explain

- Why is a fused kernel faster than three separate kernels with identical arithmetic?
- Why does loop order change matmul speed when the maths is the same?
- Why does this C matmul still lose to NumPy?
- How do you know an optimization did not change the model's answers?
- What is the difference between a memory-bound and a compute-bound kernel?
- How does the CPU loop map onto GPU threads?


test:      ; python -m pytest -q tests
demo:      ; python examples/01_build_and_optimize.py && python examples/02_mlp_end_to_end.py
bench:     ; python benchmarks/bench_cpu.py
# --- need an NVIDIA GPU + CUDA toolkit ---
cuda:      ; nvcc -O3 -o gpu/matmul_bench gpu/matmul_naive_vs_tiled.cu -lcublas && ./gpu/matmul_bench
triton:    ; python gpu/triton_kernels.py
profile:   ; python gpu/profile_torch.py