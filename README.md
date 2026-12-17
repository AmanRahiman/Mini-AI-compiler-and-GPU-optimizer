test:      ; python -m pytest -q tests
demo:      ; python examples/01_build_and_optimize.py && python examples/02_mlp_end_to_end.py
bench:     ; python benchmarks/bench_cpu.py
# --- need an NVIDIA GPU + CUDA toolkit ---
cuda:      ; nvcc -O3 -o gpu/matmul_bench gpu/matmul_naive_vs_tiled.cu -lcublas && ./gpu/matmul_bench
triton:    ; python gpu/triton_kernels.py
profile:   ; python gpu/profile_torch.py