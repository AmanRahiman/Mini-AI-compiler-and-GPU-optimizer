"""Triton GPU kernels (Python-embedded GPU language; this is what torch.compile generates under the hood).
Needs: NVIDIA GPU, `pip install torch` (ships Triton on Linux).   Run:  python gpu/triton_kernels.py

Mental model: a Triton "program" processes a whole BLOCK of elements; you write block-level code and the
compiler handles threads, vectorised loads, shared memory and tensor cores.
"""
import torch
import triton
import triton.language as tl


# ---- 1. vector add: the "hello world"; shows program ids, offsets, masks --------------------------------------
@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n                                   # last block may be partial
    tl.store(out_ptr + offs, tl.load(x_ptr + offs, mask=mask) + tl.load(y_ptr + offs, mask=mask), mask=mask)


def add(x, y):
    out = torch.empty_like(x)
    add_kernel[(triton.cdiv(x.numel(), 1024),)](x, y, out, x.numel(), BLOCK=1024)
    return out


# ---- 2. fused softmax: one program per row, whole row stays in SRAM/registers (1 read + 1 write) --------------
@triton.jit
def softmax_kernel(x_ptr, out_ptr, stride, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < n_cols
    x = tl.load(x_ptr + row * stride + offs, mask=mask, other=-float("inf"))
    x = x - tl.max(x, axis=0)
    num = tl.exp(x)
    tl.store(out_ptr + row * stride + offs, num / tl.sum(num, axis=0), mask=mask)


def softmax(x):
    R, C = x.shape
    out = torch.empty_like(x)
    softmax_kernel[(R,)](x, out, x.stride(0), C, BLOCK=triton.next_power_of_2(C))
    return out


# ---- 3. matmul with FUSED epilogue (bias + ReLU): what the compiler's fusion pass would emit for matmul->add->relu
@triton.jit
def linear_kernel(a_ptr, b_ptr, bias_ptr, c_ptr, M, N, K,
                  sam, sak, sbk, sbn, scm, scn,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, RELU: tl.constexpr):
    pid_m, pid_n = tl.program_id(0), tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    a_ptrs = a_ptr + offs_m[:, None] * sam + offs_k[None, :] * sak
    b_ptrs = b_ptr + offs_k[:, None] * sbk + offs_n[None, :] * sbn
    acc = tl.zeros((BM, BN), dtype=tl.float32)                       # accumulator lives in registers
    for k in range(0, tl.cdiv(K, BK)):                               # march along K, one BK-wide tile at a time
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < K - k * BK), other=0.0)
        b = tl.load(b_ptrs, mask=(offs_k[:, None] < K - k * BK) & (offs_n[None, :] < N), other=0.0)
        acc += tl.dot(a, b)                                          # maps to tensor-core MMA instructions
        a_ptrs += BK * sak
        b_ptrs += BK * sbk
    acc += tl.load(bias_ptr + offs_n, mask=offs_n < N, other=0.0)[None, :]   # epilogue fused: no extra kernel,
    if RELU:                                                                  # no round trip of C through DRAM
        acc = tl.maximum(acc, 0.0)
    c_ptrs = c_ptr + offs_m[:, None] * scm + offs_n[None, :] * scn
    tl.store(c_ptrs, acc, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


def linear(a, b, bias, relu=True, BM=64, BN=64, BK=32):
    M, K = a.shape
    _, N = b.shape
    c = torch.empty((M, N), device=a.device, dtype=a.dtype)
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    linear_kernel[grid](a, b, bias, c, M, N, K, a.stride(0), a.stride(1), b.stride(0), b.stride(1),
                        c.stride(0), c.stride(1), BM=BM, BN=BN, BK=BK, RELU=relu)
    return c


if __name__ == "__main__":
    assert torch.cuda.is_available(), "This file needs an NVIDIA GPU (try a free Colab/Kaggle T4)."
    dev = "cuda"
    torch.manual_seed(0)
    x, y = torch.randn(1 << 24, device=dev), torch.randn(1 << 24, device=dev)
    assert torch.allclose(add(x, y), x + y)

    s = torch.randn(4096, 1000, device=dev)
    assert torch.allclose(softmax(s), torch.softmax(s, dim=1), atol=1e-5)

    A, W, b = torch.randn(2048, 2048, device=dev), torch.randn(2048, 2048, device=dev), torch.randn(2048, device=dev)
    ref = torch.relu(A @ W + b)
    # fp32 tl.dot uses TF32 tensor cores by default -> compare with a loose tolerance
    print("linear+relu max err:", (linear(A, W, b) - ref).abs().max().item())

    for name, fn in [("torch eager (matmul, add, relu = 3 kernels)", lambda: torch.relu(A @ W + b)),
                     ("triton fused linear+relu", lambda: linear(A, W, b))]:
        ms = triton.testing.do_bench(fn)
        print(f"{name:<48} {ms:8.3f} ms  {2 * 2048**3 / ms / 1e9:8.1f} TFLOP/s")
    ms_add = triton.testing.do_bench(lambda: add(x, y))
    print(f"vector add: {ms_add:.3f} ms -> {3 * x.numel() * 4 / ms_add / 1e6:.0f} GB/s (compare to your GPU's peak memory bandwidth)")