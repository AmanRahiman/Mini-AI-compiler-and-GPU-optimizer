// Naive vs shared-memory-tiled vs cuBLAS matmul. Needs an NVIDIA GPU + CUDA toolkit.
//   nvcc -O3 -o matmul_bench matmul_naive_vs_tiled.cu -lcublas && ./matmul_bench [N]
// Learn: global-memory traffic, shared memory, __syncthreads, GFLOP/s, why vendor libraries are hard to beat.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#define CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA error %s at %d\n", cudaGetErrorString(e), __LINE__); exit(1);} } while (0)
#define TILE 16

// Every thread computes ONE output element and reads a full row of A and column of B straight from
// global memory: 2*N loads per output, many of them redundant across neighbouring threads.
__global__ void matmul_naive(const float* A, const float* B, float* C, int N) {
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (row < N && col < N) {
    float s = 0.f;
    for (int k = 0; k < N; ++k) s += A[row * N + k] * B[k * N + col];
    C[row * N + col] = s;
  }
}

// A thread block cooperatively loads a TILE x TILE tile of A and B into shared memory (on-chip, ~100x faster
// than DRAM), every thread reuses those values TILE times, then the block slides to the next tile.
// Global loads drop by a factor of TILE.
__global__ void matmul_tiled(const float* A, const float* B, float* C, int N) {
  __shared__ float As[TILE][TILE], Bs[TILE][TILE];
  int row = blockIdx.y * TILE + threadIdx.y, col = blockIdx.x * TILE + threadIdx.x;
  float acc = 0.f;
  for (int t = 0; t < (N + TILE - 1) / TILE; ++t) {
    int ac = t * TILE + threadIdx.x, br = t * TILE + threadIdx.y;
    As[threadIdx.y][threadIdx.x] = (row < N && ac < N) ? A[row * N + ac] : 0.f;
    Bs[threadIdx.y][threadIdx.x] = (br < N && col < N) ? B[br * N + col] : 0.f;
    __syncthreads();                       // wait until the whole tile is loaded
    for (int k = 0; k < TILE; ++k) acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
    __syncthreads();                       // wait before overwriting the tile
  }
  if (row < N && col < N) C[row * N + col] = acc;
}

template <typename F>
float time_ms(F launch, int iters = 20) {
  cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
  launch(); CHECK(cudaDeviceSynchronize());          // warm-up
  cudaEventRecord(a);
  for (int i = 0; i < iters; ++i) launch();
  cudaEventRecord(b); cudaEventSynchronize(b);
  float ms; cudaEventElapsedTime(&ms, a, b);
  return ms / iters;
}

float max_diff(const float* x, const float* y, size_t n) {
  float m = 0.f; for (size_t i = 0; i < n; ++i) m = fmaxf(m, fabsf(x[i] - y[i])); return m;
}

int main(int argc, char** argv) {
  int N = argc > 1 ? atoi(argv[1]) : 1024;
  size_t bytes = (size_t)N * N * sizeof(float);
  float *hA = (float*)malloc(bytes), *hB = (float*)malloc(bytes), *hC1 = (float*)malloc(bytes), *hC2 = (float*)malloc(bytes), *hC3 = (float*)malloc(bytes);
  for (size_t i = 0; i < (size_t)N * N; ++i) { hA[i] = rand() / (float)RAND_MAX - .5f; hB[i] = rand() / (float)RAND_MAX - .5f; }
  float *A, *B, *C1, *C2, *C3;
  CHECK(cudaMalloc(&A, bytes)); CHECK(cudaMalloc(&B, bytes)); CHECK(cudaMalloc(&C1, bytes)); CHECK(cudaMalloc(&C2, bytes)); CHECK(cudaMalloc(&C3, bytes));
  CHECK(cudaMemcpy(A, hA, bytes, cudaMemcpyHostToDevice)); CHECK(cudaMemcpy(B, hB, bytes, cudaMemcpyHostToDevice));

  dim3 block(TILE, TILE), grid((N + TILE - 1) / TILE, (N + TILE - 1) / TILE);
  cublasHandle_t h; cublasCreate(&h); const float alpha = 1.f, beta = 0.f;

  float t_naive = time_ms([&] { matmul_naive<<<grid, block>>>(A, B, C1, N); });
  float t_tiled = time_ms([&] { matmul_tiled<<<grid, block>>>(A, B, C2, N); });
  // cuBLAS is column-major; computing B^T * A^T in column-major == (A*B) in row-major.
  float t_blas  = time_ms([&] { cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha, B, N, A, N, &beta, C3, N); });

  CHECK(cudaMemcpy(hC1, C1, bytes, cudaMemcpyDeviceToHost)); CHECK(cudaMemcpy(hC2, C2, bytes, cudaMemcpyDeviceToHost)); CHECK(cudaMemcpy(hC3, C3, bytes, cudaMemcpyDeviceToHost));
  double flops = 2.0 * N * N * N;
  printf("N=%d\n%-8s %9.3f ms  %8.1f GFLOP/s  max|diff vs cuBLAS|=%.2e\n", N, "naive", t_naive, flops / t_naive / 1e6, max_diff(hC1, hC3, (size_t)N * N));
  printf("%-8s %9.3f ms  %8.1f GFLOP/s  max|diff vs cuBLAS|=%.2e\n", "tiled", t_tiled, flops / t_tiled / 1e6, max_diff(hC2, hC3, (size_t)N * N));
  printf("%-8s %9.3f ms  %8.1f GFLOP/s\n", "cuBLAS", t_blas, flops / t_blas / 1e6);
  return 0;
}