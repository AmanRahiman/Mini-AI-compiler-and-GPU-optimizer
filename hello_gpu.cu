#include <stdio.h>
#include <cuda_runtime.h>

__global__ void helloKernel(int *data)
{
    *data = 42;
}

int main()
{
    int *deviceData;
    int hostData = 0;

    cudaError_t error = cudaMalloc(&deviceData, sizeof(int));
    if (error != cudaSuccess) {
        printf("cudaMalloc failed: %s\n", cudaGetErrorString(error));
        return 1;
    }

    helloKernel<<<1, 1>>>(deviceData);

    error = cudaDeviceSynchronize();
    if (error != cudaSuccess) {
        printf("Kernel failed: %s\n", cudaGetErrorString(error));
        cudaFree(deviceData);
        return 1;
    }

    error = cudaMemcpy(&hostData, deviceData, sizeof(int),
                       cudaMemcpyDeviceToHost);
    if (error != cudaSuccess) {
        printf("cudaMemcpy failed: %s\n", cudaGetErrorString(error));
        cudaFree(deviceData);
        return 1;
    }

    printf("GPU calculation result: %d\n", hostData);

    cudaFree(deviceData);
    return 0;
}
