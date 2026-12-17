#include <cuda_runtime.h>

__global__ void testKernel(int *data)
{
    *data = 42;
}

int main()
{
    return 0;
}