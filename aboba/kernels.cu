
#include <cstdio>
#include <cuda_runtime.h>

__global__ void helloFromGPU()
{
    printf("Hello from GPU! Thread %d, Block %d\n",
           threadIdx.x, blockIdx.x);
}

int main()
{
    int deviceCount = 0;

    cudaError_t err = cudaGetDeviceCount(&deviceCount);

    if (err == cudaErrorNoDevice) {
        printf("No device bro\n");
        return 1;
    }

    if (err == cudaErrorInsufficientDriver) {
        printf("No driver bro\n");
        return 1;
    }

    if (err != cudaSuccess)
    {
        printf("CUDA error: %d, %s\n", err, cudaGetErrorString(err));
        return 1;
    }

    if (deviceCount == 0)
    {
        printf("No CUDA-capable GPU detected.\n");
        return 0;
    }

    printf("Hello from CPU!\n");
    printf("GPU count: %d\n", deviceCount);

    helloFromGPU<<<2, 4>>>();

    err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        printf("Kernel launch error: %s\n", cudaGetErrorString(err));
        return 1;
    }

    err = cudaDeviceSynchronize();
    if (err != cudaSuccess)
    {
        printf("Kernel execution error: %s\n", cudaGetErrorString(err));
        return 1;
    }

    printf("GPU execution completed!\n");

    return 0;
}
