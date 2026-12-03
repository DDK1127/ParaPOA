// Checks that the CUDA toolchain and the GPU work: lists the devices, runs a
// tiny kernel on each, and prints the limits that the GPU code must respect
// (they differ between GPUs, so the code queries them instead of assuming an
// RTX A6000).
#include <cstdio>

#include <cuda_runtime.h>

__global__ void Iota(int* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = i;
}

namespace {

// Runs the test kernel; returns the first CUDA error (cudaSuccess if fine).
cudaError_t TestKernel() {
    const int n = 1 << 20;
    int* buf = nullptr;
    cudaError_t err = cudaMalloc(&buf, n * sizeof(int));
    if (err != cudaSuccess) return err;
    Iota<<<(n + 255) / 256, 256>>>(buf, n);
    int last = -1;
    err = cudaGetLastError();
    if (err == cudaSuccess) err = cudaMemcpy(&last, buf + n - 1, sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(buf);
    if (err == cudaSuccess && last != n - 1) err = cudaErrorUnknown;
    return err;
}

}  // namespace

int main() {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count == 0) {
        std::printf("no usable CUDA device (%s)\n", cudaGetErrorString(err));
        return 1;
    }

    int runtime = 0, driver = 0;
    cudaRuntimeGetVersion(&runtime);
    cudaDriverGetVersion(&driver);
    std::printf("CUDA runtime %d.%d, driver supports up to %d.%d\n", runtime / 1000,
                runtime % 1000 / 10, driver / 1000, driver % 1000 / 10);

    int failures = 0;
    for (int d = 0; d < count; ++d) {
        cudaSetDevice(d);
        cudaDeviceProp p;
        cudaGetDeviceProperties(&p, d);
        size_t free_mem = 0, total_mem = 0;
        cudaMemGetInfo(&free_mem, &total_mem);

        err = TestKernel();
        failures += (err != cudaSuccess);
        std::printf("GPU %d: %s (sm_%d%d)\n", d, p.name, p.major, p.minor);
        std::printf("  SMs %d, memory %.1f GB free of %.1f GB\n", p.multiProcessorCount,
                    free_mem / 1e9, total_mem / 1e9);
        std::printf("  shared memory per block %zu KB (opt-in max %zu KB), warp size %d\n",
                    p.sharedMemPerBlock / 1024, p.sharedMemPerBlockOptin / 1024, p.warpSize);
        if (err == cudaSuccess) {
            std::printf("  test kernel: OK\n");
        } else {
            std::printf("  test kernel: FAILED (%s)\n", cudaGetErrorString(err));
            if (err == cudaErrorNoKernelImageForDevice || err == cudaErrorUnsupportedPtxVersion)
                std::printf("  -> rebuild for this GPU: cmake -B build -DPARAPOA_CUDA_ARCHS=%d%d\n",
                            p.major, p.minor);
        }
    }
    return failures ? 1 : 0;
}
