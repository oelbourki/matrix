// Compares matrix multiplication on the GPU (matrix_ops.cu) and on one CPU core.
//
//   make benchmark
//
// The GPU time includes copying the matrices to the GPU and the result back,
// because matrix_mul_mat does both on every call.

#include "matrix_ops.h"
#include <algorithm>
#include <chrono>
#include <random>
#include <vector>

static const int REPEATS = 5;

static void cpu_mul_mat(const std::vector<float>& a, const std::vector<float>& b, std::vector<float>& result, int n) {
    std::fill(result.begin(), result.end(), 0.0f);
    // The i-k-j order reads memory row by row, so the CPU version is a fair opponent
    for (int i = 0; i < n; i++) {
        for (int k = 0; k < n; k++) {
            float value = a[i * n + k];
            for (int j = 0; j < n; j++) {
                result[i * n + j] += value * b[k * n + j];
            }
        }
    }
}

template <typename Function>
static double median_ms(Function run) {
    std::vector<double> times;
    for (int i = 0; i < REPEATS; i++) {
        auto start = std::chrono::steady_clock::now();
        run();
        std::chrono::duration<double, std::milli> elapsed = std::chrono::steady_clock::now() - start;
        times.push_back(elapsed.count());
    }
    std::sort(times.begin(), times.end());
    return times[REPEATS / 2];
}

int main() {
    cudaDeviceProp device;
    CUDA_CHECK(cudaGetDeviceProperties(&device, 0));
    printf("GPU: %s, median of %d runs\n\n", device.name, REPEATS);
    printf("| Matrix size | CPU, 1 core (ms) | GPU with copies (ms) | Speedup |\n");
    printf("|---|---|---|---|\n");

    std::mt19937 generator(42);
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);

    for (int n : {64, 256, 512, 1024, 2048}) {
        std::vector<float> a(n * n), b(n * n), cpu(n * n), gpu(n * n);
        for (float& value : a) value = uniform(generator);
        for (float& value : b) value = uniform(generator);

        // The first GPU call also starts CUDA, so it is not timed
        matrix_mul_mat(a.data(), b.data(), gpu.data(), n, n, n);

        double cpu_ms = median_ms([&] { cpu_mul_mat(a, b, cpu, n); });
        double gpu_ms = median_ms([&] { matrix_mul_mat(a.data(), b.data(), gpu.data(), n, n, n); });

        for (int i = 0; i < n * n; i++) {
            if (fabsf(cpu[i] - gpu[i]) > 1e-2f) {
                fprintf(stderr, "Results differ at %d: CPU %f, GPU %f\n", i, cpu[i], gpu[i]);
                return 1;
            }
        }
        printf("| %d x %d | %.2f | %.2f | %.1fx |\n", n, n, cpu_ms, gpu_ms, cpu_ms / gpu_ms);
    }
    return 0;
}
