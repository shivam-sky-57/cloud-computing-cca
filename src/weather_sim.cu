#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

// Error checking macro for CUDA API calls
#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err = (call);                                              \
        if (err != cudaSuccess) {                                              \
            std::cerr << "CUDA Error: " << cudaGetErrorString(err) << " at "   \
                      << __FILE__ << ":" << __LINE__ << std::endl;             \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

// Simulation constants matching the report
constexpr float ALPHA = 0.01f;       // Diffusion coefficient
constexpr float DT = 1.0f;           // Time step size
constexpr float DX = 1.0f;           // Spatial grid spacing
constexpr int DEFAULT_TIMESTEPS = 500;
constexpr int BLOCK_SIZE = 16;       // 16x16 threads per block
constexpr float TOLERANCE = 1e-4f;   // Floating-point verification tolerance

struct BenchmarkResult {
    int gridSize;
    long long totalPoints;
    double cpuTimeMs;
    double gpuKernelMs;
    double gpuE2EMs;
    double kernelSpeedup;
    double e2eSpeedup;
    bool matched;
    float maxError;
};

/**
 * Initializes an N x N temperature grid with a cool ambient background (20.0 C)
 * and a localized warm air mass heat source (100.0 C) in the center.
 */
void initializeGrid(std::vector<float>& grid, int N) {
    const float ambientTemp = 20.0f;
    const float sourceTemp = 100.0f;

    int start = N / 4;
    int end = (3 * N) / 4;

    for (int row = 0; row < N; ++row) {
        for (int col = 0; col < N; ++col) {
            if (row >= start && row < end && col >= start && col < end) {
                grid[static_cast<size_t>(row) * N + col] = sourceTemp;
            } else {
                grid[static_cast<size_t>(row) * N + col] = ambientTemp;
            }
        }
    }
}

/**
 * CPU sequential 2D finite-difference heat diffusion solver.
 * Updates interior cells using the 5-point stencil over `timesteps` iterations.
 */
double solveCPU(const std::vector<float>& initialGrid,
                std::vector<float>& outGrid,
                int N,
                int timesteps) {
    size_t totalCells = static_cast<size_t>(N) * N;
    std::vector<float> oldGrid = initialGrid;
    std::vector<float> newGrid = initialGrid;

    const float coeff = (ALPHA * DT) / (DX * DX);

    auto startTime = std::chrono::high_resolution_clock::now();

    for (int t = 0; t < timesteps; ++t) {
        for (int row = 1; row < N - 1; ++row) {
            for (int col = 1; col < N - 1; ++col) {
                size_t idx = static_cast<size_t>(row) * N + col;
                float center = oldGrid[idx];
                float up = oldGrid[idx - N];
                float down = oldGrid[idx + N];
                float left = oldGrid[idx - 1];
                float right = oldGrid[idx + 1];

                newGrid[idx] = center + coeff * (up + down + left + right - 4.0f * center);
            }
        }
        std::swap(oldGrid, newGrid);
    }

    auto endTime = std::chrono::high_resolution_clock::now();
    outGrid = std::move(oldGrid);

    std::chrono::duration<double, std::milli> elapsed = endTime - startTime;
    return elapsed.count();
}

/**
 * CUDA kernel for 2D finite-difference heat diffusion.
 * Each thread computes one interior grid cell using register memory.
 */
__global__ void heatDiffusionKernel(const float* __restrict__ oldGrid,
                                    float* __restrict__ newGrid,
                                    int N,
                                    float coeff) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row > 0 && row < N - 1 && col > 0 && col < N - 1) {
        size_t idx = static_cast<size_t>(row) * N + col;
        float center = oldGrid[idx];
        float up = oldGrid[idx - N];
        float down = oldGrid[idx + N];
        float left = oldGrid[idx - 1];
        float right = oldGrid[idx + 1];

        newGrid[idx] = center + coeff * (up + down + left + right - 4.0f * center);
    }
}

/**
 * GPU CUDA 2D heat diffusion solver using ping-pong device buffers.
 * Measures both pure kernel execution time and end-to-end GPU time
 * (allocation + H2D copy + kernel launches + D2H copy + deallocation).
 */
void solveGPU(const std::vector<float>& initialGrid,
              std::vector<float>& outGrid,
              int N,
              int timesteps,
              double& outKernelMs,
              double& outE2EMs) {
    size_t totalCells = static_cast<size_t>(N) * N;
    size_t bytes = totalCells * sizeof(float);
    outGrid.resize(totalCells);

    const float coeff = (ALPHA * DT) / (DX * DX);

    dim3 threadsPerBlock(BLOCK_SIZE, BLOCK_SIZE);
    dim3 numBlocks((N + BLOCK_SIZE - 1) / BLOCK_SIZE,
                   (N + BLOCK_SIZE - 1) / BLOCK_SIZE);

    auto e2eStart = std::chrono::high_resolution_clock::now();

    // Step 1: Allocate ping-pong device buffers
    float* d_old = nullptr;
    float* d_new = nullptr;
    CUDA_CHECK(cudaMalloc(&d_old, bytes));
    CUDA_CHECK(cudaMalloc(&d_new, bytes));

    // Step 2: Copy initial grid from host to both device buffers (preserves boundaries)
    CUDA_CHECK(cudaMemcpy(d_old, initialGrid.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_new, initialGrid.data(), bytes, cudaMemcpyHostToDevice));

    // Create CUDA events for pure kernel timing
    cudaEvent_t kernelStart, kernelStop;
    CUDA_CHECK(cudaEventCreate(&kernelStart));
    CUDA_CHECK(cudaEventCreate(&kernelStop));

    CUDA_CHECK(cudaEventRecord(kernelStart));

    // Step 3 & 4: Launch kernel once per timestep and swap ping-pong buffers
    for (int t = 0; t < timesteps; ++t) {
        heatDiffusionKernel<<<numBlocks, threadsPerBlock>>>(d_old, d_new, N, coeff);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        std::swap(d_old, d_new);
    }

    CUDA_CHECK(cudaEventRecord(kernelStop));
    CUDA_CHECK(cudaEventSynchronize(kernelStop));

    float kernelMsFloat = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&kernelMsFloat, kernelStart, kernelStop));
    outKernelMs = static_cast<double>(kernelMsFloat);

    // Step 5: Copy final result back to host (d_old holds the latest result after swap)
    CUDA_CHECK(cudaMemcpy(outGrid.data(), d_old, bytes, cudaMemcpyDeviceToHost));

    // Step 6: Free GPU resources
    CUDA_CHECK(cudaEventDestroy(kernelStart));
    CUDA_CHECK(cudaEventDestroy(kernelStop));
    CUDA_CHECK(cudaFree(d_old));
    CUDA_CHECK(cudaFree(d_new));

    auto e2eEnd = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> e2eElapsed = e2eEnd - e2eStart;
    outE2EMs = e2eElapsed.count();
}

/**
 * Verifies every cell of the GPU output against the CPU reference output.
 */
bool verifyResults(const std::vector<float>& cpuGrid,
                   const std::vector<float>& gpuGrid,
                   float& outMaxError) {
    outMaxError = 0.0f;
    bool match = true;
    for (size_t i = 0; i < cpuGrid.size(); ++i) {
        float diff = std::fabs(cpuGrid[i] - gpuGrid[i]);
        if (diff > outMaxError) {
            outMaxError = diff;
        }
        if (diff > TOLERANCE) {
            match = false;
        }
    }
    return match;
}

BenchmarkResult runSimulation(int N, int timesteps) {
    size_t totalCells = static_cast<size_t>(N) * N;
    std::vector<float> initialGrid(totalCells);
    std::vector<float> cpuOut(totalCells);
    std::vector<float> gpuOut(totalCells);

    initializeGrid(initialGrid, N);

    double cpuMs = solveCPU(initialGrid, cpuOut, N, timesteps);

    double kernelMs = 0.0;
    double e2eMs = 0.0;
    solveGPU(initialGrid, gpuOut, N, timesteps, kernelMs, e2eMs);

    float maxErr = 0.0f;
    bool matched = verifyResults(cpuOut, gpuOut, maxErr);

    BenchmarkResult res;
    res.gridSize = N;
    res.totalPoints = static_cast<long long>(totalCells);
    res.cpuTimeMs = cpuMs;
    res.gpuKernelMs = kernelMs;
    res.gpuE2EMs = e2eMs;
    res.kernelSpeedup = (kernelMs > 0.0) ? (cpuMs / kernelMs) : 0.0;
    res.e2eSpeedup = (e2eMs > 0.0) ? (cpuMs / e2eMs) : 0.0;
    res.matched = matched;
    res.maxError = maxErr;
    return res;
}

void printTableHeader() {
    std::cout << std::left
              << std::setw(18) << "Grid Size"
              << std::setw(14) << "CPU (ms)"
              << std::setw(15) << "Kernel (ms)"
              << std::setw(14) << "E2E (ms)"
              << std::setw(16) << "Kernel Speedup"
              << std::setw(14) << "E2E Speedup"
              << std::setw(10) << "Match"
              << "\n";
    std::cout << std::string(101, '-') << "\n";
}

void printResultRow(const BenchmarkResult& r) {
    std::string gridLabel = std::to_string(r.gridSize) + "x" + std::to_string(r.gridSize);
    std::cout << std::left << std::fixed << std::setprecision(2)
              << std::setw(18) << gridLabel
              << std::setw(14) << r.cpuTimeMs
              << std::setw(15) << r.gpuKernelMs
              << std::setw(14) << r.gpuE2EMs
              << std::setw(16) << (std::to_string(r.kernelSpeedup).substr(0, 6) + "x")
              << std::setw(14) << (std::to_string(r.e2eSpeedup).substr(0, 6) + "x")
              << std::setw(10) << (r.matched ? "MATCH" : "MISMATCH")
              << "\n";
}

void writeCSV(const std::vector<BenchmarkResult>& results, const std::string& filename) {
    std::ofstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Warning: Could not write CSV to " << filename << "\n";
        return;
    }
    file << "grid_size,total_points,cpu_ms,gpu_kernel_ms,gpu_e2e_ms,kernel_speedup,e2e_speedup,match,max_error\n";
    for (const auto& r : results) {
        file << r.gridSize << ","
             << r.totalPoints << ","
             << std::fixed << std::setprecision(4)
             << r.cpuTimeMs << ","
             << r.gpuKernelMs << ","
             << r.gpuE2EMs << ","
             << r.kernelSpeedup << ","
             << r.e2eSpeedup << ","
             << (r.matched ? "MATCH" : "MISMATCH") << ","
             << std::scientific << r.maxError << "\n";
    }
    std::cout << "\nSaved benchmark results to " << filename << "\n";
}

int main(int argc, char* argv[]) {
    int deviceCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
    if (deviceCount == 0) {
        std::cerr << "No CUDA-capable GPU detected.\n";
        return EXIT_FAILURE;
    }

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::cout << "=====================================================================\n";
    std::cout << " GPU-Accelerated Parallel Weather & Climate Simulation (CUDA)\n";
    std::cout << " Device: " << prop.name
              << " | Compute Capability: " << prop.major << "." << prop.minor
              << " | VRAM: " << (prop.totalGlobalMem / (1024 * 1024)) << " MiB\n";
    std::cout << "=====================================================================\n\n";

    // Warm up CUDA context so first benchmark doesn't absorb driver init if desired,
    // or keep raw E2E as in the report. Here we parse CLI args:
    //   No args or --benchmark : runs all 5 grid sizes from the report (128..4096)
    //   <N> [timesteps]        : runs a single grid size N x N
    if (argc >= 2 && std::string(argv[1]) != "--benchmark") {
        int N = std::atoi(argv[1]);
        int timesteps = (argc >= 3) ? std::atoi(argv[2]) : DEFAULT_TIMESTEPS;
        if (N < 3 || timesteps < 1) {
            std::cerr << "Usage: " << argv[0] << " [grid_size >= 3] [timesteps >= 1]\n";
            return EXIT_FAILURE;
        }
        std::cout << "Running single simulation: " << N << "x" << N
                  << " for " << timesteps << " timesteps...\n\n";
        printTableHeader();
        BenchmarkResult res = runSimulation(N, timesteps);
        printResultRow(res);
        std::cout << "\nMax absolute error: " << std::scientific << res.maxError << "\n";
    } else {
        std::vector<int> gridSizes = {128, 512, 1024, 2048, 4096};
        int timesteps = DEFAULT_TIMESTEPS;
        std::cout << "Running full benchmark suite (" << timesteps << " timesteps each)...\n\n";
        printTableHeader();

        std::vector<BenchmarkResult> results;
        for (int N : gridSizes) {
            BenchmarkResult res = runSimulation(N, timesteps);
            printResultRow(res);
            results.push_back(res);
        }
        writeCSV(results, "results.csv");
    }

    return EXIT_SUCCESS;
}
