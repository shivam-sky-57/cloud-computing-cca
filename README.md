# GPU-Accelerated Parallel Weather and Climate Simulation Using CUDA

A basic CUDA C++ project implementing the **2D Heat Diffusion Finite-Difference Solver** described in the *Parallel Computing (BCS702) CCA 1 Report*.

## Project Structure

```
Weather/
├── src/
│   └── weather_sim.cu       # CPU sequential + CUDA 2D stencil solver & benchmark
├── scripts/
│   └── plot_results.py      # Generates the 3 performance graphs from results.csv
├── CMakeLists.txt           # CMake build configuration
├── Makefile                 # Make build configuration (Linux / Colab)
└── README.md
```

## Simulation Details

- **Governing PDE**: $\frac{\partial T}{\partial t} = \alpha \left(\frac{\partial^2 T}{\partial x^2} + \frac{\partial^2 T}{\partial y^2}\right)$
- **Parameters**: $\alpha = 0.01$, $\Delta t = 1.0$, $\Delta x = 1.0$, `500` timesteps
- **CUDA Configuration**: `16 x 16` threads per block, `ceil(N / 16) x ceil(N / 16)` grid, ping-pong device buffers (`d_old`, `d_new`)
- **Benchmark Resolutions**: `128x128`, `512x512`, `1024x1024`, `2048x2048`, `4096x4096`

## Prerequisites

- **NVIDIA CUDA Toolkit** (`nvcc`) + C++ host compiler (MSVC on Windows, `g++` on Linux)
- **NVIDIA GPU** (e.g., local GeForce RTX 2050 or Google Colab Tesla T4)
- **Python 3 + matplotlib** (optional, for generating graphs)

## Build & Run

### Option 1: Direct `nvcc` (Windows / Linux / Google Colab)

```bash
nvcc -O3 -std=c++14 src/weather_sim.cu -o weather_sim
```

Run the full 5-grid benchmark from the report (outputs table + `results.csv`):
```bash
./weather_sim --benchmark
```

Run a single grid size (e.g., `128x128` for `500` timesteps):
```bash
./weather_sim 128 500
```

### Option 2: `make` (Linux / Colab)

```bash
make
make run
```

### Option 3: `CMake` (Windows / Linux)

```bash
cmake -B build
cmake --build build --config Release
```

### Generate Performance Graphs (Optional)

```bash
pip install matplotlib
python scripts/plot_results.py results.csv
```

This generates `graph1_execution_time.png`, `graph2_speedup_scaling.png`, and `graph3_overhead_breakdown.png`.
