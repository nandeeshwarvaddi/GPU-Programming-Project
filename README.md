# GPU Programming Project: Parallel BFS, SSSP and PageRank

CUDA C++ implementations of Breadth-First Search (BFS), Bellman-Ford Single-Source Shortest Path (SSSP) and PageRank, with sequential CPU references for correctness and performance comparison.

See [PROJECT_REPORT.pdf](PROJECT_REPORT.pdf) for the implementation summary, experimental results and limitations.

## 1. Requirements

- NVIDIA CUDA-capable GPU with compute capability 6.0 or newer (PageRank uses double-precision `atomicAdd`).
- Compatible NVIDIA driver and CUDA Toolkit with `nvcc` supporting C++17 and the selected GPU architecture.
- Supported host C++ compiler (GCC on Linux or MSVC on Windows).
- Sufficient host and device memory for the selected graph size.

Documented environments: Google Colab with Tesla T4 (`sm_75`) and a separate SSSP test environment using RTX 3050 Laptop GPU (`sm_86`), Windows 11, CUDA 13.3 and MSVC.

From a terminal at the repository root, check the tools:

```bash
nvidia-smi
nvcc --version
```

## 2. Repository structure

```text
.
├── README.md
├── PROJECT_REPORT.md
├── BFS_Comparision/
│   ├── bfs_comparision.cu
│   └── README_CPU_GPU_BFS_Comparison.md
├── BFS_Testinput/
│   ├── BFS_FileInput.cu
│   └── Testfiles/                 # 4 unweighted graphs
├── SSSP-BellmanFord/
│   ├── sssp.cu
│   ├── README.md
│   └── Testfiles/                 # 12 weighted graphs
├── Pagerank/
│   ├── Pagerank.cu
│   └── README.md
└── .vscode/                       # Optional editor settings
```

## 3. Build instructions

Run from the repository root. The following commands target Tesla T4. Replace `sm_75` with the architecture supported by your GPU (for example, `sm_86` for the RTX 3050 Laptop GPU); the installed CUDA Toolkit must support that target. No CMake or third-party libraries are required.

```bash
nvcc -O3 -std=c++17 -arch=sm_75 BFS_Comparision/bfs_comparision.cu -o bfs
nvcc -O3 -std=c++17 -arch=sm_75 BFS_Testinput/BFS_FileInput.cu -o bfs_file
nvcc -O3 -std=c++17 -arch=sm_75 SSSP-BellmanFord/sssp.cu -o sssp
nvcc -O3 -std=c++17 -arch=sm_75 Pagerank/Pagerank.cu -o pagerank
```

On Windows, use a Visual Studio Developer Command Prompt or Developer PowerShell with CUDA configured, substitute the appropriate `-arch` flag, append `.exe` to each output name, and run the corresponding `.exe` (e.g. `./bfs.exe` in PowerShell). The `.vscode` configurations are optional and contain machine-specific settings; they are not required for these builds.

## 4. Run and verify

### 4.1 BFS

The static BFS example uses an adjacency matrix and reports CPU and GPU execution times. The file-input version uses CSR, level-synchronous frontiers, `atomicCAS` and `atomicAdd`, and reports GPU traversal time and exact CPU/GPU distance agreement.

```bash
./bfs
./bfs_file BFS_Testinput/Testfiles/graph_small.txt
./bfs_file BFS_Testinput/Testfiles/graph_disconnected.txt
./bfs_file BFS_Testinput/Testfiles/graph_large.txt
./bfs_file BFS_Testinput/Testfiles/graph_10000.txt
```

The optional second argument to `bfs_file` selects the source vertex (default 0):

```bash
./bfs_file BFS_Testinput/Testfiles/graph_small.txt 2
```

File input: first line `V E`, followed by E lines `u v` (zero-based undirected edges). Expected verification: `Result Verification: PASSED` (static example) and `CPU/GPU distance comparison: PASS` (file input). From source 0 the disconnected test reaches 4 of 7 vertices.

### 4.2 Bellman-Ford SSSP

The CPU reference uses in-place relaxation. The GPU uses outgoing-edge CSR, one thread per vertex, `atomicMin`, double buffering and a convergence flag. The source is fixed at 0 and the current implementation uses 512 threads per block.

```bash
./sssp SSSP-BellmanFord/Testfiles/Graph.txt
./sssp SSSP-BellmanFord/Testfiles/NegativeWeightGraph.txt
./sssp SSSP-BellmanFord/Testfiles/GraphBenchmark3.txt
```

To run all 12 supplied datasets on Linux or Colab using Bash:

```bash
for graph in SSSP-BellmanFord/Testfiles/*.txt; do
  ./sssp "$graph" || exit 1
done
```

File input: first line `V E`, followed by E lines `u v weight` (zero-based directed edges and integer weights). Expected checks: `CPU vs GPU SSSP: PASS` and `GPU CSR transfer verification: PASS`. Inspect both printed checks; the current SSSP executable can return zero even when a comparison fails. Negative weights are supported, but reachable negative cycles are not detected.

### 4.3 PageRank

PageRank uses incoming-edge CSR, contribution and update kernels, shared-memory reductions, atomic accumulation and double buffering. Parameters: damping 0.85, convergence tolerance `1e-6`, maximum 100 iterations and verification tolerance `1e-6`. Block sizes 64, 128, 256, 512 and 1024 are automatically tested, subject to device support.

```bash
./pagerank --random 1000 8
./pagerank --random 10000 8
./pagerank --random 100000 8
./pagerank --random 1000000 8
```

The arguments are vertex count and target average out-degree; the random generator uses a fixed seed. The program also accepts a directed edge list with one `u v` pair per line (no `V E` header; `#` and `%` comments are allowed):

```bash
printf '0 1\n0 2\n1 3\n2 3\n3 4\n' > pagerank_input.txt
./pagerank pagerank_input.txt
```

Expected output: `PASS` for each supported block size, `Verification: all GPU results match the CPU reference`, and GPU rank sum approximately 1. The program prints the rank sum of the last tested GPU configuration; it is informational rather than a separate pass/fail assertion.

## 5. Documented evaluation summary

| Algorithm | Experiments | Reported outcome |
|---|---|---|
| BFS | Four file-input graphs, 5–10,000 vertices | CPU/GPU distance checks passed |
| SSSP | Twelve weighted graph files, including negative edges | Distance and CSR transfer checks passed; speedup varied |
| PageRank | Four graph sizes, up to 1 million vertices | CPU/GPU checks passed; best reported 13.88× kernel and 10.34× end-to-end speedup |

These are previously recorded measurements and checks from the project documentation, not guaranteed timings on another GPU. For numerical results and distinctions between timing intervals, see [PROJECT_REPORT.pdf](PROJECT_REPORT.pdf). The [SSSP detailed documentation](SSSP-BellmanFord/README.md) describes the separate RTX 3050 experiments.

## 6. Limitations

- BFS uses host-controlled frontier iteration; narrow frontiers and high-diameter graphs can limit GPU utilization.
- Bellman-Ford requires repeated synchronization and does not explicitly detect negative cycles; extreme integer weights may overflow distance calculations.
- Graph-degree imbalance can affect all three algorithms. Timing results are hardware- and workload-dependent.
- Further work includes repeated benchmarking, raw timing logs, load balancing and reducing synchronization and transfer overhead.

## 7. Contributors

This is a collaborative academic GPU Programming project. Refer to the repository commit history and pull requests for individual contributions.
