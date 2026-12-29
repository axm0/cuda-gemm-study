# CUDA matrix multiplication

Five FP32 kernels show how memory access changes the cost of multiplying
two square matrices. On a Tesla T4, the 2048 × 2048 case went from
**143.2 ms to 4.91 ms**. Coalesced reads and register tiling made the
biggest differences. cuBLAS took 3.23 ms on the same inputs.

| Matrix size | Vectorized kernel | cuBLAS | Share of cuBLAS throughput |
|---|---:|---:|---:|
| 1024 | 0.666 ms | 0.507 ms | 76.1% |
| 2048 | 4.910 ms | 3.234 ms | 65.9% |
| 4096 | 39.478 ms | 32.702 ms | 82.8% |

These are means over 20 launches in one Colab session with unlocked clocks.
That run checked accuracy after warmup. The current harness also checks
the final timed output. [Full results and profiler counters](docs/RESULTS.md)
show each intermediate step.

## Check the saved results

Python 3 is enough to print the tables. Matplotlib adds a chart.

```sh
python3 scripts/plot.py
python3 -m unittest discover -s tests
```

## Run on an NVIDIA GPU

Use CMake and the CUDA toolkit. Replace 75 with the compute capability
of your GPU, such as 80 for an A100.

```sh
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=75 -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/gemm_bench --sizes 1024,2048,4096 --iters 20 --csv build/run.csv
python3 scripts/plot.py build/run.csv
```

Read the [kernels](src/kernels.cu), [timing harness](src/main.cu) and
[measurement protocol](docs/MEASUREMENT.md). The [profiling script](scripts/profile.sh)
requires Nsight Compute and access to hardware counters.
