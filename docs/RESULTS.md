# FP32 results on a Tesla T4

The [benchmark CSV](../results/bench.csv) contains the timing and error
measurements. The kernels follow the progression also explored in
[siboehm/SGEMM_CUDA](https://github.com/siboehm/SGEMM_CUDA).

| Stage | Kernel | What changes |
|---|---|---|
| 0 | `gemm_naive` | one thread per output, uncoalesced A reads |
| 1 | `gemm_coalesced` | thread index swapped so warps read contiguous memory |
| 2 | `gemm_smem<32>` | 32x32 shared-memory tiles, each element loaded once per tile |
| 3 | `gemm_regtile<128,128,8,8,8>` | 8x8 register micro-tile per thread, transposed A in smem |
| 4 | `gemm_vec<...>` | float4 vectorized global loads and stores |
| 5 | `cublasSgemm` | reference |

## Results

The historical results below checked only the warmup. The current harness also checks the last timed output against cuBLAS after the timer stops. It fills the output with NaNs before each phase and exits with code 3 if either relative error fails the threshold. The check sees only the final buffer. An intermediate error can be overwritten, and a skipped final write can leave an earlier correct result.

Tesla T4 (40 SMs, 48 KB smem/block), CUDA 13.0 driver 580.82, Google Colab, 2026-10-12. Mean of 20 launches after one warm-up. Every stage passed the correctness gate against cuBLAS (relative Frobenius error at fp32 rounding level, 1e-7 to 1e-6; exactly 0 at 4096, which I have not explained).

**1024 x 1024 x 1024**

| stage | ms | GFLOP/s | % of cuBLAS | rel. Frobenius err |
|---|---:|---:|---:|---:|
| 0_naive | 21.178 | 101 | 2.4 | 6.01e-07 |
| 1_coalesced | 3.120 | 688 | 16.2 | 6.01e-07 |
| 2_smem_tiled | 2.542 | 845 | 19.9 | 6.01e-07 |
| 3_reg_tiled | 0.712 | 3015 | 71.2 | 6.01e-07 |
| 4_vectorized | 0.666 | 3226 | 76.1 | 6.01e-07 |
| 5_cublas | 0.507 | 4236 | 100.0 | 0 |

**2048 x 2048 x 2048**

| stage | ms | GFLOP/s | % of cuBLAS | rel. Frobenius err |
|---|---:|---:|---:|---:|
| 0_naive | 143.207 | 120 | 2.3 | 7.69e-07 |
| 1_coalesced | 35.426 | 485 | 9.1 | 7.69e-07 |
| 2_smem_tiled | 18.858 | 911 | 17.1 | 7.69e-07 |
| 3_reg_tiled | 5.174 | 3321 | 62.5 | 7.69e-07 |
| 4_vectorized | 4.910 | 3499 | 65.9 | 7.69e-07 |
| 5_cublas | 3.234 | 5313 | 100.0 | 0 |

**4096 x 4096 x 4096**

| stage | ms | GFLOP/s | % of cuBLAS | rel. Frobenius err |
|---|---:|---:|---:|---:|
| 1_coalesced | 292.993 | 469 | 11.2 | 0.00e+00 |
| 2_smem_tiled | 150.700 | 912 | 21.7 | 0.00e+00 |
| 3_reg_tiled | 44.699 | 3075 | 73.2 | 0.00e+00 |
| 4_vectorized | 39.478 | 3481 | 82.8 | 0.00e+00 |
| 5_cublas | 32.702 | 4203 | 100.0 | 0 |

Stage 0 is skipped at 4096.

### Nsight Compute, 2048 x 2048 x 2048

| stage | SM throughput % | DRAM throughput % | achieved occupancy % | regs / thread | static smem | L2 bytes | long-scoreboard stall | MIO-throttle stall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 naive | 11.8 | 3.5 | 99.5 | 52 | 0 | 4.40 GB | 25,028 | 12 |
| 1 coalesced | 80.4 | 35.5 | 99.6 | 52 | 0 | 5.49 GB | 19,481 | 130 |
| 2 smem tiled | 75.3 | 12.4 | 100.0 | 42 | 8 KB | 2.16 GB | 19,018 | 152,138 |
| 3 reg tiled | 52.2 | 6.6 | 47.1 | 120 | 8 KB | 0.66 GB | 254,904 | 403,215 |
| 4 vectorized | 54.3 | 6.4 | 25.0 | 143 | 8 KB | 0.57 GB | 176,441 | 29,074 |

The [raw profiles](../results/ncu/) contain the counters for each kernel.
Each stage executed 8,589,934,592 FP32 fused multiply-adds at size 2048.
The kernels do the same arithmetic but move data differently.

- Coalescing cut L1 traffic from 146 GB to 43 GB while L2 traffic rose
  from 4.40 GB to 5.49 GB. Runtime fell from 143.2 ms to 35.4 ms.
- Shared memory brought L2 traffic down to 2.16 GB. Each multiply-add
  still required two shared-memory loads.
- Register tiling reused 16 values across 64 multiply-adds. Occupancy
  fell from 100% to 47.1%, yet throughput rose from 911 to 3,321 GFLOP/s.
- Vector loads reduced the MIO throttle count from 403,215 to 29,074.
  Runtime improved by another 5% at this size.

These counters describe a single profiling session. They do not isolate
the contribution of each hardware unit. See the [protocol](MEASUREMENT.md)
for timing and accuracy checks.
