# Comparison Results

Results of `scripts/run_benchmarks.sbatch` for each container release, newest first. Thresholds
are the `compare.sh` defaults: a regression is a drop of 10% or more in GEMM TFLOPS, DDP
samples/s or allreduce bandwidth, or an increase of 15% or more in a latency.

| Date | New | Old | Job | Regressions |
| --- | --- | --- | --- | --- |
| 2026-12-08 | `20261203_155213` | `20261028_090706` | 24313209 | **0** |
| 2026-10-07 | `20260929_104918` | `20260807_115122` | 22599869 | **0** |

## 20261203 vs 20261028

**No regressions.** All five comparisons pass. Two-node DDP is 5.2% faster. Kernel-mix latency
is 6.2% higher, below the 15% threshold; see [Kernel mix](#kernel-mix).

### Setup

| | Old | New |
| --- | --- | --- |
| Image | `lumi-multitorch-full-u24r72f21m50t211-20261028_090706.sif` | `lumi-multitorch-full-u24r72f21m50t213-20261203_155213.sif` |
| PyTorch | 2.11.0 | 2.13.0 |
| aws-ofi-nccl | 1.21.1 | 1.23.0 |
| MPICH | 5.0.1 | 5.0.2 |
| ROCm, RCCL | 7.2.4, 2.27.7 | unchanged |

`20261028` is the release the `20261203` release notes compare against. It is a security rebuild
of `20260929` with the same ROCm, PyTorch and RCCL.

- Job 24313209 on `standard-g`, 2 nodes `nid[005879,005927]`, 2026-12-08, 4 min 35 s.
- Every compare ran old then new in the same allocation, so both sides used the same nodes.
- `FI_MR_CACHE_MONITOR` was unset, so each image used its own default.
- Excluded the known bad RCCL nodes and the `nid007xxx` range.
- Results: `/scratch/project_462000131/anisrahm/bench_results/20261203_vs_20261028/`

### Compare deltas

| Compare | Metric | Old | New | Delta |
| --- | --- | ---: | ---: | ---: |
| `lumi_ddp_2n_compare` | DDP samples/s, 2 nodes, 16 ranks | 317,663 | 334,157 | +5.2% |
| | DDP step avg ms | 3.224 | 3.064 | -4.9% |
| | DDP step p95 ms | 3.593 | 3.089 | -14.0% |
| `lumi_ddp_compare` | DDP samples/s, 1 node, 8 ranks | 192,402 | 195,514 | +1.6% |
| | DDP step avg ms | 2.661 | 2.619 | -1.6% |
| `lumi_multi_compare` | Allreduce bandwidth avg GB/s, 2 nodes | 1.564 | 1.537 | -1.8% |
| | Allreduce latency avg us | 99.04 | 99.86 | +0.8% |
| `lumi_single_16r_compare` | GEMM bf16 TFLOPS, 16 ranks | 105.14 | 102.66 | -2.4% |
| | Kernel mix p50 ms | 0.1576 | 0.1674 | +6.2% |
| | Kernel mix p95 ms | 0.1632 | 0.1729 | +5.9% |
| `lumi_check_compare` | GPU visibility, writable cache | pass | pass | |

Allreduce by message size (`lumi_multi_compare`, 16 ranks over 2 nodes). The checksums match on
both sides.

| Size | Old GB/s | New GB/s | Delta | Old us | New us |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 KiB | 0.013 | 0.013 | -1.9% | 77.0 | 78.5 |
| 4 KiB | 0.054 | 0.060 | +9.6% | 75.3 | 68.6 |
| 16 KiB | 0.227 | 0.211 | -7.1% | 72.1 | 77.6 |
| 64 KiB | 0.783 | 0.802 | +2.4% | 83.7 | 81.8 |
| 256 KiB | 2.445 | 2.364 | -3.3% | 107.2 | 110.9 |
| 1 MiB | 5.861 | 5.770 | -1.6% | 178.9 | 181.7 |

No size changes by 10% or more, and the changes go both ways, so this is run-to-run variation
rather than a change in the transport.

### Kernel mix

Kernel mix is about 10 us slower per iteration in every measurement of the new image:

| Measurement | Baseline | Delta |
| --- | --- | ---: |
| `lumi_single_16r_compare`, same nodes | `20261028` | +6.2% |
| `lumi_single.json`, 8 ranks, different nodes | stored `20260929` | +6.8% |
| `lumi_single_16r.json`, 16 ranks, different nodes | stored `20260929` | +8.7% |

The test times a chain of small eager operations (matmul, layer norm, softmax, GELU, add, mean)
taking about 0.16 ms, over 5 timed iterations, so it mostly measures per-operation overhead. The
PyTorch 2.11 to 2.13 upgrade is the likely cause. The same metric moved -7.4% between `20260807`
and `20260929`, so a shift of this size is within what the test has shown between releases. It
matters for workloads launch-bound on many small kernels, not for GEMM-dominated training.

### Cross-check against stored 20260929 results

The single-container runs of `20261203` from this job, against the single-container runs of
`20260929` from 2026-10-06/07. These ran on different nodes on different days, so they are a
weaker check than the same-allocation compares above. No metric crosses a threshold.

| Metric | 20260929 | 20261203 | Delta |
| --- | ---: | ---: | ---: |
| GEMM TFLOPS, 8 ranks | 105.74 | 104.67 | -1.0% |
| GEMM TFLOPS, 16 ranks | 105.57 | 104.72 | -0.8% |
| Kernel mix p50 ms, 8 ranks | 0.1571 | 0.1678 | +6.8% |
| Kernel mix p50 ms, 16 ranks | 0.1566 | 0.1703 | +8.7% |
| DDP samples/s, 1 node | 186,800 | 191,407 | +2.5% |
| DDP samples/s, 2 nodes | 332,831 | 328,805 | -1.2% |
| Allreduce 1 MiB GB/s (`lumi_allreduce.json`) | 5.739 | 5.723 | -0.3% |
| Allreduce 1 MiB GB/s (`lumi_multi.json`) | 5.830 | 5.677 | -2.6% |

## 20260929 vs 20260807

**No regressions.** Job 22599869 on `nid[005182-005183]`, completed 2026-10-07. Results:
`/scratch/project_462000131/anisrahm/bench_results/20260929_vs_20260807/`

| Metric | Delta |
| --- | ---: |
| DDP samples/s, 2 nodes | +11.0% |
| DDP samples/s, 1 node | +2.0% |
| Allreduce bandwidth avg, 2 nodes | -0.4% |
| GEMM TFLOPS, 16 ranks | +0.2% |
| Kernel mix p50 ms | -7.4% |

`20260929` switched the libfabric MR cache monitor default to `kdreg2`; `20260807` has no kdreg2
support, so each image ran on its own default.

## Reproduce

```bash
cd lumi-apptainer-bench
C=/appl/local/laifs/containers
export PROJECT_NAME=project_462000131
export OLD_CONTAINER=$C/lumi-multitorch-u24r72f21m50t211-20261028_090706/lumi-multitorch-full-u24r72f21m50t211-20261028_090706.sif
export NEW_CONTAINER=$C/lumi-multitorch-u24r72f21m50t213-20261203_155213/lumi-multitorch-full-u24r72f21m50t213-20261203_155213.sif
export RESULTS_ROOT=/scratch/$PROJECT_NAME/$USER/bench_results/20261203_vs_20261028
mkdir -p "$RESULTS_ROOT"
sbatch --account=$PROJECT_NAME --output="$RESULTS_ROOT/slurm-%x-%j.out" \
  --exclude=<known bad nodes> scripts/run_benchmarks.sbatch
```
