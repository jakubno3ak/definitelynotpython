# definitelynotpython
[![CI](https://github.com/jakubno3ak/definitelynotpython/actions/workflows/ci.yml/badge.svg)](https://github.com/jakubno3ak/definitelynotpython/actions/workflows/ci.yml)

Not Python at all. Well…

ML from scratch in C: kernels, memory and a Llama-style LLM, with benchmarks and experiments
along the way. Python bindings eventually, because after writing everything in C, it would be
a shame not to call it from Python anyway.

## Backends
One dispatcher ([ops.h](include/ops.h)) switches the compute engine at runtime:
- [naive](src/backends/ops_naive.c): plain single-threaded C loops (baseline)
- [OpenMP](src/backends/ops_omp.c): multi-threaded CPU
- [OpenBLAS](src/backends/ops_blas.c): optimized BLAS (`sgemm`, `sgemv`)
- CUDA: planned

## Results
Intel i5-9600K (6 cores), `-O3 -march=native` (max optimizations + AVX2).

### Matrix multiplication (1024×1024, float32)
Best of 5 runs, `make bench`.

| Backend | Before (i-j-k loops) | Now | GFLOP/s (now) |
|---|---|---|---|
| Naive (1 thread) | 1.58 s | 0.116 s | 18 |
| OpenMP (6 threads) | 0.30 s | 0.026 s | 82 |
| OpenBLAS (6 threads) | n/a | 0.0032 s | 670 |

**Loop order matters (~13x).** Matrices are stored row-major. `i-j-k` reads B column by column,
so every access lands on a new cache line. `i-k-j` computes `C[i][:] += A[i][k] * B[k][:]`,
reading B and C row by row (sequential memory, auto-vectorized by the compiler).

### LLM inference: TinyStories 15M / 42M / 110M
Measured on an i5-9600K (6 cores, DDR4) in one session, median of 5 runs after a warm-up.
Multi-threaded numbers vary ±10% between runs; single-thread naive is stable to 1%.

**Current.** `make run EX=examples/llm_bench.c ARGS='-b blas -m models/stories110M.bin'`
(`-r runs`, `-n decode tokens`):
5-token prompt, 128 decode tokens.

| Model | Backend | TTFT | TPOT | Decode tokens/s | GB/s of weights |
|---|---|---|---|---|---|
| 15M (60 MB) | naive, 1 thread | 29.7 ms | 12.05 ms | 83 | 5.0 |
| | OpenMP, 6 threads | 5.5 ms | 2.48 ms | 404 | 24.6 |
| | OpenBLAS | 3.1 ms | 2.09 ms | 477 | 29.0 |
| 42M (167 MB) | naive, 1 thread | 118 ms | 36.0 ms | 28 | 4.6 |
| | OpenMP, 6 threads | 21.2 ms | 6.95 ms | 144 | 24.0 |
| | OpenBLAS | 7.1 ms | 5.11 ms | 196 | 32.7 |
| 110M (438 MB) | naive, 1 thread | 381 ms | 95.1 ms | 11 | 4.6 |
| | OpenMP, 6 threads | 67.7 ms | 17.8 ms | 56 | 24.6 |
| | OpenBLAS | 18.9 ms | 11.6 ms | 86 | 37.8 |

Decode is memory-bandwidth bound: GB/s is flat per backend while TPOT grows with the weight
file. Prefill is not: a 55-token prompt on 110M runs at 151 GFLOP/s and 7 GB/s, because every
weight read serves all prompt tokens.

**Progress.** Every milestone commit rebuilt from git and measured on the same day
(`generate`, no prompt, the same story per model; the OpenBLAS decode column comes from a
separate back-to-back run). Cells: naive / OpenMP / OpenBLAS.

Decode tokens/s:

| Date | Step | 15M | 42M | 110M |
|---|---|---|---|---|
| 10-19 | First story, matvec per token | 82 | 27 | 10 |
| 10-19 | OpenMP matvec | 82 / 297 | 28 / 116 | 10 / 53 |
| 10-19 | OpenBLAS matvec | 82 / 250 / 441 | 27 / 122 / 187 | 10 / 53 / 83 |
| 10-21 | Prefill/decode split, prompt token by token | 81 / 274 / 454 | 27 / 123 / 187 | 10 / 52 / 83 |
| 11-02 | Unified forward, prompt in one pass | 82 / 322 / 456 | 28 / 131 / 187 | 10 / 51 / 83 |
| 11-17 | Sampling, 42M/110M, llm_bench | 82 / 338 / 453 | 28 / 133 / 187 | 10 / 52 / 76 |

TTFT for a 55-token prompt (ms):

| Date | Step | 15M | 42M | 110M |
|---|---|---|---|---|
| 10-21 | Prompt token by token | 658 / 130 / 103 | 1972 / 390 / 263 | 5210 / 956 / 728 |
| 11-02 | Unified forward | 257 / 49 / 15 | 1165 / 210 / 25 | 3955 / 729 / 63 |
| 11-17 | Today | 257 / 61 / 9 | 1151 / 208 / 25 | 3983 / 726 / 64 |

OpenBLAS decode has not moved since the BLAS kernel: decode is one token, so `sgemv` either
way. The one-pass prefill cut TTFT 10x on OpenBLAS (`sgemm` reads each weight once for all
prompt tokens, and only the last token goes through the 32k-word output layer) and 2.6x on
naive on 15M (the output layer is 60% of its per-token work).

## Quickstart
```bash
sudo apt-get install libopenblas-dev
make model                                                    # TinyStories 15M + tokenizer
make run EX=examples/generate.c ARGS='-b blas "The dragon was"'    # continue a prompt, print timings
make run EX=examples/generate.c ARGS='-b blas -t 0.8 -p 0.9'       # sample instead of argmax (-h: all flags)
make model SIZE=110M && make run EX=examples/llm_bench.c ARGS='-b blas -m models/stories110M.bin'
make tinystories && make run EX=examples/perplexity.c ARGS='-b blas -w 255'
make test                                                     # tests (CI also runs debug+ASan and no-BLAS)
```

More: `make bench` (matmul benchmark), `make MODE=debug ...` (AddressSanitizer/UBSan),
`make BLAS=0 ...` (without OpenBLAS), `make` (all targets).

## What's inside
- **Transformer forward pass in C:** RMSNorm, RoPE, multi-head attention, SwiGLU MLP, KV cache.
- **Zero-copy model loading:** weights are views into an `mmap`'ed file.
- **BPE tokenizer:** encodes text to the same token ids as sentencepiece (tested).
- **Batched prefill + KV cache decode:** one forward pass for the whole prompt, TTFT/TPOT reported.
- **Sampling:** temperature, top-k, top-p (nucleus pre-filter, no full-vocab sort), seeded.
- **Benchmark harness:** `llm_bench` reports median ± std of TTFT/TPOT; TinyStories 15M/42M/110M.
- **Tested against independent references:** raw file bytes and a separate Python implementation.
- **Classic ML:** linear and logistic regression, MLP with manual backprop ([docs/classic](docs/classic/)).
