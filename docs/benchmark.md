# Deployment Benchmark

`yuanbao_reranker.latency` measures what a pruning change actually buys at serving time. Every
configuration is reported against **two clocks**, because either alone is misleading.

| Clock | Meaning | Reads as |
| :--- | :--- | :--- |
| `gpu_ms` | CUDA events around the forward pass (GPU busy) | characterises the architecture |
| `wall_ms` | tokenize, dispatch, score and sort included | characterises single-stream serving |

On a 0.6B at short sequence length, eager dispatch costs about 13 us per kernel over roughly 250
kernels per forward, so the wall-to-GPU ratio is 1.55 (base) and 1.49 (pruned) at batch 1 with 512
tokens, but 1.00-1.03 from batch 8 upward. Reporting only wall at small batch would attribute
host-side launching to the architecture change.

## Three layers

| Layer | Workload | Answers |
| :--- | :--- | :--- |
| **L1 fixed** | `seq_len {512, 2048, 8192} x candidate batch {1, 8, 16, 32}`, GPU-busy per document | pure architectural difference |
| **L2 query** | 100 real candidates per query, `cand_batch {1, 8, 16, 32}` | end-to-end split into tokenize / forward / score / sort; p50/p95/p99 and queries/s |
| **L3 conc** | continuous batching, `concurrency {1, 2, 4, 8}` | QPS and the p95/p99 knee |

L2 and L3 need a real Top-100 candidate pool. Without one, stay on L1: it needs no candidate pool at
all.

## Running

```bash
python -m yuanbao_reranker.latency bench \
  --model ./models/Qwen3-Reranker-0.6B --tag base \
  --stages fixed,query,conc --dtype bf16 --attn sdpa --max-len 8192 --template v1
```

Full matrix across several models and GPUs:

```bash
MODELS="base=./models/Qwen3-Reranker-0.6B,cut=./models/qwen3-0.6b-i2560-l18" \
GPUS="0,1" TEMPLATE=v1 bash examples/run_bench.sh
```

Comparison table from finished runs:

```bash
python -m yuanbao_reranker.latency report \
  --runs results/base,results/cut --tags base,cut --out results/compare.md
```

Per stage the script writes a CSV, `env.json` (driver, clocks, library versions) and
`gpu_samples.csv` (clock and power time series, so a throttled run is visible afterwards).

## Measured: Qwen3-Reranker-0.6B on one accelerator

BF16, SDPA, `max_len 8192`. 0.596B -> 0.410B: 31.16% fewer parameters, parameter ratio 1.45x;
decoder FLOPs at `T = 2048` retain 59.21%. The I+H+L target reaches 0.382B and 50.75% decoder-FLOP
retention.

### L1 — fixed-length forward, GPU-busy per document

| Tokens | Cand. batch | Base (ms) | I+L (ms) | Speedup | Base (doc/s) | I+L (doc/s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 1 | 14.07 | 9.98 | 1.41 | 71.1 | 100.2 |
| 512 | 8 | 10.13 | 7.44 | 1.36 | 98.7 | 134.3 |
| 512 | 32 | 9.51 | 6.91 | 1.38 | 105.2 | 144.6 |
| 2048 | 1 | 48.56 | 35.51 | 1.37 | 20.6 | 28.2 |
| 2048 | 32 | 42.43 | 30.87 | 1.37 | 23.6 | 32.4 |
| 8192 | 1 | 249.9 | 176.0 | 1.42 | 4.0 | 5.7 |
| 8192 | 32 | 233.0 | 164.2 | 1.42 | 4.3 | 6.1 |

Speedups sit between 1.36 and 1.42 across the sweep: 94-98% of the parameter ratio, and 81-84% of the
FLOP ratio at the same length, the shortfall being arithmetic-intensity loss. From batch 8 upward the
wall-to-GPU ratio is 1.00-1.03, so the forward is device-bound and removed arithmetic converts largely
into latency rather than into slack.

### L2 — end-to-end, 100 candidates per query

FiQA2018 medians, candidate batch 8: **1039.0 ms for I+L and 940.7 ms for I+H+L** against 1429.1 ms
for the base, i.e. 1.38x and 1.52x, with 0.93 and 1.02 queries per second against 0.67. At batch 1
the same runs give 2648.9 -> 1925.0 and 1870.5 ms (1.38x / 1.42x).

ArguAna at batch 8 reproduces the ordering: 1699.3 -> 1247.9 ms (1.36x) for I+L and 1134.8 ms (1.50x)
for I+H+L. At batch 1 the two compressed models are indistinguishable (2238.1 and 2246.3 ms), so
head-group pruning does not lower the median in every measured setting.

The 4B pair prefers batch 1 (4258.3 -> 3008.5 / 2861.8 ms, 1.42x / 1.49x) and gains more at batch 8
(5133.7 -> 3463.6 / 3204.6 ms, 1.48x / 1.60x).

Two effects shape the curve:

* **batching past 8 is slower, not faster** -- padding reaches 58-64% of batched tokens at batch 16
  and 32, and the wasted arithmetic exceeds the dispatch saving;
* **batch 1 issues 100 launches per query** and takes 1.8x the batch-8 time.

Tokenization costs 38-95 ms, or 2.8% to 5.4% of end-to-end time. It is identical for both models, so it
lowers the ratio rather than biasing it.

### L3 — concurrency

At candidate batch 16, I+H+L reaches about 1.6x the source query throughput at concurrency 1 (0.87
against 0.55 queries/s) and at concurrency 8 (0.88 against 0.56), while throughput stays flat across
the two settings and latency grows (base p95 2570.8 -> 15817.0 ms). The single-stream engine is
already compute-bound, so extra concurrency only queues requests.

### Memory

Peak memory was not measured as part of the reported runtime study. Pruning shrinks weights, while at
fixed `batch x seq` the peak is dominated by activations; the reported figures establish latency
improvements, not memory savings.

## 4B reference

For Qwen3-Reranker-4B (36L/I9728/4.022B -> 24L/I8192/2.527B -> 24L/I8192/Q24-KV6/2.370B) the same
sweep gave 1.47x / 1.54x at `512, bs=1`, 1.48x / 1.59x at `2048, bs=1`, and 1.49x / 1.67x at
`8192, bs=32`, against a 59.47% decoder-FLOP retention for I+L and 54.20% for I+H+L. Note the
inverted batching optimum: 4B is fastest at `cb=1`, because a single forward is already long, while
0.6B peaks at `cb=8` because launch overhead dominates.

## What these numbers do not include

Every figure above is for a **fixed-depth** model. The prefix that recovery supervises is a training
device for making truncation viable, not an inference-time early exit in the reported results, so no
early-exit speedup is claimed here. `--exit-layer` in `yuanbao_reranker.score` exists for inspecting a
full-depth checkpoint and is not part of the reported benchmark.

## Consistency check

`yuanbao_reranker.agree` scores the same pairs with several checkpoints and reports pairwise
agreement. It answers "did the model break?" rather than "is it better?" -- quality has to come from
nDCG on your own judged set.

```bash
python -m yuanbao_reranker.agree \
  --models base=./models/Qwen3-Reranker-0.6B,cut=./models/qwen3-0.6b-i2560-l18 \
  --gpus 0,1 --template v1 --out results/agree.npz
```

## What this repository does not ship

No datasets, weights, logs or result files. L2 and L3 need a real Top-100 candidate pool; without one,
point `--dataset` at your own data or stay on L1.
