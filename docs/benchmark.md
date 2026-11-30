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

## Measured: Qwen3-Reranker-0.6B -> I2560/L18 on one H20

BF16, SDPA, `max_len 8192`. 0.596B -> 0.410B: 31.16% fewer parameters, parameter ratio 1.45x;
decoder FLOPs at `T = 2048` retain 59.21%.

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

Speedups sit between 1.35 and 1.43 across the sweep: 93-99% of the parameter ratio, and 79-87% of the
FLOP ratio at the same length, the shortfall being arithmetic-intensity loss. From batch 8 upward the
wall-to-GPU ratio is 1.00-1.03, so the forward is device-bound and removed arithmetic converts largely
into latency rather than into slack.

### L2 — end-to-end, 100 candidates per query

Candidate batch **8 is the best operating point**: 1037.8 ms against 1432.1 ms (1.38x), 0.93 against
0.67 queries per second. ArguAna reproduces it: 1703.5 -> 1247.2 ms (1.37x).

Two effects shape the curve:

* **batching past 8 is slower, not faster** -- padding reaches 58-64% of batched tokens at batch 16
  and 32, and the wasted arithmetic exceeds the dispatch saving;
* **batch 1 issues 100 launches per query** and takes 1.8x the batch-8 time.

Tokenization costs 38-95 ms, or 2.8% to 5.4% of end-to-end time. It is identical for both models, so it
lowers the ratio rather than biasing it.

### L3 — concurrency

At candidate batch 16, throughput is nearly flat from concurrency 1 to 8 (0.55-0.56 against 0.77-0.79
queries per second, about 1.4x) while p95 grows linearly (2559 -> 15766 ms for the base). Step wall
time is close to step GPU time (215 against 244 ms), so the single-stream engine is already
compute-bound and extra concurrency only queues requests.

### Memory

Peak allocated memory at 8192 tokens and batch 32 falls only from 75.70 to 73.9 GiB: the peak is set
by the `batch x seq` activations, not by the weights. Weight-dominated small-batch regimes do improve
clearly (for example `512 x 1`: 7.72 -> 4.63 GiB on the 4B pair).

## 4B reference

For Qwen3-Reranker-4B (36L/I9728/4.022B -> 24L/I8192/2.527B -> 24L/I8192/kv6/2.370B) the same sweep
gave 1.47x / 1.54x at `512, bs=1`, 1.49x / 1.67x at `8192, bs=32`, and 1.50x / 1.64x in QPS. Note
the inverted batching optimum: 4B is fastest at `cb=1`, because a single forward is already long,
while 0.6B peaks at `cb=8` because launch overhead dominates.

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
