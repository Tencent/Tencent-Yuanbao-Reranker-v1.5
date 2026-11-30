# Yuanbao-Reranker v1.5

**Structured Pruning of FFN Width, Attention Heads, and Depth**

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)

[Pipeline](#pipeline) · [Quick Start](#quick-start) · [Pruning](#pruning) · [Recovery](#recovery) · [Results](#results) · [Benchmark](#deployment-benchmark) · [Limitations](#what-this-repository-does-not-reproduce)

This repository is the reference implementation for pruning a **trained** reranker along three
structural axes, plus the ranking-aware recovery stage that gets the quality back:

| Axis | Removed | Field that changes |
| :--- | :--- | :--- |
| **I** — FFN width | activation channels (`gate`/`up` rows, `down` columns) | `intermediate_size` |
| **H** — attention heads | KV head groups, `n_q = G * n_kv` preserved | `num_key_value_heads` |
| **L** — depth | decoder blocks after the retained prefix | `num_hidden_layers` |

Two properties make the result usable rather than merely smaller:

* **Every target is a plain dense model.** No mask, no sparse kernel, `hidden_size` and `head_dim`
  untouched, so a compressed checkpoint loads through its source's own interface -- same tokenizer,
  same prompt template, same readout -- and runs on any `transformers` or vLLM stack.
* **Depth is a training decision, not a selection heuristic.** Recovery supervises the retained prefix
  while the full-depth model is still there, then the suffix is dropped. The export is exact, and the
  code asserts it rather than assuming it.

## Pipeline

```
                 ┌─ calibration (your own corpus, source template)
                 │
source ckpt ──► prune I (and H) ──► recovery at full depth ──► export to depth D ──► serve
                    │                       │                      │
             wanda / sparsegpt      ranking + prefix align    tensor slicing
                                     (zero new parameters)     + equivalence check
```

Stage 1 changes weights. Stage 2 changes weights again, under a ranking objective. Stage 3 only
copies tensors, which is why its result is reproducible bit for bit.

## Quick Start

Python 3.10+. Install the stage you need; the package itself pulls in nothing beyond torch and
transformers.

```bash
python -m pip install -r requirements/inference.txt
python -m pip install -e .
```

Score a few documents:

```bash
python -m yuanbao_reranker.score \
  --model ./models/Qwen3-Reranker-0.6B --template qwen3 \
  --query "what is the capital of china" \
  --doc "Beijing is the capital of China." \
  --doc "Gravity attracts two bodies."
```

Prune the FFN, recover, export:

```bash
# 1. calibration set, built with the template the model was trained on
python -m yuanbao_reranker.prune.calib \
  --pairs ./data/pairs.jsonl --output calib_4096.jsonl --template qwen3 --num-samples 4096

# 2. FFN width, activation-aware
python -m yuanbao_reranker.prune.importance \
  --model_dir ./models/Qwen3-Reranker-4B --output_dir ./models/qwen3-4b-i8192-wanda \
  --calib_file calib_4096.jsonl --target_inter 8192 --method wanda --max_len 4096

# 3. teacher scores, then recovery at full depth
python -m yuanbao_reranker.teacher \
  --groups ./data/groups.jsonl --teacher ./models/Qwen3-Reranker-8B \
  --out ./data/groups.with-teacher.jsonl --template qwen3

torchrun --nproc_per_node=8 -m yuanbao_reranker.train \
  --config configs/train-4b-i8192-l24.json

# 4. depth truncation, with the equivalence assertion
python -m yuanbao_reranker.export \
  --model ./outputs/qwen3-4b-i8192-l24 --out ./models/qwen3-4b-i8192-l24 \
  --depth 24 --check-data ./data/groups.with-teacher.jsonl
```

## Pruning

Saliency is measured **once**, on the fixed source, with no reconstruction or iterative
re-estimation. Statistics are collected at the FFN down-projection and attention output-projection
inputs over valid tokens, in FP32 with FP64 accumulation.

**FFN channels.** Channel `j` couples row `j` of `gate`/`up` with column `j` of `down`, so the three
move together. WANDA scores it as activation RMS times weight norm; SparseGPT uses the OBS criterion
and then refreshes the kept columns by least squares.

**Attention heads.** Qwen3 is GQA and HF implements it with `repeat_kv`, which requires
`num_attention_heads % num_key_value_heads == 0`. Pruning `8 -> 6` KV heads therefore forces
`16 -> 12` query heads. The unit of removal is a KV group, never a single head.

**Depth.** No saliency score. See [Recovery](#recovery).

Head removal is the weakest axis: on the 4B target it costs **1.30 average points for a further 6.2%**
of parameters. Full details and the criterion comparison are in [Pruning](docs/pruning.md).

## Recovery

Ranking-aware, because a reranker is consumed for ordering:

```
L = main_weight * [ CE + kd_weight * R(s_L, t) ]
    + layer_weight * mean_{d in D} [ w_d * ( rank_w * R(s_d, t)
                                         + mse_w  * MSE(s_d, s_L.detach())
                                         + kl_w   * KL(p_L.detach(), p_d) ) ]
```

`R` is a capped minimum-gap hinge: `[min(|δ|, max_gap) - sign(δ)(s_a - s_b)]+`, with pairs masked
where the teacher contradicts the label or where its gap is at or below `tie_epsilon`. Capping stops
one confident pair from dominating a batch; using direction rather than value means the objective
never needs the teacher's score scale.

The alignment terms on a shallower depth carry two halves: an MSE fixes the absolute scale that
ranking leaves free, and a Bernoulli KL (`~ 0.5 p (1-p) e²`) concentrates attention on margin errors
near the decision boundary. Either alone leaves a hole.

**Depths and parameters.** An exit reuses the backbone's final norm and tied `lm_head`, so it adds
**zero parameters** and the deepest exit reproduces the full-model score exactly -- which the code
asserts, making it the cheapest way to catch a mis-wired hook. One mechanism then covers two
deliverables:

| Goal | `ee.layer_indices` | Export |
| :--- | :--- | :--- |
| depth pruning | the retained prefix, e.g. `[23]` | `--depth 24` |
| early exit at serving time | several depths, e.g. `[23, 27, 31]` | keep full depth |

These are alternatives: once the model is cut to 24 layers, the exits at 28 and 32 are gone. The
reported latency numbers are all for fixed-depth models.

Defaults follow the reported recipe: `(main, kd, prefix, rank, mse, kl) = (1, 0.1, 1, 1, 0.02, 0.08)`,
`warmup_ratio = 0.05`. See [Training](docs/training.md).

## Results

Source vs. target on five panels (**nDCG@10 x 100**). Base rows are the published scores, not re-run
under this protocol, so `Δ` measures what a smaller model retains under this pipeline rather than
what removing structure contributes.

| Model | Params (B) | CMTEB-R | MMTEB-R | BEIR | MLDR | MTEB-Code | **Avg.** | Δ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *Qwen3-Reranker-0.6B* | | | | | | | | |
| Base | 0.596 | 71.43 | 65.61 | 59.61 | 66.89 | 73.03 | 67.32 | — |
| **I+L: I2560, L18** | **0.410** | **74.33** | **68.88** | 59.15 | **67.75** | **75.37** | **69.10** | **+1.78** |
| *Qwen3-Reranker-4B* | | | | | | | | |
| Base | 4.022 | 76.05 | 71.29 | 63.66 | 69.35 | 80.33 | 72.13 | — |
| **I+L: I8192, L24** | **2.527** | **77.28** | **72.13** | 62.72 | 68.27 | 79.41 | **71.96** | **−0.17** |
| **I+H+L: Q24/KV6** | **2.370** | 75.70 | 70.84 | 61.82 | 68.02 | 76.95 | 70.67 | −1.46 |
| *mxbai-rerank-base-v2* | | | | | | | | |
| Base: I4864, L24 | 0.494 | 69.77 | 59.04 | 58.22 | 42.99 | 68.01 | 59.61 | — |
| **I+L: I4096, L14** | **0.316** | **73.49** | **67.38** | 57.81 | **64.55** | **71.21** | **66.89** | **+7.28** |
| *bge-reranker-v2-gemma* | | | | | | | | |
| Base: I16384, L18 | 2.506 | 72.35 | 65.89 | 60.29 | 47.30 | 64.26 | 62.02 | — |
| **I+L: I12288, L14** | **1.713** | **74.64** | **69.43** | 58.66 | 46.34 | **72.05** | **64.22** | **+2.20** |

Positive `Δ` is not a pruning gain: every target received one recovery run while the base rows are
checkpoints published without any re-training under this protocol. Two confounds remain unseparated --
no full-width model was run through the same recovery recipe, and the contribution of the saliency
criterion is not isolated from the additional training.

Component ablations on the 0.6B, where all three rows sit above the published source score:

| Configuration | Params (B) | CMTEB-R | MMTEB-R | BEIR | MLDR | MTEB-Code | Avg. | Δ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 0.596 | 71.43 | 65.61 | 59.61 | 66.89 | 73.03 | 67.32 | — |
| I-only: I2560, L28 | 0.552 | 75.05 | 69.79 | 60.42 | 67.70 | 77.01 | 70.00 | +2.68 |
| L-only: I3072, L18 | 0.438 | 74.77 | 69.16 | 59.22 | 67.84 | 76.07 | 69.41 | +2.09 |
| I+L: I2560, L18 | 0.410 | 74.33 | 68.88 | 59.15 | 67.75 | 75.37 | 69.10 | +1.78 |

## Deployment Benchmark

`yuanbao_reranker.latency` reports `gpu_ms` (CUPTI kernel time) and `wall_ms` (eager end-to-end) for
every configuration, over three layers: fixed-length forwards, real 100-candidate queries, and
continuous batching.

Qwen3-Reranker-0.6B -> I2560/L18 on one H20, BF16, SDPA (31.16% fewer parameters, 1.45x fewer):

| Tokens | Cand. batch | Base (ms) | I+L (ms) | Speedup |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 1 | 14.07 | 9.98 | 1.41 |
| 2048 | 32 | 42.43 | 30.87 | 1.37 |
| 8192 | 32 | 233.0 | 164.2 | 1.42 |

End-to-end on 100 candidates per query: **1037.8 ms against 1432.1 ms** (1.38x) at candidate batch 8.

Three results worth internalising:

* **speedup tracks the parameter ratio (1.45x) more closely than the FLOP ratio (1.68x)** -- 93-99% of
  the former, the shortfall against the latter being arithmetic-intensity loss;
* **batching past 8 is slower** -- padding reaches 58-64% of batched tokens, and the wasted arithmetic
  exceeds the dispatch saving;
* **peak memory barely moves** -- 75.70 -> 73.9 GiB at `8192 x 32`, because the peak is set by
  `batch x seq` activations, not weights.

Full protocol and the 4B reference are in [Benchmark](docs/benchmark.md).

## What this repository does not reproduce

Being explicit here is more useful than a vague claim:

* **No data.** The reported runs used a synthesized, curated 1:3 mixture that is not part of this
  repository. The record format is documented and exercised by the tests; the mixture has to come from
  your own pipeline.
* **No source checkpoints.** The published targets start from rerankers that already went through a
  prior training and merging step, not from the upstream base models. Absolute numbers are therefore
  not reachable from this code alone.
* **One recovery run per target**, so differences of a few tenths of a point are within run-to-run
  variation.
* **Qwen-family recovery only.** The objective assumes the two-token `yes`/`no` readout. Sources with
  a single-logit head (mxbai, bge-gemma) can be pruned with the code here, but the probability-based
  alignment terms do not apply to them as written.

## Notation

`I` is FFN intermediate size, `L` is retained depth (always a prefix), `Q`/`KV` are query and KV head
counts. Parameters are analytical counts for the stated static architecture, with the tied embedding
counted once.

## Citation

```bibtex
@techreport{yuanbao_reranker_v15_2026,
  title={Yuanbao-Reranker v1.5: Structured Pruning of FFN Width, Attention Heads, and Depth},
  author={Cao, Jiahao and Ye, Dezhi and Xu, Hongyuan and Liu, Jie and Liang, Haijin and Shi, Haibo and Ma, Jin},
  institution={Yuanbao Search, Tencent Inc.},
  type={Technical Report},
  year={2026}
}
```

## Acknowledgments

Built on the [Qwen3](https://github.com/QwenLM/Qwen3) model family. The training loop and the ranking
objective follow [Yuanbao-Reranker](https://github.com/Yuanbao-Search/Yuanbao-Reranker) v1. Saliency
follows [WANDA](https://arxiv.org/abs/2306.11695); group-preserving head removal follows
[GQA](https://arxiv.org/abs/2305.13245). Evaluation uses
[MTEB](https://github.com/embeddings-benchmark/mteb) and
[pytrec_eval](https://github.com/terrierteam/pytrec_eval). See [NOTICE](NOTICE).

## Layout

```
configs/            recovery configs, one per target shape
docs/               pruning.md · training.md · benchmark.md
examples/           rerank.py · prune_ffn.sh · run_bench.sh
requirements/       inference · prune · train · benchmark
src/yuanbao_reranker/
├── prompts.py      the ranking prompt, single source of truth
├── score.py        full-model and early-exit scoring
├── latency.py      three-layer deployment benchmark
├── agree.py        scoring consistency across checkpoints
├── vllm_bench.py   optional vLLM throughput benchmark
├── prune/          calib · importance · ffn · head · ffn_head · verify
├── ee/             prefix / early-exit supervision (config, capture, loss)
├── data.py         datasets and collators
├── losses.py       capped minimum-gap ranking objective
├── train.py        the recovery loop
├── teacher.py      offline teacher-score generation
└── export.py       depth truncation and the equivalence check
tests/              CPU suite covering prompts, losses, data, ee and export
```

This repository contains code only: no datasets, weights, logs or result files.
