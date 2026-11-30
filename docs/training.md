# Training

Ranking-aware recovery: the stage that puts quality back after pruning. The loop is deliberately
small -- plain `transformers` and `torchrun`, with no trainer framework in between -- so every term of
the objective stays visible in `yuanbao_reranker.train.compute_loss`.

## The scoring convention

For a candidate formatted by the template, at the position that predicts the answer:

```
s(x) = z_yes(x) - z_no(x)          p(yes | x) = sigmoid(s(x))
```

The probability is monotone in the margin, so scoring by `s` and scoring by `p` rank identically;
margins are used because they are additive in the pairwise objective.

One record is a 1:3 group -- one query with a positive and three negatives -- so each group yields up
to three positive-negative and three negative-negative comparisons.

```json
{"instruction": "...", "query": "...",
 "positive": "...", "negatives": ["...", "...", "..."],
 "teacher_scores": [2.4, -1.1, 0.3, -3.7]}
```

`teacher_scores` is aligned with `[positive, *negatives]`. Without it, set `rank_weight` to `0` and
training degenerates to pointwise cross-entropy.

## Teacher scores

Scoring with a large teacher inside the training loop would roughly double the cost per step for a
signal that never changes, so it is precomputed once:

```bash
python -m yuanbao_reranker.teacher \
  --groups ./data/groups.jsonl \
  --teacher ./models/Qwen3-Reranker-8B \
  --out ./data/groups.with-teacher.jsonl \
  --template v1 --batch-size 8
```

`--template` must match the teacher checkpoint. `--skip-existing` leaves records that already carry
`teacher_scores` untouched.

## The objective

```
L = main_weight * [ CE + kd_weight * R(s_L, t) ]
    + layer_weight * mean_{d in D} [ w_d * ( rank_w * R(s_d, t)
                                         + mse_w  * MSE(s_d, s_L.detach())
                                         + kl_w   * KL(p_L.detach(), p_d) ) ]
```

`R` is the capped minimum-gap hinge from `yuanbao_reranker.losses`:

```
δ_ab = t_a - t_b                     u_ab = sign(δ_ab) * (s_a - s_b)
m_ab = min(|δ_ab|, max_gap)          loss = [m_ab - u_ab]+
```

Three design choices, each for a reason:

* **capped** at `max_gap`, so one confidently-ranked pair cannot dominate a batch;
* **direction only**, so the objective transfers ordering without requiring the teacher's score scale;
* **masked** where the teacher contradicts the labelled positive, or where `|δ_ab| <= tie_epsilon`
  (default 0.2), because those pairs carry no reliable preference.

The alignment terms on a shallower depth have two halves on purpose:

* an **MSE** against the detached full-depth margin fixes the absolute scale, which pure ranking
  leaves free;
* a **Bernoulli KL** weights errors near the decision boundary most strongly, since for a margin error
  `e`, `KL ~ 0.5 * p * (1 - p) * e**2`. It is nearly silent about pairs the full-depth model already
  separates confidently.

Using either alone leaves a hole: ranking can drift in scale, MSE over-weights easy pairs.

## Prefix supervision and early exit are one mechanism

An exit reuses the backbone's own final norm and its tied `lm_head`. Nothing is added to the parameter
count, and the exit at the last layer reproduces the full-model score exactly. `score --self-check`
asserts that in fp32, which makes it the cheapest way to catch a mis-wired hook.

That single mechanism covers two deliverables:

| Goal | `ee.layer_indices` | Export |
| :--- | :--- | :--- |
| depth pruning | the retained prefix, e.g. `[23]` for a 24-layer target | `python -m yuanbao_reranker.export --depth 24` |
| early exit at serving time | several depths, e.g. `[23, 27, 31]` | keep full depth |

The depths are **0-based**, matching `model.model.layers[i]`. The last layer is the teacher and must
never be listed; `EEConfig.validate` rejects it.

Note that these are alternatives, not a combined win: once the model is truncated to 24 layers, the
exits at 28 and 32 no longer exist. See [Benchmark](benchmark.md) for what the deployment numbers
actually measure.

## Depth pruning is a training step, not a selection step

There is no saliency score for depth. Recovery trains at **full source depth**, so the retained prefix
is supervised while the target it is aligning to is still present:

```
A_train  = (L, d, I', n'_q, n'_kv, d_h, V)
A_deploy = (D, d, I', n'_q, n'_kv, d_h, V)
```

`export.py` then copies the first `D` blocks, keeps the trained final norm and readout, and rewrites
`num_hidden_layers` (along with any per-layer list such as `layer_types`, which would otherwise make
the load fail). Because the retained tensors and the computation are unchanged, the exported model
reproduces the prefix score that recovery optimised. That claim is asserted rather than assumed:

```bash
python -m yuanbao_reranker.export \
  --model ./outputs/qwen3-4b-i8192-l24 \
  --out ./models/qwen3-4b-i8192-l24 \
  --depth 24 --check-data ./data/groups.with-teacher.jsonl --check-groups 2
```

`--check-data` compares the exported model against the source's exit at `depth - 1` and fails the
command above `1e-4` (`--check-tol`). Do not publish a checkpoint that fails it: the usual causes are
a dropped final norm, a dropped readout, or `num_hidden_layers` written before the weights were
sliced.

The check runs in **fp32** (`--check-dtype`) because the two paths reach the readout through
different matmul shapes — the export emits logits for the whole sequence, the source exit only for
the decision position — so in bf16 they legitimately differ by one ULP of `lm_head` output, about
`3e-2` on the margin. That is rounding, not a wiring error, and comparing it against `1e-4` produces
a false MISMATCH on every GPU run. `score --self-check` follows the same rule: it asserts the
last-layer exit against the full model in fp32 (`--check-dtype fp32` by default) and keeps a
per-dtype ceiling for the reduced-precision cases.

## Configuration

`TrainConfig` reads a flat JSON file. Keys starting with `_` are ignored, so comments are allowed.

| Key | Meaning |
| :--- | :--- |
| `model`, `data`, `output_dir` | paths |
| `lr`, `weight_decay`, `epochs`, `max_steps` | optimisation |
| `batch_size` | **groups** per device per micro-step; one group is four candidate rows |
| `grad_accum` | micro-steps per optimiser step |
| `warmup_ratio` | fraction of steps spent warming up (0.05 in the reported runs) |
| `max_length` | token budget per candidate; over-long documents are shortened, not the answer |
| `dtype`, `attn`, `template` | `bfloat16` / `sdpa` / `v1` or `qwen3` |
| `rank_weight` | weight of the ranking term on the final layer; 0 makes teacher scores optional |
| `ee.*` | prefix supervision, see below |

`ee` keys: `enabled`, `layer_indices`, `main_loss_weight`, `layer_loss_weight`, `rank_weight`,
`mse_weight`, `kl_weight`, `kd_weight`, `weight_schedule`.

Defaults follow the reported recipe: `(main, kd, prefix, rank, mse, kl) = (1, 0.1, 1, 1, 0.02, 0.08)`
and `warmup_ratio = 0.05`. `weight_schedule` is `uniform` or `linear` (deeper depths weigh more) and
is normalised to mean 1, so `layer_loss_weight` reads directly as the overall strength of the prefix
objective regardless of how many depths are listed.

Three configs are provided:

| Config | Stage 1 | Stage 2 | Stage 3 |
| :--- | :--- | :--- | :--- |
| `train-0.6b-i2560-l18.json` | `--target_inter 2560` | `ee.layer_indices = [17, 19, 21, 23, 25]` | `--depth 18` |
| `train-4b-i8192-l24.json` | `--target_inter 8192` | `ee.layer_indices = [23, 27, 31]` | `--depth 24` |
| `train-4b-i8192-q24kv6-l24.json` | `--target_inter 8192 --target_kv_heads 6` | same | `--depth 24` |

The 0.6B targets supervise readouts after layers 18, 20, 22, 24 and 26 (indices `17, 19, 21, 23,
25`) while retaining the first 18 layers; the 4B targets supervise after layers 24, 28 and 32
(indices `23, 27, 31`) while retaining the first 24. All readouts share the final norm and the tied
`lm_head`, so they cost no new parameters and are captured in one full-depth forward pass.

## Running

```bash
torchrun --nproc_per_node=8 -m yuanbao_reranker.train --config configs/train-4b-i8192-l24.json
```

Resume from a checkpoint directory containing `training_state.pt`:

```bash
torchrun --nproc_per_node=8 -m yuanbao_reranker.train \
  --config configs/train-4b-i8192-l24.json --resume ./outputs/qwen3-4b-i8192-l24/step-2000
```

The run writes the model and `training_state.pt` to `output_dir`, plus `step-N/` snapshots when
`save_every` is set.

## Ranks and step accounting

One step consumes `batch_size * grad_accum * world_size` groups. The reported runs used 128 groups per
step over 21,502 steps, which is about 2.75M groups; the same token budget can be reached with fewer
devices and a larger `grad_accum`, at proportionally more wall time.

The rest of the reported recipe, reproduced by the shipped configs: AdamW with
`beta = (0.9, 0.999)` and `eps = 1e-8`, peak learning rate `1e-5` under cosine decay with 5% warmup,
zero weight decay, gradient clipping at 1, 4,096-token sequences without packing, BF16 model
computation with FP32 score and margin arithmetic. The reported runs also used ZeRO-2 and
FlashAttention-2; this repository trains with `torchrun` DDP and SDPA, which changes throughput but
not the objective or the exported weights.

## What is not provided

* **Data.** The reported runs used a synthesized and curated 1:3 mixture that is not part of this
  repository. `tests/conftest.py` and `examples/` show the record format; the mixture itself has to
  come from your own pipeline.
* **Source checkpoints.** The published targets start from rerankers that already went through a v1
  training and merging step, not from the upstream base models, so the absolute numbers in the report
  are not reproducible from this code alone.
