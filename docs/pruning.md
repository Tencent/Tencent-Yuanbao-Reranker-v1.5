# Pruning

Three structural axes are supported, and they compose:

| Axis | Module | What is removed | Config field |
| :--- | :--- | :--- | :--- |
| **I** — FFN width | `prune/ffn.py`, `prune/importance.py` | channels: row `j` of `gate`/`up`, column `j` of `down` | `intermediate_size` |
| **H** — attention heads | `prune/head.py` | KV head groups, with `n_q = G * n_kv` preserved | `num_key_value_heads` |
| **L** — depth | `export.py` | the decoder blocks after the retained prefix | `num_hidden_layers` |

Depth is not pruned by a saliency criterion. It is supervised during recovery and then dropped;
see [Training](training.md#depth-pruning-is-a-training-step-not-a-selection-step).

## Why structured

Only whole channels, head groups and blocks are removed, so every target is a plain **dense**
model: no mask, no sparse kernel, `hidden_size` and `head_dim` untouched. That is what lets a
compressed target load through its source's own interface -- same tokenizer, same prompt template,
same readout -- with no custom code.

## Calibration

Saliency is measured on the prompt the model actually serves, so calibration text is built with the
same template as training (`yuanbao_reranker.prompts`). Feeding raw text would measure activations
from a distribution the model never sees.

```bash
python -m yuanbao_reranker.prune.calib \
  --pairs ./data/pairs.jsonl --output calib_4096.jsonl \
  --template v1 --num-samples 4096
```

`--pairs` expects jsonl with `{"query", "document"[, "instruction"]}`. `--text` takes one sample per
line instead, which is less faithful because the prompt chrome is missing.

The reported runs draw **4,096 prompt-only** examples from the recovery training mixture in
proportion to its components, with `--seed 42` and a 4,096-token cutoff. Inputs follow the source
tokenizer and template and carry no generated relevance answer. Squared activations are accumulated
over valid tokens only -- padding is excluded -- and normalised by the token count.

Materialising the set first is not ceremony: every criterion and every target width must consume the
identical rows, otherwise the checkpoints are not comparable. The output is jsonl with a `text`
field plus `calib_4096_meta.json` recording the sampling parameters.

Two constants to keep aligned with training:

* `--max-chars` truncates on write and is irreversible, so it must stay above the character count
  implied by the tokenizer limit used during pruning.
* the template must match the model being pruned. `--template qwen3` for an official Qwen3-Reranker
  checkpoint, `--template v1` (default) for a Yuanbao-Reranker one.

## FFN width

For a SwiGLU block with input `u`, `A(u) = SiLU(W_gate u) * (W_up u)` and `FFN(u) = W_down A(u)`.
Channel `j` couples row `j` of `gate`/`up` with column `j` of `down`, so the three move together.

```bash
python -m yuanbao_reranker.prune.importance \
  --model_dir ./models/Qwen3-Reranker-4B \
  --output_dir ./models/qwen3-4b-i8192-wanda \
  --calib_file calib_4096.jsonl \
  --target_inter 8192 --method wanda \
  --num_samples 4096 --max_len 4096 --batch_size 4
```

Two criteria:

| `--method` | Saliency | Cost |
| :--- | :--- | :--- |
| `wanda` | activation RMS x weight norm per channel | one forward pass, no inverse |
| `sparsegpt` | OBS `‖W_down[:,j]‖² / (H⁻¹)[j,j]`, then least-squares refresh of the kept columns | one forward pass plus a k x k inverse |

`sparsegpt` needs `tokens >= 4 * intermediate_size` or the Hessian is rank deficient; the module
refuses to run below that rather than returning a silently bad slice.

`--max_len` should match the `max_length` used in training. Training truncates long samples at that
boundary, so calibration must truncate there too, otherwise the statistics describe tokens the model
never trains on.

To slice FFN only, without measuring anything (`fn` style, for shape sanity checks):

```bash
python -m yuanbao_reranker.prune.ffn \
  --model_dir <src> --output_dir <dst> --target_inter 8192
```

## Attention heads

Qwen3 is GQA, and HF implements it with `repeat_kv`, which requires
`num_attention_heads % num_key_value_heads == 0`. So "8 KV heads down to 6" can only mean
**KV 8 -> 6 together with Q 16 -> 12**. Setting KV to 6 while leaving Q at 16 makes
`num_key_value_groups` evaluate to `floor(16/6) == 2`, and the forward pass fails on a shape
mismatch.

The unit of removal is therefore a KV group: one KV head plus its `G` query heads.

```bash
python -m yuanbao_reranker.prune.head \
  --model_dir ./models/qwen3-4b-i8192-wanda \
  --output_dir ./models/qwen3-4b-i8192-q24kv6-wanda \
  --target_kv_heads 6 --criterion wanda --calib_file calib_4096.jsonl
```

With `--criterion weight_norm` no calibration data is needed, but the result is a control baseline:
weight magnitude alone does not see how much work a head does.

Head removal is the weakest of the three axes. At 4B, `Q32/KV8 -> Q24/KV6` removes a further **6.2%**
of parameters relative to I+L, at a cost of **0.55 average points on Yuanbao and 1.30 on Qwen3**. At
0.6B, `Q16/KV8 -> Q12/KV6` removes 0.028B parameters and costs 0.61 and 1.04 points respectively.
The cost is checkpoint-dependent, so treat head pruning as a tighter budget rather than a free win.

Each layer keeps the same channel count, and retained FFN widths are multiples of 512; which channels
survive can differ layer by layer.

## FFN and heads together

```bash
python -m yuanbao_reranker.prune.ffn_head \
  --model_dir ./models/Qwen3-Reranker-4B \
  --output_dir ./models/qwen3-4b-i8192-q24kv6-wanda \
  --target_inter 8192 --target_kv_heads 6 \
  --calib_file calib_4096.jsonl --method wanda
```

One calibration pass measures both axes on the same tokens from the same unpruned activations. This
matters: pruning the FFN first and then measuring head saliency on the already-pruned model changes
the activation distribution, which is a different experiment.

## Verifying a slice

```bash
python -m yuanbao_reranker.prune.verify \
  --model_dir ./models/Qwen3-Reranker-4B \
  --pruned_dir ./models/qwen3-4b-i8192-wanda
```

Checks tensor shapes against the analytic expectation, compares parameter counts, and runs a forward
pass to confirm finite logits and a self-consistent config. `--compare_loss` additionally reports the
logits drift against the source, which is a reference number rather than a verdict: pruning always
changes the output, and whether the change is acceptable has to be judged on a benchmark.

## Choosing the criterion

The report evaluates `wanda`: it follows Wanda's activation-weight principle and extends it from
individual weights to coupled structural channels. `sparsegpt` is shipped as the reconstruction-based
alternative. `weight_norm` looks only at weight magnitude and ignores activation scale, so it is kept
for fast shape checks; any checkpoint intended for use should come from `wanda` or `sparsegpt`.

Both are fixed-checkpoint heuristics. They depend on the source parameterisation and are not claimed
as invariant functional-importance measures.

## Notes

* Pruning shrinks weights, not activations: at fixed `batch x seq` the peak is dominated by the
  activations, so the report claims latency savings rather than measured memory savings.
* Saliency is measured once on the fixed source: no reconstruction and no iterative re-estimation.
* Order matters. Width and heads are sliced first; depth is dropped only after recovery, because a
  truncated block cannot be trained back.
