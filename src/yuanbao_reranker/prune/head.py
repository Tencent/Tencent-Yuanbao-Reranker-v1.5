#!/usr/bin/env python3
"""Structured attention-head pruning for Qwen3-0.6B (GQA group level, whole heads at a time).

Why groups rather than individual heads
---------------------------------------
Qwen3-0.6B is GQA: q_proj emits 16 heads, k/v_proj emit 8,
`num_key_value_groups = 16 / 8 = 2`, so two Q heads share one KV head.

HF implements this with `repeat_kv`: `kv.repeat_interleave(num_key_value_groups, dim=1)`,
which requires `num_attention_heads % num_key_value_heads == 0`.

So "prune 8 heads down to 6" can only mean **KV 8 -> 6 together with Q 16 -> 12** (12/6 is
still 2:1). If KV becomes 6 while Q stays 16, `num_key_value_groups` evaluates to
floor(16/6) = 2, and after the repeat there are only 12 KV heads against 16 Q heads, which
fails with a shape error inside the forward pass.

The minimum unit of operation is therefore a **KV group**: removing one group removes one KV
head and its two Q heads together.

Dimensions sliced
-----------------
    q_proj  [16*128, 1024] -> [12*128, 1024]   drop rows (Q heads)
    k_proj  [ 8*128, 1024] -> [ 6*128, 1024]   drop rows (KV heads)
    v_proj  [ 8*128, 1024] -> [ 6*128, 1024]   drop rows
    o_proj  [1024, 16*128] -> [1024, 12*128]   drop columns (aligned with Q heads)
    q_norm/k_norm [128] unchanged (per-head-dim, independent of the head count)
    hidden_size 1024, head_dim 128 and the FFN are untouched

Two criteria
------------
  wanda       needs calibration data (one forward pass). Score combines the per-channel RMS of
              the attention output (the input of o_proj) with the norm of the corresponding
              o_proj column and (‖k_g‖·‖v_g‖)^0.5. The attention-output magnitude is direct
              evidence of how much work a head actually does on the current data.

  weight_norm needs no data and runs on CPU: score = Σ_{h∈g}(‖q_h‖·‖o_h‖) × (‖k_g‖·‖v_g‖)^0.5.
              A control baseline only; less accurate than wanda.

Usage
-----
    # needs a GPU (one calibration forward); run it on an idle machine, not alongside training
    CUDA_VISIBLE_DEVICES=0 python -m yuanbao_reranker.prune.head \
      --model_dir  ./models/qwen3-0.6b-i2560-wanda \
      --output_dir ./models/qwen3-0.6b-i2560-h6-wanda \
      --target_kv_heads 6 \
      --calib_file calib/calib_4096.jsonl \
      --criterion wanda --device cuda --dtype bfloat16

    # CPU only, no data (fast, baseline only)
    python -m yuanbao_reranker.prune.head --model_dir ... --output_dir ... \
      --target_kv_heads 6 --criterion weight_norm
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import torch

from .._compat import _dtype_kwargs

DTYPE_KW = _dtype_kwargs(torch.float32)
from safetensors.torch import load_file, save_file


def log(m: str) -> None:
    print(m, flush=True)


# --------------------------------------------------------------------------- #
# Calibration text: one shared loader, so every criterion reads the same file
# --------------------------------------------------------------------------- #
try:                                    # imported as part of the package (preferred)
    from .importance import load_calib_texts
except ImportError:                     # executed directly from this directory
    from importance import load_calib_texts


# --------------------------------------------------------------------------- #
# Accumulate per-channel squared sums of the attention output (the input of o_proj)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def collect_stats(model, texts, tokenizer, max_len: int, max_tokens: int, device: str,
                  n_layers: int, attn_dim: int, batch_size: int = 8, log_every: int = 20):
    """Accumulate only Σx² ([attn_dim]), independent of the token count; padding is
    dropped via the mask."""
    layers = model.model.layers
    sumsq = [torch.zeros(attn_dim, dtype=torch.float64, device=device) for _ in range(n_layers)]
    counts = [0] * n_layers
    handles = []
    cur_mask: list = [None]

    def make_hook(li):
        def pre_hook(module, args):
            if counts[li] >= max_tokens:
                return
            x = args[0]
            if x.dim() == 3:
                x = x.reshape(-1, x.shape[-1])
            m = cur_mask[0]
            if m is not None:
                x = x[m.reshape(-1)]
            take = min(x.shape[0], max_tokens - counts[li])
            if take <= 0:
                return
            a = x[:take].to(torch.float32)
            sumsq[li] += a.pow(2).sum(dim=0).to(torch.float64)
            counts[li] += take
        return pre_hook

    for li in range(n_layers):
        handles.append(layers[li].self_attn.o_proj.register_forward_pre_hook(make_hook(li)))

    enc = tokenizer(texts, truncation=True, max_length=max_len, add_special_tokens=True)["input_ids"]
    order = sorted(range(len(enc)), key=lambda i: len(enc[i]))
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id or 0

    done = 0
    for start in range(0, len(order), batch_size):
        chunk = [enc[i] for i in order[start:start + batch_size]]
        width = max(len(c) for c in chunk)
        ids = torch.full((len(chunk), width), pad_id, dtype=torch.long)
        mask = torch.zeros((len(chunk), width), dtype=torch.bool)
        for r, c in enumerate(chunk):
            ids[r, :len(c)] = torch.tensor(c, dtype=torch.long)
            mask[r, :len(c)] = True
        ids, mask = ids.to(device), mask.to(device)
        cur_mask[0] = mask
        model(input_ids=ids, attention_mask=mask)
        cur_mask[0] = None
        done += len(chunk)
        if (start // batch_size + 1) % log_every == 0 or done >= len(order):
            log(f"[info] activation collection {done}/{len(order)} rows, layer0 has "
                f"accumulated {counts[0]}/{max_tokens} tokens")
        if all(counts[i] >= max_tokens for i in range(n_layers)):
            break

    for h in handles:
        h.remove()
    return sumsq, counts


# --------------------------------------------------------------------------- #
# Group importance
# --------------------------------------------------------------------------- #
def group_scores(sd, li, n_q, n_kv, head_dim, groups, sumsq=None, count=0):
    """Return the importance of every KV group, shape [n_kv]."""
    pre = f"model.layers.{li}.self_attn."
    q = sd[pre + "q_proj.weight"].float()      # [n_q*D, H]
    k = sd[pre + "k_proj.weight"].float()      # [n_kv*D, H]
    v = sd[pre + "v_proj.weight"].float()
    o = sd[pre + "o_proj.weight"].float()      # [H, n_q*D]

    qn = q.view(n_q, head_dim, -1).norm(dim=(1, 2))                 # [n_q]
    on = o.t().view(n_q, head_dim, -1).norm(dim=(1, 2))             # [n_q]
    kn = k.view(n_kv, head_dim, -1).norm(dim=(1, 2))                # [n_kv]
    vn = v.view(n_kv, head_dim, -1).norm(dim=(1, 2))

    q_score = qn * on                                               # [n_q]
    if sumsq is not None:
        act = (sumsq.detach().cpu().double() / max(count, 1)).clamp_min(0).sqrt().float()
        act_head = act.view(n_q, head_dim).mean(dim=1)              # [n_q]
        q_score = q_score * act_head

    g = q_score.view(n_kv, groups).sum(dim=1) * (kn * vn).sqrt()    # [n_kv]
    return g


def pick_groups(score, keep_kv, groups, head_dim):
    """Pick the top-`keep_kv` groups and return ascending (KV index, Q rows, KV rows)."""
    kv_idx = torch.topk(score, keep_kv, largest=True).indices
    kv_idx = torch.sort(kv_idx).values
    rows_k = torch.cat([torch.arange(int(g) * head_dim, (int(g) + 1) * head_dim) for g in kv_idx])
    q_idx = torch.cat([torch.arange(int(g) * groups, (int(g) + 1) * groups) for g in kv_idx])
    rows_q = torch.cat([torch.arange(int(h) * head_dim, (int(h) + 1) * head_dim) for h in q_idx])
    return kv_idx, rows_q, rows_k


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model_dir", required=True,
                   help="input model (may already have a pruned FFN, e.g. i2560)")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--target_kv_heads", type=int, default=6)
    p.add_argument("--calib_file", required=False,
                   help="calibration jsonl; required when --criterion wanda")

    p.add_argument("--criterion", choices=["wanda", "weight_norm"], default="wanda")
    p.add_argument("--num_samples", type=int, default=4096)
    p.add_argument("--max_len", type=int, default=4096)
    p.add_argument("--max_tokens", type=int, default=2000000)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--verify", dest="verify", action="store_true", default=True,
                   help="reload with transformers and run a forward self-check after "
                        "pruning (on by default)")
    p.add_argument("--no-verify", dest="verify", action="store_false")
    a = p.parse_args()

    src, dst = Path(a.model_dir), Path(a.output_dir)
    if dst.exists():
        raise SystemExit(f"[error] output directory already exists: {dst}")

    cfg = json.loads((src / "config.json").read_text())
    n_layers = int(cfg["num_hidden_layers"])
    n_q = int(cfg["num_attention_heads"])
    n_kv = int(cfg["num_key_value_heads"])
    head_dim = int(cfg.get("head_dim") or cfg["hidden_size"] // n_q)
    attn_dim = n_q * head_dim
    if n_q % n_kv != 0:
        raise SystemExit(f"[error] input model is not integer-ratio GQA: q={n_q} kv={n_kv}")
    groups = n_q // n_kv
    keep_kv = int(a.target_kv_heads)
    if not 1 <= keep_kv <= n_kv:
        raise SystemExit(f"[error] target_kv_heads={keep_kv} is not within [1, {n_kv}]")
    keep_q = keep_kv * groups
    if keep_q % groups:
        raise SystemExit("[error] internal error: the Q head count is not a multiple of "
                         "the group count")

    log(f"[info] {src.name}  L={n_layers}  q_heads {n_q}->{keep_q}  "
        f"kv_heads {n_kv}->{keep_kv}  (GQA {groups}:1, head_dim={head_dim})")
    log(f"[info] device={a.device}  dtype={a.dtype}  criterion={a.criterion}  "
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')}")
    if a.device == "cpu" and a.criterion == "wanda":
        log("[warn] wanda on CPU over 4096 rows x 4096 tokens is extremely slow (hours); "
            "use a small sample only to validate the pipeline.")

    sd = {}
    for f in sorted(src.glob("model*.safetensors")):
        sd.update(load_file(str(f)))
    params_before = sum(v.numel() for v in sd.values())
    log(f"[info] loaded {len(sd)} tensors, parameters {params_before/1e6:.1f}M")

    # ---- run one calibration forward when data is required ----
    sumsq_list = None
    n_tok = 0
    if a.criterion == "wanda":
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(src), local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            str(src), local_files_only=True, **DTYPE_KW).to(a.device)
        model.eval()
        texts = load_calib_texts(a.calib_file, a.num_samples)
        log(f"[info] {len(texts)} calibration rows, measuring attention-output magnitude ...")
        sumsq_list, counts = collect_stats(
            model, texts, tok, a.max_len, a.max_tokens, a.device, n_layers, attn_dim,
            batch_size=max(1, a.batch_size))
        n_tok = counts[0]
        log(f"[info] statistics done, tokens per layer = {n_tok} (attn_dim={attn_dim}, "
            f"ratio {n_tok/max(attn_dim,1):.1f}x)")
        if n_tok <= 0:
            raise SystemExit("[error] no token was counted; check the calibration set")
        del model
        if str(a.device).startswith("cuda"):
            torch.cuda.empty_cache()
    else:
        texts = []

    # ---- prune layer by layer ----
    kept_groups = []
    for li in range(n_layers):
        pre = f"model.layers.{li}.self_attn."
        score = group_scores(
            sd, li, n_q, n_kv, head_dim, groups,
            sumsq=None if sumsq_list is None else sumsq_list[li],
            count=0 if sumsq_list is None else int(counts[li]))
        kv_idx, rows_q, rows_k = pick_groups(score, keep_kv, groups, head_dim)

        q = sd[pre + "q_proj.weight"]
        k = sd[pre + "k_proj.weight"]
        v = sd[pre + "v_proj.weight"]
        o = sd[pre + "o_proj.weight"]
        sd[pre + "q_proj.weight"] = q.index_select(0, rows_q).contiguous()
        sd[pre + "k_proj.weight"] = k.index_select(0, rows_k).contiguous()
        sd[pre + "v_proj.weight"] = v.index_select(0, rows_k).contiguous()
        sd[pre + "o_proj.weight"] = o.index_select(1, rows_q).contiguous()
        kept_groups.append([int(x) for x in kv_idx])

        if sumsq_list is not None:
            sumsq_list[li] = None
        if (li + 1) % 7 == 0 or li == n_layers - 1:
            log(f"[info] processed {li+1}/{n_layers} layers  last kept groups={kept_groups[-1]}")

    # ---- rewrite config ----
    cfg["num_attention_heads"] = keep_q
    cfg["num_key_value_heads"] = keep_kv
    dst.mkdir(parents=True)
    (dst / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False))

    target_dtype = getattr(torch, a.dtype)
    sd = {k: (v.to(target_dtype) if v.is_floating_point() else v) for k, v in sd.items()}
    save_file(sd, str(dst / "model.safetensors"), metadata={"format": "pt"})

    for f in src.iterdir():
        if (f.name.startswith("model") and f.suffix == ".safetensors") or f.name == "config.json":
            continue
        if f.is_file():
            shutil.copy2(f, dst / f.name)

    params_after = sum(v.numel() for v in sd.values())
    summary = {
        "source_model": str(src),
        "criterion": a.criterion,
        "num_layers": n_layers,
        "q_heads_before": n_q, "q_heads_after": keep_q,
        "kv_heads_before": n_kv, "kv_heads_after": keep_kv,
        "gqa_groups": groups, "head_dim": head_dim,
        "calib_samples": len(texts),
        "calib_tokens_per_layer": int(n_tok),
        "kept_kv_groups_per_layer": kept_groups,
        "params_before": params_before,
        "params_after": params_after,
    }
    (dst / "prune_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    log(f"[done] -> {dst}")
    log(f"[done] q {n_q}->{keep_q}  kv {n_kv}->{keep_kv}  parameters {params_after/1e6:.1f}M")

    # ---- self-check ----
    if a.verify:
        from transformers import AutoModelForCausalLM
        import torch as _t
        log("[verify] reloading the pruned model and running a forward pass ...")
        m = AutoModelForCausalLM.from_pretrained(str(dst), local_files_only=True,
                                                **DTYPE_KW)
        m.eval()
        ids = _t.randint(0, int(cfg["vocab_size"]), (2, 16))
        with _t.no_grad():
            out = m(input_ids=ids, attention_mask=_t.ones_like(ids))
        logits = out.logits
        assert logits.shape == (2, 16, int(cfg["vocab_size"])), logits.shape
        assert bool(_t.isfinite(logits).all()), "NaN/Inf in the forward pass"
        assert m.config.num_attention_heads == keep_q and m.config.num_key_value_heads == keep_kv
        log(f"[verify] OK  logits={tuple(logits.shape)}  finite  "
            f"kv_groups={m.config.num_attention_heads // m.config.num_key_value_heads}")
        del m


if __name__ == "__main__":
    main()
