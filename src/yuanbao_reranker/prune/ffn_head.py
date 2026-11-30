#!/usr/bin/env python3
"""Prune `intermediate_size` (FFN neurons) and attention heads (GQA groups) in one calibration pass.

Why this script exists
----------------------
`importance.py` only understands `--target_inter` and `head.py` only understands
`--target_kv_heads`, so neither can do both at once; `head.py` also refuses to write into an
existing directory, forcing the sequence "prune the FFN first, then prune heads on the already
pruned model". That second step measures head importance on a model the FFN has **already**
changed, so the activation distribution differs from computing both dimensions in one go on the
original model.

This script:
  1. Runs **one** calibration forward on the **original** model, hooking both
       layers[i].mlp.down_proj        -> A = silu(gate(x)) * up(x)   -> ΣA² (and ΣAᵀA)
       layers[i].self_attn.o_proj     -> attention output            -> Σx²
     Both dimensions are scored on the same tokens from the same unpruned activations, so the
     two scores cannot disagree about what the model was doing.
  2. Applies both index_select sets layer by layer (they act on disjoint weights, so order is
     irrelevant):
       FFN   drop rows of gate_proj/up_proj, columns of down_proj  -> intermediate_size
       Head  drop rows of q/k/v_proj, columns of o_proj (whole KV groups)
                                                                   -> num_{attention,key_value}_heads
  3. Writes one model directory: config.json + model.safetensors + the remaining source files
     + prune_summary.json

Criteria are imported from the two sibling modules so results stay algorithmically identical:
  - FFN : importance.wanda_score / sparsegpt_score_and_update
  - Head: head.group_scores / pick_groups

Usage
-----
    # original 4B -> i8192 with (24, 6) heads, both in one shot (needs an idle GPU)
    CUDA_VISIBLE_DEVICES=0 python -m yuanbao_reranker.prune.ffn_head \
      --model_dir  <source model> \
      --output_dir ./models/qwen3-4b-i8192-q24kv6-wanda \
      --target_inter 8192 --target_kv_heads 6 \
      --calib_file calib/calib_4096.jsonl --method wanda --device cuda --dtype bfloat16

    # pipeline validation only (tiny sample, CPU)
    python -m yuanbao_reranker.prune.ffn_head --model_dir <small model> --output_dir /tmp/x \
      --target_inter 2560 --target_kv_heads 6 --num_samples 2 --max_tokens 256 \
      --batch_size 1 --device cpu --dtype float32
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import torch

from .._compat import _dtype_kwargs

DTYPE_KW = _dtype_kwargs(torch.float32)
from safetensors.torch import load_file, save_file

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# Reuse the criteria and calibration loader from the sibling modules so the algorithm matches.
try:                                                    # imported as a package (preferred)
    from .importance import load_calib_texts, sparsegpt_score_and_update, wanda_score
    from .head import group_scores, pick_groups
except ImportError:                                     # executed directly as a script
    from importance import load_calib_texts, sparsegpt_score_and_update, wanda_score
    from head import group_scores, pick_groups


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


@torch.no_grad()
def collect_stats(model, texts, tokenizer, max_len: int, max_tokens: int, device: str,
                  n_layers: int, old_i: int, attn_dim: int, need_H: bool,
                  batch_size: int = 8, log_every: int = 20):
    """Accumulate FFN-side (down_proj input) and attention-side (o_proj input) statistics in
    a single forward pass.

    Returns (H_list, ffn_sumsq, attn_sumsq, ffn_counts, attn_counts).
    H_list is only actually allocated when need_H (sparsegpt): 36 layers x 9728² in fp64 is
    about 27 GB for the 4B, and wanda does not need it, so it is skipped.
    """
    layers = model.model.layers
    H = ([torch.zeros(old_i, old_i, dtype=torch.float64, device=device) for _ in range(n_layers)]
         if need_H else [None] * n_layers)
    ffn_sq = [torch.zeros(old_i, dtype=torch.float64, device=device) for _ in range(n_layers)]
    attn_sq = [torch.zeros(attn_dim, dtype=torch.float64, device=device) for _ in range(n_layers)]
    ffn_cnt = [0] * n_layers
    attn_cnt = [0] * n_layers
    handles = []
    cur_mask: list = [None]

    def _flat(x):
        if x.dim() == 3:
            x = x.reshape(-1, x.shape[-1])
        m = cur_mask[0]
        if m is not None:
            x = x[m.reshape(-1)]
        return x

    def make_ffn(li):
        def pre_hook(module, args):
            if ffn_cnt[li] >= max_tokens:
                return
            a = _flat(args[0])
            take = min(a.shape[0], max_tokens - ffn_cnt[li])
            if take <= 0:
                return
            A = a[:take].to(torch.float32)
            if need_H:
                H[li] += A.t().matmul(A).to(torch.float64)
            ffn_sq[li] += A.pow(2).sum(dim=0).to(torch.float64)
            ffn_cnt[li] += take
        return pre_hook

    def make_attn(li):
        def pre_hook(module, args):
            if attn_cnt[li] >= max_tokens:
                return
            x = _flat(args[0])
            take = min(x.shape[0], max_tokens - attn_cnt[li])
            if take <= 0:
                return
            a = x[:take].to(torch.float32)
            attn_sq[li] += a.pow(2).sum(dim=0).to(torch.float64)
            attn_cnt[li] += take
        return pre_hook

    for li in range(n_layers):
        handles.append(layers[li].mlp.down_proj.register_forward_pre_hook(make_ffn(li)))
        handles.append(layers[li].self_attn.o_proj.register_forward_pre_hook(make_attn(li)))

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
            log(f"[info] calibration forward {done}/{len(order)} rows, layer0 has "
                f"accumulated ffn={ffn_cnt[0]}/{max_tokens} attn={attn_cnt[0]}/{max_tokens} tokens")
        if all(c >= max_tokens for c in ffn_cnt) and all(c >= max_tokens for c in attn_cnt):
            break

    for h in handles:
        h.remove()
    return H, ffn_sq, attn_sq, ffn_cnt, attn_cnt


def main() -> None:
    p = argparse.ArgumentParser(
        description="prune FFN neurons and attention heads in a single calibration pass")
    p.add_argument("--model_dir", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--target_inter", type=int, required=True)
    p.add_argument("--target_kv_heads", type=int, required=True)
    p.add_argument("--calib_file", required=True,
                   help="calibration jsonl produced by `python -m yuanbao_reranker.prune.calib`")
    p.add_argument("--method", choices=["wanda", "sparsegpt"], default="wanda",
                   help="criterion for the FFN side; the head side uses wanda (needs activations)")
    p.add_argument("--head_criterion", choices=["wanda", "weight_norm"], default="wanda")
    p.add_argument("--num_samples", type=int, default=4096)
    p.add_argument("--max_len", type=int, default=4096)
    p.add_argument("--max_tokens", type=int, default=2000000)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", default="bfloat16", help="dtype of the saved weights")
    p.add_argument("--no-verify", dest="verify", action="store_false", default=True)
    a = p.parse_args()

    src, dst = Path(a.model_dir), Path(a.output_dir)
    if dst.exists():
        raise SystemExit(f"[error] output directory already exists: {dst}")
    if not (src / "config.json").is_file():
        raise SystemExit(f"[error] source directory has no config.json: {src}")

    cfg = json.loads((src / "config.json").read_text())
    n_layers = int(cfg["num_hidden_layers"])
    old_i = int(cfg["intermediate_size"])
    n_q = int(cfg["num_attention_heads"])
    n_kv = int(cfg["num_key_value_heads"])
    head_dim = int(cfg.get("head_dim") or cfg["hidden_size"] // n_q)
    attn_dim = n_q * head_dim
    if n_q % n_kv:
        raise SystemExit(f"[error] not integer-ratio GQA: q={n_q} kv={n_kv}")
    groups = n_q // n_kv

    keep_i = int(a.target_inter)
    keep_kv = int(a.target_kv_heads)
    if not 0 < keep_i <= old_i:
        raise SystemExit(f"[error] target_inter={keep_i} is not within (0, {old_i}]")
    if not 1 <= keep_kv <= n_kv:
        raise SystemExit(f"[error] target_kv_heads={keep_kv} is not within [1, {n_kv}]")
    keep_q = keep_kv * groups
    do_ffn = keep_i != old_i
    do_head = keep_kv != n_kv
    if not (do_ffn or do_head):
        raise SystemExit("[error] both targets equal the source values; nothing to do")

    log(f"[info] {src.name}  L={n_layers}  hidden={cfg['hidden_size']}  head_dim={head_dim}")
    log(f"[info] FFN  intermediate {old_i} -> {keep_i}"
        f"{'  (skipped)' if not do_ffn else f'  keeping {keep_i / old_i:.1%}'}")
    log(f"[info] Head q {n_q} -> {keep_q}   kv {n_kv} -> {keep_kv} (GQA {groups}:1)"
        f"{'  (skipped)' if not do_head else ''}")
    log(f"[info] device={a.device} dtype={a.dtype} method={a.method} "
        f"head_criterion={a.head_criterion} "
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')}")
    if a.device == "cpu":
        log("[warn] 4096 rows x 4096 tokens on CPU is extremely slow; use a small sample only "
            "to validate the pipeline")

    # ---- load weights (kept resident on CPU) ----
    sd = {}
    for f in sorted(src.glob("model*.safetensors")):
        sd.update(load_file(str(f)))
    params_before = sum(v.numel() for v in sd.values())
    log(f"[info] loaded {len(sd)} tensors, parameters {params_before / 1e6:.1f}M")

    # ---- one calibration forward, both dimensions measured together ----
    texts: list = []
    need_data = (do_ffn and a.method == "sparsegpt") or \
                (do_ffn) or (do_head and a.head_criterion == "wanda")
    H_list = ffn_sq = attn_sq = None
    ffn_cnt = attn_cnt = [0] * n_layers
    if need_data:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(src), local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            str(src), local_files_only=True, **DTYPE_KW).to(a.device)
        model.eval()
        texts = load_calib_texts(a.calib_file, a.num_samples)
        log(f"[info] {len(texts)} calibration rows; one forward pass measures FFN and attention "
            f"together ...")
        H_list, ffn_sq, attn_sq, ffn_cnt, attn_cnt = collect_stats(
            model, texts, tok, a.max_len, a.max_tokens, a.device, n_layers, old_i, attn_dim,
            need_H=(do_ffn and a.method == "sparsegpt"), batch_size=max(1, a.batch_size))
        n_tok = ffn_cnt[0]
        log(f"[info] statistics done: {n_tok} tokens per layer "
            f"(intermediate_size={old_i}, ratio {n_tok / max(old_i, 1):.1f}x, "
            f"{attn_cnt[0]} attention tokens per layer)")
        if a.method == "sparsegpt" and n_tok < 4 * old_i:
            raise SystemExit(f"[FATAL] sparsegpt needs tokens >= {4 * old_i}, got {n_tok}")
        del model
        if str(a.device).startswith("cuda"):
            torch.cuda.empty_cache()

    # ---- apply both prunings layer by layer ----
    dev = (ffn_sq[0].device if ffn_sq is not None
           else (attn_sq[0].device if attn_sq is not None else torch.device("cpu")))
    kept_i_per_layer, kept_kv_per_layer = [], []
    for li in range(n_layers):
        mpre = f"model.layers.{li}.mlp."
        apre = f"model.layers.{li}.self_attn."

        if do_ffn:
            gate = sd[mpre + "gate_proj.weight"].to(dev)
            up = sd[mpre + "up_proj.weight"].to(dev)
            down = sd[mpre + "down_proj.weight"].to(dev)
            if a.method == "wanda":
                score = wanda_score(gate, up, down, ffn_sq[li], ffn_cnt[li])
                idx = torch.sort(torch.topk(score, keep_i, largest=True).indices).values
                down_new = down.index_select(1, idx)
            else:
                _, idx, down_new = sparsegpt_score_and_update(
                    gate, up, down, H_list[li], ffn_cnt[li], keep_i)
            sd[mpre + "gate_proj.weight"] = gate.index_select(0, idx).contiguous().cpu()
            sd[mpre + "up_proj.weight"] = up.index_select(0, idx).contiguous().cpu()
            sd[mpre + "down_proj.weight"] = down_new.contiguous().cpu()
            kept_i_per_layer.append([int(x) for x in idx.tolist()[:16]])  # sample only, for debugging
            if H_list is not None:
                H_list[li] = None
            ffn_sq[li] = None

        if do_head:
            score = group_scores(
                sd, li, n_q, n_kv, head_dim, groups,
                sumsq=attn_sq[li] if a.head_criterion == "wanda" else None,
                count=attn_cnt[li])
            kv_idx, rows_q, rows_k = pick_groups(score, keep_kv, groups, head_dim)
            sd[apre + "q_proj.weight"] = sd[apre + "q_proj.weight"].index_select(0, rows_q).contiguous()
            sd[apre + "k_proj.weight"] = sd[apre + "k_proj.weight"].index_select(0, rows_k).contiguous()
            sd[apre + "v_proj.weight"] = sd[apre + "v_proj.weight"].index_select(0, rows_k).contiguous()
            sd[apre + "o_proj.weight"] = sd[apre + "o_proj.weight"].index_select(1, rows_q).contiguous()
            kept_kv_per_layer.append([int(x) for x in kv_idx.tolist()])
            if attn_sq is not None:
                attn_sq[li] = None

        if (li + 1) % 7 == 0 or li == n_layers - 1:
            log(f"[info] processed {li + 1}/{n_layers} layers"
                + (f"  last kept KV groups={kept_kv_per_layer[-1]}" if do_head else ""))

    # ---- rewrite config and save ----
    cfg["intermediate_size"] = keep_i
    cfg["num_attention_heads"] = keep_q
    cfg["num_key_value_heads"] = keep_kv
    dst.mkdir(parents=True)
    (dst / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False))

    target_dtype = getattr(torch, a.dtype)
    sd = {k: (v.to(target_dtype) if v.is_floating_point() else v) for k, v in sd.items()}
    save_file(sd, str(dst / "model.safetensors"), metadata={"format": "pt"})

    for f in src.iterdir():
        if not f.is_file():
            continue
        if f.name == "config.json" or f.name.endswith(".safetensors") \
                or f.name.endswith(".safetensors.index.json"):
            continue
        shutil.copy2(f, dst / f.name)

    params_after = sum(v.numel() for v in sd.values())
    summary = {
        "source_model": str(src),
        "one_shot": True,
        "ffn": {"method": a.method, "intermediate_before": old_i, "intermediate_after": keep_i,
                "kept_indices_head16": kept_i_per_layer},
        "heads": {"criterion": a.head_criterion, "q_before": n_q, "q_after": keep_q,
                  "kv_before": n_kv, "kv_after": keep_kv, "gqa_groups": groups,
                  "head_dim": head_dim, "kept_kv_groups_per_layer": kept_kv_per_layer},
        "num_layers": n_layers,
        "calib_samples": len(texts),
        "calib_tokens_ffn": int(ffn_cnt[0]),
        "calib_tokens_attn": int(attn_cnt[0]),
        "params_before": params_before,
        "params_after": params_after,
    }
    (dst / "prune_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    log(f"[done] -> {dst}")
    log(f"[done] parameters {params_before / 1e6:.1f}M -> {params_after / 1e6:.1f}M  "
        f"(I {old_i}->{keep_i}, q {n_q}->{keep_q}, kv {n_kv}->{keep_kv})")

    # ---- self-check ----
    if a.verify:
        from transformers import AutoModelForCausalLM
        log("[verify] reloading the pruned model and running a forward pass ...")
        m = AutoModelForCausalLM.from_pretrained(str(dst), local_files_only=True,
                                                 **DTYPE_KW)
        m.eval()
        ids = torch.randint(0, int(cfg["vocab_size"]), (2, 16))
        with torch.no_grad():
            out = m(input_ids=ids, attention_mask=torch.ones_like(ids))
        assert out.logits.shape == (2, 16, int(cfg["vocab_size"])), out.logits.shape
        assert bool(torch.isfinite(out.logits).all()), "NaN/Inf in the forward pass"
        assert m.config.intermediate_size == keep_i
        assert m.config.num_attention_heads == keep_q
        assert m.config.num_key_value_heads == keep_kv
        assert m.model.layers[0].mlp.gate_proj.weight.shape[0] == keep_i
        assert m.model.layers[0].self_attn.q_proj.weight.shape[0] == keep_q * head_dim
        log(f"[verify] OK  logits={tuple(out.logits.shape)}  finite  "
            f"inter={m.config.intermediate_size}  heads={keep_q}/{keep_kv}")
        del m


if __name__ == "__main__":
    main()
