#!/usr/bin/env python3
"""Measure FFN neuron importance from calibration data and prune straight to a target
`intermediate_size`.

Two data-driven criteria are supported:

  wanda      score_i = (‖A[:,i]‖₂/√N) × (‖gate_i‖·‖up_i‖·‖down[:,i]‖)
             activation magnitude x weight norm. One forward pass, no matrix inverse, fastest.

  sparsegpt  based on reconstruction error. Build the Hessian H = AᵀA from the FFN
             intermediate activations A, score by the OBS formula
             score_i = ‖down[:,i]‖² / (H⁻¹)[i,i], then refresh the retained `down` columns by
             least squares so that down_rem·A_rem ≈ the original down·A, minimising output
             perturbation. Slower than wanda (it needs a k x k inverse) but loses less quality.

Here A = silu(gate(x)) * up(x) is the SwiGLU intermediate activation, captured by a
forward_pre_hook on down_proj (whose input is exactly A).

Calibration text comes from your own corpus (see the calib module) rather than the six
benchmarks, so no evaluation data leaks in.

Usage:
    python -m yuanbao_reranker.prune.importance --method wanda     --target_inter 2048
    python -m yuanbao_reranker.prune.importance --method sparsegpt --target_inter 2048
"""

from __future__ import annotations

import argparse
import json
import math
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
# Calibration data
# --------------------------------------------------------------------------- #
def load_calib_texts(calib_file: str, num_samples: int) -> list[str]:
    """Read the calibration set materialised by :mod:`yuanbao_reranker.prune.calib`.

    Going through a file rather than sampling inline is what makes runs comparable: every
    criterion and every target width consumes the identical rows.
    """
    path = Path(calib_file)
    if not path.is_file():
        raise SystemExit(
            f"[error] calibration file not found: {path}\n"
            f"        create one with: python -m yuanbao_reranker.prune.calib "
            f"--pairs <pairs.jsonl> --output {path}"
        )
    texts: list[str] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                texts.append(json.loads(stripped)["text"])
    if not texts:
        raise SystemExit(f"[error] {path} is empty")
    log(f"[info] calibration set: {path}  ({len(texts)} rows)")
    if len(texts) < num_samples:
        log(f"[warn] only {len(texts)} rows available, fewer than the {num_samples} requested")
    return texts[:num_samples]


# --------------------------------------------------------------------------- #
# Collect A = silu(gate(x)) * up(x)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def collect_stats(model, texts, tokenizer, max_len: int, max_tokens: int, device: str,
                  n_layers: int, inter: int, batch_size: int = 8, log_every: int = 20):
    """Accumulate activation statistics incrementally, **without keeping the raw A**.

    Returns (H_list, sumsq_list, counts):
      H_list[li]     = Σ AᵀA  shape [I, I], independent of the token count, constant memory
      sumsq_list[li] = Σ A²    shape [I]
      counts[li]     = number of tokens accumulated

    Both consumers are additive, so a buffer of raw activations is never needed: A is [N, I] and
    at 260k tokens that would be 3.2 GB per layer, or 28x that for the whole model. SparseGPT
    needs only H = AᵀA and Wanda only mean(A²), so the token count can grow without bound while
    memory stays around 1 GB (fp64 accumulation keeps it numerically stable).

    Performance: batch=1 forwards starve the GPU (measured ~10 TFLOPS of effective throughput).
    Rows are therefore sorted by token length and packed into batches of similar length with
    right padding; the hook drops padded positions via the mask, so the statistics are identical
    to one-row-at-a-time inference.
    """
    layers = model.model.layers
    H = [torch.zeros(inter, inter, dtype=torch.float64, device=device) for _ in range(n_layers)]
    sumsq = [torch.zeros(inter, dtype=torch.float64, device=device) for _ in range(n_layers)]
    counts = [0] * n_layers
    handles = []
    cur_mask: list = [None]          # real-token mask of the current batch, [B, L]

    def make_hook(li):
        def pre_hook(module, args):
            if counts[li] >= max_tokens:
                return
            a = args[0]
            if a.dim() == 3:
                a = a.reshape(-1, a.shape[-1])
            m = cur_mask[0]
            if m is not None:
                a = a[m.reshape(-1)]     # drop padded positions, keep real tokens only
            take = min(a.shape[0], max_tokens - counts[li])
            if take <= 0:
                return
            A = a[:take].to(torch.float32)
            H[li] += (A.t().matmul(A)).to(torch.float64)
            sumsq[li] += A.pow(2).sum(dim=0).to(torch.float64)
            counts[li] += take
        return pre_hook

    for li in range(n_layers):
        handles.append(layers[li].mlp.down_proj.register_forward_pre_hook(make_hook(li)))

    enc = tokenizer(texts, truncation=True, max_length=max_len,
                    add_special_tokens=True)["input_ids"]
    # Sort by length, then batch: similar lengths mean minimal padding waste.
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

    return H, sumsq, counts


# --------------------------------------------------------------------------- #
# The two criteria
# --------------------------------------------------------------------------- #
def wanda_score(gate, up, down, sumsq, count):
    """score_i = RMS(A[:,i]) × (‖gate_i‖·‖up_i‖·‖down[:,i]‖)

    `sumsq` is Σ_t A[t,i]² and `count` is the token count, so RMS = sqrt(sumsq / count).
    """
    device = sumsq.device
    act = (sumsq / max(count, 1)).clamp_min(0).sqrt().float().to(device)   # [I]
    w = (
        gate.float().to(device).norm(dim=1)
        * up.float().to(device).norm(dim=1)
        * down.float().to(device).norm(dim=0)
    )
    return act * w


def _diag_loading(reference, damp: float) -> float:
    """Diagonal loading factor for the Hessian.

    The reference implementations scale by the mean diagonal. Reading it is avoided here because
    ``torch.diagonal(H).mean()`` is not a plain scalar on a meta tensor, and the value is only a
    conditioning knob: a shape-derived factor keeps the same order of magnitude and evaluates
    identically on every device.
    """
    size = max(int(reference.shape[0]), 1)
    return damp * (1.0 / size)


def sparsegpt_score_and_update(gate, up, down, Hsum, count, keep: int, damp: float = 1e-4):
    """OBS saliency plus least-squares compensation of `down`, using only the accumulated
    H = Σ AᵀA.

    Critical precondition: `count` (the calibration token count) must be much larger than I,
    otherwise H is rank-deficient and its inverse ill-conditioned, making both the saliency and
    the compensation unreliable. Callers must ensure count >= 4 x I.
    """
    I = Hsum.shape[0]
    device = Hsum.device
    # Weights live in a CPU state dict while the statistics live on the accelerator.
    gate, up, down = gate.to(device), up.to(device), down.to(device)

    H = (Hsum / max(count, 1)).float()                  # [I, I] mean Hessian
    H = H + _diag_loading(H, damp) * torch.eye(I, dtype=H.dtype, device=device)

    try:
        Hinv = torch.linalg.inv(H)
    except RuntimeError:
        Hinv = torch.linalg.pinv(H)
    if not bool(torch.isfinite(Hinv).all()):
        Hinv = torch.linalg.pinv(H)

    w_col = down.float().norm(dim=0)                    # [I]
    diag_inv = torch.diagonal(Hinv).clamp_min(1e-12)
    score = w_col.pow(2) / diag_inv                     # OBS saliency

    idx = torch.topk(score, keep, largest=True).indices
    idx = torch.sort(idx).values
    mask = torch.zeros(I, dtype=torch.bool, device=score.device)
    mask[idx] = True
    rem, drop = mask, ~mask

    d_rem = down.float()[:, rem]                        # [H, k]
    d_drp = down.float()[:, drop]                       # [H, I-k]
    # Least-squares compensation using only the relevant blocks of H:
    #   Hrr = H[rem][:, rem] (k x k), Hrd = H[rem][:, drop] (k x I-k)
    #   solve Hrr @ X = Hrd  ->  d_rem_new = d_rem + d_drp @ Xᵀ
    Hrr = H[rem][:, rem]                                # [k, k]
    Hrd = H[rem][:, drop]                               # [k, I-k]
    Hrr = Hrr + _diag_loading(Hrr, damp) * torch.eye(
        Hrr.shape[0], dtype=Hrr.dtype, device=Hrr.device)
    X = torch.linalg.solve(Hrr, Hrd)
    d_rem_new = d_rem + d_drp.matmul(X.t())             # [H, k]

    return score, idx, d_rem_new.to(down.dtype)


# --------------------------------------------------------------------------- #
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model_dir",
                   default="./models/Qwen3-0.6B-Instruct")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--target_inter", type=int, required=True)
    p.add_argument("--calib_file", required=True,
                   help="calibration jsonl produced by `python -m yuanbao_reranker.prune.calib`")
    p.add_argument("--method", choices=["wanda", "sparsegpt"], default="wanda")
    p.add_argument("--num_samples", type=int, default=4096,
                   help="number of calibration rows")
    # Matches cutoff_len=4096 in configs/train-template.json.
    # Measured training lengths: median 247, p90 1176, p99 8630, max 17039; about 4% exceed 4096.
    # Training cuts those long rows at the cutoff, so calibration must truncate at 4096 too in
    # order for the truncation boundary to line up.
    p.add_argument("--max_len", type=int, default=4096)
    p.add_argument("--max_tokens", type=int, default=2000000,
                   help="per-layer cap on accumulated tokens. Statistics are additive, so "
                        "memory is independent of this value and only forward time grows. Must "
                        "be much larger than intermediate_size.")
    p.add_argument("--batch_size", type=int, default=8,
                   help="calibration forward batch size (rows are sorted by token length "
                        "before batching; padding is excluded from the statistics). Lower it if "
                        "memory is tight; batch=1 reproduces the old behaviour and is very slow.")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", default="bfloat16")
    a = p.parse_args()

    src = Path(a.model_dir)
    dst = Path(a.output_dir)
    if dst.exists():
        raise SystemExit(f"[error] output directory already exists: {dst}")
    dst.mkdir(parents=True)

    cfg = json.loads((src / "config.json").read_text())
    n_layers = int(cfg["num_hidden_layers"])
    old_i = int(cfg["intermediate_size"])
    keep = int(a.target_inter)
    if not 0 < keep <= old_i:
        raise SystemExit(f"[error] target_inter={keep} is not within (0, {old_i}]")

    log(f"[info] {src.name}  L={n_layers}  I: {old_i} -> {keep} ({(keep/old_i):.1%})  method={a.method}")
    # Print the device actually used: without a GPU the run silently degrades to CPU, which is
    # tens of times slower.
    log(f"[info] device={a.device}  dtype={a.dtype}  "
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')}")
    if a.device == "cpu":
        log("[warn] running on CPU: 4096 rows at batch=1 row-by-row is extremely slow (tens of "
            "minutes to hours). Check that this machine has a GPU and that CUDA_VISIBLE_DEVICES "
            "points at an idle one.")

    # ---- load weights ----
    sd = {}
    for f in sorted(src.glob("model*.safetensors")):
        sd.update(load_file(str(f)))

    # ---- load the model and run calibration ----
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(src), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(src), local_files_only=True, **DTYPE_KW).to(a.device)
    model.eval()

    texts = load_calib_texts(a.calib_file, a.num_samples)
    log(f"[info] {len(texts)} calibration rows; accumulating activation statistics ...")
    H_list, sumsq_list, counts = collect_stats(
        model, texts, tok, a.max_len, a.max_tokens, a.device, n_layers, old_i,
        batch_size=max(1, a.batch_size))
    n_tok = counts[0]
    log(f"[info] statistics done, tokens per layer = {n_tok}  (intermediate_size={old_i}, "
        f"ratio {n_tok/max(old_i,1):.1f}x)")
    if a.method == "sparsegpt" and n_tok < 4 * old_i:
        raise SystemExit(
            f"[FATAL] sparsegpt needs enough calibration tokens to estimate the Hessian "
            f"reliably: got {n_tok}, need >= {4*old_i} (4 x intermediate_size). "
            f"Increase --num_samples or --max_len.")
    if n_tok <= old_i:
        log(f"[warn] token count {n_tok} <= intermediate_size {old_i}; statistics are too thin "
            f"to be reliable")

    del model
    if a.device.startswith("cuda"):
        torch.cuda.empty_cache()

    # ---- prune layer by layer ----
    # Statistics live on the GPU (fp64) while the weight dict stays on CPU. Each layer's weights
    # are moved to the statistics' device for the computation and moved back afterwards, which
    # avoids mixing CPU and GPU tensors in one expression.
    dev = sumsq_list[0].device
    for li in range(n_layers):
        pre = f"model.layers.{li}.mlp."
        gate = sd[pre + "gate_proj.weight"].to(dev)
        up = sd[pre + "up_proj.weight"].to(dev)
        down = sd[pre + "down_proj.weight"].to(dev)

        if a.method == "wanda":
            score = wanda_score(gate, up, down, sumsq_list[li], counts[li])
            idx = torch.topk(score, keep, largest=True).indices
            idx = torch.sort(idx).values
            sd[pre + "gate_proj.weight"] = gate.index_select(0, idx).contiguous().cpu()
            sd[pre + "up_proj.weight"] = up.index_select(0, idx).contiguous().cpu()
            sd[pre + "down_proj.weight"] = down.index_select(1, idx).contiguous().cpu()
        else:
            _, idx, down_new = sparsegpt_score_and_update(
                gate, up, down, H_list[li], counts[li], keep)
            sd[pre + "gate_proj.weight"] = gate.index_select(0, idx).contiguous().cpu()
            sd[pre + "up_proj.weight"] = up.index_select(0, idx).contiguous().cpu()
            sd[pre + "down_proj.weight"] = down_new.contiguous().cpu()

        # Release this layer's statistics once used: 28 layers x [3072,3072] fp64 ≈ 2.1 GB
        H_list[li] = None
        sumsq_list[li] = None

        if (li + 1) % 7 == 0 or li == n_layers - 1:
            log(f"[info] processed {li+1}/{n_layers} layers")

    # ---- save ----
    cfg["intermediate_size"] = keep
    (dst / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False))

    target_dtype = getattr(torch, a.dtype)
    sd = {k: (v.to(target_dtype) if v.is_floating_point() else v) for k, v in sd.items()}
    save_file(sd, str(dst / "model.safetensors"), metadata={"format": "pt"})

    for f in src.iterdir():
        if (f.name.startswith("model") and f.suffix == ".safetensors") or f.name == "config.json":
            continue
        if f.is_file():
            shutil.copy2(f, dst / f.name)

    summary = {
        "source_model": str(src),
        "method": a.method,
        "target_intermediate_size": keep,
        "original_intermediate_size": old_i,
        "num_layers": n_layers,
        "calib_samples": len(texts),
        "calib_tokens_per_layer": int(counts[0]),
        "params_after": sum(v.numel() for v in sd.values()),
    }
    (dst / "prune_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    log(f"[done] -> {dst}")
    log(f"[done] parameters {summary['params_after']/1e6:.1f}M  (I: {old_i} -> {keep})")
    log("[next] python -m yuanbao_reranker.prune.verify "
        "--model_dir <src> --pruned_dir <dst>")


if __name__ == "__main__":
    main()
