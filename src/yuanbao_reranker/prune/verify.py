#!/usr/bin/env python3
"""Post-pruning self-check: structure, parameter count, and whether the model still runs.

This is not a full benchmark (that needs vLLM and costs real time). It only runs checks that
quickly answer "was the slice correct?":
  1. config and weight shapes are self-consistent (the I dimension of gate/up/down matches
     the target in every layer)
  2. parameter count comparison
  3. a forward pass on random input, confirming the output shape and the absence of NaN
  4. (optional) a logits comparison against the source model on the same input, giving a rough
     measure of output drift

Usage:
    python -m yuanbao_reranker.prune.verify --model_dir <src> --pruned_dir <dst>
    python -m yuanbao_reranker.prune.verify --pruned_dir <dst> --compare_loss
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .._compat import _dtype_kwargs

DTYPE_KW = _dtype_kwargs(torch.float32)
from safetensors.torch import load_file


def log(m: str) -> None:
    print(m, flush=True)


def require(ok: bool, msg: str) -> None:
    if not ok:
        raise SystemExit(f"[FAIL] {msg}")


def load_sd(d: Path):
    sd = {}
    for f in sorted(d.glob("model*.safetensors")):
        sd.update(load_file(str(f)))
    return sd


def check_shapes(sd, n_layers: int, target_i: int, hidden: int) -> None:
    for li in range(n_layers):
        pre = f"model.layers.{li}.mlp."
        g = sd[pre + "gate_proj.weight"]
        u = sd[pre + "up_proj.weight"]
        d = sd[pre + "down_proj.weight"]
        require(g.shape == (target_i, hidden),
                f"L{li} gate shape {tuple(g.shape)} != ({target_i}, {hidden})")
        require(u.shape == (target_i, hidden),
                f"L{li} up shape {tuple(u.shape)} != ({target_i}, {hidden})")
        require(d.shape == (hidden, target_i),
                f"L{li} down shape {tuple(d.shape)} != ({hidden}, {target_i})")
    log(f"[ok] MLP shapes consistent across {n_layers} layers, intermediate_size={target_i}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model_dir", default=None,
                   help="source model, used to compare parameter count and outputs")
    p.add_argument("--pruned_dir", required=True)
    p.add_argument("--compare_loss", action="store_true",
                   help="compare outputs against the source model on random input "
                        "(works on GPU or CPU)")
    a = p.parse_args()

    dst = Path(a.pruned_dir)
    cfg = json.loads((dst / "config.json").read_text())
    n_layers = int(cfg["num_hidden_layers"])
    target_i = int(cfg["intermediate_size"])
    hidden = int(cfg["hidden_size"])

    sd = load_sd(dst)
    check_shapes(sd, n_layers, target_i, hidden)

    n_after = sum(v.numel() for v in sd.values())
    log(f"[ok] pruned parameter count {n_after/1e6:.1f}M")
    if a.model_dir:
        src = Path(a.model_dir)
        s_cfg = json.loads((src / "config.json").read_text())
        n_before = sum(v.numel() for v in load_sd(src).values())
        log(f"[ok] source model I={s_cfg['intermediate_size']}  parameters {n_before/1e6:.1f}M  "
            f"saved {(n_before-n_after)/1e6:.1f}M ({(1-n_after/n_before):.1%})")

    # ---- forward smoke test ----
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except Exception as e:
        log(f"[warn] cannot import transformers, skipping the forward check: {e}")
        return

    tok = AutoTokenizer.from_pretrained(str(dst), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(str(dst), local_files_only=True, **DTYPE_KW)
    model.eval()
    ids = tok("hello world", return_tensors="pt")
    with torch.no_grad():
        out = model(**ids)
    lg = out.logits
    require(lg.shape[0] == 1 and lg.shape[2] == int(cfg["vocab_size"]),
            f"unexpected logits shape {tuple(lg.shape)}")
    require(bool(torch.isfinite(lg).all()), "logits contain NaN/Inf")
    log(f"[ok] forward pass clean, logits {tuple(lg.shape)}, no NaN")

    if a.compare_loss and a.model_dir:
        m0 = AutoModelForCausalLM.from_pretrained(str(a.model_dir), local_files_only=True,
                                                  **DTYPE_KW)
        m0.eval()
        with torch.no_grad():
            o0 = m0(**ids)
        diff = (lg.float() - o0.logits.float()).abs().mean().item()
        rel = diff / (o0.logits.float().abs().mean().item() + 1e-9)
        log(f"[info] mean absolute logits difference vs source = {diff:.4f}  relative = {rel:.2%}")
        log("[info] treat this number as a reference only: pruning always changes the output, "
            "and whether it is acceptable has to be judged on a real benchmark")


if __name__ == "__main__":
    main()
