#!/usr/bin/env python3
"""Structured pruning of `intermediate_size` (stage one: no calibration data required).

Follows the WANDA / SparseGPT reference implementations, but drops the hard dependency on
`importance.pt`: the default criterion is a weight norm, so the whole thing runs on CPU and
the pipeline can be validated end-to-end and benchmarked immediately after slicing.

When activation-based importance from training data is wanted, pass
`--importance <file>` (a `[L, I]` or `[I]` tensor) and the script switches criteria with the
rest of the flow unchanged.

SwiGLU structural constraint:
    y = down( silu(gate(x)) * up(x) )
Neuron `i` is row `i` of gate, row `i` of up, and column `i` of down; the three must be kept
or dropped together.

Usage:
    python -m yuanbao_reranker.prune.ffn --model_dir <src> --output_dir <dst> --target_inter 2048
    python -m yuanbao_reranker.prune.ffn --model_dir ... --output_dir ... --target_inter 2048 \
        --importance importance.pt          # use activation importance
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def log(msg: str) -> None:
    print(msg, flush=True)


def weight_norm_score(gate: torch.Tensor, up: torch.Tensor, down: torch.Tensor) -> torch.Tensor:
    """Weight-norm importance of neuron i = ‖gate_i‖ · ‖up_i‖ · ‖down[:,i]‖.

    In SwiGLU the three matrices are in series (gate/up produce the activation, down projects
    back to hidden width), so the product penalises neurons that are small in all three and is
    steadier than looking at any single matrix.
    """
    return gate.float().norm(dim=1) * up.float().norm(dim=1) * down.float().norm(dim=0)


def pick_indices(score: torch.Tensor, keep: int) -> torch.Tensor:
    """Take the `keep` highest-scoring indices, kept ascending so channel order stays stable."""
    if keep >= score.numel():
        return torch.arange(score.numel())
    top = torch.topk(score, keep, largest=True).indices
    return torch.sort(top).values


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model_dir", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--target_inter", type=int, required=True,
                   help="target intermediate_size (a multiple of 8 is recommended)")
    p.add_argument("--importance", default=None,
                   help="optional activation-importance file ([L,I] or [I] tensor); if given "
                        "it takes precedence")
    p.add_argument("--criterion", default="weight_norm", choices=["weight_norm", "importance"],
                   help="weight norm when --importance is absent; activation importance "
                        "when it is given")
    p.add_argument("--dtype", default="bfloat16")
    a = p.parse_args()

    src = Path(a.model_dir)
    dst = Path(a.output_dir)
    if dst.exists():
        raise SystemExit(f"[error] output directory already exists: {dst}")
    dst.mkdir(parents=True)

    cfg = json.loads((src / "config.json").read_text())
    n_layers = int(cfg["num_hidden_layers"])
    old_inter = int(cfg["intermediate_size"])
    keep = int(a.target_inter)
    if not 0 < keep <= old_inter:
        raise SystemExit(f"[error] target_inter={keep} is not within (0, {old_inter}]")
    if keep % 8 != 0:
        log(f"[warn] target_inter={keep} is not a multiple of 8; correctness is unaffected "
            f"but kernel efficiency may suffer")

    log(f"[info] {src.name}: L={n_layers}  I: {old_inter} -> {keep}   ({(keep/old_inter):.1%})")

    # ---- load weights ----
    shard_files = sorted(src.glob("model*.safetensors"))
    if not shard_files:
        raise SystemExit(f"[error] no safetensors found: {src}")
    sd = {}
    for f in shard_files:
        sd.update(load_file(str(f)))
    log(f"[info] loaded {len(shard_files)} shards, {len(sd)} tensors in total")

    # ---- optional activation importance ----
    imp = None
    if a.importance:
        imp = torch.load(a.importance, map_location="cpu")
        log(f"[info] using activation importance: {a.importance}  shape={tuple(imp.shape)}")
        if imp.ndim == 1:
            imp = imp.unsqueeze(0).expand(n_layers, -1)
        if imp.shape != (n_layers, old_inter):
            raise SystemExit(f"[error] importance shape {tuple(imp.shape)} != ({n_layers}, {old_inter})")

    kept_per_layer = []
    for li in range(n_layers):
        pre = f"model.layers.{li}.mlp."
        gate = sd[pre + "gate_proj.weight"]
        up = sd[pre + "up_proj.weight"]
        down = sd[pre + "down_proj.weight"]

        if imp is not None:
            score = imp[li].float()
        else:
            score = weight_norm_score(gate, up, down)

        idx = pick_indices(score, keep)

        sd[pre + "gate_proj.weight"] = gate.index_select(0, idx).contiguous()
        sd[pre + "up_proj.weight"] = up.index_select(0, idx).contiguous()
        sd[pre + "down_proj.weight"] = down.index_select(1, idx).contiguous()
        kept_per_layer.append(len(idx))

    # ---- rewrite config ----
    cfg["intermediate_size"] = keep
    (dst / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False))

    # ---- save weights (cast back to the target dtype) ----
    target_dtype = getattr(torch, a.dtype)
    sd = {k: (v.to(target_dtype) if v.is_floating_point() else v) for k, v in sd.items()}
    save_file(sd, str(dst / "model.safetensors"), metadata={"format": "pt"})

    # ---- copy the remaining files (tokenizer / generation_config and so on) ----
    for f in src.iterdir():
        if f.name.startswith("model") and f.suffix == ".safetensors":
            continue
        if f.name == "config.json":
            continue
        if f.is_file():
            shutil.copy2(f, dst / f.name)

    summary = {
        "source_model": str(src),
        "target_intermediate_size": keep,
        "original_intermediate_size": old_inter,
        "num_layers": n_layers,
        "criterion": "importance" if imp is not None else a.criterion,
        "kept_per_layer": kept_per_layer,
        "params_after": sum(v.numel() for v in sd.values()),
    }
    (dst / "prune_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    log(f"[done] pruning complete -> {dst}")
    log(f"[done] parameters {summary['params_after']/1e6:.1f}M  "
        f"(I: {old_inter} -> {keep}, {keep/old_inter:.1%})")
    log("[next] python -m yuanbao_reranker.prune.verify "
        "--model_dir <src> --pruned_dir <dst>")


if __name__ == "__main__":
    main()
