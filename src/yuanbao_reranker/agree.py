#!/usr/bin/env python
"""Scoring consistency across several rerankers on the same real pairs (is the checkpoint broken?).

  python -m yuanbao_reranker.agree --models name=path,name=path --gpus 0,1 --out agree.npz
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

try:                                  # imported as a package (preferred)
    from .latency import RerankModel, load_bank
except ImportError:                   # executed directly as a script
    from latency import RerankModel, load_bank


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True, help="name=path,name=path")
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--dataset", default="MTEB-R/FiQA2018")
    ap.add_argument("--num-queries", type=int, default=10)
    ap.add_argument("--num-cands", type=int, default=100)
    ap.add_argument("--cand-batch", type=int, default=16)
    ap.add_argument("--template", default="v1", choices=["v1", "qwen3"],
                    help="prompt layout; must match the checkpoints being compared")
    ap.add_argument("--out", default="agree.npz")
    a = ap.parse_args()

    specs = [m.split("=", 1) for m in a.models.split(",")]
    gpus = [int(g) for g in a.gpus.split(",")]
    instr, items, _ = load_bank(a.dataset, a.num_queries, a.num_cands, 0)

    results = {}
    for i, (name, path) in enumerate(specs):
        dev = f"cuda:{gpus[i % len(gpus)]}"
        m = RerankModel(path, "bf16", "sdpa", dev, 8192, template=a.template)
        out = []
        with torch.inference_mode():
            for q, docs in items:
                seqs = [m.encode_pair(q, d, instr) for d in docs]
                buf = []
                for s in range(0, len(seqs), a.cand_batch):
                    sc, _, _ = m.run(seqs[s:s + a.cand_batch])
                    buf.append(sc)
                out.append(torch.cat(buf).float().cpu().numpy())
        results[name] = np.stack(out)
        v = results[name]
        print(f"[{name}] shape={v.shape} mean={v.mean():.4f} min={v.min():.4f} "
              f"max={v.max():.4f} finite={np.isfinite(v).all()}", flush=True)
        del m
        torch.cuda.empty_cache()

    names = [n for n, _ in specs]
    base = results[names[0]].ravel()
    print(f"\n{'model':10s} {'Pearson':>8s} {'Spearman':>9s} {'top1-agree':>10s}")
    for n in names:
        x = results[n].ravel()
        r = float(np.corrcoef(base, x)[0, 1])
        rho = float(np.corrcoef(np.argsort(np.argsort(base)),
                                np.argsort(np.argsort(x)))[0, 1])
        agree = int(sum(int(results[names[0]][i].argmax() == results[n][i].argmax())
                        for i in range(results[n].shape[0])))
        print(f"{n:10s} {r:8.4f} {rho:9.4f} {agree:5d}/{results[n].shape[0]}")

    np.savez(a.out, **results)
    print(f"[npz] {Path(a.out).resolve()}")


if __name__ == "__main__":
    main()
