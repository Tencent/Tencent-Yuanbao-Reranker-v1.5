#!/usr/bin/env python
"""Reranker latency benchmark (vLLM preferred, transformers as a fallback).

Purpose: compare the original 0.6B (28 layers / inter 3072) against the jointly pruned target
(18 layers / inter 2560) in inference latency and throughput, verifying the real speedup that
pruning delivers.

Scoring matches training and evaluation: feed the prompt and read the last position,
    score = P(yes) / (P(yes) + P(no))
No classification head is substituted; the model's own yes/no token logprobs are used.

-- vLLM backend (recommended, needs a vllm environment) -----------------------
  python -m yuanbao_reranker.vllm_bench --backend vllm \
      --model ./models/Qwen3-Reranker-0.6B \
      --tag base28 --batch-sizes 1,8,32,64 --num-pairs 256

  python -m yuanbao_reranker.vllm_bench --backend vllm \
      --model ./models/qwen3-0.6b-i2560-l18 \
      --tag cut18 --batch-sizes 1,8,32,64 --num-pairs 256

-- transformers backend (runs without vllm, including on CPU-only hosts) ---------------
  python -m yuanbao_reranker.vllm_bench --backend hf --model <path> --tag base28

Output: p50/p95 per-request latency, RPS, pairs/s and tokens/s for every batch size, followed
by a summary table so two runs can be compared directly for speedup.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import string
import time
from typing import List, Sequence, Tuple

from ._compat import load_causal_lm
from .prompts import get_template

SYS_PROMPT = (
    'Judge whether the Document meets the requirements based on the Query and '
    'the Instruct provided. Note that the answer can only be "yes" or "no".'
)
DEFAULT_INSTRUCT = "Given a web search query, retrieve relevant passages that answer the query"


def build_prompt(tokenizer, query: str, doc: str, instruct: str) -> str:
    """Official Qwen3-Reranker template (identical to the evaluation side)."""
    user = f"<Instruct>: {instruct}\n<Query>: {query}\n<Document>: {doc}"
    msgs = [
        {"role": "system", "content": SYS_PROMPT},
        {"role": "user", "content": user},
    ]
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def synth_pairs(n: int, query_tokens: int, doc_tokens: int, seed: int = 0) -> List[Tuple[str, str]]:
    """Generate synthetic pairs of roughly the requested token counts, so the benchmark needs
    no external corpus."""
    rng = random.Random(seed)
    vocab = (string.ascii_lowercase + string.digits).split()
    filler = ("retrieval reranker latency benchmark passage relevance semantic matching "
              "evaluation metric throughput").split()
    out = []
    for _ in range(n):
        q = " ".join(rng.choices(filler, k=max(4, query_tokens // 2)))
        parts = []
        while len(parts) < doc_tokens:
            parts.append(" ".join(rng.choices(filler, k=6)))
            parts.append(" ".join(rng.choices(vocab, k=6)))
        out.append((q, " ".join(parts)))
    return out


def score_ids(tokenizer) -> Tuple[int, int]:
    """Return the single token id of yes / no (both are single tokens in Qwen)."""
    yes = tokenizer.encode("yes", add_special_tokens=False)
    no = tokenizer.encode("no", add_special_tokens=False)
    if len(yes) != 1 or len(no) != 1:
        raise RuntimeError(f"yes/no are not single tokens: yes={yes} no={no}")
    return yes[0], no[0]


# --------------------------- vLLM backend ---------------------------
def run_vllm(args, pairs: Sequence[Tuple[str, str]], tokenizer) -> List[dict]:
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=args.model,
        max_model_len=args.max_model_len,
        dtype=args.dtype,
        gpu_memory_utilization=args.gpu_mem_util,
        tensor_parallel_size=args.tp,
        trust_remote_code=True,
        disable_log_stats=True,
    )
    yes_id, no_id = score_ids(tokenizer)
    sp = SamplingParams(max_tokens=1, temperature=0.0, logprobs=args.logprobs)

    prompts = [build_prompt(tokenizer, q, d, args.instruct) for q, d in pairs]
    rows = []
    for bs in args.batch_sizes:
        batches = [prompts[i:i + bs] for i in range(0, len(prompts), bs)]
        for _ in range(args.warmup):
            llm.generate(batches[0], sp, use_tqdm=False)
        lat, scores = [], []
        t_all = time.perf_counter()
        for b in batches:
            t0 = time.perf_counter()
            outs = llm.generate(b, sp, use_tqdm=False)
            lat.append((time.perf_counter() - t0) * 1000.0)
            for o in outs:
                lp = o.outputs[0].logprobs[0] if o.outputs[0].logprobs else {}
                py = lp[yes_id].logprob if yes_id in lp else -20.0
                pn = lp[no_id].logprob if no_id in lp else -20.0
                scores.append(py - pn)
        wall = time.perf_counter() - t_all
        rows.append(summarize(args.tag, args.backend, bs, len(prompts), lat, wall, args))
    return rows


# -------------------------- transformers backend --------------------------
def run_hf(args, pairs: Sequence[Tuple[str, str]], tokenizer) -> List[dict]:
    import torch

    model = load_causal_lm(
        args.model, torch.bfloat16, attn=args.attn, device_map="cuda:0"
    ).eval()
    print(f"[hf] attn_implementation={model.config._attn_implementation} "
          f"params={sum(p.numel() for p in model.parameters())/1e6:.1f}M "
          f"layers={model.config.num_hidden_layers} inter={model.config.intermediate_size}")
    yes_id, no_id = score_ids(tokenizer)
    tok_side = "left"
    tokenizer.padding_side = tok_side
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    prompts = [build_prompt(tokenizer, q, d, args.instruct) for q, d in pairs]
    rows = []
    for bs in args.batch_sizes:
        batches = [prompts[i:i + bs] for i in range(0, len(prompts), bs)]
        with torch.inference_mode():
            for _ in range(args.warmup):
                enc = tokenizer(batches[0], return_tensors="pt", padding=True,
                                truncation=True, max_length=args.max_model_len).to("cuda:0")
                model(**enc)
            lat = []
            t_all = time.perf_counter()
            for b in batches:
                t0 = time.perf_counter()
                enc = tokenizer(b, return_tensors="pt", padding=True,
                                truncation=True, max_length=args.max_model_len).to("cuda:0")
                logits = model(**enc).logits[:, -1, :].float()
                py = logits[:, yes_id]
                pn = logits[:, no_id]
                _ = (py - pn).cpu()
                lat.append((time.perf_counter() - t0) * 1000.0)
            wall = time.perf_counter() - t_all
        rows.append(summarize(args.tag, args.backend, bs, len(prompts), lat, wall, args))
    return rows


def summarize(tag, backend, bs, n, lat_ms, wall_s, args) -> dict:
    lat_ms_sorted = sorted(lat_ms)
    p50 = statistics.median(lat_ms_sorted)
    p95 = lat_ms_sorted[min(len(lat_ms_sorted) - 1, int(0.95 * len(lat_ms_sorted)))]
    return {
        "tag": tag,
        "backend": backend,
        "batch_size": bs,
        "num_pairs": n,
        "wall_s": round(wall_s, 3),
        "batch_lat_p50_ms": round(p50, 2),
        "batch_lat_p95_ms": round(p95, 2),
        "per_pair_ms": round(p50 / bs, 2),
        "pairs_per_s": round(n / wall_s, 2),
        "rps_equiv": round((n / bs) / wall_s, 2),
        "model": os.path.basename(args.model.rstrip("/")),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", default="model")
    ap.add_argument("--tokenizer", default="",
                    help="tokenizer path; the chat_template inside a pruned model directory "
                         "may have been damaged by the pruning script, so pointing at the source "
                         "model's tokenizer is safer")
    ap.add_argument("--backend", choices=["vllm", "hf"], default="vllm")
    ap.add_argument("--batch-sizes", default="1,8,32,64")
    ap.add_argument("--num-pairs", type=int, default=256)
    ap.add_argument("--query-tokens", type=int, default=24)
    ap.add_argument("--doc-tokens", type=int, default=384)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-mem-util", type=float, default=0.85)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--logprobs", type=int, default=200,
                    help="number of top-k logprobs vLLM returns; must cover yes/no")
    ap.add_argument("--attn", default="", choices=["", "sdpa", "flash_attention_2", "eager"],
                    help="attention implementation for the HF backend; empty uses the "
                         "transformers default")
    ap.add_argument("--instruct", default=DEFAULT_INSTRUCT)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    args.batch_sizes = [int(x) for x in args.batch_sizes.split(",") if x.strip()]

    from transformers import AutoTokenizer
    tok_path = args.tokenizer or args.model
    tokenizer = AutoTokenizer.from_pretrained(tok_path, trust_remote_code=True)
    pairs = synth_pairs(args.num_pairs, args.query_tokens, args.doc_tokens)

    runner = run_vllm if args.backend == "vllm" else run_hf
    rows = runner(args, pairs, tokenizer)

    hdr = f"{'tag':10s} {'backend':7s} {'bs':>4s} {'p50/req(ms)':>12s} {'p95/req(ms)':>12s} {'pair(ms)':>9s} {'pairs/s':>9s}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(f"{r['tag'][:10]:10s} {r['backend']:7s} {r['batch_size']:4d} "
              f"{r['batch_lat_p50_ms']:12.1f} {r['batch_lat_p95_ms']:12.1f} "
              f"{r['per_pair_ms']:9.2f} {r['pairs_per_s']:9.2f}")
    if args.out:
        json.dump(rows, open(args.out, "w"), indent=2)
        print(f"\n[json] {args.out}")


if __name__ == "__main__":
    main()
