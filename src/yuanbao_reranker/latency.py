#!/usr/bin/env python
"""Deployment-side reranker latency benchmark on H20 (base vs pruned).

Two clocks
----------
Measured on this machine: HF eager's Python/launch overhead is the same order as GPU busy time
or larger (13 us per kernel launch, ~250 kernels per forward). Wrapping an eager loop in
perf_counter/events therefore measures the CPU main thread. So every configuration reports both:
  gpu_ms  : CUPTI kernel time (GPU busy) -> the real compute saved by the architecture change
  wall_ms : eager end-to-end (tokenize/forward/score/sort) -> real bare-HF serving latency

Three layers
------------
  L1 fixed : fixed-length forward, seq_len {512,2048,8192} x cand batch {1,8,16,32}
  L2 query : real Top-100 queries (eval-side candidate pool, exactly 100 candidates per query
             with their real ntok), cand batch {1,8,16,32}
  L3 conc  : continuous-batching service simulation, concurrency {1,2,4,8}

Both models share one scoring path, taken from :mod:`yuanbao_reranker.prompts`: logits at
the last position, score = softmax([no,yes])[yes], left padding, use_cache=False.

Usage
  python -m yuanbao_reranker.latency bench --model <path> --tag base28 --stages fixed,query,conc
  python -m yuanbao_reranker.latency report --runs <dir_base>,<dir_cut> --tags base28,cut18 --out cmp.md
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from ._compat import load_causal_lm
from .prompts import DEFAULT_INSTRUCT, get_template, yes_no_ids
# Root of the real Top-100 candidate pool: <root>/<dataset>/ must hold pairs.npz
# (keys, qi, di, ii), ntok.npy, docs.parquet(text), queries.parquet(text) and
# instr.parquet(text). Override with the EE_BANK_ROOT environment variable or --bank-root.
BANK_ROOT = Path(os.environ.get("EE_BANK_ROOT", "./pair_bank"))


def pct(xs, q):
    if not xs:
        return float("nan")
    s = sorted(xs)
    if len(s) == 1:
        return float(s[0])
    pos = (len(s) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return float(s[lo] + (s[hi] - s[lo]) * (pos - lo))


def stats(xs):
    return {"n": len(xs), "p50": pct(xs, .50), "p95": pct(xs, .95), "p99": pct(xs, .99)}


def gpu_query(fields):
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10)
        return [x.strip() for x in out.stdout.strip().splitlines() if x.strip()]
    except Exception:
        return []


def gpu_snapshot(idx):
    vals = gpu_query("index,clocks.sm,clocks.mem,power.draw,temperature.gpu")
    idxs = [int(v.split(",")[0]) for v in vals]
    if idx not in idxs:
        return {}
    p = vals[idxs.index(idx)].split(",")
    return {"clk_sm_mhz": int(p[1]), "clk_mem_mhz": int(p[2]),
            "power_w": float(p[3]), "temp_c": int(p[4])}


class GpuSampler(threading.Thread):
    def __init__(self, idx, interval=1.0):
        super().__init__(daemon=True)
        self.idx, self.interval, self.rows, self._stop = idx, interval, [], False

    def run(self):
        while not self._stop:
            v = gpu_query("index,utilization.gpu,memory.used,clocks.sm,clocks.mem,power.draw,temperature.gpu")
            if 0 <= self.idx < len(v):
                self.rows.append((time.time(), v[self.idx]))
            time.sleep(self.interval)

    def stop(self):
        self._stop = True

    def dump(self, path):
        with open(path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["ts", "index,util,mem_used,clk_sm,clk_mem,power,temp"])
            w.writerows(self.rows)


class RerankModel:
    def __init__(self, path, dtype, attn, device, max_len, template="v1"):
        import torch
        import torch.nn.functional as F
        from transformers import AutoTokenizer

        self.torch, self.F = torch, F
        self.device, self.max_len = device, max_len
        self.template = get_template(template)
        self.tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.pad_id = self.tok.pad_token_id
        # Prompt chrome with an empty query/document, used to build fixed-length synthetic rows.
        probe = self.template.build_prompt(DEFAULT_INSTRUCT, "", "")
        self.prefix_ids = self.tok.encode(probe, add_special_tokens=False)
        self.yes_id, self.no_id = yes_no_ids(self.tok)

        torch_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16,
                       "fp32": torch.float32}[dtype]
        self.model = load_causal_lm(path, torch_dtype, attn=attn).to(device).eval()

        cfg = self.model.config
        self.meta = {
            "model_path": path, "params": sum(p.numel() for p in self.model.parameters()),
            "num_layers": cfg.num_hidden_layers, "intermediate_size": cfg.intermediate_size,
            "hidden_size": cfg.hidden_size, "num_attention_heads": cfg.num_attention_heads,
            "num_key_value_heads": getattr(cfg, "num_key_value_heads", None),
            "head_dim": getattr(cfg, "head_dim", None), "vocab_size": cfg.vocab_size,
            "dtype": dtype, "attn_impl": getattr(cfg, "_attn_implementation", attn),
            "device": device, "max_len": max_len,
            "prefix_tokens": len(self.prefix_ids), "template": self.template.name,
        }
        print(f"[model] {json.dumps(self.meta, ensure_ascii=False)}", flush=True)

    def encode_pair(self, query, doc, instr):
        ids = self.tok(
            self.template.build_prompt(instr, query, doc), add_special_tokens=False
        )["input_ids"]
        return ids[: self.max_len]

    def fixed_ids(self, length, filler):
        """A synthetic row of exactly ``length`` tokens: prompt chrome then repeated filler."""
        body_len = length - len(self.prefix_ids)
        f = list(filler)
        if body_len <= 0:
            return self.prefix_ids[:length]
        return self.prefix_ids + (f * (body_len // len(f) + 1))[:body_len]

    def pad(self, seqs):
        torch = self.torch
        b, ln = len(seqs), max(len(s) for s in seqs)
        ids = torch.full((b, ln), self.pad_id, dtype=torch.long)
        mask = torch.zeros((b, ln), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, ln - len(s):] = torch.tensor(s, dtype=torch.long)
            mask[i, ln - len(s):] = 1
        return ids.to(self.device, non_blocking=True), mask.to(self.device, non_blocking=True)

    def run(self, seqs):
        torch = self.torch
        ids, mask = self.pad(seqs)
        logits = self.model(input_ids=ids, attention_mask=mask, use_cache=False).logits
        last = logits[:, -1, :]
        two = torch.stack([last[:, self.no_id], last[:, self.yes_id]], dim=1).float()
        return self.F.log_softmax(two, dim=1)[:, 1].exp(), int(mask.sum()), int(mask.numel())


def _self_device_us(e):
    for a in ("self_device_time_total", "self_cuda_time_total"):
        v = getattr(e, a, None)
        if v:
            return float(v)
    return 0.0


def profile_gpu_ms(fn, n):
    import torch
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
    evts = [(e.key, _self_device_us(e)) for e in prof.key_averages()]
    total = sum(v for _, v in evts)
    return total / max(1, n) / 1e3, len([1 for _, v in evts if v > 0])


def stage_fixed(m, args):
    import torch
    dev = int(m.device.split(":")[-1]) if ":" in m.device else 0
    filler = m.tok("The capital of China is Beijing and the Yangtze is its longest river. "
                   "Retrieval augmented generation reranks candidate passages. " * 60,
                   add_special_tokens=False)["input_ids"]
    rows = []
    for seq_len in args.seq_lens:
        ids = m.fixed_ids(seq_len, filler)
        for bs in args.batch_sizes:
            batch = [ids] * bs
            torch.cuda.reset_peak_memory_stats()
            try:
                with torch.inference_mode():
                    m.run(batch)
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                    for _ in range(3):
                        m.run(batch)
                    torch.cuda.synchronize()
                    est = (time.perf_counter() - t) / 3
                    # Large configurations (4B at 8192x32 takes >10 s per step) must not run the
                    # full warmup budget, or warmup alone would take hundreds of seconds.
                    n_warm = int(args.warmup_s / max(est, 1e-6))
                    n_warm = max(n_warm, 8 if est < 0.5 else 4 if est < 2.0 else 1)
                    n_warm = min(n_warm, args.max_iters)
                    for _ in range(n_warm):
                        m.run(batch)
                    torch.cuda.synchronize()

                    walls, round_p50, wall_all = [], [], 0.0
                    for _ in range(args.rounds):
                        t_r = time.perf_counter()
                        r = []
                        while len(r) < args.max_iters and (time.perf_counter() - t_r) < args.measure_s:
                            t0 = time.perf_counter()
                            m.run(batch)
                            torch.cuda.synchronize()
                            r.append((time.perf_counter() - t0) * 1e3)
                        wall_all += time.perf_counter() - t_r
                        walls.extend(r)
                        if r:
                            round_p50.append(statistics.median(r))
                    n_prof = 5 if est < 0.5 else 3 if est < 2.0 else 1
                    gpu_ms, nk = profile_gpu_ms(lambda: m.run(batch), n_prof)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                rows.append({"stage": "fixed", "seq_len": seq_len, "batch": bs,
                             "iters": 0, "note": "OOM"})
                print(f"[L1] len={seq_len:5d} bs={bs:3d} skipped (OOM)", flush=True)
                continue
            st = stats(walls)
            row = {
                "stage": "fixed", "seq_len": seq_len, "batch": bs, "iters": st["n"],
                "warmup_iters": n_warm, "est_ms": round(est * 1e3, 2),
                "gpu_ms": round(gpu_ms, 3), "gpu_ms_per_doc": round(gpu_ms / bs, 4),
                "gpu_docs_per_s": round(bs * 1e3 / gpu_ms, 1) if gpu_ms else "",
                "gpu_tokens_per_s": round(bs * seq_len * 1e3 / gpu_ms, 0) if gpu_ms else "",
                "wall_p50_ms": round(st["p50"], 3), "wall_p95_ms": round(st["p95"], 3),
                "wall_p99_ms": round(st["p99"], 3),
                "wall_docs_per_s": round(bs * st["n"] / wall_all, 1) if wall_all else "",
                "wall_over_gpu": round(st["p50"] / gpu_ms, 2) if gpu_ms else "",
                "kernels": nk,
                "round_p50_spread_pct": round((max(round_p50) - min(round_p50))
                                              / statistics.median(round_p50) * 100, 2)
                if len(round_p50) > 1 and statistics.median(round_p50) else "",
                "peak_alloc_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 3),
                "peak_resv_gib": round(torch.cuda.max_memory_reserved() / 2 ** 30, 3),
            }
            row.update(gpu_snapshot(dev))
            rows.append(row)
            print(f"[L1] len={seq_len:5d} bs={bs:3d} gpu={gpu_ms:8.2f}ms "
                  f"wall_p50={st['p50']:8.2f}ms x{row['wall_over_gpu']} "
                  f"gpu_docs/s={row['gpu_docs_per_s']:8.1f} peak={row['peak_alloc_gib']:.2f}GiB "
                  f"warm={n_warm} n={st['n']}", flush=True)
    return rows


def load_bank(dataset, num_queries, num_cands, seed):
    import numpy as np
    import pyarrow.parquet as pq
    d = BANK_ROOT / dataset
    pairs = np.load(d / "pairs.npz")
    ntok = np.load(d / "ntok.npy")
    docs = pq.read_table(d / "docs.parquet").column("text").to_pylist()
    queries = pq.read_table(d / "queries.parquet").column("text").to_pylist()
    instr = pq.read_table(d / "instr.parquet").column("text")[0].as_py()
    by_q = {}
    for i, (qi, di) in enumerate(zip(pairs["qi"].tolist(), pairs["di"].tolist())):
        b = by_q.setdefault(qi, [])
        if len(b) < num_cands:
            b.append((di, int(ntok[i])))
    qids = sorted(by_q)
    pick = sorted(random.Random(seed).sample(qids, min(num_queries, len(qids))))
    return (instr, [(queries[qi], [docs[di] for di, _ in by_q[qi]]) for qi in pick],
            [t for qi in pick for _, t in by_q[qi]])


def stage_query(m, args):
    import torch
    dev = int(m.device.split(":")[-1]) if ":" in m.device else 0
    rows = []
    for dataset in args.datasets:
        instr, items, ntoks = load_bank(dataset, args.num_queries, args.num_cands, args.query_seed)
        print(f"[L2] {dataset}: q={len(items)} cands/q={len(items[0][1])} "
              f"prompt_ntok p50={pct(ntoks, .5):.0f} p95={pct(ntoks, .95):.0f} max={max(ntoks)}",
              flush=True)
        for cb in args.cand_batches:
            torch.cuda.reset_peak_memory_stats()
            rounds = args.query_rounds if cb in (8, 16) else max(1, args.query_rounds - 2)
            e2e, fwd, tok, srt, pads = [], [], [], [], []
            wall_all, q_done = 0.0, 0
            with torch.inference_mode():
                for q, docs in items[:2]:
                    for s in range(0, len(docs), cb):
                        m.run([m.encode_pair(q, d, instr) for d in docs[s:s + cb]])
                torch.cuda.synchronize()
                for _ in range(rounds):
                    for q, docs in items:
                        torch.cuda.synchronize()
                        t0 = time.perf_counter_ns()
                        t_a = time.perf_counter_ns()
                        seqs = [m.encode_pair(q, d, instr) for d in docs]
                        tok_ms = (time.perf_counter_ns() - t_a) / 1e6
                        real = padded = 0
                        outs = []
                        t_b = time.perf_counter_ns()
                        for s in range(0, len(seqs), cb):
                            sc, rt, pt = m.run(seqs[s:s + cb])
                            real += rt
                            padded += pt
                            outs.append(sc)
                        torch.cuda.synchronize()
                        t_c = time.perf_counter_ns()
                        t_d = time.perf_counter_ns()
                        _ = sorted(torch.cat(outs).cpu().tolist(), reverse=True)
                        srt_ms = (time.perf_counter_ns() - t_d) / 1e6
                        t1 = time.perf_counter_ns()
                        e2e.append((t1 - t0) / 1e6)
                        fwd.append((t_c - t_b) / 1e6)
                        tok.append(tok_ms)
                        srt.append(srt_ms)
                        pads.append(1.0 - real / max(1, padded))
                        wall_all += (t1 - t0) / 1e9
                        q_done += 1

                q0, d0 = items[0]

                def one_query():
                    seqs = [m.encode_pair(q0, d, instr) for d in d0]
                    for s in range(0, len(seqs), cb):
                        m.run(seqs[s:s + cb])
                gpu_ms, nk = profile_gpu_ms(one_query, 1 if cb <= 1 else 2)
            st, fst = stats(e2e), stats(fwd)
            row = {
                "stage": "query", "dataset": dataset, "cand_batch": cb, "rounds": rounds,
                "queries": q_done,
                "ntok_p50": round(pct(ntoks, .5), 1), "ntok_p95": round(pct(ntoks, .95), 1),
                "pad_ratio": round(statistics.fmean(pads), 4),
                "e2e_p50_ms": round(st["p50"], 2), "e2e_p95_ms": round(st["p95"], 2),
                "e2e_p99_ms": round(st["p99"], 2),
                "gpu_per_query_ms": round(gpu_ms, 2),
                "gpu_pct_of_e2e": round(gpu_ms / st["p50"] * 100, 1) if st["p50"] else "",
                "fwd_wall_p50_ms": round(fst["p50"], 2),
                "tokenize_p50_ms": round(pct(tok, .5), 3),
                "sort_p50_ms": round(pct(srt, .5), 3),
                "qps": round(q_done / wall_all, 3) if wall_all else "",
                "docs_per_s": round(q_done * args.num_cands / wall_all, 1) if wall_all else "",
                "kernels": nk,
                "peak_alloc_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 3),
            }
            row.update(gpu_snapshot(dev))
            rows.append(row)
            print(f"[L2] {dataset:22s} cb={cb:3d} e2e_p50={row['e2e_p50_ms']:9.1f}ms "
                  f"p95={row['e2e_p95_ms']:9.1f} p99={row['e2e_p99_ms']:9.1f} "
                  f"gpu={row['gpu_per_query_ms']:8.1f}ms({row['gpu_pct_of_e2e']}%) "
                  f"qps={row['qps']}", flush=True)
    return rows


def stage_conc(m, args):
    import torch
    dev = int(m.device.split(":")[-1]) if ":" in m.device else 0
    rows = []
    dataset = args.datasets[0]
    instr, items, _ = load_bank(dataset, args.conc_queries, args.num_cands, args.query_seed)
    enc = [[m.encode_pair(q, d, instr) for d in cands] for q, cands in items]
    for cb in args.conc_cand_batch:
        with torch.inference_mode():
            for row in enc[:2]:
                for s in range(0, len(row), cb):
                    m.run(row[s:s + cb])
            torch.cuda.synchronize()
            for conc in args.conc:
                pending = list(range(len(enc)))
                inflight = []
                lat, batch_wall = [], []
                n_step = 0
                t_start = time.perf_counter()
                while pending or inflight:
                    while pending and len(inflight) < conc:
                        inflight.append({"qid": pending.pop(0), "cur": 0,
                                         "t0": time.perf_counter_ns()})
                    seqs, take, i = [], [], 0
                    while len(seqs) < cb and inflight:
                        req = inflight[i % len(inflight)]
                        row = enc[req["qid"]]
                        share = max(1, cb // len(inflight))
                        k = min(share, cb - len(seqs), len(row) - req["cur"])
                        if k <= 0:
                            inflight.pop(i % len(inflight))
                            continue
                        seqs.extend(row[req["cur"]:req["cur"] + k])
                        take.append((req, k))
                        i += 1
                    if not seqs:
                        continue
                    t_s = time.perf_counter()
                    m.run(seqs)
                    torch.cuda.synchronize()
                    batch_wall.append((time.perf_counter() - t_s) * 1e3)
                    n_step += 1
                    for req, k in take:
                        req["cur"] += k
                    for req in list(inflight):
                        if req["cur"] >= len(enc[req["qid"]]):
                            lat.append((time.perf_counter_ns() - req["t0"]) / 1e6)
                            inflight.remove(req)
                wall = time.perf_counter() - t_start
                gpu_ms, _ = profile_gpu_ms(lambda: m.run(enc[0][:cb]), 3)
                st, bst = stats(lat), stats(batch_wall)
                row = {"stage": "conc", "dataset": dataset, "cand_batch": cb,
                       "concurrency": conc, "queries": len(lat), "steps": n_step,
                       "e2e_p50_ms": round(st["p50"], 2), "e2e_p95_ms": round(st["p95"], 2),
                       "e2e_p99_ms": round(st["p99"], 2),
                       "step_wall_p50_ms": round(bst["p50"], 2),
                       "step_gpu_ms": round(gpu_ms, 2),
                       "qps": round(len(lat) / wall, 3) if wall else "",
                       "docs_per_s": round(len(lat) * args.num_cands / wall, 1) if wall else ""}
                row.update(gpu_snapshot(dev))
                rows.append(row)
                print(f"[L3] cb={cb} conc={conc} qps={row['qps']:6.3f} "
                      f"e2e_p50={row['e2e_p50_ms']:8.1f} p95={row['e2e_p95_ms']:8.1f} "
                      f"p99={row['e2e_p99_ms']:8.1f} step_wall={row['step_wall_p50_ms']:.1f} "
                      f"step_gpu={row['step_gpu_ms']:.1f}", flush=True)
    return rows


def write_csv(path, rows):
    if not rows:
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"[csv] {path}", flush=True)


def cmd_bench(args):
    import torch
    if not torch.cuda.is_available():
        sys.exit("[FATAL] no usable GPU")
    dev = int(args.device.split(":")[-1]) if ":" in args.device else 0
    torch.cuda.set_device(dev)
    out_dir = Path(args.out_root) / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    gpus = gpu_query("index,name,memory.total,driver_version")
    env = {"torch": torch.__version__, "cuda": torch.version.cuda,
           "transformers": __import__("transformers").__version__,
           "gpu": gpus[dev] if 0 <= dev < len(gpus) else "?",
           "ts": time.strftime("%Y-%m-%d %H:%M:%S"), "argv": sys.argv}
    try:
        import flash_attn
        env["flash_attn"] = flash_attn.__version__
    except Exception:
        env["flash_attn"] = None
    print(f"[env] {json.dumps(env, ensure_ascii=False)}", flush=True)

    sampler = GpuSampler(dev)
    sampler.start()
    m = RerankModel(args.model, args.dtype, args.attn, args.device, args.max_len,
                    template=args.template)
    env["model"] = m.meta
    (out_dir / "env.json").write_text(json.dumps(env, indent=2, ensure_ascii=False) + "\n")

    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    if "fixed" in stages:
        write_csv(out_dir / "fixed.csv", stage_fixed(m, args))
    if "query" in stages:
        write_csv(out_dir / "query.csv", stage_query(m, args))
    if "conc" in stages:
        write_csv(out_dir / "conc.csv", stage_conc(m, args))
    sampler.stop()
    time.sleep(1.2)
    sampler.dump(out_dir / "gpu_samples.csv")
    print(f"[done] {out_dir}", flush=True)


def read_csv(path):
    if not path.is_file():
        return []
    with open(path) as fh:
        return list(csv.DictReader(fh))


def fnum(x, default=float("nan")):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def cmd_report(args):
    runs = [Path(x) for x in args.runs.split(",")]
    tags = args.tags.split(",") if args.tags else [p.name for p in runs]
    envs = [json.loads((p / "env.json").read_text()) if (p / "env.json").is_file() else {} for p in runs]
    models = [e.get("model", {}) for e in envs]
    base = models[0]

    def ratio(a, b):
        if not a or not b or a != a or b != b or b == 0:
            return "-"
        return f"{a / b:.2f}x"

    txt = ["# H20 reranker deployment latency (pruned vs base)", "",
           f"generated at {time.strftime('%Y-%m-%d %H:%M:%S')}", "",
           "`GPU busy` = CUPTI kernel time (launch overhead removed, reflecting real compute); "
           "`wall` = bare HF eager end-to-end (real serving latency).", "",
           "## Models and shapes", ""]
    rows = []
    for tag, mm in zip(tags, models):
        p = mm.get("params", 0)
        rows.append([tag, str(mm.get("num_layers")), str(mm.get("intermediate_size")),
                     f"{p / 1e9:.3f}B", f"{p / base.get('params', 1) * 100 - 100:+.2f}%",
                     str(mm.get("dtype")), str(mm.get("attn_impl"))])
    txt += ["| Model | Layers | Inter | Params | ΔParams | dtype | attn |",
            "|---|---:|---:|---:|---:|---|---|"]
    txt += ["| " + " | ".join(r) + " |" for r in rows]
    txt.append("")

    fixed = {t: {(int(fnum(r["seq_len"])), int(fnum(r["batch"]))): r for r in read_csv(p / "fixed.csv")}
             for t, p in zip(tags, runs)}
    if any(fixed.values()):
        txt += ["## L1 fixed-length forward (architecture isolated)", ""]
        batches = sorted({k[1] for kk in fixed.values() for k in kk})
        for seq_len in sorted({k[0] for kk in fixed.values() for k in kk}):
            txt += [f"### seq_len = {seq_len}", "",
                    "| Model | bs | GPU busy (ms) | GPU ms/doc | GPU docs/s | GPU tok/s | "
                    "wall p50 (ms) | wall p95 | wall p99 | wall/GPU | peak mem (GiB) | speedup (GPU) |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
            for bs in batches:
                b0 = fixed.get(tags[0], {}).get((seq_len, bs))
                for tag in tags:
                    r = fixed.get(tag, {}).get((seq_len, bs))
                    if not r:
                        continue
                    sp = ratio(fnum(b0["gpu_ms"]), fnum(r["gpu_ms"])) if b0 else "-"
                    txt.append(f"| {tag} | {bs} | {fnum(r['gpu_ms']):.2f} | "
                               f"{fnum(r['gpu_ms_per_doc']):.3f} | {fnum(r['gpu_docs_per_s']):.1f} | "
                               f"{fnum(r['gpu_tokens_per_s']):.0f} | {fnum(r['wall_p50_ms']):.2f} | "
                               f"{fnum(r['wall_p95_ms']):.2f} | {fnum(r['wall_p99_ms']):.2f} | "
                               f"{fnum(r['wall_over_gpu']):.2f} | {fnum(r['peak_alloc_gib']):.2f} | {sp} |")
            txt.append("")

    q = {t: {(r["dataset"], int(fnum(r["cand_batch"]))): r for r in read_csv(p / "query.csv")}
         for t, p in zip(tags, runs)}
    if any(q.values()):
        txt += ["## L2 real Top-100 query, end to end", "",
                "`pad ratio` = share of batched tokens wasted on padding at this candidate batch "
                "(padding to the longest row in the batch); it explains why end-to-end latency "
                "grows once the candidate batch passes 8.", ""]
        for ds in sorted({k[0] for kk in q.values() for k in kk}):
            r0 = q.get(tags[0], {}).get((ds, min(k[1] for k in q.get(tags[0], {}) if k[0] == ds))) if q.get(tags[0]) else None
            txt += [f"### {ds}"
                    + (f" (100 candidates per query, prompt ntok p50={r0['ntok_p50']} "
                       f"p95={r0['ntok_p95']})" if r0 else ""),
                    "",
                    "| Model | cand batch | e2e p50 (ms) | p95 | p99 | forward only p50 | "
                    "tokenize p50 | sort p50 | pad ratio | queries/s | docs/s | peak mem (GiB) | "
                    "speedup |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
            for cb in sorted({k[1] for kk in q.values() for k in kk}):
                b0 = q.get(tags[0], {}).get((ds, cb))
                for tag in tags:
                    r = q.get(tag, {}).get((ds, cb))
                    if not r:
                        continue
                    sp = ratio(fnum(b0["e2e_p50_ms"]), fnum(r["e2e_p50_ms"])) if b0 else "-"
                    txt.append(f"| {tag} | {cb} | {fnum(r['e2e_p50_ms']):.1f} | "
                               f"{fnum(r['e2e_p95_ms']):.1f} | {fnum(r['e2e_p99_ms']):.1f} | "
                               f"{fnum(r['fwd_wall_p50_ms']):.1f} | {fnum(r['tokenize_p50_ms']):.2f} | "
                               f"{fnum(r['sort_p50_ms']):.2f} | {fnum(r['pad_ratio']):.3f} | "
                               f"{fnum(r['qps']):.2f} | {fnum(r['docs_per_s']):.1f} | "
                               f"{fnum(r['peak_alloc_gib']):.2f} | {sp} |")
            txt.append("")

    c = {t: {(int(fnum(r["cand_batch"])), int(fnum(r["concurrency"]))): r
             for r in read_csv(p / "conc.csv")} for t, p in zip(tags, runs)}
    if any(c.values()):
        txt += ["## L3 concurrency (continuous batching)", "",
                "| Model | cand batch | concurrency | QPS | e2e p50 (ms) | p95 | p99 | docs/s | "
                "step wall (ms) | step GPU (ms) |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for cb in sorted({k[0] for kk in c.values() for k in kk}):
            for conc in sorted({k[1] for kk in c.values() for k in kk}):
                for tag in tags:
                    r = c.get(tag, {}).get((cb, conc))
                    if not r:
                        continue
                    txt.append(f"| {tag} | {cb} | {conc} | {fnum(r['qps']):.2f} | "
                               f"{fnum(r['e2e_p50_ms']):.1f} | {fnum(r['e2e_p95_ms']):.1f} | "
                               f"{fnum(r['e2e_p99_ms']):.1f} | {fnum(r['docs_per_s']):.1f} | "
                               f"{fnum(r['step_wall_p50_ms']):.1f} | {fnum(r['step_gpu_ms']):.1f} |")
        txt.append("")

    calib_p = runs[0].parent / "calib.json"
    if calib_p.is_file():
        c = json.loads(calib_p.read_text())
        txt += ["## Hardware calibration (measured on this machine; use it to judge whether "
                "these timings are trustworthy or comparable across machines)", ""]
        txt += [f"- {k}: {v}" for k, v in c.items()]
        txt.append("")

    e0 = envs[0]
    txt += ["## Environment", "",
            f"- GPU: {e0.get('gpu')}",
            f"- torch {e0.get('torch')} / CUDA {e0.get('cuda')} / transformers "
            f"{e0.get('transformers')} / flash_attn {e0.get('flash_attn')}",
            f"- max_len {base.get('max_len')}, prefix {base.get('prefix_tokens')} tok / "
            f"suffix {base.get('suffix_tokens')} tok, left padding, use_cache=False, "
            f"score = softmax([no,yes])[yes]", ""]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(txt) + "\n")
    print("\n".join(txt))
    print(f"\n[md] {out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    b = sub.add_parser("bench")
    b.add_argument("--model", required=True)
    b.add_argument("--tag", required=True)
    b.add_argument("--out-root", default="./results")
    b.add_argument("--device", default="cuda:0")
    b.add_argument("--dtype", default="bf16", choices=["bf16", "fp16"])
    b.add_argument("--attn", default="sdpa", choices=["sdpa", "flash_attention_2", "eager", ""])
    b.add_argument("--max-len", type=int, default=8192)
    b.add_argument("--template", default="v1", choices=["v1", "qwen3"],
                   help="prompt layout; must match the checkpoints being compared")
    b.add_argument("--stages", default="fixed,query,conc")
    b.add_argument("--seq-lens", default="512,2048,8192")
    b.add_argument("--batch-sizes", default="1,8,16,32")
    b.add_argument("--rounds", type=int, default=3)
    b.add_argument("--warmup-s", type=float, default=4.0)
    b.add_argument("--min-warmup", type=int, default=8)
    b.add_argument("--measure-s", type=float, default=8.0)
    b.add_argument("--max-iters", type=int, default=60)
    b.add_argument("--datasets", default="MTEB-R/FiQA2018,MTEB-R/ArguAna")
    b.add_argument("--num-queries", type=int, default=40)
    b.add_argument("--num-cands", type=int, default=100)
    b.add_argument("--cand-batches", default="1,8,16,32")
    b.add_argument("--query-rounds", type=int, default=2)
    b.add_argument("--query-seed", type=int, default=0)
    b.add_argument("--conc", default="1,2,4,8")
    b.add_argument("--conc-cand-batch", default="16")
    b.add_argument("--conc-queries", type=int, default=40)

    r = sub.add_parser("report")
    r.add_argument("--runs", required=True)
    r.add_argument("--tags", default="")
    r.add_argument("--out", required=True)

    args = ap.parse_args()
    if args.mode == "bench":
        args.seq_lens = [int(x) for x in args.seq_lens.split(",") if x.strip()]
        args.batch_sizes = [int(x) for x in args.batch_sizes.split(",") if x.strip()]
        args.cand_batches = [int(x) for x in args.cand_batches.split(",") if x.strip()]
        args.conc = [int(x) for x in args.conc.split(",") if x.strip()]
        args.conc_cand_batch = [int(x) for x in args.conc_cand_batch.split(",") if x.strip()]
        args.datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]
        cmd_bench(args)
    else:
        cmd_report(args)


if __name__ == "__main__":
    main()
