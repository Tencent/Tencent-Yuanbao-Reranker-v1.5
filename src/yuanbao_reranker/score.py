#!/usr/bin/env python
"""Qwen3-Reranker scorer: full-model scoring and early-exit scoring.

Two scoring paths
-----------------
full : take the logits at the last position, score = softmax([no, yes])[yes]
exit : run the layer-k output through the final norm and the shared lm_head

The early-exit path is the same one recovery supervises (see :mod:`yuanbao_reranker.ee`): a forward
hook captures the layer-k hidden state, keeps only the last position, then applies the final norm
and the shared ``lm_head``. **No parameter is added**, so scoring at the last layer is numerically
equivalent to the full model, which ``--self-check`` asserts.

Usage
-----
  # scoring
  python -m yuanbao_reranker.score --model ./models/Qwen3-Reranker-0.6B \
      --query "what is the capital of china" --doc "Beijing is the capital." \
      --doc "Gravity attracts two bodies."

  # consistency self-check: full model vs last-layer early exit
  python -m yuanbao_reranker.score --model ./models/Qwen3-Reranker-0.6B --self-check

  # use as a library
  from yuanbao_reranker.score import RerankerScorer
  sc = RerankerScorer("./models/Qwen3-Reranker-0.6B")
  sc.score_pairs([(q, d1), (q, d2)])              # full
  sc.score_pairs([(q, d1), (q, d2)], exit_layer=12)  # early exit at layer 12

The prompt layout comes from :mod:`yuanbao_reranker.prompts`; pass ``--template qwen3`` when
scoring an official Qwen3-Reranker checkpoint and ``--template v1`` (the default) for a
Yuanbao-Reranker checkpoint.
"""
from __future__ import annotations

import argparse
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from ._compat import load_causal_lm

from .prompts import (
    DEFAULT_INSTRUCT,
    get_template,
    margin_from_logits,
    probability_from_margin,
    yes_no_ids,
)


class RerankerScorer:
    def __init__(
        self,
        model_path: str,
        device: str = "cuda:0",
        dtype: str = "bf16",
        max_len: int = 8192,
        attn: str = "sdpa",
        template: str = "v1",
        yes_id: Optional[int] = None,
        no_id: Optional[int] = None,
    ) -> None:
        self.device = device
        self.max_len = max_len
        self.template = get_template(template)
        self.tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.pad_id = self.tok.pad_token_id
        resolved_yes, resolved_no = yes_no_ids(self.tok)
        self.yes_id = resolved_yes if yes_id is None else yes_id
        self.no_id = resolved_no if no_id is None else no_id

        torch_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype]
        self.dtype = torch_dtype
        self.model = load_causal_lm(model_path, torch_dtype, attn=attn).to(device).eval()
        self.num_layers = self.model.config.num_hidden_layers

    # -- encoding --
    def encode(self, query: str, doc: str, instruct: str = DEFAULT_INSTRUCT) -> List[int]:
        ids = self.tok(
            self.template.build_prompt(instruct, query, doc), add_special_tokens=False
        )["input_ids"]
        return ids[: self.max_len]

    def _pad(self, seqs: Sequence[Sequence[int]]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Left padding: guarantees index -1 is the real last token for every sample."""
        b, ln = len(seqs), max(len(s) for s in seqs)
        ids = torch.full((b, ln), self.pad_id, dtype=torch.long)
        mask = torch.zeros((b, ln), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, ln - len(s):] = torch.tensor(s, dtype=torch.long)
            mask[i, ln - len(s):] = 1
        return ids.to(self.device), mask.to(self.device)

    def _probs(self, logits: torch.Tensor) -> torch.Tensor:
        """logits: (B, V) -> P(yes)."""
        two = torch.stack([logits[:, self.no_id], logits[:, self.yes_id]], dim=1).float()
        return F.log_softmax(two, dim=1)[:, 1].exp()

    # -- scoring --
    @torch.inference_mode()
    def score_pairs(
        self,
        pairs: Sequence[Tuple[str, str]],
        instruct: str = DEFAULT_INSTRUCT,
        batch_size: int = 8,
        exit_layer: Optional[int] = None,
    ) -> List[float]:
        """pairs: [(query, doc), ...] -> [P(yes), ...]

        exit_layer=None scores with the full model; a 0-based layer index scores at that exit.
        """
        seqs = [self.encode(q, d, instruct) for q, d in pairs]
        out: List[float] = []
        capture = {}

        def hook(_module, _args, output):
            h = output[0] if isinstance(output, (tuple, list)) else output
            capture["h"] = h[:, -1, :]  # decision position

        handle = None
        if exit_layer is not None:
            if not 0 <= exit_layer < self.num_layers:
                raise ValueError(f"exit_layer must be within [0, {self.num_layers - 1}]")
            handle = self.model.model.layers[exit_layer].register_forward_hook(hook)
        try:
            for s in range(0, len(seqs), batch_size):
                ids, mask = self._pad(seqs[s:s + batch_size])
                if exit_layer is None:
                    logits = self.model(input_ids=ids, attention_mask=mask, use_cache=False).logits
                    last = logits[:, -1, :]
                else:
                    capture.clear()
                    self.model(input_ids=ids, attention_mask=mask, use_cache=False)
                    # Matches the training side: the intermediate output reuses the backbone
                    # final norm and the shared lm_head.
                    h = self.model.model.norm(capture["h"])
                    last = self.model.lm_head(h)
                out.extend(self._probs(last).cpu().tolist())
        finally:
            if handle is not None:
                handle.remove()
        return out


#: The equivalence claim is a statement about the *computation graph*, not about a numeric format.
#: Two different matmul shapes (full `[B, L, H]` logits vs the exit's `[B, 1, H]`) accumulate in a
#: different order, so a reduced-precision run can only be compared within its own rounding. The
#: reference check therefore runs in fp32; the tolerances below are per-dtype ceilings that absorb
#: one unit in the last place of `lm_head` output (~0.03 probability at |margin| ~ 16 in bf16).
_CHECK_TOLERANCE = {
    torch.float32: 1e-4,
    torch.float16: 1e-3,
    torch.bfloat16: 3e-2,
}


def _self_check(model_path: str, device: str, template: str, check_dtype: str = "fp32") -> None:
    """Equivalence check: exit at the last layer must match the full model numerically.

    ``check_dtype`` defaults to ``fp32`` because that is the only setting in which "equivalent"
    can be asserted at 1e-4; ``--dtype`` controls how the model is normally served and is unrelated.
    """
    sc = RerankerScorer(model_path, device=device, dtype=check_dtype, template=template)
    pairs = [
        ("What is the capital of China?", "The capital of China is Beijing."),
        ("What is the capital of China?", "Gravity attracts two bodies towards each other."),
        ("how to bake sourdough", "Mix flour and water, let it ferment overnight, then bake."),
    ]
    full = sc.score_pairs(pairs)
    last = sc.score_pairs(pairs, exit_layer=sc.num_layers - 1)
    mid = sc.score_pairs(pairs, exit_layer=sc.num_layers // 2)
    diff = max(abs(a - b) for a, b in zip(full, last))
    tolerance = _CHECK_TOLERANCE[sc.dtype]
    print(f"layers={sc.num_layers}  pairs={len(pairs)}  check_dtype={check_dtype}  tol={tolerance:g}")
    print(f"full      : {[round(x, 6) for x in full]}")
    print(f"exit@L-1  : {[round(x, 6) for x in last]}   max|diff|={diff:.2e}")
    print(f"exit@L/2  : {[round(x, 6) for x in mid]}")
    assert diff < tolerance, (
        f"last-layer early exit should be equivalent to the full model: max|diff|={diff:.3e} "
        f">= {tolerance:g} at {check_dtype}; a difference far above this points at a broken hook "
        f"(missing final norm / shared readout), not at rounding")
    print("[ok] last-layer early exit matches the full model")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--max-len", type=int, default=8192)
    ap.add_argument("--template", default="v1", choices=["v1", "qwen3"],
                    help="prompt layout; must match the checkpoint")
    ap.add_argument("--instruct", default=DEFAULT_INSTRUCT)
    ap.add_argument("--exit-layer", type=int, default=None)
    ap.add_argument("--query", default=None)
    ap.add_argument("--doc", action="append", default=None)
    ap.add_argument("--self-check", action="store_true")
    ap.add_argument("--check-dtype", default="fp32", choices=["fp32", "bf16", "fp16"],
                    help="precision for --self-check; fp32 is the only one where 1e-4 is meaningful")
    a = ap.parse_args()

    if a.self_check:
        _self_check(a.model, a.device, a.template, a.check_dtype)
        return
    if not a.query or not a.doc:
        ap.error("--query and at least one --doc are required (or use --self-check)")

    sc = RerankerScorer(
        a.model, device=a.device, dtype=a.dtype, max_len=a.max_len, template=a.template
    )
    pairs = [(a.query, d) for d in a.doc]
    scores = sc.score_pairs(pairs, instruct=a.instruct, exit_layer=a.exit_layer)
    rank = sorted(zip(scores, a.doc), key=lambda x: -x[0])
    for i, (s, d) in enumerate(rank):
        print(f"{i + 1}. {s:.6f}  {d[:90]}")


if __name__ == "__main__":
    main()
