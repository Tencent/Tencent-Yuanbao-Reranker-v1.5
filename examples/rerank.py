#!/usr/bin/env python
"""Score a few documents with the full model, and optionally with an early exit.

    python examples/rerank.py --model ./models/qwen3-0.6b-i2560 --exit-layer 11
    python examples/rerank.py --model ./models/Qwen3-Reranker-0.6B --template qwen3
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from yuanbao_reranker.score import RerankerScorer  # noqa: E402

QUERY = "what is the capital of china"
DOCS = [
    "Beijing is the capital of China.",
    "Shanghai is a major financial centre.",
    "Gravity attracts two bodies.",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--template", default="v1", choices=["v1", "qwen3"],
                        help="prompt layout; must match the checkpoint")
    parser.add_argument("--query", default=QUERY)
    parser.add_argument("--doc", action="append", default=None)
    parser.add_argument("--exit-layer", type=int, default=None,
                        help="0-based layer index; omit to score with the full model")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    docs = args.doc or DOCS
    scorer = RerankerScorer(args.model, device=args.device, template=args.template)

    scores = scorer.score_pairs([(args.query, doc) for doc in docs], exit_layer=args.exit_layer)

    tag = "full" if args.exit_layer is None else f"exit@{args.exit_layer}"
    for score, doc in sorted(zip(scores, docs), reverse=True):
        print(f"[{tag}] {score:.6f}  {doc}")


if __name__ == "__main__":
    main()
