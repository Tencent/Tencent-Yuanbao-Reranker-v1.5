#!/usr/bin/env python3
"""Materialise a calibration set (CPU only, never touches a GPU).

Why freeze it to a file first:

1. sampling is pure CPU work, so it never competes with training for devices;
2. every criterion (wanda / sparsegpt) and every target width (``I'`` = 2560, 2048, ...) must
   consume the **same** rows, otherwise the resulting checkpoints are not comparable;
3. pruning is tuned iteratively, and re-sampling on each attempt is both slow and a source of
   silent inconsistency.

Saliency is measured on the prompt the model actually sees, so calibration input is built with the
same template as training and serving (:mod:`yuanbao_reranker.prompts`). Feeding raw text instead
would measure activations from a distribution the model never encounters at inference.

Two input modes, exactly one required:

``--pairs``
    jsonl with ``{"query", "document"[, "instruction"]}``. Preferred: it matches the reranking
    distribution and is what the calibration statistics should reflect.
``--text``
    one sample per line, used verbatim. Useful when only a raw corpus is available; the resulting
    statistics are less faithful because no prompt chrome is present.

Output is jsonl, one record per line: ``{"text": ..., "source": ...}``, plus a ``_meta.json``
recording the sampling parameters so a run can be reproduced.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Iterator, List, Tuple

from ..prompts import get_template


def log(message: str) -> None:
    print(message, flush=True)


def _iter_pairs(path: Path) -> Iterator[Tuple[str, str, str]]:
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            stripped = line.strip()
            if not stripped:
                continue
            record = json.loads(stripped)
            document = record.get("document") or record.get("positive")
            if not record.get("query") or not document:
                raise ValueError(f"line {line_no}: both 'query' and 'document' are required")
            yield record.get("instruction") or "", record["query"], document


def _iter_text(path: Path) -> Iterator[str]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                yield stripped


def collect(
    pairs: str | None,
    text: str | None,
    template: str,
    num_samples: int,
    seed: int,
    min_chars: int,
    max_chars: int,
) -> List[dict]:
    """Return up to ``num_samples`` calibration records."""
    if bool(pairs) == bool(text):
        raise SystemExit("[error] pass exactly one of --pairs or --text")

    rng = random.Random(seed)
    tmpl = get_template(template)
    rows: List[dict] = []

    if pairs:
        source = Path(pairs)
        if not source.is_file():
            raise SystemExit(f"[error] pairs file not found: {source}")
        # Reservoir-style: materialise first, then shuffle, so long files stay unbiased.
        candidates = [
            (f"{tmpl.build_prompt(instruction, query, document)}", source.name)
            for instruction, query, document in _iter_pairs(source)
        ]
        rng.shuffle(candidates)
        for body, name in candidates:
            if len(body) < min_chars:
                continue
            rows.append({"text": body[:max_chars], "source": name})
            if len(rows) >= num_samples:
                break
    else:
        source = Path(text)
        if not source.is_file():
            raise SystemExit(f"[error] text file not found: {source}")
        candidates = [(body, source.name) for body in _iter_text(source)]
        rng.shuffle(candidates)
        for body, name in candidates:
            if len(body) < min_chars:
                continue
            rows.append({"text": body[:max_chars], "source": name})
            if len(rows) >= num_samples:
                break

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="materialise a pruning calibration set")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--pairs", help="jsonl with {query, document[, instruction]}")
    group.add_argument("--text", help="plain text, one sample per line")
    parser.add_argument("--output", required=True, help="output jsonl")
    parser.add_argument("--template", default="v1", choices=["v1", "qwen3"],
                        help="prompt layout; must match the model being pruned")
    parser.add_argument("--num-samples", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-chars", type=int, default=200,
                        help="skip very short samples; they carry little activation signal")
    parser.add_argument("--max-chars", type=int, default=32768,
                        help="coarse truncation on write. This cut is irreversible, so keep it "
                             "above the character count implied by the tokenizer limit used "
                             "during pruning, or long samples are shortened twice.")
    args = parser.parse_args()

    out = Path(args.output)
    if out.exists():
        raise SystemExit(f"[error] output file already exists: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)

    rows = collect(
        args.pairs,
        args.text,
        args.template,
        args.num_samples,
        args.seed,
        args.min_chars,
        args.max_chars,
    )
    if not rows:
        raise SystemExit("[error] nothing sampled; check --min-chars and the input file")

    with out.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    meta = {
        "template": args.template,
        "source": args.pairs or args.text,
        "requested": args.num_samples,
        "written": len(rows),
        "seed": args.seed,
        "min_chars": args.min_chars,
        "max_chars": args.max_chars,
    }
    meta_path = out.with_name(out.stem + "_meta.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    log(f"[done] {len(rows)} rows -> {out}")
    log(f"[done] meta -> {meta_path}")
    log(f"[next] python -m yuanbao_reranker.prune.importance --calib_file {out} "
        f"--method wanda --target_inter 2560 --output_dir <output_dir>")


if __name__ == "__main__":
    main()
