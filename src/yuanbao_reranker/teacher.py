"""Precompute teacher scores for a groups jsonl.

The ranking objective compares student margins against teacher margins within each 1:3 group, so
the teacher has to be scored once before training. This step is deliberately offline: scoring with
a large teacher inside the training loop would roughly double the cost per step and add a second
model's worth of memory for a signal that is constant across epochs.

Usage::

    python -m yuanbao_reranker.teacher \
        --groups data/groups.jsonl \
        --teacher ./models/Qwen3-Reranker-8B \
        --out data/groups.with-teacher.jsonl

The output keeps every input field and adds ``teacher_scores`` as ``[positive, *negatives]``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import torch

from ._compat import load_causal_lm
from .prompts import encode_pair, get_template, margin_from_logits, yes_no_ids

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


@torch.inference_mode()
def score_groups(
    model,
    tokenizer,
    records: List[dict],
    template: str,
    max_length: int,
    batch_size: int,
) -> List[List[float]]:
    """Score every candidate of every group, returning one list of four margins per group."""
    template_obj = get_template(template)
    yes_id, no_id = yes_no_ids(tokenizer)
    pad = tokenizer.pad_token_id
    if pad is None:
        pad = tokenizer.eos_token_id
        tokenizer.pad_token = tokenizer.eos_token

    device = next(model.parameters()).device
    flat: List[List[int]] = []
    for record in records:
        instruction = record.get("instruction") or ""
        for document in [record["positive"], *record["negatives"]]:
            ids = encode_pair(tokenizer, template_obj, instruction, record["query"], document)
            flat.append(ids[:max_length])

    scores: List[float] = []
    for start in range(0, len(flat), batch_size):
        chunk = flat[start : start + batch_size]
        width = max(len(ids) for ids in chunk)
        input_ids = torch.full((len(chunk), width), pad, dtype=torch.long)
        attention_mask = torch.zeros((len(chunk), width), dtype=torch.long)
        for row, ids in enumerate(chunk):
            offset = width - len(ids)
            input_ids[row, offset:] = torch.tensor(ids, dtype=torch.long)
            attention_mask[row, offset:] = 1

        out = model(input_ids=input_ids.to(device), attention_mask=attention_mask.to(device))
        margin = margin_from_logits(out.logits[:, -1, :], yes_id, no_id)
        scores.extend(margin.tolist())

    grouped: List[List[float]] = []
    for index in range(len(records)):
        grouped.append(scores[index * 4 : index * 4 + 4])
    return grouped


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="precompute teacher scores for training groups")
    parser.add_argument("--groups", required=True, help="input jsonl of 1:3 groups")
    parser.add_argument("--teacher", required=True, help="teacher checkpoint")
    parser.add_argument("--out", required=True, help="output jsonl with teacher_scores added")
    parser.add_argument("--template", default="v1", choices=["v1", "qwen3"],
                        help="prompt layout; must match the teacher checkpoint")
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--dtype", default="bfloat16", choices=sorted(DTYPES))
    parser.add_argument("--skip-existing", action="store_true",
                        help="keep records that already carry teacher_scores")
    args = parser.parse_args(argv)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.teacher, trust_remote_code=True)
    tokenizer.padding_side = "left"
    model = load_causal_lm(args.teacher, DTYPES[args.dtype]).eval()
    if torch.cuda.is_available():
        model = model.to("cuda")

    source = Path(args.groups)
    records: List[dict] = []
    with source.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    if not records:
        raise SystemExit(f"[error] {source} contains no records")

    pending = [
        index
        for index, record in enumerate(records)
        if not (args.skip_existing and record.get("teacher_scores"))
    ]
    if pending:
        scored = score_groups(
            model,
            tokenizer,
            [records[index] for index in pending],
            args.template,
            args.max_length,
            args.batch_size,
        )
        for index, values in zip(pending, scored):
            records[index]["teacher_scores"] = values

    destination = Path(args.out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"[done] scored {len(pending)} of {len(records)} groups -> {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
