"""Dataset and collator for ranking-aware recovery.

One record in the jsonl is one 1:3 group::

    {"instruction": "...", "query": "...",
     "positive": "...", "negatives": ["...", "...", "..."],
     "teacher_scores": [2.4, -1.1, 0.3, -3.7]}

``teacher_scores`` is aligned with ``[positive, *negatives]`` and is optional: with
``rank_weight = 0`` it may be omitted and training degenerates to plain pointwise cross-entropy.
:mod:`yuanbao_reranker.teacher` writes this file from a teacher checkpoint.

Over-long candidates are shortened by trimming the **document**, not the token sequence: cutting
tokens from the left would drop the system header, and cutting from the right would drop the
supervised answer. The prompt chrome is measured once and the remaining budget is spent on the
document.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import Dataset

from .prompts import (
    DEFAULT_INSTRUCT,
    Template,
    encode_training_pair,
    get_template,
    yes_no_ids,
)

NEGATIVES_PER_GROUP = 3
GROUP_SIZE = NEGATIVES_PER_GROUP + 1
#: Characters per token assumed when shortening a document; deliberately low so the loop
#: converges in one or two passes rather than overshooting the budget.
CHARS_PER_TOKEN = 3


def _fit_document(
    tokenizer,
    template: Template,
    instruction: str,
    query: str,
    document: str,
    positive: bool,
    max_length: int,
) -> Tuple[List[int], List[int], int]:
    """Encode one candidate, shortening the document until it fits ``max_length``."""
    ids, labels, position = encode_training_pair(
        tokenizer, template, instruction, query, document, positive
    )
    if len(ids) <= max_length:
        return ids, labels, position

    # Prompt chrome is everything except the document; measure it once with an empty document.
    chrome, _, _ = encode_training_pair(
        tokenizer, template, instruction, query, "", positive
    )
    # Answer tokens live at the end of the target and are never trimmed.
    target_len = len(labels) - sum(1 for value in labels if value == -100)
    budget = max_length - len(chrome) - target_len
    if budget <= 0:
        raise ValueError(
            f"prompt chrome alone needs {len(chrome) + target_len} tokens, which exceeds "
            f"max_length={max_length}; raise max_length or shorten the instruction/query"
        )

    document_ids = tokenizer.encode(document, add_special_tokens=False)
    trimmed = tokenizer.decode(document_ids[:budget], skip_special_tokens=True)

    ids, labels, position = encode_training_pair(
        tokenizer, template, instruction, query, trimmed, positive
    )
    if len(ids) > max_length:                      # decode/encode is not exactly idempotent
        overflow = len(ids) - max_length
        trimmed = tokenizer.decode(document_ids[: max(1, budget - overflow)], skip_special_tokens=True)
        ids, labels, position = encode_training_pair(
            tokenizer, template, instruction, query, trimmed, positive
        )
    if len(ids) > max_length:
        raise ValueError(
            f"could not fit a candidate into max_length={max_length} even with an empty document; "
            f"the instruction or query alone is too long"
        )
    return ids, labels, position


class GroupDataset(Dataset):
    """Reads a jsonl of 1:3 groups and encodes them lazily."""

    def __init__(
        self,
        path: str | Path,
        tokenizer,
        max_length: int = 4096,
        template: Optional[str] = None,
    ):
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"dataset not found: {self.path}")
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.template: Template = get_template(template)
        self.records: List[Dict[str, Any]] = []

        with self.path.open(encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, 1):
                stripped = line.strip()
                if not stripped:
                    continue
                record = json.loads(stripped)
                self._validate(record, line_no)
                self.records.append(record)
        if not self.records:
            raise ValueError(f"{self.path} contains no records")

    @staticmethod
    def _validate(record: Dict[str, Any], line_no: int) -> None:
        negatives = record.get("negatives") or []
        if len(negatives) != NEGATIVES_PER_GROUP:
            raise ValueError(
                f"line {line_no}: expected {NEGATIVES_PER_GROUP} negatives, got {len(negatives)}; "
                f"the ranking objective is defined on 1:3 groups"
            )
        if not record.get("query") or not record.get("positive"):
            raise ValueError(f"line {line_no}: 'query' and 'positive' are required")
        teacher = record.get("teacher_scores")
        if teacher is not None and len(teacher) != GROUP_SIZE:
            raise ValueError(
                f"line {line_no}: teacher_scores needs {GROUP_SIZE} entries, got {len(teacher)}"
            )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        record = self.records[index]
        instruction = record.get("instruction") or DEFAULT_INSTRUCT
        candidates = [record["positive"], *record["negatives"]]

        encoded = [
            _fit_document(
                self.tokenizer,
                self.template,
                instruction,
                record["query"],
                candidate,
                positive=(position == 0),
                max_length=self.max_length,
            )
            for position, candidate in enumerate(candidates)
        ]

        return {
            "input_ids": [row[0] for row in encoded],
            "labels": [row[1] for row in encoded],
            "score_positions": [row[2] for row in encoded],
            "teacher_scores": record.get("teacher_scores"),
        }


class GroupCollator:
    """Pads a batch of groups into ``[groups * 4, length]`` tensors.

    Padding is on the left and ``score_positions`` is shifted to match, so a position is always an
    absolute index into the padded row.
    """

    def __init__(self, tokenizer, need_teacher: bool = True, template: Optional[str] = None):
        self.pad_id = tokenizer.pad_token_id
        if self.pad_id is None:
            self.pad_id = tokenizer.eos_token_id
        if self.pad_id is None:
            raise ValueError("tokenizer has neither pad_token_id nor eos_token_id")
        self.need_teacher = need_teacher
        self.template = get_template(template)
        self.yes_id, self.no_id = yes_no_ids(tokenizer)

    def __call__(self, features: Sequence[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        flat_ids: List[List[int]] = []
        flat_labels: List[List[int]] = []
        positions: List[int] = []

        for feature in features:
            for row in range(len(feature["input_ids"])):
                flat_ids.append(feature["input_ids"][row])
                flat_labels.append(feature["labels"][row])
                positions.append(feature["score_positions"][row])

        width = max(len(ids) for ids in flat_ids)
        input_ids = torch.full((len(flat_ids), width), self.pad_id, dtype=torch.long)
        attention_mask = torch.zeros((len(flat_ids), width), dtype=torch.long)
        labels = torch.full((len(flat_ids), width), -100, dtype=torch.long)

        for row, (ids, row_labels) in enumerate(zip(flat_ids, flat_labels)):
            offset = width - len(ids)                   # left padding
            input_ids[row, offset:] = torch.tensor(ids, dtype=torch.long)
            attention_mask[row, offset:] = 1
            labels[row, offset:] = torch.tensor(row_labels, dtype=torch.long)
            positions[row] += offset

        batch: Dict[str, torch.Tensor] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "score_positions": torch.tensor(positions, dtype=torch.long),
        }

        if self.need_teacher:
            teacher = [feature["teacher_scores"] for feature in features]
            if any(scores is None for scores in teacher):
                raise ValueError(
                    "rank_weight > 0 requires 'teacher_scores' on every record; run "
                    "`python -m yuanbao_reranker.teacher` first, or set rank_weight to 0"
                )
            batch["teacher_scores"] = torch.tensor(teacher, dtype=torch.float)
        return batch


def load_tokenizer(model_path: str | Path, padding_side: str = "left"):
    """Load a tokenizer with the padding side the scoring path expects."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=True)
    tokenizer.padding_side = padding_side
    return tokenizer
