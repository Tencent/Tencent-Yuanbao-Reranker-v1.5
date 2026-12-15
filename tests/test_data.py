"""Dataset and collator behaviour, including the left-padding position shift."""

from __future__ import annotations

import json

import pytest

from yuanbao_reranker.data import GroupCollator, GroupDataset, load_tokenizer
from yuanbao_reranker.prompts import yes_no_ids

from conftest import SPECIALS, DummyTokenizer


def test_dataset_reads_and_encodes(groups_file, tokenizer):
    dataset = GroupDataset(groups_file, tokenizer, max_length=4096)
    assert len(dataset) == 2
    item = dataset[0]
    assert len(item["input_ids"]) == 4
    assert len(item["teacher_scores"]) == 4


def test_wrong_negative_count_is_rejected(tmp_path, tokenizer):
    path = tmp_path / "bad.jsonl"
    path.write_text(
        json.dumps({"query": "q", "positive": "p", "negatives": ["n1", "n2"]}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="expected 3 negatives"):
        GroupDataset(path, tokenizer)


def test_wrong_teacher_length_is_rejected(tmp_path, tokenizer):
    path = tmp_path / "bad.jsonl"
    path.write_text(
        json.dumps(
            {
                "query": "q",
                "positive": "p",
                "negatives": ["a", "b", "c"],
                "teacher_scores": [1.0, 0.0],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="teacher_scores needs 4"):
        GroupDataset(path, tokenizer)


def test_empty_file_is_rejected(tmp_path, tokenizer):
    path = tmp_path / "empty.jsonl"
    path.write_text("\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no records"):
        GroupDataset(path, tokenizer)


def test_collator_left_pads_and_shifts_positions(groups_file, tokenizer):
    dataset = GroupDataset(groups_file, tokenizer, max_length=4096)
    collator = GroupCollator(tokenizer, need_teacher=True)
    batch = collator([dataset[0], dataset[1]])

    assert batch["input_ids"].shape[0] == 8
    assert batch["teacher_scores"].shape == (2, 4)

    yes_id, no_id = yes_no_ids(tokenizer)
    for row in range(batch["input_ids"].shape[0]):
        position = int(batch["score_positions"][row])
        answer = int(batch["input_ids"][row, position + 1])
        assert answer in (yes_id, no_id)
        # The target ends with the answer and <|im_end|>, so the position that predicts the
        # answer is always three tokens from the end of the padded row.
        width = batch["input_ids"].shape[1]
        assert position == width - 3
        assert int(batch["attention_mask"][row, position + 1]) == 1


def test_collator_requires_teacher_scores_when_ranking(groups_file, tokenizer):
    dataset = GroupDataset(groups_file, tokenizer, max_length=4096)
    item = dict(dataset[0])
    item["teacher_scores"] = None
    with pytest.raises(ValueError, match="requires 'teacher_scores'"):
        GroupCollator(tokenizer, need_teacher=True)([item])


def test_collator_can_skip_teacher_scores(groups_file, tokenizer):
    dataset = GroupDataset(groups_file, tokenizer, max_length=4096)
    item = dict(dataset[0])
    item["teacher_scores"] = None
    batch = GroupCollator(tokenizer, need_teacher=False)([item])
    assert "teacher_scores" not in batch


def test_long_document_is_shortened_not_truncated_at_the_tail(groups_file, tokenizer):
    """A document that does not fit must lose text, keeping the answer and the header."""
    # Chrome for this stand-in tokenizer runs ~340 tokens (the think block is char-level here),
    # so pick a budget just above it.
    dataset = GroupDataset(groups_file, tokenizer, max_length=400)
    item = dataset[0]
    for ids, labels, position in zip(
        item["input_ids"], item["labels"], item["score_positions"]
    ):
        assert len(ids) <= 400
        yes_id, no_id = yes_no_ids(tokenizer)
        assert ids[position + 1] in (yes_id, no_id)
        # The system header survives, so the model still sees a well-formed prompt.
        assert ids[0] == SPECIALS["<|im_start|>"]
        assert position == len(ids) - 3
