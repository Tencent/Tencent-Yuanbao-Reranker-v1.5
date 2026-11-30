"""The prompt layout is the thing every number depends on, so pin it exactly."""

from __future__ import annotations

import pytest

from yuanbao_reranker.prompts import (
    ANSWER_NO,
    ANSWER_YES,
    DEFAULT_INSTRUCT,
    END_OF_TURN,
    QWEN3,
    SYSTEM,
    V1,
    encode_pair,
    encode_training_pair,
    get_template,
    yes_no_ids,
)

FORBIDDEN = ["".join(parts) for parts in (
    ("/", "cfs"),
    ("/data", "/"),
    ("woa", ".", "com"),
    ("Task", "Desc"),
    ("Global", "Mix"),
)]


def test_v1_layout_is_exact():
    source = V1.build_source("ins", "q", "d")
    assert source == (
        "<|im_start|>system\n"
        + SYSTEM
        + "<|im_end|>\n<|im_start|>user\n"
        + ": ins\n: q\n: d"
        + "<|im_end|>\n<|im_start|>assistant\n"
    )
    assert V1.cue == "\n\n\n\n"
    assert V1.build_prompt("ins", "q", "d") == source + "\n\n\n\n"


def test_v1_target_supervises_the_newline_block():
    assert V1.build_target(True) == "\n\n\n\nyes" + END_OF_TURN
    assert V1.build_target(False) == "\n\n\n\nno" + END_OF_TURN


def test_qwen3_layout_puts_the_reasoning_block_in_the_prompt():
    source = QWEN3.build_source("ins", "q", "d")
    assert "<Instruct>: ins\n<Query>: q\n<Document>: d" in source
    assert "<think>\n\n</think>\n\n" in source
    assert QWEN3.cue == ""
    assert QWEN3.build_prompt("ins", "q", "d") == source
    assert QWEN3.build_target(True) == "yes" + END_OF_TURN


def test_missing_instruction_falls_back_to_the_default():
    assert DEFAULT_INSTRUCT in V1.build_source(None, "q", "d")
    assert DEFAULT_INSTRUCT in QWEN3.build_source("", "q", "d")


@pytest.mark.parametrize("template", [V1, QWEN3])
def test_score_position_predicts_the_answer_token(tokenizer, template):
    ids, labels, position = encode_training_pair(
        tokenizer, template, "ins", "q", "d", positive=True
    )
    yes_id, no_id = yes_no_ids(tokenizer)
    assert ids[position + 1] == yes_id
    assert labels[position + 1] == yes_id
    # Everything before the cue is masked, the cue and the answer are not.
    supervised = [i for i, value in enumerate(labels) if value != -100]
    assert len(supervised) == 2 + len(tokenizer.encode(template.cue))


@pytest.mark.parametrize("template", [V1, QWEN3])
def test_negative_candidates_carry_the_no_token(tokenizer, template):
    ids, labels, position = encode_training_pair(
        tokenizer, template, "ins", "q", "d", positive=False
    )
    _, no_id = yes_no_ids(tokenizer)
    assert ids[position + 1] == no_id
    assert labels[position + 1] == no_id


def test_inference_prompt_matches_the_training_prefix(tokenizer):
    for template in (V1, QWEN3):
        train_ids, _, position = encode_training_pair(
            tokenizer, template, "ins", "q", "d", positive=True
        )
        served = encode_pair(tokenizer, template, "ins", "q", "d")
        # The serving prompt is the training sequence truncated right after score_position.
        assert train_ids[: position + 1] == served


def test_unknown_template_fails_loudly():
    with pytest.raises(ValueError, match="unknown template"):
        get_template("qwen2")


def test_templates_carry_no_internal_markers():
    for template in (V1, QWEN3):
        text = template.build_prompt("ins", "q", "d")
        for marker in FORBIDDEN:
            assert marker not in text


def test_answer_constants():
    assert (ANSWER_YES, ANSWER_NO) == ("yes", "no")
