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
    THINK,
    TRAIN_SEPARATOR,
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
    """The v1 layout keeps the field tags and ends the assistant turn with the think block."""
    source = V1.build_source("ins", "q", "d")
    assert source == (
        "<|im_start|>system\n"
        + SYSTEM
        + "<|im_end|>\n<|im_start|>user\n"
        + "<Instruct>: ins\n\n<Query>: q\n\n<Document>: d"
        + "<|im_end|>\n<|im_start|>assistant\n"
    )
    assert V1.cue == THINK
    assert V1.cue == "<think>\n\n</think>\n\n"
    assert V1.build_prompt("ins", "q", "d") == source + "<think>\n\n</think>\n\n"


def test_v1_never_ends_the_assistant_turn_with_bare_newlines():
    prompt = V1.build_prompt("ins", "q", "d")
    assert prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert "<|im_start|>user\n: " not in prompt
    assert "<|im_start|>user\n<Instruct>: ins" in prompt


def test_v1_training_source_uses_the_single_newline_separator():
    source = V1.build_source("ins", "q", "d", TRAIN_SEPARATOR)
    assert "<Instruct>: ins\n<Query>: q\n<Document>: d<|im_end|>" in source
    assert "\n\n<Query>" not in source


def test_v1_target_supervises_the_think_block():
    assert V1.build_target(True) == "<think>\n\n</think>\n\n" + "yes" + END_OF_TURN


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


@pytest.mark.parametrize("template", [V1, QWEN3])
def test_inference_prompt_matches_the_training_prefix(tokenizer, template):
    ids, _, position = encode_training_pair(
        tokenizer, template, "ins", "q", "d", positive=True
    )
    trained = tokenizer.encode(
        template.build_source("ins", "q", "d", TRAIN_SEPARATOR) + template.cue,
        add_special_tokens=False,
    )
    # The serving prompt is the training sequence truncated right after score_position.
    assert ids[: position + 1] == trained

    # Whatever the separator, the assistant turn must end with the think block, never with bare
    # newlines: the read-out position has to be the one that predicted the answer during training.
    served = encode_pair(tokenizer, template, "ins", "q", "d")
    tail = tokenizer.encode("<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
    assert served[-len(tail):] == tail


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
