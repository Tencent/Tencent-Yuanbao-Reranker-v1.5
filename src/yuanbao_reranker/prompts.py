"""The single source of truth for the ranking prompt.

Every code path that turns an ``(instruction, query, document)`` triple into tokens goes through
this module: scoring (:mod:`yuanbao_reranker.score`), calibration (:mod:`yuanbao_reranker.prune`),
teacher-score generation (:mod:`yuanbao_reranker.teacher`) and training
(:mod:`yuanbao_reranker.data`). One implementation is what makes a calibrated, trained, exported
and served model see the same token sequence, which every reported number depends on.

Templates
---------
:data:`V1` is the default and matches the Yuanbao-Reranker v1 family::

    <|im_start|>system
    Judge whether ... "yes" or "no".<|im_end|>
    <|im_start|>user
    <Instruct>: {instruction}
    <Query>: {query}
    <Document>: {document}<|im_end|>
    <|im_start|>assistant
    <think>

    </think>

    yes<|im_end|>

The think block belongs to the answer: training stops the source at ``<|im_start|>assistant\n`` and
supervises ``<think>\n\n</think>\n\n`` followed by ``yes``/``no``. Serving feeds the same block back
as part of the prompt (teacher forcing), so the last position of the prompt is exactly the position
whose next token was the answer during training.

The fields carry their ``<Instruct>`` / ``<Query>`` / ``<Document>`` tags in both the v1 and the
Qwen3 layouts; v1 joins them with two newlines when serving and one when training, matching the v1
cards and the v1 training data. :data:`QWEN3` produces the same assistant ending, the only
difference being that its think block is masked out of the loss instead of being generated.

Ending the assistant turn any other way -- in particular with four bare newlines -- changes the
token sequence, moves the read-out to a position that never occurs in training, and silently
returns meaningless scores.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import torch

SYSTEM = (
    "Judge whether the Document meets the requirements based on the Query and the Instruct "
    'provided. Note that the answer can only be "yes" or "no".'
)

DEFAULT_INSTRUCT = "Given a web search query, retrieve relevant passages that answer the query"

ANSWER_YES = "yes"
ANSWER_NO = "no"
END_OF_TURN = "<|im_end|>"

#: The reasoning block the v1 family emits before its answer. Four newlines, not two.
THINK = "<think>\n\n</think>\n\n"

ASSISTANT_HEADER = "<|im_end|>\n<|im_start|>assistant\n"

_SHARED_HEAD = "<|im_start|>system\n" + SYSTEM + "<|im_end|>\n<|im_start|>user\n"

#: v1 serves with a blank line between the three fields, and trains with a single newline.
SERVE_SEPARATOR = "\n\n"
TRAIN_SEPARATOR = "\n"


def _fields(instruction: Optional[str], query: str, document: str, separator: str) -> str:
    if not instruction:
        instruction = DEFAULT_INSTRUCT
    return separator.join((
        f"<Instruct>: {instruction}",
        f"<Query>: {query}",
        f"<Document>: {document}",
    ))


def _v1_source(
    instruction: Optional[str],
    query: str,
    document: str,
    separator: str = SERVE_SEPARATOR,
) -> str:
    """v1 layout: tagged fields and the assistant header. The think block is the supervised cue."""
    return _SHARED_HEAD + _fields(instruction, query, document, separator) + ASSISTANT_HEADER


def _qwen3_source(
    instruction: Optional[str],
    query: str,
    document: str,
    separator: str = TRAIN_SEPARATOR,
) -> str:
    """Qwen3 layout: the same ending, but the think block sits in the prompt and is masked out."""
    return _SHARED_HEAD + _fields(instruction, query, document, separator) + ASSISTANT_HEADER + THINK


@dataclass(frozen=True)
class Template:
    """A prompt layout.

    ``source`` is the part that is always masked out of the loss. ``cue`` is appended to it and is
    supervised, because in the v1 layout the model must learn to emit it. The serving prompt is
    ``source + cue``, so its last position is exactly the one whose logits predict the answer --
    which is what makes ``score_position`` well defined for both layouts.

    ``serve_separator`` is the field separator used when scoring; training always uses
    :data:`TRAIN_SEPARATOR`, as the v1 training data does.
    """

    name: str
    cue: str
    source: Callable[..., str]
    serve_separator: str = SERVE_SEPARATOR

    def build_source(
        self,
        instruction: Optional[str],
        query: str,
        document: str,
        separator: Optional[str] = None,
    ) -> str:
        return self.source(instruction, query, document, self.serve_separator if separator is None else separator)

    def build_prompt(self, instruction: Optional[str], query: str, document: str) -> str:
        """Serving prompt: everything up to but excluding the answer token."""
        return self.build_source(instruction, query, document) + self.cue

    def build_target(self, positive: bool) -> str:
        """Supervised text: the cue, the answer, and the end-of-turn token."""
        return self.cue + (ANSWER_YES if positive else ANSWER_NO) + END_OF_TURN


#: Yuanbao-Reranker v1 layout. The think block is the supervised cue, given back at serving time.
V1 = Template(name="v1", cue=THINK, source=_v1_source)

#: Official Qwen3-Reranker layout. The think block is already in the source and is not supervised.
QWEN3 = Template(name="qwen3", cue="", source=_qwen3_source, serve_separator=TRAIN_SEPARATOR)

TEMPLATES = {"v1": V1, "qwen3": QWEN3}

#: Template used when a caller does not name one explicitly.
DEFAULT_TEMPLATE = V1


def get_template(name: Optional[str] = None) -> Template:
    """Look a template up by name, defaulting to :data:`V1`."""
    if name is None:
        return DEFAULT_TEMPLATE
    try:
        return TEMPLATES[name]
    except KeyError:
        raise ValueError(f"unknown template {name!r}; expected one of {sorted(TEMPLATES)}") from None


def _answer_token(tokenizer, text: str) -> int:
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError(
            f"{text!r} must encode to exactly one token, got {len(ids)}: {ids}. "
            f"This tokenizer does not expose a single-token yes/no readout."
        )
    return ids[0]


def yes_no_ids(tokenizer) -> Tuple[int, int]:
    """Return ``(yes_id, no_id)`` for the given tokenizer."""
    return _answer_token(tokenizer, ANSWER_YES), _answer_token(tokenizer, ANSWER_NO)


def encode_pair(
    tokenizer,
    template: Template,
    instruction: Optional[str],
    query: str,
    document: str,
) -> List[int]:
    """Encode a pair for inference: the serving prompt, no answer."""
    return tokenizer.encode(
        template.build_prompt(instruction, query, document), add_special_tokens=False
    )


def encode_training_pair(
    tokenizer,
    template: Template,
    instruction: Optional[str],
    query: str,
    document: str,
    positive: bool,
) -> Tuple[List[int], List[int], int]:
    """Encode one candidate as ``(input_ids, labels, score_position)``.

    ``score_position`` is derived from the concatenation that produces ``input_ids`` rather than
    from a second tokenization of the prompt, so a BPE merge at the source/target boundary cannot
    shift it by one.
    """
    source_ids = tokenizer.encode(
        template.build_source(instruction, query, document, TRAIN_SEPARATOR),
        add_special_tokens=False,
    )
    target_ids = tokenizer.encode(template.build_target(positive), add_special_tokens=False)
    if len(target_ids) < 2:
        raise ValueError(
            f"target {template.build_target(positive)!r} encoded to {len(target_ids)} tokens; "
            f"expected at least the answer token and the end-of-turn token"
        )

    input_ids = list(source_ids) + list(target_ids)
    labels = [-100] * len(source_ids) + list(target_ids)
    # The answer token is second to last in the target; the logits that predict it sit one
    # position earlier.
    answer_index = len(input_ids) - 2
    return input_ids, labels, answer_index - 1


def margin_from_logits(logits: torch.Tensor, yes_id: int, no_id: int) -> torch.Tensor:
    """Relevance margin ``z_yes - z_no`` from a ``[rows, vocab]`` tensor."""
    picked = logits[:, [no_id, yes_id]].float()
    return picked[:, 1] - picked[:, 0]


def probability_from_margin(margin: torch.Tensor) -> torch.Tensor:
    """``P(yes) = sigmoid(margin)``, monotone in the margin and therefore rank preserving."""
    return torch.sigmoid(margin)
