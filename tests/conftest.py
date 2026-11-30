"""Shared fixtures.

The suite runs on CPU with no downloads: prompts are exercised with a character-level stand-in
tokenizer, and model-level tests build a four-layer random Qwen3 from a config.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

SPECIALS = {"yes": 1000, "no": 1001, "<|im_end|>": 1002, "<|im_start|>": 1003}
PAD_ID = 0
EOS_ID = 1
VOCAB_SIZE = 1024


class DummyTokenizer:
    """Character-level tokenizer good enough for prompt bookkeeping.

    ``yes``, ``no``, ``<|im_end|>`` and ``<|im_start|>`` map to single ids so that
    :func:`yuanbao_reranker.prompts.yes_no_ids` behaves as it does with a real Qwen tokenizer.
    Everything else is encoded one character at a time, deterministically.
    """

    pad_token_id = PAD_ID
    eos_token_id = EOS_ID
    padding_side = "left"

    def __init__(self) -> None:
        self.pad_token = "<pad>"
        self.eos_token = "<eos>"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = []
        index = 0
        while index < len(text):
            for token, token_id in SPECIALS.items():
                if text.startswith(token, index):
                    ids.append(token_id)
                    index += len(token)
                    break
            else:
                ids.append(2 + (ord(text[index]) % (VOCAB_SIZE - 4)))
                index += 1
        return ids

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        reverse = {v: k for k, v in SPECIALS.items()}
        chars = []
        for token_id in ids:
            token_id = int(token_id)
            if token_id in reverse:
                if not skip_special_tokens:
                    chars.append(reverse[token_id])
            elif token_id >= 2:
                chars.append(chr(32 + (token_id - 2) % 95))
        return "".join(chars)

    def __call__(self, text, add_special_tokens: bool = False):
        return {"input_ids": self.encode(text, add_special_tokens)}

    def __len__(self) -> int:
        return VOCAB_SIZE


@pytest.fixture()
def tokenizer() -> DummyTokenizer:
    return DummyTokenizer()


@pytest.fixture()
def groups_file(tmp_path: Path) -> Path:
    """A two-group jsonl with teacher scores, valid for every training code path."""
    path = tmp_path / "groups.jsonl"
    records = [
        {
            "instruction": "Given a web search query, retrieve relevant passages",
            "query": "what is the capital of china",
            "positive": "Beijing is the capital of China.",
            "negatives": [
                "Shanghai is a financial centre.",
                "Gravity attracts two bodies.",
                "Sourdough needs a long ferment.",
            ],
            "teacher_scores": [2.4, -1.1, 0.3, -3.7],
        },
        {
            "instruction": "Given a web search query, retrieve relevant passages",
            "query": "how to bake sourdough",
            "positive": "Mix flour and water and ferment overnight.",
            "negatives": [
                "The capital of China is Beijing.",
                "Rust needs iron and oxygen.",
                "A sonnet has fourteen lines.",
            ],
            "teacher_scores": [1.5, -0.9, 0.1, -2.2],
        },
    ]
    path.write_text(
        "\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8"
    )
    return path


def tiny_model_config(vocab_size: int = VOCAB_SIZE, layers: int = 4):
    """A minimal Qwen3 config that trains and runs on CPU in well under a second."""
    from transformers import Qwen3Config

    return Qwen3Config(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=2048,
        tie_word_embeddings=True,
    )
