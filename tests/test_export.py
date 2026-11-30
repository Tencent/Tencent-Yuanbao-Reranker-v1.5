"""Depth truncation must reproduce the prefix score exactly, which is the whole claim."""

from __future__ import annotations

import json

import pytest
import torch

from yuanbao_reranker.export import layer_of, truncate
from yuanbao_reranker.ee import ExitCapture
from yuanbao_reranker.prompts import yes_no_ids

from conftest import DummyTokenizer, tiny_model_config


@pytest.fixture()
def tiny_checkpoint(tmp_path):
    from transformers import Qwen3ForCausalLM

    torch.manual_seed(0)
    model = Qwen3ForCausalLM(tiny_model_config(layers=6)).eval()
    folder = tmp_path / "source"
    model.save_pretrained(folder, safe_serialization=True)
    return folder


def test_layer_of():
    assert layer_of("model.layers.7.mlp.down_proj.weight") == 7
    assert layer_of("model.embed_tokens.weight") is None
    assert layer_of("lm_head.weight") is None


def test_truncate_keeps_the_prefix_and_rewrites_the_config(tiny_checkpoint, tmp_path):
    out = tmp_path / "cut"
    summary = truncate(tiny_checkpoint, out, depth=3)
    assert summary["source_depth"] == 6
    assert summary["dropped_tensors"] > 0

    config = json.loads((out / "config.json").read_text())
    assert config["num_hidden_layers"] == 3

    from safetensors.torch import load_file

    tensors = load_file(str(out / "model.safetensors"))
    assert all(layer_of(key) is None or layer_of(key) < 3 for key in tensors)
    # Embedding, final norm and the readout must survive: they are what makes the export equal.
    # A tied model stores the readout as embed_tokens, so lm_head is absent by design.
    assert any("embed_tokens" in key for key in tensors)
    assert any("norm.weight" in key for key in tensors)
    assert any("lm_head" in key for key in tensors) or config.get("tie_word_embeddings")


def test_truncate_refuses_an_existing_directory(tiny_checkpoint, tmp_path):
    out = tmp_path / "cut"
    truncate(tiny_checkpoint, out, depth=3)
    with pytest.raises(FileExistsError):
        truncate(tiny_checkpoint, out, depth=2)


def test_depth_bounds_are_validated(tiny_checkpoint, tmp_path):
    with pytest.raises(ValueError):
        truncate(tiny_checkpoint, tmp_path / "a", depth=0)
    with pytest.raises(ValueError):
        truncate(tiny_checkpoint, tmp_path / "b", depth=6)


def test_exported_model_reproduces_the_prefix(tiny_checkpoint, tmp_path):
    """The exported model must equal the source's exit at ``depth - 1``, to float noise."""
    from transformers import AutoModelForCausalLM

    depth = 3
    out = tmp_path / "cut"
    truncate(tiny_checkpoint, out, depth=depth)

    source = AutoModelForCausalLM.from_pretrained(str(tiny_checkpoint), dtype=torch.float32).eval()
    exported = AutoModelForCausalLM.from_pretrained(str(out), dtype=torch.float32).eval()

    tokenizer = DummyTokenizer()
    yes_id, no_id = yes_no_ids(tokenizer)
    ids = torch.randint(2, 999, (3, 9))
    mask = torch.ones_like(ids)

    with torch.inference_mode():
        with ExitCapture(source, [depth - 1]) as capture:
            source(input_ids=ids, attention_mask=mask)
        prefix_logits = capture.head(capture.norm(capture.hidden[depth - 1]))
        prefix = prefix_logits[:, [no_id, yes_id]].float().diff(dim=1).squeeze(1)

        full = exported(input_ids=ids, attention_mask=mask).logits
        exported_margin = full[:, -1, [no_id, yes_id]].float().diff(dim=1).squeeze(1)

    assert torch.allclose(prefix, exported_margin, atol=1e-5), (
        "the truncated model does not reproduce the prefix it was trained on"
    )


def test_layer_types_are_truncated_with_the_weights(tmp_path):
    """A per-layer list left at the old length makes transformers refuse to load."""
    from transformers import Qwen3ForCausalLM

    torch.manual_seed(0)
    model = Qwen3ForCausalLM(tiny_model_config(layers=4)).eval()
    source = tmp_path / "src"
    model.save_pretrained(source, safe_serialization=True)

    config = json.loads((source / "config.json").read_text())
    config["layer_types"] = ["full_attention"] * 4
    (source / "config.json").write_text(json.dumps(config), encoding="utf-8")

    out = tmp_path / "cut"
    truncate(source, out, depth=2)
    trimmed = json.loads((out / "config.json").read_text())
    assert trimmed["layer_types"] == ["full_attention"] * 2
