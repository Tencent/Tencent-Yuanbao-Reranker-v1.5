"""The dtype keyword is version dependent, so pin the resolution logic."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import torch

from yuanbao_reranker._compat import _dtype_kwargs, load_causal_lm

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "yuanbao_reranker"


def test_dtype_keyword_matches_the_installed_transformers():
    import transformers

    major = int(transformers.__version__.split(".")[0])
    kwargs = _dtype_kwargs(torch.bfloat16)
    expected = "dtype" if major >= 5 else "torch_dtype"
    assert list(kwargs) == [expected]
    assert kwargs[expected] is torch.bfloat16


def test_no_hard_coded_dtype_keyword_outside_the_shim():
    """Every loader goes through the shim; a stray `torch_dtype=` kwarg breaks on transformers 5.

    A *local variable* named ``torch_dtype`` is harmless, so only the keyword form inside a
    call is flagged: ``torch_dtype=`` preceded by a comma or an opening parenthesis.
    """
    call_kwarg = re.compile(r"[(,]\s*torch_dtype\s*=")
    offenders = []
    for path in list(SRC.rglob("*.py")):
        if path.name == "_compat.py":
            continue
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            if call_kwarg.search(line):
                offenders.append(f"{path.relative_to(ROOT)}:{line_no}: {stripped}")
    assert not offenders, "hard-coded torch_dtype kwarg:\n" + "\n".join(offenders)


def test_load_causal_lm_accepts_attention_and_extra_kwargs(tmp_path):
    from transformers import Qwen3ForCausalLM

    from conftest import tiny_model_config

    torch.manual_seed(0)
    model = Qwen3ForCausalLM(tiny_model_config(layers=2))
    model.save_pretrained(tmp_path, safe_serialization=True)

    loaded = load_causal_lm(tmp_path, torch.float32, attn="sdpa")
    assert loaded.dtype == torch.float32
    assert loaded.config.num_hidden_layers == 2


def test_load_causal_lm_forwards_unknown_kwargs(tmp_path):
    from transformers import Qwen3ForCausalLM

    from conftest import tiny_model_config

    torch.manual_seed(0)
    model = Qwen3ForCausalLM(tiny_model_config(layers=2))
    model.save_pretrained(tmp_path, safe_serialization=True)

    loaded = load_causal_lm(tmp_path, torch.float32, device_map="cpu")
    assert next(loaded.parameters()).device.type == "cpu"
