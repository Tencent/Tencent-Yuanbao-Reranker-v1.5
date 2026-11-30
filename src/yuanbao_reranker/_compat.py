"""Compatibility shim for the ``from_pretrained`` dtype keyword.

transformers 4.x spells it ``torch_dtype``; 5.x renamed it to ``dtype``. Passing the wrong one is
a deprecation warning today and an error later, so the name is resolved once from the installed
version rather than hard-coded.
"""

from __future__ import annotations

from typing import Any, Dict

import torch


def _dtype_kwargs(dtype: torch.dtype) -> Dict[str, Any]:
    """Return the ``from_pretrained`` keyword that selects ``dtype``."""
    import transformers

    try:
        major = int(transformers.__version__.split(".")[0])
    except (AttributeError, ValueError):
        major = 4
    return {"dtype" if major >= 5 else "torch_dtype": dtype}


def load_causal_lm(path, dtype: torch.dtype, attn: str | None = None, **kwargs):
    """``AutoModelForCausalLM.from_pretrained`` with the dtype keyword resolved."""
    from transformers import AutoModelForCausalLM

    options = dict(kwargs)
    options.update(_dtype_kwargs(dtype))
    options.setdefault("trust_remote_code", True)
    if attn:
        options["attn_implementation"] = attn
    return AutoModelForCausalLM.from_pretrained(str(path), **options)


__all__ = ["_dtype_kwargs", "load_causal_lm"]
