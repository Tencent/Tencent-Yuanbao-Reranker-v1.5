"""Early-exit / prefix supervision.

An early exit here is **not** a new head: it reuses the backbone's own final norm and its tied
``lm_head``. Two consequences follow, and both matter:

* nothing is added to the parameter count, so an exit cannot change what the model is;
* the exit at the last layer reproduces the full-model score *exactly*, which makes it a cheap
  assertion that the hook is wired correctly. That assertion lives in
  ``yuanbao_reranker.score --self-check``, which pins the check to fp32 and applies a per-dtype
  tolerance; a raw float difference is not comparable across precisions.

During recovery the same mechanism serves two purposes:

* **layer pruning** -- supervise the prefix at depth ``D`` while the full-depth model is still
  present, then truncate. The prefix is a training target, not an inference feature.
* **early exit** -- supervise several depths and keep the full-depth model, so a server can
  answer from whichever exit it can afford.

Both are the same code path with a different set of depths.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import torch


def unwrap(model):
    """Strip ``.module`` wrappers (DataParallel / DeepSpeed / DDP) down to the real model."""
    seen = set()
    while hasattr(model, "module") and id(model) not in seen:
        seen.add(id(model))
        model = model.module
    return model


def resolve_backbone(model):
    """Return the object exposing ``.layers`` / ``.norm`` / ``.lm_head``."""
    root = unwrap(model)
    for candidate in (getattr(root, "model", None), root):
        if candidate is None:
            continue
        layers = getattr(candidate, "layers", None)
        head = getattr(root, "lm_head", None)
        if layers is not None and head is not None:
            return candidate, head
    raise ValueError(
        "cannot locate .layers and .lm_head; the model must be a Qwen3-style CausalLM"
    )


def num_layers(model) -> int:
    backbone, _ = resolve_backbone(model)
    return len(backbone.layers)


class ExitCapture:
    """Capture the hidden state at the decision position for a set of depths.

    Depths are **0-based** and refer to ``backbone.layers[i]``, matching
    ``config.num_hidden_layers - 1`` for the last layer. Only one position per row is kept, so
    the cost is ``[rows, dim]`` per exit rather than a copy of the whole sequence.
    """

    def __init__(self, model, layer_indices: List[int]):
        self.model = model
        self.backbone, self.head = resolve_backbone(model)
        self.norm = getattr(self.backbone, "norm", None)
        if self.norm is None:
            raise ValueError("backbone has no .norm; the exit scoring path needs one")

        depth = len(self.backbone.layers)
        for index in layer_indices:
            if not 0 <= index < depth:
                raise ValueError(f"exit layer {index} out of range [0, {depth - 1}]")

        self.layer_indices = sorted(set(layer_indices))
        self.hidden: Dict[int, torch.Tensor] = {}
        self._handles: List[torch.utils.hooks.RemovableHandle] = []

    def _hook(self, index: int):
        def capture(_module, _inputs, output):
            tensor = output[0] if isinstance(output, tuple) else output
            self.hidden[index] = tensor[:, -1, :]

        return capture

    def __enter__(self) -> "ExitCapture":
        for index in self.layer_indices:
            self._handles.append(
                self.backbone.layers[index].register_forward_hook(self._hook(index))
            )
        return self

    def __exit__(self, *_exc) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def missing(self) -> List[int]:
        return [index for index in self.layer_indices if index not in self.hidden]


def score_exits(
    model,
    hidden: Dict[int, torch.Tensor],
    yes_id: int,
    no_id: int,
) -> Dict[int, torch.Tensor]:
    """Project captured hidden states to margins, keyed by layer index."""
    backbone, head = resolve_backbone(model)
    norm = backbone.norm
    out: Dict[int, torch.Tensor] = {}
    for index, state in hidden.items():
        logits = head(norm(state))
        out[index] = logits[:, [no_id, yes_id]].float().diff(dim=1).squeeze(1)
    return out
