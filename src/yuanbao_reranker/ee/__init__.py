"""Prefix and early-exit supervision.

An exit reuses the backbone's final norm and tied ``lm_head``, so it adds no parameters. The same
mechanism covers two deliverables from one training run:

* **layer pruning** -- supervise a deeper-shallow prefix, then truncate the suffix with
  :mod:`yuanbao_reranker.export`. The prefix becomes the model.
* **early exit** -- supervise several depths and keep full depth, so serving can pick an exit.

Nothing in this package allocates parameters or changes the forward signature.
"""

from .config import EEConfig, layer_weights
from .exit import ExitCapture, num_layers, resolve_backbone, score_exits, unwrap
from .loss import LossBreakdown, combine, prefix_loss

__all__ = [
    "EEConfig",
    "ExitCapture",
    "LossBreakdown",
    "combine",
    "layer_weights",
    "num_layers",
    "prefix_loss",
    "resolve_backbone",
    "score_exits",
    "unwrap",
]
