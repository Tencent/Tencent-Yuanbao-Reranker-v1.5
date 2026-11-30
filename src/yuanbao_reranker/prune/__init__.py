"""Structured pruning.

    calib       materialise a calibration set from your own corpus
    importance  WANDA / SparseGPT channel saliency, then slice the FFN in one pass
    ffn         FFN only (rows of gate/up, columns of down)
    head        KV head groups only
    ffn_head    FFN and KV heads from a single calibration pass
    verify      shape, parameter-count and forward-pass validation

Depth is not pruned here: it is supervised during recovery and then dropped by
:mod:`yuanbao_reranker.export`, because a truncated block cannot be trained back.

Every module is standalone and can be run as ``python -m yuanbao_reranker.prune.<name>``.
"""

from __future__ import annotations
