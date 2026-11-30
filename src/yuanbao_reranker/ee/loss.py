"""Composition of the recovery objective.

For a group of four candidates the training signal combines two things:

* **external ranking** -- :func:`yuanbao_reranker.losses.ranking_loss` against teacher scores,
  applied at the deepest supervised depth;
* **prefix supervision** -- for every shallower supervised depth, the same ranking term plus
  alignment to the detached full-depth scores.

The alignment has two halves on purpose. An MSE fixes the absolute score scale, which pure
ranking leaves free; the Bernoulli KL focuses on margin errors near the decision boundary, where
``KL ~ 0.5 * p * (1 - p) * e**2``, and is nearly silent about pairs the full model already
separates confidently. Using either alone leaves a hole -- ranking can drift in scale, MSE
over-weights easy pairs.

Total loss for depths ``D`` and the full depth ``L``::

    L = main_weight * [ CE + kd_weight * R(s_L, t) ]
        + layer_weight * mean_{d in D} [ w_d * ( rank_w * R(s_d, t)
                                             + mse_w  * MSE(s_d, s_L.detach())
                                             + kl_w   * KL(p_L.detach(), p_d) ) ]

``w_d`` comes from :func:`yuanbao_reranker.ee.config.layer_weights` and is normalized to mean 1,
so ``layer_weight`` reads directly as the overall strength of the prefix objective.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch

from ..losses import bernoulli_kl, ranking_loss, score_mse


def as_groups(tensor: torch.Tensor) -> torch.Tensor:
    """Reshape a flattened margin vector into ``[groups, 4]``.

    The loss helpers are written for one group per row, while the model produces a flat
    ``[groups * 4]`` vector. Normalising here means callers never have to remember which shape a
    given entry point wants.
    """
    if tensor.dim() == 1:
        return tensor.reshape(-1, 4)
    return tensor


@dataclass
class LossBreakdown:
    """Per-component values, for logging. All tensors detached except ``total``."""

    ce: float
    final_rank: float
    prefix_rank: float
    prefix_mse: float
    prefix_kl: float
    total: torch.Tensor


def prefix_loss(
    student: torch.Tensor,
    teacher_scores: Optional[torch.Tensor],
    full_depth: torch.Tensor,
    rank_weight: float = 1.0,
    mse_weight: float = 0.02,
    kl_weight: float = 0.08,
) -> torch.Tensor:
    """Ranking plus alignment for a single shallower exit."""
    student = as_groups(student)
    full_depth = as_groups(full_depth)

    total = student.new_zeros(())
    if rank_weight > 0 and teacher_scores is not None:
        total = total + rank_weight * ranking_loss(student, teacher_scores)
    if mse_weight > 0:
        total = total + mse_weight * score_mse(student, full_depth)
    if kl_weight > 0:
        total = total + kl_weight * bernoulli_kl(
            torch.sigmoid(full_depth), torch.sigmoid(student)
        )
    return total


def combine(
    ce: torch.Tensor,
    full_depth: torch.Tensor,
    exits: Dict[int, torch.Tensor],
    teacher_scores: Optional[torch.Tensor],
    weights: Dict[int, float],
    main_weight: float = 1.0,
    layer_weight: float = 1.0,
    kd_weight: float = 0.1,
    rank_weight: float = 1.0,
    mse_weight: float = 0.02,
    kl_weight: float = 0.08,
) -> LossBreakdown:
    """Assemble the full recovery loss.

    ``exits`` maps a 0-based depth to its margin tensor ``[groups]``. ``weights`` must cover every
    depth in ``exits``; anything missing is treated as zero.
    """
    full_depth = as_groups(full_depth)
    detached = full_depth.detach()
    teacher_scores = None if teacher_scores is None else as_groups(teacher_scores)

    total = main_weight * ce
    final_rank = full_depth.new_zeros(())
    if kd_weight > 0 and teacher_scores is not None:
        final_rank = ranking_loss(full_depth, teacher_scores)
        total = total + main_weight * kd_weight * final_rank

    prefix_rank = full_depth.new_zeros(())
    prefix_mse = full_depth.new_zeros(())
    prefix_kl = full_depth.new_zeros(())

    if exits and layer_weight > 0:
        parts = []
        for depth in sorted(exits):
            weight = weights.get(depth, 0.0)
            if weight == 0.0:
                continue
            student = as_groups(exits[depth])
            if rank_weight > 0 and teacher_scores is not None:
                rank_term = ranking_loss(student, teacher_scores)
                prefix_rank = prefix_rank + rank_term
            else:
                rank_term = student.new_zeros(())
            mse_term = score_mse(student, detached)
            kl_term = bernoulli_kl(torch.sigmoid(detached), torch.sigmoid(student))
            prefix_mse = prefix_mse + mse_term
            prefix_kl = prefix_kl + kl_term
            parts.append(
                weight
                * (
                    rank_weight * rank_term
                    + mse_weight * mse_term
                    + kl_weight * kl_term
                )
            )
        if parts:
            total = total + layer_weight * (torch.stack(parts).mean())
            n = float(len(parts))
            prefix_rank = prefix_rank / n
            prefix_mse = prefix_mse / n
            prefix_kl = prefix_kl / n

    return LossBreakdown(
        ce=float(ce.detach()),
        final_rank=float(final_rank.detach()),
        prefix_rank=float(prefix_rank.detach()),
        prefix_mse=float(prefix_mse.detach()),
        prefix_kl=float(prefix_kl.detach()),
        total=total,
    )
