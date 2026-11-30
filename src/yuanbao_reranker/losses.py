"""Ranking objective.

One 1:3 group is one instruction/query with a positive candidate and three negatives, scored as
margins :math:`s \\in \\mathbb{R}^4`. Supervising the six within-group pairs teaches relative
order directly, which is what a reranker is actually consumed for, and it does so without
constraining the absolute score scale.

The gap is **capped** at :data:`MAX_GAP` and only the *direction* of each teacher pair is
transferred. A cap stops a single confidently-ranked pair from dominating the batch, and using
the direction rather than the value keeps the objective usable against teachers whose scores are
not on a comparable scale.

Groups whose teacher disagrees with the positive label, and pairs whose teacher gap is below
:data:`TIE_EPSILON`, are masked out: the first would teach an ordering that contradicts the
label, the second carries no reliable preference.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F

TIE_EPSILON = 0.2
MAX_GAP = 4.0


def ranking_loss(
    student: torch.Tensor,
    teacher: torch.Tensor,
    tie_epsilon: float = TIE_EPSILON,
    max_gap: float = MAX_GAP,
    group_weight: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Capped minimum-gap hinge over within-group pairs.

    Parameters
    ----------
    student, teacher
        ``[groups, 4]`` margins with the positive candidate at index 0.
    tie_epsilon
        Pairs whose teacher gap is not strictly greater than this are ignored.
    max_gap
        Cap applied to the teacher gap, so every satisfied pair eventually contributes zero.
    group_weight
        Optional ``[groups]`` multiplier applied to each group's contribution. Invalid groups are
        already excluded internally, so this is for down-weighting a group rather than masking it;
        the denominator counts valid pairs regardless, so scaling every weight scales the loss.

    Returns
    -------
    Scalar loss. Invalid groups contribute zero, and a batch with no valid pair yields ``0.0``
    (still connected to ``student``, so autograd is safe).
    """
    if student.shape != teacher.shape:
        raise ValueError(f"student {tuple(student.shape)} != teacher {tuple(teacher.shape)}")
    if student.dim() != 2 or student.shape[1] != 4:
        raise ValueError(f"expected [groups, 4] margins, got {tuple(student.shape)}")

    teacher = teacher.detach().float()
    student = student.float()

    # A group is usable only when the teacher ranks the labelled positive first.
    teacher_valid = teacher[:, 0] >= teacher[:, 1:].max(dim=1).values
    teacher_valid = teacher_valid.float()

    rows, cols = student.shape
    pair_idx = [(a, b) for a in range(cols) for b in range(a + 1, cols)]

    total = student.new_zeros(())
    count = student.new_zeros(())

    for a, b in pair_idx:
        gap = teacher[:, a] - teacher[:, b]
        keep = gap.abs() > tie_epsilon                     # no reliable preference
        if not bool(keep.any()):
            continue

        # Orient the student separation the way the teacher orders the pair.
        direction = torch.sign(gap)
        separation = direction * (student[:, a] - student[:, b])
        target = gap.abs().clamp(max=max_gap)

        hinge = F.relu(target - separation)
        validity = keep.float() * teacher_valid
        weight = validity
        if group_weight is not None:
            weight = weight * group_weight.to(weight.device).float()

        total = total + (hinge * weight).sum()
        # The denominator counts *valid* pairs, not weighted ones: normalising by the weighted sum
        # would cancel the multiplier and make group_weight a no-op.
        count = count + validity.sum()

    if float(count) == 0.0:
        return student.sum() * 0.0
    return total / count


def bernoulli_kl(teacher_prob: torch.Tensor, student_prob: torch.Tensor) -> torch.Tensor:
    """``KL(Bern(teacher) || Bern(student))``, averaged over the batch.

    For a small margin error ``e`` this is ``0.5 * p * (1 - p) * e**2``, so it weights mistakes
    most strongly near the decision boundary and barely penalises confidently-equal pairs -- the
    behaviour wanted when aligning a shallower prefix to a full-depth teacher. Clamped to keep
    ``log`` finite, since ``sigmoid`` saturates to exactly 0 and 1 in bf16.
    """
    p = teacher_prob.detach().clamp(1e-6, 1 - 1e-6)
    q = student_prob.clamp(1e-6, 1 - 1e-6)
    return (p * (p / q).log() + (1 - p) * ((1 - p) / (1 - q)).log()).mean()


def score_mse(student: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
    """Squared error against a detached teacher margin, averaged over the batch."""
    return ((student.float() - teacher.detach().float()) ** 2).mean()
