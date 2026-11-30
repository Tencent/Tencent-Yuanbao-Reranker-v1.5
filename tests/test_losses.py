"""The ranking term is hand-checkable on a single group, so check it by hand."""

from __future__ import annotations

import pytest
import torch

from yuanbao_reranker.losses import (
    MAX_GAP,
    TIE_EPSILON,
    bernoulli_kl,
    ranking_loss,
    score_mse,
)


def test_zero_when_the_student_already_matches_the_teacher():
    teacher = torch.tensor([[2.0, 1.0, 0.0, -1.0]])
    student = torch.tensor([[8.0, 4.0, 2.0, -3.0]])          # every gap exceeds the cap
    assert float(ranking_loss(student, teacher)) == pytest.approx(0.0, abs=1e-6)


def test_hand_computed_value():
    """teacher gaps 1/2/3/1/2/1, student all zero -> hinges equal the gaps, mean over 6 pairs."""
    teacher = torch.tensor([[2.0, 1.0, 0.0, -1.0]])
    student = torch.zeros(1, 4)
    expected = (1 + 2 + 3 + 1 + 2 + 1) / 6
    assert float(ranking_loss(student, teacher)) == pytest.approx(expected, rel=1e-5)


def test_gap_is_capped():
    teacher = torch.tensor([[100.0, 0.0, 0.0, 0.0]])
    student = torch.zeros(1, 4)
    per_pair = MAX_GAP
    # Three pairs involve the positive; the negatives are tied so only those count.
    assert float(ranking_loss(student, teacher)) == pytest.approx(per_pair, rel=1e-5)


def test_group_with_a_conflicting_teacher_is_ignored():
    """Teacher ranks a negative above the labelled positive, so the group carries no signal."""
    teacher = torch.tensor([[0.0, 5.0, 1.0, -1.0]])
    student = torch.zeros(1, 4)
    assert float(ranking_loss(student, teacher)) == pytest.approx(0.0, abs=1e-6)


def test_near_tied_teacher_pairs_are_ignored():
    teacher = torch.tensor([[1.0, 1.0 + TIE_EPSILON / 2, 1.0, 1.0]])
    student = torch.zeros(1, 4)
    assert float(ranking_loss(student, teacher)) == pytest.approx(0.0, abs=1e-6)


def test_direction_follows_the_teacher_not_the_index_order():
    """Pair (1, 2) is ordered backwards by the teacher, so the hinge compares negated margins."""
    teacher = torch.tensor([[3.0, 0.0, 2.0, -1.0]])
    student = torch.tensor([[0.0, 2.0, 0.0, 0.0]])          # s1 > s2, teacher says the opposite
    loss = float(ranking_loss(student, teacher))
    assert loss > 0.0


def test_no_valid_pair_returns_zero_with_gradient():
    teacher = torch.zeros(1, 4)                               # everything tied
    student = torch.zeros(1, 4, requires_grad=True)
    loss = ranking_loss(student, teacher)
    assert float(loss) == 0.0
    loss.backward()
    assert student.grad is not None


def test_group_weight_scales_the_result():
    teacher = torch.tensor([[2.0, 1.0, 0.0, -1.0]])
    student = torch.zeros(1, 4)
    plain = float(ranking_loss(student, teacher))
    halved = float(ranking_loss(student, teacher, group_weight=torch.tensor([0.5])))
    assert halved == pytest.approx(plain * 0.5, rel=1e-5)


def test_shape_validation():
    with pytest.raises(ValueError):
        ranking_loss(torch.zeros(2, 4), torch.zeros(2, 5))
    with pytest.raises(ValueError):
        ranking_loss(torch.zeros(2, 3), torch.zeros(2, 3))


def test_kl_focuses_near_the_boundary():
    """KL ~ 0.5 * p * (1 - p) * e**2, so the same margin error weighs more when p is near 0.5."""
    error = 0.1
    near = float(bernoulli_kl(torch.sigmoid(torch.tensor([0.0])),
                              torch.sigmoid(torch.tensor([error]))))
    far = float(bernoulli_kl(torch.sigmoid(torch.tensor([4.6])),
                             torch.sigmoid(torch.tensor([4.6 + error]))))
    assert near > far


def test_kl_is_zero_for_identical_inputs():
    value = torch.tensor([0.3, -1.2, 2.0])
    assert float(bernoulli_kl(torch.sigmoid(value), torch.sigmoid(value))) == pytest.approx(
        0.0, abs=1e-6
    )


def test_score_mse_matches_manual_computation():
    student = torch.tensor([1.0, 2.0])
    teacher = torch.tensor([0.0, 4.0])
    assert float(score_mse(student, teacher)) == pytest.approx((1.0 + 4.0) / 2)


def test_teacher_is_detached():
    teacher = torch.tensor([[2.0, 1.0, 0.0, -1.0]], requires_grad=True)
    student = torch.zeros(1, 4, requires_grad=True)
    ranking_loss(student, teacher).backward()
    assert teacher.grad is None
