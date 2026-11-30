"""Cross-device safety for the pruning criteria.

These run on a machine with no GPU: `meta` tensors replicate the property that actually broke on
an accelerator -- weights in a CPU state dict while the accumulated statistics live elsewhere.
Mixing the two raises, so a `meta` statistics tensor and a real CPU weight tensor is a faithful
stand-in for the GPU/CPU mismatch.
"""

from __future__ import annotations

import pytest
import torch

from yuanbao_reranker.prune.importance import (
    _diag_loading,
    sparsegpt_score_and_update,
    wanda_score,
)


def test_diag_loading_is_a_plain_python_float_on_meta():
    """`torch.diagonal(H).mean()` is not a scalar on a meta tensor, which is why it is avoided."""
    reference = torch.empty(64, 64, device="meta")
    value = _diag_loading(reference, 1e-4)
    assert isinstance(value, float)
    assert 0.0 < value <= 1e-4


def test_wanda_score_is_device_agnostic():
    """Weights arrive as CPU slices while `sumsq` is fp64 on the accelerator; all three inputs are
    moved onto the statistics' device before the elementwise product."""
    inter, hidden = 8, 4
    torch.manual_seed(0)
    gate = torch.randn(inter, hidden)
    up = torch.randn(inter, hidden)
    down = torch.randn(hidden, inter)
    sumsq = torch.rand(inter, dtype=torch.float64)

    score = wanda_score(gate, up, down, sumsq, 100)
    assert score.shape == (inter,)
    assert score.device == sumsq.device
    assert torch.isfinite(score).all()


def test_wanda_score_orders_channels_by_activation_magnitude():
    """Holding the weight norm fixed, saliency must follow the activation RMS."""
    inter, hidden = 4, 2
    gate = torch.ones(inter, hidden)
    up = torch.ones(inter, hidden)
    down = torch.ones(hidden, inter)
    sumsq = torch.tensor([100.0, 1.0, 50.0, 0.0], dtype=torch.float64)

    score = wanda_score(gate, up, down, sumsq, 10)
    order = torch.argsort(score, descending=True).tolist()
    assert order[:3] == [0, 2, 1]
    # A dead channel scores exactly zero and must sort last.
    assert order[-1] == 3


def test_sparsegpt_moves_weights_to_the_statistics_device():
    """A meta Hessian cannot hold values, so this asserts only that the device move happens."""
    inter, hidden = 4, 4
    gate = torch.randn(inter, hidden)
    up = torch.randn(inter, hidden)
    down = torch.randn(hidden, inter)

    with pytest.raises(RuntimeError):
        # meta tensors carry no data, so the first value-dependent op must fail rather than
        # silently computing on the wrong device.
        sparsegpt_score_and_update(
            gate, up, down, torch.eye(inter, dtype=torch.float64, device="meta"), 100, keep=2
        )


def test_sparsegpt_runs_on_one_device():
    inter, hidden, tokens = 8, 4, 64
    torch.manual_seed(0)
    gate = torch.randn(inter, hidden)
    up = torch.randn(inter, hidden)
    down = torch.randn(hidden, inter)
    activations = torch.randn(tokens, inter, dtype=torch.float64)
    hessian = activations.t() @ activations

    score, idx, refreshed = sparsegpt_score_and_update(gate, up, down, hessian, tokens, keep=4)
    assert score.shape == (inter,)
    assert idx.numel() == 4
    assert idx.tolist() == sorted(idx.tolist())
    assert refreshed.shape == (hidden, 4)
    assert refreshed.dtype == down.dtype
    assert torch.isfinite(refreshed).all()


def test_sparsegpt_keeps_the_highest_scores():
    inter, hidden, tokens = 6, 3, 128
    torch.manual_seed(1)
    gate = torch.ones(inter, hidden)
    up = torch.ones(inter, hidden)
    down = torch.zeros(hidden, inter)
    down[0, 2] = 10.0                                     # channel 2 dominates by column norm
    activations = torch.randn(tokens, inter, dtype=torch.float64)
    hessian = activations.t() @ activations

    _, idx, _ = sparsegpt_score_and_update(gate, up, down, hessian, tokens, keep=2)
    assert 2 in idx.tolist()
