"""The equivalence checks must not compare reduced-precision output against 1e-4.

Both `score --self-check` and `export --check-data` reach the shared readout through a different
matmul shape than the path they are compared against, so a bf16 run differs by one ULP of the
`lm_head` output (~3e-2 on the margin). Those were real false failures on a GPU box.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from yuanbao_reranker.export import check_dtype  # noqa: E402
from yuanbao_reranker.score import _CHECK_TOLERANCE  # noqa: E402


def test_tight_tolerance_forces_fp32():
    assert check_dtype(1e-4, cuda=True) is torch.float32
    assert check_dtype(1e-4, cuda=False) is torch.float32
    assert check_dtype(1e-3, cuda=True) is torch.float32


def test_loose_tolerance_may_use_bf16_on_gpu_only():
    assert check_dtype(5e-2, cuda=True) is torch.bfloat16
    assert check_dtype(5e-2, cuda=False) is torch.float32


def test_self_check_tolerance_grows_with_rounding():
    fp32 = _CHECK_TOLERANCE[torch.float32]
    fp16 = _CHECK_TOLERANCE[torch.float16]
    bf16 = _CHECK_TOLERANCE[torch.bfloat16]
    assert fp32 == pytest.approx(1e-4)
    assert fp32 < fp16 < bf16
    # bf16 keeps 8 mantissa bits; a margin near 16 steps by 0.125, i.e. ~0.03 in probability.
    assert bf16 >= 2e-2
