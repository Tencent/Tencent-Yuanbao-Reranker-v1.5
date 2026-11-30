"""Prefix supervision: weight schedules, validation, and the zero-parameter guarantee."""

from __future__ import annotations

import pytest
import torch

from yuanbao_reranker.ee import EEConfig, ExitCapture, layer_weights, num_layers, score_exits
from yuanbao_reranker.ee.loss import combine, prefix_loss
from yuanbao_reranker.prompts import yes_no_ids

from conftest import DummyTokenizer, tiny_model_config


def test_uniform_weights_normalise_to_mean_one():
    assert layer_weights([17]) == {17: 1.0}
    assert layer_weights([23, 27, 31]) == {23: 1.0, 27: 1.0, 31: 1.0}


def test_linear_weights_grow_with_depth():
    weights = layer_weights([23, 27, 31], "linear")
    assert weights[23] < weights[27] < weights[31]
    assert sum(weights.values()) / len(weights) == pytest.approx(1.0)


def test_unknown_schedule_fails():
    with pytest.raises(ValueError, match="unknown schedule"):
        layer_weights([1, 2], "cosine")


def test_disabled_config_needs_no_depths():
    EEConfig(enabled=False, layer_indices=[]).validate(28)


def test_enabled_config_requires_depths():
    with pytest.raises(ValueError, match="layer_indices is empty"):
        EEConfig(enabled=True, layer_indices=[]).validate(28)


def test_teacher_depth_cannot_be_an_exit():
    """The last layer is the teacher, so supervising it as an exit would double count."""
    with pytest.raises(ValueError, match="the last layer"):
        EEConfig(enabled=True, layer_indices=[27]).validate(28)


def test_out_of_range_depth_is_rejected():
    with pytest.raises(ValueError, match="the last layer"):
        EEConfig(enabled=True, layer_indices=[40]).validate(28)


def test_comment_keys_are_ignored():
    config = EEConfig.from_dict({"_note": "hello", "enabled": True, "layer_indices": [3]})
    assert config.layer_indices == [3]


def test_unknown_key_fails():
    with pytest.raises(ValueError, match="unknown ee keys"):
        EEConfig.from_dict({"layer_indicies": [3]})


def test_prefix_loss_is_zero_when_the_exit_matches_its_teacher():
    full = torch.tensor([2.0, -1.0, 0.5, 3.0])
    loss = prefix_loss(full.clone(), None, full, rank_weight=0.0, mse_weight=0.02, kl_weight=0.08)
    assert float(loss) == pytest.approx(0.0, abs=1e-6)


def test_combine_grows_with_a_mismatched_exit():
    full = torch.tensor([2.0, -1.0, 0.5, 3.0])
    teacher = torch.tensor([2.0, -1.0, 0.5, 3.0])
    aligned = combine(torch.tensor(1.0), full, {3: full.clone()}, teacher, {3: 1.0})
    misaligned = combine(torch.tensor(1.0), full, {3: -full.clone()}, teacher, {3: 1.0})
    assert float(misaligned.total) > float(aligned.total)


def test_disabled_ee_matches_plain_ce():
    full = torch.tensor([1.0, 0.0, -1.0, 2.0])
    result = combine(
        ce=torch.tensor(0.7),
        full_depth=full,
        exits={},
        teacher_scores=None,
        weights={},
        layer_weight=0.0,
        kd_weight=0.0,
    )
    assert float(result.total) == pytest.approx(0.7)


@pytest.fixture()
def tiny_model():
    from transformers import Qwen3ForCausalLM

    torch.manual_seed(0)
    return Qwen3ForCausalLM(tiny_model_config(layers=4)).eval()


def test_exit_adds_no_parameters(tiny_model):
    before = sum(p.numel() for p in tiny_model.parameters())
    with ExitCapture(tiny_model, [1, 2]):
        pass
    assert sum(p.numel() for p in tiny_model.parameters()) == before


def test_depth_and_hook_capture(tiny_model):
    assert num_layers(tiny_model) == 4
    tokenizer = DummyTokenizer()
    yes_id, no_id = yes_no_ids(tokenizer)
    ids = torch.randint(0, 1000, (2, 7))
    with ExitCapture(tiny_model, [1, 3]) as capture:
        tiny_model(input_ids=ids)
    assert capture.missing() == []
    margins = score_exits(tiny_model, capture.hidden, yes_id, no_id)
    assert set(margins) == {1, 3}
    assert margins[1].shape == (2,)


def test_last_layer_exit_equals_the_full_model(tiny_model):
    """The assertion behind 'no parameter is added': the deepest exit is the model."""
    yes_id, no_id = yes_no_ids(DummyTokenizer())
    ids = torch.randint(0, 1000, (2, 6))
    with ExitCapture(tiny_model, [3]) as capture:
        out = tiny_model(input_ids=ids)
    full = out.logits[:, -1, [no_id, yes_id]].float().diff(dim=1).squeeze(1)
    early = score_exits(tiny_model, capture.hidden, yes_id, no_id)[3]
    assert torch.allclose(full, early, atol=1e-5)


def test_bad_depth_is_rejected_up_front(tiny_model):
    with pytest.raises(ValueError, match="out of range"):
        ExitCapture(tiny_model, [9])
