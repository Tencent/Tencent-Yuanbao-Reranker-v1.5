"""One real forward, backward and optimiser step on CPU.

This is the check that the objective is wired end to end: the collator output reaches the model,
the exit capture sees the layers it was asked for, and a step actually changes a weight.
"""

from __future__ import annotations

import pytest
import torch

from yuanbao_reranker.data import GroupCollator, GroupDataset
from yuanbao_reranker.ee import EEConfig, layer_weights
from yuanbao_reranker.prompts import yes_no_ids
from yuanbao_reranker.train import TrainConfig, compute_loss

from conftest import DummyTokenizer, tiny_model_config


@pytest.fixture()
def setup(groups_file):
    from transformers import Qwen3ForCausalLM

    torch.manual_seed(0)
    tokenizer = DummyTokenizer()
    model = Qwen3ForCausalLM(tiny_model_config(layers=4)).train()
    dataset = GroupDataset(groups_file, tokenizer, max_length=1024)
    collator = GroupCollator(tokenizer, need_teacher=True)
    batch = collator([dataset[0], dataset[1]])
    yes_id, no_id = yes_no_ids(tokenizer)
    return model, batch, yes_id, no_id


def _config(**ee_kwargs) -> TrainConfig:
    return TrainConfig(
        model="unused",
        data="unused",
        output_dir="unused",
        ee=EEConfig(**ee_kwargs),
    )


def test_step_without_exits_is_finite(setup):
    model, batch, yes_id, no_id = setup
    cfg = _config(enabled=False)
    out = compute_loss(model, batch, cfg, {}, yes_id, no_id)
    assert torch.isfinite(out.total)
    assert out.prefix_rank == 0.0
    out.total.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_step_with_exits_is_finite(setup):
    model, batch, yes_id, no_id = setup
    cfg = _config(enabled=True, layer_indices=[1, 2])
    weights = layer_weights(cfg.ee.layer_indices, cfg.ee.weight_schedule)
    out = compute_loss(model, batch, cfg, weights, yes_id, no_id)
    assert torch.isfinite(out.total)
    assert out.prefix_rank > 0.0
    out.total.backward()


def test_exit_supervision_changes_the_objective(setup):
    """If the prefix term were a no-op, enabling it would not move the loss."""
    model, batch, yes_id, no_id = setup
    without = compute_loss(model, batch, _config(enabled=False), {}, yes_id, no_id)
    cfg = _config(enabled=True, layer_indices=[1])
    weights = layer_weights(cfg.ee.layer_indices)
    with_exits = compute_loss(model, batch, cfg, weights, yes_id, no_id)
    assert not torch.isclose(without.total, with_exits.total)


def test_optimiser_step_moves_a_weight(setup):
    model, batch, yes_id, no_id = setup
    cfg = _config(enabled=True, layer_indices=[1])
    weights = layer_weights(cfg.ee.layer_indices)
    optim = torch.optim.AdamW(model.parameters(), lr=1e-2)

    before = model.model.layers[0].mlp.down_proj.weight.detach().clone()
    out = compute_loss(model, batch, cfg, weights, yes_id, no_id)
    out.total.backward()
    optim.step()
    after = model.model.layers[0].mlp.down_proj.weight.detach()

    assert not torch.equal(before, after)


def test_missing_teacher_scores_fail_loudly():
    """With ranking enabled, a record without teacher scores is rejected rather than silently
    training on a zero ranking term."""
    record = {
        "input_ids": [[1, 2]],
        "labels": [[-100, 3]],
        "score_positions": [0],
        "teacher_scores": None,
    }
    with pytest.raises(ValueError, match="requires 'teacher_scores'"):
        GroupCollator(DummyTokenizer(), need_teacher=True)([record])


def test_zero_rank_weight_makes_teacher_optional(setup, groups_file):
    tokenizer = DummyTokenizer()
    dataset = GroupDataset(groups_file, tokenizer, max_length=1024)
    item = dict(dataset[0])
    item["teacher_scores"] = None
    batch = GroupCollator(tokenizer, need_teacher=False)([item])
    assert "teacher_scores" not in batch

    from transformers import Qwen3ForCausalLM

    torch.manual_seed(0)
    model = Qwen3ForCausalLM(tiny_model_config(layers=4)).train()
    yes_id, no_id = yes_no_ids(tokenizer)
    cfg = _config(enabled=False)
    cfg.rank_weight = 0.0
    out = compute_loss(model, batch, cfg, {}, yes_id, no_id)
    assert torch.isfinite(out.total)
