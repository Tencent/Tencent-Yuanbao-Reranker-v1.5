"""Ranking-aware recovery.

A small, self-contained training loop: plain ``transformers`` plus ``torchrun``, no trainer
framework in between. Keeping it small is deliberate -- every term of the objective stays visible
in :func:`compute_loss`, which is the part worth auditing.

Launch with::

    torchrun --nproc_per_node=8 -m yuanbao_reranker.train --config configs/train-4b-i8192-l24.json

With ``ee.enabled = false`` this is pointwise cross-entropy plus an optional ranking term, which is
the baseline the ablations compare against. With ``ee.enabled = true`` the listed depths receive
ranking supervision plus alignment to the detached full-depth scores.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.distributed as dist

from .data import GroupCollator, GroupDataset, load_tokenizer
from .ee import EEConfig, ExitCapture, layer_weights, num_layers, score_exits
from .ee.loss import LossBreakdown, combine
from ._compat import load_causal_lm
from .prompts import get_template, yes_no_ids

DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}

LOGGED = ("ce", "final_rank", "prefix_rank", "prefix_mse", "prefix_kl")


@dataclass
class TrainConfig:
    """Everything a run needs, loaded from a single JSON file."""

    model: str
    data: str
    output_dir: str

    lr: float = 1e-5
    weight_decay: float = 0.0
    epochs: float = 1.0
    max_steps: int = -1
    #: Groups per device per micro-step. One group is four candidate rows.
    batch_size: int = 1
    grad_accum: int = 1
    warmup_ratio: float = 0.05
    lr_scheduler: str = "cosine"
    max_length: int = 4096
    dtype: str = "bfloat16"
    attn: str = "sdpa"
    template: str = "v1"
    seed: int = 42
    log_every: int = 1
    save_every: int = 0
    gradient_checkpointing: bool = True
    #: Weight of the ranking term on the final layer. 0 makes teacher scores optional.
    rank_weight: float = 1.0

    ee: EEConfig = field(default_factory=EEConfig)

    def validate(self) -> None:
        if self.dtype not in DTYPES:
            raise ValueError(f"dtype must be one of {sorted(DTYPES)}, got {self.dtype!r}")
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
        if self.grad_accum < 1:
            raise ValueError(f"grad_accum must be >= 1, got {self.grad_accum}")
        if self.lr_scheduler not in ("cosine", "linear", "constant"):
            raise ValueError(f"unknown lr_scheduler {self.lr_scheduler!r}")
        if not 0.0 <= self.warmup_ratio < 1.0:
            raise ValueError(f"warmup_ratio must be in [0, 1), got {self.warmup_ratio}")
        get_template(self.template)          # fails loudly on a typo

    @classmethod
    def from_json(cls, path: str | Path) -> "TrainConfig":
        """Load a config file. Keys starting with ``_`` are treated as comments and ignored."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        payload = {k: v for k, v in payload.items() if not k.startswith("_")}
        unknown = set(payload) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        ee = EEConfig.from_dict(payload.pop("ee", None))
        return cls(ee=ee, **payload)


def _dist_env() -> Tuple[int, int, int]:
    """Return ``(rank, world_size, local_rank)``, defaulting to a single process."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        return (
            int(os.environ["RANK"]),
            int(os.environ["WORLD_SIZE"]),
            int(os.environ.get("LOCAL_RANK", 0)),
        )
    return 0, 1, 0


def compute_loss(
    model,
    batch: Dict[str, torch.Tensor],
    cfg: TrainConfig,
    weights: Dict[int, float],
    yes_id: int,
    no_id: int,
) -> LossBreakdown:
    """One forward pass and one scalar loss.

    Exit capture happens inside the same forward, so prefix supervision costs one extra
    ``[rows, dim] x [dim, vocab]`` product per depth rather than a second pass over the model.
    """
    inputs = {
        "input_ids": batch["input_ids"],
        "attention_mask": batch["attention_mask"],
        "labels": batch["labels"],
    }
    positions = batch["score_positions"]
    rows = torch.arange(positions.numel(), device=positions.device)
    teacher = batch.get("teacher_scores")

    exits: Dict[int, torch.Tensor] = {}
    if cfg.ee.enabled:
        with ExitCapture(model, cfg.ee.layer_indices) as capture:
            outputs = model(**inputs)
        missing = capture.missing()
        if missing:
            raise RuntimeError(f"exits {missing} were not captured; check the layer indices")
        exits = score_exits(model, capture.hidden, yes_id, no_id)
    else:
        outputs = model(**inputs)

    logits = outputs.logits[rows, positions].float()
    margin = (logits[:, yes_id] - logits[:, no_id]).reshape(-1, 4)

    return combine(
        ce=outputs.loss,
        full_depth=margin,
        exits={depth: value for depth, value in exits.items()},
        teacher_scores=teacher,
        weights=weights,
        main_weight=cfg.ee.main_loss_weight if cfg.ee.enabled else 1.0,
        layer_weight=cfg.ee.layer_loss_weight if cfg.ee.enabled else 0.0,
        kd_weight=cfg.ee.kd_weight if cfg.ee.enabled else 0.0,
        rank_weight=cfg.rank_weight,
        mse_weight=cfg.ee.mse_weight,
        kl_weight=cfg.ee.kl_weight,
    )


def lr_at(step: int, total: int, base_lr: float, warmup: int, kind: str) -> float:
    """Linear warmup followed by the configured decay."""
    if warmup > 0 and step < warmup:
        return base_lr * (step + 1) / warmup
    if kind == "constant":
        return base_lr
    progress = (step - warmup) / max(1, total - warmup)
    progress = min(max(progress, 0.0), 1.0)
    if kind == "linear":
        return base_lr * (1.0 - progress)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def build_model(cfg: TrainConfig, device: torch.device):
    model = load_causal_lm(cfg.model, DTYPES[cfg.dtype], attn=cfg.attn)
    if cfg.gradient_checkpointing and device.type != "cpu":
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    return model.to(device)


def _save(model, cfg: TrainConfig, step: int, optim, is_main: bool, folder: Path) -> None:
    """Write a self-contained checkpoint: weights, optimiser state and the tokenizer.

    The tokenizer is copied alongside the weights so the directory can be scored and exported
    directly. Without it a checkpoint is only loadable while the source model is still around,
    which defeats the point of writing one.
    """
    if not is_main:
        return
    raw = model.module if hasattr(model, "module") else model
    raw.save_pretrained(folder, safe_serialization=True)
    try:
        from transformers import AutoTokenizer

        AutoTokenizer.from_pretrained(cfg.model, trust_remote_code=True).save_pretrained(folder)
    except Exception as exc:            # a missing tokenizer must not lose the weights
        print(f"[warn] could not copy the tokenizer into {folder}: {exc}", flush=True)
    torch.save(
        {"model": raw.state_dict(), "optim": optim.state_dict(), "step": step},
        folder / "training_state.pt",
    )


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="ranking-aware recovery")
    parser.add_argument("--config", required=True, help="path to a training JSON config")
    parser.add_argument("--resume", default=None, help="directory containing training_state.pt")
    args = parser.parse_args(argv)

    cfg = TrainConfig.from_json(args.config)
    cfg.validate()

    rank, world_size, local_rank = _dist_env()
    distributed = world_size > 1
    has_cuda = torch.cuda.is_available()
    if distributed:
        dist.init_process_group(backend="nccl" if has_cuda else "gloo")
        if has_cuda:
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
        else:
            # Multi-process on CPU is a supported smoke-test configuration; DDP needs a device.
            device = torch.device("cpu")
    else:
        device = torch.device("cuda" if has_cuda else "cpu")
    if distributed and world_size > (torch.cuda.device_count() if has_cuda else 1) and has_cuda:
        raise SystemExit(
            f"[error] world_size={world_size} exceeds the {torch.cuda.device_count()} visible "
            f"GPUs; check CUDA_VISIBLE_DEVICES"
        )

    torch.manual_seed(cfg.seed + rank)
    is_main = rank == 0

    tokenizer = load_tokenizer(cfg.model)
    yes_id, no_id = yes_no_ids(tokenizer)
    model = build_model(cfg, device)

    depth = num_layers(model)
    cfg.ee.validate(depth)
    weights = layer_weights(cfg.ee.layer_indices, cfg.ee.weight_schedule) if cfg.ee.enabled else {}
    if is_main:
        print(f"[init] template={cfg.template} depth={depth} "
              f"exits={cfg.ee.layer_indices} weights={weights}", flush=True)

    dataset = GroupDataset(cfg.data, tokenizer, cfg.max_length, cfg.template)
    collator = GroupCollator(tokenizer, need_teacher=cfg.rank_weight > 0, template=cfg.template)
    sampler = (
        torch.utils.data.DistributedSampler(dataset, num_replicas=world_size, rank=rank)
        if distributed
        else None
    )
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        sampler=sampler,
        shuffle=sampler is None,
        collate_fn=collator,
        drop_last=True,
    )

    if cfg.max_steps > 0:
        total_steps = cfg.max_steps
    else:
        per_step = cfg.batch_size * cfg.grad_accum * world_size
        total_steps = max(1, int(math.ceil(len(dataset) * cfg.epochs / per_step)))
    warmup = int(total_steps * cfg.warmup_ratio)

    optim = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )

    start_step = 0
    if args.resume:
        state = torch.load(Path(args.resume) / "training_state.pt", map_location="cpu")
        model.load_state_dict(state["model"])
        optim.load_state_dict(state["optim"])
        start_step = int(state["step"])
        if is_main:
            print(f"[resume] resumed at step {start_step}", flush=True)

    if distributed:
        if has_cuda:
            model = torch.nn.parallel.DistributedDataParallel(
                model, device_ids=[local_rank], output_device=local_rank
            )
        else:
            model = torch.nn.parallel.DistributedDataParallel(model)

    out_dir = Path(cfg.output_dir)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
    if distributed:
        dist.barrier()

    autocast_dtype = DTYPES[cfg.dtype]
    use_autocast = cfg.dtype != "float32"

    model.train()
    step = start_step
    epoch = 0
    accum = 0
    running: Dict[str, float] = {name: 0.0 for name in LOGGED}
    started = time.time()
    optim.zero_grad(set_to_none=True)

    while step < total_steps:
        if sampler is not None:
            sampler.set_epoch(epoch)
        epoch_finished = False

        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            with torch.autocast(
                device_type=device.type, dtype=autocast_dtype, enabled=use_autocast
            ):
                breakdown = compute_loss(model, batch, cfg, weights, yes_id, no_id)
                loss = breakdown.total / cfg.grad_accum
            loss.backward()

            for name in LOGGED:
                running[name] += getattr(breakdown, name)
            accum += 1

            if accum < cfg.grad_accum:
                continue

            lr = lr_at(step, total_steps, cfg.lr, warmup, cfg.lr_scheduler)
            for group in optim.param_groups:
                group["lr"] = lr

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            optim.zero_grad(set_to_none=True)
            accum = 0

            if is_main and step % cfg.log_every == 0:
                averaged = {k: v / cfg.grad_accum for k, v in running.items()}
                elapsed = time.time() - started
                print(
                    f"[step {step:>6}/{total_steps}] lr={lr:.2e} "
                    + " ".join(f"{k}={averaged[k]:.4f}" for k in LOGGED)
                    + f" elapsed={elapsed / 60:.1f}m",
                    flush=True,
                )
            running = {name: 0.0 for name in LOGGED}

            step += 1
            if cfg.save_every and step % cfg.save_every == 0:
                _save(model, cfg, step, optim, is_main, out_dir / f"step-{step}")

            if step >= total_steps:
                epoch_finished = True
                break

        if epoch_finished:
            break
        epoch += 1

    _save(model, cfg, step, optim, is_main, out_dir)
    if is_main:
        print(f"[done] {step} steps, checkpoint at {out_dir}", flush=True)
    if distributed:
        dist.barrier()
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
