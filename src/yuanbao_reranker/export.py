"""Depth truncation: turn a recovered full-depth model into a dense fixed-depth model.

Layer pruning is not a selection problem here. Recovery supervises the retained prefix at depth
``D`` while the full-depth model is still present (see :mod:`yuanbao_reranker.ee`), and this module
then drops the suffix::

    A_train  = (L,   d, I', n'_q, n'_kv, d_h, V)
    A_deploy = (D,   d, I', n'_q, n'_kv, d_h, V)

Because the retained blocks, the trained final norm and the shared readout are all kept, the
exported model reproduces the prefix score that recovery optimised -- by construction, since the
computation is identical and the weights are the same tensors. :func:`verify` asserts that claim
numerically rather than trusting it.

Only whole tensors are copied and no element is modified, so the export is exact: no requantisation
and no merging.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch

from ._compat import load_causal_lm

LAYER_KEY = re.compile(r"(?:^|\.)layers\.(\d+)\.")
SKIP_SUFFIXES = {".safetensors", ".bin", ".pt", ".pth", ".ckpt"}
#: Config keys that hold one entry per decoder block and must be truncated alongside the weights.
PER_LAYER_KEYS = ("layer_types", "mlp_layer_types", "attn_layer_types")


def _shards(folder: Path) -> List[Path]:
    index = folder / "model.safetensors.index.json"
    if index.is_file():
        mapping = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        return sorted({folder / name for name in mapping.values()})
    shards = sorted(folder.glob("*.safetensors"))
    if shards:
        return shards
    bins = sorted(folder.glob("pytorch_model*.bin"))
    if bins:
        return bins
    raise FileNotFoundError(f"no safetensors or pytorch_model*.bin under {folder}")


def _read_shard(path: Path) -> Dict[str, torch.Tensor]:
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        return load_file(str(path), device="cpu")
    return torch.load(str(path), map_location="cpu", weights_only=True)


def layer_of(key: str) -> Optional[int]:
    """Decoder block index for a parameter name, or ``None`` for embedding/norm/head tensors."""
    match = LAYER_KEY.search(key)
    return int(match.group(1)) if match else None


def _truncate_config(config: Dict[str, Any], depth: int) -> Dict[str, Any]:
    """Set ``num_hidden_layers`` and trim every per-layer list.

    Leaving a per-layer list at the old length makes ``transformers`` raise on load, which is at
    least loud; silently mismatched lists would be worse.
    """
    old = config.get("num_hidden_layers")
    config["num_hidden_layers"] = depth
    if isinstance(old, int) and old != depth:
        for key in PER_LAYER_KEYS:
            value = config.get(key)
            if isinstance(value, list) and len(value) == old:
                config[key] = value[:depth]
    for key, value in list(config.items()):
        if isinstance(value, dict) and "num_hidden_layers" in value:
            config[key] = _truncate_config(value, depth)
    return config


def truncate(
    src: str | Path,
    dst: str | Path,
    depth: int,
    source_depth: Optional[int] = None,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """Write a copy of ``src`` keeping only the first ``depth`` decoder blocks."""
    src = Path(src)
    dst = Path(dst)
    if dst.exists():
        if not overwrite:
            raise FileExistsError(f"output directory already exists: {dst}")
        shutil.rmtree(dst)

    config = json.loads((src / "config.json").read_text(encoding="utf-8"))
    total = int(config.get("num_hidden_layers") or source_depth or 0)
    if not total:
        raise ValueError("config.json has no num_hidden_layers; pass --source-depth")
    if not 1 <= depth < total:
        raise ValueError(f"depth must be in [1, {total - 1}], got {depth}")

    dst.mkdir(parents=True)
    kept: Dict[str, torch.Tensor] = {}
    dropped = 0
    for shard in _shards(src):
        for key, tensor in _read_shard(shard).items():
            index = layer_of(key)
            if index is not None and index >= depth:
                dropped += 1
                continue
            kept[key] = tensor

    from safetensors.torch import save_file

    save_file(kept, str(dst / "model.safetensors"), metadata={"format": "pt"})

    # _truncate_config compares the stored depth against the new one, so it must see the original.
    (dst / "config.json").write_text(
        json.dumps(_truncate_config(config, depth), indent=2) + "\n", encoding="utf-8"
    )

    for item in sorted(src.iterdir()):
        if item.name in ("config.json", "model.safetensors") or item.suffix in SKIP_SUFFIXES:
            continue
        if item.name.startswith("model.safetensors.index"):
            continue
        if item.is_file():
            shutil.copy2(item, dst / item.name)

    return {
        "source_depth": total,
        "depth": depth,
        "tensors": len(kept),
        "dropped_tensors": dropped,
    }


def _load_model(folder: Path, dtype):
    return load_causal_lm(folder, dtype).eval()


def check_dtype(tolerance: float = 1e-4, cuda: Optional[bool] = None):
    """Precision for the export equivalence check.

    A 1e-4 tolerance cannot be met in reduced precision: the exported model runs the readout on the
    whole sequence while the source exit runs it on the decision position only, and the two matmul
    shapes differ by one bf16 ULP (~3e-2 on the margin). Only a loose tolerance may run in bf16.
    """
    if cuda is None:
        cuda = torch.cuda.is_available()
    if tolerance <= 1e-3:
        return torch.float32
    return torch.bfloat16 if cuda else torch.float32


@torch.inference_mode()
def verify(
    src: str | Path,
    dst: str | Path,
    data: str | Path,
    template: str = "v1",
    groups: int = 2,
    tolerance: float = 1e-4,
    dtype=None,
) -> float:
    """Compare the exported model against the source prefix it is supposed to reproduce.

    This is the assertion behind "by construction". A non-trivial difference means a tensor that
    should have been kept was dropped (the final norm and the readout are the usual suspects) or
    ``num_hidden_layers`` was written before the weights were sliced.

    ``dtype`` defaults to fp32 for a tight tolerance: the two paths reach the readout through
    different matmul shapes (the export emits logits for the whole sequence, the source exit only
    for the decision position), so in bf16 they legitimately differ by one ULP of ``lm_head``
    output (~3e-2 on the margin), which is rounding, not a wiring error.
    """
    from .data import GroupDataset, load_tokenizer
    from .ee import ExitCapture
    from .prompts import encode_pair, yes_no_ids

    tokenizer = load_tokenizer(src)
    yes_id, no_id = yes_no_ids(tokenizer)
    dataset = GroupDataset(data, tokenizer, max_length=4096, template=template)

    pairs: List[Tuple[str, str]] = []
    for record in dataset.records[:groups]:
        instruction = record.get("instruction") or ""
        pairs.append((instruction, record["query"], record["positive"]))
        for negative in record["negatives"]:
            pairs.append((instruction, record["query"], negative))

    encodings = [encode_pair(tokenizer, dataset.template, *pair) for pair in pairs]
    width = max(len(ids) for ids in encodings)
    pad = tokenizer.pad_token_id or tokenizer.eos_token_id
    input_ids = torch.full((len(encodings), width), pad, dtype=torch.long)
    attention_mask = torch.zeros((len(encodings), width), dtype=torch.long)
    for row, ids in enumerate(encodings):
        offset = width - len(ids)
        input_ids[row, offset:] = torch.tensor(ids, dtype=torch.long)
        attention_mask[row, offset:] = 1

    depth = int(json.loads((Path(dst) / "config.json").read_text())["num_hidden_layers"])
    if dtype is None:
        dtype = check_dtype(tolerance)

    exported = _load_model(Path(dst), dtype)
    if torch.cuda.is_available():
        exported = exported.to("cuda")
    out = exported(input_ids=input_ids.to(exported.device),
                   attention_mask=attention_mask.to(exported.device))
    exported_margin = (
        out.logits[:, -1, [no_id, yes_id]].float().diff(dim=1).squeeze(1)
    )

    source = _load_model(Path(src), dtype)
    if torch.cuda.is_available():
        source = source.to("cuda")
    with ExitCapture(source, [depth - 1]) as capture:
        source(input_ids=input_ids.to(source.device),
               attention_mask=attention_mask.to(source.device))
    state = capture.hidden[depth - 1]
    prefix_logits = capture.head(capture.norm(state))
    prefix_margin = prefix_logits[:, [no_id, yes_id]].float().diff(dim=1).squeeze(1)

    return float((exported_margin - prefix_margin).abs().max())


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="truncate a recovered model to a fixed depth")
    parser.add_argument("--model", required=True, help="recovered full-depth checkpoint")
    parser.add_argument("--out", required=True, help="output directory")
    parser.add_argument("--depth", type=int, required=True, help="number of layers to keep")
    parser.add_argument("--template", default="v1", choices=["v1", "qwen3"])
    parser.add_argument("--check-data", default=None,
                        help="groups jsonl used only to verify the export")
    parser.add_argument("--check-dtype", default="fp32", choices=["fp32", "bf16", "fp16"],
                        help="precision for --check-data; fp32 is required for a 1e-4 assertion")
    parser.add_argument("--check-tol", type=float, default=1e-4,
                        help="margin tolerance for --check-data")
    parser.add_argument("--check-groups", type=int, default=2)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    summary = truncate(args.model, args.out, args.depth, overwrite=args.overwrite)
    print(
        f"[done] depth {summary['source_depth']} -> {summary['depth']}, "
        f"{summary['tensors']} tensors kept, {summary['dropped_tensors']} dropped -> {args.out}"
    )

    if args.check_data:
        if args.check_dtype != "fp32" and args.check_tol < 1e-3:
            print(f"[warn] tolerance {args.check_tol:g} is below {args.check_dtype} resolution; "
                  f"use --check-tol 5e-2, or leave --check-dtype at fp32")
        dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[
            args.check_dtype]
        diff = verify(args.model, args.out, args.check_data, args.template, args.check_groups,
                      tolerance=args.check_tol, dtype=dtype)
        status = "ok" if diff <= args.check_tol else "MISMATCH"
        print(f"[{status}] exported score vs source prefix ({args.check_dtype}, "
              f"tol={args.check_tol:g}): max |diff| = {diff:.3e}")
        if diff > args.check_tol:
            raise SystemExit(
                "export does not reproduce the prefix it was trained on; "
                "do not publish this checkpoint"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
