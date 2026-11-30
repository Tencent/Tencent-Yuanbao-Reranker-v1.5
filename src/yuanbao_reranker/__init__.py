"""Yuanbao-Reranker v1.5: structured pruning of FFN width, attention heads and depth for
Qwen3-style pointwise rerankers, with ranking-aware recovery.

Modules are imported on demand; importing this package does not pull in torch.

    prompts     the ranking prompt, single source of truth (v1 and qwen3 layouts)
    score       full-model and early-exit scoring
    latency     three-layer deployment benchmark
    agree       scoring consistency across checkpoints
    vllm_bench  optional vLLM throughput benchmark
    prune/      calibration, FFN width, KV heads, verification
    ee/         prefix / early-exit supervision used by recovery
    data        datasets and collators for recovery
    losses      the capped minimum-gap ranking objective
    train       the recovery loop
    teacher     offline teacher-score generation
    export      depth truncation and the export equivalence check
"""

__version__ = "1.5.0"

__all__ = ["__version__"]
