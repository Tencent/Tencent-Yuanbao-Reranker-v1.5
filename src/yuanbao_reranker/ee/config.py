"""Configuration for prefix / early-exit supervision.

Depths are **0-based layer indices**, matching ``model.model.layers[i]``. For a 36-layer model the
full depth is ``35``; a layer-pruned target keeping 24 layers supervises the prefix at ``23``.

There is deliberately no default for ``layer_indices``: the correct depths depend on the model
depth and on which target is being produced, and a wrong default would silently train the wrong
exit. :func:`validate` checks the range against the real model before the first step.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

SCHEDULES = ("uniform", "linear")


@dataclass
class EEConfig:
    """Prefix / early-exit supervision settings."""

    enabled: bool = False

    #: 0-based depths to supervise. The full-depth layer is implied and never listed here.
    layer_indices: List[int] = field(default_factory=list)

    #: Weight of the final-layer cross-entropy plus its ranking term.
    main_loss_weight: float = 1.0

    #: Overall strength of the prefix objective, normalized to mean 1 across depths.
    layer_loss_weight: float = 1.0

    #: Ranking against teacher scores, applied at every supervised depth.
    rank_weight: float = 1.0
    #: Squared error against the detached full-depth margin.
    mse_weight: float = 0.02
    #: Bernoulli KL against the detached full-depth probability.
    kl_weight: float = 0.08
    #: Ranking term on the final layer itself.
    kd_weight: float = 0.1

    #: ``uniform`` or ``linear`` (deeper exits weigh more).
    weight_schedule: str = "uniform"

    def validate(self, num_layers: int) -> None:
        """Fail loudly on anything that would silently train the wrong depth."""
        if not self.enabled:
            return
        if not self.layer_indices:
            raise ValueError(
                "ee.enabled is true but ee.layer_indices is empty; list the 0-based depths to "
                "supervise, or set ee.enabled to false"
            )
        full = num_layers - 1
        for index in self.layer_indices:
            if not 0 <= index < full:
                raise ValueError(
                    f"ee.layer_indices contains {index}, but the last layer ({full}) is the "
                    f"teacher and exits must lie in [0, {full - 1}]"
                )
        if self.weight_schedule not in SCHEDULES:
            raise ValueError(
                f"ee.weight_schedule must be one of {SCHEDULES}, got {self.weight_schedule!r}"
            )
        if not 0 <= self.kd_weight <= 10:
            raise ValueError(f"ee.kd_weight looks wrong: {self.kd_weight}")

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "EEConfig":
        """Build from a config dict. Keys starting with ``_`` are treated as comments."""
        data = {k: v for k, v in dict(data or {}).items() if not k.startswith("_")}
        known = {f for f in cls.__dataclass_fields__}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown ee keys: {sorted(unknown)}")
        if "layer_indices" in data:
            data["layer_indices"] = [int(i) for i in data["layer_indices"]]
        return cls(**data)


def layer_weights(depths: List[int], schedule: str = "uniform") -> Dict[int, float]:
    """Per-depth weights normalized to mean 1.

    Normalizing to mean 1 keeps ``layer_loss_weight`` interpretable as the overall strength of the
    prefix objective regardless of how many depths are supervised, which matters because
    ``layer_loss_weight`` is held at the value the paper reports.
    """
    if not depths:
        return {}
    ordered = sorted(depths)
    if schedule == "uniform":
        raw = [1.0 for _ in ordered]
    elif schedule == "linear":
        raw = [index + 1 for index in range(len(ordered))]
    else:
        raise ValueError(f"unknown schedule {schedule!r}")
    mean = sum(raw) / len(raw)
    return {depth: value / mean for depth, value in zip(ordered, raw)}
