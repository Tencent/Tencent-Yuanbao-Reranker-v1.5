"""Config files are part of the interface, so validate them like code."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from yuanbao_reranker.train import TrainConfig

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = sorted((ROOT / "configs").glob("*.json"))

REQUIRED = (
    "model",
    "data",
    "output_dir",
    "lr",
    "batch_size",
    "grad_accum",
    "warmup_ratio",
    "max_length",
    "template",
    "ee",
)


def test_configs_directory_is_not_empty():
    assert CONFIGS, "configs/ should contain at least the template"


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_every_config_parses(path):
    config = TrainConfig.from_json(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    for key in REQUIRED:
        assert key in payload, f"{path.name} is missing {key}"
    assert config.lr > 0
    assert config.max_length > 0


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_paper_defaults_are_used(path):
    config = TrainConfig.from_json(path)
    assert config.warmup_ratio == pytest.approx(0.05), "the report specifies 5% warmup"
    assert config.ee.mse_weight == pytest.approx(0.02)
    assert config.ee.kl_weight == pytest.approx(0.08)
    assert config.ee.kd_weight == pytest.approx(0.1)
    assert config.ee.layer_loss_weight == pytest.approx(1.0)


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_exit_depths_are_ordered_and_unique(path):
    config = TrainConfig.from_json(path)
    if not config.ee.enabled:
        return
    depths = config.ee.layer_indices
    assert depths == sorted(set(depths))
    assert all(depth >= 0 for depth in depths)


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_exit_depths_sit_below_the_retained_depth(path):
    """A config named ``...-l<N>`` must supervise at least depth ``N - 1``, which is the prefix."""
    config = TrainConfig.from_json(path)
    match = re.search(r"-l(\d+)", path.stem)
    if not match or not config.ee.enabled:
        return
    retained = int(match.group(1))
    assert max(config.ee.layer_indices) >= retained - 1, (
        f"{path.name} does not supervise the prefix at layer index {retained - 1}"
    )


def test_no_internal_markers_in_any_config():
    forbidden = tuple(
        "".join(parts)
        for parts in (
            ("/", "cfs"),
            ("/data", "/hf_home"),
            ("woa", ".", "com"),
            ("Task", "Desc"),
            ("Global", "Mix"),
            ("old", "118"),
            ("P", "800"),
        )
    )
    for path in CONFIGS:
        text = path.read_text(encoding="utf-8")
        for marker in forbidden:
            assert marker not in text, f"{path.name} contains {marker!r}"


def test_unknown_keys_are_rejected(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(
        json.dumps({"model": "m", "data": "d", "output_dir": "o", "lr_typo": 1.0}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unknown config keys"):
        TrainConfig.from_json(path)


def test_comment_keys_are_allowed(tmp_path):
    path = tmp_path / "ok.json"
    path.write_text(
        json.dumps(
            {"_about": "comment", "model": "m", "data": "d", "output_dir": "o"}
        ),
        encoding="utf-8",
    )
    assert TrainConfig.from_json(path).model == "m"


def test_bad_dtype_and_template_fail(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(
        json.dumps(
            {"model": "m", "data": "d", "output_dir": "o", "dtype": "float8"}
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="dtype"):
        TrainConfig.from_json(path).validate()

    path.write_text(
        json.dumps({"model": "m", "data": "d", "output_dir": "o", "template": "qwen2"}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unknown template"):
        TrainConfig.from_json(path).validate()
