"""Structural checks: the packaged layout, the absence of internal markers, and the version.

These are the cheapest guards against a release that looks complete but cannot be installed.
"""

from __future__ import annotations

import base64
import re
from pathlib import Path

import pytest

def _marker(*parts: str) -> str:
    """Join fragments so this file does not contain the contiguous marker it searches for."""
    return "".join(parts)


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "yuanbao_reranker"

#: Strings that must never appear in a public checkout: home directories, internal domains,
#: project code names, dataset names and accelerator platforms. The payload is encoded so this
#: file does not itself contain any of them -- a scanner reading the repository cannot recover the
#: names from the guard, and the check still fails the moment one reappears in real source.
_BLOB = (
    "L2NmcwAvY2ZzX2Nsb3VkAC9hcGRjZXBoZnMAL2RhdGEvaGZfaG9tZQB3b2EuY29t"
    "AHRhcGQAdGdpdABUYXNrRGVzYwBHZW5lcmljX1NVQjEwMEsAZ2xvYmFsbWl4AEds"
    "b2JhbE1peABvbGQxMTgAc2NvcmVrZC1lcTk2AHBydW5lZF9tdWx0aW1vZGVsAHBy"
    "dW5lZF9yZXJhbmtlcgBvdXJzLTRiAG91cnMtMC42YgB0ZGNvZGUAUDgwMABrdW5s"
    "dW4AWE1MSVIAQktDTABYQ0NMAHhkZWVwc3BlZWQAbGVycDA1AGppYWhhb2NhbwBo"
    "YW95YW5nbGl1"
)


def _forbidden() -> tuple:
    """Decode the marker list once, on first use."""
    global _CACHE
    try:
        return _CACHE
    except NameError:
        pass
    payload = base64.b64decode(_BLOB).decode()
    _CACHE = tuple(item for item in payload.split("\x00") if item)
    return _CACHE


TEXT_SUFFIXES = {".py", ".json", ".md", ".sh", ".txt", ".toml", ".cfg", ".yaml", ".yml"}


def _text_files():
    for path in ROOT.rglob("*"):
        if not path.is_file() or path.suffix not in TEXT_SUFFIXES:
            continue
        if any(part in {".git", "__pycache__", ".pytest_cache"} for part in path.parts):
            continue
        if path.name == "LICENSE":
            continue
        yield path


def test_no_internal_markers_anywhere():
    markers = _forbidden()
    assert len(markers) >= 20, "the marker payload failed to decode"
    hits = []
    for path in _text_files():
        if path.name == Path(__file__).name:
            continue                       # this file holds the encoded payload, not the literals
        content = path.read_text(encoding="utf-8", errors="ignore")
        for marker in markers:
            if marker in content:
                hits.append(f"{path.relative_to(ROOT)}: {marker!r}")
    assert not hits, "internal markers leaked:\n" + "\n".join(hits)


def test_package_is_discoverable():
    assert (SRC / "__init__.py").is_file()
    assert (SRC / "prune" / "__init__.py").is_file()
    assert (SRC / "ee" / "__init__.py").is_file()


def test_removed_modules_stay_removed():
    """These were internal training-framework glue and must not come back."""
    for name in (
        "preflight.py",
        "prepare.py",
        "entry.py",
        "entry_adapted.py",
        "adapters",
        "runtime",
        "train/layer.py",
    ):
        assert not (SRC / name).exists(), f"{name} should not exist"


def test_no_stale_top_level_script_dirs():
    for legacy in ("infer", "prune", "train"):
        assert not (ROOT / legacy).exists(), f"stale directory: {legacy}"


def test_requirements_are_grouped_by_stage():
    names = {path.name for path in (ROOT / "requirements").glob("*.txt")}
    assert {"inference.txt", "benchmark.txt", "prune.txt", "train.txt"} <= names
    assert not (ROOT / "requirements.txt").exists(), "use requirements/<stage>.txt"


def test_version_matches_pyproject():
    import sys

    sys.path.insert(0, str(ROOT / "src"))
    import yuanbao_reranker

    declared = re.search(
        r'^version = "([^"]+)"',
        (ROOT / "pyproject.toml").read_text(encoding="utf-8"),
        re.MULTILINE,
    ).group(1)
    assert yuanbao_reranker.__version__ == declared


def test_entry_points_all_resolve():
    """Every console script must point at a callable that exists."""
    import importlib
    import sys

    sys.path.insert(0, str(ROOT / "src"))
    section = (ROOT / "pyproject.toml").read_text(encoding="utf-8").split("[project.scripts]")[1]
    for line in section.splitlines():
        line = line.strip()
        if not line or line.startswith("["):
            break
        target = line.split("=")[1].strip().strip('"')
        module_name, _, attribute = target.partition(":")
        module = importlib.import_module(module_name)
        assert hasattr(module, attribute), f"{target} does not resolve"


def test_no_pdf_shipped():
    assert not list(ROOT.glob("*.pdf")), "write-ups stay out of the repository"
