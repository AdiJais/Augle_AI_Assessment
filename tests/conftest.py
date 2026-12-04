"""Shared pytest fixtures and import path setup."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


@pytest.fixture(scope="session")
def synthetic_dataset(tmp_path_factory):
    """A small synthetic COCO dataset built via the production annotate path."""
    from make_synthetic_dataset import build

    out = tmp_path_factory.mktemp("synthetic")
    build(out, count=16, seed=3)
    return out
