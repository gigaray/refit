"""Shared pytest setup: make python/ importable and load the dataset once per session."""

import sys
from pathlib import Path

import pytest

PYTHON_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PYTHON_DIR))

import data  # noqa: E402

needs_data = pytest.mark.skipif(
    not (data.DATA_DIR / "train" / "y_train.txt").is_file(),
    reason="UCI-HAR not downloaded (run python scripts/get_data.py)",
)


@pytest.fixture(scope="session")
def splits():
    if not (data.DATA_DIR / "train" / "y_train.txt").is_file():
        pytest.skip("UCI-HAR not downloaded (run python scripts/get_data.py)")
    return data.load_splits()
