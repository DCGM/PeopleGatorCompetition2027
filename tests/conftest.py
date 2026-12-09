from pathlib import Path

import pytest

from demo import (
    DOCUMENT,
    GROUND_TRUTH,
    HIDDEN_IDENTITIES,
    IDENTITIES,
    PAGE,
    PREDICTIONS,
    write_jsonl,
)


@pytest.fixture
def gt_dir(tmp_path: Path) -> Path:
    """Ground truth: metadata.jsonl with every person (known and hidden), and the page."""
    root = tmp_path / "gt"
    write_jsonl(root / "metadata.jsonl", IDENTITIES + HIDDEN_IDENTITIES)
    write_jsonl(root / DOCUMENT / f"{PAGE}.jsonl", GROUND_TRUTH)
    return root


@pytest.fixture
def public_metadata(tmp_path: Path) -> Path:
    """The public metadata.jsonl given to participants: known people only."""
    path = tmp_path / "public" / "metadata.jsonl"
    write_jsonl(path, IDENTITIES)
    return path


@pytest.fixture
def pred_dir(tmp_path: Path) -> Path:
    root = tmp_path / "pred"
    write_jsonl(root / DOCUMENT / f"{PAGE}.jsonl", PREDICTIONS)
    return root
